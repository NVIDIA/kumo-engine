// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fs;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, ensure, Result};
use arrow_array::types::{Decimal256Type, DecimalType, Float64Type};
use arrow_array::{ArrayRef, ListArray, StringArray, TimestampNanosecondArray};
use arrow_buffer::i256;
use diskgraph_core::accumulators::{
    HyperLogLog, LocalColumnCounts, MulticatInputKind, SharedColumnCounts,
};
use diskgraph_core::metadata::{
    v2_metadata_stub_json, FEATURE_EDGE_VERSIONS_V1, FEATURE_VERSIONS_V2,
    INDEX_METADATA_FILENAME, INDEX_METADATA_V2_FILENAME,
};
use diskgraph_core::time::{Nanoseconds, TimeUnit};
use diskgraph_index::edge_versions::{
    write_edge_manifest, EdgeVersionsManifest, RelationEdgeVersionsMeta, EDGE_VERSIONS_DIR,
    EDGE_VERSIONS_FORMAT_VERSION,
};
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_index::versions::{
    create_versions_staging_dir, publish_staged_versions, EntryBatch, ShardVersionsMeta,
    ShardVersionsWriter, TableVersionsMeta, VERSIONS_DIR,
};
use diskgraph_rowpack::{
    CellRef, ColumnEncoding, ColumnValueObserver, FloatListView, IngestedType, IntListView,
    RowAccess, RowAccessStats, RowPackDecodeScratch, RowPackDecoder, RowPackEncoder,
    StringListView,
};
use half::f16;
use rayon::prelude::*;

use super::audit::{
    read_log_streaming, scan_ineligible_or_unknown_tables_only, versions_mem_budget_bytes,
    AuditShardBucket, AuditSpillCollector, AuditTable, FinishedAuditSpill,
};
use super::edge_fold::{FkShardFoldResult, TableEdgeFoldState};
use super::event_types::{cell_value_to_array1, CellValue};
use super::gate::{prepare_gate, refuse_duplicate_cells, stored_key, PreparedGate, NULL_VALUE};
use super::spec::HistorySpec;
use super::state_history::build_state_table_versions;
use super::{
    max_concurrent_shards_for_budget, reasons, sample, CellChange, GatedTable, TableCounts,
    VersionsOptions, VersionsReport,
};
use crate::col_stats::{
    add_history_vocab, bytes_hex, CategoryCountStrategy, ColumnVocab, HistoryVocab, StatSet,
    TableCategoryCounts,
};
use crate::consts::MAX_NODE_DATA_LEN;
use crate::cutoff_col_stats::add_history_vocab_to_cutoff_files;
use crate::errors::VersionsGateError;
use crate::graph_config::{ColumnSpec, GraphConfig, SemanticType, TableSpec};
use crate::snapshot_mirror::relist_manifest_dir;

type Nodes<'a> = Vec<(u64, &'a [CellChange])>;
pub(super) type Owned = std::result::Result<(u8, bool, Vec<u8>), String>;
type Encoded = std::result::Result<(u8, bool, Range<usize>), String>;
type Found<'a> = std::result::Result<CellRef<'a>, &'a str>;

const FOLD_CHUNK_NODES: usize = 1024;
const FOLD_WRITE_WINDOW_CHUNKS: usize = 16;
const DENSE_FREQ_LIMIT: usize = 65_536;
const NULL_CELL: CellRef<'static> = CellRef {
    tag: 0,
    bit: false,
    data: &[],
};

/// Mark an index as requiring `versions/v2` BEFORE running `build_versions` so
/// that an interrupted or refused first build cannot be opened as a silent
/// latest-only index on either new or older DiskGraph wheels. `build_versions`
/// can still open the index via `open_subset_without_versions` to complete the
/// build without re-ingesting.
pub fn mark_index_pending_versions(index_dir: &Path) -> Result<()> {
    let raw = crate::index_metadata::read_index_metadata(index_dir)?;
    let mut v2_metadata: diskgraph_core::metadata::DatasetMetadata = serde_json::from_str(&raw)?;
    if !v2_metadata
        .required_features
        .iter()
        .any(|f| f == FEATURE_VERSIONS_V2)
    {
        v2_metadata
            .required_features
            .push(FEATURE_VERSIONS_V2.to_string());
    }
    let v2_bytes = serde_json::to_vec_pretty(&v2_metadata)?;
    crate::write_durable_file(
        &index_dir.join(INDEX_METADATA_V2_FILENAME),
        &v2_bytes,
        INDEX_METADATA_V2_FILENAME,
    )?;
    let stub_bytes = serde_json::to_vec_pretty(&v2_metadata_stub_json(&v2_metadata))?;
    crate::write_durable_file(
        &index_dir.join(INDEX_METADATA_FILENAME),
        &stub_bytes,
        INDEX_METADATA_FILENAME,
    )?;
    Ok(())
}

pub fn build_versions(index_dir: &Path, spec: &HistorySpec) -> Result<VersionsReport> {
    build_versions_with_options(index_dir, spec, &VersionsOptions::default())
}

fn cleanup_stale_version_temp_dirs(index_dir: &Path) {
    let Ok(entries) = fs::read_dir(index_dir) else {
        return;
    };
    let mut old_dirs = Vec::new();
    let mut temp_dirs = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        if name.starts_with(".versions-old-") {
            old_dirs.push(path);
        } else if name.starts_with(".versions-audit-spill-")
            || name.starts_with(".versions-state-spill-")
            || name.starts_with(".versions-new-")
            || name.starts_with(".edge-rev-spill-")
        {
            temp_dirs.push(path);
        }
    }

    old_dirs.sort();
    let versions_dir = index_dir.join(VERSIONS_DIR);
    if !versions_dir.exists() {
        for old_dir in &old_dirs {
            let candidate = old_dir.join(VERSIONS_DIR);
            if candidate.is_dir() {
                match fs::rename(&candidate, &versions_dir) {
                    Ok(()) => {
                        tracing::warn!(
                            from = %candidate.display(),
                            to = %versions_dir.display(),
                            "restored versions directory from interrupted publish backup"
                        );
                        break;
                    }
                    Err(err) => {
                        tracing::warn!(
                            from = %candidate.display(),
                            to = %versions_dir.display(),
                            error = %err,
                            "failed to restore versions directory from backup; keeping backup"
                        );
                    }
                }
            }
        }
    }

    let versions_exists = versions_dir.exists();
    for old_dir in old_dirs {
        if !versions_exists && old_dir.join(VERSIONS_DIR).is_dir() {
            continue;
        }
        if let Err(err) = fs::remove_dir_all(&old_dir) {
            tracing::warn!(
                path = %old_dir.display(),
                error = %err,
                "failed to remove stale versions backup directory"
            );
        }
    }

    for path in temp_dirs {
        if let Err(err) = fs::remove_dir_all(&path) {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "failed to remove stale versions temp directory"
            );
        }
    }
}

pub fn build_versions_with_options(
    index_dir: &Path,
    spec: &HistorySpec,
    options: &VersionsOptions,
) -> Result<VersionsReport> {
    spec.validate()?;
    cleanup_stale_version_temp_dirs(index_dir);
    let mem_budget_bytes = versions_mem_budget_bytes(options)?;
    let PreparedGate {
        config,
        metadata,
        index,
        mut report,
        targets,
        state_targets,
        logs,
        ineligible_tables,
        empty_unified_audit,
    } = prepare_gate(index_dir, spec, options)?;
    let clock = index.metadata().timestamp_unit;

    // Pass 1: Stream Parquet audit row groups into shard-partitioned LZ4 spill buckets.
    if let Some(audit) = &empty_unified_audit {
        scan_ineligible_or_unknown_tables_only(audit, &ineligible_tables, &mut report)?;
    }
    let table_shards_and_cols: Vec<(usize, usize)> = targets
        .iter()
        .map(|t| {
            (
                t.reader.shard_count(),
                config.tables[t.table_idx].columns.len(),
            )
        })
        .collect();
    let collector = AuditSpillCollector::new(&table_shards_and_cols, index_dir, mem_budget_bytes);

    let allow_mutable_fkeys = options.allow_mutable_fkeys;
    for members in &logs {
        let audit = &targets[members[0]].audit;
        let tables = || {
            members
                .iter()
                .map(|&i| {
                    let target = &targets[i];
                    let table = &config.tables[target.table_idx];
                    AuditTable::new(
                        table,
                        target.pk_idx,
                        &target.reader,
                        &config,
                        &metadata,
                        allow_mutable_fkeys,
                    )
                })
                .collect::<Result<Vec<_>>>()
        };
        read_log_streaming(
            audit,
            members,
            &ineligible_tables,
            tables,
            &collector,
            &mut report,
        )?;
    }

    let FinishedAuditSpill {
        table_buckets,
        table_changed,
        _spill_dir,
    } = collector.finish_writing()?;

    // Pass 2: Fold each (table, src_shard) and stream directly to staging_dir.
    let pass1_had_refusals = !report.refusals.is_empty();
    let staging_dir = (!pass1_had_refusals)
        .then(|| create_versions_staging_dir(index_dir))
        .transpose()?;
    let mut fold_report = VersionsReport::new(String::new());
    let mut table_metas: BTreeMap<String, TableVersionsMeta> = BTreeMap::new();
    let mut vocab = HistoryVocab::new();
    let mut edge_relations: BTreeMap<String, RelationEdgeVersionsMeta> = BTreeMap::new();

    let max_concurrent_shards = max_concurrent_shards_for_budget(mem_budget_bytes);

    for ((target, buckets), changed) in targets.iter().zip(table_buckets).zip(table_changed) {
        let table = &config.tables[target.table_idx];
        let non_empty: Vec<(usize, AuditShardBucket)> = buckets
            .into_iter()
            .enumerate()
            .filter(|(_, bucket)| !bucket.is_empty())
            .collect();
        if non_empty.is_empty() {
            report
                .tables
                .insert(target.name.clone(), TableCounts::default());
            continue;
        }
        fold_table_streaming(
            &index,
            &config,
            target.pk_idx,
            &target.name,
            table,
            &target.reader,
            non_empty,
            &changed,
            clock,
            index_dir,
            staging_dir.as_ref().map(|d| d.path()),
            options,
            mem_budget_bytes,
            max_concurrent_shards,
            pass1_had_refusals,
            &mut table_metas,
            &mut vocab,
            &mut edge_relations,
            &mut report,
            &mut fold_report,
        )?;
    }

    drop(_spill_dir);

    for target in &state_targets {
        build_state_table_versions(
            &index,
            &config,
            &metadata,
            target,
            clock,
            index_dir,
            staging_dir.as_ref().map(|d| d.path()),
            options,
            mem_budget_bytes,
            max_concurrent_shards,
            &mut table_metas,
            &mut vocab,
            &mut edge_relations,
            &mut report,
            &mut fold_report,
        )?;
    }

    ensure!(report.refusals.is_empty(), VersionsGateError(report));
    report.merge(fold_report);
    ensure!(report.refusals.is_empty(), VersionsGateError(report));
    let staging_dir = staging_dir.expect("staging_dir exists when no refusals occurred");
    let build_id = &report.base_index_build_id;
    let has_table_versions = !table_metas.is_empty();
    let has_edge_versions = !edge_relations.is_empty();
    if has_edge_versions {
        let edge_manifest = EdgeVersionsManifest {
            format_version: EDGE_VERSIONS_FORMAT_VERSION,
            base_index_build_id: build_id.clone(),
            timestamp_unit: clock,
            relations: edge_relations,
        };
        write_edge_manifest(&staging_dir.path().join(EDGE_VERSIONS_DIR), &edge_manifest)?;
    }
    let history_spec = serde_json::to_value(spec)?;
    let vocab_bytes = serde_json::to_vec(&vocab)?;
    publish_staged_versions(
        index_dir,
        staging_dir,
        build_id,
        clock,
        history_spec,
        table_metas,
        &vocab_bytes,
    )?;
    let mut rewritten = add_history_vocab(index_dir, &vocab)?;
    rewritten.extend(add_history_vocab_to_cutoff_files(index_dir, &vocab)?);
    // Publish fail-closed v2 index metadata so older DiskGraph wheels that lack
    // temporal-history support refuse to open this index instead of silently
    // returning latest values.
    let mut v2_metadata = metadata;
    v2_metadata
        .required_features
        .retain(|f| f != FEATURE_VERSIONS_V2 && f != FEATURE_EDGE_VERSIONS_V1);
    if has_table_versions {
        v2_metadata
            .required_features
            .push(FEATURE_VERSIONS_V2.to_string());
    }
    if has_edge_versions {
        v2_metadata
            .required_features
            .push(FEATURE_EDGE_VERSIONS_V1.to_string());
    }
    let v2_bytes = serde_json::to_vec_pretty(&v2_metadata)?;
    crate::write_durable_file(
        &index_dir.join(INDEX_METADATA_V2_FILENAME),
        &v2_bytes,
        INDEX_METADATA_V2_FILENAME,
    )?;
    let stub_bytes = serde_json::to_vec_pretty(&v2_metadata_stub_json(&v2_metadata))?;
    crate::write_durable_file(
        &index_dir.join(INDEX_METADATA_FILENAME),
        &stub_bytes,
        INDEX_METADATA_FILENAME,
    )?;
    rewritten.push(INDEX_METADATA_FILENAME.to_string());
    rewritten.push(INDEX_METADATA_V2_FILENAME.to_string());
    relist_manifest_dir(index_dir, VERSIONS_DIR, &rewritten)?;
    Ok(report)
}

enum ColumnFreq {
    None,
    Dense(Vec<u64>),
    Sparse(gxhash::HashMap<u32, u64>),
}

impl ColumnFreq {
    fn for_column(tracked: bool, distinct: usize) -> Self {
        if !tracked {
            Self::None
        } else if distinct <= DENSE_FREQ_LIMIT {
            Self::Dense(vec![0; distinct])
        } else {
            Self::Sparse(gxhash::HashMap::default())
        }
    }

    #[inline]
    fn inc(&mut self, id: u32) {
        match self {
            Self::None => {}
            Self::Dense(counts) => counts[id as usize] += 1,
            Self::Sparse(counts) => *counts.entry(id).or_insert(0) += 1,
        }
    }

    fn merge_from(&mut self, other: Self) {
        match (self, other) {
            (Self::Dense(a), Self::Dense(b)) => {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
            }
            (Self::Sparse(a), Self::Sparse(b)) => {
                for (id, count) in b {
                    *a.entry(id).or_insert(0) += count;
                }
            }
            _ => {}
        }
    }

    fn push_non_zero(&self, column: usize, out: &mut Vec<(usize, u32, u64)>) {
        match self {
            Self::None => {}
            Self::Dense(counts) => {
                for (id, &freq) in counts.iter().enumerate() {
                    if freq > 0 {
                        out.push((column, id as u32, freq));
                    }
                }
            }
            Self::Sparse(counts) => {
                for (&id, &freq) in counts {
                    if freq > 0 {
                        out.push((column, id, freq));
                    }
                }
            }
        }
    }
}

struct ShardFoldOutcome {
    shard: usize,
    counts: TableCounts,
    meta: Option<ShardVersionsMeta>,
    fk_results: Vec<FkShardFoldResult>,
    gate_report: VersionsReport,
    fold_report: VersionsReport,
}

#[allow(clippy::too_many_arguments)]
fn fold_table_streaming(
    index: &GraphIndexReader,
    config: &GraphConfig,
    pk_idx: usize,
    name: &str,
    table: &TableSpec,
    reader: &TableReader,
    non_empty_shards: Vec<(usize, AuditShardBucket)>,
    changed: &[bool],
    clock: TimeUnit,
    index_dir: &Path,
    staging_dir: Option<&Path>,
    options: &VersionsOptions,
    mem_budget_bytes: usize,
    max_concurrent_shards: usize,
    pass1_had_refusals: bool,
    table_metas: &mut BTreeMap<String, TableVersionsMeta>,
    vocab: &mut HistoryVocab,
    edge_relations: &mut BTreeMap<String, RelationEdgeVersionsMeta>,
    report: &mut VersionsReport,
    fold_report: &mut VersionsReport,
) -> Result<()> {
    let decoder = reader
        .node_data_decoder()
        .ok_or_else(|| anyhow!("table {name} stores no rows"))?;
    let width = table.columns.len();

    let vocab_types = [
        SemanticType::Categorical,
        SemanticType::Id,
        SemanticType::Multicategorical,
    ];
    let stat_set = |(c, column): (usize, &ColumnSpec)| match column.semantic_type {
        Some(stype) if changed[c] && vocab_types.contains(&stype) => Some(stype).into(),
        _ => StatSet::default(),
    };
    let stat_sets: Vec<StatSet> = table.columns.iter().enumerate().map(stat_set).collect();
    let collects: Vec<bool> = stat_sets.iter().map(|&set| set != StatSet::default()).collect();
    let counted = collects.iter().any(|&c| c);
    let category_counts = (counted && !pass1_had_refusals).then(|| {
        Arc::new(TableCategoryCounts::new(
            CategoryCountStrategy::Hybrid,
            &stat_sets,
            false,
        ))
    });

    let mut table_edges = if options.allow_mutable_fkeys && !pass1_had_refusals {
        let edges_root = staging_dir
            .expect("staging_dir exists when no Pass 1 refusals occurred")
            .join(EDGE_VERSIONS_DIR);
        let state = TableEdgeFoldState::new(
            index,
            config,
            name,
            changed,
            clock,
            index_dir,
            edges_root,
            mem_budget_bytes,
            fold_report,
        )?;
        if state.is_none() {
            return Ok(());
        }
        state
    } else {
        None
    };

    let no_refusals = report.refusals.is_empty() && fold_report.refusals.is_empty();
    if let Some(staging) = staging_dir {
        if no_refusals {
            fs::create_dir_all(staging.join(name.to_lowercase()))?;
        }
    }

    let shared_pack = RowPackEncoder::new_for_columns(decoder.context().clone(), Some(changed))?;

    let mut table_counts = TableCounts::default();
    let mut shard_metas: Vec<ShardVersionsMeta> = Vec::with_capacity(non_empty_shards.len());
    let mut shard_iter = non_empty_shards.into_iter();
    loop {
        let batch: Vec<(usize, AuditShardBucket)> = shard_iter
            .by_ref()
            .take(max_concurrent_shards)
            .collect();
        if batch.is_empty() {
            break;
        }
        let skip_outputs = !report.refusals.is_empty() || !fold_report.refusals.is_empty();
        let outcomes: Vec<ShardFoldOutcome> = batch
            .into_par_iter()
            .map(|(src_shard, bucket)| {
                fold_single_shard(
                    name,
                    table,
                    pk_idx,
                    reader,
                    decoder,
                    &shared_pack,
                    src_shard,
                    bucket,
                    clock,
                    &collects,
                    category_counts.as_deref(),
                    staging_dir,
                    table_edges.as_ref(),
                    options.max_versions_per_node,
                    pass1_had_refusals,
                    skip_outputs,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        for outcome in outcomes {
            table_counts.changes += outcome.counts.changes;
            table_counts.nodes += outcome.counts.nodes;
            report.merge(outcome.gate_report);
            fold_report.merge(outcome.fold_report);
            if let Some(meta) = outcome.meta {
                shard_metas.push(meta);
            }
            if let Some(edges) = table_edges.as_mut() {
                edges.record_shard_results(outcome.shard, outcome.fk_results);
            }
        }
    }

    report.tables.insert(name.to_string(), table_counts);

    if report.refusals.is_empty() && fold_report.refusals.is_empty() {
        if let Some(counts) = category_counts {
            let shared = || anyhow!("the history counts of table {name} are still shared");
            let counts = Arc::try_unwrap(counts).map_err(|_| shared())?;
            let mut table_vocab = BTreeMap::new();
            for (column, counts) in table.columns.iter().zip(counts.columns) {
                let (Some(counts), Some(semantic_type)) = (counts, column.semantic_type) else {
                    continue;
                };
                let column_counts = Arc::try_unwrap(counts).map_err(|_| shared())?;
                let published = column_counts.into_sorted_counts();
                let capped = published.capped || published.counts.is_none();
                let entry = ColumnVocab {
                    semantic_type,
                    ingested_dtype: column.ingested_dtype.clone(),
                    capped,
                    counts: published.counts.filter(|_| !capped).unwrap_or_default(),
                };
                table_vocab.insert(column.name.clone(), entry);
            }
            if !table_vocab.is_empty() {
                vocab.insert(name.to_string(), table_vocab);
            }
        }
        if let Some(edges) = table_edges {
            edges.finish(edge_relations)?;
        }
        if fold_report.refusals.is_empty() {
            shard_metas.sort_by_key(|m| m.shard);
            let names = (0..width).filter(|&c| changed[c]);
            let mut changed_columns: Vec<String> =
                names.map(|c| table.columns[c].name.clone()).collect();
            changed_columns.sort();
            table_metas.insert(
                name.to_string(),
                TableVersionsMeta {
                    changed_columns,
                    shards: shard_metas,
                },
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fold_single_shard(
    name: &str,
    table: &TableSpec,
    pk_idx: usize,
    reader: &TableReader,
    decoder: &RowPackDecoder,
    pack: &RowPackEncoder,
    src_shard: usize,
    bucket: AuditShardBucket,
    clock: TimeUnit,
    collects: &[bool],
    category_counts: Option<&TableCategoryCounts>,
    staging_dir: Option<&Path>,
    table_edges: Option<&TableEdgeFoldState<'_>>,
    max_versions_per_node: Option<usize>,
    pass1_had_refusals: bool,
    skip_outputs: bool,
) -> Result<ShardFoldOutcome> {
    let width = table.columns.len();
    let mut gated = bucket.into_gated_shard(width)?;
    let mut gate_report = VersionsReport::new(String::new());
    let mut shard_fold_report = VersionsReport::new(String::new());

    gated
        .changes
        .par_sort_unstable_by_key(|c| (c.node_id, c.raw_changed_at, c.row_order));
    refuse_duplicate_cells(table, pk_idx, reader, &gated.changes, &mut gate_report)?;
    let node_count = gated
        .changes
        .chunk_by(|a, b| a.node_id == b.node_id)
        .count() as u64;
    let counts = TableCounts {
        changes: gated.changes.len() as u64,
        nodes: node_count,
    };

    if pass1_had_refusals || !gate_report.refusals.is_empty() {
        return Ok(ShardFoldOutcome {
            shard: src_shard,
            counts,
            meta: None,
            fk_results: Vec::new(),
            gate_report,
            fold_report: shard_fold_report,
        });
    }

    let (min_id, max_id) = reader
        .shard_id_range(src_shard)
        .ok_or_else(|| anyhow!("table {name} has no shard {src_shard}"))?;
    ensure!(
        max_id >= min_id,
        "table {name} shard {src_shard} has empty id range {min_id}..={max_id}"
    );

    let shard_changed = gated
        .changes
        .par_iter()
        .fold(
            || vec![false; width],
            |mut changed, change| {
                changed[change.column_index as usize] = true;
                changed
            },
        )
        .reduce(
            || vec![false; width],
            |mut changed, other| {
                changed.iter_mut().zip(other).for_each(|(a, b)| *a |= b);
                changed
            },
        );

    let values: Vec<(usize, u32)> = (0..width)
        .filter(|&column| shard_changed[column])
        .flat_map(|column| {
            let ids = 0..gated.values[column].len() as u32;
            ids.chain([NULL_VALUE]).map(move |id| (column, id))
        })
        .collect();
    let encoded = values
        .par_iter()
        .map_init(
            || (RowEncoder::new(table, decoder, pack), vec![true; width]),
            |(encoder, nulls), &(column, id)| {
                encoder.cells(decoder, nulls, column, gated.text(column as u32, id))
            },
        )
        .collect::<Result<Vec<_>>>()?;
    let mut cells: Vec<ColumnCells> = (0..width).map(|_| ColumnCells::default()).collect();
    for (&(column, _), (canonical, text)) in values.iter().zip(encoded) {
        cells[column].push(canonical, text);
    }

    let nodes: Nodes<'_> = gated
        .changes
        .chunk_by(|a, b| a.node_id == b.node_id)
        .map(|node| (node[0].node_id - min_id, node))
        .collect();
    let chunks: Vec<&[(u64, &[CellChange])]> = nodes.chunks(FOLD_CHUNK_NODES).collect();

    struct FoldAcc<'a> {
        fold: Option<TableFold<'a>>,
        batches: Vec<EntryBatch>,
        report: VersionsReport,
    }

    let mut writer = if !skip_outputs {
        Some(ShardVersionsWriter::create(
            staging_dir.expect("staging_dir exists when writing shard"),
            name,
            src_shard,
            max_id - min_id + 1,
        )?)
    } else {
        None
    };
    let mut freqs: Vec<ColumnFreq> = Vec::new();

    for window in chunks.chunks(FOLD_WRITE_WINDOW_CHUNKS) {
        let (batches, fold_report, window_freqs) = window
            .par_iter()
            .fold(
                || {
                    Ok(FoldAcc {
                        fold: None,
                        batches: Vec::new(),
                        report: VersionsReport::new(String::new()),
                    })
                },
                |acc: Result<FoldAcc<'_>>, &chunk| {
                    let mut acc = acc?;
                    let fold = match acc.fold.as_mut() {
                        Some(fold) => fold,
                        None => acc.fold.insert(TableFold::new(
                            reader,
                            table,
                            decoder,
                            &gated,
                            &cells,
                            clock,
                            collects,
                            max_versions_per_node,
                        )),
                    };
                    let mut batch = EntryBatch::default();
                    for &(local, changes) in chunk {
                        fold.node(local, changes, &mut acc.report, &mut batch)?;
                    }
                    acc.batches.push(batch);
                    Ok(acc)
                },
            )
            .map(|acc| {
                acc.map(|acc| {
                    let freqs = acc.fold.map(|fold| fold.freqs).unwrap_or_default();
                    (acc.batches, acc.report, freqs)
                })
            })
            .try_reduce(
                || (Vec::new(), VersionsReport::new(String::new()), Vec::new()),
                |(mut left_batches, mut left_report, mut left_freqs),
                 (right_batches, right_report, right_freqs)| {
                    left_batches.extend(right_batches);
                    left_report.merge(right_report);
                    if left_freqs.is_empty() {
                        left_freqs = right_freqs;
                    } else {
                        for (a, b) in left_freqs.iter_mut().zip(right_freqs) {
                            a.merge_from(b);
                        }
                    }
                    Ok((left_batches, left_report, left_freqs))
                },
            )?;

        shard_fold_report.merge(fold_report);
        if freqs.is_empty() {
            freqs = window_freqs;
        } else {
            for (a, b) in freqs.iter_mut().zip(window_freqs) {
                a.merge_from(b);
            }
        }
        if shard_fold_report.refusals.is_empty() {
            if let Some(w) = writer.as_mut() {
                for batch in &batches {
                    w.push_batch(batch)?;
                }
            }
        } else {
            writer = None;
        }
    }

    drop(nodes);
    drop(cells);

    if skip_outputs || !shard_fold_report.refusals.is_empty() {
        drop(writer);
        return Ok(ShardFoldOutcome {
            shard: src_shard,
            counts,
            meta: None,
            fk_results: Vec::new(),
            gate_report,
            fold_report: shard_fold_report,
        });
    }

    let meta = writer
        .expect("writer initialized when writing shard")
        .finish()?;

    if let Some(counts_shared) = category_counts {
        flush_shard_vocab(table, decoder, pack, &gated, &freqs, counts_shared)?;
    }

    let fk_results = match table_edges {
        Some(edges) => edges.fold_src_shard(src_shard, min_id, max_id, &gated, &shard_changed)?,
        None => Vec::new(),
    };

    Ok(ShardFoldOutcome {
        shard: src_shard,
        counts,
        meta: Some(meta),
        fk_results,
        gate_report,
        fold_report: shard_fold_report,
    })
}

fn flush_shard_vocab(
    table: &TableSpec,
    decoder: &RowPackDecoder,
    pack: &RowPackEncoder,
    gated: &GatedTable,
    freqs: &[ColumnFreq],
    counts: &TableCategoryCounts,
) -> Result<()> {
    let mut observed_items = Vec::new();
    for (col, col_freq) in freqs.iter().enumerate() {
        col_freq.push_non_zero(col, &mut observed_items);
    }
    if observed_items.is_empty() {
        return Ok(());
    }
    let width = table.columns.len();

    struct WorkerVocabState<'a> {
        encoder: RowEncoder<'a>,
        nulls: Vec<bool>,
        per_col: Vec<WorkerColumnVocab>,
        scratch: LocalColumnCounts,
    }

    observed_items
        .par_iter()
        .fold(
            || -> Result<WorkerVocabState<'_>> {
                Ok(WorkerVocabState {
                    encoder: RowEncoder::new(table, decoder, pack),
                    nulls: vec![true; width],
                    per_col: (0..width)
                        .map(|_| WorkerColumnVocab::default())
                        .collect(),
                    scratch: LocalColumnCounts::default(),
                })
            },
            |state, &(column, id, freq)| {
                let mut state = state?;
                let Some(col_shared) = counts.columns[column].as_deref() else {
                    return Ok(state);
                };
                if col_shared.is_aborted() {
                    return Ok(state);
                }
                let Some(semantic_type) = table.columns[column].semantic_type else {
                    return Ok(state);
                };
                let multicat_kind = multicat_input_kind(&table.columns[column]);
                let value = gated.text(column as u32, id);
                state.encoder.set(column, value);
                state.nulls[column] = false;
                let local = &mut state.per_col[column];
                let mut observer = WeightedVocabObserver {
                    target_col: column,
                    semantic_type,
                    multicat_kind,
                    freq,
                    local,
                };
                let res = state.encoder.encode(&state.nulls, &mut observer);
                state.nulls[column] = true;
                res?;
                if state.per_col[column].len() >= WORKER_VOCAB_FLUSH_THRESHOLD {
                    state.per_col[column].flush(col_shared, &mut state.scratch);
                }
                Ok(state)
            },
        )
        .try_for_each(|state| -> Result<()> {
            let mut state = state?;
            for (column, local) in state.per_col.iter_mut().enumerate() {
                if let Some(col_shared) = counts.columns[column].as_deref() {
                    local.flush(col_shared, &mut state.scratch);
                }
            }
            Ok(())
        })?;
    Ok(())
}

fn multicat_input_kind(column: &ColumnSpec) -> Option<MulticatInputKind> {
    use crate::graph_config::IngestedType as ConfigIngestedType;
    if column.semantic_type != Some(SemanticType::Multicategorical) {
        return None;
    }
    match column.ingested_dtype {
        ConfigIngestedType::String => Some(MulticatInputKind::SingleStringToken),
        ConfigIngestedType::StringArray => Some(MulticatInputKind::StringArray),
        ConfigIngestedType::Int8Array
        | ConfigIngestedType::Int16Array
        | ConfigIngestedType::Int32Array
        | ConfigIngestedType::Int64Array => Some(MulticatInputKind::Int64Array),
        ConfigIngestedType::Float16Array
        | ConfigIngestedType::Float32Array
        | ConfigIngestedType::Float64Array => Some(MulticatInputKind::FloatArray),
        _ => None,
    }
}

pub(super) const WORKER_VOCAB_FLUSH_THRESHOLD: usize = 4096;

#[derive(Default)]
pub(super) struct WorkerColumnVocab {
    str_counts: gxhash::HashMap<String, u64>,
    int_counts: gxhash::HashMap<i64, u64>,
}

impl WorkerColumnVocab {
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.str_counts.len() + self.int_counts.len()
    }

    #[inline]
    fn add_str(&mut self, value: &str, freq: u64) {
        if let Some(count) = self.str_counts.get_mut(value) {
            *count = count
                .checked_add(freq)
                .expect("history category occurrence count overflowed u64");
        } else {
            self.str_counts.insert(value.to_owned(), freq);
        }
    }

    #[inline]
    fn add_i64(&mut self, value: i64, freq: u64) {
        let count = self.int_counts.entry(value).or_insert(0);
        *count = count
            .checked_add(freq)
            .expect("history category occurrence count overflowed u64");
    }

    pub(super) fn flush(&mut self, col_shared: &SharedColumnCounts, scratch: &mut LocalColumnCounts) {
        if self.str_counts.is_empty() && self.int_counts.is_empty() {
            return;
        }
        if col_shared.is_aborted() {
            self.str_counts.clear();
            self.int_counts.clear();
            return;
        }
        scratch.clear();
        for (value, freq) in self.str_counts.drain() {
            let hash = HyperLogLog::hash_str(&value);
            if scratch.counts.contains_key(&hash) {
                col_shared.merge_local_batch(scratch);
                scratch.clear();
                if col_shared.is_aborted() {
                    self.int_counts.clear();
                    return;
                }
            }
            scratch.counts.insert(hash, freq);
            scratch.strings.insert(hash, value);
        }
        for (value, freq) in self.int_counts.drain() {
            let hash = HyperLogLog::hash_i64(value);
            if scratch.counts.contains_key(&hash) {
                col_shared.merge_local_batch(scratch);
                scratch.clear();
                if col_shared.is_aborted() {
                    return;
                }
            }
            scratch.cache_admitted_i64(hash, value);
            if let Some(count) = scratch.counts.get_mut(&hash) {
                *count = freq;
            }
        }
        if !scratch.is_empty() {
            col_shared.merge_local_batch(scratch);
            scratch.clear();
        }
    }
}

struct WeightedVocabObserver<'a> {
    target_col: usize,
    semantic_type: SemanticType,
    multicat_kind: Option<MulticatInputKind>,
    freq: u64,
    local: &'a mut WorkerColumnVocab,
}

impl WeightedVocabObserver<'_> {
    #[inline]
    fn is_cat_or_id(&self) -> bool {
        matches!(self.semantic_type, SemanticType::Categorical | SemanticType::Id)
    }

    #[inline]
    fn add_str(&mut self, value: &str) {
        self.local.add_str(value, self.freq);
    }

    #[inline]
    fn add_i64(&mut self, value: i64) {
        self.local.add_i64(value, self.freq);
    }
}

impl ColumnValueObserver for WeightedVocabObserver<'_> {
    fn observe_i64(&mut self, col_idx: usize, value: i64) {
        if col_idx == self.target_col && self.is_cat_or_id() {
            self.add_i64(value);
        }
    }

    fn observe_u64(&mut self, col_idx: usize, value: u64) {
        if col_idx != self.target_col || !self.is_cat_or_id() {
            return;
        }
        match i64::try_from(value) {
            Ok(v) => self.add_i64(v),
            Err(_) => self.add_str(&value.to_string()),
        }
    }

    fn observe_f64(&mut self, col_idx: usize, value: f64) {
        if col_idx == self.target_col && self.is_cat_or_id() {
            let canonical = if value == 0.0 { 0.0 } else { value };
            self.add_str(&canonical.to_string());
        }
    }

    fn observe_string(&mut self, col_idx: usize, value: &str) {
        if col_idx != self.target_col {
            return;
        }
        if self.multicat_kind == Some(MulticatInputKind::SingleStringToken) {
            self.add_str(value.trim());
        } else if self.is_cat_or_id() {
            self.add_str(value);
        }
    }

    fn observe_bytes(&mut self, col_idx: usize, value: &[u8]) {
        if col_idx == self.target_col && self.is_cat_or_id() {
            self.add_str(&bytes_hex(value));
        }
    }

    fn observe_decimal(&mut self, col_idx: usize, _value: f64, text: &dyn Fn() -> String) {
        if col_idx == self.target_col && self.is_cat_or_id() {
            self.add_str(&text());
        }
    }

    fn observe_timestamp(&mut self, col_idx: usize, secs: i64) {
        if col_idx == self.target_col && self.is_cat_or_id() {
            self.add_i64(secs);
        }
    }

    fn observe_float_list(&mut self, col_idx: usize, view: &FloatListView) {
        if col_idx == self.target_col && self.multicat_kind == Some(MulticatInputKind::FloatArray) {
            view.for_each_non_null_f64(|f| {
                if !f.is_nan() {
                    self.add_str(&format!("{f}"));
                }
            });
        }
    }

    fn observe_int64_list(&mut self, col_idx: usize, view: &IntListView) {
        if col_idx == self.target_col && self.multicat_kind == Some(MulticatInputKind::Int64Array) {
            view.for_each_i64(|n| self.add_i64(n));
        }
    }

    fn observe_string_list(&mut self, col_idx: usize, view: &StringListView) {
        if col_idx == self.target_col && self.multicat_kind == Some(MulticatInputKind::StringArray)
        {
            view.for_each_str(|s| self.add_str(s.trim()));
        }
    }

    fn observe_null(&mut self, _: usize) {}
    fn observe_beyond_clock(&mut self, _: usize) {}
    fn observe_parse_failure(&mut self, _: usize) {}
}

#[derive(Default)]
struct ColumnCells {
    bytes: Vec<u8>,
    cells: Vec<(Encoded, Option<Encoded>)>,
}

impl ColumnCells {
    fn push(&mut self, canonical: Owned, text: Option<Owned>) {
        let canonical = self.keep(canonical);
        let text = text.map(|text| self.keep(text));
        self.cells.push((canonical, text));
    }

    fn keep(&mut self, cell: Owned) -> Encoded {
        let (tag, bit, data) = cell?;
        let start = self.bytes.len();
        self.bytes.extend_from_slice(&data);
        Ok((tag, bit, start..self.bytes.len()))
    }

    fn holds(&self, id: u32, cell: CellRef<'_>) -> bool {
        let (canonical, text) = self.get(id);
        canonical == Ok(cell) || text == Some(Ok(cell))
    }

    fn get(&self, id: u32) -> (Found<'_>, Option<Found<'_>>) {
        let index = match id {
            NULL_VALUE => self.cells.len() - 1,
            id => id as usize,
        };
        let (canonical, text) = &self.cells[index];
        (
            self.found(canonical),
            text.as_ref().map(|text| self.found(text)),
        )
    }

    fn found<'a>(&'a self, cell: &'a Encoded) -> Found<'a> {
        let (tag, bit, data) = cell.as_ref().map_err(String::as_str)?;
        Ok(CellRef {
            tag: *tag,
            bit: *bit,
            data: &self.bytes[data.clone()],
        })
    }
}

#[derive(Clone)]
struct Slot<'a> {
    id: u32,
    last: usize,
    cur: CellRef<'a>,
    before: CellRef<'a>,
    stored: CellRef<'a>,
    pairs: Vec<(usize, CellRef<'a>)>,
}

struct TableFold<'a> {
    spec: &'a TableSpec,
    reader: &'a TableReader,
    decoder: &'a RowPackDecoder,
    cells: &'a [ColumnCells],
    clock: TimeUnit,
    pk_idx: Option<usize>,
    scratch: RowPackDecodeScratch,
    collects: &'a [bool],
    seen: Vec<bool>,
    touched: Vec<usize>,
    freqs: Vec<ColumnFreq>,
    slots: Vec<Slot<'a>>,
    columns: Vec<usize>,
    order: Vec<usize>,
    found: Vec<CellRef<'a>>,
    ticks: Vec<i64>,
    versions: Vec<i64>,
    max_versions_per_node: Option<usize>,
}

impl<'a> TableFold<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        reader: &'a TableReader,
        table: &'a TableSpec,
        decoder: &'a RowPackDecoder,
        gated: &'a GatedTable,
        cells: &'a [ColumnCells],
        clock: TimeUnit,
        collects: &'a [bool],
        max_versions_per_node: Option<usize>,
    ) -> Self {
        let pk_idx = table
            .primary_key
            .as_ref()
            .and_then(|pk| table.columns.iter().position(|c| &c.name == pk));
        let width = table.columns.len();
        let freqs = (0..width)
            .map(|c| {
                let distinct = gated.values.get(c).map_or(0, Vec::len);
                ColumnFreq::for_column(collects[c], distinct)
            })
            .collect();
        let slot = Slot {
            id: NULL_VALUE,
            last: 0,
            cur: NULL_CELL,
            before: NULL_CELL,
            stored: NULL_CELL,
            pairs: Vec::new(),
        };
        Self {
            spec: table,
            reader,
            decoder,
            cells,
            clock,
            pk_idx,
            scratch: RowPackDecodeScratch::default(),
            collects,
            seen: vec![false; width],
            touched: Vec::new(),
            freqs,
            slots: vec![slot; width],
            columns: Vec::new(),
            order: Vec::new(),
            found: Vec::new(),
            ticks: Vec::new(),
            versions: Vec::new(),
            max_versions_per_node,
        }
    }

    fn node(
        &mut self,
        local: u64,
        changes: &[CellChange],
        report: &mut VersionsReport,
        batch: &mut EntryBatch,
    ) -> Result<()> {
        let (spec, reader, decoder, cells) = (self.spec, self.reader, self.decoder, self.cells);
        let (first, pk_idx, clock) = (&changes[0], self.pk_idx, self.clock);
        let node_id = first.node_id;
        let base = reader.edges_for_node(node_id)?.node_data()?;
        let base =
            base.ok_or_else(|| anyhow!("table {} node {node_id} stores no row", spec.name))?;
        let refused = Cell::new(false);
        let mut key = None;
        let mut refuse = |reason, change, detail| -> Result<()> {
            refused.set(true);
            if key.is_none() {
                let text = pk_idx.map(|idx| stored_key(reader, idx, node_id));
                key = Some(text.transpose()?.flatten());
            }
            report.refuse(reason, sample(spec, change, key.clone().flatten(), detail));
            Ok(())
        };
        self.columns.clear();
        for (index, change) in changes.iter().enumerate() {
            let column = change.column_index as usize;
            self.slots[column].last = index;
            if self.columns.contains(&column) {
                continue;
            }
            self.columns.push(column);
            let slot = &mut self.slots[column];
            slot.id = change.old_value;
            slot.pairs.clear();
            match cells[column].get(change.old_value).0 {
                Ok(cell) => slot.cur = cell,
                Err(detail) => {
                    refuse(reasons::UNPARSABLE, change, format!("old_value: {detail}"))?;
                    return Ok(());
                }
            }
        }
        self.order.clone_from(&self.columns);
        self.order.sort_unstable();
        let bools = decoder.row_cells(base, &self.order, &mut self.found)?;
        for (&column, &cell) in self.order.iter().zip(&self.found) {
            self.slots[column].stored = cell;
        }
        let ticks = changes.iter().map(|change| change.tick(clock));
        self.ticks.clear();
        self.ticks.extend(ticks);
        self.versions.clear();
        let (mut start, mut at) = (0, first);
        loop {
            let len = self.length(base.len(), bools);
            if len > MAX_NODE_DATA_LEN {
                let row = if start == 0 {
                    "the create-time row"
                } else {
                    "the row"
                };
                refuse(reasons::ROW_TOO_LONG, at, format!("{row} has {len} bytes"))?;
            }
            let Some(&tick) = self.ticks.get(start) else {
                break;
            };
            let end = start + self.ticks[start..].partition_point(|&t| t == tick);
            let group = &changes[start..end];
            self.observe(group);
            for change in group {
                let slot = &mut self.slots[change.column_index as usize];
                slot.before = slot.cur;
            }
            for change in group {
                let column = change.column_index as usize;
                let (id, current) = (self.slots[column].id, self.slots[column].cur);
                if change.old_value != id && !cells[column].holds(change.old_value, current) {
                    match cells[column].get(change.old_value) {
                        (Err(detail), None) | (Err(_), Some(Err(detail))) => {
                            let detail = format!("old_value: {detail}");
                            refuse(reasons::UNPARSABLE, change, detail)?;
                        }
                        _ => {
                            let mut row = Vec::new();
                            decoder.splice_row(base, &[(column, current)], &mut row)?;
                            let value = crate::truncate_sample(&self.value(&row, column));
                            let detail = format!(
                                "old_value differs from the value before the change, {value}"
                            );
                            refuse(reasons::OLD_VALUE_MISMATCH, change, detail)?;
                        }
                    }
                }
                let slot = &mut self.slots[column];
                slot.id = change.new_value;
                match cells[column].get(change.new_value).0 {
                    Ok(cell) => slot.cur = cell,
                    Err(detail) => {
                        refuse(reasons::UNPARSABLE, change, format!("new_value: {detail}"))?;
                        return Ok(());
                    }
                }
            }
            let mut stored = false;
            for change in group {
                let slot = &mut self.slots[change.column_index as usize];
                let last_group = slot.last < end;
                let after = if last_group { slot.stored } else { slot.cur };
                if slot.before != after {
                    slot.pairs.push((self.versions.len(), slot.before));
                    slot.before = after;
                    stored = true;
                }
            }
            if stored {
                self.versions.push(tick);
            }
            at = &group[group.len() - 1];
            start = end;
        }
        if refused.get() {
            return Ok(());
        }
        let slots = &self.slots;
        let mut columns = self.columns.iter().copied();
        let mismatch = columns.find(|&c| !cells[c].holds(slots[c].id, slots[c].stored));
        if let Some(column) = mismatch {
            let last = &changes[slots[column].last];
            let value = crate::truncate_sample(&self.value(base, column));
            let detail = format!("the stored row has {value}");
            return refuse(reasons::LAST_VALUE_MISMATCH, last, detail);
        }
        if self.versions.is_empty() {
            return Ok(());
        }
        if let Some(limit) = self.max_versions_per_node {
            if self.versions.len() > limit {
                return refuse(
                    reasons::TOO_MANY_VERSIONS_PER_NODE,
                    at,
                    format!(
                        "node has {} versions, exceeding max_versions_per_node={limit}",
                        self.versions.len()
                    ),
                );
            }
        }
        let slots = &self.slots;
        let series: Vec<_> = self
            .order
            .iter()
            .filter(|&&column| !slots[column].pairs.is_empty())
            .map(|&column| (column, &slots[column].pairs[..]))
            .collect();
        batch.push(decoder, local, &self.versions, &series)
    }

    fn length(&self, stored: usize, bools: usize) -> usize {
        let columns = &self.decoder.context().columns;
        let (mut len, mut now) = (stored, bools);
        for &column in &self.order {
            let slot = &self.slots[column];
            len = len + slot.cur.data.len() - slot.stored.data.len();
            if matches!(columns[column].encoding, ColumnEncoding::Bool) {
                now = now + usize::from(slot.cur.tag != 0) - usize::from(slot.stored.tag != 0);
            }
        }
        len + now.div_ceil(8) - bools.div_ceil(8)
    }

    #[inline]
    fn observe(&mut self, group: &[CellChange]) {
        for change in group {
            let column = change.column_index as usize;
            if !self.collects[column] || self.seen[column] {
                continue;
            }
            self.seen[column] = true;
            self.touched.push(column);
            let id = self.slots[column].id;
            if id != NULL_VALUE {
                self.freqs[column].inc(id);
            }
        }
        for column in self.touched.drain(..) {
            self.seen[column] = false;
        }
    }

    fn value(&mut self, row: &[u8], column: usize) -> String {
        match self
            .decoder
            .decode_column_value(row, column, &mut self.scratch)
        {
            Ok(value) => format!("{value:?}"),
            Err(error) => format!("{error:#}"),
        }
    }
}

pub(super) struct RowEncoder<'a> {
    pack: &'a RowPackEncoder,
    access: RowAccess<'static>,
    key_bufs: Vec<Vec<u8>>,
    state: Vec<ArrayRef>,
    tags: Vec<u8>,
    bools: Vec<u8>,
    data: Vec<u8>,
    halves: Vec<f16>,
}

impl<'a> RowEncoder<'a> {
    pub(super) fn new(table: &TableSpec, decoder: &RowPackDecoder, pack: &'a RowPackEncoder) -> Self {
        let hints = crate::build_row_access_hints(table);
        Self {
            pack,
            key_bufs: vec![Vec::new(); hints.len()],
            access: RowAccess::new(hints, RowAccessStats::new(None)).with_clock(decoder.clock()),
            state: vec![text(None); decoder.context().columns.len()],
            tags: Vec::new(),
            bools: Vec::new(),
            data: Vec::new(),
            halves: Vec::new(),
        }
    }

    fn encode(
        &mut self,
        null_columns: &[bool],
        observer: &mut impl ColumnValueObserver,
    ) -> Result<()> {
        self.access.set_cols(&self.state);
        self.access.set_row(0);
        self.tags.clear();
        self.bools.clear();
        self.data.clear();
        self.pack.encode_row_observed(
            &mut self.access,
            &mut self.tags,
            &mut self.bools,
            &mut self.data,
            &mut self.halves,
            &self.key_bufs,
            None,
            Some(null_columns),
            observer,
        )?;
        Ok(())
    }

    fn set(&mut self, column: usize, value: Option<&str>) -> bool {
        let native = value.and_then(|value| self.native(column, value));
        let found = native.is_some();
        self.state[column] = native.unwrap_or_else(|| text(value));
        found
    }

    fn native(&mut self, column: usize, value: &str) -> Option<ArrayRef> {
        match self.pack.context().columns[column].logical_type {
            IngestedType::Timestamp | IngestedType::Date => {
                self.state[column] = text(Some(value));
                self.access.set_cols(&self.state);
                self.access.set_row(0);
                let nanos = self.access.timestamp_in::<Nanoseconds>(column);
                let nanos = nanos.ok().flatten()?;
                Some(Arc::new(TimestampNanosecondArray::from(vec![nanos])))
            }
            IngestedType::Float64Array => float64_list(value),
            _ => None,
        }
    }

    fn cells(
        &mut self,
        decoder: &RowPackDecoder,
        nulls: &mut [bool],
        column: usize,
        value: Option<&str>,
    ) -> Result<(Owned, Option<Owned>)> {
        let native = self.set(column, value);
        let canonical = self.cell(decoder, nulls, column)?;
        if !native {
            return Ok((canonical, None));
        }
        self.state[column] = text(value);
        Ok((canonical, Some(self.cell(decoder, nulls, column)?)))
    }

    pub(super) fn encode_cell_value(
        &mut self,
        decoder: &RowPackDecoder,
        nulls: &mut [bool],
        column: usize,
        col_spec: &ColumnSpec,
        value: &CellValue,
        decimal_meta: Option<(u8, i8)>,
    ) -> Result<Owned> {
        self.state[column] = cell_value_to_array1(value, col_spec, decimal_meta)?;
        self.cell(decoder, nulls, column)
    }

    pub(super) fn observe_cell_value(
        &mut self,
        nulls: &mut [bool],
        column: usize,
        col_spec: &ColumnSpec,
        value: &CellValue,
        decimal_meta: Option<(u8, i8)>,
        local: &mut WorkerColumnVocab,
    ) -> Result<()> {
        let Some(semantic_type) = col_spec.semantic_type else {
            return Ok(());
        };
        let multicat_kind = multicat_input_kind(col_spec);
        self.state[column] = cell_value_to_array1(value, col_spec, decimal_meta)?;
        nulls[column] = false;
        let mut observer = WeightedVocabObserver {
            target_col: column,
            semantic_type,
            multicat_kind,
            freq: 1,
            local,
        };
        let res = self.encode(nulls, &mut observer);
        nulls[column] = true;
        res
    }

    fn cell(
        &mut self,
        decoder: &RowPackDecoder,
        nulls: &mut [bool],
        column: usize,
    ) -> Result<Owned> {
        let mut failures = ParseFailures::default();
        nulls[column] = false;
        let encoded = self.encode(nulls, &mut failures);
        nulls[column] = true;
        if let Err(error) = encoded {
            return Ok(Err(format!("{error:#}")));
        }
        let columns = &self.pack.context().columns;
        let failed = failures.0.first().copied();
        if let Some(idx) = failed.or_else(|| Some(column).filter(|&column| !self.fits(column))) {
            let (name, logical_type) = (&columns[idx].name, columns[idx].logical_type);
            return Ok(Err(format!("{name} does not parse as {logical_type:?}")));
        }
        let row = [&self.tags[..], &self.bools, &self.data].concat();
        let mut cells = Vec::with_capacity(1);
        decoder.row_cells(&row, &[column], &mut cells)?;
        let cell = cells[0];
        Ok(Ok((cell.tag, cell.bit, cell.data.to_vec())))
    }

    fn fits(&self, column: usize) -> bool {
        let access = &self.access;
        let context = &self.pack.context().columns[column];
        let precision = match context.encoding {
            ColumnEncoding::Decimal { precision, .. } => precision as u8,
            _ => 0,
        };
        let in_precision = |v: i256| Decimal256Type::is_valid_decimal_precision(v, precision);
        let fits = match context.logical_type {
            IngestedType::Int8 => access
                .get_int32(column)
                .map(|v| v.map(|v| i8::try_from(v).is_ok())),
            IngestedType::Int16 => access
                .get_int32(column)
                .map(|v| v.map(|v| i16::try_from(v).is_ok())),
            IngestedType::UInt8 => access
                .get_uint32(column)
                .map(|v| v.map(|v| u8::try_from(v).is_ok())),
            IngestedType::UInt16 => access
                .get_uint32(column)
                .map(|v| v.map(|v| u16::try_from(v).is_ok())),
            IngestedType::Decimal128 => access
                .get_decimal128(column)
                .map(|v| v.map(|v| in_precision(i256::from_i128(v)))),
            IngestedType::Decimal256 => access
                .get_decimal256(column)
                .map(|v| v.map(|v| in_precision(i256::from_le_bytes(v)))),
            _ => Ok(None),
        };
        !matches!(fits, Ok(Some(false)))
    }
}

#[derive(Default)]
struct ParseFailures(Vec<usize>);

impl ColumnValueObserver for ParseFailures {
    fn observe_i64(&mut self, _: usize, _: i64) {}
    fn observe_f64(&mut self, _: usize, _: f64) {}
    fn observe_string(&mut self, _: usize, _: &str) {}
    fn observe_timestamp(&mut self, _: usize, _: i64) {}
    fn observe_float_list(&mut self, _: usize, _: &FloatListView) {}
    fn observe_int64_list(&mut self, _: usize, _: &IntListView) {}
    fn observe_string_list(&mut self, _: usize, _: &StringListView) {}
    fn observe_null(&mut self, _: usize) {}
    fn observe_parse_failure(&mut self, col_idx: usize) {
        self.0.push(col_idx);
    }
    fn observe_beyond_clock(&mut self, col_idx: usize) {
        self.0.push(col_idx);
    }
}

fn text(value: Option<&str>) -> ArrayRef {
    Arc::new(StringArray::from(vec![value]))
}

fn float64_list(text: &str) -> Option<ArrayRef> {
    let text = text.trim();
    let inner = text
        .strip_prefix('[')
        .and_then(|text| text.strip_suffix(']'))
        .unwrap_or(text)
        .trim();
    let values: Vec<Option<f64>> = match inner {
        "" => Vec::new(),
        _ => inner
            .split(',')
            .map(|value| value.trim().parse::<f64>().ok().map(Some))
            .collect::<Option<_>>()?,
    };
    let list = ListArray::from_iter_primitive::<Float64Type, _, _>([Some(values)]);
    Some(Arc::new(list))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleanup_restores_versions_old_when_live_versions_missing() {
        let dir = tempfile::tempdir().unwrap();
        let backup = dir.path().join(".versions-old-123").join(VERSIONS_DIR);
        std::fs::create_dir_all(&backup).unwrap();
        std::fs::write(backup.join("manifest.json"), b"{}").unwrap();

        cleanup_stale_version_temp_dirs(dir.path());
        assert!(dir.path().join(VERSIONS_DIR).join("manifest.json").is_file());
        assert!(!dir.path().join(".versions-old-123").exists());
    }

    #[test]
    fn cleanup_deletes_versions_old_when_live_versions_exists() {
        let dir = tempfile::tempdir().unwrap();
        let live = dir.path().join(VERSIONS_DIR);
        std::fs::create_dir_all(&live).unwrap();
        std::fs::write(live.join("manifest.json"), b"{\"live\":true}").unwrap();

        let backup = dir.path().join(".versions-old-456").join(VERSIONS_DIR);
        std::fs::create_dir_all(&backup).unwrap();
        std::fs::write(backup.join("manifest.json"), b"{\"old\":true}").unwrap();

        cleanup_stale_version_temp_dirs(dir.path());
        assert_eq!(
            std::fs::read(live.join("manifest.json")).unwrap(),
            b"{\"live\":true}"
        );
        assert!(!dir.path().join(".versions-old-456").exists());
    }

    #[test]
    fn parse_failures_records_beyond_clock() {
        let mut failures = ParseFailures::default();
        failures.observe_beyond_clock(3);
        assert_eq!(failures.0, vec![3]);
    }
}
