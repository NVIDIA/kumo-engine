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
use diskgraph_core::time::{Nanoseconds, TimeUnit};
use diskgraph_index::edge_versions::{
    write_edge_manifest, EdgeVersionsManifest, RelationEdgeVersionsMeta, EDGE_VERSIONS_DIR,
    EDGE_VERSIONS_FORMAT_VERSION,
};
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_index::versions::{
    write_versions_with_staging, EntryBatch, ShardVersionsInput, TableVersionsInput, VERSIONS_DIR,
};
use diskgraph_rowpack::{
    CellRef, ColumnEncoding, ColumnValueObserver, FloatListView, IngestedType, IntListView,
    RowAccess, RowAccessStats, RowPackDecodeScratch, RowPackDecoder, RowPackEncoder,
    StringListView,
};
use half::f16;
use rayon::prelude::*;
use tempfile::TempDir;

use super::edge_fold;
use super::gate::{read_and_gate_internal, stored_key, NULL_VALUE};
use super::spec::HistorySpec;
use super::{
    reasons, sample, CellChange, GatedHistory, GatedTable, VersionsOptions, VersionsReport,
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
type Owned = std::result::Result<(u8, bool, Vec<u8>), String>;
type Encoded = std::result::Result<(u8, bool, Range<usize>), String>;
type Found<'a> = std::result::Result<CellRef<'a>, &'a str>;

const FOLD_CHUNK_NODES: usize = 1024;
const DENSE_FREQ_LIMIT: usize = 65_536;
const NULL_CELL: CellRef<'static> = CellRef {
    tag: 0,
    bit: false,
    data: &[],
};

pub fn build_versions(index_dir: &Path, spec: &HistorySpec) -> Result<VersionsReport> {
    build_versions_with_options(index_dir, spec, &VersionsOptions::default())
}

pub fn build_versions_with_options(
    index_dir: &Path,
    spec: &HistorySpec,
    options: &VersionsOptions,
) -> Result<VersionsReport> {
    let (
        GatedHistory {
            mut report,
            tables: mut gated_tables,
        },
        config,
        index,
    ) = read_and_gate_internal(index_dir, spec, options)?;
    let clock = index.metadata().timestamp_unit;
    let mut tables = BTreeMap::new();
    let mut vocab = HistoryVocab::new();
    let mut edge_staging: Option<TempDir> = None;
    let mut edge_relations: BTreeMap<String, RelationEdgeVersionsMeta> = BTreeMap::new();

    while let Some((name, gated)) = gated_tables.pop_first() {
        if gated.changes.is_empty() {
            continue;
        }
        let (table, columns, changed) =
            fold_table(&index, &config, &name, &gated, clock, &mut report)?;
        if !columns.is_empty() {
            vocab.insert(name.clone(), columns);
        }
        if options.allow_mutable_fkeys && report.refusals.is_empty() {
            edge_fold::fold_table_edges(
                &index,
                &config,
                &name,
                &gated,
                &changed,
                clock,
                index_dir,
                &mut edge_staging,
                &mut edge_relations,
                &mut report,
            )?;
        }
        tables.insert(name, table);
        drop(gated);
    }

    ensure!(report.refusals.is_empty(), VersionsGateError(report));
    let mut rewritten = add_history_vocab(index_dir, &vocab)?;
    rewritten.extend(add_history_vocab_to_cutoff_files(index_dir, &vocab)?);
    relist_manifest_dir(index_dir, VERSIONS_DIR, &rewritten)?;
    let history_spec = serde_json::to_value(spec)?;
    let build_id = &report.base_index_build_id;
    let vocab = serde_json::to_vec(&vocab)?;
    let edge_manifest = (!edge_relations.is_empty()).then(|| EdgeVersionsManifest {
        format_version: EDGE_VERSIONS_FORMAT_VERSION,
        base_index_build_id: build_id.clone(),
        timestamp_unit: clock,
        relations: edge_relations,
    });
    write_versions_with_staging(
        index_dir,
        build_id,
        clock,
        history_spec,
        &tables,
        &vocab,
        |staging_dir| {
            if let (Some(temp), Some(manifest)) = (edge_staging, edge_manifest) {
                let dst = staging_dir.join(EDGE_VERSIONS_DIR);
                fs::rename(temp.path(), &dst)?;
                let _ = temp.keep();
                write_edge_manifest(&dst, &manifest)?;
            }
            Ok(())
        },
    )?;
    relist_manifest_dir(index_dir, VERSIONS_DIR, &[])?;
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

fn fold_table(
    index: &GraphIndexReader,
    config: &GraphConfig,
    name: &str,
    gated: &GatedTable,
    clock: TimeUnit,
    report: &mut VersionsReport,
) -> Result<(TableVersionsInput, BTreeMap<String, ColumnVocab>, Vec<bool>)> {
    let reader = index
        .table(name)
        .ok_or_else(|| anyhow!("the index has no node table {name}"))?;
    let table = config
        .tables
        .iter()
        .find(|table| table.name == name)
        .ok_or_else(|| anyhow!("the config has no table {name}"))?;
    let decoder = reader
        .node_data_decoder()
        .ok_or_else(|| anyhow!("table {name} stores no rows"))?;
    let (changes, width) = (&gated.changes, table.columns.len());
    let changed = changes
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
    let mut inputs = Vec::new();
    let mut shards: Vec<Nodes> = Vec::new();
    for shard in 0..reader.shard_count() {
        let (min_id, max_id) = reader
            .shard_id_range(shard)
            .ok_or_else(|| anyhow!("table {name} has no shard {shard}"))?;
        if max_id < min_id {
            continue;
        }
        let start = changes.partition_point(|c| c.node_id < min_id);
        let end = changes.partition_point(|c| c.node_id <= max_id);
        if start >= end {
            continue;
        }
        let nodes = changes[start..end].chunk_by(|a, b| a.node_id == b.node_id);
        shards.push(nodes.map(|node| (node[0].node_id - min_id, node)).collect());
        inputs.push(ShardVersionsInput {
            shard,
            nodes: max_id - min_id + 1,
            batches: Vec::new(),
        });
    }
    let chunks: Vec<_> = shards
        .iter()
        .enumerate()
        .flat_map(|(input, nodes)| nodes.chunks(FOLD_CHUNK_NODES).map(move |c| (input, c)))
        .collect();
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
    let values: Vec<(usize, u32)> = (0..width)
        .filter(|&column| changed[column])
        .flat_map(|column| {
            let ids = 0..gated.values[column].len() as u32;
            ids.chain([NULL_VALUE]).map(move |id| (column, id))
        })
        .collect();
    let encoded = values
        .par_iter()
        .map_init(
            || RowEncoder::new(table, decoder).map(|encoder| (encoder, vec![true; width])),
            |encoder, &(column, id)| {
                let (encoder, nulls) = encoder.as_mut().map_err(|error| anyhow!("{error:#}"))?;
                encoder.cells(decoder, nulls, column, gated.text(column as u32, id))
            },
        )
        .collect::<Result<Vec<_>>>()?;
    let mut cells: Vec<ColumnCells> = (0..width).map(|_| ColumnCells::default()).collect();
    for (&(column, _), (canonical, text)) in values.iter().zip(encoded) {
        cells[column].push(canonical, text);
    }

    struct FoldAcc<'a> {
        fold: Option<TableFold<'a>>,
        batches: Vec<(usize, EntryBatch)>,
        report: VersionsReport,
    }

    let (batches, table_report, freqs) = chunks
        .par_iter()
        .fold(
            || {
                Ok(FoldAcc {
                    fold: None,
                    batches: Vec::new(),
                    report: VersionsReport::new(String::new()),
                })
            },
            |acc: Result<FoldAcc<'_>>, &(input, nodes)| {
                let mut acc = acc?;
                let fold = match acc.fold.as_mut() {
                    Some(fold) => fold,
                    None => acc.fold.insert(TableFold::new(
                        &reader, table, decoder, gated, &cells, clock, &collects,
                    )),
                };
                let mut batch = EntryBatch::default();
                for &(local, changes) in nodes {
                    fold.node(local, changes, &mut acc.report, &mut batch)?;
                }
                acc.batches.push((input, batch));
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

    for (input, batch) in batches {
        inputs[input].batches.push(batch);
    }
    report.merge(table_report);

    let mut vocab = BTreeMap::new();
    if counted && report.refusals.is_empty() {
        let mut observed_items = Vec::new();
        for (col, col_freq) in freqs.iter().enumerate() {
            col_freq.push_non_zero(col, &mut observed_items);
        }
        let counts = Arc::new(TableCategoryCounts::new(
            CategoryCountStrategy::Hybrid,
            &stat_sets,
            false,
        ));
        if !observed_items.is_empty() {
            struct WorkerVocabState {
                encoder: RowEncoder,
                nulls: Vec<bool>,
                per_col: Vec<WorkerColumnVocab>,
                scratch: LocalColumnCounts,
            }

            observed_items
                .par_iter()
                .fold(
                    || -> Result<WorkerVocabState> {
                        Ok(WorkerVocabState {
                            encoder: RowEncoder::new(table, decoder)?,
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
        }
        let shared = || anyhow!("the history counts of table {name} are still shared");
        let counts = Arc::try_unwrap(counts).map_err(|_| shared())?;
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
            vocab.insert(column.name.clone(), entry);
        }
    }
    let names = (0..width).filter(|&c| changed[c]);
    let mut changed_columns: Vec<String> = names.map(|c| table.columns[c].name.clone()).collect();
    changed_columns.sort();
    let input = TableVersionsInput {
        changed_columns,
        shards: inputs,
    };
    Ok((input, vocab, changed))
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

const WORKER_VOCAB_FLUSH_THRESHOLD: usize = 4096;

#[derive(Default)]
struct WorkerColumnVocab {
    str_counts: gxhash::HashMap<String, u64>,
    int_counts: gxhash::HashMap<i64, u64>,
}

impl WorkerColumnVocab {
    #[inline]
    fn len(&self) -> usize {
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

    fn flush(&mut self, col_shared: &SharedColumnCounts, scratch: &mut LocalColumnCounts) {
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
}

impl<'a> TableFold<'a> {
    fn new(
        reader: &'a TableReader,
        table: &'a TableSpec,
        decoder: &'a RowPackDecoder,
        gated: &'a GatedTable,
        cells: &'a [ColumnCells],
        clock: TimeUnit,
        collects: &'a [bool],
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

struct RowEncoder {
    pack: RowPackEncoder,
    access: RowAccess<'static>,
    key_bufs: Vec<Vec<u8>>,
    state: Vec<ArrayRef>,
    tags: Vec<u8>,
    bools: Vec<u8>,
    data: Vec<u8>,
    halves: Vec<f16>,
}

impl RowEncoder {
    fn new(table: &TableSpec, decoder: &RowPackDecoder) -> Result<Self> {
        let hints = crate::build_row_access_hints(table);
        Ok(Self {
            pack: RowPackEncoder::new(decoder.context().clone())?,
            key_bufs: vec![Vec::new(); hints.len()],
            access: RowAccess::new(hints, RowAccessStats::new(None)).with_clock(decoder.clock()),
            state: vec![text(None); decoder.context().columns.len()],
            tags: Vec::new(),
            bools: Vec::new(),
            data: Vec::new(),
            halves: Vec::new(),
        })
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
