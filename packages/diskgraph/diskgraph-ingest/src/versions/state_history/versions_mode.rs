// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mode A (`history_mode = "versions"`): streams state-history inputs into per-shard
//! LZ4 spill files, external-sorts by `(node_id, ts_ns, snap_idx, row_order)`, diffs
//! native typed cells, and writes `versions/` sidecars + `versions/_edges/` directly.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use anyhow::{anyhow, ensure, Context, Result};
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_core::time::TimeUnit;
use diskgraph_index::edge_versions::{RelationEdgeVersionsMeta, EDGE_VERSIONS_DIR};
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_index::versions::{
    EntryBatch, ShardVersionsMeta, ShardVersionsWriter, TableVersionsMeta,
};
use diskgraph_rowpack::{
    CellRef, ColumnEncoding, RowPackDecodeScratch, RowPackDecoder, RowPackEncoder, ValueRef,
};
use rayon::prelude::*;

use super::super::audit::cell_text;
use super::super::edge_fold::{FkShardFoldResult, ShardFkStreamWriter, TableEdgeFoldState};
use super::super::event_table::{
    load_or_external_sort, make_sample, merge_refusals, record_refusal, Pass2IoBudget,
};
use super::super::event_types::{floor_ticks, CellValue};
use super::super::fold::{RowEncoder, WorkerColumnVocab, WORKER_VOCAB_FLUSH_THRESHOLD};
use super::super::gate::{stored_key, table_sample, PreparedStateTarget};
use super::super::roles::{column_roles_with_fkeys, ColumnRoles};
use super::super::{
    changed_at_text, reasons, RefusalGroup, TableCounts, VersionsOptions, VersionsReport,
};
use super::diff::{validate_and_diff_entity, EntityTimelineResult};
use super::prepare::{
    decode_base_cell_value, prepare_state_input, spill_state_row_groups, PreparedStateInput,
};
use super::{
    log_scd2_warnings, StateShardRec, TimelineKind, STATE_SHARD_BUF_CAP_MAX,
    STATE_SHARD_BUF_CAP_MIN, VERSIONS_FLUSH_NODES,
};
use crate::col_stats::{
    CategoryCountStrategy, ColumnVocab, HistoryVocab, LocalColumnCounts, StatSet,
    TableCategoryCounts,
};
use crate::consts::MAX_NODE_DATA_LEN;
use crate::graph_config::{GraphConfig, IngestedType, SemanticType, TableSpec};

type IneligibleFkRefusals = HashMap<usize, Vec<(&'static str, String, String)>>;

struct StateShardOutcome {
    shard: usize,
    counts: TableCounts,
    meta: Option<ShardVersionsMeta>,
    fk_results: Vec<FkShardFoldResult>,
    refusals: BTreeMap<String, RefusalGroup>,
    changed_cols: Vec<bool>,
    dup_starts: u64,
    overlaps: u64,
}

/// Lazily creates a [`ShardVersionsWriter`] only when a shard actually emits versioned nodes,
/// leaving no orphan files or empty directories for unmutated shards.
struct LazyShardWriter<'a> {
    staging_dir: Option<&'a Path>,
    table_name: &'a str,
    src_shard: usize,
    shard_len: u64,
    writer: Option<ShardVersionsWriter>,
    entry_batch: EntryBatch,
    batch_nodes: usize,
    written_nodes: u64,
}

impl<'a> LazyShardWriter<'a> {
    fn new(
        staging_dir: Option<&'a Path>,
        table_name: &'a str,
        src_shard: usize,
        shard_len: u64,
    ) -> Self {
        Self {
            staging_dir,
            table_name,
            src_shard,
            shard_len,
            writer: None,
            entry_batch: EntryBatch::default(),
            batch_nodes: 0,
            written_nodes: 0,
        }
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.batch_nodes == 0 {
            return Ok(());
        }
        let writer = match self.writer.as_mut() {
            Some(w) => w,
            None => self.writer.insert(ShardVersionsWriter::create(
                self.staging_dir
                    .expect("staging_dir exists when no refusals"),
                self.table_name,
                self.src_shard,
                self.shard_len,
            )?),
        };
        writer.push_batch(&self.entry_batch)?;
        self.entry_batch = EntryBatch::default();
        self.batch_nodes = 0;
        Ok(())
    }

    fn push_node(
        &mut self,
        decoder: &RowPackDecoder,
        local: u64,
        version_ticks: &[i64],
        series: &[(usize, &[(usize, CellRef<'_>)])],
    ) -> Result<()> {
        self.entry_batch
            .push(decoder, local, version_ticks, series)?;
        self.written_nodes += 1;
        self.batch_nodes += 1;
        if self.batch_nodes >= VERSIONS_FLUSH_NODES {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn abort(&mut self) {
        self.writer = None;
        self.batch_nodes = 0;
    }

    fn finish(mut self) -> Result<Option<ShardVersionsMeta>> {
        self.flush_batch()?;
        match self.writer {
            Some(w) if self.written_nodes > 0 => Ok(Some(w.finish()?)),
            _ => Ok(None),
        }
    }
}

fn run_versions_pass1(
    table: &TableSpec,
    target: &PreparedStateTarget,
    decoder: &RowPackDecoder,
    prepared: &PreparedStateInput,
    spill_dir: &Path,
    mem_budget_bytes: usize,
    report: &mut VersionsReport,
) -> Result<Vec<(usize, PathBuf)>> {
    let reader = &target.reader;
    let num_shards = reader.shard_count();
    let workers = crate::effective_parallelism().clamp(1, 64);
    let buf_cap = (mem_budget_bytes / (2 * workers * num_shards).max(1))
        .clamp(STATE_SHARD_BUF_CAP_MIN, STATE_SHARD_BUF_CAP_MAX);

    let mut table_hints = crate::build_row_access_hints(table);
    for (c, hint) in table_hints.iter_mut().enumerate() {
        if hint.decimal_scale.is_none() {
            if let ColumnEncoding::Decimal { scale, .. } = decoder.context().columns[c].encoding {
                hint.decimal_scale = Some(scale);
            }
        }
    }
    let cand_hints: Vec<_> = prepared
        .cand_col_indices
        .iter()
        .map(|&c| table_hints[c].clone())
        .collect();
    let pk_spec = &table.columns[target.pk_idx];
    let name = &target.name;

    let shard_paths = spill_state_row_groups(
        table,
        target.pk_idx,
        &table_hints[target.pk_idx],
        &cand_hints,
        prepared,
        spill_dir,
        "shard",
        num_shards,
        buf_cap,
        report,
        |ext, access, row, staging, refusals| {
            let idx_key = crate::mapping::to_index_key(&ext.key);
            let Some(node_id) = reader.node_id_from_pk(&idx_key)? else {
                let kt = cell_text(access.array(0)?, row);
                record_refusal(
                    refusals,
                    reasons::NEW_ROW,
                    make_sample(
                        name,
                        Some(&pk_spec.name),
                        kt,
                        None,
                        "no base row has this key".into(),
                    ),
                );
                return Ok(None);
            };
            let (src_shard, _) = reader
                .shard_for_node(node_id)
                .ok_or_else(|| anyhow!("node {node_id} out of shard range for table {name}"))?;
            StateShardRec::write_parts_bin(
                &mut staging[src_shard],
                node_id,
                ext.ts_ns,
                ext.end_ts_ns,
                ext.snap_idx,
                ext.row_order,
                ext.values,
            )?;
            Ok(Some(src_shard))
        },
    )?;

    Ok(shard_paths
        .into_iter()
        .enumerate()
        .filter_map(|(s, p)| p.map(|path| (s, path)))
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn setup_mutable_fk_state<'a>(
    index: &'a GraphIndexReader,
    config: &'a GraphConfig,
    table: &TableSpec,
    name: &str,
    cand_mask: &[bool],
    roles: &ColumnRoles,
    clock: TimeUnit,
    index_dir: &Path,
    staging_dir: Option<&Path>,
    mem_budget_bytes: usize,
    enabled: bool,
    fold_report: &mut VersionsReport,
) -> Result<(Option<TableEdgeFoldState<'a>>, IneligibleFkRefusals)> {
    let mut ineligible: IneligibleFkRefusals = HashMap::new();
    if !enabled {
        return Ok((None, ineligible));
    }

    let mut eligible_fk_mask = vec![false; table.columns.len()];
    for fk in &table.fkeys {
        let Some(col_idx) = table.columns.iter().position(|c| c.name == fk.src_column) else {
            continue;
        };
        if !cand_mask[col_idx] || roles.contains_key(fk.src_column.as_str()) {
            continue;
        }
        let rejection =
            if let Some(dst_table) = config.tables.iter().find(|t| t.name == fk.dst_table) {
                if let Some(dst_reader) = index.table(&fk.dst_table) {
                    let dst_pk_name = dst_table.primary_key.as_deref().unwrap_or("id");
                    if let Some(dst_pk_idx) =
                        dst_table.columns.iter().position(|c| c.name == dst_pk_name)
                    {
                        let dst_pk_col = &dst_table.columns[dst_pk_idx];
                        if dst_reader.pk_map().is_none() {
                            Some((
                                reasons::NO_PK_MAP,
                                dst_table.name.clone(),
                                format!("{} has no primary-key map", dst_table.name),
                            ))
                        } else if matches!(
                            dst_pk_col.ingested_dtype,
                            IngestedType::Float32 | IngestedType::Float64
                        ) {
                            Some((
                                reasons::FLOAT_PK,
                                dst_table.name.clone(),
                                format!(
                                    "primary key {} is {:?}",
                                    dst_pk_col.name, dst_pk_col.ingested_dtype
                                ),
                            ))
                        } else {
                            None
                        }
                    } else {
                        Some((
                            reasons::NO_PK_MAP,
                            dst_table.name.clone(),
                            format!("{} has no primary key column {dst_pk_name}", dst_table.name),
                        ))
                    }
                } else {
                    Some((
                        reasons::UNKNOWN_TABLE,
                        fk.dst_table.clone(),
                        format!("the index has no node table {}", fk.dst_table),
                    ))
                }
            } else {
                Some((
                    reasons::UNKNOWN_TABLE,
                    fk.dst_table.clone(),
                    format!("the config has no destination table {}", fk.dst_table),
                ))
            };

        if let Some(entry) = rejection {
            ineligible.entry(col_idx).or_default().push(entry);
            eligible_fk_mask[col_idx] = false;
        } else if !ineligible.contains_key(&col_idx) {
            eligible_fk_mask[col_idx] = true;
        }
    }

    let table_edges = if eligible_fk_mask.iter().any(|&x| x) {
        let edges_root = staging_dir
            .expect("staging_dir exists when no Pass 1 refusals occurred")
            .join(EDGE_VERSIONS_DIR);
        TableEdgeFoldState::new(
            index,
            config,
            name,
            &eligible_fk_mask,
            clock,
            index_dir,
            edges_root,
            mem_budget_bytes,
            fold_report,
        )?
    } else {
        None
    };

    Ok((table_edges, ineligible))
}

struct ShardFoldContext<'a> {
    table: &'a TableSpec,
    name: &'a str,
    pk_idx: usize,
    reader: &'a TableReader,
    decoder: &'a RowPackDecoder,
    shared_pack: &'a RowPackEncoder,
    kind: TimelineKind,
    cand_col_indices: &'a [usize],
    roles: &'a ColumnRoles,
    clock: TimeUnit,
    create_idx: Option<usize>,
    decimal_metas: &'a [Option<(u8, i8)>],
    collects: &'a [bool],
    category_counts: Option<&'a TableCategoryCounts>,
    ineligible_fk_refusals: &'a IneligibleFkRefusals,
    table_edges: Option<&'a TableEdgeFoldState<'a>>,
    staging_dir: Option<&'a Path>,
    max_versions_per_node: Option<usize>,
    skip_outputs: bool,
}

#[allow(clippy::too_many_arguments)]
fn encode_and_emit_node(
    ctx: &ShardFoldContext<'_>,
    node_id: u64,
    local: u64,
    base_bytes: &[u8],
    res: &EntityTimelineResult,
    key_display: &dyn Fn() -> Option<String>,
    encoder: &mut RowEncoder,
    nulls: &mut [bool],
    per_col_vocab: &mut [WorkerColumnVocab],
    vocab_scratch: &mut LocalColumnCounts,
    writer: &mut LazyShardWriter<'_>,
    fk_writer: &mut Option<ShardFkStreamWriter<'_>>,
    changed_cols: &mut [bool],
    refusals: &mut BTreeMap<String, RefusalGroup>,
) -> Result<u64> {
    // Collapse transitions onto index-clock ticks: `(m, old_v_idx, new_v_idx)`.
    let mut by_tick: BTreeMap<i64, Vec<(usize, usize, usize)>> = BTreeMap::new();
    for (v_idx, tick, changed_m) in &res.transitions {
        let slot = by_tick.entry(*tick).or_default();
        for &m in changed_m {
            if let Some(existing) = slot.iter_mut().find(|(em, _, _)| *em == m) {
                existing.2 = *v_idx;
            } else {
                slot.push((m, *v_idx - 1, *v_idx));
            }
        }
    }

    let mut mutated_m_order: Vec<usize> = Vec::new();
    for items in by_tick.values() {
        for &(m, _, _) in items {
            if !mutated_m_order.contains(&m) {
                mutated_m_order.push(m);
            }
        }
    }
    mutated_m_order.sort_unstable_by_key(|&m| ctx.cand_col_indices[m]);

    // Lazily refuse if an ineligible FK destination actually mutated.
    if !ctx.ineligible_fk_refusals.is_empty() {
        let mut bad_fk = false;
        for &m in &mutated_m_order {
            if let Some(fk_errs) = ctx.ineligible_fk_refusals.get(&ctx.cand_col_indices[m]) {
                for (reason, dst_name, detail) in fk_errs {
                    record_refusal(refusals, reason, table_sample(dst_name, detail.clone()));
                }
                bad_fk = true;
            }
        }
        if bad_fk {
            return Ok(0);
        }
    }

    let mutated_col_indices: Vec<usize> = mutated_m_order
        .iter()
        .map(|&m| ctx.cand_col_indices[m])
        .collect();
    let mut found_base_cells = Vec::with_capacity(mutated_col_indices.len());
    let base_bools =
        ctx.decoder
            .row_cells(base_bytes, &mutated_col_indices, &mut found_base_cells)?;

    let mut encoded_arena: Vec<(u8, bool, Vec<u8>)> = Vec::new();
    let mut col_pairs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); mutated_m_order.len()];
    let mut version_ticks: Vec<i64> = Vec::with_capacity(by_tick.len());

    let mut cur_len_delta: isize = 0;
    let mut cur_bool_delta: isize = 0;
    let mut cur_cell_lens: Vec<(usize, u8)> = found_base_cells
        .iter()
        .map(|c| (c.data.len(), c.tag))
        .collect();
    let mut cur_arena_ids: Vec<usize> = Vec::with_capacity(mutated_m_order.len());

    let update_row_len = |col_idx: usize,
                          pos: usize,
                          new_len: usize,
                          new_tag: u8,
                          len_d: &mut isize,
                          bool_d: &mut isize,
                          lens: &mut [(usize, u8)]| {
        *len_d += new_len as isize - lens[pos].0 as isize;
        if matches!(
            ctx.decoder.context().columns[col_idx].encoding,
            ColumnEncoding::Bool
        ) {
            *bool_d += isize::from(new_tag != 0) - isize::from(lens[pos].1 != 0);
        }
        lens[pos] = (new_len, new_tag);
    };

    // Encode initial (v0) state for each mutated column.
    for (pos, &m) in mutated_m_order.iter().enumerate() {
        let col_idx = ctx.cand_col_indices[m];
        match encoder.encode_cell_value(
            ctx.decoder,
            nulls,
            col_idx,
            &ctx.table.columns[col_idx],
            &res.versions[0].values[m],
            ctx.decimal_metas[col_idx],
        )? {
            Ok(cell) => {
                update_row_len(
                    col_idx,
                    pos,
                    cell.2.len(),
                    cell.0,
                    &mut cur_len_delta,
                    &mut cur_bool_delta,
                    &mut cur_cell_lens,
                );
                cur_arena_ids.push(encoded_arena.len());
                encoded_arena.push(cell);
            }
            Err(detail) => {
                record_refusal(
                    refusals,
                    reasons::UNPARSABLE,
                    make_sample(
                        ctx.name,
                        Some(&ctx.table.columns[col_idx].name),
                        key_display(),
                        Some(changed_at_text(res.versions[0].ts_ns)),
                        detail,
                    ),
                );
                return Ok(0);
            }
        }
    }

    let check_row_len = |len_delta: isize, bool_delta: isize| -> usize {
        let now_bools = (base_bools as isize + bool_delta).max(0) as usize;
        let total = base_bytes.len() as isize + len_delta + now_bools.div_ceil(8) as isize
            - base_bools.div_ceil(8) as isize;
        total.max(0) as usize
    };
    let v0_len = check_row_len(cur_len_delta, cur_bool_delta);
    if v0_len > MAX_NODE_DATA_LEN {
        record_refusal(
            refusals,
            reasons::ROW_TOO_LONG,
            make_sample(
                ctx.name,
                None,
                key_display(),
                Some(changed_at_text(res.versions[0].ts_ns)),
                format!("the create-time row has {v0_len} bytes"),
            ),
        );
        return Ok(0);
    }

    let mut last_tick_for_col: Vec<i64> = vec![i64::MIN; mutated_m_order.len()];
    for (&tick, items) in &by_tick {
        for &(m, _, _) in items {
            let pos = mutated_m_order
                .iter()
                .position(|&x| x == m)
                .expect("m in mutated_m_order");
            last_tick_for_col[pos] = tick;
        }
    }

    let mut fk_transitions: Vec<(usize, Vec<(i64, &CellValue)>)> = ctx
        .table_edges
        .map(|edges| {
            mutated_m_order
                .iter()
                .copied()
                .filter(|&m| edges.has_fk_col(ctx.cand_col_indices[m]))
                .map(|m| (m, Vec::new()))
                .collect()
        })
        .unwrap_or_default();

    for (&tick, items) in &by_tick {
        let ver_idx = version_ticks.len();
        let mut stored_any = false;
        for &(m, old_v_idx, new_v_idx) in items {
            let pos = mutated_m_order
                .iter()
                .position(|&x| x == m)
                .expect("m in mutated_m_order");
            let col_idx = ctx.cand_col_indices[m];

            if ctx.collects[col_idx] {
                if let Some(col_shared) = ctx
                    .category_counts
                    .and_then(|c| c.columns[col_idx].as_deref())
                {
                    if !col_shared.is_aborted() {
                        let old_val = &res.versions[old_v_idx].values[m];
                        if !matches!(old_val, CellValue::Null) {
                            encoder.observe_cell_value(
                                nulls,
                                col_idx,
                                &ctx.table.columns[col_idx],
                                old_val,
                                ctx.decimal_metas[col_idx],
                                &mut per_col_vocab[col_idx],
                            )?;
                            if per_col_vocab[col_idx].len() >= WORKER_VOCAB_FLUSH_THRESHOLD {
                                per_col_vocab[col_idx].flush(col_shared, vocab_scratch);
                            }
                        }
                    }
                }
            }

            if let Some((_, trans)) = fk_transitions.iter_mut().find(|(fm, _)| *fm == m) {
                trans.push((tick, &res.versions[new_v_idx].values[m]));
            }

            let after_cell = if tick == last_tick_for_col[pos] {
                None
            } else {
                match encoder.encode_cell_value(
                    ctx.decoder,
                    nulls,
                    col_idx,
                    &ctx.table.columns[col_idx],
                    &res.versions[new_v_idx].values[m],
                    ctx.decimal_metas[col_idx],
                )? {
                    Ok(cell) => Some(cell),
                    Err(detail) => {
                        record_refusal(
                            refusals,
                            reasons::UNPARSABLE,
                            make_sample(
                                ctx.name,
                                Some(&ctx.table.columns[col_idx].name),
                                key_display(),
                                Some(changed_at_text(res.versions[new_v_idx].ts_ns)),
                                detail,
                            ),
                        );
                        return Ok(0);
                    }
                }
            };

            let before_id = cur_arena_ids[pos];
            let (bt, bb, bd) = &encoded_arena[before_id];
            let before_ref = CellRef {
                tag: *bt,
                bit: *bb,
                data: bd.as_slice(),
            };
            let after_differs = match &after_cell {
                Some((t, b, d)) => {
                    before_ref.tag != *t || before_ref.bit != *b || before_ref.data != d.as_slice()
                }
                None => before_ref != found_base_cells[pos],
            };
            if after_differs {
                col_pairs[pos].push((ver_idx, before_id));
                stored_any = true;
            }

            let (new_len, new_tag) = match after_cell {
                Some(cell) => {
                    let (l, t) = (cell.2.len(), cell.0);
                    cur_arena_ids[pos] = encoded_arena.len();
                    encoded_arena.push(cell);
                    (l, t)
                }
                None => (found_base_cells[pos].data.len(), found_base_cells[pos].tag),
            };
            update_row_len(
                col_idx,
                pos,
                new_len,
                new_tag,
                &mut cur_len_delta,
                &mut cur_bool_delta,
                &mut cur_cell_lens,
            );
        }

        let row_len = check_row_len(cur_len_delta, cur_bool_delta);
        if row_len > MAX_NODE_DATA_LEN {
            record_refusal(
                refusals,
                reasons::ROW_TOO_LONG,
                make_sample(
                    ctx.name,
                    None,
                    key_display(),
                    None,
                    format!("the row has {row_len} bytes"),
                ),
            );
            return Ok(0);
        }
        if stored_any {
            version_ticks.push(tick);
            if let Some(limit) = ctx.max_versions_per_node {
                if version_ticks.len() > limit {
                    record_refusal(
                        refusals,
                        reasons::TOO_MANY_VERSIONS_PER_NODE,
                        make_sample(
                            ctx.name,
                            None,
                            key_display(),
                            None,
                            format!(
                                "node exceeds max_versions_per_node={limit} (at least {} versions)",
                                version_ticks.len()
                            ),
                        ),
                    );
                    return Ok(0);
                }
            }
        }
    }

    if version_ticks.is_empty() {
        return Ok(0);
    }
    if !refusals.is_empty() {
        writer.abort();
        *fk_writer = None;
        return Ok(0);
    }

    let emitted_changes: u64 = col_pairs.iter().map(|p| p.len() as u64).sum();
    for (pos, &m) in mutated_m_order.iter().enumerate() {
        if !col_pairs[pos].is_empty() {
            changed_cols[ctx.cand_col_indices[m]] = true;
        }
    }
    if !ctx.skip_outputs {
        let built_pairs: Vec<(usize, Vec<(usize, CellRef<'_>)>)> = mutated_m_order
            .iter()
            .enumerate()
            .filter(|(pos, _)| !col_pairs[*pos].is_empty())
            .map(|(pos, &m)| {
                let pairs = col_pairs[pos]
                    .iter()
                    .map(|&(vi, aid)| {
                        let (t, b, d) = &encoded_arena[aid];
                        (
                            vi,
                            CellRef {
                                tag: *t,
                                bit: *b,
                                data: d.as_slice(),
                            },
                        )
                    })
                    .collect();
                (ctx.cand_col_indices[m], pairs)
            })
            .collect();
        if !built_pairs.is_empty() {
            let series: Vec<(usize, &[(usize, CellRef<'_>)])> = built_pairs
                .iter()
                .map(|(c, p)| (*c, p.as_slice()))
                .collect();
            writer.push_node(ctx.decoder, local, &version_ticks, &series)?;
        }
    }

    if let Some(fkw) = fk_writer.as_mut() {
        for (m, trans) in &fk_transitions {
            if !trans.is_empty() {
                fkw.push_node(
                    node_id,
                    local,
                    ctx.cand_col_indices[*m],
                    &res.versions[0].values[*m],
                    trans,
                )?;
            }
        }
    }
    Ok(emitted_changes)
}

fn fold_state_shard(
    ctx: &ShardFoldContext<'_>,
    src_shard: usize,
    spill_path: PathBuf,
    per_shard_budget: usize,
    spill_dir: &Path,
    run_seq: &AtomicU64,
    io_budget: Pass2IoBudget,
) -> Result<StateShardOutcome> {
    let (min_id, max_id) = ctx
        .reader
        .shard_id_range(src_shard)
        .ok_or_else(|| anyhow!("table {} has no shard {src_shard}", ctx.name))?;
    ensure!(
        max_id >= min_id,
        "table {} shard {src_shard} has empty id range {min_id}..={max_id}",
        ctx.name
    );

    let (mut stream, _) = load_or_external_sort::<StateShardRec>(
        Some(spill_path),
        per_shard_budget,
        spill_dir,
        "state",
        src_shard,
        run_seq,
        ctx.clock,
        io_budget,
    )?;

    let width = ctx.table.columns.len();
    let mut refusals = BTreeMap::new();
    let mut counts = TableCounts::default();
    let mut changed_cols = vec![false; width];
    let mut dup_starts = 0u64;
    let mut overlaps = 0u64;

    let mut writer =
        LazyShardWriter::new(ctx.staging_dir, ctx.name, src_shard, max_id - min_id + 1);
    let mut fk_writer = if !ctx.skip_outputs {
        ctx.table_edges
            .map(|edges| edges.begin_src_shard_stream(src_shard, min_id, max_id))
            .transpose()?
    } else {
        None
    };

    let mut encoder = RowEncoder::new(ctx.table, ctx.decoder, ctx.shared_pack);
    let mut nulls = vec![true; width];
    let mut decode_scratch = RowPackDecodeScratch::default();
    let mut base_values: Vec<CellValue> = Vec::with_capacity(ctx.cand_col_indices.len());
    let mut per_col_vocab: Vec<WorkerColumnVocab> =
        (0..width).map(|_| WorkerColumnVocab::default()).collect();
    let mut vocab_scratch = LocalColumnCounts::default();

    while let Some(first) = stream.next()? {
        let node_id = first.node_id;
        let local = node_id - min_id;
        let mut raw_versions = vec![first.into_version()];
        while stream.peek()?.is_some_and(|p| p.node_id == node_id) {
            raw_versions.push(stream.next()?.expect("peeked record").into_version());
        }

        let key_display = || stored_key(ctx.reader, ctx.pk_idx, node_id).ok().flatten();
        let view = ctx.reader.edges_for_node(node_id)?;
        let Some(base_bytes) = view.node_data()?.filter(|b| !b.is_empty()) else {
            record_refusal(
                &mut refusals,
                reasons::EMPTY_BASE_ROW,
                make_sample(
                    ctx.name,
                    None,
                    key_display(),
                    None,
                    "base row is empty".into(),
                ),
            );
            continue;
        };

        base_values.clear();
        for &col_idx in ctx.cand_col_indices {
            base_values.push(decode_base_cell_value(
                ctx.decoder,
                base_bytes,
                col_idx,
                ctx.clock,
                &mut decode_scratch,
            )?);
        }
        let create_tick = if let Some(ci) = ctx.create_idx {
            match ctx
                .decoder
                .decode_column_value(base_bytes, ci, &mut decode_scratch)?
            {
                ValueRef::Timestamp(ticks) => Some(ticks),
                ValueRef::Date(days) => {
                    floor_ticks(i128::from(days) * 86_400_000_000_000, ctx.clock)
                }
                _ => None,
            }
        } else {
            None
        };

        let Some(res) = validate_and_diff_entity(
            ctx.kind,
            ctx.name,
            ctx.cand_col_indices,
            ctx.table,
            ctx.roles,
            ctx.clock,
            create_tick,
            None,
            &key_display,
            &base_values,
            raw_versions,
            &mut refusals,
        ) else {
            continue;
        };
        dup_starts += res.dup_starts;
        overlaps += res.overlaps;
        if res.transitions.is_empty() {
            continue;
        }

        let emitted_changes = encode_and_emit_node(
            ctx,
            node_id,
            local,
            base_bytes,
            &res,
            &key_display,
            &mut encoder,
            &mut nulls,
            &mut per_col_vocab,
            &mut vocab_scratch,
            &mut writer,
            &mut fk_writer,
            &mut changed_cols,
            &mut refusals,
        )?;
        if emitted_changes > 0 {
            counts.changes += emitted_changes;
            counts.nodes += 1;
        }
    }

    if refusals.is_empty() {
        if let Some(counts_shared) = ctx.category_counts {
            for (col_idx, local_vocab) in per_col_vocab.iter_mut().enumerate() {
                if let Some(col_shared) = counts_shared.columns[col_idx].as_deref() {
                    local_vocab.flush(col_shared, &mut vocab_scratch);
                }
            }
        }
    }

    let (meta, fk_results) = if ctx.skip_outputs || !refusals.is_empty() {
        drop(writer);
        drop(fk_writer);
        (None, Vec::new())
    } else {
        let meta = writer.finish()?;
        let fk_results = fk_writer
            .map(|w| w.finish())
            .transpose()?
            .unwrap_or_default();
        (meta, fk_results)
    };

    Ok(StateShardOutcome {
        shard: src_shard,
        counts,
        meta,
        fk_results,
        refusals,
        changed_cols,
        dup_starts,
        overlaps,
    })
}

#[allow(clippy::too_many_arguments)]
fn finalize_versions_outputs(
    table: &TableSpec,
    name: &str,
    actually_changed: &[bool],
    category_counts: Option<Arc<TableCategoryCounts>>,
    table_edges: Option<TableEdgeFoldState<'_>>,
    mut shard_metas: Vec<ShardVersionsMeta>,
    table_metas: &mut BTreeMap<String, TableVersionsMeta>,
    vocab: &mut HistoryVocab,
    edge_relations: &mut BTreeMap<String, RelationEdgeVersionsMeta>,
    fold_report: &VersionsReport,
) -> Result<()> {
    if let Some(counts) = category_counts {
        let shared = || anyhow!("the history counts of table {name} are still shared");
        let counts = Arc::try_unwrap(counts).map_err(|_| shared())?;
        let mut table_vocab = BTreeMap::new();
        for ((col_idx, column), col_counts) in table.columns.iter().enumerate().zip(counts.columns)
        {
            if !actually_changed[col_idx] {
                continue;
            }
            let (Some(col_counts), Some(semantic_type)) = (col_counts, column.semantic_type) else {
                continue;
            };
            let published = Arc::try_unwrap(col_counts)
                .map_err(|_| shared())?
                .into_sorted_counts();
            let capped = published.capped || published.counts.is_none();
            table_vocab.insert(
                column.name.clone(),
                ColumnVocab {
                    semantic_type,
                    ingested_dtype: column.ingested_dtype.clone(),
                    capped,
                    counts: published.counts.filter(|_| !capped).unwrap_or_default(),
                },
            );
        }
        if !table_vocab.is_empty() {
            vocab.insert(name.to_string(), table_vocab);
        }
    }
    if let Some(edges) = table_edges {
        edges.finish(edge_relations)?;
    }
    if fold_report.refusals.is_empty() && !shard_metas.is_empty() {
        shard_metas.sort_by_key(|m| m.shard);
        let mut changed_columns: Vec<String> = (0..table.columns.len())
            .filter(|&c| actually_changed[c])
            .map(|c| table.columns[c].name.clone())
            .collect();
        changed_columns.sort();
        table_metas.insert(
            name.to_string(),
            TableVersionsMeta {
                changed_columns,
                shards: shard_metas,
            },
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::versions) fn build_state_table_versions(
    index: &GraphIndexReader,
    config: &GraphConfig,
    metadata: &DatasetMetadata,
    target: &PreparedStateTarget,
    clock: TimeUnit,
    index_dir: &Path,
    staging_dir: Option<&Path>,
    options: &VersionsOptions,
    mem_budget_bytes: usize,
    max_concurrent_shards: usize,
    table_metas: &mut BTreeMap<String, TableVersionsMeta>,
    vocab: &mut HistoryVocab,
    edge_relations: &mut BTreeMap<String, RelationEdgeVersionsMeta>,
    report: &mut VersionsReport,
    fold_report: &mut VersionsReport,
) -> Result<()> {
    let table = &config.tables[target.table_idx];
    let name = &target.name;
    let decoder = target
        .reader
        .node_data_decoder()
        .ok_or_else(|| anyhow!("table {name} stores no rows"))?;
    let width = table.columns.len();
    let roles = column_roles_with_fkeys(config, metadata, table, options.allow_mutable_fkeys)?;

    let Some(prepared) = prepare_state_input(table, target.pk_idx, &target.history, report)? else {
        return Ok(());
    };
    if prepared.tasks.is_empty() {
        report.tables.insert(name.clone(), TableCounts::default());
        return Ok(());
    }

    let spill_dir = tempfile::Builder::new()
        .prefix(".versions-state-spill-")
        .tempdir_in(index_dir)
        .context("create state-history spill dir")?;

    let non_empty_shards = run_versions_pass1(
        table,
        target,
        decoder,
        &prepared,
        spill_dir.path(),
        mem_budget_bytes,
        report,
    )?;
    let pass1_had_refusals = !report.refusals.is_empty();
    if non_empty_shards.is_empty() {
        report.tables.insert(name.clone(), TableCounts::default());
        return Ok(());
    }

    let mut cand_mask = vec![false; width];
    for &c in &prepared.cand_col_indices {
        cand_mask[c] = true;
    }
    let vocab_types = [
        SemanticType::Categorical,
        SemanticType::Id,
        SemanticType::Multicategorical,
    ];
    let stat_sets: Vec<StatSet> = table
        .columns
        .iter()
        .enumerate()
        .map(|(c, col)| match col.semantic_type {
            Some(stype) if cand_mask[c] && vocab_types.contains(&stype) => Some(stype).into(),
            _ => StatSet::default(),
        })
        .collect();
    let collects: Vec<bool> = stat_sets.iter().map(|&s| s != StatSet::default()).collect();
    let category_counts = (collects.iter().any(|&c| c) && !pass1_had_refusals).then(|| {
        Arc::new(TableCategoryCounts::new(
            CategoryCountStrategy::Hybrid,
            &stat_sets,
            false,
        ))
    });

    let fk_enabled =
        options.allow_mutable_fkeys && !pass1_had_refusals && fold_report.refusals.is_empty();
    let (mut table_edges, ineligible_fk_refusals) = setup_mutable_fk_state(
        index,
        config,
        table,
        name,
        &cand_mask,
        &roles,
        clock,
        index_dir,
        staging_dir,
        mem_budget_bytes,
        fk_enabled,
        fold_report,
    )?;

    let shared_pack = RowPackEncoder::new_for_columns(decoder.context().clone(), Some(&cand_mask))?;
    let decimal_metas: Vec<Option<(u8, i8)>> = (0..width)
        .map(|c| match decoder.context().columns[c].encoding {
            ColumnEncoding::Decimal {
                precision, scale, ..
            } => Some((precision as u8, scale as i8)),
            _ => table.columns[c]
                .precision
                .map(|p| (p as u8, table.columns[c].scale.unwrap_or(0) as i8)),
        })
        .collect();
    let create_idx = table
        .create_time
        .as_ref()
        .and_then(|t| table.columns.iter().position(|c| &c.name == t));

    let shard_workers = max_concurrent_shards.clamp(1, non_empty_shards.len());
    let per_shard_budget = (mem_budget_bytes / shard_workers).max(256 * 1024);
    let io_budget = Pass2IoBudget::from_budget(per_shard_budget, shard_workers);
    let run_seq = AtomicU64::new(0);

    let mut table_counts = TableCounts::default();
    let mut shard_metas = Vec::new();
    let mut actually_changed = vec![false; width];
    let mut total_dup_starts = 0u64;
    let mut total_overlaps = 0u64;
    let mut shard_iter = non_empty_shards.into_iter();

    loop {
        let batch: Vec<(usize, PathBuf)> = shard_iter.by_ref().take(shard_workers).collect();
        if batch.is_empty() {
            break;
        }
        let ctx = ShardFoldContext {
            table,
            name,
            pk_idx: target.pk_idx,
            reader: &target.reader,
            decoder,
            shared_pack: &shared_pack,
            kind: prepared.kind,
            cand_col_indices: &prepared.cand_col_indices,
            roles: &roles,
            clock,
            create_idx,
            decimal_metas: &decimal_metas,
            collects: &collects,
            category_counts: category_counts.as_deref(),
            ineligible_fk_refusals: &ineligible_fk_refusals,
            table_edges: table_edges.as_ref(),
            staging_dir,
            max_versions_per_node: options.max_versions_per_node,
            skip_outputs: !report.refusals.is_empty() || !fold_report.refusals.is_empty(),
        };
        let outcomes: Vec<StateShardOutcome> = batch
            .into_par_iter()
            .map(|(src_shard, spill_path)| {
                fold_state_shard(
                    &ctx,
                    src_shard,
                    spill_path,
                    per_shard_budget,
                    spill_dir.path(),
                    &run_seq,
                    io_budget,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        for outcome in outcomes {
            table_counts.changes += outcome.counts.changes;
            table_counts.nodes += outcome.counts.nodes;
            total_dup_starts += outcome.dup_starts;
            total_overlaps += outcome.overlaps;
            for (a, b) in actually_changed.iter_mut().zip(outcome.changed_cols) {
                *a |= b;
            }
            merge_refusals(fold_report, outcome.refusals);
            if let Some(meta) = outcome.meta {
                shard_metas.push(meta);
            }
            if let Some(edges) = table_edges.as_mut() {
                edges.record_shard_results(outcome.shard, outcome.fk_results);
            }
        }
    }

    log_scd2_warnings(name, total_dup_starts, total_overlaps);
    report.tables.insert(name.clone(), table_counts);

    if report.refusals.is_empty() && fold_report.refusals.is_empty() {
        finalize_versions_outputs(
            table,
            name,
            &actually_changed,
            category_counts,
            table_edges,
            shard_metas,
            table_metas,
            vocab,
            edge_relations,
            fold_report,
        )?;
    }
    Ok(())
}
