// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, ensure, Context, Result};
use arrow_array::{ArrayRef, StringArray};
use diskgraph_core::metadata::{
    EdgeRelationMetadata, EdgeSortKeyMetadata, EdgeSortKeyTimestampKind, EdgeSortKeyWeightKind,
};
use diskgraph_core::time::{convert_trunc, TimeUnit};
use diskgraph_index::edge_versions::{
    relation_shard_dir, EdgeVersionDirection, ForwardEdgeEntry, ForwardShardWriter,
    RelationEdgeVersionsMeta, ReverseEdgeEntry, ReverseEdgeInterval, ReverseShardWriter,
    ShardEdgeVersionsMeta, NULL_DST,
};
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_rowpack::{
    RowAccess, RowAccessStats, RowPackDecodeScratch, RowPackDecoder, ValueRef,
};
use fasteval::{eval_compiled_ref, Evaler};
use lz4_flex::frame::{FrameDecoder, FrameEncoder};
use num_bigint::BigInt;
use num_traits::ToPrimitive;
use parking_lot::Mutex;
use rayon::prelude::*;
use tempfile::TempDir;

use super::event_types::{cell_value_to_array1, CellValue};
use super::gate::{table_sample, GatedTable, NULL_VALUE};
use super::{
    max_concurrent_shards_for_budget, reasons, CellChange, MultiFrameDecoder, VersionsReport,
};
use crate::graph_config::{GraphConfig, IngestedType, TableSpec};
use crate::{
    encode_timestamp_value, encode_weight_value, weight_width_bits, TimestampEncodingKind,
    TimestampEncodingSpec, WeightEncodingKind, WeightEncodingSpec, WeightExprRuntime,
};

const PK_RESOLVE_CHUNK: usize = 4096;
const LOCAL_FLUSH_THRESHOLD_BYTES: usize = 1024 * 1024;
const SPILL_WRITE_BUF_BYTES: usize = 32 * 1024;

#[derive(Clone, Copy)]
struct ReversePartitionRecord {
    dst_local: u64,
    interval: ReverseEdgeInterval,
}

pub(super) struct FkShardFoldResult {
    fk_idx: usize,
    fwd_meta: Option<ShardEdgeVersionsMeta>,
    mutated_bits: Vec<u64>,
}

struct FkEdgeFoldState<'a> {
    fk_col_idx: usize,
    src_decimal_meta: Option<(u8, i8)>,
    dst_table: &'a TableSpec,
    dst_pk_idx: usize,
    dst_reader: Arc<TableReader>,
    fwd_name: String,
    fwd_meta: &'a EdgeRelationMetadata,
    fwd_has_sort_key: bool,
    rev_name: String,
    rev_info: Option<(&'a EdgeRelationMetadata, usize)>,
    rev_has_sort_key: bool,
    rev_sort_meta: Option<&'a EdgeSortKeyMetadata>,
    collector: Option<ReverseBucketCollector>,
    local_flush_threshold: usize,
    fwd_shards: Vec<ShardEdgeVersionsMeta>,
    mutated_src_bits: Vec<Vec<u64>>,
}

pub(super) struct TableEdgeFoldState<'a> {
    src_table: &'a TableSpec,
    src_reader: Arc<TableReader>,
    edges_root: PathBuf,
    clock: TimeUnit,
    mem_budget_bytes: usize,
    fks: Vec<FkEdgeFoldState<'a>>,
}

impl<'a> TableEdgeFoldState<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        index: &'a GraphIndexReader,
        config: &'a GraphConfig,
        table_name: &str,
        changed: &[bool],
        clock: TimeUnit,
        index_dir: &Path,
        edges_root: PathBuf,
        mem_budget_bytes: usize,
        report: &mut VersionsReport,
    ) -> Result<Option<Self>> {
        let src_table = config
            .tables
            .iter()
            .find(|t| t.name == table_name)
            .ok_or_else(|| anyhow!("the config has no table {table_name}"))?;
        let src_reader = index
            .table(table_name)
            .ok_or_else(|| anyhow!("the index has no node table {table_name}"))?;

        let rev_fk_count = src_table
            .fkeys
            .iter()
            .filter(|fk| {
                fk.bidirectional
                    && src_table
                        .columns
                        .iter()
                        .position(|c| c.name == fk.src_column)
                        .is_some_and(|idx| changed[idx])
            })
            .count()
            .max(1);
        let rev_budget = ((mem_budget_bytes / 2).max(1) / rev_fk_count).max(1);
        let min_flush = (4 * 1024).min(rev_budget);
        let local_flush_threshold = (rev_budget / 4).clamp(min_flush, LOCAL_FLUSH_THRESHOLD_BYTES);

        let mut fks = Vec::new();
        let mut any_refused = false;
        for fk in &src_table.fkeys {
            let Some(fk_col_idx) = src_table
                .columns
                .iter()
                .position(|c| c.name == fk.src_column)
            else {
                continue;
            };
            if !changed[fk_col_idx] {
                continue;
            }
            let dst_table = config
                .tables
                .iter()
                .find(|t| t.name == fk.dst_table)
                .ok_or_else(|| anyhow!("the config has no destination table {}", fk.dst_table))?;
            let Some(dst_reader) = index.table(&fk.dst_table) else {
                report.refuse(
                    reasons::UNKNOWN_TABLE,
                    table_sample(
                        &fk.dst_table,
                        format!("the index has no node table {}", fk.dst_table),
                    ),
                );
                any_refused = true;
                continue;
            };
            let dst_pk_name = dst_table.primary_key.as_deref().unwrap_or("id");
            let Some(dst_pk_idx) = dst_table.columns.iter().position(|c| c.name == dst_pk_name)
            else {
                report.refuse(
                    reasons::NO_PK_MAP,
                    table_sample(
                        &dst_table.name,
                        format!("{} has no primary key column {dst_pk_name}", dst_table.name),
                    ),
                );
                any_refused = true;
                continue;
            };
            if dst_reader.pk_map().is_none() {
                report.refuse(
                    reasons::NO_PK_MAP,
                    table_sample(
                        &dst_table.name,
                        format!("{} has no primary-key map", dst_table.name),
                    ),
                );
                any_refused = true;
                continue;
            }
            let dst_pk_col = &dst_table.columns[dst_pk_idx];
            if matches!(
                dst_pk_col.ingested_dtype,
                IngestedType::Float32 | IngestedType::Float64
            ) {
                report.refuse(
                    reasons::FLOAT_PK,
                    table_sample(
                        &dst_table.name,
                        format!(
                            "primary key {} is {:?}",
                            dst_pk_col.name, dst_pk_col.ingested_dtype
                        ),
                    ),
                );
                any_refused = true;
                continue;
            }
            if any_refused {
                continue;
            }

            let fwd_name = format!(
                "{}_{}_to_{}_{}",
                src_table.name, fk.src_column, fk.dst_table, dst_pk_name
            );
            let fwd_meta = index
                .metadata()
                .edge_relations
                .iter()
                .find(|r| r.name == fwd_name)
                .ok_or_else(|| anyhow!("the index has no edge relation {fwd_name}"))?;
            let fwd_has_sort_key = fwd_meta.dest_sort_key_bits.is_some();

            let rev_name = format!("{fwd_name}_reverse");
            let rev_info = if fk.bidirectional {
                match index
                    .metadata()
                    .edge_relations
                    .iter()
                    .find(|r| r.name == rev_name)
                {
                    Some(rev_meta) => {
                        let rev_rel_idx = dst_reader
                            .relations()
                            .iter()
                            .position(|r| r.name == rev_name)
                            .ok_or_else(|| {
                                anyhow!(
                                    "destination table {} has no reverse relation {rev_name}",
                                    dst_table.name
                                )
                            })?;
                        Some((rev_meta, rev_rel_idx))
                    }
                    None => None,
                }
            } else {
                None
            };

            let rev_has_sort_key = rev_info
                .as_ref()
                .is_some_and(|(m, _)| m.dest_sort_key_bits.is_some());
            let rev_sort_meta = rev_info.and_then(|(m, _)| m.dest_sort_key.as_ref());
            let collector = rev_info.map(|_| {
                ReverseBucketCollector::new_with_budget(
                    dst_reader.shard_count(),
                    rev_has_sort_key,
                    index_dir,
                    rev_budget,
                    local_flush_threshold,
                )
            });

            let src_decimal_meta = src_reader
                .node_data_decoder()
                .and_then(|dec| dec.context().columns.get(fk_col_idx))
                .and_then(|c| match c.encoding {
                    diskgraph_rowpack::ColumnEncoding::Decimal {
                        precision, scale, ..
                    } => Some((precision as u8, scale as i8)),
                    _ => None,
                })
                .or_else(|| {
                    let col = &src_table.columns[fk_col_idx];
                    col.precision.map(|p| (p as u8, col.scale.unwrap_or(0) as i8))
                });

            fks.push(FkEdgeFoldState {
                fk_col_idx,
                src_decimal_meta,
                dst_table,
                dst_pk_idx,
                dst_reader,
                fwd_name,
                fwd_meta,
                fwd_has_sort_key,
                rev_name,
                rev_info,
                rev_has_sort_key,
                rev_sort_meta,
                collector,
                local_flush_threshold,
                fwd_shards: Vec::new(),
                mutated_src_bits: vec![Vec::new(); src_reader.shard_count()],
            });
        }

        if any_refused {
            return Ok(None);
        }

        Ok(Some(Self {
            src_table,
            src_reader,
            edges_root,
            clock,
            mem_budget_bytes,
            fks,
        }))
    }

    pub(super) fn fold_src_shard(
        &self,
        src_shard: usize,
        min_id: u64,
        max_id: u64,
        shard_gated: &GatedTable,
        shard_changed: &[bool],
    ) -> Result<Vec<FkShardFoldResult>> {
        if self.fks.is_empty() {
            return Ok(Vec::new());
        }
        let nodes = max_id - min_id + 1;
        let src_decoder = self.src_reader.node_data_decoder();
        let mut results = Vec::new();

        for (fk_idx, fk) in self.fks.iter().enumerate() {
            if !shard_changed[fk.fk_col_idx] {
                continue;
            }
            let resolved = resolve_fk_values(
                &shard_gated.values[fk.fk_col_idx],
                fk.dst_table,
                fk.dst_pk_idx,
                &fk.dst_reader,
                fk.fwd_meta,
                self.clock,
            )?;

            let mut rev_eval = NodeSortKeyEvaluator::optional(
                fk.rev_sort_meta,
                self.src_table,
                src_decoder,
                self.clock,
            )?;
            let mut mutated_bits = if fk.collector.is_some() {
                vec![0u64; (nodes as usize).div_ceil(64)]
            } else {
                Vec::new()
            };
            let dst_shard_count = fk.dst_reader.shard_count();
            let mut local_buckets: Vec<Vec<ReversePartitionRecord>> = if fk.collector.is_some() {
                (0..dst_shard_count).map(|_| Vec::new()).collect()
            } else {
                Vec::new()
            };
            let mut local_bytes = 0usize;
            let mut writer: Option<ForwardShardWriter> = None;
            let mut fk_changes: Vec<&CellChange> = Vec::new();
            let fk_col_u32 = fk.fk_col_idx as u32;
            let mut entry = ForwardEdgeEntry {
                local: 0,
                times: Vec::new(),
                dsts: Vec::new(),
                sort_keys: Vec::new(),
            };

            for node_changes in shard_gated.changes.chunk_by(|a, b| a.node_id == b.node_id) {
                fk_changes.clear();
                fk_changes.extend(
                    node_changes
                        .iter()
                        .filter(|c| c.column_index == fk_col_u32),
                );
                if fk_changes.is_empty() {
                    continue;
                }

                entry.times.clear();
                entry.dsts.clear();
                entry.sort_keys.clear();

                let (dst_0, sk_0) = resolve_value(&resolved, fk_changes[0].old_value);
                entry.times.push(i64::MIN);
                entry.dsts.push(dst_0);
                if fk.fwd_has_sort_key {
                    entry.sort_keys.push(sk_0);
                }

                let mut g = 0usize;
                while g < fk_changes.len() {
                    let tick = fk_changes[g].tick(self.clock);
                    let mut g_end = g + 1;
                    while g_end < fk_changes.len() && fk_changes[g_end].tick(self.clock) == tick {
                        g_end += 1;
                    }
                    let (dst_k, sk_k) = resolve_value(&resolved, fk_changes[g_end - 1].new_value);
                    if dst_k != *entry.dsts.last().expect("initial state present") {
                        entry.times.push(tick);
                        entry.dsts.push(dst_k);
                        if fk.fwd_has_sort_key {
                            entry.sort_keys.push(sk_k);
                        }
                    }
                    g = g_end;
                }

                // Net no-op across all ticks: resolved destination never changed,
                // so base CSR is already exact at every cutoff.
                if entry.times.len() <= 1 {
                    continue;
                }

                let src_global = node_changes[0].node_id;
                let local = src_global - min_id;
                entry.local = local;

                let w = match writer.as_mut() {
                    Some(w) => w,
                    None => {
                        let dir = relation_shard_dir(&self.edges_root, &fk.fwd_name, src_shard);
                        writer.insert(ForwardShardWriter::create(
                            &dir,
                            src_shard,
                            nodes,
                            fk.fwd_has_sort_key,
                        )?)
                    }
                };
                w.push(&entry)?;

                if let Some(col) = fk.collector.as_ref() {
                    mutated_bits[(local / 64) as usize] |= 1u64 << (local % 64);
                    let rev_sk = match rev_eval.as_mut() {
                        Some(eval) => {
                            eval.eval_node(&self.src_reader, &self.src_table.name, src_global)?
                        }
                        None => 0,
                    };
                    let n = entry.times.len();
                    for k in 0..n {
                        let dst_k = entry.dsts[k];
                        if dst_k == NULL_DST {
                            continue;
                        }
                        let t_start = entry.times[k];
                        let t_end = if k + 1 < n {
                            entry.times[k + 1]
                        } else {
                            i64::MAX
                        };
                        let (dst_shard, dst_local) =
                            fk.dst_reader.shard_for_node(dst_k).ok_or_else(|| {
                                anyhow!(
                                    "destination node {dst_k} out of range for table {}",
                                    fk.dst_table.name
                                )
                            })?;
                        local_buckets[dst_shard].push(ReversePartitionRecord {
                            dst_local,
                            interval: ReverseEdgeInterval {
                                src_id: src_global,
                                t_start,
                                t_end,
                                sort_key: rev_sk,
                            },
                        });
                        local_bytes += size_of::<ReversePartitionRecord>();
                    }
                    if local_bytes >= fk.local_flush_threshold {
                        col.flush_local(&mut local_buckets)?;
                        local_bytes = 0;
                    }
                }
            }

            if let Some(col) = fk.collector.as_ref() {
                if local_bytes > 0 {
                    col.flush_local(&mut local_buckets)?;
                }
            }

            let fwd_meta = match writer {
                Some(w) => Some(w.finish()?),
                None => None,
            };
            results.push(FkShardFoldResult {
                fk_idx,
                fwd_meta,
                mutated_bits,
            });
        }
        Ok(results)
    }

    pub(super) fn has_fk_col(&self, col_idx: usize) -> bool {
        self.fks.iter().any(|fk| fk.fk_col_idx == col_idx)
    }

    pub(super) fn begin_src_shard_stream(
        &self,
        src_shard: usize,
        min_id: u64,
        max_id: u64,
    ) -> Result<ShardFkStreamWriter<'_>> {
        let nodes = max_id - min_id + 1;
        let src_decoder = self.src_reader.node_data_decoder();
        let mut states = Vec::with_capacity(self.fks.len());
        for (fk_idx, fk) in self.fks.iter().enumerate() {
            let dst_pk_hint = crate::build_row_access_hints(fk.dst_table).swap_remove(fk.dst_pk_idx);
            let dst_decoder = fk.dst_reader.node_data_decoder();
            let dst_access =
                RowAccess::new(vec![dst_pk_hint], RowAccessStats::new(None)).with_clock(self.clock);
            let fwd_eval = NodeSortKeyEvaluator::optional(
                fk.fwd_meta.dest_sort_key.as_ref(),
                fk.dst_table,
                dst_decoder,
                self.clock,
            )?;
            let rev_eval = NodeSortKeyEvaluator::optional(
                fk.rev_sort_meta,
                self.src_table,
                src_decoder,
                self.clock,
            )?;
            let mutated_bits = if fk.collector.is_some() {
                vec![0u64; (nodes as usize).div_ceil(64)]
            } else {
                Vec::new()
            };
            let local_buckets = if fk.collector.is_some() {
                (0..fk.dst_reader.shard_count())
                    .map(|_| Vec::new())
                    .collect()
            } else {
                Vec::new()
            };
            states.push(FkStreamState {
                fk_idx,
                fk,
                dst_access,
                buf: Vec::new(),
                fwd_eval,
                rev_eval,
                mutated_bits,
                local_buckets,
                local_bytes: 0,
                writer: None,
            });
        }
        Ok(ShardFkStreamWriter {
            src_table: self.src_table,
            src_reader: &self.src_reader,
            edges_root: &self.edges_root,
            src_shard,
            nodes,
            states,
        })
    }

    pub(super) fn record_shard_results(
        &mut self,
        src_shard: usize,
        results: Vec<FkShardFoldResult>,
    ) {
        for res in results {
            let fk = &mut self.fks[res.fk_idx];
            if let Some(meta) = res.fwd_meta {
                fk.fwd_shards.push(meta);
            }
            fk.mutated_src_bits[src_shard] = res.mutated_bits;
        }
    }

    pub(super) fn finish(
        self,
        edge_relations: &mut BTreeMap<String, RelationEdgeVersionsMeta>,
    ) -> Result<()> {
        let src_reader = &self.src_reader;
        let edges_root = &self.edges_root;
        let batch_size = max_concurrent_shards_for_budget(self.mem_budget_bytes);

        for mut fk in self.fks {
            if fk.fwd_shards.is_empty() {
                continue;
            }
            fk.fwd_shards.sort_by_key(|s| s.shard);
            edge_relations.insert(
                fk.fwd_name,
                RelationEdgeVersionsMeta {
                    direction: EdgeVersionDirection::Forward,
                    src_type: fk.fwd_meta.src_type.clone(),
                    dst_type: fk.fwd_meta.dst_type.clone(),
                    has_sort_key: fk.fwd_has_sort_key,
                    shards: fk.fwd_shards,
                },
            );

            if let (Some((rev_meta, rev_rel_idx)), Some(collector)) = (fk.rev_info, fk.collector) {
                let (buckets, _spill_dir) = collector.finish_writing()?;
                let dst_reader = &fk.dst_reader;
                let rev_name = fk.rev_name;
                let rev_has_sort_key = fk.rev_has_sort_key;
                let mutated_src_bits = &fk.mutated_src_bits;

                let process_shard =
                    |dst_shard: usize,
                     bucket: ReverseBucket|
                     -> Result<Option<ShardEdgeVersionsMeta>> {
                        if bucket.is_empty() {
                            return Ok(None);
                        }
                        let Some((dst_min_id, dst_max_id)) = dst_reader.shard_id_range(dst_shard)
                        else {
                            return Ok(None);
                        };
                        if dst_max_id < dst_min_id {
                            return Ok(None);
                        }
                        let dst_nodes = dst_max_id - dst_min_id + 1;
                        let mut records = bucket.into_records(rev_has_sort_key)?;
                        if records.is_empty() {
                            return Ok(None);
                        }
                        records.sort_unstable_by_key(|r| r.dst_local);

                        let dir = relation_shard_dir(edges_root, &rev_name, dst_shard);
                        let mut writer = ReverseShardWriter::create(
                            &dir,
                            dst_shard,
                            dst_nodes,
                            rev_has_sort_key,
                        )?;
                        let mut entry = ReverseEdgeEntry {
                            local: 0,
                            open: Vec::new(),
                            closed: Vec::new(),
                        };

                        for group in records.chunk_by(|a, b| a.dst_local == b.dst_local) {
                            let dst_local = group[0].dst_local;
                            let dst_global = dst_min_id + dst_local;
                            entry.local = dst_local;
                            entry.open.clear();
                            entry.closed.clear();

                            let view = dst_reader.edges_for_node(dst_global)?;
                            let segments = view.relation_segments()?;
                            let seg = &segments[rev_rel_idx];
                            let entry_bytes = seg.layout.entry_bytes;
                            let dst_bits = seg.layout.dst_bits as usize;
                            let dst_mask = seg.layout.dst_mask;
                            let sk_mask = seg.layout.dest_sort_key_mask.unwrap_or(0);
                            for chunk in seg.data.chunks_exact(entry_bytes) {
                                let mut buf = [0u8; 16];
                                buf[..entry_bytes].copy_from_slice(chunk);
                                let raw = u128::from_le_bytes(buf);
                                let src_id = (raw as u64) & dst_mask;
                                if is_mutated_src(src_id, src_reader, mutated_src_bits) {
                                    continue;
                                }
                                let sk = if rev_has_sort_key {
                                    ((raw >> dst_bits) as u64) & sk_mask
                                } else {
                                    0
                                };
                                entry.open.push(ReverseEdgeInterval {
                                    src_id,
                                    t_start: i64::MIN,
                                    t_end: i64::MAX,
                                    sort_key: sk,
                                });
                            }

                            for rec in group {
                                if rec.interval.t_end == i64::MAX {
                                    entry.open.push(rec.interval);
                                } else {
                                    entry.closed.push(rec.interval);
                                }
                            }

                            sort_reverse_intervals(&mut entry.open, rev_has_sort_key);
                            sort_reverse_intervals(&mut entry.closed, rev_has_sort_key);

                            writer.push(&entry)?;
                        }

                        Ok(Some(writer.finish()?))
                    };

                let mut rev_shards: Vec<ShardEdgeVersionsMeta> = Vec::new();
                let mut non_empty = buckets
                    .into_iter()
                    .enumerate()
                    .filter(|(_, bucket)| !bucket.is_empty());
                loop {
                    let batch: Vec<(usize, ReverseBucket)> =
                        non_empty.by_ref().take(batch_size).collect();
                    if batch.is_empty() {
                        break;
                    }
                    let batch_shards: Vec<Option<ShardEdgeVersionsMeta>> = batch
                        .into_par_iter()
                        .map(|(dst_shard, bucket)| process_shard(dst_shard, bucket))
                        .collect::<Result<Vec<_>>>()?;
                    rev_shards.extend(batch_shards.into_iter().flatten());
                }

                if !rev_shards.is_empty() {
                    rev_shards.sort_by_key(|s| s.shard);
                    edge_relations.insert(
                        rev_name,
                        RelationEdgeVersionsMeta {
                            direction: EdgeVersionDirection::Reverse,
                            src_type: rev_meta.src_type.clone(),
                            dst_type: rev_meta.dst_type.clone(),
                            has_sort_key: rev_has_sort_key,
                            shards: rev_shards,
                        },
                    );
                }
            }
        }
        Ok(())
    }
}

struct FkStreamState<'a> {
    fk_idx: usize,
    fk: &'a FkEdgeFoldState<'a>,
    dst_access: RowAccess<'static>,
    buf: Vec<u8>,
    fwd_eval: Option<NodeSortKeyEvaluator<'a>>,
    rev_eval: Option<NodeSortKeyEvaluator<'a>>,
    mutated_bits: Vec<u64>,
    local_buckets: Vec<Vec<ReversePartitionRecord>>,
    local_bytes: usize,
    writer: Option<ForwardShardWriter>,
}

impl<'a> FkStreamState<'a> {
    fn resolve_cell(
        &mut self,
        src_col: &crate::graph_config::ColumnSpec,
        val: &CellValue,
        decimal_meta: Option<(u8, i8)>,
    ) -> Result<(u64, u64)> {
        if matches!(val, CellValue::Null) {
            return Ok((NULL_DST, 0));
        }
        let array = cell_value_to_array1(val, src_col, decimal_meta)?;
        let cols = [array];
        self.dst_access.set_cols(&cols);
        self.dst_access.set_row(0);
        let dst_pk_col = &self.fk.dst_table.columns[self.fk.dst_pk_idx];
        let dst_id = if crate::key_from_access_into_buf(
            &mut self.dst_access,
            0,
            dst_pk_col,
            &dst_pk_col.ingested_dtype,
            &mut self.buf,
        )
        .is_ok()
        {
            match crate::read_key_from_buf_for_type(
                &mut self.buf.as_slice(),
                &dst_pk_col.ingested_dtype,
            ) {
                Ok(key) => {
                    let idx_key = crate::mapping::to_index_key(&key);
                    self.fk
                        .dst_reader
                        .node_id_from_pk(&idx_key)?
                        .unwrap_or(NULL_DST)
                }
                Err(_) => NULL_DST,
            }
        } else {
            NULL_DST
        };
        let sk = if dst_id != NULL_DST {
            match self.fwd_eval.as_mut() {
                Some(eval) => {
                    eval.eval_node(&self.fk.dst_reader, &self.fk.dst_table.name, dst_id)?
                }
                None => 0,
            }
        } else {
            0
        };
        Ok((dst_id, sk))
    }
}

pub(super) struct ShardFkStreamWriter<'a> {
    src_table: &'a TableSpec,
    src_reader: &'a TableReader,
    edges_root: &'a Path,
    src_shard: usize,
    nodes: u64,
    states: Vec<FkStreamState<'a>>,
}

impl<'a> ShardFkStreamWriter<'a> {
    pub(super) fn push_node(
        &mut self,
        src_global: u64,
        local: u64,
        fk_col_idx: usize,
        initial: &CellValue,
        transitions: &[(i64, &CellValue)],
    ) -> Result<()> {
        if transitions.is_empty() {
            return Ok(());
        }
        let src_col = &self.src_table.columns[fk_col_idx];
        for state in self
            .states
            .iter_mut()
            .filter(|s| s.fk.fk_col_idx == fk_col_idx)
        {
            let mut entry = ForwardEdgeEntry {
                local,
                times: Vec::with_capacity(transitions.len() + 1),
                dsts: Vec::with_capacity(transitions.len() + 1),
                sort_keys: Vec::new(),
            };
            let decimal_meta = state.fk.src_decimal_meta;
            let (dst_0, sk_0) = state.resolve_cell(src_col, initial, decimal_meta)?;
            entry.times.push(i64::MIN);
            entry.dsts.push(dst_0);
            if state.fk.fwd_has_sort_key {
                entry.sort_keys.push(sk_0);
            }

            let mut g = 0usize;
            while g < transitions.len() {
                let tick = transitions[g].0;
                let mut g_end = g + 1;
                while g_end < transitions.len() && transitions[g_end].0 == tick {
                    g_end += 1;
                }
                let (dst_k, sk_k) =
                    state.resolve_cell(src_col, transitions[g_end - 1].1, decimal_meta)?;
                if dst_k != *entry.dsts.last().expect("initial state present") {
                    entry.times.push(tick);
                    entry.dsts.push(dst_k);
                    if state.fk.fwd_has_sort_key {
                        entry.sort_keys.push(sk_k);
                    }
                }
                g = g_end;
            }
            if entry.times.len() <= 1 {
                continue;
            }

            let w = match state.writer.as_mut() {
                Some(w) => w,
                None => {
                    let dir =
                        relation_shard_dir(self.edges_root, &state.fk.fwd_name, self.src_shard);
                    state.writer.insert(ForwardShardWriter::create(
                        &dir,
                        self.src_shard,
                        self.nodes,
                        state.fk.fwd_has_sort_key,
                    )?)
                }
            };
            w.push(&entry)?;

            if let Some(col) = state.fk.collector.as_ref() {
                state.mutated_bits[(local / 64) as usize] |= 1u64 << (local % 64);
                let rev_sk = match state.rev_eval.as_mut() {
                    Some(eval) => {
                        eval.eval_node(self.src_reader, &self.src_table.name, src_global)?
                    }
                    None => 0,
                };
                let n = entry.times.len();
                for k in 0..n {
                    let dst_k = entry.dsts[k];
                    if dst_k == NULL_DST {
                        continue;
                    }
                    let t_start = entry.times[k];
                    let t_end = if k + 1 < n {
                        entry.times[k + 1]
                    } else {
                        i64::MAX
                    };
                    let (dst_shard, dst_local) =
                        state.fk.dst_reader.shard_for_node(dst_k).ok_or_else(|| {
                            anyhow!(
                                "destination node {dst_k} out of range for table {}",
                                state.fk.dst_table.name
                            )
                        })?;
                    state.local_buckets[dst_shard].push(ReversePartitionRecord {
                        dst_local,
                        interval: ReverseEdgeInterval {
                            src_id: src_global,
                            t_start,
                            t_end,
                            sort_key: rev_sk,
                        },
                    });
                    state.local_bytes += size_of::<ReversePartitionRecord>();
                }
                if state.local_bytes >= state.fk.local_flush_threshold {
                    col.flush_local(&mut state.local_buckets)?;
                    state.local_bytes = 0;
                }
            }
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<Vec<FkShardFoldResult>> {
        let mut results = Vec::with_capacity(self.states.len());
        for mut state in self.states {
            if let Some(col) = state.fk.collector.as_ref() {
                if state.local_bytes > 0 {
                    col.flush_local(&mut state.local_buckets)?;
                }
            }
            let fwd_meta = match state.writer {
                Some(w) => Some(w.finish()?),
                None => None,
            };
            results.push(FkShardFoldResult {
                fk_idx: state.fk_idx,
                fwd_meta,
                mutated_bits: state.mutated_bits,
            });
        }
        Ok(results)
    }
}

fn sort_reverse_intervals(intervals: &mut [ReverseEdgeInterval], has_sort_key: bool) {
    if has_sort_key {
        intervals
            .sort_unstable_by_key(|e| (Reverse(e.sort_key), Reverse(e.t_start), e.src_id));
    } else {
        intervals.sort_unstable_by_key(|e| (Reverse(e.t_start), e.src_id));
    }
}

#[inline]
fn resolve_value(resolved: &[(u64, u64)], id: u32) -> (u64, u64) {
    if id == NULL_VALUE {
        (NULL_DST, 0)
    } else {
        resolved[id as usize]
    }
}

#[inline]
fn is_mutated_src(src_id: u64, src_reader: &TableReader, mutated_src_bits: &[Vec<u64>]) -> bool {
    let Some((shard, local)) = src_reader.shard_for_node(src_id) else {
        return false;
    };
    let bits = &mutated_src_bits[shard];
    let word_idx = (local / 64) as usize;
    word_idx < bits.len() && ((bits[word_idx] >> (local % 64)) & 1 != 0)
}

fn resolve_fk_values(
    distinct: &[Box<str>],
    dst_table: &TableSpec,
    dst_pk_idx: usize,
    dst_reader: &TableReader,
    fwd_meta: &EdgeRelationMetadata,
    clock: TimeUnit,
) -> Result<Vec<(u64, u64)>> {
    if distinct.is_empty() {
        return Ok(Vec::new());
    }
    let dst_pk_col = &dst_table.columns[dst_pk_idx];
    let dst_pk_hint = crate::build_row_access_hints(dst_table).swap_remove(dst_pk_idx);
    let dst_decoder = dst_reader.node_data_decoder();
    let fwd_sort_meta = fwd_meta.dest_sort_key.as_ref();

    let chunks: Vec<&[Box<str>]> = distinct.chunks(PK_RESOLVE_CHUNK).collect();
    let chunk_results: Vec<Vec<(u64, u64)>> = chunks
        .par_iter()
        .map_init(
            || -> Result<(RowAccess<'static>, Vec<u8>, Option<NodeSortKeyEvaluator>)> {
                let access =
                    RowAccess::new(vec![dst_pk_hint.clone()], RowAccessStats::new(None))
                        .with_clock(clock);
                let eval = NodeSortKeyEvaluator::optional(fwd_sort_meta, dst_table, dst_decoder, clock)?;
                Ok((access, Vec::new(), eval))
            },
            |state, chunk| {
                let (access, buf, eval) = match state {
                    Ok(state) => state,
                    Err(err) => return Err(anyhow!("{err:#}")),
                };
                let array: ArrayRef = Arc::new(StringArray::from_iter_values(
                    chunk.iter().map(|s| s.as_ref()),
                ));
                let cols = [array];
                access.set_cols(&cols);

                let mut out = Vec::with_capacity(chunk.len());
                for row in 0..chunk.len() {
                    access.set_row(row);
                    let dst_id = if crate::key_from_access_into_buf(
                        access,
                        0,
                        dst_pk_col,
                        &dst_pk_col.ingested_dtype,
                        buf,
                    )
                    .is_ok()
                    {
                        match crate::read_key_from_buf_for_type(
                            &mut buf.as_slice(),
                            &dst_pk_col.ingested_dtype,
                        ) {
                            Ok(key) => {
                                let idx_key = crate::mapping::to_index_key(&key);
                                dst_reader.node_id_from_pk(&idx_key)?.unwrap_or(NULL_DST)
                            }
                            Err(_) => NULL_DST,
                        }
                    } else {
                        NULL_DST
                    };
                    let sk = if dst_id != NULL_DST {
                        match eval.as_mut() {
                            Some(eval) => eval.eval_node(dst_reader, &dst_table.name, dst_id)?,
                            None => 0,
                        }
                    } else {
                        0
                    };
                    out.push((dst_id, sk));
                }
                Ok(out)
            },
        )
        .collect::<Result<Vec<_>>>()?;

    let mut resolved = Vec::with_capacity(distinct.len());
    for chunk in chunk_results {
        resolved.extend(chunk);
    }
    Ok(resolved)
}

struct NodeSortKeyEvaluator<'a> {
    decoder: &'a RowPackDecoder,
    clock: TimeUnit,
    scratch: RowPackDecodeScratch,
    ts: Option<(usize, TimestampEncodingSpec)>,
    weight: Option<(WeightExprRuntime, WeightEncodingSpec)>,
    weight_bits: u8,
}

impl<'a> NodeSortKeyEvaluator<'a> {
    fn optional(
        meta: Option<&EdgeSortKeyMetadata>,
        table: &TableSpec,
        decoder: Option<&'a RowPackDecoder>,
        clock: TimeUnit,
    ) -> Result<Option<Self>> {
        meta.map(|meta| {
            let dec = decoder.ok_or_else(|| {
                anyhow!("table {} stores no rows for edge sort key", table.name)
            })?;
            Self::new(meta, table, dec, clock)
        })
        .transpose()
    }

    fn new(
        meta: &EdgeSortKeyMetadata,
        table: &TableSpec,
        decoder: &'a RowPackDecoder,
        clock: TimeUnit,
    ) -> Result<Self> {
        let ts = if let Some(ts_meta) = &meta.timestamp {
            ensure!(
                ts_meta.table == table.name,
                "edge sort key timestamp references table {}, expected {}",
                ts_meta.table,
                table.name
            );
            let idx = table
                .columns
                .iter()
                .position(|c| c.name == ts_meta.column)
                .ok_or_else(|| {
                    anyhow!(
                        "table {} has no sort key timestamp column {}",
                        table.name,
                        ts_meta.column
                    )
                })?;
            let spec = TimestampEncodingSpec {
                kind: match ts_meta.encoding.kind {
                    EdgeSortKeyTimestampKind::Int8 => TimestampEncodingKind::Int8,
                    EdgeSortKeyTimestampKind::Int16 => TimestampEncodingKind::Int16,
                    EdgeSortKeyTimestampKind::Int32 => TimestampEncodingKind::Int32,
                    EdgeSortKeyTimestampKind::Int64 => TimestampEncodingKind::Int64,
                },
                anchor: ts_meta.encoding.anchor,
                step: ts_meta.encoding.step,
            };
            Some((idx, spec))
        } else {
            None
        };

        let (weight, weight_bits) = if let Some(w_meta) = &meta.weight {
            ensure!(
                w_meta.table == table.name,
                "edge sort key weight references table {}, expected {}",
                w_meta.table,
                table.name
            );
            let runtime = crate::compile_weight_expr(&w_meta.expr, table)
                .with_context(|| format!("weight expression {:?} of table {}", w_meta.expr, table.name))?;
            let dtype = match w_meta.encoding.dtype {
                EdgeSortKeyWeightKind::Byte => WeightEncodingKind::Byte,
                EdgeSortKeyWeightKind::UInt16 => WeightEncodingKind::UInt16,
                EdgeSortKeyWeightKind::UInt32 => WeightEncodingKind::UInt32,
                EdgeSortKeyWeightKind::Float16 => WeightEncodingKind::Float16,
                EdgeSortKeyWeightKind::Float32 => WeightEncodingKind::Float32,
            };
            let bits = weight_width_bits(&dtype);
            (Some((runtime, WeightEncodingSpec { dtype })), bits)
        } else {
            (None, 0)
        };

        Ok(Self {
            decoder,
            clock,
            scratch: RowPackDecodeScratch::default(),
            ts,
            weight,
            weight_bits,
        })
    }

    fn eval_node(&mut self, reader: &TableReader, table_name: &str, node_id: u64) -> Result<u64> {
        let node_data = reader
            .edges_for_node(node_id)?
            .node_data()?
            .ok_or_else(|| anyhow!("table {table_name} node {node_id} stores no row"))?;
        self.eval(node_data)
    }

    fn eval(&mut self, node_data: &[u8]) -> Result<u64> {
        let ts_val = if let Some((col_idx, ref enc)) = self.ts {
            let val = self
                .decoder
                .decode_column_value(node_data, col_idx, &mut self.scratch)?;
            let ts_ticks = match val {
                ValueRef::Timestamp(ticks) => Some(ticks),
                ValueRef::Date(days) => Some(convert_trunc(i64::from(days), TimeUnit::Days, self.clock)),
                _ => None,
            };
            encode_timestamp_value(ts_ticks, enc)
        } else {
            0
        };

        let weight_val = if let Some((ref mut runtime, ref enc)) = self.weight {
            let weight = eval_weight_rowpack(runtime, self.decoder, node_data, &mut self.scratch)?;
            encode_weight_value(weight, enc)
        } else {
            0
        };

        if self.weight_bits > 0 {
            Ok((ts_val << self.weight_bits) | weight_val)
        } else {
            Ok(ts_val)
        }
    }
}

fn value_ref_to_f64(value: ValueRef<'_>, dtype: &IngestedType, scale: Option<i32>) -> Option<f64> {
    match value {
        ValueRef::Int64(v) => Some(v as f64),
        ValueRef::Int32(v) => Some(v as f64),
        ValueRef::UInt64(v) => Some(v as f64),
        ValueRef::UInt32(v) => Some(v as f64),
        ValueRef::Float64(v) => Some(v),
        ValueRef::Float32(v) => Some(v as f64),
        ValueRef::Decimal128(v) => {
            let denom = 10_f64.powi(scale.unwrap_or(0));
            Some((v as f64) / denom)
        }
        ValueRef::Decimal256(bytes) => {
            let num = BigInt::from_signed_bytes_le(&bytes);
            num.to_f64().map(|f| f / 10_f64.powi(scale.unwrap_or(0)))
        }
        ValueRef::String(s) if matches!(dtype, IngestedType::Decimal128 | IngestedType::Decimal256) => {
            s.parse::<f64>().ok()
        }
        _ => None,
    }
}

fn eval_weight_rowpack(
    expr: &mut WeightExprRuntime,
    decoder: &RowPackDecoder,
    node_data: &[u8],
    scratch: &mut RowPackDecodeScratch,
) -> Result<Option<f64>> {
    if let Some(idx) = expr.simple_idx {
        let val = decoder.decode_column_value(node_data, idx, scratch)?;
        return Ok(value_ref_to_f64(
            val,
            expr.simple_dtype.as_ref().expect("simple_dtype set"),
            expr.simple_scale,
        ));
    }
    for var in &expr.vars {
        let val = decoder.decode_column_value(node_data, var.idx, scratch)?;
        let num = value_ref_to_f64(val, &var.dtype, var.scale);
        if let Some(slot) = expr.var_values.get_mut(&var.name) {
            if let Some(num) = num {
                *slot = num;
            } else {
                return Ok(None);
            }
        }
    }
    let val = eval_compiled_ref!(&expr.compiled, &expr.slab, &mut expr.var_values);
    Ok(Some(val))
}

struct ReverseBucket {
    mem: Vec<ReversePartitionRecord>,
    spill_path: Option<PathBuf>,
    spilled_count: usize,
}

impl ReverseBucket {
    fn new() -> Self {
        Self {
            mem: Vec::new(),
            spill_path: None,
            spilled_count: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.mem.is_empty() && self.spilled_count == 0
    }

    fn spill(
        &mut self,
        spill_dir: &Mutex<Option<TempDir>>,
        spill_parent: &Path,
        bucket_idx: usize,
        has_sort_key: bool,
    ) -> Result<usize> {
        if self.mem.is_empty() {
            return Ok(0);
        }
        let path = match &self.spill_path {
            Some(path) => path.clone(),
            None => {
                let path = {
                    let mut guard = spill_dir.lock();
                    let dir = match guard.as_ref() {
                        Some(dir) => dir,
                        None => guard.insert(
                            tempfile::Builder::new()
                                .prefix(".edge-rev-spill-")
                                .tempdir_in(spill_parent)?,
                        ),
                    };
                    dir.path().join(format!("shard-{bucket_idx:05}.lz4"))
                };
                self.spill_path = Some(path.clone());
                path
            }
        };
        let drained = std::mem::take(&mut self.mem);
        let freed = drained.len() * size_of::<ReversePartitionRecord>();
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let cap = SPILL_WRITE_BUF_BYTES.min(freed.max(4096));
        let mut encoder = FrameEncoder::new(BufWriter::with_capacity(cap, file));
        for rec in &drained {
            encoder.write_all(&rec.dst_local.to_le_bytes())?;
            encoder.write_all(&rec.interval.src_id.to_le_bytes())?;
            encoder.write_all(&rec.interval.t_start.to_le_bytes())?;
            encoder.write_all(&rec.interval.t_end.to_le_bytes())?;
            if has_sort_key {
                encoder.write_all(&rec.interval.sort_key.to_le_bytes())?;
            }
        }
        let mut inner = encoder.finish()?;
        inner.flush()?;
        self.spilled_count += drained.len();
        Ok(freed)
    }

    fn into_records(self, has_sort_key: bool) -> Result<Vec<ReversePartitionRecord>> {
        let mut out = Vec::with_capacity(self.spilled_count + self.mem.len());
        if let Some(path) = &self.spill_path {
            let file = File::open(path)?;
            let mut reader = BufReader::new(MultiFrameDecoder(FrameDecoder::new(BufReader::new(
                file,
            ))));
            let rec_size = if has_sort_key { 40usize } else { 32usize };
            let mut buf = [0u8; 40];
            for _ in 0..self.spilled_count {
                reader.read_exact(&mut buf[..rec_size])?;
                let dst_local = u64::from_le_bytes(buf[0..8].try_into().unwrap());
                let src_id = u64::from_le_bytes(buf[8..16].try_into().unwrap());
                let t_start = i64::from_le_bytes(buf[16..24].try_into().unwrap());
                let t_end = i64::from_le_bytes(buf[24..32].try_into().unwrap());
                let sort_key = if has_sort_key {
                    u64::from_le_bytes(buf[32..40].try_into().unwrap())
                } else {
                    0
                };
                out.push(ReversePartitionRecord {
                    dst_local,
                    interval: ReverseEdgeInterval {
                        src_id,
                        t_start,
                        t_end,
                        sort_key,
                    },
                });
            }
            drop(reader);
            let _ = std::fs::remove_file(path);
        }
        out.extend(self.mem);
        Ok(out)
    }
}

struct ReverseBucketCollector {
    buckets: Vec<Mutex<ReverseBucket>>,
    bucket_lens: Vec<AtomicUsize>,
    buffered_bytes: AtomicUsize,
    spill_budget_bytes: usize,
    local_flush_threshold_recs: usize,
    has_sort_key: bool,
    spill_parent: PathBuf,
    spill_dir: Mutex<Option<TempDir>>,
}

impl ReverseBucketCollector {
    fn new_with_budget(
        dst_shard_count: usize,
        has_sort_key: bool,
        spill_parent: &Path,
        spill_budget_bytes: usize,
        local_flush_threshold_bytes: usize,
    ) -> Self {
        let local_flush_threshold_recs =
            (local_flush_threshold_bytes / size_of::<ReversePartitionRecord>()).max(1);
        Self {
            buckets: (0..dst_shard_count)
                .map(|_| Mutex::new(ReverseBucket::new()))
                .collect(),
            bucket_lens: (0..dst_shard_count)
                .map(|_| AtomicUsize::new(0))
                .collect(),
            buffered_bytes: AtomicUsize::new(0),
            spill_budget_bytes,
            local_flush_threshold_recs,
            has_sort_key,
            spill_parent: spill_parent.to_path_buf(),
            spill_dir: Mutex::new(None),
        }
    }

    fn flush_local(&self, local_buckets: &mut [Vec<ReversePartitionRecord>]) -> Result<()> {
        let mut any_added = false;
        for (dst_shard, local) in local_buckets.iter_mut().enumerate() {
            if local.is_empty() {
                continue;
            }
            let added = local.len() * size_of::<ReversePartitionRecord>();
            let mut bucket = self.buckets[dst_shard].lock();
            if bucket.mem.is_empty() {
                bucket.mem = std::mem::take(local);
            } else {
                bucket.mem.append(local);
                if local.capacity() > self.local_flush_threshold_recs {
                    local.shrink_to(0);
                }
            }
            self.bucket_lens[dst_shard].store(bucket.mem.len(), Ordering::Relaxed);
            // Update buffered_bytes while holding the bucket lock so a concurrent
            // spiller cannot subtract bytes before they are accounted for.
            self.buffered_bytes.fetch_add(added, Ordering::AcqRel);
            any_added = true;
        }
        if any_added && self.buffered_bytes.load(Ordering::Acquire) > self.spill_budget_bytes {
            self.spill_until_target(self.spill_budget_bytes / 2)?;
        }
        Ok(())
    }

    fn spill_until_target(&self, target_bytes: usize) -> Result<()> {
        while self.buffered_bytes.load(Ordering::Acquire) > target_bytes {
            let best = self
                .bucket_lens
                .iter()
                .enumerate()
                .map(|(idx, len)| (idx, len.load(Ordering::Relaxed)))
                .filter(|&(_, len)| len > 0)
                .max_by_key(|&(_, len)| len);
            let Some((idx, _)) = best else {
                break;
            };
            let mut bucket = self.buckets[idx].lock();
            if bucket.mem.is_empty() {
                self.bucket_lens[idx].store(0, Ordering::Relaxed);
                continue;
            }
            let freed = bucket.spill(
                &self.spill_dir,
                &self.spill_parent,
                idx,
                self.has_sort_key,
            )?;
            self.bucket_lens[idx].store(0, Ordering::Relaxed);
            if freed > 0 {
                self.buffered_bytes.fetch_sub(freed, Ordering::AcqRel);
            }
            drop(bucket);
        }
        Ok(())
    }

    fn finish_writing(self) -> Result<(Vec<ReverseBucket>, Option<TempDir>)> {
        let mut buckets = Vec::with_capacity(self.buckets.len());
        for mutex in self.buckets {
            buckets.push(mutex.into_inner());
        }
        let spill_dir = self.spill_dir.into_inner();
        Ok((buckets, spill_dir))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_record(dst_local: u64, src_id: u64, t_start: i64) -> ReversePartitionRecord {
        ReversePartitionRecord {
            dst_local,
            interval: ReverseEdgeInterval {
                src_id,
                t_start,
                t_end: i64::MAX,
                sort_key: src_id.wrapping_mul(7),
            },
        }
    }

    #[test]
    fn reverse_bucket_spill_releases_vec_capacity_and_spills_largest_first() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let rec_bytes = size_of::<ReversePartitionRecord>();
        // Budget holds 10 records; target after spill is 5 records.
        let collector = ReverseBucketCollector::new_with_budget(
            3,
            true,
            tmp.path(),
            rec_bytes * 10,
            rec_bytes * 4,
        );

        let mut local = vec![Vec::new(); 3];
        // Bucket 0: 1 record, Bucket 1: 9 records (largest), Bucket 2: 2 records => total 12 > 10.
        local[0].push(sample_record(0, 100, 1));
        for i in 0..9 {
            local[1].push(sample_record(1, 200 + i, 10 + i as i64));
        }
        for i in 0..2 {
            local[2].push(sample_record(2, 300 + i, 20 + i as i64));
        }

        collector.flush_local(&mut local)?;

        // Largest bucket (bucket 1, 9 records) must have been spilled, leaving
        // buckets 0 (1 rec) and 2 (2 recs) resident (3 <= 5).
        assert_eq!(collector.buffered_bytes.load(Ordering::Acquire), rec_bytes * 3);
        let (buckets, _spill_dir) = collector.finish_writing()?;
        assert_eq!(buckets[0].spilled_count, 0);
        assert_eq!(buckets[1].spilled_count, 9);
        assert_eq!(buckets[1].mem.capacity(), 0);
        assert_eq!(buckets[2].spilled_count, 0);

        // Verify lossless round-trip of all buckets.
        let b0 = buckets[0].spilled_count + buckets[0].mem.len();
        let b1 = buckets[1].spilled_count + buckets[1].mem.len();
        let b2 = buckets[2].spilled_count + buckets[2].mem.len();
        assert_eq!((b0, b1, b2), (1, 9, 2));

        let mut all_recs = Vec::new();
        for bucket in buckets {
            all_recs.extend(bucket.into_records(true)?);
        }
        assert_eq!(all_recs.len(), 12);
        let mut srcs: Vec<u64> = all_recs.iter().map(|r| r.interval.src_id).collect();
        srcs.sort_unstable();
        let mut expected: Vec<u64> = vec![100, 300, 301];
        expected.extend(200..209);
        expected.sort_unstable();
        assert_eq!(srcs, expected);
        Ok(())
    }

    #[test]
    fn reverse_bucket_multi_flush_concatenated_frames_and_local_shrink() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let rec_bytes = size_of::<ReversePartitionRecord>();
        let collector = ReverseBucketCollector::new_with_budget(
            2,
            true,
            tmp.path(),
            rec_bytes * 3,
            rec_bytes * 2,
        );

        let mut local = vec![Vec::new(); 2];
        let mut prev_len = 0u64;
        for flush_idx in 0..4u64 {
            local[0].reserve(16);
            for j in 0..4u64 {
                let src_id = flush_idx * 100 + j;
                local[0].push(sample_record(j, src_id, (src_id + 1) as i64));
            }
            collector.flush_local(&mut local)?;
            assert_eq!(local[0].capacity(), 0);
            let bucket = collector.buckets[0].lock();
            let path = bucket
                .spill_path
                .as_ref()
                .expect("bucket 0 must spill on each flush");
            let len = std::fs::metadata(path)?.len();
            assert!(
                len > prev_len,
                "flush {flush_idx} must append a complete flushed LZ4 frame ({len} > {prev_len})"
            );
            prev_len = len;
            assert_eq!(bucket.mem.capacity(), 0);
        }

        // Also test shrinking local capacity when appending to a non-empty bucket.
        local[1].push(sample_record(0, 900, 901));
        collector.flush_local(&mut local)?;
        local[1].reserve(16);
        local[1].push(sample_record(1, 901, 902));
        collector.flush_local(&mut local)?;
        assert_eq!(local[1].capacity(), 0);

        let (mut buckets, _spill_dir) = collector.finish_writing()?;
        let b0 = buckets.remove(0).into_records(true)?;
        assert_eq!(b0.len(), 16);
        for (idx, rec) in b0.iter().enumerate() {
            let flush_idx = (idx / 4) as u64;
            let j = (idx % 4) as u64;
            let expected_src = flush_idx * 100 + j;
            assert_eq!(rec.dst_local, j);
            assert_eq!(rec.interval.src_id, expected_src);
            assert_eq!(rec.interval.t_start, (expected_src + 1) as i64);
            assert_eq!(rec.interval.sort_key, expected_src.wrapping_mul(7));
        }

        let b1 = buckets.remove(0).into_records(true)?;
        assert_eq!(b1.len(), 2);
        assert_eq!(b1[0].interval.src_id, 900);
        assert_eq!(b1[1].interval.src_id, 901);
        Ok(())
    }
}
