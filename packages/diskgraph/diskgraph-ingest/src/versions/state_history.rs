// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded-memory streaming ingestion for dated snapshots and SCD Type 2 history tables.
//!
//! Both `history_mode="versions"` (`build_state_table_versions`) and
//! `history_mode="event_table"` (`materialize_state_table_events`) stream unsorted
//! Parquet inputs through LZ4 spill buckets + automatic external K-way merge sort
//! (`O(mem_budget_mb)` RAM), validate timeline invariants, diff native typed
//! [`CellValue`]s without stringification round-trips, and write directly into
//! `versions/` + `versions/_edges/` or `<T>__events` Parquet shards.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Arc;

use anyhow::{anyhow, ensure, Context, Result};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType,
};
use arrow_array::{
    ArrayRef, RecordBatch, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray,
};
use arrow_buffer::i256;
use arrow_schema::{DataType, Schema};
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_core::time::TimeUnit;
use diskgraph_index::edge_versions::{RelationEdgeVersionsMeta, EDGE_VERSIONS_DIR};
use diskgraph_index::graph::GraphIndexReader;
use diskgraph_index::versions::{EntryBatch, ShardVersionsMeta, ShardVersionsWriter, TableVersionsMeta};
use diskgraph_rowpack::{
    CellRef, ColumnEncoding, RowAccess, RowAccessHints, RowAccessStats, RowPackDecodeScratch,
    RowPackEncoder, ValueRef,
};
use parking_lot::Mutex;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
};
use parquet::arrow::arrow_writer::ArrowWriter;
use parquet::arrow::ProjectionMask;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;

use super::audit::{ceil_ticks, cell_text, is_null, text_at, timestamp_ns_at};
use super::edge_fold::TableEdgeFoldState;
use super::event_table::{
    build_event_table_spec, build_table_plan, choose_event_time_column, load_or_external_sort,
    make_sample, merge_refusal_maps, merge_refusals, open_rg_reader, record_refusal, run_base_pass,
    EventTableBaseState, EventTableOptions, EventTableSummary, Pass2IoBudget, SharedBucketStreams,
    SpillRecord, MAX_AUTO_BUCKETS, MAX_OPEN_BUCKET_WRITERS, PASS2_MAX_TOTAL_FDS,
    TARGET_BUCKET_RAM_BYTES, WRITE_BATCH_ROWS,
};
use super::event_types::{
    build_event_schema, cell_values_equal_at_clock, clock_to_timestamp_unit,
    compute_timeless_v0_timestamp, floor_ticks, format_pk_bytes, read_arr, read_bytes,
    read_cell_value, read_cell_value_bin, read_opt_u8, read_varu32, read_varu64,
    value_ref_to_cell_value, write_bytes, write_cell_value, write_tagged, write_varu32,
    write_varu64, BaseRec, CellValue, EventBatchBuilder,
};
use super::fold::{RowEncoder, WorkerColumnVocab, WORKER_VOCAB_FLUSH_THRESHOLD};
use super::gate::{stored_key, table_sample, PreparedStateTarget, StateHistorySpec};
use super::roles::{column_roles_with_fkeys, config_column_roles, ColumnRoles};
use super::spec::parse_iso_timestamp_nanos;
use super::{
    changed_at_text, reasons, RefusalGroup, TableCounts, VersionsOptions, VersionsReport,
    VersionsStatus,
};
use crate::col_stats::{
    CategoryCountStrategy, ColumnVocab, HistoryVocab, LocalColumnCounts, StatSet,
    TableCategoryCounts,
};
use crate::consts::MAX_NODE_DATA_LEN;
use crate::graph_config::{
    FKeySpec, GraphConfig, IngestedType, SemanticType, TableSpec, TimestampUnit,
};

const VERSIONS_FLUSH_NODES: usize = 1024;
const STATE_SHARD_BUF_CAP_MIN: usize = 4 * 1024;
const STATE_SHARD_BUF_CAP_MAX: usize = 64 * 1024;

#[derive(Clone, Copy)]
enum TimelineKind {
    /// Dated snapshot files with explicit `times` (`0..num_snaps` chronologically ordered).
    DatedSnapshots { num_snaps: u32 },
    /// Stacked snapshots with a per-row `snapshot_time` column.
    TimestampedSnapshots,
    /// SCD Type 2 table with `(valid_from, valid_to)`.
    Scd2,
}

#[derive(Clone)]
struct StateRgTask {
    path: String,
    metadata: ArrowReaderMetadata,
    rg_idx: usize,
    base_row_order: u64,
    /// Fixed UTC timestamp in nanos when using `snapshots.times`.
    fixed_ts_ns: Option<i128>,
    /// Chronological snapshot index `0..K` when using `snapshots.times`, else `0`.
    snap_idx: u32,
    /// Column names to project in this file: `[pk, cand_0, ..., cand_{M-1}, (ts_col?), (end_col?)]`.
    proj_names: Vec<String>,
    ts_proj_pos: Option<usize>,
    end_proj_pos: Option<usize>,
}

struct PreparedStateInput {
    kind: TimelineKind,
    cand_col_indices: Vec<usize>,
    tasks: Vec<StateRgTask>,
    total_file_bytes: u64,
}

fn prepare_state_input(
    table: &TableSpec,
    pk_idx: usize,
    history: &StateHistorySpec,
    report: &mut VersionsReport,
) -> Result<Option<PreparedStateInput>> {
    history.validate(&table.name)?;
    let pk_col = &table.columns[pk_idx];
    let pk_src_name = pk_col.source_name.as_deref().unwrap_or(&pk_col.name);
    let ignore_set: HashSet<&str> = history.ignore_columns().iter().map(String::as_str).collect();

    let mut special_cols: HashSet<&str> = HashSet::new();
    let (kind, file_entries, ts_col_name, end_col_name): (
        TimelineKind,
        Vec<(String, Option<i128>, u32)>,
        Option<&str>,
        Option<&str>,
    ) = match history {
        StateHistorySpec::Snapshots(snap) => {
            if let Some(times) = &snap.times {
                let mut parsed: Vec<(usize, i128)> = Vec::with_capacity(times.len());
                for (i, t) in times.iter().enumerate() {
                    parsed.push((i, parse_iso_timestamp_nanos(t)?));
                }
                parsed.sort_by_key(|&(_, ns)| ns);
                let mut snap_idx_by_pos = vec![0u32; times.len()];
                for (chron_idx, &(orig_idx, _)) in parsed.iter().enumerate() {
                    snap_idx_by_pos[orig_idx] = chron_idx as u32;
                }
                let entries = snap
                    .paths
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let ts_ns = parse_iso_timestamp_nanos(&times[i])
                            .expect("validated snapshot time");
                        (p.clone(), Some(ts_ns), snap_idx_by_pos[i])
                    })
                    .collect();
                (
                    TimelineKind::DatedSnapshots {
                        num_snaps: times.len() as u32,
                    },
                    entries,
                    None,
                    None,
                )
            } else {
                let ts_col = snap
                    .snapshot_time
                    .as_deref()
                    .expect("validated snapshot_time");
                special_cols.insert(ts_col);
                let entries = snap
                    .paths
                    .iter()
                    .map(|p| (p.clone(), None, 0))
                    .collect();
                (
                    TimelineKind::TimestampedSnapshots,
                    entries,
                    Some(ts_col),
                    None,
                )
            }
        }
        StateHistorySpec::Scd2(scd2) => {
            special_cols.insert(scd2.valid_from.as_str());
            special_cols.insert(scd2.valid_to.as_str());
            let entries = scd2
                .paths
                .iter()
                .map(|p| (p.clone(), None, 0))
                .collect();
            (
                TimelineKind::Scd2,
                entries,
                Some(scd2.valid_from.as_str()),
                Some(scd2.valid_to.as_str()),
            )
        }
    };

    let cand_col_indices: Vec<usize> = table
        .columns
        .iter()
        .enumerate()
        .filter(|&(idx, col)| {
            if idx == pk_idx {
                return false;
            }
            let src = col.source_name.as_deref().unwrap_or(&col.name);
            !ignore_set.contains(col.name.as_str())
                && !ignore_set.contains(src)
                && !special_cols.contains(col.name.as_str())
                && !special_cols.contains(src)
        })
        .map(|(idx, _)| idx)
        .collect();

    let mut allowed_file_cols: HashSet<&str> = HashSet::new();
    allowed_file_cols.insert(pk_col.name.as_str());
    allowed_file_cols.insert(pk_src_name);
    for col in &table.columns {
        allowed_file_cols.insert(col.name.as_str());
        if let Some(src) = col.source_name.as_deref() {
            allowed_file_cols.insert(src);
        }
    }
    for &c in &ignore_set {
        allowed_file_cols.insert(c);
    }
    for &c in &special_cols {
        allowed_file_cols.insert(c);
    }

    let mut tasks = Vec::new();
    let mut base_row_order = 0u64;
    let mut total_file_bytes = 0u64;
    let mut refused = false;

    for (path, fixed_ts_ns, snap_idx) in file_entries {
        total_file_bytes = total_file_bytes
            .saturating_add(fs::metadata(&path).map(|m| m.len()).unwrap_or(0));
        let file = File::open(&path)
            .with_context(|| format!("open history file {path} for table '{}'", table.name))?;
        let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default())
            .with_context(|| format!("read history parquet metadata {path}"))?;
        let schema = metadata.schema();

        let resolve_col = |logical: &str, src: &str| -> Option<String> {
            if schema.index_of(src).is_ok() {
                Some(src.to_string())
            } else if schema.index_of(logical).is_ok() {
                Some(logical.to_string())
            } else {
                None
            }
        };

        let Some(pk_file_col) = resolve_col(&pk_col.name, pk_src_name) else {
            report.refuse(
                reasons::COLUMN_MISMATCH,
                table_sample(
                    &table.name,
                    format!("history file {path} is missing primary key column '{pk_src_name}'"),
                ),
            );
            refused = true;
            continue;
        };

        let mut proj_names = Vec::with_capacity(cand_col_indices.len() + 3);
        proj_names.push(pk_file_col);

        let mut file_missing = false;
        for &col_idx in &cand_col_indices {
            let col = &table.columns[col_idx];
            let src = col.source_name.as_deref().unwrap_or(&col.name);
            if let Some(found) = resolve_col(&col.name, src) {
                proj_names.push(found);
            } else {
                report.refuse(
                    reasons::COLUMN_MISMATCH,
                    make_sample(
                        &table.name,
                        Some(&col.name),
                        None,
                        None,
                        format!("history file {path} is missing column '{src}'"),
                    ),
                );
                refused = true;
                file_missing = true;
            }
        }

        let ts_proj_pos = if let Some(ts_name) = ts_col_name {
            if schema.index_of(ts_name).is_ok() {
                let pos = proj_names.len();
                proj_names.push(ts_name.to_string());
                Some(pos)
            } else {
                report.refuse(
                    reasons::COLUMN_MISMATCH,
                    make_sample(
                        &table.name,
                        Some(ts_name),
                        None,
                        None,
                        format!("history file {path} is missing timestamp column '{ts_name}'"),
                    ),
                );
                refused = true;
                file_missing = true;
                None
            }
        } else {
            None
        };

        let end_proj_pos = if let Some(end_name) = end_col_name {
            if schema.index_of(end_name).is_ok() {
                let pos = proj_names.len();
                proj_names.push(end_name.to_string());
                Some(pos)
            } else {
                report.refuse(
                    reasons::COLUMN_MISMATCH,
                    make_sample(
                        &table.name,
                        Some(end_name),
                        None,
                        None,
                        format!("history file {path} is missing valid_to column '{end_name}'"),
                    ),
                );
                refused = true;
                file_missing = true;
                None
            }
        } else {
            None
        };

        for field in schema.fields() {
            let fname = field.name().as_str();
            if !allowed_file_cols.contains(fname) {
                report.refuse(
                    reasons::NEW_COLUMN,
                    make_sample(
                        &table.name,
                        Some(fname),
                        None,
                        None,
                        format!(
                            "history file {path} has column '{fname}' not in table '{}' (add to ignore_columns to skip)",
                            table.name
                        ),
                    ),
                );
                refused = true;
            }
        }

        if file_missing {
            continue;
        }

        for (rg_idx, rg) in metadata.metadata().row_groups().iter().enumerate() {
            let rows = rg.num_rows() as u64;
            if rows > 0 {
                tasks.push(StateRgTask {
                    path: path.clone(),
                    metadata: metadata.clone(),
                    rg_idx,
                    base_row_order,
                    fixed_ts_ns,
                    snap_idx,
                    proj_names: proj_names.clone(),
                    ts_proj_pos,
                    end_proj_pos,
                });
                base_row_order += rows;
            }
        }
    }

    if refused {
        return Ok(None);
    }

    Ok(Some(PreparedStateInput {
        kind,
        cand_col_indices,
        tasks,
        total_file_bytes,
    }))
}

/// Parse a decimal string formatted by `diskgraph_rowpack::format_decimal_i128` / `format_decimal_i256`
/// back into the unscaled integer digit string at `scale`.
fn unscale_formatted_decimal_digits(text: &str, scale: i32) -> Result<String> {
    let s = text.trim();
    let (neg, body) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s),
    };
    let mut digits = String::with_capacity(body.len() + 2);
    if neg {
        digits.push('-');
    }
    if scale > 0 {
        let scale = scale as usize;
        if let Some((whole, frac)) = body.split_once('.') {
            digits.push_str(whole);
            if frac.len() <= scale {
                digits.push_str(frac);
                for _ in 0..(scale - frac.len()) {
                    digits.push('0');
                }
            } else {
                digits.push_str(&frac[..scale]);
            }
        } else {
            digits.push_str(body);
            for _ in 0..scale {
                digits.push('0');
            }
        }
    } else if scale < 0 {
        let drop_zeros = (-scale) as usize;
        let whole = body.split('.').next().unwrap_or(body);
        if whole.len() > drop_zeros {
            digits.push_str(&whole[..whole.len() - drop_zeros]);
        } else {
            digits.push('0');
        }
    } else {
        let whole = body.split('.').next().unwrap_or(body);
        digits.push_str(whole);
    }
    Ok(digits)
}

fn decode_base_cell_value(
    decoder: &diskgraph_rowpack::RowPackDecoder,
    base_bytes: &[u8],
    col_idx: usize,
    clock: TimeUnit,
    scratch: &mut RowPackDecodeScratch,
) -> Result<CellValue> {
    let col_ctx = &decoder.context().columns[col_idx];
    match col_ctx.encoding {
        ColumnEncoding::StringArray { .. } => {
            match decoder.with_string_array_column(base_bytes, col_idx, scratch, |tokens| {
                tokens.iter().map(|s| (*s).to_string()).collect::<Vec<_>>()
            })? {
                Some(tokens) => Ok(CellValue::Utf8List(tokens)),
                None => Ok(CellValue::Null),
            }
        }
        ColumnEncoding::Decimal { scale, .. } => {
            match decoder.decode_column_value(base_bytes, col_idx, scratch)? {
                ValueRef::Null => Ok(CellValue::Null),
                ValueRef::Decimal128(v) => Ok(CellValue::Decimal128(v)),
                ValueRef::Decimal256(v) => Ok(CellValue::Decimal256(v)),
                ValueRef::String(s) => {
                    let digits = unscale_formatted_decimal_digits(s, scale)?;
                    match col_ctx.logical_type {
                        diskgraph_rowpack::IngestedType::Decimal128 => {
                            let v = digits.parse::<i128>().with_context(|| {
                                format!("parse rowpack decimal128 {s:?} at scale {scale}")
                            })?;
                            Ok(CellValue::Decimal128(v))
                        }
                        diskgraph_rowpack::IngestedType::Decimal256 => {
                            let v = i256::from_string(&digits).ok_or_else(|| {
                                anyhow!("parse rowpack decimal256 {s:?} at scale {scale}")
                            })?;
                            Ok(CellValue::Decimal256(v.to_le_bytes()))
                        }
                        _ => Ok(CellValue::Utf8(s.to_string())),
                    }
                }
                other => Ok(value_ref_to_cell_value(other, clock)),
            }
        }
        _ => {
            let vref = decoder.decode_column_value(base_bytes, col_idx, scratch)?;
            Ok(value_ref_to_cell_value(vref, clock))
        }
    }
}

/// Extract a timestamp column cell into UTC nanoseconds since epoch.
/// Returns `Ok(None)` if null, `Err` if non-null and unparsable.
fn read_ts_cell_ns(access: &RowAccess<'_>, col_idx: usize, row: usize) -> Result<Option<i128>> {
    let arr = access.array(col_idx)?;
    if is_null(arr, row) {
        return Ok(None);
    }
    match arr.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            let Some(s) = text_at(arr, row)? else {
                return Ok(None);
            };
            // Parse ISO-8601/RFC-3339 strings first in full i128 nanosecond precision
            // so sentinel dates outside 1677..2262 preserve their time-of-day.
            if let Ok(ns) = parse_iso_timestamp_nanos(s) {
                return Ok(Some(ns));
            }
            // Fall back to RowAccess timestamp parser without calling `get_date`
            // (which would silently truncate time-of-day to 00:00:00).
            if let Some(ns) = timestamp_ns_at(access, col_idx, row) {
                return Ok(Some(ns));
            }
            Err(anyhow!(
                "cannot parse timestamp value {:?} of type {:?}",
                s,
                arr.data_type()
            ))
        }
        DataType::Timestamp(_, _) | DataType::Date32 | DataType::Date64 => {
            timestamp_ns_at(access, col_idx, row)
                .ok_or_else(|| {
                    anyhow!(
                        "cannot read timestamp value {:?} of type {:?}",
                        cell_text(arr, row),
                        arr.data_type()
                    )
                })
                .map(Some)
        }
        _ => Err(anyhow!(
            "unsupported timestamp value {:?} of type {:?}",
            cell_text(arr, row),
            arr.data_type()
        )),
    }
}

fn write_opt_i128<W: Write>(w: &mut W, v: Option<i128>) -> io::Result<()> {
    match v {
        None => w.write_all(&[0]),
        Some(ns) => match i64::try_from(ns) {
            Ok(ns64) => write_tagged(w, 1, &ns64.to_le_bytes()),
            Err(_) => write_tagged(w, 2, &ns.to_le_bytes()),
        },
    }
}

fn read_opt_i128<R: Read>(r: &mut R) -> io::Result<Option<i128>> {
    match super::event_types::read_u8(r)? {
        0 => Ok(None),
        1 => Ok(Some(i128::from(i64::from_le_bytes(read_arr(r)?)))),
        2 => Ok(Some(i128::from_le_bytes(read_arr(r)?))),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid opt i128 tag {other}"),
        )),
    }
}

fn write_i128<W: Write>(w: &mut W, ns: i128) -> io::Result<()> {
    match i64::try_from(ns) {
        Ok(ns64) => write_tagged(w, 1, &ns64.to_le_bytes()),
        Err(_) => write_tagged(w, 2, &ns.to_le_bytes()),
    }
}

fn read_i128_opt_eof<R: Read>(r: &mut R) -> io::Result<Option<i128>> {
    let Some(tag) = read_opt_u8(r)? else {
        return Ok(None);
    };
    match tag {
        1 => Ok(Some(i128::from(i64::from_le_bytes(read_arr(r)?)))),
        2 => Ok(Some(i128::from_le_bytes(read_arr(r)?))),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid i128 tag {other}"),
        )),
    }
}

// ---------------------------------------------------------------------------
// Shared Timeline Validation & Diffing
// ---------------------------------------------------------------------------

struct EntityVersion {
    ts_ns: i128,
    end_ts_ns: Option<i128>,
    snap_idx: u32,
    values: Vec<CellValue>,
}

struct EntityTimelineResult {
    /// Clean, chronologically ordered versions (`len >= 1`).
    versions: Vec<EntityVersion>,
    /// Indices into `versions` (from `1..versions.len()`) where at least one column changed,
    /// along with `(tick, changed_m_positions)`.
    transitions: Vec<(usize, i64, Vec<usize>)>,
    /// Total cell-level changes emitted for this entity.
    cell_changes: u64,
    /// Warning counters for SCD2 diagnostics.
    dup_starts: u64,
    overlaps: u64,
}

#[allow(clippy::too_many_arguments)]
fn validate_and_diff_entity(
    kind: TimelineKind,
    table_name: &str,
    cand_col_indices: &[usize],
    table: &TableSpec,
    roles: &ColumnRoles,
    clock: TimeUnit,
    create_tick: Option<i64>,
    create_time_ns: Option<i128>,
    key_display: &dyn Fn() -> Option<String>,
    base_values: &[CellValue],
    raw_versions: Vec<EntityVersion>,
    refusals: &mut BTreeMap<String, RefusalGroup>,
) -> Option<EntityTimelineResult> {
    if raw_versions.is_empty() {
        return None;
    }

    let mut dup_starts = 0u64;
    let mut overlaps = 0u64;
    let mut versions: Vec<EntityVersion> = Vec::with_capacity(raw_versions.len());
    let mut ok = true;

    match kind {
        TimelineKind::DatedSnapshots { num_snaps } => {
            for v in raw_versions {
                if let Some(prev) = versions.last() {
                    if prev.snap_idx == v.snap_idx {
                        record_refusal(
                            refusals,
                            reasons::DUPLICATE_CELL_TIME,
                            make_sample(
                                table_name,
                                None,
                                key_display(),
                                Some(changed_at_text(v.ts_ns)),
                                "duplicate primary key within a single snapshot".into(),
                            ),
                        );
                        ok = false;
                        continue;
                    }
                    if prev.snap_idx + 1 != v.snap_idx {
                        record_refusal(
                            refusals,
                            reasons::END_TIME,
                            make_sample(
                                table_name,
                                None,
                                key_display(),
                                Some(changed_at_text(v.ts_ns)),
                                "key is missing from an intermediate snapshot and comes back in a newer snapshot; key deletes and inserts are not supported".into(),
                            ),
                        );
                        ok = false;
                    }
                }
                versions.push(v);
            }
            if let Some(last) = versions.last() {
                if last.snap_idx + 1 != num_snaps {
                    record_refusal(
                        refusals,
                        reasons::END_TIME,
                        make_sample(
                            table_name,
                            None,
                            key_display(),
                            Some(changed_at_text(last.ts_ns)),
                            "key is missing from the latest snapshot; key deletes are not supported".into(),
                        ),
                    );
                    ok = false;
                }
            }
        }
        TimelineKind::TimestampedSnapshots => {
            for v in raw_versions {
                if let Some(prev) = versions.last() {
                    if prev.ts_ns == v.ts_ns {
                        record_refusal(
                            refusals,
                            reasons::DUPLICATE_CELL_TIME,
                            make_sample(
                                table_name,
                                None,
                                key_display(),
                                Some(changed_at_text(v.ts_ns)),
                                "duplicate primary key at the same snapshot_time".into(),
                            ),
                        );
                        ok = false;
                        continue;
                    }
                }
                versions.push(v);
            }
        }
        TimelineKind::Scd2 => {
            // Deduplicate identical (pk, valid_from), keeping the later row by row_order.
            for v in raw_versions {
                if let Some(prev) = versions.last_mut() {
                    if prev.ts_ns == v.ts_ns {
                        dup_starts += 1;
                        *prev = v;
                        continue;
                    }
                }
                versions.push(v);
            }
            for pair in versions.windows(2) {
                let (prev, cur) = (&pair[0], &pair[1]);
                match prev.end_ts_ns {
                    Some(end) if end < cur.ts_ns => {
                        record_refusal(
                            refusals,
                            reasons::END_TIME,
                            make_sample(
                                table_name,
                                None,
                                key_display(),
                                Some(changed_at_text(cur.ts_ns)),
                                "gap between two SCD type 2 versions; key deletes and inserts are not supported".into(),
                            ),
                        );
                        ok = false;
                    }
                    Some(end) if end > cur.ts_ns => {
                        overlaps += 1;
                    }
                    None => {
                        overlaps += 1;
                    }
                    Some(_) => {}
                }
            }
        }
    }

    if !ok || versions.is_empty() {
        return None;
    }

    // Verify newest version matches base row on every candidate column.
    let newest = versions.last().expect("non-empty versions");
    for (m, &col_idx) in cand_col_indices.iter().enumerate() {
        if !cell_values_equal_at_clock(&newest.values[m], &base_values[m], clock) {
            let col_name = &table.columns[col_idx].name;
            record_refusal(
                refusals,
                reasons::LAST_VALUE_MISMATCH,
                make_sample(
                    table_name,
                    Some(col_name),
                    key_display(),
                    Some(changed_at_text(newest.ts_ns)),
                    format!(
                        "latest history value ({}) differs from the stored base row ({})",
                        newest.values[m].display_short(),
                        base_values[m].display_short(),
                    ),
                ),
            );
            ok = false;
        }
    }

    let mut transitions = Vec::new();
    let mut cell_changes = 0u64;

    for v_idx in 1..versions.len() {
        let prev = &versions[v_idx - 1];
        let cur = &versions[v_idx];
        let mut changed_m = Vec::new();
        for (m, &col_idx) in cand_col_indices.iter().enumerate() {
            if !cell_values_equal_at_clock(&prev.values[m], &cur.values[m], clock) {
                let col_name = &table.columns[col_idx].name;
                if let Some(&(reason, role)) = roles.get(col_name.as_str()) {
                    record_refusal(
                        refusals,
                        reason,
                        make_sample(
                            table_name,
                            Some(col_name),
                            key_display(),
                            Some(changed_at_text(cur.ts_ns)),
                            format!("{col_name} is {role} of table {table_name}"),
                        ),
                    );
                    ok = false;
                    continue;
                }
                changed_m.push(m);
            }
        }
        if changed_m.is_empty() {
            continue;
        }
        let Some(tick) = ceil_ticks(cur.ts_ns, clock) else {
            record_refusal(
                refusals,
                reasons::UNPARSABLE,
                make_sample(
                    table_name,
                    Some(&table.columns[cand_col_indices[changed_m[0]]].name),
                    key_display(),
                    Some(changed_at_text(cur.ts_ns)),
                    "change timestamp is outside the index clock".into(),
                ),
            );
            ok = false;
            continue;
        };
        let tick_bad = create_tick.is_some_and(|ct| tick <= ct);
        let ns_bad = create_time_ns.is_some_and(|cns| cur.ts_ns <= cns);
        if tick_bad || ns_bad {
            let detail = if tick_bad {
                format!(
                    "change tick {tick} is not after create_time tick {}",
                    create_tick.expect("tick_bad implies create_tick")
                )
            } else {
                "change timestamp is not after create_time".into()
            };
            record_refusal(
                refusals,
                reasons::NOT_AFTER_CREATE_TIME,
                make_sample(
                    table_name,
                    Some(&table.columns[cand_col_indices[changed_m[0]]].name),
                    key_display(),
                    Some(changed_at_text(cur.ts_ns)),
                    detail,
                ),
            );
            ok = false;
            continue;
        }
        cell_changes += changed_m.len() as u64;
        transitions.push((v_idx, tick, changed_m));
    }

    if !ok {
        return None;
    }

    Some(EntityTimelineResult {
        versions,
        transitions,
        cell_changes,
        dup_starts,
        overlaps,
    })
}

// ===========================================================================
// Mode A: history_mode = "versions" (Direct Native Sidecars + Edge Versions)
// ===========================================================================

struct StateShardRec {
    node_id: u64,
    ts_ns: i128,
    end_ts_ns: Option<i128>,
    snap_idx: u32,
    row_order: u64,
    values: Vec<CellValue>,
}

impl StateShardRec {
    fn write_parts_bin<W: Write>(
        w: &mut W,
        node_id: u64,
        ts_ns: i128,
        end_ts_ns: Option<i128>,
        snap_idx: u32,
        row_order: u64,
        values: &[CellValue],
    ) -> io::Result<()> {
        write_i128(w, ts_ns)?;
        write_opt_i128(w, end_ts_ns)?;
        write_varu64(w, node_id)?;
        write_varu32(w, snap_idx)?;
        write_varu64(w, row_order)?;
        write_varu32(w, values.len() as u32)?;
        for v in values {
            write_cell_value(w, v)?;
        }
        Ok(())
    }
}

impl SpillRecord for StateShardRec {
    fn cmp_key(&self, other: &Self) -> Ordering {
        self.node_id
            .cmp(&other.node_id)
            .then_with(|| self.ts_ns.cmp(&other.ts_ns))
            .then_with(|| self.snap_idx.cmp(&other.snap_idx))
            .then_with(|| self.row_order.cmp(&other.row_order))
    }

    fn approx_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.values.iter().map(CellValue::approx_bytes).sum::<usize>()
    }

    fn write_bin<W: Write>(&self, w: &mut W) -> io::Result<()> {
        Self::write_parts_bin(
            w,
            self.node_id,
            self.ts_ns,
            self.end_ts_ns,
            self.snap_idx,
            self.row_order,
            &self.values,
        )
    }

    fn read_bin<R: Read>(r: &mut R, _clock: TimeUnit) -> io::Result<Option<Self>> {
        let Some(ts_ns) = read_i128_opt_eof(r)? else {
            return Ok(None);
        };
        let end_ts_ns = read_opt_i128(r)?;
        let node_id = read_varu64(r)?;
        let snap_idx = read_varu32(r)?;
        let row_order = read_varu64(r)?;
        let len = read_varu32(r)? as usize;
        let mut values = Vec::with_capacity(len);
        for _ in 0..len {
            values.push(read_cell_value_bin(r)?);
        }
        Ok(Some(Self {
            node_id,
            ts_ns,
            end_ts_ns,
            snap_idx,
            row_order,
            values,
        }))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_state_table_versions(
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
    let reader = &target.reader;
    let decoder = reader
        .node_data_decoder()
        .ok_or_else(|| anyhow!("table {name} stores no rows"))?;
    let width = table.columns.len();
    let roles = column_roles_with_fkeys(config, metadata, table, options.allow_mutable_fkeys)?;

    let Some(prepared) = prepare_state_input(table, target.pk_idx, &target.history, report)? else {
        return Ok(());
    };

    if prepared.tasks.is_empty() {
        report
            .tables
            .insert(name.clone(), TableCounts::default());
        return Ok(());
    }

    let spill_dir = tempfile::Builder::new()
        .prefix(".versions-state-spill-")
        .tempdir_in(index_dir)
        .context("create state-history spill dir")?;
    let num_shards = reader.shard_count();
    let keep_open = num_shards <= MAX_OPEN_BUCKET_WRITERS;
    let streams = SharedBucketStreams::new(spill_dir.path().to_path_buf(), "shard", num_shards, keep_open);

    let workers = crate::effective_parallelism().clamp(1, 64);
    let buf_cap = (mem_budget_bytes / (2 * workers * num_shards).max(1))
        .clamp(STATE_SHARD_BUF_CAP_MIN, STATE_SHARD_BUF_CAP_MAX);

    let mut table_hints = crate::build_row_access_hints(table);
    for (c, hint) in table_hints.iter_mut().enumerate() {
        if hint.decimal_scale.is_none() {
            if let ColumnEncoding::Decimal { scale, .. } = decoder.context().columns[c].encoding {
                hint.decimal_scale = Some(scale as i32);
            }
        }
    }
    let pk_spec = &table.columns[target.pk_idx];
    let cand_col_indices = &prepared.cand_col_indices;

    // Pass 1: Stream Parquet row groups in parallel -> resolve pk_map -> spill into per-shard LZ4 files.
    let pass1_refusals = Mutex::new(BTreeMap::<String, RefusalGroup>::new());
    struct Pass1Worker {
        staging: Vec<Vec<u8>>,
        key_buf: Vec<u8>,
        values: Vec<CellValue>,
        refusals: BTreeMap<String, RefusalGroup>,
    }

    prepared
        .tasks
        .par_iter()
        .try_fold(
            || Pass1Worker {
                staging: (0..num_shards).map(|_| Vec::new()).collect(),
                key_buf: Vec::new(),
                values: Vec::with_capacity(cand_col_indices.len()),
                refusals: BTreeMap::new(),
            },
            |mut st, task| -> Result<Pass1Worker> {
                let mut hints = Vec::with_capacity(task.proj_names.len());
                hints.push(table_hints[target.pk_idx].clone());
                for &col_idx in cand_col_indices {
                    hints.push(table_hints[col_idx].clone());
                }
                while hints.len() < task.proj_names.len() {
                    hints.push(RowAccessHints::default());
                }
                let mut access =
                    RowAccess::new(hints, RowAccessStats::new(None)).with_clock(TimeUnit::Nanoseconds);
                let proj_refs: Vec<&str> = task.proj_names.iter().map(String::as_str).collect();
                let batch_reader =
                    open_rg_reader(&task.path, &task.metadata, &proj_refs, task.rg_idx)?;
                let mut local_row_offset = 0u64;
                for batch in batch_reader {
                    let batch =
                        batch.with_context(|| format!("read history batch from {}", task.path))?;
                    let arrays: Vec<ArrayRef> = proj_refs
                        .iter()
                        .map(|n| {
                            batch
                                .column_by_name(n)
                                .cloned()
                                .ok_or_else(|| anyhow!("projected column '{n}' missing"))
                        })
                        .collect::<Result<_>>()?;
                    access.set_cols(&arrays);
                    for row in 0..batch.num_rows() {
                        let row_order = task.base_row_order + local_row_offset;
                        local_row_offset += 1;
                        access.set_row(row);

                        if is_null(access.array(0)?, row) {
                            record_refusal(
                                &mut st.refusals,
                                reasons::NEW_ROW,
                                make_sample(
                                    name,
                                    Some(&pk_spec.name),
                                    None,
                                    None,
                                    "the key is null".into(),
                                ),
                            );
                            continue;
                        }
                        let key_opt = crate::key_from_access_into_buf(
                            &mut access,
                            0,
                            pk_spec,
                            &pk_spec.ingested_dtype,
                            &mut st.key_buf,
                        )
                        .ok()
                        .and_then(|()| {
                            crate::read_key_from_buf_for_type(
                                &mut st.key_buf.as_slice(),
                                &pk_spec.ingested_dtype,
                            )
                            .ok()
                        });
                        let Some(key) = key_opt else {
                            let kt = cell_text(access.array(0)?, row);
                            record_refusal(
                                &mut st.refusals,
                                reasons::UNPARSABLE,
                                make_sample(
                                    name,
                                    Some(&pk_spec.name),
                                    kt,
                                    None,
                                    format!("key does not parse as {:?}", pk_spec.ingested_dtype),
                                ),
                            );
                            continue;
                        };
                        let idx_key = crate::mapping::to_index_key(&key);
                        let Some(node_id) = reader.node_id_from_pk(&idx_key)? else {
                            let kt = cell_text(access.array(0)?, row);
                            record_refusal(
                                &mut st.refusals,
                                reasons::NEW_ROW,
                                make_sample(
                                    name,
                                    Some(&pk_spec.name),
                                    kt,
                                    None,
                                    "no base row has this key".into(),
                                ),
                            );
                            continue;
                        };

                        let ts_ns = match (task.fixed_ts_ns, task.ts_proj_pos) {
                            (Some(ns), _) => ns,
                            (None, Some(pos)) => match read_ts_cell_ns(&access, pos, row) {
                                Ok(Some(ns)) => ns,
                                Ok(None) => {
                                    let kt = cell_text(access.array(0)?, row);
                                    record_refusal(
                                        &mut st.refusals,
                                        reasons::UNPARSABLE,
                                        make_sample(
                                            name,
                                            Some(&task.proj_names[pos]),
                                            kt,
                                            None,
                                            format!(
                                                "{} is null",
                                                task.proj_names[pos]
                                            ),
                                        ),
                                    );
                                    continue;
                                }
                                Err(err) => {
                                    let kt = cell_text(access.array(0)?, row);
                                    record_refusal(
                                        &mut st.refusals,
                                        reasons::UNPARSABLE,
                                        make_sample(
                                            name,
                                            Some(&task.proj_names[pos]),
                                            kt,
                                            None,
                                            format!("{err:#}"),
                                        ),
                                    );
                                    continue;
                                }
                            },
                            (None, None) => unreachable!("validated timestamp source"),
                        };

                        let end_ts_ns = if let Some(end_pos) = task.end_proj_pos {
                            match read_ts_cell_ns(&access, end_pos, row) {
                                Ok(Some(end_ns)) => {
                                    if end_ns < ts_ns {
                                        let kt = cell_text(access.array(0)?, row);
                                        record_refusal(
                                            &mut st.refusals,
                                            reasons::UNPARSABLE,
                                            make_sample(
                                                name,
                                                Some(&task.proj_names[end_pos]),
                                                kt,
                                                Some(changed_at_text(ts_ns)),
                                                format!(
                                                    "valid_to ({}) precedes valid_from ({})",
                                                    changed_at_text(end_ns),
                                                    changed_at_text(ts_ns),
                                                ),
                                            ),
                                        );
                                        continue;
                                    }
                                    Some(end_ns)
                                }
                                Ok(None) => None,
                                Err(err) => {
                                    let kt = cell_text(access.array(0)?, row);
                                    record_refusal(
                                        &mut st.refusals,
                                        reasons::UNPARSABLE,
                                        make_sample(
                                            name,
                                            Some(&task.proj_names[end_pos]),
                                            kt,
                                            Some(changed_at_text(ts_ns)),
                                            format!("{err:#}"),
                                        ),
                                    );
                                    continue;
                                }
                            }
                        } else {
                            None
                        };

                        st.values.clear();
                        let mut parse_err = false;
                        for (m, &col_idx) in cand_col_indices.iter().enumerate() {
                            match read_cell_value(&mut access, 1 + m, &table.columns[col_idx]) {
                                Ok(v) => st.values.push(v),
                                Err(err) => {
                                    let kt = cell_text(access.array(0)?, row);
                                    record_refusal(
                                        &mut st.refusals,
                                        reasons::UNPARSABLE,
                                        make_sample(
                                            name,
                                            Some(&table.columns[col_idx].name),
                                            kt,
                                            Some(changed_at_text(ts_ns)),
                                            format!("{err:#}"),
                                        ),
                                    );
                                    parse_err = true;
                                    break;
                                }
                            }
                        }
                        if parse_err {
                            continue;
                        }

                        let (src_shard, _) = reader.shard_for_node(node_id).ok_or_else(|| {
                            anyhow!("node {node_id} out of shard range for table {name}")
                        })?;
                        let buf = &mut st.staging[src_shard];
                        StateShardRec::write_parts_bin(
                            buf,
                            node_id,
                            ts_ns,
                            end_ts_ns,
                            task.snap_idx,
                            row_order,
                            &st.values,
                        )?;
                        if buf.len() >= buf_cap {
                            streams.write_chunk(src_shard, buf)?;
                            buf.clear();
                        }
                    }
                }
                Ok(st)
            },
        )
        .try_for_each(|res| -> Result<()> {
            let mut st = res?;
            for (s, buf) in st.staging.iter_mut().enumerate() {
                if !buf.is_empty() {
                    streams.write_chunk(s, buf)?;
                    buf.clear();
                }
            }
            if !st.refusals.is_empty() {
                let mut guard = pass1_refusals.lock();
                merge_refusal_maps(&mut guard, st.refusals);
            }
            Ok(())
        })?;

    let shard_paths = streams.finish()?;
    merge_refusals(report, pass1_refusals.into_inner());
    let pass1_had_refusals = !report.refusals.is_empty();

    let non_empty_shards: Vec<(usize, PathBuf)> = shard_paths
        .into_iter()
        .enumerate()
        .filter_map(|(s, p)| p.map(|path| (s, path)))
        .collect();
    if non_empty_shards.is_empty() {
        report
            .tables
            .insert(name.clone(), TableCounts::default());
        return Ok(());
    }

    // Prepare vocab + mutable FK fold state over candidate columns.
    let mut cand_mask = vec![false; width];
    for &c in cand_col_indices {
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
    let counted = collects.iter().any(|&c| c);
    let category_counts = (counted && !pass1_had_refusals).then(|| {
        Arc::new(TableCategoryCounts::new(
            CategoryCountStrategy::Hybrid,
            &stat_sets,
            false,
        ))
    });

    // Only include FKs whose destination tables are all eligible on that column;
    // if any FK on a column is ineligible, clear its mask bit and refuse lazily on mutation.
    let mut ineligible_fk_refusals: HashMap<usize, Vec<(&'static str, String, String)>> =
        HashMap::new();
    let mut table_edges = if options.allow_mutable_fkeys
        && !pass1_had_refusals
        && fold_report.refusals.is_empty()
    {
        let mut eligible_fk_mask = vec![false; width];
        for fk in &table.fkeys {
            let Some(col_idx) = table.columns.iter().position(|c| c.name == fk.src_column) else {
                continue;
            };
            if !cand_mask[col_idx] || roles.contains_key(fk.src_column.as_str()) {
                continue;
            }
            let Some(dst_table) = config.tables.iter().find(|t| t.name == fk.dst_table) else {
                ineligible_fk_refusals.entry(col_idx).or_default().push((
                    reasons::UNKNOWN_TABLE,
                    fk.dst_table.clone(),
                    format!("the config has no destination table {}", fk.dst_table),
                ));
                eligible_fk_mask[col_idx] = false;
                continue;
            };
            let Some(dst_reader) = index.table(&fk.dst_table) else {
                ineligible_fk_refusals.entry(col_idx).or_default().push((
                    reasons::UNKNOWN_TABLE,
                    fk.dst_table.clone(),
                    format!("the index has no node table {}", fk.dst_table),
                ));
                eligible_fk_mask[col_idx] = false;
                continue;
            };
            let dst_pk_name = dst_table.primary_key.as_deref().unwrap_or("id");
            let Some(dst_pk_idx) = dst_table.columns.iter().position(|c| c.name == dst_pk_name)
            else {
                ineligible_fk_refusals.entry(col_idx).or_default().push((
                    reasons::NO_PK_MAP,
                    dst_table.name.clone(),
                    format!("{} has no primary key column {dst_pk_name}", dst_table.name),
                ));
                eligible_fk_mask[col_idx] = false;
                continue;
            };
            if dst_reader.pk_map().is_none() {
                ineligible_fk_refusals.entry(col_idx).or_default().push((
                    reasons::NO_PK_MAP,
                    dst_table.name.clone(),
                    format!("{} has no primary-key map", dst_table.name),
                ));
                eligible_fk_mask[col_idx] = false;
                continue;
            }
            let dst_pk_col = &dst_table.columns[dst_pk_idx];
            if matches!(
                dst_pk_col.ingested_dtype,
                IngestedType::Float32 | IngestedType::Float64
            ) {
                ineligible_fk_refusals.entry(col_idx).or_default().push((
                    reasons::FLOAT_PK,
                    dst_table.name.clone(),
                    format!(
                        "primary key {} is {:?}",
                        dst_pk_col.name, dst_pk_col.ingested_dtype
                    ),
                ));
                eligible_fk_mask[col_idx] = false;
                continue;
            }
            if !ineligible_fk_refusals.contains_key(&col_idx) {
                eligible_fk_mask[col_idx] = true;
            }
        }
        if eligible_fk_mask.iter().any(|&x| x) {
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
        }
    } else {
        None
    };

    let shared_pack = RowPackEncoder::new_for_columns(decoder.context().clone(), Some(&cand_mask))?;
    let decimal_metas: Vec<Option<(u8, i8)>> = (0..width)
        .map(|c| match decoder.context().columns[c].encoding {
            ColumnEncoding::Decimal { precision, scale, .. } => Some((precision as u8, scale as i8)),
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

    // Pass 2: Stream each shard through external sort -> diff -> ShardVersionsWriter + Vocab + EdgeFold.
    struct StateShardOutcome {
        shard: usize,
        counts: TableCounts,
        meta: Option<ShardVersionsMeta>,
        fk_results: Vec<super::edge_fold::FkShardFoldResult>,
        refusals: BTreeMap<String, RefusalGroup>,
        changed_cols: Vec<bool>,
        dup_starts: u64,
        overlaps: u64,
    }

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
        let skip_outputs = !report.refusals.is_empty() || !fold_report.refusals.is_empty();
        let outcomes: Vec<StateShardOutcome> = batch
            .into_par_iter()
            .map(|(src_shard, spill_path)| -> Result<StateShardOutcome> {
                let (min_id, max_id) = reader
                    .shard_id_range(src_shard)
                    .ok_or_else(|| anyhow!("table {name} has no shard {src_shard}"))?;
                ensure!(
                    max_id >= min_id,
                    "table {name} shard {src_shard} has empty id range {min_id}..={max_id}"
                );

                let (mut stream, _) = load_or_external_sort::<StateShardRec>(
                    Some(spill_path),
                    per_shard_budget,
                    spill_dir.path(),
                    "state",
                    src_shard,
                    &run_seq,
                    clock,
                    io_budget,
                )?;

                let mut refusals = BTreeMap::new();
                let mut counts = TableCounts::default();
                let mut written_nodes = 0u64;
                let mut changed_cols = vec![false; width];
                let mut dup_starts = 0u64;
                let mut overlaps = 0u64;

                // Lazily create ShardVersionsWriter only when a node actually emits versions,
                // so shards with 0 mutated nodes leave no orphan unfinalized files or empty dirs.
                let mut writer: Option<ShardVersionsWriter> = None;
                let mut fk_writer = if !skip_outputs {
                    match table_edges.as_ref() {
                        Some(edges) => {
                            Some(edges.begin_src_shard_stream(src_shard, min_id, max_id)?)
                        }
                        None => None,
                    }
                } else {
                    None
                };

                let mut encoder = RowEncoder::new(table, decoder, &shared_pack);
                let mut nulls = vec![true; width];
                let mut decode_scratch = RowPackDecodeScratch::default();
                let mut base_values: Vec<CellValue> = Vec::with_capacity(cand_col_indices.len());
                let mut entry_batch = EntryBatch::default();
                let mut batch_nodes = 0usize;
                let mut per_col_vocab: Vec<WorkerColumnVocab> =
                    (0..width).map(|_| WorkerColumnVocab::default()).collect();
                let mut vocab_scratch = LocalColumnCounts::default();
                let mut found_base_cells: Vec<CellRef<'_>> = Vec::new();

                while let Some(first) = stream.next()? {
                    let node_id = first.node_id;
                    let local = node_id - min_id;
                    let mut raw_versions = vec![EntityVersion {
                        ts_ns: first.ts_ns,
                        end_ts_ns: first.end_ts_ns,
                        snap_idx: first.snap_idx,
                        values: first.values,
                    }];
                    while let Some(peek) = stream.peek()? {
                        if peek.node_id != node_id {
                            break;
                        }
                        let rec = stream.next()?.expect("peeked record");
                        raw_versions.push(EntityVersion {
                            ts_ns: rec.ts_ns,
                            end_ts_ns: rec.end_ts_ns,
                            snap_idx: rec.snap_idx,
                            values: rec.values,
                        });
                    }

                    let key_display = || stored_key(reader, target.pk_idx, node_id).ok().flatten();
                    let view = reader.edges_for_node(node_id)?;
                    let base_opt = view.node_data()?;
                    let Some(base_bytes) = base_opt.filter(|b| !b.is_empty()) else {
                        record_refusal(
                            &mut refusals,
                            reasons::EMPTY_BASE_ROW,
                            make_sample(name, None, key_display(), None, "base row is empty".into()),
                        );
                        continue;
                    };

                    base_values.clear();
                    for &col_idx in cand_col_indices {
                        base_values.push(decode_base_cell_value(
                            decoder,
                            base_bytes,
                            col_idx,
                            clock,
                            &mut decode_scratch,
                        )?);
                    }
                    let create_tick = if let Some(ci) = create_idx {
                        match decoder.decode_column_value(base_bytes, ci, &mut decode_scratch)? {
                            ValueRef::Timestamp(ticks) => Some(ticks),
                            ValueRef::Date(days) => {
                                let ns = i128::from(days) * 86_400_000_000_000;
                                floor_ticks(ns, clock)
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };

                    let Some(res) = validate_and_diff_entity(
                        prepared.kind,
                        name,
                        cand_col_indices,
                        table,
                        &roles,
                        clock,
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

                    counts.changes += res.cell_changes;
                    counts.nodes += 1;

                    // Collapse transitions onto index-clock ticks.
                    // For each tick, for each column that mutated at that tick, store
                    // (old_value_before_tick, new_value_after_tick).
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

                    // Collect sorted unique mutated columns for this node.
                    let mut mutated_m_order: Vec<usize> = Vec::new();
                    for items in by_tick.values() {
                        for &(m, _, _) in items {
                            if !mutated_m_order.contains(&m) {
                                mutated_m_order.push(m);
                            }
                        }
                    }
                    mutated_m_order.sort_unstable_by_key(|&m| cand_col_indices[m]);

                    // Lazily refuse if an ineligible FK destination actually mutated.
                    if !ineligible_fk_refusals.is_empty() {
                        let mut bad_fk = false;
                        for &m in &mutated_m_order {
                            let col_idx = cand_col_indices[m];
                            if let Some(fk_errs) = ineligible_fk_refusals.get(&col_idx) {
                                for (reason, dst_name, detail) in fk_errs {
                                    record_refusal(
                                        &mut refusals,
                                        reason,
                                        table_sample(dst_name, detail.clone()),
                                    );
                                }
                                bad_fk = true;
                            }
                        }
                        if bad_fk {
                            continue;
                        }
                    }

                    // Encode all historical values (and verify against MAX_NODE_DATA_LEN).
                    // We store owned encoded cells `(tag, bit, Vec<u8>)` in a flat arena for this node.
                    let mut encoded_arena: Vec<(u8, bool, Vec<u8>)> = Vec::new();
                    let mut col_pairs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); mutated_m_order.len()];
                    let mut version_ticks: Vec<i64> = Vec::with_capacity(by_tick.len());

                    let mutated_col_indices: Vec<usize> = mutated_m_order
                        .iter()
                        .map(|&m| cand_col_indices[m])
                        .collect();
                    let base_bools =
                        decoder.row_cells(base_bytes, &mutated_col_indices, &mut found_base_cells)?;

                    // Pre-encode every (pos_in_mutated, version_idx) cell we actually need.
                    let mut encode_failed = false;
                    // Track current encoded cell per mutated col as we walk ticks chronologically
                    // so we can validate MAX_NODE_DATA_LEN at every version tick.
                    let mut cur_len_delta: isize = 0;
                    let mut cur_bool_delta: isize = 0;
                    let mut cur_cell_lens: Vec<(usize, u8)> = found_base_cells
                        .iter()
                        .map(|c| (c.data.len(), c.tag))
                        .collect();

                    // Initialize cur_cell_lens to initial (v0) state for each mutated col.
                    let mut initial_encoded: Vec<Option<usize>> = vec![None; mutated_m_order.len()];
                    for (pos, &m) in mutated_m_order.iter().enumerate() {
                        let col_idx = cand_col_indices[m];
                        let val = &res.versions[0].values[m];
                        match encoder.encode_cell_value(
                            decoder,
                            &mut nulls,
                            col_idx,
                            &table.columns[col_idx],
                            val,
                            decimal_metas[col_idx],
                        )? {
                            Ok(cell) => {
                                let is_bool = matches!(
                                    decoder.context().columns[col_idx].encoding,
                                    ColumnEncoding::Bool
                                );
                                cur_len_delta +=
                                    cell.2.len() as isize - cur_cell_lens[pos].0 as isize;
                                if is_bool {
                                    cur_bool_delta += isize::from(cell.0 != 0)
                                        - isize::from(cur_cell_lens[pos].1 != 0);
                                }
                                cur_cell_lens[pos] = (cell.2.len(), cell.0);
                                let arena_id = encoded_arena.len();
                                encoded_arena.push(cell);
                                initial_encoded[pos] = Some(arena_id);
                            }
                            Err(detail) => {
                                record_refusal(
                                    &mut refusals,
                                    reasons::UNPARSABLE,
                                    make_sample(
                                        name,
                                        Some(&table.columns[col_idx].name),
                                        key_display(),
                                        Some(changed_at_text(res.versions[0].ts_ns)),
                                        detail,
                                    ),
                                );
                                encode_failed = true;
                                break;
                            }
                        }
                    }
                    if encode_failed {
                        continue;
                    }

                    // Check create-time (v0) row length.
                    let check_row_len = |len_delta: isize, bool_delta: isize| -> usize {
                        let now_bools = (base_bools as isize + bool_delta).max(0) as usize;
                        let base_total = base_bytes.len() as isize
                            + len_delta
                            + now_bools.div_ceil(8) as isize
                            - base_bools.div_ceil(8) as isize;
                        base_total.max(0) as usize
                    };
                    let v0_len = check_row_len(cur_len_delta, cur_bool_delta);
                    if v0_len > MAX_NODE_DATA_LEN {
                        record_refusal(
                            &mut refusals,
                            reasons::ROW_TOO_LONG,
                            make_sample(
                                name,
                                None,
                                key_display(),
                                Some(changed_at_text(res.versions[0].ts_ns)),
                                format!("the create-time row has {v0_len} bytes"),
                            ),
                        );
                        continue;
                    }

                    // Track per-mutated-col current arena_id (initially v0).
                    let mut cur_arena_ids: Vec<usize> = initial_encoded
                        .iter()
                        .map(|id| id.expect("encoded"))
                        .collect();
                    // Track last tick index for each mutated col so we know when `after` is the stored base cell.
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

                    // Track FK transitions per fk col if mutable FKs are enabled.
                    let mut fk_transitions: Vec<(usize, Vec<(i64, &CellValue)>)> = Vec::new();
                    if let Some(edges) = table_edges.as_ref() {
                        for &m in &mutated_m_order {
                            let col_idx = cand_col_indices[m];
                            if edges.has_fk_col(col_idx) {
                                fk_transitions.push((m, Vec::new()));
                            }
                        }
                    }

                    let mut row_too_long = false;
                    for (&tick, items) in &by_tick {
                        let ver_idx = version_ticks.len();
                        let mut stored_any = false;
                        for &(m, old_v_idx, new_v_idx) in items {
                            let pos = mutated_m_order
                                .iter()
                                .position(|&x| x == m)
                                .expect("m in mutated_m_order");
                            let col_idx = cand_col_indices[m];

                            // Record historical vocab occurrence for the `old` value.
                            if collects[col_idx] {
                                if let Some(counts_shared) = category_counts.as_deref() {
                                    if let Some(col_shared) = counts_shared.columns[col_idx].as_deref() {
                                        if !col_shared.is_aborted() {
                                            let old_val = &res.versions[old_v_idx].values[m];
                                            if !matches!(old_val, CellValue::Null) {
                                                encoder.observe_cell_value(
                                                    &mut nulls,
                                                    col_idx,
                                                    &table.columns[col_idx],
                                                    old_val,
                                                    decimal_metas[col_idx],
                                                    &mut per_col_vocab[col_idx],
                                                )?;
                                                if per_col_vocab[col_idx].len()
                                                    >= WORKER_VOCAB_FLUSH_THRESHOLD
                                                {
                                                    per_col_vocab[col_idx]
                                                        .flush(col_shared, &mut vocab_scratch);
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // Record FK transition if this column is a mutable FK.
                            if let Some((_, trans)) =
                                fk_transitions.iter_mut().find(|(fm, _)| *fm == m)
                            {
                                trans.push((tick, &res.versions[new_v_idx].values[m]));
                            }

                            // Encode `after` cell (unless this is the last tick for this col, where `after` is stored base).
                            let is_last_for_col = tick == last_tick_for_col[pos];
                            let after_cell = if is_last_for_col {
                                None
                            } else {
                                let new_val = &res.versions[new_v_idx].values[m];
                                match encoder.encode_cell_value(
                                    decoder,
                                    &mut nulls,
                                    col_idx,
                                    &table.columns[col_idx],
                                    new_val,
                                    decimal_metas[col_idx],
                                )? {
                                    Ok(cell) => Some(cell),
                                    Err(detail) => {
                                        record_refusal(
                                            &mut refusals,
                                            reasons::UNPARSABLE,
                                            make_sample(
                                                name,
                                                Some(&table.columns[col_idx].name),
                                                key_display(),
                                                Some(changed_at_text(res.versions[new_v_idx].ts_ns)),
                                                detail,
                                            ),
                                        );
                                        encode_failed = true;
                                        break;
                                    }
                                }
                            };

                            let before_id = cur_arena_ids[pos];
                            let before_ref = {
                                let (t, b, d) = &encoded_arena[before_id];
                                CellRef {
                                    tag: *t,
                                    bit: *b,
                                    data: d.as_slice(),
                                }
                            };
                            let after_differs = match &after_cell {
                                Some((t, b, d)) => {
                                    before_ref.tag != *t
                                        || before_ref.bit != *b
                                        || before_ref.data != d.as_slice()
                                }
                                None => before_ref != found_base_cells[pos],
                            };

                            if after_differs {
                                col_pairs[pos].push((ver_idx, before_id));
                                stored_any = true;
                            }

                            // Update running row length & current cell for this column.
                            let is_bool = matches!(
                                decoder.context().columns[col_idx].encoding,
                                ColumnEncoding::Bool
                            );
                            let (new_len, new_tag) = match after_cell {
                                Some(cell) => {
                                    let l = cell.2.len();
                                    let t = cell.0;
                                    let new_id = encoded_arena.len();
                                    encoded_arena.push(cell);
                                    cur_arena_ids[pos] = new_id;
                                    (l, t)
                                }
                                None => (
                                    found_base_cells[pos].data.len(),
                                    found_base_cells[pos].tag,
                                ),
                            };
                            cur_len_delta += new_len as isize - cur_cell_lens[pos].0 as isize;
                            if is_bool {
                                cur_bool_delta += isize::from(new_tag != 0)
                                    - isize::from(cur_cell_lens[pos].1 != 0);
                            }
                            cur_cell_lens[pos] = (new_len, new_tag);
                        }
                        if encode_failed {
                            break;
                        }
                        let row_len = check_row_len(cur_len_delta, cur_bool_delta);
                        if row_len > MAX_NODE_DATA_LEN {
                            record_refusal(
                                &mut refusals,
                                reasons::ROW_TOO_LONG,
                                make_sample(
                                    name,
                                    None,
                                    key_display(),
                                    None,
                                    format!("the row has {row_len} bytes"),
                                ),
                            );
                            row_too_long = true;
                            break;
                        }
                        if stored_any {
                            version_ticks.push(tick);
                        }
                    }

                    if encode_failed || row_too_long || version_ticks.is_empty() {
                        continue;
                    }

                    if let Some(limit) = options.max_versions_per_node {
                        if version_ticks.len() > limit {
                            record_refusal(
                                &mut refusals,
                                reasons::TOO_MANY_VERSIONS_PER_NODE,
                                make_sample(
                                    name,
                                    None,
                                    key_display(),
                                    None,
                                    format!(
                                        "node has {} versions, exceeding max_versions_per_node={limit}",
                                        version_ticks.len()
                                    ),
                                ),
                            );
                            continue;
                        }
                    }

                    // Stream into ShardVersionsWriter.
                    if refusals.is_empty() {
                        for (pos, &m) in mutated_m_order.iter().enumerate() {
                            if !col_pairs[pos].is_empty() {
                                changed_cols[cand_col_indices[m]] = true;
                            }
                        }
                        if !skip_outputs {
                            let built_pairs: Vec<(usize, Vec<(usize, CellRef<'_>)>)> =
                                mutated_m_order
                                    .iter()
                                    .enumerate()
                                    .filter(|(pos, _)| !col_pairs[*pos].is_empty())
                                    .map(|(pos, &m)| {
                                        let col_idx = cand_col_indices[m];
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
                                        (col_idx, pairs)
                                    })
                                    .collect();
                            if !built_pairs.is_empty() {
                                let series: Vec<(usize, &[(usize, CellRef<'_>)])> = built_pairs
                                    .iter()
                                    .map(|(col_idx, pairs)| (*col_idx, pairs.as_slice()))
                                    .collect();
                                entry_batch.push(decoder, local, &version_ticks, &series)?;
                                written_nodes += 1;
                                batch_nodes += 1;
                                if batch_nodes >= VERSIONS_FLUSH_NODES {
                                    let w = match writer.as_mut() {
                                        Some(w) => w,
                                        None => writer.insert(ShardVersionsWriter::create(
                                            staging_dir.expect("staging_dir exists when no refusals"),
                                            name,
                                            src_shard,
                                            max_id - min_id + 1,
                                        )?),
                                    };
                                    w.push_batch(&entry_batch)?;
                                    entry_batch = EntryBatch::default();
                                    batch_nodes = 0;
                                }
                            }
                        }

                        if let Some(fkw) = fk_writer.as_mut() {
                            for (m, trans) in &fk_transitions {
                                if !trans.is_empty() {
                                    fkw.push_node(
                                        node_id,
                                        local,
                                        cand_col_indices[*m],
                                        &res.versions[0].values[*m],
                                        trans,
                                    )?;
                                }
                            }
                        }
                    } else {
                        writer = None;
                        fk_writer = None;
                    }
                }

                if !skip_outputs && refusals.is_empty() && batch_nodes > 0 {
                    let w = match writer.as_mut() {
                        Some(w) => w,
                        None => writer.insert(ShardVersionsWriter::create(
                            staging_dir.expect("staging_dir exists when no refusals"),
                            name,
                            src_shard,
                            max_id - min_id + 1,
                        )?),
                    };
                    w.push_batch(&entry_batch)?;
                }

                if refusals.is_empty() {
                    if let Some(counts_shared) = category_counts.as_deref() {
                        for (col_idx, local_vocab) in per_col_vocab.iter_mut().enumerate() {
                            if let Some(col_shared) = counts_shared.columns[col_idx].as_deref() {
                                local_vocab.flush(col_shared, &mut vocab_scratch);
                            }
                        }
                    }
                }

                if skip_outputs || !refusals.is_empty() {
                    drop(writer);
                    drop(fk_writer);
                    return Ok(StateShardOutcome {
                        shard: src_shard,
                        counts,
                        meta: None,
                        fk_results: Vec::new(),
                        refusals,
                        changed_cols,
                        dup_starts,
                        overlaps,
                    });
                }

                let meta = match writer {
                    Some(w) if written_nodes > 0 => Some(w.finish()?),
                    _ => None,
                };
                let fk_results = match fk_writer {
                    Some(fkw) => fkw.finish()?,
                    None => Vec::new(),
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

    if total_dup_starts > 0 {
        tracing::warn!(
            table = %name,
            duplicates = total_dup_starts,
            "SCD type 2 rows shared a key and valid_from with a later row; kept the later row"
        );
    }
    if total_overlaps > 0 {
        tracing::warn!(
            table = %name,
            overlaps = total_overlaps,
            "SCD type 2 versions overlapped the next version of their key; transition taken at next valid_from"
        );
    }

    report.tables.insert(name.clone(), table_counts);

    if report.refusals.is_empty() && fold_report.refusals.is_empty() {
        if let Some(counts) = category_counts {
            let shared = || anyhow!("the history counts of table {name} are still shared");
            let counts = Arc::try_unwrap(counts).map_err(|_| shared())?;
            let mut table_vocab = BTreeMap::new();
            for ((col_idx, column), col_counts) in
                table.columns.iter().enumerate().zip(counts.columns)
            {
                if !actually_changed[col_idx] {
                    continue;
                }
                let (Some(col_counts), Some(semantic_type)) = (col_counts, column.semantic_type)
                else {
                    continue;
                };
                let column_counts = Arc::try_unwrap(col_counts).map_err(|_| shared())?;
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
                vocab.insert(name.clone(), table_vocab);
            }
        }
        if let Some(edges) = table_edges {
            edges.finish(edge_relations)?;
        }
        if fold_report.refusals.is_empty() && !shard_metas.is_empty() {
            shard_metas.sort_by_key(|m| m.shard);
            let mut changed_columns: Vec<String> = (0..width)
                .filter(|&c| actually_changed[c])
                .map(|c| table.columns[c].name.clone())
                .collect();
            changed_columns.sort();
            table_metas.insert(
                name.clone(),
                TableVersionsMeta {
                    changed_columns,
                    shards: shard_metas,
                },
            );
        }
    }

    Ok(())
}

// ===========================================================================
// Mode B: history_mode = "event_table" (Direct Wide *__events Materialization)
// ===========================================================================

struct StateKeyRec {
    pk_bytes: Vec<u8>,
    ts_ns: i128,
    end_ts_ns: Option<i128>,
    snap_idx: u32,
    row_order: u64,
    values: Vec<CellValue>,
}

impl StateKeyRec {
    fn write_parts_bin<W: Write>(
        w: &mut W,
        pk_bytes: &[u8],
        ts_ns: i128,
        end_ts_ns: Option<i128>,
        snap_idx: u32,
        row_order: u64,
        values: &[CellValue],
    ) -> io::Result<()> {
        write_i128(w, ts_ns)?;
        write_opt_i128(w, end_ts_ns)?;
        write_bytes(w, pk_bytes)?;
        write_varu32(w, snap_idx)?;
        write_varu64(w, row_order)?;
        write_varu32(w, values.len() as u32)?;
        for v in values {
            write_cell_value(w, v)?;
        }
        Ok(())
    }
}

impl SpillRecord for StateKeyRec {
    fn cmp_key(&self, other: &Self) -> Ordering {
        self.pk_bytes
            .cmp(&other.pk_bytes)
            .then_with(|| self.ts_ns.cmp(&other.ts_ns))
            .then_with(|| self.snap_idx.cmp(&other.snap_idx))
            .then_with(|| self.row_order.cmp(&other.row_order))
    }

    fn approx_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.pk_bytes.len()
            + self.values.iter().map(CellValue::approx_bytes).sum::<usize>()
    }

    fn write_bin<W: Write>(&self, w: &mut W) -> io::Result<()> {
        Self::write_parts_bin(
            w,
            &self.pk_bytes,
            self.ts_ns,
            self.end_ts_ns,
            self.snap_idx,
            self.row_order,
            &self.values,
        )
    }

    fn read_bin<R: Read>(r: &mut R, _clock: TimeUnit) -> io::Result<Option<Self>> {
        let Some(ts_ns) = read_i128_opt_eof(r)? else {
            return Ok(None);
        };
        let end_ts_ns = read_opt_i128(r)?;
        let pk_bytes = read_bytes(r)?;
        let snap_idx = read_varu32(r)?;
        let row_order = read_varu64(r)?;
        let len = read_varu32(r)? as usize;
        let mut values = Vec::with_capacity(len);
        for _ in 0..len {
            values.push(read_cell_value_bin(r)?);
        }
        Ok(Some(Self {
            pk_bytes,
            ts_ns,
            end_ts_ns,
            snap_idx,
            row_order,
            values,
        }))
    }
}

fn choose_state_buckets(
    options: &EventTableOptions,
    base_bytes: u64,
    state_bytes: u64,
    workers: usize,
) -> usize {
    if let Some(p) = options.partitions {
        return p.max(1);
    }
    let total = base_bytes.saturating_add(state_bytes).saturating_mul(2);
    let by_size = (total / TARGET_BUCKET_RAM_BYTES) as usize;
    by_size.clamp(workers.max(2), MAX_AUTO_BUCKETS)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn materialize_state_table_events(
    pool: &rayon::ThreadPool,
    workers: usize,
    t_idx: usize,
    config: &GraphConfig,
    table: &TableSpec,
    pk_idx: usize,
    history: &StateHistorySpec,
    options: &EventTableOptions,
    mem_budget_bytes: usize,
    spill_dir: &Path,
    out_stage: &Path,
    output_dir: &Path,
    run_seq: &AtomicU64,
    updated_config: &mut GraphConfig,
    summaries: &mut BTreeMap<String, EventTableSummary>,
    staged_tables: &mut Vec<(PathBuf, PathBuf)>,
    gate_report: &mut VersionsReport,
) -> Result<()> {
    ensure!(
        options.base_state == EventTableBaseState::Latest,
        "event_table mode with snapshots/scd2 requires base_state='latest'"
    );

    let Some(prepared) = prepare_state_input(table, pk_idx, history, gate_report)? else {
        return Ok(());
    };
    if prepared.tasks.is_empty() {
        return Ok(());
    }

    let event_table_name = format!("{}{}", table.name, options.table_suffix);
    let preferred_time = match history {
        StateHistorySpec::Snapshots(s) => s.snapshot_time.as_deref().unwrap_or("changed_at"),
        StateHistorySpec::Scd2(s) => s.valid_from.as_str(),
    };
    let event_time_col =
        choose_event_time_column(table, pk_idx, &prepared.cand_col_indices, preferred_time);
    let event_time_unit = clock_to_timestamp_unit(config.timestamp_unit);
    let plan = build_table_plan(
        table,
        pk_idx,
        event_table_name.clone(),
        event_time_col.clone(),
        event_time_unit,
        prepared.cand_col_indices.clone(),
    )?;

    let base_bytes: u64 = table
        .get_paths()
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .sum();
    let num_buckets = choose_state_buckets(options, base_bytes, prepared.total_file_bytes, workers);

    let table_spill = spill_dir.join(format!("t{t_idx}"));
    let raw_stage_out = spill_dir.join(format!("raw_out_{t_idx}"));
    let final_stage_out = out_stage.join(&event_table_name);
    let final_out = output_dir.join(&event_table_name);
    fs::create_dir_all(&table_spill)?;
    fs::create_dir_all(&raw_stage_out)?;
    fs::create_dir_all(&final_stage_out)?;

    let buf_cap = (mem_budget_bytes / (2 * workers * num_buckets).max(1)).clamp(4 * 1024, 64 * 1024);

    // Pass 1A: Stream state rows into hash-partitioned LZ4 spill buckets.
    let state_streams = SharedBucketStreams::new(
        table_spill.clone(),
        "state",
        num_buckets,
        num_buckets <= MAX_OPEN_BUCKET_WRITERS,
    );
    let pk_spec = &table.columns[pk_idx];
    let cand_col_indices = &prepared.cand_col_indices;
    let clock = config.timestamp_unit;
    let shared_p1 = Mutex::new(BTreeMap::<String, RefusalGroup>::new());

    struct StatePass1Worker {
        staging: Vec<Vec<u8>>,
        key_buf: Vec<u8>,
        values: Vec<CellValue>,
        refusals: BTreeMap<String, RefusalGroup>,
    }

    pool.install(|| -> Result<()> {
        prepared
            .tasks
            .par_iter()
            .try_fold(
                || StatePass1Worker {
                    staging: (0..num_buckets).map(|_| Vec::new()).collect(),
                    key_buf: Vec::new(),
                    values: Vec::with_capacity(cand_col_indices.len()),
                    refusals: BTreeMap::new(),
                },
                |mut st, task| -> Result<StatePass1Worker> {
                    let mut hints = Vec::with_capacity(task.proj_names.len());
                    hints.push(plan.pk_hint.clone());
                    for hint in &plan.mut_hints {
                        hints.push(hint.clone());
                    }
                    while hints.len() < task.proj_names.len() {
                        hints.push(RowAccessHints::default());
                    }
                    let mut access = RowAccess::new(hints, RowAccessStats::new(None))
                        .with_clock(TimeUnit::Nanoseconds);
                    let proj_refs: Vec<&str> = task.proj_names.iter().map(String::as_str).collect();
                    let batch_reader =
                        open_rg_reader(&task.path, &task.metadata, &proj_refs, task.rg_idx)?;
                    let mut local_row_offset = 0u64;
                    for batch in batch_reader {
                        let batch =
                            batch.with_context(|| format!("read history batch from {}", task.path))?;
                        let arrays: Vec<ArrayRef> = proj_refs
                            .iter()
                            .map(|n| {
                                batch
                                    .column_by_name(n)
                                    .cloned()
                                    .ok_or_else(|| anyhow!("projected column '{n}' missing"))
                            })
                            .collect::<Result<_>>()?;
                        access.set_cols(&arrays);
                        for row in 0..batch.num_rows() {
                            let row_order = task.base_row_order + local_row_offset;
                            local_row_offset += 1;
                            access.set_row(row);

                            if is_null(access.array(0)?, row) {
                                record_refusal(
                                    &mut st.refusals,
                                    reasons::NEW_ROW,
                                    make_sample(
                                        &table.name,
                                        Some(&pk_spec.name),
                                        None,
                                        None,
                                        "the key is null".into(),
                                    ),
                                );
                                continue;
                            }
                            let key_ok = crate::key_from_access_into_buf(
                                &mut access,
                                0,
                                pk_spec,
                                &pk_spec.ingested_dtype,
                                &mut st.key_buf,
                            )
                            .ok()
                            .and_then(|()| {
                                crate::read_key_from_buf_for_type(
                                    &mut st.key_buf.as_slice(),
                                    &pk_spec.ingested_dtype,
                                )
                                .ok()
                            })
                            .is_some();
                            if !key_ok {
                                let kt = cell_text(access.array(0)?, row);
                                record_refusal(
                                    &mut st.refusals,
                                    reasons::UNPARSABLE,
                                    make_sample(
                                        &table.name,
                                        Some(&pk_spec.name),
                                        kt,
                                        None,
                                        format!("key does not parse as {:?}", pk_spec.ingested_dtype),
                                    ),
                                );
                                continue;
                            }

                            let ts_ns = match (task.fixed_ts_ns, task.ts_proj_pos) {
                                (Some(ns), _) => ns,
                                (None, Some(pos)) => match read_ts_cell_ns(&access, pos, row) {
                                    Ok(Some(ns)) => ns,
                                    Ok(None) => {
                                        let kt = cell_text(access.array(0)?, row);
                                        record_refusal(
                                            &mut st.refusals,
                                            reasons::UNPARSABLE,
                                            make_sample(
                                                &table.name,
                                                Some(&task.proj_names[pos]),
                                                kt,
                                                None,
                                                format!("{} is null", task.proj_names[pos]),
                                            ),
                                        );
                                        continue;
                                    }
                                    Err(err) => {
                                        let kt = cell_text(access.array(0)?, row);
                                        record_refusal(
                                            &mut st.refusals,
                                            reasons::UNPARSABLE,
                                            make_sample(
                                                &table.name,
                                                Some(&task.proj_names[pos]),
                                                kt,
                                                None,
                                                format!("{err:#}"),
                                            ),
                                        );
                                        continue;
                                    }
                                },
                                (None, None) => unreachable!("validated timestamp source"),
                            };

                            let end_ts_ns = if let Some(end_pos) = task.end_proj_pos {
                                match read_ts_cell_ns(&access, end_pos, row) {
                                    Ok(Some(end_ns)) => {
                                        if end_ns < ts_ns {
                                            let kt = cell_text(access.array(0)?, row);
                                            record_refusal(
                                                &mut st.refusals,
                                                reasons::UNPARSABLE,
                                                make_sample(
                                                    &table.name,
                                                    Some(&task.proj_names[end_pos]),
                                                    kt,
                                                    Some(changed_at_text(ts_ns)),
                                                    format!(
                                                        "valid_to ({}) precedes valid_from ({})",
                                                        changed_at_text(end_ns),
                                                        changed_at_text(ts_ns),
                                                    ),
                                                ),
                                            );
                                            continue;
                                        }
                                        Some(end_ns)
                                    }
                                    Ok(None) => None,
                                    Err(err) => {
                                        let kt = cell_text(access.array(0)?, row);
                                        record_refusal(
                                            &mut st.refusals,
                                            reasons::UNPARSABLE,
                                            make_sample(
                                                &table.name,
                                                Some(&task.proj_names[end_pos]),
                                                kt,
                                                Some(changed_at_text(ts_ns)),
                                                format!("{err:#}"),
                                            ),
                                        );
                                        continue;
                                    }
                                }
                            } else {
                                None
                            };

                            st.values.clear();
                            let mut parse_err = false;
                            for (m, &col_idx) in cand_col_indices.iter().enumerate() {
                                match read_cell_value(&mut access, 1 + m, &table.columns[col_idx]) {
                                    Ok(v) => st.values.push(v),
                                    Err(err) => {
                                        let kt = cell_text(access.array(0)?, row);
                                        record_refusal(
                                            &mut st.refusals,
                                            reasons::UNPARSABLE,
                                            make_sample(
                                                &table.name,
                                                Some(&table.columns[col_idx].name),
                                                kt,
                                                Some(changed_at_text(ts_ns)),
                                                format!("{err:#}"),
                                            ),
                                        );
                                        parse_err = true;
                                        break;
                                    }
                                }
                            }
                            if parse_err {
                                continue;
                            }

                            let bucket =
                                (gxhash::gxhash64(&st.key_buf, 0) as usize) % num_buckets;
                            let buf = &mut st.staging[bucket];
                            StateKeyRec::write_parts_bin(
                                buf,
                                &st.key_buf,
                                ts_ns,
                                end_ts_ns,
                                task.snap_idx,
                                row_order,
                                &st.values,
                            )?;
                            if buf.len() >= buf_cap {
                                state_streams.write_chunk(bucket, buf)?;
                                buf.clear();
                            }
                        }
                    }
                    Ok(st)
                },
            )
            .try_for_each(|res| -> Result<()> {
                let mut st = res?;
                for (b, buf) in st.staging.iter_mut().enumerate() {
                    if !buf.is_empty() {
                        state_streams.write_chunk(b, buf)?;
                        buf.clear();
                    }
                }
                let mut out = shared_p1.lock();
                merge_refusal_maps(&mut out, st.refusals);
                Ok(())
            })
    })?;

    let mut state_stream_paths = state_streams.finish()?;
    let p1_refusals = shared_p1.into_inner();
    merge_refusals(gate_report, p1_refusals);

    // Pass 1B: Partition base table rows with the exact same hash function.
    let mut base_pass =
        pool.install(|| run_base_pass(t_idx, &plan, spill_dir, num_buckets, buf_cap))?;
    merge_refusals(gate_report, base_pass.refusals);

    if gate_report.status == VersionsStatus::Refused {
        let _ = fs::remove_dir_all(&raw_stage_out);
        let _ = fs::remove_dir_all(&final_stage_out);
        return Ok(());
    }

    // For timeless tables (`plan.create_idx.is_none()`), stage v0 rows with sentinel
    // `i64::MIN` during Pass 2 and patch them in Pass 3 once the minimum actual
    // transition tick across all entities is known (`ceil_ticks` never returns `i64::MIN`).
    let pass2_v0_fallback = if plan.create_idx.is_none() {
        i64::MIN
    } else {
        0
    };

    let roles = config_column_roles(config, table, options.allow_mutable_fkeys)?;
    let max_p2 = workers.min(num_buckets).clamp(1, PASS2_MAX_TOTAL_FDS / 5);
    let (pass2_workers, per_worker_budget) = if mem_budget_bytes < 16 * 1024 * 1024 {
        let pw = (mem_budget_bytes / (4 * 1024 * 1024)).clamp(1, max_p2);
        let budget = (mem_budget_bytes / pw).max(256 * 1024);
        (pw, budget)
    } else {
        let pw = (mem_budget_bytes / (16 * 1024 * 1024)).clamp(1, max_p2);
        let budget = (mem_budget_bytes / pw).max(16 * 1024 * 1024);
        (pw, budget)
    };
    let io_budget = Pass2IoBudget::from_budget(per_worker_budget, pass2_workers);
    let explicit_partitions = options.partitions.is_some();

    let bucket_inputs: Vec<Mutex<Option<(Option<PathBuf>, Option<PathBuf>)>>> = base_pass
        .streams
        .iter_mut()
        .zip(state_stream_paths.iter_mut())
        .map(|(bs, ss)| Mutex::new(Some((bs.take(), ss.take()))))
        .collect();
    let next_bucket = AtomicUsize::new(0);

    struct StateP2Outcome {
        paths: Vec<(usize, PathBuf)>,
        event_rows: u64,
        versioned_nodes: u64,
        changes: u64,
        mutated_mask: Vec<bool>,
        min_transition_tick: Option<i64>,
        refusals: BTreeMap<String, RefusalGroup>,
        dup_starts: u64,
        overlaps: u64,
    }

    let worker_results: Vec<Result<StateP2Outcome>> = pool.install(|| {
        (0..pass2_workers)
            .into_par_iter()
            .map(|worker_id| -> Result<StateP2Outcome> {
                let mut paths = Vec::new();
                let mut event_rows = 0u64;
                let mut versioned_nodes = 0u64;
                let mut changes = 0u64;
                let mut mutated_mask = vec![false; cand_col_indices.len()];
                let mut min_transition_tick: Option<i64> = None;
                let mut refusals = BTreeMap::new();
                let mut dup_starts = 0u64;
                let mut overlaps = 0u64;

                let mut shared_writer: Option<(PathBuf, ArrowWriter<File>, EventBatchBuilder)> = None;
                let props = WriterProperties::builder()
                    .set_compression(Compression::SNAPPY)
                    .build();

                let emit_row = |writer_opt: &mut Option<(PathBuf, ArrowWriter<File>, EventBatchBuilder)>,
                                file_path: &Path,
                                pk_val: &CellValue,
                                ts: i64,
                                vals: &[CellValue]|
                 -> Result<()> {
                    let (_, writer, builder) = match writer_opt.as_mut() {
                        Some(tuple) => tuple,
                        None => {
                            let file = File::create(file_path)?;
                            let w = ArrowWriter::try_new(file, plan.output_schema.clone(), Some(props.clone()))?;
                            let b = EventBatchBuilder::new(
                                &table.columns[pk_idx],
                                plan.event_time_unit,
                                &plan.mut_specs,
                                &plan.decimal_meta,
                                plan.output_schema.clone(),
                            )?;
                            writer_opt.insert((file_path.to_path_buf(), w, b))
                        }
                    };
                    builder.push_row(pk_val, ts, vals)?;
                    if builder.len() >= WRITE_BATCH_ROWS {
                        let batch = builder.finish_batch()?;
                        writer.write(&batch)?;
                    }
                    Ok(())
                };

                loop {
                    let bucket = next_bucket.fetch_add(1, AtomicOrdering::Relaxed);
                    if bucket >= bucket_inputs.len() {
                        break;
                    }
                    let Some((base_path, state_path)) = bucket_inputs[bucket].lock().take() else {
                        continue;
                    };
                    if base_path.is_none() && state_path.is_none() {
                        continue;
                    }

                    let (mut base_stream, base_used) = load_or_external_sort::<BaseRec>(
                        base_path,
                        per_worker_budget / 2,
                        &table_spill,
                        "base",
                        bucket,
                        run_seq,
                        clock,
                        io_budget,
                    )?;
                    let state_budget = per_worker_budget.saturating_sub(base_used).max(256 * 1024);
                    let (mut state_stream, _) = load_or_external_sort::<StateKeyRec>(
                        state_path,
                        state_budget,
                        &table_spill,
                        "state",
                        bucket,
                        run_seq,
                        clock,
                        io_budget,
                    )?;

                    let mut bucket_writer: Option<(PathBuf, ArrowWriter<File>, EventBatchBuilder)> = None;
                    let target_path = if explicit_partitions {
                        raw_stage_out.join(format!("part-{bucket:05}.parquet"))
                    } else {
                        raw_stage_out.join(format!("part-{worker_id:05}.parquet"))
                    };

                    while let Some(base) = base_stream.next()? {
                        // Drain any state keys strictly smaller than `base.pk_bytes` -> NEW_ROW.
                        while let Some(peek) = state_stream.peek()? {
                            if peek.pk_bytes.as_slice() >= base.pk_bytes.as_slice() {
                                break;
                            }
                            let rec = state_stream.next()?.expect("peeked state");
                            record_refusal(
                                &mut refusals,
                                reasons::NEW_ROW,
                                make_sample(
                                    &table.name,
                                    None,
                                    format_pk_bytes(&rec.pk_bytes, pk_spec),
                                    Some(changed_at_text(rec.ts_ns)),
                                    "no base row has this key".into(),
                                ),
                            );
                        }

                        // Detect duplicate base PKs.
                        let mut dup_base = false;
                        while let Some(peek) = base_stream.peek()? {
                            if peek.pk_bytes != base.pk_bytes {
                                break;
                            }
                            let dup = base_stream.next()?.expect("dup base");
                            record_refusal(
                                &mut refusals,
                                reasons::DUPLICATE_PKS,
                                make_sample(
                                    &table.name,
                                    Some(&pk_spec.name),
                                    Some(dup.pk_val.display_short()),
                                    None,
                                    "duplicate primary key in base table".into(),
                                ),
                            );
                            dup_base = true;
                        }

                        // Collect all state versions matching `base.pk_bytes`.
                        let mut raw_versions = Vec::new();
                        while let Some(peek) = state_stream.peek()? {
                            if peek.pk_bytes != base.pk_bytes {
                                break;
                            }
                            let rec = state_stream.next()?.expect("matching state");
                            raw_versions.push(EntityVersion {
                                ts_ns: rec.ts_ns,
                                end_ts_ns: rec.end_ts_ns,
                                snap_idx: rec.snap_idx,
                                values: rec.values,
                            });
                        }

                        if dup_base {
                            continue;
                        }

                        let create_tick = base
                            .create_time_ns
                            .map(|ns| {
                                floor_ticks(ns, clock)
                                    .context("base row create_time overflows index clock")
                            })
                            .transpose()?;
                        let v0_ts = create_tick.unwrap_or(pass2_v0_fallback);

                        let writer_slot = if explicit_partitions {
                            &mut bucket_writer
                        } else {
                            &mut shared_writer
                        };

                        if raw_versions.is_empty() {
                            if refusals.is_empty() && !cand_col_indices.is_empty() {
                                emit_row(writer_slot, &target_path, &base.pk_val, v0_ts, &base.values)?;
                                event_rows += 1;
                            }
                            continue;
                        }

                        let key_display = || Some(base.pk_val.display_short());
                        let Some(res) = validate_and_diff_entity(
                            prepared.kind,
                            &table.name,
                            cand_col_indices,
                            table,
                            &roles,
                            clock,
                            create_tick,
                            base.create_time_ns,
                            &key_display,
                            &base.values,
                            raw_versions,
                            &mut refusals,
                        ) else {
                            continue;
                        };
                        dup_starts += res.dup_starts;
                        overlaps += res.overlaps;

                        if res.transitions.is_empty() {
                            if refusals.is_empty() && !cand_col_indices.is_empty() {
                                emit_row(writer_slot, &target_path, &base.pk_val, v0_ts, &base.values)?;
                                event_rows += 1;
                            }
                            continue;
                        }

                        versioned_nodes += 1;
                        changes += res.cell_changes;
                        for &(_, tick, ref changed_m) in &res.transitions {
                            min_transition_tick =
                                Some(min_transition_tick.map_or(tick, |cur| cur.min(tick)));
                            for &m in changed_m {
                                mutated_mask[m] = true;
                            }
                        }

                        if refusals.is_empty() {
                            // Emit initial v0 state.
                            emit_row(
                                writer_slot,
                                &target_path,
                                &base.pk_val,
                                v0_ts,
                                &res.versions[0].values,
                            )?;
                            event_rows += 1;

                            // Collapse multiple transitions that ceil_ticks onto the same tick,
                            // emitting the state after the last transition at each distinct tick.
                            let mut t_idx_cur = 0usize;
                            while t_idx_cur < res.transitions.len() {
                                let tick = res.transitions[t_idx_cur].1;
                                let mut t_end = t_idx_cur + 1;
                                while t_end < res.transitions.len()
                                    && res.transitions[t_end].1 == tick
                                {
                                    t_end += 1;
                                }
                                let final_v_idx = res.transitions[t_end - 1].0;
                                emit_row(
                                    writer_slot,
                                    &target_path,
                                    &base.pk_val,
                                    tick,
                                    &res.versions[final_v_idx].values,
                                )?;
                                event_rows += 1;
                                t_idx_cur = t_end;
                            }
                        }
                    }

                    // Drain trailing state keys with no base row -> NEW_ROW.
                    while let Some(rec) = state_stream.next()? {
                        record_refusal(
                            &mut refusals,
                            reasons::NEW_ROW,
                            make_sample(
                                &table.name,
                                None,
                                format_pk_bytes(&rec.pk_bytes, pk_spec),
                                Some(changed_at_text(rec.ts_ns)),
                                "no base row has this key".into(),
                            ),
                        );
                    }

                    if let Some((path, mut writer, mut builder)) = bucket_writer.take() {
                        if refusals.is_empty() {
                            if builder.len() > 0 {
                                let batch = builder.finish_batch()?;
                                writer.write(&batch)?;
                            }
                            writer.close()?;
                            paths.push((bucket, path));
                        }
                    }
                }

                if let Some((path, mut writer, mut builder)) = shared_writer.take() {
                    if refusals.is_empty() {
                        if builder.len() > 0 {
                            let batch = builder.finish_batch()?;
                            writer.write(&batch)?;
                        }
                        writer.close()?;
                        paths.push((worker_id, path));
                    }
                }

                Ok(StateP2Outcome {
                    paths,
                    event_rows,
                    versioned_nodes,
                    changes,
                    mutated_mask,
                    min_transition_tick,
                    refusals,
                    dup_starts,
                    overlaps,
                })
            })
            .collect()
    });

    let mut raw_paths = Vec::new();
    let mut total_event_rows = 0u64;
    let mut total_versioned_nodes = 0u64;
    let mut total_changes = 0u64;
    let mut global_mutated_mask = vec![false; cand_col_indices.len()];
    let mut global_min_transition_tick: Option<i64> = None;
    let mut total_dup_starts = 0u64;
    let mut total_overlaps = 0u64;

    for res in worker_results {
        let wr = res?;
        merge_refusals(gate_report, wr.refusals);
        raw_paths.extend(wr.paths);
        total_event_rows += wr.event_rows;
        total_versioned_nodes += wr.versioned_nodes;
        total_changes += wr.changes;
        total_dup_starts += wr.dup_starts;
        total_overlaps += wr.overlaps;
        if let Some(t) = wr.min_transition_tick {
            global_min_transition_tick =
                Some(global_min_transition_tick.map_or(t, |cur| cur.min(t)));
        }
        for (a, b) in global_mutated_mask.iter_mut().zip(wr.mutated_mask) {
            *a |= b;
        }
    }

    if total_dup_starts > 0 {
        tracing::warn!(
            table = %table.name,
            duplicates = total_dup_starts,
            "SCD type 2 rows shared a key and valid_from with a later row; kept the later row"
        );
    }
    if total_overlaps > 0 {
        tracing::warn!(
            table = %table.name,
            overlaps = total_overlaps,
            "SCD type 2 versions overlapped the next version of their key; transition taken at next valid_from"
        );
    }

    if gate_report.status == VersionsStatus::Refused {
        let _ = fs::remove_dir_all(&raw_stage_out);
        let _ = fs::remove_dir_all(&final_stage_out);
        return Ok(());
    }

    // If no column actually mutated, do not create an event table (matching audit_log mode).
    let final_mut_positions: Vec<usize> = global_mutated_mask
        .iter()
        .enumerate()
        .filter_map(|(m, &changed)| changed.then_some(m))
        .collect();
    if final_mut_positions.is_empty() {
        let _ = fs::remove_dir_all(&raw_stage_out);
        let _ = fs::remove_dir_all(&final_stage_out);
        return Ok(());
    }

    let timeless_v0_ts = if plan.create_idx.is_none() {
        compute_timeless_v0_timestamp(plan.event_time_unit, global_min_transition_tick)?
    } else {
        0
    };

    let final_mut_col_indices: Vec<usize> = final_mut_positions
        .iter()
        .map(|&m| cand_col_indices[m])
        .collect();
    let final_decimal_meta: Vec<Option<(u8, i8)>> = final_mut_positions
        .iter()
        .map(|&m| plan.decimal_meta[m])
        .collect();
    let final_schema = Arc::new(build_event_schema(
        &table.columns[pk_idx],
        &event_time_col,
        event_time_unit,
        table,
        &final_mut_col_indices,
        &final_decimal_meta,
    ));

    raw_paths.sort_unstable_by_key(|(b, _)| *b);
    let all_mutated = final_mut_positions.len() == cand_col_indices.len();
    let needs_v0_patch = plan.create_idx.is_none();
    let mut final_paths = Vec::with_capacity(raw_paths.len().max(1));

    if raw_paths.is_empty() {
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        ArrowWriter::try_new(
            File::create(final_stage_out.join("part-00000.parquet"))?,
            final_schema.clone(),
            Some(props),
        )?
        .close()?;
        final_paths.push(
            final_out
                .join("part-00000.parquet")
                .to_string_lossy()
                .into_owned(),
        );
    } else if all_mutated && !needs_v0_patch {
        for (idx, (_, src)) in raw_paths.into_iter().enumerate() {
            let fname = format!("part-{idx:05}.parquet");
            fs::rename(&src, final_stage_out.join(&fname))?;
            final_paths.push(final_out.join(&fname).to_string_lossy().into_owned());
        }
    } else {
        // Stream-project only (pk, event_time, actually-mutated columns) into final_stage_out,
        // patching timeless v0 sentinel timestamps if needed.
        let mut keep_roots = Vec::with_capacity(2 + final_mut_positions.len());
        keep_roots.push(0usize);
        keep_roots.push(1usize);
        for &m in &final_mut_positions {
            keep_roots.push(2 + m);
        }
        let patch_v0 = needs_v0_patch.then_some((event_time_unit, timeless_v0_ts));
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        for (idx, (_, src)) in raw_paths.into_iter().enumerate() {
            let fname = format!("part-{idx:05}.parquet");
            let dst = final_stage_out.join(&fname);
            project_parquet_columns(&src, &dst, &keep_roots, &final_schema, &props, patch_v0)?;
            let _ = fs::remove_file(&src);
            final_paths.push(final_out.join(&fname).to_string_lossy().into_owned());
        }
    }
    let _ = fs::remove_dir_all(&raw_stage_out);

    let final_plan = build_table_plan(
        table,
        pk_idx,
        event_table_name.clone(),
        event_time_col,
        event_time_unit,
        final_mut_col_indices.clone(),
    )?;

    let mutated_columns: Vec<String> = final_mut_col_indices
        .iter()
        .map(|&i| table.columns[i].name.clone())
        .collect();
    let mut moved_fkeys = Vec::new();
    if let Some(base_mut) = updated_config
        .tables
        .iter_mut()
        .find(|t| t.name == table.name)
    {
        let mut_set: HashSet<&str> = mutated_columns.iter().map(String::as_str).collect();
        base_mut
            .columns
            .retain(|c| !mut_set.contains(c.name.as_str()));
        let (moved, kept): (Vec<FKeySpec>, Vec<FKeySpec>) = base_mut
            .fkeys
            .drain(..)
            .partition(|fk| mut_set.contains(fk.src_column.as_str()));
        base_mut.fkeys = kept;
        moved_fkeys = moved;
    }
    updated_config.tables.push(build_event_table_spec(
        &final_plan,
        config.timestamp_unit,
        final_paths.clone(),
        moved_fkeys,
    ));
    gate_report.tables.insert(
        table.name.clone(),
        TableCounts {
            changes: total_changes,
            nodes: total_versioned_nodes,
        },
    );
    summaries.insert(
        table.name.clone(),
        EventTableSummary {
            event_table: event_table_name,
            paths: final_paths,
            mutated_columns,
            base_rows: base_pass.base_rows,
            changes: total_changes,
            event_rows: total_event_rows,
            versioned_nodes: total_versioned_nodes,
            v0_timestamp: plan.create_idx.is_none().then_some(timeless_v0_ts),
            timestamp_unit: event_time_unit.token().to_string(),
        },
    );
    staged_tables.push((final_stage_out, final_out));
    Ok(())
}

fn patch_event_time_column(col: &ArrayRef, unit: TimestampUnit, v0_ts: i64) -> Result<ArrayRef> {
    let patched: ArrayRef = match unit {
        TimestampUnit::Seconds => {
            let arr = col
                .as_primitive_opt::<TimestampSecondType>()
                .ok_or_else(|| anyhow!("expected Timestamp(Second) event time column"))?;
            Arc::new(TimestampSecondArray::from_iter_values(
                arr.values()
                    .iter()
                    .map(|&v| if v == i64::MIN { v0_ts } else { v }),
            ))
        }
        TimestampUnit::Millis => {
            let arr = col
                .as_primitive_opt::<TimestampMillisecondType>()
                .ok_or_else(|| anyhow!("expected Timestamp(Millisecond) event time column"))?;
            Arc::new(TimestampMillisecondArray::from_iter_values(
                arr.values()
                    .iter()
                    .map(|&v| if v == i64::MIN { v0_ts } else { v }),
            ))
        }
        TimestampUnit::Micros => {
            let arr = col
                .as_primitive_opt::<TimestampMicrosecondType>()
                .ok_or_else(|| anyhow!("expected Timestamp(Microsecond) event time column"))?;
            Arc::new(TimestampMicrosecondArray::from_iter_values(
                arr.values()
                    .iter()
                    .map(|&v| if v == i64::MIN { v0_ts } else { v }),
            ))
        }
        TimestampUnit::Nanos => {
            let arr = col
                .as_primitive_opt::<TimestampNanosecondType>()
                .ok_or_else(|| anyhow!("expected Timestamp(Nanosecond) event time column"))?;
            Arc::new(TimestampNanosecondArray::from_iter_values(
                arr.values()
                    .iter()
                    .map(|&v| if v == i64::MIN { v0_ts } else { v }),
            ))
        }
    };
    Ok(patched)
}

fn project_parquet_columns(
    src: &Path,
    dst: &Path,
    keep_roots: &[usize],
    schema: &Arc<Schema>,
    props: &WriterProperties,
    patch_v0_ts: Option<(TimestampUnit, i64)>,
) -> Result<()> {
    let file = File::open(src)?;
    let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default())?;
    let mask = ProjectionMask::roots(metadata.parquet_schema(), keep_roots.iter().copied());
    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata)
        .with_projection(mask)
        .build()?;
    let mut writer = ArrowWriter::try_new(File::create(dst)?, schema.clone(), Some(props.clone()))?;
    for batch in reader {
        let batch = batch?;
        if let Some((unit, v0_ts)) = patch_v0_ts {
            let mut cols: Vec<ArrayRef> = batch.columns().to_vec();
            cols[1] = patch_event_time_column(&cols[1], unit, v0_ts)?;
            let patched = RecordBatch::try_new(schema.clone(), cols)?;
            writer.write(&patched)?;
        } else {
            writer.write(&batch)?;
        }
    }
    writer.close()?;
    Ok(())
}
