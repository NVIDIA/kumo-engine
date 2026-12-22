// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Input inspection, Parquet projection/validation, cell decoding, and shared
//! Pass 1 parallel row-group spilling for state-history ingestion.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use arrow_array::ArrayRef;
use arrow_buffer::i256;
use arrow_schema::{DataType, Schema};
use diskgraph_core::time::TimeUnit;
use diskgraph_rowpack::{
    ColumnEncoding, RowAccess, RowAccessHints, RowAccessStats, RowPackDecodeScratch,
    RowPackDecoder, ValueRef,
};
use parking_lot::Mutex;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use rayon::prelude::*;

use super::super::audit::{cell_text, is_null, text_at, timestamp_ns_at};
use super::super::event_table::{
    make_sample, merge_refusal_maps, merge_refusals, open_rg_reader, record_refusal,
    SharedBucketStreams, MAX_OPEN_BUCKET_WRITERS,
};
use super::super::event_types::{read_cell_value, value_ref_to_cell_value, CellValue};
use super::super::gate::{table_sample, StateHistorySpec};
use super::super::spec::parse_iso_timestamp_nanos;
use super::super::{changed_at_text, reasons, RefusalGroup, VersionsReport};
use super::TimelineKind;
use crate::graph_config::TableSpec;
use crate::mapping::Key;

struct HistoryFileEntry {
    path: String,
    fixed_ts_ns: Option<i128>,
    snap_idx: u32,
}

struct PreparedHistoryKind<'a> {
    kind: TimelineKind,
    file_entries: Vec<HistoryFileEntry>,
    ts_col_name: Option<&'a str>,
    end_col_name: Option<&'a str>,
    special_cols: HashSet<&'a str>,
}

#[derive(Clone)]
pub(super) struct StateRgTask {
    pub(super) path: String,
    pub(super) metadata: ArrowReaderMetadata,
    pub(super) rg_idx: usize,
    pub(super) base_row_order: u64,
    pub(super) fixed_ts_ns: Option<i128>,
    pub(super) snap_idx: u32,
    pub(super) proj_names: Vec<String>,
    pub(super) ts_proj_pos: Option<usize>,
    pub(super) end_proj_pos: Option<usize>,
}

pub(super) struct PreparedStateInput {
    pub(super) kind: TimelineKind,
    pub(super) cand_col_indices: Vec<usize>,
    pub(super) tasks: Vec<StateRgTask>,
    pub(super) total_file_bytes: u64,
}

pub(super) struct ExtractedStateRow<'a> {
    pub(super) key: Key,
    pub(super) key_bytes: &'a [u8],
    pub(super) ts_ns: i128,
    pub(super) end_ts_ns: Option<i128>,
    pub(super) snap_idx: u32,
    pub(super) row_order: u64,
    pub(super) values: &'a [CellValue],
}

fn resolve_history_kind(history: &StateHistorySpec) -> Result<PreparedHistoryKind<'_>> {
    let mut special_cols = HashSet::new();
    let plain_entries = |paths: &[String]| {
        paths
            .iter()
            .map(|p| HistoryFileEntry {
                path: p.clone(),
                fixed_ts_ns: None,
                snap_idx: 0,
            })
            .collect()
    };
    match history {
        StateHistorySpec::Snapshots(snap) => {
            if let Some(times) = &snap.times {
                let parsed: Vec<(usize, i128)> = times
                    .iter()
                    .enumerate()
                    .map(|(i, t)| Ok((i, parse_iso_timestamp_nanos(t)?)))
                    .collect::<Result<_>>()?;
                let mut order = parsed.clone();
                order.sort_by_key(|&(_, ns)| ns);
                let mut snap_idx_by_pos = vec![0u32; times.len()];
                for (chron_idx, &(orig_idx, _)) in order.iter().enumerate() {
                    snap_idx_by_pos[orig_idx] = chron_idx as u32;
                }
                let file_entries = snap
                    .paths
                    .iter()
                    .enumerate()
                    .map(|(i, p)| HistoryFileEntry {
                        path: p.clone(),
                        fixed_ts_ns: Some(parsed[i].1),
                        snap_idx: snap_idx_by_pos[i],
                    })
                    .collect();
                Ok(PreparedHistoryKind {
                    kind: TimelineKind::DatedSnapshots {
                        num_snaps: times.len() as u32,
                    },
                    file_entries,
                    ts_col_name: None,
                    end_col_name: None,
                    special_cols,
                })
            } else {
                let ts_col = snap
                    .snapshot_time
                    .as_deref()
                    .expect("validated snapshot_time");
                special_cols.insert(ts_col);
                Ok(PreparedHistoryKind {
                    kind: TimelineKind::TimestampedSnapshots,
                    file_entries: plain_entries(&snap.paths),
                    ts_col_name: Some(ts_col),
                    end_col_name: None,
                    special_cols,
                })
            }
        }
        StateHistorySpec::Scd2(scd2) => {
            special_cols.insert(scd2.valid_from.as_str());
            special_cols.insert(scd2.valid_to.as_str());
            Ok(PreparedHistoryKind {
                kind: TimelineKind::Scd2,
                file_entries: plain_entries(&scd2.paths),
                ts_col_name: Some(scd2.valid_from.as_str()),
                end_col_name: Some(scd2.valid_to.as_str()),
                special_cols,
            })
        }
    }
}

fn resolve_required_special_col(
    schema: &Schema,
    col_name: Option<&str>,
    label: &str,
    path: &str,
    table_name: &str,
    proj_names: &mut Vec<String>,
    report: &mut VersionsReport,
) -> std::result::Result<Option<usize>, ()> {
    let Some(name) = col_name else {
        return Ok(None);
    };
    if schema.index_of(name).is_ok() {
        let pos = proj_names.len();
        proj_names.push(name.to_string());
        Ok(Some(pos))
    } else {
        report.refuse(
            reasons::COLUMN_MISMATCH,
            make_sample(
                table_name,
                Some(name),
                None,
                None,
                format!("history file {path} is missing {label} column '{name}'"),
            ),
        );
        Err(())
    }
}

pub(super) fn prepare_state_input(
    table: &TableSpec,
    pk_idx: usize,
    history: &StateHistorySpec,
    report: &mut VersionsReport,
) -> Result<Option<PreparedStateInput>> {
    history.validate(&table.name)?;
    let pk_col = &table.columns[pk_idx];
    let pk_src_name = pk_col.source_name.as_deref().unwrap_or(&pk_col.name);
    let ignore_set: HashSet<&str> = history
        .ignore_columns()
        .iter()
        .map(String::as_str)
        .collect();
    let hist = resolve_history_kind(history)?;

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
                && !hist.special_cols.contains(col.name.as_str())
                && !hist.special_cols.contains(src)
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
    allowed_file_cols.extend(ignore_set.iter().copied());
    allowed_file_cols.extend(hist.special_cols.iter().copied());

    let mut tasks = Vec::new();
    let mut base_row_order = 0u64;
    let mut total_file_bytes = 0u64;
    let mut refused = false;

    for entry in hist.file_entries {
        let path = entry.path;
        total_file_bytes =
            total_file_bytes.saturating_add(fs::metadata(&path).map(|m| m.len()).unwrap_or(0));
        let file = File::open(&path)
            .with_context(|| format!("open history file {path} for table '{}'", table.name))?;
        let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default())
            .with_context(|| format!("read history parquet metadata {path}"))?;
        let schema = metadata.schema();

        let resolve_col = |logical: &str, src: &str| {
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

        let mut resolve_special = |col_name, label| match resolve_required_special_col(
            schema,
            col_name,
            label,
            &path,
            &table.name,
            &mut proj_names,
            report,
        ) {
            Ok(pos) => pos,
            Err(()) => {
                refused = true;
                file_missing = true;
                None
            }
        };
        let ts_proj_pos = resolve_special(hist.ts_col_name, "timestamp");
        let end_proj_pos = resolve_special(hist.end_col_name, "valid_to");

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
                    fixed_ts_ns: entry.fixed_ts_ns,
                    snap_idx: entry.snap_idx,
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
        kind: hist.kind,
        cand_col_indices,
        tasks,
        total_file_bytes,
    }))
}

/// Parse a decimal string formatted by `diskgraph_rowpack::format_decimal_i128` / `format_decimal_i256`
/// back into the unscaled integer digit string at `scale`.
fn unscale_formatted_decimal_digits(text: &str, scale: i32) -> String {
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
                digits.extend(std::iter::repeat_n('0', scale - frac.len()));
            } else {
                digits.push_str(&frac[..scale]);
            }
        } else {
            digits.push_str(body);
            digits.extend(std::iter::repeat_n('0', scale));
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
        digits.push_str(body.split('.').next().unwrap_or(body));
    }
    digits
}

pub(super) fn decode_base_cell_value(
    decoder: &RowPackDecoder,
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
                    let digits = unscale_formatted_decimal_digits(s, scale);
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
pub(super) fn read_ts_cell_ns(
    access: &RowAccess<'_>,
    col_idx: usize,
    row: usize,
) -> Result<Option<i128>> {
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

fn read_row_timestamps(
    access: &RowAccess<'_>,
    task: &StateRgTask,
    row: usize,
    table_name: &str,
    refusals: &mut BTreeMap<String, RefusalGroup>,
) -> Result<Option<(i128, Option<i128>)>> {
    let mut refuse_ts = |col: &str, at: Option<i128>, detail: String| -> Result<()> {
        let kt = cell_text(access.array(0)?, row);
        record_refusal(
            refusals,
            reasons::UNPARSABLE,
            make_sample(table_name, Some(col), kt, at.map(changed_at_text), detail),
        );
        Ok(())
    };

    let ts_ns = match (task.fixed_ts_ns, task.ts_proj_pos) {
        (Some(ns), _) => ns,
        (None, Some(pos)) => match read_ts_cell_ns(access, pos, row) {
            Ok(Some(ns)) => ns,
            Ok(None) => {
                refuse_ts(
                    &task.proj_names[pos],
                    None,
                    format!("{} is null", task.proj_names[pos]),
                )?;
                return Ok(None);
            }
            Err(err) => {
                refuse_ts(&task.proj_names[pos], None, format!("{err:#}"))?;
                return Ok(None);
            }
        },
        (None, None) => unreachable!("validated timestamp source"),
    };

    let end_ts_ns = if let Some(end_pos) = task.end_proj_pos {
        match read_ts_cell_ns(access, end_pos, row) {
            Ok(Some(end_ns)) if end_ns < ts_ns => {
                refuse_ts(
                    &task.proj_names[end_pos],
                    Some(ts_ns),
                    format!(
                        "valid_to ({}) precedes valid_from ({})",
                        changed_at_text(end_ns),
                        changed_at_text(ts_ns),
                    ),
                )?;
                return Ok(None);
            }
            Ok(opt) => opt,
            Err(err) => {
                refuse_ts(&task.proj_names[end_pos], Some(ts_ns), format!("{err:#}"))?;
                return Ok(None);
            }
        }
    } else {
        None
    };

    Ok(Some((ts_ns, end_ts_ns)))
}

/// Shared Pass 1 parallel Parquet row-group scanner & LZ4 bucket spiller used by both
/// `versions` mode (partitioned by shard) and `event_table` mode (partitioned by hash bucket).
#[allow(clippy::too_many_arguments)]
pub(super) fn spill_state_row_groups<F>(
    table: &TableSpec,
    pk_idx: usize,
    pk_hint: &RowAccessHints,
    cand_hints: &[RowAccessHints],
    prepared: &PreparedStateInput,
    spill_dir: &Path,
    stream_prefix: &'static str,
    num_buckets: usize,
    buf_cap: usize,
    report: &mut VersionsReport,
    write_row: F,
) -> Result<Vec<Option<PathBuf>>>
where
    F: Fn(
            ExtractedStateRow<'_>,
            &RowAccess<'_>,
            usize,
            &mut Vec<Vec<u8>>,
            &mut BTreeMap<String, RefusalGroup>,
        ) -> Result<Option<usize>>
        + Sync,
{
    let streams = SharedBucketStreams::new(
        spill_dir.to_path_buf(),
        stream_prefix,
        num_buckets,
        num_buckets <= MAX_OPEN_BUCKET_WRITERS,
    );
    let pk_spec = &table.columns[pk_idx];
    let cand_col_indices = &prepared.cand_col_indices;
    let shared_refusals = Mutex::new(BTreeMap::<String, RefusalGroup>::new());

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
                staging: (0..num_buckets).map(|_| Vec::new()).collect(),
                key_buf: Vec::new(),
                values: Vec::with_capacity(cand_col_indices.len()),
                refusals: BTreeMap::new(),
            },
            |mut st, task| -> Result<Pass1Worker> {
                let mut hints = Vec::with_capacity(task.proj_names.len());
                hints.push(pk_hint.clone());
                hints.extend_from_slice(cand_hints);
                hints.resize_with(task.proj_names.len(), RowAccessHints::default);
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
                                    &table.name,
                                    Some(&pk_spec.name),
                                    kt,
                                    None,
                                    format!("key does not parse as {:?}", pk_spec.ingested_dtype),
                                ),
                            );
                            continue;
                        };

                        let Some((ts_ns, end_ts_ns)) =
                            read_row_timestamps(&access, task, row, &table.name, &mut st.refusals)?
                        else {
                            continue;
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

                        let extracted = ExtractedStateRow {
                            key,
                            key_bytes: &st.key_buf,
                            ts_ns,
                            end_ts_ns,
                            snap_idx: task.snap_idx,
                            row_order,
                            values: &st.values,
                        };
                        if let Some(bucket) =
                            write_row(extracted, &access, row, &mut st.staging, &mut st.refusals)?
                        {
                            if st.staging[bucket].len() >= buf_cap {
                                streams.write_chunk(bucket, &st.staging[bucket])?;
                                st.staging[bucket].clear();
                            }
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
                    streams.write_chunk(b, buf)?;
                    buf.clear();
                }
            }
            if !st.refusals.is_empty() {
                merge_refusal_maps(&mut shared_refusals.lock(), st.refusals);
            }
            Ok(())
        })?;

    let paths = streams.finish()?;
    merge_refusals(report, shared_refusals.into_inner());
    Ok(paths)
}
