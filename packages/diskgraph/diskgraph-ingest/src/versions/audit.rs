// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Context, Result};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Date64Type, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType,
};
use arrow_array::{Array, ArrayRef, StringArray};
use arrow_schema::{DataType, TimeUnit as ArrowTimeUnit};
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_core::time::{convert_trunc, TimeUnit};
use diskgraph_index::graph::TableReader;
use diskgraph_rowpack::{
    RowAccess, RowAccessHints, RowAccessStats, RowPackDecodeScratch, ValueRef,
};
use lz4_flex::frame::{FrameDecoder, FrameEncoder};
use parking_lot::Mutex;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
};
use parquet::arrow::ProjectionMask;
use rayon::prelude::*;
use serde_json::Value as JsonValue;
use tempfile::TempDir;

use super::gate::{GatedTable, Refusal, NULL_VALUE};
use super::roles::{column_roles_with_fkeys, ColumnRoles};
use super::spec::AuditLogSpec;
use super::{
    changed_at_text, reasons, CellChange, MultiFrameDecoder, RefusalSample, VersionsOptions,
    VersionsReport,
};
use crate::graph_config::{GraphConfig, TableSpec};

pub(super) const DEFAULT_VERSIONS_MEM_BUDGET_MB: usize = 512;
const SPILL_RECORD_HEADER_BYTES: usize = 44;
const SPILL_NULL_STR_LEN: u32 = u32::MAX;
const SPILL_WRITE_BUF_BYTES: usize = 32 * 1024;

pub(super) fn versions_mem_budget_bytes(options: &VersionsOptions) -> Result<usize> {
    let mb = match options.mem_budget_mb {
        Some(0) => bail!("mem_budget_mb must be >= 1"),
        Some(mb) => mb,
        None => DEFAULT_VERSIONS_MEM_BUDGET_MB,
    };
    Ok(mb.saturating_mul(1024 * 1024))
}

type Dictionary = gxhash::HashMap<Box<str>, (u32, u64)>;

struct CheckedRow<'b> {
    cell: Cell,
    old_value: Option<&'b str>,
    new_value: Option<&'b str>,
}

struct Cell {
    node_id: u64,
    column_index: usize,
    raw: i128,
}

#[derive(Default)]
struct KeyMemo {
    key: Option<Vec<u8>>,
    node_id: Option<u64>,
    base: Option<(bool, Option<i64>)>,
}

#[derive(Default)]
struct TablePart {
    changes: Vec<CellChange>,
    values: Vec<Dictionary>,
}

impl TablePart {
    fn merge_into(mut self, mut other: TablePart) -> Result<Self> {
        if other.changes.is_empty() {
            return Ok(self);
        }
        if self.changes.is_empty() {
            return Ok(other);
        }
        if other.changes.len() > self.changes.len() {
            std::mem::swap(&mut self, &mut other);
        }
        let TablePart { changes, values } = other;
        self.values.resize_with(values.len(), Dictionary::default);
        let mut ids = Vec::with_capacity(values.len());
        for (all, part) in self.values.iter_mut().zip(values) {
            let mut part_ids = vec![0u32; part.len()];
            for (text, (old_id, pos)) in part {
                part_ids[old_id as usize] = intern_owned(all, text, pos)?;
            }
            ids.push(part_ids);
        }
        self.changes.reserve(changes.len());
        for mut change in changes {
            let ids = &ids[change.column_index as usize];
            for id in [&mut change.old_value, &mut change.new_value] {
                if *id != NULL_VALUE {
                    *id = ids[*id as usize];
                }
            }
            self.changes.push(change);
        }
        Ok(self)
    }
}

pub(super) struct AuditTable<'a> {
    name: &'a str,
    table: &'a TableSpec,
    pk_idx: usize,
    reader: &'a TableReader,
    roles: ColumnRoles,
    col_indices: gxhash::HashMap<&'a str, usize>,
    create_idx: Option<usize>,
    clock: TimeUnit,
    access: RowAccess<'static>,
    buf: Vec<u8>,
    memo: KeyMemo,
    scratch: RowPackDecodeScratch,
}

impl<'a> AuditTable<'a> {
    pub(super) fn new(
        table: &'a TableSpec,
        pk_idx: usize,
        reader: &'a TableReader,
        config: &GraphConfig,
        metadata: &DatasetMetadata,
        allow_mutable_fkeys: bool,
    ) -> Result<Self> {
        let mut hints = vec![RowAccessHints::default(); 5];
        hints[0] = crate::build_row_access_hints(table).swap_remove(pk_idx);
        let col_indices = table
            .columns
            .iter()
            .enumerate()
            .map(|(idx, c)| (c.name.as_str(), idx))
            .collect();
        Ok(Self {
            name: &table.name,
            table,
            pk_idx,
            reader,
            roles: column_roles_with_fkeys(config, metadata, table, allow_mutable_fkeys)?,
            col_indices,
            create_idx: table
                .create_time
                .as_ref()
                .and_then(|time| table.columns.iter().position(|c| &c.name == time)),
            clock: metadata.timestamp_unit,
            access: RowAccess::new(hints, RowAccessStats::new(None))
                .with_clock(TimeUnit::Nanoseconds),
            buf: Vec::new(),
            memo: KeyMemo::default(),
            scratch: RowPackDecodeScratch::default(),
        })
    }

    fn part(&self) -> TablePart {
        TablePart {
            changes: Vec::new(),
            values: vec![Dictionary::default(); self.table.columns.len()],
        }
    }

    fn check_row<'b>(
        &mut self,
        row: usize,
        plain: &'b [ArrayRef],
        roles: &[&String; 5],
        report: &mut VersionsReport,
    ) -> Result<Option<CheckedRow<'b>>> {
        self.access.set_row(row);
        let text = |role: usize| {
            text_at(&plain[role], row).with_context(|| format!("audit log column {}", roles[role]))
        };
        let column = text(2)?;
        let old_value = text(3)?;
        let new_value = text(4)?;
        match self.check(row, column)? {
            Ok(cell) => Ok(Some(CheckedRow {
                cell,
                old_value,
                new_value,
            })),
            Err((reason, detail)) => {
                let times = self.access.array(1)?;
                let time = changed_at_nanos(&self.access, row).map(changed_at_text);
                let sample = RefusalSample {
                    table: self.name.to_string(),
                    column: column.map(str::to_string),
                    key: cell_text(self.access.array(0)?, row),
                    changed_at: time.or_else(|| cell_text(times, row)),
                    detail,
                };
                report.refuse(reason, sample);
                Ok(None)
            }
        }
    }

    fn row(
        &mut self,
        row: usize,
        row_order: u64,
        plain: &[ArrayRef],
        roles: &[&String; 5],
        report: &mut VersionsReport,
        part: &mut TablePart,
    ) -> Result<()> {
        let Some(CheckedRow {
            cell,
            old_value,
            new_value,
        }) = self.check_row(row, plain, roles, report)?
        else {
            return Ok(());
        };
        let values = &mut part.values[cell.column_index];
        let old_pos = row_order << 1;
        let new_pos = old_pos | 1;
        let change = CellChange {
            node_id: cell.node_id,
            raw_changed_at: cell.raw,
            row_order,
            old_value: intern(values, old_value, old_pos)?,
            new_value: intern(values, new_value, new_pos)?,
            column_index: cell.column_index as u32,
        };
        part.changes.push(change);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn row_streaming(
        &mut self,
        row: usize,
        row_order: u64,
        plain: &[ArrayRef],
        roles: &[&String; 5],
        report: &mut VersionsReport,
        shard_buckets: &mut [(usize, Vec<u8>, u64)],
        col_touched: &mut [bool],
    ) -> Result<usize> {
        let Some(CheckedRow {
            cell,
            old_value,
            new_value,
        }) = self.check_row(row, plain, roles, report)?
        else {
            return Ok(0);
        };
        let (src_shard, _local) = self.reader.shard_for_node(cell.node_id).ok_or_else(|| {
            anyhow!(
                "table {} node {} out of shard range",
                self.name,
                cell.node_id
            )
        })?;
        col_touched[cell.column_index] = true;
        let (_, buf, count) = &mut shard_buckets[src_shard];
        let written = append_spill_record(
            buf,
            cell.node_id,
            cell.raw,
            row_order,
            cell.column_index as u32,
            old_value,
            new_value,
        )?;
        *count += 1;
        Ok(written)
    }

    fn check(
        &mut self,
        row: usize,
        column: Option<&str>,
    ) -> Result<std::result::Result<Cell, Refusal>> {
        let refuse = |reason: &'static str, detail: String| Ok(Err((reason, detail)));
        if is_null(self.access.array(0)?, row) {
            return refuse(reasons::NEW_ROW, "the key is null".into());
        }
        let (table, reader) = (self.table, self.reader);
        let pk = &table.columns[self.pk_idx];
        let parsed = crate::key_from_access_into_buf(
            &mut self.access,
            0,
            pk,
            &pk.ingested_dtype,
            &mut self.buf,
        )
        .is_ok();
        if !parsed || self.memo.key.as_ref() != Some(&self.buf) {
            let key = parsed.then(|| {
                crate::read_key_from_buf_for_type(&mut self.buf.as_slice(), &pk.ingested_dtype)
            });
            let Some(Ok(key)) = key else {
                let detail = format!("the key does not parse as {:?}", pk.ingested_dtype);
                return refuse(reasons::UNPARSABLE, detail);
            };
            self.memo.node_id = reader.node_id_from_pk(&crate::mapping::to_index_key(&key))?;
            self.memo.key.get_or_insert_default().clone_from(&self.buf);
            self.memo.base = None;
        }
        let Some(node_id) = self.memo.node_id else {
            return refuse(reasons::NEW_ROW, "no base row has this key".into());
        };
        let Some(column) = column else {
            return refuse(reasons::NEW_COLUMN, "the column name is null".into());
        };
        if let Some(&(reason, role)) = self.roles.get(column) {
            return refuse(reason, format!("{column} is {role} of table {}", self.name));
        }
        let Some(&column_index) = self.col_indices.get(column) else {
            let detail = format!("{} has no column {column}", self.name);
            return refuse(reasons::NEW_COLUMN, detail);
        };
        let Some(raw) = changed_at_nanos(&self.access, row) else {
            let detail = "changed_at is null or does not parse as a time".into();
            return refuse(reasons::UNPARSABLE, detail);
        };
        let Some(tick) = ceil_ticks(raw, self.clock) else {
            let detail = "changed_at is outside the index clock".into();
            return refuse(reasons::UNPARSABLE, detail);
        };
        let (empty, create) = match self.memo.base {
            Some(cached) => cached,
            None => {
                let view = reader.edges_for_node(node_id)?;
                let base = view.node_data()?.filter(|base| !base.is_empty());
                let create = match base {
                    Some(base) => self.create_tick(base)?,
                    None => None,
                };
                *self.memo.base.insert((base.is_none(), create))
            }
        };
        if empty {
            let detail = format!("node {node_id} stores no row");
            return refuse(reasons::EMPTY_BASE_ROW, detail);
        }
        if let Some(create) = create {
            if tick <= create {
                let detail = format!("change tick {tick} is not after create tick {create}");
                return refuse(reasons::NOT_AFTER_CREATE_TIME, detail);
            }
        }
        Ok(Ok(Cell {
            node_id,
            column_index,
            raw,
        }))
    }

    fn create_tick(&mut self, base: &[u8]) -> Result<Option<i64>> {
        let (Some(idx), Some(decoder)) = (self.create_idx, self.reader.node_data_decoder()) else {
            return Ok(None);
        };
        let value = decoder.decode_column_value(base, idx, &mut self.scratch)?;
        Ok(match value {
            ValueRef::Timestamp(ticks) => Some(ticks),
            ValueRef::Date(days) => {
                Some(convert_trunc(i64::from(days), TimeUnit::Days, self.clock))
            }
            _ => None,
        })
    }
}

fn resolve_columns(
    audit: &AuditLogSpec,
    path: &str,
    metadata: &ArrowReaderMetadata,
) -> Result<Vec<usize>> {
    let roles = [
        &audit.key,
        &audit.changed_at,
        &audit.column,
        &audit.old_value,
        &audit.new_value,
    ];
    let schema = metadata.schema();
    roles
        .into_iter()
        .chain(&audit.table)
        .map(|name| {
            schema
                .index_of(name)
                .map_err(|_| anyhow!("audit log {path} has no column {name}"))
        })
        .collect()
}

fn collect_row_groups(
    audit: &AuditLogSpec,
) -> Result<Vec<(&String, ArrowReaderMetadata, usize, u64)>> {
    let mut groups = Vec::new();
    let mut first_row = 0u64;
    for path in &audit.paths {
        let file = File::open(path).with_context(|| format!("open audit log {path}"))?;
        let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default())
            .with_context(|| format!("read audit log {path}"))?;
        resolve_columns(audit, path, &metadata)?;
        for (group, meta) in metadata.metadata().row_groups().iter().enumerate() {
            groups.push((path, metadata.clone(), group, first_row));
            first_row += meta.num_rows() as u64;
        }
    }
    Ok(groups)
}

pub(super) struct AuditShardBucket {
    mem: Vec<u8>,
    spill_path: Option<PathBuf>,
    spilled_bytes: u64,
    record_count: u64,
}

impl AuditShardBucket {
    fn new() -> Self {
        Self {
            mem: Vec::new(),
            spill_path: None,
            spilled_bytes: 0,
            record_count: 0,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.record_count == 0
    }

    fn spill(
        &mut self,
        spill_dir: &Mutex<Option<TempDir>>,
        spill_parent: &Path,
        bucket_idx: usize,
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
                                .prefix(".versions-audit-spill-")
                                .tempdir_in(spill_parent)?,
                        ),
                    };
                    dir.path().join(format!("bucket-{bucket_idx:06}.lz4"))
                };
                self.spill_path = Some(path.clone());
                path
            }
        };
        let drained = std::mem::take(&mut self.mem);
        let freed = drained.len();
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let cap = SPILL_WRITE_BUF_BYTES.min(freed.max(4096));
        let mut encoder = FrameEncoder::new(BufWriter::with_capacity(cap, file));
        encoder.write_all(&drained)?;
        let mut inner = encoder.finish()?;
        inner.flush()?;
        self.spilled_bytes += freed as u64;
        Ok(freed)
    }

    pub(super) fn into_gated_shard(self, num_cols: usize) -> Result<GatedTable> {
        let mut changes = Vec::with_capacity(usize::try_from(self.record_count)?);
        let mut dicts: Vec<gxhash::HashMap<Box<str>, u32>> =
            (0..num_cols).map(|_| gxhash::HashMap::default()).collect();
        let mut str_buf = Vec::new();

        if let Some(path) = &self.spill_path {
            let file = File::open(path)?;
            let mut reader = BufReader::new(MultiFrameDecoder(FrameDecoder::new(BufReader::new(
                file,
            ))));
            decode_spill_records(&mut reader, &mut changes, &mut dicts, &mut str_buf)?;
            drop(reader);
            let _ = std::fs::remove_file(path);
        }
        if !self.mem.is_empty() {
            let mut cursor = Cursor::new(self.mem);
            decode_spill_records(&mut cursor, &mut changes, &mut dicts, &mut str_buf)?;
        }
        ensure!(
            changes.len() as u64 == self.record_count,
            "decoded {} records from audit shard bucket, expected {}",
            changes.len(),
            self.record_count
        );

        let mut values = Vec::with_capacity(num_cols);
        for dict in dicts {
            let mut col_vals: Vec<Option<Box<str>>> = vec![None; dict.len()];
            for (text, id) in dict {
                col_vals[id as usize] = Some(text);
            }
            values.push(
                col_vals
                    .into_iter()
                    .map(|v| v.expect("dense shard dictionary ids"))
                    .collect(),
            );
        }
        Ok(GatedTable { changes, values })
    }
}

pub(super) struct FinishedAuditSpill {
    pub table_buckets: Vec<Vec<AuditShardBucket>>,
    pub table_changed: Vec<Vec<bool>>,
    pub _spill_dir: Option<TempDir>,
}

pub(super) struct AuditSpillCollector {
    table_offsets: Vec<usize>,
    shard_counts: Vec<usize>,
    col_touched: Vec<Vec<AtomicBool>>,
    buckets: Vec<Mutex<AuditShardBucket>>,
    bucket_bytes: Vec<AtomicUsize>,
    buffered_bytes: AtomicUsize,
    spill_budget_bytes: usize,
    local_flush_threshold: usize,
    spill_parent: PathBuf,
    spill_dir: Mutex<Option<TempDir>>,
}

impl AuditSpillCollector {
    pub(super) fn new(
        table_shards_and_cols: &[(usize, usize)],
        spill_parent: &Path,
        spill_budget_bytes: usize,
    ) -> Self {
        let mut table_offsets = Vec::with_capacity(table_shards_and_cols.len());
        let mut shard_counts = Vec::with_capacity(table_shards_and_cols.len());
        let mut col_touched = Vec::with_capacity(table_shards_and_cols.len());
        let mut total_buckets = 0usize;
        for &(shards, cols) in table_shards_and_cols {
            table_offsets.push(total_buckets);
            shard_counts.push(shards);
            total_buckets += shards;
            col_touched.push((0..cols).map(|_| AtomicBool::new(false)).collect());
        }
        let num_threads = rayon::current_num_threads().max(1);
        let min_flush = (4 * 1024).min(spill_budget_bytes.max(1));
        let local_flush_threshold =
            (spill_budget_bytes / (num_threads * 4)).clamp(min_flush, 2 * 1024 * 1024);
        Self {
            table_offsets,
            shard_counts,
            col_touched,
            buckets: (0..total_buckets)
                .map(|_| Mutex::new(AuditShardBucket::new()))
                .collect(),
            bucket_bytes: (0..total_buckets).map(|_| AtomicUsize::new(0)).collect(),
            buffered_bytes: AtomicUsize::new(0),
            spill_budget_bytes,
            local_flush_threshold,
            spill_parent: spill_parent.to_path_buf(),
            spill_dir: Mutex::new(None),
        }
    }

    fn flush_local(&self, local_buckets: &mut [(usize, Vec<u8>, u64)]) -> Result<()> {
        let mut any_added = false;
        for (global_idx, local, count) in local_buckets.iter_mut() {
            if local.is_empty() {
                continue;
            }
            let added = local.len();
            let mut bucket = self.buckets[*global_idx].lock();
            if bucket.mem.is_empty() {
                bucket.mem = std::mem::take(local);
            } else {
                bucket.mem.extend_from_slice(local);
                local.clear();
                if local.capacity() > self.local_flush_threshold {
                    local.shrink_to(0);
                }
            }
            bucket.record_count += *count;
            *count = 0;
            self.bucket_bytes[*global_idx].store(bucket.mem.len(), Ordering::Relaxed);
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
                .bucket_bytes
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
                self.bucket_bytes[idx].store(0, Ordering::Relaxed);
                continue;
            }
            let freed = bucket.spill(&self.spill_dir, &self.spill_parent, idx)?;
            self.bucket_bytes[idx].store(0, Ordering::Relaxed);
            if freed > 0 {
                self.buffered_bytes.fetch_sub(freed, Ordering::AcqRel);
            }
            drop(bucket);
        }
        Ok(())
    }

    fn merge_col_touched(&self, table_idx: usize, touched: &[bool]) {
        for (slot, &flag) in self.col_touched[table_idx].iter().zip(touched) {
            if flag {
                slot.store(true, Ordering::Relaxed);
            }
        }
    }

    pub(super) fn finish_writing(self) -> Result<FinishedAuditSpill> {
        let mut all_buckets = Vec::with_capacity(self.buckets.len());
        for mutex in self.buckets {
            all_buckets.push(mutex.into_inner());
        }
        let mut iter = all_buckets.into_iter();
        let mut table_buckets = Vec::with_capacity(self.shard_counts.len());
        for &shards in &self.shard_counts {
            table_buckets.push(iter.by_ref().take(shards).collect());
        }
        let table_changed = self
            .col_touched
            .into_iter()
            .map(|cols| cols.into_iter().map(AtomicBool::into_inner).collect())
            .collect();
        let spill_dir = self.spill_dir.into_inner();
        Ok(FinishedAuditSpill {
            table_buckets,
            table_changed,
            _spill_dir: spill_dir,
        })
    }
}

fn append_spill_record(
    buf: &mut Vec<u8>,
    node_id: u64,
    raw_changed_at: i128,
    row_order: u64,
    col_idx: u32,
    old_value: Option<&str>,
    new_value: Option<&str>,
) -> Result<usize> {
    let old_bytes = old_value.map(str::as_bytes);
    let new_bytes = new_value.map(str::as_bytes);
    let old_len = match old_bytes {
        Some(b) => {
            let len = u32::try_from(b.len())
                .map_err(|_| anyhow!("audit old_value exceeds 4 GiB limit"))?;
            ensure!(
                len != SPILL_NULL_STR_LEN,
                "audit old_value exceeds maximum length"
            );
            len
        }
        None => SPILL_NULL_STR_LEN,
    };
    let new_len = match new_bytes {
        Some(b) => {
            let len = u32::try_from(b.len())
                .map_err(|_| anyhow!("audit new_value exceeds 4 GiB limit"))?;
            ensure!(
                len != SPILL_NULL_STR_LEN,
                "audit new_value exceeds maximum length"
            );
            len
        }
        None => SPILL_NULL_STR_LEN,
    };
    let written = SPILL_RECORD_HEADER_BYTES
        + old_bytes.map_or(0, <[u8]>::len)
        + new_bytes.map_or(0, <[u8]>::len);
    buf.reserve(written);
    buf.extend_from_slice(&node_id.to_le_bytes());
    buf.extend_from_slice(&raw_changed_at.to_le_bytes());
    buf.extend_from_slice(&row_order.to_le_bytes());
    buf.extend_from_slice(&col_idx.to_le_bytes());
    buf.extend_from_slice(&old_len.to_le_bytes());
    buf.extend_from_slice(&new_len.to_le_bytes());
    if let Some(b) = old_bytes {
        buf.extend_from_slice(b);
    }
    if let Some(b) = new_bytes {
        buf.extend_from_slice(b);
    }
    Ok(written)
}

fn read_exact_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut read = 0;
    while read < buf.len() {
        match reader.read(&mut buf[read..]) {
            Ok(0) => {
                if read == 0 {
                    return Ok(false);
                }
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "truncated audit spill record header",
                ));
            }
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn intern_local(dict: &mut gxhash::HashMap<Box<str>, u32>, text: &str) -> Result<u32> {
    if let Some(&id) = dict.get(text) {
        return Ok(id);
    }
    let next = u32::try_from(dict.len())?;
    ensure!(next != NULL_VALUE, "over {NULL_VALUE} distinct values");
    dict.insert(text.into(), next);
    Ok(next)
}

fn decode_spill_records(
    reader: &mut impl Read,
    changes: &mut Vec<CellChange>,
    dicts: &mut [gxhash::HashMap<Box<str>, u32>],
    str_buf: &mut Vec<u8>,
) -> Result<()> {
    let mut header = [0u8; SPILL_RECORD_HEADER_BYTES];
    while read_exact_or_eof(reader, &mut header)? {
        let node_id = u64::from_le_bytes(header[0..8].try_into().unwrap());
        let raw_changed_at = i128::from_le_bytes(header[8..24].try_into().unwrap());
        let row_order = u64::from_le_bytes(header[24..32].try_into().unwrap());
        let col_idx = u32::from_le_bytes(header[32..36].try_into().unwrap());
        let old_len = u32::from_le_bytes(header[36..40].try_into().unwrap());
        let new_len = u32::from_le_bytes(header[40..44].try_into().unwrap());
        let dict = &mut dicts[col_idx as usize];
        let old_value = if old_len == SPILL_NULL_STR_LEN {
            NULL_VALUE
        } else {
            str_buf.resize(old_len as usize, 0);
            reader.read_exact(str_buf)?;
            let text = std::str::from_utf8(str_buf)?;
            intern_local(dict, text)?
        };
        let new_value = if new_len == SPILL_NULL_STR_LEN {
            NULL_VALUE
        } else {
            str_buf.resize(new_len as usize, 0);
            reader.read_exact(str_buf)?;
            let text = std::str::from_utf8(str_buf)?;
            intern_local(dict, text)?
        };
        changes.push(CellChange {
            node_id,
            raw_changed_at,
            row_order,
            old_value,
            new_value,
            column_index: col_idx,
        });
    }
    Ok(())
}

pub(super) fn read_log_streaming<'a>(
    audit: &AuditLogSpec,
    members: &[usize],
    ineligible: &std::collections::HashMap<String, Refusal>,
    tables: impl Fn() -> Result<Vec<AuditTable<'a>>> + Sync + Send,
    collector: &AuditSpillCollector,
    report: &mut VersionsReport,
) -> Result<()> {
    let groups = collect_row_groups(audit)?;
    if groups.is_empty() {
        return Ok(());
    }

    struct StreamAcc<'a> {
        tables: Option<Vec<AuditTable<'a>>>,
        member_offsets: Vec<usize>,
        local_buckets: Vec<(usize, Vec<u8>, u64)>,
        local_bytes: usize,
        col_touched: Vec<Vec<bool>>,
        report: VersionsReport,
    }

    let log_report = groups
        .par_iter()
        .fold(
            || {
                Ok(StreamAcc {
                    tables: None,
                    member_offsets: Vec::new(),
                    local_buckets: Vec::new(),
                    local_bytes: 0,
                    col_touched: Vec::new(),
                    report: VersionsReport::new(String::new()),
                })
            },
            |acc: Result<StreamAcc<'a>>, (path, metadata, group, first_row)| {
                let mut acc = acc?;
                let tables = match acc.tables.as_mut() {
                    Some(tables) => tables,
                    None => {
                        let built = tables()?;
                        let mut member_offsets = Vec::with_capacity(members.len());
                        let mut local_buckets = Vec::new();
                        let mut col_touched = Vec::with_capacity(members.len());
                        for (m_idx, &t_idx) in members.iter().enumerate() {
                            member_offsets.push(local_buckets.len());
                            let base = collector.table_offsets[t_idx];
                            for s in 0..collector.shard_counts[t_idx] {
                                local_buckets.push((base + s, Vec::new(), 0));
                            }
                            col_touched.push(vec![false; built[m_idx].table.columns.len()]);
                        }
                        acc.member_offsets = member_offsets;
                        acc.local_buckets = local_buckets;
                        acc.col_touched = col_touched;
                        acc.tables.insert(built)
                    }
                };
                read_group_streaming(
                    audit,
                    path,
                    (metadata, *group, *first_row),
                    ineligible,
                    tables,
                    &acc.member_offsets,
                    &mut acc.local_buckets,
                    &mut acc.local_bytes,
                    &mut acc.col_touched,
                    collector,
                    &mut acc.report,
                )?;
                Ok(acc)
            },
        )
        .map(|acc| -> Result<VersionsReport> {
            let mut acc = acc?;
            if acc.local_bytes > 0 {
                collector.flush_local(&mut acc.local_buckets)?;
                acc.local_bytes = 0;
            }
            for (&t_idx, touched) in members.iter().zip(&acc.col_touched) {
                collector.merge_col_touched(t_idx, touched);
            }
            Ok(acc.report)
        })
        .try_reduce(
            || VersionsReport::new(String::new()),
            |mut left_report, right_report| {
                left_report.merge(right_report);
                Ok(left_report)
            },
        )?;
    report.merge(log_report);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn read_group_streaming(
    audit: &AuditLogSpec,
    path: &str,
    (metadata, group, mut row_order): (&ArrowReaderMetadata, usize, u64),
    ineligible: &std::collections::HashMap<String, Refusal>,
    tables: &mut [AuditTable<'_>],
    member_offsets: &[usize],
    local_buckets: &mut [(usize, Vec<u8>, u64)],
    local_bytes: &mut usize,
    col_touched: &mut [Vec<bool>],
    collector: &AuditSpillCollector,
    report: &mut VersionsReport,
) -> Result<()> {
    let roles = [
        &audit.key,
        &audit.changed_at,
        &audit.column,
        &audit.old_value,
        &audit.new_value,
    ];
    let file = File::open(path).with_context(|| format!("open audit log {path}"))?;
    let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata.clone());
    let wanted = || roles.into_iter().chain(&audit.table);
    let roots = wanted().filter_map(|name| metadata.schema().index_of(name).ok());
    let mask = ProjectionMask::roots(builder.parquet_schema(), roots);
    let builder = builder.with_row_groups(vec![group]).with_projection(mask);
    for batch in builder.build()? {
        let batch = batch.with_context(|| format!("read audit log {path}"))?;
        let column = |name: &String| {
            let array = batch.column_by_name(name).cloned();
            array.ok_or_else(|| anyhow!("audit log {path} has no column {name}"))
        };
        let arrays = wanted().map(column).collect::<Result<Vec<_>>>()?;
        for table in tables.iter_mut() {
            table.access.set_cols(&arrays);
        }
        let plain = (0..arrays.len()).map(|role| tables[0].access.array(role).cloned());
        let plain = plain.collect::<Result<Vec<_>>>()?;
        for row in 0..batch.num_rows() {
            let (target, table_name) = if audit.table.is_some() {
                let name = text_at(&plain[5], row)
                    .with_context(|| format!("audit log {path} table column"))?;
                (
                    tables.iter().position(|table| Some(table.name) == name),
                    name,
                )
            } else {
                (Some(0), None)
            };
            match target {
                Some(i) => {
                    let start = member_offsets[i];
                    let end = member_offsets
                        .get(i + 1)
                        .copied()
                        .unwrap_or(local_buckets.len());
                    let written = tables[i]
                        .row_streaming(
                            row,
                            row_order,
                            &plain,
                            &roles,
                            report,
                            &mut local_buckets[start..end],
                            &mut col_touched[i],
                        )
                        .with_context(|| format!("audit log {path}"))?;
                    *local_bytes += written;
                    if *local_bytes >= collector.local_flush_threshold {
                        collector.flush_local(local_buckets)?;
                        *local_bytes = 0;
                    }
                }
                None => {
                    if let Some((reason, detail)) =
                        table_name.and_then(|name| ineligible.get(name))
                    {
                        report.refuse(
                            reason,
                            RefusalSample {
                                table: table_name.unwrap_or("<null>").to_string(),
                                key: None,
                                column: None,
                                changed_at: None,
                                detail: detail.clone(),
                            },
                        );
                    } else if audit.ignore_unknown_tables {
                        report.skipped_rows += 1;
                    } else {
                        let raw_name = table_name.unwrap_or("<null>");
                        report.refuse(
                            reasons::UNKNOWN_TABLE_IN_AUDIT,
                            RefusalSample {
                                table: raw_name.to_string(),
                                key: None,
                                column: None,
                                changed_at: None,
                                detail: format!(
                                    "audit log {path} row names table '{raw_name}' which is not in the history spec"
                                ),
                            },
                        );
                    }
                }
            }
            row_order += 1;
        }
    }
    Ok(())
}

pub(super) fn scan_ineligible_or_unknown_tables_only(
    audit: &AuditLogSpec,
    ineligible: &std::collections::HashMap<String, Refusal>,
    report: &mut VersionsReport,
) -> Result<()> {
    let Some(table_col) = &audit.table else {
        return Ok(());
    };
    let groups = collect_row_groups(audit)?;
    for (path, metadata, group, _) in groups {
        let file = File::open(path).with_context(|| format!("open audit log {path}"))?;
        let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata.clone());
        let root_idx = metadata
            .schema()
            .index_of(table_col)
            .with_context(|| format!("audit log {path} has no column {table_col}"))?;
        let mask = ProjectionMask::roots(builder.parquet_schema(), [root_idx]);
        let builder = builder.with_row_groups(vec![group]).with_projection(mask);
        for batch in builder.build()? {
            let batch = batch.with_context(|| format!("read audit log {path}"))?;
            let col = batch
                .column_by_name(table_col)
                .ok_or_else(|| anyhow!("audit log {path} has no column {table_col}"))?;
            for row in 0..batch.num_rows() {
                let table_name =
                    text_at(col, row).with_context(|| format!("audit log {path} table column"))?;
                if let Some((reason, detail)) = table_name.and_then(|name| ineligible.get(name)) {
                    report.refuse(
                        reason,
                        RefusalSample {
                            table: table_name.unwrap_or("<null>").to_string(),
                            key: None,
                            column: None,
                            changed_at: None,
                            detail: detail.clone(),
                        },
                    );
                } else if audit.ignore_unknown_tables {
                    report.skipped_rows += 1;
                } else {
                    let raw_name = table_name.unwrap_or("<null>");
                    report.refuse(
                        reasons::UNKNOWN_TABLE_IN_AUDIT,
                        RefusalSample {
                            table: raw_name.to_string(),
                            key: None,
                            column: None,
                            changed_at: None,
                            detail: format!(
                                "audit log {path} row names table '{raw_name}' which is not in the history spec"
                            ),
                        },
                    );
                }
            }
        }
    }
    Ok(())
}

pub(super) fn read_log<'a>(
    audit: &AuditLogSpec,
    ineligible: &std::collections::HashMap<String, Refusal>,
    tables: impl Fn() -> Result<Vec<AuditTable<'a>>> + Sync + Send,
    gated: &mut [GatedTable],
    report: &mut VersionsReport,
) -> Result<()> {
    let groups = collect_row_groups(audit)?;
    if groups.is_empty() {
        return Ok(());
    }

    struct FoldAcc<'a> {
        tables: Option<Vec<AuditTable<'a>>>,
        parts: Vec<TablePart>,
        report: VersionsReport,
    }

    let (logged, log_report) = groups
        .par_iter()
        .fold(
            || {
                Ok(FoldAcc {
                    tables: None,
                    parts: Vec::new(),
                    report: VersionsReport::new(String::new()),
                })
            },
            |acc: Result<FoldAcc<'a>>, (path, metadata, group, first_row)| {
                let mut acc = acc?;
                let tables = match acc.tables.as_mut() {
                    Some(tables) => tables,
                    None => {
                        let built = tables()?;
                        acc.parts = built.iter().map(AuditTable::part).collect();
                        acc.tables.insert(built)
                    }
                };
                let mut pair = (std::mem::take(&mut acc.parts), acc.report);
                let group = (metadata, *group, *first_row);
                let res = read_group(audit, path, group, ineligible, tables, &mut pair);
                acc.parts = pair.0;
                acc.report = pair.1;
                res?;
                Ok(acc)
            },
        )
        .map(|acc| acc.map(|acc| (acc.parts, acc.report)))
        .try_reduce(
            || (Vec::new(), VersionsReport::new(String::new())),
            |(mut left_parts, mut left_report), (right_parts, right_report)| {
                left_report.merge(right_report);
                if left_parts.is_empty() {
                    return Ok((right_parts, left_report));
                }
                if right_parts.is_empty() {
                    return Ok((left_parts, left_report));
                }
                let merged = left_parts
                    .drain(..)
                    .zip(right_parts)
                    .map(|(a, b)| a.merge_into(b))
                    .collect::<Result<Vec<_>>>()?;
                Ok((merged, left_report))
            },
        )?;
    report.merge(log_report);
    for (table, mut all) in gated.iter_mut().zip(logged) {
        let canonical = canonicalize_values(all.values);
        if canonical.needs_remap {
            all.changes.par_iter_mut().for_each(|change| {
                let remap = &canonical.remaps[change.column_index as usize];
                if change.old_value != NULL_VALUE {
                    change.old_value = remap[change.old_value as usize];
                }
                if change.new_value != NULL_VALUE {
                    change.new_value = remap[change.new_value as usize];
                }
            });
        }
        table.changes = all.changes;
        table.values = canonical.values;
    }
    Ok(())
}

fn read_group(
    audit: &AuditLogSpec,
    path: &str,
    (metadata, group, mut row_order): (&ArrowReaderMetadata, usize, u64),
    ineligible: &std::collections::HashMap<String, Refusal>,
    tables: &mut [AuditTable<'_>],
    (parts, report): &mut (Vec<TablePart>, VersionsReport),
) -> Result<()> {
    let roles = [
        &audit.key,
        &audit.changed_at,
        &audit.column,
        &audit.old_value,
        &audit.new_value,
    ];
    let file = File::open(path).with_context(|| format!("open audit log {path}"))?;
    let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata.clone());
    let wanted = || roles.into_iter().chain(&audit.table);
    let roots = wanted().filter_map(|name| metadata.schema().index_of(name).ok());
    let mask = ProjectionMask::roots(builder.parquet_schema(), roots);
    let builder = builder.with_row_groups(vec![group]).with_projection(mask);
    for batch in builder.build()? {
        let batch = batch.with_context(|| format!("read audit log {path}"))?;
        let column = |name: &String| {
            let array = batch.column_by_name(name).cloned();
            array.ok_or_else(|| anyhow!("audit log {path} has no column {name}"))
        };
        let arrays = wanted().map(column).collect::<Result<Vec<_>>>()?;
        for table in tables.iter_mut() {
            table.access.set_cols(&arrays);
        }
        let plain = (0..arrays.len()).map(|role| tables[0].access.array(role).cloned());
        let plain = plain.collect::<Result<Vec<_>>>()?;
        for row in 0..batch.num_rows() {
            let (target, table_name) = if audit.table.is_some() {
                let name = text_at(&plain[5], row)
                    .with_context(|| format!("audit log {path} table column"))?;
                (
                    tables.iter().position(|table| Some(table.name) == name),
                    name,
                )
            } else {
                (Some(0), None)
            };
            match target {
                Some(i) => tables[i]
                    .row(row, row_order, &plain, &roles, report, &mut parts[i])
                    .with_context(|| format!("audit log {path}"))?,
                None => {
                    if let Some((reason, detail)) =
                        table_name.and_then(|name| ineligible.get(name))
                    {
                        report.refuse(
                            reason,
                            RefusalSample {
                                table: table_name.unwrap_or("<null>").to_string(),
                                key: None,
                                column: None,
                                changed_at: None,
                                detail: detail.clone(),
                            },
                        );
                    } else if audit.ignore_unknown_tables {
                        report.skipped_rows += 1;
                    } else {
                        let raw_name = table_name.unwrap_or("<null>");
                        report.refuse(
                            reasons::UNKNOWN_TABLE_IN_AUDIT,
                            RefusalSample {
                                table: raw_name.to_string(),
                                key: None,
                                column: None,
                                changed_at: None,
                                detail: format!(
                                    "audit log {path} row names table '{raw_name}' which is not in the history spec"
                                ),
                            },
                        );
                    }
                }
            }
            row_order += 1;
        }
    }
    Ok(())
}

pub(super) fn changed_at_nanos(access: &RowAccess<'_>, row: usize) -> Option<i128> {
    timestamp_ns_at(access, 1, row)
}

pub(super) fn timestamp_ns_at(access: &RowAccess<'_>, col: usize, row: usize) -> Option<i128> {
    let times = access.array(col).ok()?;
    if is_null(times, row) {
        return None;
    }
    let (value, nanos) = match times.data_type() {
        DataType::Timestamp(ArrowTimeUnit::Second, _) => (
            times.as_primitive_opt::<TimestampSecondType>()?.value(row),
            1_000_000_000,
        ),
        DataType::Timestamp(ArrowTimeUnit::Millisecond, _) => (
            times
                .as_primitive_opt::<TimestampMillisecondType>()?
                .value(row),
            1_000_000,
        ),
        DataType::Timestamp(ArrowTimeUnit::Microsecond, _) => (
            times
                .as_primitive_opt::<TimestampMicrosecondType>()?
                .value(row),
            1_000,
        ),
        DataType::Timestamp(ArrowTimeUnit::Nanosecond, _) => (
            times
                .as_primitive_opt::<TimestampNanosecondType>()?
                .value(row),
            1,
        ),
        DataType::Date32 => (
            i64::from(times.as_primitive_opt::<Date32Type>()?.value(row)),
            86_400_000_000_000,
        ),
        DataType::Date64 => (
            times.as_primitive_opt::<Date64Type>()?.value(row),
            1_000_000,
        ),
        DataType::Utf8 | DataType::LargeUtf8 => (access.get_timestamp(col).ok()??, 1),
        DataType::Utf8View => {
            let text = times.as_string_view_opt()?.value(row);
            let mut single = RowAccess::new(
                vec![RowAccessHints::default()],
                RowAccessStats::new(None),
            )
            .with_clock(TimeUnit::Nanoseconds);
            let arr: [ArrayRef; 1] = [Arc::new(StringArray::from_iter_values([text]))];
            single.set_cols(&arr);
            single.set_row(0);
            (single.get_timestamp(0).ok()??, 1)
        }
        _ => return None,
    };
    Some(i128::from(value) * nanos)
}

pub(super) fn ceil_ticks(nanos: i128, clock: TimeUnit) -> Option<i64> {
    let tick = i128::from(clock.tick_nanos());
    let ticks = nanos.div_euclid(tick) + i128::from(nanos.rem_euclid(tick) != 0);
    i64::try_from(ticks)
        .ok()
        .filter(|&ticks| ticks != i64::MIN && ticks != i64::MAX)
}

pub(super) fn is_null(array: &ArrayRef, row: usize) -> bool {
    array.is_null(row) || array.data_type() == &DataType::Null
}

pub(super) fn text_at(array: &ArrayRef, row: usize) -> Result<Option<&str>> {
    if is_null(array, row) {
        return Ok(None);
    }
    if let DataType::Dictionary(key_type, _) = array.data_type() {
        macro_rules! dict_lookup {
            ($kt:ty) => {{
                let dict = array.as_dictionary::<$kt>();
                if dict.is_null(row) {
                    return Ok(None);
                }
                let raw_key = dict.keys().value(row);
                let key = usize::try_from(raw_key)
                    .map_err(|_| anyhow!("negative dictionary key {raw_key}"))?;
                ensure!(
                    key < dict.values().len(),
                    "dictionary key {key} out of bounds (len {})",
                    dict.values().len()
                );
                return text_at(dict.values(), key);
            }};
        }
        match key_type.as_ref() {
            DataType::Int8 => dict_lookup!(arrow_array::types::Int8Type),
            DataType::Int16 => dict_lookup!(arrow_array::types::Int16Type),
            DataType::Int32 => dict_lookup!(arrow_array::types::Int32Type),
            DataType::Int64 => dict_lookup!(arrow_array::types::Int64Type),
            DataType::UInt8 => dict_lookup!(arrow_array::types::UInt8Type),
            DataType::UInt16 => dict_lookup!(arrow_array::types::UInt16Type),
            DataType::UInt32 => dict_lookup!(arrow_array::types::UInt32Type),
            DataType::UInt64 => dict_lookup!(arrow_array::types::UInt64Type),
            other => bail!("unsupported dictionary key type {other}"),
        }
    }
    let text = if let Some(strings) = array.as_string_opt::<i32>() {
        strings.value(row)
    } else if let Some(strings) = array.as_string_opt::<i64>() {
        strings.value(row)
    } else if let Some(strings) = array.as_string_view_opt() {
        strings.value(row)
    } else {
        bail!("expected strings, found {}", array.data_type());
    };
    Ok(Some(text))
}

fn intern(values: &mut Dictionary, text: Option<&str>, pos: u64) -> Result<u32> {
    let Some(text) = text else {
        return Ok(NULL_VALUE);
    };
    if let Some(&mut (id, ref mut first)) = values.get_mut(text) {
        if pos < *first {
            *first = pos;
        }
        return Ok(id);
    }
    intern_owned(values, text.into(), pos)
}

fn intern_owned(values: &mut Dictionary, text: Box<str>, pos: u64) -> Result<u32> {
    let next = u32::try_from(values.len())?;
    let entry = values.entry(text).or_insert((next, pos));
    if pos < entry.1 {
        entry.1 = pos;
    }
    ensure!(entry.0 != NULL_VALUE, "over {NULL_VALUE} distinct values");
    Ok(entry.0)
}

struct CanonicalValues {
    values: Vec<Vec<Box<str>>>,
    remaps: Vec<Vec<u32>>,
    needs_remap: bool,
}

fn canonicalize_values(values: Vec<Dictionary>) -> CanonicalValues {
    let mut texts_by_col = Vec::with_capacity(values.len());
    let mut remaps = Vec::with_capacity(values.len());
    let mut needs_remap = false;
    for dict in values {
        let len = dict.len();
        let mut entries: Vec<(u64, u32, Box<str>)> = Vec::with_capacity(len);
        for (text, (old_id, pos)) in dict {
            entries.push((pos, old_id, text));
        }
        entries.sort_unstable_by_key(|&(pos, _, _)| pos);
        let mut texts = Vec::with_capacity(len);
        let mut remap = vec![0u32; len];
        for (new_id, (_, old_id, text)) in entries.into_iter().enumerate() {
            let new_id = new_id as u32;
            if old_id != new_id {
                needs_remap = true;
            }
            remap[old_id as usize] = new_id;
            texts.push(text);
        }
        texts_by_col.push(texts);
        remaps.push(remap);
    }
    CanonicalValues {
        values: texts_by_col,
        remaps,
        needs_remap,
    }
}

pub(super) fn cell_text(array: &ArrayRef, row: usize) -> Option<String> {
    if let Ok(text) = text_at(array, row) {
        return text.map(str::to_string);
    }
    match crate::value_from_array(array, row).ok()? {
        JsonValue::Null => None,
        JsonValue::String(text) => Some(text),
        other => Some(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ceil_ticks_leaves_i64_min_to_the_create_time_row() {
        let (second, unit) = (1_000_000_000, TimeUnit::Seconds);
        let min = i128::from(i64::MIN) * second;
        assert_eq!(ceil_ticks(min, unit), None);
        assert_eq!(ceil_ticks(min + second, unit), Some(i64::MIN + 1));
    }

    #[test]
    fn ceil_ticks_leaves_i64_max_to_open_interval_sentinel() {
        let (second, unit) = (1_000_000_000, TimeUnit::Seconds);
        let max = i128::from(i64::MAX) * second;
        assert_eq!(ceil_ticks(max, unit), None);
        assert_eq!(ceil_ticks(max - second + 1, unit), None);
        assert_eq!(ceil_ticks(max - second, unit), Some(i64::MAX - 1));
    }

    #[test]
    fn changed_at_text_shows_nanoseconds_outside_the_calendar() {
        let nanos = i128::from(i64::MAX) * 1_000_000_000;
        assert_eq!(changed_at_text(nanos), format!("{nanos} ns"));
    }

    #[test]
    fn audit_spill_collector_spills_largest_first_and_roundtrips_losslessly() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        // Single table with 3 shards and 2 columns; tiny 400-byte spill budget.
        let collector = AuditSpillCollector::new(&[(3, 2)], tmp.path(), 400);
        let mut local = vec![
            (0usize, Vec::new(), 0u64),
            (1usize, Vec::new(), 0u64),
            (2usize, Vec::new(), 0u64),
        ];

        // Shard 0: 1 small record.
        append_spill_record(&mut local[0].1, 10, 1000, 0, 0, None, Some("a"))?;
        local[0].2 += 1;

        // Shard 1: 10 records (largest bucket -> must spill first).
        for i in 0..10u64 {
            append_spill_record(
                &mut local[1].1,
                100 + i,
                2000 + i128::from(i),
                1 + i,
                (i % 2) as u32,
                Some("old_val_payload"),
                if i % 3 == 0 { None } else { Some("") },
            )?;
            local[1].2 += 1;
        }

        // Shard 2: 2 small records.
        append_spill_record(&mut local[2].1, 200, 3000, 20, 1, Some("x"), Some("y"))?;
        append_spill_record(&mut local[2].1, 201, 3001, 21, 1, Some("y"), Some("z"))?;
        local[2].2 += 2;

        collector.flush_local(&mut local)?;
        assert!(collector.buffered_bytes.load(Ordering::Acquire) <= 200);

        let finished = collector.finish_writing()?;
        let buckets = finished.table_buckets.into_iter().next().unwrap();
        assert_eq!(buckets[0].spilled_bytes, 0);
        assert!(buckets[1].spilled_bytes > 0);
        assert_eq!(buckets[1].mem.capacity(), 0);
        assert_eq!(buckets[2].spilled_bytes, 0);

        let mut iter = buckets.into_iter();
        let g0 = iter.next().unwrap().into_gated_shard(2)?;
        let g1 = iter.next().unwrap().into_gated_shard(2)?;
        let g2 = iter.next().unwrap().into_gated_shard(2)?;
        assert_eq!(g0.changes.len(), 1);
        assert_eq!(g0.text(0, g0.changes[0].old_value), None);
        assert_eq!(g0.text(0, g0.changes[0].new_value), Some("a"));

        assert_eq!(g1.changes.len(), 10);
        for (i, ch) in g1.changes.iter().enumerate() {
            assert_eq!(ch.node_id, 100 + i as u64);
            assert_eq!(g1.text(ch.column_index, ch.old_value), Some("old_val_payload"));
            assert_eq!(
                g1.text(ch.column_index, ch.new_value),
                if i % 3 == 0 { None } else { Some("") }
            );
        }

        assert_eq!(g2.changes.len(), 2);
        assert_eq!(g2.text(1, g2.changes[1].new_value), Some("z"));
        Ok(())
    }

    #[test]
    fn audit_spill_multi_flush_concatenated_frames_and_zero_idle_files() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        // Tiny budget forces multiple separate spill flushes to the same bucket.
        let collector = AuditSpillCollector::new(&[(2, 2)], tmp.path(), 120);
        let mut local = vec![(0usize, Vec::new(), 0u64), (1usize, Vec::new(), 0u64)];

        let mut prev_len = 0u64;
        for flush_idx in 0..4u64 {
            for j in 0..3u64 {
                let id = flush_idx * 10 + j;
                append_spill_record(
                    &mut local[0].1,
                    id,
                    1_000 + i128::from(id),
                    id,
                    (id % 2) as u32,
                    Some("before_value_payload"),
                    Some(&format!("after_{id}")),
                )?;
                local[0].2 += 1;
            }
            collector.flush_local(&mut local)?;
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

        let finished = collector.finish_writing()?;
        let mut buckets = finished.table_buckets.into_iter().next().unwrap();
        assert!(buckets[0].spilled_bytes > 0);
        let g0 = buckets.remove(0).into_gated_shard(2)?;
        assert_eq!(g0.changes.len(), 12);
        for (idx, ch) in g0.changes.iter().enumerate() {
            let flush_idx = (idx / 3) as u64;
            let j = (idx % 3) as u64;
            let expected_id = flush_idx * 10 + j;
            assert_eq!(ch.node_id, expected_id);
            assert_eq!(
                g0.text(ch.column_index, ch.old_value),
                Some("before_value_payload")
            );
            assert_eq!(
                g0.text(ch.column_index, ch.new_value),
                Some(format!("after_{expected_id}").as_str())
            );
        }
        Ok(())
    }

    #[test]
    fn versions_mem_budget_rejects_zero() {
        let err = versions_mem_budget_bytes(&VersionsOptions {
            allow_mutable_fkeys: false,
            mem_budget_mb: Some(0),
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("mem_budget_mb must be >= 1"));
    }

    #[test]
    fn empty_audit_log_missing_required_columns_is_rejected() -> Result<()> {
        use arrow_schema::{DataType, Field, Schema};
        use parquet::arrow::ArrowWriter;

        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("empty.parquet");
        // Write a 0-row-group Parquet file that is missing required audit columns.
        let schema = Arc::new(Schema::new(vec![Field::new("unrelated", DataType::Int64, true)]));
        let file = std::fs::File::create(&path)?;
        let writer = ArrowWriter::try_new(file, schema, None)?;
        writer.close()?;

        let audit = AuditLogSpec {
            paths: vec![path.to_string_lossy().into_owned()],
            table: None,
            key: "key".to_string(),
            column: "col".to_string(),
            old_value: "old".to_string(),
            new_value: "new".to_string(),
            changed_at: "at".to_string(),
            ignore_unknown_tables: false,
        };
        let mut report = VersionsReport::new("b1".to_string());
        let ineligible = std::collections::HashMap::new();
        let err = read_log(&audit, &ineligible, || Ok(Vec::new()), &mut [], &mut report).unwrap_err();
        assert!(err.to_string().contains("column"), "{err:#}");

        let collector = AuditSpillCollector::new(&[], tmp.path(), 1024 * 1024);
        let err2 = read_log_streaming(
            &audit,
            &[],
            &ineligible,
            || Ok(Vec::new()),
            &collector,
            &mut report,
        )
        .unwrap_err();
        assert!(err2.to_string().contains("column"), "{err2:#}");
        Ok(())
    }

    #[test]
    fn scan_ineligible_or_unknown_tables_supports_dictionary_table_column() -> Result<()> {
        use arrow_array::types::Int32Type;
        use arrow_array::{DictionaryArray, Int64Array, RecordBatch, StringArray, TimestampSecondArray};
        use parquet::arrow::ArrowWriter;

        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("dict_audit.parquet");
        let tbl: DictionaryArray<Int32Type> = ["mystery", "mystery"].into_iter().collect();
        let batch = RecordBatch::try_from_iter(vec![
            ("tbl", Arc::new(tbl) as ArrayRef),
            ("key", Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef),
            ("col", Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef),
            ("old", Arc::new(StringArray::from(vec![Some("1"), Some("2")])) as ArrayRef),
            ("new", Arc::new(StringArray::from(vec![Some("3"), Some("4")])) as ArrayRef),
            ("at", Arc::new(TimestampSecondArray::from(vec![100, 200])) as ArrayRef),
        ])?;
        let file = std::fs::File::create(&path)?;
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None)?;
        writer.write(&batch)?;
        writer.close()?;

        let audit = AuditLogSpec {
            paths: vec![path.to_string_lossy().into_owned()],
            table: Some("tbl".to_string()),
            key: "key".to_string(),
            column: "col".to_string(),
            old_value: "old".to_string(),
            new_value: "new".to_string(),
            changed_at: "at".to_string(),
            ignore_unknown_tables: false,
        };
        let mut report = VersionsReport::new("b1".to_string());
        let ineligible = std::collections::HashMap::new();
        scan_ineligible_or_unknown_tables_only(&audit, &ineligible, &mut report)?;
        assert_eq!(
            report
                .refusals
                .get(reasons::UNKNOWN_TABLE_IN_AUDIT)
                .map(|g| g.count),
            Some(2)
        );
        // Also exercise text_at directly on DictionaryArray (Int32 and UInt16 keys).
        let dict_i32: DictionaryArray<Int32Type> = [Some("alpha"), None, Some("beta")].into_iter().collect();
        let arr_i32: ArrayRef = Arc::new(dict_i32);
        assert_eq!(text_at(&arr_i32, 0)?, Some("alpha"));
        assert_eq!(text_at(&arr_i32, 1)?, None);
        assert_eq!(text_at(&arr_i32, 2)?, Some("beta"));
        let dict_u16: DictionaryArray<arrow_array::types::UInt16Type> =
            [Some("gamma"), Some("delta")].into_iter().collect();
        let arr_u16: ArrayRef = Arc::new(dict_u16);
        assert_eq!(text_at(&arr_u16, 0)?, Some("gamma"));
        assert_eq!(text_at(&arr_u16, 1)?, Some("delta"));
        Ok(())
    }
}
