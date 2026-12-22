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

mod diff;
mod event_table_mode;
mod prepare;
mod versions_mode;

use std::cmp::Ordering;
use std::io::{self, Read, Write};

use diskgraph_core::time::TimeUnit;

use super::event_table::SpillRecord;
use super::event_types::{
    read_arr, read_bytes, read_cell_value_bin, read_opt_u8, read_u8, read_varu32, read_varu64,
    write_bytes, write_cell_value, write_tagged, write_varu32, write_varu64, CellValue,
};

pub(super) use event_table_mode::materialize_state_table_events;
pub(super) use versions_mode::build_state_table_versions;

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

struct EntityVersion {
    ts_ns: i128,
    end_ts_ns: Option<i128>,
    snap_idx: u32,
    values: Vec<CellValue>,
}

fn log_scd2_warnings(table_name: &str, total_dup_starts: u64, total_overlaps: u64) {
    if total_dup_starts > 0 {
        tracing::warn!(
            table = %table_name,
            duplicates = total_dup_starts,
            "SCD type 2 rows shared a key and valid_from with a later row; kept the later row"
        );
    }
    if total_overlaps > 0 {
        tracing::warn!(
            table = %table_name,
            overlaps = total_overlaps,
            "SCD type 2 versions overlapped the next version of their key; transition taken at next valid_from"
        );
    }
}

fn write_i128<W: Write>(w: &mut W, ns: i128) -> io::Result<()> {
    match i64::try_from(ns) {
        Ok(ns64) => write_tagged(w, 1, &ns64.to_le_bytes()),
        Err(_) => write_tagged(w, 2, &ns.to_le_bytes()),
    }
}

fn read_i128_tag<R: Read>(r: &mut R, tag: u8) -> io::Result<i128> {
    match tag {
        1 => Ok(i128::from(i64::from_le_bytes(read_arr(r)?))),
        2 => Ok(i128::from_le_bytes(read_arr(r)?)),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid i128 tag {other}"),
        )),
    }
}

fn write_opt_i128<W: Write>(w: &mut W, v: Option<i128>) -> io::Result<()> {
    match v {
        None => w.write_all(&[0]),
        Some(ns) => write_i128(w, ns),
    }
}

fn read_opt_i128<R: Read>(r: &mut R) -> io::Result<Option<i128>> {
    match read_u8(r)? {
        0 => Ok(None),
        tag => read_i128_tag(r, tag).map(Some),
    }
}

fn read_i128_opt_eof<R: Read>(r: &mut R) -> io::Result<Option<i128>> {
    match read_opt_u8(r)? {
        None => Ok(None),
        Some(tag) => read_i128_tag(r, tag).map(Some),
    }
}

fn write_state_tail_bin<W: Write>(
    w: &mut W,
    snap_idx: u32,
    row_order: u64,
    values: &[CellValue],
) -> io::Result<()> {
    write_varu32(w, snap_idx)?;
    write_varu64(w, row_order)?;
    write_varu32(w, values.len() as u32)?;
    for v in values {
        write_cell_value(w, v)?;
    }
    Ok(())
}

fn read_state_tail_bin<R: Read>(r: &mut R) -> io::Result<(u32, u64, Vec<CellValue>)> {
    let snap_idx = read_varu32(r)?;
    let row_order = read_varu64(r)?;
    let len = read_varu32(r)? as usize;
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        values.push(read_cell_value_bin(r)?);
    }
    Ok((snap_idx, row_order, values))
}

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
        write_state_tail_bin(w, snap_idx, row_order, values)
    }

    fn into_version(self) -> EntityVersion {
        EntityVersion {
            ts_ns: self.ts_ns,
            end_ts_ns: self.end_ts_ns,
            snap_idx: self.snap_idx,
            values: self.values,
        }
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
            + self
                .values
                .iter()
                .map(CellValue::approx_bytes)
                .sum::<usize>()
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
        let (snap_idx, row_order, values) = read_state_tail_bin(r)?;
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
        write_state_tail_bin(w, snap_idx, row_order, values)
    }

    fn into_version(self) -> EntityVersion {
        EntityVersion {
            ts_ns: self.ts_ns,
            end_ts_ns: self.end_ts_ns,
            snap_idx: self.snap_idx,
            values: self.values,
        }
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
            + self
                .values
                .iter()
                .map(CellValue::approx_bytes)
                .sum::<usize>()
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
        let (snap_idx, row_order, values) = read_state_tail_bin(r)?;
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
