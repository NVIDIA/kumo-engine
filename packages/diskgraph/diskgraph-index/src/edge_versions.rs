// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::builder::shard_node_count;
use crate::graph::{sync_directory, sync_file_len};
use crate::versions::{bitmap_len, sync_shard_files, IndexedBlobShard, VERSIONS_DIR};
use anyhow::{anyhow, ensure, Context, Result};
use diskgraph_core::metadata::{DatasetMetadata, FEATURE_EDGE_VERSIONS_V1};
use diskgraph_core::sortkey::SortKeyDecoder;
use diskgraph_core::time::TimeUnit;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const EDGE_VERSIONS_DIR: &str = "_edges";
pub const EDGE_VERSIONS_MANIFEST_FILENAME: &str = "manifest.json";
pub const EDGE_VERSIONS_FORMAT_VERSION: u32 = 1;
pub const NULL_DST: u64 = u64::MAX;
pub const REV_BLOCK_SIZE: usize = 64;

const HAS_EDGES_FILENAME: &str = "has_edges.bin";
const OFFSETS_FILENAME: &str = "offsets.bin";
const ENTRIES_FILENAME: &str = "entries.bin";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EdgeVersionsManifest {
    pub format_version: u32,
    pub base_index_build_id: String,
    pub timestamp_unit: TimeUnit,
    pub relations: BTreeMap<String, RelationEdgeVersionsMeta>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeVersionDirection {
    Forward,
    Reverse,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationEdgeVersionsMeta {
    pub direction: EdgeVersionDirection,
    pub src_type: String,
    pub dst_type: String,
    pub has_sort_key: bool,
    pub shards: Vec<ShardEdgeVersionsMeta>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShardEdgeVersionsMeta {
    pub shard: usize,
    pub nodes: u64,
    pub active_nodes: u64,
    pub entries: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_changed_at: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_changed_at: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardEdgeEntry {
    pub local: u64,
    pub times: Vec<i64>,
    pub dsts: Vec<u64>,
    pub sort_keys: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReverseEdgeInterval {
    pub src_id: u64,
    pub t_start: i64,
    pub t_end: i64,
    pub sort_key: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReverseEdgeEntry {
    pub local: u64,
    pub open: Vec<ReverseEdgeInterval>,
    pub closed: Vec<ReverseEdgeInterval>,
}

pub fn relation_shard_dir(edges_root: &Path, rel_name: &str, shard: usize) -> PathBuf {
    edges_root
        .join(rel_name.to_lowercase())
        .join(format!("shard-{shard:05}"))
}

pub fn write_edge_manifest(edges_root: &Path, manifest: &EdgeVersionsManifest) -> Result<()> {
    fs::create_dir_all(edges_root)?;
    let manifest_path = edges_root.join(EDGE_VERSIONS_MANIFEST_FILENAME);
    fs::write(&manifest_path, serde_json::to_vec_pretty(manifest)?)?;
    sync_file_len(&manifest_path)?;
    sync_directory(edges_root)?;
    Ok(())
}

#[inline]
fn rev_block_count(closed_count: usize) -> usize {
    closed_count / REV_BLOCK_SIZE + usize::from(closed_count % REV_BLOCK_SIZE != 0)
}

#[inline]
fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

#[inline]
fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[inline]
fn read_i64(bytes: &[u8], offset: usize) -> i64 {
    i64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

struct EdgeShardSink {
    dir: PathBuf,
    shard: usize,
    nodes: u64,
    has_sort_key: bool,
    bits: Vec<u8>,
    offsets: BufWriter<File>,
    entries: BufWriter<File>,
    next_local: u64,
    active_nodes: u64,
    entries_count: u64,
    offset: u64,
    min_changed_at: Option<i64>,
    max_changed_at: Option<i64>,
}

impl EdgeShardSink {
    fn create(dir: &Path, shard: usize, nodes: u64, has_sort_key: bool) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let bits = vec![0u8; usize::try_from(bitmap_len(nodes))?];
        let mut offsets = BufWriter::new(File::create(dir.join(OFFSETS_FILENAME))?);
        let entries = BufWriter::new(File::create(dir.join(ENTRIES_FILENAME))?);
        offsets.write_all(&0u64.to_le_bytes())?;
        Ok(Self {
            dir: dir.to_path_buf(),
            shard,
            nodes,
            has_sort_key,
            bits,
            offsets,
            entries,
            next_local: 0,
            active_nodes: 0,
            entries_count: 0,
            offset: 0,
            min_changed_at: None,
            max_changed_at: None,
        })
    }

    fn record_time_bounds(&mut self, first: i64, last: i64) {
        self.min_changed_at = Some(self.min_changed_at.map_or(first, |v| v.min(first)));
        self.max_changed_at = Some(self.max_changed_at.map_or(last, |v| v.max(last)));
    }

    fn check_local(&self, local: u64, kind: &str) -> Result<()> {
        ensure!(
            local >= self.next_local && local < self.nodes,
            "{kind} shard {} local id {local} must be strictly ascending and below {} nodes",
            self.shard,
            self.nodes
        );
        Ok(())
    }

    fn commit(&mut self, local: u64, written_bytes: u64, entries_added: u64) -> Result<()> {
        self.bits[(local / 8) as usize] |= 1 << (local % 8);
        self.offset += written_bytes;
        self.offsets.write_all(&self.offset.to_le_bytes())?;
        self.next_local = local + 1;
        self.active_nodes += 1;
        self.entries_count += entries_added;
        Ok(())
    }

    fn finish(mut self) -> Result<ShardEdgeVersionsMeta> {
        self.offsets.flush()?;
        self.entries.flush()?;
        drop(self.offsets);
        drop(self.entries);
        fs::write(self.dir.join(HAS_EDGES_FILENAME), &self.bits)?;
        sync_shard_files(
            &self.dir,
            &[OFFSETS_FILENAME, ENTRIES_FILENAME, HAS_EDGES_FILENAME],
        )?;
        if let Some(parent) = self.dir.parent() {
            sync_directory(parent)?;
        }
        Ok(ShardEdgeVersionsMeta {
            shard: self.shard,
            nodes: self.nodes,
            active_nodes: self.active_nodes,
            entries: self.entries_count,
            min_changed_at: self.min_changed_at,
            max_changed_at: self.max_changed_at,
        })
    }
}

pub struct ForwardShardWriter {
    sink: EdgeShardSink,
}

impl ForwardShardWriter {
    pub fn create(dir: &Path, shard: usize, nodes: u64, has_sort_key: bool) -> Result<Self> {
        Ok(Self {
            sink: EdgeShardSink::create(dir, shard, nodes, has_sort_key)?,
        })
    }

    pub fn push(&mut self, entry: &ForwardEdgeEntry) -> Result<()> {
        self.sink.check_local(entry.local, "forward")?;
        let count = entry.times.len();
        ensure!(
            count > 0 && count == entry.dsts.len(),
            "forward shard {} local id {} must have non-empty times matching dsts length",
            self.sink.shard,
            entry.local
        );
        let count_u32 = u32::try_from(count).with_context(|| {
            format!(
                "forward shard {} local id {} has too many transitions ({count})",
                self.sink.shard, entry.local
            )
        })?;
        if self.sink.has_sort_key {
            ensure!(
                entry.sort_keys.len() == count,
                "forward shard {} local id {} requires {} sort_keys, got {}",
                self.sink.shard,
                entry.local,
                count,
                entry.sort_keys.len()
            );
        } else {
            ensure!(
                entry.sort_keys.is_empty(),
                "forward shard {} local id {} must have empty sort_keys when has_sort_key is false",
                self.sink.shard,
                entry.local
            );
        }
        ensure!(
            entry.times.windows(2).all(|pair| pair[0] < pair[1]),
            "forward shard {} local id {} times must be strictly ascending",
            self.sink.shard,
            entry.local
        );

        self.sink.entries.write_all(&count_u32.to_le_bytes())?;
        for &t in &entry.times {
            self.sink.entries.write_all(&t.to_le_bytes())?;
        }
        for &dst in &entry.dsts {
            self.sink.entries.write_all(&dst.to_le_bytes())?;
        }
        if self.sink.has_sort_key {
            for &sk in &entry.sort_keys {
                self.sink.entries.write_all(&sk.to_le_bytes())?;
            }
        }
        let mut real_times = entry
            .times
            .iter()
            .copied()
            .filter(|&t| t != i64::MIN && t != i64::MAX);
        if let Some(first) = real_times.next() {
            let last = real_times.next_back().unwrap_or(first);
            self.sink.record_time_bounds(first, last);
        }
        let per_entry = if self.sink.has_sort_key { 24u64 } else { 16u64 };
        self.sink
            .commit(entry.local, 4 + per_entry * (count as u64), count as u64)
    }

    pub fn finish(self) -> Result<ShardEdgeVersionsMeta> {
        self.sink.finish()
    }
}

pub struct ReverseShardWriter {
    sink: EdgeShardSink,
}

#[inline]
fn reverse_edge_le(a: (u64, i64, u64), b: (u64, i64, u64), has_sort_key: bool) -> bool {
    if has_sort_key {
        (Reverse(a.0), Reverse(a.1), a.2) <= (Reverse(b.0), Reverse(b.1), b.2)
    } else {
        (Reverse(a.1), a.2) <= (Reverse(b.1), b.2)
    }
}

#[inline]
fn reverse_interval_ordered(
    a: &ReverseEdgeInterval,
    b: &ReverseEdgeInterval,
    has_sort_key: bool,
) -> bool {
    reverse_edge_le(
        (a.sort_key, a.t_start, a.src_id),
        (b.sort_key, b.t_start, b.src_id),
        has_sort_key,
    )
}

impl ReverseShardWriter {
    pub fn create(dir: &Path, shard: usize, nodes: u64, has_sort_key: bool) -> Result<Self> {
        Ok(Self {
            sink: EdgeShardSink::create(dir, shard, nodes, has_sort_key)?,
        })
    }

    pub fn push(&mut self, entry: &ReverseEdgeEntry) -> Result<()> {
        self.sink.check_local(entry.local, "reverse")?;
        ensure!(
            !entry.open.is_empty() || !entry.closed.is_empty(),
            "reverse shard {} local id {} must have at least one open or closed edge",
            self.sink.shard,
            entry.local
        );
        let open_count = u32::try_from(entry.open.len()).with_context(|| {
            format!(
                "reverse shard {} local id {} has too many open edges ({})",
                self.sink.shard,
                entry.local,
                entry.open.len()
            )
        })?;
        let closed_count = u32::try_from(entry.closed.len()).with_context(|| {
            format!(
                "reverse shard {} local id {} has too many closed edges ({})",
                self.sink.shard,
                entry.local,
                entry.closed.len()
            )
        })?;

        for interval in &entry.open {
            ensure!(
                interval.t_start < interval.t_end && interval.t_end == i64::MAX,
                "reverse shard {} local id {} open interval must satisfy t_start < t_end == i64::MAX",
                self.sink.shard,
                entry.local
            );
        }
        for interval in &entry.closed {
            ensure!(
                interval.t_start < interval.t_end && interval.t_end < i64::MAX,
                "reverse shard {} local id {} closed interval must satisfy t_start < t_end < i64::MAX",
                self.sink.shard,
                entry.local
            );
        }
        ensure!(
            entry
                .open
                .windows(2)
                .all(|pair| reverse_interval_ordered(&pair[0], &pair[1], self.sink.has_sort_key)),
            "reverse shard {} local id {} open edges are not sorted",
            self.sink.shard,
            entry.local
        );
        ensure!(
            entry
                .closed
                .windows(2)
                .all(|pair| reverse_interval_ordered(&pair[0], &pair[1], self.sink.has_sort_key)),
            "reverse shard {} local id {} closed edges are not sorted",
            self.sink.shard,
            entry.local
        );

        self.sink.entries.write_all(&open_count.to_le_bytes())?;
        self.sink.entries.write_all(&closed_count.to_le_bytes())?;

        for interval in &entry.open {
            self.sink.entries.write_all(&interval.src_id.to_le_bytes())?;
            self.sink.entries.write_all(&interval.t_start.to_le_bytes())?;
            if self.sink.has_sort_key {
                self.sink
                    .entries
                    .write_all(&interval.sort_key.to_le_bytes())?;
            }
        }

        let num_blocks = rev_block_count(closed_count as usize) as u64;
        for block in entry.closed.chunks(REV_BLOCK_SIZE) {
            let mut min_t_start = i64::MAX;
            let mut max_t_end = i64::MIN;
            for interval in block {
                if interval.t_start < min_t_start {
                    min_t_start = interval.t_start;
                }
                if interval.t_end > max_t_end {
                    max_t_end = interval.t_end;
                }
            }
            self.sink.entries.write_all(&min_t_start.to_le_bytes())?;
            self.sink.entries.write_all(&max_t_end.to_le_bytes())?;
        }

        for interval in &entry.closed {
            self.sink.entries.write_all(&interval.src_id.to_le_bytes())?;
            self.sink.entries.write_all(&interval.t_start.to_le_bytes())?;
            self.sink.entries.write_all(&interval.t_end.to_le_bytes())?;
            if self.sink.has_sort_key {
                self.sink
                    .entries
                    .write_all(&interval.sort_key.to_le_bytes())?;
            }
        }

        let mut min_t: Option<i64> = None;
        let mut max_t: Option<i64> = None;
        let mut record_tick = |t: i64| {
            if t != i64::MIN && t != i64::MAX {
                min_t = Some(min_t.map_or(t, |v| v.min(t)));
                max_t = Some(max_t.map_or(t, |v| v.max(t)));
            }
        };
        for interval in &entry.open {
            record_tick(interval.t_start);
            record_tick(interval.t_end);
        }
        for interval in &entry.closed {
            record_tick(interval.t_start);
            record_tick(interval.t_end);
        }
        if let (Some(first), Some(last)) = (min_t, max_t) {
            self.sink.record_time_bounds(first, last);
        }

        let open_rec_size = if self.sink.has_sort_key { 24u64 } else { 16u64 };
        let closed_rec_size = if self.sink.has_sort_key { 32u64 } else { 24u64 };
        let written = 8
            + open_rec_size * (open_count as u64)
            + 16 * num_blocks
            + closed_rec_size * (closed_count as u64);
        self.sink
            .commit(entry.local, written, (open_count as u64) + (closed_count as u64))
    }

    pub fn finish(self) -> Result<ShardEdgeVersionsMeta> {
        self.sink.finish()
    }
}

pub struct ShardEdgeVersions {
    direction: EdgeVersionDirection,
    has_sort_key: bool,
    shard: IndexedBlobShard,
}

#[derive(Clone, Copy)]
struct ReverseCandidate {
    src_id: u64,
    t_start: i64,
    t_end: i64,
    sort_key: u64,
}

#[inline]
fn candidate_comes_first(a: &ReverseCandidate, b: &ReverseCandidate, has_sort_key: bool) -> bool {
    reverse_edge_le(
        (a.sort_key, a.t_start, a.src_id),
        (b.sort_key, b.t_start, b.src_id),
        has_sort_key,
    )
}

struct OpenCursor<'a> {
    open_bytes: &'a [u8],
    open_count: usize,
    has_sort_key: bool,
    hi_inclusive: i64,
    idx: usize,
    current: Option<ReverseCandidate>,
}

impl<'a> OpenCursor<'a> {
    fn new(
        open_bytes: &'a [u8],
        open_count: usize,
        has_sort_key: bool,
        hi_inclusive: i64,
        decoder: Option<&SortKeyDecoder>,
        max_sort_key: Option<u64>,
    ) -> Self {
        let start = find_reverse_start(
            open_bytes,
            open_count,
            if has_sort_key { 24 } else { 16 },
            16,
            has_sort_key,
            hi_inclusive,
            decoder,
            max_sort_key,
        );
        let mut cursor = Self {
            open_bytes,
            open_count,
            has_sort_key,
            hi_inclusive,
            idx: start,
            current: None,
        };
        cursor.advance();
        cursor
    }

    fn advance(&mut self) {
        self.current = None;
        let rec_size = if self.has_sort_key { 24 } else { 16 };
        while self.idx < self.open_count {
            let off = self.idx * rec_size;
            self.idx += 1;
            let t_start = read_i64(self.open_bytes, off + 8);
            if t_start <= self.hi_inclusive {
                let src_id = read_u64(self.open_bytes, off);
                let sort_key = if self.has_sort_key {
                    read_u64(self.open_bytes, off + 16)
                } else {
                    0
                };
                self.current = Some(ReverseCandidate {
                    src_id,
                    t_start,
                    t_end: i64::MAX,
                    sort_key,
                });
                return;
            }
        }
    }
}

struct ClosedCursor<'a> {
    block_bytes: &'a [u8],
    closed_bytes: &'a [u8],
    closed_count: usize,
    has_sort_key: bool,
    lo_inclusive: Option<i64>,
    hi_inclusive: i64,
    idx: usize,
    block_end: usize,
    current: Option<ReverseCandidate>,
}

impl<'a> ClosedCursor<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        block_bytes: &'a [u8],
        closed_bytes: &'a [u8],
        closed_count: usize,
        has_sort_key: bool,
        lo_inclusive: Option<i64>,
        hi_inclusive: i64,
        decoder: Option<&SortKeyDecoder>,
        max_sort_key: Option<u64>,
    ) -> Self {
        let start = find_reverse_start(
            closed_bytes,
            closed_count,
            if has_sort_key { 32 } else { 24 },
            24,
            has_sort_key,
            hi_inclusive,
            decoder,
            max_sort_key,
        );
        let mut cursor = Self {
            block_bytes,
            closed_bytes,
            closed_count,
            has_sort_key,
            lo_inclusive,
            hi_inclusive,
            idx: start,
            block_end: 0,
            current: None,
        };
        cursor.advance();
        cursor
    }

    fn advance(&mut self) {
        self.current = None;
        let rec_size = if self.has_sort_key { 32 } else { 24 };
        while self.idx < self.closed_count {
            if self.idx >= self.block_end {
                let b = self.idx / REV_BLOCK_SIZE;
                let min_t_start = read_i64(self.block_bytes, b * 16);
                let max_t_end = read_i64(self.block_bytes, b * 16 + 8);
                let next_block_start = ((b + 1) * REV_BLOCK_SIZE).min(self.closed_count);
                if min_t_start > self.hi_inclusive
                    || self.lo_inclusive.is_some_and(|l| max_t_end <= l)
                {
                    self.idx = next_block_start;
                    self.block_end = next_block_start;
                    continue;
                }
                self.block_end = next_block_start;
            }
            let off = self.idx * rec_size;
            self.idx += 1;
            let t_start = read_i64(self.closed_bytes, off + 8);
            let t_end = read_i64(self.closed_bytes, off + 16);
            if t_start <= self.hi_inclusive && self.lo_inclusive.map_or(true, |l| t_end > l) {
                let src_id = read_u64(self.closed_bytes, off);
                let sort_key = if self.has_sort_key {
                    read_u64(self.closed_bytes, off + 24)
                } else {
                    0
                };
                self.current = Some(ReverseCandidate {
                    src_id,
                    t_start,
                    t_end,
                    sort_key,
                });
                return;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn find_reverse_start(
    bytes: &[u8],
    count: usize,
    rec_size: usize,
    sort_key_off: usize,
    has_sort_key: bool,
    tau: i64,
    decoder: Option<&SortKeyDecoder>,
    max_sort_key: Option<u64>,
) -> usize {
    if has_sort_key {
        if max_sort_key.is_none() && decoder.is_none() {
            return 0;
        }
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let sort_key = read_u64(bytes, mid * rec_size + sort_key_off);
            let skip = max_sort_key.is_some_and(|hi_sk| sort_key > hi_sk)
                || decoder.is_some_and(|dec| dec.decode(sort_key).0.is_some_and(|ts| ts > tau));
            if skip {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    } else {
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let t_start = read_i64(bytes, mid * rec_size + 8);
            if t_start > tau {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

impl ShardEdgeVersions {
    pub fn open(
        dir: &Path,
        meta: &ShardEdgeVersionsMeta,
        direction: EdgeVersionDirection,
        has_sort_key: bool,
    ) -> Result<Self> {
        let shard = IndexedBlobShard::open(
            dir,
            HAS_EDGES_FILENAME,
            OFFSETS_FILENAME,
            ENTRIES_FILENAME,
            meta.nodes,
            meta.active_nodes,
            "active nodes",
        )?;
        Ok(Self {
            direction,
            has_sort_key,
            shard,
        })
    }

    pub fn direction(&self) -> EdgeVersionDirection {
        self.direction
    }

    pub fn has_sort_key(&self) -> bool {
        self.has_sort_key
    }

    pub fn contains(&self, local: u64) -> Result<bool> {
        self.shard.contains(local)
    }

    fn blob(&self, local: u64) -> Result<Option<&[u8]>> {
        self.shard.blob(local)
    }

    fn parse_forward_entry(
        &self,
        local: u64,
        bytes: &[u8],
    ) -> Result<(usize, usize, usize, usize)> {
        ensure!(
            bytes.len() >= 4,
            "local id {local} forward edge entry truncated"
        );
        let count = read_u32(bytes, 0) as usize;
        let per_entry = if self.has_sort_key { 24usize } else { 16usize };
        let expected_len = count
            .checked_mul(per_entry)
            .and_then(|n| n.checked_add(4))
            .ok_or_else(|| anyhow!("local id {local} forward edge entry size overflow"))?;
        ensure!(
            count > 0 && bytes.len() == expected_len,
            "local id {local} forward edge entry has {} bytes, expected {expected_len}",
            bytes.len()
        );
        let times_start = 4;
        let dsts_start = times_start + count * 8;
        let sort_keys_start = dsts_start + count * 8;
        Ok((count, times_start, dsts_start, sort_keys_start))
    }

    /// Look up the forward edge override for `local` at cutoff `tau`.
    ///
    /// - `Ok(None)` means `local` is NOT present in this sidecar (`!self.contains(local)?`),
    ///   so the caller should fall through to the base CSR.
    /// - `Ok(Some(None))` means `local` IS overridden in this sidecar and has no edge at `tau`
    ///   (`NULL_DST` or `tau < times[0]`).
    /// - `Ok(Some(Some((dst, sort_key))))` means `local` IS overridden and points to `(dst, sort_key)`.
    pub fn forward_override_at(&self, local: u64, tau: i64) -> Result<Option<Option<(u64, u64)>>> {
        ensure!(
            self.direction == EdgeVersionDirection::Forward,
            "forward_override_at called on reverse shard edge versions"
        );
        let Some(bytes) = self.blob(local)? else {
            return Ok(None);
        };
        let (count, times_start, dsts_start, sort_keys_start) =
            self.parse_forward_entry(local, bytes)?;
        let times_bytes = &bytes[times_start..dsts_start];

        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let t = read_i64(times_bytes, mid * 8);
            if t <= tau {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return Ok(Some(None));
        }
        let idx = lo - 1;
        let dst = read_u64(bytes, dsts_start + idx * 8);
        if dst == NULL_DST {
            return Ok(Some(None));
        }
        let sort_key = if self.has_sort_key {
            read_u64(bytes, sort_keys_start + idx * 8)
        } else {
            0
        };
        Ok(Some(Some((dst, sort_key))))
    }

    pub fn forward_at(&self, local: u64, tau: i64) -> Result<Option<(u64, u64)>> {
        Ok(self.forward_override_at(local, tau)?.flatten())
    }

    /// Visit every non-`NULL_DST` forward interval `[t_start, t_end)` of `local` overlapping
    /// `(lo_exclusive, hi_inclusive]`, ordered newest-first (descending by `t_start`) to match
    /// base CSR / `reverse_visit_overlapping` / `FIRST` & `LAST` semantics.
    ///
    /// - Returns `Ok(None)` if `local` is not present in this sidecar (`!self.contains(local)?`),
    ///   so the caller can fall back to the base CSR.
    /// - Otherwise invokes `on_edge(t_start, t_end_opt, dst_node, sort_key)` for each overlapping
    ///   non-null interval, stopping early if `on_edge` returns `Ok(false)`, and returns `Ok(Some(()))`.
    pub fn forward_visit_in_range<F>(
        &self,
        local: u64,
        lo_exclusive: Option<i64>,
        hi_inclusive: i64,
        mut on_edge: F,
    ) -> Result<Option<()>>
    where
        F: FnMut(i64, Option<i64>, u64, u64) -> Result<bool>,
    {
        ensure!(
            self.direction == EdgeVersionDirection::Forward,
            "forward_visit_in_range called on reverse shard edge versions"
        );
        let Some(bytes) = self.blob(local)? else {
            return Ok(None);
        };
        let (count, times_start, dsts_start, sort_keys_start) =
            self.parse_forward_entry(local, bytes)?;
        if lo_exclusive.is_some_and(|l| l >= hi_inclusive) {
            return Ok(Some(()));
        }
        let lo_inclusive = lo_exclusive.map(|l| l + 1);
        for i in (0..count).rev() {
            let t_start = read_i64(bytes, times_start + i * 8);
            if t_start > hi_inclusive {
                continue;
            }
            let t_end = if i + 1 < count {
                Some(read_i64(bytes, times_start + (i + 1) * 8))
            } else {
                None
            };
            if lo_inclusive.is_some_and(|l| t_end.is_some_and(|e| e <= l)) {
                break;
            }
            let dst = read_u64(bytes, dsts_start + i * 8);
            if dst == NULL_DST {
                continue;
            }
            let sort_key = if self.has_sort_key {
                read_u64(bytes, sort_keys_start + i * 8)
            } else {
                0
            };
            if !on_edge(t_start, t_end, dst, sort_key)? {
                break;
            }
        }
        Ok(Some(()))
    }

    /// Append all forward FK transition ticks `t` of `local` in `(lo_exclusive, hi_inclusive]`
    /// (excluding `i64::MIN` and `i64::MAX` sentinels).
    pub fn forward_change_ticks_in_range(
        &self,
        local: u64,
        lo_exclusive: Option<i64>,
        hi_inclusive: i64,
        out: &mut Vec<i64>,
    ) -> Result<()> {
        ensure!(
            self.direction == EdgeVersionDirection::Forward,
            "forward_change_ticks_in_range called on reverse shard edge versions"
        );
        let Some(bytes) = self.blob(local)? else {
            return Ok(());
        };
        let (count, times_start, _, _) = self.parse_forward_entry(local, bytes)?;
        if lo_exclusive.is_some_and(|l| l >= hi_inclusive) {
            return Ok(());
        }
        for i in (0..count).rev() {
            let t = read_i64(bytes, times_start + i * 8);
            if t == i64::MIN || t == i64::MAX {
                continue;
            }
            if lo_exclusive.is_some_and(|l| t <= l) {
                break;
            }
            if t <= hi_inclusive {
                out.push(t);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn reverse_visit_merge<F>(
        &self,
        local: u64,
        lo_inclusive: Option<i64>,
        hi_inclusive: i64,
        decoder: Option<&SortKeyDecoder>,
        max_sort_key: Option<u64>,
        limit: Option<usize>,
        mut on_edge: F,
    ) -> Result<()>
    where
        F: FnMut(u64, u64, i64, i64) -> Result<bool>,
    {
        ensure!(
            self.direction == EdgeVersionDirection::Reverse,
            "reverse_visit called on forward shard edge versions"
        );
        let Some(bytes) = self.blob(local)? else {
            return Ok(());
        };
        if limit == Some(0) {
            return Ok(());
        }
        ensure!(
            bytes.len() >= 8,
            "local id {local} reverse edge entry truncated"
        );
        let open_count = read_u32(bytes, 0) as usize;
        let closed_count = read_u32(bytes, 4) as usize;
        ensure!(
            open_count > 0 || closed_count > 0,
            "local id {local} reverse edge entry must have at least one open or closed edge"
        );
        let open_rec_size = if self.has_sort_key { 24usize } else { 16usize };
        let closed_rec_size = if self.has_sort_key { 32usize } else { 24usize };
        let num_blocks = rev_block_count(closed_count);

        let open_start = 8usize;
        let open_len = open_count
            .checked_mul(open_rec_size)
            .ok_or_else(|| anyhow!("local id {local} reverse open length overflow"))?;
        let blocks_start = open_start
            .checked_add(open_len)
            .ok_or_else(|| anyhow!("local id {local} reverse blocks offset overflow"))?;
        let blocks_len = num_blocks
            .checked_mul(16)
            .ok_or_else(|| anyhow!("local id {local} reverse blocks length overflow"))?;
        let closed_start = blocks_start
            .checked_add(blocks_len)
            .ok_or_else(|| anyhow!("local id {local} reverse closed offset overflow"))?;
        let closed_len = closed_count
            .checked_mul(closed_rec_size)
            .ok_or_else(|| anyhow!("local id {local} reverse closed length overflow"))?;
        let expected_len = closed_start
            .checked_add(closed_len)
            .ok_or_else(|| anyhow!("local id {local} reverse total length overflow"))?;
        ensure!(
            bytes.len() == expected_len,
            "local id {local} reverse edge entry has {} bytes, expected {expected_len}",
            bytes.len()
        );

        let open_bytes = &bytes[open_start..blocks_start];
        let block_bytes = &bytes[blocks_start..closed_start];
        let closed_bytes = &bytes[closed_start..expected_len];

        let mut open_cur = OpenCursor::new(
            open_bytes,
            open_count,
            self.has_sort_key,
            hi_inclusive,
            decoder,
            max_sort_key,
        );
        let mut closed_cur = ClosedCursor::new(
            block_bytes,
            closed_bytes,
            closed_count,
            self.has_sort_key,
            lo_inclusive,
            hi_inclusive,
            decoder,
            max_sort_key,
        );

        let mut emitted = 0usize;
        loop {
            let (candidate, from_open) = match (open_cur.current, closed_cur.current) {
                (Some(o), Some(c)) => {
                    if candidate_comes_first(&o, &c, self.has_sort_key) {
                        (o, true)
                    } else {
                        (c, false)
                    }
                }
                (Some(o), None) => (o, true),
                (None, Some(c)) => (c, false),
                (None, None) => break,
            };
            if on_edge(
                candidate.src_id,
                candidate.sort_key,
                candidate.t_start,
                candidate.t_end,
            )? {
                emitted += 1;
                if limit == Some(emitted) {
                    break;
                }
            }
            if from_open {
                open_cur.advance();
            } else {
                closed_cur.advance();
            }
        }
        Ok(())
    }

    pub fn reverse_visit_at<F>(
        &self,
        local: u64,
        tau: i64,
        decoder: Option<&SortKeyDecoder>,
        limit: Option<usize>,
        mut on_edge: F,
    ) -> Result<()>
    where
        F: FnMut(u64, u64) -> Result<bool>,
    {
        self.reverse_visit_merge(
            local,
            Some(tau),
            tau,
            decoder,
            None,
            limit,
            |src_id, sort_key, _, _| on_edge(src_id, sort_key),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reverse_visit_at_with_max_sk<F>(
        &self,
        local: u64,
        tau: i64,
        decoder: Option<&SortKeyDecoder>,
        max_sort_key: Option<u64>,
        limit: Option<usize>,
        mut on_edge: F,
    ) -> Result<()>
    where
        F: FnMut(u64, u64) -> Result<bool>,
    {
        self.reverse_visit_merge(
            local,
            Some(tau),
            tau,
            decoder,
            max_sort_key,
            limit,
            |src_id, sort_key, _, _| on_edge(src_id, sort_key),
        )
    }

    /// Visit every reverse edge interval `[t_start, t_end)` of `local` overlapping
    /// `(lo_exclusive, hi_inclusive]`, passing `(src_id, sort_key, t_start, t_end)`
    /// (`t_end == i64::MAX` for open intervals).
    pub fn reverse_visit_overlapping<F>(
        &self,
        local: u64,
        lo_exclusive: Option<i64>,
        hi_inclusive: i64,
        decoder: Option<&SortKeyDecoder>,
        limit: Option<usize>,
        on_edge: F,
    ) -> Result<()>
    where
        F: FnMut(u64, u64, i64, i64) -> Result<bool>,
    {
        self.reverse_visit_overlapping_with_max_sk(
            local,
            lo_exclusive,
            hi_inclusive,
            decoder,
            None,
            limit,
            on_edge,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reverse_visit_overlapping_with_max_sk<F>(
        &self,
        local: u64,
        lo_exclusive: Option<i64>,
        hi_inclusive: i64,
        decoder: Option<&SortKeyDecoder>,
        max_sort_key: Option<u64>,
        limit: Option<usize>,
        on_edge: F,
    ) -> Result<()>
    where
        F: FnMut(u64, u64, i64, i64) -> Result<bool>,
    {
        ensure!(
            self.direction == EdgeVersionDirection::Reverse,
            "reverse_visit_overlapping called on forward shard edge versions"
        );
        if lo_exclusive.is_some_and(|l| l >= hi_inclusive) {
            let _ = self.blob(local)?;
            return Ok(());
        }
        let lo_inclusive = lo_exclusive.map(|l| l + 1);
        self.reverse_visit_merge(
            local,
            lo_inclusive,
            hi_inclusive,
            decoder,
            max_sort_key,
            limit,
            on_edge,
        )
    }
}

pub struct RelationEdgeVersions {
    direction: EdgeVersionDirection,
    src_type: String,
    dst_type: String,
    has_sort_key: bool,
    shards: Vec<Option<Arc<ShardEdgeVersions>>>,
}

impl RelationEdgeVersions {
    pub fn direction(&self) -> EdgeVersionDirection {
        self.direction
    }

    pub fn src_type(&self) -> &str {
        &self.src_type
    }

    pub fn dst_type(&self) -> &str {
        &self.dst_type
    }

    pub fn has_sort_key(&self) -> bool {
        self.has_sort_key
    }

    pub fn shard(&self, index: usize) -> Option<&Arc<ShardEdgeVersions>> {
        self.shards.get(index)?.as_ref()
    }
}

pub struct EdgeVersions;

impl EdgeVersions {
    pub fn load_all(
        root: &Path,
        metadata: &DatasetMetadata,
    ) -> Result<HashMap<String, RelationEdgeVersions>> {
        Self::load_filtered(root, metadata, None, false)
    }

    pub fn load_filtered(
        root: &Path,
        metadata: &DatasetMetadata,
        only_tables: Option<&HashSet<String>>,
        required: bool,
    ) -> Result<HashMap<String, RelationEdgeVersions>> {
        let edges_root = root.join(VERSIONS_DIR).join(EDGE_VERSIONS_DIR);
        let manifest_path = edges_root.join(EDGE_VERSIONS_MANIFEST_FILENAME);
        let bytes = match fs::read(&manifest_path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                if required {
                    return Err(anyhow!(
                        "index requires feature '{}' but {} is missing; refusing to serve latest-only edges",
                        FEATURE_EDGE_VERSIONS_V1,
                        manifest_path.display()
                    ));
                }
                return Ok(HashMap::new());
            }
            Err(error) => {
                return Err(error).context(format!("read {}", manifest_path.display()));
            }
        };
        let manifest: EdgeVersionsManifest = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse {}", manifest_path.display()))?;
        ensure!(
            manifest.format_version == EDGE_VERSIONS_FORMAT_VERSION
                && metadata.index_build_id.as_deref() == Some(&*manifest.base_index_build_id)
                && manifest.timestamp_unit == metadata.timestamp_unit,
            "edge versions sidecar (format {}, index build {:?}, clock {:?}) does not match the index (format {EDGE_VERSIONS_FORMAT_VERSION}, index build {:?}, clock {:?})",
            manifest.format_version,
            manifest.base_index_build_id,
            manifest.timestamp_unit,
            metadata.index_build_id,
            metadata.timestamp_unit
        );
        if required {
            ensure!(
                !manifest.relations.is_empty(),
                "index requires feature '{}' but {} declares no versioned relations",
                FEATURE_EDGE_VERSIONS_V1,
                manifest_path.display()
            );
        }

        let mut relations = HashMap::new();
        for (rel_name, rel_meta) in manifest.relations {
            if let Some(only) = only_tables {
                if !only.contains(&rel_meta.src_type) {
                    continue;
                }
            }
            let edge_rel = metadata
                .edge_relations
                .iter()
                .find(|rel| rel.name == rel_name)
                .ok_or_else(|| anyhow!("edge versions sidecar names unknown relation {rel_name}"))?;
            ensure!(
                edge_rel.src_type == rel_meta.src_type && edge_rel.dst_type == rel_meta.dst_type,
                "edge versions relation {rel_name} expects ({} -> {}), but index metadata has ({} -> {})",
                rel_meta.src_type,
                rel_meta.dst_type,
                edge_rel.src_type,
                edge_rel.dst_type
            );
            ensure!(
                edge_rel.dest_sort_key_bits.is_some() == rel_meta.has_sort_key,
                "edge versions relation {rel_name} has_sort_key={} does not match index metadata dest_sort_key_bits={:?}",
                rel_meta.has_sort_key,
                edge_rel.dest_sort_key_bits
            );
            let src_node_type = metadata
                .node_types
                .iter()
                .find(|node_type| node_type.name == rel_meta.src_type)
                .ok_or_else(|| {
                    anyhow!(
                        "edge versions relation {rel_name} references unknown src_type {}",
                        rel_meta.src_type
                    )
                })?;

            let mut shards = vec![None; src_node_type.shards.len()];
            for shard_meta in &rel_meta.shards {
                let nodes = shard_node_count(src_node_type, shard_meta.shard).ok();
                ensure!(
                    nodes == Some(shard_meta.nodes) && shards[shard_meta.shard].is_none(),
                    "edge versions sidecar lists shard {} of relation {rel_name} twice or with {} nodes, but the index has {nodes:?}",
                    shard_meta.shard,
                    shard_meta.nodes
                );
                let dir = relation_shard_dir(&edges_root, &rel_name, shard_meta.shard);
                let shard = ShardEdgeVersions::open(
                    &dir,
                    shard_meta,
                    rel_meta.direction,
                    rel_meta.has_sort_key,
                )?;
                shards[shard_meta.shard] = Some(Arc::new(shard));
            }
            relations.insert(
                rel_name,
                RelationEdgeVersions {
                    direction: rel_meta.direction,
                    src_type: rel_meta.src_type,
                    dst_type: rel_meta.dst_type,
                    has_sort_key: rel_meta.has_sort_key,
                    shards,
                },
            );
        }
        Ok(relations)
    }
}
