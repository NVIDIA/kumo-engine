// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::builder::shard_node_count;
use crate::graph::{sync_directory, sync_file_len};
use crate::reader::advise_random;
use anyhow::{anyhow, ensure, Context, Result};
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_core::time::TimeUnit;
use diskgraph_rowpack::{read_varint, write_varint, CellRef, RowPackDecoder};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, ErrorKind, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tempfile::TempDir;

pub const VERSIONS_DIR: &str = "versions";
pub const VERSIONS_MANIFEST_FILENAME: &str = "manifest.json";
pub const VOCAB_FILENAME: &str = "vocab.json";
const VERSIONS_FORMAT_VERSION: u32 = 2;
const HAS_VERSIONS_FILENAME: &str = "has_versions.bin";
const OFFSETS_FILENAME: &str = "offsets.bin";
const ENTRIES_FILENAME: &str = "versions.bin";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VersionsManifest {
    pub format_version: u32,
    pub base_index_build_id: String,
    pub timestamp_unit: TimeUnit,
    pub history_spec: serde_json::Value,
    pub tables: BTreeMap<String, TableVersionsMeta>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableVersionsMeta {
    pub changed_columns: Vec<String>,
    pub shards: Vec<ShardVersionsMeta>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShardVersionsMeta {
    pub shard: usize,
    pub nodes: u64,
    pub versioned_nodes: u64,
    pub versions: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_changed_at: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_changed_at: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct TableVersionsInput {
    pub changed_columns: Vec<String>,
    pub shards: Vec<ShardVersionsInput>,
}

#[derive(Debug, Clone)]
pub struct ShardVersionsInput {
    pub shard: usize,
    pub nodes: u64,
    pub batches: Vec<EntryBatch>,
}

#[derive(Debug, Clone, Default)]
pub struct EntryBatch {
    bytes: Vec<u8>,
    entries: Vec<(u64, usize)>,
    versions: u64,
    min_tick: Option<i64>,
    max_tick: Option<i64>,
}

impl EntryBatch {
    pub fn push(
        &mut self,
        decoder: &RowPackDecoder,
        local: u64,
        ticks: &[i64],
        series: &[(usize, &[(usize, CellRef<'_>)])],
    ) -> Result<()> {
        let m = ticks.len();
        ensure!(
            ticks.windows(2).all(|pair| pair[0] < pair[1])
                && !series.is_empty()
                && series.windows(2).all(|pair| pair[0].0 < pair[1].0)
                && series.iter().all(|(_, changes)| {
                    changes.windows(2).all(|pair| pair[0].0 < pair[1].0)
                        && changes.last().is_some_and(|change| change.0 < m)
                }),
            "local id {local} needs strictly ascending ticks, and series in strictly ascending column order with strictly ascending tick indexes below {m}"
        );
        write_varint(m as u64, &mut self.bytes);
        self.bytes.extend_from_slice(&ticks[m - 1].to_le_bytes());
        for pair in ticks.windows(2).rev() {
            write_varint(pair[1].abs_diff(pair[0]), &mut self.bytes);
        }
        write_varint(series.len() as u64, &mut self.bytes);
        let max_changes = series
            .iter()
            .map(|(_, changes)| changes.len())
            .max()
            .unwrap_or(0);
        let mut cells = Vec::with_capacity(max_changes);
        for &(column, changes) in series {
            write_varint(column as u64, &mut self.bytes);
            let bits = self.bytes.len();
            self.bytes.resize(bits + bitmap_len(m as u64) as usize, 0);
            cells.clear();
            for &(index, cell) in changes.iter().rev() {
                let bit = m - 1 - index;
                self.bytes[bits + bit / 8] |= 1 << (bit % 8);
                cells.push(cell);
            }
            decoder.write_cells(column, &cells, &mut self.bytes)?;
        }
        self.entries.push((local, self.bytes.len()));
        self.versions += m as u64;
        let mut real_ticks = ticks
            .iter()
            .copied()
            .filter(|&t| t != i64::MIN && t != i64::MAX);
        if let Some(first) = real_ticks.next() {
            let last = real_ticks.next_back().unwrap_or(first);
            self.min_tick = Some(self.min_tick.map_or(first, |v| v.min(first)));
            self.max_tick = Some(self.max_tick.map_or(last, |v| v.max(last)));
        }
        Ok(())
    }
}

fn shard_dir(versions_dir: &Path, table: &str, shard: usize) -> PathBuf {
    versions_dir
        .join(table.to_lowercase())
        .join(format!("shard-{shard:05}"))
}

pub(crate) fn bitmap_len(nodes: u64) -> u64 {
    nodes / 8 + u64::from(nodes % 8 != 0)
}

#[inline]
pub(crate) fn le_u64(bytes: &[u8]) -> u64 {
    let mut word = [0u8; 8];
    word[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(word)
}

pub(crate) fn sync_shard_files(dir: &Path, files: &[&str]) -> Result<()> {
    for file in files {
        sync_file_len(&dir.join(file))?;
    }
    sync_directory(dir)
}

pub fn write_versions(
    index_dir: &Path,
    base_index_build_id: &str,
    timestamp_unit: TimeUnit,
    history_spec: serde_json::Value,
    tables: &BTreeMap<String, TableVersionsInput>,
    vocab: &[u8],
) -> Result<VersionsManifest> {
    write_versions_with_staging(
        index_dir,
        base_index_build_id,
        timestamp_unit,
        history_spec,
        tables,
        vocab,
        |_| Ok(()),
    )
}

pub fn create_versions_staging_dir(index_dir: &Path) -> Result<TempDir> {
    Ok(tempfile::Builder::new()
        .prefix(".versions-new-")
        .tempdir_in(index_dir)?)
}

pub struct ShardVersionsWriter {
    dir: PathBuf,
    shard: usize,
    nodes: u64,
    bits: Vec<u8>,
    offsets: BufWriter<File>,
    entries: BufWriter<File>,
    offset: u64,
    next_local: u64,
    versioned_nodes: u64,
    versions: u64,
    min_changed_at: Option<i64>,
    max_changed_at: Option<i64>,
}

impl ShardVersionsWriter {
    pub fn create(
        staging_dir: &Path,
        table_name: &str,
        shard: usize,
        nodes: u64,
    ) -> Result<Self> {
        let dir = shard_dir(staging_dir, table_name, shard);
        fs::create_dir_all(&dir)?;
        let bits = vec![0u8; usize::try_from(bitmap_len(nodes))?];
        let mut offsets = BufWriter::new(File::create(dir.join(OFFSETS_FILENAME))?);
        let entries = BufWriter::new(File::create(dir.join(ENTRIES_FILENAME))?);
        offsets.write_all(&0u64.to_le_bytes())?;
        Ok(Self {
            dir,
            shard,
            nodes,
            bits,
            offsets,
            entries,
            offset: 0,
            next_local: 0,
            versioned_nodes: 0,
            versions: 0,
            min_changed_at: None,
            max_changed_at: None,
        })
    }

    pub fn push_batch(&mut self, batch: &EntryBatch) -> Result<()> {
        for &(local, end) in &batch.entries {
            ensure!(
                local >= self.next_local && local < self.nodes,
                "shard {} local id {local} needs an ascending id below {} nodes",
                self.shard,
                self.nodes
            );
            self.bits[(local / 8) as usize] |= 1 << (local % 8);
            self.offsets
                .write_all(&(self.offset + end as u64).to_le_bytes())?;
            self.next_local = local + 1;
        }
        self.entries.write_all(&batch.bytes)?;
        self.offset += batch.bytes.len() as u64;
        self.versioned_nodes += batch.entries.len() as u64;
        self.versions += batch.versions;
        if let Some(t) = batch.min_tick {
            self.min_changed_at = Some(self.min_changed_at.map_or(t, |v| v.min(t)));
        }
        if let Some(t) = batch.max_tick {
            self.max_changed_at = Some(self.max_changed_at.map_or(t, |v| v.max(t)));
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<ShardVersionsMeta> {
        self.offsets.flush()?;
        self.entries.flush()?;
        drop(self.offsets);
        drop(self.entries);
        fs::write(self.dir.join(HAS_VERSIONS_FILENAME), &self.bits)?;
        sync_shard_files(
            &self.dir,
            &[OFFSETS_FILENAME, ENTRIES_FILENAME, HAS_VERSIONS_FILENAME],
        )?;
        Ok(ShardVersionsMeta {
            shard: self.shard,
            nodes: self.nodes,
            versioned_nodes: self.versioned_nodes,
            versions: self.versions,
            min_changed_at: self.min_changed_at,
            max_changed_at: self.max_changed_at,
        })
    }
}

pub fn write_single_shard(
    staging_dir: &Path,
    table_name: &str,
    shard: &ShardVersionsInput,
) -> Result<ShardVersionsMeta> {
    let mut writer = ShardVersionsWriter::create(staging_dir, table_name, shard.shard, shard.nodes)?;
    for batch in &shard.batches {
        writer
            .push_batch(batch)
            .with_context(|| format!("table {table_name}"))?;
    }
    writer.finish()
}

pub fn publish_staged_versions(
    index_dir: &Path,
    staging: TempDir,
    base_index_build_id: &str,
    timestamp_unit: TimeUnit,
    history_spec: serde_json::Value,
    table_metas: BTreeMap<String, TableVersionsMeta>,
    vocab: &[u8],
) -> Result<VersionsManifest> {
    for (name, table) in &table_metas {
        for (i, meta) in table.shards.iter().enumerate() {
            ensure!(
                table.shards[..i].iter().all(|prev| prev.shard != meta.shard),
                "table {name} lists shard {} twice",
                meta.shard
            );
        }
        if !table.shards.is_empty() {
            sync_directory(&staging.path().join(name.to_lowercase()))?;
        }
    }
    let manifest = VersionsManifest {
        format_version: VERSIONS_FORMAT_VERSION,
        base_index_build_id: base_index_build_id.to_string(),
        timestamp_unit,
        history_spec,
        tables: table_metas,
    };

    let vocab_path = staging.path().join(VOCAB_FILENAME);
    fs::write(&vocab_path, vocab)?;
    sync_file_len(&vocab_path)?;
    let manifest_path = staging.path().join(VERSIONS_MANIFEST_FILENAME);
    fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)?;
    sync_file_len(&manifest_path)?;
    sync_directory(staging.path())?;

    let target = index_dir.join(VERSIONS_DIR);
    #[cfg(target_os = "linux")]
    if exchange(staging.path(), &target).is_ok() {
        sync_directory(index_dir)?;
        return Ok(manifest);
    }
    let retired = tempfile::Builder::new()
        .prefix(".versions-old-")
        .tempdir_in(index_dir)?;
    let old = retired.path().join(VERSIONS_DIR);
    let had_old = match fs::rename(&target, &old) {
        Ok(()) => true,
        Err(error) if error.kind() == ErrorKind::NotFound => false,
        Err(error) => return Err(error).context(format!("move {}", target.display())),
    };
    if let Err(error) = fs::rename(staging.path(), &target) {
        if had_old {
            let _ = fs::rename(&old, &target);
        }
        return Err(error).context(format!("publish {}", target.display()));
    }
    let _ = staging.keep();
    sync_directory(index_dir)?;
    Ok(manifest)
}

pub fn write_versions_with_staging<F>(
    index_dir: &Path,
    base_index_build_id: &str,
    timestamp_unit: TimeUnit,
    history_spec: serde_json::Value,
    tables: &BTreeMap<String, TableVersionsInput>,
    vocab: &[u8],
    stage_extra: F,
) -> Result<VersionsManifest>
where
    F: FnOnce(&Path) -> Result<()>,
{
    for (name, table) in tables {
        for (i, shard) in table.shards.iter().enumerate() {
            ensure!(
                table.shards[..i].iter().all(|prev| prev.shard != shard.shard),
                "table {name} lists shard {} twice",
                shard.shard
            );
            shard_meta(shard).with_context(|| format!("table {name}"))?;
        }
    }

    let staging = create_versions_staging_dir(index_dir)?;
    let mut jobs: Vec<(&str, &ShardVersionsInput)> = Vec::new();
    for (name, table) in tables {
        if !table.shards.is_empty() {
            fs::create_dir_all(staging.path().join(name.to_lowercase()))?;
        }
        for shard in &table.shards {
            jobs.push((name.as_str(), shard));
        }
    }
    let metas: Vec<(&str, ShardVersionsMeta)> = jobs
        .par_iter()
        .map(|&(name, shard)| Ok((name, write_single_shard(staging.path(), name, shard)?)))
        .collect::<Result<Vec<_>>>()?;

    let mut table_metas: BTreeMap<String, TableVersionsMeta> = tables
        .iter()
        .map(|(name, table)| {
            (
                name.clone(),
                TableVersionsMeta {
                    changed_columns: table.changed_columns.clone(),
                    shards: Vec::with_capacity(table.shards.len()),
                },
            )
        })
        .collect();
    for (name, meta) in metas {
        table_metas
            .get_mut(name)
            .expect("table exists")
            .shards
            .push(meta);
    }
    stage_extra(staging.path())?;
    publish_staged_versions(
        index_dir,
        staging,
        base_index_build_id,
        timestamp_unit,
        history_spec,
        table_metas,
        vocab,
    )
}

#[cfg(target_os = "linux")]
fn exchange(a: &Path, b: &Path) -> std::io::Result<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let a = CString::new(a.as_os_str().as_bytes())?;
    let b = CString::new(b.as_os_str().as_bytes())?;
    let (at, flags) = (libc::AT_FDCWD, libc::RENAME_EXCHANGE);
    match unsafe { libc::syscall(libc::SYS_renameat2, at, a.as_ptr(), at, b.as_ptr(), flags) } {
        0 => Ok(()),
        _ => Err(std::io::Error::last_os_error()),
    }
}

fn shard_meta(shard: &ShardVersionsInput) -> Result<ShardVersionsMeta> {
    let mut next_local = 0;
    let mut versioned_nodes = 0;
    let mut versions = 0;
    let mut min_changed_at: Option<i64> = None;
    let mut max_changed_at: Option<i64> = None;
    for batch in &shard.batches {
        for &(local, _) in &batch.entries {
            ensure!(
                local >= next_local && local < shard.nodes,
                "shard {} local id {local} needs an ascending id below {} nodes",
                shard.shard,
                shard.nodes
            );
            next_local = local + 1;
        }
        versioned_nodes += batch.entries.len() as u64;
        versions += batch.versions;
        if let Some(t) = batch.min_tick {
            min_changed_at = Some(min_changed_at.map_or(t, |v| v.min(t)));
        }
        if let Some(t) = batch.max_tick {
            max_changed_at = Some(max_changed_at.map_or(t, |v| v.max(t)));
        }
    }
    Ok(ShardVersionsMeta {
        shard: shard.shard,
        nodes: shard.nodes,
        versioned_nodes,
        versions,
        min_changed_at,
        max_changed_at,
    })
}

pub(crate) struct IndexedBlobShard {
    nodes: u64,
    bits: Mmap,
    offsets: Mmap,
    entries: Mmap,
    rank: Vec<u64>,
}

pub(crate) fn map_file(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    Ok(unsafe { Mmap::map(&file) }?)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_rank_and_validate_offsets(
    dir: &Path,
    bits: &[u8],
    offsets: &[u8],
    entries_len: usize,
    entries_file: &str,
    nodes: u64,
    expected_active: u64,
    active_label: &str,
) -> Result<Vec<u64>> {
    let mut rank = Vec::with_capacity(bits.len() / 8 + 1);
    let mut set = 0u64;
    for word in bits.chunks(8) {
        rank.push(set);
        set += u64::from(le_u64(word).count_ones());
    }
    ensure!(
        bits.len() as u64 == bitmap_len(nodes)
            && set == expected_active
            && offsets.len() as u64 == (set + 1) * 8,
        "{} has {} bitmap bytes, {set} bits set and {} offset bytes for {nodes} nodes and {expected_active} {active_label}",
        dir.display(),
        bits.len(),
        offsets.len(),
    );
    let last = offsets
        .chunks_exact(8)
        .map(le_u64)
        .try_fold(0, |end, offset| (offset >= end).then_some(offset));
    ensure!(
        le_u64(&offsets[..8]) == 0 && last == Some(entries_len as u64),
        "{} has offsets that do not ascend from 0 to the {entries_len} bytes of {entries_file}",
        dir.display(),
    );
    Ok(rank)
}

impl IndexedBlobShard {
    pub(crate) fn open(
        dir: &Path,
        bits_file: &str,
        offsets_file: &str,
        entries_file: &str,
        nodes: u64,
        expected_active: u64,
        active_label: &str,
    ) -> Result<Self> {
        let bits = map_file(&dir.join(bits_file))?;
        let offsets = map_file(&dir.join(offsets_file))?;
        let entries = map_file(&dir.join(entries_file))?;
        advise_random(&entries);
        let rank = build_rank_and_validate_offsets(
            dir,
            &bits,
            &offsets,
            entries.len(),
            entries_file,
            nodes,
            expected_active,
            active_label,
        )?;
        Ok(Self {
            nodes,
            bits,
            offsets,
            entries,
            rank,
        })
    }

    pub(crate) fn contains(&self, local: u64) -> Result<bool> {
        ensure!(
            local < self.nodes,
            "local id {local} is out of range for {} nodes",
            self.nodes
        );
        let byte = self.bits[(local / 8) as usize];
        Ok((byte >> (local % 8)) & 1 != 0)
    }

    pub(crate) fn blob(&self, local: u64) -> Result<Option<&[u8]>> {
        ensure!(
            local < self.nodes,
            "local id {local} is out of range for {} nodes",
            self.nodes
        );
        let word_index = (local / 64) as usize;
        let word_start = word_index * 8;
        let word = le_u64(&self.bits[word_start..self.bits.len().min(word_start + 8)]);
        let bit = local % 64;
        if (word >> bit) & 1 == 0 {
            return Ok(None);
        }
        let below = u64::from((word & ((1u64 << bit) - 1)).count_ones());
        let at = (self.rank[word_index] + below) as usize * 8;
        let start = le_u64(&self.offsets[at..at + 8]) as usize;
        let end = le_u64(&self.offsets[at + 8..at + 16]) as usize;
        Ok(Some(&self.entries[start..end]))
    }
}

pub struct ShardVersions {
    shard: IndexedBlobShard,
}

impl ShardVersions {
    pub fn open(dir: &Path, meta: &ShardVersionsMeta) -> Result<Self> {
        let shard = IndexedBlobShard::open(
            dir,
            HAS_VERSIONS_FILENAME,
            OFFSETS_FILENAME,
            ENTRIES_FILENAME,
            meta.nodes,
            meta.versioned_nodes,
            "versioned nodes",
        )?;
        Ok(Self { shard })
    }

    pub fn has_version(&self, local: u64) -> Result<bool> {
        self.shard.contains(local)
    }

    fn entry(&self, local: u64) -> Result<Option<&[u8]>> {
        self.shard.blob(local)
    }

    pub fn version_at(&self, local: u64, tau: i64) -> Result<u32> {
        let Some(mut entry) = self.entry(local)? else {
            return Ok(0);
        };
        let context = || format!("local id {local} has a bad version entry");
        let (m, mut tick) = read_head(&mut entry).with_context(context)?;
        for version in 0..m {
            if version > 0 {
                tick = older_tick(&mut entry, tick).with_context(context)?;
            }
            if tick <= tau {
                return Ok(version);
            }
        }
        Ok(m)
    }

    /// Single-lookup version resolution + row splice at cutoff `tau`.
    ///
    /// - Returns `Ok(None)` if `local` has no versions (caller uses `base`, `out` untouched).
    /// - Returns `Ok(Some(0))` if `tau >= newest_tick` (caller uses `base`, `out` untouched).
    /// - Returns `Ok(Some(version))` with `version > 0` after appending the spliced rowpack bytes
    ///   for `version` to `out`.
    pub fn row_at(
        &self,
        local: u64,
        tau: i64,
        base: &[u8],
        decoder: &RowPackDecoder,
        out: &mut Vec<u8>,
    ) -> Result<Option<u32>> {
        let Some(mut entry) = self.entry(local)? else {
            return Ok(None);
        };
        let context = || format!("local id {local} has a bad version entry");
        let (m, mut tick) = read_head(&mut entry).with_context(context)?;
        if tick <= tau {
            return Ok(Some(0));
        }
        let mut version = m;
        let mut deltas_read = m - 1;
        for step in 1..m {
            tick = older_tick(&mut entry, tick).with_context(context)?;
            if tick <= tau {
                version = step;
                deltas_read = step;
                break;
            }
        }
        for _ in deltas_read + 1..m {
            tick = older_tick(&mut entry, tick).with_context(context)?;
        }
        splice_series(decoder, entry, m, version, base, out)
            .with_context(|| format!("local id {local} has no readable version {version}"))?;
        Ok(Some(version))
    }

    /// Visit every version of `local` whose validity interval overlaps `(lo_exclusive, hi_inclusive]`,
    /// ordered newest to oldest (`version = 0` first).
    ///
    /// - If `local` has no versions, yields `(0, None, None, base)` once (unless the range is empty).
    /// - Otherwise parses the tick header once and splices only versions overlapping the range
    ///   (using `base` directly without splicing for `version = 0`).
    /// - Stops early and returns `Ok(false)` if `on_version` returns `Ok(false)`.
    #[allow(clippy::too_many_arguments)]
    pub fn visit_versions_in_range<F>(
        &self,
        local: u64,
        lo_exclusive: Option<i64>,
        hi_inclusive: i64,
        base: &[u8],
        decoder: &RowPackDecoder,
        scratch: &mut Vec<u8>,
        mut on_version: F,
    ) -> Result<bool>
    where
        F: FnMut(u32, Option<i64>, Option<i64>, &[u8]) -> Result<bool>,
    {
        let Some(mut entry) = self.entry(local)? else {
            if lo_exclusive.is_some_and(|l| l >= hi_inclusive) {
                return Ok(true);
            }
            return on_version(0, None, None, base);
        };
        if lo_exclusive.is_some_and(|l| l >= hi_inclusive) {
            return Ok(true);
        }
        let context = || format!("local id {local} has a bad version entry");
        let (m, newest_tick) = read_head(&mut entry).with_context(context)?;
        let m_usize = m as usize;

        const INLINE_TICKS: usize = 32;
        let mut inline_ticks = [0i64; INLINE_TICKS];
        let mut heap_ticks = if m_usize > INLINE_TICKS {
            vec![0i64; m_usize]
        } else {
            Vec::new()
        };
        let desc_ticks: &mut [i64] = if m_usize <= INLINE_TICKS {
            &mut inline_ticks[..m_usize]
        } else {
            &mut heap_ticks[..]
        };

        desc_ticks[0] = newest_tick;
        let mut tick = newest_tick;
        for slot in desc_ticks.iter_mut().skip(1) {
            tick = older_tick(&mut entry, tick).with_context(context)?;
            *slot = tick;
        }

        let lo_inclusive = lo_exclusive.map(|l| l + 1);

        // v = 0: [ticks[m-1], +inf) == [desc_ticks[0], +inf)
        if desc_ticks[0] <= hi_inclusive && !on_version(0, Some(desc_ticks[0]), None, base)? {
            return Ok(false);
        }

        // v in 1..m: [desc_ticks[v], desc_ticks[v - 1])
        for v in 1..m_usize {
            let valid_to = desc_ticks[v - 1];
            if lo_inclusive.is_some_and(|l| valid_to <= l) {
                return Ok(true);
            }
            let valid_from = desc_ticks[v];
            if valid_from <= hi_inclusive {
                scratch.clear();
                splice_series(decoder, entry, m, v as u32, base, scratch)
                    .with_context(|| format!("local id {local} has no readable version {v}"))?;
                if !on_version(v as u32, Some(valid_from), Some(valid_to), scratch)? {
                    return Ok(false);
                }
            }
        }

        // v = m: (-inf, ticks[0]) == (-inf, desc_ticks[m - 1])
        let oldest_tick = desc_ticks[m_usize - 1];
        if lo_inclusive.map_or(true, |l| oldest_tick > l) {
            scratch.clear();
            splice_series(decoder, entry, m, m, base, scratch)
                .with_context(|| format!("local id {local} has no readable version {m}"))?;
            if !on_version(m, None, Some(oldest_tick), scratch)? {
                return Ok(false);
            }
        }

        Ok(true)
    }

    pub fn version_starts(
        &self,
        local: u64,
        hi_inclusive: i64,
        limit: usize,
        out: &mut Vec<(u32, Option<i64>)>,
    ) -> Result<()> {
        let Some(mut entry) = self.entry(local)? else {
            return Ok(());
        };
        let context = || format!("local id {local} has a bad version entry");
        let (m, mut tick) = read_head(&mut entry).with_context(context)?;
        let start = out.len();
        for version in 0..m {
            if out.len() - start == limit {
                return Ok(());
            }
            if version > 0 {
                tick = older_tick(&mut entry, tick).with_context(context)?;
            }
            if tick == i64::MIN {
                out.push((version, None));
                return Ok(());
            }
            if tick <= hi_inclusive {
                out.push((version, Some(tick)));
            }
        }
        if out.len() - start < limit {
            out.push((m, None));
        }
        Ok(())
    }

    /// Append all change ticks `t` of `local` in `(lo_exclusive, hi_inclusive]` in descending order
    /// (excluding `i64::MIN` and `i64::MAX` sentinels).
    pub fn change_ticks_in_range(
        &self,
        local: u64,
        lo_exclusive: Option<i64>,
        hi_inclusive: i64,
        out: &mut Vec<i64>,
    ) -> Result<()> {
        let Some(mut entry) = self.entry(local)? else {
            return Ok(());
        };
        if lo_exclusive.is_some_and(|l| l >= hi_inclusive) {
            return Ok(());
        }
        let context = || format!("local id {local} has a bad version entry");
        let (m, mut tick) = read_head(&mut entry).with_context(context)?;
        for step in 0..m {
            if step > 0 {
                tick = older_tick(&mut entry, tick).with_context(context)?;
            }
            if tick == i64::MIN || tick == i64::MAX {
                continue;
            }
            if lo_exclusive.is_some_and(|l| tick <= l) {
                break;
            }
            if tick <= hi_inclusive {
                out.push(tick);
            }
        }
        Ok(())
    }

    pub fn row<'a>(
        &self,
        decoder: &RowPackDecoder,
        local: u64,
        version: u32,
        stored: &'a [u8],
        out: &'a mut Vec<u8>,
    ) -> Result<&'a [u8]> {
        if version == 0 {
            return Ok(stored);
        }
        let start = out.len();
        self.rows(decoder, local, &[version], stored, out, |_| {})?;
        Ok(&out[start..])
    }

    pub fn rows(
        &self,
        decoder: &RowPackDecoder,
        local: u64,
        versions: &[u32],
        stored: &[u8],
        out: &mut Vec<u8>,
        on_row: impl FnMut(Range<usize>),
    ) -> Result<()> {
        let mut entry = self
            .entry(local)?
            .ok_or_else(|| anyhow!("local id {local} has no versions"))?;
        let context = || format!("local id {local} has a bad version entry");
        let (m, mut tick) = read_head(&mut entry).with_context(context)?;
        ensure!(
            versions.windows(2).all(|pair| pair[0] < pair[1])
                && versions.last().map_or(true, |&version| version <= m),
            "local id {local} has {m} versions, so it cannot read versions {versions:?}"
        );
        for _ in 1..m {
            tick = older_tick(&mut entry, tick).with_context(context)?;
        }
        splice_versions(decoder, entry, m, versions, stored, out, on_row)
            .with_context(|| format!("local id {local} has no readable versions {versions:?}"))
    }
}

fn read_head(entry: &mut &[u8]) -> Result<(u32, i64)> {
    let m = read_varint(entry)?;
    ensure!(
        (1..=u64::from(u32::MAX)).contains(&m),
        "the entry has {m} ticks"
    );
    let last = entry
        .get(..8)
        .ok_or_else(|| anyhow!("the newest tick is cut off"))?;
    let last = le_u64(last) as i64;
    *entry = &entry[8..];
    Ok((m as u32, last))
}

fn older_tick(entry: &mut &[u8], tick: i64) -> Result<i64> {
    let back = read_varint(entry)?;
    let older = tick.checked_sub_unsigned(back).filter(|_| back >= 1);
    older.ok_or_else(|| anyhow!("tick gap {back} before tick {tick} is out of range"))
}

fn ones_below(bits: &[u8], end: usize) -> usize {
    let whole: u32 = bits[..end / 8].iter().map(|byte| byte.count_ones()).sum();
    let part = bits
        .get(end / 8)
        .map_or(0, |byte| byte & ((1 << (end % 8)) - 1));
    (whole + part.count_ones()) as usize
}

fn splice_series(
    decoder: &RowPackDecoder,
    entry: &[u8],
    m: u32,
    version: u32,
    stored: &[u8],
    out: &mut Vec<u8>,
) -> Result<()> {
    splice_versions(decoder, entry, m, &[version], stored, out, |_| {})
}

fn splice_versions(
    decoder: &RowPackDecoder,
    mut entry: &[u8],
    m: u32,
    versions: &[u32],
    stored: &[u8],
    out: &mut Vec<u8>,
    mut on_row: impl FnMut(Range<usize>),
) -> Result<()> {
    const INLINE_CELLS: usize = 16;
    const NO_CELL: (usize, CellRef<'static>) = (
        usize::MAX,
        CellRef {
            tag: 0,
            bit: false,
            data: &[],
        },
    );

    let k = read_varint(&mut entry)?;
    let max_cols = decoder.context().columns.len() as u64;
    ensure!(
        k >= 1 && k <= max_cols,
        "the entry has {k} series for {max_cols} columns"
    );
    let k = k as usize;
    let width = bitmap_len(u64::from(m)) as usize;
    let rem = (m as usize) % 8;

    let slots = versions.len() * k;
    let mut inline = [NO_CELL; INLINE_CELLS];
    let mut heap = Vec::new();
    let cells = if slots <= INLINE_CELLS {
        &mut inline[..slots]
    } else {
        heap.resize(slots, NO_CELL);
        &mut heap[..]
    };

    let mut next = 0;
    for series in 0..k {
        let column = read_varint(&mut entry)? as usize;
        let bits = entry
            .get(..width)
            .ok_or_else(|| anyhow!("the tick bitmap of column {column} is cut off"))?;
        entry = &entry[width..];
        let count = ones_below(bits, m as usize);
        let trailing_zero = rem == 0 || (bits[width - 1] >> rem) == 0;
        ensure!(
            column >= next && count >= 1 && trailing_zero,
            "column {column} is out of order or has a bad tick bitmap"
        );
        let changes_in = |version: &u32| ones_below(bits, *version as usize);
        let mut at = versions.partition_point(|version| changes_in(version) == 0);
        let mut want = versions.get(at).map(changes_in);
        let len = decoder.block_cells(column, entry, count, |index, cell| {
            while want == Some(index + 1) {
                cells[at * k + series] = (column, cell);
                at += 1;
                want = versions.get(at).map(changes_in);
            }
        })?;
        entry = &entry[len..];
        next = column + 1;
    }
    ensure!(
        entry.is_empty(),
        "the entry has {} bytes after its last series",
        entry.len()
    );
    for row in cells.chunks_mut(k) {
        row.sort_unstable_by_key(|&(column, _)| column);
        let present = row.partition_point(|&(column, _)| column != usize::MAX);
        let start = out.len();
        decoder.splice_row(stored, &row[..present], out)?;
        on_row(start..out.len());
    }
    Ok(())
}

pub struct TableVersions {
    changed_columns: Vec<String>,
    shards: Vec<Option<Arc<ShardVersions>>>,
}

impl TableVersions {
    pub fn changed_columns(&self) -> &[String] {
        &self.changed_columns
    }

    pub fn shard(&self, index: usize) -> Option<&Arc<ShardVersions>> {
        self.shards.get(index)?.as_ref()
    }

    pub fn load_all(root: &Path, metadata: &DatasetMetadata) -> Result<HashMap<String, Self>> {
        let versions_dir = root.join(VERSIONS_DIR);
        let path = versions_dir.join(VERSIONS_MANIFEST_FILENAME);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(HashMap::new()),
            Err(error) => return Err(error).context(format!("read {}", path.display())),
        };
        let manifest: VersionsManifest =
            serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
        ensure!(
            manifest.format_version == VERSIONS_FORMAT_VERSION
                && metadata.index_build_id.as_deref() == Some(&*manifest.base_index_build_id)
                && manifest.timestamp_unit == metadata.timestamp_unit,
            "versions sidecar (format {}, index build {:?}, clock {:?}) does not match the index (format {VERSIONS_FORMAT_VERSION}, index build {:?}, clock {:?})",
            manifest.format_version,
            manifest.base_index_build_id,
            manifest.timestamp_unit,
            metadata.index_build_id,
            metadata.timestamp_unit
        );
        let mut tables = HashMap::new();
        for (name, table) in manifest.tables {
            let node_type = metadata
                .node_types
                .iter()
                .find(|node_type| node_type.name == name)
                .ok_or_else(|| anyhow!("versions sidecar names unknown table {name}"))?;
            let mut shards = vec![None; node_type.shards.len()];
            for meta in &table.shards {
                let nodes = shard_node_count(node_type, meta.shard).ok();
                ensure!(
                    nodes == Some(meta.nodes) && shards[meta.shard].is_none(),
                    "versions sidecar lists shard {} of table {name} twice or with {} nodes, but the index has {nodes:?}",
                    meta.shard,
                    meta.nodes
                );
                let dir = shard_dir(&versions_dir, &name, meta.shard);
                let shard = ShardVersions::open(&dir, meta)?;
                shards[meta.shard] = Some(Arc::new(shard));
            }
            let versions = Self {
                changed_columns: table.changed_columns,
                shards,
            };
            tables.insert(name, versions);
        }
        Ok(tables)
    }
}
