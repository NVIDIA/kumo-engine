// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::builder::shard_node_count;
use crate::graph::{sync_directory, sync_directory_chain, sync_file_len};
use crate::reader::advise_random;
use anyhow::{anyhow, ensure, Context, Result};
use diskgraph_core::metadata::{DatasetMetadata, NodeTypeMetadata};
use diskgraph_core::time::TimeUnit;
use diskgraph_rowpack::{read_varint, write_varint, CellRef, RowPackDecoder};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, ErrorKind, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const VERSIONS_DIR: &str = "versions";
pub const VERSIONS_MANIFEST_FILENAME: &str = "manifest.json";
pub const VOCAB_FILENAME: &str = "vocab.json";
pub const APPEND_STAGING_PREFIX: &str = ".versions-append-";
const VERSIONS_FORMAT_VERSION: u32 = 2;
const FORWARD_FORMAT_VERSION: u32 = 2;
const APPEND_DIR: &str = "append";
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
    pub history_end: Option<i64>,
    pub shards: Vec<ShardVersionsMeta>,
}

impl TableVersionsMeta {
    pub fn check_history_end(&self, name: &str) -> Result<()> {
        for meta in &self.shards {
            ensure!(
                self.history_end.is_some() || meta.versioned_nodes == 0,
                "versions sidecar lists versioned nodes in shard {} of table {name} but no history_end; run build_versions again",
                meta.shard
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShardVersionsMeta {
    pub shard: usize,
    pub nodes: u64,
    pub versioned_nodes: u64,
    pub versions: u64,
}

#[derive(Debug, Clone)]
pub struct TableVersionsInput {
    pub changed_columns: Vec<String>,
    pub history_end: Option<i64>,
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
}

pub type EntryParts<'a> = (Vec<i64>, Vec<(usize, Vec<(usize, CellRef<'a>)>)>);

impl EntryBatch {
    pub fn push_entry(&mut self, local: u64, entry: &[u8]) -> Result<()> {
        let mut head = entry;
        let (m, _) = read_head(&mut head)?;
        self.bytes.extend_from_slice(entry);
        self.entries.push((local, self.bytes.len()));
        self.versions += u64::from(m);
        Ok(())
    }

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
        let mut cells = Vec::new();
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
        Ok(())
    }
}

pub fn shard_dir(versions_dir: &Path, table: &str, shard: usize) -> PathBuf {
    versions_dir
        .join(table.to_lowercase())
        .join(format!("shard-{shard:05}"))
}

fn bitmap_len(nodes: u64) -> u64 {
    nodes / 8 + u64::from(nodes % 8 != 0)
}

fn le_u64(bytes: &[u8]) -> u64 {
    let mut word = [0u8; 8];
    word[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(word)
}

fn stage(
    index_dir: &Path,
    forward: bool,
    base_index_build_id: &str,
    timestamp_unit: TimeUnit,
    history_spec: serde_json::Value,
    tables: &BTreeMap<String, TableVersionsInput>,
    vocab: &[u8],
) -> Result<(tempfile::TempDir, VersionsManifest)> {
    let mut table_metas = BTreeMap::new();
    for (name, table) in tables {
        let mut shards: Vec<ShardVersionsMeta> = Vec::new();
        for shard in &table.shards {
            ensure!(
                shards.iter().all(|meta| meta.shard != shard.shard),
                "table {name} lists shard {} twice",
                shard.shard
            );
            shards.push(shard_meta(shard).with_context(|| format!("table {name}"))?);
        }
        let table_meta = TableVersionsMeta {
            changed_columns: table.changed_columns.clone(),
            history_end: table.history_end,
            shards,
        };
        table_metas.insert(name.clone(), table_meta);
    }
    let (prefix, format_version) = if forward {
        (APPEND_STAGING_PREFIX, FORWARD_FORMAT_VERSION)
    } else {
        (".versions-new-", VERSIONS_FORMAT_VERSION)
    };
    let manifest = VersionsManifest {
        format_version,
        base_index_build_id: base_index_build_id.to_string(),
        timestamp_unit,
        history_spec,
        tables: table_metas,
    };

    let staging = tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in(index_dir)?;
    for (name, table) in tables {
        for shard in &table.shards {
            let dir = shard_dir(staging.path(), name, shard.shard);
            write_shard(&dir, shard)?;
            for file in [OFFSETS_FILENAME, ENTRIES_FILENAME, HAS_VERSIONS_FILENAME] {
                sync_file_len(&dir.join(file))?;
            }
            sync_directory_chain(&dir, staging.path())?;
        }
    }
    let vocab_path = staging.path().join(VOCAB_FILENAME);
    fs::write(&vocab_path, vocab)?;
    sync_file_len(&vocab_path)?;
    let manifest_path = staging.path().join(VERSIONS_MANIFEST_FILENAME);
    fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)?;
    sync_file_len(&manifest_path)?;
    sync_directory(staging.path())?;
    Ok((staging, manifest))
}

pub fn write_versions(
    index_dir: &Path,
    base_index_build_id: &str,
    timestamp_unit: TimeUnit,
    history_spec: serde_json::Value,
    tables: &BTreeMap<String, TableVersionsInput>,
    vocab: &[u8],
) -> Result<VersionsManifest> {
    let (staging, manifest) = stage(
        index_dir,
        false,
        base_index_build_id,
        timestamp_unit,
        history_spec,
        tables,
        vocab,
    )?;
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

pub fn write_generation(
    index_dir: &Path,
    generation: u32,
    base_index_build_id: &str,
    timestamp_unit: TimeUnit,
    history_spec: serde_json::Value,
    tables: &BTreeMap<String, TableVersionsInput>,
    vocab: &[u8],
) -> Result<VersionsManifest> {
    let (staging, manifest) = stage(
        index_dir,
        true,
        base_index_build_id,
        timestamp_unit,
        history_spec,
        tables,
        vocab,
    )?;
    let versions_dir = index_dir.join(VERSIONS_DIR);
    let append = versions_dir.join(APPEND_DIR);
    if !append.is_dir() {
        fs::create_dir(&append)?;
        sync_directory(&versions_dir)?;
    }
    let target = append.join(format!("{generation:06}"));
    fs::rename(staging.path(), &target).with_context(|| format!("publish {}", target.display()))?;
    let _ = staging.keep();
    sync_directory(&append)?;
    Ok(manifest)
}

pub fn generations(versions_dir: &Path) -> Result<Vec<(u32, PathBuf)>> {
    let dir = versions_dir.join(APPEND_DIR);
    let listing = match fs::read_dir(&dir) {
        Ok(listing) => listing,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error).context(format!("list {}", dir.display())),
    };
    let mut found = Vec::new();
    for entry in listing {
        let entry = entry.with_context(|| format!("list {}", dir.display()))?;
        let name = entry.file_name();
        let generation = name
            .to_str()
            .filter(|name| name.len() == 6 && name.bytes().all(|byte| byte.is_ascii_digit()))
            .and_then(|name| name.parse::<u32>().ok());
        found.extend(generation.map(|generation| (generation, entry.path())));
    }
    found.sort_unstable();
    Ok(found)
}

pub fn current_generation(versions_dir: &Path) -> Result<Option<(u32, PathBuf)>> {
    Ok(generations(versions_dir)?.pop())
}

pub fn read_manifest(dir: &Path, metadata: &DatasetMetadata) -> Result<Option<VersionsManifest>> {
    let path = dir.join(VERSIONS_MANIFEST_FILENAME);
    match fs::read(&path) {
        Ok(bytes) => parse_manifest(&path, &bytes, VERSIONS_FORMAT_VERSION, metadata).map(Some),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).context(format!("read {}", path.display())),
    }
}

pub fn read_generation(
    versions_dir: &Path,
    metadata: &DatasetMetadata,
) -> Result<Option<(u32, PathBuf, VersionsManifest)>> {
    let Some((number, dir)) = current_generation(versions_dir)? else {
        return Ok(None);
    };
    let path = dir.join(VERSIONS_MANIFEST_FILENAME);
    let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    let manifest = parse_manifest(&path, &bytes, FORWARD_FORMAT_VERSION, metadata)?;
    Ok(Some((number, dir, manifest)))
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
    }
    Ok(ShardVersionsMeta {
        shard: shard.shard,
        nodes: shard.nodes,
        versioned_nodes,
        versions,
    })
}

fn write_shard(dir: &Path, shard: &ShardVersionsInput) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut bits = vec![0u8; usize::try_from(bitmap_len(shard.nodes))?];
    let mut offsets = BufWriter::new(File::create(dir.join(OFFSETS_FILENAME))?);
    let mut entries = File::create(dir.join(ENTRIES_FILENAME))?;
    let mut start = 0u64;
    offsets.write_all(&start.to_le_bytes())?;
    for batch in &shard.batches {
        for &(local, end) in &batch.entries {
            bits[(local / 8) as usize] |= 1 << (local % 8);
            offsets.write_all(&(start + end as u64).to_le_bytes())?;
        }
        entries.write_all(&batch.bytes)?;
        start += batch.bytes.len() as u64;
    }
    offsets.flush()?;
    fs::write(dir.join(HAS_VERSIONS_FILENAME), bits)?;
    Ok(())
}

struct ShardFile {
    nodes: u64,
    bits: Mmap,
    offsets: Mmap,
    entries: Mmap,
    rank: Vec<u64>,
}

pub struct ShardVersions {
    first: Option<ShardFile>,
    forward: Option<ShardFile>,
    history_end: Option<i64>,
}

fn map_file(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    Ok(unsafe { Mmap::map(&file) }?)
}

impl ShardFile {
    fn open(dir: &Path, meta: &ShardVersionsMeta) -> Result<Self> {
        let bits = map_file(&dir.join(HAS_VERSIONS_FILENAME))?;
        let offsets = map_file(&dir.join(OFFSETS_FILENAME))?;
        let entries = map_file(&dir.join(ENTRIES_FILENAME))?;
        advise_random(&entries);
        let mut rank = Vec::with_capacity(bits.len() / 8 + 1);
        let mut set = 0u64;
        for word in bits.chunks(8) {
            rank.push(set);
            set += u64::from(le_u64(word).count_ones());
        }
        ensure!(
            bits.len() as u64 == bitmap_len(meta.nodes)
                && set == meta.versioned_nodes
                && offsets.len() as u64 == (set + 1) * 8,
            "{} has {} bitmap bytes, {set} bits set and {} offset bytes for {} nodes and {} versioned nodes",
            dir.display(),
            bits.len(),
            offsets.len(),
            meta.nodes,
            meta.versioned_nodes
        );
        let last = offsets
            .chunks_exact(8)
            .map(le_u64)
            .try_fold(0, |end, offset| (offset >= end).then_some(offset));
        ensure!(
            le_u64(&offsets[..8]) == 0 && last == Some(entries.len() as u64),
            "{} has offsets that do not ascend from 0 to the {} bytes of {ENTRIES_FILENAME}",
            dir.display(),
            entries.len()
        );
        Ok(Self {
            nodes: meta.nodes,
            bits,
            offsets,
            entries,
            rank,
        })
    }

    fn entry(&self, local: u64) -> Result<Option<&[u8]>> {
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
        Ok(Some(
            &self.entries[start..le_u64(&self.offsets[at + 8..at + 16]) as usize],
        ))
    }
}

impl ShardVersions {
    pub fn open_forward(dir: &Path, meta: &ShardVersionsMeta) -> Result<Self> {
        Ok(Self {
            first: None,
            forward: Some(ShardFile::open(dir, meta)?),
            history_end: None,
        })
    }

    fn entry(&self, forward: bool, local: u64) -> Result<Option<&[u8]>> {
        let part = if forward { &self.forward } else { &self.first };
        part.as_ref().map_or(Ok(None), |part| part.entry(local))
    }

    pub fn entries(&self, locals: Range<u64>) -> impl Iterator<Item = (u64, &[u8])> + '_ {
        let nodes = self.forward.as_ref().map_or(0, |part| part.nodes);
        let locals = locals.start..locals.end.min(nodes);
        locals.filter_map(move |local| self.entry(true, local).ok().flatten().map(|e| (local, e)))
    }

    pub fn entry_parts<'a>(
        &'a self,
        decoder: &RowPackDecoder,
        local: u64,
    ) -> Result<Option<EntryParts<'a>>> {
        let Some(entry) = self.entry(true, local)? else {
            return Ok(None);
        };
        let parts = parts(decoder, entry)
            .with_context(|| format!("local id {local} has a bad version entry"))?;
        Ok(Some(parts))
    }

    pub fn version_at(&self, local: u64, tau: i64) -> Result<i64> {
        let forward = self.history_end.map_or(true, |end| tau >= end);
        let Some(mut entry) = self.entry(forward, local)? else {
            return Ok(0);
        };
        let context = || format!("local id {local} has a bad version entry");
        let (m, mut tick) = read_head(&mut entry).with_context(context)?;
        let shift = if forward { i64::from(m) } else { 0 };
        for after in 0..m {
            if after > 0 {
                tick = older_tick(&mut entry, tick).with_context(context)?;
            }
            if tick <= tau {
                return Ok(i64::from(after) - shift);
            }
        }
        Ok(i64::from(m) - shift)
    }

    pub fn row<'a>(
        &self,
        decoder: &RowPackDecoder,
        local: u64,
        version: i64,
        stored: &'a [u8],
        out: &'a mut Vec<u8>,
    ) -> Result<&'a [u8]> {
        if version == 0 {
            return Ok(stored);
        }
        let forward = version < 0;
        let entry = self
            .entry(forward, local)?
            .ok_or_else(|| anyhow!("local id {local} has no versions"))?;
        let start = out.len();
        splice(decoder, entry, version.unsigned_abs(), forward, stored, out)
            .with_context(|| format!("local id {local} has no readable version {version}"))?;
        Ok(&out[start..])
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

fn splice(
    decoder: &RowPackDecoder,
    mut entry: &[u8],
    version: u64,
    forward: bool,
    stored: &[u8],
    out: &mut Vec<u8>,
) -> Result<()> {
    let (m, mut tick) = read_head(&mut entry)?;
    ensure!(version <= u64::from(m), "the entry has {m} versions");
    let after = if forward {
        u64::from(m) - version
    } else {
        version
    };
    for _ in 1..m {
        tick = older_tick(&mut entry, tick)?;
    }
    let mut cells = Vec::new();
    read_series(entry, m as usize, |column, bits, count, block| {
        let changes = ones_below(bits, after as usize);
        let index = if forward {
            changes
        } else {
            changes.checked_sub(1).unwrap_or(count)
        };
        let (cell, len) = decoder.block_cell(column, block, count, index)?;
        cells.extend(cell.map(|cell| (column, cell)));
        Ok(len)
    })?;
    decoder.splice_row(stored, &cells, out)
}

fn parts<'a>(decoder: &RowPackDecoder, mut entry: &'a [u8]) -> Result<EntryParts<'a>> {
    let (m, mut tick) = read_head(&mut entry)?;
    let mut ticks = vec![tick];
    for _ in 1..m {
        tick = older_tick(&mut entry, tick)?;
        ticks.push(tick);
    }
    ticks.reverse();
    let (m, mut series, mut cells) = (ticks.len(), Vec::new(), Vec::new());
    read_series(entry, m, |column, bits, count, block| {
        let len = decoder.block_cells(column, block, count, &mut cells)?;
        let newest_first = (0..m).filter(|&bit| (bits[bit / 8] >> (bit % 8)) & 1 == 1);
        let indexes = newest_first.map(|bit| m - 1 - bit);
        let mut pairs: Vec<_> = indexes.zip(cells.iter().copied()).collect();
        pairs.reverse();
        series.push((column, pairs));
        Ok(len)
    })?;
    Ok((ticks, series))
}

fn read_series<'a>(
    mut entry: &'a [u8],
    m: usize,
    mut block: impl FnMut(usize, &'a [u8], usize, &'a [u8]) -> Result<usize>,
) -> Result<()> {
    let k = read_varint(&mut entry)?;
    ensure!(k >= 1, "the entry has no series");
    let width = bitmap_len(m as u64) as usize;
    let mut next = 0;
    for _ in 0..k {
        let column = read_varint(&mut entry)? as usize;
        let bits = entry
            .get(..width)
            .ok_or_else(|| anyhow!("the tick bitmap of column {column} is cut off"))?;
        entry = &entry[width..];
        let count = ones_below(bits, m);
        ensure!(
            column >= next && count >= 1 && count == ones_below(bits, 8 * width),
            "column {column} is out of order or has a bad tick bitmap"
        );
        entry = &entry[block(column, bits, count, entry)?..];
        next = column + 1;
    }
    ensure!(
        entry.is_empty(),
        "the entry has {} bytes after its last series",
        entry.len()
    );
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

    pub fn load_all(
        root: &Path,
        metadata: &DatasetMetadata,
    ) -> Result<(HashMap<String, Self>, Option<u32>)> {
        let versions_dir = root.join(VERSIONS_DIR);
        let Some(manifest) = read_manifest(&versions_dir, metadata)? else {
            return Ok((HashMap::new(), None));
        };
        let generation = read_generation(&versions_dir, metadata)?;
        let mut names: BTreeSet<&String> = manifest.tables.keys().collect();
        if let Some((_, _, generation)) = &generation {
            names.extend(generation.tables.keys());
        }
        let mut tables = HashMap::new();
        for name in names {
            let node_type = metadata
                .node_types
                .iter()
                .find(|node_type| node_type.name == *name)
                .ok_or_else(|| anyhow!("versions sidecar names unknown table {name}"))?;
            let table = manifest.tables.get(name);
            let history_end = table.and_then(|table| table.history_end);
            let first = table.map(|table| (versions_dir.as_path(), table));
            let first_shards = open_shards(node_type, name, first)?;
            if let Some(table) = table {
                table.check_history_end(name)?;
            }
            let forward = generation.as_ref().and_then(|(_, dir, generation)| {
                Some((dir.as_path(), generation.tables.get(name)?))
            });
            let forward_shards = open_shards(node_type, name, forward)?;
            let mut changed_columns: Vec<String> = first
                .into_iter()
                .chain(forward)
                .flat_map(|(_, table)| table.changed_columns.iter().cloned())
                .collect();
            changed_columns.sort();
            changed_columns.dedup();
            let shards = first_shards
                .into_iter()
                .zip(forward_shards)
                .map(|(first, forward)| {
                    let present = first.is_some() || forward.is_some();
                    present.then(|| {
                        Arc::new(ShardVersions {
                            first,
                            forward,
                            history_end,
                        })
                    })
                })
                .collect();
            let versions = Self {
                changed_columns,
                shards,
            };
            tables.insert(name.clone(), versions);
        }
        Ok((tables, generation.map(|(number, ..)| number)))
    }
}

fn parse_manifest(
    path: &Path,
    bytes: &[u8],
    format: u32,
    metadata: &DatasetMetadata,
) -> Result<VersionsManifest> {
    let manifest: VersionsManifest =
        serde_json::from_slice(bytes).with_context(|| format!("parse {}", path.display()))?;
    ensure!(
        manifest.format_version == format
            && metadata.index_build_id.as_deref() == Some(&*manifest.base_index_build_id)
            && manifest.timestamp_unit == metadata.timestamp_unit,
        "{} (format {}, index build {:?}, clock {:?}) does not match the index (format {format}, index build {:?}, clock {:?})",
        path.display(),
        manifest.format_version,
        manifest.base_index_build_id,
        manifest.timestamp_unit,
        metadata.index_build_id,
        metadata.timestamp_unit
    );
    Ok(manifest)
}

fn open_shards(
    node_type: &NodeTypeMetadata,
    name: &str,
    source: Option<(&Path, &TableVersionsMeta)>,
) -> Result<Vec<Option<ShardFile>>> {
    let mut shards: Vec<Option<ShardFile>> = node_type.shards.iter().map(|_| None).collect();
    let Some((dir, table)) = source else {
        return Ok(shards);
    };
    for meta in &table.shards {
        let nodes = shard_node_count(node_type, meta.shard).ok();
        ensure!(
            nodes == Some(meta.nodes) && shards[meta.shard].is_none(),
            "{} lists shard {} of table {name} twice or with {} nodes, but the index has {nodes:?}",
            dir.display(),
            meta.shard,
            meta.nodes
        );
        shards[meta.shard] = Some(ShardFile::open(&shard_dir(dir, name, meta.shard), meta)?);
    }
    Ok(shards)
}
