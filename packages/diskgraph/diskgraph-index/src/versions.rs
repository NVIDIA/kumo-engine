// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::builder::shard_node_count;
use crate::graph::{sync_directory, sync_directory_chain, sync_file_len};
use crate::reader::advise_random;
use anyhow::{anyhow, ensure, Context, Result};
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_core::time::TimeUnit;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const VERSIONS_DIR: &str = "versions";
pub const VERSIONS_MANIFEST_FILENAME: &str = "manifest.json";
pub const VOCAB_FILENAME: &str = "vocab.json";
const VERSIONS_FORMAT_VERSION: u32 = 1;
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
    pub entries: Vec<VersionEntry>,
}

#[derive(Debug, Clone)]
pub struct VersionEntry {
    pub local: u64,
    pub times: Vec<i64>,
    pub rows: Vec<Vec<u8>>,
}

fn shard_dir(versions_dir: &Path, table: &str, shard: usize) -> PathBuf {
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

pub fn write_versions(
    index_dir: &Path,
    base_index_build_id: &str,
    timestamp_unit: TimeUnit,
    history_spec: serde_json::Value,
    tables: &BTreeMap<String, TableVersionsInput>,
    vocab: &[u8],
) -> Result<VersionsManifest> {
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
            shards,
        };
        table_metas.insert(name.clone(), table_meta);
    }
    let manifest = VersionsManifest {
        format_version: VERSIONS_FORMAT_VERSION,
        base_index_build_id: base_index_build_id.to_string(),
        timestamp_unit,
        history_spec,
        tables: table_metas,
    };

    let staging = tempfile::Builder::new()
        .prefix(".versions-new-")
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
    let mut versions = 0;
    for entry in &shard.entries {
        ensure!(
            entry.local >= next_local
                && entry.local < shard.nodes
                && !entry.times.is_empty()
                && entry.times.len() == entry.rows.len()
                && entry.times.windows(2).all(|pair| pair[0] < pair[1]),
            "shard {} local id {} needs an ascending id below {} nodes and one row per strictly ascending time",
            shard.shard,
            entry.local,
            shard.nodes
        );
        next_local = entry.local + 1;
        versions += entry.times.len() as u64;
    }
    Ok(ShardVersionsMeta {
        shard: shard.shard,
        nodes: shard.nodes,
        versioned_nodes: shard.entries.len() as u64,
        versions,
    })
}

fn write_shard(dir: &Path, shard: &ShardVersionsInput) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut bits = vec![0u8; usize::try_from(bitmap_len(shard.nodes))?];
    let mut offsets = BufWriter::new(File::create(dir.join(OFFSETS_FILENAME))?);
    let mut entries = BufWriter::new(File::create(dir.join(ENTRIES_FILENAME))?);
    let mut end = 0u64;
    offsets.write_all(&end.to_le_bytes())?;
    for entry in &shard.entries {
        bits[(entry.local / 8) as usize] |= 1 << (entry.local % 8);
        entries.write_all(&(entry.times.len() as u32).to_le_bytes())?;
        for time in &entry.times {
            entries.write_all(&time.to_le_bytes())?;
        }
        for row in &entry.rows {
            entries.write_all(&(row.len() as u32).to_le_bytes())?;
        }
        end += 4 + 12 * entry.times.len() as u64;
        for row in &entry.rows {
            entries.write_all(row)?;
            end += row.len() as u64;
        }
        offsets.write_all(&end.to_le_bytes())?;
    }
    offsets.flush()?;
    entries.flush()?;
    fs::write(dir.join(HAS_VERSIONS_FILENAME), bits)?;
    Ok(())
}

pub struct ShardVersions {
    nodes: u64,
    bits: Mmap,
    offsets: Mmap,
    entries: Mmap,
    rank: Vec<u64>,
}

type Entry<'a> = (&'a [u8], &'a [u8], &'a [u8]);

fn map_file(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    Ok(unsafe { Mmap::map(&file) }?)
}

impl ShardVersions {
    pub fn open(dir: &Path, meta: &ShardVersionsMeta) -> Result<Self> {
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

    fn entry(&self, local: u64) -> Result<Option<Entry<'_>>> {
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
        let bytes = &self.entries[start..le_u64(&self.offsets[at + 8..at + 16]) as usize];
        let count = bytes.get(..4).map_or(0, le_u64);
        let header = 4 + 12 * count;
        ensure!(
            count > 0 && header <= bytes.len() as u64,
            "local id {local} has a version entry with a bad header"
        );
        let (times, lens) = bytes[4..header as usize].split_at(8 * count as usize);
        let rows = &bytes[header as usize..];
        let mut pairs = times.chunks_exact(8).zip(times.chunks_exact(8).skip(1));
        ensure!(
            lens.chunks_exact(4).map(le_u64).sum::<u64>() == rows.len() as u64
                && pairs.all(|(a, b)| (le_u64(a) as i64) < (le_u64(b) as i64)),
            "local id {local} has a version entry with bad row lengths or times that are not strictly ascending"
        );
        Ok(Some((times, lens, rows)))
    }

    pub fn version_at(&self, local: u64, tau: i64) -> Result<u32> {
        Ok(self.entry(local)?.map_or(0, |(times, _, _)| {
            let visible = times
                .chunks_exact(8)
                .take_while(|time| le_u64(time) as i64 <= tau);
            visible.count() as u32
        }))
    }

    pub fn row(&self, local: u64, version: u32) -> Result<&[u8]> {
        let (_, lens, rows) = self
            .entry(local)?
            .ok_or_else(|| anyhow!("local id {local} has no versions"))?;
        let index = version as usize;
        ensure!(
            index >= 1 && index * 4 <= lens.len(),
            "local id {local} has no version {version}"
        );
        let start: u64 = lens[..(index - 1) * 4].chunks_exact(4).map(le_u64).sum();
        let len = le_u64(&lens[(index - 1) * 4..index * 4]);
        Ok(&rows[start as usize..(start + len) as usize])
    }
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
