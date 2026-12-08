// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Result};
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_index::graph::GraphIndexReader;
use diskgraph_index::versions::{
    generations, read_generation, read_manifest, shard_dir, write_generation, ShardVersions,
    ShardVersionsMeta, TableVersionsMeta, APPEND_STAGING_PREFIX, VERSIONS_DIR, VOCAB_FILENAME,
};

use super::fold::fold_table;
use super::gate::{gate_history, Floors};
use super::spec::HistorySpec;
use super::{GatedHistory, VersionsReport};
use crate::col_stats::{merge_history_vocab, read_vocab, HistoryVocab};
use crate::cutoff_col_stats::lock_file;
use crate::errors::VersionsGateError;
use crate::graph_config::read_persisted_config;
use crate::index_metadata::{read_index_metadata, INDEX_METADATA_FILENAME};
use crate::snapshot_mirror::{relist_manifest_dir, MANIFEST_FILENAME};

pub fn append_versions(index_dir: &Path, spec: &HistorySpec) -> Result<VersionsReport> {
    let _lock = lock_versions(index_dir)?;
    let metadata: DatasetMetadata = serde_json::from_str(&read_index_metadata(index_dir)?)?;
    let versions_dir = index_dir.join(VERSIONS_DIR);
    let Some(first) = read_manifest(&versions_dir, &metadata)? else {
        let index = index_dir.display();
        bail!("{index} has no versions: run build_versions first");
    };
    for (name, table) in &first.tables {
        table.check_history_end(name)?;
    }
    let current = read_generation(&versions_dir, &metadata)?;
    clean_up(index_dir, current.as_ref().map(|&(number, ..)| number))?;
    let previous = current.as_ref().map(|(_, _, manifest)| &manifest.tables);
    let floor_of = |(name, table): (&String, &TableVersionsMeta)| {
        let old = previous.and_then(|tables| tables.get(name));
        let floor = old.map_or(table.history_end, |old| old.history_end);
        (name.clone(), floor)
    };
    let floors: Floors = first.tables.iter().map(floor_of).collect();
    let GatedHistory {
        mut report,
        tables: mut gated,
    } = gate_history(index_dir, spec, Some(&floors))?;
    gated.retain(|_, table| !table.changes.is_empty());
    if gated.is_empty() {
        return Ok(report);
    }
    for name in previous.into_iter().flat_map(BTreeMap::keys) {
        gated.entry(name.clone()).or_default();
    }
    let config = read_persisted_config(index_dir)?;
    let names: HashSet<String> = gated.keys().cloned().collect();
    let metadata_path = index_dir.join(INDEX_METADATA_FILENAME);
    let index = GraphIndexReader::open_subset(&metadata_path, index_dir, &names)?;
    let clock = metadata.timestamp_unit;
    let mut tables = BTreeMap::new();
    let mut batch_vocab = HistoryVocab::new();
    for (name, gated) in gated {
        let old = previous.and_then(|tables| tables.get(&name));
        let old_end = old.and_then(|old| old.history_end);
        let history_end = gated.newest_tick(clock).or(old_end);
        let shards = match (old, &current) {
            (Some(old), Some((_, dir, _))) => generation_shards(dir, &name, old)?,
            _ => BTreeMap::new(),
        };
        let (mut table, vocab) = fold_table(
            &index,
            &config,
            &name,
            gated,
            history_end,
            Some(&shards),
            &mut report,
        )?;
        if let Some(old) = old {
            let changed = &mut table.changed_columns;
            changed.extend(old.changed_columns.iter().cloned());
            changed.sort();
            changed.dedup();
        }
        if !vocab.is_empty() {
            batch_vocab.insert(name.clone(), vocab);
        }
        tables.insert(name, table);
    }
    ensure!(report.refusals.is_empty(), VersionsGateError(report));
    let (next, mut vocab, mut specs) = match current {
        Some((number, dir, manifest)) => {
            let specs: Vec<serde_json::Value> = serde_json::from_value(manifest.history_spec)?;
            (number + 1, read_vocab(&dir.join(VOCAB_FILENAME))?, specs)
        }
        None => (1, HistoryVocab::new(), Vec::new()),
    };
    merge_history_vocab(&mut vocab, batch_vocab);
    specs.push(serde_json::to_value(spec)?);
    let specs = serde_json::Value::Array(specs);
    let vocab = serde_json::to_vec(&vocab)?;
    let build_id = &report.base_index_build_id;
    write_generation(index_dir, next, build_id, clock, specs, &tables, &vocab)?;
    if let Err(error) = relist(index_dir, Some(next)) {
        let listed = format!("{MANIFEST_FILENAME} lists the one before until the next append");
        tracing::warn!("versions generation {next:06} is published, but {listed}: {error:#}");
    }
    Ok(report)
}

pub(super) fn lock_versions(index_dir: &Path) -> Result<File> {
    lock_file(&index_dir.join(".versions.lock"))
}

fn clean_up(index_dir: &Path, current: Option<u32>) -> Result<()> {
    for dir in relist(index_dir, current)? {
        let _ = fs::remove_dir_all(dir);
    }
    for entry in fs::read_dir(index_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if name.to_string_lossy().starts_with(APPEND_STAGING_PREFIX) {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
    Ok(())
}

fn relist(index_dir: &Path, listed: Option<u32>) -> Result<Vec<PathBuf>> {
    let mut others = generations(&index_dir.join(VERSIONS_DIR))?;
    others.retain(|&(number, _)| Some(number) != listed);
    let others: Vec<PathBuf> = others.into_iter().map(|(_, dir)| dir).collect();
    relist_manifest_dir(index_dir, VERSIONS_DIR, &[], &others)?;
    Ok(others)
}

fn generation_shards(
    dir: &Path,
    name: &str,
    table: &TableVersionsMeta,
) -> Result<BTreeMap<usize, ShardVersions>> {
    let open = |meta: &ShardVersionsMeta| {
        let shard = ShardVersions::open_forward(&shard_dir(dir, name, meta.shard), meta)?;
        Ok((meta.shard, shard))
    };
    table.shards.iter().map(open).collect()
}
