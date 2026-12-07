// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_core::time::TimeUnit;
use diskgraph_index::versions::{
    write_versions, ShardVersions, ShardVersionsInput, TableVersions, TableVersionsInput,
    VersionEntry, VersionsManifest,
};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

const BUILD: &str = "build-a";
const A: &[u8] = &[0xA1, 0xA2];
const B: &[u8] = &[0xB1, 0xB2, 0xB3];
const C: &[u8] = &[0xC1];

fn metadata(build: Option<&str>, clock: &str, shard_nodes: &[u64]) -> DatasetMetadata {
    let mut next = 0;
    let shards: Vec<_> = shard_nodes
        .iter()
        .map(|&nodes| {
            next += nodes;
            json!({"min_id": next - nodes, "max_id": next - 1})
        })
        .collect();
    serde_json::from_value(json!({
        "dataset_name": "versions",
        "index_build_id": build,
        "timestamp_unit": clock,
        "node_types": [{"name": "Users", "max_id": next - 1, "shards": shards}],
        "edge_relations": []
    }))
    .unwrap()
}

fn entry(local: u64, times: &[i64], rows: &[&[u8]]) -> VersionEntry {
    VersionEntry {
        local,
        times: times.to_vec(),
        rows: rows.iter().map(|row| row.to_vec()).collect(),
    }
}

fn shard(shard: usize, nodes: u64, entries: Vec<VersionEntry>) -> ShardVersionsInput {
    ShardVersionsInput {
        shard,
        nodes,
        entries,
    }
}

fn users(shards: Vec<ShardVersionsInput>) -> BTreeMap<String, TableVersionsInput> {
    let table = TableVersionsInput {
        changed_columns: vec!["name".to_string()],
        shards,
    };
    BTreeMap::from([("Users".to_string(), table)])
}

fn two_shards() -> BTreeMap<String, TableVersionsInput> {
    users(vec![
        shard(0, 10, vec![entry(3, &[50], &[C])]),
        shard(1, 8, vec![entry(3, &[100, 200], &[A, B])]),
    ])
}

fn write(dir: &Path, tables: &BTreeMap<String, TableVersionsInput>) -> Result<VersionsManifest> {
    let spec = json!({"tables": {"Users": {}}});
    write_versions(dir, BUILD, TimeUnit::Seconds, spec, tables, b"{}")
}

fn load(dir: &Path, build: Option<&str>, clock: &str) -> Result<HashMap<String, TableVersions>> {
    TableVersions::load_all(dir, &metadata(build, clock, &[10, 8]))
}

fn dir_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

#[test]
fn round_trip_version_lookup() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &two_shards()).unwrap();
    let versions_dir = dir.path().join("versions");
    let manifest_json: serde_json::Value =
        serde_json::from_slice(&fs::read(versions_dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(
        manifest_json,
        json!({
            "format_version": 1,
            "base_index_build_id": BUILD,
            "timestamp_unit": "seconds",
            "history_spec": {"tables": {"Users": {}}},
            "tables": {"Users": {"changed_columns": ["name"], "shards": [
                {"shard": 0, "nodes": 10, "versioned_nodes": 1, "versions": 1},
                {"shard": 1, "nodes": 8, "versioned_nodes": 1, "versions": 2}
            ]}}
        })
    );
    let shard_dir = versions_dir.join("users").join("shard-00001");
    assert_eq!(
        fs::read(shard_dir.join("has_versions.bin")).unwrap(),
        [0b0000_1000]
    );
    let offsets = [0u64.to_le_bytes(), 33u64.to_le_bytes()].concat();
    assert_eq!(fs::read(shard_dir.join("offsets.bin")).unwrap(), offsets);
    let times = [100i64.to_le_bytes(), 200i64.to_le_bytes()].concat();
    let lens = [2u32.to_le_bytes(), 3u32.to_le_bytes()].concat();
    let entry_bytes = [&2u32.to_le_bytes()[..], &times, &lens, A, B].concat();
    assert_eq!(
        fs::read(shard_dir.join("versions.bin")).unwrap(),
        entry_bytes
    );

    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let table = &versions["Users"];
    assert_eq!(table.changed_columns(), ["name"]);
    let second = table.shard(1).unwrap();
    for (tau, want) in [(99, 0), (100, 1), (199, 1), (200, 2), (i64::MAX, 2)] {
        assert_eq!(second.version_at(3, tau).unwrap(), want, "tau {tau}");
    }
    assert_eq!(second.row(3, 1).unwrap(), A);
    assert_eq!(second.row(3, 2).unwrap(), B);
    for tau in [i64::MIN, 0, 150, i64::MAX] {
        assert_eq!(second.version_at(7, tau).unwrap(), 0, "tau {tau}");
    }
    assert!(second.row(7, 1).is_err());
    assert!(second.row(3, 0).is_err());
    assert!(second.row(3, 3).is_err());
    let first = table.shard(0).unwrap();
    assert_eq!(first.version_at(3, 49).unwrap(), 0);
    assert_eq!(first.version_at(3, 50).unwrap(), 1);
    assert_eq!(first.row(3, 1).unwrap(), C);
}

#[test]
fn rank_crosses_word_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    let versioned = [0u64, 63, 64, 127, 128];
    let entries = versioned
        .iter()
        .map(|&local| entry(local, &[1000 + local as i64], &[&[local as u8][..]]))
        .collect();
    write(dir.path(), &users(vec![shard(0, 131, entries)])).unwrap();
    let metadata = metadata(Some(BUILD), "seconds", &[131]);
    let versions = TableVersions::load_all(dir.path(), &metadata).unwrap();
    let table = &versions["Users"];
    let shard = table.shard(0).unwrap();
    for local in versioned {
        let time = 1000 + local as i64;
        assert_eq!(
            shard.version_at(local, time - 1).unwrap(),
            0,
            "local {local}"
        );
        assert_eq!(shard.version_at(local, time).unwrap(), 1, "local {local}");
        assert_eq!(shard.row(local, 1).unwrap(), [local as u8], "local {local}");
    }
    for local in [1, 62, 65, 126, 129, 130] {
        assert_eq!(
            shard.version_at(local, i64::MAX).unwrap(),
            0,
            "local {local}"
        );
    }
    assert!(shard.version_at(131, 0).is_err());
}

#[test]
fn load_absent_is_empty() {
    let dir = tempfile::tempdir().unwrap();
    assert!(load(dir.path(), Some(BUILD), "seconds").unwrap().is_empty());
    fs::create_dir(dir.path().join("versions")).unwrap();
    assert!(load(dir.path(), Some(BUILD), "seconds").unwrap().is_empty());
}

#[test]
fn load_rejects_other_format_build_id_or_clock() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &two_shards()).unwrap();
    let error = load(dir.path(), Some("build-b"), "seconds").err().unwrap();
    assert!(format!("{error:#}").contains("build-b"), "{error:#}");
    assert!(load(dir.path(), None, "seconds").is_err());
    assert!(load(dir.path(), Some(BUILD), "milliseconds").is_err());
    let manifest_path = dir.path().join("versions/manifest.json");
    let text = fs::read_to_string(&manifest_path).unwrap();
    let newer = text.replace("\"format_version\": 1", "\"format_version\": 2");
    fs::write(&manifest_path, newer).unwrap();
    assert!(load(dir.path(), Some(BUILD), "seconds").is_err());
}

#[test]
fn open_rejects_bad_sizes() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write(dir.path(), &two_shards()).unwrap();
    let other_nodes = metadata(Some(BUILD), "seconds", &[10, 9]);
    assert!(TableVersions::load_all(dir.path(), &other_nodes).is_err());
    let meta = manifest.tables["Users"].shards[1];
    let shard_dir = dir.path().join("versions/users/shard-00001");
    assert!(ShardVersions::open(&shard_dir, &meta).is_ok());

    let bits_path = shard_dir.join("has_versions.bin");
    let bits = fs::read(&bits_path).unwrap();
    fs::write(&bits_path, [bits.clone(), vec![0]].concat()).unwrap();
    assert!(ShardVersions::open(&shard_dir, &meta).is_err());
    fs::write(&bits_path, [0b0001_1000]).unwrap();
    assert!(ShardVersions::open(&shard_dir, &meta).is_err());
    fs::write(&bits_path, &bits).unwrap();
    let mut overcount = meta;
    overcount.versioned_nodes = 2;
    assert!(ShardVersions::open(&shard_dir, &overcount).is_err());

    let offsets_path = shard_dir.join("offsets.bin");
    let offsets = fs::read(&offsets_path).unwrap();
    let short_end = [0u64.to_le_bytes(), 32u64.to_le_bytes()].concat();
    fs::write(&offsets_path, short_end).unwrap();
    assert!(ShardVersions::open(&shard_dir, &meta).is_err());
    fs::write(&offsets_path, [&offsets[..], &offsets[8..]].concat()).unwrap();
    assert!(ShardVersions::open(&shard_dir, &meta).is_err());
    fs::write(&offsets_path, &offsets).unwrap();

    let entries_path = shard_dir.join("versions.bin");
    let entries = fs::read(&entries_path).unwrap();
    let three = 3u32.to_le_bytes();
    let swapped = [200i64.to_le_bytes(), 100i64.to_le_bytes()].concat();
    for (at, bytes) in [(0, &three[..]), (20, &three[..]), (4, &swapped[..])] {
        let mut bad = entries.clone();
        bad[at..at + bytes.len()].copy_from_slice(bytes);
        fs::write(&entries_path, bad).unwrap();
        let shard = ShardVersions::open(&shard_dir, &meta).unwrap();
        assert!(shard.version_at(3, 150).is_err(), "byte {at}");
        assert!(shard.row(3, 1).is_err(), "byte {at}");
    }
}

#[test]
fn open_rejects_bad_offsets() {
    let dir = tempfile::tempdir().unwrap();
    let entries = vec![entry(3, &[100], &[A]), entry(5, &[200], &[B])];
    let manifest = write(dir.path(), &users(vec![shard(1, 8, entries)])).unwrap();
    let meta = manifest.tables["Users"].shards[0];
    let shard_dir = dir.path().join("versions/users/shard-00001");
    assert!(ShardVersions::open(&shard_dir, &meta).is_ok());
    let len = fs::metadata(shard_dir.join("versions.bin")).unwrap().len();
    let second = 4 + 12 + A.len() as u64;
    for offsets in [[0, len + 7, len], [8, second, len]] {
        let bytes: Vec<u8> = offsets.iter().flat_map(|o| o.to_le_bytes()).collect();
        fs::write(shard_dir.join("offsets.bin"), bytes).unwrap();
        assert!(
            ShardVersions::open(&shard_dir, &meta).is_err(),
            "{offsets:?}"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn open_maps_entries_for_random_reads() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write(dir.path(), &two_shards()).unwrap();
    let shard_dir = dir.path().join("versions/users/shard-00001");
    let _shard = ShardVersions::open(&shard_dir, &manifest.tables["Users"].shards[1]).unwrap();
    let path = fs::canonicalize(shard_dir.join("versions.bin")).unwrap();
    let smaps = fs::read_to_string("/proc/self/smaps").unwrap();
    let (_, mapping) = smaps.split_once(path.to_str().unwrap()).unwrap();
    let (_, flags) = mapping.split_once("VmFlags:").unwrap();
    let flags = flags.lines().next().unwrap();
    assert!(flags.split_whitespace().any(|flag| flag == "rr"), "{flags}");
}

#[test]
fn writer_swaps_in_new_dir() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &two_shards()).unwrap();
    #[cfg(target_os = "linux")]
    let old = fs::File::open(dir.path().join("versions")).unwrap();
    let entries = vec![entry(3, &[100], &[B]), entry(5, &[300], &[C])];
    write(dir.path(), &users(vec![shard(1, 8, entries)])).unwrap();
    #[cfg(target_os = "linux")]
    {
        let fd = std::os::fd::AsRawFd::as_raw_fd(&old);
        let old_path = fs::read_link(format!("/proc/self/fd/{fd}")).unwrap();
        let old_name = old_path.file_name().unwrap().to_string_lossy();
        assert!(old_name.starts_with(".versions-new-"), "{old_path:?}");
    }

    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let table = &versions["Users"];
    assert!(table.shard(0).is_none());
    let second = table.shard(1).unwrap();
    assert_eq!(second.version_at(3, 250).unwrap(), 1);
    assert_eq!(second.row(3, 1).unwrap(), B);
    assert_eq!(second.row(5, 1).unwrap(), C);
    let users_dir = dir.path().join("versions").join("users");
    assert_eq!(dir_names(&users_dir), ["shard-00001"]);
    assert_eq!(dir_names(dir.path()), ["versions"]);
}

#[test]
fn writer_rejects_bad_input() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &two_shards()).unwrap();
    let bad_inputs = [
        ("local at nodes", vec![entry(8, &[1], &[A])]),
        (
            "locals descending",
            vec![entry(5, &[1], &[A]), entry(3, &[1], &[A])],
        ),
        (
            "local repeated",
            vec![entry(3, &[1], &[A]), entry(3, &[2], &[B])],
        ),
        ("times equal", vec![entry(3, &[200, 200], &[A, B])]),
        ("times descending", vec![entry(3, &[200, 100], &[A, B])]),
        ("fewer rows than times", vec![entry(3, &[100, 200], &[A])]),
        ("no versions", vec![entry(3, &[], &[])]),
    ];
    for (case, entries) in bad_inputs {
        assert!(
            write(dir.path(), &users(vec![shard(1, 8, entries)])).is_err(),
            "{case}"
        );
    }
    let repeated = users(vec![shard(1, 8, vec![]), shard(1, 8, vec![])]);
    assert!(write(dir.path(), &repeated).is_err());

    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    assert_eq!(versions["Users"].shard(0).unwrap().row(3, 1).unwrap(), C);
    assert_eq!(dir_names(dir.path()), ["versions"]);
}
