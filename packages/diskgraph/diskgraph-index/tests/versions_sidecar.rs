// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_core::time::TimeUnit;
use diskgraph_index::versions::{
    write_versions, EntryBatch, ShardVersions, ShardVersionsInput, TableVersions,
    TableVersionsInput, VersionsManifest,
};
use diskgraph_rowpack::{
    CellRef, ColumnContext, ColumnEncoding, FloatStorage, IngestedType, RowPackContext,
    RowPackDecoder, RowPackEncoder, RowPackScratch, StringEncoding, ValueRef,
};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

const BUILD: &str = "build-a";

type Changes = Vec<(usize, Vec<u8>)>;

struct Table {
    encoder: RowPackEncoder,
    decoder: RowPackDecoder,
}

impl Table {
    fn new() -> Self {
        let column = |name: &str, logical_type, encoding| ColumnContext {
            name: name.to_string(),
            logical_type,
            encoding,
        };
        let int = ColumnEncoding::Int {
            signed: true,
            varint: true,
            bits: 64,
        };
        let encoding = StringEncoding::Dict {
            values: vec![b"carol".to_vec()],
        };
        let float = ColumnEncoding::Float {
            storage: FloatStorage::F64,
        };
        let context = RowPackContext {
            version: 3,
            columns: vec![
                column("id", IngestedType::Int64, int),
                column(
                    "name",
                    IngestedType::String,
                    ColumnEncoding::String { encoding },
                ),
                column("score", IngestedType::Float64, float),
            ],
            estimated_row_bytes: 0,
        };
        Self {
            encoder: RowPackEncoder::new(context.clone()).unwrap(),
            decoder: RowPackDecoder::new(context).unwrap(),
        }
    }

    fn row(&self, name: Option<&str>, score: Option<f64>) -> Vec<u8> {
        let values = [
            ValueRef::Int64(7),
            name.map_or(ValueRef::Null, ValueRef::String),
            score.map_or(ValueRef::Null, ValueRef::Float64),
        ];
        let mut scratch = RowPackScratch::new(self.encoder.context());
        let mut row = Vec::new();
        self.encoder
            .encode_row_into(&values, &mut row, &mut scratch)
            .unwrap();
        row
    }

    fn stored(&self) -> Vec<u8> {
        self.row(Some("carol"), Some(2.5))
    }

    fn cell<'a>(&self, row: &'a [u8], column: usize) -> CellRef<'a> {
        let mut cells = Vec::new();
        self.decoder.row_cells(row, &[column], &mut cells).unwrap();
        cells[0]
    }

    fn push(
        &self,
        batch: &mut EntryBatch,
        local: u64,
        ticks: &[i64],
        series: &[(usize, Changes)],
    ) -> Result<()> {
        let cells: Vec<Vec<(usize, CellRef)>> = series
            .iter()
            .map(|(column, changes)| {
                changes
                    .iter()
                    .map(|(index, row)| (*index, self.cell(row, *column)))
                    .collect()
            })
            .collect();
        let series: Vec<(usize, &[(usize, CellRef)])> = series
            .iter()
            .zip(&cells)
            .map(|((column, _), cells)| (*column, &cells[..]))
            .collect();
        batch.push(&self.decoder, local, ticks, &series)
    }
}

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

fn shard(shard: usize, nodes: u64, batches: Vec<EntryBatch>) -> ShardVersionsInput {
    ShardVersionsInput {
        shard,
        nodes,
        batches,
    }
}

fn users(shards: Vec<ShardVersionsInput>) -> BTreeMap<String, TableVersionsInput> {
    let table = TableVersionsInput {
        changed_columns: vec!["name".to_string(), "score".to_string()],
        shards,
    };
    BTreeMap::from([("Users".to_string(), table)])
}

fn two_shards(table: &Table) -> BTreeMap<String, TableVersionsInput> {
    let mut first = EntryBatch::default();
    let scores = vec![(0, table.row(None, Some(1.5)))];
    table.push(&mut first, 3, &[50], &[(2, scores)]).unwrap();
    let mut second = EntryBatch::default();
    let names = vec![
        (0, table.row(Some("a"), None)),
        (2, table.row(Some("b"), None)),
    ];
    let scores = vec![(1, table.row(None, None))];
    let series = [(1, names), (2, scores)];
    table
        .push(&mut second, 3, &[100, 150, 200], &series)
        .unwrap();
    users(vec![shard(0, 10, vec![first]), shard(1, 8, vec![second])])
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
    let table = Table::new();
    write(dir.path(), &two_shards(&table)).unwrap();
    let versions_dir = dir.path().join("versions");
    let manifest_json: serde_json::Value =
        serde_json::from_slice(&fs::read(versions_dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(
        manifest_json,
        json!({
            "format_version": 2,
            "base_index_build_id": BUILD,
            "timestamp_unit": "seconds",
            "history_spec": {"tables": {"Users": {}}},
            "tables": {"Users": {"changed_columns": ["name", "score"], "shards": [
                {"shard": 0, "nodes": 10, "versioned_nodes": 1, "versions": 1, "min_changed_at": 50, "max_changed_at": 50},
                {"shard": 1, "nodes": 8, "versioned_nodes": 1, "versions": 3, "min_changed_at": 100, "max_changed_at": 200}
            ]}}
        })
    );
    let shard_dir = versions_dir.join("users").join("shard-00001");
    assert_eq!(
        fs::read(shard_dir.join("has_versions.bin")).unwrap(),
        [0b0000_1000]
    );
    let offsets = [0u64.to_le_bytes(), 22u64.to_le_bytes()].concat();
    assert_eq!(fs::read(shard_dir.join("offsets.bin")).unwrap(), offsets);
    let entry_bytes = [
        0x03, 0xC8, 0, 0, 0, 0, 0, 0, 0, 0x32, 0x32, 0x02, 0x01, 0x05, 0x0A, 0x01, 0x62, 0x01,
        0x61, 0x02, 0x02, 0x00,
    ];
    assert_eq!(
        fs::read(shard_dir.join("versions.bin")).unwrap(),
        entry_bytes
    );

    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let users = &versions["Users"];
    assert_eq!(users.changed_columns(), ["name", "score"]);
    let second = users.shard(1).unwrap();
    let taus = [
        (i64::MIN, 3),
        (99, 3),
        (100, 2),
        (149, 2),
        (150, 1),
        (199, 1),
        (200, 0),
        (i64::MAX, 0),
    ];
    for (tau, want) in taus {
        assert_eq!(second.version_at(3, tau).unwrap(), want, "tau {tau}");
    }
    let (decoder, stored) = (&table.decoder, table.stored());
    let mut out = vec![9];
    let row = second.row(decoder, 3, 0, &stored, &mut out).unwrap();
    assert!(std::ptr::eq(row, &stored[..]));
    for (version, name, score) in [(1, "b", Some(2.5)), (2, "b", None), (3, "a", None)] {
        let fresh = table.row(Some(name), score);
        let mut out = vec![9];
        let row = second.row(decoder, 3, version, &stored, &mut out).unwrap();
        assert_eq!(row, fresh, "version {version}");
        assert_eq!(out, [&[9][..], &fresh].concat(), "version {version}");
    }
    for tau in [i64::MIN, 0, 150, i64::MAX] {
        assert_eq!(second.version_at(7, tau).unwrap(), 0, "tau {tau}");
    }
    assert!(second.row(decoder, 7, 1, &stored, &mut out).is_err());
    assert!(second.row(decoder, 3, 4, &stored, &mut out).is_err());
    let first = users.shard(0).unwrap();
    assert_eq!(first.version_at(3, 49).unwrap(), 1);
    assert_eq!(first.version_at(3, 50).unwrap(), 0);
    let old_score = table.row(Some("carol"), Some(1.5));
    assert_eq!(
        first.row(decoder, 3, 1, &stored, &mut out).unwrap(),
        old_score
    );
}

fn check_model(ticks: &[i64]) {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let m = ticks.len();
    let name = |k: usize| match (k % 4, k % 5) {
        (3, _) => None,
        (_, 2) => Some("carol".to_string()),
        _ => Some(format!("n{k}")),
    };
    let score = |k: usize| (k % 3 != 2).then_some(k as f64 / 4.0);
    let mut states = vec![[0usize; 2]];
    for j in 0..m {
        let [n, s] = states[j];
        states.push([
            n + usize::from(j % 2 == 0),
            s + usize::from(j % 2 == 1 || j % 3 == 0),
        ]);
    }
    let rows: Vec<Vec<u8>> = states
        .iter()
        .map(|&[n, s]| table.row(name(n).as_deref(), score(s)))
        .collect();
    let series: Vec<(usize, Changes)> = [1, 2]
        .into_iter()
        .map(|column| {
            let changed = (0..m).filter(|&j| states[j][column - 1] != states[j + 1][column - 1]);
            (column, changed.map(|j| (j, rows[j].clone())).collect())
        })
        .collect();
    let mut batch = EntryBatch::default();
    table.push(&mut batch, 3, ticks, &series).unwrap();
    write(dir.path(), &users(vec![shard(1, 8, vec![batch])])).unwrap();
    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let shard = versions["Users"].shard(1).unwrap();
    for tau in ticks.iter().flat_map(|&tick| [tick - 1, tick, tick + 1]) {
        let want = ticks.iter().filter(|&&tick| tick > tau).count() as u32;
        assert_eq!(shard.version_at(3, tau).unwrap(), want, "tau {tau}");
        let mut row_at_out = Vec::new();
        let got = shard
            .row_at(3, tau, &rows[m], &table.decoder, &mut row_at_out)
            .unwrap();
        assert_eq!(got, Some(want), "row_at version tau {tau}");
        if want == 0 {
            assert!(row_at_out.is_empty(), "row_at tau {tau} should not write");
        } else {
            assert_eq!(
                row_at_out,
                rows[m - want as usize],
                "row_at bytes tau {tau}"
            );
        }
    }
    let mut out = Vec::new();
    for version in 0..=m {
        let row = shard.row(&table.decoder, 3, version as u32, &rows[m], &mut out);
        assert_eq!(row.unwrap(), rows[m - version], "version {version}");
    }
    let past = shard.row(&table.decoder, 3, m as u32 + 1, &rows[m], &mut out);
    assert!(past.is_err());
}

#[test]
fn nine_ticks_across_the_whole_clock_read_like_a_model() {
    let top = 1 << 40;
    check_model(&[
        i64::MIN + 1,
        5,
        6,
        133,
        261,
        16_645,
        top,
        top + 1,
        i64::MAX - 1,
    ]);
}

#[test]
fn seventy_ticks_read_like_a_model() {
    let mut tick: i64 = -1 << 60;
    let ticks: Vec<i64> = (0..70)
        .map(|j| {
            tick += 1 + (1 << (7 * (j % 9)));
            tick
        })
        .collect();
    check_model(&ticks);
}

#[test]
fn rank_crosses_word_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let versioned = [0u64, 63, 64, 127, 128];
    let mut batches = vec![EntryBatch::default(), EntryBatch::default()];
    for local in versioned {
        let scores = vec![(0, table.row(None, Some(local as f64)))];
        let batch = &mut batches[usize::from(local > 63)];
        let tick = 1000 + local as i64;
        table.push(batch, local, &[tick], &[(2, scores)]).unwrap();
    }
    let manifest = write(dir.path(), &users(vec![shard(0, 131, batches)])).unwrap();
    assert_eq!(manifest.tables["Users"].shards[0].versions, 5);
    let metadata = metadata(Some(BUILD), "seconds", &[131]);
    let versions = TableVersions::load_all(dir.path(), &metadata).unwrap();
    let shard = versions["Users"].shard(0).unwrap();
    let stored = table.stored();
    let mut out = Vec::new();
    for local in versioned {
        let time = 1000 + local as i64;
        assert_eq!(
            shard.version_at(local, time - 1).unwrap(),
            1,
            "local {local}"
        );
        assert_eq!(shard.version_at(local, time).unwrap(), 0, "local {local}");
        let row = shard.row(&table.decoder, local, 1, &stored, &mut out);
        let want = table.row(Some("carol"), Some(local as f64));
        assert_eq!(row.unwrap(), want, "local {local}");
    }
    for local in [1, 62, 65, 126, 129, 130] {
        assert_eq!(
            shard.version_at(local, i64::MIN).unwrap(),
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
    write(dir.path(), &two_shards(&Table::new())).unwrap();
    let error = load(dir.path(), Some("build-b"), "seconds").err().unwrap();
    assert!(format!("{error:#}").contains("build-b"), "{error:#}");
    assert!(load(dir.path(), None, "seconds").is_err());
    assert!(load(dir.path(), Some(BUILD), "milliseconds").is_err());
    let manifest_path = dir.path().join("versions/manifest.json");
    let text = fs::read_to_string(&manifest_path).unwrap();
    let older = text.replace("\"format_version\": 2", "\"format_version\": 1");
    fs::write(&manifest_path, older).unwrap();
    assert!(load(dir.path(), Some(BUILD), "seconds").is_err());
}

#[test]
fn open_rejects_bad_sizes() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let manifest = write(dir.path(), &two_shards(&table)).unwrap();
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
    let short_end = [0u64.to_le_bytes(), 21u64.to_le_bytes()].concat();
    fs::write(&offsets_path, short_end).unwrap();
    assert!(ShardVersions::open(&shard_dir, &meta).is_err());
    fs::write(&offsets_path, [&offsets[..], &offsets[8..]].concat()).unwrap();
    assert!(ShardVersions::open(&shard_dir, &meta).is_err());

    let entries_path = shard_dir.join("versions.bin");
    let entry = fs::read(&entries_path).unwrap();
    let below_clock = [&entry[..1], &(i64::MIN + 10).to_le_bytes(), &entry[9..]].concat();
    let header_cases = [
        ("m = 0", [&[0][..], &entry[1..]].concat()),
        (
            "m above u32::MAX",
            [&[0x83, 0x80, 0x80, 0x80, 0x10][..], &entry[1..]].concat(),
        ),
        ("a truncated tick", entry[..4].to_vec()),
        ("back = 0", [&entry[..9], &[0], &entry[10..]].concat()),
        ("a tick below i64::MIN", below_clock),
        ("a truncated varint", [&entry[..9], &[0xB2]].concat()),
    ];
    let series_cases = [
        ("k = 0", [&entry[..11], &[0]].concat()),
        ("k too small", [&entry[..11], &[1], &entry[12..]].concat()),
        (
            "descending columns",
            [&entry[..12], &entry[19..], &entry[12..19]].concat(),
        ),
        (
            "an empty bitmap",
            [&entry[..12], &[1, 0], &entry[19..]].concat(),
        ),
        (
            "a bit set past m",
            [&entry[..13], &[0x0D], &entry[14..]].concat(),
        ),
        ("a cut bitmap", entry[..20].to_vec()),
        ("a block past the end", entry[..21].to_vec()),
        ("a trailing byte", [&entry[..], &[0xFF]].concat()),
    ];
    let header_cases = header_cases.into_iter().map(|case| (case, true));
    let series_cases = series_cases.into_iter().map(|case| (case, false));
    let stored = table.stored();
    for ((case, bytes), header) in header_cases.chain(series_cases) {
        fs::write(&entries_path, &bytes).unwrap();
        let ends = [0, bytes.len() as u64].map(u64::to_le_bytes).concat();
        fs::write(&offsets_path, ends).unwrap();
        let shard = ShardVersions::open(&shard_dir, &meta).unwrap();
        let version = shard.version_at(3, i64::MIN);
        assert_eq!(version.is_err(), header, "{case}");
        let mut out = Vec::new();
        let row = shard.row(&table.decoder, 3, 1, &stored, &mut out);
        assert!(row.is_err(), "{case}");
        let mut out2 = Vec::new();
        let row_at = shard.row_at(3, i64::MIN, &stored, &table.decoder, &mut out2);
        assert!(row_at.is_err(), "row_at {case}");
    }
}

#[test]
fn open_rejects_bad_offsets() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let mut batch = EntryBatch::default();
    for (local, tick) in [(3, 100), (5, 200)] {
        let scores = vec![(0, table.row(None, None))];
        table
            .push(&mut batch, local, &[tick], &[(2, scores)])
            .unwrap();
    }
    let manifest = write(dir.path(), &users(vec![shard(1, 8, vec![batch])])).unwrap();
    let meta = manifest.tables["Users"].shards[0];
    let shard_dir = dir.path().join("versions/users/shard-00001");
    assert!(ShardVersions::open(&shard_dir, &meta).is_ok());
    let len = fs::metadata(shard_dir.join("versions.bin")).unwrap().len();
    let ends = fs::read(shard_dir.join("offsets.bin")).unwrap();
    let second = u64::from_le_bytes(ends[8..16].try_into().unwrap());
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
    let manifest = write(dir.path(), &two_shards(&Table::new())).unwrap();
    let shard_dir = dir.path().join("versions/users/shard-00001");
    let _shard = ShardVersions::open(&shard_dir, &manifest.tables["Users"].shards[1]).unwrap();
    let path = fs::canonicalize(shard_dir.join("versions.bin")).unwrap();
    let Ok(smaps) = fs::read_to_string("/proc/self/smaps") else {
        return;
    };
    let (_, mapping) = smaps.split_once(path.to_str().unwrap()).unwrap();
    let (_, flags) = mapping.split_once("VmFlags:").unwrap();
    let flags = flags.lines().next().unwrap();
    assert!(flags.split_whitespace().any(|flag| flag == "rr"), "{flags}");
}

#[test]
fn writer_swaps_in_new_dir() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    write(dir.path(), &two_shards(&table)).unwrap();
    #[cfg(target_os = "linux")]
    let old = fs::File::open(dir.path().join("versions")).unwrap();
    let mut batch = EntryBatch::default();
    let names = vec![(0, table.row(Some("b"), None))];
    table.push(&mut batch, 3, &[100], &[(1, names)]).unwrap();
    let scores = vec![(0, table.row(None, Some(4.0)))];
    table.push(&mut batch, 5, &[300], &[(2, scores)]).unwrap();
    write(dir.path(), &users(vec![shard(1, 8, vec![batch])])).unwrap();
    #[cfg(target_os = "linux")]
    {
        let fd = std::os::fd::AsRawFd::as_raw_fd(&old);
        if let Ok(old_path) = fs::read_link(format!("/proc/self/fd/{fd}")) {
            let old_name = old_path.file_name().unwrap().to_string_lossy();
            assert!(
                old_name.starts_with(".versions-new-")
                    || old_path
                        .parent()
                        .and_then(|p| p.file_name())
                        .is_some_and(|n| n.to_string_lossy().starts_with(".versions-old-")),
                "{old_path:?}"
            );
        }
    }

    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let users = &versions["Users"];
    assert!(users.shard(0).is_none());
    let second = users.shard(1).unwrap();
    assert_eq!(second.version_at(3, 99).unwrap(), 1);
    let (decoder, stored) = (&table.decoder, table.stored());
    let mut out = Vec::new();
    let row = second.row(decoder, 3, 1, &stored, &mut out).unwrap();
    assert_eq!(row, table.row(Some("b"), Some(2.5)));
    let row = second.row(decoder, 5, 1, &stored, &mut out).unwrap();
    assert_eq!(row, table.row(Some("carol"), Some(4.0)));
    let users_dir = dir.path().join("versions").join("users");
    assert_eq!(dir_names(&users_dir), ["shard-00001"]);
    assert_eq!(dir_names(dir.path()), ["versions"]);
}

#[test]
fn writer_rejects_bad_input() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    write(dir.path(), &two_shards(&table)).unwrap();
    let name = |index: usize, name: &str| (index, table.row(Some(name), None));
    let bad_pushes: [(&str, &[i64], Vec<_>); 8] = [
        ("no ticks", &[], vec![(1, vec![name(0, "a")])]),
        ("ticks equal", &[200, 200], vec![(1, vec![name(0, "a")])]),
        (
            "ticks descending",
            &[200, 100],
            vec![(1, vec![name(0, "a")])],
        ),
        ("no series", &[100], vec![]),
        (
            "column repeated",
            &[100, 200],
            vec![(1, vec![name(0, "a")]), (1, vec![name(1, "b")])],
        ),
        ("no changes", &[100], vec![(1, vec![])]),
        (
            "tick index repeated",
            &[100, 200],
            vec![(1, vec![name(0, "a"), name(0, "b")])],
        ),
        ("tick index at m", &[100], vec![(1, vec![name(1, "a")])]),
    ];
    for (case, ticks, series) in bad_pushes {
        let mut batch = EntryBatch::default();
        assert!(table.push(&mut batch, 3, ticks, &series).is_err(), "{case}");
    }
    let batch = |locals: &[u64]| {
        let mut batch = EntryBatch::default();
        for &local in locals {
            let names = vec![name(0, "a")];
            table
                .push(&mut batch, local, &[100], &[(1, names)])
                .unwrap();
        }
        batch
    };
    let bad_locals = [
        ("local at nodes", vec![batch(&[8])]),
        ("locals descending", vec![batch(&[5]), batch(&[3])]),
        ("local repeated", vec![batch(&[3, 3])]),
    ];
    for (case, batches) in bad_locals {
        assert!(
            write(dir.path(), &users(vec![shard(1, 8, batches)])).is_err(),
            "{case}"
        );
    }
    let repeated = users(vec![shard(1, 8, vec![]), shard(1, 8, vec![])]);
    assert!(write(dir.path(), &repeated).is_err());

    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let first = versions["Users"].shard(0).unwrap();
    let (stored, mut out) = (table.stored(), Vec::new());
    let row = first.row(&table.decoder, 3, 1, &stored, &mut out);
    assert_eq!(row.unwrap(), table.row(Some("carol"), Some(1.5)));
    assert_eq!(dir_names(dir.path()), ["versions"]);
}

#[test]
fn has_version_and_row_at_single_lookup() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let versioned = [0u64, 63, 64, 127, 128];
    let mut batches = vec![EntryBatch::default(), EntryBatch::default()];
    for local in versioned {
        let names = vec![
            (0, table.row(Some("a"), None)),
            (2, table.row(Some("b"), None)),
        ];
        let scores = vec![(1, table.row(None, Some(local as f64)))];
        let batch = &mut batches[usize::from(local > 63)];
        let base_t = 1000 + local as i64 * 100;
        table
            .push(
                batch,
                local,
                &[base_t, base_t + 25, base_t + 50],
                &[(1, names), (2, scores)],
            )
            .unwrap();
    }
    write(dir.path(), &users(vec![shard(0, 131, batches)])).unwrap();
    let metadata = metadata(Some(BUILD), "seconds", &[131]);
    let versions = TableVersions::load_all(dir.path(), &metadata).unwrap();
    let shard = versions["Users"].shard(0).unwrap();
    let stored = table.stored();

    // has_version() across all 131 locals + word boundaries + out of range
    for local in 0..131u64 {
        assert_eq!(
            shard.has_version(local).unwrap(),
            versioned.contains(&local),
            "local {local}"
        );
    }
    assert!(shard.has_version(131).is_err());

    // Unversioned nodes: row_at returns Ok(None) and leaves out untouched
    for local in [1u64, 62, 65, 126, 129, 130] {
        let mut out = vec![0xAA];
        assert_eq!(
            shard
                .row_at(local, i64::MIN, &stored, &table.decoder, &mut out)
                .unwrap(),
            None
        );
        assert_eq!(out, [0xAA]);
    }
    assert!(shard
        .row_at(131, 0, &stored, &table.decoder, &mut Vec::new())
        .is_err());

    // Versioned nodes: row_at matches (version_at, row) for every boundary tau
    for local in versioned {
        let base_t = 1000 + local as i64 * 100;
        for tau in [
            i64::MIN,
            base_t - 1,
            base_t,
            base_t + 24,
            base_t + 25,
            base_t + 49,
            base_t + 50,
            i64::MAX,
        ] {
            let expected_v = shard.version_at(local, tau).unwrap();
            let mut out = vec![0x55];
            let got_v = shard
                .row_at(local, tau, &stored, &table.decoder, &mut out)
                .unwrap();
            assert_eq!(got_v, Some(expected_v), "local {local} tau {tau}");
            if expected_v == 0 {
                assert_eq!(out, [0x55], "version 0 must not write to out");
            } else {
                let mut ref_out = Vec::new();
                let expected_row = shard
                    .row(&table.decoder, local, expected_v, &stored, &mut ref_out)
                    .unwrap();
                assert_eq!(&out[1..], expected_row, "local {local} tau {tau}");
                assert_eq!(out[0], 0x55);
            }
        }
    }
}

#[test]
fn row_at_handles_more_than_16_changed_columns() {
    let dir = tempfile::tempdir().unwrap();
    let num_cols = 20usize;
    let columns: Vec<ColumnContext> = (0..num_cols)
        .map(|i| ColumnContext {
            name: format!("c{i}"),
            logical_type: IngestedType::Int64,
            encoding: ColumnEncoding::Int {
                signed: true,
                varint: true,
                bits: 64,
            },
        })
        .collect();
    let ctx = RowPackContext {
        version: 3,
        columns,
        estimated_row_bytes: 0,
    };
    let encoder = RowPackEncoder::new(ctx.clone()).unwrap();
    let decoder = RowPackDecoder::new(ctx).unwrap();

    let encode_row = |offset: i64| -> Vec<u8> {
        let vals: Vec<ValueRef<'_>> = (0..num_cols)
            .map(|i| ValueRef::Int64(offset + i as i64))
            .collect();
        let mut scratch = RowPackScratch::new(encoder.context());
        let mut buf = Vec::new();
        encoder.encode_row_into(&vals, &mut buf, &mut scratch).unwrap();
        buf
    };

    let v0_row = encode_row(100);
    let v1_row = encode_row(200);
    let base_row = encode_row(300);

    let col_ids: Vec<usize> = (0..num_cols).collect();
    let mut v0_cells = Vec::new();
    let mut v1_cells = Vec::new();
    decoder.row_cells(&v0_row, &col_ids, &mut v0_cells).unwrap();
    decoder.row_cells(&v1_row, &col_ids, &mut v1_cells).unwrap();

    let per_col: Vec<Vec<(usize, CellRef<'_>)>> = (0..num_cols)
        .map(|c| vec![(0, v0_cells[c]), (1, v1_cells[c])])
        .collect();
    let series: Vec<(usize, &[(usize, CellRef<'_>)])> = per_col
        .iter()
        .enumerate()
        .map(|(c, v)| (c, v.as_slice()))
        .collect();

    let mut batch = EntryBatch::default();
    batch.push(&decoder, 2, &[10, 20], &series).unwrap();
    let changed_columns: Vec<String> = (0..num_cols).map(|i| format!("c{i}")).collect();
    let tables = BTreeMap::from([(
        "Users".to_string(),
        TableVersionsInput {
            changed_columns,
            shards: vec![shard(0, 4, vec![batch])],
        },
    )]);
    write(dir.path(), &tables).unwrap();

    let meta = metadata(Some(BUILD), "seconds", &[4]);
    let versions = TableVersions::load_all(dir.path(), &meta).unwrap();
    let sv = versions["Users"].shard(0).unwrap();

    let mut out = Vec::new();
    assert_eq!(sv.row_at(2, 20, &base_row, &decoder, &mut out).unwrap(), Some(0));
    assert!(out.is_empty());

    assert_eq!(sv.row_at(2, 15, &base_row, &decoder, &mut out).unwrap(), Some(1));
    assert_eq!(out, v1_row);

    out.clear();
    assert_eq!(sv.row_at(2, 5, &base_row, &decoder, &mut out).unwrap(), Some(2));
    assert_eq!(out, v0_row);
}

#[test]
fn visit_versions_in_range_and_change_ticks_match_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let stored = table.stored();

    // Node 0: unversioned.
    // Node 1: 4 ticks [100, 200, 300, 400] (inline stack path).
    // Node 2: 40 ticks [10, 20, ..., 400] (heap path > 32 ticks).
    let ticks_1 = [100i64, 200, 300, 400];
    let rows_1: Vec<Vec<u8>> = [1.0, 2.0, 3.0, 4.0]
        .iter()
        .map(|&s| table.row(Some("carol"), Some(s)))
        .collect();
    let series_1: Vec<(usize, Vec<u8>)> = rows_1
        .iter()
        .enumerate()
        .map(|(i, r)| (i, r.clone()))
        .collect();

    let ticks_2: Vec<i64> = (1..=40).map(|i| i * 10).collect();
    let rows_2: Vec<Vec<u8>> = (0..40)
        .map(|i| table.row(Some("carol"), Some(100.0 + i as f64)))
        .collect();
    let series_2: Vec<(usize, Vec<u8>)> = rows_2
        .iter()
        .enumerate()
        .map(|(i, r)| (i, r.clone()))
        .collect();

    let mut batch = EntryBatch::default();
    table.push(&mut batch, 1, &ticks_1, &[(2, series_1)]).unwrap();
    table.push(&mut batch, 2, &ticks_2, &[(2, series_2)]).unwrap();

    write(dir.path(), &users(vec![shard(0, 10, vec![batch])])).unwrap();
    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let sv = versions["Users"].shard(0).unwrap();

    let mut scratch = Vec::new();

    // Unversioned node 0 yields (0, None, None, base) once for non-empty ranges, nothing for empty.
    let mut visited_0 = Vec::new();
    let cont = sv
        .visit_versions_in_range(0, Some(50), 150, &stored, &table.decoder, &mut scratch, |v, vf, vt, row| {
            visited_0.push((v, vf, vt, row.to_vec()));
            Ok(true)
        })
        .unwrap();
    assert!(cont);
    assert_eq!(visited_0, vec![(0, None, None, stored.clone())]);

    let mut visited_0_empty = Vec::new();
    sv.visit_versions_in_range(0, Some(150), 150, &stored, &table.decoder, &mut scratch, |v, vf, vt, _| {
        visited_0_empty.push((v, vf, vt));
        Ok(true)
    })
    .unwrap();
    assert!(visited_0_empty.is_empty());

    let mut ticks_0 = Vec::new();
    sv.change_ticks_in_range(0, None, 1000, &mut ticks_0).unwrap();
    assert!(ticks_0.is_empty());

    // Oracle check across boundary grid for both node 1 (inline) and node 2 (heap > 32 ticks).
    let check_node = |local: u64, ticks: &[i64], old_rows: &[Vec<u8>]| {
        let m = ticks.len();
        let mut points: Vec<i64> = vec![-100, 0, 500];
        for &t in ticks {
            points.extend([t - 1, t, t + 1]);
        }
        points.sort_unstable();
        points.dedup();

        let lo_opts: Vec<Option<i64>> = std::iter::once(None)
            .chain(points.iter().copied().map(Some))
            .collect();

        let mut scratch = Vec::new();
        for &lo in &lo_opts {
            for &hi in &points {
                let mut got = Vec::new();
                let cont = sv
                    .visit_versions_in_range(
                        local,
                        lo,
                        hi,
                        &stored,
                        &table.decoder,
                        &mut scratch,
                        |v, vf, vt, row| {
                            got.push((v, vf, vt, row.to_vec()));
                            Ok(true)
                        },
                    )
                    .unwrap();
                assert!(cont);

                let mut want = Vec::new();
                if lo.map_or(true, |l| l < hi) {
                    let lo_inc = lo.map(|l| l + 1);
                    // v = 0: [ticks[m-1], +inf)
                    if ticks[m - 1] <= hi {
                        want.push((0u32, Some(ticks[m - 1]), None, stored.clone()));
                    }
                    // v in 1..m: [ticks[m-1-v], ticks[m-v])
                    for v in 1..m {
                        let vf = ticks[m - 1 - v];
                        let vt = ticks[m - v];
                        if vf <= hi && lo_inc.map_or(true, |l| vt > l) {
                            want.push((v as u32, Some(vf), Some(vt), old_rows[m - v].clone()));
                        }
                    }
                    // v = m: (-inf, ticks[0])
                    if lo_inc.map_or(true, |l| ticks[0] > l) {
                        want.push((m as u32, None, Some(ticks[0]), old_rows[0].clone()));
                    }
                }
                assert_eq!(got, want, "local={local} lo={lo:?} hi={hi}");

                // change_ticks_in_range oracle (descending)
                let mut got_ticks = Vec::new();
                sv.change_ticks_in_range(local, lo, hi, &mut got_ticks)
                    .unwrap();
                let want_ticks: Vec<i64> = if lo.map_or(true, |l| l < hi) {
                    ticks
                        .iter()
                        .rev()
                        .copied()
                        .filter(|&t| t <= hi && lo.map_or(true, |l| t > l))
                        .collect()
                } else {
                    Vec::new()
                };
                assert_eq!(got_ticks, want_ticks, "ticks local={local} lo={lo:?} hi={hi}");
            }
        }
    };

    check_node(1, &ticks_1, &rows_1);
    check_node(2, &ticks_2, &rows_2);

    // Verify early stop when on_version returns Ok(false).
    let mut stopped_at = Vec::new();
    let cont = sv
        .visit_versions_in_range(1, None, 500, &stored, &table.decoder, &mut scratch, |v, _, _, _| {
            stopped_at.push(v);
            Ok(stopped_at.len() < 2)
        })
        .unwrap();
    assert!(!cont);
    assert_eq!(stopped_at, vec![0, 1]);
}

#[test]
fn visit_versions_in_range_discrete_tick_boundary_and_sentinel_filtering() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let stored = table.stored();

    // Node 0: interval [50, 101) (v=1) and [101, +inf) (v=0)
    // Node 1: interval [50, 102) (v=1) and [102, +inf) (v=0)
    // Node 2: includes i64::MIN and i64::MAX sentinels around tick 150
    let mut batch = EntryBatch::default();
    let r50 = table.row(Some("carol"), Some(50.0));
    let r_old = table.row(Some("carol"), Some(10.0));
    table
        .push(
            &mut batch,
            0,
            &[50, 101],
            &[(2, vec![(0, r_old.clone()), (1, r50.clone())])],
        )
        .unwrap();
    table
        .push(
            &mut batch,
            1,
            &[50, 102],
            &[(2, vec![(0, r_old.clone()), (1, r50.clone())])],
        )
        .unwrap();
    table
        .push(
            &mut batch,
            2,
            &[i64::MIN, 150, i64::MAX],
            &[(2, vec![(0, r_old), (1, r50.clone()), (2, r50)])],
        )
        .unwrap();

    write(dir.path(), &users(vec![shard(0, 10, vec![batch])])).unwrap();
    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let sv = versions["Users"].shard(0).unwrap();
    let mut scratch = Vec::new();

    // Window (100, 200] has earliest discrete tick 101:
    // [50, 101) does NOT contain tick 101 -> NOT yielded (only v=0 [101, +inf)).
    let mut v0 = Vec::new();
    sv.visit_versions_in_range(0, Some(100), 200, &stored, &table.decoder, &mut scratch, |v, vf, vt, _| {
        v0.push((v, vf, vt));
        Ok(true)
    })
    .unwrap();
    assert_eq!(v0, vec![(0, Some(101), None)]);

    // [50, 102) DOES contain tick 101 -> IS yielded along with v=0 [102, +inf).
    let mut v1 = Vec::new();
    sv.visit_versions_in_range(1, Some(100), 200, &stored, &table.decoder, &mut scratch, |v, vf, vt, _| {
        v1.push((v, vf, vt));
        Ok(true)
    })
    .unwrap();
    assert_eq!(v1, vec![(0, Some(102), None), (1, Some(50), Some(102))]);

    // change_ticks_in_range filters both i64::MIN and i64::MAX sentinels.
    let mut ticks = Vec::new();
    sv.change_ticks_in_range(2, None, i64::MAX, &mut ticks)
        .unwrap();
    assert_eq!(ticks, vec![150]);

    // Node 2 starts at i64::MIN sentinel -> unreachable v = m (3) must NEVER be visited.
    let mut v2 = Vec::new();
    sv.visit_versions_in_range(2, None, i64::MAX, &stored, &table.decoder, &mut scratch, |v, vf, vt, _| {
        v2.push((v, vf, vt));
        Ok(true)
    })
    .unwrap();
    assert!(v2.iter().all(|(v, _, _)| *v < 3), "v=m must not be visited for i64::MIN sentinel: {v2:?}");
}

#[test]
fn visit_versions_in_range_rejects_corrupt_huge_m_without_oom() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let stored = table.stored();
    let mut batch = EntryBatch::default();
    let r = table.row(Some("carol"), Some(10.0));
    table.push(&mut batch, 0, &[100], &[(2, vec![(0, r)])]).unwrap();
    let manifest = write(dir.path(), &users(vec![shard(0, 4, vec![batch])])).unwrap();
    let shard_dir = dir.path().join("versions/users/shard-00000");

    // Overwrite versions.bin with a corrupt entry claiming m = 1_000_000_000 ticks in ~16 bytes.
    let mut corrupt = Vec::new();
    diskgraph_rowpack::write_varint(1_000_000_000, &mut corrupt);
    corrupt.extend_from_slice(&100i64.to_le_bytes());
    fs::write(shard_dir.join("versions.bin"), &corrupt).unwrap();
    let offsets: Vec<u8> = [0u64, corrupt.len() as u64]
        .iter()
        .flat_map(|o| o.to_le_bytes())
        .collect();
    fs::write(shard_dir.join("offsets.bin"), offsets).unwrap();

    let sv = ShardVersions::open(&shard_dir, &manifest.tables["Users"].shards[0]).unwrap();
    let mut scratch = Vec::new();
    let err = sv
        .visit_versions_in_range(0, None, 200, &stored, &table.decoder, &mut scratch, |_, _, _, _| Ok(true))
        .unwrap_err()
        .to_string();
    assert!(err.contains("exceed"), "unexpected error: {err}");
}

#[test]
fn entry_batch_push_truncates_on_error_and_writer_prevalidates_batch() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let mut batch = EntryBatch::default();

    // Push a bad cell (reserved tag 3) -> must error and truncate bytes back to 0.
    let bad_cell = diskgraph_rowpack::CellRef {
        tag: 3,
        bit: false,
        data: &[],
    };
    assert!(batch
        .push(&table.decoder, 0, &[100], &[(1, &[(0, bad_cell)])])
        .is_err());

    // Subsequent valid push into the same batch must produce a clean readable entry.
    let r = table.row(Some("alice"), Some(1.0));
    table.push(&mut batch, 0, &[100], &[(1, vec![(0, r.clone())])]).unwrap();
    write(dir.path(), &users(vec![shard(0, 10, vec![batch])])).unwrap();
    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let sv = versions["Users"].shard(0).unwrap();
    assert_eq!(sv.version_at(0, 50).unwrap(), 1);

    // ShardVersionsWriter::push_batch must pre-validate monotonicity before mutating state.
    let staging = dir.path().join("staging");
    let mut writer =
        diskgraph_index::versions::ShardVersionsWriter::create(&staging, "Users", 0, 4).unwrap();
    let mut bad_batch = EntryBatch::default();
    table.push(&mut bad_batch, 1, &[100], &[(1, vec![(0, r.clone())])]).unwrap();
    table.push(&mut bad_batch, 1, &[200], &[(1, vec![(0, r.clone())])]).unwrap(); // duplicate local id
    assert!(writer.push_batch(&bad_batch).is_err());

    // After failed push_batch, local 0 and local 1 must still be pushable cleanly!
    let mut good_batch = EntryBatch::default();
    table.push(&mut good_batch, 0, &[100], &[(1, vec![(0, r.clone())])]).unwrap();
    table.push(&mut good_batch, 1, &[200], &[(1, vec![(0, r)])]).unwrap();
    writer.push_batch(&good_batch).unwrap();
    let meta = writer.finish().unwrap();
    assert_eq!(meta.versioned_nodes, 2);
}

#[test]
fn table_versions_load_filtered_enforces_required_and_filters_tables() {
    let dir = tempfile::tempdir().unwrap();
    let meta = metadata(Some(BUILD), "seconds", &[10, 8]);

    // Missing manifest: optional -> empty, required -> Err.
    assert!(TableVersions::load_filtered(dir.path(), &meta, None, false)
        .unwrap()
        .is_empty());
    assert!(TableVersions::load_filtered(dir.path(), &meta, None, true).is_err());

    // Empty manifest.tables: optional -> empty, required -> Err even before only_tables.
    write(dir.path(), &BTreeMap::new()).unwrap();
    assert!(TableVersions::load_filtered(dir.path(), &meta, None, false)
        .unwrap()
        .is_empty());
    assert!(TableVersions::load_filtered(dir.path(), &meta, None, true).is_err());

    // Populated manifest: required + only_tables excluding "Users" -> succeeds with empty map.
    write(dir.path(), &two_shards(&Table::new())).unwrap();
    let other: std::collections::HashSet<String> = ["Orders".to_string()].into_iter().collect();
    assert!(TableVersions::load_filtered(dir.path(), &meta, Some(&other), true)
        .unwrap()
        .is_empty());
    let users_set: std::collections::HashSet<String> = ["Users".to_string()].into_iter().collect();
    assert_eq!(
        TableVersions::load_filtered(dir.path(), &meta, Some(&users_set), true)
            .unwrap()
            .len(),
        1
    );
}
