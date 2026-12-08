// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_core::time::TimeUnit;
use diskgraph_index::versions::{
    write_generation, write_versions, EntryBatch, ShardVersionsInput, TableVersions,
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
    tables_metadata(build, clock, &[("Users", shard_nodes)])
}

fn tables_metadata(build: Option<&str>, clock: &str, tables: &[(&str, &[u64])]) -> DatasetMetadata {
    let node_types: Vec<_> = tables
        .iter()
        .map(|&(name, shard_nodes)| {
            let mut next = 0;
            let shards: Vec<_> = shard_nodes
                .iter()
                .map(|&nodes| {
                    next += nodes;
                    json!({"min_id": next - nodes, "max_id": next - 1})
                })
                .collect();
            json!({"name": name, "max_id": next - 1, "shards": shards})
        })
        .collect();
    serde_json::from_value(json!({
        "dataset_name": "versions",
        "index_build_id": build,
        "timestamp_unit": clock,
        "node_types": node_types,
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

fn table_input(
    columns: &[&str],
    history_end: i64,
    shards: Vec<ShardVersionsInput>,
) -> TableVersionsInput {
    TableVersionsInput {
        changed_columns: columns.iter().map(|column| column.to_string()).collect(),
        history_end: Some(history_end),
        shards,
    }
}

fn users_until(
    history_end: i64,
    shards: Vec<ShardVersionsInput>,
) -> BTreeMap<String, TableVersionsInput> {
    let table = table_input(&["name", "score"], history_end, shards);
    BTreeMap::from([("Users".to_string(), table)])
}

fn users(shards: Vec<ShardVersionsInput>) -> BTreeMap<String, TableVersionsInput> {
    users_until(i64::MAX, shards)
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
    TableVersions::load_all(dir, &metadata(build, clock, &[10, 8])).map(|(tables, _)| tables)
}

fn dir_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

fn add_generation(
    dir: &Path,
    number: u32,
    build: &str,
    clock: TimeUnit,
    tables: &BTreeMap<String, TableVersionsInput>,
) -> Result<VersionsManifest> {
    write_generation(dir, number, build, clock, json!([]), tables, b"{}")
}

type State = (Option<&'static str>, Option<f64>);

fn series_of(table: &Table, states: &[State], forward: bool) -> Vec<(usize, Changes)> {
    let changes = |column: usize| -> Changes {
        let changed = |k: &usize| match column {
            1 => states[*k].0 != states[*k + 1].0,
            _ => states[*k].1 != states[*k + 1].1,
        };
        let row = |k: usize| {
            let (name, score) = states[k + usize::from(forward)];
            (k, table.row(name, score))
        };
        (0..states.len() - 1).filter(changed).map(row).collect()
    };
    let series = (1..=2).map(|column| (column, changes(column)));
    series.filter(|(_, pairs)| !pairs.is_empty()).collect()
}

type Read = (&'static str, usize, u64, i64, i64, Vec<u8>);

fn check_reads(
    versions: &HashMap<String, TableVersions>,
    table: &Table,
    reads: impl IntoIterator<Item = Read>,
) {
    let (stored, mut out) = (table.stored(), Vec::new());
    for (name, index, local, tau, version, want) in reads {
        let shard = versions[name].shard(index).unwrap();
        let found = shard.version_at(local, tau).unwrap();
        assert_eq!(found, version, "{name} tau {tau}");
        let row = shard.row(&table.decoder, local, version, &stored, &mut out);
        assert_eq!(row.unwrap(), want, "{name} tau {tau}");
    }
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
                {"shard": 0, "nodes": 10, "versioned_nodes": 1, "versions": 1},
                {"shard": 1, "nodes": 8, "versioned_nodes": 1, "versions": 3}
            ], "history_end": i64::MAX}}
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
        let want = ticks.iter().filter(|&&tick| tick > tau).count() as i64;
        assert_eq!(shard.version_at(3, tau).unwrap(), want, "tau {tau}");
    }
    let mut out = Vec::new();
    for version in 0..=m {
        let row = shard.row(&table.decoder, 3, version as i64, &rows[m], &mut out);
        assert_eq!(row.unwrap(), rows[m - version], "version {version}");
    }
    let past = shard.row(&table.decoder, 3, m as i64 + 1, &rows[m], &mut out);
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
fn rank_crosses_words_and_offsets_cross_batches() {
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
    let (versions, _) = TableVersions::load_all(dir.path(), &metadata).unwrap();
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
fn load_refuses_versions_without_history_end() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let write_without_history_end = |batches| {
        write(dir.path(), &users(vec![shard(0, 10, batches)])).unwrap();
        let path = dir.path().join("versions/manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let entry = manifest["tables"]["Users"].as_object_mut().unwrap();
        entry.remove("history_end");
        fs::write(&path, manifest.to_string()).unwrap();
    };
    let mut batch = EntryBatch::default();
    let scores = vec![(0, table.row(None, Some(1.5)))];
    table.push(&mut batch, 3, &[50], &[(2, scores)]).unwrap();
    write_without_history_end(vec![batch]);
    let error = load(dir.path(), Some(BUILD), "seconds").err().unwrap();
    assert!(format!("{error:#}").contains("history_end"), "{error:#}");
    write_without_history_end(Vec::new());
    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let shard = versions["Users"].shard(0).unwrap();
    for tau in [i64::MIN, 50, i64::MAX] {
        assert_eq!(shard.version_at(3, tau).unwrap(), 0, "tau {tau}");
    }
}

#[test]
fn open_rejects_bad_sizes() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &two_shards(&Table::new())).unwrap();
    let other_nodes = metadata(Some(BUILD), "seconds", &[10, 9]);
    assert!(TableVersions::load_all(dir.path(), &other_nodes).is_err());
    let opens = || load(dir.path(), Some(BUILD), "seconds").is_ok();
    assert!(opens());

    let shard_dir = dir.path().join("versions/users/shard-00001");
    let bits_path = shard_dir.join("has_versions.bin");
    let bits = fs::read(&bits_path).unwrap();
    fs::write(&bits_path, [bits.clone(), vec![0]].concat()).unwrap();
    assert!(!opens());
    fs::write(&bits_path, [0b0001_1000]).unwrap();
    assert!(!opens());
    fs::write(&bits_path, &bits).unwrap();
    let manifest_path = dir.path().join("versions/manifest.json");
    let manifest = fs::read(&manifest_path).unwrap();
    let mut overcount: serde_json::Value = serde_json::from_slice(&manifest).unwrap();
    overcount["tables"]["Users"]["shards"][1]["versioned_nodes"] = json!(2);
    fs::write(&manifest_path, overcount.to_string()).unwrap();
    assert!(!opens());
    fs::write(&manifest_path, manifest).unwrap();

    let offsets_path = shard_dir.join("offsets.bin");
    let offsets = fs::read(&offsets_path).unwrap();
    let short_end = [0u64.to_le_bytes(), 21u64.to_le_bytes()].concat();
    fs::write(&offsets_path, short_end).unwrap();
    assert!(!opens());
    fs::write(&offsets_path, [&offsets[..], &offsets[8..]].concat()).unwrap();
    assert!(!opens());
}

#[test]
fn reads_reject_bad_entries() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    write(dir.path(), &two_shards(&table)).unwrap();
    let shard_dir = dir.path().join("versions/users/shard-00001");
    let offsets_path = shard_dir.join("offsets.bin");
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
        let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
        let shard = versions["Users"].shard(1).unwrap();
        let version = shard.version_at(3, i64::MIN);
        assert_eq!(version.is_err(), header, "{case}");
        let mut out = Vec::new();
        let row = shard.row(&table.decoder, 3, 1, &stored, &mut out);
        assert!(row.is_err(), "{case}");
    }
}

#[test]
fn reads_at_or_after_history_end_skip_the_first_sidecar() {
    let dir = tempfile::tempdir().unwrap();
    let mut tables = two_shards(&Table::new());
    tables.get_mut("Users").unwrap().history_end = Some(200);
    write(dir.path(), &tables).unwrap();
    let entries_path = dir.path().join("versions/users/shard-00001/versions.bin");
    let mut entry = fs::read(&entries_path).unwrap();
    entry[0] = 0;
    fs::write(&entries_path, entry).unwrap();
    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let shard = versions["Users"].shard(1).unwrap();
    assert!(shard.version_at(3, 199).is_err());
    for tau in [200, i64::MAX] {
        assert_eq!(shard.version_at(3, tau).unwrap(), 0, "tau {tau}");
    }
}

#[test]
fn forward_entry_reads_the_value_after_each_change() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let mut first = EntryBatch::default();
    let scores = vec![(0, table.row(None, Some(0.5)))];
    table.push(&mut first, 5, &[50], &[(2, scores)]).unwrap();
    let tables = users_until(100, vec![shard(1, 8, vec![first])]);
    write(dir.path(), &tables).unwrap();
    let mut forward = EntryBatch::default();
    let names = vec![
        (0, table.row(Some("a"), None)),
        (2, table.row(Some("b"), None)),
    ];
    let scores = vec![(1, table.row(None, None))];
    let series = [(1, names), (2, scores)];
    table
        .push(&mut forward, 3, &[150, 200, 250], &series)
        .unwrap();
    let tables = users_until(250, vec![shard(1, 8, vec![forward])]);
    add_generation(dir.path(), 1, BUILD, TimeUnit::Seconds, &tables).unwrap();
    let shard_dir = dir.path().join("versions/append/000001/users/shard-00001");
    let offsets = [0u64.to_le_bytes(), 22u64.to_le_bytes()].concat();
    assert_eq!(fs::read(shard_dir.join("offsets.bin")).unwrap(), offsets);
    let entry_bytes = [
        0x03, 0xFA, 0, 0, 0, 0, 0, 0, 0, 0x32, 0x32, 0x02, 0x01, 0x05, 0x0A, 0x01, 0x62, 0x01,
        0x61, 0x02, 0x02, 0x00,
    ];
    assert_eq!(
        fs::read(shard_dir.join("versions.bin")).unwrap(),
        entry_bytes
    );

    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let shard = versions["Users"].shard(1).unwrap();
    let taus = [
        (149, 0),
        (150, -1),
        (199, -1),
        (200, -2),
        (249, -2),
        (250, -3),
        (i64::MAX, -3),
    ];
    for (tau, want) in taus {
        assert_eq!(shard.version_at(3, tau).unwrap(), want, "tau {tau}");
    }
    let (decoder, stored) = (&table.decoder, table.row(Some("carol"), Some(1.5)));
    let mut out = vec![9];
    let row = shard.row(decoder, 3, 0, &stored, &mut out).unwrap();
    assert!(std::ptr::eq(row, &stored[..]));
    for (version, name, score) in [(-1, "a", Some(1.5)), (-2, "a", None), (-3, "b", None)] {
        let fresh = table.row(Some(name), score);
        let mut out = vec![9];
        let row = shard.row(decoder, 3, version, &stored, &mut out).unwrap();
        assert_eq!(row, fresh, "version {version}");
        assert_eq!(out, [&[9][..], &fresh].concat(), "version {version}");
    }
    for version in [-4, 1] {
        let row = shard.row(decoder, 3, version, &stored, &mut out);
        assert!(row.is_err(), "version {version}");
    }
}

#[test]
fn reads_split_at_history_end() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let history_end = 100;
    let nodes = [
        (
            3,
            (Some("n0"), Some(0.5)),
            vec![
                (40, (Some("n1"), Some(0.5))),
                (100, (Some("n1"), None)),
                (150, (Some("n2"), Some(4.0))),
                (180, (None, Some(4.0))),
            ],
        ),
        (
            5,
            (Some("carol"), Some(1.0)),
            vec![(60, (Some("carol"), Some(2.0)))],
        ),
        (
            6,
            (Some("m"), Some(3.0)),
            vec![(120, (Some("carol"), Some(3.0)))],
        ),
    ];
    let (mut first, mut forward) = (EntryBatch::default(), EntryBatch::default());
    for (local, initial, timeline) in &nodes {
        let split = timeline.partition_point(|(tick, _)| *tick <= history_end);
        let mut states = vec![*initial];
        states.extend(timeline.iter().map(|step| step.1));
        let ticks: Vec<i64> = timeline.iter().map(|step| step.0).collect();
        let (before, after) = ticks.split_at(split);
        if !before.is_empty() {
            let series = series_of(&table, &states[..=split], false);
            table.push(&mut first, *local, before, &series).unwrap();
        }
        if !after.is_empty() {
            let series = series_of(&table, &states[split..], true);
            table.push(&mut forward, *local, after, &series).unwrap();
        }
    }
    let tables = users_until(history_end, vec![shard(1, 8, vec![first])]);
    write(dir.path(), &tables).unwrap();
    let tables = users_until(180, vec![shard(1, 8, vec![forward])]);
    add_generation(dir.path(), 1, BUILD, TimeUnit::Seconds, &tables).unwrap();

    let versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let shard = versions["Users"].shard(1).unwrap();
    let mut anchors = vec![i64::MIN, history_end - 1, history_end, i64::MAX];
    for (tick, _) in nodes.iter().flat_map(|node| &node.2) {
        anchors.extend([tick - 1, *tick, tick + 1]);
    }
    let mut out = Vec::new();
    for (local, initial, timeline) in &nodes {
        let state = |tau: i64| {
            let seen = timeline.iter().rev().find(|step| step.0 <= tau);
            seen.map_or(*initial, |step| step.1)
        };
        let count = |low: i64, high: i64| {
            let ticks = timeline.iter().map(|step| step.0);
            ticks.filter(|tick| low < *tick && *tick <= high).count() as i64
        };
        let (name, score) = state(history_end);
        let stored = table.row(name, score);
        for &tau in &anchors {
            let want = if tau < history_end {
                count(tau, history_end)
            } else {
                -count(history_end, tau)
            };
            let version = shard.version_at(*local, tau).unwrap();
            assert_eq!(version, want, "local {local} tau {tau}");
            let (name, score) = state(tau);
            let fresh = table.row(name, score);
            let row = shard.row(&table.decoder, *local, version, &stored, &mut out);
            assert_eq!(row.unwrap(), fresh, "local {local} tau {tau}");
        }
    }
}

#[test]
fn load_uses_the_highest_generation() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let named = |local: u64, ticks: &[i64], names: &[&str]| {
        let rows: Changes = names
            .iter()
            .enumerate()
            .map(|(index, &name)| (index, table.row(Some(name), None)))
            .collect();
        let mut batch = EntryBatch::default();
        table.push(&mut batch, local, ticks, &[(1, rows)]).unwrap();
        vec![batch]
    };
    let two_tables = |history_end, users, append| {
        let users = table_input(&["name", "score"], history_end, vec![shard(1, 8, users)]);
        let append = table_input(&["name", "score"], history_end, vec![shard(0, 4, append)]);
        BTreeMap::from([("Users".to_string(), users), ("append".to_string(), append)])
    };
    let mut scores = EntryBatch::default();
    let old = vec![(0, table.row(None, Some(1.5)))];
    table.push(&mut scores, 1, &[50], &[(2, old)]).unwrap();
    write(dir.path(), &two_tables(100, Vec::new(), vec![scores])).unwrap();
    let users = named(3, &[150, 170], &["g1", "g2"]);
    let generations = [
        users_until(150, vec![shard(1, 8, named(3, &[150], &["g1"]))]),
        two_tables(170, users, named(1, &[160], &["x"])),
        users_until(150, vec![shard(1, 8, named(3, &[150], &["staged"]))]),
    ];
    for (number, tables) in (1..).zip(&generations) {
        add_generation(dir.path(), number, BUILD, TimeUnit::Seconds, tables).unwrap();
    }
    let third = dir.path().join("versions/append/000003");
    fs::rename(&third, dir.path().join(".versions-append-staged")).unwrap();
    let shards: [(&str, &[u64]); 2] = [("Users", &[10, 8]), ("append", &[4])];
    let metadata = tables_metadata(Some(BUILD), "seconds", &shards);
    let open = || TableVersions::load_all(dir.path(), &metadata).map(|(tables, _)| tables);
    let versions = open().unwrap();
    let reads = [
        ("Users", 1, 3, 169, -1, table.row(Some("g1"), Some(2.5))),
        ("Users", 1, 3, 170, -2, table.row(Some("g2"), Some(2.5))),
        ("append", 0, 1, 49, 1, table.row(Some("carol"), Some(1.5))),
        ("append", 0, 1, 160, -1, table.row(Some("x"), Some(2.5))),
    ];
    check_reads(&versions, &table, reads);

    let names = named(3, &[150, 170, 180], &["g1", "g2", "g3"]);
    let next = users_until(180, vec![shard(1, 8, names)]);
    add_generation(dir.path(), 3, BUILD, TimeUnit::Seconds, &next).unwrap();
    let versions = open().unwrap();
    let newest = versions["Users"].shard(1).unwrap().version_at(3, 180);
    assert_eq!(newest.unwrap(), -3);
    drop(versions);
    let manifest_path = third.join("manifest.json");
    let text = fs::read_to_string(&manifest_path).unwrap();
    let newer = text.replace("\"format_version\": 2", "\"format_version\": 3");
    fs::write(&manifest_path, newer).unwrap();
    assert!(open().is_err());
    fs::remove_file(&manifest_path).unwrap();
    assert!(open().is_err());
    let unknown = BTreeMap::from([("Ghost".to_string(), next["Users"].clone())]);
    let resized = users_until(180, vec![shard(1, 9, Vec::new())]);
    let refused = [
        ("another build", "build-b", TimeUnit::Seconds, &next),
        ("another clock", BUILD, TimeUnit::Milliseconds, &next),
        ("an unknown table", BUILD, TimeUnit::Seconds, &unknown),
        ("other node counts", BUILD, TimeUnit::Seconds, &resized),
    ];
    for (case, build, clock, tables) in refused {
        fs::remove_dir_all(&third).unwrap();
        add_generation(dir.path(), 3, build, clock, tables).unwrap();
        assert!(open().is_err(), "{case}");
    }
}

#[test]
fn load_unions_tables_and_changed_columns() {
    let dir = tempfile::tempdir().unwrap();
    let table = Table::new();
    let one = |local: u64, tick: i64, column: usize, row: Vec<u8>| {
        let mut batch = EntryBatch::default();
        let series = [(column, vec![(0, row)])];
        table.push(&mut batch, local, &[tick], &series).unwrap();
        vec![batch]
    };
    let tables =
        |users, items| BTreeMap::from([("Users".to_string(), users), ("Items".to_string(), items)]);
    let old_score = one(3, 50, 2, table.row(None, Some(1.5)));
    let users = table_input(&["score"], 100, vec![shard(0, 10, old_score)]);
    let items = table_input(&[], 100, Vec::new());
    write(dir.path(), &tables(users, items)).unwrap();
    let new_name = one(3, 150, 1, table.row(Some("a"), None));
    let users = table_input(&["name"], 150, vec![shard(1, 8, new_name)]);
    let new_score = one(2, 150, 2, table.row(None, Some(4.0)));
    let items = table_input(&["score"], 150, vec![shard(0, 4, new_score)]);
    let generation = tables(users, items);
    add_generation(dir.path(), 1, BUILD, TimeUnit::Seconds, &generation).unwrap();
    let shards: [(&str, &[u64]); 2] = [("Users", &[10, 8]), ("Items", &[4])];
    let metadata = tables_metadata(Some(BUILD), "seconds", &shards);
    let (versions, _) = TableVersions::load_all(dir.path(), &metadata).unwrap();
    assert_eq!(versions["Users"].changed_columns(), ["name", "score"]);
    assert_eq!(versions["Items"].changed_columns(), ["score"]);
    let reads = [
        ("Users", 0, 3, 49, 1, table.row(Some("carol"), Some(1.5))),
        ("Users", 1, 3, 150, -1, table.row(Some("a"), Some(2.5))),
        ("Items", 0, 2, 150, -1, table.row(Some("carol"), Some(4.0))),
    ];
    check_reads(&versions, &table, reads);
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
    write(dir.path(), &users(vec![shard(1, 8, vec![batch])])).unwrap();
    let opens = || load(dir.path(), Some(BUILD), "seconds").is_ok();
    assert!(opens());
    let shard_dir = dir.path().join("versions/users/shard-00001");
    let len = fs::metadata(shard_dir.join("versions.bin")).unwrap().len();
    let ends = fs::read(shard_dir.join("offsets.bin")).unwrap();
    let second = u64::from_le_bytes(ends[8..16].try_into().unwrap());
    for offsets in [[0, len + 7, len], [8, second, len]] {
        let bytes: Vec<u8> = offsets.iter().flat_map(|o| o.to_le_bytes()).collect();
        fs::write(shard_dir.join("offsets.bin"), bytes).unwrap();
        assert!(!opens(), "{offsets:?}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn open_maps_entries_for_random_reads() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &two_shards(&Table::new())).unwrap();
    let _versions = load(dir.path(), Some(BUILD), "seconds").unwrap();
    let shard_dir = dir.path().join("versions/users/shard-00001");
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
        let old_path = fs::read_link(format!("/proc/self/fd/{fd}")).unwrap();
        let old_name = old_path.file_name().unwrap().to_string_lossy();
        assert!(old_name.starts_with(".versions-new-"), "{old_path:?}");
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
