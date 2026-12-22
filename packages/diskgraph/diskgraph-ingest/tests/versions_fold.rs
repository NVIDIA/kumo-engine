// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use arrow_array::types::{Float64Type, Int32Type};
use arrow_array::{
    ArrayRef, BooleanArray, DictionaryArray, Float64Array, Int64Array, ListArray, RecordBatch,
    StringArray, TimestampMicrosecondArray, TimestampMillisecondArray, TimestampSecondArray,
};
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_ingest::col_stats::CategoryCountStrategy;
use diskgraph_ingest::consts::MAX_NODE_DATA_LEN;
use diskgraph_ingest::cutoff_col_stats::CutoffColStatsRequest;
use diskgraph_ingest::graph_config::GraphConfig;
use diskgraph_ingest::snapshot_mirror::{
    verify_snapshot_integrity, CorruptionError, Manifest, ManifestAccumulator, MANIFEST_FILENAME,
};
use diskgraph_ingest::success_marker::SUCCESS_MARKER_FILENAME;
use diskgraph_ingest::versions::{
    build_versions, build_versions_with_options, mark_index_pending_versions, reasons,
    HistorySpec, VersionsGateError, VersionsOptions, VersionsReport, VersionsStatus,
};
use diskgraph_ingest::{ingest_with_stats_from_source, Dest, IngestOptions};
use diskgraph_rowpack::{ColumnEncoding, RowPackEncoder, RowPackScratch, StringEncoding, ValueRef};
use parquet::arrow::ArrowWriter;
use serde_json::{json, Value};
use tempfile::TempDir;

const T1: i64 = 100;
const T2: i64 = 200;

type Change<'a> = (i64, &'a str, Option<&'a str>, Option<&'a str>, i64);
type SharedLog<'a> = (&'a str, &'a [&'a str], &'a [(&'a str, Change<'a>)]);

struct Fixture {
    dir: TempDir,
    index: PathBuf,
}

fn write_parquet(path: &Path, columns: Vec<(&str, ArrayRef)>) -> Result<()> {
    let columns = columns.into_iter().map(|(name, array)| (name, array, true));
    let batch = RecordBatch::try_from_iter_with_nullable(columns)?;
    let mut writer = ArrowWriter::try_new(fs::File::create(path)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn strings(values: Vec<Option<&str>>) -> ArrayRef {
    Arc::new(StringArray::from(values))
}

fn users_table(name: &str) -> (Value, Vec<(&'static str, ArrayRef)>) {
    let table = json!({
        "name": name,
        "primary_key": "id",
        "create_time": "signup_ts",
        "columns": [
            {"name": "id", "dtype": "int64"},
            {"name": "name", "dtype": "string"},
            {"name": "score", "dtype": "float64"},
            {"name": "signup_ts", "dtype": "timestamp"},
        ],
    });
    let names = strings(vec![Some("ann"), Some("bob"), Some("cy"), Some("di")]);
    let scores = Float64Array::from(vec![Some(1.0), Some(1.5), Some(3.0), None]);
    let ids = Int64Array::from(vec![1, 2, 3, 4]);
    let signups = TimestampSecondArray::from(vec![1, 2, 3, 4]);
    let columns = vec![
        ("id", Arc::new(ids) as ArrayRef),
        ("name", names),
        ("score", Arc::new(scores)),
        ("signup_ts", Arc::new(signups)),
    ];
    (table, columns)
}

impl Fixture {
    fn new(tables: Vec<(Value, Vec<(&str, ArrayRef)>)>) -> Result<Self> {
        Self::with_options(tables, IngestOptions::default())
    }

    fn with_options(
        tables: Vec<(Value, Vec<(&str, ArrayRef)>)>,
        options: IngestOptions,
    ) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let mut specs = Vec::new();
        for (i, (mut table, columns)) in tables.into_iter().enumerate() {
            let source = dir.path().join(format!("table{i}.parquet"));
            write_parquet(&source, columns)?;
            table["source"] = json!({"type": "parquet", "paths": [source]});
            specs.push(table);
        }
        let config: GraphConfig = serde_json::from_value(json!({
            "dataset_name": "versions_fold",
            "num_shards": 2,
            "tables": specs,
        }))?;
        let index = dir.path().join("index");
        let output = index.to_str().expect("utf-8 path");
        let marker = Some("{}");
        ingest_with_stats_from_source(config, None, output, Dest::Local, options, None, marker)?;
        Ok(Self { dir, index })
    }

    fn users() -> Result<Self> {
        Self::new(vec![users_table("users")])
    }

    fn build(&self, table: &str, changes: &[Change]) -> Result<VersionsReport> {
        self.build_tables(&[(table, changes)])
    }

    fn build_tables(&self, tables: &[(&str, &[Change])]) -> Result<VersionsReport> {
        let mut spec = json!({"tables": {}});
        for &(table, changes) in tables {
            let path = self.dir.path().join(format!("{table}_audit.parquet"));
            write_parquet(&path, audit_columns(changes))?;
            spec["tables"][table] = json!({"audit_log": audit_log(&path)});
        }
        build_versions(&self.index, &HistorySpec::from_json(&spec.to_string())?)
    }

    fn build_shared(&self, logs: &[SharedLog]) -> Result<VersionsReport> {
        self.build_shared_with_ignore(logs, false)
    }

    fn build_shared_with_ignore(
        &self,
        logs: &[SharedLog],
        ignore_unknown_tables: bool,
    ) -> Result<VersionsReport> {
        let mut spec = json!({"tables": {}});
        for &(file, tables, rows) in logs {
            let path = self.dir.path().join(file);
            let changes: Vec<Change> = rows.iter().map(|row| row.1).collect();
            let mut columns = audit_columns(&changes);
            let names: DictionaryArray<Int32Type> = rows.iter().map(|row| row.0).collect();
            columns.push(("table_name", Arc::new(names)));
            write_parquet(&path, columns)?;
            let mut audit_log = audit_log(&path);
            audit_log["table"] = json!("table_name");
            if ignore_unknown_tables {
                audit_log["ignore_unknown_tables"] = json!(true);
            }
            for &table in tables {
                spec["tables"][table] = json!({"audit_log": audit_log});
            }
        }
        build_versions(&self.index, &HistorySpec::from_json(&spec.to_string())?)
    }

    fn refused(&self, table: &str, changes: &[Change]) -> Result<VersionsReport> {
        let error = self.build(table, changes).err();
        let error = error.ok_or_else(|| anyhow!("the history was accepted"))?;
        let report = error.downcast::<VersionsGateError>()?.0;
        assert_eq!(report.status, VersionsStatus::Refused);
        assert!(!self.index.join("versions").exists());
        Ok(report)
    }

    fn open(&self) -> Result<GraphIndexReader> {
        GraphIndexReader::open(&self.index.join("index_metadata.json"), &self.index)
    }
}

fn audit_columns(changes: &[Change]) -> Vec<(&'static str, ArrayRef)> {
    let keys = Int64Array::from_iter_values(changes.iter().map(|c| c.0));
    let names = strings(changes.iter().map(|c| Some(c.1)).collect());
    let at = TimestampMillisecondArray::from_iter_values(changes.iter().map(|c| c.4));
    vec![
        ("key", Arc::new(keys) as ArrayRef),
        ("column_name", names),
        ("old_value", strings(changes.iter().map(|c| c.2).collect())),
        ("new_value", strings(changes.iter().map(|c| c.3).collect())),
        ("changed_at", Arc::new(at)),
    ]
}

fn audit_log(path: &Path) -> Value {
    json!({
        "paths": [path],
        "key": "key",
        "column": "column_name",
        "old_value": "old_value",
        "new_value": "new_value",
        "changed_at": "changed_at",
    })
}

fn node(table: &TableReader, key: &str) -> Result<u64> {
    let node = table.node_id_from_pk(&table.parse_pk_key(key)?)?;
    node.ok_or_else(|| anyhow!("no node has key {key}"))
}

fn bytes_at(table: &TableReader, node: u64, tau: i64) -> Result<Vec<u8>> {
    let (shard, local) = table.shard_for_node(node).expect("node in a shard");
    let row = table.edges_for_node(node)?.node_data()?;
    let row = row.ok_or_else(|| anyhow!("node {node} has no row"))?;
    let Some(versions) = table.shard_versions(shard) else {
        return Ok(row.to_vec());
    };
    let version = versions.version_at(local, tau)?;
    let decoder = table.node_data_decoder().expect("rowpack rows");
    let mut out = Vec::new();
    let row = versions.row(decoder, local, version, row, &mut out)?;
    Ok(row.to_vec())
}

fn version_at(table: &TableReader, key: &str, tau: i64) -> Result<u32> {
    let id = node(table, key)?;
    let (shard, local) = table.shard_for_node(id).expect("node in a shard");
    let versions = table.shard_versions(shard);
    versions.map_or(Ok(0), |versions| versions.version_at(local, tau))
}

fn row_at(table: &TableReader, node: u64, tau: i64) -> Result<Value> {
    let decoder = table.node_data_decoder().expect("rowpack rows");
    decoder.decode_json(decoder.row_or_null(&bytes_at(table, node, tau)?))
}

fn record_files(root: &Path, dir: &Path, files: &ManifestAccumulator) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            record_files(root, &path, files)?;
        } else {
            let rel_path = path.strip_prefix(root)?.to_string_lossy();
            files.record(&rel_path.replace('\\', "/"), fs::metadata(&path)?.len());
        }
    }
    Ok(())
}

fn assert_manifest_lists_every_file(index: &Path) -> Result<()> {
    verify_snapshot_integrity(index)?;
    let stored = ManifestAccumulator::new();
    record_files(index, index, &stored)?;
    let mut files = stored.take();
    files.retain(|file| ![MANIFEST_FILENAME, SUCCESS_MARKER_FILENAME].contains(&&*file.rel_path));
    let listed: Manifest = serde_json::from_slice(&fs::read(index.join(MANIFEST_FILENAME))?)?;
    assert_eq!(listed, Manifest::new(files));
    Ok(())
}

fn counts(report: &VersionsReport) -> Vec<(&str, u64)> {
    let groups = report.refusals.iter();
    groups
        .map(|(reason, group)| (reason.as_str(), group.count))
        .collect()
}

#[test]
fn fold_builds_versions_in_time_order() -> Result<()> {
    let fx = Fixture::users()?;
    let report = fx.build(
        "users",
        &[
            (1, "score", Some("2.0"), Some("1.0"), T2 * 1000),
            (1, "score", Some("3.0"), Some("2.0"), T1 * 1000),
        ],
    )?;
    assert_eq!(report.status, VersionsStatus::Ok);
    let tables = serde_json::to_value(&report.tables)?;
    assert_eq!(tables, json!({"users": {"changes": 2, "nodes": 1}}));
    let reader = fx.open()?;
    let users = reader.table("users").expect("users table");
    assert_eq!(users.changed_columns(), ["score"]);
    let (one, two) = (node(&users, "1")?, node(&users, "2")?);
    let stored = users.edges_for_node(one)?.node_data()?.map(<[u8]>::to_vec);
    assert_eq!(Some(bytes_at(&users, one, i64::MAX)?), stored);
    let base = row_at(&users, one, i64::MAX)?;
    assert_eq!(base["score"], json!(1.0));
    let other = bytes_at(&users, two, i64::MIN)?;
    let scores = [
        (i64::MIN, 3.0),
        (T1 - 1, 3.0),
        (T1, 2.0),
        (T2 - 1, 2.0),
        (T2, 1.0),
        (i64::MAX, 1.0),
    ];
    for (tau, score) in scores {
        let mut want = base.clone();
        want["score"] = json!(score);
        assert_eq!(row_at(&users, one, tau)?, want, "tau {tau}");
        assert_eq!(bytes_at(&users, two, tau)?, other, "tau {tau}");
    }
    Ok(())
}

#[test]
fn fold_merges_changes_in_one_tick() -> Result<()> {
    let fx = Fixture::users()?;
    fx.build(
        "users",
        &[
            (3, "score", Some("3.5"), Some("3.0"), 100_600),
            (3, "name", Some("cyd"), Some("cy"), 100_200),
            (3, "score", Some("3.75"), Some("3.5"), 100_300),
        ],
    )?;
    let reader = fx.open()?;
    let users = reader.table("users").expect("users table");
    let three = node(&users, "3")?;
    let (shard, local) = users.shard_for_node(three).expect("node in a shard");
    let versions = users.shard_versions(shard).expect("shard versions");
    assert_eq!(versions.version_at(local, 100)?, 1);
    assert_eq!(versions.version_at(local, 101)?, 0);
    assert_eq!(versions.version_at(local, i64::MAX)?, 0);
    let mut want = row_at(&users, three, 101)?;
    want["name"] = json!("cyd");
    want["score"] = json!(3.75);
    assert_eq!(row_at(&users, three, 100)?, want);
    Ok(())
}

#[test]
fn fold_writes_only_previous_values_of_changed_columns() -> Result<()> {
    let fx = Fixture::users()?;
    let rescored = [(2, "score", Some("2.5"), Some("1.5"), T1 * 1000)];
    fx.build("users", &rescored)?;
    let reader = fx.open()?;
    let users = reader.table("users").expect("users table");
    let decoder = users.node_data_decoder().expect("rowpack rows");
    let two = node(&users, "2")?;
    let (shard, _) = users.shard_for_node(two).expect("node in a shard");
    let encoder = RowPackEncoder::new(decoder.context().clone())?;
    let mut scratch = RowPackScratch::new(decoder.context());
    let values = [
        ValueRef::Null,
        ValueRef::Null,
        ValueRef::Float64(2.5),
        ValueRef::Null,
    ];
    let mut old = Vec::new();
    encoder.encode_row_into(&values, &mut old, &mut scratch)?;
    let mut cells = Vec::new();
    decoder.row_cells(&old, &[2], &mut cells)?;
    let mut want = vec![1];
    want.extend(T1.to_le_bytes());
    want.extend([1, 2, 1]);
    decoder.write_cells(2, &cells, &mut want)?;
    let path = format!("versions/users/shard-{shard:05}/versions.bin");
    assert_eq!(fs::read(fx.index.join(path))?, want);
    Ok(())
}

#[test]
fn fold_drops_changes_that_keep_the_value() -> Result<()> {
    let fx = Fixture::with_options(vec![accounts_table("accounts")], stats_options())?;
    let versioned = |fx: &Fixture| -> Result<(u64, u32, u32)> {
        let manifest = read_json(&fx.index.join("versions/manifest.json"))?;
        let shards = manifest["tables"]["accounts"]["shards"].as_array().cloned();
        let shards = shards.ok_or_else(|| anyhow!("the manifest lists no shards"))?;
        let nodes = shards.iter().map(|shard| &shard["versioned_nodes"]);
        let nodes = nodes.filter_map(Value::as_u64);
        let reader = fx.open()?;
        let accounts = reader.table("accounts").expect("accounts table");
        let one = version_at(&accounts, "1", i64::MIN)?;
        Ok((nodes.sum(), one, version_at(&accounts, "2", i64::MIN)?))
    };
    let report = fx.build(
        "accounts",
        &[
            (1, "tier", Some("gold"), Some("gold"), T1 * 1000),
            (2, "tier", Some("bronze"), Some("gold"), T1 * 1000),
        ],
    )?;
    let tables = serde_json::to_value(&report.tables)?;
    assert_eq!(tables, json!({"accounts": {"changes": 2, "nodes": 2}}));
    assert_eq!(versioned(&fx)?, (1, 0, 1));
    let vocab = read_json(&fx.index.join("versions/vocab.json"))?;
    let counts = json!([["bronze", 1], ["gold", 1]]);
    assert_eq!(vocab["accounts"]["tier"]["counts"], counts);
    fx.build(
        "accounts",
        &[
            (1, "score", Some("1.0"), Some("1.00"), T1 * 1000),
            (2, "tier", Some("bronze"), Some("gold"), T1 * 1000),
        ],
    )?;
    assert_eq!(versioned(&fx)?, (1, 0, 1));
    fx.build(
        "accounts",
        &[
            (1, "tier", Some("gold"), Some("gold"), T1 * 1000),
            (1, "score", Some("9.0"), Some("1.0"), T2 * 1000),
            (3, "score", Some("9.0"), Some("3.0"), T1 * 1000),
            (3, "tier", Some("silver"), Some("silver"), T2 * 1000),
        ],
    )?;
    let manifest = read_json(&fx.index.join("versions/manifest.json"))?;
    let shards = manifest["tables"]["accounts"]["shards"].as_array();
    let shards = shards.ok_or_else(|| anyhow!("the manifest lists no shards"))?;
    let versions = shards.iter().map(|shard| &shard["versions"]);
    assert_eq!(versions.filter_map(Value::as_u64).sum::<u64>(), 2);
    let reader = fx.open()?;
    let accounts = reader.table("accounts").expect("accounts table");
    for (key, wants) in [("1", [1, 1, 0]), ("3", [1, 0, 0])] {
        for (tau, want) in [T1 - 1, T1, T2].into_iter().zip(wants) {
            assert_eq!(version_at(&accounts, key, tau)?, want, "{key} at {tau}");
        }
    }
    Ok(())
}

#[test]
fn fold_compares_typed_old_and_last_values() -> Result<()> {
    let fx = Fixture::users()?;
    fx.build(
        "users",
        &[
            (2, "score", Some("3.0"), Some("2.50"), T1 * 1000),
            (2, "score", Some("2.5"), Some("1.50"), T2 * 1000),
            (3, "name", None, Some("cy"), T1 * 1000),
            (4, "score", Some("4.5"), None, T1 * 1000),
        ],
    )?;
    let reader = fx.open()?;
    let users = reader.table("users").expect("users table");
    let (two, three, four) = (node(&users, "2")?, node(&users, "3")?, node(&users, "4")?);
    assert_eq!(row_at(&users, two, T1 - 1)?["score"], json!(3.0));
    assert_eq!(row_at(&users, two, T1)?["score"], json!(2.5));
    assert_eq!(row_at(&users, two, T2)?["score"], json!(1.5));
    assert_eq!(row_at(&users, three, T1 - 1)?["name"], Value::Null);
    assert_eq!(row_at(&users, three, T1)?["name"], json!("cy"));
    assert_eq!(row_at(&users, four, T1 - 1)?["score"], json!(4.5));
    assert_eq!(row_at(&users, four, T1)?["score"], Value::Null);
    Ok(())
}

#[test]
fn fold_refuses_a_last_value_that_differs_from_the_stored_row() -> Result<()> {
    let fx = Fixture::users()?;
    let report = fx.refused(
        "users",
        &[
            (1, "score", Some("3.0"), Some("2.0"), T1 * 1000),
            (2, "name", Some("bobby"), Some("bob"), T1 * 1000),
            (1, "name", Some("anna"), Some("bob"), T1 * 1000),
        ],
    )?;
    assert_eq!(counts(&report), [(reasons::LAST_VALUE_MISMATCH, 1)]);
    let sample = &report.refusals[reasons::LAST_VALUE_MISMATCH].samples[0];
    let cell = (sample.column.as_deref(), sample.key.as_deref());
    assert_eq!(cell, (Some("score"), Some("1")));
    assert!(sample.detail.contains("1.0"), "{}", sample.detail);
    Ok(())
}

#[test]
fn fold_refuses_unparsable_values_once_per_node() -> Result<()> {
    let fx = Fixture::users()?;
    let report = fx.refused(
        "users",
        &[
            (1, "score", Some("1.0"), Some("abc"), T1 * 1000),
            (2, "score", Some("x"), Some("1.5"), T1 * 1000),
            (3, "name", Some("cyd"), Some("cy"), T1 * 1000),
            (2, "name", Some("bobby"), Some("bob"), T1 * 1000),
        ],
    )?;
    assert_eq!(counts(&report), [(reasons::UNPARSABLE, 2)]);
    let sample = &report.refusals[reasons::UNPARSABLE].samples[0];
    let cell = (sample.table.as_str(), sample.column.as_deref());
    assert_eq!(cell, ("users", Some("score")));
    assert_eq!(sample.key.as_deref(), Some("1"));
    assert_eq!(sample.changed_at.as_deref(), Some("1970-01-01T00:01:40Z"));
    Ok(())
}

#[test]
fn fold_refuses_old_values_that_differ_or_do_not_parse() -> Result<()> {
    let fx = Fixture::users()?;
    let long = "x".repeat(10_000);
    let report = fx.refused(
        "users",
        &[
            (1, "name", Some("ann"), Some(&long), T1 * 1000),
            (1, "name", Some("anna"), Some("ann"), T2 * 1000),
            (2, "name", Some("bob"), Some("bobby"), T1 * 1000),
            (2, "name", None, Some("bo"), T2 * 1000),
            (4, "score", Some("2.0"), Some("2.5"), T1 * 1000),
            (4, "score", Some("x"), None, T2 * 1000),
        ],
    )?;
    let want = [(reasons::UNPARSABLE, 1), (reasons::OLD_VALUE_MISMATCH, 2)];
    assert_eq!(counts(&report), want);
    let samples = &report.refusals[reasons::OLD_VALUE_MISMATCH].samples;
    assert!(samples.iter().all(|sample| sample.detail.len() < 200));
    Ok(())
}

#[test]
fn fold_names_the_value_before_the_change_in_old_value_refusals() -> Result<()> {
    let fx = Fixture::users()?;
    let report = fx.refused(
        "users",
        &[
            (1, "score", Some("2.0"), Some("3.0"), T1 * 1000),
            (1, "score", Some("4.0"), Some("1.0"), T2 * 1000),
            (2, "name", Some("bob"), Some("bobby"), T1 * 1000),
            (2, "name", None, Some("bob"), T2 * 1000),
        ],
    )?;
    let samples = &report.refusals[reasons::OLD_VALUE_MISMATCH].samples;
    for (key, before) in [("1", "3.0"), ("2", "bobby")] {
        let sample = samples.iter().find(|s| s.key.as_deref() == Some(key));
        let detail = &sample.expect("a sample for each node").detail;
        assert!(detail.contains(before), "{detail}");
    }
    Ok(())
}

#[test]
fn fold_refuses_values_outside_the_column_type() -> Result<()> {
    let mut config = vec![json!({"name": "id", "dtype": "int64"})];
    let ids = Int64Array::from(vec![1, 2, 3, 4, 5, 6, 7]);
    let mut sources = vec![("id", Arc::new(ids) as ArrayRef)];
    for name in ["int8", "int16", "u_int8", "u_int16"] {
        config.push(json!({"name": name, "dtype": name}));
        sources.push((name, strings(vec![Some("44"); 7])));
    }
    for (name, dtype, precision) in [("decimal", "decimal128", 4), ("wide", "decimal256", 40)] {
        config.push(json!({"name": name, "dtype": dtype, "precision": precision, "scale": 2}));
        sources.push((name, strings(vec![Some("12.34"); 7])));
    }
    let too_wide = format!("1{}.00", "0".repeat(38));
    let table = json!({"name": "items", "primary_key": "id", "columns": config});
    let fx = Fixture::new(vec![(table, sources)])?;
    let report = fx.refused(
        "items",
        &[
            (1, "int8", Some("44"), Some("300"), T1 * 1000),
            (2, "int16", Some("44"), Some("70000"), T1 * 1000),
            (3, "u_int8", Some("44"), Some("256"), T1 * 1000),
            (4, "u_int16", Some("44"), Some("65536"), T1 * 1000),
            (5, "decimal", Some("12.34"), Some("999.99"), T1 * 1000),
            (6, "int8", Some("300"), Some("44"), T1 * 1000),
            (7, "wide", Some("12.34"), Some(&too_wide), T1 * 1000),
        ],
    )?;
    assert_eq!(counts(&report), [(reasons::UNPARSABLE, 7)]);
    Ok(())
}

#[test]
fn fold_matches_and_encodes_native_values() -> Result<()> {
    let table = json!({
        "name": "items",
        "primary_key": "id",
        "columns": [
            {"name": "id", "dtype": "int64"},
            {"name": "seen", "dtype": "timestamp"},
            {"name": "day", "dtype": "date"},
            {"name": "vec", "dtype": "float64_array"},
            {"name": "seen_text", "dtype": "timestamp"},
        ],
    });
    let micros = |values: Vec<i64>| Arc::new(TimestampMicrosecondArray::from(values)) as ArrayRef;
    let vec = ListArray::from_iter_primitive::<Float64Type, _, _>(vec![Some([Some(0.1)]); 2]);
    let (instant, later) = ("2023-11-14T22:13:20.5Z", "2023-11-15T00:00:00.5Z");
    let (instant_us, later_us) = (1_700_000_000_500_000, 1_700_006_400_500_000);
    let columns = vec![
        ("id", Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef),
        ("seen", micros(vec![instant_us, later_us])),
        ("day", micros(vec![instant_us, later_us + 500_000])),
        ("vec", Arc::new(vec)),
        ("seen_text", strings(vec![Some(instant), Some(later)])),
    ];
    let fx = Fixture::new(vec![(table, columns)])?;
    let earlier = "2023-11-14T22:13:19Z";
    let report = fx.refused(
        "items",
        &[
            (2, "seen", Some(instant), Some(later), T1 * 1000),
            (2, "seen", Some(earlier), Some(later), T2 * 1000),
            (2, "vec", Some("[0.3]"), Some("[0.1]"), T1 * 1000),
            (2, "vec", Some("[0.2]"), Some("[0.1]"), T2 * 1000),
        ],
    )?;
    assert_eq!(counts(&report), [(reasons::OLD_VALUE_MISMATCH, 2)]);
    let next_day = "2023-11-15 00:00:01";
    fx.build(
        "items",
        &[
            (1, "seen", Some(later), Some(instant), T1 * 1000),
            (1, "day", Some(next_day), Some(instant), T1 * 1000),
            (1, "vec", Some("[0.2]"), Some("[0.1]"), T1 * 1000),
            (1, "seen_text", Some(later), Some(instant), T1 * 1000),
        ],
    )?;
    let reader = fx.open()?;
    let items = reader.table("items").expect("items table");
    let (one, two) = (node(&items, "1")?, node(&items, "2")?);
    assert_eq!(row_at(&items, one, T1)?["vec"], json!([0.1]));
    let (row, ingested) = (row_at(&items, one, T1 - 1)?, row_at(&items, two, T1)?);
    assert_eq!(row["vec"], json!([0.2]));
    for (column, native) in [("seen", "seen"), ("day", "day"), ("seen_text", "seen")] {
        assert_eq!(row[column], ingested[native], "{column}");
    }
    Ok(())
}

#[test]
fn fold_reads_values_that_match_only_through_the_text_cell() -> Result<()> {
    let table = json!({
        "name": "items",
        "primary_key": "id",
        "columns": [
            {"name": "id", "dtype": "int64"},
            {"name": "seen", "dtype": "timestamp"},
        ],
    });
    let stored = ["2023-11-14T22:13:19.5Z", "2023-11-14T22:13:20.5Z"];
    let columns = vec![
        ("id", Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef),
        ("seen", strings(stored.map(Some).to_vec())),
    ];
    let fx = Fixture::new(vec![(table, columns)])?;
    let (s19, s20) = ("2023-11-14T22:13:19Z", "2023-11-14T22:13:20Z");
    let (s21, s21_5) = ("2023-11-14T22:13:21Z", "2023-11-14T22:13:21.5Z");
    fx.build(
        "items",
        &[
            (1, "seen", Some(s20), Some(stored[0]), T1 * 1000),
            (2, "seen", Some(s19), Some(s21), T1 * 1000),
            (2, "seen", Some(s21_5), Some(stored[1]), T2 * 1000),
        ],
    )?;
    let reader = fx.open()?;
    let items = reader.table("items").expect("items table");
    let reads = [
        ("1", T1 - 1, "2023-11-14 22:13:20"),
        ("1", T1, "2023-11-14 22:13:19"),
        ("2", T1, "2023-11-14 22:13:21"),
    ];
    for (key, tau, seen) in reads {
        let row = row_at(&items, node(&items, key)?, tau)?;
        assert_eq!(row["seen"], json!(seen), "{key} at {tau}");
    }
    Ok(())
}

#[test]
fn fold_builds_two_tables_in_one_call() -> Result<()> {
    let fx = Fixture::new(vec![users_table("accounts"), users_table("users")])?;
    let renamed = [(1, "name", Some("anna"), Some("ann"), T1 * 1000)];
    let rescored = [(1, "score", Some("2.0"), Some("1.0"), T1 * 1000)];
    fx.build_tables(&[("accounts", &renamed), ("users", &rescored)])?;
    let vocab = read_json(&fx.index.join("versions/vocab.json"))?;
    assert_eq!(vocab["users"], Value::Null);
    let reader = fx.open()?;
    let accounts = reader.table("accounts").expect("accounts table");
    let users = reader.table("users").expect("users table");
    let (account, user) = (node(&accounts, "1")?, node(&users, "1")?);
    assert_eq!(account, user);
    assert_eq!(accounts.changed_columns(), ["name"]);
    assert_eq!(users.changed_columns(), ["score"]);
    let row = row_at(&accounts, account, T1 - 1)?;
    assert_eq!((&row["name"], &row["score"]), (&json!("anna"), &json!(1.0)));
    let row = row_at(&users, user, T1 - 1)?;
    assert_eq!((&row["name"], &row["score"]), (&json!("ann"), &json!(2.0)));
    Ok(())
}

#[test]
fn fold_routes_one_shared_audit_log_by_table() -> Result<()> {
    let (mut users, mut columns) = users_table("users");
    users["columns"].as_array_mut().expect("columns").swap(1, 2);
    columns.swap(1, 2);
    let fx = Fixture::new(vec![users_table("staff"), (users, columns)])?;
    let rows = [
        ("users", (1, "score", Some("2.0"), Some("1.0"), T1 * 1000)),
        ("orders", (1, "total", Some("5"), Some("6"), T1 * 1000)),
        ("staff", (1, "name", Some("anna"), Some("ann"), T1 * 1000)),
        ("staff", (2, "score", Some("2.5"), Some("1.5"), T2 * 1000)),
    ];
    // Default fails closed when an audit row names an unrecognized table ("orders").
    let err = fx
        .build_shared(&[("audit.parquet", &["staff", "users"], &rows)])
        .unwrap_err();
    let refused = err.downcast::<VersionsGateError>()?.0;
    assert_eq!(refused.status, VersionsStatus::Refused);
    assert!(refused.refusals.contains_key(reasons::UNKNOWN_TABLE_IN_AUDIT));
    assert_eq!(refused.refusals[reasons::UNKNOWN_TABLE_IN_AUDIT].count, 1);

    // Explicit opt-in skips unrecognized tables and counts them in skipped_rows.
    let report =
        fx.build_shared_with_ignore(&[("audit.parquet", &["staff", "users"], &rows)], true)?;
    let tables = serde_json::to_value(&report.tables)?;
    let want = json!({"staff": {"changes": 2, "nodes": 2}, "users": {"changes": 1, "nodes": 1}});
    assert_eq!(tables, want);
    assert_eq!(report.skipped_rows, 1);
    let manifest = read_json(&fx.index.join("versions/manifest.json"))?;
    let spec = &manifest["history_spec"]["tables"]["users"]["audit_log"];
    assert_eq!(spec["table"], json!("table_name"));
    let logs = [
        ("staff.parquet", &["staff"][..], &rows[2..]),
        ("users.parquet", &["users"], &rows[..1]),
    ];
    for build in [None, Some(&logs)] {
        if let Some(logs) = build {
            fx.build_shared(logs)?;
        }
        let reader = fx.open()?;
        let staff = reader.table("staff").expect("staff table");
        let users = reader.table("users").expect("users table");
        let row = row_at(&staff, node(&staff, "1")?, T1 - 1)?;
        assert_eq!((&row["name"], &row["score"]), (&json!("anna"), &json!(1.0)));
        let row = row_at(&users, node(&users, "1")?, T1 - 1)?;
        assert_eq!((&row["name"], &row["score"]), (&json!("ann"), &json!(2.0)));
    }
    Ok(())
}

#[test]
fn fold_reads_a_log_without_a_table_column_for_each_table() -> Result<()> {
    let fx = Fixture::new(vec![users_table("accounts"), users_table("users")])?;
    let path = fx.dir.path().join("audit.parquet");
    let renamed = [(1, "name", Some("anna"), Some("ann"), T1 * 1000)];
    write_parquet(&path, audit_columns(&renamed))?;
    let history = json!({"audit_log": audit_log(&path)});
    let spec = json!({"tables": {"accounts": history, "users": history}});
    build_versions(&fx.index, &HistorySpec::from_json(&spec.to_string())?)?;
    let reader = fx.open()?;
    for name in ["accounts", "users"] {
        let table = reader.table(name).expect("table");
        let row = row_at(&table, node(&table, "1")?, T1 - 1)?;
        assert_eq!(row["name"], json!("anna"), "{name}");
    }
    Ok(())
}

#[test]
fn fold_rerun_replaces_sidecar_and_its_manifest_entries() -> Result<()> {
    let fx = Fixture::users()?;
    let first = (1, "score", Some("2.0"), Some("1.0"), T2 * 1000);
    fx.build("users", &[first])?;
    let manifest_path = fx.index.join("versions").join("manifest.json");
    let manifest = fs::read(&manifest_path)?;
    let stale = (1, "score", Some("9.0"), Some("1.0"), T1 * 1000);
    let refusal = fx.build("users", &[first, stale]).err();
    assert!(refusal.is_some_and(|error| error.is::<VersionsGateError>()));
    assert_eq!(fs::read(&manifest_path)?, manifest);
    {
        let reader = fx.open()?;
        let users = reader.table("users").expect("users table");
        assert_eq!(row_at(&users, node(&users, "1")?, T1)?["score"], json!(2.0));
    }
    let mut rejected: Value = serde_json::from_slice(&manifest)?;
    rejected["base_index_build_id"] = json!("another build");
    fs::write(&manifest_path, serde_json::to_vec(&rejected)?)?;
    assert!(fx.open().is_err());
    let second = (1, "score", Some("3.0"), Some("2.0"), T1 * 1000);
    let third = (3, "name", Some("cyd"), Some("cy"), T2 * 1000);
    fx.build("users", &[first, second, third])?;
    assert_manifest_lists_every_file(&fx.index)?;
    let reader = fx.open()?;
    let users = reader.table("users").expect("users table");
    assert_eq!(users.changed_columns(), ["name", "score"]);
    let (one, three) = (node(&users, "1")?, node(&users, "3")?);
    assert_eq!(row_at(&users, one, T1 - 1)?["score"], json!(3.0));
    assert_eq!(row_at(&users, one, T1)?["score"], json!(2.0));
    assert_eq!(row_at(&users, one, T2)?["score"], json!(1.0));
    assert_eq!(row_at(&users, three, T2 - 1)?["name"], json!("cyd"));
    fs::remove_file(&manifest_path)?;
    assert!(matches!(
        verify_snapshot_integrity(&fx.index),
        Err(CorruptionError::ManifestMismatch { missing, .. }) if missing == ["versions/manifest.json"]
    ));
    Ok(())
}

#[test]
fn fold_refuses_row_over_max_len() -> Result<()> {
    let fx = Fixture::users()?;
    let long = "x".repeat(MAX_NODE_DATA_LEN);
    let report = fx.refused(
        "users",
        &[
            (1, "name", Some("ann"), Some("bo"), T1 * 1000),
            (1, "name", Some("bo"), Some(&long), T2 * 1000),
            (1, "name", Some(&long), Some("ann"), 300_000),
            (2, "name", Some(&long), Some("bob"), T1 * 1000),
        ],
    )?;
    assert_eq!(counts(&report), [(reasons::ROW_TOO_LONG, 2)]);
    let samples = &report.refusals[reasons::ROW_TOO_LONG].samples;
    let rows: Vec<_> = samples
        .iter()
        .map(|s| (s.changed_at.as_deref(), s.detail.split(" has ").next()))
        .collect();
    let expected = [
        (Some("1970-01-01T00:03:20Z"), Some("the row")),
        (Some("1970-01-01T00:01:40Z"), Some("the create-time row")),
    ];
    assert_eq!(rows, expected);
    Ok(())
}

#[test]
fn fold_counts_the_bool_section_in_the_row_length() -> Result<()> {
    let table = json!({
        "name": "flags",
        "primary_key": "id",
        "columns": [
            {"name": "id", "dtype": "int64"},
            {"name": "flag", "dtype": "bool"},
            {"name": "name", "dtype": "string"},
        ],
    });
    let columns = vec![
        ("id", Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef),
        (
            "flag",
            Arc::new(BooleanArray::from(vec![None, Some(false)])),
        ),
        ("name", strings(vec![Some("ann"), Some("bob")])),
    ];
    let fx = Fixture::new(vec![(table, columns)])?;
    let reader = fx.open()?;
    let flags = reader.table("flags").expect("flags table");
    let decoder = flags.node_data_decoder().expect("rowpack rows");
    let encoder = RowPackEncoder::new(decoder.context().clone())?;
    let mut scratch = RowPackScratch::new(decoder.context());
    let mut len = |text: &str| -> Result<usize> {
        let values = [
            ValueRef::Int64(1),
            ValueRef::Bool(true),
            ValueRef::String(text),
        ];
        let mut row = Vec::new();
        encoder.encode_row_into(&values, &mut row, &mut scratch)?;
        Ok(row.len())
    };
    let guess = MAX_NODE_DATA_LEN - 64;
    let long = "x".repeat(guess + MAX_NODE_DATA_LEN + 1 - len(&"x".repeat(guess))?);
    assert_eq!(len(&long)?, MAX_NODE_DATA_LEN + 1);
    let report = fx.refused(
        "flags",
        &[
            (1, "flag", Some("true"), None, T1 * 1000),
            (1, "name", Some(&long), Some("ann"), T1 * 1000),
        ],
    )?;
    assert_eq!(counts(&report), [(reasons::ROW_TOO_LONG, 1)]);
    let detail = &report.refusals[reasons::ROW_TOO_LONG].samples[0].detail;
    let want = format!("the create-time row has {} bytes", MAX_NODE_DATA_LEN + 1);
    assert_eq!(detail, &want);
    Ok(())
}

#[test]
fn fold_round_trips_every_logical_type() -> Result<()> {
    let uuids = [
        "6f1c2d3e-4a5b-4c6d-8e7f-8091a2b3c4d5",
        "00000000-0000-4000-8000-000000000001",
    ];
    let wide = ["0123456789abcdef", "fedcba9876543210"].map(|half| half.repeat(4));
    let columns = [
        ("int8", ["-5", "7"]),
        ("int16", ["-300", "300"]),
        ("int32", ["-70000", "70000"]),
        ("int64", ["-5000000000", "5000000000"]),
        ("u_int8", ["5", "250"]),
        ("u_int16", ["5", "60000"]),
        ("u_int32", ["5", "4000000000"]),
        ("u_int64", ["5", "10000000000000000000"]),
        ("float32", ["1.5", "-2.25"]),
        ("float64", ["0.1", "1e300"]),
        ("bool", ["true", "false"]),
        ("string", ["active", "active"]),
        ("bytes", ["ab", "xyz"]),
        ("uuid", uuids),
        ("uuid256", [wide[0].as_str(), wide[1].as_str()]),
        ("ip", ["10.0.0.1", "2001:db8::1"]),
        ("date", ["2022-01-08", "2023-05-23"]),
        ("timestamp", ["2020-09-13 12:26:40", "2023-11-14T22:13:20Z"]),
        ("ts_text", ["2020/09/13 12:26", "2023/11/14 22:13"]),
        ("ts_ms", ["1600000000000", "1700000000500"]),
        ("decimal128", ["12.34", "-0.50"]),
        ("decimal256", ["98765432109876543210.125", "-1.000"]),
        ("float32_array", ["[1.5, 2.5]", "[0.25]"]),
        ("float64_array", ["[1.5]", "[2.5, -0.5]"]),
        ("float16_array", ["[0.5, 1.5]", "[2.0]"]),
        ("int8_array", ["[1, -2]", "[3]"]),
        ("int16_array", ["[300]", "[-300, 1]"]),
        ("int32_array", ["[70000]", "[-1]"]),
        ("int64_array", ["[5000000000]", "[-7]"]),
        ("string_array", [r#"["a", "b"]"#, r#"["c"]"#]),
    ];
    let extra = json!({
        "ts_text": {"dtype": "timestamp", "timestamp_format": "%Y/%m/%d %H:%M"},
        "ts_ms": {"dtype": "timestamp", "timestamp_unit": "millis"},
        "decimal128": {"precision": 10, "scale": 2},
        "decimal256": {"precision": 40, "scale": 3},
    });
    let mut config = vec![json!({"name": "id", "dtype": "int64"})];
    let mut sources = vec![(
        "id",
        Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef,
    )];
    let mut changes: Vec<Change> = vec![
        (2, "string", Some("active"), Some("restricted"), T1 * 1000),
        (2, "string", Some("restricted"), Some("active"), T2 * 1000),
    ];
    for (name, [a, b]) in columns {
        let mut spec = json!({"name": name, "dtype": name});
        for (key, value) in extra[name].as_object().into_iter().flatten() {
            spec[key] = value.clone();
        }
        config.push(spec);
        sources.push((name, strings(vec![Some(a), Some(b), Some(b), Some(b)])));
        changes.push((1, name, Some(a), Some(b), T1 * 1000));
        changes.push((1, name, Some(b), Some(a), T2 * 1000));
    }
    let table = json!({"name": "items", "primary_key": "id", "columns": config});
    let fx = Fixture::new(vec![(table, sources)])?;
    fx.build("items", &changes)?;

    let reader = fx.open()?;
    let items = reader.table("items").expect("items table");
    let decoder = items.node_data_decoder().expect("rowpack rows");
    let string = &decoder.context().columns[12];
    assert_eq!(string.name, "string");
    let ColumnEncoding::String {
        encoding: StringEncoding::Dict { values },
    } = &string.encoding
    else {
        panic!("the string column has {:?}", string.encoding);
    };
    assert!(!values.contains(&b"restricted".to_vec()));
    let (one, two) = (node(&items, "1")?, node(&items, "2")?);
    let base_two = row_at(&items, two, T1 - 1)?;
    let mut want = base_two.clone();
    want["id"] = json!(1);
    assert_eq!(row_at(&items, one, T1)?, want);
    want = base_two;
    want["string"] = json!("restricted");
    assert_eq!(row_at(&items, two, T1)?, want);
    for node in [one, two] {
        assert_eq!(bytes_at(&items, node, T2)?, bytes_at(&items, node, T1 - 1)?);
    }
    Ok(())
}

const HISTORY: [Change; 12] = [
    (1, "score", Some("9.0"), Some("8.0"), T1 * 1000),
    (1, "score", Some("8.0"), Some("1.0"), T2 * 1000),
    (1, "tier", Some("bronze"), Some("gold"), T2 * 1000),
    (2, "tier", Some("bronze"), Some("platinum"), T1 * 1000),
    (2, "tier", Some("platinum"), Some("gold"), T2 * 1000),
    (3, "tier", Some("copper"), Some("steel"), 100_200),
    (3, "tier", Some("steel"), Some("silver"), 100_600),
    (4, "level", Some("07"), Some("2"), T1 * 1000),
    (4, "tier", Some("iron"), Some("silver"), T1 * 1000),
    (5, "tier", Some("zinc"), Some("gold"), T1 * 1000),
    (5, "tags", Some("z|w"), Some("x"), T1 * 1000),
    (6, "score", Some("4.0"), Some("2.5"), T1 * 1000),
];

fn accounts_table(name: &str) -> (Value, Vec<(&'static str, ArrayRef)>) {
    let table = json!({
        "name": name,
        "primary_key": "id",
        "create_time": "signup_ts",
        "data_version": "v1",
        "columns": [
            {"name": "id", "dtype": "int64"},
            {"name": "tier", "dtype": "string", "semantic_type": "categorical"},
            {"name": "level", "dtype": "int64", "semantic_type": "id"},
            {
                "name": "tags",
                "dtype": "string",
                "semantic_type": "multicategorical",
                "multicategorical_delimiter": "|",
            },
            {"name": "score", "dtype": "float64", "semantic_type": "numerical"},
            {"name": "signup_ts", "dtype": "timestamp"},
        ],
    });
    let tiers = ["gold", "gold", "silver", "silver", "gold", "silver"];
    let tags = ["x", "x|y", "y", "y", "x", "y"];
    let scores = Float64Array::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 2.5]);
    let ids = Int64Array::from(vec![1, 2, 3, 4, 5, 6]);
    let signups = TimestampSecondArray::from(vec![1, 2, 3, 4, 5, 6]);
    let columns = vec![
        ("id", Arc::new(ids) as ArrayRef),
        ("tier", strings(tiers.map(Some).to_vec())),
        ("level", Arc::new(Int64Array::from(vec![1, 1, 2, 2, 3, 3]))),
        ("tags", strings(tags.map(Some).to_vec())),
        ("score", Arc::new(scores)),
        ("signup_ts", Arc::new(signups)),
    ];
    (table, columns)
}

fn read_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn stats_options() -> IngestOptions {
    IngestOptions {
        col_stats: true,
        cat_count_strategy: CategoryCountStrategy::Hybrid,
        ..IngestOptions::default()
    }
}

#[test]
fn fold_adds_replaced_values_to_col_stats() -> Result<()> {
    let fx = Fixture::with_options(vec![accounts_table("accounts")], stats_options())?;
    let root = fx.index.join("col_stats.json");
    let full_path = fx.index.join("kumo_col_stats/col_stats_full/accounts.json");
    let before = fs::read(&root)?;
    let mismatch = [(2, "tier", Some("bronze"), Some("silver"), T1 * 1000)];
    assert!(fx.build("accounts", &mismatch).is_err());
    assert_eq!(fs::read(&root)?, before);
    fx.build("accounts", &HISTORY)?;
    let stats = &read_json(&root)?["accounts"];
    let tier = json!([
        ["gold", 3],
        ["silver", 3],
        ["bronze", 2],
        ["copper", 1],
        ["iron", 1],
        ["platinum", 1],
        ["zinc", 1]
    ]);
    assert_eq!(stats["tier"]["category_counts"], tier);
    let level = json!([[1, 2], [2, 2], [3, 2], [7, 1]]);
    assert_eq!(stats["level"]["category_counts"], level);
    let tags = json!([["y", 4], ["x", 3], ["w", 1], ["z", 1]]);
    assert_eq!(stats["tags"]["category_counts"], tags);
    let full = read_json(&full_path)?;
    let min = read_json(&fx.index.join("kumo_col_stats/col_stats_min/accounts.json"))?;
    let keys = [
        "tier__kumo.categorical__CATEGORY_COUNTS__False",
        "tier__kumo.categorical__NUM_UNIQUE__False",
        "tier__kumo.categorical__UNIQUE_FRACTION__False",
        "level__kumo.ID__CATEGORY_COUNTS__False",
        "tags__kumo.multicategorical__MULTI_CATEGORY_COUNTS__False",
    ];
    let want = [tier.clone(), json!(6), json!(1.0), level, tags];
    assert_eq!(keys.map(|key| full[key]["value"].clone()), want);
    assert_eq!(min[keys[0]]["value"], tier);
    let vocab = read_json(&fx.index.join("versions/vocab.json"))?;
    let replaced = json!([
        ["bronze", 2],
        ["copper", 1],
        ["iron", 1],
        ["platinum", 1],
        ["zinc", 1]
    ]);
    assert_eq!(vocab["accounts"]["tier"]["counts"], replaced);
    assert_eq!(vocab["accounts"]["level"]["counts"], json!([["7", 1]]));
    assert_manifest_lists_every_file(&fx.index)?;
    let (root_bytes, full_bytes) = (fs::read(&root)?, fs::read(&full_path)?);
    fx.build("accounts", &HISTORY)?;
    assert_eq!(fs::read(&root)?, root_bytes);
    assert_eq!(fs::read(&full_path)?, full_bytes);
    Ok(())
}

#[test]
fn fold_adds_replaced_values_to_existing_cutoff_col_stats() -> Result<()> {
    let request: CutoffColStatsRequest = serde_json::from_value(json!({
        "cutoffs": [3, null],
        "dirs": ["early", "all"],
        "columns": {"accounts": {"tier": ["categorical"]}},
    }))?;
    let options = IngestOptions {
        cutoff_col_stats: Some(request),
        ..IngestOptions::default()
    };
    let tables = vec![accounts_table("accounts"), accounts_table("staff")];
    let fx = Fixture::with_options(tables, options)?;
    let col_stats = fx.index.join("col_stats");
    let path = |dir: &str| col_stats.join(format!("{dir}/accounts.col_stats.json"));
    let staff = [(1, "tier", Some("nickel"), Some("gold"), T1 * 1000)];
    fx.build_tables(&[("accounts", &HISTORY[..]), ("staff", &staff)])?;
    let (early, all) = (read_json(&path("early"))?, read_json(&path("all"))?);
    let early_tier = json!([
        ["bronze", 2],
        ["gold", 2],
        ["copper", 1],
        ["iron", 1],
        ["platinum", 1],
        ["silver", 1],
        ["zinc", 1]
    ]);
    assert_eq!(early["accounts"]["tier"]["category_counts"], early_tier);
    let all_tier = json!([
        ["gold", 3],
        ["silver", 3],
        ["bronze", 2],
        ["copper", 1],
        ["iron", 1],
        ["platinum", 1],
        ["zinc", 1]
    ]);
    assert_eq!(all["accounts"]["tier"]["category_counts"], all_tier);
    let vocab = read_json(&fx.index.join("versions/vocab.json"))?;
    assert_eq!(vocab["staff"]["tier"]["counts"], json!([["nickel", 1]]));
    assert_manifest_lists_every_file(&fx.index)?;
    Ok(())
}

#[test]
fn fold_counts_replaced_values_across_the_chunks_of_a_shard() -> Result<()> {
    let nodes = 2_100;
    let table = json!({
        "name": "accounts",
        "primary_key": "id",
        "create_time": "signup_ts",
        "columns": [
            {"name": "id", "dtype": "int64"},
            {"name": "tier", "dtype": "string", "semantic_type": "categorical"},
            {"name": "signup_ts", "dtype": "timestamp"},
        ],
    });
    let ids = Int64Array::from_iter_values(1..=nodes);
    let signups = TimestampSecondArray::from(vec![1; nodes as usize]);
    let columns = vec![
        ("id", Arc::new(ids) as ArrayRef),
        ("tier", strings(vec![Some("gold"); nodes as usize])),
        ("signup_ts", Arc::new(signups)),
    ];
    let fx = Fixture::with_options(vec![(table, columns)], stats_options())?;
    let changes: Vec<Change> = (1..=nodes)
        .map(|id| (id, "tier", Some("bronze"), Some("gold"), T1 * 1000))
        .collect();
    fx.build("accounts", &changes)?;
    let stats = read_json(&fx.index.join("col_stats.json"))?;
    let tier = json!([["bronze", nodes], ["gold", nodes]]);
    assert_eq!(stats["accounts"]["tier"]["category_counts"], tier);
    let reader = fx.open()?;
    let accounts = reader.table("accounts").expect("accounts table");
    for id in 1..=nodes {
        let row = row_at(&accounts, node(&accounts, &id.to_string())?, T1 - 1)?;
        assert_eq!(row["tier"], json!("bronze"), "node {id}");
    }
    Ok(())
}

#[test]
fn fold_writes_fail_closed_v2_metadata_and_refuses_missing_sidecar() -> Result<()> {
    let fx = Fixture::new(vec![users_table("users")])?;
    let changes = [(1, "name", Some("anna"), Some("ann"), T1 * 1000)];
    fx.build("users", &changes)?;

    // Old readers parsing index_metadata.json directly as DatasetMetadata must fail closed.
    let raw_stub = fs::read(fx.index.join("index_metadata.json"))?;
    assert!(serde_json::from_slice::<diskgraph_core::metadata::DatasetMetadata>(&raw_stub).is_err());
    let stub: Value = serde_json::from_slice(&raw_stub)?;
    assert_eq!(stub["format_version"], json!(2));
    assert_eq!(stub["required_features"], json!(["versions/v2"]));

    // Full v2 metadata exists and is listed in _MANIFEST.json.
    let v2 = read_json(&fx.index.join("index_metadata.v2.json"))?;
    assert_eq!(v2["required_features"], json!(["versions/v2"]));
    assert_manifest_lists_every_file(&fx.index)?;

    // Removing versions/manifest.json must fail closed instead of silently serving latest values.
    fs::remove_file(fx.index.join("versions/manifest.json"))?;
    let err = fx.open().err().expect("missing versions manifest must fail closed");
    assert!(err.to_string().contains("versions/v2"), "{err:#}");
    Ok(())
}

#[test]
fn pending_versions_marker_refuses_open_until_build_completes() -> Result<()> {
    let fx = Fixture::new(vec![users_table("users")])?;
    mark_index_pending_versions(&fx.index)?;
    let err = fx.open().err().expect("pending versions index must refuse open");
    assert!(err.to_string().contains("versions/v2"), "{err:#}");

    // build_versions can still complete the pending index without re-ingesting.
    let changes = [(1, "name", Some("anna"), Some("ann"), T1 * 1000)];
    fx.build("users", &changes)?;
    let reader = fx.open()?;
    let users = reader.table("users").expect("users table");
    let row = row_at(&users, node(&users, "1")?, T1 - 1)?;
    assert_eq!(row["name"], json!("anna"));
    Ok(())
}

#[test]
fn fold_supports_unified_top_level_audit_log() -> Result<()> {
    let fx = Fixture::new(vec![users_table("staff"), users_table("users")])?;
    let rows = [
        ("users", (1, "score", Some("2.0"), Some("1.0"), T1 * 1000)),
        ("orders", (1, "total", Some("5"), Some("6"), T1 * 1000)),
        ("staff", (1, "name", Some("anna"), Some("ann"), T1 * 1000)),
    ];
    let path = fx.dir.path().join("unified.parquet");
    let changes: Vec<Change> = rows.iter().map(|r| r.1).collect();
    let mut columns = audit_columns(&changes);
    let names: DictionaryArray<Int32Type> = rows.iter().map(|r| r.0).collect();
    columns.push(("tbl", Arc::new(names)));
    write_parquet(&path, columns)?;

    let make_spec = |ignore: bool| {
        json!({
            "audit_log": {
                "paths": [path.to_str().unwrap()],
                "table_column": "tbl",
                "key": "key",
                "column": "column_name",
                "old_value": "old_value",
                "new_value": "new_value",
                "changed_at": "changed_at",
                "ignore_unknown_tables": ignore,
            }
        })
        .to_string()
    };

    let err = build_versions(&fx.index, &HistorySpec::from_json(&make_spec(false))?).unwrap_err();
    let refused = err.downcast::<VersionsGateError>()?.0;
    assert!(refused.refusals.contains_key(reasons::UNKNOWN_TABLE_IN_AUDIT));

    let report = build_versions(&fx.index, &HistorySpec::from_json(&make_spec(true))?)?;
    assert_eq!(report.skipped_rows, 1);
    let reader = fx.open()?;
    let staff = reader.table("staff").expect("staff");
    let users = reader.table("users").expect("users");
    assert_eq!(row_at(&staff, node(&staff, "1")?, T1 - 1)?["name"], json!("anna"));
    assert_eq!(row_at(&users, node(&users, "1")?, T1 - 1)?["score"], json!(2.0));
    Ok(())
}

#[test]
fn fold_enforces_default_max_versions_per_node_and_allows_override() -> Result<()> {
    let fx = Fixture::new(vec![users_table("users")])?;
    // 51 distinct change ticks on node 1 ending at stored value "ann".
    type Change = (i64, &'static str, Option<String>, Option<String>, i64);
    let mut changes: Vec<Change> = Vec::new();
    for i in 0..51usize {
        let old = format!("v{i}");
        let new = if i == 50 {
            "ann".to_string()
        } else {
            format!("v{}", i + 1)
        };
        changes.push((1, "name", Some(old), Some(new), (T1 + i as i64) * 1000));
    }
    let path = fx.dir.path().join("many.parquet");
    let keys = Int64Array::from_iter_values(changes.iter().map(|c| c.0));
    let cols = strings(changes.iter().map(|c| Some(c.1)).collect());
    let olds = strings(changes.iter().map(|c| c.2.as_deref()).collect());
    let news = strings(changes.iter().map(|c| c.3.as_deref()).collect());
    let times = TimestampMillisecondArray::from_iter_values(changes.iter().map(|c| c.4));
    write_parquet(
        &path,
        vec![
            ("key", Arc::new(keys) as ArrayRef),
            ("column_name", cols),
            ("old_value", olds),
            ("new_value", news),
            ("changed_at", Arc::new(times)),
        ],
    )?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"audit_log": audit_log(&path)}}}).to_string(),
    )?;

    // Default cap (50) refuses 51 versions.
    let err = build_versions(&fx.index, &spec).unwrap_err();
    let refused = err.downcast::<VersionsGateError>()?.0;
    assert_eq!(refused.status, VersionsStatus::Refused);
    assert!(refused.refusals.contains_key(reasons::TOO_MANY_VERSIONS_PER_NODE));

    // Explicit override (None or Some(60)) succeeds.
    let opts = VersionsOptions {
        max_versions_per_node: None,
        ..Default::default()
    };
    let report = build_versions_with_options(&fx.index, &spec, &opts)?;
    assert_eq!(report.status, VersionsStatus::Ok);
    let reader = fx.open()?;
    let users = reader.table("users").expect("users");
    assert_eq!(row_at(&users, node(&users, "1")?, T1 - 1)?["name"], json!("v0"));
    assert_eq!(row_at(&users, node(&users, "1")?, T1 + 25)?["name"], json!("v26"));
    Ok(())
}
