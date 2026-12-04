// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use arrow_array::types::Float64Type;
use arrow_array::{
    ArrayRef, Float64Array, Int64Array, ListArray, RecordBatch, StringArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampSecondArray,
};
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_ingest::consts::MAX_NODE_DATA_LEN;
use diskgraph_ingest::graph_config::GraphConfig;
use diskgraph_ingest::snapshot_mirror::{
    verify_snapshot_integrity, CorruptionError, Manifest, ManifestAccumulator, MANIFEST_FILENAME,
};
use diskgraph_ingest::success_marker::SUCCESS_MARKER_FILENAME;
use diskgraph_ingest::versions::{
    build_versions, reasons, HistorySpec, VersionsGateError, VersionsReport, VersionsStatus,
};
use diskgraph_ingest::{ingest_with_stats_from_source, Dest, IngestOptions};
use diskgraph_rowpack::{ColumnEncoding, StringEncoding};
use parquet::arrow::ArrowWriter;
use serde_json::{json, Value};
use tempfile::TempDir;

const T1: i64 = 100;
const T2: i64 = 200;

type Change<'a> = (i64, &'a str, Option<&'a str>, Option<&'a str>, i64);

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
        let options = IngestOptions::default();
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
            let keys = Int64Array::from_iter_values(changes.iter().map(|c| c.0));
            let names = strings(changes.iter().map(|c| Some(c.1)).collect());
            let old = strings(changes.iter().map(|c| c.2).collect());
            let new = strings(changes.iter().map(|c| c.3).collect());
            let at = TimestampMillisecondArray::from_iter_values(changes.iter().map(|c| c.4));
            let columns = vec![
                ("key", Arc::new(keys) as ArrayRef),
                ("column_name", names),
                ("old_value", old),
                ("new_value", new),
                ("changed_at", Arc::new(at)),
            ];
            write_parquet(&path, columns)?;
            let audit_log = json!({
                "paths": [path],
                "key": "key",
                "column": "column_name",
                "old_value": "old_value",
                "new_value": "new_value",
                "changed_at": "changed_at",
            });
            spec["tables"][table] = json!({"audit_log": audit_log});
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

fn node(table: &TableReader, key: &str) -> Result<u64> {
    let node = table.node_id_from_pk(&table.parse_pk_key(key)?)?;
    node.ok_or_else(|| anyhow!("no node has key {key}"))
}

fn bytes_at(table: &TableReader, node: u64, tau: i64) -> Result<Vec<u8>> {
    let (shard, local) = table.shard_for_node(node).expect("node in a shard");
    if let Some(versions) = table.shard_versions(shard) {
        let version = versions.version_at(local, tau)?;
        if version > 0 {
            return Ok(versions.row(local, version)?.to_vec());
        }
    }
    let row = table.edges_for_node(node)?.node_data()?;
    row.map(<[u8]>::to_vec)
        .ok_or_else(|| anyhow!("node {node} has no row"))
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
            (1, "score", Some("2.0"), Some("3.0"), T2 * 1000),
            (1, "score", Some("1.0"), Some("2.0"), T1 * 1000),
        ],
    )?;
    assert_eq!(report.status, VersionsStatus::Ok);
    let tables = serde_json::to_value(&report.tables)?;
    assert_eq!(tables, json!({"users": {"changes": 2, "nodes": 1}}));
    let reader = fx.open()?;
    let users = reader.table("users").expect("users table");
    assert_eq!(users.changed_columns(), ["score"]);
    let (one, two) = (node(&users, "1")?, node(&users, "2")?);
    let base = row_at(&users, one, i64::MIN)?;
    assert_eq!(base["score"], json!(1.0));
    let other = bytes_at(&users, two, i64::MIN)?;
    let scores = [
        (T1 - 1, 1.0),
        (T1, 2.0),
        (T2 - 1, 2.0),
        (T2, 3.0),
        (i64::MAX, 3.0),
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
            (3, "score", Some("3.5"), Some("3.75"), 100_600),
            (3, "name", Some("cy"), Some("cyd"), 100_200),
            (3, "score", Some("3.0"), Some("3.5"), 100_300),
        ],
    )?;
    let reader = fx.open()?;
    let users = reader.table("users").expect("users table");
    let three = node(&users, "3")?;
    let (shard, local) = users.shard_for_node(three).expect("node in a shard");
    let versions = users.shard_versions(shard).expect("shard versions");
    assert_eq!(versions.version_at(local, 100)?, 0);
    assert_eq!(versions.version_at(local, 101)?, 1);
    assert_eq!(versions.version_at(local, i64::MAX)?, 1);
    let mut want = row_at(&users, three, 100)?;
    want["name"] = json!("cyd");
    want["score"] = json!(3.75);
    assert_eq!(row_at(&users, three, 101)?, want);
    Ok(())
}

#[test]
fn fold_typed_old_value_comparison() -> Result<()> {
    let fx = Fixture::users()?;
    fx.build(
        "users",
        &[
            (2, "score", Some("1.50"), Some("2.5"), T1 * 1000),
            (3, "name", Some("cy"), None, T1 * 1000),
            (4, "score", None, Some("4.5"), T1 * 1000),
        ],
    )?;
    let reader = fx.open()?;
    let users = reader.table("users").expect("users table");
    let (two, three, four) = (node(&users, "2")?, node(&users, "3")?, node(&users, "4")?);
    assert_eq!(row_at(&users, two, T1 - 1)?["score"], json!(1.5));
    assert_eq!(row_at(&users, two, T1)?["score"], json!(2.5));
    assert_eq!(row_at(&users, three, T1 - 1)?["name"], json!("cy"));
    assert_eq!(row_at(&users, three, T1)?["name"], Value::Null);
    assert_eq!(row_at(&users, four, T1 - 1)?["score"], Value::Null);
    assert_eq!(row_at(&users, four, T1)?["score"], json!(4.5));
    Ok(())
}

#[test]
fn fold_refuses_unparsable_new_value() -> Result<()> {
    let fx = Fixture::users()?;
    let report = fx.refused(
        "users",
        &[
            (1, "score", Some("1.0"), Some("abc"), T1 * 1000),
            (2, "score", Some("x"), Some("2.0"), T1 * 1000),
            (3, "name", Some("cy"), Some("cyd"), T1 * 1000),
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
fn fold_refuses_old_value_mismatch() -> Result<()> {
    let fx = Fixture::users()?;
    let long = "x".repeat(10_000);
    let report = fx.refused(
        "users",
        &[
            (1, "name", Some("ann"), Some(&long), T1 * 1000),
            (1, "name", Some("ann"), Some("z"), T2 * 1000),
            (2, "name", None, Some("bobby"), T1 * 1000),
        ],
    )?;
    assert_eq!(counts(&report), [(reasons::OLD_VALUE_MISMATCH, 2)]);
    let samples = &report.refusals[reasons::OLD_VALUE_MISMATCH].samples;
    assert!(samples.iter().all(|sample| sample.detail.len() < 200));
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
            (6, "int8", Some("300"), Some("45"), T1 * 1000),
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
            (2, "seen", Some(earlier), None, T1 * 1000),
            (2, "vec", Some("[0.2]"), None, T1 * 1000),
        ],
    )?;
    assert_eq!(counts(&report), [(reasons::OLD_VALUE_MISMATCH, 2)]);
    let next_day = "2023-11-15 00:00:01";
    fx.build(
        "items",
        &[
            (1, "seen", Some(instant), Some(later), T1 * 1000),
            (1, "day", Some(instant), Some(next_day), T1 * 1000),
            (1, "vec", Some("[0.1]"), Some("[0.2]"), T1 * 1000),
            (1, "seen_text", Some(instant), Some(later), T1 * 1000),
        ],
    )?;
    let reader = fx.open()?;
    let items = reader.table("items").expect("items table");
    let (one, two) = (node(&items, "1")?, node(&items, "2")?);
    assert_eq!(row_at(&items, one, T1 - 1)?["vec"], json!([0.1]));
    let (row, ingested) = (row_at(&items, one, T1)?, row_at(&items, two, T1)?);
    assert_eq!(row["vec"], json!([0.2]));
    for (column, native) in [("seen", "seen"), ("day", "day"), ("seen_text", "seen")] {
        assert_eq!(row[column], ingested[native], "{column}");
    }
    Ok(())
}

#[test]
fn fold_builds_two_tables_in_one_call() -> Result<()> {
    let fx = Fixture::new(vec![users_table("accounts"), users_table("users")])?;
    let renamed = [(1, "name", Some("ann"), Some("anna"), T1 * 1000)];
    let rescored = [(1, "score", Some("1.0"), Some("2.0"), T1 * 1000)];
    fx.build_tables(&[("accounts", &renamed), ("users", &rescored)])?;
    let reader = fx.open()?;
    let accounts = reader.table("accounts").expect("accounts table");
    let users = reader.table("users").expect("users table");
    let (account, user) = (node(&accounts, "1")?, node(&users, "1")?);
    assert_eq!(account, user);
    assert_eq!(accounts.changed_columns(), ["name"]);
    assert_eq!(users.changed_columns(), ["score"]);
    let row = row_at(&accounts, account, T1)?;
    assert_eq!((&row["name"], &row["score"]), (&json!("anna"), &json!(1.0)));
    let row = row_at(&users, user, T1)?;
    assert_eq!((&row["name"], &row["score"]), (&json!("ann"), &json!(2.0)));
    Ok(())
}

#[test]
fn fold_rerun_replaces_sidecar_and_its_manifest_entries() -> Result<()> {
    let fx = Fixture::users()?;
    let first = (1, "score", Some("1.0"), Some("2.0"), T1 * 1000);
    fx.build("users", &[first])?;
    let manifest_path = fx.index.join("versions").join("manifest.json");
    let manifest = fs::read(&manifest_path)?;
    let stale = (1, "score", Some("9.0"), Some("3.0"), T2 * 1000);
    let refusal = fx.build("users", &[first, stale]).err();
    assert!(refusal.is_some_and(|error| error.is::<VersionsGateError>()));
    assert_eq!(fs::read(&manifest_path)?, manifest);
    {
        let reader = fx.open()?;
        let users = reader.table("users").expect("users table");
        assert_eq!(row_at(&users, node(&users, "1")?, T2)?["score"], json!(2.0));
    }
    let mut rejected: Value = serde_json::from_slice(&manifest)?;
    rejected["base_index_build_id"] = json!("another build");
    fs::write(&manifest_path, serde_json::to_vec(&rejected)?)?;
    assert!(fx.open().is_err());
    let second = (1, "score", Some("2.0"), Some("3.0"), T2 * 1000);
    let third = (3, "name", Some("cy"), Some("cyd"), T2 * 1000);
    fx.build("users", &[first, second, third])?;
    assert_manifest_lists_every_file(&fx.index)?;
    let reader = fx.open()?;
    let users = reader.table("users").expect("users table");
    assert_eq!(users.changed_columns(), ["name", "score"]);
    let (one, three) = (node(&users, "1")?, node(&users, "3")?);
    assert_eq!(row_at(&users, one, T1)?["score"], json!(2.0));
    assert_eq!(row_at(&users, one, T2)?["score"], json!(3.0));
    assert_eq!(row_at(&users, three, T2)?["name"], json!("cyd"));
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
    let report = fx.refused("users", &[(1, "name", Some("ann"), Some(&long), T1 * 1000)])?;
    assert_eq!(counts(&report), [(reasons::ROW_TOO_LONG, 1)]);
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
