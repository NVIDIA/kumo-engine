// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use arrow_array::builder::{
    Float64Builder, Int64Builder, ListBuilder, StringBuilder,
};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float64Type, Int64Type, TimestampNanosecondType, TimestampSecondType,
};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Date32Array, Decimal128Array, Float64Array,
    Int32Array, Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray,
};
use arrow_schema::DataType;
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_index::pkmap::Key;
use diskgraph_ingest::graph_config::{GraphConfig, TableSpec};
use diskgraph_ingest::snapshot_mirror::verify_snapshot_integrity;
use diskgraph_ingest::versions::{
    build_versions, build_versions_with_options, materialize_event_tables, precheck_history,
    reasons, EventTableOptions, HistorySpec, Scd2Spec, SnapshotSpec, TableHistory,
    VersionsGateError, VersionsOptions, VersionsStatus,
};
use diskgraph_ingest::{ingest_with_stats_from_source, Dest, IngestOptions};
use diskgraph_rowpack::{RowPackDecodeScratch, ValueRef};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use serde_json::{json, Value};
use tempfile::TempDir;

// ---------------------------------------------------------------------------
// Shared Helpers
// ---------------------------------------------------------------------------

fn write_parquet(path: &Path, columns: Vec<(&str, ArrayRef)>) -> Result<()> {
    write_parquet_rg(path, columns, None)
}

fn write_parquet_rg(
    path: &Path,
    columns: Vec<(&str, ArrayRef)>,
    max_rg_rows: Option<usize>,
) -> Result<()> {
    let cols = columns.into_iter().map(|(n, a)| (n, a, true));
    let batch = RecordBatch::try_from_iter_with_nullable(cols)?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(max_rg_rows)
        .build();
    let mut writer = ArrowWriter::try_new(fs::File::create(path)?, batch.schema(), Some(props))?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn read_batches(paths: &[String]) -> Result<Vec<RecordBatch>> {
    let mut out = Vec::new();
    for p in paths {
        let reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(p)?)?.build()?;
        for batch in reader {
            out.push(batch?);
        }
    }
    Ok(out)
}

fn i64a(v: &[i64]) -> ArrayRef {
    Arc::new(Int64Array::from(v.to_vec()))
}

fn i64o(v: &[Option<i64>]) -> ArrayRef {
    Arc::new(Int64Array::from(v.to_vec()))
}

fn i32o(v: &[Option<i32>]) -> ArrayRef {
    Arc::new(Int32Array::from(v.to_vec()))
}

fn f64a(v: &[f64]) -> ArrayRef {
    Arc::new(Float64Array::from(v.to_vec()))
}

fn f64o(v: &[Option<f64>]) -> ArrayRef {
    Arc::new(Float64Array::from(v.to_vec()))
}

fn stra(v: &[&str]) -> ArrayRef {
    Arc::new(StringArray::from(v.to_vec()))
}

fn stro(v: &[Option<&str>]) -> ArrayRef {
    Arc::new(StringArray::from(v.to_vec()))
}

fn boolo(v: &[Option<bool>]) -> ArrayRef {
    Arc::new(BooleanArray::from(v.to_vec()))
}

fn ts_s(v: &[i64]) -> ArrayRef {
    Arc::new(TimestampSecondArray::from(v.to_vec()))
}

fn ts_so(v: &[Option<i64>]) -> ArrayRef {
    Arc::new(TimestampSecondArray::from(v.to_vec()))
}

fn ts_ms(v: &[i64]) -> ArrayRef {
    Arc::new(TimestampMillisecondArray::from(v.to_vec()))
}

fn list_i64(rows: &[Option<&[i64]>]) -> ArrayRef {
    let mut b = ListBuilder::new(Int64Builder::new());
    for row in rows {
        match row {
            Some(items) => {
                b.values().append_slice(items);
                b.append(true);
            }
            None => b.append(false),
        }
    }
    Arc::new(b.finish())
}

fn list_f64(rows: &[Option<&[f64]>]) -> ArrayRef {
    let mut b = ListBuilder::new(Float64Builder::new());
    for row in rows {
        match row {
            Some(items) => {
                b.values().append_slice(items);
                b.append(true);
            }
            None => b.append(false),
        }
    }
    Arc::new(b.finish())
}

fn list_str(rows: &[Option<&[&str]>]) -> ArrayRef {
    let mut b = ListBuilder::new(StringBuilder::new());
    for row in rows {
        match row {
            Some(items) => {
                for &s in *items {
                    b.values().append_value(s);
                }
                b.append(true);
            }
            None => b.append(false),
        }
    }
    Arc::new(b.finish())
}

fn table_spec(
    name: &str,
    pk: &str,
    create_time: Option<&str>,
    cols: &[(&str, &str)],
    fkeys: Vec<Value>,
) -> Value {
    let mut spec = json!({
        "name": name,
        "primary_key": pk,
        "columns": cols.iter().map(|&(n, d)| json!({"name": n, "dtype": d})).collect::<Vec<_>>(),
    });
    if let Some(ct) = create_time {
        spec["create_time"] = json!(ct);
    }
    if !fkeys.is_empty() {
        spec["fkeys"] = Value::Array(fkeys);
    }
    spec
}

struct DualFixture {
    dir: TempDir,
    config: GraphConfig,
    index: PathBuf,
}

impl DualFixture {
    fn new(tables: Vec<(Value, Vec<(&str, ArrayRef)>)>, num_shards: usize) -> Result<Self> {
        Self::new_with_unit(tables, num_shards, None)
    }

    fn new_with_unit(
        tables: Vec<(Value, Vec<(&str, ArrayRef)>)>,
        num_shards: usize,
        timestamp_unit: Option<&str>,
    ) -> Result<Self> {
        let dir = TempDir::new()?;
        let mut specs = Vec::new();
        for (i, (mut spec, columns)) in tables.into_iter().enumerate() {
            let source = dir.path().join(format!("base_{i}.parquet"));
            write_parquet(&source, columns)?;
            spec["source"] = json!({"type": "parquet", "paths": [source]});
            specs.push(spec);
        }
        let mut cfg_val = json!({
            "dataset_name": "versions_state_history",
            "num_shards": num_shards,
            "tables": specs,
        });
        if let Some(unit) = timestamp_unit {
            cfg_val["timestamp_unit"] = json!(unit);
        }
        let config: GraphConfig = serde_json::from_value(cfg_val)?;
        let index = dir.path().join("index");
        ingest_with_stats_from_source(
            config.clone(),
            None,
            index.to_str().expect("utf-8"),
            Dest::Local,
            IngestOptions::default(),
            None,
            Some("{}"),
        )?;
        Ok(Self { dir, config, index })
    }

    fn open(&self) -> Result<GraphIndexReader> {
        GraphIndexReader::open(&self.index.join("index_metadata.json"), &self.index)
    }

    fn assert_versions_refused(
        &self,
        spec: &HistorySpec,
        opts: &VersionsOptions,
        expected: &str,
    ) -> u64 {
        let err = build_versions_with_options(&self.index, spec, opts)
            .expect_err("expected versions refusal");
        let gate = err
            .downcast_ref::<VersionsGateError>()
            .unwrap_or_else(|| panic!("expected {expected}, got {err:#}"));
        assert_eq!(gate.0.status, VersionsStatus::Refused);
        assert!(
            gate.0.refusals.contains_key(expected),
            "expected {expected}, got {:?}",
            gate.0.refusals.keys().collect::<Vec<_>>()
        );
        assert!(!self.index.join("versions").exists());
        gate.0.refusals[expected].count
    }

    fn assert_event_table_refused(
        &self,
        spec: &HistorySpec,
        out: &Path,
        opts: &EventTableOptions,
        expected: &str,
    ) -> u64 {
        let err = materialize_event_tables(&self.config, spec, out, opts)
            .expect_err("expected event_table refusal");
        let gate = err
            .downcast_ref::<VersionsGateError>()
            .unwrap_or_else(|| panic!("expected {expected}, got {err:#}"));
        assert_eq!(gate.0.status, VersionsStatus::Refused);
        assert!(
            gate.0.refusals.contains_key(expected),
            "expected {expected}, got {:?}",
            gate.0.refusals.keys().collect::<Vec<_>>()
        );
        assert!(!out.exists(), "output dir must not exist on refusal");
        gate.0.refusals[expected].count
    }
}

fn node_i64(table: &TableReader, pk: i64) -> Result<u64> {
    table
        .node_id_from_pk(&Key::Int(pk as u64))?
        .ok_or_else(|| anyhow!("missing pk {pk}"))
}

fn bytes_at(table: &TableReader, node: u64, tau: i64) -> Result<Vec<u8>> {
    let (shard, local) = table.shard_for_node(node).expect("node in shard");
    let row = table.edges_for_node(node)?.node_data()?;
    let row = row.ok_or_else(|| anyhow!("node {node} has no row"))?;
    let Some(versions) = table.shard_versions(shard) else {
        return Ok(row.to_vec());
    };
    let version = versions.version_at(local, tau)?;
    let decoder = table.node_data_decoder().expect("rowpack decoder");
    let mut out = Vec::new();
    let row = versions.row(decoder, local, version, row, &mut out)?;
    Ok(row.to_vec())
}

fn row_json_at(table: &TableReader, node: u64, tau: i64) -> Result<Value> {
    let decoder = table.node_data_decoder().expect("rowpack decoder");
    let bytes = bytes_at(table, node, tau)?;
    decoder.decode_json(decoder.row_or_null(&bytes))
}

fn forward_override(
    reader: &GraphIndexReader,
    rel_name: &str,
    src_table: &TableReader,
    src_node: u64,
    tau: i64,
) -> Result<Option<Option<(u64, u64)>>> {
    let rel = reader
        .edge_versions(rel_name)
        .ok_or_else(|| anyhow!("missing {rel_name}"))?;
    let (shard_idx, local) = src_table
        .shard_for_node(src_node)
        .ok_or_else(|| anyhow!("missing shard"))?;
    match rel.shard(shard_idx) {
        Some(shard) => shard.forward_override_at(local, tau),
        None => Ok(None),
    }
}

fn reverse_edges_at(
    reader: &GraphIndexReader,
    rel_name: &str,
    dst_table: &TableReader,
    dst_node: u64,
    tau: i64,
) -> Result<Vec<u64>> {
    let rel = reader
        .edge_versions(rel_name)
        .ok_or_else(|| anyhow!("missing {rel_name}"))?;
    let (shard_idx, local) = dst_table
        .shard_for_node(dst_node)
        .ok_or_else(|| anyhow!("missing shard"))?;
    let Some(shard) = rel.shard(shard_idx) else {
        return Ok(Vec::new());
    };
    if !shard.contains(local)? {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    shard.reverse_visit_at(local, tau, None, None, |src_id, _| {
        out.push(src_id);
        Ok(true)
    })?;
    out.sort_unstable();
    Ok(out)
}

fn find_tbl<'a>(cfg: &'a GraphConfig, name: &str) -> &'a TableSpec {
    cfg.tables.iter().find(|t| t.name == name).unwrap()
}

fn col_names(t: &TableSpec) -> Vec<&str> {
    t.columns.iter().map(|c| c.name.as_str()).collect()
}

fn ingest_config(config: GraphConfig, index_dir: &Path) -> Result<()> {
    ingest_with_stats_from_source(
        config,
        None,
        index_dir.to_str().unwrap(),
        Dest::Local,
        IngestOptions::default(),
        None,
        None,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. Snapshots with unsorted `times` & `snapshot_time` column (both modes)
// ---------------------------------------------------------------------------

#[test]
fn snapshots_times_unsorted_and_snapshot_time_col_both_modes() -> Result<()> {
    let cols = &[
        ("id", "int64"),
        ("country", "string"),
        ("name", "string"),
        ("score", "float64"),
        ("signup_ts", "timestamp"),
    ];
    let users_base = vec![
        ("id", i64a(&[1, 2, 3])),
        ("country", stra(&["US", "UK", "DE"])),
        ("name", stra(&["alice_v2", "bob_v1", "carol"])),
        ("score", f64a(&[30.0, 20.0, 10.0])),
        ("signup_ts", ts_s(&[1_704_067_200, 1_704_067_200, 1_704_067_200])), // 2024-01-01T00:00:00Z
    ];
    let fix = DualFixture::new(
        vec![(table_spec("users", "id", Some("signup_ts"), cols, vec![]), users_base)],
        2,
    )?;

    // Snapshot 0: 2024-01-02T00:00:00Z (1704153600)
    // Snapshot 1: 2024-01-03T00:00:00Z (1704240000)
    // Snapshot 2: 2024-01-04T00:00:00Z (1704326400)
    let t0 = 1_704_153_600i64;
    let t1 = 1_704_240_000i64;
    let t2 = 1_704_326_400i64;
    let signup = 1_704_067_200i64;

    let s0 = fix.dir.path().join("s0.parquet");
    let s1 = fix.dir.path().join("s1.parquet");
    let s2 = fix.dir.path().join("s2.parquet");
    write_parquet(&s0, vec![
        ("id", i64a(&[1, 2, 3])),
        ("country", stra(&["US", "UK", "DE"])),
        ("name", stra(&["alice_v0", "bob_v0", "carol"])),
        ("score", f64a(&[10.0, 15.0, 10.0])),
        ("signup_ts", ts_s(&[signup, signup, signup])),
    ])?;
    write_parquet(&s1, vec![
        ("id", i64a(&[1, 2, 3])),
        ("country", stra(&["US", "UK", "DE"])),
        ("name", stra(&["alice_v1", "bob_v1", "carol"])),
        ("score", f64a(&[20.0, 20.0, 10.0])),
        ("signup_ts", ts_s(&[signup, signup, signup])),
    ])?;
    write_parquet(&s2, vec![
        ("id", i64a(&[1, 2, 3])),
        ("country", stra(&["US", "UK", "DE"])),
        ("name", stra(&["alice_v2", "bob_v1", "carol"])),
        ("score", f64a(&[30.0, 20.0, 10.0])),
        ("signup_ts", ts_s(&[signup, signup, signup])),
    ])?;

    // Pass times in UNSORTED order: [t2, t0, t1]!
    let times_spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "users": {
                    "snapshots": {
                        "paths": [s2, s0, s1],
                        "times": [
                            "2024-01-04T00:00:00Z",
                            "2024-01-02T00:00:00Z",
                            "2024-01-03T00:00:00Z",
                        ],
                    }
                }
            }
        })
        .to_string(),
    )?;

    // Mode A: versions
    let report = build_versions(&fix.index, &times_spec)?;
    assert_eq!(report.status, VersionsStatus::Ok);
    assert_eq!(report.tables["users"].nodes, 2);
    assert_eq!(report.tables["users"].changes, 6); // u1: 4 changes, u2: 2 changes
    verify_snapshot_integrity(&fix.index)?;

    let reader = fix.open()?;
    let users = reader.table("users").unwrap();
    let u1 = node_i64(&users, 1)?;
    let u2 = node_i64(&users, 2)?;
    let u3 = node_i64(&users, 3)?;

    assert_eq!(row_json_at(&users, u1, t0)?["name"], "alice_v0");
    assert_eq!(row_json_at(&users, u1, t1 - 1)?["score"], 10.0);
    assert_eq!(row_json_at(&users, u1, t1)?["name"], "alice_v1");
    assert_eq!(row_json_at(&users, u1, t1)?["score"], 20.0);
    assert_eq!(row_json_at(&users, u1, t2)?["name"], "alice_v2");
    assert_eq!(row_json_at(&users, u1, t2)?["score"], 30.0);

    assert_eq!(row_json_at(&users, u2, t0)?["name"], "bob_v0");
    assert_eq!(row_json_at(&users, u2, t1)?["name"], "bob_v1");
    assert_eq!(row_json_at(&users, u2, t2)?["score"], 20.0);

    assert_eq!(row_json_at(&users, u3, t0)?["name"], "carol");
    assert_eq!(row_json_at(&users, u3, t2)?["country"], "DE");

    // Mode B: event_table with column pruning check!
    let ev_out = fix.dir.path().join("ev_times");
    let mat = materialize_event_tables(
        &fix.config,
        &times_spec,
        &ev_out,
        &EventTableOptions {
            partitions: Some(2),
            ..Default::default()
        },
    )?;
    assert_eq!(mat.report.status, VersionsStatus::Ok);
    // Column pruning: ONLY mutated columns (name, score) move to users__events;
    // unmutated column (country) + id + signup_ts stay on base table users.
    assert_eq!(
        col_names(find_tbl(&mat.config, "users")),
        vec!["id", "country", "signup_ts"]
    );
    let ev_tbl = find_tbl(&mat.config, "users__events");
    assert_eq!(col_names(ev_tbl), vec!["id", "changed_at", "name", "score"]);

    let summary = &mat.report.tables["users"];
    assert_eq!(summary.mutated_columns, vec!["name", "score"]);
    assert_eq!(summary.versioned_nodes, 2);
    assert_eq!(summary.changes, 6);
    assert_eq!(summary.event_rows, 6); // u1: 3 rows, u2: 2 rows, u3: 1 row

    let mut rows = Vec::new();
    for b in read_batches(&summary.paths)? {
        let ids = b.column_by_name("id").unwrap().as_primitive::<Int64Type>();
        let ts = b
            .column_by_name("changed_at")
            .unwrap()
            .as_primitive::<TimestampSecondType>();
        let names = b.column_by_name("name").unwrap().as_string::<i32>();
        let scores = b.column_by_name("score").unwrap().as_primitive::<Float64Type>();
        for i in 0..b.num_rows() {
            rows.push((
                ids.value(i),
                ts.value(i),
                names.value(i).to_string(),
                scores.value(i),
            ));
        }
    }
    rows.sort_by_key(|r| (r.0, r.1));
    assert_eq!(
        rows,
        vec![
            (1, signup, "alice_v0".into(), 10.0),
            (1, t1, "alice_v1".into(), 20.0),
            (1, t2, "alice_v2".into(), 30.0),
            (2, signup, "bob_v0".into(), 15.0),
            (2, t1, "bob_v1".into(), 20.0),
            (3, signup, "carol".into(), 10.0),
        ]
    );
    ingest_config(mat.config, &fix.dir.path().join("ev_times_idx"))?;

    // Now test stacked `snapshot_time` column with string RFC3339, Timestamp, AND Date32 values!
    let stacked_str = fix.dir.path().join("stacked_str.parquet");
    write_parquet(&stacked_str, vec![
        ("id", i64a(&[1, 1, 1, 2, 2, 3])),
        ("country", stra(&["US", "US", "US", "UK", "UK", "DE"])),
        ("name", stra(&["alice_v2", "alice_v0", "alice_v1", "bob_v1", "bob_v0", "carol"])),
        ("score", f64a(&[30.0, 10.0, 20.0, 20.0, 15.0, 10.0])),
        ("signup_ts", ts_s(&[signup; 6])),
        // Mix UTC Z, fixed offset -05:00, and YYYY-MM-DD date string!
        ("snap_ts", stra(&[
            "2024-01-04T00:00:00Z",
            "2024-01-02",
            "2024-01-02T19:00:00-05:00", // == 2024-01-03T00:00:00Z == t1
            "2024-01-03T00:00:00Z",
            "2024-01-02T00:00:00Z",
            "2024-01-02T00:00:00Z",
        ])),
    ])?;
    let snap_col_spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "users": {
                    "snapshots": {
                        "paths": [stacked_str],
                        "snapshot_time": "snap_ts",
                    }
                }
            }
        })
        .to_string(),
    )?;

    // Re-run versions mode on stacked string snapshot_time
    let report2 = build_versions(&fix.index, &snap_col_spec)?;
    assert_eq!(report2.status, VersionsStatus::Ok);
    let reader2 = fix.open()?;
    let users2 = reader2.table("users").unwrap();
    let u1_2 = node_i64(&users2, 1)?;
    assert_eq!(row_json_at(&users2, u1_2, t1 - 1)?["name"], "alice_v0");
    assert_eq!(row_json_at(&users2, u1_2, t1)?["name"], "alice_v1");
    assert_eq!(row_json_at(&users2, u1_2, t2)?["name"], "alice_v2");

    // Re-run event_table mode on Date32 snapshot_time column
    let stacked_date = fix.dir.path().join("stacked_date.parquet");
    let d_jan2 = 19724i32; // 2024-01-02
    let d_jan3 = 19725i32; // 2024-01-03
    let d_jan4 = 19726i32; // 2024-01-04
    write_parquet(&stacked_date, vec![
        ("id", i64a(&[1, 1, 1, 2, 2])),
        ("country", stra(&["US", "US", "US", "UK", "UK"])),
        ("name", stra(&["alice_v0", "alice_v1", "alice_v2", "bob_v0", "bob_v1"])),
        ("score", f64a(&[10.0, 20.0, 30.0, 15.0, 20.0])),
        ("signup_ts", ts_s(&[signup; 5])),
        ("snap_date", Arc::new(Date32Array::from(vec![d_jan2, d_jan3, d_jan4, d_jan2, d_jan3]))),
    ])?;
    let date_spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "users": {
                    "snapshots": {
                        "paths": [stacked_date],
                        "snapshot_time": "snap_date",
                    }
                }
            }
        })
        .to_string(),
    )?;
    let mat_date = materialize_event_tables(
        &fix.config,
        &date_spec,
        &fix.dir.path().join("ev_date"),
        &EventTableOptions::default(),
    )?;
    assert_eq!(mat_date.report.status, VersionsStatus::Ok);
    assert_eq!(mat_date.report.tables["users"].event_rows, 6);
    assert_eq!(
        col_names(find_tbl(&mat_date.config, "users__events")),
        vec!["id", "snap_date", "name", "score"]
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. SCD2 in both modes (open-ended NULL valid_to, sentinel valid_to, overlaps, dup starts)
// ---------------------------------------------------------------------------

#[test]
fn scd2_both_modes_with_open_ended_sentinel_overlaps_and_dup_starts() -> Result<()> {
    let cols = &[
        ("id", "int64"),
        ("tier", "string"),
        ("region", "string"),
        ("signup_ts", "timestamp"),
    ];
    let base = vec![
        ("id", i64a(&[1, 2, 3])),
        ("tier", stra(&["gold", "pro", "free"])),
        ("region", stra(&["US", "EU", "AP"])),
        ("signup_ts", ts_s(&[100, 100, 100])),
    ];
    let fix = DualFixture::new(
        vec![(table_spec("users", "id", Some("signup_ts"), cols, vec![]), base)],
        2,
    )?;

    // File 1 + File 2 with:
    // - u1: bronze [100, 500), silver [500, 1000), gold [1000, NULL)
    // - u2: dup valid_from=200 ("wrong_early" in file 1 overridden by "starter" in file 2 by row_order!),
    //       and overlap: starter [200, 900) overlaps pro [700, 9999999999) (sentinel non-null valid_to)
    // - u3: unchanged [100, NULL)
    let f1 = fix.dir.path().join("scd2_1.parquet");
    let f2 = fix.dir.path().join("scd2_2.parquet");
    write_parquet(&f1, vec![
        ("id", i64a(&[1, 1, 2, 3])),
        ("tier", stra(&["silver", "bronze", "wrong_early", "free"])),
        ("region", stra(&["US", "US", "EU", "AP"])),
        ("signup_ts", ts_s(&[100, 100, 100, 100])),
        ("valid_from", ts_so(&[Some(500), Some(100), Some(200), Some(100)])),
        ("valid_to", ts_so(&[Some(1000), Some(500), Some(900), None])),
    ])?;
    write_parquet(&f2, vec![
        ("id", i64a(&[1, 2, 2])),
        ("tier", stra(&["gold", "starter", "pro"])),
        ("region", stra(&["US", "EU", "EU"])),
        ("signup_ts", ts_s(&[100, 100, 100])),
        ("valid_from", ts_so(&[Some(1000), Some(200), Some(700)])),
        ("valid_to", ts_so(&[None, Some(900), Some(9_999_999_999)])),
    ])?;

    let spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "users": {
                    "scd2": {
                        "paths": [f1, f2],
                        "valid_from": "valid_from",
                        "valid_to": "valid_to",
                    }
                }
            }
        })
        .to_string(),
    )?;

    // Mode A: versions
    let report = build_versions(&fix.index, &spec)?;
    assert_eq!(report.status, VersionsStatus::Ok);
    assert_eq!(report.tables["users"].nodes, 2);
    assert_eq!(report.tables["users"].changes, 3);

    let reader = fix.open()?;
    let users = reader.table("users").unwrap();
    let u1 = node_i64(&users, 1)?;
    let u2 = node_i64(&users, 2)?;
    let u3 = node_i64(&users, 3)?;

    assert_eq!(row_json_at(&users, u1, 499)?["tier"], "bronze");
    assert_eq!(row_json_at(&users, u1, 500)?["tier"], "silver");
    assert_eq!(row_json_at(&users, u1, 999)?["tier"], "silver");
    assert_eq!(row_json_at(&users, u1, 1000)?["tier"], "gold");

    // u2: later row ("starter") won dup valid_from tie-break; overlap transitioned at 700
    assert_eq!(row_json_at(&users, u2, 699)?["tier"], "starter");
    assert_eq!(row_json_at(&users, u2, 700)?["tier"], "pro");
    assert_eq!(row_json_at(&users, u3, 500)?["tier"], "free");

    // Mode B: event_table (region unmutated -> stays on base; only tier moves to users__events)
    let ev_out = fix.dir.path().join("ev_scd2");
    let mat = materialize_event_tables(&fix.config, &spec, &ev_out, &EventTableOptions::default())?;
    assert_eq!(mat.report.status, VersionsStatus::Ok);
    assert_eq!(
        col_names(find_tbl(&mat.config, "users")),
        vec!["id", "region", "signup_ts"]
    );
    assert_eq!(
        col_names(find_tbl(&mat.config, "users__events")),
        vec!["id", "valid_from", "tier"]
    );

    let mut got = Vec::new();
    for b in read_batches(&mat.report.tables["users"].paths)? {
        let ids = b.column_by_name("id").unwrap().as_primitive::<Int64Type>();
        let ts = b
            .column_by_name("valid_from")
            .unwrap()
            .as_primitive::<TimestampSecondType>();
        let tiers = b.column_by_name("tier").unwrap().as_string::<i32>();
        for i in 0..b.num_rows() {
            got.push((ids.value(i), ts.value(i), tiers.value(i).to_string()));
        }
    }
    got.sort_by_key(|r| (r.0, r.1));
    assert_eq!(
        got,
        vec![
            (1, 100, "bronze".into()),
            (1, 500, "silver".into()),
            (1, 1000, "gold".into()),
            (2, 100, "starter".into()),
            (2, 700, "pro".into()),
            (3, 100, "free".into()),
        ]
    );
    ingest_config(mat.config, &fix.dir.path().join("ev_scd2_idx"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. Mixed per-table history: audit_log + snapshots + scd2 in ONE HistorySpec
// ---------------------------------------------------------------------------

#[test]
fn mixed_audit_log_snapshots_and_scd2_in_one_spec_both_modes() -> Result<()> {
    let users_cols = &[("id", "int64"), ("name", "string"), ("ts", "timestamp")];
    let items_cols = &[("id", "int64"), ("price", "float64"), ("ts", "timestamp")];
    let accounts_cols = &[("id", "int64"), ("status", "string"), ("ts", "timestamp")];

    let fix = DualFixture::new(
        vec![
            (
                table_spec("users", "id", Some("ts"), users_cols, vec![]),
                vec![
                    ("id", i64a(&[1, 2])),
                    ("name", stra(&["anna", "bob"])),
                    ("ts", ts_s(&[100, 100])),
                ],
            ),
            (
                table_spec("items", "id", Some("ts"), items_cols, vec![]),
                vec![
                    ("id", i64a(&[10, 20])),
                    ("price", f64a(&[9.99, 5.00])),
                    ("ts", ts_s(&[100, 100])),
                ],
            ),
            (
                table_spec("accounts", "id", Some("ts"), accounts_cols, vec![]),
                vec![
                    ("id", i64a(&[100, 200])),
                    ("status", stra(&["active", "closed"])),
                    ("ts", ts_s(&[100, 100])),
                ],
            ),
        ],
        2,
    )?;

    let audit_p = fix.dir.path().join("users_audit.parquet");
    write_parquet(&audit_p, vec![
        ("key", i64a(&[1])),
        ("col", stra(&["name"])),
        ("old", stra(&["ann"])),
        ("new", stra(&["anna"])),
        ("at", ts_s(&[500])),
    ])?;

    let snap_p = fix.dir.path().join("items_snap.parquet");
    write_parquet(&snap_p, vec![
        ("id", i64a(&[10, 10, 20])),
        ("price", f64a(&[4.99, 9.99, 5.00])),
        ("ts", ts_s(&[100, 100, 100])),
        ("snap_at", ts_s(&[200, 600, 200])),
    ])?;

    let scd2_p = fix.dir.path().join("accounts_scd2.parquet");
    write_parquet(&scd2_p, vec![
        ("id", i64a(&[100, 100, 200, 200])),
        ("status", stra(&["trial", "active", "active", "closed"])),
        ("ts", ts_s(&[100, 100, 100, 100])),
        ("vf", ts_so(&[Some(100), Some(700), Some(100), Some(800)])),
        ("vt", ts_so(&[Some(700), None, Some(800), None])),
    ])?;

    let spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "users": {
                    "audit_log": {
                        "paths": [audit_p],
                        "key": "key",
                        "column": "col",
                        "old_value": "old",
                        "new_value": "new",
                        "changed_at": "at",
                    }
                },
                "items": {
                    "snapshots": {
                        "paths": [snap_p],
                        "snapshot_time": "snap_at",
                    }
                },
                "accounts": {
                    "scd2": {
                        "paths": [scd2_p],
                        "valid_from": "vf",
                        "valid_to": "vt",
                    }
                }
            }
        })
        .to_string(),
    )?;

    // Mode A: versions
    let report = build_versions(&fix.index, &spec)?;
    assert_eq!(report.status, VersionsStatus::Ok);
    assert_eq!(report.tables["users"].nodes, 1);
    assert_eq!(report.tables["items"].nodes, 1);
    assert_eq!(report.tables["accounts"].nodes, 2);

    let reader = fix.open()?;
    let users = reader.table("users").unwrap();
    let items = reader.table("items").unwrap();
    let accounts = reader.table("accounts").unwrap();
    assert_eq!(row_json_at(&users, node_i64(&users, 1)?, 499)?["name"], "ann");
    assert_eq!(row_json_at(&users, node_i64(&users, 1)?, 500)?["name"], "anna");
    assert_eq!(row_json_at(&items, node_i64(&items, 10)?, 599)?["price"], 4.99);
    assert_eq!(row_json_at(&items, node_i64(&items, 10)?, 600)?["price"], 9.99);
    assert_eq!(row_json_at(&accounts, node_i64(&accounts, 100)?, 699)?["status"], "trial");
    assert_eq!(row_json_at(&accounts, node_i64(&accounts, 100)?, 700)?["status"], "active");
    assert_eq!(row_json_at(&accounts, node_i64(&accounts, 200)?, 799)?["status"], "active");
    assert_eq!(row_json_at(&accounts, node_i64(&accounts, 200)?, 800)?["status"], "closed");

    // Mode B: event_table
    let mat = materialize_event_tables(
        &fix.config,
        &spec,
        &fix.dir.path().join("ev_mixed"),
        &EventTableOptions::default(),
    )?;
    assert_eq!(mat.report.status, VersionsStatus::Ok);
    assert_eq!(mat.report.tables.len(), 3);
    assert_eq!(mat.report.tables["users"].event_rows, 3);
    assert_eq!(mat.report.tables["items"].event_rows, 3);
    assert_eq!(mat.report.tables["accounts"].event_rows, 4);
    ingest_config(mat.config, &fix.dir.path().join("ev_mixed_idx"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Rich Arrow Dtype Matrix (both modes, with column pruning exercised!)
// ---------------------------------------------------------------------------

#[test]
fn rich_arrow_dtype_matrix_both_modes() -> Result<()> {
    let cols_json = json!([
        {"name": "id", "dtype": "int64"},
        {"name": "unchanged", "dtype": "string"},
        {"name": "flt", "dtype": "float64"},
        {"name": "zero_sign", "dtype": "float64"},
        {"name": "i64_widen", "dtype": "int64"},
        {"name": "flag", "dtype": "bool"},
        {"name": "bin", "dtype": "bytes"},
        {"name": "dt", "dtype": "date"},
        {"name": "ts_s", "dtype": "timestamp"},
        {"name": "ts_ms", "dtype": "timestamp"},
        {"name": "ts_us", "dtype": "timestamp"},
        {"name": "ts_ns", "dtype": "timestamp"},
        {"name": "dec", "dtype": "decimal128", "precision": 10, "scale": 2},
        {"name": "li", "dtype": "int64_array"},
        {"name": "lf", "dtype": "float64_array"},
        {"name": "ls", "dtype": "string_array"},
        {"name": "nullable_str", "dtype": "string"},
    ]);
    let tbl_spec = json!({
        "name": "rich",
        "primary_key": "id",
        "columns": cols_json,
    });

    // UTC epoch: 2024-06-01T12:00:00Z = 1_717_243_200s
    let ts_a = 1_717_243_200i64;
    let ts_b = 1_717_329_600i64;

    let raw_bin0: &[u8] = &[0xff, 0x00, 0xfe, 0x80, 0x01];
    let raw_bin1: &[u8] = &[0xde, 0xad, 0xbe, 0xef];

    let base_cols: Vec<(&str, ArrayRef)> = vec![
        ("id", i64a(&[1, 2])),
        ("unchanged", stra(&["keep1", "keep2"])),
        // Row 1: NaN -> inf -> 2.5 (base=2.5); Row 2: NaN -> NaN -> NaN (no-op, base=NaN)
        ("flt", f64a(&[2.5, f64::NAN])),
        // Row 1: -0.0 -> 0.0 -> -0.0 (no-op!); Row 2: -0.0 -> 0.0 -> 0.0 (no-op!)
        ("zero_sign", f64a(&[-0.0, 0.0])),
        // Widened int32 -> int64 across snapshots
        ("i64_widen", i64o(&[Some(5_000_000_000), Some(42)])),
        ("flag", boolo(&[Some(true), Some(false)])),
        ("bin", Arc::new(BinaryArray::from(vec![Some(raw_bin1), Some(raw_bin0)]))),
        ("dt", Arc::new(Date32Array::from(vec![Some(19875), Some(19000)]))),
        // Timestamps with different units & timezones (naive, UTC, -05:00, -04:00)
        ("ts_s", Arc::new(TimestampSecondArray::from(vec![ts_b, ts_a]).with_timezone("UTC"))),
        ("ts_ms", Arc::new(TimestampMillisecondArray::from(vec![ts_b * 1_000, ts_a * 1_000]).with_timezone("-05:00"))),
        ("ts_us", Arc::new(TimestampMicrosecondArray::from(vec![ts_b * 1_000_000, ts_a * 1_000_000]).with_timezone("-04:00"))),
        ("ts_ns", Arc::new(TimestampNanosecondArray::from(vec![ts_b * 1_000_000_000, ts_a * 1_000_000_000]))),
        ("dec", Arc::new(Decimal128Array::from(vec![Some(12345i128), Some(-999i128)]).with_precision_and_scale(10, 2)?)),
        ("li", list_i64(&[Some(&[10, 20, 30]), Some(&[1])])),
        ("lf", list_f64(&[Some(&[1.5, f64::NAN, f64::INFINITY]), Some(&[0.0])])),
        ("ls", list_str(&[Some(&["x", "y"]), Some(&["a"])])),
        // NULL -> non-NULL -> NULL transition on row 1!
        ("nullable_str", stro(&[None, Some("stay")])),
    ];

    let fix = DualFixture::new(vec![(tbl_spec, base_cols)], 2)?;

    let s0 = fix.dir.path().join("rich_s0.parquet");
    let s1 = fix.dir.path().join("rich_s1.parquet");
    let s2 = fix.dir.path().join("rich_s2.parquet");

    // Snapshot 0 (t = 2024-01-01): uses Int32Array for `i64_widen`, NaN for flt, non-UTF8 bin0, NULL for nullable_str
    write_parquet(&s0, vec![
        ("id", i64a(&[1, 2])),
        ("unchanged", stra(&["keep1", "keep2"])),
        ("flt", f64a(&[f64::NAN, f64::NAN])),
        ("zero_sign", f64a(&[-0.0, -0.0])),
        ("i64_widen", i32o(&[Some(7), Some(42)])), // Int32Array!
        ("flag", boolo(&[Some(false), Some(false)])),
        ("bin", Arc::new(BinaryArray::from(vec![Some(raw_bin0), Some(raw_bin0)]))),
        ("dt", Arc::new(Date32Array::from(vec![Some(19000), Some(19000)]))),
        ("ts_s", Arc::new(TimestampSecondArray::from(vec![ts_a, ts_a]).with_timezone("-05:00"))),
        ("ts_ms", Arc::new(TimestampMillisecondArray::from(vec![ts_a * 1_000, ts_a * 1_000]))),
        ("ts_us", Arc::new(TimestampMicrosecondArray::from(vec![ts_a * 1_000_000, ts_a * 1_000_000]).with_timezone("UTC"))),
        ("ts_ns", Arc::new(TimestampNanosecondArray::from(vec![ts_a * 1_000_000_000, ts_a * 1_000_000_000]).with_timezone("-04:00"))),
        ("dec", Arc::new(Decimal128Array::from(vec![Some(100i128), Some(-999i128)]).with_precision_and_scale(10, 2)?)),
        ("li", list_i64(&[Some(&[1, 2]), Some(&[1])])),
        ("lf", list_f64(&[Some(&[f64::NEG_INFINITY, 0.5]), Some(&[0.0])])),
        ("ls", list_str(&[Some(&["alpha"]), Some(&["a"])])),
        ("nullable_str", stro(&[None, Some("stay")])),
    ])?;

    // Snapshot 1 (t = 2024-01-02): flt=inf, nullable_str=Some("middle"), i64_widen=Int64Array
    write_parquet(&s1, vec![
        ("id", i64a(&[1, 2])),
        ("unchanged", stra(&["keep1", "keep2"])),
        ("flt", f64a(&[f64::INFINITY, f64::NAN])),
        ("zero_sign", f64a(&[0.0, 0.0])),
        ("i64_widen", i64o(&[Some(99), Some(42)])),
        ("flag", boolo(&[Some(false), Some(false)])),
        ("bin", Arc::new(BinaryArray::from(vec![Some(raw_bin0), Some(raw_bin0)]))),
        ("dt", Arc::new(Date32Array::from(vec![Some(19000), Some(19000)]))),
        ("ts_s", Arc::new(TimestampSecondArray::from(vec![ts_a, ts_a]).with_timezone("UTC"))),
        ("ts_ms", Arc::new(TimestampMillisecondArray::from(vec![ts_a * 1_000, ts_a * 1_000]).with_timezone("-04:00"))),
        ("ts_us", Arc::new(TimestampMicrosecondArray::from(vec![ts_a * 1_000_000, ts_a * 1_000_000]))),
        ("ts_ns", Arc::new(TimestampNanosecondArray::from(vec![ts_a * 1_000_000_000, ts_a * 1_000_000_000]).with_timezone("UTC"))),
        ("dec", Arc::new(Decimal128Array::from(vec![Some(550i128), Some(-999i128)]).with_precision_and_scale(10, 2)?)),
        ("li", list_i64(&[Some(&[1, 2]), Some(&[1])])),
        ("lf", list_f64(&[Some(&[f64::NEG_INFINITY, 0.5]), Some(&[0.0])])),
        ("ls", list_str(&[Some(&["alpha"]), Some(&["a"])])),
        ("nullable_str", stro(&[Some("middle"), Some("stay")])),
    ])?;

    // Snapshot 2 (t = 2024-01-03): matches base!
    write_parquet(&s2, vec![
        ("id", i64a(&[1, 2])),
        ("unchanged", stra(&["keep1", "keep2"])),
        ("flt", f64a(&[2.5, f64::NAN])),
        ("zero_sign", f64a(&[0.0, -0.0])), // -0.0 vs 0.0 must match base with no mismatch & no transition!
        ("i64_widen", i64o(&[Some(5_000_000_000), Some(42)])),
        ("flag", boolo(&[Some(true), Some(false)])),
        ("bin", Arc::new(BinaryArray::from(vec![Some(raw_bin1), Some(raw_bin0)]))),
        ("dt", Arc::new(Date32Array::from(vec![Some(19875), Some(19000)]))),
        ("ts_s", Arc::new(TimestampSecondArray::from(vec![ts_b, ts_a]).with_timezone("UTC"))),
        ("ts_ms", Arc::new(TimestampMillisecondArray::from(vec![ts_b * 1_000, ts_a * 1_000]).with_timezone("-05:00"))),
        ("ts_us", Arc::new(TimestampMicrosecondArray::from(vec![ts_b * 1_000_000, ts_a * 1_000_000]).with_timezone("-04:00"))),
        ("ts_ns", Arc::new(TimestampNanosecondArray::from(vec![ts_b * 1_000_000_000, ts_a * 1_000_000_000]))),
        ("dec", Arc::new(Decimal128Array::from(vec![Some(12345i128), Some(-999i128)]).with_precision_and_scale(10, 2)?)),
        ("li", list_i64(&[Some(&[10, 20, 30]), Some(&[1])])),
        ("lf", list_f64(&[Some(&[1.5, f64::NAN, f64::INFINITY]), Some(&[0.0])])),
        ("ls", list_str(&[Some(&["x", "y"]), Some(&["a"])])),
        ("nullable_str", stro(&[None, Some("stay")])),
    ])?;

    let spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "rich": {
                    "snapshots": {
                        "paths": [s0, s1, s2],
                        "times": [
                            "2024-01-01T00:00:00Z",
                            "2024-01-02T00:00:00Z",
                            "2024-01-03T00:00:00Z",
                        ],
                    }
                }
            }
        })
        .to_string(),
    )?;

    let t1 = 1_704_153_600i64; // 2024-01-02
    let t2 = 1_704_240_000i64; // 2024-01-03

    // Mode A: versions
    let report = build_versions(&fix.index, &spec).unwrap_or_else(|e| {
        panic!(
            "build_versions failed: {e:#} | {:?}",
            e.downcast_ref::<VersionsGateError>()
        )
    });
    assert_eq!(report.status, VersionsStatus::Ok);
    assert_eq!(report.tables["rich"].nodes, 1); // Only row 1 mutated; row 2 had NaN==NaN and -0.0==0.0!

    let reader = fix.open()?;
    let rich = reader.table("rich").unwrap();
    let dec = rich.node_data_decoder().unwrap();
    let r1 = node_i64(&rich, 1)?;
    let mut scratch = RowPackDecodeScratch::default();

    let col_idx = |name: &str| {
        dec.context()
            .columns
            .iter()
            .position(|c| c.name == name)
            .unwrap()
    };

    // Check at t < t1 (snapshot 0 values)
    let b_v0 = bytes_at(&rich, r1, t1 - 1)?;
    match dec.decode_column_value(&b_v0, col_idx("flt"), &mut scratch)? {
        ValueRef::Float64(v) => assert!(v.is_nan(), "expected NaN at v0, got {v}"),
        other => panic!("expected Float64, got {other:?}"),
    }
    assert_eq!(
        dec.decode_column_value(&b_v0, col_idx("i64_widen"), &mut scratch)?,
        ValueRef::Int64(7)
    );
    assert_eq!(
        dec.decode_column_value(&b_v0, col_idx("flag"), &mut scratch)?,
        ValueRef::Bool(false)
    );
    assert_eq!(
        dec.decode_column_value(&b_v0, col_idx("bin"), &mut scratch)?,
        ValueRef::Bytes(raw_bin0)
    );
    assert_eq!(
        dec.decode_column_value(&b_v0, col_idx("dt"), &mut scratch)?,
        ValueRef::Date(19000)
    );
    assert_eq!(
        dec.decode_column_value(&b_v0, col_idx("ts_s"), &mut scratch)?,
        ValueRef::Timestamp(ts_a)
    );
    assert_eq!(
        dec.decode_column_value(&b_v0, col_idx("dec"), &mut scratch)?,
        ValueRef::String("1.00")
    );
    assert_eq!(
        dec.decode_column_value(&b_v0, col_idx("li"), &mut scratch)?,
        ValueRef::Int64Array(&[1, 2])
    );
    assert_eq!(
        dec.with_string_array_column(&b_v0, col_idx("ls"), &mut scratch, |xs| {
            xs.iter().map(|s| (*s).to_string()).collect::<Vec<_>>()
        })?,
        Some(vec!["alpha".to_string()])
    );
    assert_eq!(
        dec.decode_column_value(&b_v0, col_idx("nullable_str"), &mut scratch)?,
        ValueRef::Null
    );

    // Check at t1 (snapshot 1 values)
    let b_v1 = bytes_at(&rich, r1, t1)?;
    match dec.decode_column_value(&b_v1, col_idx("flt"), &mut scratch)? {
        ValueRef::Float64(v) => assert!(v.is_infinite() && v.is_sign_positive()),
        other => panic!("expected +inf, got {other:?}"),
    }
    assert_eq!(
        dec.decode_column_value(&b_v1, col_idx("i64_widen"), &mut scratch)?,
        ValueRef::Int64(99)
    );
    assert_eq!(
        dec.decode_column_value(&b_v1, col_idx("nullable_str"), &mut scratch)?,
        ValueRef::String("middle")
    );
    assert_eq!(
        dec.decode_column_value(&b_v1, col_idx("dec"), &mut scratch)?,
        ValueRef::String("5.50")
    );

    // Check at t2 (snapshot 2 == base values)
    let b_v2 = bytes_at(&rich, r1, t2)?;
    assert_eq!(
        dec.decode_column_value(&b_v2, col_idx("flt"), &mut scratch)?,
        ValueRef::Float64(2.5)
    );
    assert_eq!(
        dec.decode_column_value(&b_v2, col_idx("i64_widen"), &mut scratch)?,
        ValueRef::Int64(5_000_000_000)
    );
    assert_eq!(
        dec.decode_column_value(&b_v2, col_idx("bin"), &mut scratch)?,
        ValueRef::Bytes(raw_bin1)
    );
    assert_eq!(
        dec.decode_column_value(&b_v2, col_idx("dec"), &mut scratch)?,
        ValueRef::String("123.45")
    );
    assert_eq!(
        dec.with_string_array_column(&b_v2, col_idx("ls"), &mut scratch, |xs| {
            xs.iter().map(|s| (*s).to_string()).collect::<Vec<_>>()
        })?,
        Some(vec!["x".to_string(), "y".to_string()])
    );
    assert_eq!(
        dec.decode_column_value(&b_v2, col_idx("nullable_str"), &mut scratch)?,
        ValueRef::Null
    );

    // Mode B: event_table (also exercises `project_parquet_columns` pruning `unchanged` and `zero_sign`!)
    let mat = materialize_event_tables(
        &fix.config,
        &spec,
        &fix.dir.path().join("ev_rich"),
        &EventTableOptions::default(),
    )?;
    assert_eq!(mat.report.status, VersionsStatus::Ok);
    // `unchanged` AND `zero_sign` did NOT mutate -> must remain on base table, pruned from rich__events!
    let base_cols_after = col_names(find_tbl(&mat.config, "rich"));
    assert_eq!(base_cols_after, vec!["id", "unchanged", "zero_sign"]);
    let ev_cols = col_names(find_tbl(&mat.config, "rich__events"));
    assert!(!ev_cols.contains(&"unchanged"));
    assert!(!ev_cols.contains(&"zero_sign"));
    assert!(ev_cols.contains(&"bin"));
    assert!(ev_cols.contains(&"dec"));
    assert!(ev_cols.contains(&"li"));
    assert!(ev_cols.contains(&"lf"));
    assert!(ev_cols.contains(&"ls"));
    assert!(ev_cols.contains(&"nullable_str"));

    // Verify native binary bytes, NaN/inf, NULL->middle->NULL, and decimal128 in the materialized Parquet
    let batches = read_batches(&mat.report.tables["rich"].paths)?;
    let mut r1_rows = Vec::new();
    for b in &batches {
        let ids = b.column_by_name("id").unwrap().as_primitive::<Int64Type>();
        let ts = b
            .column_by_name("changed_at")
            .unwrap()
            .as_primitive::<TimestampSecondType>();
        let bin = b.column_by_name("bin").unwrap().as_binary::<i32>();
        let nstr = b.column_by_name("nullable_str").unwrap().as_string::<i32>();
        let flt = b.column_by_name("flt").unwrap().as_primitive::<Float64Type>();
        for i in 0..b.num_rows() {
            if ids.value(i) == 1 {
                r1_rows.push((
                    ts.value(i),
                    bin.value(i).to_vec(),
                    (!nstr.is_null(i)).then(|| nstr.value(i).to_string()),
                    flt.value(i),
                ));
            }
        }
    }
    r1_rows.sort_by_key(|r| r.0);
    assert_eq!(r1_rows.len(), 3);
    assert_eq!(r1_rows[0].1, raw_bin0);
    assert_eq!(r1_rows[0].2, None);
    assert!(r1_rows[0].3.is_nan());
    assert_eq!(r1_rows[1].2.as_deref(), Some("middle"));
    assert!(r1_rows[1].3.is_infinite());
    assert_eq!(r1_rows[2].1, raw_bin1);
    assert_eq!(r1_rows[2].2, None);
    assert_eq!(r1_rows[2].3, 2.5);

    ingest_config(mat.config, &fix.dir.path().join("ev_rich_idx"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// 5. Mutable FKs: nullable int64, float64 large IDs (>= 1e15), None transitions,
//    forward & reverse queries at historical anchor timestamps, both modes
// ---------------------------------------------------------------------------

#[test]
fn mutable_fkeys_nullable_i64_and_large_f64_forward_and_reverse_both_modes() -> Result<()> {
    let big_a: i64 = 1_000_000_000_000_001; // > 1e15, exact in f64 (< 2^53)
    let big_b: i64 = 1_000_000_000_000_002;

    let groups_spec = table_spec(
        "groups",
        "id",
        None,
        &[("id", "int64"), ("label", "string")],
        vec![],
    );
    let orgs_spec = table_spec(
        "orgs",
        "id",
        None,
        &[("id", "int64"), ("org_name", "string")],
        vec![],
    );
    let members_spec = table_spec(
        "members",
        "id",
        Some("created_at"),
        &[
            ("id", "int64"),
            ("group_id", "int64"),
            // Parquet stores pandas-style nullable int64 FK as Float64Array with large IDs >= 1e15!
            ("org_id", "int64"),
            ("role", "string"),
            ("created_at", "timestamp"),
        ],
        vec![
            json!({"src_column": "group_id", "dst_table": "groups", "bidirectional": true}),
            json!({"src_column": "org_id", "dst_table": "orgs", "bidirectional": true}),
        ],
    );

    // Base state (t = 300):
    // m1: group_id=Some(20), org_id=Some(big_b as f64)
    // m2: group_id=None,     org_id=None
    // m3: group_id=Some(10), org_id=Some(big_a as f64) (unmutated!)
    let fix = DualFixture::new(
        vec![
            (
                groups_spec,
                vec![("id", i64a(&[10, 20])), ("label", stra(&["g10", "g20"]))],
            ),
            (
                orgs_spec,
                vec![
                    ("id", i64a(&[big_a, big_b])),
                    ("org_name", stra(&["orgA", "orgB"])),
                ],
            ),
            (
                members_spec,
                vec![
                    ("id", i64a(&[1, 2, 3])),
                    ("group_id", i64o(&[Some(20), None, Some(10)])),
                    ("org_id", f64o(&[Some(big_b as f64), None, Some(big_a as f64)])),
                    ("role", stra(&["lead", "guest", "member"])),
                    ("created_at", ts_s(&[100, 100, 100])),
                ],
            ),
        ],
        2,
    )?;

    // SCD2 timeline for members:
    // m1: [100, 200) group=None,    org=Some(big_a)
    //     [200, 300) group=Some(10), org=None
    //     [300, NULL) group=Some(20), org=Some(big_b)
    // m2: [100, 200) group=Some(10), org=Some(big_a)
    //     [200, 300) group=Some(20), org=Some(big_b)
    //     [300, NULL) group=None,    org=None
    // m3: [100, NULL) unchanged
    let scd2_p = fix.dir.path().join("members_scd2.parquet");
    write_parquet(&scd2_p, vec![
        ("id", i64a(&[1, 1, 1, 2, 2, 2, 3])),
        ("group_id", i64o(&[None, Some(10), Some(20), Some(10), Some(20), None, Some(10)])),
        ("org_id", f64o(&[
            Some(big_a as f64),
            None,
            Some(big_b as f64),
            Some(big_a as f64),
            Some(big_b as f64),
            None,
            Some(big_a as f64),
        ])),
        ("role", stra(&["lead", "lead", "lead", "guest", "guest", "guest", "member"])),
        ("created_at", ts_s(&[100; 7])),
        ("vf", ts_so(&[Some(100), Some(200), Some(300), Some(100), Some(200), Some(300), Some(100)])),
        ("vt", ts_so(&[Some(200), Some(300), None, Some(200), Some(300), None, None])),
    ])?;

    let spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "members": {
                    "scd2": {
                        "paths": [scd2_p],
                        "valid_from": "vf",
                        "valid_to": "vt",
                    }
                }
            }
        })
        .to_string(),
    )?;

    // First verify default allow_mutable_fkeys=false refuses in BOTH modes!
    fix.assert_versions_refused(&spec, &VersionsOptions::default(), reasons::FOREIGN_KEY);
    fix.assert_event_table_refused(
        &spec,
        &fix.dir.path().join("ev_fk_refused"),
        &EventTableOptions::default(),
        reasons::FOREIGN_KEY,
    );

    // Now build with allow_mutable_fkeys=true in versions mode!
    let opts = VersionsOptions {
        allow_mutable_fkeys: true,
        ..Default::default()
    };
    let report = build_versions_with_options(&fix.index, &spec, &opts)?;
    assert_eq!(report.status, VersionsStatus::Ok);
    verify_snapshot_integrity(&fix.index)?;

    let reader = fix.open()?;
    let members = reader.table("members").unwrap();
    let groups = reader.table("groups").unwrap();
    let orgs = reader.table("orgs").unwrap();
    let (m1, m2, m3) = (
        node_i64(&members, 1)?,
        node_i64(&members, 2)?,
        node_i64(&members, 3)?,
    );
    let (g10, g20) = (node_i64(&groups, 10)?, node_i64(&groups, 20)?);
    let (oa, ob) = (node_i64(&orgs, big_a)?, node_i64(&orgs, big_b)?);

    let g_fwd = "members_group_id_to_groups_id";
    let g_rev = "members_group_id_to_groups_id_reverse";
    let o_fwd = "members_org_id_to_orgs_id";
    let o_rev = "members_org_id_to_orgs_id_reverse";

    // Forward checks for nullable int64 FK (group_id)
    assert_eq!(forward_override(&reader, g_fwd, &members, m1, 150)?, Some(None));
    assert_eq!(forward_override(&reader, g_fwd, &members, m1, 250)?, Some(Some((g10, 0))));
    assert_eq!(forward_override(&reader, g_fwd, &members, m1, 350)?, Some(Some((g20, 0))));

    assert_eq!(forward_override(&reader, g_fwd, &members, m2, 150)?, Some(Some((g10, 0))));
    assert_eq!(forward_override(&reader, g_fwd, &members, m2, 250)?, Some(Some((g20, 0))));
    assert_eq!(forward_override(&reader, g_fwd, &members, m2, 350)?, Some(None));

    // Forward checks for large float64 FK (>= 1e15) (org_id)
    assert_eq!(forward_override(&reader, o_fwd, &members, m1, 150)?, Some(Some((oa, 0))));
    assert_eq!(forward_override(&reader, o_fwd, &members, m1, 250)?, Some(None));
    assert_eq!(forward_override(&reader, o_fwd, &members, m1, 350)?, Some(Some((ob, 0))));

    assert_eq!(forward_override(&reader, o_fwd, &members, m2, 150)?, Some(Some((oa, 0))));
    assert_eq!(forward_override(&reader, o_fwd, &members, m2, 250)?, Some(Some((ob, 0))));
    assert_eq!(forward_override(&reader, o_fwd, &members, m2, 350)?, Some(None));

    // Reverse checks for group_id (including unmutated m3 staying on g10 at all times!)
    let mut g10_t150 = vec![m2, m3];
    g10_t150.sort_unstable();
    let mut g10_t250 = vec![m1, m3];
    g10_t250.sort_unstable();
    assert_eq!(reverse_edges_at(&reader, g_rev, &groups, g10, 150)?, g10_t150);
    assert_eq!(reverse_edges_at(&reader, g_rev, &groups, g10, 250)?, g10_t250);
    assert_eq!(reverse_edges_at(&reader, g_rev, &groups, g10, 350)?, vec![m3]);

    assert_eq!(reverse_edges_at(&reader, g_rev, &groups, g20, 150)?, Vec::<u64>::new());
    assert_eq!(reverse_edges_at(&reader, g_rev, &groups, g20, 250)?, vec![m2]);
    assert_eq!(reverse_edges_at(&reader, g_rev, &groups, g20, 350)?, vec![m1]);

    // Reverse checks for large float64 org_id (including unmutated m3 staying on orgA!)
    let mut oa_t150 = vec![m1, m2, m3];
    oa_t150.sort_unstable();
    assert_eq!(reverse_edges_at(&reader, o_rev, &orgs, oa, 150)?, oa_t150);
    assert_eq!(reverse_edges_at(&reader, o_rev, &orgs, oa, 250)?, vec![m3]);
    assert_eq!(reverse_edges_at(&reader, o_rev, &orgs, oa, 350)?, vec![m3]);

    assert_eq!(reverse_edges_at(&reader, o_rev, &orgs, ob, 150)?, Vec::<u64>::new());
    assert_eq!(reverse_edges_at(&reader, o_rev, &orgs, ob, 250)?, vec![m2]);
    assert_eq!(reverse_edges_at(&reader, o_rev, &orgs, ob, 350)?, vec![m1]);

    // Mode B: event_table with allow_mutable_fkeys=true
    let mat = materialize_event_tables(
        &fix.config,
        &spec,
        &fix.dir.path().join("ev_fk_ok"),
        &EventTableOptions {
            allow_mutable_fkeys: true,
            ..Default::default()
        },
    )?;
    assert_eq!(mat.report.status, VersionsStatus::Ok);
    let base_m = find_tbl(&mat.config, "members");
    let ev_m = find_tbl(&mat.config, "members__events");
    // Unmutated `role` stays on base; both FKs move to members__events
    assert_eq!(col_names(base_m), vec!["id", "role", "created_at"]);
    assert!(base_m.fkeys.is_empty());
    assert_eq!(col_names(ev_m), vec!["id", "vf", "group_id", "org_id"]);
    assert_eq!(ev_m.fkeys.len(), 3); // self-fk to members + moved group_id + moved org_id
    ingest_config(mat.config, &fix.dir.path().join("ev_fk_idx"))?;
    Ok(())
}

#[test]
fn lazy_ineligible_fk_refusal_only_triggers_when_mutated() -> Result<()> {
    let mk_fixture = |base_group: i64| -> Result<DualFixture> {
        let groups_dst = table_spec(
            "groups",
            "id",
            None,
            &[("id", "int64"), ("label", "string")],
            vec![],
        );
        let items = table_spec(
            "items",
            "id",
            Some("ts"),
            &[
                ("id", "int64"),
                ("name", "string"),
                ("group_id", "int64"),
                ("w", "float64"),
                ("ts", "timestamp"),
            ],
            // Non-migratable reverse weight sort key on src table makes `group_id` ineligible for mutation.
            vec![json!({
                "src_column": "group_id",
                "dst_table": "groups",
                "bidirectional": true,
                "reverse": {"weight": {"table": "items", "expr": "w", "dtype": "float32"}},
            })],
        );
        DualFixture::new(
            vec![
                (
                    groups_dst,
                    vec![("id", i64a(&[10, 20])), ("label", stra(&["g10", "g20"]))],
                ),
                (
                    items,
                    vec![
                        ("id", i64a(&[1])),
                        ("name", stra(&["after"])),
                        ("group_id", i64a(&[base_group])),
                        ("w", f64a(&[1.0])),
                        ("ts", ts_s(&[100])),
                    ],
                ),
            ],
            1,
        )
    };

    let opts = VersionsOptions {
        allow_mutable_fkeys: true,
        ..Default::default()
    };

    // Case 1: Only `name` mutates; non-migratable FK `group_id` does NOT mutate -> MUST SUCCEED!
    let fix = mk_fixture(10)?;
    let snap_ok = fix.dir.path().join("snap_ok.parquet");
    write_parquet(&snap_ok, vec![
        ("id", i64a(&[1, 1])),
        ("name", stra(&["before", "after"])),
        ("group_id", i64a(&[10, 10])),
        ("w", f64a(&[1.0, 1.0])),
        ("ts", ts_s(&[100, 100])),
        ("snap_ts", ts_s(&[200, 300])),
    ])?;
    let spec_ok = HistorySpec::from_json(
        &json!({"tables": {"items": {"snapshots": {"paths": [snap_ok], "snapshot_time": "snap_ts"}}}})
            .to_string(),
    )?;
    let report = build_versions_with_options(&fix.index, &spec_ok, &opts)?;
    assert_eq!(report.status, VersionsStatus::Ok);

    // Case 2: Non-migratable FK `group_id` DOES mutate -> MUST REFUSE with FOREIGN_KEY in both modes!
    let fix2 = mk_fixture(20)?;
    let snap_bad = fix2.dir.path().join("snap_bad.parquet");
    write_parquet(&snap_bad, vec![
        ("id", i64a(&[1, 1])),
        ("name", stra(&["after", "after"])),
        ("group_id", i64a(&[10, 20])),
        ("w", f64a(&[1.0, 1.0])),
        ("ts", ts_s(&[100, 100])),
        ("snap_ts", ts_s(&[200, 300])),
    ])?;
    let spec_bad = HistorySpec::from_json(
        &json!({"tables": {"items": {"snapshots": {"paths": [snap_bad], "snapshot_time": "snap_ts"}}}})
            .to_string(),
    )?;
    fix2.assert_versions_refused(&spec_bad, &opts, reasons::FOREIGN_KEY);
    fix2.assert_event_table_refused(
        &spec_bad,
        &fix2.dir.path().join("ev_fk_nonmig"),
        &EventTableOptions {
            allow_mutable_fkeys: true,
            ..Default::default()
        },
        reasons::FOREIGN_KEY,
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 6. Comprehensive Refusals & Edge Cases (both modes)
// ---------------------------------------------------------------------------

#[test]
fn state_history_refusals_and_edge_cases_both_modes() -> Result<()> {
    let cols = &[
        ("id", "int64"),
        ("name", "string"),
        ("score", "float64"),
        ("signup_ts", "timestamp"),
    ];
    let base = vec![
        ("id", i64a(&[1, 2])),
        ("name", stra(&["anna", "bob"])),
        ("score", f64a(&[10.0, 20.0])),
        ("signup_ts", ts_s(&[500, 500])),
    ];
    let fix = DualFixture::new(
        vec![(table_spec("users", "id", Some("signup_ts"), cols, vec![]), base)],
        2,
    )?;
    let v_def = VersionsOptions::default();
    let e_def = EventTableOptions::default();

    let assert_both = |label: &str, spec: &HistorySpec, reason: &str| {
        fix.assert_versions_refused(spec, &v_def, reason);
        fix.assert_event_table_refused(
            spec,
            &fix.dir.path().join(format!("ev_ref_{label}")),
            &e_def,
            reason,
        );
    };

    // 6a. NEW_ROW: missing base key
    let p = fix.dir.path().join("new_row.parquet");
    write_parquet(&p, vec![
        ("id", i64a(&[999])),
        ("name", stra(&["ghost"])),
        ("score", f64a(&[1.0])),
        ("signup_ts", ts_s(&[500])),
        ("ts", ts_s(&[600])),
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p], "snapshot_time": "ts"}}}})
            .to_string(),
    )?;
    assert_both("new_row", &spec, reasons::NEW_ROW);

    // 6b. NEW_ROW: NULL primary key
    let p = fix.dir.path().join("null_pk.parquet");
    write_parquet(&p, vec![
        ("id", i64o(&[None])),
        ("name", stra(&["nobody"])),
        ("score", f64a(&[1.0])),
        ("signup_ts", ts_s(&[500])),
        ("ts", ts_s(&[600])),
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p], "snapshot_time": "ts"}}}})
            .to_string(),
    )?;
    assert_both("null_pk", &spec, reasons::NEW_ROW);

    // 6c. LAST_VALUE_MISMATCH
    let p = fix.dir.path().join("last_mismatch.parquet");
    write_parquet(&p, vec![
        ("id", i64a(&[1, 1])),
        ("name", stra(&["ann", "wrong_latest"])),
        ("score", f64a(&[10.0, 10.0])),
        ("signup_ts", ts_s(&[500, 500])),
        ("ts", ts_s(&[600, 700])),
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p], "snapshot_time": "ts"}}}})
            .to_string(),
    )?;
    assert_both("last_mismatch", &spec, reasons::LAST_VALUE_MISMATCH);

    // 6d. Duplicate PK within a single dated snapshot & within a timestamped snapshot
    let p0 = fix.dir.path().join("dup_snap0.parquet");
    write_parquet(&p0, vec![
        ("id", i64a(&[1, 1])),
        ("name", stra(&["anna", "anna"])),
        ("score", f64a(&[10.0, 10.0])),
        ("signup_ts", ts_s(&[500, 500])),
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p0], "times": ["2024-01-01"]}}}})
            .to_string(),
    )?;
    assert_both("dup_dated", &spec, reasons::DUPLICATE_CELL_TIME);

    let p = fix.dir.path().join("dup_ts_snap.parquet");
    write_parquet(&p, vec![
        ("id", i64a(&[1, 1])),
        ("name", stra(&["anna", "anna"])),
        ("score", f64a(&[10.0, 10.0])),
        ("signup_ts", ts_s(&[500, 500])),
        ("ts", ts_s(&[600, 600])),
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p], "snapshot_time": "ts"}}}})
            .to_string(),
    )?;
    assert_both("dup_ts", &spec, reasons::DUPLICATE_CELL_TIME);

    // 6e. Intermediate snapshot gap & key missing from latest snapshot -> END_TIME
    let g0 = fix.dir.path().join("gap0.parquet");
    let g1 = fix.dir.path().join("gap1.parquet");
    let g2 = fix.dir.path().join("gap2.parquet");
    write_parquet(&g0, vec![
        ("id", i64a(&[1, 2])),
        ("name", stra(&["ann", "bob"])),
        ("score", f64a(&[10.0, 20.0])),
        ("signup_ts", ts_s(&[500, 500])),
    ])?;
    write_parquet(&g1, vec![
        ("id", i64a(&[2])), // key 1 missing from intermediate snapshot!
        ("name", stra(&["bob"])),
        ("score", f64a(&[20.0])),
        ("signup_ts", ts_s(&[500])),
    ])?;
    write_parquet(&g2, vec![
        ("id", i64a(&[1, 2])),
        ("name", stra(&["anna", "bob"])),
        ("score", f64a(&[10.0, 20.0])),
        ("signup_ts", ts_s(&[500, 500])),
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {
            "paths": [g0, g1, g2],
            "times": ["2024-01-01", "2024-01-02", "2024-01-03"]
        }}}})
        .to_string(),
    )?;
    assert_both("interm_gap", &spec, reasons::END_TIME);

    let m_last = fix.dir.path().join("missing_latest.parquet");
    write_parquet(&m_last, vec![
        ("id", i64a(&[2])), // key 1 missing from latest snapshot!
        ("name", stra(&["bob"])),
        ("score", f64a(&[20.0])),
        ("signup_ts", ts_s(&[500])),
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {
            "paths": [g0, m_last],
            "times": ["2024-01-01", "2024-01-02"]
        }}}})
        .to_string(),
    )?;
    assert_both("missing_latest", &spec, reasons::END_TIME);

    // 6f. SCD2 gap (valid_to < next valid_from -> END_TIME)
    let p = fix.dir.path().join("scd2_gap.parquet");
    write_parquet(&p, vec![
        ("id", i64a(&[1, 1])),
        ("name", stra(&["ann", "anna"])),
        ("score", f64a(&[10.0, 10.0])),
        ("signup_ts", ts_s(&[500, 500])),
        ("vf", ts_so(&[Some(500), Some(800)])),
        ("vt", ts_so(&[Some(700), None])), // 700 < 800 -> gap!
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"scd2": {"paths": [p], "valid_from": "vf", "valid_to": "vt"}}}})
            .to_string(),
    )?;
    assert_both("scd2_gap", &spec, reasons::END_TIME);

    // 6g. SCD2 inverted valid_to < valid_from -> UNPARSABLE
    let p = fix.dir.path().join("scd2_inv.parquet");
    write_parquet(&p, vec![
        ("id", i64a(&[1])),
        ("name", stra(&["anna"])),
        ("score", f64a(&[10.0])),
        ("signup_ts", ts_s(&[500])),
        ("vf", ts_so(&[Some(800)])),
        ("vt", ts_so(&[Some(700)])),
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"scd2": {"paths": [p], "valid_from": "vf", "valid_to": "vt"}}}})
            .to_string(),
    )?;
    assert_both("scd2_inv", &spec, reasons::UNPARSABLE);

    // 6h. SCD2 NULL valid_from -> UNPARSABLE
    let p = fix.dir.path().join("scd2_null_vf.parquet");
    write_parquet(&p, vec![
        ("id", i64a(&[1])),
        ("name", stra(&["anna"])),
        ("score", f64a(&[10.0])),
        ("signup_ts", ts_s(&[500])),
        ("vf", ts_so(&[None])),
        ("vt", ts_so(&[None])),
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"scd2": {"paths": [p], "valid_from": "vf", "valid_to": "vt"}}}})
            .to_string(),
    )?;
    assert_both("scd2_null_vf", &spec, reasons::UNPARSABLE);

    // 6i. COLUMN_MISMATCH (missing base column) & NEW_COLUMN (extra column) & ignore_columns
    let p_miss = fix.dir.path().join("col_miss.parquet");
    write_parquet(&p_miss, vec![
        ("id", i64a(&[1])),
        ("name", stra(&["anna"])),
        // missing `score` and `signup_ts`
        ("ts", ts_s(&[600])),
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p_miss], "snapshot_time": "ts"}}}})
            .to_string(),
    )?;
    assert_both("col_miss", &spec, reasons::COLUMN_MISMATCH);

    let p_extra = fix.dir.path().join("col_extra.parquet");
    write_parquet(&p_extra, vec![
        ("id", i64a(&[1, 1])),
        ("name", stra(&["ann", "anna"])),
        ("score", f64a(&[999.0, 999.0])), // differs from base 10.0!
        ("signup_ts", ts_s(&[500, 500])),
        ("extra_meta", stra(&["m0", "m1"])),
        ("ts", ts_s(&[600, 700])),
    ])?;
    let spec_extra = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p_extra], "snapshot_time": "ts"}}}})
            .to_string(),
    )?;
    assert_both("new_col", &spec_extra, reasons::NEW_COLUMN);

    // Adding both `extra_meta` and `score` to ignore_columns makes it succeed cleanly!
    let spec_ignored = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {
            "paths": [p_extra],
            "snapshot_time": "ts",
            "ignore_columns": ["extra_meta", "score"],
        }}}})
        .to_string(),
    )?;
    let mat_ign = materialize_event_tables(
        &fix.config,
        &spec_ignored,
        &fix.dir.path().join("ev_ign_ok"),
        &e_def,
    )?;
    assert_eq!(mat_ign.report.status, VersionsStatus::Ok);
    assert_eq!(mat_ign.report.tables["users"].mutated_columns, vec!["name"]);
    assert!(col_names(find_tbl(&mat_ign.config, "users")).contains(&"score"));

    // 6j. NOT_AFTER_CREATE_TIME (transition at tick <= create_time)
    let p_ct = fix.dir.path().join("not_after_ct.parquet");
    write_parquet(&p_ct, vec![
        ("id", i64a(&[1, 1])),
        ("name", stra(&["ann", "anna"])),
        ("score", f64a(&[10.0, 10.0])),
        ("signup_ts", ts_s(&[500, 500])),
        ("ts", ts_s(&[400, 500])), // transition at 500 == create_time 500!
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p_ct], "snapshot_time": "ts"}}}})
            .to_string(),
    )?;
    assert_both("not_after_ct", &spec, reasons::NOT_AFTER_CREATE_TIME);

    // Sub-tick NOT_AFTER_CREATE_TIME in event_table mode (create=500.5s, transition=500.2s)
    let ms_fix = DualFixture::new(
        vec![(
            table_spec(
                "users",
                "id",
                Some("signup_ts"),
                &[("id", "int64"), ("name", "string"), ("signup_ts", "timestamp")],
                vec![],
            ),
            vec![
                ("id", i64a(&[1])),
                ("name", stra(&["anna"])),
                ("signup_ts", ts_ms(&[500_500])),
            ],
        )],
        1,
    )?;
    let p_sub = ms_fix.dir.path().join("sub_ct.parquet");
    write_parquet(&p_sub, vec![
        ("id", i64a(&[1, 1])),
        ("name", stra(&["ann", "anna"])),
        ("signup_ts", ts_ms(&[500_500, 500_500])),
        ("ts", ts_ms(&[400_000, 500_200])), // 500.2s < 500.5s!
    ])?;
    let spec_sub = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p_sub], "snapshot_time": "ts"}}}})
            .to_string(),
    )?;
    ms_fix.assert_event_table_refused(
        &spec_sub,
        &ms_fix.dir.path().join("ev_sub_ct"),
        &e_def,
        reasons::NOT_AFTER_CREATE_TIME,
    );

    // 6k. Immutable CREATE_TIME column mutation -> CREATE_TIME
    let p_mut_ct = fix.dir.path().join("mut_ct.parquet");
    write_parquet(&p_mut_ct, vec![
        ("id", i64a(&[1, 1])),
        ("name", stra(&["anna", "anna"])),
        ("score", f64a(&[10.0, 10.0])),
        ("signup_ts", ts_s(&[400, 500])), // signup_ts changed!
        ("ts", ts_s(&[600, 700])),
    ])?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p_mut_ct], "snapshot_time": "ts"}}}})
            .to_string(),
    )?;
    assert_both("mut_ct", &spec, reasons::CREATE_TIME);

    // 6l. max_versions_per_node enforcement & override
    let p_cap = fix.dir.path().join("cap.parquet");
    write_parquet(&p_cap, vec![
        ("id", i64a(&[1, 1, 1, 1])),
        ("name", stra(&["v0", "v1", "v2", "anna"])),
        ("score", f64a(&[10.0, 10.0, 10.0, 10.0])),
        ("signup_ts", ts_s(&[500, 500, 500, 500])),
        ("ts", ts_s(&[600, 700, 800, 900])), // 3 transitions -> 3 version ticks
    ])?;
    let spec_cap = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p_cap], "snapshot_time": "ts"}}}})
            .to_string(),
    )?;
    fix.assert_versions_refused(
        &spec_cap,
        &VersionsOptions {
            max_versions_per_node: Some(2),
            ..Default::default()
        },
        reasons::TOO_MANY_VERSIONS_PER_NODE,
    );
    // Raising cap to 3 succeeds!
    let ok = build_versions_with_options(
        &fix.index,
        &spec_cap,
        &VersionsOptions {
            max_versions_per_node: Some(3),
            ..Default::default()
        },
    )?;
    assert_eq!(ok.status, VersionsStatus::Ok);

    // 6m. No-op history in event_table mode creates no event table and leaves config unchanged
    let p_noop = fix.dir.path().join("noop.parquet");
    write_parquet(&p_noop, vec![
        ("id", i64a(&[1, 2])),
        ("name", stra(&["anna", "bob"])),
        ("score", f64a(&[10.0, 20.0])),
        ("signup_ts", ts_s(&[500, 500])),
        ("ts", ts_s(&[600, 600])),
    ])?;
    let spec_noop = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p_noop], "snapshot_time": "ts"}}}})
            .to_string(),
    )?;
    let mat_noop = materialize_event_tables(
        &fix.config,
        &spec_noop,
        &fix.dir.path().join("ev_noop"),
        &e_def,
    )?;
    assert_eq!(mat_noop.report.status, VersionsStatus::Ok);
    assert!(mat_noop.report.tables.is_empty());
    assert_eq!(mat_noop.config.tables.len(), 1);
    Ok(())
}

// ---------------------------------------------------------------------------
// 7. Tight `mem_budget_mb = 1` forcing multi-run external KWayMerge spill
//    in BOTH `versions` and `event_table` modes
// ---------------------------------------------------------------------------

#[test]
fn tight_mem_budget_forces_external_kway_merge_both_modes() -> Result<()> {
    // 2,500 entities x 3 snapshots x ~300-byte payload > 2.2 MB per shard/bucket,
    // comfortably exceeding 1 MB (`mem_budget_mb = 1`, base/state split = 512 KB)
    // so BOTH BaseRec and StateShardRec/StateKeyRec spill multiple sorted runs into KWayMerge!
    const N: usize = 2_500;
    let pad = "p".repeat(260);
    let ids: Vec<i64> = (0..N as i64).collect();
    let v0_vals: Vec<String> = (0..N).map(|i| format!("v0-{i:05}-{pad}")).collect();
    let v1_vals: Vec<String> = (0..N).map(|i| format!("v1-{i:05}-{pad}")).collect();
    let v2_vals: Vec<String> = (0..N).map(|i| format!("v2-{i:05}-{pad}")).collect();
    let kept: Vec<String> = (0..N).map(|i| format!("stay-{i:05}")).collect();
    let ct: Vec<i64> = vec![100; N];

    let cols = &[
        ("id", "int64"),
        ("payload", "string"),
        ("kept", "string"),
        ("signup_ts", "timestamp"),
    ];
    let fix = DualFixture::new(
        vec![(
            table_spec("docs", "id", Some("signup_ts"), cols, vec![]),
            vec![
                ("id", i64a(&ids)),
                ("payload", Arc::new(StringArray::from(v2_vals.clone()))),
                ("kept", Arc::new(StringArray::from(kept.clone()))),
                ("signup_ts", ts_s(&ct)),
            ],
        )],
        1, // single shard -> all ~2.2 MB of StateShardRecs hit 1 MB budget!
    )?;

    // Write snapshots in scrambled key order across multiple row groups.
    let perm: Vec<usize> = (0..N).rev().collect();
    let write_snap = |path: &Path, vals: &[String]| -> Result<()> {
        let p_ids: Vec<i64> = perm.iter().map(|&i| ids[i]).collect();
        let p_vals: Vec<&str> = perm.iter().map(|&i| vals[i].as_str()).collect();
        let p_kept: Vec<&str> = perm.iter().map(|&i| kept[i].as_str()).collect();
        write_parquet_rg(
            path,
            vec![
                ("id", i64a(&p_ids)),
                ("payload", stra(&p_vals)),
                ("kept", stra(&p_kept)),
                ("signup_ts", ts_s(&ct)),
            ],
            Some(500),
        )
    };

    let s0 = fix.dir.path().join("spill_s0.parquet");
    let s1 = fix.dir.path().join("spill_s1.parquet");
    let s2 = fix.dir.path().join("spill_s2.parquet");
    write_snap(&s0, &v0_vals)?;
    write_snap(&s1, &v1_vals)?;
    write_snap(&s2, &v2_vals)?;

    let t1 = 1_704_153_600i64; // 2024-01-02
    let t2 = 1_704_240_000i64; // 2024-01-03

    let spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "docs": {
                    "snapshots": {
                        "paths": [s2, s0, s1],
                        "times": [
                            "2024-01-03T00:00:00Z",
                            "2024-01-01T00:00:00Z",
                            "2024-01-02T00:00:00Z",
                        ],
                    }
                }
            }
        })
        .to_string(),
    )?;

    // Mode A: versions with mem_budget_mb = 1
    let report = build_versions_with_options(
        &fix.index,
        &spec,
        &VersionsOptions {
            mem_budget_mb: Some(1),
            ..Default::default()
        },
    )?;
    assert_eq!(report.status, VersionsStatus::Ok);
    assert_eq!(report.tables["docs"].nodes, N as u64);
    assert_eq!(report.tables["docs"].changes, (N * 2) as u64);
    verify_snapshot_integrity(&fix.index)?;

    // No leftover spill directories in index_dir!
    for entry in fs::read_dir(&fix.index)? {
        let name = entry?.file_name();
        let s = name.to_string_lossy();
        assert!(!s.starts_with(".versions-state-spill-"), "leftover spill dir {s}");
    }

    // Spot-check versioned reads across the full ID range
    let reader = fix.open()?;
    let docs = reader.table("docs").unwrap();
    for sample_id in [0i64, 1, 777, 1234, (N - 1) as i64] {
        let nid = node_i64(&docs, sample_id)?;
        let idx = sample_id as usize;
        assert_eq!(row_json_at(&docs, nid, t1 - 1)?["payload"], v0_vals[idx]);
        assert_eq!(row_json_at(&docs, nid, t1)?["payload"], v1_vals[idx]);
        assert_eq!(row_json_at(&docs, nid, t2)?["payload"], v2_vals[idx]);
    }

    // Mode B: event_table with mem_budget_mb = 1 and partitions = Some(1)
    let ev_out = fix.dir.path().join("ev_spill");
    let mat = materialize_event_tables(
        &fix.config,
        &spec,
        &ev_out,
        &EventTableOptions {
            partitions: Some(1),
            mem_budget_mb: Some(1),
            ..Default::default()
        },
    )?;
    assert_eq!(mat.report.status, VersionsStatus::Ok);
    let summary = &mat.report.tables["docs"];
    assert_eq!(summary.base_rows, N as u64);
    assert_eq!(summary.versioned_nodes, N as u64);
    assert_eq!(summary.changes, (N * 2) as u64);
    assert_eq!(summary.event_rows, (N * 3) as u64);
    assert_eq!(col_names(find_tbl(&mat.config, "docs")), vec!["id", "kept", "signup_ts"]);
    assert_eq!(
        col_names(find_tbl(&mat.config, "docs__events")),
        vec!["id", "changed_at", "payload"]
    );

    // Verify all 3*N rows round-tripped with exact values!
    let mut total_rows = 0usize;
    let mut checked_samples = 0usize;
    for b in read_batches(&summary.paths)? {
        let b_ids = b.column_by_name("id").unwrap().as_primitive::<Int64Type>();
        let b_ts = b
            .column_by_name("changed_at")
            .unwrap()
            .as_primitive::<TimestampSecondType>();
        let b_pay = b.column_by_name("payload").unwrap().as_string::<i32>();
        total_rows += b.num_rows();
        for i in 0..b.num_rows() {
            let id = b_ids.value(i);
            if id == 0 || id == 1234 || id == (N - 1) as i64 {
                let idx = id as usize;
                let expected = match b_ts.value(i) {
                    100 => &v0_vals[idx],
                    t if t == t1 => &v1_vals[idx],
                    t if t == t2 => &v2_vals[idx],
                    other => panic!("unexpected timestamp {other}"),
                };
                assert_eq!(b_pay.value(i), expected.as_str());
                checked_samples += 1;
            }
        }
    }
    assert_eq!(total_rows, N * 3);
    assert_eq!(checked_samples, 9);
    // Verify Arrow schema of pruned parquet matches expected column types
    let first_b = read_batches(&summary.paths)?.into_iter().next().unwrap();
    assert_eq!(first_b.schema().fields().len(), 3);
    assert_eq!(first_b.schema().field(2).data_type(), &DataType::Utf8);
    Ok(())
}

// ---------------------------------------------------------------------------
// 8. Regression tests for review fixes
// ---------------------------------------------------------------------------

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_files_recursive(&path, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

#[test]
fn lazy_versions_writer_creates_no_orphan_files_when_no_mutations() -> Result<()> {
    let cols = &[("id", "int64"), ("name", "string"), ("score", "float64")];
    let base = vec![
        ("id", i64a(&[1, 2, 3, 4])),
        ("name", stra(&["a", "b", "c", "d"])),
        ("score", f64a(&[1.0, 2.0, 3.0, 4.0])),
    ];
    let fix = DualFixture::new(
        vec![(table_spec("users", "id", None, cols, vec![]), base)],
        2,
    )?;

    let s0 = fix.dir.path().join("single_s0.parquet");
    let s1 = fix.dir.path().join("single_s1.parquet");
    for p in [&s0, &s1] {
        write_parquet(
            p,
            vec![
                ("id", i64a(&[1, 2, 3, 4])),
                ("name", stra(&["a", "b", "c", "d"])),
                ("score", f64a(&[1.0, 2.0, 3.0, 4.0])),
            ],
        )?;
    }

    // Single snapshot -> 0 mutations, 0 orphan files, no empty table dir under versions/
    let single_spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "users": {
                    "snapshots": {
                        "paths": [s0],
                        "times": ["2024-01-02T00:00:00Z"],
                    }
                }
            }
        })
        .to_string(),
    )?;
    let r1 = build_versions(&fix.index, &single_spec)?;
    assert_eq!(r1.status, VersionsStatus::Ok);
    assert_eq!(r1.tables["users"].nodes, 0);
    assert_eq!(r1.tables["users"].changes, 0);
    verify_snapshot_integrity(&fix.index)?;

    let versions_dir = fix.index.join("versions");
    assert!(
        !versions_dir.join("users").exists(),
        "no empty table directory should exist under versions/ when 0 nodes mutated"
    );
    let mut files = Vec::new();
    collect_files_recursive(&versions_dir, &mut files)?;
    assert!(
        files
            .iter()
            .all(|p| !p.ends_with("offsets.bin") && !p.ends_with("versions.bin")),
        "unexpected orphan version files: {files:?}"
    );

    // Two identical snapshots -> still 0 mutations, 0 orphan files
    let dup_spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "users": {
                    "snapshots": {
                        "paths": [s0, s1],
                        "times": ["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
                    }
                }
            }
        })
        .to_string(),
    )?;
    let r2 = build_versions(&fix.index, &dup_spec)?;
    assert_eq!(r2.status, VersionsStatus::Ok);
    assert_eq!(r2.tables["users"].nodes, 0);
    assert_eq!(r2.tables["users"].changes, 0);
    verify_snapshot_integrity(&fix.index)?;
    assert!(!versions_dir.join("users").exists());
    files.clear();
    collect_files_recursive(&versions_dir, &mut files)?;
    assert!(
        files
            .iter()
            .all(|p| !p.ends_with("offsets.bin") && !p.ends_with("versions.bin")),
        "unexpected orphan version files after identical snapshots: {files:?}"
    );

    // Mutate only a single node (so only 1 of 2 shards has mutated nodes) ->
    // the unmutated shard must NOT have an orphan shard directory / offsets.bin!
    let reader = fix.open()?;
    let users = reader.table("users").unwrap();
    let u1 = node_i64(&users, 1)?;
    let (mut_shard, _) = users.shard_for_node(u1).unwrap();
    let other_shard = 1 - mut_shard;
    drop(reader);

    let s0_one = fix.dir.path().join("one_s0.parquet");
    write_parquet(
        &s0_one,
        vec![
            ("id", i64a(&[1, 2, 3, 4])),
            ("name", stra(&["a_old", "b", "c", "d"])),
            ("score", f64a(&[1.0, 2.0, 3.0, 4.0])),
        ],
    )?;
    let one_spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "users": {
                    "snapshots": {
                        "paths": [s0_one, s1],
                        "times": ["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
                    }
                }
            }
        })
        .to_string(),
    )?;
    let r3 = build_versions(&fix.index, &one_spec)?;
    assert_eq!(r3.status, VersionsStatus::Ok);
    assert_eq!(r3.tables["users"].nodes, 1);
    verify_snapshot_integrity(&fix.index)?;
    assert!(versions_dir
        .join("users")
        .join(format!("shard-{mut_shard:05}"))
        .join("offsets.bin")
        .exists());
    assert!(
        !versions_dir
            .join("users")
            .join(format!("shard-{other_shard:05}"))
            .exists(),
        "unmutated shard-{other_shard:05} must not have orphan files"
    );
    Ok(())
}

#[test]
fn scd2_sentinel_timestamps_outside_1677_2262_both_clocks_and_modes() -> Result<()> {
    let cols = &[("id", "int64"), ("tier", "string"), ("region", "string")];
    let t_u1_s = 1_704_153_600i64; // 2024-01-02T00:00:00Z
    let t_u2_s = 1_704_240_000i64; // 2024-01-03T00:00:00Z
    let t_u3_s = 1_704_326_400i64; // 2024-01-04T00:00:00Z

    for (unit_name, is_nanos) in [("nanoseconds", true), ("seconds", false)] {
        let base = vec![
            ("id", i64a(&[1, 2, 3, 4])),
            ("tier", stra(&["gold", "pro", "enterprise", "free"])),
            ("region", stra(&["US", "EU", "APAC", "US"])),
        ];
        let fix = DualFixture::new_with_unit(
            vec![(table_spec("users", "id", None, cols, vec![]), base)],
            2,
            Some(unit_name),
        )?;

        let scd_path = fix.dir.path().join("scd2_sentinels.parquet");
        write_parquet(
            &scd_path,
            vec![
                ("id", i64a(&[1, 1, 2, 2, 3, 3, 4])),
                (
                    "tier",
                    stra(&["bronze", "gold", "basic", "pro", "starter", "enterprise", "free"]),
                ),
                ("region", stra(&["US", "US", "EU", "EU", "APAC", "APAC", "US"])),
                (
                    "valid_from",
                    stra(&[
                        "1600-01-01 12:30:00",
                        "2024-01-02 00:00:00",
                        "0001-01-01",
                        "2024-01-03 00:00:00",
                        "1900-01-01",
                        "2024-01-04 00:00:00",
                        "1600-01-01 12:30:00",
                    ]),
                ),
                (
                    "valid_to",
                    stro(&[
                        Some("2024-01-02 00:00:00"),
                        Some("9999-12-31 23:59:59"),
                        Some("2024-01-03 00:00:00"),
                        Some("2300-01-01 18:00:00"),
                        Some("2024-01-04 00:00:00"),
                        None,
                        Some("9999-12-31 23:59:59"),
                    ]),
                ),
            ],
        )?;

        let spec = HistorySpec::from_json(
            &json!({
                "tables": {
                    "users": {
                        "scd2": {
                            "paths": [scd_path],
                            "valid_from": "valid_from",
                            "valid_to": "valid_to",
                        }
                    }
                }
            })
            .to_string(),
        )?;

        let scale = if is_nanos { 1_000_000_000i64 } else { 1i64 };
        let t_u1 = t_u1_s * scale;
        let t_u2 = t_u2_s * scale;
        let t_u3 = t_u3_s * scale;

        // Mode A: versions
        let report = build_versions(&fix.index, &spec)?;
        assert_eq!(report.status, VersionsStatus::Ok, "unit={unit_name}");
        assert_eq!(report.tables["users"].nodes, 3);
        assert_eq!(report.tables["users"].changes, 3);
        verify_snapshot_integrity(&fix.index)?;

        let reader = fix.open()?;
        let users = reader.table("users").unwrap();
        let u1 = node_i64(&users, 1)?;
        let u2 = node_i64(&users, 2)?;
        let u3 = node_i64(&users, 3)?;
        let u4 = node_i64(&users, 4)?;
        assert_eq!(row_json_at(&users, u1, t_u1 - 1)?["tier"], "bronze");
        assert_eq!(row_json_at(&users, u1, t_u1)?["tier"], "gold");
        assert_eq!(row_json_at(&users, u2, t_u2 - 1)?["tier"], "basic");
        assert_eq!(row_json_at(&users, u2, t_u2)?["tier"], "pro");
        assert_eq!(row_json_at(&users, u3, t_u3 - 1)?["tier"], "starter");
        assert_eq!(row_json_at(&users, u3, t_u3)?["tier"], "enterprise");
        assert_eq!(row_json_at(&users, u4, 0)?["tier"], "free");

        // Mode B: event_table (timeless table: v0 sentinels must NOT fail or poison v0_timestamp!)
        let ev_out = fix.dir.path().join(format!("ev_{unit_name}"));
        let mat = materialize_event_tables(
            &fix.config,
            &spec,
            &ev_out,
            &EventTableOptions {
                partitions: Some(2),
                ..Default::default()
            },
        )?;
        assert_eq!(mat.report.status, VersionsStatus::Ok, "unit={unit_name}");
        let summary = &mat.report.tables["users"];
        assert_eq!(
            summary.v0_timestamp,
            Some(0),
            "v0 sentinels must not poison timeless_v0_ts for unit={unit_name}"
        );
        assert_eq!(summary.mutated_columns, vec!["tier"]);
        assert_eq!(summary.event_rows, 7);

        let mut rows: Vec<(i64, i64, String)> = Vec::new();
        for b in read_batches(&summary.paths)? {
            let ids = b.column_by_name("id").unwrap().as_primitive::<Int64Type>();
            let tiers = b.column_by_name("tier").unwrap().as_string::<i32>();
            let ts_col = b.column_by_name("valid_from").unwrap();
            for i in 0..b.num_rows() {
                let ts = if is_nanos {
                    ts_col.as_primitive::<TimestampNanosecondType>().value(i)
                } else {
                    ts_col.as_primitive::<TimestampSecondType>().value(i)
                };
                assert_ne!(ts, i64::MIN, "unpatched v0 sentinel found");
                rows.push((ids.value(i), ts, tiers.value(i).to_string()));
            }
        }
        rows.sort();
        assert_eq!(
            rows,
            vec![
                (1, 0, "bronze".into()),
                (1, t_u1, "gold".into()),
                (2, 0, "basic".into()),
                (2, t_u2, "pro".into()),
                (3, 0, "starter".into()),
                (3, t_u3, "enterprise".into()),
                (4, 0, "free".into()),
            ]
        );

        // Also test all_mutated == true with a pre-1970 transition so v0_ts != 0 AND
        // Pass 3 patches even when every candidate column mutates!
        let scd_all_mut = fix.dir.path().join(format!("scd2_all_mut_{unit_name}.parquet"));
        let pre1970_s = -60i64; // 1969-12-31T23:59:00Z
        let pre1970_tick = pre1970_s * scale;
        write_parquet(
            &scd_all_mut,
            vec![
                ("id", i64a(&[1, 1, 2, 3, 4])),
                ("tier", stra(&["bronze", "gold", "pro", "enterprise", "free"])),
                ("region", stra(&["CA", "US", "EU", "APAC", "US"])),
                (
                    "valid_from",
                    stra(&[
                        "0001-01-01",
                        "1969-12-31 23:59:00",
                        "1900-01-01",
                        "1600-01-01 12:30:00",
                        "1900-01-01",
                    ]),
                ),
                (
                    "valid_to",
                    stro(&[
                        Some("1969-12-31 23:59:00"),
                        Some("9999-12-31 23:59:59"),
                        Some("9999-12-31 23:59:59"),
                        Some("2300-01-01 18:00:00"),
                        None,
                    ]),
                ),
            ],
        )?;
        let spec_all_mut = HistorySpec::from_json(
            &json!({
                "tables": {
                    "users": {
                        "scd2": {
                            "paths": [scd_all_mut],
                            "valid_from": "valid_from",
                            "valid_to": "valid_to",
                        }
                    }
                }
            })
            .to_string(),
        )?;
        let ev_all_out = fix.dir.path().join(format!("ev_all_{unit_name}"));
        let mat_all = materialize_event_tables(
            &fix.config,
            &spec_all_mut,
            &ev_all_out,
            &EventTableOptions::default(),
        )?;
        assert_eq!(mat_all.report.status, VersionsStatus::Ok);
        let s_all = &mat_all.report.tables["users"];
        assert_eq!(s_all.v0_timestamp, Some(pre1970_tick - 1));
        for b in read_batches(&s_all.paths)? {
            let ts_col = b.column_by_name("valid_from").unwrap();
            for i in 0..b.num_rows() {
                let ts = if is_nanos {
                    ts_col.as_primitive::<TimestampNanosecondType>().value(i)
                } else {
                    ts_col.as_primitive::<TimestampSecondType>().value(i)
                };
                assert!(
                    ts == pre1970_tick - 1 || ts == pre1970_tick,
                    "unexpected patched timestamp {ts} for unit={unit_name}"
                );
            }
        }
    }

    // Regression check for read_ts_cell_ns time-of-day preservation & integer rejection:
    // 1) Inverted valid_to < valid_from on same calendar day outside 1677..2262 MUST refuse UNPARSABLE
    //    (would have been missed if get_date truncated time-of-day to 00:00:00!).
    // 2) Integer timestamp column MUST refuse UNPARSABLE (must not fall back to get_date).
    let base = vec![
        ("id", i64a(&[1])),
        ("tier", stra(&["gold"])),
        ("region", stra(&["US"])),
    ];
    let fix = DualFixture::new(
        vec![(table_spec("users", "id", None, cols, vec![]), base)],
        1,
    )?;

    let p_inv_hi = fix.dir.path().join("inv_9999.parquet");
    write_parquet(
        &p_inv_hi,
        vec![
            ("id", i64a(&[1])),
            ("tier", stra(&["gold"])),
            ("region", stra(&["US"])),
            ("vf", stra(&["9999-12-31 23:59:59"])),
            ("vt", stra(&["9999-12-31 12:00:00"])),
        ],
    )?;
    let spec_inv_hi = HistorySpec::from_json(
        &json!({"tables": {"users": {"scd2": {"paths": [p_inv_hi], "valid_from": "vf", "valid_to": "vt"}}}})
            .to_string(),
    )?;
    fix.assert_versions_refused(&spec_inv_hi, &VersionsOptions::default(), reasons::UNPARSABLE);
    fix.assert_event_table_refused(
        &spec_inv_hi,
        &fix.dir.path().join("ev_inv_hi"),
        &EventTableOptions::default(),
        reasons::UNPARSABLE,
    );

    let p_inv_lo = fix.dir.path().join("inv_1600.parquet");
    write_parquet(
        &p_inv_lo,
        vec![
            ("id", i64a(&[1])),
            ("tier", stra(&["gold"])),
            ("region", stra(&["US"])),
            ("vf", stra(&["1600-01-01 12:30:00"])),
            ("vt", stra(&["1600-01-01 12:00:00"])),
        ],
    )?;
    let spec_inv_lo = HistorySpec::from_json(
        &json!({"tables": {"users": {"scd2": {"paths": [p_inv_lo], "valid_from": "vf", "valid_to": "vt"}}}})
            .to_string(),
    )?;
    fix.assert_versions_refused(&spec_inv_lo, &VersionsOptions::default(), reasons::UNPARSABLE);
    fix.assert_event_table_refused(
        &spec_inv_lo,
        &fix.dir.path().join("ev_inv_lo"),
        &EventTableOptions::default(),
        reasons::UNPARSABLE,
    );

    let p_int_ts = fix.dir.path().join("int_ts.parquet");
    write_parquet(
        &p_int_ts,
        vec![
            ("id", i64a(&[1])),
            ("tier", stra(&["gold"])),
            ("region", stra(&["US"])),
            ("ts", i64a(&[i64::MAX])),
        ],
    )?;
    let spec_int_ts = HistorySpec::from_json(
        &json!({"tables": {"users": {"snapshots": {"paths": [p_int_ts], "snapshot_time": "ts"}}}})
            .to_string(),
    )?;
    fix.assert_versions_refused(&spec_int_ts, &VersionsOptions::default(), reasons::UNPARSABLE);
    fix.assert_event_table_refused(
        &spec_int_ts,
        &fix.dir.path().join("ev_int_ts"),
        &EventTableOptions::default(),
        reasons::UNPARSABLE,
    );
    Ok(())
}

#[test]
fn multiple_fkeys_sharing_src_column_both_get_edge_versions() -> Result<()> {
    let org_cols = &[("id", "int64"), ("label", "string")];
    let evt_cols = &[("id", "int64"), ("ref_id", "int64"), ("note", "string")];

    let orgs_a = (
        table_spec("orgs_a", "id", None, org_cols, vec![]),
        vec![("id", i64a(&[10, 20])), ("label", stra(&["a10", "a20"]))],
    );
    let orgs_b = (
        table_spec("orgs_b", "id", None, org_cols, vec![]),
        vec![("id", i64a(&[10, 20])), ("label", stra(&["b10", "b20"]))],
    );
    let events = (
        table_spec(
            "events",
            "id",
            None,
            evt_cols,
            vec![
                json!({"src_column": "ref_id", "dst_table": "orgs_a", "bidirectional": true}),
                json!({"src_column": "ref_id", "dst_table": "orgs_b", "bidirectional": true}),
            ],
        ),
        vec![
            ("id", i64a(&[1, 2])),
            ("ref_id", i64a(&[20, 10])),
            ("note", stra(&["n1", "n2"])),
        ],
    );
    let fix = DualFixture::new(vec![orgs_a, orgs_b, events], 2)?;

    let s0 = fix.dir.path().join("mfk_s0.parquet");
    let s1 = fix.dir.path().join("mfk_s1.parquet");
    write_parquet(
        &s0,
        vec![
            ("id", i64a(&[1, 2])),
            ("ref_id", i64a(&[10, 10])),
            ("note", stra(&["n1", "n2"])),
        ],
    )?;
    write_parquet(
        &s1,
        vec![
            ("id", i64a(&[1, 2])),
            ("ref_id", i64a(&[20, 10])),
            ("note", stra(&["n1", "n2"])),
        ],
    )?;

    let t1 = 1_704_240_000i64; // 2024-01-03T00:00:00Z
    let spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "events": {
                    "snapshots": {
                        "paths": [s0, s1],
                        "times": ["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
                    }
                }
            }
        })
        .to_string(),
    )?;

    let report = build_versions_with_options(
        &fix.index,
        &spec,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            ..Default::default()
        },
    )?;
    assert_eq!(report.status, VersionsStatus::Ok);
    verify_snapshot_integrity(&fix.index)?;

    let reader = fix.open()?;
    let ev_tbl = reader.table("events").unwrap();
    let oa_tbl = reader.table("orgs_a").unwrap();
    let ob_tbl = reader.table("orgs_b").unwrap();
    let e1 = node_i64(&ev_tbl, 1)?;
    let e2 = node_i64(&ev_tbl, 2)?;
    let a10 = node_i64(&oa_tbl, 10)?;
    let a20 = node_i64(&oa_tbl, 20)?;
    let b10 = node_i64(&ob_tbl, 10)?;
    let b20 = node_i64(&ob_tbl, 20)?;

    // Both FK relations sharing `ref_id` must have forward & reverse edge versions!
    for (fwd, rev, dst_tbl, d10, d20) in [
        (
            "events_ref_id_to_orgs_a_id",
            "events_ref_id_to_orgs_a_id_reverse",
            &oa_tbl,
            a10,
            a20,
        ),
        (
            "events_ref_id_to_orgs_b_id",
            "events_ref_id_to_orgs_b_id_reverse",
            &ob_tbl,
            b10,
            b20,
        ),
    ] {
        assert_eq!(
            forward_override(&reader, fwd, &ev_tbl, e1, t1 - 1)?,
            Some(Some((d10, 0))),
            "{fwd} before transition"
        );
        assert_eq!(
            forward_override(&reader, fwd, &ev_tbl, e1, t1)?,
            Some(Some((d20, 0))),
            "{fwd} at transition"
        );
        let mut expected_before = vec![e1, e2];
        expected_before.sort_unstable();
        assert_eq!(
            reverse_edges_at(&reader, rev, dst_tbl, d10, t1 - 1)?,
            expected_before,
            "{rev} dst=10 before transition"
        );
        assert_eq!(
            reverse_edges_at(&reader, rev, dst_tbl, d10, t1)?,
            vec![e2],
            "{rev} dst=10 at transition"
        );
        assert_eq!(
            reverse_edges_at(&reader, rev, dst_tbl, d20, t1 - 1)?,
            Vec::<u64>::new(),
            "{rev} dst=20 before transition"
        );
        assert_eq!(
            reverse_edges_at(&reader, rev, dst_tbl, d20, t1)?,
            vec![e1],
            "{rev} dst=20 at transition"
        );
    }

    // Mixed eligible + ineligible FK sharing `src_column`:
    // If `ref_id` does NOT mutate, it must succeed (deferring ineligible refusal lazily);
    // if `ref_id` DOES mutate, it must refuse with NO_PK_MAP!
    let orgs_ok = (
        table_spec("orgs_ok", "id", None, &[("id", "int64")], vec![]),
        vec![("id", i64a(&[10, 20]))],
    );
    let orgs_bad = (
        table_spec("orgs_bad", "id", None, &[("id", "int64")], vec![]),
        vec![("id", i64a(&[10, 20]))],
    );
    let items = (
        table_spec(
            "items",
            "id",
            None,
            &[("id", "int64"), ("ref_id", "int64"), ("label", "string")],
            vec![
                json!({"src_column": "ref_id", "dst_table": "orgs_ok", "bidirectional": true}),
                json!({"src_column": "ref_id", "dst_table": "orgs_bad", "bidirectional": true}),
            ],
        ),
        vec![
            ("id", i64a(&[1])),
            ("ref_id", i64a(&[10])),
            ("label", stra(&["v1"])),
        ],
    );
    let fix_mixed = DualFixture::new(vec![orgs_ok, orgs_bad, items], 1)?;

    // Strip primary_key_map from `orgs_bad` in index_metadata.json so `orgs_bad` is ineligible
    // while `orgs_ok` on the same `src_column` (`ref_id`) remains eligible.
    let meta_path = fix_mixed.index.join("index_metadata.json");
    let mut meta_json: Value = serde_json::from_str(&fs::read_to_string(&meta_path)?)?;
    for nt in meta_json["node_types"].as_array_mut().unwrap() {
        if nt["name"] == "orgs_bad" {
            nt["primary_key_map"] = Value::Null;
        }
    }
    fs::write(&meta_path, serde_json::to_vec_pretty(&meta_json)?)?;

    // Case A: only `label` mutates, `ref_id` does not -> must succeed!
    let m_s0_ok = fix_mixed.dir.path().join("m_s0_ok.parquet");
    let m_s1_ok = fix_mixed.dir.path().join("m_s1_ok.parquet");
    write_parquet(
        &m_s0_ok,
        vec![("id", i64a(&[1])), ("ref_id", i64a(&[10])), ("label", stra(&["v0"]))],
    )?;
    write_parquet(
        &m_s1_ok,
        vec![("id", i64a(&[1])), ("ref_id", i64a(&[10])), ("label", stra(&["v1"]))],
    )?;
    let spec_ok = HistorySpec::from_json(
        &json!({
            "tables": {
                "items": {
                    "snapshots": {
                        "paths": [m_s0_ok, m_s1_ok],
                        "times": ["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
                    }
                }
            }
        })
        .to_string(),
    )?;
    let r_ok = build_versions_with_options(
        &fix_mixed.index,
        &spec_ok,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            ..Default::default()
        },
    )?;
    assert_eq!(r_ok.status, VersionsStatus::Ok);

    // Case B: `ref_id` actually mutates -> must refuse with NO_PK_MAP!
    let m_s0_bad = fix_mixed.dir.path().join("m_s0_bad.parquet");
    write_parquet(
        &m_s0_bad,
        vec![("id", i64a(&[1])), ("ref_id", i64a(&[20])), ("label", stra(&["v1"]))],
    )?;
    let spec_bad = HistorySpec::from_json(
        &json!({
            "tables": {
                "items": {
                    "snapshots": {
                        "paths": [m_s0_bad, m_s1_ok],
                        "times": ["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
                    }
                }
            }
        })
        .to_string(),
    )?;
    // Remove previous versions/ so assert_versions_refused checks clean refusal
    fs::remove_dir_all(fix_mixed.index.join("versions"))?;
    fix_mixed.assert_versions_refused(
        &spec_bad,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            ..Default::default()
        },
        reasons::NO_PK_MAP,
    );
    Ok(())
}

#[test]
fn all_non_pk_columns_ignored_still_validates_new_row_both_modes() -> Result<()> {
    let cols = &[("id", "int64"), ("name", "string"), ("score", "float64")];
    let base = vec![
        ("id", i64a(&[1, 2])),
        ("name", stra(&["alice", "bob"])),
        ("score", f64a(&[10.0, 20.0])),
    ];
    let fix = DualFixture::new(
        vec![(table_spec("users", "id", None, cols, vec![]), base)],
        2,
    )?;

    let p = fix.dir.path().join("all_ignored_new_row.parquet");
    write_parquet(
        &p,
        vec![
            ("id", i64a(&[1, 2, 999])),
            ("name", stra(&["alice", "bob", "ghost"])),
            ("score", f64a(&[10.0, 20.0, 99.0])),
            ("ts", ts_s(&[100, 100, 100])),
        ],
    )?;
    let spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "users": {
                    "snapshots": {
                        "paths": [p],
                        "snapshot_time": "ts",
                        "ignore_columns": ["name", "score"],
                    }
                }
            }
        })
        .to_string(),
    )?;

    fix.assert_versions_refused(&spec, &VersionsOptions::default(), reasons::NEW_ROW);
    fix.assert_event_table_refused(
        &spec,
        &fix.dir.path().join("ev_all_ignored"),
        &EventTableOptions::default(),
        reasons::NEW_ROW,
    );

    // Also verify check_history_columns rejects pk.source_name in ignore_columns / snapshot_time
    let aliased_tbl = json!({
        "name": "aliased",
        "primary_key": "user_id",
        "columns": [
            {"source_name": "raw_uid", "name": "user_id", "dtype": "int64"},
            {"name": "name", "dtype": "string"}
        ],
    });
    let fix_alias = DualFixture::new(
        vec![(
            aliased_tbl,
            vec![("raw_uid", i64a(&[1])), ("name", stra(&["a"]))],
        )],
        1,
    )?;
    let p_alias = fix_alias.dir.path().join("alias_snap.parquet");
    write_parquet(
        &p_alias,
        vec![
            ("raw_uid", i64a(&[1])),
            ("name", stra(&["a"])),
            ("ts", ts_s(&[100])),
        ],
    )?;
    let spec_alias = HistorySpec::from_json(
        &json!({
            "tables": {
                "aliased": {
                    "snapshots": {
                        "paths": [p_alias],
                        "snapshot_time": "ts",
                        "ignore_columns": ["raw_uid"],
                    }
                }
            }
        })
        .to_string(),
    )?;
    let err = precheck_history(&fix_alias.config, &spec_alias)
        .expect_err("expected PRIMARY_KEY refusal on source_name");
    let gate = err.downcast_ref::<VersionsGateError>().unwrap();
    assert!(gate.0.refusals.contains_key(reasons::PRIMARY_KEY));
    fix_alias.assert_versions_refused(&spec_alias, &VersionsOptions::default(), reasons::PRIMARY_KEY);
    fix_alias.assert_event_table_refused(
        &spec_alias,
        &fix_alias.dir.path().join("ev_alias"),
        &EventTableOptions::default(),
        reasons::PRIMARY_KEY,
    );
    Ok(())
}

#[test]
fn direct_rust_invalid_snapshot_and_scd2_specs_return_err_without_panicking() -> Result<()> {
    let cols = &[("id", "int64"), ("name", "string")];
    let base = vec![("id", i64a(&[1])), ("name", stra(&["alice"]))];
    let fix = DualFixture::new(
        vec![(table_spec("users", "id", None, cols, vec![]), base)],
        1,
    )?;

    let p0 = fix.dir.path().join("s0.parquet");
    let p1 = fix.dir.path().join("s1.parquet");
    for p in [&p0, &p1] {
        write_parquet(p, vec![("id", i64a(&[1])), ("name", stra(&["alice"]))])?;
    }

    // Mismatched paths/times lengths constructed directly in Rust (bypassing from_json)
    let mut tables = BTreeMap::new();
    tables.insert(
        "users".to_string(),
        TableHistory::Snapshots(SnapshotSpec {
            paths: vec![
                p0.to_string_lossy().into_owned(),
                p1.to_string_lossy().into_owned(),
            ],
            snapshot_time: None,
            times: Some(vec!["2024-01-02T00:00:00Z".to_string()]),
            ignore_columns: vec![],
        }),
    );
    let bad_snap = HistorySpec {
        tables,
        audit_log: None,
    };

    assert!(precheck_history(&fix.config, &bad_snap).is_err());
    assert!(build_versions(&fix.index, &bad_snap).is_err());
    assert!(materialize_event_tables(
        &fix.config,
        &bad_snap,
        &fix.dir.path().join("ev_bad_snap"),
        &EventTableOptions::default(),
    )
    .is_err());

    // Invalid Scd2Spec with identical valid_from == valid_to constructed directly in Rust
    let mut scd_tables = BTreeMap::new();
    scd_tables.insert(
        "users".to_string(),
        TableHistory::Scd2(Scd2Spec {
            paths: vec![p0.to_string_lossy().into_owned()],
            valid_from: "vf".to_string(),
            valid_to: "vf".to_string(),
            ignore_columns: vec![],
        }),
    );
    let bad_scd2 = HistorySpec {
        tables: scd_tables,
        audit_log: None,
    };

    assert!(precheck_history(&fix.config, &bad_scd2).is_err());
    assert!(build_versions(&fix.index, &bad_scd2).is_err());
    assert!(materialize_event_tables(
        &fix.config,
        &bad_scd2,
        &fix.dir.path().join("ev_bad_scd2"),
        &EventTableOptions::default(),
    )
    .is_err());
    Ok(())
}
