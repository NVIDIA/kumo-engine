// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use arrow_array::builder::{Float64Builder, Int64Builder, ListBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type, TimestampNanosecondType, TimestampSecondType};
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

fn dated_snap_spec(table: &str, paths: &[&Path], times: &[&str]) -> Result<HistorySpec> {
    HistorySpec::from_json(
        &json!({
            "tables": {
                table: { "snapshots": { "paths": paths, "times": times } }
            }
        })
        .to_string(),
    )
}

fn col_snap_spec(
    table: &str,
    paths: &[&Path],
    snapshot_time: &str,
    ignore_columns: &[&str],
) -> Result<HistorySpec> {
    let mut snap = json!({ "paths": paths, "snapshot_time": snapshot_time });
    if !ignore_columns.is_empty() {
        snap["ignore_columns"] = json!(ignore_columns);
    }
    HistorySpec::from_json(&json!({ "tables": { table: { "snapshots": snap } } }).to_string())
}

fn scd2_spec(
    table: &str,
    paths: &[&Path],
    valid_from: &str,
    valid_to: &str,
) -> Result<HistorySpec> {
    HistorySpec::from_json(
        &json!({
            "tables": {
                table: {
                    "scd2": { "paths": paths, "valid_from": valid_from, "valid_to": valid_to }
                }
            }
        })
        .to_string(),
    )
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

    /// Open a scoped [`GraphIndexReader`] and drop it immediately on return so mmap
    /// handles are never left open across a subsequent `build_versions` on Windows.
    fn with_reader<T>(&self, f: impl FnOnce(&GraphIndexReader) -> Result<T>) -> Result<T> {
        let reader = GraphIndexReader::open(&self.index.join("index_metadata.json"), &self.index)?;
        f(&reader)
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

    fn assert_both_refused(&self, label: &str, spec: &HistorySpec, expected: &str) {
        self.assert_versions_refused(spec, &VersionsOptions::default(), expected);
        self.assert_event_table_refused(
            spec,
            &self.dir.path().join(format!("ev_ref_{label}")),
            &EventTableOptions::default(),
            expected,
        );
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
    let signup = 1_704_067_200i64; // 2024-01-01T00:00:00Z
    let t0 = 1_704_153_600i64; // 2024-01-02T00:00:00Z
    let t1 = 1_704_240_000i64; // 2024-01-03T00:00:00Z
    let t2 = 1_704_326_400i64; // 2024-01-04T00:00:00Z

    let users_base = vec![
        ("id", i64a(&[1, 2, 3])),
        ("country", stra(&["US", "UK", "DE"])),
        ("name", stra(&["alice_v2", "bob_v1", "carol"])),
        ("score", f64a(&[30.0, 20.0, 10.0])),
        ("signup_ts", ts_s(&[signup; 3])),
    ];
    let fix = DualFixture::new(
        vec![(
            table_spec("users", "id", Some("signup_ts"), cols, vec![]),
            users_base,
        )],
        2,
    )?;

    let s0 = fix.dir.path().join("s0.parquet");
    let s1 = fix.dir.path().join("s1.parquet");
    let s2 = fix.dir.path().join("s2.parquet");
    write_parquet(
        &s0,
        vec![
            ("id", i64a(&[1, 2, 3])),
            ("country", stra(&["US", "UK", "DE"])),
            ("name", stra(&["alice_v0", "bob_v0", "carol"])),
            ("score", f64a(&[10.0, 15.0, 10.0])),
            ("signup_ts", ts_s(&[signup; 3])),
        ],
    )?;
    write_parquet(
        &s1,
        vec![
            ("id", i64a(&[1, 2, 3])),
            ("country", stra(&["US", "UK", "DE"])),
            ("name", stra(&["alice_v1", "bob_v1", "carol"])),
            ("score", f64a(&[20.0, 20.0, 10.0])),
            ("signup_ts", ts_s(&[signup; 3])),
        ],
    )?;
    write_parquet(
        &s2,
        vec![
            ("id", i64a(&[1, 2, 3])),
            ("country", stra(&["US", "UK", "DE"])),
            ("name", stra(&["alice_v2", "bob_v1", "carol"])),
            ("score", f64a(&[30.0, 20.0, 10.0])),
            ("signup_ts", ts_s(&[signup; 3])),
        ],
    )?;

    // Pass times in UNSORTED order: [t2, t0, t1]!
    let times_spec = dated_snap_spec(
        "users",
        &[&s2, &s0, &s1],
        &[
            "2024-01-04T00:00:00Z",
            "2024-01-02T00:00:00Z",
            "2024-01-03T00:00:00Z",
        ],
    )?;

    // Mode A: versions
    let report = build_versions(&fix.index, &times_spec)?;
    assert_eq!(report.status, VersionsStatus::Ok);
    assert_eq!(report.tables["users"].nodes, 2);
    assert_eq!(report.tables["users"].changes, 6); // u1: 4 changes, u2: 2 changes
    verify_snapshot_integrity(&fix.index)?;

    fix.with_reader(|reader| {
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
        Ok(())
    })?;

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
    assert_eq!(
        col_names(find_tbl(&mat.config, "users")),
        vec!["id", "country", "signup_ts"]
    );
    assert_eq!(
        col_names(find_tbl(&mat.config, "users__events")),
        vec!["id", "changed_at", "name", "score"]
    );

    let summary = &mat.report.tables["users"];
    assert_eq!(summary.mutated_columns, vec!["name", "score"]);
    assert_eq!(summary.versioned_nodes, 2);
    assert_eq!(summary.changes, 6);
    assert_eq!(summary.event_rows, 6);

    let mut rows = Vec::new();
    for b in read_batches(&summary.paths)? {
        let ids = b.column_by_name("id").unwrap().as_primitive::<Int64Type>();
        let ts = b
            .column_by_name("changed_at")
            .unwrap()
            .as_primitive::<TimestampSecondType>();
        let names = b.column_by_name("name").unwrap().as_string::<i32>();
        let scores = b
            .column_by_name("score")
            .unwrap()
            .as_primitive::<Float64Type>();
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

    // Stacked `snapshot_time` column with string RFC3339, fixed offset, and YYYY-MM-DD
    let stacked_str = fix.dir.path().join("stacked_str.parquet");
    write_parquet(
        &stacked_str,
        vec![
            ("id", i64a(&[1, 1, 1, 2, 2, 3])),
            ("country", stra(&["US", "US", "US", "UK", "UK", "DE"])),
            (
                "name",
                stra(&[
                    "alice_v2", "alice_v0", "alice_v1", "bob_v1", "bob_v0", "carol",
                ]),
            ),
            ("score", f64a(&[30.0, 10.0, 20.0, 20.0, 15.0, 10.0])),
            ("signup_ts", ts_s(&[signup; 6])),
            (
                "snap_ts",
                stra(&[
                    "2024-01-04T00:00:00Z",
                    "2024-01-02",
                    "2024-01-02T19:00:00-05:00", // == 2024-01-03T00:00:00Z == t1
                    "2024-01-03T00:00:00Z",
                    "2024-01-02T00:00:00Z",
                    "2024-01-02T00:00:00Z",
                ]),
            ),
        ],
    )?;
    let snap_col_spec = col_snap_spec("users", &[&stacked_str], "snap_ts", &[])?;

    // Re-run versions mode on stacked string snapshot_time (previous reader was dropped!)
    let report2 = build_versions(&fix.index, &snap_col_spec)?;
    assert_eq!(report2.status, VersionsStatus::Ok);
    fix.with_reader(|reader| {
        let users = reader.table("users").unwrap();
        let u1 = node_i64(&users, 1)?;
        assert_eq!(row_json_at(&users, u1, t1 - 1)?["name"], "alice_v0");
        assert_eq!(row_json_at(&users, u1, t1)?["name"], "alice_v1");
        assert_eq!(row_json_at(&users, u1, t2)?["name"], "alice_v2");
        Ok(())
    })?;

    // Re-run event_table mode on Date32 snapshot_time column
    let stacked_date = fix.dir.path().join("stacked_date.parquet");
    let (d_jan2, d_jan3, d_jan4) = (19724i32, 19725i32, 19726i32);
    write_parquet(
        &stacked_date,
        vec![
            ("id", i64a(&[1, 1, 1, 2, 2])),
            ("country", stra(&["US", "US", "US", "UK", "UK"])),
            (
                "name",
                stra(&["alice_v0", "alice_v1", "alice_v2", "bob_v0", "bob_v1"]),
            ),
            ("score", f64a(&[10.0, 20.0, 30.0, 15.0, 20.0])),
            ("signup_ts", ts_s(&[signup; 5])),
            (
                "snap_date",
                Arc::new(Date32Array::from(vec![
                    d_jan2, d_jan3, d_jan4, d_jan2, d_jan3,
                ])),
            ),
        ],
    )?;
    let date_spec = col_snap_spec("users", &[&stacked_date], "snap_date", &[])?;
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
        vec![(
            table_spec("users", "id", Some("signup_ts"), cols, vec![]),
            base,
        )],
        2,
    )?;

    let f1 = fix.dir.path().join("scd2_1.parquet");
    let f2 = fix.dir.path().join("scd2_2.parquet");
    write_parquet(
        &f1,
        vec![
            ("id", i64a(&[1, 1, 2, 3])),
            ("tier", stra(&["silver", "bronze", "wrong_early", "free"])),
            ("region", stra(&["US", "US", "EU", "AP"])),
            ("signup_ts", ts_s(&[100, 100, 100, 100])),
            (
                "valid_from",
                ts_so(&[Some(500), Some(100), Some(200), Some(100)]),
            ),
            ("valid_to", ts_so(&[Some(1000), Some(500), Some(900), None])),
        ],
    )?;
    write_parquet(
        &f2,
        vec![
            ("id", i64a(&[1, 2, 2])),
            ("tier", stra(&["gold", "starter", "pro"])),
            ("region", stra(&["US", "EU", "EU"])),
            ("signup_ts", ts_s(&[100, 100, 100])),
            ("valid_from", ts_so(&[Some(1000), Some(200), Some(700)])),
            ("valid_to", ts_so(&[None, Some(900), Some(9_999_999_999)])),
        ],
    )?;

    let spec = scd2_spec("users", &[&f1, &f2], "valid_from", "valid_to")?;

    // Mode A: versions
    let report = build_versions(&fix.index, &spec)?;
    assert_eq!(report.status, VersionsStatus::Ok);
    assert_eq!(report.tables["users"].nodes, 2);
    assert_eq!(report.tables["users"].changes, 3);

    fix.with_reader(|reader| {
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
        Ok(())
    })?;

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
    write_parquet(
        &audit_p,
        vec![
            ("key", i64a(&[1])),
            ("col", stra(&["name"])),
            ("old", stra(&["ann"])),
            ("new", stra(&["anna"])),
            ("at", ts_s(&[500])),
        ],
    )?;

    let snap_p = fix.dir.path().join("items_snap.parquet");
    write_parquet(
        &snap_p,
        vec![
            ("id", i64a(&[10, 10, 20])),
            ("price", f64a(&[4.99, 9.99, 5.00])),
            ("ts", ts_s(&[100, 100, 100])),
            ("snap_at", ts_s(&[200, 600, 200])),
        ],
    )?;

    let scd2_p = fix.dir.path().join("accounts_scd2.parquet");
    write_parquet(
        &scd2_p,
        vec![
            ("id", i64a(&[100, 100, 200, 200])),
            ("status", stra(&["trial", "active", "active", "closed"])),
            ("ts", ts_s(&[100, 100, 100, 100])),
            ("vf", ts_so(&[Some(100), Some(700), Some(100), Some(800)])),
            ("vt", ts_so(&[Some(700), None, Some(800), None])),
        ],
    )?;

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

    fix.with_reader(|reader| {
        let users = reader.table("users").unwrap();
        let items = reader.table("items").unwrap();
        let accounts = reader.table("accounts").unwrap();
        assert_eq!(
            row_json_at(&users, node_i64(&users, 1)?, 499)?["name"],
            "ann"
        );
        assert_eq!(
            row_json_at(&users, node_i64(&users, 1)?, 500)?["name"],
            "anna"
        );
        assert_eq!(
            row_json_at(&items, node_i64(&items, 10)?, 599)?["price"],
            4.99
        );
        assert_eq!(
            row_json_at(&items, node_i64(&items, 10)?, 600)?["price"],
            9.99
        );
        assert_eq!(
            row_json_at(&accounts, node_i64(&accounts, 100)?, 699)?["status"],
            "trial"
        );
        assert_eq!(
            row_json_at(&accounts, node_i64(&accounts, 100)?, 700)?["status"],
            "active"
        );
        assert_eq!(
            row_json_at(&accounts, node_i64(&accounts, 200)?, 799)?["status"],
            "active"
        );
        assert_eq!(
            row_json_at(&accounts, node_i64(&accounts, 200)?, 800)?["status"],
            "closed"
        );
        Ok(())
    })?;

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
    let tbl_spec = json!({
        "name": "rich",
        "primary_key": "id",
        "columns": [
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
        ],
    });

    // UTC epoch: 2024-06-01T12:00:00Z = 1_717_243_200s
    let ts_a = 1_717_243_200i64;
    let ts_b = 1_717_329_600i64;
    let raw_bin0: &[u8] = &[0xff, 0x00, 0xfe, 0x80, 0x01];
    let raw_bin1: &[u8] = &[0xde, 0xad, 0xbe, 0xef];

    let ts_s_tz = |v: [i64; 2], tz: Option<&str>| -> ArrayRef {
        let a = TimestampSecondArray::from(v.to_vec());
        Arc::new(match tz {
            Some(t) => a.with_timezone(t),
            None => a,
        })
    };
    let ts_ms_tz = |v: [i64; 2], tz: Option<&str>| -> ArrayRef {
        let a = TimestampMillisecondArray::from(v.map(|x| x * 1_000).to_vec());
        Arc::new(match tz {
            Some(t) => a.with_timezone(t),
            None => a,
        })
    };
    let ts_us_tz = |v: [i64; 2], tz: Option<&str>| -> ArrayRef {
        let a = TimestampMicrosecondArray::from(v.map(|x| x * 1_000_000).to_vec());
        Arc::new(match tz {
            Some(t) => a.with_timezone(t),
            None => a,
        })
    };
    let ts_ns_tz = |v: [i64; 2], tz: Option<&str>| -> ArrayRef {
        let a = TimestampNanosecondArray::from(v.map(|x| x * 1_000_000_000).to_vec());
        Arc::new(match tz {
            Some(t) => a.with_timezone(t),
            None => a,
        })
    };
    let dec10_2 = |v: [i128; 2]| -> Result<ArrayRef> {
        Ok(Arc::new(
            Decimal128Array::from(v.map(Some).to_vec()).with_precision_and_scale(10, 2)?,
        ))
    };

    #[allow(clippy::too_many_arguments)]
    let mk_rich = |flt: [f64; 2],
                   zero_sign: [f64; 2],
                   widen: ArrayRef,
                   flag: [bool; 2],
                   bin1: &[u8],
                   dt1: i32,
                   ts1: i64,
                   tzs: [Option<&str>; 4],
                   dec1: i128,
                   li1: &[i64],
                   lf1: &[f64],
                   ls1: &[&str],
                   nstr1: Option<&str>|
     -> Result<Vec<(&'static str, ArrayRef)>> {
        Ok(vec![
            ("id", i64a(&[1, 2])),
            ("unchanged", stra(&["keep1", "keep2"])),
            ("flt", f64a(&flt)),
            ("zero_sign", f64a(&zero_sign)),
            ("i64_widen", widen),
            ("flag", boolo(&[Some(flag[0]), Some(flag[1])])),
            (
                "bin",
                Arc::new(BinaryArray::from(vec![Some(bin1), Some(raw_bin0)])),
            ),
            (
                "dt",
                Arc::new(Date32Array::from(vec![Some(dt1), Some(19000)])),
            ),
            ("ts_s", ts_s_tz([ts1, ts_a], tzs[0])),
            ("ts_ms", ts_ms_tz([ts1, ts_a], tzs[1])),
            ("ts_us", ts_us_tz([ts1, ts_a], tzs[2])),
            ("ts_ns", ts_ns_tz([ts1, ts_a], tzs[3])),
            ("dec", dec10_2([dec1, -999])?),
            ("li", list_i64(&[Some(li1), Some(&[1])])),
            ("lf", list_f64(&[Some(lf1), Some(&[0.0])])),
            ("ls", list_str(&[Some(ls1), Some(&["a"])])),
            ("nullable_str", stro(&[nstr1, Some("stay")])),
        ])
    };

    let base_tzs = [Some("UTC"), Some("-05:00"), Some("-04:00"), None];
    let base_cols = mk_rich(
        [2.5, f64::NAN],
        [-0.0, 0.0],
        i64o(&[Some(5_000_000_000), Some(42)]),
        [true, false],
        raw_bin1,
        19875,
        ts_b,
        base_tzs,
        12345,
        &[10, 20, 30],
        &[1.5, f64::NAN, f64::INFINITY],
        &["x", "y"],
        None,
    )?;
    let fix = DualFixture::new(vec![(tbl_spec, base_cols)], 2)?;

    let s0 = fix.dir.path().join("rich_s0.parquet");
    let s1 = fix.dir.path().join("rich_s1.parquet");
    let s2 = fix.dir.path().join("rich_s2.parquet");

    // Snapshot 0: Int32Array for `i64_widen`, NaN for flt, non-UTF8 bin0, NULL nullable_str
    write_parquet(
        &s0,
        mk_rich(
            [f64::NAN, f64::NAN],
            [-0.0, -0.0],
            i32o(&[Some(7), Some(42)]),
            [false, false],
            raw_bin0,
            19000,
            ts_a,
            [Some("-05:00"), None, Some("UTC"), Some("-04:00")],
            100,
            &[1, 2],
            &[f64::NEG_INFINITY, 0.5],
            &["alpha"],
            None,
        )?,
    )?;
    // Snapshot 1: flt=inf, nullable_str=Some("middle"), i64_widen=Int64Array
    write_parquet(
        &s1,
        mk_rich(
            [f64::INFINITY, f64::NAN],
            [0.0, 0.0],
            i64o(&[Some(99), Some(42)]),
            [false, false],
            raw_bin0,
            19000,
            ts_a,
            [Some("UTC"), Some("-04:00"), None, Some("UTC")],
            550,
            &[1, 2],
            &[f64::NEG_INFINITY, 0.5],
            &["alpha"],
            Some("middle"),
        )?,
    )?;
    // Snapshot 2: matches base (with -0.0 vs 0.0)
    write_parquet(
        &s2,
        mk_rich(
            [2.5, f64::NAN],
            [0.0, -0.0],
            i64o(&[Some(5_000_000_000), Some(42)]),
            [true, false],
            raw_bin1,
            19875,
            ts_b,
            base_tzs,
            12345,
            &[10, 20, 30],
            &[1.5, f64::NAN, f64::INFINITY],
            &["x", "y"],
            None,
        )?,
    )?;

    let spec = dated_snap_spec(
        "rich",
        &[&s0, &s1, &s2],
        &[
            "2024-01-01T00:00:00Z",
            "2024-01-02T00:00:00Z",
            "2024-01-03T00:00:00Z",
        ],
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
    assert_eq!(report.tables["rich"].nodes, 1);

    fix.with_reader(|reader| {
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

        // v0 (t < t1)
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

        // v1 (t == t1)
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

        // v2 (t == t2 == base)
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
        Ok(())
    })?;

    // Mode B: event_table (prunes `unchanged` and `zero_sign`)
    let mat = materialize_event_tables(
        &fix.config,
        &spec,
        &fix.dir.path().join("ev_rich"),
        &EventTableOptions::default(),
    )?;
    assert_eq!(mat.report.status, VersionsStatus::Ok);
    assert_eq!(
        col_names(find_tbl(&mat.config, "rich")),
        vec!["id", "unchanged", "zero_sign"]
    );
    let ev_cols = col_names(find_tbl(&mat.config, "rich__events"));
    assert!(!ev_cols.contains(&"unchanged"));
    assert!(!ev_cols.contains(&"zero_sign"));
    for c in ["bin", "dec", "li", "lf", "ls", "nullable_str"] {
        assert!(ev_cols.contains(&c));
    }

    let mut r1_rows = Vec::new();
    for b in &read_batches(&mat.report.tables["rich"].paths)? {
        let ids = b.column_by_name("id").unwrap().as_primitive::<Int64Type>();
        let ts = b
            .column_by_name("changed_at")
            .unwrap()
            .as_primitive::<TimestampSecondType>();
        let bin = b.column_by_name("bin").unwrap().as_binary::<i32>();
        let nstr = b.column_by_name("nullable_str").unwrap().as_string::<i32>();
        let flt = b
            .column_by_name("flt")
            .unwrap()
            .as_primitive::<Float64Type>();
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
            ("org_id", "int64"),
            ("role", "string"),
            ("created_at", "timestamp"),
        ],
        vec![
            json!({"src_column": "group_id", "dst_table": "groups", "bidirectional": true}),
            json!({"src_column": "org_id", "dst_table": "orgs", "bidirectional": true}),
        ],
    );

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
                    (
                        "org_id",
                        f64o(&[Some(big_b as f64), None, Some(big_a as f64)]),
                    ),
                    ("role", stra(&["lead", "guest", "member"])),
                    ("created_at", ts_s(&[100, 100, 100])),
                ],
            ),
        ],
        2,
    )?;

    let scd2_p = fix.dir.path().join("members_scd2.parquet");
    write_parquet(
        &scd2_p,
        vec![
            ("id", i64a(&[1, 1, 1, 2, 2, 2, 3])),
            (
                "group_id",
                i64o(&[None, Some(10), Some(20), Some(10), Some(20), None, Some(10)]),
            ),
            (
                "org_id",
                f64o(&[
                    Some(big_a as f64),
                    None,
                    Some(big_b as f64),
                    Some(big_a as f64),
                    Some(big_b as f64),
                    None,
                    Some(big_a as f64),
                ]),
            ),
            (
                "role",
                stra(&["lead", "lead", "lead", "guest", "guest", "guest", "member"]),
            ),
            ("created_at", ts_s(&[100; 7])),
            (
                "vf",
                ts_so(&[
                    Some(100),
                    Some(200),
                    Some(300),
                    Some(100),
                    Some(200),
                    Some(300),
                    Some(100),
                ]),
            ),
            (
                "vt",
                ts_so(&[Some(200), Some(300), None, Some(200), Some(300), None, None]),
            ),
        ],
    )?;

    let spec = scd2_spec("members", &[&scd2_p], "vf", "vt")?;

    // Default allow_mutable_fkeys=false refuses in BOTH modes!
    fix.assert_both_refused("fk_refused", &spec, reasons::FOREIGN_KEY);

    // allow_mutable_fkeys=true in versions mode
    let opts = VersionsOptions {
        allow_mutable_fkeys: true,
        ..Default::default()
    };
    let report = build_versions_with_options(&fix.index, &spec, &opts)?;
    assert_eq!(report.status, VersionsStatus::Ok);
    verify_snapshot_integrity(&fix.index)?;

    fix.with_reader(|reader| {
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

        assert_eq!(
            forward_override(reader, g_fwd, &members, m1, 150)?,
            Some(None)
        );
        assert_eq!(
            forward_override(reader, g_fwd, &members, m1, 250)?,
            Some(Some((g10, 0)))
        );
        assert_eq!(
            forward_override(reader, g_fwd, &members, m1, 350)?,
            Some(Some((g20, 0)))
        );

        assert_eq!(
            forward_override(reader, g_fwd, &members, m2, 150)?,
            Some(Some((g10, 0)))
        );
        assert_eq!(
            forward_override(reader, g_fwd, &members, m2, 250)?,
            Some(Some((g20, 0)))
        );
        assert_eq!(
            forward_override(reader, g_fwd, &members, m2, 350)?,
            Some(None)
        );

        assert_eq!(
            forward_override(reader, o_fwd, &members, m1, 150)?,
            Some(Some((oa, 0)))
        );
        assert_eq!(
            forward_override(reader, o_fwd, &members, m1, 250)?,
            Some(None)
        );
        assert_eq!(
            forward_override(reader, o_fwd, &members, m1, 350)?,
            Some(Some((ob, 0)))
        );

        assert_eq!(
            forward_override(reader, o_fwd, &members, m2, 150)?,
            Some(Some((oa, 0)))
        );
        assert_eq!(
            forward_override(reader, o_fwd, &members, m2, 250)?,
            Some(Some((ob, 0)))
        );
        assert_eq!(
            forward_override(reader, o_fwd, &members, m2, 350)?,
            Some(None)
        );

        let mut g10_t150 = vec![m2, m3];
        g10_t150.sort_unstable();
        let mut g10_t250 = vec![m1, m3];
        g10_t250.sort_unstable();
        assert_eq!(
            reverse_edges_at(reader, g_rev, &groups, g10, 150)?,
            g10_t150
        );
        assert_eq!(
            reverse_edges_at(reader, g_rev, &groups, g10, 250)?,
            g10_t250
        );
        assert_eq!(
            reverse_edges_at(reader, g_rev, &groups, g10, 350)?,
            vec![m3]
        );

        assert_eq!(
            reverse_edges_at(reader, g_rev, &groups, g20, 150)?,
            Vec::<u64>::new()
        );
        assert_eq!(
            reverse_edges_at(reader, g_rev, &groups, g20, 250)?,
            vec![m2]
        );
        assert_eq!(
            reverse_edges_at(reader, g_rev, &groups, g20, 350)?,
            vec![m1]
        );

        let mut oa_t150 = vec![m1, m2, m3];
        oa_t150.sort_unstable();
        assert_eq!(reverse_edges_at(reader, o_rev, &orgs, oa, 150)?, oa_t150);
        assert_eq!(reverse_edges_at(reader, o_rev, &orgs, oa, 250)?, vec![m3]);
        assert_eq!(reverse_edges_at(reader, o_rev, &orgs, oa, 350)?, vec![m3]);

        assert_eq!(
            reverse_edges_at(reader, o_rev, &orgs, ob, 150)?,
            Vec::<u64>::new()
        );
        assert_eq!(reverse_edges_at(reader, o_rev, &orgs, ob, 250)?, vec![m2]);
        assert_eq!(reverse_edges_at(reader, o_rev, &orgs, ob, 350)?, vec![m1]);
        Ok(())
    })?;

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
    assert_eq!(col_names(base_m), vec!["id", "role", "created_at"]);
    assert!(base_m.fkeys.is_empty());
    assert_eq!(col_names(ev_m), vec!["id", "vf", "group_id", "org_id"]);
    assert_eq!(ev_m.fkeys.len(), 3);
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
    write_parquet(
        &snap_ok,
        vec![
            ("id", i64a(&[1, 1])),
            ("name", stra(&["before", "after"])),
            ("group_id", i64a(&[10, 10])),
            ("w", f64a(&[1.0, 1.0])),
            ("ts", ts_s(&[100, 100])),
            ("snap_ts", ts_s(&[200, 300])),
        ],
    )?;
    let spec_ok = col_snap_spec("items", &[&snap_ok], "snap_ts", &[])?;
    let report = build_versions_with_options(&fix.index, &spec_ok, &opts)?;
    assert_eq!(report.status, VersionsStatus::Ok);

    // Case 2: Non-migratable FK `group_id` DOES mutate -> MUST REFUSE with FOREIGN_KEY in both modes!
    let fix2 = mk_fixture(20)?;
    let snap_bad = fix2.dir.path().join("snap_bad.parquet");
    write_parquet(
        &snap_bad,
        vec![
            ("id", i64a(&[1, 1])),
            ("name", stra(&["after", "after"])),
            ("group_id", i64a(&[10, 20])),
            ("w", f64a(&[1.0, 1.0])),
            ("ts", ts_s(&[100, 100])),
            ("snap_ts", ts_s(&[200, 300])),
        ],
    )?;
    let spec_bad = col_snap_spec("items", &[&snap_bad], "snap_ts", &[])?;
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
        vec![(
            table_spec("users", "id", Some("signup_ts"), cols, vec![]),
            base,
        )],
        2,
    )?;
    let e_def = EventTableOptions::default();
    let write_users = |fname: &str,
                       mut extra: Vec<(&str, ArrayRef)>,
                       ids: ArrayRef,
                       names: &[&str],
                       scores: &[f64],
                       signup: &[i64]|
     -> Result<PathBuf> {
        let p = fix.dir.path().join(fname);
        let mut cols = vec![
            ("id", ids),
            ("name", stra(names)),
            ("score", f64a(scores)),
            ("signup_ts", ts_s(signup)),
        ];
        cols.append(&mut extra);
        write_parquet(&p, cols)?;
        Ok(p)
    };

    // 6a. NEW_ROW: missing base key
    let p = write_users(
        "new_row.parquet",
        vec![("ts", ts_s(&[600]))],
        i64a(&[999]),
        &["ghost"],
        &[1.0],
        &[500],
    )?;
    fix.assert_both_refused(
        "new_row",
        &col_snap_spec("users", &[&p], "ts", &[])?,
        reasons::NEW_ROW,
    );

    // 6b. NEW_ROW: NULL primary key
    let p = write_users(
        "null_pk.parquet",
        vec![("ts", ts_s(&[600]))],
        i64o(&[None]),
        &["nobody"],
        &[1.0],
        &[500],
    )?;
    fix.assert_both_refused(
        "null_pk",
        &col_snap_spec("users", &[&p], "ts", &[])?,
        reasons::NEW_ROW,
    );

    // 6c. LAST_VALUE_MISMATCH
    let p = write_users(
        "last_mismatch.parquet",
        vec![("ts", ts_s(&[600, 700]))],
        i64a(&[1, 1]),
        &["ann", "wrong_latest"],
        &[10.0, 10.0],
        &[500, 500],
    )?;
    fix.assert_both_refused(
        "last_mismatch",
        &col_snap_spec("users", &[&p], "ts", &[])?,
        reasons::LAST_VALUE_MISMATCH,
    );

    // 6d. Duplicate PK within a single dated snapshot & within a timestamped snapshot
    let p0 = write_users(
        "dup_snap0.parquet",
        vec![],
        i64a(&[1, 1]),
        &["anna", "anna"],
        &[10.0, 10.0],
        &[500, 500],
    )?;
    fix.assert_both_refused(
        "dup_dated",
        &dated_snap_spec("users", &[&p0], &["2024-01-01"])?,
        reasons::DUPLICATE_CELL_TIME,
    );

    let p = write_users(
        "dup_ts_snap.parquet",
        vec![("ts", ts_s(&[600, 600]))],
        i64a(&[1, 1]),
        &["anna", "anna"],
        &[10.0, 10.0],
        &[500, 500],
    )?;
    fix.assert_both_refused(
        "dup_ts",
        &col_snap_spec("users", &[&p], "ts", &[])?,
        reasons::DUPLICATE_CELL_TIME,
    );

    // 6e. Intermediate snapshot gap & key missing from latest snapshot -> END_TIME
    let g0 = write_users(
        "gap0.parquet",
        vec![],
        i64a(&[1, 2]),
        &["ann", "bob"],
        &[10.0, 20.0],
        &[500, 500],
    )?;
    let g1 = write_users(
        "gap1.parquet",
        vec![],
        i64a(&[2]),
        &["bob"],
        &[20.0],
        &[500],
    )?;
    let g2 = write_users(
        "gap2.parquet",
        vec![],
        i64a(&[1, 2]),
        &["anna", "bob"],
        &[10.0, 20.0],
        &[500, 500],
    )?;
    fix.assert_both_refused(
        "interm_gap",
        &dated_snap_spec(
            "users",
            &[&g0, &g1, &g2],
            &["2024-01-01", "2024-01-02", "2024-01-03"],
        )?,
        reasons::END_TIME,
    );

    let m_last = write_users(
        "missing_latest.parquet",
        vec![],
        i64a(&[2]),
        &["bob"],
        &[20.0],
        &[500],
    )?;
    fix.assert_both_refused(
        "missing_latest",
        &dated_snap_spec("users", &[&g0, &m_last], &["2024-01-01", "2024-01-02"])?,
        reasons::END_TIME,
    );

    // 6f. SCD2 gap (valid_to < next valid_from -> END_TIME)
    let p = write_users(
        "scd2_gap.parquet",
        vec![
            ("vf", ts_so(&[Some(500), Some(800)])),
            ("vt", ts_so(&[Some(700), None])),
        ],
        i64a(&[1, 1]),
        &["ann", "anna"],
        &[10.0, 10.0],
        &[500, 500],
    )?;
    fix.assert_both_refused(
        "scd2_gap",
        &scd2_spec("users", &[&p], "vf", "vt")?,
        reasons::END_TIME,
    );

    // 6g. SCD2 inverted valid_to < valid_from -> UNPARSABLE
    let p = write_users(
        "scd2_inv.parquet",
        vec![("vf", ts_so(&[Some(800)])), ("vt", ts_so(&[Some(700)]))],
        i64a(&[1]),
        &["anna"],
        &[10.0],
        &[500],
    )?;
    fix.assert_both_refused(
        "scd2_inv",
        &scd2_spec("users", &[&p], "vf", "vt")?,
        reasons::UNPARSABLE,
    );

    // 6h. SCD2 NULL valid_from -> UNPARSABLE
    let p = write_users(
        "scd2_null_vf.parquet",
        vec![("vf", ts_so(&[None])), ("vt", ts_so(&[None]))],
        i64a(&[1]),
        &["anna"],
        &[10.0],
        &[500],
    )?;
    fix.assert_both_refused(
        "scd2_null_vf",
        &scd2_spec("users", &[&p], "vf", "vt")?,
        reasons::UNPARSABLE,
    );

    // 6i. COLUMN_MISMATCH (missing base column) & NEW_COLUMN (extra column) & ignore_columns
    let p_miss = fix.dir.path().join("col_miss.parquet");
    write_parquet(
        &p_miss,
        vec![
            ("id", i64a(&[1])),
            ("name", stra(&["anna"])),
            ("ts", ts_s(&[600])),
        ],
    )?;
    fix.assert_both_refused(
        "col_miss",
        &col_snap_spec("users", &[&p_miss], "ts", &[])?,
        reasons::COLUMN_MISMATCH,
    );

    let p_extra = write_users(
        "col_extra.parquet",
        vec![
            ("extra_meta", stra(&["m0", "m1"])),
            ("ts", ts_s(&[600, 700])),
        ],
        i64a(&[1, 1]),
        &["ann", "anna"],
        &[999.0, 999.0],
        &[500, 500],
    )?;
    fix.assert_both_refused(
        "new_col",
        &col_snap_spec("users", &[&p_extra], "ts", &[])?,
        reasons::NEW_COLUMN,
    );

    // Adding both `extra_meta` and `score` to ignore_columns makes it succeed cleanly!
    let spec_ignored = col_snap_spec("users", &[&p_extra], "ts", &["extra_meta", "score"])?;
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
    let p_ct = write_users(
        "not_after_ct.parquet",
        vec![("ts", ts_s(&[400, 500]))],
        i64a(&[1, 1]),
        &["ann", "anna"],
        &[10.0, 10.0],
        &[500, 500],
    )?;
    fix.assert_both_refused(
        "not_after_ct",
        &col_snap_spec("users", &[&p_ct], "ts", &[])?,
        reasons::NOT_AFTER_CREATE_TIME,
    );

    // Sub-tick NOT_AFTER_CREATE_TIME in event_table mode (create=500.5s, transition=500.2s)
    let ms_fix = DualFixture::new(
        vec![(
            table_spec(
                "users",
                "id",
                Some("signup_ts"),
                &[
                    ("id", "int64"),
                    ("name", "string"),
                    ("signup_ts", "timestamp"),
                ],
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
    write_parquet(
        &p_sub,
        vec![
            ("id", i64a(&[1, 1])),
            ("name", stra(&["ann", "anna"])),
            ("signup_ts", ts_ms(&[500_500, 500_500])),
            ("ts", ts_ms(&[400_000, 500_200])),
        ],
    )?;
    ms_fix.assert_event_table_refused(
        &col_snap_spec("users", &[&p_sub], "ts", &[])?,
        &ms_fix.dir.path().join("ev_sub_ct"),
        &e_def,
        reasons::NOT_AFTER_CREATE_TIME,
    );

    // 6k. Immutable CREATE_TIME column mutation -> CREATE_TIME
    let p_mut_ct = write_users(
        "mut_ct.parquet",
        vec![("ts", ts_s(&[600, 700]))],
        i64a(&[1, 1]),
        &["anna", "anna"],
        &[10.0, 10.0],
        &[400, 500],
    )?;
    fix.assert_both_refused(
        "mut_ct",
        &col_snap_spec("users", &[&p_mut_ct], "ts", &[])?,
        reasons::CREATE_TIME,
    );

    // 6l. max_versions_per_node enforcement & override
    let p_cap = write_users(
        "cap.parquet",
        vec![("ts", ts_s(&[600, 700, 800, 900]))],
        i64a(&[1, 1, 1, 1]),
        &["v0", "v1", "v2", "anna"],
        &[10.0; 4],
        &[500; 4],
    )?;
    let spec_cap = col_snap_spec("users", &[&p_cap], "ts", &[])?;
    fix.assert_versions_refused(
        &spec_cap,
        &VersionsOptions {
            max_versions_per_node: Some(2),
            ..Default::default()
        },
        reasons::TOO_MANY_VERSIONS_PER_NODE,
    );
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
    let p_noop = write_users(
        "noop.parquet",
        vec![("ts", ts_s(&[600, 600]))],
        i64a(&[1, 2]),
        &["anna", "bob"],
        &[10.0, 20.0],
        &[500, 500],
    )?;
    let mat_noop = materialize_event_tables(
        &fix.config,
        &col_snap_spec("users", &[&p_noop], "ts", &[])?,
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
        1,
    )?;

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

    let spec = dated_snap_spec(
        "docs",
        &[&s2, &s0, &s1],
        &[
            "2024-01-03T00:00:00Z",
            "2024-01-01T00:00:00Z",
            "2024-01-02T00:00:00Z",
        ],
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

    for entry in fs::read_dir(&fix.index)? {
        let name = entry?.file_name();
        let s = name.to_string_lossy();
        assert!(
            !s.starts_with(".versions-state-spill-"),
            "leftover spill dir {s}"
        );
    }

    fix.with_reader(|reader| {
        let docs = reader.table("docs").unwrap();
        for sample_id in [0i64, 1, 777, 1234, (N - 1) as i64] {
            let nid = node_i64(&docs, sample_id)?;
            let idx = sample_id as usize;
            assert_eq!(row_json_at(&docs, nid, t1 - 1)?["payload"], v0_vals[idx]);
            assert_eq!(row_json_at(&docs, nid, t1)?["payload"], v1_vals[idx]);
            assert_eq!(row_json_at(&docs, nid, t2)?["payload"], v2_vals[idx]);
        }
        Ok(())
    })?;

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
    assert_eq!(
        col_names(find_tbl(&mat.config, "docs")),
        vec!["id", "kept", "signup_ts"]
    );
    assert_eq!(
        col_names(find_tbl(&mat.config, "docs__events")),
        vec!["id", "changed_at", "payload"]
    );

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
    let first_b = read_batches(&summary.paths)?.into_iter().next().unwrap();
    assert_eq!(first_b.schema().fields().len(), 3);
    assert_eq!(first_b.schema().field(2).data_type(), &DataType::Utf8);
    Ok(())
}

// ---------------------------------------------------------------------------
// 8. Regression tests for review fixes
// ---------------------------------------------------------------------------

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

    let versions_dir = fix.index.join("versions");
    let assert_no_orphans = |ctx: &str| -> Result<()> {
        assert!(
            !versions_dir.join("users").exists(),
            "no empty table directory should exist under versions/ ({ctx})"
        );
        let mut files = Vec::new();
        collect_files_recursive(&versions_dir, &mut files)?;
        assert!(
            files
                .iter()
                .all(|p| !p.ends_with("offsets.bin") && !p.ends_with("versions.bin")),
            "unexpected orphan version files ({ctx}): {files:?}"
        );
        Ok(())
    };

    // Single snapshot -> 0 mutations, 0 orphan files
    let r1 = build_versions(
        &fix.index,
        &dated_snap_spec("users", &[&s0], &["2024-01-02T00:00:00Z"])?,
    )?;
    assert_eq!(r1.status, VersionsStatus::Ok);
    assert_eq!(r1.tables["users"].nodes, 0);
    assert_eq!(r1.tables["users"].changes, 0);
    verify_snapshot_integrity(&fix.index)?;
    assert_no_orphans("single snapshot")?;

    // Two identical snapshots -> still 0 mutations, 0 orphan files
    let r2 = build_versions(
        &fix.index,
        &dated_snap_spec(
            "users",
            &[&s0, &s1],
            &["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
        )?,
    )?;
    assert_eq!(r2.status, VersionsStatus::Ok);
    assert_eq!(r2.tables["users"].nodes, 0);
    assert_eq!(r2.tables["users"].changes, 0);
    verify_snapshot_integrity(&fix.index)?;
    assert_no_orphans("identical snapshots")?;

    // Mutate only a single node (only 1 of 2 shards) -> unmutated shard must have no orphan files
    let mut_shard = fix.with_reader(|reader| {
        let users = reader.table("users").unwrap();
        let u1 = node_i64(&users, 1)?;
        Ok(users.shard_for_node(u1).unwrap().0)
    })?;
    let other_shard = 1 - mut_shard;

    let s0_one = fix.dir.path().join("one_s0.parquet");
    write_parquet(
        &s0_one,
        vec![
            ("id", i64a(&[1, 2, 3, 4])),
            ("name", stra(&["a_old", "b", "c", "d"])),
            ("score", f64a(&[1.0, 2.0, 3.0, 4.0])),
        ],
    )?;
    let r3 = build_versions(
        &fix.index,
        &dated_snap_spec(
            "users",
            &[&s0_one, &s1],
            &["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
        )?,
    )?;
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
                    stra(&[
                        "bronze",
                        "gold",
                        "basic",
                        "pro",
                        "starter",
                        "enterprise",
                        "free",
                    ]),
                ),
                (
                    "region",
                    stra(&["US", "US", "EU", "EU", "APAC", "APAC", "US"]),
                ),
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

        let spec = scd2_spec("users", &[&scd_path], "valid_from", "valid_to")?;
        let scale = if is_nanos { 1_000_000_000i64 } else { 1i64 };
        let (t_u1, t_u2, t_u3) = (t_u1_s * scale, t_u2_s * scale, t_u3_s * scale);

        // Mode A: versions
        let report = build_versions(&fix.index, &spec)?;
        assert_eq!(report.status, VersionsStatus::Ok, "unit={unit_name}");
        assert_eq!(report.tables["users"].nodes, 3);
        assert_eq!(report.tables["users"].changes, 3);
        verify_snapshot_integrity(&fix.index)?;

        fix.with_reader(|reader| {
            let users = reader.table("users").unwrap();
            let (u1, u2, u3, u4) = (
                node_i64(&users, 1)?,
                node_i64(&users, 2)?,
                node_i64(&users, 3)?,
                node_i64(&users, 4)?,
            );
            assert_eq!(row_json_at(&users, u1, t_u1 - 1)?["tier"], "bronze");
            assert_eq!(row_json_at(&users, u1, t_u1)?["tier"], "gold");
            assert_eq!(row_json_at(&users, u2, t_u2 - 1)?["tier"], "basic");
            assert_eq!(row_json_at(&users, u2, t_u2)?["tier"], "pro");
            assert_eq!(row_json_at(&users, u3, t_u3 - 1)?["tier"], "starter");
            assert_eq!(row_json_at(&users, u3, t_u3)?["tier"], "enterprise");
            assert_eq!(row_json_at(&users, u4, 0)?["tier"], "free");
            Ok(())
        })?;

        // Mode B: event_table (timeless table: v0 sentinels must not poison v0_timestamp)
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

        // all_mutated == true with a pre-1970 transition so v0_ts != 0 AND Pass 3 patches!
        let scd_all_mut = fix
            .dir
            .path()
            .join(format!("scd2_all_mut_{unit_name}.parquet"));
        let pre1970_tick = -60i64 * scale; // 1969-12-31T23:59:00Z
        write_parquet(
            &scd_all_mut,
            vec![
                ("id", i64a(&[1, 1, 2, 3, 4])),
                (
                    "tier",
                    stra(&["bronze", "gold", "pro", "enterprise", "free"]),
                ),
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
        let mat_all = materialize_event_tables(
            &fix.config,
            &scd2_spec("users", &[&scd_all_mut], "valid_from", "valid_to")?,
            &fix.dir.path().join(format!("ev_all_{unit_name}")),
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

    // Regression checks for read_ts_cell_ns time-of-day preservation & integer rejection
    let fix = DualFixture::new(
        vec![(
            table_spec("users", "id", None, cols, vec![]),
            vec![
                ("id", i64a(&[1])),
                ("tier", stra(&["gold"])),
                ("region", stra(&["US"])),
            ],
        )],
        1,
    )?;

    for (label, vf, vt) in [
        ("inv_hi", "9999-12-31 23:59:59", "9999-12-31 12:00:00"),
        ("inv_lo", "1600-01-01 12:30:00", "1600-01-01 12:00:00"),
    ] {
        let p = fix.dir.path().join(format!("{label}.parquet"));
        write_parquet(
            &p,
            vec![
                ("id", i64a(&[1])),
                ("tier", stra(&["gold"])),
                ("region", stra(&["US"])),
                ("vf", stra(&[vf])),
                ("vt", stra(&[vt])),
            ],
        )?;
        fix.assert_both_refused(
            label,
            &scd2_spec("users", &[&p], "vf", "vt")?,
            reasons::UNPARSABLE,
        );
    }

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
    fix.assert_both_refused(
        "int_ts",
        &col_snap_spec("users", &[&p_int_ts], "ts", &[])?,
        reasons::UNPARSABLE,
    );
    Ok(())
}

#[test]
fn multiple_fkeys_sharing_src_column_both_get_edge_versions() -> Result<()> {
    let org_cols = &[("id", "int64"), ("label", "string")];
    let evt_cols = &[("id", "int64"), ("ref_id", "int64"), ("note", "string")];

    let fix = DualFixture::new(
        vec![
            (
                table_spec("orgs_a", "id", None, org_cols, vec![]),
                vec![("id", i64a(&[10, 20])), ("label", stra(&["a10", "a20"]))],
            ),
            (
                table_spec("orgs_b", "id", None, org_cols, vec![]),
                vec![("id", i64a(&[10, 20])), ("label", stra(&["b10", "b20"]))],
            ),
            (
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
            ),
        ],
        2,
    )?;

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
    let spec = dated_snap_spec(
        "events",
        &[&s0, &s1],
        &["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
    )?;

    let fk_opts = VersionsOptions {
        allow_mutable_fkeys: true,
        ..Default::default()
    };
    let report = build_versions_with_options(&fix.index, &spec, &fk_opts)?;
    assert_eq!(report.status, VersionsStatus::Ok);
    verify_snapshot_integrity(&fix.index)?;

    fix.with_reader(|reader| {
        let ev_tbl = reader.table("events").unwrap();
        let oa_tbl = reader.table("orgs_a").unwrap();
        let ob_tbl = reader.table("orgs_b").unwrap();
        let (e1, e2) = (node_i64(&ev_tbl, 1)?, node_i64(&ev_tbl, 2)?);
        let (a10, a20) = (node_i64(&oa_tbl, 10)?, node_i64(&oa_tbl, 20)?);
        let (b10, b20) = (node_i64(&ob_tbl, 10)?, node_i64(&ob_tbl, 20)?);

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
                forward_override(reader, fwd, &ev_tbl, e1, t1 - 1)?,
                Some(Some((d10, 0))),
                "{fwd} before transition"
            );
            assert_eq!(
                forward_override(reader, fwd, &ev_tbl, e1, t1)?,
                Some(Some((d20, 0))),
                "{fwd} at transition"
            );
            let mut expected_before = vec![e1, e2];
            expected_before.sort_unstable();
            assert_eq!(
                reverse_edges_at(reader, rev, dst_tbl, d10, t1 - 1)?,
                expected_before,
                "{rev} dst=10 before transition"
            );
            assert_eq!(
                reverse_edges_at(reader, rev, dst_tbl, d10, t1)?,
                vec![e2],
                "{rev} dst=10 at transition"
            );
            assert_eq!(
                reverse_edges_at(reader, rev, dst_tbl, d20, t1 - 1)?,
                Vec::<u64>::new(),
                "{rev} dst=20 before transition"
            );
            assert_eq!(
                reverse_edges_at(reader, rev, dst_tbl, d20, t1)?,
                vec![e1],
                "{rev} dst=20 at transition"
            );
        }
        Ok(())
    })?;

    // Mixed eligible + ineligible FK sharing `src_column`
    let fix_mixed = DualFixture::new(
        vec![
            (
                table_spec("orgs_ok", "id", None, &[("id", "int64")], vec![]),
                vec![("id", i64a(&[10, 20]))],
            ),
            (
                table_spec("orgs_bad", "id", None, &[("id", "int64")], vec![]),
                vec![("id", i64a(&[10, 20]))],
            ),
            (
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
            ),
        ],
        1,
    )?;

    // Strip primary_key_map from `orgs_bad` so only `orgs_ok` remains eligible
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
        vec![
            ("id", i64a(&[1])),
            ("ref_id", i64a(&[10])),
            ("label", stra(&["v0"])),
        ],
    )?;
    write_parquet(
        &m_s1_ok,
        vec![
            ("id", i64a(&[1])),
            ("ref_id", i64a(&[10])),
            ("label", stra(&["v1"])),
        ],
    )?;
    let r_ok = build_versions_with_options(
        &fix_mixed.index,
        &dated_snap_spec(
            "items",
            &[&m_s0_ok, &m_s1_ok],
            &["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
        )?,
        &fk_opts,
    )?;
    assert_eq!(r_ok.status, VersionsStatus::Ok);

    // Case B: `ref_id` actually mutates -> must refuse with NO_PK_MAP!
    let m_s0_bad = fix_mixed.dir.path().join("m_s0_bad.parquet");
    write_parquet(
        &m_s0_bad,
        vec![
            ("id", i64a(&[1])),
            ("ref_id", i64a(&[20])),
            ("label", stra(&["v1"])),
        ],
    )?;
    fs::remove_dir_all(fix_mixed.index.join("versions"))?;
    fix_mixed.assert_versions_refused(
        &dated_snap_spec(
            "items",
            &[&m_s0_bad, &m_s1_ok],
            &["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
        )?,
        &fk_opts,
        reasons::NO_PK_MAP,
    );
    Ok(())
}

#[test]
fn all_non_pk_columns_ignored_still_validates_new_row_both_modes() -> Result<()> {
    let cols = &[("id", "int64"), ("name", "string"), ("score", "float64")];
    let fix = DualFixture::new(
        vec![(
            table_spec("users", "id", None, cols, vec![]),
            vec![
                ("id", i64a(&[1, 2])),
                ("name", stra(&["alice", "bob"])),
                ("score", f64a(&[10.0, 20.0])),
            ],
        )],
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
    let spec = col_snap_spec("users", &[&p], "ts", &["name", "score"])?;
    fix.assert_both_refused("all_ignored", &spec, reasons::NEW_ROW);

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
    let spec_alias = col_snap_spec("aliased", &[&p_alias], "ts", &["raw_uid"])?;
    let err = precheck_history(&fix_alias.config, &spec_alias)
        .expect_err("expected PRIMARY_KEY refusal on source_name");
    let gate = err.downcast_ref::<VersionsGateError>().unwrap();
    assert!(gate.0.refusals.contains_key(reasons::PRIMARY_KEY));
    fix_alias.assert_both_refused("alias", &spec_alias, reasons::PRIMARY_KEY);
    Ok(())
}

#[test]
fn direct_rust_invalid_snapshot_and_scd2_specs_return_err_without_panicking() -> Result<()> {
    let cols = &[("id", "int64"), ("name", "string")];
    let fix = DualFixture::new(
        vec![(
            table_spec("users", "id", None, cols, vec![]),
            vec![("id", i64a(&[1])), ("name", stra(&["alice"]))],
        )],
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

#[test]
fn state_history_same_tick_collapse_counts_and_null_create_time_refusal() -> Result<()> {
    // 1. Same-tick collapse: two SCD2 intervals starting at the same rounded tick (1000.1s and 1000.5s
    // with Seconds clock) on the same entity must only count actually emitted changes, not raw pre-collapse ticks.
    let cols = &[("id", "int64"), ("name", "string")];
    let base = vec![("id", i64a(&[1])), ("name", stra(&["final"]))];
    let fix = DualFixture::new(vec![(table_spec("users", "id", None, cols, vec![]), base)], 1)?;

    // SCD2 with two sub-second-distinct intervals collapsing to the same Seconds tick (2024-01-02T00:00:00Z = 1704153600s)
    // and one interval before that.
    let scd_p = fix.dir.path().join("scd.parquet");
    let vf = Arc::new(TimestampMillisecondArray::from(vec![
        1_704_067_200_000i64, // 2024-01-01T00:00:00.000Z
        1_704_153_600_100i64, // 2024-01-02T00:00:00.100Z -> rounds to 1704153600s
        1_704_153_600_500i64, // 2024-01-02T00:00:00.500Z -> same rounded tick!
    ])) as ArrayRef;
    let vt = Arc::new(TimestampMillisecondArray::from(vec![
        Some(1_704_153_600_100i64),
        Some(1_704_153_600_500i64),
        None,
    ])) as ArrayRef;
    write_parquet(
        &scd_p,
        vec![
            ("id", i64a(&[1, 1, 1])),
            ("name", stra(&["v0", "v1", "final"])),
            ("valid_from", vf),
            ("valid_to", vt),
        ],
    )?;
    let spec = scd2_spec("users", &[&scd_p], "valid_from", "valid_to")?;
    let report = build_versions(&fix.index, &spec)?;
    assert_eq!(report.status, VersionsStatus::Ok);
    assert_eq!(report.tables["users"].nodes, 1);
    // Only 1 transition survives same-tick collapse (v0 -> final at 1704153600s).
    assert_eq!(report.tables["users"].changes, 1);

    // 2. Null create_time on a table declaring create_time must fail in state-history event-table mode.
    let ct_cols = &[("id", "int64"), ("created_at", "timestamp"), ("name", "string")];
    let null_ct_p = fix.dir.path().join("null_ct_base.parquet");
    write_parquet(
        &null_ct_p,
        vec![
            ("id", i64a(&[1, 2])),
            ("created_at", Arc::new(TimestampSecondArray::from(vec![Some(1_704_067_200), None]))),
            ("name", stra(&["a", "b"])),
        ],
    )?;
    let mut cfg: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "null_ct_sh",
        "timestamp_unit": "seconds",
        "num_shards": 1,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "create_time": "created_at",
            "columns": ct_cols.iter().map(|(n, t)| json!({"name": n, "ingested_dtype": t})).collect::<Vec<_>>(),
            "source": {"type": "parquet", "paths": [null_ct_p.to_string_lossy()]},
        }]
    }))?;
    // Ensure config parses cleanly
    assert_eq!(cfg.tables[0].create_time.as_deref(), Some("created_at"));
    let snap_p = fix.dir.path().join("snap_ct.parquet");
    write_parquet(
        &snap_p,
        vec![
            ("id", i64a(&[1, 2])),
            ("created_at", Arc::new(TimestampSecondArray::from(vec![Some(1_704_067_200), None]))),
            ("name", stra(&["a0", "b0"])),
        ],
    )?;
    let snap_spec = dated_snap_spec("users", &[&snap_p], &["2024-01-02T00:00:00Z"])?;
    let err = materialize_event_tables(
        &cfg,
        &snap_spec,
        &fix.dir.path().join("ev_null_ct_sh"),
        &EventTableOptions { partitions: Some(1), ..Default::default() },
    )
    .unwrap_err();
    let refused = err.downcast::<VersionsGateError>()?.0;
    assert_eq!(refused.status, VersionsStatus::Refused);
    assert!(refused.refusals.contains_key(reasons::UNPARSABLE));
    assert!(
        refused.refusals[reasons::UNPARSABLE].samples[0]
            .detail
            .contains("create_time"),
        "expected create_time refusal detail, got: {:?}",
        refused.refusals[reasons::UNPARSABLE]
    );
    let _ = &mut cfg;
    Ok(())
}
