// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Decimal128Type, Float64Type, Int64Type, TimestampNanosecondType,
    TimestampSecondType,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int64Array,
    ListArray, RecordBatch, StringArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray,
};
use diskgraph_index::graph::GraphIndexReader;
use diskgraph_ingest::graph_config::GraphConfig;
use diskgraph_ingest::versions::{
    materialize_event_tables, reasons, EventTableLayout, EventTableOptions, HistorySpec,
    VersionsGateError, VersionsStatus,
};
use diskgraph_ingest::{ingest_with_stats_from_source, Dest, IngestOptions};
use diskgraph_rowpack::{RowPackDecodeScratch, ValueRef};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use serde_json::json;
use tempfile::TempDir;

type Change<'a> = (i64, &'a str, Option<&'a str>, Option<&'a str>, i64);
type OwnedChange<'a> = (i64, &'a str, Option<String>, Option<String>, i64);
type EventUserRow = (i64, i64, Option<String>, Option<f64>);

fn write_parquet(path: &Path, columns: Vec<(&str, ArrayRef)>) -> Result<()> {
    let columns = columns.into_iter().map(|(name, array)| (name, array, true));
    let batch = RecordBatch::try_from_iter_with_nullable(columns)?;
    let mut writer = ArrowWriter::try_new(fs::File::create(path)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn write_audit_seconds(path: &Path, changes: &[Change<'_>]) -> Result<()> {
    let keys: Vec<i64> = changes.iter().map(|c| c.0).collect();
    let cols: Vec<Option<&str>> = changes.iter().map(|c| Some(c.1)).collect();
    let old: Vec<Option<&str>> = changes.iter().map(|c| c.2).collect();
    let new: Vec<Option<&str>> = changes.iter().map(|c| c.3).collect();
    let ts: Vec<i64> = changes.iter().map(|c| c.4).collect();
    write_parquet(
        path,
        vec![
            ("row_key", Arc::new(Int64Array::from(keys))),
            ("field", Arc::new(StringArray::from(cols))),
            ("before", Arc::new(StringArray::from(old))),
            ("after", Arc::new(StringArray::from(new))),
            ("at", Arc::new(TimestampSecondArray::from(ts))),
        ],
    )
}

fn audit_spec_json(table: &str, audit_paths: &[&Path]) -> String {
    let paths: Vec<&str> = audit_paths.iter().map(|p| p.to_str().unwrap()).collect();
    json!({
        "tables": {
            table: {
                "audit_log": {
                    "paths": paths,
                    "key": "row_key",
                    "column": "field",
                    "old_value": "before",
                    "new_value": "after",
                    "changed_at": "at"
                }
            }
        }
    })
    .to_string()
}

fn read_all_rows_users_events(paths: &[String], time_col: &str) -> Result<Vec<EventUserRow>> {
    let mut rows = Vec::new();
    for path in paths {
        let file = fs::File::open(path)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)?.build()?;
        for batch in reader {
            let batch = batch?;
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<Int64Type>();
            let ts = batch
                .column_by_name(time_col)
                .unwrap()
                .as_primitive::<TimestampSecondType>();
            let names = batch.column_by_name("name").unwrap().as_string::<i32>();
            let scores = batch
                .column_by_name("score")
                .unwrap()
                .as_primitive::<Float64Type>();
            for i in 0..batch.num_rows() {
                rows.push((
                    ids.value(i),
                    ts.value(i),
                    (!names.is_null(i)).then(|| names.value(i).to_string()),
                    (!scores.is_null(i)).then(|| scores.value(i)),
                ));
            }
        }
    }
    rows.sort_by_key(|a| (a.0, a.1));
    Ok(rows)
}

fn ingest_config(config: GraphConfig, index_dir: &Path) -> Result<()> {
    let index_path = index_dir.to_str().expect("utf-8 index path");
    ingest_with_stats_from_source(
        config,
        None,
        index_path,
        Dest::Local,
        IngestOptions::default(),
        None,
        None,
    )?;
    Ok(())
}

fn make_string_list_array(rows: &[Option<&[&str]>]) -> ArrayRef {
    let mut builder = ListBuilder::new(StringBuilder::new());
    for row in rows {
        match row {
            None => builder.append_null(),
            Some(items) => {
                for item in *items {
                    builder.values().append_value(item);
                }
                builder.append(true);
            }
        }
    }
    Arc::new(builder.finish())
}

#[test]
fn timeless_table_seeds_v0_at_zero_drops_mutated_cols_and_ingests_diskgraph_index() -> Result<()> {
    let dir = TempDir::new()?;
    let users_path = dir.path().join("users.parquet");
    let audit_path = dir.path().join("audit.parquet");
    let events_dir = dir.path().join("events");

    write_parquet(
        &users_path,
        vec![
            ("id", Arc::new(Int64Array::from(vec![1, 2, 3, 4]))),
            (
                "country",
                Arc::new(StringArray::from(vec!["US", "UK", "DE", "JP"])),
            ),
            (
                "name",
                Arc::new(StringArray::from(vec!["ann", "bob", "cy", "di"])),
            ),
            ("score", Arc::new(Float64Array::from(vec![1.5, 2.5, 3.5, 4.5]))),
        ],
    )?;
    let base_bytes_before = fs::read(&users_path)?;

    // User 1 mutates both name and score at t=1000 (coalesced into 1 row), then name at t=2000.
    // User 2 mutates score at t=1500.
    // Users 3 and 4 never mutate (still get v0 @ 0!).
    write_audit_seconds(
        &audit_path,
        &[
            (1, "name", Some("ann"), Some("anna"), 1_000),
            (1, "score", Some("1.5"), Some("9.0"), 1_000),
            (1, "name", Some("anna"), Some("annie"), 2_000),
            (2, "score", Some("2.5"), Some("3.0"), 1_500),
        ],
    )?;

    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "timeless_test",
        "num_shards": 2,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "country", "ingested_dtype": "string"},
                {"name": "name", "ingested_dtype": "string"},
                {"name": "score", "ingested_dtype": "float64"}
            ],
            "source": {"type": "parquet", "paths": [users_path.to_str().unwrap()]}
        }]
    }))?;
    let spec = HistorySpec::from_json(&audit_spec_json("users", &[&audit_path]))?;
    let materialized = materialize_event_tables(
        &config,
        &spec,
        &events_dir,
        &EventTableOptions {
            layout: EventTableLayout::ForwardFilled,
            partitions: Some(4),
            ..Default::default()
        },
    )?;

    // Base Parquet is completely untouched on disk.
    assert_eq!(fs::read(&users_path)?, base_bytes_before);

    // Base table schema dropped only the mutated columns (`name`, `score`), keeping `id` + `country`.
    let base_cols: Vec<&str> = materialized
        .config
        .tables
        .iter()
        .find(|t| t.name == "users")
        .unwrap()
        .columns
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(base_cols, vec!["id", "country"]);

    // Event table schema + reverse time-sorted FK registered.
    let ev_table = materialized
        .config
        .tables
        .iter()
        .find(|t| t.name == "users__events")
        .unwrap();
    assert_eq!(ev_table.primary_key, None);
    assert_eq!(ev_table.create_time.as_deref(), Some("at"));
    assert_eq!(ev_table.fkeys.len(), 1);
    assert_eq!(ev_table.fkeys[0].dst_table, "users");
    assert_eq!(
        ev_table.fkeys[0]
            .reverse
            .as_ref()
            .and_then(|d| d.time.as_ref())
            .map(|t| (t.table.as_str(), t.column.as_str(), t.unit.as_str())),
        Some(("users__events", "at", "s"))
    );

    let summary = &materialized.report.tables["users"];
    assert_eq!(materialized.report.status, VersionsStatus::Ok);
    assert_eq!(summary.v0_timestamp, Some(0));
    assert_eq!(summary.base_rows, 4);
    assert_eq!(summary.changes, 4);
    assert_eq!(summary.versioned_nodes, 2);
    // 4 v0 rows + 2 coalesced timestamps for user 1 + 1 timestamp for user 2 = 7 event rows
    assert_eq!(summary.event_rows, 7);

    let rows = read_all_rows_users_events(&summary.paths, "at")?;
    assert_eq!(
        rows,
        vec![
            (1, 0, Some("ann".into()), Some(1.5)),
            (1, 1_000, Some("anna".into()), Some(9.0)),
            (1, 2_000, Some("annie".into()), Some(9.0)),
            (2, 0, Some("bob".into()), Some(2.5)),
            (2, 1_500, Some("bob".into()), Some(3.0)),
            (3, 0, Some("cy".into()), Some(3.5)),
            (4, 0, Some("di".into()), Some(4.5)),
        ]
    );

    // Rewritten GraphConfig ingests cleanly into a native DiskGraph index!
    let index_dir = dir.path().join("index");
    ingest_config(materialized.config, &index_dir)?;
    assert!(index_dir.join("index_metadata.json").exists());

    // Open the real DiskGraph index and verify schema & reverse time-sorted edges.
    let reader = GraphIndexReader::open(&index_dir.join("index_metadata.json"), &index_dir)?;
    let users_reader = reader.table("users").expect("users table in index");
    let stored_user_cols: Vec<&str> = users_reader
        .node_data_decoder()
        .expect("users rowpack")
        .context()
        .columns
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(stored_user_cols, vec!["id", "country"]);

    let events_reader = reader
        .table("users__events")
        .expect("users__events table in index");
    let stored_event_cols: Vec<&str> = events_reader
        .node_data_decoder()
        .expect("events rowpack")
        .context()
        .columns
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(stored_event_cols, vec!["id", "at", "name", "score"]);

    let rev_rel = reader
        .metadata()
        .edge_relations
        .iter()
        .find(|r| r.src_type == "users" && r.dst_type == "users__events")
        .expect("reverse edge relation users -> users__events");
    assert!(
        rev_rel.dest_sort_key.is_some(),
        "reverse relation should carry time sort key"
    );
    assert!(
        rev_rel.dest_sort_key_bits.is_some(),
        "reverse relation should have sort key bits"
    );

    // Traverse from user 1 via reverse relation -> should see all 3 event nodes in DiskGraph's
    // reverse-chronological (descending time) edge order!
    let user1_node = users_reader
        .node_id_from_pk(&users_reader.parse_pk_key("1")?)?
        .expect("user 1 node");
    let rel_idx = users_reader
        .relations()
        .iter()
        .position(|r| r.name == rev_rel.name)
        .expect("reverse relation index on users");
    let view = users_reader.edges_for_node(user1_node)?;
    let segments = view.relation_segments()?;
    let rev_seg = &segments[rel_idx];
    assert_eq!(rev_seg.count, 3);
    let mut event_triples = Vec::new();
    let ev_decoder = events_reader.node_data_decoder().expect("events decoder");
    let mut scratch = RowPackDecodeScratch::default();
    let mut buf = [0u8; 16];
    for chunk in rev_seg.data.chunks(rev_seg.layout.entry_bytes) {
        buf.fill(0);
        buf[..rev_seg.layout.entry_bytes].copy_from_slice(chunk);
        let val = u128::from_le_bytes(buf);
        let ev_node = (val & (rev_seg.layout.dst_mask as u128)) as u64;
        let ev_view = events_reader.edges_for_node(ev_node)?;
        let raw_row = ev_view.node_data()?.expect("event row bytes");
        let ts = match ev_decoder.decode_column_value(raw_row, 1, &mut scratch)? {
            ValueRef::Timestamp(ticks) => ticks,
            other => panic!("expected timestamp in event row col 1, got {other:?}"),
        };
        let decoded = events_reader.decode_node_data_json(&ev_view)?.unwrap();
        event_triples.push((
            ts,
            decoded["name"].as_str().unwrap().to_string(),
            decoded["score"].as_f64().unwrap(),
        ));
    }
    assert_eq!(
        event_triples,
        vec![
            (2_000, "annie".into(), 9.0),
            (1_000, "anna".into(), 9.0),
            (0, "ann".into(), 1.5),
        ]
    );
    Ok(())
}

#[test]
fn pre_1970_and_epoch_zero_audit_timestamps_step_v0_below_min_audit_ts() -> Result<()> {
    let dir = TempDir::new()?;
    let users_path = dir.path().join("users.parquet");
    write_parquet(
        &users_path,
        vec![
            ("id", Arc::new(Int64Array::from(vec![1, 2]))),
            ("name", Arc::new(StringArray::from(vec!["ann", "bob"]))),
        ],
    )?;

    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "pre_1970",
        "num_shards": 1,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "name", "ingested_dtype": "string"}
            ],
            "source": {"type": "parquet", "paths": [users_path.to_str().unwrap()]}
        }]
    }))?;

    // Case 1: negative audit timestamp (-500) -> v0 at -501
    let audit_neg = dir.path().join("audit_neg.parquet");
    write_audit_seconds(&audit_neg, &[(1, "name", Some("ann"), Some("anna"), -500)])?;
    let spec_neg = HistorySpec::from_json(&audit_spec_json("users", &[&audit_neg]))?;
    let out_neg = dir.path().join("events_neg");
    let mat_neg =
        materialize_event_tables(&config, &spec_neg, &out_neg, &EventTableOptions::default())?;
    assert_eq!(mat_neg.report.tables["users"].v0_timestamp, Some(-501));

    let mut rows: Vec<(i64, i64, String)> = Vec::new();
    for path in &mat_neg.report.tables["users"].paths {
        let reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(path)?)?.build()?;
        for batch in reader {
            let batch = batch?;
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<Int64Type>();
            let ts = batch
                .column_by_name("at")
                .unwrap()
                .as_primitive::<TimestampSecondType>();
            let names = batch.column_by_name("name").unwrap().as_string::<i32>();
            for i in 0..batch.num_rows() {
                rows.push((ids.value(i), ts.value(i), names.value(i).to_string()));
            }
        }
    }
    rows.sort();
    assert_eq!(
        rows,
        vec![
            (1, -501, "ann".into()),
            (1, -500, "anna".into()),
            (2, -501, "bob".into()),
        ]
    );

    // Case 2: audit timestamp == 0 -> v0 steps to -1 so v0 < audit_ts
    let audit_zero = dir.path().join("audit_zero.parquet");
    write_audit_seconds(&audit_zero, &[(1, "name", Some("ann"), Some("anna"), 0)])?;
    let spec_zero = HistorySpec::from_json(&audit_spec_json("users", &[&audit_zero]))?;
    let out_zero = dir.path().join("events_zero");
    let mat_zero =
        materialize_event_tables(&config, &spec_zero, &out_zero, &EventTableOptions::default())?;
    assert_eq!(mat_zero.report.tables["users"].v0_timestamp, Some(-1));
    Ok(())
}

#[test]
fn temporal_table_create_time_v0_next_tick_accept_and_refusals() -> Result<()> {
    let dir = TempDir::new()?;
    let users_path = dir.path().join("users.parquet");
    let audit_path = dir.path().join("audit.parquet");
    let events_dir = dir.path().join("events");

    write_parquet(
        &users_path,
        vec![
            ("id", Arc::new(Int64Array::from(vec![1, 2]))),
            ("name", Arc::new(StringArray::from(vec!["ann", "bob"]))),
            (
                "signup_ts",
                Arc::new(TimestampSecondArray::from(vec![500, 800])),
            ),
        ],
    )?;
    write_audit_seconds(&audit_path, &[(1, "name", Some("ann"), Some("anna"), 1_000)])?;

    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "temporal_test",
        "num_shards": 2,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "create_time": "signup_ts",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "name", "ingested_dtype": "string"},
                {"name": "signup_ts", "ingested_dtype": "timestamp"}
            ],
            "source": {"type": "parquet", "paths": [users_path.to_str().unwrap()]}
        }]
    }))?;
    let spec = HistorySpec::from_json(&audit_spec_json("users", &[&audit_path]))?;
    let materialized =
        materialize_event_tables(&config, &spec, &events_dir, &EventTableOptions::default())?;

    let summary = &materialized.report.tables["users"];
    assert_eq!(summary.v0_timestamp, None);
    let mut rows: Vec<(i64, i64, String)> = Vec::new();
    for path in &summary.paths {
        let reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(path)?)?.build()?;
        for batch in reader {
            let batch = batch?;
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<Int64Type>();
            let ts = batch
                .column_by_name("at")
                .unwrap()
                .as_primitive::<TimestampSecondType>();
            let names = batch.column_by_name("name").unwrap().as_string::<i32>();
            for i in 0..batch.num_rows() {
                rows.push((ids.value(i), ts.value(i), names.value(i).to_string()));
            }
        }
    }
    rows.sort();
    assert_eq!(
        rows,
        vec![
            (1, 500, "ann".into()),
            (1, 1_000, "anna".into()),
            (2, 800, "bob".into()),
        ]
    );
    // Ingest rewritten temporal GraphConfig into DiskGraph as well.
    ingest_config(materialized.config, &dir.path().join("temporal_index"))?;

    // Refusal 1: exact equality changed_at == create_time (500 == 500)
    let eq_audit = dir.path().join("eq_audit.parquet");
    write_audit_seconds(&eq_audit, &[(1, "name", Some("ann"), Some("anna"), 500)])?;
    let eq_out = dir.path().join("eq_events");
    let err = materialize_event_tables(
        &config,
        &HistorySpec::from_json(&audit_spec_json("users", &[&eq_audit]))?,
        &eq_out,
        &EventTableOptions::default(),
    )
    .unwrap_err();
    let gate = err.downcast_ref::<VersionsGateError>().unwrap();
    assert!(gate.0.refusals.contains_key(reasons::NOT_AFTER_CREATE_TIME));
    assert!(!eq_out.exists());

    // Refusal 2: sub-tick changed_at < create_time on Seconds clock (create_time=500.500s, changed_at=500.200s)
    let ms_users = dir.path().join("ms_users.parquet");
    write_parquet(
        &ms_users,
        vec![
            ("id", Arc::new(Int64Array::from(vec![1]))),
            ("name", Arc::new(StringArray::from(vec!["ann"]))),
            (
                "signup_ts",
                Arc::new(TimestampMillisecondArray::from(vec![500_500])),
            ),
        ],
    )?;
    let ms_config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "subtick_test",
        "num_shards": 1,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "create_time": "signup_ts",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "name", "ingested_dtype": "string"},
                {"name": "signup_ts", "ingested_dtype": "timestamp"}
            ],
            "source": {"type": "parquet", "paths": [ms_users.to_str().unwrap()]}
        }]
    }))?;

    let subtick_audit = dir.path().join("subtick_audit.parquet");
    write_parquet(
        &subtick_audit,
        vec![
            ("row_key", Arc::new(Int64Array::from(vec![1]))),
            ("field", Arc::new(StringArray::from(vec!["name"]))),
            ("before", Arc::new(StringArray::from(vec!["ann"]))),
            ("after", Arc::new(StringArray::from(vec!["anna"]))),
            (
                "at",
                Arc::new(TimestampMillisecondArray::from(vec![500_200])),
            ),
        ],
    )?;
    let subtick_out = dir.path().join("subtick_events");
    let err = materialize_event_tables(
        &ms_config,
        &HistorySpec::from_json(&audit_spec_json("users", &[&subtick_audit]))?,
        &subtick_out,
        &EventTableOptions::default(),
    )
    .unwrap_err();
    let gate = err.downcast_ref::<VersionsGateError>().unwrap();
    assert!(gate.0.refusals.contains_key(reasons::NOT_AFTER_CREATE_TIME));
    assert!(!subtick_out.exists());

    // Accepted boundary: create_time=500.500s, changed_at=501.000s (next second tick > 500s)
    let next_tick_audit = dir.path().join("next_tick_audit.parquet");
    write_parquet(
        &next_tick_audit,
        vec![
            ("row_key", Arc::new(Int64Array::from(vec![1]))),
            ("field", Arc::new(StringArray::from(vec!["name"]))),
            ("before", Arc::new(StringArray::from(vec!["ann"]))),
            ("after", Arc::new(StringArray::from(vec!["anna"]))),
            (
                "at",
                Arc::new(TimestampMillisecondArray::from(vec![501_000])),
            ),
        ],
    )?;
    let next_tick_out = dir.path().join("next_tick_events");
    let ok = materialize_event_tables(
        &ms_config,
        &HistorySpec::from_json(&audit_spec_json("users", &[&next_tick_audit]))?,
        &next_tick_out,
        &EventTableOptions::default(),
    )?;
    assert_eq!(ok.report.status, VersionsStatus::Ok);
    assert_eq!(ok.report.tables["users"].event_rows, 2);
    Ok(())
}

#[test]
fn forward_filled_vs_sparse_layouts_with_coedits_and_unmutated_entities() -> Result<()> {
    let dir = TempDir::new()?;
    let users_path = dir.path().join("users.parquet");
    let audit_path = dir.path().join("audit.parquet");

    write_parquet(
        &users_path,
        vec![
            ("id", Arc::new(Int64Array::from(vec![1, 2, 3]))),
            ("name", Arc::new(StringArray::from(vec!["ann", "bob", "cy"]))),
            ("score", Arc::new(Float64Array::from(vec![1.5, 2.5, 3.5]))),
        ],
    )?;
    // User 1: single-col edit at t=1000, multi-col co-edit at t=2000 (coalesced to 1 row), single-col edit at t=3000.
    // User 2: single-col edit at t=1500.
    // User 3: never mutated (still receives full v0 @ 0 in both layouts).
    write_audit_seconds(
        &audit_path,
        &[
            (1, "name", Some("ann"), Some("anna"), 1_000),
            (1, "name", Some("anna"), Some("annie"), 2_000),
            (1, "score", Some("1.5"), Some("9.0"), 2_000),
            (1, "score", Some("9.0"), Some("10.0"), 3_000),
            (2, "score", Some("2.5"), Some("4.0"), 1_500),
        ],
    )?;

    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "layout_test",
        "num_shards": 2,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "name", "ingested_dtype": "string"},
                {"name": "score", "ingested_dtype": "float64"}
            ],
            "source": {"type": "parquet", "paths": [users_path.to_str().unwrap()]}
        }]
    }))?;
    let spec = HistorySpec::from_json(&audit_spec_json("users", &[&audit_path]))?;

    let ff = materialize_event_tables(
        &config,
        &spec,
        &dir.path().join("ff"),
        &EventTableOptions {
            layout: EventTableLayout::ForwardFilled,
            partitions: Some(3),
            ..Default::default()
        },
    )?;
    assert_eq!(
        read_all_rows_users_events(&ff.report.tables["users"].paths, "at")?,
        vec![
            (1, 0, Some("ann".into()), Some(1.5)),
            (1, 1_000, Some("anna".into()), Some(1.5)),
            (1, 2_000, Some("annie".into()), Some(9.0)),
            (1, 3_000, Some("annie".into()), Some(10.0)),
            (2, 0, Some("bob".into()), Some(2.5)),
            (2, 1_500, Some("bob".into()), Some(4.0)),
            (3, 0, Some("cy".into()), Some(3.5)),
        ]
    );

    let sp = materialize_event_tables(
        &config,
        &spec,
        &dir.path().join("sp"),
        &EventTableOptions {
            layout: EventTableLayout::Sparse,
            partitions: Some(3),
            ..Default::default()
        },
    )?;
    assert_eq!(
        read_all_rows_users_events(&sp.report.tables["users"].paths, "at")?,
        vec![
            (1, 0, Some("ann".into()), Some(1.5)),
            (1, 1_000, Some("anna".into()), None),
            (1, 2_000, Some("annie".into()), Some(9.0)),
            (1, 3_000, None, Some(10.0)),
            (2, 0, Some("bob".into()), Some(2.5)),
            (2, 1_500, None, Some(4.0)),
            (3, 0, Some("cy".into()), Some(3.5)),
        ]
    );
    Ok(())
}

#[test]
fn full_ingested_type_coverage_and_null_transitions_and_ingest() -> Result<()> {
    let dir = TempDir::new()?;
    let users_path = dir.path().join("users.parquet");
    let audit_path = dir.path().join("audit.parquet");
    let events_dir = dir.path().join("events");

    let f64_v0 = 1.000000123456789_f64;
    let f64_v1 = 2.000000987654321_f64;
    let emb = ListArray::from_iter_primitive::<Float64Type, _, _>([Some(vec![Some(f64_v0)])]);
    let ints = ListArray::from_iter_primitive::<Int64Type, _, _>([Some(vec![
        Some(10),
        Some(-20),
    ])]);
    let tags = make_string_list_array(&[Some(&["alpha", "beta"])]);
    let dec = Decimal128Array::from(vec![Some(1234_i128)]).with_precision_and_scale(10, 2)?;
    let ts_v0_ns = 1_700_000_000_500_000_000_i64; // 2023-11-14T22:13:20.5Z
    let ts_v1_ns = 1_700_006_400_000_000_000_i64; // 2023-11-15T00:00:00Z
    let date_v0 = 19_675_i32; // 2023-11-14
    let date_v1 = 19_681_i32; // 2023-11-20

    write_parquet(
        &users_path,
        vec![
            ("id", Arc::new(Int64Array::from(vec![1]))),
            ("cnt", Arc::new(Int64Array::from(vec![Some(42)]))),
            ("score", Arc::new(Float64Array::from(vec![Some(3.25)]))),
            ("active", Arc::new(BooleanArray::from(vec![Some(true)]))),
            ("label", Arc::new(StringArray::from(vec![Option::<&str>::None]))),
            ("day", Arc::new(Date32Array::from(vec![Some(date_v0)]))),
            (
                "seen",
                Arc::new(TimestampNanosecondArray::from(vec![Some(ts_v0_ns)])),
            ),
            ("amount", Arc::new(dec)),
            (
                "uid",
                Arc::new(StringArray::from(vec![Some(
                    "6F1C2D3E-4A5B-4C6D-8E7F-8091A2B3C4D5",
                )])),
            ),
            ("emb", Arc::new(emb)),
            ("ints", Arc::new(ints)),
            ("tags", tags),
        ],
    )?;

    write_audit_seconds(
        &audit_path,
        &[
            // t=1000: mutate every typed column (including uppercase->lowercase uuid match & null->non-null label)
            (1, "cnt", Some("42"), Some("-99"), 1_000),
            (1, "score", Some("3.25"), Some("7.5"), 1_000),
            (1, "active", Some("true"), None, 1_000),
            (1, "label", None, Some("vip"), 1_000),
            (1, "day", Some("2023-11-14"), Some("2023-11-20"), 1_000),
            (
                1,
                "seen",
                Some("2023-11-14T22:13:20.5Z"),
                Some("2023-11-15T00:00:00Z"),
                1_000,
            ),
            (1, "amount", Some("12.34"), Some("-0.50"), 1_000),
            (
                1,
                "uid",
                Some("6f1c2d3e-4a5b-4c6d-8e7f-8091a2b3c4d5"),
                Some("00000000-0000-4000-8000-000000000001"),
                1_000,
            ),
            (
                1,
                "emb",
                Some("[1.000000123456789]"),
                Some("[2.000000987654321]"),
                1_000,
            ),
            (1, "ints", Some("[10, -20]"), Some("[5000000000, 0]"), 1_000),
            (
                1,
                "tags",
                Some(r#"["alpha", "beta"]"#),
                Some(r#"["gamma"]"#),
                1_000,
            ),
            // t=2000: null->non-null and non-null->null transitions
            (1, "active", None, Some("false"), 2_000),
            (1, "label", Some("vip"), None, 2_000),
            (1, "cnt", Some("-99"), None, 2_000),
            (1, "emb", Some("[2.000000987654321]"), None, 2_000),
        ],
    )?;

    // Notice `amount` omits explicit `precision`/`scale` in GraphConfig — inferred from Parquet!
    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "all_types_test",
        "num_shards": 1,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "cnt", "ingested_dtype": "int64"},
                {"name": "score", "ingested_dtype": "float64"},
                {"name": "active", "ingested_dtype": "bool"},
                {"name": "label", "ingested_dtype": "string"},
                {"name": "day", "ingested_dtype": "date"},
                {"name": "seen", "ingested_dtype": "timestamp"},
                {"name": "amount", "ingested_dtype": "decimal128"},
                {"name": "uid", "ingested_dtype": "uuid"},
                {"name": "emb", "ingested_dtype": "float64_array"},
                {"name": "ints", "ingested_dtype": "int64_array"},
                {"name": "tags", "ingested_dtype": "string_array"}
            ],
            "source": {"type": "parquet", "paths": [users_path.to_str().unwrap()]}
        }]
    }))?;
    let spec = HistorySpec::from_json(&audit_spec_json("users", &[&audit_path]))?;
    let materialized =
        materialize_event_tables(&config, &spec, &events_dir, &EventTableOptions::default())?;

    let mut by_ts: BTreeMap<i64, usize> = BTreeMap::new();
    let mut batches = Vec::new();
    for path in &materialized.report.tables["users"].paths {
        let reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(path)?)?.build()?;
        for batch in reader {
            let batch = batch?;
            let ts = batch
                .column_by_name("at")
                .unwrap()
                .as_primitive::<TimestampSecondType>();
            for i in 0..batch.num_rows() {
                by_ts.insert(ts.value(i), batches.len());
            }
            batches.push(batch);
        }
    }
    assert_eq!(by_ts.keys().copied().collect::<Vec<_>>(), vec![0, 1_000, 2_000]);

    let batch = &batches[0];
    let ts = batch
        .column_by_name("at")
        .unwrap()
        .as_primitive::<TimestampSecondType>();
    let row_for = |t: i64| (0..batch.num_rows()).find(|&i| ts.value(i) == t).unwrap();
    let r0 = row_for(0);
    let r1 = row_for(1_000);
    let r2 = row_for(2_000);

    let cnt = batch
        .column_by_name("cnt")
        .unwrap()
        .as_primitive::<Int64Type>();
    assert_eq!(cnt.value(r0), 42);
    assert_eq!(cnt.value(r1), -99);
    assert!(cnt.is_null(r2));

    let score = batch
        .column_by_name("score")
        .unwrap()
        .as_primitive::<Float64Type>();
    assert_eq!(score.value(r0), 3.25);
    assert_eq!(score.value(r1), 7.5);
    assert_eq!(score.value(r2), 7.5);

    let active = batch.column_by_name("active").unwrap().as_boolean();
    assert!(active.value(r0));
    assert!(active.is_null(r1));
    assert!(!active.value(r2));

    let label = batch.column_by_name("label").unwrap().as_string::<i32>();
    assert!(label.is_null(r0));
    assert_eq!(label.value(r1), "vip");
    assert!(label.is_null(r2));

    let day = batch
        .column_by_name("day")
        .unwrap()
        .as_primitive::<Date32Type>();
    assert_eq!(day.value(r0), date_v0);
    assert_eq!(day.value(r1), date_v1);

    let seen = batch
        .column_by_name("seen")
        .unwrap()
        .as_primitive::<TimestampNanosecondType>();
    assert_eq!(seen.value(r0), ts_v0_ns);
    assert_eq!(seen.value(r1), ts_v1_ns);

    let amount = batch
        .column_by_name("amount")
        .unwrap()
        .as_primitive::<Decimal128Type>();
    assert_eq!(amount.value(r0), 1234);
    assert_eq!(amount.value(r1), -50);

    let uid = batch.column_by_name("uid").unwrap().as_string::<i32>();
    assert_eq!(uid.value(r0), "6f1c2d3e-4a5b-4c6d-8e7f-8091a2b3c4d5");
    assert_eq!(uid.value(r1), "00000000-0000-4000-8000-000000000001");

    let emb = batch.column_by_name("emb").unwrap().as_list::<i32>();
    assert_eq!(
        emb.value(r0)
            .as_primitive::<Float64Type>()
            .values()
            .to_vec(),
        vec![f64_v0]
    );
    assert_eq!(
        emb.value(r1)
            .as_primitive::<Float64Type>()
            .values()
            .to_vec(),
        vec![f64_v1]
    );
    assert!(emb.is_null(r2));

    let ints = batch.column_by_name("ints").unwrap().as_list::<i32>();
    assert_eq!(
        ints.value(r0).as_primitive::<Int64Type>().values().to_vec(),
        vec![10, -20]
    );
    assert_eq!(
        ints.value(r1).as_primitive::<Int64Type>().values().to_vec(),
        vec![5_000_000_000, 0]
    );

    let tags = batch.column_by_name("tags").unwrap().as_list::<i32>();
    let extract_strs = |arr: ArrayRef| -> Vec<String> {
        let s = arr.as_string::<i32>();
        (0..s.len()).map(|i| s.value(i).to_string()).collect()
    };
    assert_eq!(extract_strs(tags.value(r0)), vec!["alpha", "beta"]);
    assert_eq!(extract_strs(tags.value(r1)), vec!["gamma"]);

    // Verify the full multi-type rewritten config ingests cleanly into DiskGraph!
    ingest_config(materialized.config, &dir.path().join("all_types_index"))?;
    Ok(())
}

#[test]
fn source_name_aliases_and_colliding_changed_at_column_name() -> Result<()> {
    let dir = TempDir::new()?;
    let users_path = dir.path().join("users.parquet");
    let audit_path = dir.path().join("audit.parquet");
    let events_dir = dir.path().join("events");

    // Base Parquet uses raw column names; logical mutated column is named "at", colliding with audit.changed_at = "at"!
    write_parquet(
        &users_path,
        vec![
            ("raw_id", Arc::new(Int64Array::from(vec![1, 2]))),
            ("raw_at", Arc::new(StringArray::from(vec!["home", "work"]))),
            ("raw_score", Arc::new(Float64Array::from(vec![1.0, 2.0]))),
        ],
    )?;
    write_audit_seconds(
        &audit_path,
        &[(1, "at", Some("home"), Some("office"), 1_000)],
    )?;

    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "alias_collision_test",
        "num_shards": 1,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "columns": [
                {"name": "id", "source_name": "raw_id", "ingested_dtype": "int64"},
                {"name": "at", "source_name": "raw_at", "ingested_dtype": "string"},
                {"name": "score", "source_name": "raw_score", "ingested_dtype": "float64"}
            ],
            "source": {"type": "parquet", "paths": [users_path.to_str().unwrap()]}
        }]
    }))?;
    let spec = HistorySpec::from_json(&audit_spec_json("users", &[&audit_path]))?;
    let materialized =
        materialize_event_tables(&config, &spec, &events_dir, &EventTableOptions::default())?;

    let ev_table = materialized
        .config
        .tables
        .iter()
        .find(|t| t.name == "users__events")
        .unwrap();
    // Since "at" is already a mutated column on users__events, event time falls back to "__changed_at".
    assert_eq!(ev_table.create_time.as_deref(), Some("__changed_at"));
    let col_names: Vec<&str> = ev_table.columns.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(col_names, vec!["id", "__changed_at", "at"]);

    ingest_config(materialized.config, &dir.path().join("alias_index"))?;
    Ok(())
}

#[test]
fn multi_partition_determinism_and_multi_file_inputs() -> Result<()> {
    let dir = TempDir::new()?;
    let users_p1 = dir.path().join("users_0.parquet");
    let users_p2 = dir.path().join("users_1.parquet");
    let audit_p1 = dir.path().join("audit_0.parquet");
    let audit_p2 = dir.path().join("audit_1.parquet");
    let audit_p3 = dir.path().join("audit_2.parquet");

    // 40 entities split across 2 base Parquet files.
    let ids1: Vec<i64> = (1..=20).collect();
    let names1: Vec<String> = ids1.iter().map(|i| format!("u{i}_v0")).collect();
    let scores1: Vec<f64> = ids1.iter().map(|&i| i as f64).collect();
    write_parquet(
        &users_p1,
        vec![
            ("id", Arc::new(Int64Array::from(ids1))),
            ("name", Arc::new(StringArray::from(names1))),
            ("score", Arc::new(Float64Array::from(scores1))),
        ],
    )?;

    let ids2: Vec<i64> = (21..=40).collect();
    let names2: Vec<String> = ids2.iter().map(|i| format!("u{i}_v0")).collect();
    let scores2: Vec<f64> = ids2.iter().map(|&i| i as f64).collect();
    write_parquet(
        &users_p2,
        vec![
            ("id", Arc::new(Int64Array::from(ids2))),
            ("name", Arc::new(StringArray::from(names2))),
            ("score", Arc::new(Float64Array::from(scores2))),
        ],
    )?;

    // Out-of-order audit changes spread across 3 audit Parquet files (only even IDs mutate).
    let mut c1: Vec<OwnedChange<'_>> = Vec::new();
    let mut c2: Vec<OwnedChange<'_>> = Vec::new();
    let mut c3: Vec<OwnedChange<'_>> = Vec::new();
    for id in (2..=40).step_by(2) {
        c1.push((
            id,
            "name",
            Some(format!("u{id}_v1")),
            Some(format!("u{id}_v2")),
            2_000 + id * 10,
        ));
        c2.push((
            id,
            "name",
            Some(format!("u{id}_v0")),
            Some(format!("u{id}_v1")),
            1_000 + id * 10,
        ));
        c3.push((
            id,
            "score",
            Some(format!("{}", id as f64)),
            Some(format!("{}", (id as f64) + 100.0)),
            1_000 + id * 10,
        ));
    }
    let write_owned_audit = |path: &Path, rows: &[OwnedChange<'_>]| -> Result<()> {
            let borrowed: Vec<Change<'_>> = rows
                .iter()
                .map(|r| (r.0, r.1, r.2.as_deref(), r.3.as_deref(), r.4))
                .collect();
            write_audit_seconds(path, &borrowed)
        };
    write_owned_audit(&audit_p1, &c1)?;
    write_owned_audit(&audit_p2, &c2)?;
    write_owned_audit(&audit_p3, &c3)?;

    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "determinism_test",
        "num_shards": 4,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "name", "ingested_dtype": "string"},
                {"name": "score", "ingested_dtype": "float64"}
            ],
            "source": {
                "type": "parquet",
                "paths": [users_p1.to_str().unwrap(), users_p2.to_str().unwrap()]
            }
        }]
    }))?;
    let spec = HistorySpec::from_json(&audit_spec_json(
        "users",
        &[&audit_p1, &audit_p2, &audit_p3],
    ))?;

    let m1 = materialize_event_tables(
        &config,
        &spec,
        &dir.path().join("out_p1"),
        &EventTableOptions {
            layout: EventTableLayout::ForwardFilled,
            partitions: Some(1),
            ..Default::default()
        },
    )?;
    let m8 = materialize_event_tables(
        &config,
        &spec,
        &dir.path().join("out_p8"),
        &EventTableOptions {
            layout: EventTableLayout::ForwardFilled,
            partitions: Some(8),
            ..Default::default()
        },
    )?;

    let s1 = &m1.report.tables["users"];
    let s8 = &m8.report.tables["users"];
    assert_eq!(s1.base_rows, 40);
    assert_eq!(s8.base_rows, 40);
    assert_eq!(s1.changes, 60);
    assert_eq!(s8.changes, 60);
    assert_eq!(s1.versioned_nodes, 20);
    assert_eq!(s8.versioned_nodes, 20);
    // 40 v0 rows + 20 coalesced t1 rows + 20 t2 rows = 80 event rows
    assert_eq!(s1.event_rows, 80);
    assert_eq!(s8.event_rows, 80);

    // Paths must be strictly sorted by partition index!
    let mut sorted_paths = s8.paths.clone();
    sorted_paths.sort();
    assert_eq!(s8.paths, sorted_paths);
    assert_eq!(s1.paths.len(), 1);
    assert!(s8.paths.len() > 1);

    // Sorted event rows from partitions=1 and partitions=8 must be 100% identical!
    let rows1 = read_all_rows_users_events(&s1.paths, "at")?;
    let rows8 = read_all_rows_users_events(&s8.paths, "at")?;
    assert_eq!(rows1, rows8);
    assert_eq!(rows1.len(), 80);
    Ok(())
}

#[test]
fn empty_audit_log_is_noop_and_empty_base_with_audit_refuses_new_row() -> Result<()> {
    let dir = TempDir::new()?;
    let users_path = dir.path().join("users.parquet");
    let empty_users_path = dir.path().join("empty_users.parquet");
    let empty_audit_path = dir.path().join("empty_audit.parquet");
    let non_empty_audit_path = dir.path().join("audit.parquet");

    write_parquet(
        &users_path,
        vec![
            ("id", Arc::new(Int64Array::from(vec![1, 2]))),
            ("name", Arc::new(StringArray::from(vec!["ann", "bob"]))),
        ],
    )?;
    write_parquet(
        &empty_users_path,
        vec![
            ("id", Arc::new(Int64Array::from(Vec::<i64>::new()))),
            ("name", Arc::new(StringArray::from(Vec::<&str>::new()))),
        ],
    )?;
    write_audit_seconds(&empty_audit_path, &[])?;
    write_audit_seconds(
        &non_empty_audit_path,
        &[(1, "name", Some("ann"), Some("anna"), 1_000)],
    )?;

    // Case 1: Empty 0-row audit log -> Ok, base table unchanged, no event table added.
    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "empty_audit_test",
        "num_shards": 1,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "name", "ingested_dtype": "string"}
            ],
            "source": {"type": "parquet", "paths": [users_path.to_str().unwrap()]}
        }]
    }))?;
    let spec_empty = HistorySpec::from_json(&audit_spec_json("users", &[&empty_audit_path]))?;
    let mat = materialize_event_tables(
        &config,
        &spec_empty,
        &dir.path().join("empty_out"),
        &EventTableOptions::default(),
    )?;
    assert_eq!(mat.report.status, VersionsStatus::Ok);
    assert!(mat.report.tables.is_empty());
    assert_eq!(mat.config.tables.len(), 1);
    assert_eq!(mat.config.tables[0].columns.len(), 2);

    // Case 2: Empty 0-row base table with >0 audit rows -> orphan NEW_ROW refusal & no output dir!
    let empty_base_config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "empty_base_test",
        "num_shards": 1,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "name", "ingested_dtype": "string"}
            ],
            "source": {"type": "parquet", "paths": [empty_users_path.to_str().unwrap()]}
        }]
    }))?;
    let spec_orphan = HistorySpec::from_json(&audit_spec_json("users", &[&non_empty_audit_path]))?;
    let orphan_out = dir.path().join("orphan_out");
    let err = materialize_event_tables(
        &empty_base_config,
        &spec_orphan,
        &orphan_out,
        &EventTableOptions {
            partitions: Some(4),
            ..Default::default()
        },
    )
    .unwrap_err();
    let gate = err.downcast_ref::<VersionsGateError>().unwrap();
    assert!(gate.0.refusals.contains_key(reasons::NEW_ROW));
    assert!(!orphan_out.exists());
    Ok(())
}

#[test]
fn all_fail_closed_refusals_leave_no_output_dir() -> Result<()> {
    let dir = TempDir::new()?;
    let users_path = dir.path().join("users.parquet");
    let orders_path = dir.path().join("orders.parquet");
    let dup_users_path = dir.path().join("dup_users.parquet");

    write_parquet(
        &users_path,
        vec![
            ("id", Arc::new(Int64Array::from(vec![1, 2]))),
            ("name", Arc::new(StringArray::from(vec!["ann", "bob"]))),
            ("age", Arc::new(StringArray::from(vec!["40", "50"]))),
            (
                "signup_ts",
                Arc::new(TimestampSecondArray::from(vec![500, 600])),
            ),
        ],
    )?;
    write_parquet(
        &orders_path,
        vec![
            ("order_id", Arc::new(Int64Array::from(vec![10]))),
            ("user_id", Arc::new(Int64Array::from(vec![1]))),
            ("note", Arc::new(StringArray::from(vec!["ok"]))),
        ],
    )?;
    write_parquet(
        &dup_users_path,
        vec![
            ("id", Arc::new(Int64Array::from(vec![1, 1]))),
            ("name", Arc::new(StringArray::from(vec!["ann", "ann2"]))),
        ],
    )?;

    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "refusal_test",
        "num_shards": 1,
        "tables": [
            {
                "name": "users",
                "primary_key": "id",
                "create_time": "signup_ts",
                "columns": [
                    {"name": "id", "ingested_dtype": "int64"},
                    {"name": "name", "ingested_dtype": "string"},
                    {"name": "age", "ingested_dtype": "int8"},
                    {"name": "signup_ts", "ingested_dtype": "timestamp"}
                ],
                "source": {"type": "parquet", "paths": [users_path.to_str().unwrap()]}
            },
            {
                "name": "orders",
                "primary_key": "order_id",
                "columns": [
                    {"name": "order_id", "ingested_dtype": "int64"},
                    {"name": "user_id", "ingested_dtype": "int64"},
                    {"name": "note", "ingested_dtype": "string"}
                ],
                "fkeys": [{
                    "src_column": "user_id",
                    "dst_table": "users"
                }],
                "source": {"type": "parquet", "paths": [orders_path.to_str().unwrap()]}
            }
        ]
    }))?;

    let assert_refused = |label: &str, cfg: &GraphConfig, spec_json: &str, expected: &str| {
        let out_dir = dir.path().join(format!("out_{label}"));
        let spec = HistorySpec::from_json(spec_json).unwrap();
        let err =
            materialize_event_tables(cfg, &spec, &out_dir, &EventTableOptions::default())
                .unwrap_err();
        let gate = err
            .downcast_ref::<VersionsGateError>()
            .unwrap_or_else(|| panic!("{label}: expected VersionsGateError, got {err:#}"));
        assert_eq!(gate.0.status, VersionsStatus::Refused);
        assert!(
            gate.0.refusals.contains_key(expected),
            "{label}: expected reason {expected:?}, got {:?}",
            gate.0.refusals.keys().collect::<Vec<_>>()
        );
        assert!(
            !out_dir.exists(),
            "{label}: output dir must not exist on refusal"
        );
    };

    // 1. UNKNOWN_TABLE
    let valid_audit = dir.path().join("valid.parquet");
    write_audit_seconds(&valid_audit, &[(1, "name", Some("ann"), Some("a"), 1_000)])?;
    assert_refused(
        "unknown_table",
        &config,
        &audit_spec_json("accounts", &[&valid_audit]),
        reasons::UNKNOWN_TABLE,
    );

    // 2. SNAPSHOT_SPEC
    let snap_spec = json!({
        "tables": {
            "users": {
                "snapshots": {
                    "paths": ["snap.parquet"],
                    "snapshot_time": "snap_ts"
                }
            }
        }
    })
    .to_string();
    assert_refused("snapshot_spec", &config, &snap_spec, reasons::SNAPSHOT_SPEC);

    // 3..10: standard audit cases on users / orders
    let cases: Vec<(&str, &str, Vec<Change<'_>>, &str)> = vec![
        (
            "new_row",
            "users",
            vec![(99, "name", Some("x"), Some("y"), 1_000)],
            reasons::NEW_ROW,
        ),
        (
            "new_column",
            "users",
            vec![(1, "ghost", Some("a"), Some("b"), 1_000)],
            reasons::NEW_COLUMN,
        ),
        (
            "primary_key",
            "users",
            vec![(1, "id", Some("1"), Some("10"), 1_000)],
            reasons::PRIMARY_KEY,
        ),
        (
            "foreign_key",
            "orders",
            vec![(10, "user_id", Some("1"), Some("2"), 1_000)],
            reasons::FOREIGN_KEY,
        ),
        (
            "create_time",
            "users",
            vec![(1, "signup_ts", Some("500"), Some("501"), 1_000)],
            reasons::CREATE_TIME,
        ),
        (
            "not_after_create_time",
            "users",
            vec![(1, "name", Some("ann"), Some("anna"), 500)],
            reasons::NOT_AFTER_CREATE_TIME,
        ),
        (
            "duplicate_cell_time",
            "users",
            vec![
                (1, "name", Some("ann"), Some("a1"), 1_000),
                (1, "name", Some("a1"), Some("a2"), 1_000),
            ],
            reasons::DUPLICATE_CELL_TIME,
        ),
        (
            "old_value_mismatch",
            "users",
            vec![(1, "name", Some("wrong"), Some("anna"), 1_000)],
            reasons::OLD_VALUE_MISMATCH,
        ),
        (
            "unparsable_int8_overflow",
            "users",
            vec![(1, "age", Some("40"), Some("300"), 1_000)],
            reasons::UNPARSABLE,
        ),
    ];

    for (label, table, changes, expected) in cases {
        let audit_path = dir.path().join(format!("audit_{label}.parquet"));
        write_audit_seconds(&audit_path, &changes)?;
        assert_refused(
            label,
            &config,
            &audit_spec_json(table, &[&audit_path]),
            expected,
        );
    }

    // 11. UNPARSABLE changed_at string
    let bad_ts_audit = dir.path().join("audit_bad_ts.parquet");
    write_parquet(
        &bad_ts_audit,
        vec![
            ("row_key", Arc::new(Int64Array::from(vec![1]))),
            ("field", Arc::new(StringArray::from(vec!["name"]))),
            ("before", Arc::new(StringArray::from(vec!["ann"]))),
            ("after", Arc::new(StringArray::from(vec!["anna"]))),
            ("at", Arc::new(StringArray::from(vec!["not-a-timestamp"]))),
        ],
    )?;
    assert_refused(
        "unparsable_changed_at",
        &config,
        &audit_spec_json("users", &[&bad_ts_audit]),
        reasons::UNPARSABLE,
    );

    // 12. DUPLICATE_PKS in base table
    let dup_config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "dup_pk_test",
        "num_shards": 1,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "name", "ingested_dtype": "string"}
            ],
            "source": {"type": "parquet", "paths": [dup_users_path.to_str().unwrap()]}
        }]
    }))?;
    assert_refused(
        "duplicate_pks",
        &dup_config,
        &audit_spec_json("users", &[&valid_audit]),
        reasons::DUPLICATE_PKS,
    );

    Ok(())
}
