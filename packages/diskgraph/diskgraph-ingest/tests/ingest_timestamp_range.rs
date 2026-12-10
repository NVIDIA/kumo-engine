// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for timestamp range handling during ingest.
//!
//! Test 1: String-encoded timestamps where some rows have unparseable dates.
//! Test 2: Date32 column with out-of-range values (year 3193).
//! Test 3: Edge table with Date32 out-of-range time_col.
//! Test 4: Non-time-col timestamp with out-of-range value (should NOT drop row, just null the feature).

use anyhow::Result;
use arrow_array::{
    ArrayRef, Date32Array, Int64Array, RecordBatch, StringArray, Time64MicrosecondArray,
};
use arrow_schema::{DataType, Field, Schema};
use diskgraph_index::graph::GraphIndexReader;
use diskgraph_ingest::io::Dest;
use diskgraph_ingest::{ingest_with_stats, IngestOptions};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use tempfile::tempdir;

fn write_parquet(path: &Path, schema: Schema, columns: Vec<ArrayRef>) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = fs::File::create(path)?;
    let batch = RecordBatch::try_new(Arc::new(schema), columns)?;
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

/// Test 1: String time_col with unparseable values → rows dropped.
#[test]
fn test_string_timestamp_parse_failure_drops_rows() -> Result<()> {
    for (col_stats, defer_row_encoding) in [(false, false), (true, false), (false, true)] {
        check_string_timestamp_filtering(col_stats, defer_row_encoding)?;
    }
    Ok(())
}

fn check_string_timestamp_filtering(col_stats: bool, defer_row_encoding: bool) -> Result<()> {
    let dir = tempdir()?;
    let input_root = dir.path().join("input");
    let output_root = dir.path().join("output");

    // Hub table: just a PK
    let hub_path = input_root.join("hub.parquet");
    write_parquet(
        &hub_path,
        Schema::new(vec![Field::new("id", DataType::Int64, false)]),
        vec![Arc::new(Int64Array::from(vec![1i64])) as ArrayRef],
    )?;

    // Event table: string time_col, some invalid
    let event_path = input_root.join("events.parquet");
    write_parquet(
        &event_path,
        Schema::new(vec![
            Field::new("hub_id", DataType::Int64, false),
            Field::new("ts", DataType::Utf8, false),
            Field::new("value", DataType::Int64, false),
        ]),
        vec![
            Arc::new(Int64Array::from(vec![1i64, 1, 1, 1, 1])) as ArrayRef,
            Arc::new(StringArray::from(vec![
                "2024-01-15", // valid
                "not-a-date", // invalid
                "2024-03-20", // valid
                "garbage",    // invalid
                "2024-06-01", // valid
            ])) as ArrayRef,
            Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50])) as ArrayRef,
        ],
    )?;

    let accounts_path = input_root.join("accounts.parquet");
    write_parquet(
        &accounts_path,
        Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("acct_open_date", DataType::Utf8, false),
        ]),
        vec![
            Arc::new(Int64Array::from(vec![1i64, 2, 3])) as ArrayRef,
            Arc::new(StringArray::from(vec!["Sep-02", "2024-04-14", "Jul-03"])) as ArrayRef,
        ],
    )?;

    let config = serde_json::json!({
        "dataset_name": "string_ts_test",
        "tables": [
            {
                "name": "Hub",
                "source": {"type": "parquet", "paths": [hub_path.to_string_lossy()]},
                "primary_key": "id",
                "columns": [{"name": "id", "ingested_dtype": "int64"}]
            },
            {
                "name": "Events",
                "source": {"type": "parquet", "paths": [event_path.to_string_lossy()]},
                "create_time": "ts",
                "columns": [
                    {"name": "hub_id", "ingested_dtype": "int64"},
                    {"name": "ts", "source_dtype": "Utf8", "ingested_dtype": "timestamp"},
                    {"name": "value", "ingested_dtype": "int64"}
                ],
                "fkeys": [{
                    "src_column": "hub_id",
                    "dst_table": "Hub",
                    "forward": {"time": {"table": "Events", "column": "ts", "unit": "s"}}
                }]
            },
            {
                "name": "Accounts",
                "source": {"type": "parquet", "paths": [accounts_path.to_string_lossy()]},
                "primary_key": "id",
                "create_time": "acct_open_date",
                "columns": [
                    {"name": "id", "ingested_dtype": "int64"},
                    {
                        "name": "acct_open_date",
                        "source_dtype": "Utf8",
                        "ingested_dtype": "date"
                    }
                ]
            }
        ]
    });

    let config_path = dir.path().join("config.json");
    fs::write(&config_path, serde_json::to_vec_pretty(&config)?)?;

    let (_metadata, stats) = ingest_with_stats(
        &config_path,
        output_root.to_str().unwrap(),
        Dest::Local,
        IngestOptions {
            col_stats,
            defer_row_encoding,
            cat_count_strategy: diskgraph_ingest::col_stats::CategoryCountStrategy::None,
            ..IngestOptions::default()
        },
    )?;

    println!("dropped_rows_counts: {:?}", stats.dropped_rows_counts);
    println!("edge_counts: {:?}", stats.edge_counts);
    println!("node_counts: {:?}", stats.node_counts);

    let events_dropped = *stats.dropped_rows_counts.get("Events").unwrap_or(&0);
    assert_eq!(
        events_dropped, 2,
        "Should drop 2 rows with unparseable timestamps, got {events_dropped}"
    );

    let accounts_dropped = *stats.dropped_rows_counts.get("Accounts").unwrap_or(&0);
    assert_eq!(
        accounts_dropped, 2,
        "Should drop only rows with unparseable date create_time, got {accounts_dropped}"
    );

    let edge_count = stats
        .edge_counts
        .iter()
        .find(|(k, _)| k.contains("Events") && k.contains("Hub") && !k.contains("reverse"))
        .map(|(_, v)| *v)
        .unwrap_or(0);
    assert_eq!(
        edge_count, 3,
        "Should have 3 edges (2 dropped), got {edge_count}"
    );

    let metadata_path = output_root.join("index_metadata.json");
    let reader = GraphIndexReader::open(&metadata_path, &output_root)?;
    assert!(reader.table("Hub").is_some());
    let events = reader.table("Events").unwrap();
    let mut values = Vec::new();
    for id in 0..events.node_count() {
        let view = events.edges_for_node(id)?;
        values.push(
            events.decode_node_data_json(&view)?.unwrap()["value"]
                .as_i64()
                .unwrap(),
        );
        assert_eq!(view.relation_segments()?[0].count, 1);
    }
    values.sort_unstable();
    assert_eq!(values, vec![10, 30, 50]);
    // Reopen persisted data and prove dropped keys did not enter the PK map.
    drop(reader);
    let reopened = GraphIndexReader::open(&metadata_path, &output_root)?;
    let accounts = reopened.table("Accounts").unwrap();
    assert_eq!(accounts.node_count(), 1);
    for id in ["1", "3"] {
        assert!(accounts
            .node_id_from_pk(&accounts.parse_pk_key(id)?)?
            .is_none());
    }
    assert!(accounts
        .node_id_from_pk(&accounts.parse_pk_key("2")?)?
        .is_some());

    Ok(())
}

/// Both builders use the declared clock type to decide which Date32 values survive.
#[test]
fn test_date32_row_and_edge_parity_for_date_and_timestamp_clocks() -> Result<()> {
    let dir = tempdir()?;
    let input_root = dir.path().join("input");
    let output_root = dir.path().join("output");

    let hub_path = input_root.join("hub.parquet");
    write_parquet(
        &hub_path,
        Schema::new(vec![Field::new("id", DataType::Int64, false)]),
        vec![Arc::new(Int64Array::from(vec![1i64])) as ArrayRef],
    )?;

    let event_path = input_root.join("events.parquet");
    write_parquet(
        &event_path,
        Schema::new(vec![
            Field::new("hub_id", DataType::Int64, false),
            Field::new("ts", DataType::Date32, true),
            Field::new("value", DataType::Int64, false),
        ]),
        vec![
            Arc::new(Int64Array::from(vec![1i64; 6])) as ArrayRef,
            Arc::new(Date32Array::from(vec![
                Some(19738),   // 2024-01-15 (valid)
                Some(446824),  // 3193-05-13 (out of range)
                Some(19875),   // 2024-06-01 (valid)
                Some(385314),  // 3024-12-15 (out of range)
                Some(20453),   // 2025-12-31 (valid)
                None,
            ])) as ArrayRef,
            Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50, 60])) as ArrayRef,
        ],
    )?;

    let mut config = serde_json::json!({
        "dataset_name": "date32_range_test",
        "num_shards": 1,
        "tables": [
            {
                "name": "Hub",
                "source": {"type": "parquet", "paths": [hub_path.to_string_lossy()]},
                "primary_key": "id",
                "columns": [{"name": "id", "ingested_dtype": "int64"}]
            },
            {
                "name": "Events",
                "source": {"type": "parquet", "paths": [event_path.to_string_lossy()]},
                "create_time": "ts",
                "columns": [
                    {"name": "hub_id", "ingested_dtype": "int64"},
                    {"name": "ts", "ingested_dtype": "timestamp"},
                    {"name": "value", "ingested_dtype": "int64"}
                ],
                "fkeys": [{
                    "src_column": "hub_id",
                    "dst_table": "Hub",
                    "forward": {"time": {"table": "Events", "column": "ts", "unit": "days"}}
                }]
            }
        ]
    });

    let config_path = dir.path().join("config.json");
    // The same physical Date32 value can be a valid date outside the timestamp range.
    for (clock_type, expected_drops) in [("timestamp", 3), ("date", 1)] {
        config["tables"][1]["columns"][1]["ingested_dtype"] = clock_type.into();
        fs::write(&config_path, serde_json::to_vec(&config)?)?;
        let ordinary = output_root.join(clock_type).join("ordinary");
        let deferred = output_root.join(clock_type).join("deferred");
        for (root, defer_row_encoding) in [(&ordinary, false), (&deferred, true)] {
            let (_, stats) = ingest_with_stats(
                &config_path,
                root.to_str().unwrap(),
                Dest::Local,
                IngestOptions {
                    defer_row_encoding,
                    ..IngestOptions::default()
                },
            )?;
            assert_eq!(stats.dropped_rows_counts["Events"], expected_drops);
            assert_eq!(stats.node_counts["Events"], 6 - expected_drops);
            if clock_type == "timestamp" {
                assert_eq!(stats.edge_counts["Events_hub_id_to_Hub_id"], 3);
            }
        }
        // One source batch per table and one shard give these builds identical node IDs.
        // Compare both ends of the relation, including ordered neighbors and row values.
        for table in ["events", "hub"] {
            for file in ["edges.bin", "offsets.bin"] {
                let path = Path::new("nodes")
                    .join(table)
                    .join("shard-00000")
                    .join(file);
                assert_eq!(
                    fs::read(ordinary.join(&path))?,
                    fs::read(deferred.join(&path))?,
                    "{clock_type}: {}",
                    path.display()
                );
            }
        }
    }
    Ok(())
}

/// Test 3: Edge table with Date32 out-of-range time_col → rows dropped.
#[test]
fn test_edge_table_date32_out_of_range_drops_rows() -> Result<()> {
    check_edge_time_filtering(false)?;
    check_edge_time_filtering(true)
}

fn check_edge_time_filtering(all_invalid: bool) -> Result<()> {
    let dir = tempdir()?;
    let input_root = dir.path().join("input");
    let output_root = dir.path().join("output");

    // Src table (PK)
    let src_path = input_root.join("src.parquet");
    write_parquet(
        &src_path,
        Schema::new(vec![Field::new("id", DataType::Int64, false)]),
        vec![Arc::new(Int64Array::from(vec![1i64, 2])) as ArrayRef],
    )?;

    // Dst table (PK)
    let dst_path = input_root.join("dst.parquet");
    write_parquet(
        &dst_path,
        Schema::new(vec![Field::new("id", DataType::Int64, false)]),
        vec![Arc::new(Int64Array::from(vec![100i64, 200])) as ArrayRef],
    )?;

    // Edge table with Date32 time_col (only fkey cols + time col, no other cols)
    let edge_path = input_root.join("edges.parquet");
    write_parquet(
        &edge_path,
        Schema::new(vec![
            Field::new("src_id", DataType::Int64, false),
            Field::new("dst_id", DataType::Int64, false),
            Field::new("ts", DataType::Date32, false),
        ]),
        vec![
            Arc::new(Int64Array::from(vec![1i64, 1, 2, 2])) as ArrayRef,
            Arc::new(Int64Array::from(vec![100i64, 200, 100, 200])) as ArrayRef,
            Arc::new(Date32Array::from(if all_invalid { vec![446824; 4] } else { vec![
                19738,   // 2024-01-15 (valid)
                446824,  // 3193-05-13 (out of range)
                19875,   // 2024-06-01 (valid)
                385314,  // 3024-12-15 (out of range)
            ] })) as ArrayRef,
        ],
    )?;

    let config = serde_json::json!({
        "dataset_name": "edge_date32_test",
        "tables": [
            {
                "name": "Src",
                "source": {"type": "parquet", "paths": [src_path.to_string_lossy()]},
                "primary_key": "id",
                "columns": [{"name": "id", "ingested_dtype": "int64"}]
            },
            {
                "name": "Dst",
                "source": {"type": "parquet", "paths": [dst_path.to_string_lossy()]},
                "primary_key": "id",
                "columns": [{"name": "id", "ingested_dtype": "int64"}]
            },
            {
                "name": "Edges",
                "source": {"type": "parquet", "paths": [edge_path.to_string_lossy()]},
                "create_time": "ts",
                "edge_table": {
                    "src_fk": {"edge_column": "src_id", "ref_table": "Src"},
                    "dst_fk": {"edge_column": "dst_id", "ref_table": "Dst"}
                },
                "columns": [
                    {"name": "src_id", "ingested_dtype": "int64"},
                    {"name": "dst_id", "ingested_dtype": "int64"},
                    {"name": "ts", "ingested_dtype": "timestamp"}
                ]
            }
        ]
    });

    let config_path = dir.path().join("config.json");
    fs::write(&config_path, serde_json::to_vec_pretty(&config)?)?;

    let (_metadata, stats) = ingest_with_stats(
        &config_path,
        output_root.to_str().unwrap(),
        Dest::Local,
        IngestOptions::default(),
    )?;

    println!("dropped_rows_counts: {:?}", stats.dropped_rows_counts);
    println!("edge_counts: {:?}", stats.edge_counts);

    let edges_dropped = *stats.dropped_rows_counts.get("Edges").unwrap_or(&0);
    assert_eq!(edges_dropped, if all_invalid { 4 } else { 2 }, "Should drop 2 edge rows with out-of-range dates, got {edges_dropped}");

    // Each valid edge row creates edges in both directions
    let fwd_edge_count = stats.edge_counts.iter()
        .find(|(k, _)| k.contains("Edges") && k.contains("src_to_dst"))
        .map(|(_, v)| *v).unwrap_or(0);
    assert_eq!(fwd_edge_count, if all_invalid { 0 } else { 2 }, "Should have 2 forward edges, got {fwd_edge_count}");

    Ok(())
}

/// Test 4: Non-time-col Date32 with out-of-range → null feature, row NOT dropped.
#[test]
fn test_non_timecol_out_of_range_keeps_row() -> Result<()> {
    let dir = tempdir()?;
    let input_root = dir.path().join("input");
    let output_root = dir.path().join("output");

    let table_path = input_root.join("data.parquet");
    write_parquet(
        &table_path,
        Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("valid_ts", DataType::Date32, false),
            Field::new("other_ts", DataType::Date32, false),
            Field::new("value", DataType::Int64, false),
        ]),
        vec![
            Arc::new(Int64Array::from(vec![1i64, 2, 3])) as ArrayRef,
            // time_col: all valid
            Arc::new(Date32Array::from(vec![19738, 19875, 20453])) as ArrayRef,
            // non-time-col: one out of range
            Arc::new(Date32Array::from(vec![19738, 446824, 19875])) as ArrayRef,
            Arc::new(Int64Array::from(vec![10, 20, 30])) as ArrayRef,
        ],
    )?;

    let config = serde_json::json!({
        "dataset_name": "non_timecol_range_test",
        "tables": [{
            "name": "Data",
            "source": {"type": "parquet", "paths": [table_path.to_string_lossy()]},
            "primary_key": "id",
            "create_time": "valid_ts",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "valid_ts", "ingested_dtype": "timestamp"},
                {"name": "other_ts", "ingested_dtype": "timestamp"},
                {"name": "value", "ingested_dtype": "int64"}
            ]
        }]
    });

    let config_path = dir.path().join("config.json");
    fs::write(&config_path, serde_json::to_vec_pretty(&config)?)?;

    let (_metadata, stats) = ingest_with_stats(
        &config_path,
        output_root.to_str().unwrap(),
        Dest::Local,
        IngestOptions::default(),
    )?;

    println!("dropped_rows_counts: {:?}", stats.dropped_rows_counts);
    println!("node_counts: {:?}", stats.node_counts);

    // No rows should be dropped — the out-of-range value is in a non-time-col
    let dropped = *stats.dropped_rows_counts.get("Data").unwrap_or(&0);
    assert_eq!(dropped, 0, "Should not drop rows when non-time-col has out-of-range dates, got {dropped}");

    // All 3 rows should be present
    let node_count = *stats.node_counts.get("Data").unwrap_or(&0);
    assert_eq!(node_count, 3, "All 3 rows should be present, got {node_count}");

    Ok(())
}

/// Time64 create_time values are valid Arrow temporal values. They should not
/// be treated as parse failures and silently drop every row.
#[test]
fn test_time64_microsecond_create_time_does_not_drop_rows() -> Result<()> {
    let dir = tempdir()?;
    let input_root = dir.path().join("input");
    let output_root = dir.path().join("output");

    let hub_path = input_root.join("hub.parquet");
    write_parquet(
        &hub_path,
        Schema::new(vec![Field::new("id", DataType::Int64, false)]),
        vec![Arc::new(Int64Array::from(vec![1i64, 2, 3])) as ArrayRef],
    )?;

    let event_path = input_root.join("events.parquet");
    write_parquet(
        &event_path,
        Schema::new(vec![
            Field::new("hub_id", DataType::Int64, false),
            Field::new(
                "ts",
                DataType::Time64(arrow_schema::TimeUnit::Microsecond),
                false,
            ),
            Field::new("value", DataType::Int64, false),
        ]),
        vec![
            Arc::new(Int64Array::from(vec![1i64, 2, 3])) as ArrayRef,
            Arc::new(Time64MicrosecondArray::from(vec![
                1_000_000_i64,
                2_000_000,
                3_000_000,
            ])) as ArrayRef,
            Arc::new(Int64Array::from(vec![10, 20, 30])) as ArrayRef,
        ],
    )?;

    let config = serde_json::json!({
        "dataset_name": "time64_create_time_test",
        "tables": [
            {
                "name": "Hub",
                "source": {"type": "parquet", "paths": [hub_path.to_string_lossy()]},
                "primary_key": "id",
                "columns": [{"name": "id", "ingested_dtype": "int64"}]
            },
            {
                "name": "Events",
                "source": {"type": "parquet", "paths": [event_path.to_string_lossy()]},
                "create_time": "ts",
                "columns": [
                    {"name": "hub_id", "ingested_dtype": "int64"},
                    {"name": "ts", "source_dtype": "time", "ingested_dtype": "timestamp"},
                    {"name": "value", "ingested_dtype": "int64"}
                ],
                "fkeys": [{
                    "src_column": "hub_id",
                    "dst_table": "Hub",
                    "forward": {"time": {"table": "Events", "column": "ts", "unit": "s"}}
                }]
            }
        ]
    });

    let config_path = dir.path().join("config.json");
    fs::write(&config_path, serde_json::to_vec_pretty(&config)?)?;

    let (_metadata, stats) = ingest_with_stats(
        &config_path,
        output_root.to_str().unwrap(),
        Dest::Local,
        IngestOptions::default(),
    )?;

    assert_eq!(
        *stats.dropped_rows_counts.get("Events").unwrap_or(&0),
        0,
        "Time64 create_time values should be accepted, not treated as invalid timestamps",
    );

    let edge_count = stats
        .edge_counts
        .iter()
        .find(|(k, _)| k.contains("Events") && k.contains("Hub") && !k.contains("reverse"))
        .map(|(_, v)| *v)
        .unwrap_or(0);
    assert_eq!(edge_count, 3, "Should preserve all 3 time64 event edges");

    Ok(())
}
/// Reject an unusable base table, not an individual malformed row or empty shard.
#[test]
fn test_all_invalid_required_times_do_not_publish() -> Result<()> {
    for col_stats in [false, true] {
        for value in [Some("not-a-time"), None] {
            let dir = tempdir()?;
            let path = dir.path().join("events.parquet");
            write_parquet(
                &path,
                Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("ts", DataType::Utf8, true),
                ]),
                vec![
                    Arc::new(Int64Array::from(vec![1])) as ArrayRef,
                    Arc::new(StringArray::from(vec![value])) as ArrayRef,
                ],
            )?;
            let config = serde_json::json!({
                "dataset_name": "empty_after_filtering",
                "tables": [{
                    "name": "Events",
                    "source": {"type": "parquet", "paths": [path.to_string_lossy()]},
                    "primary_key": "id", "create_time": "ts",
                    "columns": [{"name": "id", "ingested_dtype": "int64"},
                                {"name": "ts", "source_dtype": "Utf8", "ingested_dtype": "timestamp"}]
                }]
            });
            let config_path = dir.path().join("config.json");
            fs::write(&config_path, serde_json::to_vec(&config)?)?;
            let output_root = dir.path().join("output");
            let error = ingest_with_stats(
                &config_path,
                output_root.to_str().unwrap(),
                Dest::Local,
                IngestOptions {
                    col_stats,
                    ..IngestOptions::default()
                },
            )
            .unwrap_err();
            assert!(diskgraph_ingest::is_non_retryable_ingest_error(&error));
            assert!(
                format!("{error:#}").contains("Events has no usable rows"),
                "{error:#}"
            );
            for marker in ["index_metadata.json", "_MANIFEST.json", "_SUCCESS"] {
                assert!(!output_root.join(marker).exists());
            }
        }
    }
    Ok(())
}

#[test]
fn feature_parse_failures_are_null_and_counted_across_files() -> Result<()> {
    let dir = tempdir()?;
    let output = dir.path().join("output");
    let mut paths = Vec::new();
    for file in 0..2 {
        let path = dir.path().join(format!("part-{file}.parquet"));
        write_parquet(&path, Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("amount", DataType::Utf8, true),
            Field::new("date", DataType::Utf8, true),
        ]), vec![
            Arc::new(Int64Array::from((file * 5..file * 5 + 5).collect::<Vec<i64>>())),
            Arc::new(StringArray::from(vec![Some("not-a-number"), None, Some("2.5"), Some("3.5"), Some("bad")])),
            Arc::new(StringArray::from(vec![Some("not-a-timestamp"), None, Some("2024-01-01"), Some("999999-01-01"), Some("bad")])),
        ])?;
        paths.push(path);
    }
    let config = serde_json::json!({"dataset_name": "parse_failures", "tables": [{
        "name": "features", "data_version": "v1",
        "source": {"type": "parquet", "paths": paths},
        "primary_key": "id",
        "columns": [
            {"name": "id", "ingested_dtype": "int64"},
            {"name": "amount", "ingested_dtype": "float64", "semantic_type": "numerical"},
            {"name": "date", "ingested_dtype": "timestamp", "semantic_type": "timestamp"}
        ]
    }]});
    let config_path = dir.path().join("config.json");
    fs::write(&config_path, serde_json::to_vec(&config)?)?;
    let options = IngestOptions { col_stats: true, ..Default::default() };
    ingest_with_stats(&config_path, output.to_str().unwrap(), Dest::Local, options)?;
    let stats: serde_json::Value = serde_json::from_slice(&fs::read(output.join("col_stats.json"))?)?;
    assert_eq!(stats["features"]["amount"]["parse_fail_count"], 4);
    assert_eq!(stats["features"]["date"]["parse_fail_count"], 6);
    let reader = GraphIndexReader::open(&output.join("index_metadata.json"), &output)?;
    let table = reader.table("features").unwrap();
    assert_eq!(table.node_count(), 10);
    let mut numeric_nulls = 0;
    let mut timestamp_nulls = 0;
    for id in 0..table.node_count() {
        let view = table.edges_for_node(id)?;
        let row = table.decode_node_data_json(&view)?.unwrap();
        numeric_nulls += usize::from(row["amount"].is_null());
        timestamp_nulls += usize::from(row["date"].is_null());
    }
    assert_eq!(numeric_nulls, 6);
    assert_eq!(timestamp_nulls, 8);
    Ok(())
}
