// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use diskgraph_index::graph::GraphIndexReader;
use diskgraph_index::versions::{
    write_versions, ShardVersionsInput, TableVersionsInput, VersionEntry,
};
use diskgraph_ingest::{ingest, Dest, IngestOptions};
use diskgraph_rowpack::{RowPackEncoder, RowPackScratch, ValueRef};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const T1: i64 = 1_700_000_000;

fn write_parquet(path: &Path, columns: Vec<(&str, ArrayRef)>) -> Result<()> {
    let batch = RecordBatch::try_from_iter(columns)?;
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(fs::File::create(path)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn ingest_users(dir: &Path) -> Result<PathBuf> {
    let users = dir.join("users.parquet");
    let orders = dir.join("orders.parquet");
    let names = vec!["ann", "bob", "cy", "dee", "eve", "fay"];
    write_parquet(
        &users,
        vec![
            (
                "id",
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6])) as ArrayRef,
            ),
            ("name", Arc::new(StringArray::from(names))),
            (
                "score",
                Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            ),
        ],
    )?;
    write_parquet(
        &orders,
        vec![
            (
                "id",
                Arc::new(Int64Array::from(vec![10, 11, 12])) as ArrayRef,
            ),
            ("user_id", Arc::new(Int64Array::from(vec![4, 4, 5]))),
        ],
    )?;
    let config = json!({
        "dataset_name": "versions_reader",
        "num_shards": 2,
        "tables": [
            {
                "name": "users",
                "source": {"type": "parquet", "paths": [users]},
                "primary_key": "id",
                "columns": [
                    {"name": "id", "ingested_dtype": "int64"},
                    {"name": "name", "ingested_dtype": "string"},
                    {"name": "score", "ingested_dtype": "float64"}
                ]
            },
            {
                "name": "orders",
                "source": {"type": "parquet", "paths": [orders]},
                "primary_key": "id",
                "columns": [
                    {"name": "id", "ingested_dtype": "int64"},
                    {"name": "user_id", "ingested_dtype": "int64"}
                ],
                "fkeys": [{"src_column": "user_id", "dst_table": "users"}]
            }
        ]
    });
    let config_path = dir.join("config.json");
    fs::write(&config_path, serde_json::to_vec(&config)?)?;
    let index = dir.join("index");
    ingest(
        &config_path,
        index.to_str().unwrap(),
        Dest::Local,
        IngestOptions::default(),
    )?;
    Ok(index)
}

fn open(index: &Path) -> Result<GraphIndexReader> {
    GraphIndexReader::open(&index.join("index_metadata.json"), index)
}

#[test]
fn node_data_at_switches_at_change_time() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let index = ingest_users(dir.path())?;
    let reader = open(&index)?;
    let users = reader.table("users").unwrap();
    let target = users.node_count() - 1;
    let (shard, local) = users.shard_for_node(target).unwrap();
    assert!(
        local < target,
        "node {target} is local {local} of shard {shard}"
    );
    let base_row = |node: u64| -> Result<Vec<u8>> {
        Ok(users.edges_for_node(node)?.node_data()?.unwrap().to_vec())
    };
    let base = base_row(target)?;
    let others = [(0, base_row(0)?), (target - 1, base_row(target - 1)?)];
    let decoder = users.node_data_decoder().unwrap().clone();
    let id = decoder.decode_json(decoder.row_or_null(&base))?["id"].as_i64();
    let encoder = RowPackEncoder::new(decoder.context().clone())?;
    let values = [
        ValueRef::Int64(id.unwrap()),
        ValueRef::String("restricted"),
        ValueRef::Float64(9.5),
    ];
    let mut row = Vec::new();
    let mut scratch = RowPackScratch::new(decoder.context());
    encoder.encode_row_into(&values, &mut row, &mut scratch)?;
    assert_ne!(row, base);

    let (min_id, max_id) = users.shard_id_range(shard).unwrap();
    let entries = vec![VersionEntry {
        local,
        times: vec![T1],
        rows: vec![row.clone()],
    }];
    let table = TableVersionsInput {
        changed_columns: vec!["name".to_string(), "score".to_string()],
        shards: vec![ShardVersionsInput {
            shard,
            nodes: max_id - min_id + 1,
            entries,
        }],
    };
    let build_id = reader.metadata().index_build_id.clone().unwrap();
    let clock = reader.metadata().timestamp_unit;
    drop(users);
    drop(reader);
    let tables = BTreeMap::from([("users".to_string(), table)]);
    write_versions(&index, &build_id, clock, json!({}), &tables)?;

    let reader = open(&index)?;
    let users = reader.table("users").unwrap();
    assert!(users.has_versions());
    assert_eq!(users.changed_columns(), ["name", "score"]);
    assert!(users.shard_versions(shard).is_some());
    assert_eq!(users.version_at(target, T1 - 1)?, 0);
    assert_eq!(users.version_at(target, T1)?, 1);
    assert_eq!(users.node_data_at(target, T1 - 1)?, Some(&base[..]));
    assert_eq!(users.node_data_at(target, T1)?, Some(&row[..]));
    assert_eq!(users.node_data_at(target, i64::MAX)?, Some(&row[..]));
    for (other, other_base) in &others {
        assert_eq!(users.node_data_at(*other, T1)?, Some(&other_base[..]));
    }
    let at_t1 = users.node_data_at(target, T1)?.unwrap();
    let decoded = decoder.decode_json(decoder.row_or_null(at_t1))?;
    assert_eq!(decoded["name"], "restricted");
    assert_eq!(decoded["score"], 9.5);
    assert!(!reader.table("orders").unwrap().has_versions());
    Ok(())
}

#[test]
fn open_fails_on_stale_versions() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let index = ingest_users(dir.path())?;
    let metadata = open(&index)?.metadata().clone();
    let build_id = metadata.index_build_id.unwrap();
    let clock = metadata.timestamp_unit;
    write_versions(&index, &build_id, clock, json!({}), &BTreeMap::new())?;
    assert!(open(&index).is_ok());

    write_versions(&index, "stale-build", clock, json!({}), &BTreeMap::new())?;
    let error = open(&index).err().unwrap();
    assert!(format!("{error:#}").contains("stale-build"), "{error:#}");
    Ok(())
}

#[test]
fn index_without_versions_is_unchanged() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let index = ingest_users(dir.path())?;
    let reader = open(&index)?;
    assert_eq!(reader.tables().len(), 2);
    for table in reader.tables() {
        assert!(!table.has_versions());
        assert!(table.changed_columns().is_empty());
        for shard in 0..table.shard_count() {
            assert!(table.shard_versions(shard).is_none());
        }
        for offset in 0..table.node_count() {
            let node = table.node_id_from_offset(offset).unwrap();
            let base = table.edges_for_node(node)?.node_data()?;
            for tau in [i64::MIN, 0, T1, i64::MAX] {
                assert_eq!(table.version_at(node, tau)?, 0);
                assert_eq!(table.node_data_at(node, tau)?, base);
            }
        }
    }
    Ok(())
}
