// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_index::versions::{
    write_versions, EntryBatch, ShardVersionsInput, TableVersionsInput,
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

fn ints(values: &[i64]) -> ArrayRef {
    Arc::new(Int64Array::from(values.to_vec()))
}

fn ingest_users(dir: &Path) -> Result<PathBuf> {
    let users = dir.join("users.parquet");
    let orders = dir.join("orders.parquet");
    let names = vec!["ann", "bob", "cy", "dee", "eve", "fay"];
    let scores = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    write_parquet(
        &users,
        vec![
            ("id", ints(&[1, 2, 3, 4, 5, 6])),
            ("name", Arc::new(StringArray::from(names))),
            ("score", Arc::new(Float64Array::from(scores))),
        ],
    )?;
    write_parquet(
        &orders,
        vec![("id", ints(&[10, 11, 12])), ("user_id", ints(&[4, 4, 5]))],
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

fn version_at(table: &TableReader, node: u64, tau: i64) -> Result<i64> {
    let (shard, local) = table.shard_for_node(node).unwrap();
    let versions = table.shard_versions(shard);
    versions.map_or(Ok(0), |versions| versions.version_at(local, tau))
}

#[test]
fn versions_switch_at_change_time() -> Result<()> {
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
    let base = users.edges_for_node(target)?.node_data()?.unwrap().to_vec();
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
    let mut cells = Vec::new();
    decoder.row_cells(&row, &[1, 2], &mut cells)?;
    let (name, score) = ([(0, cells[0])], [(0, cells[1])]);
    let mut batch = EntryBatch::default();
    batch.push(&decoder, local, &[T1], &[(1, &name[..]), (2, &score[..])])?;
    let table = TableVersionsInput {
        changed_columns: vec!["name".to_string(), "score".to_string()],
        history_end: Some(T1),
        shards: vec![ShardVersionsInput {
            shard,
            nodes: max_id - min_id + 1,
            batches: vec![batch],
        }],
    };
    let build_id = reader.metadata().index_build_id.clone().unwrap();
    let clock = reader.metadata().timestamp_unit;
    drop(users);
    drop(reader);
    let tables = BTreeMap::from([("users".to_string(), table)]);
    write_versions(&index, &build_id, clock, json!({}), &tables, b"{}")?;

    let reader = open(&index)?;
    let users = reader.table("users").unwrap();
    assert!(users.has_versions());
    assert_eq!(users.changed_columns(), ["name", "score"]);
    assert_eq!(version_at(&users, target, T1 - 1)?, 1);
    assert_eq!(version_at(&users, target, T1)?, 0);
    assert_eq!(version_at(&users, target, i64::MAX)?, 0);
    for other in [0, target - 1] {
        assert_eq!(version_at(&users, other, T1 - 1)?, 0);
    }
    let versions = users.shard_versions(shard).unwrap();
    let mut out = Vec::new();
    assert_eq!(versions.row(&decoder, local, 1, &base, &mut out)?, &row[..]);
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
    let tables = BTreeMap::new();
    write_versions(&index, &build_id, clock, json!({}), &tables, b"{}")?;
    assert!(open(&index).is_ok());

    write_versions(&index, "stale-build", clock, json!({}), &tables, b"{}")?;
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
    }
    Ok(())
}
