// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use arrow_array::{
    Array, ArrayRef, Float32Array, Int64Array, ListArray, RecordBatch, StringArray,
    TimestampSecondArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use diskgraph_explain::run;
use diskgraph_explain::ExplainConfig;
use diskgraph_ingest::versions::{build_versions, HistorySpec};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;
use tempfile::TempDir;

fn write_parquet(path: &PathBuf, schema: Arc<Schema>, batch: RecordBatch) -> Result<()> {
    let file = File::create(path)?;
    let props = WriterProperties::builder().build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props))?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn write_users(path: &PathBuf) -> Result<()> {
    let ids = vec!["u1", "u2", "u3", "u4", "u5", "u6"];
    let countries = vec!["us", "us", "us", "ca", "ca", "ca"];
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("country", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(ids)) as ArrayRef,
            Arc::new(StringArray::from(countries)),
        ],
    )?;
    write_parquet(path, schema, batch)
}

fn write_devices(path: &PathBuf) -> Result<()> {
    let ids = vec!["d1", "d2", "d3", "d4"];
    let os = vec!["android", "android", "ios", "ios"];
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("os", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(ids)) as ArrayRef,
            Arc::new(StringArray::from(os)),
        ],
    )?;
    write_parquet(path, schema, batch)
}

fn write_edges(path: &PathBuf) -> Result<()> {
    let user_ids = vec!["u1", "u2", "u3", "u4", "u5", "u6"];
    let device_ids = vec!["d1", "d2", "d1", "d3", "d4", "d3"];
    let ts = vec![1_700_000_000i64; 6];
    let schema = Arc::new(Schema::new(vec![
        Field::new("user_id", DataType::Utf8, false),
        Field::new("device_id", DataType::Utf8, false),
        Field::new("ts", DataType::Timestamp(TimeUnit::Second, None), false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(user_ids)) as ArrayRef,
            Arc::new(StringArray::from(device_ids)),
            Arc::new(TimestampSecondArray::from(ts)),
        ],
    )?;
    write_parquet(path, schema, batch)
}

fn write_input(path: &PathBuf) -> Result<()> {
    let ids = vec!["u1", "u2", "u3", "u4", "u5", "u6"];
    let ts = vec![1_700_000_100i64; 6];
    let preds = vec![0.9, 0.85, 0.88, 0.1, 0.2, 0.15];

    let mut values: Vec<f32> = Vec::new();
    let mut offsets: Vec<i32> = Vec::with_capacity(ids.len() + 1);
    offsets.push(0);
    for (i, _) in ids.iter().enumerate() {
        if i < 3 {
            values.push(5.0 + i as f32);
            values.push(5.5 + i as f32);
        } else {
            values.push(0.5 + i as f32);
            values.push(0.7 + i as f32);
        }
        offsets.push(values.len() as i32);
    }

    let list_values = Arc::new(Float32Array::from(values)) as ArrayRef;
    let offsets = OffsetBuffer::new(offsets.into());
    let list_array = ListArray::new(
        Arc::new(Field::new("item", DataType::Float32, false)),
        offsets,
        list_values,
        None,
    );

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("timestamp", DataType::Int64, false),
        Field::new("prediction", DataType::Float32, false),
        Field::new(
            "embedding",
            DataType::List(Arc::new(Field::new("item", DataType::Float32, false))),
            false,
        ),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(ids)) as ArrayRef,
            Arc::new(Int64Array::from(ts)),
            Arc::new(Float32Array::from(preds)),
            Arc::new(list_array),
        ],
    )?;
    write_parquet(path, schema, batch)
}

fn write_config(path: &PathBuf, users: &PathBuf, devices: &PathBuf, edges: &PathBuf) -> Result<()> {
    let config = serde_json::json!({
        "dataset_name": "explain_test",
        "num_shards": 1,
        "edge_format": "binary",
        "tables": [
            {
                "name": "users",
                "source": {"type": "parquet", "paths": [users]},
                "columns": [
                    {"name": "id", "ingested_dtype": "string"},
                    {"name": "country", "ingested_dtype": "string"}
                ],
                "primary_key": "id"
            },
            {
                "name": "devices",
                "source": {"type": "parquet", "paths": [devices]},
                "columns": [
                    {"name": "id", "ingested_dtype": "string"},
                    {"name": "os", "ingested_dtype": "string"}
                ],
                "primary_key": "id"
            },
            {
                "name": "user_device",
                "source": {"type": "parquet", "paths": [edges]},
                "columns": [
                    {"name": "user_id", "ingested_dtype": "string"},
                    {"name": "device_id", "ingested_dtype": "string"},
                    {"name": "ts", "ingested_dtype": "timestamp"}
                ],
                "edge_table": {
                    "src_fk": {"edge_column": "user_id", "ref_table": "users"},
                    "dst_fk": {"edge_column": "device_id", "ref_table": "devices"},
                    "forward": {
                        "time": {
                            "table": "user_device",
                            "column": "ts",
                            "bitwidth": 32,
                            "anchor_time": 0,
                            "unit": "s"
                        }
                    }
                }
            }
        ]
    });
    std::fs::write(path, serde_json::to_vec_pretty(&config)?)?;
    Ok(())
}

fn ingest_and_config(tmp: &TempDir) -> Result<ExplainConfig> {
    let users = tmp.path().join("users.parquet");
    let devices = tmp.path().join("devices.parquet");
    let edges = tmp.path().join("edges.parquet");
    let config_path = tmp.path().join("diskgraph_config.json");
    let index_path = tmp.path().join("index");
    let input = tmp.path().join("input.parquet");
    let explanations = tmp.path().join("explanations.parquet");

    write_users(&users)?;
    write_devices(&devices)?;
    write_edges(&edges)?;
    write_config(&config_path, &users, &devices, &edges)?;
    write_input(&input)?;

    let options = diskgraph_ingest::IngestOptions::default();
    diskgraph_ingest::ingest(
        &config_path,
        index_path.to_str().unwrap(),
        diskgraph_ingest::Dest::Local,
        options,
    )?;

    Ok(serde_json::from_value(serde_json::json!({
        "input_parquet": input,
        "output_parquet": explanations,
        "index_path": index_path,
        "root_table": "users",
        "id_column": "id",
        "timestamp_column": "timestamp",
        "prediction_column": "prediction",
        "embedding_column": "embedding",
        "id_kind": "utf8",
        "id_lookup": "primary_key",
        "timestamp_kind": "int64",
        "num_clusters": 2,
        "kmeans_passes": 2,
        "relation_fanout": 4,
        "max_nodes": 50,
        "feature_top_k": 3,
        "event_top_k": 2,
        "min_support": 1,
        "attributes": [
            {"table": "devices", "columns": [{"name": "os", "kind": "categorical"}]}
        ]
    }))?)
}

#[test]
fn e2e_explain_with_graph_features() -> Result<()> {
    let tmp = TempDir::new()?;
    run(ingest_and_config(&tmp)?)?;

    let expl_file = File::open(tmp.path().join("explanations.parquet"))?;
    let expl_reader = ParquetRecordBatchReaderBuilder::try_new(expl_file)?.build()?;
    let mut rows = 0;
    let mut has_android = false;
    for batch in expl_reader {
        let batch = batch?;
        rows += batch.num_rows();
        // Check explanation_json contains device info
        let explanations_col = batch
            .column(batch.schema().index_of("explanation_json")?)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            let s = explanations_col.value(i);
            if s.contains("android") || s.contains("ios") {
                has_android = true;
            }
        }
    }
    assert_eq!(rows, 6);
    assert!(has_android);

    Ok(())
}

#[test]
fn explain_refuses_index_with_versions() -> Result<()> {
    let tmp = TempDir::new()?;
    let config = ingest_and_config(&tmp)?;
    let audit = tmp.path().join("users_audit.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("column_name", DataType::Utf8, false),
        Field::new("old_value", DataType::Utf8, false),
        Field::new("new_value", DataType::Utf8, false),
        Field::new(
            "changed_at",
            DataType::Timestamp(TimeUnit::Second, None),
            false,
        ),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["u1"])) as ArrayRef,
            Arc::new(StringArray::from(vec!["country"])),
            Arc::new(StringArray::from(vec!["ca"])),
            Arc::new(StringArray::from(vec!["us"])),
            Arc::new(TimestampSecondArray::from(vec![1_000])),
        ],
    )?;
    write_parquet(&audit, schema, batch)?;
    let spec = HistorySpec::from_json(
        &serde_json::json!({"tables": {"users": {"audit_log": {
            "paths": [audit], "key": "id", "column": "column_name",
            "old_value": "old_value", "new_value": "new_value", "changed_at": "changed_at"
        }}}})
        .to_string(),
    )?;
    build_versions(&tmp.path().join("index"), &spec)?;

    let error = run(config).unwrap_err();
    assert!(
        format!("{error:#}").contains("versions sidecar"),
        "{error:#}"
    );
    Ok(())
}

#[test]
fn explain_refuses_index_with_edge_versions() -> Result<()> {
    use diskgraph_index::edge_versions::{
        relation_shard_dir, write_edge_manifest, EdgeVersionDirection, EdgeVersionsManifest,
        ForwardEdgeEntry, ForwardShardWriter, RelationEdgeVersionsMeta, EDGE_VERSIONS_DIR,
        EDGE_VERSIONS_FORMAT_VERSION,
    };
    use diskgraph_index::graph::GraphIndexReader;
    use diskgraph_index::versions::VERSIONS_DIR;
    use std::collections::BTreeMap;

    let tmp = TempDir::new()?;
    let config = ingest_and_config(&tmp)?;
    let index_path = tmp.path().join("index");
    let reader = GraphIndexReader::open(&index_path.join("index_metadata.json"), &index_path)?;
    let rel = reader
        .metadata()
        .edge_relations
        .iter()
        .find(|r| r.src_type == "users" && r.dst_type == "devices")
        .expect("users -> devices relation")
        .clone();
    let users = reader.table("users").unwrap();
    let (min_id, max_id) = users.shard_id_range(0).unwrap();
    let nodes = max_id - min_id + 1;
    let build_id = reader.metadata().index_build_id.clone().unwrap();
    let clock = reader.metadata().timestamp_unit;
    let has_sort_key = rel.dest_sort_key_bits.is_some();
    drop(reader);

    let edges_root = index_path.join(VERSIONS_DIR).join(EDGE_VERSIONS_DIR);
    let shard_dir = relation_shard_dir(&edges_root, &rel.name, 0);
    let mut writer = ForwardShardWriter::create(&shard_dir, 0, nodes, has_sort_key)?;
    writer.push(&ForwardEdgeEntry {
        local: 0,
        times: vec![1_000],
        dsts: vec![0],
        sort_keys: if has_sort_key { vec![0] } else { vec![] },
    })?;
    let shard_meta = writer.finish()?;

    let mut relations = BTreeMap::new();
    relations.insert(
        rel.name.clone(),
        RelationEdgeVersionsMeta {
            direction: EdgeVersionDirection::Forward,
            src_type: rel.src_type.clone(),
            dst_type: rel.dst_type.clone(),
            has_sort_key,
            shards: vec![shard_meta],
        },
    );
    write_edge_manifest(
        &edges_root,
        &EdgeVersionsManifest {
            format_version: EDGE_VERSIONS_FORMAT_VERSION,
            base_index_build_id: build_id,
            timestamp_unit: clock,
            relations,
        },
    )?;

    let error = run(config).unwrap_err();
    assert!(
        format!("{error:#}").contains("versions sidecar"),
        "{error:#}"
    );
    Ok(())
}
