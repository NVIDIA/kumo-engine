// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::util::display::array_value_to_string;
use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
    TimestampNanosecondArray,
};
use diskgraph_core::time::Seconds;
use diskgraph_core::tt_builder::{DiskGraphTTPlan, FactPseudoTimeSpec, RowFilter};
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_index::versions::{
    write_versions, EntryBatch, ShardVersionsInput, TableVersionsInput,
};
use diskgraph_ingest::{ingest, Dest, IngestOptions};
use diskgraph_rowpack::{IngestedType, RowPackDecoder, RowPackEncoder, RowPackScratch, ValueRef};
use diskgraph_train_table::batch_aggregate::{self, PreparedAggregatePlan};
use diskgraph_train_table::errors::TTGenResult;
use diskgraph_train_table::parquet_dataset::ordered_tt_dataset_parts;
use diskgraph_train_table::pseudo_time::FactPseudoTime;
use diskgraph_train_table::rhs_catalog::rhs_catalog;
use diskgraph_train_table::ttgen_executor::execute_tt_pass;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use serde_json::{json, Value as Json};

type Change<'a> = (u64, i64, &'a str, Json);

const USER_COLUMNS: &[&str] = &["active", "tier", "cap", "seen"];

fn write_parquet(path: &Path, columns: Vec<(&str, ArrayRef)>) {
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let file = fs::File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn build_index(root: &Path, num_shards: usize) -> PathBuf {
    let (users, products, orders) = (
        root.join("users.parquet"),
        root.join("products.parquet"),
        root.join("orders.parquet"),
    );
    write_parquet(
        &users,
        vec![
            (
                "user_id",
                Arc::new(Int64Array::from(vec![0, 1, 2])) as ArrayRef,
            ),
            (
                "active",
                Arc::new(BooleanArray::from(vec![false, true, true])),
            ),
            (
                "tier",
                Arc::new(StringArray::from(vec!["bronze", "bronze", "silver"])),
            ),
            ("score", Arc::new(Float64Array::from(vec![5.0; 3]))),
            ("cap", Arc::new(Float64Array::from(vec![10.0; 3]))),
            ("seen", Arc::new(Int64Array::from(vec![0; 3]))),
            ("created_at", Arc::new(Int64Array::from(vec![0, 0, 1100]))),
        ],
    );
    write_parquet(
        &products,
        vec![
            (
                "product_id",
                Arc::new(Int64Array::from(vec![0, 1])) as ArrayRef,
            ),
            (
                "category",
                Arc::new(StringArray::from(vec!["shoes", "hats"])),
            ),
        ],
    );
    write_parquet(
        &orders,
        vec![
            (
                "order_id",
                Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4, 5])) as ArrayRef,
            ),
            (
                "user_id",
                Arc::new(Int64Array::from(vec![0, 1, 2, 0, 1, 2])),
            ),
            (
                "product_id",
                Arc::new(Int64Array::from(vec![0, 0, 1, 0, 0, 1])),
            ),
            ("amount", Arc::new(Float64Array::from(vec![1.0; 6]))),
            ("status", Arc::new(StringArray::from(vec!["open"; 6]))),
            (
                "ts",
                Arc::new(Int64Array::from(vec![1200, 1200, 1200, 2200, 2200, 2200])),
            ),
        ],
    );
    let columns = |specs: &[(&str, &str)]| -> Json {
        specs
            .iter()
            .map(|(name, dtype)| json!({"name": name, "ingested_dtype": dtype}))
            .collect()
    };
    let order_time =
        json!({"table": "orders", "column": "ts", "bitwidth": 16, "anchor_time": 0, "unit": "s"});
    let config = json!({
        "dataset_name": "ttgen_versions",
        "num_shards": num_shards,
        "tables": [
            {
                "name": "users",
                "source": {"type": "parquet", "paths": [users]},
                "primary_key": "user_id",
                "columns": columns(&[
                    ("user_id", "int64"), ("active", "bool"), ("tier", "string"),
                    ("score", "float64"), ("cap", "float64"), ("seen", "int64"),
                    ("created_at", "int64"),
                ]),
            },
            {
                "name": "products",
                "source": {"type": "parquet", "paths": [products]},
                "primary_key": "product_id",
                "columns": columns(&[("product_id", "int64"), ("category", "string")]),
            },
            {
                "name": "orders",
                "source": {"type": "parquet", "paths": [orders]},
                "primary_key": "order_id",
                "columns": columns(&[
                    ("order_id", "int64"), ("user_id", "int64"), ("product_id", "int64"),
                    ("amount", "float64"), ("status", "string"), ("ts", "int64"),
                ]),
                "fkeys": [
                    {"src_column": "user_id", "dst_table": "users", "reverse": {"time": order_time}},
                    {"src_column": "product_id", "dst_table": "products"},
                ],
            },
        ],
    });
    let config_path = root.join("config.json");
    fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    ingest_index(root)
}

fn ingest_index(root: &Path) -> PathBuf {
    let index = root.join("index");
    let options = IngestOptions {
        parallel: false,
        ..Default::default()
    };
    let config_path = root.join("config.json");
    ingest(&config_path, index.to_str().unwrap(), Dest::Local, options).unwrap();
    index
}

fn open_index(index: &Path) -> GraphIndexReader {
    GraphIndexReader::open(&index.join("index_metadata.json"), index).unwrap()
}

fn base_values(table: &TableReader, node: u64) -> Json {
    let decoder = table.node_data_decoder().unwrap();
    let base = table
        .edges_for_node(node)
        .unwrap()
        .node_data()
        .unwrap()
        .unwrap();
    decoder.decode_json(decoder.row_or_null(base)).unwrap()
}

fn encode_row(decoder: &RowPackDecoder, json: &Json) -> Vec<u8> {
    let values: Vec<ValueRef> = decoder
        .context()
        .columns
        .iter()
        .map(|spec| match (&json[&spec.name], spec.logical_type) {
            (Json::Bool(flag), _) => ValueRef::Bool(*flag),
            (Json::String(text), _) => ValueRef::String(text),
            (Json::Number(number), IngestedType::Int64) => {
                ValueRef::Int64(number.as_i64().unwrap())
            }
            (Json::Number(number), _) => ValueRef::Float64(number.as_f64().unwrap()),
            _ => ValueRef::Null,
        })
        .collect();
    let mut row = Vec::new();
    let mut scratch = RowPackScratch::new(decoder.context());
    let encoder = RowPackEncoder::new(decoder.context().clone()).unwrap();
    encoder
        .encode_row_into(&values, &mut row, &mut scratch)
        .unwrap();
    row
}

fn stored_rows(table: &TableReader) -> BTreeMap<u64, Json> {
    (0..table.node_count())
        .map(|offset| table.node_id_from_offset(offset).unwrap())
        .map(|node| (node, base_values(table, node)))
        .collect()
}

fn write_rows(path: &Path, decoder: &RowPackDecoder, rows: &[&Json]) {
    let columns = decoder.context().columns.iter().map(|spec| {
        let values = rows.iter().map(|row| &row[&spec.name]);
        let array: ArrayRef = match spec.logical_type {
            IngestedType::Bool => Arc::new(BooleanArray::from_iter(values.map(Json::as_bool))),
            IngestedType::String => Arc::new(StringArray::from_iter(values.map(Json::as_str))),
            IngestedType::Int64 => Arc::new(Int64Array::from_iter(values.map(Json::as_i64))),
            _ => Arc::new(Float64Array::from_iter(values.map(Json::as_f64))),
        };
        (spec.name.as_str(), array)
    });
    write_parquet(path, columns.collect());
}

fn write_sidecar(index: &Path, tables: &[(&str, &[&str], &[Change])]) {
    let reader = open_index(index);
    let mut histories = Vec::new();
    for (name, _, changes) in tables {
        let table = reader.table(name).unwrap();
        let mut latest = stored_rows(&table);
        let mut history: BTreeMap<u64, Vec<(i64, &str, Json)>> = BTreeMap::new();
        for (node, time, column, value) in changes.iter() {
            let cell = &mut latest.get_mut(node).unwrap()[*column];
            let old = std::mem::replace(cell, value.clone());
            let steps = history.entry(*node).or_default();
            steps.push((*time, *column, old));
        }
        if !changes.is_empty() {
            let rows: Vec<&Json> = latest.values().collect();
            let path = index.with_file_name(format!("{name}.parquet"));
            write_rows(&path, table.node_data_decoder().unwrap(), &rows);
        }
        histories.push((latest, history));
    }
    drop(reader);
    ingest_index(index.parent().unwrap());
    let reader = open_index(index);
    let mut inputs = BTreeMap::new();
    for ((name, changed, _), (latest, history)) in tables.iter().zip(&histories) {
        let table = reader.table(name).unwrap();
        assert_eq!(&stored_rows(&table), latest);
        let decoder = table.node_data_decoder().unwrap();
        let column_index = |column: &str| {
            let columns = &decoder.context().columns;
            columns.iter().position(|spec| spec.name == column).unwrap()
        };
        let mut batches = vec![EntryBatch::default(); table.shard_count()];
        for (node, steps) in history {
            let rows: Vec<(usize, Vec<u8>)> = steps
                .iter()
                .map(|(_, column, old)| {
                    let mut values = latest[node].clone();
                    values[*column] = old.clone();
                    (column_index(column), encode_row(decoder, &values))
                })
                .collect();
            let mut series: BTreeMap<usize, Vec<_>> = BTreeMap::new();
            for (tick, (column, row)) in rows.iter().enumerate() {
                let mut cells = Vec::new();
                decoder.row_cells(row, &[*column], &mut cells).unwrap();
                series.entry(*column).or_default().push((tick, cells[0]));
            }
            let series: Vec<_> = series
                .iter()
                .map(|(column, pairs)| (*column, &pairs[..]))
                .collect();
            let ticks: Vec<i64> = steps.iter().map(|step| step.0).collect();
            let (shard, local) = table.shard_for_node(*node).unwrap();
            batches[shard]
                .push(decoder, local, &ticks, &series)
                .unwrap();
        }
        let shards = batches
            .into_iter()
            .enumerate()
            .map(|(shard, batch)| ShardVersionsInput {
                shard,
                nodes: table
                    .shard_id_range(shard)
                    .map_or(0, |(first, last)| last + 1 - first),
                batches: vec![batch],
            })
            .collect();
        let input = TableVersionsInput {
            changed_columns: changed.iter().map(|column| column.to_string()).collect(),
            shards,
        };
        inputs.insert(name.to_string(), input);
    }
    let build = reader.metadata().index_build_id.clone().unwrap();
    let clock = reader.metadata().timestamp_unit;
    drop(reader);
    write_versions(index, &build, clock, json!({}), &inputs, b"{}").unwrap();
}

fn user_changes() -> Vec<Change<'static>> {
    vec![
        (0, 1500, "active", json!(true)),
        (1, 1500, "tier", json!("gold")),
        (1, 1800, "tier", json!("platinum")),
        (2, 1500, "cap", json!(1.0)),
    ]
}

fn history_index() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let index = build_index(dir.path(), 1);
    write_sidecar(&index, &[("users", USER_COLUMNS, &user_changes())]);
    (dir, index)
}

fn execute(plan: &Json, index: &Path, column: &str) -> TTGenResult<Vec<String>> {
    let plan: DiskGraphTTPlan<Seconds> = serde_json::from_value(plan.clone()).unwrap();
    let out = tempfile::tempdir()?;
    let output = execute_tt_pass(&plan, index, out.path())?;
    let mut rows = Vec::new();
    for part in ordered_tt_dataset_parts(&output.tt_parquet_path)? {
        for batch in ParquetRecordBatchReaderBuilder::try_new(fs::File::open(part)?)?.build()? {
            let batch = batch.unwrap();
            let entity = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let time = batch
                .column(1)
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()
                .unwrap();
            let value = batch.column_by_name(column).unwrap();
            for row in 0..batch.num_rows() {
                let shown = array_value_to_string(value, row).unwrap();
                rows.push((entity.value(row), time.value(row) / 1_000_000_000, shown));
            }
        }
    }
    rows.sort();
    Ok(rows
        .into_iter()
        .map(|(entity, time, value)| format!("{entity}@{time}={value}"))
        .collect())
}

fn orders_edge() -> Json {
    json!({"src_table": "users", "src_col": "user_id", "dst_table": "orders", "dst_col": "user_id"})
}

fn products_edge() -> Json {
    json!({"src_table": "orders", "src_col": "product_id", "dst_table": "products", "dst_col": "product_id"})
}

fn category() -> Json {
    json!({"remote": {"path": [products_edge()], "column": "category"}})
}

fn aggregate(alias: &str, func: &str, target: Option<&str>, window: i64, row_filter: Json) -> Json {
    json!({"aggregate": {
        "alias": alias, "path": [orders_edge()], "func": func, "target_col": target,
        "window": [0, window], "row_filter": row_filter,
    }})
}

fn count_orders(row_filter: Json) -> Json {
    aggregate("cnt", "count", None, 500, row_filter)
}

fn compare(lhs: Json, op: &str, rhs: Json) -> Json {
    json!({"compare": {"lhs": lhs, "op": op, "rhs": rhs}})
}

fn column(alias: &str, table: &str, name: &str) -> Json {
    json!({"column": {"alias": alias, "table": table, "column": name}})
}

fn base_plan() -> Json {
    json!({
        "entity": {"table": "users", "column": "user_id", "time_col": null, "valid_to_col": null, "filter": null},
        "temporal": {"timestamps": [1000, 2000], "forecast_length": 1},
        "prediction_type": "node",
        "stages": [{"ops": [count_orders(Json::Null)]}],
        "target_stype": "numerical",
    })
}

fn plan_with(ops: Json) -> Json {
    let mut plan = base_plan();
    plan["stages"] = json!([{"ops": ops}]);
    plan
}

fn order_plan(stages: Json) -> Json {
    let mut plan = base_plan();
    plan["entity"]["table"] = json!("orders");
    plan["entity"]["column"] = json!("order_id");
    plan["stages"] = stages;
    plan
}

fn active_filter() -> Json {
    compare(
        json!({"column": "active"}),
        "eq",
        json!({"constant": {"bool": true}}),
    )
}

fn split_plan() -> Json {
    let mut plan = base_plan();
    plan["temporal"]["timestamps"] = json!([1000, 1600, 2000]);
    plan["split"] = json!({
        "kind": "ManualSplit",
        "split_column": "users.tier",
        "manual_train_values": ["bronze"],
        "manual_val_values": ["silver"],
        "manual_test_values": ["gold", "platinum"],
    });
    plan
}

fn label_plan() -> Json {
    let mut plan = plan_with(json!([
        aggregate("wide", "count", None, 900, Json::Null),
        aggregate("cnt", "count", None, 400, Json::Null),
        {"compare": {"alias": "ordered", "lhs": "cnt", "op": "gt", "rhs": {"int": 0}}},
        {"has_edges": {"alias": "linked", "path": [orders_edge()], "window": [0, 600]}},
        {"logical_op": {"alias": "both", "op": "and", "operands": ["ordered", "linked"]}},
        column("tier", "users", "tier"),
        {"compare": {"alias": "gold", "lhs": "tier", "op": "eq", "rhs": {"str": "gold"}}},
        {"logical_op": {"alias": "label", "op": "and", "operands": ["both", "gold"]}},
    ]));
    plan["temporal"]["timestamps"] = json!([899, 900, 1000, 2000]);
    plan["target_stype"] = json!("boolean");
    plan
}

fn frame_query(column: &str) -> String {
    let frame = json!({
        "name": "o", "root_type": "users", "path": [], "column_path": [orders_edge()],
        "time_column": null, "start_seconds": null, "stop_seconds": null, "distinct": false, "columns": [column],
    });
    let sequence = json!({"name": "s", "frame": "o", "columns": [column], "order": "ascending"});
    json!({"frames": [frame], "sequences": [sequence]}).to_string()
}

fn pseudo_time(reader: &GraphIndexReader, target_col: &str) -> TTGenResult<FactPseudoTime> {
    let spec = FactPseudoTimeSpec {
        table: "orders".to_string(),
        entity_col: "user_id".to_string(),
        target_col: target_col.to_string(),
    };
    FactPseudoTime::new(reader, "users", "user_id", &spec)
}

#[test]
fn entity_filter_reads_value_at_anchor() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_index(dir.path(), 1);
    let mut plan = base_plan();
    plan["entity"]["filter"] = active_filter();
    let before = ["1@1000=1", "1@2000=1", "2@1000=1", "2@2000=1"];
    assert_eq!(execute(&plan, &index, "TARGET1").unwrap(), before);
    write_sidecar(&index, &[("users", USER_COLUMNS, &user_changes())]);
    let after = ["0@2000=1", "1@1000=1", "1@2000=1", "2@1000=1", "2@2000=1"];
    assert_eq!(execute(&plan, &index, "TARGET1").unwrap(), after);
}

#[test]
fn split_value_reads_value_at_anchor() {
    let (_dir, index) = history_index();
    let rows = [
        "0@1000=bronze",
        "0@1600=bronze",
        "0@2000=bronze",
        "1@1000=bronze",
        "1@1600=gold",
        "1@2000=platinum",
        "2@1000=silver",
        "2@1600=silver",
        "2@2000=silver",
    ];
    assert_eq!(execute(&split_plan(), &index, "users.tier").unwrap(), rows);
}

#[test]
fn entity_column_operands_read_seed_at_anchor_and_label_at_window_end() {
    let (_dir, index) = history_index();
    let mut plan = base_plan();
    plan["entity"]["filter"] = compare(
        json!({"column": "score"}),
        "gt",
        json!({"entity_column": "cap"}),
    );
    assert_eq!(execute(&plan, &index, "TARGET1").unwrap(), ["2@2000=1"]);

    let under_cap = compare(
        json!({"column": "amount"}),
        "lt",
        json!({"entity_column": "cap"}),
    );
    let mut plan = plan_with(json!([count_orders(under_cap)]));
    plan["temporal"]["timestamps"] = json!([900, 1000, 2000]);
    let rows = [
        "0@900=1", "0@1000=1", "0@2000=1", "1@900=1", "1@1000=1", "1@2000=1", "2@900=1",
        "2@1000=0", "2@2000=0",
    ];
    assert_eq!(execute(&plan, &index, "TARGET1").unwrap(), rows);
}

#[test]
fn lag_include_bit_per_anchor() {
    let (_dir, index) = history_index();
    let mut plan = base_plan();
    plan["entity"]["filter"] = active_filter();
    plan["temporal"] =
        json!({"timestamps": [1000, 1500, 2000], "forecast_length": 1, "lag_timesteps": 1});
    let rows = [
        "0@1000=false",
        "0@1500=true",
        "0@2000=true",
        "1@1000=true",
        "1@1500=true",
        "1@2000=true",
        "2@1000=true",
        "2@1500=true",
        "2@2000=true",
    ];
    assert_eq!(execute(&plan, &index, "ENTITY_INCLUDE_BIT").unwrap(), rows);
}

#[test]
fn non_temporal_plan_reads_at_emitted_timestamp() {
    let (_dir, index) = history_index();
    let mut plan = plan_with(json!([column("tier", "users", "tier")]));
    plan["temporal"] = Json::Null;
    plan["entity"]["filter"] = active_filter();
    plan["target_stype"] = json!("categorical");
    assert_eq!(
        execute(&plan, &index, "TARGET1").unwrap(),
        ["1@0=bronze", "2@0=silver"]
    );
    plan["entity"]["default_time_value"] = json!(2000);
    let at_2000 = ["0@2000=bronze", "1@2000=platinum", "2@2000=silver"];
    assert_eq!(execute(&plan, &index, "TARGET1").unwrap(), at_2000);
}

#[test]
fn entity_column_label_reads_latest_label_window_end() {
    let (_dir, index) = history_index();
    let rows = [
        "0@899=false",
        "0@900=false",
        "0@1000=false",
        "0@2000=false",
        "1@899=false",
        "1@900=true",
        "1@1000=true",
        "1@2000=false",
        "2@899=false",
        "2@900=false",
        "2@1000=false",
        "2@2000=false",
    ];
    assert_eq!(execute(&label_plan(), &index, "TARGET1").unwrap(), rows);
}

#[test]
fn entity_after_last_change_reads_the_stored_row() {
    let (_dir, index) = history_index();
    let mut plan = plan_with(json!([column("tier", "users", "tier")]));
    plan["temporal"]["timestamps"] = json!([1000, 1800, 2000]);
    plan["entity"]["filter"] = active_filter();
    plan["target_stype"] = json!("categorical");
    let rows = [
        "0@1800=bronze",
        "0@2000=bronze",
        "1@1000=bronze",
        "1@1800=platinum",
        "1@2000=platinum",
        "2@1000=silver",
        "2@1800=silver",
        "2@2000=silver",
    ];
    assert_eq!(execute(&plan, &index, "TARGET1").unwrap(), rows);
}

#[test]
fn versioned_rows_on_a_later_shard() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_index(dir.path(), 2);
    let (node, user) = {
        let reader = open_index(&index);
        let users = reader.table("users").unwrap();
        let node = users.node_count() - 1;
        let (shard, local) = users.shard_for_node(node).unwrap();
        assert!(
            shard > 0 && local < node,
            "node {node} is local {local} of shard {shard}"
        );
        (node, base_values(&users, node)["user_id"].as_i64().unwrap())
    };
    let plans = [
        (split_plan(), "users.tier", vec!["1600=gold", "2000=gold"]),
        (
            label_plan(),
            "TARGET1",
            vec!["900=true", "1000=true", "2000=true"],
        ),
    ];
    let before: Vec<_> = plans
        .iter()
        .map(|(plan, column, _)| execute(plan, &index, column).unwrap())
        .collect();
    let change = (node, 1500, "tier", json!("gold"));
    write_sidecar(&index, &[("users", &["tier"], &[change])]);
    for ((plan, column, changed), before) in plans.iter().zip(before) {
        let after = execute(plan, &index, column).unwrap();
        let rows: Vec<_> = after
            .into_iter()
            .filter(|row| !before.contains(row))
            .collect();
        let expected: Vec<_> = changed.iter().map(|row| format!("{user}@{row}")).collect();
        assert_eq!(rows, expected);
    }
}

#[test]
fn unchanged_columns_and_counted_columns_stay_readable() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_index(dir.path(), 1);
    let positive = compare(
        json!({"column": "amount"}),
        "gt",
        json!({"constant": {"float": 0.0}}),
    );
    let two_hops = json!({"aggregate": {
        "alias": "n", "path": [orders_edge(), products_edge()], "func": "count", "window": [0, 500],
    }});
    let plans = [
        base_plan(),
        plan_with(json!([count_orders(positive)])),
        plan_with(json!([aggregate(
            "cnt",
            "count",
            Some("status"),
            500,
            Json::Null
        )])),
        plan_with(json!([two_hops])),
    ];
    let before: Vec<_> = plans
        .iter()
        .map(|plan| execute(plan, &index, "TARGET1").unwrap())
        .collect();
    write_sidecar(
        &index,
        &[
            ("users", USER_COLUMNS, &user_changes()),
            ("orders", &["status"], &[]),
            ("products", &["category"], &[]),
        ],
    );
    for (plan, rows) in plans.iter().zip(&before) {
        assert_eq!(&execute(plan, &index, "TARGET1").unwrap(), rows);
    }
    let mut plan = base_plan();
    plan["entity"]["time_col"] = json!("created_at");
    let rows = ["0@1000=1", "0@2000=1", "1@1000=1", "1@2000=1", "2@2000=1"];
    assert_eq!(execute(&plan, &index, "TARGET1").unwrap(), rows);
    let reader = open_index(&index);
    assert!(pseudo_time(&reader, "product_id").is_ok());
    let frame = batch_aggregate::execute(&reader, "users", &[0], &[3000], &frame_query("amount"));
    assert!(frame.is_ok());
}

#[test]
fn reads_of_changed_columns_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_index(dir.path(), 1);
    write_sidecar(
        &index,
        &[
            ("users", USER_COLUMNS, &user_changes()),
            ("orders", &["status", "amount"], &[]),
            ("products", &["category"], &[]),
        ],
    );
    let open = compare(
        json!({"column": "status"}),
        "eq",
        json!({"constant": {"str": "open"}}),
    );
    let shoes = compare(category(), "eq", json!({"constant": {"str": "shoes"}}));
    let same_product = compare(json!({"column": "order_id"}), "eq", category());
    let under_cap = compare(
        json!({"column": "order_id"}),
        "lt",
        json!({"entity_column": "cap"}),
    );
    let user_id = column("uid", "users", "user_id");
    let sum = aggregate("s", "sum", Some("amount"), 500, Json::Null);
    let mut time_col = base_plan();
    time_col["entity"]["time_col"] = json!("seen");
    let mut valid_to = base_plan();
    valid_to["entity"]["valid_to_col"] = json!("seen");
    let tier_op = plan_with(json!([column("tier", "users", "tier"), user_id]));
    let cap_operand = plan_with(json!([count_orders(under_cap.clone()), user_id]));
    let below_cap = json!({"compare": {
        "alias": "cnt", "op": "lt", "rhs": {"entity_column": "cap"},
    }});
    let mut stage_cap = base_plan();
    stage_cap["stages"] =
        json!([{"ops": [count_orders(Json::Null)], "filter": below_cap}, {"ops": [user_id]}]);
    let mut entity_remote = order_plan(json!([{"ops": [column("t", "orders", "order_id")]}]));
    entity_remote["entity"]["filter"] = shoes.clone();
    let same_category = json!({"compare": {"alias": "a", "op": "eq", "rhs": category()}});
    let stage_remote = order_plan(json!([
        {"ops": [column("a", "orders", "order_id")], "filter": same_category},
        {"ops": [column("t", "orders", "product_id")]},
    ]));
    let parent = order_plan(json!([{"ops": [{"column": {
        "alias": "c", "table": "products", "column": "category", "path": [products_edge()],
    }}]}]));
    let has_edges = plan_with(json!([{"has_edges": {
        "alias": "h", "path": [orders_edge()], "window": [0, 500], "row_filter": open,
    }}]));
    let two_hops = plan_with(json!([{"aggregate": {
        "alias": "c", "path": [orders_edge(), products_edge()], "func": "count_distinct",
        "target_col": "category", "window": [0, 500],
    }}]));
    let items = aggregate(
        "items",
        "list_distinct",
        Some("product_id"),
        500,
        Json::Null,
    );
    let mut link = plan_with(json!([items]));
    link["prediction_type"] = json!({"link": {"include_frequency": false}});
    link["split"] = json!({"kind": "CustomLinkSplit", "split_column": "orders.status"});
    link["target_stype"] = json!("multicategorical");
    let lags = json!({"autoregression": {
        "alias": "lags", "target_op": sum, "lag_offsets": [-1000],
    }});
    let future = json!({"future_labels": {
        "alias": "next", "target_op": sum, "future_offsets": [0],
    }});
    let cases = [
        (time_col, "users", "seen", "the entity time columns"),
        (valid_to, "users", "seen", "the entity time columns"),
        (
            tier_op,
            "users",
            "tier",
            "an entity column op outside the label",
        ),
        (cap_operand, "users", "cap", "a row filter"),
        (stage_cap, "users", "cap", "a stage filter"),
        (
            plan_with(json!([count_orders(shoes)])),
            "products",
            "category",
            "a row filter",
        ),
        (
            plan_with(json!([count_orders(same_product)])),
            "products",
            "category",
            "a row filter",
        ),
        (entity_remote, "products", "category", "the entity filter"),
        (stage_remote, "products", "category", "a stage filter"),
        (
            parent,
            "products",
            "category",
            "a column op on a related table",
        ),
        (
            plan_with(json!([count_orders(open.clone())])),
            "orders",
            "status",
            "a row filter",
        ),
        (has_edges, "orders", "status", "a row filter"),
        (plan_with(json!([sum])), "orders", "amount", "an aggregate"),
        (two_hops, "products", "category", "an aggregate"),
        (link, "orders", "status", "an aggregate"),
        (
            plan_with(json!([lags, count_orders(Json::Null)])),
            "orders",
            "amount",
            "an aggregate",
        ),
        (
            plan_with(json!([future, count_orders(Json::Null)])),
            "orders",
            "amount",
            "an aggregate",
        ),
    ];
    let mut errors: Vec<(String, String)> = cases
        .iter()
        .map(|(plan, table, column, site)| {
            let error = execute(plan, &index, "TARGET1")
                .err()
                .map(|error| error.to_string());
            (
                error.unwrap_or_default(),
                format!("column '{column}' of table '{table}' in {site}"),
            )
        })
        .collect();
    let reader = open_index(&index);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let filter: RowFilter = serde_json::from_value(open.clone()).unwrap();
    let catalog = rhs_catalog(&reader, "orders", Some(&filter), &pool).err();
    let fact = pseudo_time(&reader, "status").err();
    let frame = batch_aggregate::execute(&reader, "users", &[0], &[3000], &frame_query("status"));
    let other_paths = [
        (
            catalog.map(|error| error.to_string()),
            "the RHS catalog filter",
        ),
        (fact.map(|error| error.to_string()), "the fact pseudo time"),
        (frame.err(), "a temporal row query"),
    ];
    for (error, site) in other_paths {
        let expected = format!("column 'status' of table 'orders' in {site}");
        errors.push((error.unwrap_or_default(), expected));
    }
    for (row_filter, table, column) in [(open, "orders", "status"), (under_cap, "users", "cap")] {
        let mut plan = plan_with(json!([{"aggregate": {
            "alias": "cnt", "path": [orders_edge()], "func": "count", "time_col": "ts",
            "window": [0, 500], "row_filter": row_filter,
        }}]));
        plan["temporal"] = Json::Null;
        let error = PreparedAggregatePlan::prepare(&reader, "users", &plan.to_string()).err();
        let expected = format!("column '{column}' of table '{table}' in a row filter");
        errors.push((error.unwrap_or_default(), expected));
    }
    let failures: Vec<_> = errors
        .iter()
        .filter(|(error, expected)| !error.contains(expected.as_str()))
        .collect();
    assert!(failures.is_empty(), "{failures:#?}");
}

fn write_edge_versions_for_products_and_orders(index: &Path) {
    write_edge_versions(index, true);
}

fn write_edge_versions(index: &Path, include_users_to_orders: bool) {
    use diskgraph_index::edge_versions::{
        relation_shard_dir, write_edge_manifest, EdgeVersionDirection, EdgeVersionsManifest,
        ForwardEdgeEntry, ForwardShardWriter, RelationEdgeVersionsMeta, ReverseEdgeEntry,
        ReverseEdgeInterval, ReverseShardWriter, EDGE_VERSIONS_DIR, EDGE_VERSIONS_FORMAT_VERSION,
    };
    use diskgraph_index::versions::VERSIONS_DIR;

    let reader = open_index(index);
    let build_id = reader.metadata().index_build_id.clone().unwrap();
    let clock = reader.metadata().timestamp_unit;

    // Locate the forward relation orders -> products (product_id) and reverse relation users -> orders.
    let orders_to_products = reader
        .metadata()
        .edge_relations
        .iter()
        .find(|r| r.src_type == "orders" && r.dst_type == "products")
        .expect("orders -> products relation")
        .clone();
    let users_to_orders = reader
        .metadata()
        .edge_relations
        .iter()
        .find(|r| r.src_type == "users" && r.dst_type == "orders")
        .expect("users -> orders relation")
        .clone();

    let orders_table = reader.table("orders").unwrap();
    let users_table = reader.table("users").unwrap();
    let products_table = reader.table("products").unwrap();
    let (orders_min, orders_max) = orders_table.shard_id_range(0).unwrap();
    let orders_nodes = orders_max - orders_min + 1;
    let (users_min, users_max) = users_table.shard_id_range(0).unwrap();
    let users_nodes = users_max - users_min + 1;

    // Resolve actual node ids for order_id == 0, product_id == 0 ("shoes"), product_id == 1 ("hats").
    let order0 = (0..orders_table.node_count())
        .map(|off| orders_table.node_id_from_offset(off).unwrap())
        .find(|&n| base_values(&orders_table, n)["order_id"].as_i64() == Some(0))
        .unwrap();
    let prod_shoes = (0..products_table.node_count())
        .map(|off| products_table.node_id_from_offset(off).unwrap())
        .find(|&n| base_values(&products_table, n)["category"].as_str() == Some("shoes"))
        .unwrap();
    let prod_hats = (0..products_table.node_count())
        .map(|off| products_table.node_id_from_offset(off).unwrap())
        .find(|&n| base_values(&products_table, n)["category"].as_str() == Some("hats"))
        .unwrap();
    let (_, order0_local) = orders_table.shard_for_node(order0).unwrap();
    let fwd_has_sk = orders_to_products.dest_sort_key_bits.is_some();
    let rev_has_sk = users_to_orders.dest_sort_key_bits.is_some();
    drop(reader);

    let edges_root = index.join(VERSIONS_DIR).join(EDGE_VERSIONS_DIR);

    // Order 0 initially pointed to prod_hats ("hats") at t=0, switched to prod_shoes ("shoes") at t=1500.
    let fwd_dir = relation_shard_dir(&edges_root, &orders_to_products.name, 0);
    let mut fwd = ForwardShardWriter::create(&fwd_dir, 0, orders_nodes, fwd_has_sk).unwrap();
    fwd.push(&ForwardEdgeEntry {
        local: order0_local,
        times: vec![0, 1500],
        dsts: vec![prod_hats, prod_shoes],
        sort_keys: if fwd_has_sk { vec![0, 0] } else { vec![] },
    })
    .unwrap();
    let fwd_meta = fwd.finish().unwrap();

    let mut relations = BTreeMap::new();
    relations.insert(
        orders_to_products.name.clone(),
        RelationEdgeVersionsMeta {
            direction: EdgeVersionDirection::Forward,
            src_type: orders_to_products.src_type.clone(),
            dst_type: orders_to_products.dst_type.clone(),
            has_sort_key: fwd_has_sk,
            shards: vec![fwd_meta],
        },
    );
    if include_users_to_orders {
        // Also mark users -> orders as versioned (reverse) so windowed aggregations over it are refused.
        let rev_dir = relation_shard_dir(&edges_root, &users_to_orders.name, 0);
        let mut rev = ReverseShardWriter::create(&rev_dir, 0, users_nodes, rev_has_sk).unwrap();
        rev.push(&ReverseEdgeEntry {
            local: 0,
            open: vec![ReverseEdgeInterval {
                src_id: order0,
                t_start: 1200,
                t_end: i64::MAX,
                sort_key: 0,
            }],
            closed: vec![],
        })
        .unwrap();
        let rev_meta = rev.finish().unwrap();
        relations.insert(
            users_to_orders.name.clone(),
            RelationEdgeVersionsMeta {
                direction: EdgeVersionDirection::Reverse,
                src_type: users_to_orders.src_type.clone(),
                dst_type: users_to_orders.dst_type.clone(),
                has_sort_key: rev_has_sk,
                shards: vec![rev_meta],
            },
        );
    }
    write_edge_manifest(
        &edges_root,
        &EdgeVersionsManifest {
            format_version: EDGE_VERSIONS_FORMAT_VERSION,
            base_index_build_id: build_id,
            timestamp_unit: clock,
            relations,
        },
    )
    .unwrap();
}

#[test]
fn pit_remote_filter_and_column_traversal_over_mutable_forward_fk() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_index(dir.path(), 1);
    // Notice: NO node versions on `orders` (entity_table.has_versions() == false),
    // ONLY edge versions on orders -> products!
    write_edge_versions_for_products_and_orders(&index);

    // 1. PIT Column traversal over mutable forward FK: orders -> products.category
    // Order 0 has "hats" at t=1000 and "shoes" at t=2000; other orders are unmutated.
    let mut col_plan = order_plan(json!([{
        "ops": [{
            "column": {
                "alias": "cat",
                "table": "products",
                "column": "category",
                "path": [products_edge()],
            }
        }]
    }]));
    col_plan["target_stype"] = json!("categorical");
    let rows = execute(&col_plan, &index, "TARGET1").unwrap();
    assert!(rows.contains(&"0@1000=hats".to_string()), "{rows:?}");
    assert!(rows.contains(&"0@2000=shoes".to_string()), "{rows:?}");
    // Unmutated order 1 stays "shoes" at both anchors.
    assert!(rows.contains(&"1@1000=shoes".to_string()), "{rows:?}");
    assert!(rows.contains(&"1@2000=shoes".to_string()), "{rows:?}");

    // 2. PIT Remote entity_filter on `orders` (which has NO node versions!):
    // Filter category == "hats". Order 0 passes at t=1000 and is filtered out at t=2000!
    // Unmutated orders 2 and 5 have product 1 ("hats") at both t=1000 and t=2000.
    let mut filter_plan = order_plan(json!([{
        "ops": [column("oid", "orders", "order_id")]
    }]));
    filter_plan["entity"]["filter"] =
        compare(category(), "eq", json!({"constant": {"str": "hats"}}));
    let filtered = execute(&filter_plan, &index, "TARGET1").unwrap();
    assert_eq!(
        filtered,
        vec![
            "0@1000=0",
            "2@1000=2",
            "2@2000=2",
            "5@1000=5",
            "5@2000=5",
        ]
    );
}

#[test]
fn windowed_pql_and_side_paths_refuse_mutable_fk_relations() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_index(dir.path(), 1);
    write_edge_versions_for_products_and_orders(&index);

    // Windowed Aggregate over mutable FK users -> orders must fail closed.
    let err = execute(&base_plan(), &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string()
            .contains("cannot run a windowed aggregation over mutable foreign-key relation"),
        "unexpected error: {err}"
    );

    // Windowed HasEdges over mutable FK users -> orders must fail closed.
    let has_edges_plan = plan_with(json!([{
        "has_edges": {
            "alias": "h",
            "path": [orders_edge()],
            "window": [0, 500],
        }
    }]));
    let err = execute(&has_edges_plan, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string()
            .contains("cannot run a windowed aggregation over mutable foreign-key relation"),
        "unexpected error: {err}"
    );

    // Non-temporal Aggregate over mutable FK must fail closed.
    let mut non_temporal_agg = plan_with(json!([{
        "aggregate": {
            "alias": "cnt",
            "path": [orders_edge()],
            "func": "count",
            "window": null,
        }
    }]));
    non_temporal_agg["temporal"] = Json::Null;
    let err = execute(&non_temporal_agg, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string().contains("mutable foreign-key relation"),
        "unexpected error: {err}"
    );

    // Side paths: rhs_catalog, FactPseudoTime, batch_aggregate all fail closed.
    let reader = open_index(&index);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let remote_filter: RowFilter = serde_json::from_value(compare(
        category(),
        "eq",
        json!({"constant": {"str": "shoes"}}),
    ))
    .unwrap();
    let catalog_err = rhs_catalog(&reader, "orders", Some(&remote_filter), &pool)
        .err()
        .expect("rhs_catalog must refuse mutable FK filter");
    assert!(
        catalog_err
            .to_string()
            .contains("mutable foreign-key relation"),
        "unexpected catalog error: {catalog_err}"
    );

    let fact_err = pseudo_time(&reader, "product_id")
        .err()
        .expect("FactPseudoTime must refuse mutable FK relation");
    assert!(
        fact_err.to_string().contains("mutable foreign-key relation"),
        "unexpected pseudo_time error: {fact_err}"
    );

    let frame_err = batch_aggregate::execute(&reader, "users", &[0], &[3000], &frame_query("amount"))
        .err()
        .expect("batch_aggregate must refuse mutable FK relation");
    assert!(
        frame_err.contains("mutable foreign-key relation"),
        "unexpected frame error: {frame_err}"
    );
}

#[test]
fn non_temporal_and_windowed_row_filters_refuse_mutable_fk_relations() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_index(dir.path(), 1);
    // Only `orders -> products` is mutable; `users -> orders` is NOT versioned, so
    // any refusal on `users -> orders` aggregations must come from `row_filter` itself.
    write_edge_versions(&index, false);

    let shoes = compare(category(), "eq", json!({"constant": {"str": "shoes"}}));

    // 1. Non-temporal entity_filter over mutable FK must fail closed.
    let mut non_temporal_entity_filter = order_plan(json!([{
        "ops": [column("oid", "orders", "order_id")]
    }]));
    non_temporal_entity_filter["temporal"] = Json::Null;
    non_temporal_entity_filter["entity"]["filter"] = shoes.clone();
    let err = execute(&non_temporal_entity_filter, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string()
            .contains("cannot run a non-temporal entity filter over mutable foreign-key relation"),
        "unexpected non-temporal entity_filter error: {err}"
    );

    // 2. Non-temporal stage.filter (Remote) over mutable FK must fail closed.
    let same_category = json!({"compare": {"alias": "a", "op": "eq", "rhs": category()}});
    let mut non_temporal_stage_filter = order_plan(json!([
        {"ops": [column("a", "orders", "order_id")], "filter": same_category},
        {"ops": [column("t", "orders", "product_id")]},
    ]));
    non_temporal_stage_filter["temporal"] = Json::Null;
    let err = execute(&non_temporal_stage_filter, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string()
            .contains("cannot run a non-temporal stage filter over mutable foreign-key relation"),
        "unexpected non-temporal stage.filter error: {err}"
    );

    // 3. Non-temporal Column op over mutable FK must fail closed.
    let mut non_temporal_col = order_plan(json!([{
        "ops": [{
            "column": {
                "alias": "cat",
                "table": "products",
                "column": "category",
                "path": [products_edge()],
            }
        }]
    }]));
    non_temporal_col["temporal"] = Json::Null;
    non_temporal_col["target_stype"] = json!("categorical");
    let err = execute(&non_temporal_col, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string()
            .contains("cannot run a non-temporal column op over mutable foreign-key relation"),
        "unexpected non-temporal Column error: {err}"
    );

    // 4. Non-temporal Aggregate row_filter over mutable FK (unversioned outer path) must fail closed.
    let mut non_temporal_agg_filter = plan_with(json!([{
        "aggregate": {
            "alias": "cnt",
            "path": [orders_edge()],
            "func": "count",
            "window": null,
            "row_filter": shoes.clone(),
        }
    }]));
    non_temporal_agg_filter["temporal"] = Json::Null;
    let err = execute(&non_temporal_agg_filter, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string()
            .contains("cannot run a non-temporal aggregation over mutable foreign-key relation"),
        "unexpected non-temporal aggregate row_filter error: {err}"
    );

    // 5. Non-temporal HasEdges row_filter over mutable FK (unversioned outer path) must fail closed.
    let mut non_temporal_he_filter = plan_with(json!([{
        "has_edges": {
            "alias": "h",
            "path": [orders_edge()],
            "window": null,
            "row_filter": shoes.clone(),
        }
    }]));
    non_temporal_he_filter["temporal"] = Json::Null;
    let err = execute(&non_temporal_he_filter, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string()
            .contains("cannot run a non-temporal aggregation over mutable foreign-key relation"),
        "unexpected non-temporal has_edges row_filter error: {err}"
    );

    // 6. Windowed Aggregate row_filter over mutable FK (unversioned outer path) must fail closed.
    let windowed_agg_filter = plan_with(json!([count_orders(shoes.clone())]));
    let err = execute(&windowed_agg_filter, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string()
            .contains("cannot run a windowed aggregation over mutable foreign-key relation"),
        "unexpected windowed aggregate row_filter error: {err}"
    );

    // 7. Windowed HasEdges row_filter over mutable FK (unversioned outer path) must fail closed.
    let windowed_he_filter = plan_with(json!([{
        "has_edges": {
            "alias": "h",
            "path": [orders_edge()],
            "window": [0, 500],
            "row_filter": shoes,
        }
    }]));
    let err = execute(&windowed_he_filter, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string()
            .contains("cannot run a windowed aggregation over mutable foreign-key relation"),
        "unexpected windowed has_edges row_filter error: {err}"
    );
}

#[test]
fn corrupt_edge_version_sidecar_propagates_error_in_ttgen() {
    use diskgraph_index::edge_versions::{relation_shard_dir, EDGE_VERSIONS_DIR};
    use diskgraph_index::versions::VERSIONS_DIR;

    let dir = tempfile::tempdir().unwrap();
    let index = build_index(dir.path(), 1);
    write_edge_versions(&index, false);

    let reader = open_index(&index);
    let orders_to_products_name = reader
        .metadata()
        .edge_relations
        .iter()
        .find(|r| r.src_type == "orders" && r.dst_type == "products")
        .expect("orders -> products relation")
        .name
        .clone();
    drop(reader);

    // Corrupt the entry count header in `entries.bin` so `open_index` succeeds
    // while `forward_override_at` returns a corruption error.
    let entries_path = relation_shard_dir(
        &index.join(VERSIONS_DIR).join(EDGE_VERSIONS_DIR),
        &orders_to_products_name,
        0,
    )
    .join("entries.bin");
    let mut bytes = fs::read(&entries_path).unwrap();
    bytes[0..4].copy_from_slice(&999u32.to_le_bytes());
    fs::write(&entries_path, &bytes).unwrap();

    let hats = compare(category(), "eq", json!({"constant": {"str": "hats"}}));

    // 1. Column op over corrupt mutable FK must return Err, not NULL.
    let mut col_plan = order_plan(json!([{
        "ops": [{
            "column": {
                "alias": "cat",
                "table": "products",
                "column": "category",
                "path": [products_edge()],
            }
        }]
    }]));
    col_plan["target_stype"] = json!("categorical");
    let err = execute(&col_plan, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string().contains("versions sidecar"),
        "unexpected column error: {err}"
    );

    // 2. entity_filter over corrupt mutable FK must return Err, not false.
    let mut filter_plan = order_plan(json!([{
        "ops": [column("oid", "orders", "order_id")]
    }]));
    filter_plan["entity"]["filter"] = hats.clone();
    let err = execute(&filter_plan, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string().contains("versions sidecar"),
        "unexpected entity_filter error: {err}"
    );

    // 3. stage.filter over corrupt mutable FK must return Err, not false.
    let same_category = json!({"compare": {"alias": "a", "op": "eq", "rhs": category()}});
    let stage_filter_plan = order_plan(json!([
        {"ops": [column("a", "orders", "order_id")], "filter": same_category},
        {"ops": [column("t", "orders", "product_id")]},
    ]));
    let err = execute(&stage_filter_plan, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string().contains("versions sidecar"),
        "unexpected stage.filter error: {err}"
    );

    // 4. Unwindowed temporal Aggregate whose row_filter traverses corrupt mutable FK must return Err.
    let agg_filter_plan = plan_with(json!([{
        "aggregate": {
            "alias": "cnt",
            "path": [orders_edge()],
            "func": "count",
            "window": null,
            "row_filter": hats.clone(),
        }
    }]));
    let err = execute(&agg_filter_plan, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string().contains("versions sidecar"),
        "unexpected aggregate row_filter error: {err}"
    );

    // 5. Unwindowed temporal HasEdges whose row_filter traverses corrupt mutable FK must return Err.
    let he_filter_plan = plan_with(json!([{
        "has_edges": {
            "alias": "h",
            "path": [orders_edge()],
            "window": null,
            "row_filter": hats,
        }
    }]));
    let err = execute(&he_filter_plan, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string().contains("versions sidecar"),
        "unexpected has_edges row_filter error: {err}"
    );

    // 6. Unwindowed temporal Aggregate whose path traverses corrupt mutable FK must return Err.
    let agg_path_plan = order_plan(json!([{
        "ops": [{
            "aggregate": {
                "alias": "cnt",
                "path": [products_edge()],
                "func": "count",
                "window": null,
            }
        }]
    }]));
    let err = execute(&agg_path_plan, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string().contains("versions sidecar"),
        "unexpected aggregate path error: {err}"
    );
}

#[test]
fn autoregression_and_future_labels_ops_report_accurate_site() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_index(dir.path(), 1);
    write_edge_versions(&index, false);

    let agg_target = json!({
        "aggregate": {
            "alias": "cnt",
            "path": [products_edge()],
            "func": "count",
            "window": null,
        }
    });

    let ar_plan = order_plan(json!([{
        "ops": [{
            "autoregression": {
                "alias": "ar_cnt",
                "target_op": agg_target,
                "lag_offsets": [-1000],
            }
        }]
    }]));
    let ar_err = execute(&ar_plan, &index, "TARGET1").unwrap_err().to_string();
    assert!(
        ar_err.contains("cannot run an autoregression target over mutable foreign-key relation"),
        "unexpected autoregression error: {ar_err}"
    );
    assert!(
        !ar_err.contains("in v1"),
        "error should not mention internal v1: {ar_err}"
    );

    let fl_plan = order_plan(json!([{
        "ops": [{
            "future_labels": {
                "alias": "fl_cnt",
                "target_op": agg_target,
                "future_offsets": [0],
            }
        }]
    }]));
    let fl_err = execute(&fl_plan, &index, "TARGET1").unwrap_err().to_string();
    assert!(
        fl_err.contains("cannot run a future-labels target over mutable foreign-key relation"),
        "unexpected future_labels error: {fl_err}"
    );
    assert!(
        !fl_err.contains("in v1"),
        "error should not mention internal v1: {fl_err}"
    );
}
