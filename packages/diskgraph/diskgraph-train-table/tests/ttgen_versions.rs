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
    let under_cap = compare(
        json!({"column": "order_id"}),
        "lt",
        json!({"entity_column": "cap"}),
    );
    let mut time_col = base_plan();
    time_col["entity"]["time_col"] = json!("seen");
    let mut valid_to = base_plan();
    valid_to["entity"]["valid_to_col"] = json!("seen");

    // Still-refused cases: changed entity time columns & side paths (rhs_catalog, FactPseudoTime, batch_aggregate).
    let cases = [
        (time_col, "users", "seen", "the entity time columns"),
        (valid_to, "users", "seen", "the entity time columns"),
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
fn non_temporal_and_side_paths_refuse_mutable_fk_relations() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_index(dir.path(), 1);
    write_edge_versions_for_products_and_orders(&index);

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
fn non_temporal_row_filters_refuse_mutable_fk_relations() {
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
            "row_filter": shoes,
        }
    }]));
    non_temporal_he_filter["temporal"] = Json::Null;
    let err = execute(&non_temporal_he_filter, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string()
            .contains("cannot run a non-temporal aggregation over mutable foreign-key relation"),
        "unexpected non-temporal has_edges row_filter error: {err}"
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

    let mut ar_plan = order_plan(json!([{
        "ops": [{
            "autoregression": {
                "alias": "ar_cnt",
                "target_op": agg_target,
                "lag_offsets": [-1000],
            }
        }]
    }]));
    ar_plan["temporal"] = Json::Null;
    let ar_err = execute(&ar_plan, &index, "TARGET1").unwrap_err().to_string();
    assert!(
        ar_err.contains("cannot run an autoregression target over mutable foreign-key relation"),
        "unexpected autoregression error: {ar_err}"
    );
    assert!(
        !ar_err.contains("in v1"),
        "error should not mention internal v1: {ar_err}"
    );

    let mut fl_plan = order_plan(json!([{
        "ops": [{
            "future_labels": {
                "alias": "fl_cnt",
                "target_op": agg_target,
                "future_offsets": [0],
            }
        }]
    }]));
    fl_plan["temporal"] = Json::Null;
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

// ─── Ticket #42 / Group A → Group B Oracle Suite (Semantics A, B, C & T__versions) ───

fn build_tickets_groups_index(root: &Path) -> PathBuf {
    use diskgraph_core::sortkey::SortKeyEncoder;
    use diskgraph_index::edge_versions::{
        relation_shard_dir, write_edge_manifest, EdgeVersionDirection, EdgeVersionsManifest,
        ForwardEdgeEntry, ForwardShardWriter, RelationEdgeVersionsMeta, ReverseEdgeEntry,
        ReverseEdgeInterval, ReverseShardWriter, EDGE_VERSIONS_DIR, EDGE_VERSIONS_FORMAT_VERSION,
    };
    use diskgraph_index::versions::write_versions_with_staging;
    use std::cmp::Reverse;

    let groups_path = root.join("groups.parquet");
    let tickets_path = root.join("tickets.parquet");

    // Final (current) state at t = +inf:
    //   groups:
    //     0 (Group A): region = "AMER"  (was "EMEA" before t = 600)
    //     1 (Group B): region = "APAC"  (always "APAC")
    //   tickets:
    //     42: created_at=100, group_id=1 (A on [100,500), B on [500,+inf)),
    //         score=100.0 (10 on (-inf,300), 50 on [300,700), 100 on [700,+inf)),
    //         priority="P3" ("P2" on (-inf,300), "P1" on [300,700), "P3" on [700,+inf)),
    //         weight=1.0 (unchanged)
    //     43: created_at=150, group_id=0 (bounced: A on [150,300), B on [300,600), A on [600,+inf)),
    //         score=20.0 (unchanged),
    //         priority="P1" ("P2" on (-inf,400), "P1" on [400,+inf)),
    //         weight=2.0 (unchanged)
    //     44: created_at=600, group_id=1 (always B, unmutated FK!),
    //         score=5.0 (unchanged),
    //         priority="P3" (unchanged),
    //         weight=3.0 (unchanged)
    write_parquet(
        &groups_path,
        vec![
            ("group_id", Arc::new(Int64Array::from(vec![0, 1])) as ArrayRef),
            ("region", Arc::new(StringArray::from(vec!["AMER", "APAC"]))),
        ],
    );
    write_parquet(
        &tickets_path,
        vec![
            ("ticket_id", Arc::new(Int64Array::from(vec![42, 43, 44])) as ArrayRef),
            ("group_id", Arc::new(Int64Array::from(vec![1, 0, 1]))),
            ("score", Arc::new(Float64Array::from(vec![100.0, 20.0, 5.0]))),
            ("priority", Arc::new(StringArray::from(vec!["P3", "P1", "P3"]))),
            ("weight", Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0]))),
            ("created_at", Arc::new(Int64Array::from(vec![100, 150, 600]))),
        ],
    );

    let cols = |specs: &[(&str, &str)]| -> Json {
        specs
            .iter()
            .map(|(n, d)| json!({"name": n, "ingested_dtype": d}))
            .collect()
    };
    let ticket_time = json!({
        "table": "tickets", "column": "created_at",
        "bitwidth": 16, "anchor_time": 0, "unit": "s"
    });
    let config = json!({
        "dataset_name": "tickets_groups_versions",
        "num_shards": 1,
        "tables": [
            {
                "name": "groups",
                "source": {"type": "parquet", "paths": [groups_path]},
                "primary_key": "group_id",
                "columns": cols(&[("group_id", "int64"), ("region", "string")]),
            },
            {
                "name": "tickets",
                "source": {"type": "parquet", "paths": [tickets_path]},
                "primary_key": "ticket_id",
                "columns": cols(&[
                    ("ticket_id", "int64"), ("group_id", "int64"),
                    ("score", "float64"), ("priority", "string"),
                    ("weight", "float64"), ("created_at", "int64"),
                ]),
                "fkeys": [
                    {"src_column": "group_id", "dst_table": "groups", "reverse": {"time": ticket_time}},
                ],
            },
        ],
    });
    fs::write(root.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    let index = ingest_index(root);

    let reader = open_index(&index);
    let build_id = reader.metadata().index_build_id.clone().unwrap();
    let clock = reader.metadata().timestamp_unit;
    let groups_tbl = reader.table("groups").unwrap();
    let tickets_tbl = reader.table("tickets").unwrap();

    let node_by_pk = |tbl: &TableReader, pk_col: &str, pk_val: i64| -> u64 {
        (0..tbl.node_count())
            .map(|o| tbl.node_id_from_offset(o).unwrap())
            .find(|&n| base_values(tbl, n)[pk_col].as_i64() == Some(pk_val))
            .unwrap()
    };
    let g_a = node_by_pk(&groups_tbl, "group_id", 0);
    let g_b = node_by_pk(&groups_tbl, "group_id", 1);
    let t_42 = node_by_pk(&tickets_tbl, "ticket_id", 42);
    let t_43 = node_by_pk(&tickets_tbl, "ticket_id", 43);
    let t_44 = node_by_pk(&tickets_tbl, "ticket_id", 44);

    // Helper to build node-version TableVersionsInput for a table.
    let build_node_versions = |tbl: &TableReader,
                               changed_cols: &[&str],
                               changes: &[(u64, i64, &str, Json)]|
     -> TableVersionsInput {
        let decoder = tbl.node_data_decoder().unwrap();
        let col_idx = |name: &str| {
            decoder
                .context()
                .columns
                .iter()
                .position(|c| c.name == name)
                .unwrap()
        };
        let mut by_node: BTreeMap<u64, Vec<(i64, &str, Json)>> = BTreeMap::new();
        for &(n, tick, col, ref val) in changes {
            by_node.entry(n).or_default().push((tick, col, val.clone()));
        }
        let mut batch = EntryBatch::default();
        for (node, list) in by_node {
            let mut ticks: Vec<i64> = list.iter().map(|(t, _, _)| *t).collect();
            ticks.sort_unstable();
            ticks.dedup();
            // State after each tick working backwards from base.
            let mut after = base_values(tbl, node);
            let mut rows_before: Vec<Vec<u8>> = Vec::new();
            let mut per_col: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
            for (rev_idx, &tick) in ticks.iter().enumerate().rev() {
                let mut before = after.clone();
                let mut touched = Vec::new();
                for (t, col, old_val) in &list {
                    if *t == tick {
                        before[*col] = old_val.clone();
                        touched.push(col_idx(col));
                    }
                }
                let row_id = rows_before.len();
                rows_before.push(encode_row(decoder, &before));
                for c in touched {
                    per_col.entry(c).or_default().push((rev_idx, row_id));
                }
                after = before;
            }
            let mut cells_by_row: Vec<Vec<(usize, diskgraph_rowpack::CellRef<'_>)>> = Vec::new();
            let all_cols: Vec<usize> = per_col.keys().copied().collect();
            for row in &rows_before {
                let mut cells = Vec::new();
                decoder.row_cells(row, &all_cols, &mut cells).unwrap();
                cells_by_row.push(all_cols.iter().copied().zip(cells).collect());
            }
            let mut series_owned: Vec<(usize, Vec<(usize, diskgraph_rowpack::CellRef<'_>)>)> =
                Vec::new();
            for (c, mut entries) in per_col {
                entries.sort_by_key(|&(ti, _)| ti);
                let vec = entries
                    .into_iter()
                    .map(|(ti, rid)| {
                        let cell = cells_by_row[rid]
                            .iter()
                            .find(|(ci, _)| *ci == c)
                            .unwrap()
                            .1;
                        (ti, cell)
                    })
                    .collect();
                series_owned.push((c, vec));
            }
            let series_refs: Vec<(usize, &[(usize, diskgraph_rowpack::CellRef<'_>)])> =
                series_owned.iter().map(|(c, v)| (*c, v.as_slice())).collect();
            let (_, local) = tbl.shard_for_node(node).unwrap();
            batch.push(decoder, local, &ticks, &series_refs).unwrap();
        }
        TableVersionsInput {
            changed_columns: changed_cols.iter().map(|s| s.to_string()).collect(),
            shards: vec![ShardVersionsInput {
                shard: 0,
                nodes: tbl.node_count(),
                batches: vec![batch],
            }],
        }
    };

    let group_versions = build_node_versions(
        &groups_tbl,
        &["region"],
        &[(g_a, 600, "region", json!("EMEA"))],
    );
    let ticket_versions = build_node_versions(
        &tickets_tbl,
        &["score", "priority"],
        &[
            // Ticket 42: score 10 -> 50 @ 300 -> 100 @ 700; priority P2 -> P1 @ 300 -> P3 @ 700
            (t_42, 700, "score", json!(50.0)),
            (t_42, 700, "priority", json!("P1")),
            (t_42, 300, "score", json!(10.0)),
            (t_42, 300, "priority", json!("P2")),
            // Ticket 43: priority P2 -> P1 @ 400
            (t_43, 400, "priority", json!("P2")),
        ],
    );

    let tables = BTreeMap::from([
        ("groups".to_string(), group_versions),
        ("tickets".to_string(), ticket_versions),
    ]);

    // Locate forward and reverse relations for tickets.group_id -> groups.group_id
    let fwd_rel = tickets_tbl
        .relations()
        .iter()
        .find(|r| r.dst_type == "groups")
        .unwrap();
    let rev_rel = groups_tbl
        .relations()
        .iter()
        .find(|r| r.dst_type == "tickets")
        .unwrap();
    let rev_encoder = SortKeyEncoder::new(rev_rel.dest_sort_key.as_ref().unwrap());
    let sk_42 = rev_encoder.encode_upper(100);
    let sk_43 = rev_encoder.encode_upper(150);
    let sk_44 = rev_encoder.encode_upper(600);

    let (_, loc_t42) = tickets_tbl.shard_for_node(t_42).unwrap();
    let (_, loc_t43) = tickets_tbl.shard_for_node(t_43).unwrap();
    let (_, loc_ga) = groups_tbl.shard_for_node(g_a).unwrap();
    let (_, loc_gb) = groups_tbl.shard_for_node(g_b).unwrap();

    write_versions_with_staging(
        &index,
        &build_id,
        clock,
        json!({}),
        &tables,
        b"{}",
        |staging| {
            let edges_root = staging.join(EDGE_VERSIONS_DIR);

            // Forward mutable FK on tickets: t_42 and t_43 mutated (t_44 unmutated -> CSR fallback).
            let fwd_dir = relation_shard_dir(&edges_root, &fwd_rel.name, 0);
            let mut fw = ForwardShardWriter::create(
                &fwd_dir,
                0,
                tickets_tbl.node_count(),
                false,
            )?;
            let mut fwd_entries = vec![
                ForwardEdgeEntry {
                    local: loc_t42,
                    // Pre-history A, reassigned to B at t = 500
                    times: vec![i64::MIN, 500],
                    dsts: vec![g_a, g_b],
                    sort_keys: vec![],
                },
                ForwardEdgeEntry {
                    local: loc_t43,
                    // Pre-history A, reassigned to B at t = 300, bounced back to A at t = 600
                    times: vec![i64::MIN, 300, 600],
                    dsts: vec![g_a, g_b, g_a],
                    sort_keys: vec![],
                },
            ];
            fwd_entries.sort_by_key(|e| e.local);
            for e in &fwd_entries {
                fw.push(e)?;
            }
            let fwd_meta = fw.finish()?;

            // Reverse mutable FK on groups (with sort keys!):
            // Group A:
            //   open:   t_43 [600, MAX) sk_43
            //   closed: t_42 [100, 500) sk_42, t_43 [150, 300) sk_43
            // Group B:
            //   open:   t_42 [500, MAX) sk_42, t_44 [i64::MIN, MAX) sk_44
            //   closed: t_43 [300, 600) sk_43
            let rev_dir = relation_shard_dir(&edges_root, &rev_rel.name, 0);
            let mut rw = ReverseShardWriter::create(
                &rev_dir,
                0,
                groups_tbl.node_count(),
                true,
            )?;
            let mut open_a = vec![ReverseEdgeInterval {
                src_id: t_43,
                t_start: 600,
                t_end: i64::MAX,
                sort_key: sk_43,
            }];
            let mut closed_a = vec![
                ReverseEdgeInterval {
                    src_id: t_42,
                    t_start: 100,
                    t_end: 500,
                    sort_key: sk_42,
                },
                ReverseEdgeInterval {
                    src_id: t_43,
                    t_start: 150,
                    t_end: 300,
                    sort_key: sk_43,
                },
            ];
            let mut open_b = vec![
                ReverseEdgeInterval {
                    src_id: t_42,
                    t_start: 500,
                    t_end: i64::MAX,
                    sort_key: sk_42,
                },
                ReverseEdgeInterval {
                    src_id: t_44,
                    t_start: i64::MIN,
                    t_end: i64::MAX,
                    sort_key: sk_44,
                },
            ];
            let mut closed_b = vec![ReverseEdgeInterval {
                src_id: t_43,
                t_start: 300,
                t_end: 600,
                sort_key: sk_43,
            }];
            for list in [&mut open_a, &mut closed_a, &mut open_b, &mut closed_b] {
                list.sort_by_key(|e| (Reverse(e.sort_key), Reverse(e.t_start), e.src_id));
            }
            let mut rev_entries = vec![
                ReverseEdgeEntry {
                    local: loc_ga,
                    open: open_a,
                    closed: closed_a,
                },
                ReverseEdgeEntry {
                    local: loc_gb,
                    open: open_b,
                    closed: closed_b,
                },
            ];
            rev_entries.sort_by_key(|e| e.local);
            for e in &rev_entries {
                rw.push(e)?;
            }
            let rev_meta = rw.finish()?;

            let edge_manifest = EdgeVersionsManifest {
                format_version: EDGE_VERSIONS_FORMAT_VERSION,
                base_index_build_id: build_id.clone(),
                timestamp_unit: clock,
                relations: BTreeMap::from([
                    (
                        fwd_rel.name.clone(),
                        RelationEdgeVersionsMeta {
                            direction: EdgeVersionDirection::Forward,
                            src_type: "tickets".into(),
                            dst_type: "groups".into(),
                            has_sort_key: false,
                            shards: vec![fwd_meta],
                        },
                    ),
                    (
                        rev_rel.name.clone(),
                        RelationEdgeVersionsMeta {
                            direction: EdgeVersionDirection::Reverse,
                            src_type: "groups".into(),
                            dst_type: "tickets".into(),
                            has_sort_key: true,
                            shards: vec![rev_meta],
                        },
                    ),
                ]),
            };
            write_edge_manifest(&edges_root, &edge_manifest)
        },
    )
    .unwrap();

    index
}

fn groups_to_tickets_edge() -> Json {
    json!({
        "src_table": "groups", "src_col": "group_id",
        "dst_table": "tickets", "dst_col": "group_id",
    })
}

fn tickets_to_groups_edge() -> Json {
    json!({
        "src_table": "tickets", "src_col": "group_id",
        "dst_table": "groups", "dst_col": "group_id",
    })
}

fn tickets_versions_edge() -> Json {
    json!({
        "src_table": "tickets", "src_col": "ticket_id",
        "dst_table": "tickets__versions", "dst_col": "ticket_id",
    })
}

fn groups_plan(semantics: &str, timestamps: Vec<i64>, ops: Json) -> Json {
    json!({
        "entity": {"table": "groups", "column": "group_id"},
        "temporal": {"timestamps": timestamps, "forecast_length": 1},
        "prediction_type": "node",
        "stages": [{"ops": ops}],
        "target_stype": "numerical",
        "history_semantics": semantics,
    })
}

fn tickets_plan(semantics: &str, timestamps: Vec<i64>, ops: Json) -> Json {
    json!({
        "entity": {"table": "tickets", "column": "ticket_id"},
        "temporal": {"timestamps": timestamps, "forecast_length": 1},
        "prediction_type": "node",
        "stages": [{"ops": ops}],
        "target_stype": "numerical",
        "history_semantics": semantics,
    })
}

#[test]
fn history_semantics_window_end_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_tickets_groups_index(dir.path());

    // 1. Reverse mutable FK COUNT on (0, 1000] (win_hi=1000): Group A has {#43}=1, Group B has {#42,#44}=2.
    let count_1000 = groups_plan(
        "window_end",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [groups_to_tickets_edge()], "func": "count", "window": [0, 1000],
        }}]),
    );
    assert_eq!(execute(&count_1000, &index, "TARGET1").unwrap(), vec!["0@0=1", "1@0=2"]);

    // 2. Window (0, 400] (win_hi=400): at t=400, #42 is in A, #43 is in B, #44 not yet created -> A=1, B=1.
    let count_400 = groups_plan(
        "window_end",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [groups_to_tickets_edge()], "func": "count", "window": [0, 400],
        }}]),
    );
    assert_eq!(execute(&count_400, &index, "TARGET1").unwrap(), vec!["0@0=1", "1@0=1"]);

    // 3. SUM(tickets.score) reads changed score at win_hi=1000:
    //    Group A: #43 (20.0) = 20; Group B: #42 (100.0) + #44 (5.0) = 105.
    let sum_score = groups_plan(
        "window_end",
        vec![0],
        json!([{"aggregate": {
            "alias": "s", "path": [groups_to_tickets_edge()], "func": "sum",
            "target_col": "score", "window": [0, 1000],
        }}]),
    );
    assert_eq!(execute(&sum_score, &index, "TARGET1").unwrap(), vec!["0@0=20.0", "1@0=105.0"]);

    // 4. RowFilter on changed column `priority = 'P1'`:
    //    At win_hi=400: #42 is P1 (in A) & #43 is P1 (in B) -> A=1, B=1.
    //    At win_hi=1000: #43 is P1 (in A) & #42 is P3 (in B), #44 is P3 (in B) -> A=1, B=0.
    let p1 = compare(json!({"column": "priority"}), "eq", json!({"constant": {"str": "P1"}}));
    let cnt_p1_400 = groups_plan(
        "window_end",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [groups_to_tickets_edge()], "func": "count",
            "window": [0, 400], "row_filter": p1.clone(),
        }}]),
    );
    assert_eq!(execute(&cnt_p1_400, &index, "TARGET1").unwrap(), vec!["0@0=1", "1@0=1"]);

    let cnt_p1_1000 = groups_plan(
        "window_end",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [groups_to_tickets_edge()], "func": "count",
            "window": [0, 1000], "row_filter": p1,
        }}]),
    );
    assert_eq!(execute(&cnt_p1_1000, &index, "TARGET1").unwrap(), vec!["0@0=1", "1@0=0"]);

    // 5. Remote Column over forward mutable FK + versioned remote table `groups.region`:
    //    At t=200: #42->A("EMEA"), #43->A("EMEA"), #44->B("APAC").
    //    At t=450: #42->A("EMEA"), #43->B("APAC"), #44->B("APAC").
    //    At t=700: #42->B("APAC"), #43->A("AMER"), #44->B("APAC").
    let mut region_col = tickets_plan(
        "window_end",
        vec![200, 450, 700],
        json!([{"column": {
            "alias": "r", "table": "groups", "column": "region",
            "path": [tickets_to_groups_edge()],
        }}]),
    );
    region_col["target_stype"] = json!("categorical");
    assert_eq!(
        execute(&region_col, &index, "TARGET1").unwrap(),
        vec![
            "42@200=EMEA", "42@450=EMEA", "42@700=APAC",
            "43@200=EMEA", "43@450=APAC", "43@700=AMER",
            "44@200=APAC", "44@450=APAC", "44@700=APAC",
        ]
    );

    // 6. StageFilter (`ASSUMING`) on changed entity column `score` + remote mutable FK `groups.region`:
    //    Keep tickets where score >= 30 (only #42 at t=450 & t=700; at t=200 #42 has score=10)
    //    AND remote groups.region == "EMEA" (#42->A="EMEA" at t=450; at t=700 #42->B="APAC" so filtered out!).
    let stage_filter_plan = json!({
        "entity": {"table": "tickets", "column": "ticket_id"},
        "temporal": {"timestamps": [200, 450, 700], "forecast_length": 1},
        "prediction_type": "node",
        "stages": [
            {
                "ops": [{"column": {"alias": "sc", "table": "tickets", "column": "score", "path": []}}],
                "filter": {"compare": {"alias": "sc", "op": "gte", "rhs": {"constant": {"float": 30.0}}}},
            },
            {
                "ops": [{"column": {"alias": "r", "table": "groups", "column": "region", "path": [tickets_to_groups_edge()]}}],
                "filter": {"and": [
                    {"compare": {"alias": "r", "op": "eq", "rhs": {"constant": {"str": "EMEA"}}}},
                    {"compare": {"alias": "r", "op": "eq", "rhs": {"remote": {"path": [tickets_to_groups_edge()], "column": "region"}}}},
                ]},
            },
            {
                "ops": [{"column": {"alias": "t", "table": "tickets", "column": "ticket_id", "path": []}}],
            },
        ],
        "target_stype": "numerical",
        "history_semantics": "window_end",
    });
    assert_eq!(execute(&stage_filter_plan, &index, "TARGET1").unwrap(), vec!["42@450=42"]);
}

#[test]
fn history_semantics_fact_time_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_tickets_groups_index(dir.path());

    // Under FactTime on (0, 1000]:
    //   #42 (fact_ts=100): in Group A on [100,500) -> A! (score=10, priority="P2")
    //   #43 (fact_ts=150): in Group A on [150,300) -> A! (score=20, priority="P2")
    //   #44 (fact_ts=600): in Group B              -> B! (score=5,  priority="P3")
    let count = groups_plan(
        "fact_time",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [groups_to_tickets_edge()], "func": "count", "window": [0, 1000],
        }}]),
    );
    assert_eq!(execute(&count, &index, "TARGET1").unwrap(), vec!["0@0=2", "1@0=1"]);

    let sum_score = groups_plan(
        "fact_time",
        vec![0],
        json!([{"aggregate": {
            "alias": "s", "path": [groups_to_tickets_edge()], "func": "sum",
            "target_col": "score", "window": [0, 1000],
        }}]),
    );
    assert_eq!(execute(&sum_score, &index, "TARGET1").unwrap(), vec!["0@0=30.0", "1@0=5.0"]);

    let p2 = compare(json!({"column": "priority"}), "eq", json!({"constant": {"str": "P2"}}));
    let count_p2 = groups_plan(
        "fact_time",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [groups_to_tickets_edge()], "func": "count",
            "window": [0, 1000], "row_filter": p2,
        }}]),
    );
    assert_eq!(execute(&count_p2, &index, "TARGET1").unwrap(), vec!["0@0=2", "1@0=0"]);

    // HAS_EDGES on (0, 500]: Group A = true (#42, #43), Group B = false (#43 belonged to A at fact_ts=150!)
    let mut has_edges = groups_plan(
        "fact_time",
        vec![0],
        json!([{"has_edges": {
            "alias": "h", "path": [groups_to_tickets_edge()], "window": [0, 500],
        }}]),
    );
    has_edges["target_stype"] = json!("boolean");
    assert_eq!(execute(&has_edges, &index, "TARGET1").unwrap(), vec!["0@0=true", "1@0=false"]);
}

#[test]
fn history_semantics_anytime_in_window_oracle_and_refusal() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_tickets_groups_index(dir.path());

    // Under AnytimeInWindow on (0, 1000]:
    //   Group A saw #42 ([100,500)) and #43 ([150,300) AND [600,+inf) -> deduplicated ONCE!) -> COUNT=2.
    //   Group B saw #42 ([500,+inf)), #43 ([300,600)), #44 -> COUNT=3.
    let count = groups_plan(
        "anytime_in_window",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [groups_to_tickets_edge()], "func": "count", "window": [0, 1000],
        }}]),
    );
    assert_eq!(execute(&count, &index, "TARGET1").unwrap(), vec!["0@0=2", "1@0=3"]);

    // LIST_DISTINCT on unchanged ticket_id confirms bounce deduplication (#43 appears once!).
    let mut list_ids = groups_plan(
        "anytime_in_window",
        vec![0],
        json!([{"aggregate": {
            "alias": "ids", "path": [groups_to_tickets_edge()], "func": "list_distinct",
            "target_col": "ticket_id", "window": [0, 1000],
        }}]),
    );
    list_ids["target_stype"] = json!("multicategorical");
    let rows = execute(&list_ids, &index, "TARGET1").unwrap();
    assert_eq!(rows.len(), 2);
    // Group A has 43 and 42 (2 distinct, no duplicate 43); Group B has 44, 43, 42.
    assert!(rows[0].starts_with("0@0=") && rows[0].contains("42") && rows[0].contains("43"));
    assert_eq!(rows[0].matches("43").count(), 1);
    assert!(rows[1].starts_with("1@0=") && rows[1].contains("42") && rows[1].contains("43") && rows[1].contains("44"));

    // RowFilter on changed column `priority = 'P1'`:
    //   #42 was P1 on [300,700), #43 was P1 on [400,+inf), #44 was always P3.
    //   So Group A sees {#42,#43} -> 2; Group B sees {#42,#43} -> 2!
    let p1 = compare(json!({"column": "priority"}), "eq", json!({"constant": {"str": "P1"}}));
    let count_p1 = groups_plan(
        "anytime_in_window",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [groups_to_tickets_edge()], "func": "count",
            "window": [0, 1000], "row_filter": p1,
        }}]),
    );
    assert_eq!(execute(&count_p1, &index, "TARGET1").unwrap(), vec!["0@0=2", "1@0=2"]);

    // Unchanged column SUM (`weight`) IS allowed under anytime_in_window:
    //   Group A: 1 + 2 = 3; Group B: 1 + 2 + 3 = 6.
    let sum_weight = groups_plan(
        "anytime_in_window",
        vec![0],
        json!([{"aggregate": {
            "alias": "w", "path": [groups_to_tickets_edge()], "func": "sum",
            "target_col": "weight", "window": [0, 1000],
        }}]),
    );
    assert_eq!(execute(&sum_weight, &index, "TARGET1").unwrap(), vec!["0@0=3.0", "1@0=6.0"]);

    // Scalar value aggregations on CHANGED column (`score`) MUST be refused under anytime_in_window!
    for func in ["sum", "avg", "min", "max", "first", "last"] {
        let bad = groups_plan(
            "anytime_in_window",
            vec![0],
            json!([{"aggregate": {
                "alias": "x", "path": [groups_to_tickets_edge()], "func": func,
                "target_col": "score", "window": [0, 1000],
            }}]),
        );
        let err = execute(&bad, &index, "TARGET1")
            .expect_err(&format!("{func}(score) must be refused under anytime_in_window"))
            .to_string();
        assert!(
            err.contains("anytime_in_window")
                && err.contains("window_end")
                && err.contains("fact_time")
                && err.contains("tickets__versions"),
            "unexpected error for {func}: {err}"
        );
    }
}

#[test]
fn autoregression_and_future_labels_over_changed_cols_and_mutable_fks() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_tickets_groups_index(dir.path());

    // Anchor at ts = 400, target window (0, 400] (so offset 0 -> (400,800], offset -400 -> (0,400]):
    //   At shifted_ts = 0   -> window (0, 400],   win_hi = 400:
    //     Group A has #42 (score @ 400 = 50.0) -> 50.0
    //     Group B has #43 (score @ 400 = 20.0) -> 20.0
    //   At shifted_ts = 400 -> window (400, 800], win_hi = 800:
    //     only #44 has created_at=600 in (400,800], and #44 is in Group B (score=5.0):
    //     Group A -> 0.0, Group B -> 5.0
    let target_agg = json!({"aggregate": {
        "alias": "s", "path": [groups_to_tickets_edge()], "func": "sum",
        "target_col": "score", "window": [0, 400],
    }});
    let mut plan = json!({
        "entity": {"table": "groups", "column": "group_id"},
        "temporal": {"timestamps": [400], "forecast_length": 1, "lag_timesteps": 1},
        "prediction_type": "forecasting",
        "stages": [{"ops": [
            {"autoregression": {
                "alias": "autoregression_labels",
                "target_op": target_agg.clone(),
                "lag_offsets": [-400],
            }},
            {"future_labels": {
                "alias": "future_labels",
                "target_op": target_agg,
                "future_offsets": [-400, 0],
            }},
            {"column": {"alias": "entity_id_target", "table": "groups", "column": "group_id", "path": []}},
        ]}],
        "target_stype": "numerical",
        "history_semantics": "window_end",
    });

    assert_eq!(execute(&plan, &index, "TARGET1").unwrap(), vec!["0@400=0.0", "1@400=5.0"]);
    assert_eq!(
        execute(&plan, &index, "autoregression_labels").unwrap(),
        vec!["0@400=[50.0]", "1@400=[20.0]"]
    );
    assert_eq!(
        execute(&plan, &index, "future_labels").unwrap(),
        vec!["0@400=[50.0, 0.0]", "1@400=[20.0, 5.0]"]
    );

    // Also verify FactTime shifts properly: at shifted_ts = 0, window (0, 400],
    //   #42 (fact_ts=100, score=10, Group A) + #43 (fact_ts=150, score=20, Group A) => A=30, B=0!
    plan["history_semantics"] = json!("fact_time");
    assert_eq!(
        execute(&plan, &index, "autoregression_labels").unwrap(),
        vec!["0@400=[30.0]", "1@400=[0.0]"]
    );
}

#[test]
fn virtual_versions_table_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_tickets_groups_index(dir.path());

    // Change ticks in (0, 1000] (descending):
    //   Ticket #42: node ticks {700, 300} U fwd-FK tick {500} = [700, 500, 300]
    //     @700: score=100, priority=P3, group=B(APAC)
    //     @500: score=50,  priority=P1, group=B(APAC)
    //     @300: score=50,  priority=P1, group=A(EMEA)
    //   Ticket #43: node ticks {400} U fwd-FK ticks {600, 300} = [600, 400, 300]
    //     @600: score=20,  priority=P1, group=A(AMER)
    //     @400: score=20,  priority=P1, group=B(APAC)
    //     @300: score=20,  priority=P2, group=B(APAC)
    //   Ticket #44: no changes -> []

    // 1. COUNT(tickets__versions.*, 0, 1000)
    let count_all = tickets_plan(
        "window_end",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [tickets_versions_edge()], "func": "count",
            "time_col": "changed_at", "window": [0, 1000],
        }}]),
    );
    assert_eq!(
        execute(&count_all, &index, "TARGET1").unwrap(),
        vec!["42@0=3", "43@0=3", "44@0=0"]
    );

    // 2. MAX(tickets__versions.score, 0, 1000) — also works under anytime_in_window!
    for sem in ["window_end", "anytime_in_window"] {
        let max_score = tickets_plan(
            sem,
            vec![0],
            json!([{"aggregate": {
                "alias": "mx", "path": [tickets_versions_edge()], "func": "max",
                "target_col": "score", "time_col": "changed_at", "window": [0, 1000],
            }}]),
        );
        assert_eq!(
            execute(&max_score, &index, "TARGET1").unwrap(),
            vec!["42@0=100.0", "43@0=20.0"]
        );
    }

    // 3. MAX(tickets__versions.score, 0, 600): #42 ticks in (0,600] are {500,300} -> score=50!
    let max_score_600 = tickets_plan(
        "window_end",
        vec![0],
        json!([{"aggregate": {
            "alias": "mx", "path": [tickets_versions_edge()], "func": "max",
            "target_col": "score", "time_col": "changed_at", "window": [0, 600],
        }}]),
    );
    assert_eq!(
        execute(&max_score_600, &index, "TARGET1").unwrap(),
        vec!["42@0=50.0", "43@0=20.0"]
    );

    // 4. COUNT(tickets__versions.* WHERE priority = 'P1', 0, 1000):
    //    #42: @500(P1), @300(P1) -> 2; #43: @600(P1), @400(P1) -> 2; #44 -> 0.
    let p1 = compare(json!({"column": "priority"}), "eq", json!({"constant": {"str": "P1"}}));
    let count_p1 = tickets_plan(
        "window_end",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [tickets_versions_edge()], "func": "count",
            "time_col": "changed_at", "window": [0, 1000], "row_filter": p1,
        }}]),
    );
    assert_eq!(
        execute(&count_p1, &index, "TARGET1").unwrap(),
        vec!["42@0=2", "43@0=2", "44@0=0"]
    );

    // 5. Remote mutable-FK filter inside virtual T__versions:
    //    WHERE groups.region = 'APAC' (using `tickets__versions` as remote src_table!):
    //    #42: @700(B/APAC), @500(B/APAC) -> 2; #43: @400(B/APAC), @300(B/APAC) -> 2; #44 -> 0.
    let remote_apac = compare(
        json!({"remote": {
            "path": [{
                "src_table": "tickets__versions", "src_col": "group_id",
                "dst_table": "groups", "dst_col": "group_id",
            }],
            "column": "region",
        }}),
        "eq",
        json!({"constant": {"str": "APAC"}}),
    );
    let count_apac = tickets_plan(
        "window_end",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [tickets_versions_edge()], "func": "count",
            "time_col": "changed_at", "window": [0, 1000], "row_filter": remote_apac,
        }}]),
    );
    assert_eq!(
        execute(&count_apac, &index, "TARGET1").unwrap(),
        vec!["42@0=2", "43@0=2", "44@0=0"]
    );

    // 6. LAST & FIRST on tickets__versions.priority in (0, 1000]:
    //    #42: LAST(@700)=P3, FIRST(@300)=P1; #43: LAST(@600)=P1, FIRST(@300)=P2; #44: None.
    let mut last_prio = tickets_plan(
        "window_end",
        vec![0],
        json!([{"aggregate": {
            "alias": "lp", "path": [tickets_versions_edge()], "func": "last",
            "target_col": "priority", "time_col": "changed_at", "window": [0, 1000],
        }}]),
    );
    last_prio["target_stype"] = json!("categorical");
    assert_eq!(
        execute(&last_prio, &index, "TARGET1").unwrap(),
        vec!["42@0=P3", "43@0=P1"]
    );

    let mut first_prio = tickets_plan(
        "window_end",
        vec![0],
        json!([{"aggregate": {
            "alias": "fp", "path": [tickets_versions_edge()], "func": "first",
            "target_col": "priority", "time_col": "changed_at", "window": [0, 1000],
        }}]),
    );
    first_prio["target_stype"] = json!("categorical");
    assert_eq!(
        execute(&first_prio, &index, "TARGET1").unwrap(),
        vec!["42@0=P1", "43@0=P2"]
    );

    // 7. HAS_EDGES on tickets__versions: (0, 200] -> all false; (0, 350] -> #42 true, #43 true, #44 false.
    let mut he_200 = tickets_plan(
        "window_end",
        vec![0],
        json!([{"has_edges": {
            "alias": "h", "path": [tickets_versions_edge()],
            "time_col": "changed_at", "window": [0, 200],
        }}]),
    );
    he_200["target_stype"] = json!("boolean");
    assert_eq!(
        execute(&he_200, &index, "TARGET1").unwrap(),
        vec!["42@0=false", "43@0=false", "44@0=false"]
    );

    let mut he_350 = tickets_plan(
        "window_end",
        vec![0],
        json!([{"has_edges": {
            "alias": "h", "path": [tickets_versions_edge()],
            "time_col": "changed_at", "window": [0, 350],
        }}]),
    );
    he_350["target_stype"] = json!("boolean");
    assert_eq!(
        execute(&he_350, &index, "TARGET1").unwrap(),
        vec!["42@0=true", "43@0=true", "44@0=false"]
    );
}

#[test]
fn review_regressions_forward_order_non_temporal_virtual_and_anytime_remote_filter() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_tickets_groups_index(dir.path());

    // 1. Forward mutable FK FIRST & LAST under AnytimeInWindow:
    //    Ticket #42: group A (EMEA) on [0, 500), group B (APAC) on [500, +inf)
    //    Ticket #43: group A (AMER) -> group B (APAC) @300 -> group A (AMER) @600
    //      Notice #43 bounces A -> B -> A; descending visit sees A (@600), then B (@300),
    //      skipping duplicate A (@0), so LAST=AMER and FIRST=APAC!
    //    Ticket #44: static group B (APAC)
    let mut last_group = tickets_plan(
        "anytime_in_window",
        vec![1000],
        json!([{"aggregate": {
            "alias": "lg",
            "path": [{
                "src_table": "tickets", "src_col": "group_id",
                "dst_table": "groups", "dst_col": "group_id",
            }],
            "func": "last",
            "target_col": "group_id",
        }}]),
    );
    last_group["target_stype"] = json!("numerical");
    assert_eq!(
        execute(&last_group, &index, "TARGET1").unwrap(),
        vec!["42@1000=1", "43@1000=0", "44@1000=1"]
    );

    let mut first_group = tickets_plan(
        "anytime_in_window",
        vec![1000],
        json!([{"aggregate": {
            "alias": "fg",
            "path": [{
                "src_table": "tickets", "src_col": "group_id",
                "dst_table": "groups", "dst_col": "group_id",
            }],
            "func": "first",
            "target_col": "group_id",
        }}]),
    );
    first_group["target_stype"] = json!("numerical");
    assert_eq!(
        execute(&first_group, &index, "TARGET1").unwrap(),
        vec!["42@1000=0", "43@1000=1", "44@1000=1"]
    );

    // 2. Non-temporal virtual T__versions query is refused cleanly.
    let mut non_temporal_virtual = tickets_plan(
        "window_end",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [tickets_versions_edge()], "func": "count",
        }}]),
    );
    non_temporal_virtual["temporal"] = serde_json::Value::Null;
    let err = execute(&non_temporal_virtual, &index, "TARGET1").unwrap_err();
    assert!(
        err.to_string().contains("non-temporal") && err.to_string().contains("tickets__versions"),
        "expected clean non-temporal virtual versions refusal, got: {err}"
    );

    // 3. COUNT_DISTINCT on changed column `priority` with remote mutable-FK filter
    //    `WHERE groups.region = 'APAC'` under AnytimeInWindow (simultaneous ∃ t: edge(t) ∧ filter(t)):
    //    - Group 0 (region = EMEA on [0, 600), AMER on [600, 1000]) is NEVER APAC, so no ticket
    //      can simultaneously belong to Group 0 AND have groups.region = 'APAC' -> 0!
    //    - Group 1 (APAC) has #42 (P1 @500..699, P3 @700..1000), #43 (P2 @300..399, P1 @400..599),
    //      and #44 (P3 @600..1000) -> {P1, P2, P3} = 3!
    let remote_apac = compare(
        json!({"remote": {
            "path": [{
                "src_table": "tickets", "src_col": "group_id",
                "dst_table": "groups", "dst_col": "group_id",
            }],
            "column": "region",
        }}),
        "eq",
        json!({"constant": {"str": "APAC"}}),
    );
    let cd_plan = groups_plan(
        "anytime_in_window",
        vec![0],
        json!([{"aggregate": {
            "alias": "cd",
            "path": [{
                "src_table": "groups", "src_col": "group_id",
                "dst_table": "tickets", "dst_col": "group_id",
            }],
            "func": "count_distinct",
            "target_col": "priority",
            "time_col": "created_at",
            "window": [0, 1000],
            "row_filter": remote_apac,
        }}]),
    );
    assert_eq!(
        execute(&cd_plan, &index, "TARGET1").unwrap(),
        vec!["0@0=0", "1@0=3"]
    );
}

#[test]
fn anytime_in_window_simultaneous_edge_filter_and_bounce_dedup() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_tickets_groups_index(dir.path());

    // 1. Disjoint-time false positive rejected (the T2 C-S1 case!):
    //    - #42 is in Group 0 (A) on [100, 500) with priority P2/P1, moves to Group 1 (B) @500,
    //      and ONLY becomes P3 at @700 (while in Group 1).
    //    - Under simultaneous AnytimeInWindow (`∃ t: in_group(t) ∧ priority(t) == 'P3'`):
    //      Group 0 MUST NOT count #42 -> 0; Group 1 counts {#42, #44} -> 2!
    let p3 = compare(json!({"column": "priority"}), "eq", json!({"constant": {"str": "P3"}}));
    let count_p3 = groups_plan(
        "anytime_in_window",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [groups_to_tickets_edge()], "func": "count",
            "window": [0, 1000], "row_filter": p3,
        }}]),
    );
    assert_eq!(
        execute(&count_p3, &index, "TARGET1").unwrap(),
        vec!["0@0=0", "1@0=2"]
    );

    // 2. Disjoint-time false positive rejected on sub-window (0, 550]:
    //    - #43 is in Group 0 on [150, 300) as P2, moves to Group 1 on [300, 600), and becomes P1 @400.
    //    - Before @600 (when #43 bounces back to Group 0), #43 was NEVER simultaneously in Group 0 and P1!
    //    - On (0, 550]: Group 0 counts ONLY #42 (P1 on [300, 500)) -> 1; Group 1 counts {#42, #43} -> 2!
    let p1 = compare(json!({"column": "priority"}), "eq", json!({"constant": {"str": "P1"}}));
    let count_p1_550 = groups_plan(
        "anytime_in_window",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [groups_to_tickets_edge()], "func": "count",
            "window": [0, 550], "row_filter": p1.clone(),
        }}]),
    );
    assert_eq!(
        execute(&count_p1_550, &index, "TARGET1").unwrap(),
        vec!["0@0=1", "1@0=2"]
    );

    // 3. Bounce-then-match (`A -> B -> A`) on (0, 1000]:
    //    - #43's earlier Group 0 interval [150, 300) fails `priority = 'P1'` (it was P2),
    //      but its later bounce [600, 1000] in Group 0 DOES match `priority = 'P1'`!
    //    - Deduplicating only after a match ensures the earlier failed bounce does NOT mask [600, 1000]:
    //      Group 0 counts {#42, #43} -> 2; Group 1 counts {#42, #43} -> 2!
    let count_p1_1000 = groups_plan(
        "anytime_in_window",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [groups_to_tickets_edge()], "func": "count",
            "window": [0, 1000], "row_filter": p1,
        }}]),
    );
    assert_eq!(
        execute(&count_p1_1000, &index, "TARGET1").unwrap(),
        vec!["0@0=2", "1@0=2"]
    );

    // 4. Double-match bounce deduplication (`A -> B -> A` where BOTH Group 0 intervals match):
    //    - #43 has score=20.0 (unchanged) during BOTH [150, 300) and [600, 1000] in Group 0.
    //    - Group 0 MUST count #43 once (not twice) -> 1!
    let score_20 = compare(json!({"column": "score"}), "eq", json!({"constant": {"float": 20.0}}));
    let count_s20 = groups_plan(
        "anytime_in_window",
        vec![0],
        json!([{"aggregate": {
            "alias": "cnt", "path": [groups_to_tickets_edge()], "func": "count",
            "window": [0, 1000], "row_filter": score_20,
        }}]),
    );
    assert_eq!(
        execute(&count_s20, &index, "TARGET1").unwrap(),
        vec!["0@0=1", "1@0=1"]
    );

    // 5. COUNT_DISTINCT over changed column `priority` respects simultaneous edge intervals:
    //    - Group 0 sees #42 on [100, 500) -> {P2, P1} (NOT P3, which happens @700 in Group 1!)
    //      and #43 on [150, 300) -> {P2} + [600, 1000] -> {P1}. Union = {P1, P2} -> 2!
    //    - Group 1 sees #42 on [500, 1000] -> {P1, P3}, #43 on [300, 600) -> {P2, P1}, #44 -> {P3}.
    //      Union = {P1, P2, P3} -> 3!
    let cd_prio = groups_plan(
        "anytime_in_window",
        vec![0],
        json!([{"aggregate": {
            "alias": "cd", "path": [groups_to_tickets_edge()], "func": "count_distinct",
            "target_col": "priority", "window": [0, 1000],
        }}]),
    );
    assert_eq!(
        execute(&cd_prio, &index, "TARGET1").unwrap(),
        vec!["0@0=2", "1@0=3"]
    );

    // 6. Remote mutable-table filter inside an active edge interval:
    //    - Group 0's own `region` transitions EMEA -> AMER at @600.
    //    - #43 is in Group 0 on [150, 300) (EMEA, priority P2) and [600, 1000] (AMER, priority P1).
    //    - #42 is in Group 0 ONLY on [100, 500) (EMEA) -> never sees AMER!
    //    - So COUNT_DISTINCT(tickets.priority WHERE groups.region = 'AMER', 0, 1000) gives:
    //      Group 0 -> {P1} = 1, Group 1 (always APAC) -> 0!
    let remote_amer = compare(
        json!({"remote": {
            "path": [{
                "src_table": "tickets", "src_col": "group_id",
                "dst_table": "groups", "dst_col": "group_id",
            }],
            "column": "region",
        }}),
        "eq",
        json!({"constant": {"str": "AMER"}}),
    );
    let cd_amer = groups_plan(
        "anytime_in_window",
        vec![0],
        json!([{"aggregate": {
            "alias": "cd", "path": [groups_to_tickets_edge()], "func": "count_distinct",
            "target_col": "priority", "window": [0, 1000], "row_filter": remote_amer,
        }}]),
    );
    assert_eq!(
        execute(&cd_amer, &index, "TARGET1").unwrap(),
        vec!["0@0=1", "1@0=0"]
    );
}
