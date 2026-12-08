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
    TimestampNanosecondArray, TimestampSecondArray,
};
use diskgraph_core::time::{Seconds, TimeUnit};
use diskgraph_core::tt_builder::{DiskGraphTTPlan, FactPseudoTimeSpec, RowFilter};
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_index::versions::{
    write_generation, write_versions, EntryBatch, ShardVersionsInput, TableVersionsInput,
};
use diskgraph_ingest::versions::{append_versions, build_versions, HistorySpec};
use diskgraph_ingest::{ingest, Dest, IngestOptions};
use diskgraph_rowpack::{IngestedType, RowPackDecoder, RowPackEncoder, RowPackScratch, ValueRef};
use diskgraph_train_table::batch_aggregate::{self, PreparedAggregatePlan};
use diskgraph_train_table::custom_tt_row_errors::IngestOnError;
use diskgraph_train_table::errors::TTGenResult;
use diskgraph_train_table::parquet_dataset::ordered_tt_dataset_parts;
use diskgraph_train_table::pseudo_time::FactPseudoTime;
use diskgraph_train_table::rhs_catalog::rhs_catalog;
use diskgraph_train_table::ttgen_executor::{execute_tt_pass_with_source, CustomTtSource};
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
    let times = tables.iter().flat_map(|(_, _, changes)| changes.iter());
    let history_end = times.map(|change| change.1).max();
    let mut inputs = BTreeMap::new();
    for ((name, changed, _), (latest, history)) in tables.iter().zip(&histories) {
        let table = reader.table(name).unwrap();
        assert_eq!(&stored_rows(&table), latest);
        let input = table_input(&table, changed, history_end, latest, history);
        inputs.insert(name.to_string(), input);
    }
    let build = reader.metadata().index_build_id.clone().unwrap();
    let clock = reader.metadata().timestamp_unit;
    drop(reader);
    write_versions(index, &build, clock, json!({}), &inputs, b"{}").unwrap();
}

fn add_generation(index: &Path, tables: &[(&str, &[&str], &[Change])]) {
    let reader = open_index(index);
    let times = tables.iter().flat_map(|(_, _, changes)| changes.iter());
    let history_end = times.map(|change| change.1).max();
    let mut inputs = BTreeMap::new();
    for (name, changed, changes) in tables {
        let table = reader.table(name).unwrap();
        let mut history: BTreeMap<u64, Vec<(i64, &str, Json)>> = BTreeMap::new();
        for (node, time, column, value) in changes.iter() {
            let steps = history.entry(*node).or_default();
            steps.push((*time, *column, value.clone()));
        }
        let stored = stored_rows(&table);
        let input = table_input(&table, changed, history_end, &stored, &history);
        inputs.insert(name.to_string(), input);
    }
    let build = reader.metadata().index_build_id.clone().unwrap();
    let clock = reader.metadata().timestamp_unit;
    drop(reader);
    write_generation(index, 1, &build, clock, json!([]), &inputs, b"{}").unwrap();
}

fn table_input(
    table: &TableReader,
    changed: &[&str],
    history_end: Option<i64>,
    base: &BTreeMap<u64, Json>,
    history: &BTreeMap<u64, Vec<(i64, &str, Json)>>,
) -> TableVersionsInput {
    let decoder = table.node_data_decoder().unwrap();
    let column_index = |column: &str| {
        let columns = &decoder.context().columns;
        columns.iter().position(|spec| spec.name == column).unwrap()
    };
    let mut batches = vec![EntryBatch::default(); table.shard_count()];
    for (node, steps) in history {
        let rows: Vec<(usize, Vec<u8>)> = steps
            .iter()
            .map(|(_, column, value)| {
                let mut values = base[node].clone();
                values[*column] = value.clone();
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
    TableVersionsInput {
        changed_columns: changed.iter().map(|column| column.to_string()).collect(),
        history_end,
        shards,
    }
}

type Audit<'a> = (i64, &'a str, String, String, i64);

fn audit_spec(path: &Path, rows: &[Audit]) -> HistorySpec {
    let texts = |values: Vec<&str>| -> ArrayRef { Arc::new(StringArray::from(values)) };
    let keys = Int64Array::from_iter_values(rows.iter().map(|row| row.0));
    let names = texts(rows.iter().map(|row| row.1).collect());
    let olds = texts(rows.iter().map(|row| row.2.as_str()).collect());
    let news = texts(rows.iter().map(|row| row.3.as_str()).collect());
    let times = TimestampSecondArray::from_iter_values(rows.iter().map(|row| row.4));
    write_parquet(
        path,
        vec![
            ("key", Arc::new(keys) as ArrayRef),
            ("column_name", names),
            ("old_value", olds),
            ("new_value", news),
            ("changed_at", Arc::new(times)),
        ],
    );
    let log = json!({
        "paths": [path], "key": "key", "column": "column_name", "old_value": "old_value",
        "new_value": "new_value", "changed_at": "changed_at",
    });
    let spec = json!({"tables": {"users": {"audit_log": log}}});
    HistorySpec::from_json(&spec.to_string()).unwrap()
}

fn audited_index(root: &Path, log: &[Change], cuts: &[i64]) -> PathBuf {
    let index = build_index(root, 1);
    let reader = open_index(&index);
    let users = reader.table("users").unwrap();
    let (mut latest, mut base) = (stored_rows(&users), stored_rows(&users));
    let text = |value: &Json| match value {
        Json::String(text) => text.clone(),
        other => other.to_string(),
    };
    let mut audit = Vec::new();
    for (node, time, column, value) in log {
        let old = std::mem::replace(&mut latest.get_mut(node).unwrap()[*column], value.clone());
        let key = latest[node]["user_id"].as_i64().unwrap();
        audit.push((key, *column, text(&old), text(value), *time));
        if *time <= cuts[0] {
            base.get_mut(node).unwrap()[*column] = value.clone();
        }
    }
    let rows: Vec<&Json> = base.values().collect();
    let decoder = users.node_data_decoder().unwrap();
    write_rows(&root.join("users.parquet"), decoder, &rows);
    drop(reader);
    ingest_index(root);
    let spec = |number: usize, after: i64, cut: i64| {
        let window = audit.iter().filter(|row| after < row.4 && row.4 <= cut);
        let window: Vec<Audit> = window.cloned().collect();
        audit_spec(&root.join(format!("audit{number}.parquet")), &window)
    };
    build_versions(&index, &spec(0, i64::MIN, cuts[0])).unwrap();
    for (number, pair) in (1..).zip(cuts.windows(2)) {
        append_versions(&index, &spec(number, pair[0], pair[1])).unwrap();
    }
    index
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
    execute_source(plan, index, column, None)
}

fn execute_source(
    plan: &Json,
    index: &Path,
    column: &str,
    source: Option<CustomTtSource>,
) -> TTGenResult<Vec<String>> {
    let plan: DiskGraphTTPlan<Seconds> = serde_json::from_value(plan.clone()).unwrap();
    let out = tempfile::tempdir()?;
    let output = execute_tt_pass_with_source(&plan, index, out.path(), source)?;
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
fn entity_reads_appended_states_for_seed_and_label() {
    let dir = tempfile::tempdir().unwrap();
    let index = build_index(dir.path(), 1);
    let tiers: Vec<Change> = vec![
        (1, 1500, "tier", json!("gold")),
        (1, 1800, "tier", json!("platinum")),
    ];
    write_sidecar(&index, &[("users", USER_COLUMNS, &tiers)]);
    let appended: Vec<Change> = vec![
        (0, 1900, "active", json!(true)),
        (0, 2500, "cap", json!(0.5)),
        (1, 1950, "active", json!(false)),
    ];
    add_generation(&index, &[("users", &["active", "cap"], &appended)]);
    let under_cap = compare(
        json!({"column": "amount"}),
        "lt",
        json!({"entity_column": "cap"}),
    );
    let mut plan = plan_with(json!([count_orders(under_cap)]));
    plan["entity"]["filter"] = active_filter();
    plan["temporal"]["timestamps"] = json!([1000, 1899, 1900, 1999, 2000]);
    let rows = [
        "0@1900=1", "0@1999=1", "0@2000=0", "1@1000=1", "1@1899=1", "1@1900=1", "2@1000=1",
        "2@1899=1", "2@1900=1", "2@1999=1", "2@2000=1",
    ];
    assert_eq!(execute(&plan, &index, "TARGET1").unwrap(), rows);
}

#[test]
fn appended_index_emits_the_rows_of_a_full_build() {
    let log: Vec<Change> = vec![
        (0, 1100, "active", json!(true)),
        (2, 1500, "cap", json!(0.5)),
        (0, 1700, "cap", json!(0.5)),
        (0, 1750, "active", json!(false)),
        (1, 1800, "active", json!(false)),
        (0, 1900, "active", json!(true)),
        (2, 2100, "cap", json!(2.0)),
        (1, 2300, "active", json!(true)),
    ];
    let under_cap = compare(
        json!({"column": "amount"}),
        "lt",
        json!({"entity_column": "cap"}),
    );
    let mut plan = plan_with(json!([count_orders(under_cap)]));
    plan["entity"]["filter"] = active_filter();
    let anchors: Vec<i64> = log.iter().flat_map(|c| [c.1 - 1, c.1, c.1 + 1]).collect();
    plan["temporal"]["timestamps"] = json!(anchors);
    let rows = |cuts: &[i64]| {
        let dir = tempfile::tempdir().unwrap();
        let index = audited_index(dir.path(), &log, cuts);
        execute(&plan, &index, "TARGET1").unwrap()
    };
    assert_eq!(rows(&[1500, 1800, i64::MAX]), rows(&[i64::MAX]));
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

fn add_user_times(root: &Path) -> PathBuf {
    let path = root.join("users.parquet");
    let mut batches = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(&path).unwrap())
        .unwrap()
        .build()
        .unwrap();
    let batch = batches.next().unwrap().unwrap();
    let schema = batch.schema();
    let names = schema.fields().iter().map(|field| field.name().as_str());
    let mut columns: Vec<(&str, ArrayRef)> = names.zip(batch.columns().iter().cloned()).collect();
    let joined = TimestampSecondArray::from(vec![1500, 1500, 0]);
    let visited = TimestampSecondArray::from(vec![None, Some(500), Some(1500)]);
    columns.push(("joined", Arc::new(joined)));
    columns.push(("visited", Arc::new(visited)));
    write_parquet(&path, columns);
    let config_path = root.join("config.json");
    let mut config: Json = serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
    let users = &mut config["tables"][0];
    users["create_time"] = json!("joined");
    for name in ["joined", "visited"] {
        let column = json!({"name": name, "ingested_dtype": "timestamp"});
        users["columns"].as_array_mut().unwrap().push(column);
    }
    fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    ingest_index(root)
}

fn custom_source(path: &Path) -> Option<CustomTtSource> {
    Some(CustomTtSource {
        parquet_path: path.to_path_buf(),
        input_timestamp_unit: TimeUnit::Seconds,
        on_error: IngestOnError::Abort,
        allow_negative_weight: false,
        timestamp_reference: None,
        target_window_end: None,
    })
}

#[test]
fn anchors_before_create_time_are_skipped() {
    let dir = tempfile::tempdir().unwrap();
    build_index(dir.path(), 1);
    let index = add_user_times(dir.path());
    let mut temporal = base_plan();
    temporal["entity"]["time_col"] = json!("visited");
    let mut fixed = plan_with(json!([column("tier", "users", "tier")]));
    fixed["entity"]["time_col"] = json!("visited");
    fixed["temporal"] = Json::Null;
    fixed["target_stype"] = json!("categorical");
    let mut custom = base_plan();
    custom["temporal"] = Json::Null;
    custom["stages"] = json!([]);
    let anchored = dir.path().join("anchored.parquet");
    let entities = Int64Array::from(vec![0, 0, 2]);
    let times = TimestampSecondArray::from(vec![1000, 2000, 1000]);
    write_parquet(
        &anchored,
        vec![
            ("ENTITY1", Arc::new(entities) as ArrayRef),
            ("TIMESTAMP", Arc::new(times)),
            ("TARGET1", Arc::new(Float64Array::from(vec![1.0; 3]))),
        ],
    );
    let unanchored = dir.path().join("unanchored.parquet");
    write_parquet(
        &unanchored,
        vec![
            ("ENTITY1", Arc::new(Int64Array::from(vec![0])) as ArrayRef),
            ("TARGET1", Arc::new(Float64Array::from(vec![1.0]))),
        ],
    );
    let rows = || {
        [
            execute(&temporal, &index, "TARGET1").unwrap(),
            execute(&fixed, &index, "TARGET1").unwrap(),
            execute_source(&custom, &index, "ENTITY1", custom_source(&anchored)).unwrap(),
        ]
    };
    let before = [
        vec!["0@1000=1", "0@2000=1", "1@1000=1", "1@2000=1", "2@2000=1"],
        vec!["1@500=bronze", "2@1500=silver"],
        vec!["0@1000=0", "0@2000=0", "2@1000=2"],
    ];
    assert_eq!(rows(), before);
    assert!(execute_source(&custom, &index, "ENTITY1", custom_source(&unanchored)).is_ok());
    write_sidecar(&index, &[("users", &[], &[])]);
    let after = [
        vec!["0@2000=1", "1@2000=1", "2@2000=1"],
        vec!["2@1500=silver"],
        vec!["0@2000=0", "2@1000=2"],
    ];
    assert_eq!(rows(), after);
    let error = execute_source(&custom, &index, "ENTITY1", custom_source(&unanchored));
    let error = error.unwrap_err().to_string();
    assert!(error.contains("no TIMESTAMP column"), "{error}");
}
