// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use arrow_array::types::Int32Type;
use arrow_array::{
    ArrayRef, Date32Array, DictionaryArray, Float64Array, Int64Array, NullArray, RecordBatch,
    StringArray, TimestampMillisecondArray, TimestampSecondArray,
};
use diskgraph_core::time::TimeUnit;
use diskgraph_index::graph::GraphIndexReader;
use diskgraph_ingest::graph_config::GraphConfig;
use diskgraph_ingest::versions::{
    read_and_gate, reasons, CellChange, GatedTable, HistorySpec, VersionsGateError, VersionsReport,
    VersionsStatus,
};
use diskgraph_ingest::{ingest_with_stats_from_source, Dest, IngestOptions};
use diskgraph_rowpack::{RowPackDecodeScratch, ValueRef};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use serde_json::{json, Value};
use tempfile::TempDir;

#[derive(Default)]
struct Variant {
    end_time: bool,
    time_sort_key: bool,
    weight_expr: Option<&'static str>,
    duplicate_id: bool,
    self_fk_reverse_time: bool,
}

struct Fixture {
    dir: TempDir,
    index: PathBuf,
    group_rows: Option<usize>,
}

fn write_parquet(
    path: &Path,
    columns: Vec<(&str, ArrayRef)>,
    group_rows: Option<usize>,
) -> Result<()> {
    let columns = columns.into_iter().map(|(name, array)| (name, array, true));
    let batch = RecordBatch::try_from_iter_with_nullable(columns)?;
    let groups = WriterProperties::builder().set_max_row_group_row_count(group_rows);
    let file = fs::File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(groups.build()))?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn ints(values: &[i64]) -> ArrayRef {
    Arc::new(Int64Array::from(values.to_vec()))
}

fn seconds(values: Vec<Option<i64>>) -> ArrayRef {
    Arc::new(TimestampSecondArray::from(values))
}

fn millis(values: Vec<i64>) -> ArrayRef {
    Arc::new(TimestampMillisecondArray::from(values))
}

fn column(name: &str, dtype: &str) -> Value {
    json!({"name": name, "dtype": dtype})
}

impl Fixture {
    fn new() -> Result<Self> {
        Self::with(Variant::default())
    }

    fn with(variant: Variant) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let users = dir.path().join("users.parquet");
        let last_id = if variant.duplicate_id { 1 } else { 7 };
        let names = vec!["ann", "bob", "cy", "di", "ed", "flo", "gus"];
        let scores = vec![1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5];
        let times = |from: i64| (from..from + 7).map(|t| Some(t * 100)).collect();
        let mut closed = vec![None; 7];
        closed[1] = Some(9000);
        write_parquet(
            &users,
            vec![
                ("id", ints(&[1, 2, 3, 4, 5, 6, last_id])),
                ("name", Arc::new(StringArray::from(names))),
                ("score", Arc::new(Float64Array::from(scores))),
                ("signup_ts", seconds(times(10))),
                ("closed_ts", seconds(closed)),
                ("last_login", seconds(times(20))),
                ("referrer_id", ints(&[1; 7])),
            ],
            Some(1),
        )?;
        let orders = dir.path().join("orders.parquet");
        let order_times = vec![Some(3000), Some(3100), Some(3200), Some(3300)];
        write_parquet(
            &orders,
            vec![
                ("order_id", ints(&[10, 11, 12, 13])),
                ("user_id", ints(&[1, 1, 2, 3])),
                ("order_time", seconds(order_times)),
            ],
            Some(1),
        )?;
        let mut users_columns = vec![
            column("id", "int64"),
            column("name", "string"),
            column("score", "float64"),
            column("signup_ts", "timestamp"),
        ];
        let mut users_table = json!({
            "name": "users",
            "primary_key": "id",
            "create_time": "signup_ts",
            "source": {"type": "parquet", "paths": [users]},
        });
        if variant.end_time {
            users_columns.push(column("closed_ts", "timestamp"));
            users_table["end_time"] = json!("closed_ts");
        }
        let mut forward = json!({});
        if variant.time_sort_key {
            users_columns.push(column("last_login", "timestamp"));
            forward["time"] = json!({"table": "users", "column": "last_login", "unit": "s"});
        }
        if let Some(expr) = variant.weight_expr {
            forward["weight"] = json!({"table": "users", "expr": expr, "dtype": "float32"});
        }
        if variant.self_fk_reverse_time {
            users_columns.push(column("referrer_id", "int64"));
            users_columns.push(column("last_login", "timestamp"));
            let time = json!({"table": "users", "column": "last_login", "unit": "s"});
            users_table["fkeys"] = json!([{
                "src_column": "referrer_id",
                "dst_table": "users",
                "reverse": {"time": time},
                "bidirectional": false,
            }]);
        }
        users_table["columns"] = Value::Array(users_columns);
        let orders_table = json!({
            "name": "orders",
            "primary_key": "order_id",
            "create_time": "order_time",
            "columns": [
                column("order_id", "int64"),
                column("user_id", "int64"),
                column("order_time", "timestamp"),
            ],
            "source": {"type": "parquet", "paths": [orders]},
            "fkeys": [{
                "src_column": "user_id",
                "dst_table": "users",
                "forward": forward,
                "reverse": {"time": {"table": "orders", "column": "order_time", "unit": "s"}},
            }],
        });
        let config: GraphConfig = serde_json::from_value(json!({
            "dataset_name": "versions_gate",
            "num_shards": 2,
            "tables": [users_table, orders_table],
        }))?;
        let index = dir.path().join("index");
        let index_path = index.to_str().expect("utf-8 path");
        let options = IngestOptions::default();
        ingest_with_stats_from_source(config, None, index_path, Dest::Local, options, None, None)?;
        Ok(Self {
            dir,
            index,
            group_rows: Some(1),
        })
    }

    fn changes(&self, name: &str, rows: &[(i64, &str, &str, &str, i64)]) -> Result<PathBuf> {
        let path = self.dir.path().join(name);
        let keys: Vec<i64> = rows.iter().map(|r| r.0).collect();
        let fields = StringArray::from_iter_values(rows.iter().map(|r| r.1));
        let before = StringArray::from_iter_values(rows.iter().map(|r| r.2));
        let after = StringArray::from_iter_values(rows.iter().map(|r| r.3));
        write_parquet(
            &path,
            vec![
                ("row_key", ints(&keys)),
                ("field", Arc::new(fields)),
                ("before", Arc::new(before)),
                ("after", Arc::new(after)),
                ("at", millis(rows.iter().map(|r| r.4).collect())),
            ],
            self.group_rows,
        )?;
        Ok(path)
    }

    fn audit(
        &self,
        name: &str,
        keys: ArrayRef,
        fields: Vec<Option<&str>>,
        at: ArrayRef,
    ) -> Result<PathBuf> {
        let rows = fields.len();
        let path = self.dir.path().join(name);
        write_parquet(
            &path,
            vec![
                ("row_key", keys),
                ("field", Arc::new(StringArray::from(fields)) as ArrayRef),
                ("before", Arc::new(StringArray::from(vec!["old"; rows]))),
                ("after", Arc::new(StringArray::from(vec!["new"; rows]))),
                ("at", at),
            ],
            self.group_rows,
        )?;
        Ok(path)
    }
}

fn audit_spec(table: &str, paths: &[PathBuf]) -> Result<HistorySpec> {
    let audit_log = json!({
        "paths": paths,
        "key": "row_key",
        "column": "field",
        "old_value": "before",
        "new_value": "after",
        "changed_at": "at",
    });
    HistorySpec::from_json(&json!({"tables": {table: {"audit_log": audit_log}}}).to_string())
}

fn refused(index: &Path, spec: &HistorySpec) -> VersionsReport {
    let err = read_and_gate(index, spec).expect_err("the gate accepted the history");
    err.downcast::<VersionsGateError>()
        .expect("a typed VersionsGateError")
        .0
}

fn assert_refused(report: &VersionsReport, reason: &str, count: u64) {
    assert_eq!(report.status, VersionsStatus::Refused);
    let counts: Vec<_> = report
        .refusals
        .iter()
        .map(|(r, g)| (r.as_str(), g.count))
        .collect();
    assert_eq!(counts, vec![(reason, count)], "{:#?}", report.refusals);
}

fn user_nodes(index: &Path) -> Result<HashMap<i64, u64>> {
    let reader = GraphIndexReader::open(&index.join("index_metadata.json"), index)?;
    let users = reader.table("users").expect("users table");
    let decoder = users.node_data_decoder().expect("users rows");
    let mut scratch = RowPackDecodeScratch::default();
    let mut nodes = HashMap::new();
    for shard in 0..users.shard_count() {
        let (min, max) = users.shard_id_range(shard).expect("shard range");
        for node in min..=max {
            let view = users.edges_for_node(node)?;
            let row = view.node_data()?.expect("users store rows");
            match decoder.decode_column_value(row, 0, &mut scratch)? {
                ValueRef::Int64(id) => nodes.insert(id, node),
                _ => panic!("the users id column is not Int64"),
            };
        }
    }
    assert_eq!(nodes.len(), 7);
    Ok(nodes)
}

fn refuses_users_change(variant: Variant, field: &str, reason: &str) -> Result<()> {
    let fx = Fixture::with(variant)?;
    let path = fx.changes("audit.parquet", &[(2, field, "a", "b", 4_000_000)])?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reason, 1);
    let sample = &report.refusals[reason].samples[0];
    assert_eq!(sample.column.as_deref(), Some(field));
    Ok(())
}

#[test]
fn gate_refuses_unknown_table() -> Result<()> {
    let fx = Fixture::new()?;
    let path = fx.changes("audit.parquet", &[(1, "name", "ann", "a", 4_000_000)])?;
    let report = refused(&fx.index, &audit_spec("accounts", &[path])?);
    assert_refused(&report, reasons::UNKNOWN_TABLE, 1);
    Ok(())
}

#[test]
fn gate_refuses_table_with_oversized_rows() -> Result<()> {
    let fx = Fixture::new()?;
    let stats_path = fx.index.join("ingest_stats.json");
    let mut stats: Value = serde_json::from_slice(&fs::read(&stats_path)?)?;
    stats["stats"]["oversized_rows_counts"] = json!({"users": 1});
    fs::write(&stats_path, serde_json::to_vec(&stats)?)?;
    let path = fx.changes("audit.parquet", &[(1, "name", "ann", "a", 4_000_000)])?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::OVERSIZED_ROWS, 1);
    Ok(())
}

#[test]
fn gate_refuses_table_with_duplicate_pks() -> Result<()> {
    let fx = Fixture::with(Variant {
        duplicate_id: true,
        ..Variant::default()
    })?;
    let path = fx.changes("audit.parquet", &[(2, "name", "bob", "b", 4_000_000)])?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::DUPLICATE_PKS, 1);
    let path = fx.changes("fk.parquet", &[(10, "user_id", "1", "2", 4_000_000)])?;
    let report = refused(&fx.index, &audit_spec("orders", &[path])?);
    assert_refused(&report, reasons::FOREIGN_KEY, 1);
    Ok(())
}

#[test]
fn gate_accepts_feature_changes() -> Result<()> {
    let fx = Fixture::new()?;
    let first = fx.changes(
        "first.parquet",
        &[
            (2, "score", "2.5", "3.0", 5_000_000),
            (1, "name", "ann", "anna", 4_000_500),
            (2, "name", "bob", "bobby", 5_000_000),
        ],
    )?;
    let second = fx.changes(
        "second.parquet",
        &[
            (1, "score", "1.5", "2.0", 3_000_000),
            (2, "score", "3.0", "3.5", 4_500_000),
        ],
    )?;
    let gated = read_and_gate(&fx.index, &audit_spec("users", &[first, second])?)?;

    let names = ["ann", "anna", "bob", "bobby"];
    let scores = ["2.5", "3.0", "1.5", "2.0", "3.5"];
    let texts = [&[][..], &names, &scores, &[]];
    let nodes = user_nodes(&fx.index)?;
    let change = |key, column: &str, at_ms: i64, row_order, old: &str, new: &str| {
        let column_index = if column == "name" { 1 } else { 2 };
        let id = |text| {
            let id = texts[column_index].iter().position(|&value| value == text);
            id.expect("a value of this column") as u32
        };
        CellChange {
            node_id: nodes[&key],
            raw_changed_at: i128::from(at_ms) * 1_000_000,
            row_order,
            old_value: id(old),
            new_value: id(new),
            column_index: column_index as u32,
        }
    };
    let mut expected = vec![
        change(1, "score", 3_000_000, 3, "1.5", "2.0"),
        change(1, "name", 4_000_500, 1, "ann", "anna"),
        change(2, "score", 4_500_000, 4, "3.0", "3.5"),
        change(2, "score", 5_000_000, 0, "2.5", "3.0"),
        change(2, "name", 5_000_000, 2, "bob", "bobby"),
    ];
    expected.sort_by_key(|c| c.node_id);
    let values = texts.map(|texts| texts.iter().map(|&text| text.into()).collect());
    let users = GatedTable {
        changes: expected,
        values: values.to_vec(),
    };
    assert_eq!(gated.tables, BTreeMap::from([("users".into(), users)]));

    let metadata: Value = serde_json::from_slice(&fs::read(fx.index.join("index_metadata.json"))?)?;
    assert_eq!(
        serde_json::to_value(&gated.report)?,
        json!({
            "status": "ok",
            "base_index_build_id": metadata["index_build_id"],
            "tables": {"users": {"changes": 5, "nodes": 2}},
            "skipped_rows": 0,
            "refusals": {},
        })
    );
    Ok(())
}

#[test]
fn gate_records_and_values_do_not_depend_on_threads() -> Result<()> {
    let fx = Fixture::new()?;
    let texts: Vec<String> = (0..32).map(|i| i.to_string()).collect();
    let mut rows = Vec::new();
    for step in 0..2 {
        for key in 1..=7 {
            for (column, first) in [("name", key), ("score", key + 16)] {
                let (old, new) = (&texts[first + step], &texts[first + step + 1]);
                let at = 4_000_000 + 1000 * step as i64;
                rows.push((key as i64, column, old.as_str(), new.as_str(), at));
            }
        }
    }
    let spec = audit_spec("users", &[fx.changes("audit.parquet", &rows)?])?;
    let gate = |threads| -> Result<_> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        pool.install(|| read_and_gate(&fx.index, &spec))
    };
    let one = gate(1)?;
    let changes = &one.tables["users"].changes;
    assert!(changes.is_sorted_by_key(|c| (c.node_id, c.raw_changed_at, c.row_order)));
    assert_eq!(gate(8)?, one);
    Ok(())
}

#[test]
fn gate_rounds_changed_at_up() -> Result<()> {
    let fx = Fixture::new()?;
    let millis_file = fx.changes(
        "millis.parquet",
        &[
            (1, "name", "ann", "anna", 1_500_250),
            (1, "score", "1.5", "2.0", 1_600_000),
        ],
    )?;
    let date = Arc::new(Date32Array::from(vec![1]));
    let dates_file = fx.audit("dates.parquet", ints(&[3]), vec![Some("name")], date)?;
    let gated = read_and_gate(&fx.index, &audit_spec("users", &[millis_file, dates_file])?)?;
    let mut times: Vec<(i64, i128)> = gated.tables["users"]
        .changes
        .iter()
        .map(|c| (c.tick(TimeUnit::Seconds), c.raw_changed_at))
        .collect();
    times.sort();
    assert_eq!(
        times,
        vec![
            (1501, 1_500_250_000_000),
            (1600, 1_600_000_000_000),
            (86_400, 86_400_000_000_000),
        ]
    );
    Ok(())
}

#[test]
fn gate_reads_dictionary_encoded_columns() -> Result<()> {
    let fx = Fixture::new()?;
    let path = fx.dir.path().join("audit.parquet");
    let text = |values: Vec<&str>| -> ArrayRef {
        Arc::new(values.into_iter().collect::<DictionaryArray<Int32Type>>())
    };
    write_parquet(
        &path,
        vec![
            ("row_key", ints(&[1, 2])),
            ("field", text(vec!["name", "score"])),
            ("before", text(vec!["ann", "2.5"])),
            ("after", text(vec!["anna", "3.0"])),
            (
                "at",
                text(vec!["1970-01-01T02:00:00Z", "1970-01-01T03:00:00Z"]),
            ),
        ],
        fx.group_rows,
    )?;
    let gated = read_and_gate(&fx.index, &audit_spec("users", &[path])?)?;
    let users = &gated.tables["users"];
    let mut cells: Vec<(u32, i64, Option<&str>)> = users
        .changes
        .iter()
        .map(|c| {
            let new_value = users.text(c.column_index, c.new_value);
            (c.column_index, c.tick(TimeUnit::Seconds), new_value)
        })
        .collect();
    cells.sort();
    assert_eq!(
        cells,
        vec![(1, 7200, Some("anna")), (2, 10_800, Some("3.0"))]
    );
    Ok(())
}

#[test]
fn gate_refuses_new_key() -> Result<()> {
    let fx = Fixture::new()?;
    let keys = vec![Some(94), Some(93), Some(92), Some(91), Some(90), None];
    let keys = Arc::new(Int64Array::from(keys));
    let at = millis(vec![4_000_000; 6]);
    let path = fx.audit("audit.parquet", keys, vec![Some("name"); 6], at)?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::NEW_ROW, 6);
    let samples = &report.refusals[reasons::NEW_ROW].samples;
    let keys: Vec<_> = samples.iter().map(|s| s.key.as_deref()).collect();
    assert_eq!(keys, ["94", "93", "92", "91", "90"].map(Some));

    let fx = Fixture {
        group_rows: None,
        ..fx
    };
    let keys = Arc::new(Int64Array::from(vec![Some(90), Some(90), None]));
    let at = millis(vec![4_000_000; 3]);
    let path = fx.audit("repeated.parquet", keys, vec![Some("name"); 3], at)?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::NEW_ROW, 3);
    Ok(())
}

#[test]
fn gate_refuses_new_column() -> Result<()> {
    let fx = Fixture::new()?;
    let at = millis(vec![4_000_500, 4_000_000]);
    let path = fx.audit(
        "audit.parquet",
        ints(&[1, 2]),
        vec![Some("email"), None],
        at,
    )?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::NEW_COLUMN, 2);
    let sample = &report.refusals[reasons::NEW_COLUMN].samples[0];
    assert_eq!(sample.table, "users");
    assert_eq!(sample.column.as_deref(), Some("email"));
    assert_eq!(sample.key.as_deref(), Some("1"));
    let time = Some("1970-01-01T01:06:40.500Z");
    assert_eq!(sample.changed_at.as_deref(), time);
    Ok(())
}

#[test]
fn gate_refuses_unparsable_changed_at() -> Result<()> {
    let fx = Fixture::new()?;
    let at = vec![Some("1970-01-01T02:00:00Z"), Some("not a time"), None];
    let at = Arc::new(StringArray::from(at));
    let path = fx.audit("audit.parquet", ints(&[1, 2, 3]), vec![Some("name"); 3], at)?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::UNPARSABLE, 2);
    let samples = &report.refusals[reasons::UNPARSABLE].samples;
    let times: Vec<_> = samples.iter().map(|s| s.changed_at.as_deref()).collect();
    assert_eq!(times, [Some("not a time"), None]);
    Ok(())
}

#[test]
fn gate_refuses_i64_max_changed_at() -> Result<()> {
    let fx = Fixture::new()?;
    let at = seconds(vec![Some(i64::MAX)]);
    let path = fx.audit("audit.parquet", ints(&[1]), vec![Some("name")], at)?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::UNPARSABLE, 1);
    let sample = &report.refusals[reasons::UNPARSABLE].samples[0];
    assert!(
        sample.detail.contains("outside the index clock"),
        "unexpected detail: {}",
        sample.detail
    );
    Ok(())
}

#[test]
fn gate_refuses_change_not_after_create_time() -> Result<()> {
    let fx = Fixture::new()?;
    let path = fx.changes(
        "audit.parquet",
        &[
            (1, "name", "ann", "a", 1_000_000),
            (1, "score", "1.5", "2", 999_500),
            (2, "name", "bob", "b", 1_100_001),
        ],
    )?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::NOT_AFTER_CREATE_TIME, 2);

    let fx = Fixture {
        group_rows: None,
        ..fx
    };
    let path = fx.changes(
        "adjacent.parquet",
        &[
            (2, "name", "bob", "b", 1_100_001),
            (1, "score", "1.5", "2", 1_000_001),
            (1, "name", "ann", "a", 1_000_000),
            (1, "score", "2", "2.5", 1_000_002),
        ],
    )?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::NOT_AFTER_CREATE_TIME, 1);
    Ok(())
}

#[test]
fn gate_refuses_duplicate_cell_time() -> Result<()> {
    let fx = Fixture::new()?;
    let path = fx.changes(
        "audit.parquet",
        &[
            (1, "name", "ann", "a1", 4_000_000),
            (1, "name", "ann", "a2", 4_000_000),
            (1, "score", "1.5", "2", 4_000_000),
        ],
    )?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::DUPLICATE_CELL_TIME, 1);
    let sample = &report.refusals[reasons::DUPLICATE_CELL_TIME].samples[0];
    assert_eq!(sample.column.as_deref(), Some("name"));
    assert_eq!(sample.key.as_deref(), Some("1"));
    Ok(())
}

#[test]
fn gate_refuses_pk_column() -> Result<()> {
    refuses_users_change(Variant::default(), "id", reasons::PRIMARY_KEY)
}

#[test]
fn gate_refuses_fk_column() -> Result<()> {
    let fx = Fixture::new()?;
    let path = fx.changes("audit.parquet", &[(10, "user_id", "1", "2", 4_000_000)])?;
    let report = refused(&fx.index, &audit_spec("orders", &[path])?);
    assert_refused(&report, reasons::FOREIGN_KEY, 1);
    Ok(())
}

#[test]
fn gate_refuses_create_time_column() -> Result<()> {
    refuses_users_change(Variant::default(), "signup_ts", reasons::CREATE_TIME)
}

#[test]
fn gate_refuses_end_time_column() -> Result<()> {
    let variant = Variant {
        end_time: true,
        ..Variant::default()
    };
    refuses_users_change(variant, "closed_ts", reasons::END_TIME)
}

#[test]
fn gate_refuses_weight_expr_column_backticked() -> Result<()> {
    let variant = Variant {
        weight_expr: Some("`score` * 2"),
        ..Variant::default()
    };
    refuses_users_change(variant, "score", reasons::EDGE_SORT_KEY)
}

#[test]
fn gate_refuses_weight_expr_column_bare() -> Result<()> {
    let variant = Variant {
        weight_expr: Some("score"),
        ..Variant::default()
    };
    refuses_users_change(variant, "score", reasons::EDGE_SORT_KEY)
}

#[test]
fn gate_reads_null_typed_columns() -> Result<()> {
    let fx = Fixture::new()?;
    let path = fx.dir.path().join("audit.parquet");
    write_parquet(
        &path,
        vec![
            ("row_key", ints(&[1])),
            ("field", Arc::new(StringArray::from(vec!["name"]))),
            ("before", Arc::new(NullArray::new(1))),
            ("after", Arc::new(StringArray::from(vec!["anna"]))),
            ("at", millis(vec![4_000_000])),
        ],
        fx.group_rows,
    )?;
    let gated = read_and_gate(&fx.index, &audit_spec("users", &[path])?)?;
    let users = &gated.tables["users"];
    let text = |c: &CellChange, id| users.text(c.column_index, id);
    let cells: Vec<_> = users
        .changes
        .iter()
        .map(|c| (text(c, c.old_value), text(c, c.new_value)))
        .collect();
    assert_eq!(cells, vec![(None, Some("anna"))]);

    let keys = Arc::new(NullArray::new(1));
    let at = millis(vec![4_000_000]);
    let path = fx.audit("null_keys.parquet", keys, vec![Some("name")], at)?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::NEW_ROW, 1);
    Ok(())
}

#[test]
fn gate_refuses_column_mismatch() -> Result<()> {
    let fx = Fixture::new()?;
    let config_path = fx.index.join("diskgraph_config.json");
    let mut config: Value = serde_json::from_slice(&fs::read(&config_path)?)?;
    let name = &mut config["tables"][0]["columns"][1];
    assert_eq!(name["name"], "name");
    name["name"] = json!("nickname");
    fs::write(&config_path, serde_json::to_vec(&config)?)?;
    let path = fx.changes("audit.parquet", &[(1, "score", "1.5", "2.0", 4_000_000)])?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::COLUMN_MISMATCH, 1);
    Ok(())
}

#[test]
fn gate_refuses_sort_key_column_named_only_in_config() -> Result<()> {
    let fx = Fixture::with(Variant {
        self_fk_reverse_time: true,
        ..Variant::default()
    })?;
    let metadata: Value = serde_json::from_slice(&fs::read(fx.index.join("index_metadata.json"))?)?;
    assert!(!metadata["edge_relations"]
        .to_string()
        .contains("last_login"));
    let path = fx.changes("audit.parquet", &[(2, "last_login", "a", "b", 4_000_000)])?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::EDGE_SORT_KEY, 1);
    Ok(())
}

#[test]
fn gate_refuses_sort_key_column_named_only_in_metadata() -> Result<()> {
    let fx = Fixture::with(Variant {
        time_sort_key: true,
        ..Variant::default()
    })?;
    let config_path = fx.index.join("diskgraph_config.json");
    let mut config: Value = serde_json::from_slice(&fs::read(&config_path)?)?;
    let forward = &mut config["tables"][1]["fkeys"][0]["forward"];
    assert_eq!(forward["time"]["column"], "last_login");
    forward["time"] = Value::Null;
    fs::write(&config_path, serde_json::to_vec(&config)?)?;
    let path = fx.changes("audit.parquet", &[(2, "last_login", "a", "b", 4_000_000)])?;
    let report = refused(&fx.index, &audit_spec("users", &[path])?);
    assert_refused(&report, reasons::EDGE_SORT_KEY, 1);
    Ok(())
}
