// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{
    Array, ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray, TimestampMillisecondArray,
    TimestampSecondArray,
};
use diskgraph_core::dataset::DatasetId;
use diskgraph_core::sampling::{
    AbsentKeyPolicy, BatchSamplingRequest, FanoutSpec, LayerSpec, SamplingFlags, SamplingMode,
    SamplingPlan,
};
use diskgraph_engine::engine::DiskGraphEngine;
use diskgraph_engine::errors::EngineError;
use diskgraph_engine::output::{InMemoryOutput, TaskBag};
use diskgraph_engine::state::SamplingState;
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_ingest::col_stats::{read_history_vocab, CategoryCountStrategy};
use diskgraph_ingest::consts::MAX_NODE_DATA_LEN;
use diskgraph_ingest::cutoff_col_stats::CutoffColStatsRequest;
use diskgraph_ingest::graph_config::GraphConfig;
use diskgraph_ingest::snapshot_mirror::{verify_snapshot_integrity, Manifest, MANIFEST_FILENAME};
use diskgraph_ingest::versions::{
    append_versions, build_versions, reasons, HistorySpec, VersionsGateError, VersionsReport,
};
use diskgraph_ingest::{
    infer_stage_columns, ingest, ingest_stage_extension_with_resolution,
    ingest_with_stats_from_source, Dest, IngestOptions, ResolveKind, ResolveSpec, StageSpec,
};
use diskgraph_rowpack::{RowPackEncoder, RowPackScratch, ValueRef};
use parquet::arrow::ArrowWriter;
use serde_json::{json, Value};
use tempfile::TempDir;

const T1: i64 = 100;
const T2: i64 = 200;
const LOCK: &str = ".versions.lock";
const APPENDED: &str = "versions/append/";
const HISTORY_END: i64 = 2_000;
const FIRST_FLOOR: i64 = 3_000;
const LATEST: i64 = 4_000;
const TMR: SamplingMode = SamplingMode::TemporalMostRecent;

type Change<'a> = (i64, &'a str, Option<&'a str>, Option<&'a str>, i64);
type Table = (Value, Vec<(&'static str, ArrayRef)>);
type Row = (i64, String, Option<f64>, String);

const FIRST: [Change; 1] = [(1, "score", Some("2.0"), Some("1.0"), T1 * 1000)];

const START: [(i64, &str, f64, &str); 6] = [
    (1, "ann", 1.0, "silver"),
    (2, "bob", 2.0, "bronze"),
    (3, "cy", 3.0, "silver"),
    (4, "dee", 4.0, "gold"),
    (5, "eve", 5.0, "bronze"),
    (6, "fay", 6.0, "gold"),
];

const LOG: [Change; 12] = [
    (1, "name", Some("ann"), Some("anna"), 1_000_000),
    (2, "score", Some("2"), Some("2.5"), 1_500_000),
    (1, "score", Some("1"), Some("1.5"), 2_000_000),
    (1, "name", Some("anna"), Some("annie"), 2_500_000),
    (2, "tier", Some("bronze"), Some("gold"), 2_600_000),
    (4, "tier", Some("gold"), Some("silver"), 2_700_000),
    (1, "score", Some("1.5"), Some("1.25"), 2_800_000),
    (3, "name", Some("cy"), Some("cyd"), 3_000_000),
    (1, "score", Some("1.25"), Some("0.2"), 3_500_000),
    (3, "score", Some("3"), None, 3_600_000),
    (1, "name", Some("annie"), Some("ann"), 4_000_000),
    (2, "score", Some("2.5"), Some("7.3"), 4_000_000),
];

const HISTORY: [Change; 12] = [
    (1, "score", Some("9.0"), Some("8.0"), T1 * 1000),
    (1, "score", Some("8.0"), Some("1.0"), T2 * 1000),
    (1, "tier", Some("bronze"), Some("gold"), T2 * 1000),
    (2, "tier", Some("bronze"), Some("platinum"), T1 * 1000),
    (2, "tier", Some("platinum"), Some("gold"), T2 * 1000),
    (3, "tier", Some("copper"), Some("steel"), 100_200),
    (3, "tier", Some("steel"), Some("silver"), 100_600),
    (4, "level", Some("07"), Some("2"), T1 * 1000),
    (4, "tier", Some("iron"), Some("silver"), T1 * 1000),
    (5, "tier", Some("zinc"), Some("gold"), T1 * 1000),
    (5, "tags", Some("z|w"), Some("x"), T1 * 1000),
    (6, "score", Some("4.0"), Some("2.5"), T1 * 1000),
];

fn write_parquet(path: &Path, columns: Vec<(&str, ArrayRef)>) -> Result<()> {
    let columns = columns.into_iter().map(|(name, array)| (name, array, true));
    let batch = RecordBatch::try_from_iter_with_nullable(columns)?;
    let mut writer = ArrowWriter::try_new(fs::File::create(path)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn strings(values: Vec<Option<&str>>) -> ArrayRef {
    Arc::new(StringArray::from(values))
}

fn ints(values: &[i64]) -> ArrayRef {
    Arc::new(Int64Array::from(values.to_vec()))
}

fn millis(values: Vec<i64>) -> ArrayRef {
    Arc::new(TimestampMillisecondArray::from(values))
}

fn audit_columns(changes: &[Change]) -> Vec<(&'static str, ArrayRef)> {
    let keys = Int64Array::from_iter_values(changes.iter().map(|c| c.0));
    let names = strings(changes.iter().map(|c| Some(c.1)).collect());
    vec![
        ("key", Arc::new(keys) as ArrayRef),
        ("column_name", names),
        ("old_value", strings(changes.iter().map(|c| c.2).collect())),
        ("new_value", strings(changes.iter().map(|c| c.3).collect())),
        ("changed_at", millis(changes.iter().map(|c| c.4).collect())),
    ]
}

fn audit_log(path: &Path) -> Value {
    json!({
        "paths": [path],
        "key": "key",
        "column": "column_name",
        "old_value": "old_value",
        "new_value": "new_value",
        "changed_at": "changed_at",
    })
}

fn history(dir: &Path, name: &str, tables: &[(&str, &[Change])]) -> Result<HistorySpec> {
    let mut spec = json!({"tables": {}});
    for &(table, changes) in tables {
        let path = dir.join(format!("{name}_{table}.parquet"));
        write_parquet(&path, audit_columns(changes))?;
        spec["tables"][table] = json!({"audit_log": audit_log(&path)});
    }
    HistorySpec::from_json(&spec.to_string())
}

fn users_table(name: &str) -> Table {
    let table = json!({
        "name": name,
        "primary_key": "id",
        "create_time": "signup_ts",
        "columns": [
            {"name": "id", "dtype": "int64"},
            {"name": "name", "dtype": "string"},
            {"name": "score", "dtype": "float64"},
            {"name": "signup_ts", "dtype": "timestamp"},
        ],
    });
    let names = strings(vec![Some("ann"), Some("bob"), Some("cy"), Some("di")]);
    let scores = Float64Array::from(vec![Some(1.0), Some(1.5), Some(3.0), None]);
    let signups = TimestampSecondArray::from(vec![1, 2, 3, 4]);
    let columns = vec![
        ("id", ints(&[1, 2, 3, 4])),
        ("name", names),
        ("score", Arc::new(scores) as ArrayRef),
        ("signup_ts", Arc::new(signups)),
    ];
    (table, columns)
}

fn accounts_table(name: &str) -> Table {
    let table = json!({
        "name": name,
        "primary_key": "id",
        "create_time": "signup_ts",
        "data_version": "v1",
        "columns": [
            {"name": "id", "dtype": "int64"},
            {"name": "tier", "dtype": "string", "semantic_type": "categorical"},
            {"name": "level", "dtype": "int64", "semantic_type": "id"},
            {
                "name": "tags",
                "dtype": "string",
                "semantic_type": "multicategorical",
                "multicategorical_delimiter": "|",
            },
            {"name": "score", "dtype": "float64", "semantic_type": "numerical"},
            {"name": "signup_ts", "dtype": "timestamp"},
        ],
    });
    let tiers = ["gold", "gold", "silver", "silver", "gold", "silver"];
    let tags = ["x", "x|y", "y", "y", "x", "y"];
    let scores = Float64Array::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 2.5]);
    let signups = TimestampSecondArray::from(vec![1, 2, 3, 4, 5, 6]);
    let columns = vec![
        ("id", ints(&[1, 2, 3, 4, 5, 6])),
        ("tier", strings(tiers.map(Some).to_vec())),
        ("level", ints(&[1, 1, 2, 2, 3, 3])),
        ("tags", strings(tags.map(Some).to_vec())),
        ("score", Arc::new(scores) as ArrayRef),
        ("signup_ts", Arc::new(signups)),
    ];
    (table, columns)
}

fn gate(end_time: bool, weight_expr: Option<&str>) -> Result<Fixture> {
    let column = |name: &str, dtype: &str| json!({"name": name, "dtype": dtype});
    let mut user_columns = vec![
        column("id", "int64"),
        column("name", "string"),
        column("score", "float64"),
        column("signup_ts", "timestamp"),
    ];
    let mut users = json!({"name": "users", "primary_key": "id", "create_time": "signup_ts"});
    if end_time {
        user_columns.push(column("closed_ts", "timestamp"));
        users["end_time"] = json!("closed_ts");
    }
    users["columns"] = Value::Array(user_columns);
    let mut forward = json!({});
    if let Some(expr) = weight_expr {
        forward["weight"] = json!({"table": "users", "expr": expr, "dtype": "float32"});
    }
    let reverse = json!({"time": {"table": "orders", "column": "order_time", "unit": "s"}});
    let orders = json!({
        "name": "orders",
        "primary_key": "order_id",
        "create_time": "order_time",
        "columns": [
            column("order_id", "int64"),
            column("user_id", "int64"),
            column("order_time", "timestamp"),
        ],
        "fkeys": [{
            "src_column": "user_id",
            "dst_table": "users",
            "forward": forward,
            "reverse": reverse,
        }],
    });
    let names = StringArray::from(vec!["ann", "bob", "cy", "di", "ed", "flo", "gus"]);
    let scores = Float64Array::from(vec![1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]);
    let signups = TimestampSecondArray::from_iter_values((10..17).map(|t| t * 100));
    let closed = TimestampSecondArray::from(vec![None, Some(9000), None, None, None, None, None]);
    let user_rows = vec![
        ("id", ints(&[1, 2, 3, 4, 5, 6, 7])),
        ("name", Arc::new(names) as ArrayRef),
        ("score", Arc::new(scores)),
        ("signup_ts", Arc::new(signups)),
        ("closed_ts", Arc::new(closed)),
    ];
    let order_times = TimestampSecondArray::from(vec![3000, 3100, 3200, 3300]);
    let order_rows = vec![
        ("order_id", ints(&[10, 11, 12, 13])),
        ("user_id", ints(&[1, 1, 2, 3])),
        ("order_time", Arc::new(order_times) as ArrayRef),
    ];
    let fx = Fixture::new(vec![(users, user_rows), (orders, order_rows)])?;
    fx.build(&[("orders", &[]), ("users", &[])])?;
    Ok(fx)
}

fn stats_options() -> IngestOptions {
    IngestOptions {
        col_stats: true,
        cat_count_strategy: CategoryCountStrategy::Hybrid,
        ..IngestOptions::default()
    }
}

fn read_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn open(index: &Path) -> Result<GraphIndexReader> {
    GraphIndexReader::open(&index.join("index_metadata.json"), index)
}

struct Fixture {
    dir: TempDir,
    index: PathBuf,
    files: Cell<usize>,
}

impl Fixture {
    fn new(tables: Vec<Table>) -> Result<Self> {
        Self::with_options(tables, IngestOptions::default())
    }

    fn with_options(tables: Vec<Table>, options: IngestOptions) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let mut specs = Vec::new();
        for (i, (mut table, columns)) in tables.into_iter().enumerate() {
            let source = dir.path().join(format!("table{i}.parquet"));
            write_parquet(&source, columns)?;
            table["source"] = json!({"type": "parquet", "paths": [source]});
            specs.push(table);
        }
        let config: GraphConfig = serde_json::from_value(json!({
            "dataset_name": "versions_append",
            "num_shards": 2,
            "tables": specs,
        }))?;
        let index = dir.path().join("index");
        let output = index.to_str().expect("utf-8 path");
        let marker = Some("{}");
        ingest_with_stats_from_source(config, None, output, Dest::Local, options, None, marker)?;
        Ok(Self {
            dir,
            index,
            files: Cell::new(0),
        })
    }

    fn users() -> Result<Self> {
        Self::new(vec![users_table("users")])
    }

    fn built() -> Result<Self> {
        let fx = Self::users()?;
        fx.build(&[("users", &FIRST)])?;
        Ok(fx)
    }

    fn next(&self) -> usize {
        let file = self.files.get();
        self.files.set(file + 1);
        file
    }

    fn spec(&self, tables: &[(&str, &[Change])]) -> Result<HistorySpec> {
        history(self.dir.path(), &format!("batch{}", self.next()), tables)
    }

    fn raw(&self, keys: ArrayRef, fields: Vec<Option<&str>>, at: ArrayRef) -> Result<HistorySpec> {
        let texts = |text| strings(vec![Some(text); fields.len()]);
        let columns = vec![
            ("key", keys),
            ("old_value", texts("old")),
            ("new_value", texts("new")),
            ("changed_at", at),
            ("column_name", strings(fields)),
        ];
        let path = self.dir.path().join(format!("raw{}.parquet", self.next()));
        write_parquet(&path, columns)?;
        let spec = json!({"tables": {"users": {"audit_log": audit_log(&path)}}});
        HistorySpec::from_json(&spec.to_string())
    }

    fn build(&self, tables: &[(&str, &[Change])]) -> Result<VersionsReport> {
        build_versions(&self.index, &self.spec(tables)?)
    }

    fn append(&self, tables: &[(&str, &[Change])]) -> Result<VersionsReport> {
        append_versions(&self.index, &self.spec(tables)?)
    }

    fn rename(&self, old: &str, new: &str, at: i64) -> Result<VersionsReport> {
        self.append(&[("users", &[(2, "name", Some(old), Some(new), at)])])
    }

    fn refused(&self, tables: &[(&str, &[Change])]) -> Result<VersionsReport> {
        let number = current(&self.index)?;
        let before = settled(&self.index, number)?;
        let error = self.append(tables).expect_err("the batch was accepted");
        assert_eq!(settled(&self.index, number)?, before);
        Ok(error.downcast::<VersionsGateError>()?.0)
    }

    fn refuses_alike(&self, spec: &HistorySpec, reason: &str, count: u64) -> Result<()> {
        let before = settled(&self.index, 0)?;
        let built = gate_counts(build_versions(&self.index, spec))?;
        assert_eq!(built, [(reason.to_string(), count)]);
        assert_eq!(gate_counts(append_versions(&self.index, spec))?, built);
        assert_eq!(settled(&self.index, 0)?, before, "{reason}");
        Ok(())
    }

    fn open(&self) -> Result<GraphIndexReader> {
        open(&self.index)
    }
}

fn node(table: &TableReader, key: &str) -> Result<u64> {
    let node = table.node_id_from_pk(&table.parse_pk_key(key)?)?;
    node.ok_or_else(|| anyhow!("no node has key {key}"))
}

fn bytes_at(table: &TableReader, node: u64, tau: i64) -> Result<Vec<u8>> {
    let (shard, local) = table.shard_for_node(node).expect("node in a shard");
    let row = table.edges_for_node(node)?.node_data()?;
    let row = row.ok_or_else(|| anyhow!("node {node} has no row"))?;
    let Some(versions) = table.shard_versions(shard) else {
        return Ok(row.to_vec());
    };
    let version = versions.version_at(local, tau)?;
    let decoder = table.node_data_decoder().expect("rowpack rows");
    let mut out = Vec::new();
    let row = versions.row(decoder, local, version, row, &mut out)?;
    Ok(row.to_vec())
}

fn version_at(table: &TableReader, key: &str, tau: i64) -> Result<i64> {
    let id = node(table, key)?;
    let (shard, local) = table.shard_for_node(id).expect("node in a shard");
    let versions = table.shard_versions(shard);
    versions.map_or(Ok(0), |versions| versions.version_at(local, tau))
}

fn row_at(table: &TableReader, node: u64, tau: i64) -> Result<Value> {
    let decoder = table.node_data_decoder().expect("rowpack rows");
    decoder.decode_json(decoder.row_or_null(&bytes_at(table, node, tau)?))
}

fn cells(index: &Path, table: &str, key: &str, column: &str, taus: &[i64]) -> Result<Vec<Value>> {
    let reader = open(index)?;
    let table = reader.table(table).expect("a table of the index");
    let id = node(&table, key)?;
    let read = |&tau: &i64| -> Result<Value> { Ok(row_at(&table, id, tau)?[column].clone()) };
    taus.iter().map(read).collect()
}

fn files(root: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut found = BTreeMap::new();
    let mut dirs = vec![root.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                dirs.push(path);
                continue;
            }
            let rel_path = path.strip_prefix(root)?.to_string_lossy();
            found.insert(rel_path.replace('\\', "/"), fs::read(&path)?);
        }
    }
    Ok(found)
}

fn appended(index: &Path) -> PathBuf {
    index.join("versions").join("append")
}

fn generation_dir(index: &Path, number: u32) -> PathBuf {
    appended(index).join(format!("{number:06}"))
}

fn generations(index: &Path) -> Result<Vec<u32>> {
    let mut found = Vec::new();
    if appended(index).is_dir() {
        for entry in fs::read_dir(appended(index))? {
            let name = entry?.file_name().to_string_lossy().into_owned();
            if name.len() == 6 && name.bytes().all(|byte| byte.is_ascii_digit()) {
                found.push(name.parse::<u32>()?);
            }
        }
    }
    found.sort_unstable();
    Ok(found)
}

fn current(index: &Path) -> Result<u32> {
    Ok(generations(index)?.last().copied().unwrap_or(0))
}

fn settled(index: &Path, below: u32) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut found = files(index)?;
    found.retain(|path, _| {
        let number = path.strip_prefix(APPENDED).and_then(|rest| rest.get(..6));
        let older = number.and_then(|number| number.parse::<u32>().ok());
        let older = older.is_some_and(|number| number < below);
        !older && ![LOCK, MANIFEST_FILENAME].contains(&path.as_str())
    });
    Ok(found)
}

fn history_end(index: &Path, number: u32, table: &str) -> Result<Value> {
    let manifest = read_json(&generation_dir(index, number).join("manifest.json"))?;
    Ok(manifest["tables"][table]["history_end"].clone())
}

fn assert_listed(index: &Path, number: u32) -> Result<()> {
    verify_snapshot_integrity(index)?;
    let manifest: Manifest = serde_json::from_slice(&fs::read(index.join(MANIFEST_FILENAME))?)?;
    let mut listed = BTreeMap::new();
    for file in manifest.files {
        listed.insert(file.rel_path, file.size_bytes);
    }
    assert!(listed.contains_key("versions/manifest.json"));
    listed.retain(|path, _| path.starts_with(APPENDED));
    let prefix = format!("{APPENDED}{number:06}/");
    let mut on_disk = BTreeMap::new();
    for (path, bytes) in files(&generation_dir(index, number))? {
        on_disk.insert(format!("{prefix}{path}"), bytes.len() as u64);
    }
    assert!(on_disk.contains_key(&format!("{prefix}manifest.json")));
    assert_eq!(listed, on_disk, "generation {number}");
    let folders = generations(index)?;
    assert_eq!(folders.last(), Some(&number));
    assert!(number - folders[0] <= 1, "{folders:?}");
    Ok(())
}

fn counts(report: &VersionsReport) -> Vec<(&str, u64)> {
    let groups = report.refusals.iter();
    groups
        .map(|(reason, group)| (reason.as_str(), group.count))
        .collect()
}

fn detail<'a>(report: &'a VersionsReport, reason: &str, key: &str) -> &'a str {
    let mut samples = report.refusals[reason].samples.iter();
    let sample = samples.find(|sample| sample.key.as_deref() == Some(key));
    &sample.expect("a sample of this key").detail
}

fn gate_counts(result: Result<VersionsReport>) -> Result<Vec<(String, u64)>> {
    let error = result.expect_err("the history was accepted");
    let report = error.downcast::<VersionsGateError>()?.0;
    let groups = report.refusals.into_iter();
    let counts = groups.map(|(reason, group)| (reason, group.count));
    Ok(counts.collect())
}

fn edit_json(path: &Path, edit: impl FnOnce(&mut Value)) -> Result<Vec<u8>> {
    let bytes = fs::read(path)?;
    let mut value: Value = serde_json::from_slice(&bytes)?;
    edit(&mut value);
    fs::write(path, serde_json::to_vec(&value)?)?;
    Ok(bytes)
}

fn tick(change: &Change) -> i64 {
    change.4 / 1000
}

fn window(after: i64, until: i64) -> Vec<Change<'static>> {
    let inside = |change: &&Change| after < tick(change) && tick(change) <= until;
    LOG.iter().filter(inside).copied().collect()
}

fn state(key: i64, tau: i64, end: i64) -> Row {
    let (id, name, score, tier) = START[key as usize - 1];
    let mut row = (id, name.to_string(), Some(score), tier.to_string());
    let changes = window(i64::MIN, tau.min(end));
    for (_, column, _, new, _) in changes.into_iter().filter(|change| change.0 == key) {
        match column {
            "name" => row.1 = new.expect("a name").to_string(),
            "score" => row.2 = new.map(|score| score.parse().expect("a score")),
            _ => row.3 = new.expect("a tier").to_string(),
        }
    }
    row
}

fn ingest_users(dir: &Path, name: &str, at: i64) -> Result<PathBuf> {
    let rows: Vec<Row> = START.iter().map(|start| state(start.0, at, at)).collect();
    let users = dir.join(format!("{name}-users.parquet"));
    let ids: Vec<i64> = rows.iter().map(|row| row.0).collect();
    let names = StringArray::from_iter_values(rows.iter().map(|row| row.1.as_str()));
    let scores = Float64Array::from(rows.iter().map(|row| row.2).collect::<Vec<_>>());
    let tiers = StringArray::from_iter_values(rows.iter().map(|row| row.3.as_str()));
    write_parquet(
        &users,
        vec![
            ("id", ints(&ids)),
            ("name", Arc::new(names)),
            ("score", Arc::new(scores)),
            ("tier", Arc::new(tiers)),
        ],
    )?;
    let orders = dir.join(format!("{name}-orders.parquet"));
    let order_ids: Vec<i64> = ids.iter().map(|id| id + 10).collect();
    let order_rows = vec![("id", ints(&order_ids)), ("user_id", ints(&ids))];
    write_parquet(&orders, order_rows)?;
    let config = json!({
        "dataset_name": "versions_append",
        "num_shards": 2,
        "tables": [
            {
                "name": "users",
                "source": {"type": "parquet", "paths": [users]},
                "primary_key": "id",
                "columns": [
                    {"name": "id", "ingested_dtype": "int64"},
                    {"name": "name", "ingested_dtype": "string"},
                    {"name": "score", "ingested_dtype": "float64"},
                    {"name": "tier", "ingested_dtype": "string"}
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
    let config_path = dir.join(format!("{name}-config.json"));
    fs::write(&config_path, serde_json::to_vec(&config)?)?;
    let index = dir.join(name);
    let output = index.to_str().expect("utf-8 path");
    ingest(&config_path, output, Dest::Local, IngestOptions::default())?;
    Ok(index)
}

fn engine(index: &Path) -> Result<(Arc<GraphIndexReader>, DiskGraphEngine)> {
    let reader = Arc::new(open(index)?);
    let engine = DiskGraphEngine::from_reader(reader.clone(), Some(7), Some(1))?;
    Ok((reader, engine))
}

fn flags(fused: bool) -> SamplingFlags {
    SamplingFlags {
        replace: false,
        directed: true,
        disjoint: true,
        return_edge_id: false,
        adaptive: false,
        fused_feature_fetching: fused,
        swap_edge_direction: false,
    }
}

fn fanout(count: u32, mode: SamplingMode) -> FanoutSpec {
    FanoutSpec {
        fanout: count,
        mode,
        absent_key_policy: AbsentKeyPolicy::UniformFallback,
    }
}

fn plan(layers: usize, mode: SamplingMode) -> SamplingPlan {
    SamplingPlan {
        layers: (0..layers)
            .map(|_| LayerSpec {
                fanouts: HashMap::new(),
                default_fanout: Some(fanout(4, mode.clone())),
            })
            .collect(),
    }
}

fn named_plan(relation: &str, spec: FanoutSpec) -> SamplingPlan {
    SamplingPlan {
        layers: vec![LayerSpec {
            fanouts: HashMap::from([(relation.to_string(), spec)]),
            default_fanout: None,
        }],
    }
}

fn relation(engine: &DiskGraphEngine, src: &str, dst: &str) -> String {
    let relations = engine.get_type_name_mapping().edge_relations;
    let found = relations
        .into_iter()
        .find(|relation| relation.src_type == src && relation.dst_type == dst);
    found.expect("a relation between the two tables").name
}

fn rows(batches: &[RecordBatch]) -> Vec<Row> {
    let mut rows = Vec::new();
    for batch in batches {
        let column = |name: &str| batch.column_by_name(name).expect("a users column").clone();
        let (ids, names) = (column("id"), column("name"));
        let (scores, tiers) = (column("score"), column("tier"));
        let ids = ids.as_primitive::<Int64Type>();
        let names = names.as_string::<i32>();
        let scores = scores.as_primitive::<Float64Type>();
        let tiers = tiers.as_string::<i32>();
        for i in 0..batch.num_rows() {
            let score = scores.is_valid(i).then(|| scores.value(i));
            let tier = tiers.value(i).to_string();
            rows.push((ids.value(i), names.value(i).to_string(), score, tier));
        }
    }
    rows
}

fn by_seed<K: Ord + Copy>(seeds: Vec<K>, rows: Vec<Row>) -> Vec<Row> {
    assert_eq!(seeds.len(), rows.len(), "one row per node instance");
    let mut pairs: Vec<(K, Row)> = seeds.into_iter().zip(rows).collect();
    pairs.sort_by_key(|(seed, row)| (*seed, row.0));
    pairs.into_iter().map(|(_, row)| row).collect()
}

fn request(
    engine: &DiskGraphEngine,
    root: &str,
    seeds: &[u64],
    anchors: Option<&[i64]>,
    plan: SamplingPlan,
) -> BatchSamplingRequest {
    let anchors = anchors.map(|anchors| HashMap::from([(root.to_string(), anchors.to_vec())]));
    BatchSamplingRequest {
        dataset_id: DatasetId::nil(),
        seed_nodes: HashMap::from([(root.to_string(), seeds.to_vec())]),
        seed_timestamps: anchors,
        seed_timestamp_unit: engine.timestamp_unit,
        plan,
        flags: flags(true),
    }
}

fn fused(
    engine: &DiskGraphEngine,
    root: &str,
    seeds: &[u64],
    anchors: Option<&[i64]>,
    plan: SamplingPlan,
) -> Result<Vec<Row>, EngineError> {
    let request = request(engine, root, seeds, anchors, plan);
    let mut state = SamplingState::default();
    let mut output = InMemoryOutput::new();
    engine.sample(&request, &mut state, &mut output)?;
    let users = engine.node_type_to_id["users"];
    let batches: Vec<RecordBatch> = output
        .fused_batches
        .into_iter()
        .filter(|(id, _)| *id == users)
        .map(|(_, batch)| batch)
        .collect();
    let seeds = state.type_states[&users]
        .nodes
        .iter()
        .map(|node| (node.seed_type_id, node.seed_index))
        .collect();
    Ok(by_seed(seeds, rows(&batches)))
}

fn runtime(
    engine: &DiskGraphEngine,
    root: &str,
    seeds: &[u64],
    anchors: Option<&[i64]>,
    plan: &SamplingPlan,
    fused_fetch: bool,
) -> Result<Vec<Row>, EngineError> {
    let task = TaskBag {
        seed_node_ids: seeds.to_vec(),
        seed_timestamps: anchors.map(<[i64]>::to_vec),
        ..TaskBag::default()
    };
    let projection = Arc::new(engine.resolve_projection(&HashMap::new()));
    let batch = engine.sample_runtime_neighborhood(
        "none/none",
        root,
        &task,
        "main",
        plan,
        &flags(fused_fetch),
        projection,
    )?;
    let seeds = batch.graphs["main"].batch_dict["users"].clone();
    Ok(by_seed(seeds, rows(&batch.raw_features["users"].batches)))
}

fn assert_refused<T: std::fmt::Debug>(result: Result<T, EngineError>, case: &str) -> String {
    match result {
        Err(EngineError::InvalidRequest(message)) => message,
        other => panic!("{case}: expected InvalidRequest, got {other:?}"),
    }
}

fn decoded(table: &TableReader, node: u64, tau: i64) -> Result<Row> {
    let row = row_at(table, node, tau)?;
    let text = |column: &str| row[column].as_str().unwrap_or_default().to_string();
    let id = row["id"].as_i64().expect("an id");
    Ok((id, text("name"), row["score"].as_f64(), text("tier")))
}

fn unanchored(index: &Path, column: &str) -> Result<Result<(), EngineError>> {
    let (reader, engine) = engine(index)?;
    let users = reader.table("users").expect("users table");
    let keys = START.iter().map(|start| node(&users, &start.0.to_string()));
    let ids = keys.collect::<Result<Vec<_>>>()?;
    let mut output = InMemoryOutput::new();
    let users = engine.node_type_to_id["users"];
    Ok(engine.fetch_features_for_type(users, &ids, &[column.to_string()], &mut output))
}

fn reads_agree(index: &Path, end: i64) -> Result<()> {
    let steps = |change: &Change| [-1, 0, 1].map(|step| tick(change) + step);
    let mut taus: Vec<i64> = LOG.iter().flat_map(steps).collect();
    taus.extend([i64::MIN, i64::MAX]);
    taus.sort_unstable();
    taus.dedup();
    let (reader, engine) = engine(index)?;
    let users = reader.table("users").expect("users table");
    let orders = reader.table("orders").expect("orders table");
    let (mut seeds, mut leaves) = (Vec::new(), Vec::new());
    let (mut anchors, mut expected) = (Vec::new(), Vec::new());
    for &tau in &taus {
        for key in 1..=5 {
            seeds.push(node(&users, &key.to_string())?);
            leaves.push(node(&orders, &(key + 10).to_string())?);
            anchors.push(tau);
            expected.push(state(key, tau, end));
        }
    }
    let read = |(&id, &tau): (&u64, &i64)| decoded(&users, id, tau);
    let direct: Result<Vec<Row>> = seeds.iter().zip(&anchors).map(read).collect();
    assert_eq!(direct?, expected, "reader rows");
    let anchors = Some(&anchors[..]);
    for layers in [0, 1] {
        let plan = plan(layers, TMR);
        let rows = fused(&engine, "users", &seeds, anchors, plan.clone())?;
        assert_eq!(rows, expected, "fused rows, {layers} layers");
        for fused_fetch in [false, true] {
            let rows = runtime(&engine, "users", &seeds, anchors, &plan, fused_fetch)?;
            assert_eq!(rows, expected, "{layers} layers, fused {fused_fetch}");
        }
    }
    let to_users = named_plan(&relation(&engine, "orders", "users"), fanout(1, TMR));
    let rows = fused(&engine, "orders", &leaves, anchors, to_users.clone())?;
    assert_eq!(rows, expected, "fused leaves");
    let rows = runtime(&engine, "orders", &leaves, anchors, &to_users, false)?;
    assert_eq!(rows, expected, "chunked leaves");
    Ok(())
}

#[test]
fn append_reads_like_a_full_build_on_every_path() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let log = |name: &str, changes: &[Change]| history(dir.path(), name, &[("users", changes)]);
    let full = ingest_users(dir.path(), "full", LATEST)?;
    build_versions(&full, &log("full", &LOG)?)?;
    let split = ingest_users(dir.path(), "split", HISTORY_END)?;
    build_versions(&split, &log("first", &window(i64::MIN, HISTORY_END))?)?;
    unanchored(&split, "tier")??;
    append_versions(&split, &log("one", &window(HISTORY_END, FIRST_FLOOR))?)?;
    reads_agree(&split, FIRST_FLOOR)?;
    append_versions(&split, &log("two", &window(FIRST_FLOOR, LATEST))?)?;
    for index in [&full, &split] {
        reads_agree(index, LATEST)?;
        let message = assert_refused(unanchored(index, "tier")?, "an unanchored tier read");
        assert!(message.contains("column `tier`"), "{message}");
    }
    Ok(())
}

#[test]
fn append_refuses_a_change_not_after_the_cutoff() -> Result<()> {
    let fx = Fixture::new(vec![users_table("accounts"), users_table("users")])?;
    let first_users = [(1, "score", Some("2.0"), Some("1.0"), 99_500)];
    let first_accounts = [(1, "name", Some("anna"), Some("ann"), 50_000)];
    fx.build(&[("accounts", &first_accounts), ("users", &first_users)])?;
    let late_users = [
        (2, "name", Some("bob"), Some("b1"), T1 * 1000),
        (3, "name", Some("cy"), Some("c1"), 50_000),
        (4, "name", Some("di"), Some("d1"), 99_800),
    ];
    let late_accounts = [(2, "name", Some("bob"), Some("b1"), 80_000)];
    let report = fx.refused(&[("accounts", &late_accounts), ("users", &late_users)])?;
    assert_eq!(counts(&report), [(reasons::NOT_AFTER_CUTOFF, 4)]);
    let floor = detail(&report, reasons::NOT_AFTER_CUTOFF, "3");
    assert!(floor.contains("100"), "{floor}");
    let users = [
        (2, "name", Some("bob"), Some("b1"), T2 * 1000),
        (3, "name", Some("cy"), Some("c1"), 300_000),
    ];
    fx.append(&[("users", &users)])?;
    assert_eq!(history_end(&fx.index, 1, "users")?, json!(300));
    let late_users = [
        (4, "name", Some("di"), Some("d1"), 250_000),
        (2, "name", Some("b1"), Some("b2"), 300_000),
    ];
    let report = fx.refused(&[("users", &late_users)])?;
    assert_eq!(counts(&report), [(reasons::NOT_AFTER_CUTOFF, 2)]);
    let floor = detail(&report, reasons::NOT_AFTER_CUTOFF, "4");
    assert!(floor.contains("300"), "{floor}");
    let accounts = [(2, "name", Some("bob"), Some("b2"), T2 * 1000)];
    fx.append(&[("accounts", &accounts)])?;
    assert_eq!(history_end(&fx.index, 2, "users")?, json!(300));
    assert_eq!(history_end(&fx.index, 2, "accounts")?, json!(T2));
    let late_accounts = [(3, "name", Some("cy"), Some("c3"), 150_000)];
    let report = fx.refused(&[("accounts", &late_accounts)])?;
    assert_eq!(counts(&report), [(reasons::NOT_AFTER_CUTOFF, 1)]);
    let users = [(4, "name", Some("di"), Some("d3"), 301_000)];
    let accounts = [(3, "name", Some("cy"), Some("c3"), 201_000)];
    fx.append(&[("accounts", &accounts), ("users", &users)])?;
    assert_eq!(history_end(&fx.index, 3, "users")?, json!(301));
    assert_eq!(history_end(&fx.index, 3, "accounts")?, json!(201));
    let names = |table, key, taus: &[i64]| cells(&fx.index, table, key, "name", taus);
    assert_eq!(names("users", "2", &[199, 200])?, ["bob", "b1"]);
    assert_eq!(names("users", "3", &[299, 300])?, ["cy", "c1"]);
    assert_eq!(names("accounts", "2", &[T2 - 1, T2])?, ["bob", "b2"]);
    assert_eq!(names("users", "4", &[300, 301])?, ["di", "d3"]);
    Ok(())
}

#[test]
fn append_checks_old_values_against_the_state_at_the_floor() -> Result<()> {
    let fx = Fixture::built()?;
    let stale = [
        (1, "score", Some("2.0"), Some("5.0"), 150_000),
        (3, "name", None, Some("x"), 150_000),
        (4, "score", Some("4.5"), Some("5.0"), 150_000),
    ];
    let report = fx.refused(&[("users", &stale)])?;
    assert_eq!(counts(&report), [(reasons::OLD_VALUE_MISMATCH, 3)]);
    let first = [
        (1, "score", Some("1.00"), None, 150_000),
        (2, "name", Some("bob"), Some("bobby"), 150_000),
        (2, "name", Some("bobby"), Some("b2"), 160_000),
        (3, "name", Some("cy"), Some("cyd"), 150_000),
        (4, "score", None, Some("4.5"), 150_000),
    ];
    fx.append(&[("users", &first)])?;
    let broken = [
        (1, "score", Some("1.0"), Some("2.0"), 200_000),
        (2, "name", Some("bobby"), Some("x"), 200_000),
        (3, "name", Some("cy"), Some("x"), 200_000),
        (4, "score", None, Some("1.0"), 200_000),
    ];
    let report = fx.refused(&[("users", &broken)])?;
    assert_eq!(counts(&report), [(reasons::OLD_VALUE_MISMATCH, 4)]);
    for (key, newest) in [("2", "b2"), ("3", "cyd")] {
        let detail = detail(&report, reasons::OLD_VALUE_MISMATCH, key);
        assert!(detail.contains(newest), "{detail}");
    }
    let second = [
        (1, "score", None, Some("2.0"), 200_000),
        (2, "name", Some("b2"), Some("b3"), 200_000),
        (3, "name", Some("cyd"), Some("cy"), 210_000),
        (3, "name", Some("cy"), Some("cyd2"), 220_000),
        (4, "score", Some("4.50"), Some("4.0"), 200_000),
    ];
    fx.append(&[("users", &second)])?;
    let reads = [
        ("1", "score", 150, Value::Null),
        ("1", "score", 200, json!(2.0)),
        ("2", "name", 150, json!("bobby")),
        ("2", "name", 160, json!("b2")),
        ("2", "name", 200, json!("b3")),
        ("3", "name", 210, json!("cy")),
        ("3", "name", 220, json!("cyd2")),
        ("4", "score", 150, json!(4.5)),
        ("4", "score", 200, json!(4.0)),
    ];
    for (key, column, tau, want) in reads {
        let read = cells(&fx.index, "users", key, column, &[tau])?;
        assert_eq!(read, [want], "{key} {column} at {tau}");
    }
    Ok(())
}

#[test]
fn append_keeps_the_mode_a_refusals() -> Result<()> {
    let at = 4_000_000;
    let fx = gate(false, None)?;
    let renamed = [(1, "name", Some("ann"), Some("a"), at)];
    let spec = fx.spec(&[("accounts", &renamed)])?;
    fx.refuses_alike(&spec, reasons::UNKNOWN_TABLE, 1)?;
    let keys = Arc::new(Int64Array::from(vec![Some(94), None]));
    let spec = fx.raw(keys, vec![Some("name"); 2], millis(vec![at; 2]))?;
    fx.refuses_alike(&spec, reasons::NEW_ROW, 2)?;
    let fields = vec![Some("email"), None];
    let spec = fx.raw(ints(&[1, 2]), fields, millis(vec![at; 2]))?;
    fx.refuses_alike(&spec, reasons::NEW_COLUMN, 2)?;
    let times = strings(vec![Some("1970-01-01T02:00:00Z"), Some("x"), None]);
    let spec = fx.raw(ints(&[1, 2, 3]), vec![Some("name"); 3], times)?;
    fx.refuses_alike(&spec, reasons::UNPARSABLE, 2)?;
    let early = [
        (1, "name", Some("ann"), Some("a"), 1_000_000),
        (1, "score", Some("1.5"), Some("2"), 999_500),
        (2, "name", Some("bob"), Some("b"), 1_100_001),
    ];
    let spec = fx.spec(&[("users", &early)])?;
    fx.refuses_alike(&spec, reasons::NOT_AFTER_CREATE_TIME, 2)?;
    let twice = [
        (1, "name", Some("ann"), Some("a1"), at),
        (1, "name", Some("ann"), Some("a2"), at),
        (1, "score", Some("1.5"), Some("2"), at),
    ];
    let spec = fx.spec(&[("users", &twice)])?;
    fx.refuses_alike(&spec, reasons::DUPLICATE_CELL_TIME, 1)?;
    let roles = [
        ("users", "id", reasons::PRIMARY_KEY),
        ("orders", "user_id", reasons::FOREIGN_KEY),
        ("users", "signup_ts", reasons::CREATE_TIME),
    ];
    for (table, column, reason) in roles {
        let key = if table == "users" { 2 } else { 10 };
        let spec = fx.spec(&[(table, &[(key, column, Some("1"), Some("2"), at)])])?;
        fx.refuses_alike(&spec, reason, 1)?;
    }
    let stats_path = fx.index.join("ingest_stats.json");
    let oversized = json!({"users": 1});
    let stats = edit_json(&stats_path, |stats| {
        stats["stats"]["oversized_rows_counts"] = oversized
    })?;
    let spec = fx.spec(&[("users", &renamed)])?;
    fx.refuses_alike(&spec, reasons::OVERSIZED_ROWS, 1)?;
    fs::write(&stats_path, &stats)?;
    let duplicates = json!({"users:shard-00000": 1});
    edit_json(&stats_path, |stats| {
        stats["stats"]["pk_duplicate_counts"] = duplicates
    })?;
    fx.refuses_alike(&spec, reasons::DUPLICATE_PKS, 1)?;
    fs::write(&stats_path, &stats)?;
    edit_json(&fx.index.join("diskgraph_config.json"), |config| {
        config["tables"][0]["columns"][1]["name"] = json!("nickname")
    })?;
    fx.refuses_alike(&spec, reasons::COLUMN_MISMATCH, 1)?;
    let fx = gate(true, None)?;
    let spec = fx.spec(&[("users", &[(2, "closed_ts", Some("1"), Some("2"), at)])])?;
    fx.refuses_alike(&spec, reasons::END_TIME, 1)?;
    let fx = gate(false, Some("score"))?;
    let spec = fx.spec(&[("users", &[(2, "score", Some("1"), Some("2"), at)])])?;
    fx.refuses_alike(&spec, reasons::EDGE_SORT_KEY, 1)?;

    let fx = Fixture::built()?;
    let unparsable = [
        (1, "score", Some("x"), Some("1.0"), 150_000),
        (2, "score", Some("1.5"), Some("abc"), 150_000),
    ];
    let spec = fx.spec(&[("users", &unparsable)])?;
    fx.refuses_alike(&spec, reasons::UNPARSABLE, 2)?;
    let long = {
        let reader = fx.open()?;
        let users = reader.table("users").expect("users table");
        let stored = users.edges_for_node(node(&users, "4")?)?.node_data()?;
        let stored = stored.ok_or_else(|| anyhow!("node 4 stores no row"))?;
        let decoder = users.node_data_decoder().expect("rowpack rows");
        let encoder = RowPackEncoder::new(decoder.context().clone())?;
        let mut scratch = RowPackScratch::new(decoder.context());
        let mut len = |name: &str, score: Option<f64>| -> Result<usize> {
            let name = ValueRef::String(name);
            let score = score.map_or(ValueRef::Null, ValueRef::Float64);
            let values = [ValueRef::Null, name, score, ValueRef::Null];
            let mut row = Vec::new();
            encoder.encode_row_into(&values, &mut row, &mut scratch)?;
            let mut cells = Vec::new();
            decoder.row_cells(&row, &[1, 2], &mut cells)?;
            let mut spliced = Vec::new();
            decoder.splice_row(stored, &[(1, cells[0]), (2, cells[1])], &mut spliced)?;
            Ok(spliced.len())
        };
        let (guess, target) = (MAX_NODE_DATA_LEN - 64, MAX_NODE_DATA_LEN - 4);
        let long = "x".repeat(guess + target - len(&"x".repeat(guess), None)?);
        assert_eq!(len(&long, None)?, target);
        assert!(len(&long, Some(1.0))? > MAX_NODE_DATA_LEN);
        long
    };
    let lengthened = [(4, "name", Some("di"), Some(long.as_str()), 150_000)];
    fx.append(&[("users", &lengthened)])?;
    let rescored = [(4, "score", None, Some("1.0"), 160_000)];
    let report = fx.refused(&[("users", &rescored)])?;
    assert_eq!(counts(&report), [(reasons::ROW_TOO_LONG, 1)]);
    Ok(())
}

#[test]
fn append_never_writes_the_base_or_the_first_sidecar() -> Result<()> {
    let request: CutoffColStatsRequest = serde_json::from_value(json!({
        "cutoffs": [3, null],
        "dirs": ["early", "all"],
        "columns": {"accounts": {"tier": ["categorical"]}},
    }))?;
    let cutoffs = IngestOptions {
        cutoff_col_stats: Some(request),
        ..IngestOptions::default()
    };
    let cases = [
        (stats_options(), &["col_stats.json", "kumo_col_stats/"][..]),
        (cutoffs, &["col_stats/"][..]),
    ];
    let batches: [&[Change]; 2] = [
        &[
            (1, "tier", Some("gold"), Some("nickel"), 300_000),
            (3, "level", Some("2"), Some("9"), 300_000),
            (6, "tags", Some("y"), Some("y|q"), 300_000),
        ],
        &[
            (1, "tier", Some("nickel"), Some("tin"), 400_000),
            (2, "score", Some("2.0"), Some("2.5"), 400_000),
        ],
    ];
    for (options, stats) in cases {
        let fx = Fixture::with_options(vec![accounts_table("accounts")], options)?;
        fx.build(&[("accounts", &HISTORY)])?;
        let before = settled(&fx.index, u32::MAX)?;
        for prefix in stats.iter().chain(&["nodes/", "versions/"]) {
            let found = before.keys().any(|path| path.starts_with(prefix));
            assert!(found, "{prefix}");
        }
        for (count, batch) in (1..).zip(batches) {
            fx.append(&[("accounts", batch)])?;
            assert_eq!(current(&fx.index)?, count);
            let after = settled(&fx.index, u32::MAX)?;
            assert_eq!(after, before, "{stats:?} append {count}");
        }
    }
    Ok(())
}

#[test]
fn append_keeps_one_listed_generation() -> Result<()> {
    let fx = Fixture::built()?;
    for (count, (old, new)) in (1..).zip([("bob", "b1"), ("b1", "b2"), ("b2", "b3")]) {
        fx.rename(old, new, 100_000 + 100_000 * i64::from(count))?;
        assert_listed(&fx.index, count)?;
    }
    assert_eq!(generations(&fx.index)?, [2, 3]);
    Ok(())
}

#[test]
fn append_recovers_from_each_crash_point() -> Result<()> {
    let fx = Fixture::built()?;
    let newest = || cells(&fx.index, "users", "2", "name", &[i64::MAX]);
    fx.rename("bob", "b1", 150_000)?;
    let staging = fx.index.join(".versions-append-crashed");
    let staged_shard = staging.join("users").join("shard-00000");
    fs::create_dir_all(&staged_shard)?;
    fs::write(staging.join("manifest.json"), b"{}")?;
    fs::write(staged_shard.join("versions.bin"), b"\x01")?;
    verify_snapshot_integrity(&fx.index)?;
    assert_eq!(newest()?, ["b1"]);
    let listed_first = fs::read(fx.index.join(MANIFEST_FILENAME))?;
    fx.rename("b1", "b2", 250_000)?;
    assert!(!staging.exists());
    assert_listed(&fx.index, 2)?;
    fs::write(fx.index.join(MANIFEST_FILENAME), listed_first)?;
    verify_snapshot_integrity(&fx.index)?;
    assert_eq!(newest()?, ["b2"]);
    fx.rename("b2", "b3", 350_000)?;
    assert_listed(&fx.index, 3)?;
    assert_eq!(generations(&fx.index)?, [2, 3]);
    let old = generation_dir(&fx.index, 2);
    fs::remove_file(old.join("manifest.json"))?;
    let shard_file = files(&old.join("users"))?.into_keys().next();
    let shard_file = shard_file.ok_or_else(|| anyhow!("generation 2 has no users files"))?;
    fs::remove_file(old.join("users").join(shard_file))?;
    verify_snapshot_integrity(&fx.index)?;
    assert_eq!(newest()?, ["b3"]);
    fx.rename("b3", "b4", 450_000)?;
    assert_listed(&fx.index, 4)?;
    assert_eq!(generations(&fx.index)?, [3, 4]);
    let names = cells(&fx.index, "users", "2", "name", &[149, 150, 250, 350, 450])?;
    assert_eq!(names, ["bob", "b1", "b2", "b3", "b4"]);
    Ok(())
}

#[test]
fn build_versions_refuses_an_index_with_a_generation() -> Result<()> {
    let fx = Fixture::built()?;
    fx.rename("bob", "b1", 150_000)?;
    let before = settled(&fx.index, 0)?;
    assert!(fx.build(&[("users", &FIRST)]).is_err());
    assert_eq!(settled(&fx.index, 0)?, before);
    assert_eq!(cells(&fx.index, "users", "2", "name", &[i64::MAX])?, ["b1"]);
    Ok(())
}

#[test]
fn append_needs_a_first_sidecar_with_history_end() -> Result<()> {
    let fx = Fixture::users()?;
    let refused = |needs: &str| -> Result<()> {
        let before = settled(&fx.index, 0)?;
        let error = fx.rename("bob", "b1", 150_000).expect_err("the append ran");
        let message = format!("{error:#}");
        assert!(message.contains(needs), "{message}");
        assert_eq!(settled(&fx.index, 0)?, before);
        Ok(())
    };
    refused("run build_versions first")?;
    assert!(!fx.index.join("versions").exists());
    fx.build(&[("users", &FIRST)])?;
    let first = fx.index.join("versions").join("manifest.json");
    edit_json(&first, |manifest| {
        let users = manifest["tables"]["users"].as_object_mut();
        users.expect("a users entry").remove("history_end");
    })?;
    refused("but no history_end")
}

#[test]
fn append_refuses_a_table_without_a_first_entry() -> Result<()> {
    let fx = Fixture::new(Vec::from(["accounts", "staff", "users"].map(users_table)))?;
    fx.build(&[("staff", &[]), ("users", &FIRST)])?;
    let renamed = [(1, "name", Some("ann"), Some("a1"), 150_000)];
    let report = fx.refused(&[("accounts", &renamed), ("users", &renamed)])?;
    assert_eq!(counts(&report), [(reasons::NEW_HISTORY_TABLE, 1)]);
    let samples = &report.refusals[reasons::NEW_HISTORY_TABLE].samples;
    assert_eq!(samples[0].table, "accounts");
    fx.append(&[("staff", &renamed)])?;
    {
        let reader = fx.open()?;
        let staff = reader.table("staff").expect("staff table");
        assert_eq!(staff.changed_columns(), ["name"]);
    }
    let names = cells(&fx.index, "staff", "1", "name", &[149, 150])?;
    assert_eq!(names, ["ann", "a1"]);
    Ok(())
}

#[test]
fn append_drops_no_op_ticks_and_counts_their_values() -> Result<()> {
    let fx = Fixture::new(vec![accounts_table("accounts")])?;
    let first = [(3, "tier", Some("zinc"), Some("silver"), T1 * 1000)];
    fx.build(&[("accounts", &first)])?;
    let tiers = [
        (1, "tier", Some("gold"), Some("gold"), 150_000),
        (2, "tier", Some("gold"), Some("copper"), 150_000),
    ];
    let report = fx.append(&[("accounts", &tiers)])?;
    let tables = serde_json::to_value(&report.tables)?;
    assert_eq!(tables, json!({"accounts": {"changes": 2, "nodes": 2}}));
    let versions = |key: &str| -> Result<(i64, i64)> {
        let reader = fx.open()?;
        let accounts = reader.table("accounts").expect("accounts table");
        let at = |tau| version_at(&accounts, key, tau);
        Ok((at(i64::MIN)?, at(i64::MAX)?))
    };
    assert_eq!(versions("1")?, (0, 0));
    assert_eq!(versions("2")?, (0, -1));
    let read = cells(&fx.index, "accounts", "2", "tier", &[149, 150])?;
    assert_eq!(read, ["gold", "copper"]);
    let counted = json!([["copper", 1], ["gold", 1]]);
    let generation = |number| -> Result<Value> {
        let vocab = read_json(&generation_dir(&fx.index, number).join("vocab.json"))?;
        Ok(vocab["accounts"]["tier"]["counts"].clone())
    };
    assert_eq!(generation(1)?, counted);
    let merged = serde_json::to_value(read_history_vocab(&fx.index)?)?;
    let union = json!([["copper", 1], ["gold", 1], ["zinc", 1]]);
    assert_eq!(merged["accounts"]["tier"]["counts"], union);
    let same = [(1, "tier", Some("gold"), Some("gold"), 170_000)];
    fx.append(&[("accounts", &same)])?;
    assert_eq!(current(&fx.index)?, 2);
    assert_eq!(generation(2)?, counted);
    assert_eq!(history_end(&fx.index, 2, "accounts")?, json!(170));
    assert_eq!(versions("1")?, (0, 0));
    assert_eq!(versions("2")?, (0, -1));
    let late = [(2, "tier", Some("copper"), Some("silver"), 160_000)];
    let report = fx.refused(&[("accounts", &late)])?;
    assert_eq!(counts(&report), [(reasons::NOT_AFTER_CUTOFF, 1)]);
    let before = settled(&fx.index, 2)?;
    fx.append(&[("accounts", &[])])?;
    assert_eq!(current(&fx.index)?, 2);
    assert_eq!(settled(&fx.index, 2)?, before);
    Ok(())
}

#[test]
fn an_open_reader_keeps_its_generation() -> Result<()> {
    let fx = Fixture::built()?;
    fx.rename("bob", "b1", 150_000)?;
    let first = fx.open()?;
    fx.rename("b1", "b2", 250_000)?;
    let second = fx.open()?;
    fx.rename("b2", "b3", 350_000)?;
    let third = fx.open()?;
    let readers = [
        (first, ["b1", "b1", "b1"]),
        (second, ["b1", "b2", "b2"]),
        (third, ["b1", "b2", "b3"]),
    ];
    for (count, (reader, names)) in (1..).zip(readers) {
        let users = reader.table("users").expect("users table");
        let two = node(&users, "2")?;
        for (tau, name) in [150, 250, i64::MAX].into_iter().zip(names) {
            let row = row_at(&users, two, tau)?;
            assert_eq!(row["name"], name, "reader {count} at {tau}");
        }
    }
    Ok(())
}

#[test]
fn an_extension_opens_only_on_its_generation() -> Result<()> {
    let fx = Fixture::built()?;
    fx.rename("bob", "b1", 150_000)?;
    let seeds = fx.dir.path().join("seeds.parquet");
    let times: ArrayRef = Arc::new(TimestampSecondArray::from(vec![200, 200]));
    let columns = vec![("ENTITY1", ints(&[1, 2])), ("TIMESTAMP", times)];
    write_parquet(&seeds, columns)?;
    let stage = StageSpec {
        stage_table_name: "train_seeds".to_string(),
        parquet_paths: vec![seeds.clone()],
    };
    let resolve = ResolveSpec {
        src_col: "ENTITY1".to_string(),
        dst_table: "users".to_string(),
        kind: ResolveKind::Scalar,
        node_id_col: "entity_node_id".to_string(),
    };
    ingest_stage_extension_with_resolution(
        "tt_seeds",
        &fx.index.join("train_tables").join("tt"),
        &fx.index,
        &[stage],
        infer_stage_columns(&seeds)?,
        Vec::new(),
        &[resolve],
        Some(1),
        false,
        false,
    )?;
    GraphIndexReader::open_with_tt(&fx.index, "tt")?;
    fx.rename("b1", "b2", 250_000)?;
    let error = GraphIndexReader::open_with_tt(&fx.index, "tt").err();
    let message = format!("{:#}", error.expect("the extension opened on generation 2"));
    assert!(message.contains("versions generation"), "{message}");
    Ok(())
}
