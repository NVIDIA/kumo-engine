// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{
    ArrayRef, Float64Array, Int64Array, ListArray, RecordBatch, StringArray, TimestampSecondArray,
};
use diskgraph_core::dataset::DatasetId;
use diskgraph_core::sampling::{
    AbsentKeyPolicy, BatchSamplingRequest, FanoutSpec, LayerSpec, NegativeSamplingSpec,
    SamplingFlags, SamplingMode, SamplingPlan,
};
use diskgraph_core::time::TimeUnit;
use diskgraph_engine::engine::{DiskGraphEngine, NodeRangeSeed};
use diskgraph_engine::errors::EngineError;
use diskgraph_engine::output::{InMemoryOutput, SamplingBatch, TaskBag};
use diskgraph_engine::state::SamplingState;
use diskgraph_index::graph::GraphIndexReader;
use diskgraph_index::versions::{
    write_versions, EntryBatch, ShardVersionsInput, TableVersionsInput,
};
use diskgraph_ingest::versions::{build_versions, HistorySpec};
use diskgraph_ingest::{ingest, Dest, IngestOptions, ResolveColumnSpec, ResolveKind};
use diskgraph_rowpack::{RowPackEncoder, RowPackScratch, ValueRef};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const T1: i64 = 1_700_000_000;
const T2: i64 = 1_800_000_000;
const V1: (&str, f64) = ("restricted", 9.5);
const V2: (&str, f64) = ("closed", 7.25);
const TMR: SamplingMode = SamplingMode::TemporalMostRecent;

type Row = (i64, String, f64);

fn write_parquet(path: &Path, columns: Vec<(&str, ArrayRef)>) -> Result<()> {
    let batch = RecordBatch::try_from_iter(columns)?;
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(fs::File::create(path)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn open(index: &Path) -> Result<GraphIndexReader> {
    GraphIndexReader::open(&index.join("index_metadata.json"), index)
}

fn write_tables(dir: &Path, latest: &[i64]) -> Result<()> {
    let ids: Vec<i64> = (1..=6).collect();
    let names = ["ann", "bob", "cy", "dee", "eve", "fay"];
    let users = ids
        .iter()
        .zip(names)
        .map(|(&id, name)| (id, name, id as f64));
    write_rows(&dir.join("users.parquet"), users, latest)?;
    let items = [(21, "pen", 0.5), (22, "cup", 1.5)];
    write_rows(&dir.join("items.parquet"), items, latest)?;
    let order_ids = Int64Array::from_iter_values(ids.iter().map(|id| id + 10));
    let item_ids = Int64Array::from_iter_values(ids.iter().map(|id| 21 + id % 2));
    write_parquet(
        &dir.join("orders.parquet"),
        vec![
            ("id", Arc::new(order_ids) as ArrayRef),
            ("user_id", Arc::new(Int64Array::from(ids))),
            ("item_id", Arc::new(item_ids)),
        ],
    )
}

fn write_rows(
    path: &Path,
    rows: impl IntoIterator<Item = (i64, &'static str, f64)>,
    latest: &[i64],
) -> Result<()> {
    let row = |(id, name, score): (i64, &'static str, f64)| match latest.contains(&id) {
        true => (id, V2.0, V2.1),
        false => (id, name, score),
    };
    let rows: Vec<_> = rows.into_iter().map(row).collect();
    let ids = Int64Array::from_iter_values(rows.iter().map(|row| row.0));
    let names = StringArray::from_iter_values(rows.iter().map(|row| row.1));
    let scores = Float64Array::from_iter_values(rows.iter().map(|row| row.2));
    write_parquet(
        path,
        vec![
            ("id", Arc::new(ids) as ArrayRef),
            ("name", Arc::new(names)),
            ("score", Arc::new(scores)),
        ],
    )
}

fn stored_rows(reader: &GraphIndexReader) -> Result<Vec<(&'static str, u64, Row)>> {
    let mut rows = Vec::new();
    for name in ["users", "items"] {
        let table = reader.table(name).unwrap();
        let decoder = table.node_data_decoder().unwrap();
        for offset in 0..table.node_count() {
            let node = table.node_id_from_offset(offset).unwrap();
            let data = table.edges_for_node(node)?.node_data()?.unwrap();
            let row = decoder.decode_json(decoder.row_or_null(data))?;
            let row = (
                row["id"].as_i64().unwrap(),
                row["name"].as_str().unwrap().to_string(),
                row["score"].as_f64().unwrap(),
            );
            rows.push((name, node, row));
        }
    }
    Ok(rows)
}

struct Fixture {
    _dir: tempfile::TempDir,
    index: PathBuf,
    user: u64,
    other_user: u64,
    order: u64,
    other_order: u64,
    item: u64,
    bases: Vec<(&'static str, u64, Row)>,
}

impl Fixture {
    fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let users = dir.path().join("users.parquet");
        let orders = dir.path().join("orders.parquet");
        let items = dir.path().join("items.parquet");
        write_tables(dir.path(), &[])?;
        let columns = json!([
            {"name": "id", "ingested_dtype": "int64"},
            {"name": "name", "ingested_dtype": "string"},
            {"name": "score", "ingested_dtype": "float64"}
        ]);
        let config = json!({
            "dataset_name": "versions_sampler",
            "num_shards": 8,
            "tables": [
                {
                    "name": "users",
                    "source": {"type": "parquet", "paths": [users]},
                    "primary_key": "id",
                    "columns": columns
                },
                {
                    "name": "orders",
                    "source": {"type": "parquet", "paths": [orders]},
                    "primary_key": "id",
                    "columns": [
                        {"name": "id", "ingested_dtype": "int64"},
                        {"name": "user_id", "ingested_dtype": "int64"},
                        {"name": "item_id", "ingested_dtype": "int64"}
                    ],
                    "fkeys": [
                        {"src_column": "user_id", "dst_table": "users"},
                        {"src_column": "item_id", "dst_table": "items"}
                    ]
                },
                {
                    "name": "items",
                    "source": {"type": "parquet", "paths": [items]},
                    "primary_key": "id",
                    "columns": columns
                }
            ]
        });
        let config_path = dir.path().join("config.json");
        fs::write(&config_path, serde_json::to_vec(&config)?)?;
        let ingest_into = |name: &str| -> Result<PathBuf> {
            let index = dir.path().join(name);
            let options = IngestOptions::default();
            ingest(&config_path, index.to_str().unwrap(), Dest::Local, options)?;
            Ok(index)
        };
        let reader = open(&ingest_into("first")?)?;
        let users = reader.table("users").unwrap();
        let mut empty_before = false;
        let mut user = None;
        for shard in 0..users.shard_count() {
            let (min_id, max_id) = users.shard_id_range(shard).unwrap();
            if min_id > max_id {
                empty_before = true;
            } else if empty_before && user.is_none() {
                user = Some(max_id);
            }
        }
        let user = user.expect("the users table needs an empty shard before a non-empty one");
        let bases = stored_rows(&reader)?;
        let id_of = |node: u64| {
            let found = bases.iter().find(|(t, n, _)| *t == "users" && *n == node);
            found.unwrap().2 .0
        };
        let other_user = bases
            .iter()
            .find(|(table, node, _)| *table == "users" && *node != user);
        let other_user = other_user.unwrap().1;
        let orders = reader.table("orders").unwrap();
        let order_of = |node: u64| -> Result<u64> {
            let key = orders.parse_pk_key(&(id_of(node) + 10).to_string())?;
            Ok(orders.node_id_from_pk(&key)?.unwrap())
        };
        let order = order_of(user)?;
        let other_order = order_of(other_user)?;
        let item_id = 21 + id_of(user) % 2;
        let item = bases
            .iter()
            .find(|(table, _, row)| *table == "items" && row.0 == item_id);
        let item = item.unwrap().1;
        write_tables(dir.path(), &[id_of(user), item_id])?;
        let index = ingest_into("index")?;
        let fx = Self {
            _dir: dir,
            index,
            user,
            other_user,
            order,
            other_order,
            item,
            bases,
        };
        let latest = |&(table, node, _): &(&'static str, u64, Row)| {
            (table, node, fx.at(table, node, i64::MAX))
        };
        let latest: Vec<_> = fx.bases.iter().map(latest).collect();
        assert_eq!(stored_rows(&open(&fx.index)?)?, latest);
        Ok(fx)
    }

    fn base(&self, node: u64) -> Row {
        self.base_of("users", node)
    }

    fn base_of(&self, table: &str, node: u64) -> Row {
        let found = self
            .bases
            .iter()
            .find(|(t, n, _)| *t == table && *n == node);
        found.unwrap().2.clone()
    }

    fn version(&self, (name, score): (&str, f64)) -> Row {
        (self.base(self.user).0, name.to_string(), score)
    }

    fn at(&self, table: &str, node: u64, tau: i64) -> Row {
        let (id, name, score) = self.base_of(table, node);
        let changed = [("users", self.user), ("items", self.item)].contains(&(table, node));
        let versions = [(T2, V2), (T1, V1)];
        match versions.into_iter().find(|(t, _)| changed && tau >= *t) {
            Some((_, (name, score))) => (id, name.to_string(), score),
            None => (id, name, score),
        }
    }

    fn users(&self) -> Vec<u64> {
        let users = self.bases.iter().filter(|(table, _, _)| *table == "users");
        users.map(|(_, node, _)| *node).collect()
    }

    fn add_versions(&self) -> Result<()> {
        self.add_versions_at([T1, T2], &[("users", self.user), ("items", self.item)])
    }

    fn add_versions_at(&self, times: [i64; 2], nodes: &[(&str, u64)]) -> Result<()> {
        let reader = open(&self.index)?;
        let mut tables = BTreeMap::new();
        for &(name, node) in nodes {
            let table = reader.table(name).unwrap();
            let decoder = table.node_data_decoder().unwrap();
            let (id, base_name, base_score) = self.base_of(name, node);
            let encoder = RowPackEncoder::new(decoder.context().clone())?;
            let mut scratch = RowPackScratch::new(decoder.context());
            let mut rows = Vec::new();
            for (value, score) in [(base_name.as_str(), base_score), V1] {
                let values = [
                    ValueRef::Int64(id),
                    ValueRef::String(value),
                    ValueRef::Float64(score),
                ];
                let mut row = Vec::new();
                encoder.encode_row_into(&values, &mut row, &mut scratch)?;
                rows.push(row);
            }
            let mut cells = [Vec::new(), Vec::new()];
            for (cells, row) in cells.iter_mut().zip(&rows) {
                decoder.row_cells(row, &[1, 2], cells)?;
            }
            let names = [(0, cells[0][0]), (1, cells[1][0])];
            let scores = [(0, cells[0][1]), (1, cells[1][1])];
            let (shard, local) = table.shard_for_node(node).unwrap();
            let mut batch = EntryBatch::default();
            batch.push(decoder, local, &times, &[(1, &names[..]), (2, &scores[..])])?;
            let (min_id, max_id) = table.shard_id_range(shard).unwrap();
            let versions = TableVersionsInput {
                changed_columns: vec!["name".to_string(), "score".to_string()],
                shards: vec![ShardVersionsInput {
                    shard,
                    nodes: max_id - min_id + 1,
                    batches: vec![batch],
                }],
            };
            tables.insert(name.to_string(), versions);
        }
        let build_id = reader.metadata().index_build_id.clone().unwrap();
        let clock = reader.metadata().timestamp_unit;
        drop(reader);
        write_versions(&self.index, &build_id, clock, json!({}), &tables, b"{}")?;
        Ok(())
    }

    fn engine(&self, threads: usize) -> Result<(Arc<GraphIndexReader>, DiskGraphEngine)> {
        let reader = Arc::new(open(&self.index)?);
        let engine = DiskGraphEngine::from_reader(reader.clone(), Some(7), Some(threads))?;
        Ok((reader, engine))
    }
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

fn spec(fanout: u32, mode: SamplingMode) -> FanoutSpec {
    FanoutSpec {
        fanout,
        mode,
        absent_key_policy: AbsentKeyPolicy::UniformFallback,
    }
}

fn plan(layers: usize, mode: SamplingMode) -> SamplingPlan {
    SamplingPlan {
        layers: (0..layers)
            .map(|_| LayerSpec {
                fanouts: HashMap::new(),
                default_fanout: Some(spec(4, mode.clone())),
            })
            .collect(),
    }
}

fn named_plan(relation: &str, fanout: FanoutSpec) -> SamplingPlan {
    SamplingPlan {
        layers: vec![LayerSpec {
            fanouts: HashMap::from([(relation.to_string(), fanout)]),
            default_fanout: None,
        }],
    }
}

fn relation(engine: &DiskGraphEngine, src: &str, dst: &str) -> String {
    let relations = engine.get_type_name_mapping().edge_relations;
    let found = relations
        .into_iter()
        .find(|relation| relation.src_type == src && relation.dst_type == dst);
    found.unwrap().name
}

fn build_history(
    index: &Path,
    table: &str,
    key: i64,
    changes: &[(&str, &str, &str, i64)],
) -> Result<()> {
    let path = index.with_file_name("audit.parquet");
    write_parquet(
        &path,
        vec![
            (
                "key",
                Arc::new(Int64Array::from(vec![key; changes.len()])) as ArrayRef,
            ),
            (
                "column_name",
                Arc::new(StringArray::from_iter_values(changes.iter().map(|c| c.0))),
            ),
            (
                "old_value",
                Arc::new(StringArray::from_iter_values(changes.iter().map(|c| c.1))),
            ),
            (
                "new_value",
                Arc::new(StringArray::from_iter_values(changes.iter().map(|c| c.2))),
            ),
            (
                "changed_at",
                Arc::new(TimestampSecondArray::from_iter_values(
                    changes.iter().map(|c| c.3),
                )),
            ),
        ],
    )?;
    let audit_log = json!({
        "paths": [path],
        "key": "key",
        "column": "column_name",
        "old_value": "old_value",
        "new_value": "new_value",
        "changed_at": "changed_at",
    });
    let history = json!({"tables": {table: {"audit_log": audit_log}}});
    build_versions(index, &HistorySpec::from_json(&history.to_string())?)?;
    Ok(())
}

fn rows(batches: &[RecordBatch]) -> Vec<Row> {
    let mut rows = Vec::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int64Type>();
        let names = batch.column_by_name("name").unwrap().as_string::<i32>();
        let scores = batch.column_by_name("score").unwrap();
        let scores = scores.as_primitive::<Float64Type>();
        for i in 0..batch.num_rows() {
            rows.push((ids.value(i), names.value(i).to_string(), scores.value(i)));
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
    fused: bool,
) -> BatchSamplingRequest {
    let anchors = anchors.map(|anchors| HashMap::from([(root.to_string(), anchors.to_vec())]));
    BatchSamplingRequest {
        dataset_id: DatasetId::nil(),
        seed_nodes: HashMap::from([(root.to_string(), seeds.to_vec())]),
        seed_timestamps: anchors,
        seed_timestamp_unit: engine.timestamp_unit,
        plan,
        flags: flags(fused),
    }
}

fn run(
    engine: &DiskGraphEngine,
    request: &BatchSamplingRequest,
) -> Result<(SamplingState, InMemoryOutput), EngineError> {
    let mut state = SamplingState::default();
    let mut output = InMemoryOutput::new();
    engine.sample(request, &mut state, &mut output)?;
    Ok((state, output))
}

fn sample(
    engine: &DiskGraphEngine,
    request: &BatchSamplingRequest,
    table: &str,
) -> Result<Vec<Row>, EngineError> {
    let (state, output) = run(engine, request)?;
    let type_id = engine.node_type_to_id[table];
    let batches: Vec<RecordBatch> = output
        .fused_batches
        .into_iter()
        .filter(|(id, _)| *id == type_id)
        .map(|(_, batch)| batch)
        .collect();
    let seeds = state.type_states[&type_id]
        .nodes
        .iter()
        .map(|node| (node.seed_type_id, node.seed_index))
        .collect();
    Ok(by_seed(seeds, rows(&batches)))
}

fn fused(
    engine: &DiskGraphEngine,
    root: &str,
    seeds: &[u64],
    anchors: Option<&[i64]>,
    plan: SamplingPlan,
) -> Result<Vec<Row>, EngineError> {
    let request = request(engine, root, seeds, anchors, plan, true);
    sample(engine, &request, "users")
}

fn rows_by_seed(batch: &SamplingBatch, table: &str) -> (Vec<Row>, usize) {
    let seeds = batch.graphs["main"].batch_dict[table].clone();
    let bank = &batch.raw_features[table];
    (by_seed(seeds, rows(&bank.batches)), bank.batches.len())
}

fn runtime(
    engine: &DiskGraphEngine,
    root: &str,
    seeds: &[u64],
    anchors: Option<&[i64]>,
    plan: &SamplingPlan,
    fused_fetch: bool,
) -> Result<(Vec<Row>, usize), EngineError> {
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
    Ok(rows_by_seed(&batch, "users"))
}

fn node_range(
    reader: &GraphIndexReader,
    engine: &DiskGraphEngine,
    seeds: &[u64],
    seed_time: i64,
) -> Result<Vec<Row>, EngineError> {
    let batch = engine.sample_runtime_batch(
        reader,
        "users",
        seeds,
        DatasetId::nil(),
        &plan(1, TMR),
        &flags(false),
        None,
        None,
        None,
        true,
        Some(NodeRangeSeed {
            rhs_node_type: "users",
            seed_time,
        }),
        None,
        None,
    )?;
    Ok(rows_by_seed(&batch, "users").0)
}

fn assert_refused<T: std::fmt::Debug>(result: Result<T, EngineError>, case: &str) -> String {
    match result {
        Err(EngineError::InvalidRequest(message)) => message,
        other => panic!("{case}: expected InvalidRequest, got {other:?}"),
    }
}

#[test]
fn uniform_plan_refused_into_versioned_table() -> Result<()> {
    let fx = Fixture::new()?;
    let (_, before) = fx.engine(1)?;
    fx.add_versions()?;
    let (_, after) = fx.engine(1)?;
    let to_users = relation(&after, "orders", "users");
    let to_orders = relation(&after, "users", "orders");
    let anchors = Some(&[T1][..]);
    let users = [fx.user];
    for mode in [SamplingMode::Uniform, SamplingMode::DeterministicUniform] {
        let mut later_layer = named_plan(&to_users, spec(1, TMR));
        later_layer.layers.extend(plan(1, mode.clone()).layers);
        let mut beside_named = named_plan(&to_users, spec(1, TMR));
        beside_named.layers[0].default_fanout = Some(spec(2, mode.clone()));
        for plan in [
            named_plan("no_such_relation", spec(2, mode.clone())),
            named_plan(&to_orders, spec(2, mode.clone())),
        ] {
            for fused_fetch in [true, false] {
                let versioned =
                    request(&after, "users", &users, anchors, plan.clone(), fused_fetch);
                run(&after, &versioned)?;
                runtime(&after, "users", &users, anchors, &plan, fused_fetch)?;
            }
        }
        let plans = [
            ("named", named_plan(&to_users, spec(2, mode.clone()))),
            ("default", plan(1, mode.clone())),
            ("zero fanout", named_plan(&to_users, spec(0, mode.clone()))),
            ("later layer", later_layer),
            ("default beside a named spec", beside_named),
        ];
        for (name, plan) in plans {
            for fused_fetch in [true, false] {
                let case = format!("{mode:?} {name} fused={fused_fetch}");
                let seeds = [fx.order];
                let unversioned = request(
                    &before,
                    "orders",
                    &seeds,
                    anchors,
                    plan.clone(),
                    fused_fetch,
                );
                run(&before, &unversioned).unwrap();
                let versioned =
                    request(&after, "orders", &seeds, anchors, plan.clone(), fused_fetch);
                assert_refused(run(&after, &versioned).map(|_| ()), &case);
                let result = runtime(&after, "orders", &seeds, anchors, &plan, fused_fetch);
                assert_refused(result, &format!("{case}, runtime"));
            }
        }
    }
    let uniform = named_plan(&to_users, spec(2, SamplingMode::Uniform));
    let named = request(&after, "orders", &[fx.order], anchors, uniform, true);
    let message = assert_refused(run(&after, &named).map(|_| ()), "named");
    let into_users = format!("relation `{to_users}` into versioned node type `users`");
    assert!(message.contains(&into_users), "{message}");
    Ok(())
}

#[test]
fn fetch_features_refuses_only_changed_columns() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions_at([T1, T2], &[("users", fx.user)])?;
    let (_, engine) = fx.engine(1)?;
    let users = engine.node_type_to_id["users"];
    let ids = [fx.user, fx.other_user];
    let mut output = InMemoryOutput::new();
    for (names, column) in [
        (vec![], "column `name`"),
        (vec!["id".into(), "score".into()], "column `score`"),
    ] {
        let result = engine.fetch_features_for_type(users, &ids, &names, &mut output);
        let message = assert_refused(result, &format!("users {names:?}"));
        assert!(message.contains(column), "{message}");
    }

    engine.fetch_features_for_type(users, &ids, &["id".to_string()], &mut output)?;
    let orders = engine.node_type_to_id["orders"];
    engine.fetch_features_for_type(orders, &[fx.order, fx.other_order], &[], &mut output)?;
    let items = engine.node_type_to_id["items"];
    engine.fetch_features_for_type(items, &[fx.item], &["name".to_string()], &mut output)?;
    let column = |batch: usize, name: &str| {
        let values = output.feature_batches[batch].column_by_name(name).unwrap();
        values.as_primitive::<Int64Type>().values().to_vec()
    };
    let keys = [fx.base(fx.user).0, fx.base(fx.other_user).0];
    assert_eq!([column(0, "id"), column(1, "user_id")], [keys, keys]);
    Ok(())
}

#[test]
fn fetch_features_at_time_resolves_pit_versions() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions_at([T1, T2], &[("users", fx.user)])?;
    let (_, engine) = fx.engine(1)?;
    let users = engine.node_type_to_id["users"];
    let ids = [fx.user, fx.other_user];
    let names = vec!["name".to_string(), "score".to_string()];

    // Unanchored call still fails closed on changed columns.
    let mut unanchored = InMemoryOutput::new();
    assert_refused(
        engine.fetch_features_for_type_at_time(users, &ids, None, &names, &mut unanchored),
        "unanchored users",
    );

    let read_at = |tau: i64| -> Result<(Vec<String>, Vec<f64>)> {
        let mut output = InMemoryOutput::new();
        engine.fetch_features_for_type_at_time(users, &ids, Some(tau), &names, &mut output)?;
        let batch = &output.feature_batches[0];
        let got_names: Vec<String> = (0..batch.num_rows())
            .map(|r| {
                batch
                    .column_by_name("name")
                    .unwrap()
                    .as_string::<i32>()
                    .value(r)
                    .to_string()
            })
            .collect();
        let got_scores: Vec<f64> = batch
            .column_by_name("score")
            .unwrap()
            .as_primitive::<arrow_array::types::Float64Type>()
            .values()
            .to_vec();
        Ok((got_names, got_scores))
    };

    let other_base = fx.base(fx.other_user);
    for tau in [T1 - 1, T1, T2] {
        let (got_names, got_scores) = read_at(tau)?;
        let expected_user = fx.at("users", fx.user, tau);
        assert_eq!(got_names[0], expected_user.1);
        assert_eq!(got_scores[0], expected_user.2);
        assert_eq!(got_names[1], other_base.1);
        assert_eq!(got_scores[1], other_base.2);
    }
    Ok(())
}

#[test]
fn legacy_load_refuses_versioned_index() -> Result<()> {
    let fx = Fixture::new()?;
    assert!(DiskGraphEngine::load(&fx.index, None, Some(1)).is_ok());
    fx.add_versions()?;
    let result = DiskGraphEngine::load(&fx.index, None, Some(1)).map(|_| ());
    assert_refused(result, "load");
    Ok(())
}

#[test]
fn fused_seed_rows_follow_each_anchor() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions()?;
    let (reader, engine) = fx.engine(1)?;
    let users = engine.node_type_to_id["users"];
    let position = engine.find_shard(&engine.readers[users], fx.user)?;
    let (shard, _) = reader
        .table("users")
        .unwrap()
        .shard_for_node(fx.user)
        .unwrap();
    assert!(
        position < shard,
        "an empty shard comes before shard {shard}"
    );
    let sidecars: Vec<usize> = engine.node_versions[users]
        .iter()
        .enumerate()
        .filter_map(|(position, sidecar)| sidecar.as_ref().map(|_| position))
        .collect();
    assert_eq!(
        engine.node_versions[users].len(),
        engine.readers[users].len()
    );
    assert_eq!(sidecars, [position]);
    assert!(engine.node_versions[engine.node_type_to_id["orders"]].is_empty());
    let expected = [fx.base(fx.user), fx.version(V1), fx.version(V2)];
    let seeds = [fx.user; 3];
    for layers in [0, 1] {
        for anchors in [[T1 - 1, T1, T2], [i64::MIN, T2 - 1, i64::MAX]] {
            let rows = fused(
                &engine,
                "users",
                &seeds,
                Some(&anchors[..]),
                plan(layers, TMR),
            )?;
            assert_eq!(rows, expected, "{layers} layers, anchors {anchors:?}");
        }
    }
    let all = fx.users();
    let anchors = vec![T2; all.len()];
    let rows = fused(&engine, "users", &all, Some(&anchors[..]), plan(1, TMR))?;
    let expected: Vec<Row> = all.iter().map(|node| fx.at("users", *node, T2)).collect();
    assert_eq!(rows, expected);
    Ok(())
}

#[test]
fn anchors_in_a_finer_unit_round_down() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions_at([-1, T2], &[("users", fx.user), ("items", fx.item)])?;
    let (_, engine) = fx.engine(1)?;
    assert_eq!(engine.timestamp_unit, TimeUnit::Seconds);
    let anchors = [-1_500, -1_000, -1, T2 * 1_000 - 1, T2 * 1_000];
    let seeds = [fx.user; 5];
    let mut request = request(
        &engine,
        "users",
        &seeds,
        Some(&anchors[..]),
        plan(1, TMR),
        true,
    );
    request.seed_timestamp_unit = TimeUnit::Milliseconds;
    let (v1, v2) = (fx.version(V1), fx.version(V2));
    let expected = [fx.base(fx.user), v1.clone(), v1.clone(), v1, v2];
    assert_eq!(sample(&engine, &request, "users")?, expected);
    Ok(())
}

#[test]
fn fused_rows_follow_root_seed_across_seed_types() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions()?;
    let (_, engine) = fx.engine(1)?;
    let one_hop = named_plan(&relation(&engine, "orders", "users"), spec(1, TMR));
    let mut two_hops = one_hop.clone();
    two_hops.layers.extend(plan(1, TMR).layers);
    let orders = [fx.order, fx.other_order, fx.order];
    let anchors = [T1, T1 - 1, T2];
    let (v1, v2) = (fx.version(V1), fx.version(V2));
    let expected = [v1, fx.base(fx.other_user), v2.clone(), v2];
    for hops in [one_hop, two_hops] {
        let mut request = request(&engine, "orders", &orders, Some(&anchors[..]), hops, true);
        let users = HashMap::from([("users".to_string(), vec![fx.user])]);
        request.seed_nodes.extend(users);
        let timestamps = request.seed_timestamps.as_mut().unwrap();
        timestamps.insert("users".to_string(), vec![T2]);
        assert_eq!(sample(&engine, &request, "users")?, expected);
    }
    Ok(())
}

#[test]
fn hop_two_rows_use_root_anchor() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions()?;
    let (_, engine) = fx.engine(1)?;
    let mut hops = named_plan(&relation(&engine, "items", "orders"), spec(4, TMR));
    let to_users = named_plan(&relation(&engine, "orders", "users"), spec(1, TMR));
    hops.layers.extend(to_users.layers);
    let seeds = [fx.item; 2];
    let anchors = [T1 - 1, T2];
    let parity = fx.base(fx.user).0 % 2;
    let mut reached = fx.users();
    reached.retain(|node| fx.base(*node).0 % 2 == parity);
    reached.sort_by_key(|node| fx.base(*node).0);
    assert_eq!(reached.len(), 3);
    let users: Vec<Row> = anchors
        .iter()
        .flat_map(|tau| reached.iter().map(|node| fx.at("users", *node, *tau)))
        .collect();
    let items: Vec<Row> = anchors
        .iter()
        .map(|tau| fx.at("items", fx.item, *tau))
        .collect();
    for layers in [2, 3] {
        if layers == 3 {
            hops.layers.extend(plan(1, TMR).layers);
        }
        let request = request(
            &engine,
            "items",
            &seeds,
            Some(&anchors[..]),
            hops.clone(),
            true,
        );
        assert_eq!(
            sample(&engine, &request, "users")?,
            users,
            "{layers} layers"
        );
        assert_eq!(
            sample(&engine, &request, "items")?,
            items,
            "{layers} layers"
        );
        let (rows, _) = runtime(&engine, "items", &seeds, Some(&anchors[..]), &hops, false)?;
        assert_eq!(rows, users, "{layers} layers, runtime");
    }
    Ok(())
}

#[test]
fn runtime_rows_follow_each_anchor() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions()?;
    let (reader, engine) = fx.engine(1)?;
    let (base, v1, v2) = (fx.base(fx.user), fx.version(V1), fx.version(V2));
    let expected = [base.clone(), v1.clone(), v2.clone()];
    let seeds = [fx.user; 3];
    let anchors = [T1 - 1, T1, T2];
    for layers in [0, 1] {
        for fused_fetch in [false, true] {
            let plan = plan(layers, TMR);
            let (rows, _) = runtime(
                &engine,
                "users",
                &seeds,
                Some(&anchors[..]),
                &plan,
                fused_fetch,
            )?;
            assert_eq!(rows, expected, "{layers} layers, fused={fused_fetch}");
        }
    }
    let all = fx.users();
    let at_t1 = vec![T1; all.len()];
    let (rows, _) = runtime(
        &engine,
        "users",
        &all,
        Some(&at_t1[..]),
        &plan(1, TMR),
        false,
    )?;
    let expected: Vec<Row> = all.iter().map(|node| fx.at("users", *node, T1)).collect();
    assert_eq!(rows, expected);
    let other = fx.base(fx.other_user);
    for (seed_time, row) in [(T1 - 1, &base), (T1, &v1), (T2, &v2)] {
        let rows = node_range(&reader, &engine, &[fx.user, fx.other_user], seed_time)?;
        assert_eq!(rows, [row.clone(), other.clone()], "seed time {seed_time}");
    }
    Ok(())
}

#[test]
fn leaf_rows_use_root_anchor() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions()?;
    let (_, engine) = fx.engine(1)?;
    let to_users = named_plan(&relation(&engine, "orders", "users"), spec(1, TMR));
    let seeds = [fx.order, fx.other_order, fx.order, fx.order];
    let anchors = [T1 - 1, T2, T1, T2];
    let expected = [
        fx.base(fx.user),
        fx.base(fx.other_user),
        fx.version(V1),
        fx.version(V2),
    ];
    let rows = fused(
        &engine,
        "orders",
        &seeds,
        Some(&anchors[..]),
        to_users.clone(),
    )?;
    assert_eq!(rows, expected);
    let (rows, _) = runtime(
        &engine,
        "orders",
        &seeds,
        Some(&anchors[..]),
        &to_users,
        false,
    )?;
    assert_eq!(rows, expected);
    Ok(())
}

#[test]
fn chunk_dedup_keeps_versions_apart() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions()?;
    let (_, engine) = fx.engine(4)?;
    let count = 5000;
    let seeds = vec![fx.user; count];
    let anchors: Vec<i64> = (0..count)
        .map(|i| if i % 2 == 0 { T1 - 1 } else { T2 })
        .collect();
    let (rows, batches) = runtime(
        &engine,
        "users",
        &seeds,
        Some(&anchors[..]),
        &plan(0, TMR),
        false,
    )?;
    assert!(batches > 1, "{batches} feature batches");
    let (base, v2) = (fx.base(fx.user), fx.version(V2));
    assert_eq!(rows.len(), count);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row, if i % 2 == 0 { &base } else { &v2 }, "instance {i}");
    }
    Ok(())
}

#[test]
fn built_history_reads_agree_on_every_path() -> Result<()> {
    let fx = Fixture::new()?;
    let (id, base_name, base_score) = fx.base(fx.user);
    let split = T1 + 1_000;
    let scores = [base_score, V1.1, V2.1].map(|score| score.to_string());
    let changes = [
        ("name", base_name.as_str(), V1.0, T1),
        ("score", scores[0].as_str(), scores[1].as_str(), split),
        ("name", V1.0, V2.0, T2),
        ("score", scores[1].as_str(), scores[2].as_str(), T2),
    ];
    build_history(&fx.index, "users", id, &changes)?;
    let (_, engine) = fx.engine(1)?;
    let states = [
        (T2, V2.0, V2.1),
        (split, V1.0, V1.1),
        (T1, V1.0, base_score),
        (i64::MIN, base_name.as_str(), base_score),
    ];
    let model = |tau: &i64| {
        let (_, name, score) = states.iter().find(|(t, _, _)| tau >= t).unwrap();
        (id, name.to_string(), *score)
    };
    let ticks = [T1, split, T2];
    let mut anchors: Vec<i64> = ticks.iter().flat_map(|t| [t - 1, *t, t + 1]).collect();
    anchors.extend([i64::MIN, i64::MAX]);
    let expected: Vec<Row> = anchors.iter().map(model).collect();
    let (users, orders) = (vec![fx.user; anchors.len()], vec![fx.order; anchors.len()]);
    let anchors = Some(&anchors[..]);
    for layers in [0, 1] {
        let plan = plan(layers, TMR);
        let rows = fused(&engine, "users", &users, anchors, plan.clone())?;
        assert_eq!(rows, expected, "fused, {layers} layers");
        for fused_fetch in [false, true] {
            let (rows, _) = runtime(&engine, "users", &users, anchors, &plan, fused_fetch)?;
            assert_eq!(rows, expected, "fused={fused_fetch} layers={layers}");
        }
    }
    let to_users = named_plan(&relation(&engine, "orders", "users"), spec(1, TMR));
    let rows = fused(&engine, "orders", &orders, anchors, to_users.clone())?;
    assert_eq!(rows, expected, "fused leaves");
    let (rows, _) = runtime(&engine, "orders", &orders, anchors, &to_users, false)?;
    assert_eq!(rows, expected, "chunked leaves");
    Ok(())
}

#[test]
fn missing_anchor_refused_for_versioned_type() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions()?;
    let (_, engine) = fx.engine(1)?;
    for layers in [0, 1] {
        for node in [fx.user, fx.other_user] {
            let case = format!("{layers} layers, node {node}");
            assert_refused(
                fused(&engine, "users", &[node], None, plan(layers, TMR)),
                &case,
            );
            for fused_fetch in [false, true] {
                let result = runtime(
                    &engine,
                    "users",
                    &[node],
                    None,
                    &plan(layers, TMR),
                    fused_fetch,
                );
                assert_refused(result, &format!("{case}, runtime fused={fused_fetch}"));
            }
        }
        let short = fused(
            &engine,
            "users",
            &[fx.user; 2],
            Some(&[T2][..]),
            plan(layers, TMR),
        );
        assert_refused(short, "one anchor for two seeds");
        let mut other_type = request(&engine, "users", &[fx.user], None, plan(layers, TMR), true);
        other_type.seed_timestamps = Some(HashMap::from([("orders".to_string(), vec![T2])]));
        assert_refused(
            sample(&engine, &other_type, "users"),
            "anchors for another type",
        );
    }
    let to_users = named_plan(&relation(&engine, "orders", "users"), spec(1, TMR));
    assert_refused(
        fused(&engine, "orders", &[fx.order], None, to_users.clone()),
        "leaf",
    );
    let leaf = runtime(&engine, "orders", &[fx.order], None, &to_users, false);
    assert_refused(leaf, "leaf, runtime");
    for fused_fetch in [true, false] {
        let orders_only = request(
            &engine,
            "orders",
            &[fx.order],
            None,
            plan(0, TMR),
            fused_fetch,
        );
        run(&engine, &orders_only)?;
    }
    Ok(())
}

#[test]
fn stage_rows_use_seed_table_timestamps() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions()?;
    let seeds_path = fx.index.with_file_name("train_seeds.parquet");
    let times = vec![T1 - 1, T1, T2];
    let item = fx.base_of("items", fx.item).0;
    let targets = times.iter().map(|_| Some([Some(item)]));
    write_parquet(
        &seeds_path,
        vec![
            (
                "ENTITY1",
                Arc::new(Int64Array::from(vec![fx.base(fx.user).0; 3])) as ArrayRef,
            ),
            (
                "TIMESTAMP",
                Arc::new(TimestampSecondArray::from(times.clone())),
            ),
            (
                "TARGET1",
                Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(targets)),
            ),
        ],
    )?;
    let config = json!({
        "dataset_name": "versions_sampler_tt",
        "num_shards": 1,
        "tables": [{
            "name": "train_seeds",
            "source": {"type": "parquet", "paths": [seeds_path]},
            "create_time": "TIMESTAMP",
            "columns": [
                {"name": "ENTITY1", "ingested_dtype": "int64"},
                {"name": "TIMESTAMP", "ingested_dtype": "timestamp"},
                {"name": "TARGET1", "ingested_dtype": "int64_array"},
                {"name": "entity_node_id", "ingested_dtype": "u_int64"},
                {"name": "target_node_ids", "ingested_dtype": "int64_array"}
            ]
        }]
    });
    let config_path = fx.index.with_file_name("train_seeds.json");
    fs::write(&config_path, serde_json::to_vec(&config)?)?;
    let resolve = |src_col: &str, dst_table: &str, kind, node_id_col: &str| ResolveColumnSpec {
        table: "train_seeds".to_string(),
        src_col: src_col.to_string(),
        dst_table: dst_table.to_string(),
        kind,
        node_id_col: node_id_col.to_string(),
    };
    let options = IngestOptions {
        parent_index_path: Some(fx.index.clone()),
        resolve_columns: vec![
            resolve("ENTITY1", "users", ResolveKind::Scalar, "entity_node_id"),
            resolve("TARGET1", "items", ResolveKind::List, "target_node_ids"),
        ],
        col_stats: false,
        ..IngestOptions::default()
    };
    let output = fx.index.join("train_tables").join("tt");
    ingest(&config_path, output.to_str().unwrap(), Dest::Local, options)?;
    let reader = Arc::new(GraphIndexReader::open_with_tt(&fx.index, "tt")?);
    let engine = DiskGraphEngine::from_reader(reader.clone(), Some(7), Some(1))?;
    let negatives = NegativeSamplingSpec {
        rhs_node_type: "items".to_string(),
        amount_m: 2,
        rnd_seed: Some(3),
    };
    for fused_fetch in [false, true] {
        let stage = |negatives: Option<&NegativeSamplingSpec>, timed: bool| {
            engine.sample_runtime_batch(
                &reader,
                "tt/train_seeds",
                &[0, 1, 2],
                DatasetId::nil(),
                &plan(0, TMR),
                &flags(fused_fetch),
                negatives,
                Some("users"),
                negatives.map(|_| "items"),
                timed,
                None,
                None,
                None,
            )
        };
        let case = format!("fused={fused_fetch}");
        assert_refused(stage(None, false), &case);
        let batch = stage(Some(&negatives), true)?;
        let anchors = batch.task.seed_timestamps.clone().unwrap();
        let mut sorted = anchors.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, times, "{case}");
        let users: Vec<Row> = anchors
            .iter()
            .map(|tau| fx.at("users", fx.user, *tau))
            .collect();
        assert_eq!(rows_by_seed(&batch, "users").0, users, "{case}");
        let main = &batch.graphs["main"];
        let items: Vec<Row> = main.node_ids["items"]
            .iter()
            .zip(&main.batch_dict["items"])
            .map(|(node, seed)| {
                let seed = *seed as usize;
                let row = if seed < 3 { seed } else { (seed - 3) / 2 };
                fx.at("items", *node, anchors[row])
            })
            .collect();
        assert_eq!(items.len(), 9, "{case}");
        let bank = &batch.raw_features["items"];
        assert_eq!(rows(&bank.batches), items, "{case}");
    }
    Ok(())
}

#[test]
fn unversioned_graph_output_is_unchanged() -> Result<()> {
    let fx = Fixture::new()?;
    let (reader, engine) = fx.engine(2)?;
    assert!(engine.node_versions.iter().all(Vec::is_empty));
    let all = fx.users();
    let bases: Vec<Row> = all.iter().map(|n| fx.at("users", *n, i64::MAX)).collect();
    let modes = [
        SamplingMode::Uniform,
        SamplingMode::DeterministicUniform,
        TMR,
    ];
    for mode in modes {
        for layers in [0, 1] {
            for anchor in [None, Some(i64::MIN), Some(T1)] {
                let anchors = anchor.map(|anchor| vec![anchor; all.len()]);
                let case = format!("{mode:?} {layers} layers {anchor:?}");
                let plan = plan(layers, mode.clone());
                let rows = fused(&engine, "users", &all, anchors.as_deref(), plan.clone())?;
                assert_eq!(rows, bases, "{case} fused");
                for fused_fetch in [false, true] {
                    let result = runtime(
                        &engine,
                        "users",
                        &all,
                        anchors.as_deref(),
                        &plan,
                        fused_fetch,
                    );
                    assert_eq!(result?.0, bases, "{case} runtime fused={fused_fetch}");
                }
            }
        }
    }
    let to_users = named_plan(&relation(&engine, "orders", "users"), spec(1, TMR));
    let seeds = [fx.order, fx.other_order, fx.order];
    let stored = fx.at("users", fx.user, i64::MAX);
    let expected = [stored.clone(), fx.base(fx.other_user), stored.clone()];
    assert_eq!(
        fused(&engine, "orders", &seeds, None, to_users.clone())?,
        expected
    );
    assert_eq!(
        runtime(&engine, "orders", &seeds, None, &to_users, false)?.0,
        expected
    );
    let ranged = node_range(&reader, &engine, &[fx.user, fx.other_user], T1)?;
    assert_eq!(ranged, [stored, fx.base(fx.other_user)]);

    let users = engine.node_type_to_id["users"];
    let mut output = InMemoryOutput::new();
    engine.fetch_features_for_type(users, &all, &[], &mut output)?;
    assert_eq!(rows(&output.feature_batches), bases);
    Ok(())
}

#[test]
fn versions_relation_is_reported_for_each_versioned_table() -> Result<()> {
    let fx = Fixture::new()?;
    let (_, before) = fx.engine(1)?;
    fx.add_versions_at([T1, T2], &[("users", fx.user)])?;
    let (_, after) = fx.engine(1)?;
    let mapping = after.get_type_name_mapping();
    let mut expected_types = before.get_type_name_mapping().node_types;
    expected_types.push("users__versions".to_string());
    assert_eq!(mapping.node_types, expected_types);
    for name in &before.get_type_name_mapping().node_types {
        assert_eq!(
            after.node_type_to_id[name], before.node_type_to_id[name],
            "{name}"
        );
    }
    let versions: Vec<_> = mapping
        .edge_relations
        .iter()
        .filter(|relation| relation.name.contains("__versions"))
        .map(|r| (r.name.as_str(), r.src_type.as_str(), r.dst_type.as_str()))
        .collect();
    assert_eq!(
        versions,
        [
            ("users__versions", "users__versions", "users"),
            ("users__versions_reverse", "users", "users__versions"),
        ]
    );
    let before_relations = before.get_type_name_mapping().edge_relations;
    for (old, new) in before_relations.iter().zip(&mapping.edge_relations) {
        assert_eq!(
            (&old.name, &old.src_type, &old.dst_type),
            (&new.name, &new.src_type, &new.dst_type)
        );
    }
    assert_eq!(mapping.edge_relations.len(), before_relations.len() + 2);
    Ok(())
}

#[test]
fn versions_relation_accepts_only_most_recent_mode() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions_at([T1, T2], &[("users", fx.user)])?;
    let (_, engine) = fx.engine(1)?;
    let anchors = Some(&[T2][..]);
    run(
        &engine,
        &request(
            &engine,
            "users",
            &[fx.user],
            anchors,
            named_plan("users__versions_reverse", spec(3, TMR)),
            true,
        ),
    )?;
    for mode in [SamplingMode::Uniform, SamplingMode::DeterministicUniform] {
        let plan = named_plan("users__versions_reverse", spec(3, mode.clone()));
        let versioned = request(&engine, "users", &[fx.user], anchors, plan, true);
        let message = assert_refused(run(&engine, &versioned).map(|_| ()), &format!("{mode:?}"));
        assert!(message.contains("`users__versions_reverse`"), "{message}");
        assert!(message.contains("TemporalMostRecent"), "{message}");
    }
    Ok(())
}

#[test]
fn versions_refusals_name_the_table_or_type() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions_at([T1, T2], &[("users", fx.user)])?;
    let (_, engine) = fx.engine(1)?;
    let plan = named_plan("orders__versions_reverse", spec(3, TMR));
    let seeds = [fx.order];
    let anchors = Some(&[T2][..]);
    let versioned = request(&engine, "orders", &seeds, anchors, plan.clone(), true);
    let message = assert_refused(run(&engine, &versioned).map(|_| ()), "orders");
    assert!(
        message.contains("table `orders` has no versions sidecar"),
        "{message}"
    );
    let message = assert_refused(
        runtime(&engine, "orders", &seeds, anchors, &plan, false),
        "runtime",
    );
    assert!(
        message.contains("table `orders` has no versions sidecar"),
        "{message}"
    );
    let zero = named_plan("orders__versions_reverse", spec(0, TMR));
    run(
        &engine,
        &request(&engine, "orders", &seeds, anchors, zero, true),
    )?;
    let versions = engine.node_type_to_id["users__versions"];
    let mut output = InMemoryOutput::new();
    let result = engine.fetch_features_for_type(versions, &[fx.user], &[], &mut output);
    let message = assert_refused(result, "fetch versions type");
    assert!(
        message.contains("`users__versions` holds version rows"),
        "{message}"
    );
    Ok(())
}

type Changed = (String, f64);
type VersionRow = (u32, Changed, i64);

fn changed(row: Row) -> Changed {
    (row.1, row.2)
}

fn column_names(batch: &RecordBatch) -> Vec<String> {
    batch
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect()
}

type Edge = (usize, u16, u32, u32);

fn version_rows(batches: &[RecordBatch], seeds: &[u32]) -> Vec<VersionRow> {
    let mut rows = Vec::new();
    for batch in batches {
        assert_eq!(column_names(batch), ["name", "score", "changed_at"]);
        let names = batch.column_by_name("name").unwrap().as_string::<i32>();
        let scores = batch
            .column_by_name("score")
            .unwrap()
            .as_primitive::<Float64Type>();
        rows.extend((0..batch.num_rows()).map(|i| (names.value(i).to_string(), scores.value(i))));
    }
    let changed: Vec<i64> = batches.iter().flat_map(changed_at).collect();
    assert_eq!((seeds.len(), rows.len()), (changed.len(), changed.len()));
    let mut out: Vec<VersionRow> = (0..rows.len())
        .map(|i| (seeds[i], rows[i].clone(), changed[i]))
        .collect();
    out.sort_by_key(|row| row.0);
    out
}

fn changed_at(batch: &RecordBatch) -> Vec<i64> {
    let data = batch.column_by_name("changed_at").unwrap().to_data();
    assert!(matches!(
        data.data_type(),
        arrow_schema::DataType::Timestamp(_, _)
    ));
    assert_eq!(data.null_count(), 0);
    data.buffer::<i64>(0)[data.offset()..data.offset() + data.len()].to_vec()
}

fn versions_plan(layers: usize, k: u32) -> SamplingPlan {
    SamplingPlan {
        layers: (0..layers)
            .map(|_| LayerSpec {
                fanouts: HashMap::from([("users__versions_reverse".to_string(), spec(k, TMR))]),
                default_fanout: Some(spec(2, TMR)),
            })
            .collect(),
    }
}

fn fused_versions(
    engine: &DiskGraphEngine,
    root: &str,
    seeds: &[u64],
    anchors: &[i64],
    plan: SamplingPlan,
) -> Result<(Vec<VersionRow>, Vec<Edge>), EngineError> {
    let request = request(engine, root, seeds, Some(anchors), plan, true);
    let (state, output) = run(engine, &request)?;
    let type_id = engine.node_type_to_id["users__versions"];
    let Some(type_state) = state.type_states.get(&type_id) else {
        return Ok((Vec::new(), output.edges));
    };
    let batches: Vec<RecordBatch> = output
        .fused_batches
        .iter()
        .filter(|(id, _)| *id == type_id)
        .map(|(_, batch)| batch.clone())
        .collect();
    let seeds: Vec<u32> = type_state.nodes.iter().map(|n| n.seed_index).collect();
    Ok((version_rows(&batches, &seeds), output.edges))
}

#[test]
fn versions_hop_returns_k_newest_states_at_or_before_anchor() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions_at([T1, T2], &[("users", fx.user)])?;
    let (_, engine) = fx.engine(2)?;
    let base = changed(fx.base(fx.user));
    let latest = changed(fx.version(V2));
    let middle = changed(fx.version(V1));
    let cases = [
        (
            T2,
            3,
            vec![
                (latest.clone(), T2),
                (middle.clone(), T1),
                (base.clone(), T2),
            ],
        ),
        (T2, 2, vec![(latest.clone(), T2), (middle.clone(), T1)]),
        (T2 + 5, 1, vec![(latest.clone(), T2)]),
        (
            T2 - 1,
            5,
            vec![(middle.clone(), T1), (base.clone(), T2 - 1)],
        ),
        (T1 - 1, 5, vec![(base.clone(), T1 - 1)]),
    ];
    let seeds = [fx.user, fx.other_user];
    for (tau, k, want) in cases {
        let want: Vec<VersionRow> = want.into_iter().map(|(row, t)| (0, row, t)).collect();
        let (got, edges) =
            fused_versions(&engine, "users", &seeds, &[tau, tau], versions_plan(1, k))?;
        assert_eq!(got, want, "tau {tau} k {k}");
        let rel = engine.rel_name_to_id["users__versions_reverse"] as u16;
        let version_edges: Vec<_> = edges.iter().filter(|e| e.1 == rel).collect();
        assert_eq!(version_edges.len(), want.len(), "tau {tau} k {k}");
        assert!(
            version_edges.iter().all(|e| e.0 == 0 && e.2 == 0),
            "{version_edges:?}"
        );
    }
    let mut swapped = request(
        &engine,
        "users",
        &seeds,
        Some(&[T2, T2]),
        versions_plan(1, 3),
        true,
    );
    swapped.flags.swap_edge_direction = true;
    let (_, output) = run(&engine, &swapped)?;
    let forward = engine.rel_name_to_id["users__versions"] as u16;
    let mut reversed: Vec<_> = output.edges.iter().filter(|e| e.1 == forward).collect();
    reversed.sort();
    assert_eq!(
        reversed,
        [
            &(0, forward, 0, 0),
            &(0, forward, 1, 0),
            &(0, forward, 2, 0)
        ]
    );
    let (got, _) = fused_versions(&engine, "users", &seeds, &[T2, T2], versions_plan(1, 0))?;
    assert!(got.is_empty());
    let (got, _) = fused_versions(&engine, "users", &seeds, &[T2, T2], plan(1, TMR))?;
    assert!(got.is_empty(), "the default fanout never samples versions");
    Ok(())
}

#[test]
fn versions_hop_rows_are_leaves_and_follow_the_root_anchor() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions_at([T1, T2], &[("users", fx.user)])?;
    let (_, engine) = fx.engine(2)?;
    let seeds = [fx.order, fx.other_order, fx.order];
    let anchors = [T2, T2, T1];
    let (got, edges) = fused_versions(&engine, "orders", &seeds, &anchors, versions_plan(3, 3))?;
    let want = vec![
        (0, changed(fx.version(V2)), T2),
        (0, changed(fx.version(V1)), T1),
        (0, changed(fx.base(fx.user)), T2),
        (2, changed(fx.version(V1)), T1),
        (2, changed(fx.base(fx.user)), T1),
    ];
    assert_eq!(got, want);
    let rel = engine.rel_name_to_id["users__versions_reverse"] as u16;
    assert!(
        edges.iter().filter(|e| e.1 == rel).all(|e| e.0 == 1),
        "{edges:?}"
    );
    Ok(())
}

#[test]
fn versions_hop_rows_agree_on_the_runtime_path() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions_at([T1, T2], &[("users", fx.user)])?;
    let (_, engine) = fx.engine(2)?;
    let seeds = [fx.user, fx.other_user, fx.user];
    let anchors = [T2, T2, T1];
    let plan = versions_plan(1, 3);
    let (want, _) = fused_versions(&engine, "users", &seeds, &anchors, plan.clone())?;
    for fused_fetch in [false, true] {
        let task = TaskBag {
            seed_node_ids: seeds.to_vec(),
            seed_timestamps: Some(anchors.to_vec()),
            ..TaskBag::default()
        };
        let projection = Arc::new(engine.resolve_projection(&HashMap::new()));
        let batch = engine.sample_runtime_neighborhood(
            "none/none",
            "users",
            &task,
            "main",
            &plan,
            &flags(fused_fetch),
            projection,
        )?;
        let seeds_of = &batch.graphs["main"].batch_dict["users__versions"];
        let bank = &batch.raw_features["users__versions"];
        assert_eq!(
            version_rows(&bank.batches, seeds_of),
            want,
            "fused={fused_fetch}"
        );
    }
    Ok(())
}

#[test]
fn versions_hop_rows_carry_only_changed_columns() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions_at([T1, T2], &[("users", fx.user)])?;
    let (_, engine) = fx.engine(2)?;
    let task = TaskBag {
        seed_node_ids: vec![fx.user],
        seed_timestamps: Some(vec![T2]),
        ..TaskBag::default()
    };
    let project = |columns: &[&str]| {
        let columns = columns.iter().map(|name| name.to_string()).collect();
        let projection = HashMap::from([("users__versions".to_string(), columns)]);
        Arc::new(engine.resolve_projection(&projection))
    };
    let sample = |columns: &[&str]| {
        engine.sample_runtime_neighborhood(
            "none/none",
            "users",
            &task,
            "main",
            &versions_plan(1, 3),
            &flags(false),
            project(columns),
        )
    };
    let batch = sample(&["score"])?;
    let batches = &batch.raw_features["users__versions"].batches;
    let count: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(count, 3);
    assert!(batches
        .iter()
        .all(|b| column_names(b) == ["score", "changed_at"]));
    let message = assert_refused(sample(&["id", "score"]), "unchanged column");
    assert!(
        message.contains("column `id` of `users` never changes"),
        "{message}"
    );

    let (_dir, engine, node) = built_versions_engine(true)?;
    let plan = SamplingPlan {
        layers: vec![LayerSpec {
            fanouts: HashMap::from([("accounts__versions_reverse".to_string(), spec(3, TMR))]),
            default_fanout: None,
        }],
    };
    let (_, output) = run(
        &engine,
        &request(&engine, "accounts", &[node], Some(&[T2]), plan, true),
    )?;
    let type_id = engine.node_type_to_id["accounts__versions"];
    let versions: Vec<_> = output
        .fused_batches
        .iter()
        .filter(|(id, _)| *id == type_id)
        .collect();
    assert!(!versions.is_empty());
    assert!(versions
        .iter()
        .all(|(_, b)| column_names(b) == ["status", "changed_at"]));
    Ok(())
}

fn built_versions_engine(create_time: bool) -> Result<(tempfile::TempDir, DiskGraphEngine, u64)> {
    let dir = tempfile::tempdir()?;
    let accounts = dir.path().join("accounts.parquet");
    write_parquet(
        &accounts,
        vec![
            ("id", Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef),
            (
                "status",
                Arc::new(StringArray::from(vec!["closed", "open"])),
            ),
            (
                "opened_at",
                Arc::new(TimestampSecondArray::from(vec![T1 - 50, T1 - 70])),
            ),
        ],
    )?;
    let mut table = json!({
        "name": "accounts",
        "source": {"type": "parquet", "paths": [accounts]},
        "primary_key": "id",
        "columns": [
            {"name": "id", "ingested_dtype": "int64"},
            {"name": "status", "ingested_dtype": "string"},
            {"name": "opened_at", "ingested_dtype": "timestamp"}
        ]
    });
    if create_time {
        table["create_time"] = json!("opened_at");
    }
    let config = json!({"dataset_name": "versions_hop", "num_shards": 1, "tables": [table]});
    let config_path = dir.path().join("config.json");
    fs::write(&config_path, serde_json::to_vec(&config)?)?;
    let index = dir.path().join("index");
    ingest(
        &config_path,
        index.to_str().unwrap(),
        Dest::Local,
        IngestOptions::default(),
    )?;
    let changes = [
        ("status", "new", "open", T1),
        ("status", "open", "closed", T2),
    ];
    build_history(&index, "accounts", 1, &changes)?;
    let reader = Arc::new(open(&index)?);
    let table = reader.table("accounts").unwrap();
    let key = table.parse_pk_key("1")?;
    let node = table.node_id_from_pk(&key)?.unwrap();
    let engine = DiskGraphEngine::from_reader(reader, Some(7), Some(1))?;
    Ok((dir, engine, node))
}

fn status_versions(engine: &DiskGraphEngine, node: u64, tau: i64) -> Result<Vec<(String, i64)>> {
    let plan = SamplingPlan {
        layers: vec![LayerSpec {
            fanouts: HashMap::from([("accounts__versions_reverse".to_string(), spec(10, TMR))]),
            default_fanout: None,
        }],
    };
    let request = request(engine, "accounts", &[node], Some(&[tau]), plan, true);
    let (_, output) = run(engine, &request)?;
    let type_id = engine.node_type_to_id["accounts__versions"];
    let mut out = Vec::new();
    for (_, batch) in output.fused_batches.iter().filter(|(id, _)| *id == type_id) {
        let status = batch.column_by_name("status").unwrap().as_string::<i32>();
        let statuses = status.iter().map(|value| value.unwrap().to_string());
        out.extend(statuses.zip(changed_at(batch)));
    }
    Ok(out)
}

#[test]
fn versions_hop_first_state_takes_the_create_time_or_the_anchor() -> Result<()> {
    for create_time in [true, false] {
        let (_dir, engine, node) = built_versions_engine(create_time)?;
        for tau in [T2, T1, T1 - 1] {
            let changes = [("closed", T2), ("open", T1)];
            let mut want: Vec<(String, i64)> = changes
                .iter()
                .filter(|(_, at)| *at <= tau)
                .map(|(status, at)| (status.to_string(), *at))
                .collect();
            let first = if create_time { T1 - 50 } else { tau };
            want.push(("new".to_string(), first));
            let got = status_versions(&engine, node, tau)?;
            assert_eq!(got, want, "create_time={create_time} tau={tau}");
        }
    }
    Ok(())
}
