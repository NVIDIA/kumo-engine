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
    write_generation, write_versions, EntryBatch, ShardVersionsInput, TableVersionsInput,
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
const T3: i64 = 1_900_000_000;
const T4: i64 = 2_000_000_000;
const V1: (&str, f64) = ("restricted", 9.5);
const V2: (&str, f64) = ("closed", 7.25);
const V3: (&str, f64) = ("reopened", 3.5);
const V4: (&str, f64) = ("archived", 0.25);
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
        self.write_sidecar(times, nodes, false)
    }

    fn add_generation_at(&self, times: [i64; 2], nodes: &[(&str, u64)]) -> Result<()> {
        self.write_sidecar(times, nodes, true)
    }

    fn write_sidecar(&self, times: [i64; 2], nodes: &[(&str, u64)], forward: bool) -> Result<()> {
        let reader = open(&self.index)?;
        let mut tables = BTreeMap::new();
        for &(name, node) in nodes {
            let table = reader.table(name).unwrap();
            let decoder = table.node_data_decoder().unwrap();
            let (id, base_name, base_score) = self.base_of(name, node);
            let encoder = RowPackEncoder::new(decoder.context().clone())?;
            let mut scratch = RowPackScratch::new(decoder.context());
            let mut rows = Vec::new();
            let states = if forward {
                [V3, V4]
            } else {
                [(base_name.as_str(), base_score), V1]
            };
            for (value, score) in states {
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
                history_end: Some(times[1]),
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
        if forward {
            write_generation(&self.index, 1, &build_id, clock, json!([]), &tables, b"{}")?;
        } else {
            write_versions(&self.index, &build_id, clock, json!({}), &tables, b"{}")?;
        }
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
fn chunk_dedup_keeps_appended_versions_apart() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions()?;
    fx.add_generation_at([T3, T4], &[("users", fx.user)])?;
    let (_, engine) = fx.engine(4)?;
    let count = 5000;
    let seeds = vec![fx.user; count];
    let cycle = [(T2 - 1, V1), (T2, V2), (T3, V3), (T4, V4)];
    let anchors: Vec<i64> = (0..count).map(|i| cycle[i % 4].0).collect();
    let (rows, batches) = runtime(
        &engine,
        "users",
        &seeds,
        Some(&anchors[..]),
        &plan(0, TMR),
        false,
    )?;
    assert!(batches > 1, "{batches} feature batches");
    assert_eq!(rows.len(), count);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row, &fx.version(cycle[i % 4].1), "instance {i}");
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
    let keys = Int64Array::from(vec![id; changes.len()]);
    let columns = StringArray::from_iter_values(changes.map(|c| c.0));
    let olds = StringArray::from_iter_values(changes.map(|c| c.1));
    let news = StringArray::from_iter_values(changes.map(|c| c.2));
    let times = TimestampSecondArray::from_iter_values(changes.map(|c| c.3));
    let path = fx.index.with_file_name("audit.parquet");
    write_parquet(
        &path,
        vec![
            ("key", Arc::new(keys) as ArrayRef),
            ("column_name", Arc::new(columns)),
            ("old_value", Arc::new(olds)),
            ("new_value", Arc::new(news)),
            ("changed_at", Arc::new(times)),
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
    let history = json!({"tables": {"users": {"audit_log": audit_log}}});
    build_versions(&fx.index, &HistorySpec::from_json(&history.to_string())?)?;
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

fn stage_engine(
    index: &Path,
    entity: &str,
    target: &str,
    rows: &[(i64, i64, i64)],
) -> Result<(Arc<GraphIndexReader>, DiskGraphEngine)> {
    let seeds_path = index.with_file_name("train_seeds.parquet");
    let entities = Int64Array::from_iter_values(rows.iter().map(|row| row.0));
    let times = TimestampSecondArray::from_iter_values(rows.iter().map(|row| row.1));
    let targets = rows.iter().map(|row| Some([Some(row.2)]));
    write_parquet(
        &seeds_path,
        vec![
            ("ENTITY1", Arc::new(entities) as ArrayRef),
            ("TIMESTAMP", Arc::new(times)),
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
    let config_path = index.with_file_name("train_seeds.json");
    fs::write(&config_path, serde_json::to_vec(&config)?)?;
    let resolve = |src_col: &str, dst_table: &str, kind, node_id_col: &str| ResolveColumnSpec {
        table: "train_seeds".to_string(),
        src_col: src_col.to_string(),
        dst_table: dst_table.to_string(),
        kind,
        node_id_col: node_id_col.to_string(),
    };
    let options = IngestOptions {
        parent_index_path: Some(index.to_path_buf()),
        resolve_columns: vec![
            resolve("ENTITY1", entity, ResolveKind::Scalar, "entity_node_id"),
            resolve("TARGET1", target, ResolveKind::List, "target_node_ids"),
        ],
        col_stats: false,
        ..IngestOptions::default()
    };
    let output = index.join("train_tables").join("tt");
    ingest(&config_path, output.to_str().unwrap(), Dest::Local, options)?;
    let reader = Arc::new(GraphIndexReader::open_with_tt(index, "tt")?);
    let engine = DiskGraphEngine::from_reader(reader.clone(), Some(7), Some(1))?;
    Ok((reader, engine))
}

#[test]
fn stage_rows_use_seed_table_timestamps() -> Result<()> {
    let fx = Fixture::new()?;
    fx.add_versions()?;
    let times = vec![T1 - 1, T1, T2];
    let (user, item) = (fx.base(fx.user).0, fx.base_of("items", fx.item).0);
    let seeds: Vec<_> = times.iter().map(|&time| (user, time, item)).collect();
    let (reader, engine) = stage_engine(&fx.index, "users", "items", &seeds)?;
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

const JOINED: i64 = 1_000;
const LISTED: i64 = 3_000;
const CHANGED: i64 = 4_000;
const DRAFT: (&str, f64) = ("draft", -1.0);

type Entity = (i64, &'static str, f64, i64);

const PEOPLE: [Entity; 2] = [(1, "ann", 1.0, JOINED), (2, "bob", 2.0, 0)];
const ITEMS: [Entity; 2] = [(21, "pen", 0.5, JOINED), (22, "cup", 1.5, LISTED)];
const ORDERS: [(i64, i64, i64, i64); 3] =
    [(11, 1, 22, 2_500), (12, 1, 22, 3_500), (13, 2, 21, 1_500)];

fn entity(rows: &[Entity], id: i64) -> Entity {
    *rows.iter().find(|row| row.0 == id).unwrap()
}

fn entity_at(rows: &[Entity], id: i64, tau: i64) -> Row {
    let (_, name, score, _) = entity(rows, id);
    match tau >= CHANGED {
        true => (id, name.to_string(), score),
        false => (id, DRAFT.0.to_string(), DRAFT.1),
    }
}

struct CreatedFixture {
    _dir: tempfile::TempDir,
    index: PathBuf,
    nodes: BTreeMap<(&'static str, i64), u64>,
}

impl CreatedFixture {
    fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let path = |name: &str| dir.path().join(format!("{name}.parquet"));
        for (name, time, rows) in [("people", "joined", PEOPLE), ("items", "listed", ITEMS)] {
            let ids = Int64Array::from_iter_values(rows.map(|row| row.0));
            let names = StringArray::from_iter_values(rows.map(|row| row.1));
            let scores = Float64Array::from_iter_values(rows.map(|row| row.2));
            let times = TimestampSecondArray::from_iter_values(rows.map(|row| row.3));
            write_parquet(
                &path(name),
                vec![
                    ("id", Arc::new(ids) as ArrayRef),
                    ("name", Arc::new(names)),
                    ("score", Arc::new(scores)),
                    (time, Arc::new(times)),
                ],
            )?;
        }
        let ids = Int64Array::from_iter_values(ORDERS.map(|order| order.0));
        let people = Int64Array::from_iter_values(ORDERS.map(|order| order.1));
        let items = Int64Array::from_iter_values(ORDERS.map(|order| order.2));
        let times = TimestampSecondArray::from_iter_values(ORDERS.map(|order| order.3));
        write_parquet(
            &path("orders"),
            vec![
                ("id", Arc::new(ids) as ArrayRef),
                ("person_id", Arc::new(people)),
                ("item_id", Arc::new(items)),
                ("ts", Arc::new(times)),
            ],
        )?;
        write_parquet(
            &path("likes"),
            vec![
                ("person_id", Arc::new(Int64Array::from(vec![1])) as ArrayRef),
                ("item_id", Arc::new(Int64Array::from(vec![21]))),
                ("ts", Arc::new(TimestampSecondArray::from(vec![1_500]))),
            ],
        )?;
        let time = |table: &str, column: &str| {
            let time = json!({"table": table, "column": column, "unit": "s"});
            json!({"time": time})
        };
        let table = |name: &str, created: &str| {
            json!({
                "name": name,
                "source": {"type": "parquet", "paths": [path(name)]},
                "primary_key": "id",
                "create_time": created,
                "columns": [
                    {"name": "id", "ingested_dtype": "int64"},
                    {"name": "name", "ingested_dtype": "string"},
                    {"name": "score", "ingested_dtype": "float64"},
                    {"name": created, "ingested_dtype": "timestamp"}
                ]
            })
        };
        let config = json!({
            "dataset_name": "versions_create_time",
            "num_shards": 1,
            "tables": [
                table("people", "joined"),
                table("items", "listed"),
                {
                    "name": "orders",
                    "source": {"type": "parquet", "paths": [path("orders")]},
                    "primary_key": "id",
                    "columns": [
                        {"name": "id", "ingested_dtype": "int64"},
                        {"name": "person_id", "ingested_dtype": "int64"},
                        {"name": "item_id", "ingested_dtype": "int64"},
                        {"name": "ts", "ingested_dtype": "timestamp"}
                    ],
                    "fkeys": [
                        {
                            "src_column": "person_id",
                            "dst_table": "people",
                            "forward": time("people", "joined")
                        },
                        {
                            "src_column": "item_id",
                            "dst_table": "items",
                            "forward": time("items", "listed"),
                            "reverse": time("orders", "ts")
                        }
                    ]
                },
                {
                    "name": "likes",
                    "source": {"type": "parquet", "paths": [path("likes")]},
                    "edge_table": {
                        "src_fk": {"edge_column": "person_id", "ref_table": "people"},
                        "dst_fk": {"edge_column": "item_id", "ref_table": "items"},
                        "forward": time("likes", "ts"),
                        "reverse": time("likes", "ts")
                    },
                    "columns": [
                        {"name": "person_id", "ingested_dtype": "int64"},
                        {"name": "item_id", "ingested_dtype": "int64"},
                        {"name": "ts", "ingested_dtype": "timestamp"}
                    ]
                }
            ]
        });
        let config_path = dir.path().join("config.json");
        fs::write(&config_path, serde_json::to_vec(&config)?)?;
        let index = dir.path().join("index");
        let options = IngestOptions::default();
        ingest(&config_path, index.to_str().unwrap(), Dest::Local, options)?;
        let reader = open(&index)?;
        let mut nodes = BTreeMap::new();
        for name in ["people", "items", "orders"] {
            let table = reader.table(name).unwrap();
            let decoder = table.node_data_decoder().unwrap();
            for offset in 0..table.node_count() {
                let node = table.node_id_from_offset(offset).unwrap();
                let data = table.edges_for_node(node)?.node_data()?.unwrap();
                let row = decoder.decode_json(decoder.row_or_null(data))?;
                nodes.insert((name, row["id"].as_i64().unwrap()), node);
            }
        }
        Ok(Self {
            _dir: dir,
            index,
            nodes,
        })
    }

    fn node(&self, table: &'static str, id: i64) -> u64 {
        self.nodes[&(table, id)]
    }

    fn id(&self, table: &str, node: u64) -> i64 {
        let mut rows = self.nodes.iter().filter(|(key, _)| key.0 == table);
        rows.find(|(_, n)| **n == node).unwrap().0 .1
    }

    fn add_versions(&self) -> Result<()> {
        let reader = open(&self.index)?;
        let mut tables = BTreeMap::new();
        for name in ["people", "items"] {
            let table = reader.table(name).unwrap();
            let decoder = table.node_data_decoder().unwrap();
            let encoder = RowPackEncoder::new(decoder.context().clone())?;
            let mut scratch = RowPackScratch::new(decoder.context());
            let draft = [
                ValueRef::Null,
                ValueRef::String(DRAFT.0),
                ValueRef::Float64(DRAFT.1),
                ValueRef::Null,
            ];
            let mut row = Vec::new();
            encoder.encode_row_into(&draft, &mut row, &mut scratch)?;
            let mut cells = Vec::new();
            decoder.row_cells(&row, &[1, 2], &mut cells)?;
            let (names, scores) = ([(0, cells[0])], [(0, cells[1])]);
            let series = [(1, &names[..]), (2, &scores[..])];
            let mut batch = EntryBatch::default();
            for offset in 0..table.node_count() {
                let node = table.node_id_from_offset(offset).unwrap();
                let (_, local) = table.shard_for_node(node).unwrap();
                batch.push(decoder, local, &[CHANGED], &series)?;
            }
            let (min_id, max_id) = table.shard_id_range(0).unwrap();
            let versions = TableVersionsInput {
                changed_columns: vec!["name".to_string(), "score".to_string()],
                history_end: Some(CHANGED),
                shards: vec![ShardVersionsInput {
                    shard: 0,
                    nodes: max_id - min_id + 1,
                    batches: vec![batch],
                }],
            };
            tables.insert(name.to_string(), versions);
        }
        let orders = TableVersionsInput {
            changed_columns: Vec::new(),
            history_end: Some(CHANGED),
            shards: Vec::new(),
        };
        tables.insert("orders".to_string(), orders);
        let build_id = reader.metadata().index_build_id.clone().unwrap();
        let clock = reader.metadata().timestamp_unit;
        drop(reader);
        write_versions(&self.index, &build_id, clock, json!({}), &tables, b"{}")?;
        Ok(())
    }

    fn engine(&self) -> Result<(Arc<GraphIndexReader>, DiskGraphEngine)> {
        let reader = Arc::new(open(&self.index)?);
        let engine = DiskGraphEngine::from_reader(reader.clone(), Some(7), Some(1))?;
        Ok((reader, engine))
    }
}

#[test]
fn seed_before_create_time_is_refused() -> Result<()> {
    let fx = CreatedFixture::new()?;
    let (_, unversioned) = fx.engine()?;
    fx.add_versions()?;
    let (_, engine) = fx.engine()?;
    let seed = |root: &str, node: u64, tau: i64| {
        let anchors = Some(&[tau][..]);
        request(&engine, root, &[node], anchors, plan(0, TMR), true)
    };
    let ann = fx.node("people", 1);
    let mut early = seed("people", ann, JOINED * 1_000 - 1);
    early.seed_timestamp_unit = TimeUnit::Milliseconds;
    let message = assert_refused(run(&engine, &early).map(|_| ()), "one tick before");
    assert!(message.contains("create time"), "{message}");
    run(&unversioned, &early)?;
    run(&engine, &seed("orders", fx.node("orders", 11), i64::MIN))?;
    let at = sample(&engine, &seed("people", ann, JOINED), "people")?;
    assert_eq!(at, [entity_at(&PEOPLE, 1, JOINED)]);

    let seeds = [(1, 2_000, 22), (1, 5_000, 22), (2, 1_500, 21), (2, 500, 21)];
    let (reader, engine) = stage_engine(&fx.index, "people", "items", &seeds)?;
    let negatives = NegativeSamplingSpec {
        rhs_node_type: "items".to_string(),
        amount_m: 2,
        rnd_seed: Some(3),
    };
    let to_orders = named_plan(&relation(&engine, "items", "orders"), spec(4, TMR));
    let batch = engine.sample_runtime_batch(
        &reader,
        "tt/train_seeds",
        &[0, 1, 2, 3],
        DatasetId::nil(),
        &to_orders,
        &flags(false),
        Some(&negatives),
        Some("people"),
        Some("items"),
        true,
        None,
        None,
        None,
    )?;
    let task = &batch.task;
    let anchors = task.seed_timestamps.clone().unwrap();
    let listed = |node: u64| entity(&ITEMS, fx.id("items", node)).3;
    let positives = task.lp_pos_rhs_global.iter().zip(&anchors);
    let late: Vec<bool> = positives
        .map(|(&node, &tau)| listed(node as u64) > tau)
        .collect();
    assert_eq!(task.lp_pos_mask, late);
    assert_eq!(late.iter().filter(|&&masked| masked).count(), 2);
    let first = anchors.iter().position(|&tau| tau == 500).unwrap();
    assert_eq!(task.neg_mask[2 * first..2 * first + 2], [false, false]);
    let main = &batch.graphs["main"];
    let pairs = |table: &str| -> Vec<(u32, u64)> {
        let seeds = main.batch_dict[table].iter().copied();
        seeds.zip(main.node_ids[table].iter().copied()).collect()
    };
    let slots = pairs("items");
    let tau = |(seed, node): (u32, u64)| {
        let seed = seed as usize;
        anchors[if seed < 4 { seed } else { (seed - 4) / 2 }].max(listed(node))
    };
    let items: Vec<Row> = slots
        .iter()
        .map(|&slot| entity_at(&ITEMS, fx.id("items", slot.1), tau(slot)))
        .collect();
    assert_eq!(rows(&batch.raw_features["items"].batches), items);
    let mut expected = Vec::new();
    for &(seed, node) in &slots {
        let (item, until) = (fx.id("items", node), tau((seed, node)));
        for (order, _, ordered, time) in ORDERS {
            if ordered == item && time <= until {
                expected.push((seed, fx.node("orders", order)));
            }
        }
    }
    let mut sampled = pairs("orders");
    expected.sort_unstable();
    sampled.sort_unstable();
    assert_eq!(sampled, expected);
    let people: Vec<Row> = task
        .seed_node_ids
        .iter()
        .zip(&anchors)
        .map(|(&node, &tau)| entity_at(&PEOPLE, fx.id("people", node), tau))
        .collect();
    assert_eq!(rows_by_seed(&batch, "people").0, people);
    Ok(())
}

#[test]
fn relation_not_ordered_by_create_time_is_refused() -> Result<()> {
    let fx = CreatedFixture::new()?;
    let (_, unversioned) = fx.engine()?;
    fx.add_versions()?;
    let (_, engine) = fx.engine()?;
    let likes = relation(&engine, "people", "items");
    let (people, orders) = ([fx.node("people", 1)], [fx.node("orders", 11)]);
    let attempt = |engine: &DiskGraphEngine, root: &str, seeds: &[u64], hops: &SamplingPlan| {
        let request = request(engine, root, seeds, Some(&[5_000][..]), hops.clone(), true);
        run(engine, &request).map(|_| ())
    };
    let named = format!("relation `{likes}` into versioned node type `items`");
    let to_items = named_plan(&likes, spec(2, TMR));
    let refused = [
        ("people", &people, to_items, named.as_str()),
        ("orders", &orders, plan(2, TMR), "create time"),
    ];
    for (root, seeds, hops, expected) in &refused {
        let message = assert_refused(attempt(&engine, root, *seeds, hops), root);
        assert!(message.contains(*expected), "{message}");
        attempt(&unversioned, root, *seeds, hops)?;
    }
    let allowed = [
        ("orders", &orders, plan(1, TMR)),
        ("people", &people, named_plan(&likes, spec(0, TMR))),
    ];
    for (root, seeds, hops) in &allowed {
        attempt(&engine, root, *seeds, hops)?;
    }
    Ok(())
}
