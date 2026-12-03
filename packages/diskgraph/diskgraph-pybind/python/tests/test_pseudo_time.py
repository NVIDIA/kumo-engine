# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from diskgraph import (
    DiskGraphTTBuilder,
    EdgeRef,
    RuntimeIndex,
    SplitSpec,
    execute_tt_plan,
)
from diskgraph._c import DiskgraphConfigError, DiskgraphDataError
from diskgraph.sampling_options import SamplingOptions
from diskgraph.sampling_plan import FanoutSpec, LayerSpec, SamplingPlan, WeightedSampling


def _pseudo_link_runtime(tmp_path, parent_index):
    """Generate a link-prediction task with fact pseudo times; return its runtime manifest."""
    builder = DiskGraphTTBuilder()
    builder.link_prediction(include_frequency=False)
    builder.for_each("users", "user_id")
    builder.set_target_stype("ID")
    builder.aggregate("links", EdgeRef("users", "user_id", "orders", "user_id"),
                      "list_distinct", target_col="order_id")
    builder.split_ratio(SplitSpec(kind="RandomSplit", ratio=[0.5, 0.25, 0.25], rnd_seed=17))
    plan = json.loads(builder.build())
    plan["fact_pseudo_time"] = {
        "table": "orders", "entity_col": "user_id", "target_col": "order_id",
    }
    plan["lp_resolution"] = [{
        "src_col": "ENTITY1", "dst_table": "users", "kind": "scalar",
        "node_id_col": "entity_node_id",
    }]
    result = execute_tt_plan(json.dumps(plan), str(parent_index), "pseudo")
    task = result["task_dataset"]
    runtime_manifest = tmp_path / "runtime.json"
    runtime_manifest.write_text(json.dumps({
        "kind": "diskgraph_task_dataset", "graph": {"index_path": str(parent_index)},
        "stages": task["stages"], "task": {"is_temporal": False},
    }))
    return runtime_manifest


@pytest.mark.parametrize(
    "parent_index", [None, {"table": "orders", "expr": "order_id + 1", "dtype": "float32"}],
    ids=["uniform-fallback", "indexed-weight"], indirect=True,
)
def test_runtime_index_infers_and_overrides_generated_fact_cutoffs(tmp_path, parent_index):
    runtime_manifest = _pseudo_link_runtime(tmp_path, parent_index)
    extension = parent_index / "train_tables" / "pseudo"
    manifest_path = extension / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["version"] == 4
    sidecar = (extension / "fact_pseudo_time.bin").read_bytes()[24:]
    assert set(sidecar) == {1, 2, 3}
    index = RuntimeIndex(str(runtime_manifest), rnd_seed=17, num_threads=1)
    fan = FanoutSpec(fanout=100, mode="uniform", absent_key_policy="uniform_fallback")
    sampling = SamplingPlan([LayerSpec(fanouts={}, default_fanout=fan)] * 4)

    weighted = SamplingPlan([LayerSpec({
        "orders_user_id_to_users_user_id_reverse": FanoutSpec(100, WeightedSampling(), "uniform_fallback")
    })])

    def sampled(stage, plan=sampling, channel="main", **options):
        batches, _ = index.iter(
            SamplingOptions(
                stage=stage,
                sampling_plan=plan if channel == "main" else SamplingPlan(),
                num_workers=1,
                worker_id=0,
                shuffle=False,
                epoch=0,
                batch_size=32,
                entity_node_type="users",
                **options,
            )
        )
        if channel != "main":
            batches.with_neighborhoods({channel: {"plan": plan, "projections": {}}})
        return {
            node
            for batch in batches
            for node in (
                batch.graphs[channel].node_ids["orders"].to_pylist()
                if "orders" in batch.graphs[channel].node_ids
                else []
            )
        }

    for stage, cutoff in [("train", 1), ("val", 1), ("test", 2)]:
        full = sampled(stage, disable_pseudo_time=True)
        assert full
        assert sampled(stage) == {node for node in full if sidecar[node] <= cutoff}
        assert sampled(stage, pseudo_seed_time=3) == full
    # Validation seeds reach held-out order rows in the unfiltered parent index.
    full = sampled("val", plan=weighted, disable_pseudo_time=True)
    visible = {node for node in full if sidecar[node] <= 1}
    assert visible < full
    for channel in ("main", "context"):
        assert sampled("val", plan=weighted, channel=channel) == visible
    with pytest.raises(DiskgraphConfigError, match="cannot be combined"):
        sampled("train", pseudo_seed_time=1, disable_pseudo_time=True)
    for invalid in [-1, 4]:
        with pytest.raises(DiskgraphConfigError, match="between 0 and 3"):
            sampled("train", pseudo_seed_time=invalid)

    manifest.pop("fact_pseudo_time")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DiskgraphDataError, match="version 4 requires fact_pseudo_time"):
        sampled("train")


@pytest.fixture
def product_hub_index(tmp_path):
    """Users, orders and two product hubs whose 4,200 weighted orders span every split."""
    import diskgraph
    import pyarrow as pa
    import pyarrow.parquet as pq

    data, root = tmp_path / "data", tmp_path / "parent_idx"
    data.mkdir()
    users, per_user = 12, 700
    n = users * per_user
    pq.write_table(pa.table({"user_id": pa.array(range(users), pa.int64())}), data / "users.parquet")
    pq.write_table(pa.table({"product_id": pa.array([0, 1], pa.int64())}), data / "products.parquet")
    pq.write_table(pa.table({
        "order_id": pa.array(range(n), pa.int64()),
        "user_id": pa.array([i // per_user for i in range(n)], pa.int64()),
        "product_id": pa.array([i % 2 for i in range(n)], pa.int64()),
        "order_time": pa.array([500 + i % 5 * 1000 for i in range(n)], pa.timestamp("s")),
    }), data / "orders.parquet")

    def table(name, key, columns):
        return {"name": name, "primary_key": key,
                "columns": [{"name": c, "ingested_dtype": t} for c, t in columns],
                "source": {"type": "parquet", "paths": [str(data / f"{name}.parquet")]}}

    orders = table("orders", "order_id", [("order_id", "int64"), ("user_id", "int64"),
                                           ("product_id", "int64"), ("order_time", "timestamp")])
    orders["create_time"] = "order_time"
    time = {"table": "orders", "column": "order_time", "bitwidth": 32, "unit": "s"}
    orders["fkeys"] = [
        {"src_column": "user_id", "dst_table": "users", "forward": {}, "reverse": {"time": time}},
        {"src_column": "product_id", "dst_table": "products", "forward": {}, "reverse": {
            "time": time,
            "weight": {"table": "orders", "expr": "order_id + 1", "dtype": "float32"}}},
    ]
    diskgraph.ingest(config_json=json.dumps({
        "dataset_name": "product_hubs", "num_shards": 1,
        "tables": [table("users", "user_id", [("user_id", "int64")]),
                   table("products", "product_id", [("product_id", "int64")]), orders],
    }), output_dir=str(root), col_stats=False)
    return root


def test_indexed_weighted_hubs_follow_the_batch_pseudo_time(tmp_path, product_hub_index):
    runtime_manifest = _pseudo_link_runtime(tmp_path, product_hub_index)
    extension = product_hub_index / "train_tables" / "pseudo"
    sidecar = (extension / "fact_pseudo_time.bin").read_bytes()[24:]
    sidecars = list(product_hub_index.rglob("weighted.bin"))
    assert sidecars, "4,200-order product rows should persist a weight index"
    by_user = "orders_user_id_to_users_user_id_reverse"
    to_product = "orders_product_id_to_products_product_id"
    hub = "orders_product_id_to_products_product_id_reverse"
    # Training roots see training facts (pseudo time 1); each hub row mixes all three.
    eligible = {p: {o for o in range(p, len(sidecar), 2) if sidecar[o] <= 1} for p in (0, 1)}
    assert all(0 < len(seen) < 4200 for seen in eligible.values())

    def draws(k):
        plan = SamplingPlan([
            LayerSpec({by_user: FanoutSpec(2, "uniform", "reject_plan")}),
            LayerSpec({to_product: FanoutSpec(1, "uniform", "reject_plan")}),
            LayerSpec({hub: FanoutSpec(k, WeightedSampling(), "reject_plan")}),
        ])
        index = RuntimeIndex(str(runtime_manifest), rnd_seed=17, num_threads=1)
        batches, _ = index.iter(SamplingOptions(
            stage="train", sampling_plan=plan, num_workers=1, worker_id=0, shuffle=False,
            epoch=0, batch_size=4, entity_node_type="users",
        ))
        visits = []
        for batch in batches:
            graph = batch.graphs["main"]
            orders = graph.node_ids["orders"].to_pylist()
            assert all(sidecar[o] <= 1 for o in orders)
            products = graph.node_ids["products"].to_pylist()
            # Edges point toward the root, so hub draws appear as orders -> products.
            [edges] = [e for e in graph.edge_index_dict if e.edge_type.rel == to_product]
            assert (edges.edge_type.src, edges.edge_type.dst) == ("orders", "products")
            drawn = {}
            for order, product in zip(edges.src.to_pylist(), edges.dst.to_pylist()):
                drawn.setdefault(product, []).append(orders[order])
            visits += [(products[p], picked) for p, picked in sorted(drawn.items())]
        return visits

    # 25 uses alias proposals, 1,050 the stored tree, and 2,100 the half-degree path.
    for k in (25, 1050, 2100):
        visits = draws(k)
        assert visits
        for product, picked in visits:
            assert len(set(picked)) == len(picked) == min(k, len(eligible[product]))
            assert set(picked) <= eligible[product]
    indexed = draws(25)
    assert draws(25) == indexed
    # The same seed draws differently once the index is gone, so the filtered draws above
    # read the index rather than only the packed scan.
    for path in sidecars:
        path.unlink()
    packed = draws(25)
    assert packed != indexed
    for product, picked in packed:
        assert set(picked) <= eligible[product]


@pytest.mark.parametrize("metadata", [None, {"version": -1, "future_field": 123}])
def test_runtime_index_accepts_extensions_without_fact_metadata(
        tmp_path, metadata, parent_index, node_prediction_plan):
    task = execute_tt_plan(node_prediction_plan, str(parent_index), "legacy")["task_dataset"]
    metadata_path = parent_index / "train_tables" / "legacy" / "manifest.json"
    if metadata is None:
        metadata_path.unlink()
    else:
        metadata_path.write_text(json.dumps(metadata))
    runtime_manifest = tmp_path / "runtime.json"
    runtime_manifest.write_text(json.dumps({
        "kind": "diskgraph_task_dataset", "graph": {"index_path": str(parent_index)},
        "stages": task["stages"],
    }))
    index = RuntimeIndex(str(runtime_manifest), num_threads=1)
    batches, size = index.iter(
        SamplingOptions(
            stage="train",
            sampling_plan=SamplingPlan(),
            num_workers=1,
            worker_id=0,
            shuffle=False,
            epoch=0,
            batch_size=32,
            entity_node_type="users",
        )
    )
    assert sum(len(batch.task.input_ids) for batch in batches) == size > 0
