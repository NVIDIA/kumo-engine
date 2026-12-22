# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from diskgraph._c import DiskgraphConfigError, DiskgraphDataError, DiskgraphSystemError

import json
import subprocess
from pathlib import Path
import diskgraph as diskgraph_py
from diskgraph import DiskgraphConfigError
import pyarrow as pa
import pyarrow.parquet as pq
import threading
import time
from decimal import Decimal

def test_load(orders_graph):
    dg = diskgraph_py.SamplerEngine(orders_graph)
    assert dg is not None


def test_benchmark_uses_selected_graph(orders_graph, tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"layers": [{"fanouts": {}, "default_fanout": {
        "fanout": 3, "mode": "uniform", "absent_key_policy": "uniform_fallback",
    }}]}))
    result = subprocess.run(
        ["cargo", "run", "--release", "--bin", "bench_sampler", "--",
         "--index", orders_graph, "--seed-type", "orders_parquet", "--plan", str(plan)],
        cwd=Path(__file__).resolve().parents[3], check=True, capture_output=True, text=True,
    )
    edges = next(line for line in result.stdout.splitlines() if line.startswith("Total Edges:"))
    assert int(edges.split(":")[1]) > 0


def test_lookup_node_ids_resolves_raw_primary_keys(orders_graph):
    """Direct samplers need a bounded raw-PK -> dense-ID entry point."""

    engine = diskgraph_py.SamplerEngine(orders_graph)
    node_ids = engine.lookup_node_ids(
        "users",
        pa.array(["u1", "missing", "u2"]),
    )

    assert node_ids[0] is not None
    assert node_ids[1] is None
    assert node_ids[2] is not None
    assert engine.canonical_node_mask(
        "users",
        [node_ids[0], node_ids[2]],
        pa.array(["u1", "u2"]),
    ) == [True, True]


def test_lookup_node_ids_preserves_integer_key_types(list_features_graph):
    engine = diskgraph_py.SamplerEngine(list_features_graph)

    node_ids = engine.lookup_node_ids(
        "items",
        pa.array([0, 99, 2], type=pa.int64()),
    )

    assert node_ids[0] is not None
    assert node_ids[1] is None
    assert node_ids[2] is not None


def test_lookup_node_ids_refuses_unknown_types_and_null_keys(orders_graph):
    engine = diskgraph_py.SamplerEngine(orders_graph)

    with pytest.raises(DiskgraphConfigError, match="unknown node type"):
        engine.lookup_node_ids("not_a_table", pa.array(["u1"]))
    with pytest.raises(DiskgraphDataError, match="null primary key"):
        engine.lookup_node_ids("users", pa.array(["u1", None]))


def test_oversized_row_keeps_its_primary_key(tmp_path):
    """Link prediction's candidate catalog reads the key of every item."""
    blob = b"x" * (33 << 20)
    items = tmp_path / "items.parquet"
    pq.write_table(pa.table({
        "item_id": ["i1", "i2"],
        "blob_a": pa.array([b"small", blob]),
        "blob_b": pa.array([b"small", blob]),
    }), items)
    diskgraph_py.ingest(
        config_json=json.dumps({
            "dataset_name": "oversized_rows",
            "num_shards": 1,
            "tables": [{
                "name": "items",
                "columns": [
                    {"name": "item_id", "ingested_dtype": "string"},
                    {"name": "blob_a", "ingested_dtype": "bytes"},
                    {"name": "blob_b", "ingested_dtype": "bytes"},
                ],
                "primary_key": "item_id",
                "source": {"type": "parquet", "paths": [str(items)]},
            }],
        }),
        output_dir=str(tmp_path / "index"),
    )

    engine = diskgraph_py.SamplerEngine(str(tmp_path / "index"))
    node_ids = engine.lookup_node_ids("items", pa.array(["i1", "i2"]))
    [batch] = [event["batch"] for event in engine.fetch_features([{
        "node_type": "items",
        "node_ids": node_ids,
        "feature_names": ["item_id", "blob_a"],
    }]) if event["type"] == "feature"]
    assert batch.column("item_id").to_pylist() == ["i1", "i2"]
    assert batch.column("blob_a").to_pylist() == [b"small", None]
    assert engine.canonical_node_mask(
        "items", node_ids, batch.column("item_id")
    ) == [True, True]
    assert engine.rhs_catalog("items").tolist() == node_ids


def test_canonical_node_mask_uses_typed_primary_keys(orders_graph,
                                                     list_features_graph,
                                                     typed_primary_key_graph):
    string_engine = diskgraph_py.SamplerEngine(orders_graph)
    assert string_engine.canonical_node_mask(
        "users", [0, 1, 0], pa.array(["u1", "u2", "u2"])
    ) == [True, True, False]

    integer_engine = diskgraph_py.SamplerEngine(list_features_graph)
    assert integer_engine.canonical_node_mask(
        "items", [0, 1, 1], pa.array([0, 1, 2], type=pa.int64())
    ) == [True, True, False]

    typed_engine = diskgraph_py.SamplerEngine(typed_primary_key_graph)
    assert typed_engine.canonical_node_mask(
        "signed_ids", [0, 1, 2], pa.array([-5, 7, 7], type=pa.int64())
    ) == [True, True, False]
    assert typed_engine.canonical_node_mask(
        "unsigned_ids", [0, 1, 0],
        pa.array([7, 2**63 + 1, 2**63 + 1], type=pa.uint64()),
    ) == [True, True, False]
    assert typed_engine.canonical_node_mask(
        "string_ids", [0, 1, 0], pa.array(["  a ", "0xAB", "0xAB"])
    ) == [True, True, False]
    assert typed_engine.canonical_node_mask(
        "bytes_ids", [0, 1, 0],
        pa.array([b"\x00\xff", b"raw", b"raw"], type=pa.binary()),
    ) == [True, True, False]

    uuid_one = bytes.fromhex("00" * 15 + "01")
    assert typed_engine.canonical_node_mask(
        "uuid_ids", [0], pa.array([uuid_one], type=pa.binary()),
    ) == [True]
    assert typed_engine.canonical_node_mask(
        "uuid_ids", [1],
        pa.array(["00000000-0000-0000-0000-000000000002"]),
    ) == [True]
    assert typed_engine.canonical_node_mask(
        "uuid256_ids", [0], pa.array([bytes([1]) * 32], type=pa.binary())
    ) == [True]
    assert typed_engine.canonical_node_mask(
        "uuid256_ids", [1], pa.array(["02" * 32])
    ) == [True]
    ipv4_mapped = b"\x00" * 10 + b"\xff\xff\xc0\x00\x02\x01"
    assert typed_engine.canonical_node_mask(
        "ip_ids", [0], pa.array([ipv4_mapped], type=pa.binary())
    ) == [True]
    assert typed_engine.canonical_node_mask(
        "ip_ids", [1], pa.array(["2001:db8::1"])
    ) == [True]
    assert typed_engine.canonical_node_mask(
        "decimal128_ids", [0, 1, 2, 0],
        pa.array([
            Decimal("123.0000"), Decimal("7.0000"),
            Decimal("7.0000"), Decimal("999.0000"),
        ], type=pa.decimal128(38, 4)),
    ) == [True, True, False, False]
    assert typed_engine.canonical_node_mask(
        "decimal256_ids", [0, 1, 2, 0],
        pa.array([
            Decimal("123.0000"), Decimal("7.0000"),
            Decimal("7.0000"), Decimal("999.0000"),
        ], type=pa.decimal256(76, 4)),
    ) == [True, True, False, False]

    with pytest.raises(TypeError, match="incompatible with Arrow type"):
        integer_engine.canonical_node_mask("items", [0], pa.array(["0"]))
    with pytest.raises(DiskgraphDataError, match="exactly 16 bytes"):
        typed_engine.canonical_node_mask(
            "uuid_ids", [0], pa.array([b"short"], type=pa.binary())
        )


def test_canonical_node_mask_two_50k_typed_batches(typed_primary_key_graph):
    engine = diskgraph_py.SamplerEngine(typed_primary_key_graph)
    cases = [
        ("signed_ids", [-5, 7, 7, 999], [0, 1, 2, 0], pa.int64(), 8_334),
        (
            "unsigned_ids",
            [7, 2**63 + 1, 99, 7],
            [0, 1, 0, 1],
            pa.uint64(),
            8_334,
        ),
        (
            "string_ids",
            ["  a ", "0xAB", "missing", "  a "],
            [0, 1, 0, 1],
            pa.string(),
            8_333,
        ),
        (
            "bytes_ids",
            [b"\x00\xff", b"raw", b"missing", b"\x00\xff"],
            [0, 1, 0, 1],
            pa.binary(),
            8_333,
        ),
        (
            "decimal128_ids",
            [
                Decimal("123.0000"),
                Decimal("7.0000"),
                Decimal("7.0000"),
                Decimal("999.0000"),
            ],
            [0, 1, 2, 0],
            pa.decimal128(38, 4),
            8_333,
        ),
        (
            "decimal256_ids",
            [
                Decimal("123.0000"),
                Decimal("7.0000"),
                Decimal("7.0000"),
                Decimal("999.0000"),
            ],
            [0, 1, 2, 0],
            pa.decimal256(76, 4),
            8_333,
        ),
    ]
    expected_pattern = [True, True, False, False]
    assert sum(case[-1] for case in cases) == 50_000

    for batch_index in range(2):
        for node_type, key_pattern, node_pattern, data_type, count in cases:
            order = [(index + batch_index) % 4 for index in range(count)]
            expected = [expected_pattern[index] for index in order]
            keys = pa.array([key_pattern[index] for index in order], type=data_type)
            node_ids = [node_pattern[index] for index in order]
            actual = engine.canonical_node_mask(node_type, node_ids, keys)
            assert len(actual) == count
            assert all(got == want for got, want in zip(actual, expected)), (
                f"{node_type} batch {batch_index} returned an incorrect canonical mask"
            )


def test_rhs_catalog_keeps_the_canonical_node_mask_rows(
        typed_primary_key_graph):
    engine = diskgraph_py.SamplerEngine(typed_primary_key_graph)
    # Decimal keys come back as text, which the mask reads once cast back.
    tables = {"signed_ids": (3, None), "unsigned_ids": (2, None),
              "string_ids": (2, None), "bytes_ids": (2, None),
              "uuid_ids": (2, None), "uuid256_ids": (2, None),
              "ip_ids": (2, None),
              "decimal128_ids": (3, pa.decimal128(38, 2)),
              "decimal256_ids": (3, pa.decimal256(76, 2))}
    for node_type, (num_nodes, key_type) in tables.items():
        node_ids = list(range(num_nodes))
        keys = pa.Table.from_batches([
            event["batch"] for event in engine.fetch_features([{
                "node_type": node_type, "node_ids": node_ids,
                "feature_names": ["id"]}]) if event["type"] == "feature"
        ]).column("id").combine_chunks()
        if key_type is not None:
            keys = keys.cast(key_type)
        mask = engine.canonical_node_mask(node_type, node_ids, keys)

        catalog = engine.rhs_catalog(node_type)

        assert catalog.dtype == "int64" and catalog.flags.writeable
        assert catalog.tolist() == [node for node in node_ids if mask[node]]


def test_decimal256_pk_table_does_not_block_sampler_initialization(
        typed_primary_key_graph):
    engine = diskgraph_py.SamplerEngine(typed_primary_key_graph)
    assert engine.canonical_node_mask(
        "signed_ids", [0], pa.array([-5], type=pa.int64())
    ) == [True]

def test_schema_mapping(orders_graph):
    dg = diskgraph_py.SamplerEngine(orders_graph)
    mapping_json = dg.get_type_mapping()
    mapping = json.loads(mapping_json)
    assert "node_types" in mapping
    assert "users" in mapping["node_types"]
    assert "orders_parquet" in mapping["node_types"]

def test_fused_sampling_1hop(orders_graph):
    dg = diskgraph_py.SamplerEngine(orders_graph)

    # User 0 -> Orders
    plan = {
        "layers": [
            {
                "fanouts": {
                    "orders_parquet_user_id_to_users_user_id_reverse": {
                        "fanout": 5, "mode": "uniform", "absent_key_policy": "uniform_fallback"
                    }
                },
                "default_fanout": None
            }
        ]
    }

    iterator = dg.sample({"users": [0]}, json.dumps(plan), fused=True)

    events = []
    for event in iterator:
        events.append(event)

    # Validation
    types = [e["type"] for e in events]
    assert "stats" in types

    # Check Stats
    stats_event = next(e for e in events if e["type"] == "stats")
    stats = json.loads(stats_event["stats"])
    assert stats["total_nodes"] > 0
    assert stats["total_edges"] > 0

    # Check Features
    feature_events = [e for e in events if e["type"] == "feature"]
    assert len(feature_events) > 0

    # Check Topology
    edge_events = [e for e in events if e["type"] == "edge"]
    assert len(edge_events) > 0

    # Check Schema (PyArrow Batch)
    first_feat = feature_events[0]["batch"]
    assert isinstance(first_feat, pa.RecordBatch)
    assert first_feat.num_rows > 0

def test_standalone_sampling(orders_graph):
    dg = diskgraph_py.SamplerEngine(orders_graph)

    # User 0 -> Orders (Topology Only)
    plan = {
        "layers": [
            {
                "fanouts": {
                    "orders_parquet_user_id_to_users_user_id_reverse": {
                        "fanout": 5, "mode": "uniform", "absent_key_policy": "uniform_fallback"
                    }
                },
                "default_fanout": None
            }
        ]
    }

    iterator = dg.sample({"users": [0]}, json.dumps(plan), fused=False)

    events = []
    for event in iterator:
        events.append(event)

    # Verify NO features returned
    feature_events = [e for e in events if e["type"] == "feature"]
    assert len(feature_events) == 0, "Standalone mode should not return features"

    # Verify Topology
    edge_events = [e for e in events if e["type"] == "edge"]
    assert len(edge_events) > 0

    # Verify Node Mapping
    node_events = [e for e in events if e["type"] == "node"]
    assert len(node_events) > 0

def test_fetch_features(orders_graph):
    dg = diskgraph_py.SamplerEngine(orders_graph)

    # Fetch features for User 0 and Order 0 (if exists)
    # We construct a batch request
    req = [
        {
            "node_type": "users",
            "node_ids": [0, 1],
            "feature_names": [] # All features
        }
    ]

    iterator = dg.fetch_features(req)

    events = []
    for event in iterator:
        events.append(event)

    # Validation
    feature_events = [e for e in events if e["type"] == "feature"]
    assert len(feature_events) > 0

    # Check Batch Content
    batch = feature_events[0]["batch"]
    assert isinstance(batch, pa.RecordBatch)
    assert batch.num_rows > 0

    for dtype in (np.dtype("uint64"), np.dtype("uint64").newbyteorder("S")):
        req[0]["node_ids"] = np.array([0, 2, 1], dtype=dtype)[::2]
        buffered = [e["batch"] for e in dg.fetch_features(req) if e["type"] == "feature"]
        assert pa.Table.from_batches(buffered).equals(
            pa.Table.from_batches([e["batch"] for e in feature_events])
        )

    # Check Error Handling (Bad Type)
    bad_req = [{"node_type": "invalid_type", "node_ids": [0], "feature_names": []}]
    iter_bad = dg.fetch_features(bad_req)
    with pytest.raises(DiskgraphConfigError, match="Unknown node type"):
        for _ in iter_bad: pass

def test_fused_sampling_2hop_consistency(orders_graph):
    dg = diskgraph_py.SamplerEngine(orders_graph)

    # User -> Orders -> Merchants
    plan = {
        "layers": [
            {
                "fanouts": {
                    "orders_parquet_user_id_to_users_user_id_reverse": {
                        "fanout": 5, "mode": "uniform", "absent_key_policy": "uniform_fallback"
                    }
                },
                "default_fanout": None
            },
            {
                "fanouts": {
                    "orders_parquet_merchant_id_to_merchants_merchant_id": {
                        "fanout": 5, "mode": "uniform", "absent_key_policy": "uniform_fallback"
                    }
                },
                "default_fanout": None
            }
        ]
    }

    iterator = dg.sample({"users": [0]}, json.dumps(plan), fused=True)

    # Track counts per type
    node_counts = {} # type_id -> total_rows
    feature_counts = {} # type_id -> total_rows

    for event in iterator:
        if event["type"] == "node":
            tid = event["type_id"]
            node_counts[tid] = node_counts.get(tid, 0) + event["batch"].num_rows
        elif event["type"] == "feature":
            tid = event["type_id"]
            feature_counts[tid] = feature_counts.get(tid, 0) + event["batch"].num_rows

    # Verify strict 1:1 mapping
    # Every node in the topology MUST have a corresponding feature row
    for tid, count in node_counts.items():
        assert tid in feature_counts, f"Missing features for type {tid}"
        assert feature_counts[tid] == count, f"Mismatch for type {tid}: {count} nodes vs {feature_counts[tid]} features"

def test_concurrency_gil(orders_graph):
    dg = diskgraph_py.SamplerEngine(orders_graph)

    def worker():
        # Simple 1-hop
        plan = { "layers": [{ "fanouts": { "orders_parquet_user_id_to_users_user_id_reverse": { "fanout": 5, "mode": "uniform", "absent_key_policy": "uniform_fallback" } }, "default_fanout": None }] }

        # Run multiple queries per thread
        for _ in range(5):
            iterator = dg.sample({"users": [0]}, json.dumps(plan), fused=True)
            count = 0
            for _ in iterator:
                count += 1
            assert count > 0

    threads = []
    start = time.time()
    for _ in range(4):
        t = threading.Thread(target=worker)
        t.start()
        threads.append(t)

    for t in threads:
        t.join()
    end = time.time()

    # If GIL was held, this would be serial and slow.
    # 4 threads * 5 reqs = 20 reqs.
    # Should be fast.
    print(f"Concurrency test took {end - start:.2f}s")

def test_invalid_plan(orders_graph):
    dg = diskgraph_py.SamplerEngine(orders_graph)
    with pytest.raises(DiskgraphConfigError):
        dg.sample({"users": [0]}, "{invalid_json", fused=True)

def test_temporal_sampling(orders_graph):
    dg = diskgraph_py.SamplerEngine(orders_graph)

    # Simple 1-hop plan
    plan = {
        "layers": [
            {
                "fanouts": {
                    "orders_parquet_user_id_to_users_user_id_reverse": {
                        "fanout": 5, "mode": "uniform", "absent_key_policy": "uniform_fallback"
                    }
                },
                "default_fanout": None
            }
        ]
    }

    # Pass seed_timestamps (epoch microseconds)
    timestamps = {"users": [1609459200000000]} # Jan 1 2021

    iterator = dg.sample(
        {"users": [0]},
        json.dumps(plan),
        fused=True,
        seed_timestamps=timestamps
    )

    events = []
    for event in iterator:
        events.append(event)

    # Basic verification that it runs without error
    types = [e["type"] for e in events]
    assert "stats" in types
    stats_event = next(e for e in events if e["type"] == "stats")
    stats = json.loads(stats_event["stats"])
    assert "total_nodes" in stats


def test_temporal_query_shares_multihop_rows_between_sequences_and_aggregates(orders_graph):
    engine = diskgraph_py.SamplerEngine(orders_graph)
    root_ids = engine.lookup_node_ids("users", pa.array(["u1", "u2"]))
    plan = {
        "frames": [
            {
                "name": "orders",
                "root_type": "users",
                "path": [
                    {
                        "relation": "orders_parquet_user_id_to_users_user_id_reverse",
                        "destination_type": "orders_parquet",
                    }
                ],
                "time_column": "timestamp",
                "start_seconds": None,
                "stop_seconds": 0,
                "distinct": True,
                "columns": ["order_id", "amount", "channel", "merchant_id"],
            },
            {
                "name": "merchants",
                "root_type": "users",
                "path": [
                    {
                        "relation": "orders_parquet_user_id_to_users_user_id_reverse",
                        "destination_type": "orders_parquet",
                    },
                    {
                        "relation": "orders_parquet_merchant_id_to_merchants_merchant_id",
                        "destination_type": "merchants",
                    },
                ],
                "time_column": None,
                "start_seconds": None,
                "stop_seconds": None,
                "distinct": True,
                "columns": ["merchant_id"],
            },
        ],
        "sequences": [
            {
                "name": "recent_orders",
                "frame": "orders",
                "columns": ["order_id", "amount", "channel"],
                "order": "ascending",
                "limit": None,
            }
        ],
        "aggregates": [
            {
                "name": "spend",
                "frame": "orders",
                "groups": [],
                "operation": "sum",
                "column": "amount",
            },
            {
                "name": "mean_spend_by_channel",
                "frame": "orders",
                "groups": [
                    {
                        "keys": ["channel"],
                        "values": [
                            {"name": "channel_spend", "operation": "sum", "column": "amount"}
                        ],
                    }
                ],
                "operation": "mean",
                "column": "channel_spend",
            },
            {
                "name": "merchant_count",
                "frame": "merchants",
                "groups": [],
                "operation": "count_distinct",
                "column": "merchant_id",
            },
        ],
    }

    # Jan 4 UTC in seconds. The fixture's timestamp input is microseconds but
    # DiskGraph's temporal edge metadata decodes it to epoch seconds.
    result = engine.query_temporal(
        {"users": root_ids},
        {"users": [1609718400, 1609718400]},
        json.dumps(plan),
    )

    sequence = result["sequences"][0]
    assert sequence["offsets"] == [0, 2, 3]
    assert sequence["batch"].column("order_id").to_pylist() == ["o1", "o3", "o2"]
    aggregates = {item["name"]: item["values"] for item in result["aggregates"]}
    assert aggregates == {
        "spend": [30.0, 30.0],
        "mean_spend_by_channel": [30.0, 30.0],
        "merchant_count": [1.0, 1.0],
    }
    assert result["stats"]["frames_materialized"] == 2
    assert result["stats"]["rows_materialized"] == 5
    assert set(result["timings_ns"]) == {
        "traversal",
        "decode_and_select",
        "sequence_assembly",
        "aggregation",
        "total",
    }

    model_result = engine.query_temporal(
        {"users": root_ids},
        {"users": [1609718400, 1609718400]},
        json.dumps(plan),
        output_format="model",
    )
    model_sequence = model_result["sequences"][0]
    assert isinstance(model_sequence["offsets"], pa.UInt64Array)
    assert isinstance(model_sequence["node_ids"], pa.UInt64Array)
    assert isinstance(model_sequence["timestamps"], pa.Int64Array)
    assert model_sequence["offsets"].to_pylist() == [0, 2, 3]
    assert model_sequence["timestamps"].to_pylist() == [1609459200, 1609632000, 1609545600]
    model_aggregates = {
        item["name"]: item["values"].to_pylist() for item in model_result["aggregates"]
    }
    assert model_aggregates == aggregates

    length_plan = {
        **plan,
        "sequences": [
            *plan["sequences"],
            {**plan["sequences"][0], "name": "one_order", "limit": 1},
        ],
        "aggregates": [],
    }
    length_cutoffs = [1609545600, 1609545600]  # Jan 2, inclusive upper bound.
    filtered = engine.query_temporal(
        {"users": root_ids},
        {"users": length_cutoffs},
        json.dumps(length_plan),
        output_format="model",
    )
    length_result = engine.query_temporal_lengths(
        {"users": root_ids},
        {"users": length_cutoffs},
        json.dumps(length_plan),
    )
    expected_lengths = [
        [
            stop - start
            for start, stop in zip(
                sequence["offsets"].to_pylist()[:-1],
                sequence["offsets"].to_pylist()[1:],
                strict=True,
            )
        ]
        for sequence in filtered["sequences"]
    ]
    assert expected_lengths == [[1, 1], [1, 1]]
    assert len(length_result["sequences"]) == 2
    assert length_result["sequences"][0]["name"] == "recent_orders"
    assert isinstance(length_result["sequences"][0]["lengths"], pa.UInt64Array)
    assert [item["lengths"].to_pylist() for item in length_result["sequences"]] == (
        expected_lengths
    )
    assert length_result["stats"]["frames_counted"] == 1
    assert length_result["stats"]["rows_considered"] == 3
    # This legacy-style fixture does not materialize destination sort keys, so
    # exact length filtering exercises the one-column rowpack fallback.
    assert length_result["stats"]["sort_key_timestamps"] == 0
    assert length_result["stats"]["rowpack_timestamps"] == 3
    assert set(length_result["timings_ns"]) == {"traversal", "time_filter", "total"}

    with pytest.raises(DiskgraphConfigError, match="output_format"):
        engine.query_temporal(
            {"users": root_ids},
            {"users": [1609718400, 1609718400]},
            json.dumps(plan),
            output_format="not-a-format",
        )


def test_temporal_query_filters_sort_keys_before_rowpack_decode(sorted_orders_graph):
    engine = diskgraph_py.SamplerEngine(sorted_orders_graph)
    roots = engine.lookup_node_ids("users", pa.array(["u1", "u2"]))
    plan = {
        "frames": [{
            "name": "orders", "root_type": "users",
            "path": [{
                "relation": "orders_parquet_user_id_to_users_user_id_reverse",
                "destination_type": "orders_parquet",
            }],
            "time_column": "timestamp", "start_seconds": None, "stop_seconds": 0,
            "distinct": True, "columns": ["order_id", "amount"],
        }],
        "sequences": [{
            "name": "history", "frame": "orders", "columns": ["order_id"],
            "order": "ascending", "limit": None,
        }],
        "aggregates": [{
            "name": "spend", "frame": "orders", "groups": [],
            "operation": "sum", "column": "amount",
        }],
    }
    cutoffs = [1609545600, 1609545600]  # Jan 2, inclusive.
    result = engine.query_temporal(
        {"users": roots}, {"users": cutoffs}, json.dumps(plan),
    )
    assert result["sequences"][0]["offsets"] == [0, 1, 2]
    assert result["sequences"][0]["batch"].column("order_id").to_pylist() == ["o1", "o2"]
    assert result["aggregates"][0]["values"] == [10.0, 30.0]
    # Binary-search probes do not unpack edges; the future edge is skipped.
    assert result["stats"]["edges_visited"] == 2
    assert result["stats"]["rows_decoded"] == 2


@pytest.mark.parametrize("node_type,pattern,arrow_type", [
    ("signed_ids", [-5, 7, 999], pa.int64()),
    ("unsigned_ids", [7, 2**63 + 1, 99], pa.uint64()),
    ("string_ids", ["  a ", "0xAB", "missing"], pa.string()),
    ("bytes_ids", [b"\x00\xff", b"raw", b"missing"], pa.binary()),
    ("uuid_ids", ["00000000-0000-0000-0000-000000000001",
                  "00000000-0000-0000-0000-000000000002"], pa.string()),
    ("decimal128_ids", [Decimal("123.0000"), Decimal("7.0000"),
                        Decimal("999.0000")], pa.decimal128(38, 4)),
])
def test_parallel_pk_lookup_preserves_arrow_views(
        typed_primary_key_graph, node_type, pattern, arrow_type):
    serial = diskgraph_py.SamplerEngine(typed_primary_key_graph, num_threads=1)
    parallel = diskgraph_py.SamplerEngine(typed_primary_key_graph, num_threads=4)
    # Uneven worker partitions and nonzero Arrow offsets must retain exact order,
    # repeated keys, verified missing keys and integer/decimal physical types.
    values = pa.array([pattern[0]] + [pattern[i % len(pattern)] for i in range(4097)]
                      + [pattern[0]], type=arrow_type).slice(1, 4097)
    assert parallel.lookup_node_ids(node_type, values) == serial.lookup_node_ids(node_type, values)


def test_parallel_pk_lookup_preserves_first_error(typed_primary_key_graph):
    serial = diskgraph_py.SamplerEngine(typed_primary_key_graph, num_threads=1)
    parallel = diskgraph_py.SamplerEngine(typed_primary_key_graph, num_threads=4)
    values = [7] * 4097
    values[101] = values[2800] = None
    errors = []
    for engine in [serial, parallel]:
        with pytest.raises(DiskgraphDataError) as error:
            engine.lookup_node_ids("signed_ids", pa.array(values, type=pa.int64()))
        errors.append(str(error.value))
    assert errors[0] == errors[1] == "null primary key at batch offset 101"
