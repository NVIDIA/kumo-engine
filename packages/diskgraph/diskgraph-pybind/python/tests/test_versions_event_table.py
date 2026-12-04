# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import diskgraph
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

UNKNOWN_TABLE = "the index has no node table with this name"
NEW_ROW = "new rows (P6) are planned for Stage 3"
OLD_VALUE_MISMATCH = "an old_value differs from the value before the change"
SNAPSHOT_SPEC = "snapshot input is not built yet: the snapshot form is pending with the customer"

ROLES = {
    "key": "row_key",
    "column": "field",
    "old_value": "before",
    "new_value": "after",
    "changed_at": "at",
}
SNAPSHOTS = {"snapshots": {"paths": ["snapshots.parquet"], "snapshot_time": "snapshot_ts"}}

# 6 users:
# - user 1: status active -> suspended @ 1000 (coalesced with score 1.5 -> 9.0),
#           then status suspended -> closed @ 2000 (score stays 9.0 in forward_filled)
# - user 2: score 2.5 -> 7.5 @ 1500 (status stays active in forward_filled)
# - users 3..6: unmutated (only v0 @ 0)
USER_IDS = [1, 2, 3, 4, 5, 6]
USER_COUNTRIES = ["US", "UK", "DE", "JP", "FR", "CA"]
USER_STATUSES = ["active", "active", "trial", "active", "vip", "active"]
USER_SCORES = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
ORDER_IDS = [101, 102, 103, 104, 105, 106]
ORDER_AMOUNTS = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]

CHANGES = [
    (1, "status", "active", "suspended", 1_000),
    (1, "score", "1.5", "9.0", 1_000),
    (1, "status", "suspended", "closed", 2_000),
    (2, "score", "2.5", "7.5", 1_500),
]


def _write_dataset(root: Path) -> tuple[Path, Path]:
    users_path = root / "users.parquet"
    orders_path = root / "orders.parquet"
    pq.write_table(
        pa.table({
            "id": pa.array(USER_IDS, pa.int64()),
            "country": pa.array(USER_COUNTRIES, pa.string()),
            "status": pa.array(USER_STATUSES, pa.string()),
            "score": pa.array(USER_SCORES, pa.float64()),
        }),
        users_path,
    )
    pq.write_table(
        pa.table({
            "id": pa.array(ORDER_IDS, pa.int64()),
            "user_id": pa.array(USER_IDS, pa.int64()),
            "amount": pa.array(ORDER_AMOUNTS, pa.float64()),
        }),
        orders_path,
    )
    return users_path, orders_path


def _graph_config(
    users_path: Path,
    orders_path: Path | None = None,
    *,
    data_version: str | None = None,
    num_shards: int = 2,
) -> str:
    users_table: dict = {
        "name": "users",
        "primary_key": "id",
        "columns": [
            {"name": "id", "ingested_dtype": "int64"},
            {"name": "country", "ingested_dtype": "string", "semantic_type": "categorical"},
            {"name": "status", "ingested_dtype": "string", "semantic_type": "categorical"},
            {"name": "score", "ingested_dtype": "float64", "semantic_type": "numerical"},
        ],
        "source": {"type": "parquet", "paths": [str(users_path)]},
    }
    if data_version is not None:
        users_table["data_version"] = data_version

    tables = [users_table]
    if orders_path is not None:
        orders_table: dict = {
            "name": "orders",
            "primary_key": "id",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "user_id", "ingested_dtype": "int64"},
                {"name": "amount", "ingested_dtype": "float64", "semantic_type": "numerical"},
            ],
            "fkeys": [
                {"src_column": "user_id", "dst_table": "users"},
            ],
            "source": {"type": "parquet", "paths": [str(orders_path)]},
        }
        if data_version is not None:
            orders_table["data_version"] = data_version
        tables.append(orders_table)

    return json.dumps({
        "dataset_name": "event_table_test",
        "num_shards": num_shards,
        "tables": tables,
    })


def _write_history(path: Path, changes: list[tuple], table: str = "users") -> str:
    keys, columns, old, new, at = (list(values) for values in zip(*changes))
    pq.write_table(
        pa.table({
            "row_key": pa.array(keys, pa.int64()),
            "field": pa.array(columns, pa.string()),
            "before": pa.array(old, pa.string()),
            "after": pa.array(new, pa.string()),
            "at": pa.array(at, pa.timestamp("s")),
        }),
        path,
    )
    return json.dumps({"tables": {table: {"audit_log": {"paths": [str(path)], **ROLES}}}})


def _read_event_rows(paths: list[str]) -> list[tuple[int, int, str | None, float | None]]:
    rows: list[tuple[int, int, str | None, float | None]] = []
    for path in paths:
        table = pq.read_table(path)
        ids = table.column("id").to_pylist()
        ts = table.column("at").cast(pa.timestamp("s")).cast(pa.int64()).to_pylist()
        statuses = table.column("status").to_pylist()
        scores = table.column("score").to_pylist()
        for row in zip(ids, ts, statuses, scores):
            rows.append(row)
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows


def _refusal(error: pytest.ExceptionInfo) -> tuple[str, dict]:
    first, report = str(error.value).split("\n", 1)
    return first, json.loads(report)


def _find_relation(engine: diskgraph.SamplerEngine, src_type: str, dst_type: str) -> str:
    mapping = json.loads(engine.get_type_mapping())
    for rel in mapping["edge_relations"]:
        if rel["src_type"] == src_type and rel["dst_type"] == dst_type:
            return rel["name"]
    raise AssertionError(
        f"no relation {src_type!r} -> {dst_type!r} in {mapping['edge_relations']!r}"
    )


def _sample_features(
    engine: diskgraph.SamplerEngine,
    seed_nodes: dict[str, list[int]],
    plan: dict,
    *,
    seed_timestamps: dict[str, list[int]] | None = None,
    seed_timestamp_unit: diskgraph.TimeUnit | None = None,
) -> dict[str, pa.Table]:
    mapping = json.loads(engine.get_type_mapping())
    node_types = mapping["node_types"]
    batches_by_type: dict[str, list[pa.RecordBatch]] = {}
    iterator = engine.sample(
        seed_nodes,
        json.dumps(plan),
        fused=True,
        seed_timestamps=seed_timestamps,
        swap_edge_direction=False,
        seed_timestamp_unit=seed_timestamp_unit,
    )
    for event in iterator:
        if event["type"] == "feature":
            ntype = node_types[event["type_id"]]
            batches_by_type.setdefault(ntype, []).append(event["batch"])
    return {
        ntype: pa.Table.from_batches(batches)
        for ntype, batches in batches_by_type.items()
    }


def _expected_user_state(user_id: int, tau: int) -> tuple[int, str, str, float]:
    idx = USER_IDS.index(user_id)
    country = USER_COUNTRIES[idx]
    status = USER_STATUSES[idx]
    score = USER_SCORES[idx]
    if user_id == 1:
        if tau >= 2_000:
            return (1, country, "closed", 9.0)
        if tau >= 1_000:
            return (1, country, "suspended", 9.0)
    elif user_id == 2:
        if tau >= 1_500:
            return (2, country, "active", 7.5)
    return (user_id, country, status, score)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("event_table_data")
    users_path, orders_path = _write_dataset(root)
    audit_path = root / "audit.parquet"
    history_json = _write_history(audit_path, CHANGES)
    return {
        "root": root,
        "users": users_path,
        "orders": orders_path,
        "audit": audit_path,
        "history": history_json,
    }


# ---------------------------------------------------------------------------
# 1. materialize_event_tables API tests
# ---------------------------------------------------------------------------


def test_materialize_event_tables_forward_filled_default(dataset, tmp_path):
    base_bytes_before = dataset["users"].read_bytes()
    out_dir = tmp_path / "events"
    raw = diskgraph.materialize_event_tables(
        _graph_config(dataset["users"], dataset["orders"]),
        dataset["history"],
        str(out_dir),
        partitions=4,
    )
    payload = json.loads(raw)
    assert set(payload.keys()) == {"config", "report"}

    # Base parquet is untouched on disk.
    assert dataset["users"].read_bytes() == base_bytes_before

    report = payload["report"]
    assert report["status"] == "ok"
    assert report["refusals"] == {}
    summary = report["tables"]["users"]
    assert summary["event_table"] == "users__events"
    assert summary["layout"] == "forward_filled"
    assert summary["mutated_columns"] == ["status", "score"]
    assert summary["base_rows"] == 6
    assert summary["changes"] == 4
    # 6 v0 rows + 2 coalesced changes for user 1 + 1 change for user 2 = 9
    assert summary["event_rows"] == 9
    assert summary["versioned_nodes"] == 2
    assert summary["v0_timestamp"] == 0
    # PyArrow stores timestamp("s") using Parquet's TIMESTAMP_MILLIS logical type.
    assert summary["timestamp_unit"] == "ms"
    assert len(summary["paths"]) >= 1
    assert all(Path(p).exists() for p in summary["paths"])

    # Rewritten config drops mutated columns from base table and adds event table.
    tables_by_name = {t["name"]: t for t in payload["config"]["tables"]}
    assert [c["name"] for c in tables_by_name["users"]["columns"]] == ["id", "country"]
    ev_table = tables_by_name["users__events"]
    assert ev_table["primary_key"] is None
    assert ev_table["create_time"] == "at"
    assert [c["name"] for c in ev_table["columns"]] == ["id", "at", "status", "score"]
    assert len(ev_table["fkeys"]) == 1
    assert ev_table["fkeys"][0]["dst_table"] == "users"
    assert ev_table["fkeys"][0]["reverse"]["time"]["column"] == "at"

    # Forward-filled rows carry forward unchanged mutated columns.
    assert _read_event_rows(summary["paths"]) == [
        (1, 0, "active", 1.5),
        (1, 1_000, "suspended", 9.0),
        (1, 2_000, "closed", 9.0),
        (2, 0, "active", 2.5),
        (2, 1_500, "active", 7.5),
        (3, 0, "trial", 3.5),
        (4, 0, "active", 4.5),
        (5, 0, "vip", 5.5),
        (6, 0, "active", 6.5),
    ]


def test_materialize_event_tables_sparse_custom_suffix_and_partitions(dataset, tmp_path):
    out_dir = tmp_path / "events_sparse"
    raw = diskgraph.materialize_event_tables(
        _graph_config(dataset["users"]),
        dataset["history"],
        str(out_dir),
        layout="sparse",
        table_suffix="__history",
        partitions=2,
    )
    payload = json.loads(raw)
    summary = payload["report"]["tables"]["users"]
    assert summary["event_table"] == "users__history"
    assert summary["layout"] == "sparse"
    assert len(summary["paths"]) <= 2
    assert (out_dir / "users__history").is_dir()

    tables_by_name = {t["name"]: t for t in payload["config"]["tables"]}
    assert "users__history" in tables_by_name
    assert "users__events" not in tables_by_name

    # Sparse layout keeps full v0 rows and nulls unchanged columns on updates.
    assert _read_event_rows(summary["paths"]) == [
        (1, 0, "active", 1.5),
        (1, 1_000, "suspended", 9.0),
        (1, 2_000, "closed", None),
        (2, 0, "active", 2.5),
        (2, 1_500, None, 7.5),
        (3, 0, "trial", 3.5),
        (4, 0, "active", 4.5),
        (5, 0, "vip", 5.5),
        (6, 0, "active", 6.5),
    ]


# ---------------------------------------------------------------------------
# 2. ingest_with_history(mode="event_table") + temp cleanup + schema check
# ---------------------------------------------------------------------------


def test_ingest_with_history_event_table_temp_cleanup_and_schema(dataset, tmp_path):
    base_bytes_before = dataset["users"].read_bytes()
    index_dir = tmp_path / "index"
    before_entries = set(tmp_path.iterdir())

    raw = diskgraph.ingest_with_history(
        _graph_config(dataset["users"], dataset["orders"]),
        dataset["history"],
        str(index_dir),
        mode="event_table",
        event_tables_dir=None,
    )
    result = json.loads(raw)
    assert set(result.keys()) == {"ingest", "event_tables", "config"}
    assert result["event_tables"]["status"] == "ok"
    assert result["event_tables"]["tables"]["users"]["event_table"] == "users__events"

    # Base Parquet file untouched on disk.
    assert dataset["users"].read_bytes() == base_bytes_before

    # No dangling temp directories left in parent dir or index dir.
    after_entries = set(tmp_path.iterdir())
    assert after_entries - before_entries == {index_dir}
    assert not (index_dir / "versions").exists()
    assert not any(p.name.startswith(".tmp") for p in tmp_path.iterdir())
    assert not any(p.name.startswith(".tmp") for p in index_dir.iterdir())

    # Mutated columns removed from base table in index_metadata.json, diskgraph_config.json,
    # and stored node data.
    meta = json.loads(diskgraph.read_index_metadata(str(index_dir)))
    meta_node_types = {t["name"] for t in meta["node_types"]}
    assert {"users", "orders", "users__events"} <= meta_node_types
    assert any(
        rel["src_type"] == "users" and rel["dst_type"] == "users__events"
        for rel in meta["edge_relations"]
    )

    diskgraph_cfg = json.loads((index_dir / "diskgraph_config.json").read_text())
    cfg_tables = {t["name"]: t for t in diskgraph_cfg["tables"]}
    assert [c["name"] for c in cfg_tables["users"]["columns"]] == ["id", "country"]
    assert [c["name"] for c in cfg_tables["users__events"]["columns"]] == [
        "id",
        "at",
        "status",
        "score",
    ]

    # Verify stored node schema on base table omits mutated columns.
    engine = diskgraph.SamplerEngine(str(index_dir))
    user_nids = engine.lookup_node_ids("users", pa.array([1], pa.int64()))
    [user_batch] = [
        ev["batch"]
        for ev in engine.fetch_features([{
            "node_type": "users",
            "node_ids": user_nids,
            "feature_names": [],
        }])
        if ev["type"] == "feature"
    ]
    assert user_batch.schema.names == ["id", "country"]


def test_ingest_with_history_event_table_explicit_dir(dataset, tmp_path):
    index_dir = tmp_path / "index"
    events_dir = tmp_path / "persisted_events"

    raw = diskgraph.ingest_with_history(
        _graph_config(dataset["users"], dataset["orders"]),
        dataset["history"],
        str(index_dir),
        mode="event_table",
        event_tables_dir=str(events_dir),
        partitions=2,
    )
    result = json.loads(raw)
    summary = result["event_tables"]["tables"]["users"]
    assert (events_dir / "users__events").is_dir()
    assert all(Path(p).exists() and Path(p).is_relative_to(events_dir) for p in summary["paths"])
    assert (index_dir / "index_metadata.json").exists()


# ---------------------------------------------------------------------------
# 3. End-to-end SamplerEngine verification + PR #594 cross-check oracle
# ---------------------------------------------------------------------------


def test_sampler_engine_point_in_time_trajectory_and_versions_oracle(dataset, tmp_path):
    cfg = _graph_config(dataset["users"], dataset["orders"], data_version="v1")
    event_index = tmp_path / "event_index"
    versions_index = tmp_path / "versions_index"

    diskgraph.ingest_with_history(
        cfg,
        dataset["history"],
        str(event_index),
        mode="event_table",
    )
    diskgraph.ingest_with_history(
        cfg,
        dataset["history"],
        str(versions_index),
        mode="versions",
    )

    ev_engine = diskgraph.SamplerEngine(str(event_index))
    ver_engine = diskgraph.SamplerEngine(str(versions_index))

    ev_orders_to_users = _find_relation(ev_engine, "orders", "users")
    ev_users_to_events = _find_relation(ev_engine, "users", "users__events")
    ver_orders_to_users = _find_relation(ver_engine, "orders", "users")

    ev_order_nids = ev_engine.lookup_node_ids("orders", pa.array(ORDER_IDS, pa.int64()))
    ver_order_nids = ver_engine.lookup_node_ids("orders", pa.array(ORDER_IDS, pa.int64()))
    ev_user_nids = ev_engine.lookup_node_ids("users", pa.array(USER_IDS, pa.int64()))
    assert all(nid is not None for nid in ev_order_nids)
    assert all(nid is not None for nid in ver_order_nids)
    assert all(nid is not None for nid in ev_user_nids)

    # 2-hop point-in-time plan on event_table index: orders -> users -> users__events (fanout=1)
    ev_pit_plan = {
        "layers": [
            {
                "fanouts": {
                    ev_orders_to_users: {
                        "fanout": 1,
                        "mode": "temporal_most_recent",
                        "absent_key_policy": "uniform_fallback",
                    }
                },
                "default_fanout": None,
            },
            {
                "fanouts": {
                    ev_users_to_events: {
                        "fanout": 1,
                        "mode": "temporal_most_recent",
                        "absent_key_policy": "reject_plan",
                    }
                },
                "default_fanout": None,
            },
        ]
    }
    # 1-hop point-in-time plan on PR #594 versions index: orders -> users
    ver_pit_plan = {
        "layers": [
            {
                "fanouts": {
                    ver_orders_to_users: {
                        "fanout": 1,
                        "mode": "temporal_most_recent",
                        "absent_key_policy": "uniform_fallback",
                    }
                },
                "default_fanout": None,
            }
        ]
    }

    # Test every regime: before t1, at t1, at user 2's change, just before t2, at t2, after t2.
    for tau in [500, 1_000, 1_500, 1_999, 2_000, 5_000]:
        for idx, uid in enumerate(USER_IDS):
            ev_feats = _sample_features(
                ev_engine,
                {"orders": [ev_order_nids[idx]]},
                ev_pit_plan,
                seed_timestamps={"orders": [tau]},
                seed_timestamp_unit=diskgraph.TimeUnit.Seconds,
            )
            users_tbl = ev_feats["users"]
            events_tbl = ev_feats["users__events"]
            assert users_tbl.num_rows == 1
            assert events_tbl.num_rows == 1
            ev_state = (
                users_tbl.column("id")[0].as_py(),
                users_tbl.column("country")[0].as_py(),
                events_tbl.column("status")[0].as_py(),
                events_tbl.column("score")[0].as_py(),
            )
            assert events_tbl.column("id")[0].as_py() == uid
            assert ev_state == _expected_user_state(uid, tau), (
                f"event_table mismatch for user={uid} tau={tau}: got {ev_state}"
            )

            # Cross-check oracle against PR #594 mode="versions".
            ver_feats = _sample_features(
                ver_engine,
                {"orders": [ver_order_nids[idx]]},
                ver_pit_plan,
                seed_timestamps={"orders": [tau]},
                seed_timestamp_unit=diskgraph.TimeUnit.Seconds,
            )
            ver_users = ver_feats["users"]
            assert ver_users.num_rows == 1
            ver_state = (
                ver_users.column("id")[0].as_py(),
                ver_users.column("country")[0].as_py(),
                ver_users.column("status")[0].as_py(),
                ver_users.column("score")[0].as_py(),
            )
            assert ev_state == ver_state, (
                f"oracle mismatch for user={uid} tau={tau}: "
                f"event_table={ev_state} vs versions={ver_state}"
            )

    # Trajectory sampling (fanout=4) from user 1 returns full sequence of transitions up to tau.
    traj_plan = {
        "layers": [
            {
                "fanouts": {
                    ev_users_to_events: {
                        "fanout": 4,
                        "mode": "temporal_most_recent",
                        "absent_key_policy": "reject_plan",
                    }
                },
                "default_fanout": None,
            }
        ]
    }
    expected_trajectories = {
        500: [(0, "active", 1.5)],
        1_500: [(0, "active", 1.5), (1_000, "suspended", 9.0)],
        5_000: [(0, "active", 1.5), (1_000, "suspended", 9.0), (2_000, "closed", 9.0)],
    }
    for tau, expected_seq in expected_trajectories.items():
        feats = _sample_features(
            ev_engine,
            {"users": [ev_user_nids[0]]},
            traj_plan,
            seed_timestamps={"users": [tau]},
            seed_timestamp_unit=diskgraph.TimeUnit.Seconds,
        )
        ev_tbl = feats["users__events"]
        got_seq = sorted(
            zip(
                ev_tbl.column("at").cast(pa.int64()).to_pylist(),
                ev_tbl.column("status").to_pylist(),
                ev_tbl.column("score").to_pylist(),
            ),
            key=lambda r: r[0],
        )
        assert got_seq == expected_seq, f"trajectory mismatch at tau={tau}: {got_seq}"


def test_uniform_sampling_fetch_features_and_col_stats_on_event_table(dataset, tmp_path):
    cfg = _graph_config(dataset["users"], dataset["orders"], data_version="v1")
    event_index = tmp_path / "event_index"
    diskgraph.ingest_with_history(
        cfg,
        dataset["history"],
        str(event_index),
        mode="event_table",
    )

    engine = diskgraph.SamplerEngine(str(event_index))
    orders_to_users = _find_relation(engine, "orders", "users")
    users_to_events = _find_relation(engine, "users", "users__events")
    order_nids = engine.lookup_node_ids("orders", pa.array(ORDER_IDS, pa.int64()))
    user_nids = engine.lookup_node_ids("users", pa.array(USER_IDS, pa.int64()))

    # Uniform sampling works on event_table index with no refusal.
    uniform_plan = {
        "layers": [
            {
                "fanouts": {
                    orders_to_users: {
                        "fanout": 1,
                        "mode": "uniform",
                        "absent_key_policy": "uniform_fallback",
                    }
                },
                "default_fanout": None,
            },
            {
                "fanouts": {
                    users_to_events: {
                        "fanout": 2,
                        "mode": "uniform",
                        "absent_key_policy": "uniform_fallback",
                    }
                },
                "default_fanout": None,
            },
        ]
    }
    uniform_feats = _sample_features(engine, {"orders": order_nids}, uniform_plan)
    assert uniform_feats["users"].num_rows == len(USER_IDS)
    assert uniform_feats["users__events"].num_rows >= len(USER_IDS)

    # fetch_features works on BOTH users and users__events without refusal.
    user_batches = [
        ev["batch"]
        for ev in engine.fetch_features([{
            "node_type": "users",
            "node_ids": user_nids,
            "feature_names": ["id", "country"],
        }])
        if ev["type"] == "feature"
    ]
    user_tbl = pa.Table.from_batches(user_batches)
    assert user_tbl.column("id").to_pylist() == USER_IDS
    assert user_tbl.column("country").to_pylist() == USER_COUNTRIES

    # Fetch all 9 event rows directly from users__events.
    event_node_ids = list(range(9))
    event_batches = [
        ev["batch"]
        for ev in engine.fetch_features([{
            "node_type": "users__events",
            "node_ids": event_node_ids,
            "feature_names": ["id", "status", "score"],
        }])
        if ev["type"] == "feature"
    ]
    event_tbl = pa.Table.from_batches(event_batches)
    assert event_tbl.num_rows == 9
    assert "suspended" in set(event_tbl.column("status").to_pylist())
    assert "closed" in set(event_tbl.column("status").to_pylist())

    # Column stats on users__events include audit-only category values ("suspended", "closed").
    col_stats_summary = json.loads((event_index / "col_stats.json").read_text())
    status_counts = dict(col_stats_summary["users__events"]["status"]["category_counts"])
    assert status_counts["suspended"] == 1
    assert status_counts["closed"] == 1

    # Verify read_col_stats API for users__events directly (inherits data_version from users).
    kumo_stats_raw = diskgraph.read_col_stats(str(event_index), "users__events", "full")
    assert kumo_stats_raw is not None
    assert "suspended" in kumo_stats_raw
    assert "closed" in kumo_stats_raw


def test_ingest_with_history_event_table_snapshot_integrity_and_kumo_col_stats(dataset, tmp_path):
    cfg = _graph_config(dataset["users"], dataset["orders"], data_version="v1")
    index = tmp_path / "event_index_integrity"
    diskgraph.ingest_with_history(
        cfg,
        dataset["history"],
        str(index),
        mode="event_table",
        success_marker_content='{"ok": true}',
    )

    assert diskgraph.verify_snapshot_integrity(str(index)) is None
    assert (index / "_SUCCESS").read_text() == '{"ok": true}'
    assert (index / "_MANIFEST.json").exists()

    kumo_stats_raw = diskgraph.read_col_stats(str(index), "users__events", "full")
    assert kumo_stats_raw is not None
    assert "suspended" in kumo_stats_raw
    assert "closed" in kumo_stats_raw


# ---------------------------------------------------------------------------
# 4. Fail-closed refusals + config errors + exports
# ---------------------------------------------------------------------------


def test_fail_closed_refusals_leave_no_output(dataset, tmp_path):
    cfg = _graph_config(dataset["users"], dataset["orders"])

    # UNKNOWN_TABLE
    unknown_spec = _write_history(tmp_path / "unknown.parquet", CHANGES, table="accounts")
    for fn, args in [
        (diskgraph.materialize_event_tables, (cfg, unknown_spec, str(tmp_path / "out_unknown"))),
        (
            diskgraph.ingest_with_history,
            (cfg, unknown_spec, str(tmp_path / "idx_unknown")),
        ),
    ]:
        kwargs = {"mode": "event_table"} if fn is diskgraph.ingest_with_history else {}
        with pytest.raises(diskgraph.DiskgraphDataError) as error:
            fn(*args, **kwargs)
        first, report = _refusal(error)
        assert UNKNOWN_TABLE in first
        assert report["status"] == "refused"
        assert UNKNOWN_TABLE in report["refusals"]
    assert not (tmp_path / "out_unknown").exists()
    assert not (tmp_path / "idx_unknown").exists()

    # NEW_ROW
    new_row_spec = _write_history(
        tmp_path / "new_row.parquet",
        [(99, "status", "active", "suspended", 1_000)],
    )
    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.materialize_event_tables(cfg, new_row_spec, str(tmp_path / "out_new_row"))
    first, report = _refusal(error)
    assert NEW_ROW in first
    assert NEW_ROW in report["refusals"]
    assert not (tmp_path / "out_new_row").exists()

    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.ingest_with_history(
            cfg, new_row_spec, str(tmp_path / "idx_new_row"), mode="event_table"
        )
    assert NEW_ROW in _refusal(error)[0]
    assert not (tmp_path / "idx_new_row").exists()

    # OLD_VALUE_MISMATCH
    mismatch_spec = _write_history(
        tmp_path / "mismatch.parquet",
        [(1, "status", "wrong_before", "suspended", 1_000)],
    )
    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.materialize_event_tables(cfg, mismatch_spec, str(tmp_path / "out_mismatch"))
    first, report = _refusal(error)
    assert OLD_VALUE_MISMATCH in first
    assert OLD_VALUE_MISMATCH in report["refusals"]
    assert not (tmp_path / "out_mismatch").exists()

    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.ingest_with_history(
            cfg, mismatch_spec, str(tmp_path / "idx_mismatch"), mode="event_table"
        )
    assert OLD_VALUE_MISMATCH in _refusal(error)[0]
    assert not (tmp_path / "idx_mismatch").exists()

    # SNAPSHOT_SPEC
    snapshot_spec = json.dumps({"tables": {"users": SNAPSHOTS}})
    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.materialize_event_tables(cfg, snapshot_spec, str(tmp_path / "out_snapshot"))
    assert SNAPSHOT_SPEC in _refusal(error)[0]
    assert not (tmp_path / "out_snapshot").exists()

    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.ingest_with_history(
            cfg, snapshot_spec, str(tmp_path / "idx_snapshot"), mode="event_table"
        )
    assert SNAPSHOT_SPEC in _refusal(error)[0]
    assert not (tmp_path / "idx_snapshot").exists()


def test_invalid_mode_and_layout_raise_config_error(dataset, tmp_path):
    cfg = _graph_config(dataset["users"])
    hist = dataset["history"]

    with pytest.raises(diskgraph.DiskgraphConfigError, match="Unknown history mode"):
        diskgraph.ingest_with_history(cfg, hist, str(tmp_path / "idx_bad_mode"), mode="bogus")
    assert not (tmp_path / "idx_bad_mode").exists()

    with pytest.raises(diskgraph.DiskgraphConfigError, match="unknown event table layout"):
        diskgraph.materialize_event_tables(
            cfg, hist, str(tmp_path / "out_bad_layout"), layout="bogus"
        )
    assert not (tmp_path / "out_bad_layout").exists()

    with pytest.raises(diskgraph.DiskgraphConfigError, match="unknown event table layout"):
        diskgraph.ingest_with_history(
            cfg,
            hist,
            str(tmp_path / "idx_bad_layout"),
            mode="event_table",
            layout="bogus",
        )
    assert not (tmp_path / "idx_bad_layout").exists()


def test_materialize_event_tables_is_exported():
    assert "materialize_event_tables" in diskgraph.__all__
    assert hasattr(diskgraph, "materialize_event_tables")
