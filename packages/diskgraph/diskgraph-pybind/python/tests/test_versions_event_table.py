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
NEW_ROW = "a key with no base row: versions only change existing rows"
OLD_VALUE_MISMATCH = "an old_value differs from the value before the change"
LAST_VALUE_MISMATCH = "the last new_value differs from the stored row"
SNAPSHOT_SPEC = "a snapshot history: build_versions reads only audit logs"
ROLES = {"key": "row_key", "column": "field", "old_value": "before", "new_value": "after", "changed_at": "at"}

USER_IDS = [1, 2, 3, 4]
USER_COUNTRIES = ["US", "UK", "DE", "JP"]
INIT_STATUSES = ["active", "active", "trial", "vip"]
INIT_SCORES = [1.5, 2.5, 3.5, 4.5]
LATEST_STATUSES = ["closed", "active", "trial", "vip"]
LATEST_SCORES = [9.0, 7.5, 3.5, 4.5]
ORDER_IDS = [101, 102, 103, 104]
CHANGES = [
    (1, "status", "active", "suspended", 1_000),
    (1, "score", "1.5", "9.0", 1_000),
    (1, "status", "suspended", "closed", 2_000),
    (2, "score", "2.5", "7.5", 1_500),
]


def _write_users(path: Path, statuses: list[str], scores: list[float]) -> Path:
    pq.write_table(
        pa.table({
            "id": pa.array(USER_IDS, pa.int64()),
            "country": pa.array(USER_COUNTRIES, pa.string()),
            "status": pa.array(statuses, pa.string()),
            "score": pa.array(scores, pa.float64()),
        }),
        path,
    )
    return path


def _write_orders(path: Path) -> Path:
    pq.write_table(
        pa.table({
            "id": pa.array(ORDER_IDS, pa.int64()),
            "user_id": pa.array(USER_IDS, pa.int64()),
            "amount": pa.array([10.0, 20.0, 30.0, 40.0], pa.float64()),
        }),
        path,
    )
    return path


def _graph_config(users_path: Path, orders_path: Path | None = None, *, data_version: str | None = None) -> str:
    users_tbl: dict = {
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
        users_tbl["data_version"] = data_version
    tables = [users_tbl]
    if orders_path is not None:
        orders_tbl: dict = {
            "name": "orders",
            "primary_key": "id",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "user_id", "ingested_dtype": "int64"},
                {"name": "amount", "ingested_dtype": "float64", "semantic_type": "numerical"},
            ],
            "fkeys": [{"src_column": "user_id", "dst_table": "users"}],
            "source": {"type": "parquet", "paths": [str(orders_path)]},
        }
        if data_version is not None:
            orders_tbl["data_version"] = data_version
        tables.append(orders_tbl)
    return json.dumps({"dataset_name": "event_table_py", "num_shards": 2, "tables": tables})


def _write_history(path: Path, changes: list[tuple], table: str = "users") -> str:
    keys, cols, old, new, at = (list(v) for v in zip(*changes))
    pq.write_table(
        pa.table({
            "row_key": pa.array(keys, pa.int64()),
            "field": pa.array(cols, pa.string()),
            "before": pa.array(old, pa.string()),
            "after": pa.array(new, pa.string()),
            "at": pa.array(at, pa.timestamp("s")),
        }),
        path,
    )
    return json.dumps({"tables": {table: {"audit_log": {"paths": [str(path)], **ROLES}}}})


def _find_rel(engine: diskgraph.SamplerEngine, src: str, dst: str) -> str:
    for rel in json.loads(engine.get_type_mapping())["edge_relations"]:
        if rel["src_type"] == src and rel["dst_type"] == dst:
            return rel["name"]
    raise AssertionError(f"no relation {src} -> {dst}")


def _sample_feats(
    engine: diskgraph.SamplerEngine,
    seeds: dict[str, list[int]],
    plan: dict,
    seed_ts: dict[str, list[int]],
) -> dict[str, pa.Table]:
    ntypes = json.loads(engine.get_type_mapping())["node_types"]
    batches: dict[str, list[pa.RecordBatch]] = {}
    for ev in engine.sample(
        seeds,
        json.dumps(plan),
        fused=True,
        seed_timestamps=seed_ts,
        swap_edge_direction=False,
        seed_timestamp_unit=diskgraph.TimeUnit.Seconds,
    ):
        if ev["type"] == "feature":
            batches.setdefault(ntypes[ev["type_id"]], []).append(ev["batch"])
    return {k: pa.Table.from_batches(v) for k, v in batches.items()}


def _pit_plan(rel_a: str, rel_b: str | None = None) -> dict:
    layers = [{
        "fanouts": {rel_a: {"fanout": 1, "mode": "temporal_most_recent", "absent_key_policy": "uniform_fallback"}},
        "default_fanout": None,
    }]
    if rel_b is not None:
        layers.append({
            "fanouts": {rel_b: {"fanout": 1, "mode": "temporal_most_recent", "absent_key_policy": "reject_plan"}},
            "default_fanout": None,
        })
    return {"layers": layers}


def _expected_state(uid: int, tau: int) -> tuple[int, str, str, float]:
    idx = USER_IDS.index(uid)
    if uid == 1:
        if tau >= 2_000:
            return (1, USER_COUNTRIES[idx], "closed", 9.0)
        if tau >= 1_000:
            return (1, USER_COUNTRIES[idx], "suspended", 9.0)
    elif uid == 2 and tau >= 1_500:
        return (2, USER_COUNTRIES[idx], "active", 7.5)
    return (uid, USER_COUNTRIES[idx], INIT_STATUSES[idx], INIT_SCORES[idx])


def _refusal(err: pytest.ExceptionInfo) -> tuple[str, dict]:
    first, body = str(err.value).split("\n", 1)
    return first, json.loads(body)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("ev_py")
    return {
        "users_latest": _write_users(root / "users_latest.parquet", LATEST_STATUSES, LATEST_SCORES),
        "users_init": _write_users(root / "users_init.parquet", INIT_STATUSES, INIT_SCORES),
        "orders": _write_orders(root / "orders.parquet"),
        "history": _write_history(root / "audit.parquet", CHANGES),
    }


def test_default_latest_forward_filled_end_to_end_pit_and_cleanup(dataset, tmp_path):
    base_before = dataset["users_latest"].read_bytes()
    index_dir = tmp_path / "idx_latest"
    before = set(tmp_path.iterdir())

    raw = diskgraph.ingest_with_history(
        _graph_config(dataset["users_latest"], dataset["orders"], data_version="v1"),
        dataset["history"],
        str(index_dir),
        mode="event_table",
        success_marker_content='{"ok": true}',
    )
    res = json.loads(raw)
    assert set(res.keys()) == {"ingest", "event_tables", "config"}
    assert res["event_tables"]["status"] == "ok"
    assert res["event_tables"]["tables"]["users"]["event_rows"] == 7
    assert dataset["users_latest"].read_bytes() == base_before
    assert set(tmp_path.iterdir()) - before == {index_dir}
    assert diskgraph.verify_snapshot_integrity(str(index_dir)) is None

    cfg_tables = {t["name"]: t for t in res["config"]["tables"]}
    assert [c["name"] for c in cfg_tables["users"]["columns"]] == ["id", "country"]

    engine = diskgraph.SamplerEngine(str(index_dir))
    plan = _pit_plan(_find_rel(engine, "orders", "users"), _find_rel(engine, "users", "users__events"))
    order_nids = engine.lookup_node_ids("orders", pa.array(ORDER_IDS, pa.int64()))

    for tau in [500, 1_000, 1_500, 1_999, 2_000, 5_000]:
        for idx, uid in enumerate(USER_IDS):
            feats = _sample_feats(engine, {"orders": [order_nids[idx]]}, plan, {"orders": [tau]})
            u, e = feats["users"], feats["users__events"]
            state = (u["id"][0].as_py(), u["country"][0].as_py(), e["status"][0].as_py(), e["score"][0].as_py())
            assert state == _expected_state(uid, tau)


def test_latest_and_initial_base_state_parity_with_versions_oracle(dataset, tmp_path):
    cfg_latest = _graph_config(dataset["users_latest"], dataset["orders"], data_version="v1")
    cfg_init = _graph_config(dataset["users_init"], dataset["orders"], data_version="v1")
    ev_latest, ev_init, ver_idx = tmp_path / "ev_latest", tmp_path / "ev_init", tmp_path / "ver_latest"

    diskgraph.ingest_with_history(cfg_latest, dataset["history"], str(ev_latest), mode="event_table")
    diskgraph.ingest_with_history(cfg_init, dataset["history"], str(ev_init), mode="event_table", base_state="initial")
    diskgraph.ingest_with_history(cfg_latest, dataset["history"], str(ver_idx), mode="versions")

    ver_eng = diskgraph.SamplerEngine(str(ver_idx))
    ver_plan = _pit_plan(_find_rel(ver_eng, "orders", "users"))
    ver_orders = ver_eng.lookup_node_ids("orders", pa.array(ORDER_IDS, pa.int64()))

    for ev_dir in (ev_latest, ev_init):
        ev_eng = diskgraph.SamplerEngine(str(ev_dir))
        ev_plan = _pit_plan(_find_rel(ev_eng, "orders", "users"), _find_rel(ev_eng, "users", "users__events"))
        ev_orders = ev_eng.lookup_node_ids("orders", pa.array(ORDER_IDS, pa.int64()))

        for tau in [500, 1_000, 1_500, 2_000, 5_000]:
            for idx, uid in enumerate(USER_IDS):
                ef = _sample_feats(ev_eng, {"orders": [ev_orders[idx]]}, ev_plan, {"orders": [tau]})
                vf = _sample_feats(ver_eng, {"orders": [ver_orders[idx]]}, ver_plan, {"orders": [tau]})
                ev_state = (
                    ef["users"]["id"][0].as_py(),
                    ef["users"]["country"][0].as_py(),
                    ef["users__events"]["status"][0].as_py(),
                    ef["users__events"]["score"][0].as_py(),
                )
                ver_state = (
                    vf["users"]["id"][0].as_py(),
                    vf["users"]["country"][0].as_py(),
                    vf["users"]["status"][0].as_py(),
                    vf["users"]["score"][0].as_py(),
                )
                assert ev_state == ver_state == _expected_state(uid, tau)


def test_unified_multi_table_audit_log_end_to_end(tmp_path):
    users_p, items_p, audit_p = tmp_path / "u.parquet", tmp_path / "i.parquet", tmp_path / "audit.parquet"
    pq.write_table(pa.table({"id": pa.array([1, 2], pa.int64()), "status": ["closed", "active"]}), users_p)
    pq.write_table(pa.table({"sku": ["A", "B"], "price": pa.array([25.0, 5.0], pa.float64())}), items_p)
    pq.write_table(
        pa.table({
            "tbl": ["users", "items", "unknown_tbl"],
            "row_key": ["1", "A", "99"],
            "field": ["status", "price", "x"],
            "before": ["active", "10.0", "0"],
            "after": ["closed", "25.0", "1"],
            "at": pa.array([1_000, 2_000, 3_000], pa.timestamp("s")),
        }),
        audit_p,
    )
    cfg = json.dumps({
        "dataset_name": "unified_py",
        "num_shards": 2,
        "tables": [
            {
                "name": "users", "primary_key": "id",
                "columns": [{"name": "id", "ingested_dtype": "int64"}, {"name": "status", "ingested_dtype": "string"}],
                "source": {"type": "parquet", "paths": [str(users_p)]},
            },
            {
                "name": "items", "primary_key": "sku",
                "columns": [{"name": "sku", "ingested_dtype": "string"}, {"name": "price", "ingested_dtype": "float64"}],
                "source": {"type": "parquet", "paths": [str(items_p)]},
            },
        ],
    })
    make_spec = lambda ignore: json.dumps({"audit_log": {
        "paths": [str(audit_p)], "table_column": "tbl", "ignore_unknown_tables": ignore, **ROLES,
    }})

    with pytest.raises(diskgraph.DiskgraphDataError) as err:
        diskgraph.ingest_with_history(cfg, make_spec(False), str(tmp_path / "strict_idx"), mode="event_table")
    assert UNKNOWN_TABLE in _refusal(err)[0]
    assert not (tmp_path / "strict_idx").exists()

    idx_dir = tmp_path / "unified_idx"
    res = json.loads(diskgraph.ingest_with_history(cfg, make_spec(True), str(idx_dir), mode="event_table"))
    assert set(res["event_tables"]["tables"].keys()) == {"users", "items"}

    eng = diskgraph.SamplerEngine(str(idx_dir))
    u1 = eng.lookup_node_ids("users", pa.array([1], pa.int64()))[0]
    i_a = eng.lookup_node_ids("items", pa.array(["A"], pa.string()))[0]
    u_plan = _pit_plan(_find_rel(eng, "users", "users__events"))
    i_plan = _pit_plan(_find_rel(eng, "items", "items__events"))

    assert _sample_feats(eng, {"users": [u1]}, u_plan, {"users": [500]})["users__events"]["status"][0].as_py() == "active"
    assert _sample_feats(eng, {"users": [u1]}, u_plan, {"users": [1_500]})["users__events"]["status"][0].as_py() == "closed"
    assert _sample_feats(eng, {"items": [i_a]}, i_plan, {"items": [1_500]})["items__events"]["price"][0].as_py() == 10.0
    assert _sample_feats(eng, {"items": [i_a]}, i_plan, {"items": [2_500]})["items__events"]["price"][0].as_py() == 25.0


def test_mem_budget_1mb_forced_multi_run_spill_end_to_end(tmp_path):
    n_rows = 5_000
    pad = "p" * 64
    users_p, audit_p = tmp_path / "u_big.parquet", tmp_path / "a_big.parquet"
    pq.write_table(
        pa.table({
            "id": pa.array(range(n_rows), pa.int64()),
            "tag": [f"u{i}_v3_{pad}" for i in range(n_rows)],
        }),
        users_p,
    )
    keys, cols, old, new, ts = [], [], [], [], []
    for step, (prev_v, next_v) in [(3, (2, 3)), (1, (0, 1)), (2, (1, 2))]:
        for i in range(n_rows):
            keys.append(i)
            cols.append("tag")
            old.append(f"u{i}_v{prev_v}_{pad}")
            new.append(f"u{i}_v{next_v}_{pad}")
            ts.append(step * 1_000)
    pq.write_table(
        pa.table({
            "row_key": pa.array(keys, pa.int64()),
            "field": cols,
            "before": old,
            "after": new,
            "at": pa.array(ts, pa.timestamp("s")),
        }),
        audit_p,
    )
    cfg = json.dumps({
        "dataset_name": "spill_py",
        "num_shards": 2,
        "tables": [{
            "name": "users", "primary_key": "id",
            "columns": [{"name": "id", "ingested_dtype": "int64"}, {"name": "tag", "ingested_dtype": "string"}],
            "source": {"type": "parquet", "paths": [str(users_p)]},
        }],
    })
    hist = json.dumps({"tables": {"users": {"audit_log": {"paths": [str(audit_p)], **ROLES}}}})
    idx_dir = tmp_path / "spill_idx"

    res = json.loads(
        diskgraph.ingest_with_history(
            cfg, hist, str(idx_dir), mode="event_table", partitions=4, mem_budget_mb=1
        )
    )
    assert res["event_tables"]["tables"]["users"]["event_rows"] == n_rows * 4
    assert not any(p.name.startswith(".tmp") for p in tmp_path.iterdir())

    eng = diskgraph.SamplerEngine(str(idx_dir))
    plan = _pit_plan(_find_rel(eng, "users", "users__events"))
    for uid in [0, 1234, 4999]:
        nid = eng.lookup_node_ids("users", pa.array([uid], pa.int64()))[0]
        for tau, ver in [(500, 0), (1_500, 1), (2_500, 2), (3_500, 3)]:
            got = _sample_feats(eng, {"users": [nid]}, plan, {"users": [tau]})["users__events"]["tag"][0].as_py()
            assert got == f"u{uid}_v{ver}_{pad}"


def test_materialize_api_col_stats_and_errors(dataset, tmp_path):
    assert "materialize_event_tables" in diskgraph.__all__
    cfg = _graph_config(dataset["users_latest"], dataset["orders"], data_version="v1")

    # materialize_event_tables returns updated config + report
    out_dir = tmp_path / "mat_out"
    payload = json.loads(diskgraph.materialize_event_tables(cfg, dataset["history"], str(out_dir), partitions=2))
    assert set(payload.keys()) == {"config", "report"}
    assert payload["report"]["status"] == "ok"
    assert payload["report"]["tables"]["users"]["event_table"] == "users__events"
    assert all(Path(p).is_relative_to(out_dir) and Path(p).exists() for p in payload["report"]["tables"]["users"]["paths"])

    # Ingesting the returned config exposes read_col_stats on users__events with audit-only categories.
    idx_dir = tmp_path / "mat_idx"
    diskgraph.ingest(json.dumps(payload["config"]), str(idx_dir))
    stats = diskgraph.read_col_stats(str(idx_dir), "users__events", "full")
    assert stats is not None and "suspended" in stats and "closed" in stats

    # Refusals raise DiskgraphDataError and leave no output dir.
    bad_specs = [
        (NEW_ROW, _write_history(tmp_path / "nr.parquet", [(99, "status", "a", "b", 1_000)])),
        (LAST_VALUE_MISMATCH, _write_history(tmp_path / "lmm.parquet", [(1, "status", "active", "wrong", 1_000)])),
        (
            OLD_VALUE_MISMATCH,
            _write_history(
                tmp_path / "omm.parquet",
                [(1, "status", "active", "mid_bad", 1_000), (1, "status", "mid_ok", "closed", 2_000)],
            ),
        ),
        (SNAPSHOT_SPEC, json.dumps({"tables": {"users": {"snapshots": {"paths": ["s.parquet"], "snapshot_time": "ts"}}}})),
    ]
    for i, (reason, spec) in enumerate(bad_specs):
        out_p = tmp_path / f"bad_out_{i}"
        with pytest.raises(diskgraph.DiskgraphDataError) as err:
            diskgraph.materialize_event_tables(cfg, spec, str(out_p))
        assert reason in _refusal(err)[0]
        assert not out_p.exists()

    # Invalid mode / base_state / option combinations raise DiskgraphConfigError.
    with pytest.raises(diskgraph.DiskgraphConfigError, match="Unknown history mode"):
        diskgraph.ingest_with_history(cfg, dataset["history"], str(tmp_path / "bad_m"), mode="bogus")
    with pytest.raises(diskgraph.DiskgraphConfigError, match="base_state='latest'"):
        diskgraph.ingest_with_history(
            cfg, dataset["history"], str(tmp_path / "bad_ver_bs"), mode="versions", base_state="initial"
        )
    with pytest.raises(diskgraph.DiskgraphConfigError, match="event_tables_dir"):
        diskgraph.ingest_with_history(
            cfg, dataset["history"], str(tmp_path / "bad_ver_dir"), mode="versions", event_tables_dir=str(tmp_path / "ev_d")
        )
    with pytest.raises(diskgraph.DiskgraphConfigError, match="partitions"):
        diskgraph.ingest_with_history(
            cfg, dataset["history"], str(tmp_path / "bad_ver_p"), mode="versions", partitions=2
        )
    with pytest.raises(diskgraph.DiskgraphConfigError, match="table_suffix"):
        diskgraph.ingest_with_history(
            cfg, dataset["history"], str(tmp_path / "bad_ver_s"), mode="versions", table_suffix="__hist"
        )
    with pytest.raises(diskgraph.DiskgraphConfigError, match="unknown event table base_state"):
        diskgraph.materialize_event_tables(cfg, dataset["history"], str(tmp_path / "bad_b"), base_state="bogus")
    with pytest.raises(diskgraph.DiskgraphConfigError, match="partitions must be >= 1"):
        diskgraph.materialize_event_tables(cfg, dataset["history"], str(tmp_path / "bad_p0"), partitions=0)
    with pytest.raises(diskgraph.DiskgraphConfigError, match="mem_budget_mb must be >= 1"):
        diskgraph.materialize_event_tables(cfg, dataset["history"], str(tmp_path / "bad_m0"), mem_budget_mb=0)
    with pytest.raises(diskgraph.DiskgraphConfigError, match="table_suffix cannot be empty"):
        diskgraph.materialize_event_tables(cfg, dataset["history"], str(tmp_path / "bad_s0"), table_suffix="  ")

    bad_cfg = json.loads(cfg)
    bad_cfg["tables"][0]["primary_key"] = "missing_pk"
    with pytest.raises(diskgraph.DiskgraphConfigError, match="Invalid graph config"):
        diskgraph.materialize_event_tables(json.dumps(bad_cfg), dataset["history"], str(tmp_path / "bad_cfg"))


def test_mutable_foreign_key_end_to_end_pit_traversal(tmp_path):
    groups_p = tmp_path / "groups.parquet"
    tickets_p = tmp_path / "tickets.parquet"
    audit_p = tmp_path / "audit.parquet"

    pq.write_table(
        pa.table({
            "id": pa.array([10, 20], pa.int64()),
            "name": pa.array(["Group A", "Group B"], pa.string()),
        }),
        groups_p,
    )
    pq.write_table(
        pa.table({
            "id": pa.array([1, 2], pa.int64()),
            "created_at": pa.array([500, 500], pa.timestamp("s")),
            "assignment_group": pa.array([20, 10], pa.int64()),
            "title": pa.array(["t1", "t2"], pa.string()),
        }),
        tickets_p,
    )
    hist = _write_history(audit_p, [(1, "assignment_group", "10", "20", 1_000)], table="tickets")
    cfg = json.dumps({
        "dataset_name": "mutable_fk_py",
        "num_shards": 2,
        "tables": [
            {
                "name": "groups",
                "primary_key": "id",
                "columns": [
                    {"name": "id", "ingested_dtype": "int64"},
                    {"name": "name", "ingested_dtype": "string", "semantic_type": "categorical"},
                ],
                "source": {"type": "parquet", "paths": [str(groups_p)]},
            },
            {
                "name": "tickets",
                "primary_key": "id",
                "create_time": "created_at",
                "columns": [
                    {"name": "id", "ingested_dtype": "int64"},
                    {"name": "created_at", "ingested_dtype": "timestamp"},
                    {"name": "assignment_group", "ingested_dtype": "int64"},
                    {"name": "title", "ingested_dtype": "string"},
                ],
                "fkeys": [{
                    "src_column": "assignment_group",
                    "dst_table": "groups",
                    "reverse": {"time": {"table": "tickets", "column": "created_at", "unit": "s"}},
                }],
                "source": {"type": "parquet", "paths": [str(tickets_p)]},
            },
        ],
    })

    # Default allow_mutable_fkeys=False refuses foreign key mutations.
    refused_idx = tmp_path / "refused_idx"
    with pytest.raises(diskgraph.DiskgraphDataError):
        diskgraph.ingest_with_history(cfg, hist, str(refused_idx), mode="event_table")
    assert not refused_idx.exists()

    # Opt-in allow_mutable_fkeys=True ingests & enables PIT FK traversal tickets -> tickets__events -> groups.
    idx_dir = tmp_path / "mutable_fk_idx"
    res = json.loads(
        diskgraph.ingest_with_history(
            cfg, hist, str(idx_dir), mode="event_table", allow_mutable_fkeys=True
        )
    )
    assert res["event_tables"]["status"] == "ok"

    engine = diskgraph.SamplerEngine(str(idx_dir))
    rel_ev = _find_rel(engine, "tickets", "tickets__events")
    rel_grp = _find_rel(engine, "tickets__events", "groups")
    plan = {
        "layers": [
            {
                "fanouts": {rel_ev: {"fanout": 1, "mode": "temporal_most_recent", "absent_key_policy": "reject_plan"}},
                "default_fanout": None,
            },
            {
                "fanouts": {rel_grp: {"fanout": 1, "mode": "temporal_most_recent", "absent_key_policy": "uniform_fallback"}},
                "default_fanout": None,
            },
        ]
    }
    t1_nid, t2_nid = engine.lookup_node_ids("tickets", pa.array([1, 2], pa.int64()))

    g_at_t1 = _sample_feats(engine, {"tickets": [t1_nid]}, plan, {"tickets": [700]})["groups"]
    g_at_t2 = _sample_feats(engine, {"tickets": [t1_nid]}, plan, {"tickets": [1_500]})["groups"]
    assert (g_at_t1["id"][0].as_py(), g_at_t1["name"][0].as_py()) == (10, "Group A")
    assert (g_at_t2["id"][0].as_py(), g_at_t2["name"][0].as_py()) == (20, "Group B")

    for tau in [700, 1_500]:
        g2 = _sample_feats(engine, {"tickets": [t2_nid]}, plan, {"tickets": [tau]})["groups"]
        assert (g2["id"][0].as_py(), g2["name"][0].as_py()) == (10, "Group A")


def _sample_all(
    engine: diskgraph.SamplerEngine,
    seeds: dict[str, list[int]],
    plan: dict,
    seed_ts: dict[str, list[int]] | None,
    *,
    fused: bool,
) -> tuple[dict[str, set[int]], dict[str, set[tuple[int, int]]], dict[str, pa.Table]]:
    mapping = json.loads(engine.get_type_mapping())
    ntypes = mapping["node_types"]
    rels = mapping["edge_relations"]
    node_gids_by_tid: dict[int, list[int]] = {}
    raw_edges: list[tuple[int, pa.RecordBatch]] = []
    feat_batches: dict[str, list[pa.RecordBatch]] = {}

    for ev in engine.sample(
        seeds,
        json.dumps(plan),
        fused=fused,
        seed_timestamps=seed_ts,
        swap_edge_direction=False,
        seed_timestamp_unit=diskgraph.TimeUnit.Seconds,
    ):
        if ev["type"] == "node":
            node_gids_by_tid.setdefault(ev["type_id"], []).extend(ev["batch"]["id_b"].to_pylist())
        elif ev["type"] == "edge":
            raw_edges.append((ev["rel_id"], ev["batch"]))
        elif ev["type"] == "feature":
            feat_batches.setdefault(ntypes[ev["type_id"]], []).append(ev["batch"])

    nodes = {ntypes[tid]: set(gids) for tid, gids in node_gids_by_tid.items()}
    name_to_tid = {name: tid for tid, name in enumerate(ntypes)}
    edges: dict[str, set[tuple[int, int]]] = {}
    for rel_id, batch in raw_edges:
        rel = rels[rel_id]
        src_gids = node_gids_by_tid[name_to_tid[rel["src_type"]]]
        dst_gids = node_gids_by_tid[name_to_tid[rel["dst_type"]]]
        pairs = edges.setdefault(rel["name"], set())
        for s_lid, d_lid in zip(batch["id_a"].to_pylist(), batch["id_b"].to_pylist()):
            pairs.add((src_gids[s_lid], dst_gids[d_lid]))
    feats = {k: pa.Table.from_batches(v) for k, v in feat_batches.items()}
    return nodes, edges, feats


def test_versions_mutable_foreign_key_end_to_end_pit_traversal(tmp_path):
    groups_p = tmp_path / "groups.parquet"
    tickets_p = tmp_path / "tickets.parquet"
    audit_p = tmp_path / "audit.parquet"

    pq.write_table(
        pa.table({
            "id": pa.array([10, 20, 30], pa.int64()),
            "name": pa.array(["Group A", "Group B", "Group C"], pa.string()),
        }),
        groups_p,
    )
    # Latest base state:
    # - t1 (id=1): reassigned 10 -> 20 at t=1_000 (leaves Group A with 0 latest incoming edges!)
    # - t2 (id=2): unmutated, always assigned to Group B (20)
    # - t3 (id=3): NULL -> 30 at t=1_000 -> NULL at t=2_000 (0 edges in base CSR, Group C latest degree 0!)
    # - t4 (id=4): 10 -> NULL at t=1_000 -> 20 at t=2_000 (mid-lifecycle NULL interval)
    pq.write_table(
        pa.table({
            "id": pa.array([1, 2, 3, 4], pa.int64()),
            "created_at": pa.array([500, 500, 500, 500], pa.timestamp("s")),
            "assignment_group": pa.array([20, 20, None, 20], pa.int64()),
            "title": pa.array(["t1", "t2", "t3", "t4"], pa.string()),
        }),
        tickets_p,
    )
    hist = _write_history(
        audit_p,
        [
            (1, "assignment_group", "10", "20", 1_000),
            (3, "assignment_group", None, "30", 1_000),
            (3, "assignment_group", "30", None, 2_000),
            (4, "assignment_group", "10", None, 1_000),
            (4, "assignment_group", None, "20", 2_000),
        ],
        table="tickets",
    )
    cfg = json.dumps({
        "dataset_name": "versions_mutable_fk_py",
        "num_shards": 2,
        "tables": [
            {
                "name": "groups",
                "primary_key": "id",
                "columns": [
                    {"name": "id", "ingested_dtype": "int64"},
                    {"name": "name", "ingested_dtype": "string", "semantic_type": "categorical"},
                ],
                "source": {"type": "parquet", "paths": [str(groups_p)]},
            },
            {
                "name": "tickets",
                "primary_key": "id",
                "create_time": "created_at",
                "columns": [
                    {"name": "id", "ingested_dtype": "int64"},
                    {"name": "created_at", "ingested_dtype": "timestamp"},
                    {"name": "assignment_group", "ingested_dtype": "int64"},
                    {"name": "title", "ingested_dtype": "string"},
                ],
                "fkeys": [{
                    "src_column": "assignment_group",
                    "dst_table": "groups",
                    "reverse": {"time": {"table": "tickets", "column": "created_at", "unit": "s"}},
                }],
                "source": {"type": "parquet", "paths": [str(tickets_p)]},
            },
        ],
    })

    # Default allow_mutable_fkeys=False refuses FK mutations in mode="versions".
    refused_idx = tmp_path / "ver_refused_idx"
    with pytest.raises(diskgraph.DiskgraphDataError):
        diskgraph.ingest_with_history(cfg, hist, str(refused_idx), mode="versions")
    assert not (refused_idx / "versions").exists()

    # Path 1: ingest + build_versions(..., allow_mutable_fkeys=True) without modifying base index files.
    bv_idx = tmp_path / "ver_build_versions_idx"
    diskgraph.ingest(cfg, str(bv_idx))
    protected = {"edges.bin", "offsets.bin", "index_metadata.json"}
    base_before = {
        p.relative_to(bv_idx): p.read_bytes()
        for p in bv_idx.rglob("*")
        if p.is_file() and p.name in protected
    }
    assert {p.name for p in base_before} == protected

    with pytest.raises(diskgraph.DiskgraphDataError):
        diskgraph.build_versions(str(bv_idx), hist)

    bv_report = json.loads(diskgraph.build_versions(str(bv_idx), hist, allow_mutable_fkeys=True))
    assert bv_report["status"] == "ok"

    base_after = {
        p.relative_to(bv_idx): p.read_bytes()
        for p in bv_idx.rglob("*")
        if p.is_file() and p.name in protected and "versions" not in p.relative_to(bv_idx).parts
    }
    assert base_after == base_before

    # Path 2: ingest_with_history(..., mode="versions", allow_mutable_fkeys=True).
    iwh_idx = tmp_path / "ver_iwh_idx"
    iwh_res = json.loads(
        diskgraph.ingest_with_history(cfg, hist, str(iwh_idx), mode="versions", allow_mutable_fkeys=True)
    )
    assert iwh_res["versions"]["status"] == "ok"

    group_names = {10: "Group A", 20: "Group B", 30: "Group C"}
    expected_fwd = {
        (1, 700): 10, (1, 1_500): 20, (1, 2_500): 20,
        (2, 700): 20, (2, 1_500): 20, (2, 2_500): 20,
        (3, 700): None, (3, 1_500): 30, (3, 2_500): None,
        (4, 700): 10, (4, 1_500): None, (4, 2_500): 20,
    }
    expected_rev = {
        (10, 700): {1, 4}, (10, 1_500): set(), (10, 2_500): set(),
        (20, 700): {2}, (20, 1_500): {1, 2}, (20, 2_500): {1, 2, 4},
        (30, 700): set(), (30, 1_500): {3}, (30, 2_500): set(),
    }

    for idx_dir in (bv_idx, iwh_idx):
        engine = diskgraph.SamplerEngine(str(idx_dir))
        rel_fwd = _find_rel(engine, "tickets", "groups")
        rel_rev = _find_rel(engine, "groups", "tickets")

        t_pks = [1, 2, 3, 4]
        g_pks = [10, 20, 30]
        t_nid = dict(zip(t_pks, engine.lookup_node_ids("tickets", pa.array(t_pks, pa.int64()))))
        g_nid = dict(zip(g_pks, engine.lookup_node_ids("groups", pa.array(g_pks, pa.int64()))))

        fwd_plan = {
            "layers": [{
                "fanouts": {rel_fwd: {"fanout": 1, "mode": "temporal_most_recent", "absent_key_policy": "uniform_fallback"}},
                "default_fanout": None,
            }]
        }
        rev_plan = {
            "layers": [{
                "fanouts": {rel_rev: {"fanout": 10, "mode": "temporal_most_recent", "absent_key_policy": "uniform_fallback"}},
                "default_fanout": None,
            }]
        }

        # Forward PIT traversal: fused=True and fused=False must match exactly.
        for (tpk, tau), exp_gpk in expected_fwd.items():
            nf, ef, feats = _sample_all(engine, {"tickets": [t_nid[tpk]]}, fwd_plan, {"tickets": [tau]}, fused=True)
            nu, eu, _ = _sample_all(engine, {"tickets": [t_nid[tpk]]}, fwd_plan, {"tickets": [tau]}, fused=False)
            assert nf == nu
            assert ef == eu
            if exp_gpk is None:
                assert nf.get("groups", set()) == set()
                assert ef.get(rel_fwd, set()) == set()
                assert "groups" not in feats
            else:
                assert nf["groups"] == {g_nid[exp_gpk]}
                assert ef[rel_fwd] == {(t_nid[tpk], g_nid[exp_gpk])}
                assert (feats["groups"]["id"][0].as_py(), feats["groups"]["name"][0].as_py()) == (
                    exp_gpk,
                    group_names[exp_gpk],
                )

        # Reverse PIT traversal: fused=True and fused=False must match exactly.
        for (gpk, tau), exp_tpks in expected_rev.items():
            nf, ef, feats = _sample_all(engine, {"groups": [g_nid[gpk]]}, rev_plan, {"groups": [tau]}, fused=True)
            nu, eu, _ = _sample_all(engine, {"groups": [g_nid[gpk]]}, rev_plan, {"groups": [tau]}, fused=False)
            assert nf == nu
            assert ef == eu
            exp_tnids = {t_nid[p] for p in exp_tpks}
            assert nf.get("tickets", set()) == exp_tnids
            assert ef.get(rel_rev, set()) == {(g_nid[gpk], n) for n in exp_tnids}
            if exp_tpks:
                assert set(feats["tickets"]["id"].to_pylist()) == exp_tpks
                assert set(feats["tickets"]["title"].to_pylist()) == {f"t{p}" for p in exp_tpks}
            else:
                assert "tickets" not in feats

        # Uniform sampling on mutated FK relations must raise an error (fused=True & fused=False).
        for seed_type, seed_id, rel_name in [
            ("tickets", t_nid[1], rel_fwd),
            ("groups", g_nid[20], rel_rev),
        ]:
            unif_plan = {
                "layers": [{
                    "fanouts": {rel_name: {"fanout": 4, "mode": "uniform", "absent_key_policy": "uniform_fallback"}},
                    "default_fanout": None,
                }]
            }
            for fused in (True, False):
                with pytest.raises(diskgraph.DiskgraphConfigError):
                    list(engine.sample(
                        {seed_type: [seed_id]},
                        json.dumps(unif_plan),
                        fused=fused,
                        seed_timestamps={seed_type: [1_500]},
                        swap_edge_direction=False,
                        seed_timestamp_unit=diskgraph.TimeUnit.Seconds,
                    ))

        # Missing seed_timestamps must raise an error (fused=True & fused=False).
        for seed_type, seed_id, plan in [
            ("tickets", t_nid[1], fwd_plan),
            ("groups", g_nid[20], rev_plan),
        ]:
            for fused in (True, False):
                with pytest.raises(diskgraph.DiskgraphConfigError):
                    list(engine.sample(
                        {seed_type: [seed_id]},
                        json.dumps(plan),
                        fused=fused,
                        seed_timestamps=None,
                        swap_edge_direction=False,
                        seed_timestamp_unit=diskgraph.TimeUnit.Seconds,
                    ))
