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


def _write_parquet(path: Path, cols: dict) -> Path:
    pq.write_table(pa.table(cols), path)
    return path


def _tbl_cfg(name: str, pk: str, cols: list[tuple], path: Path, **extra) -> dict:
    col_defs = [
        {"name": c[0], "ingested_dtype": c[1], **({"semantic_type": c[2]} if len(c) > 2 else {})}
        for c in cols
    ]
    return {"name": name, "primary_key": pk, "columns": col_defs, "source": {"type": "parquet", "paths": [str(path)]}, **extra}


def _graph_cfg(dataset_name: str, tables: list[dict]) -> str:
    return json.dumps({"dataset_name": dataset_name, "num_shards": 2, "tables": tables})


def _users_orders_cfg(users_path: Path, orders_path: Path, *, data_version: str = "v1") -> str:
    return _graph_cfg("event_table_py", [
        _tbl_cfg(
            "users", "id",
            [("id", "int64"), ("country", "string", "categorical"), ("status", "string", "categorical"), ("score", "float64", "numerical")],
            users_path, data_version=data_version,
        ),
        _tbl_cfg(
            "orders", "id",
            [("id", "int64"), ("user_id", "int64"), ("amount", "float64", "numerical")],
            orders_path, fkeys=[{"src_column": "user_id", "dst_table": "users"}], data_version=data_version,
        ),
    ])


def _write_history(path: Path, changes: list[tuple], table: str = "users") -> str:
    keys, cols, old, new, at = (list(v) for v in zip(*changes))
    _write_parquet(path, {
        "row_key": pa.array(keys, pa.int64()),
        "field": pa.array(cols, pa.string()),
        "before": pa.array(old, pa.string()),
        "after": pa.array(new, pa.string()),
        "at": pa.array(at, pa.timestamp("s")),
    })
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
        seeds, json.dumps(plan), fused=True, seed_timestamps=seed_ts,
        swap_edge_direction=False, seed_timestamp_unit=diskgraph.TimeUnit.Seconds,
    ):
        if ev["type"] == "feature":
            batches.setdefault(ntypes[ev["type_id"]], []).append(ev["batch"])
    return {k: pa.Table.from_batches(v) for k, v in batches.items()}


def _pit_plan(*layers: tuple[str, str]) -> dict:
    return {
        "layers": [
            {"fanouts": {rel: {"fanout": 1, "mode": "temporal_most_recent", "absent_key_policy": policy}}, "default_fanout": None}
            for rel, policy in layers
        ]
    }


def _user_state(feats: dict[str, pa.Table], *, event_table: bool = True) -> tuple[int, str, str, float]:
    u = feats["users"]
    src = feats["users__events"] if event_table else u
    return (u["id"][0].as_py(), u["country"][0].as_py(), src["status"][0].as_py(), src["score"][0].as_py())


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


def _assert_refused(fn, *args, out_dir: Path, reason: str | None = None, **kwargs):
    with pytest.raises(diskgraph.DiskgraphDataError) as err:
        fn(*args, **kwargs)
    if reason is not None:
        assert reason in str(err.value).split("\n", 1)[0]
    assert not out_dir.exists()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("ev_py")
    def write_u(name: str, st: list[str], sc: list[float]) -> Path:
        return _write_parquet(root / name, {
            "id": pa.array(USER_IDS, pa.int64()),
            "country": pa.array(USER_COUNTRIES, pa.string()),
            "status": pa.array(st, pa.string()),
            "score": pa.array(sc, pa.float64()),
        })
    return {
        "users_latest": write_u("users_latest.parquet", LATEST_STATUSES, LATEST_SCORES),
        "users_init": write_u("users_init.parquet", INIT_STATUSES, INIT_SCORES),
        "orders": _write_parquet(root / "orders.parquet", {
            "id": pa.array(ORDER_IDS, pa.int64()),
            "user_id": pa.array(USER_IDS, pa.int64()),
            "amount": pa.array([10.0, 20.0, 30.0, 40.0], pa.float64()),
        }),
        "history": _write_history(root / "audit.parquet", CHANGES),
    }


def test_latest_initial_pit_parity_and_cleanup(dataset, tmp_path):
    base_before = dataset["users_latest"].read_bytes()
    cfg_latest = _users_orders_cfg(dataset["users_latest"], dataset["orders"])
    cfg_init = _users_orders_cfg(dataset["users_init"], dataset["orders"])
    ev_latest, ev_init, ver_idx = tmp_path / "ev_latest", tmp_path / "ev_init", tmp_path / "ver_latest"

    before = set(tmp_path.iterdir())
    res = json.loads(diskgraph.ingest_with_history(
        cfg_latest, dataset["history"], str(ev_latest), mode="event_table", success_marker_content='{"ok": true}',
    ))
    assert set(res.keys()) == {"ingest", "event_tables", "config"}
    assert res["event_tables"]["status"] == "ok"
    assert res["event_tables"]["tables"]["users"]["event_rows"] == 7
    assert dataset["users_latest"].read_bytes() == base_before
    assert set(tmp_path.iterdir()) - before == {ev_latest}
    assert diskgraph.verify_snapshot_integrity(str(ev_latest)) is None
    assert [c["name"] for c in {t["name"]: t for t in res["config"]["tables"]}["users"]["columns"]] == ["id", "country"]

    diskgraph.ingest_with_history(cfg_init, dataset["history"], str(ev_init), mode="event_table", base_state="initial")
    diskgraph.ingest_with_history(cfg_latest, dataset["history"], str(ver_idx), mode="versions")

    ver_eng = diskgraph.SamplerEngine(str(ver_idx))
    ver_plan = _pit_plan((_find_rel(ver_eng, "orders", "users"), "uniform_fallback"))
    ver_orders = ver_eng.lookup_node_ids("orders", pa.array(ORDER_IDS, pa.int64()))

    for ev_dir in (ev_latest, ev_init):
        ev_eng = diskgraph.SamplerEngine(str(ev_dir))
        ev_plan = _pit_plan(
            (_find_rel(ev_eng, "orders", "users"), "uniform_fallback"),
            (_find_rel(ev_eng, "users", "users__events"), "reject_plan"),
        )
        ev_orders = ev_eng.lookup_node_ids("orders", pa.array(ORDER_IDS, pa.int64()))
        for tau in [500, 1_000, 1_500, 1_999, 2_000, 5_000]:
            for idx, uid in enumerate(USER_IDS):
                ef = _sample_feats(ev_eng, {"orders": [ev_orders[idx]]}, ev_plan, {"orders": [tau]})
                vf = _sample_feats(ver_eng, {"orders": [ver_orders[idx]]}, ver_plan, {"orders": [tau]})
                assert _user_state(ef, event_table=True) == _user_state(vf, event_table=False) == _expected_state(uid, tau)


def test_unified_multi_table_audit_log_end_to_end(tmp_path):
    users_p = _write_parquet(tmp_path / "u.parquet", {"id": pa.array([1, 2], pa.int64()), "status": ["closed", "active"]})
    items_p = _write_parquet(tmp_path / "i.parquet", {"sku": ["A", "B"], "price": pa.array([25.0, 5.0], pa.float64())})
    audit_p = _write_parquet(tmp_path / "audit.parquet", {
        "tbl": ["users", "items", "unknown_tbl"],
        "row_key": ["1", "A", "99"],
        "field": ["status", "price", "x"],
        "before": ["active", "10.0", "0"],
        "after": ["closed", "25.0", "1"],
        "at": pa.array([1_000, 2_000, 3_000], pa.timestamp("s")),
    })
    cfg = _graph_cfg("unified_py", [
        _tbl_cfg("users", "id", [("id", "int64"), ("status", "string")], users_p),
        _tbl_cfg("items", "sku", [("sku", "string"), ("price", "float64")], items_p),
    ])
    def make_spec(ignore: bool) -> str:
        return json.dumps({"audit_log": {
            "paths": [str(audit_p)], "table_column": "tbl", "ignore_unknown_tables": ignore, **ROLES,
        }})

    strict_dir = tmp_path / "strict_idx"
    _assert_refused(
        diskgraph.ingest_with_history, cfg, make_spec(False), str(strict_dir),
        out_dir=strict_dir, reason=UNKNOWN_TABLE, mode="event_table",
    )

    idx_dir = tmp_path / "unified_idx"
    res = json.loads(diskgraph.ingest_with_history(cfg, make_spec(True), str(idx_dir), mode="event_table"))
    assert set(res["event_tables"]["tables"].keys()) == {"users", "items"}

    eng = diskgraph.SamplerEngine(str(idx_dir))
    u1 = eng.lookup_node_ids("users", pa.array([1], pa.int64()))[0]
    i_a = eng.lookup_node_ids("items", pa.array(["A"], pa.string()))[0]
    u_plan = _pit_plan((_find_rel(eng, "users", "users__events"), "uniform_fallback"))
    i_plan = _pit_plan((_find_rel(eng, "items", "items__events"), "uniform_fallback"))

    assert _sample_feats(eng, {"users": [u1]}, u_plan, {"users": [500]})["users__events"]["status"][0].as_py() == "active"
    assert _sample_feats(eng, {"users": [u1]}, u_plan, {"users": [1_500]})["users__events"]["status"][0].as_py() == "closed"
    assert _sample_feats(eng, {"items": [i_a]}, i_plan, {"items": [1_500]})["items__events"]["price"][0].as_py() == 10.0
    assert _sample_feats(eng, {"items": [i_a]}, i_plan, {"items": [2_500]})["items__events"]["price"][0].as_py() == 25.0


def test_mem_budget_1mb_forced_multi_run_spill_end_to_end(tmp_path):
    n_rows, pad = 5_000, "p" * 64
    users_p = _write_parquet(tmp_path / "u_big.parquet", {
        "id": pa.array(range(n_rows), pa.int64()),
        "tag": [f"u{i}_v3_{pad}" for i in range(n_rows)],
    })
    changes = [
        (i, "tag", f"u{i}_v{prev_v}_{pad}", f"u{i}_v{next_v}_{pad}", step * 1_000)
        for step, (prev_v, next_v) in [(3, (2, 3)), (1, (0, 1)), (2, (1, 2))]
        for i in range(n_rows)
    ]
    hist = _write_history(tmp_path / "a_big.parquet", changes)
    cfg = _graph_cfg("spill_py", [_tbl_cfg("users", "id", [("id", "int64"), ("tag", "string")], users_p)])

    idx_dir = tmp_path / "spill_idx"
    res = json.loads(diskgraph.ingest_with_history(cfg, hist, str(idx_dir), mode="event_table", partitions=4, mem_budget_mb=1))
    assert res["event_tables"]["tables"]["users"]["event_rows"] == n_rows * 4
    assert not any(p.name.startswith(".tmp") for p in tmp_path.iterdir())

    eng = diskgraph.SamplerEngine(str(idx_dir))
    plan = _pit_plan((_find_rel(eng, "users", "users__events"), "uniform_fallback"))
    for uid in [0, 1234, 4999]:
        nid = eng.lookup_node_ids("users", pa.array([uid], pa.int64()))[0]
        for tau, ver in [(500, 0), (1_500, 1), (2_500, 2), (3_500, 3)]:
            assert _sample_feats(eng, {"users": [nid]}, plan, {"users": [tau]})["users__events"]["tag"][0].as_py() == f"u{uid}_v{ver}_{pad}"


def test_materialize_api_col_stats_and_errors(dataset, tmp_path):
    assert "materialize_event_tables" in diskgraph.__all__
    cfg = _users_orders_cfg(dataset["users_latest"], dataset["orders"])

    out_dir = tmp_path / "mat_out"
    payload = json.loads(diskgraph.materialize_event_tables(cfg, dataset["history"], str(out_dir), partitions=2))
    assert set(payload.keys()) == {"config", "report"}
    assert payload["report"]["status"] == "ok"
    assert payload["report"]["tables"]["users"]["event_table"] == "users__events"
    assert all(Path(p).is_relative_to(out_dir) and Path(p).exists() for p in payload["report"]["tables"]["users"]["paths"])

    idx_dir = tmp_path / "mat_idx"
    diskgraph.ingest(json.dumps(payload["config"]), str(idx_dir))
    stats = diskgraph.read_col_stats(str(idx_dir), "users__events", "full")
    assert stats is not None and "suspended" in stats and "closed" in stats

    bad_specs = [
        (NEW_ROW, _write_history(tmp_path / "nr.parquet", [(99, "status", "a", "b", 1_000)])),
        (LAST_VALUE_MISMATCH, _write_history(tmp_path / "lmm.parquet", [(1, "status", "active", "wrong", 1_000)])),
        (OLD_VALUE_MISMATCH, _write_history(tmp_path / "omm.parquet", [(1, "status", "active", "mid_bad", 1_000), (1, "status", "mid_ok", "closed", 2_000)])),
        (SNAPSHOT_SPEC, json.dumps({"tables": {"users": {"snapshots": {"paths": ["s.parquet"], "snapshot_time": "ts"}}}})),
    ]
    for i, (reason, spec) in enumerate(bad_specs):
        out_p = tmp_path / f"bad_out_{i}"
        _assert_refused(diskgraph.materialize_event_tables, cfg, spec, str(out_p), out_dir=out_p, reason=reason)

    config_err_cases = [
        (diskgraph.ingest_with_history, {"mode": "bogus"}, "Unknown history mode"),
        (diskgraph.ingest_with_history, {"mode": "versions", "base_state": "initial"}, "base_state='latest'"),
        (diskgraph.ingest_with_history, {"mode": "versions", "allow_mutable_fkeys": True}, "allow_mutable_fkeys"),
        (diskgraph.ingest_with_history, {"mode": "versions", "event_tables_dir": str(tmp_path / "ev_d")}, "event_tables_dir"),
        (diskgraph.ingest_with_history, {"mode": "versions", "partitions": 2}, "partitions"),
        (diskgraph.ingest_with_history, {"mode": "versions", "table_suffix": "__hist"}, "table_suffix"),
        (diskgraph.materialize_event_tables, {"base_state": "bogus"}, "unknown event table base_state"),
        (diskgraph.materialize_event_tables, {"partitions": 0}, "partitions must be >= 1"),
        (diskgraph.materialize_event_tables, {"mem_budget_mb": 0}, "mem_budget_mb must be >= 1"),
        (diskgraph.materialize_event_tables, {"table_suffix": "  "}, "table_suffix cannot be empty"),
    ]
    for i, (fn, kwargs, pattern) in enumerate(config_err_cases):
        with pytest.raises(diskgraph.DiskgraphConfigError, match=pattern):
            fn(cfg, dataset["history"], str(tmp_path / f"bad_opt_{i}"), **kwargs)

    bad_cfg = json.loads(cfg)
    bad_cfg["tables"][0]["primary_key"] = "missing_pk"
    with pytest.raises(diskgraph.DiskgraphConfigError, match="Invalid graph config"):
        diskgraph.materialize_event_tables(json.dumps(bad_cfg), dataset["history"], str(tmp_path / "bad_cfg"))


def test_mutable_foreign_key_end_to_end_pit_traversal(tmp_path):
    groups_p = _write_parquet(tmp_path / "groups.parquet", {
        "id": pa.array([10, 20], pa.int64()),
        "name": pa.array(["Group A", "Group B"], pa.string()),
    })
    tickets_p = _write_parquet(tmp_path / "tickets.parquet", {
        "id": pa.array([1, 2], pa.int64()),
        "created_at": pa.array([500, 500], pa.timestamp("s")),
        "assignment_group": pa.array([20, 10], pa.int64()),
        "title": pa.array(["t1", "t2"], pa.string()),
    })
    hist = _write_history(tmp_path / "audit.parquet", [(1, "assignment_group", "10", "20", 1_000)], table="tickets")
    cfg = _graph_cfg("mutable_fk_py", [
        _tbl_cfg("groups", "id", [("id", "int64"), ("name", "string", "categorical")], groups_p),
        _tbl_cfg(
            "tickets", "id",
            [("id", "int64"), ("created_at", "timestamp"), ("assignment_group", "int64"), ("title", "string")],
            tickets_p,
            create_time="created_at",
            fkeys=[{"src_column": "assignment_group", "dst_table": "groups", "reverse": {"time": {"table": "tickets", "column": "created_at", "unit": "s"}}}],
        ),
    ])

    refused_idx = tmp_path / "refused_idx"
    _assert_refused(diskgraph.ingest_with_history, cfg, hist, str(refused_idx), out_dir=refused_idx, mode="event_table")

    idx_dir = tmp_path / "mutable_fk_idx"
    res = json.loads(diskgraph.ingest_with_history(cfg, hist, str(idx_dir), mode="event_table", allow_mutable_fkeys=True))
    assert res["event_tables"]["status"] == "ok"

    engine = diskgraph.SamplerEngine(str(idx_dir))
    plan = _pit_plan(
        (_find_rel(engine, "tickets", "tickets__events"), "reject_plan"),
        (_find_rel(engine, "tickets__events", "groups"), "uniform_fallback"),
    )
    t1_nid, t2_nid = engine.lookup_node_ids("tickets", pa.array([1, 2], pa.int64()))

    def grp_at(nid: int, tau: int) -> tuple[int, str]:
        g = _sample_feats(engine, {"tickets": [nid]}, plan, {"tickets": [tau]})["groups"]
        return (g["id"][0].as_py(), g["name"][0].as_py())
    assert grp_at(t1_nid, 700) == (10, "Group A")
    assert grp_at(t1_nid, 1_500) == (20, "Group B")
    for tau in [700, 1_500]:
        assert grp_at(t2_nid, tau) == (10, "Group A")
