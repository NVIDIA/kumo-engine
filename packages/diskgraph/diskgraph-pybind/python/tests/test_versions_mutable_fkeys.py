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

ROLES = {"key": "row_key", "column": "field", "old_value": "before", "new_value": "after", "changed_at": "at"}


def _write_history(path: Path, changes: list[tuple], table: str = "tickets") -> str:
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


def _graph_cfg(
    dataset_name: str,
    num_shards: int,
    groups_p: Path,
    tickets_p: Path,
    group_cols: list[dict],
    ticket_cols: list[dict],
    fkey: dict,
) -> str:
    return json.dumps({
        "dataset_name": dataset_name,
        "num_shards": num_shards,
        "tables": [
            {"name": "groups", "primary_key": "id", "columns": group_cols, "source": {"type": "parquet", "paths": [str(groups_p)]}},
            {
                "name": "tickets",
                "primary_key": "id",
                "create_time": "created_at",
                "columns": ticket_cols,
                "fkeys": [fkey],
                "source": {"type": "parquet", "paths": [str(tickets_p)]},
            },
        ],
    })


def _find_rel(engine: diskgraph.SamplerEngine, src: str, dst: str) -> str:
    for rel in json.loads(engine.get_type_mapping())["edge_relations"]:
        if rel["src_type"] == src and rel["dst_type"] == dst:
            return rel["name"]
    raise AssertionError(f"no relation {src} -> {dst}")


def _plan(rel: str, fanout: int, mode: str = "temporal_most_recent") -> dict:
    return {"layers": [{"fanouts": {rel: {"fanout": fanout, "mode": mode, "absent_key_policy": "uniform_fallback"}}, "default_fanout": None}]}


def _lookup_ids(engine: diskgraph.SamplerEngine, table: str, pks: list[int]) -> dict[int, int]:
    return dict(zip(pks, engine.lookup_node_ids(table, pa.array(pks, pa.int64()))))


def _sample_all(
    engine: diskgraph.SamplerEngine,
    seeds: dict[str, list[int]],
    plan: dict,
    seed_ts: dict[str, list[int]] | None,
    *,
    fused: bool,
) -> tuple[dict[str, set[int]], dict[str, set[tuple[int, int]]], dict[str, pa.Table]]:
    mapping = json.loads(engine.get_type_mapping())
    ntypes, rels = mapping["node_types"], mapping["edge_relations"]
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
        edges.setdefault(rel["name"], set()).update(
            zip((src_gids[i] for i in batch["id_a"].to_pylist()), (dst_gids[i] for i in batch["id_b"].to_pylist()))
        )
    return nodes, edges, {k: pa.Table.from_batches(v) for k, v in feat_batches.items()}


def _tree_bytes(root: Path, *, names: set[str] | None = None, exclude_versions: bool = False) -> dict[Path, bytes]:
    return {
        p.relative_to(root): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
        and (names is None or p.name in names)
        and not (exclude_versions and "versions" in p.relative_to(root).parts)
    }


def test_versions_mutable_foreign_key_end_to_end_pit_traversal(tmp_path):
    groups_p, tickets_p, audit_p = tmp_path / "groups.parquet", tmp_path / "tickets.parquet", tmp_path / "audit.parquet"
    pq.write_table(
        pa.table({"id": pa.array([10, 20, 30], pa.int64()), "name": pa.array(["Group A", "Group B", "Group C"], pa.string())}),
        groups_p,
    )
    pq.write_table(
        pa.table({
            "id": pa.array([1, 2, 3, 4], pa.int64()),
            "created_at": pa.array([500] * 4, pa.timestamp("s")),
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
    )
    cfg = _graph_cfg(
        "versions_mutable_fk_py",
        2,
        groups_p,
        tickets_p,
        [{"name": "id", "ingested_dtype": "int64"}, {"name": "name", "ingested_dtype": "string", "semantic_type": "categorical"}],
        [
            {"name": "id", "ingested_dtype": "int64"},
            {"name": "created_at", "ingested_dtype": "timestamp"},
            {"name": "assignment_group", "ingested_dtype": "int64"},
            {"name": "title", "ingested_dtype": "string"},
        ],
        {"src_column": "assignment_group", "dst_table": "groups", "reverse": {"time": {"table": "tickets", "column": "created_at", "unit": "s"}}},
    )

    refused_idx = tmp_path / "ver_refused_idx"
    with pytest.raises(diskgraph.DiskgraphDataError, match="allow_mutable_fkeys=True"):
        diskgraph.ingest_with_history(cfg, hist, str(refused_idx), mode="versions")
    assert not (refused_idx / "versions").exists()

    bv_idx = tmp_path / "ver_build_versions_idx"
    diskgraph.ingest(cfg, str(bv_idx))
    protected = {"edges.bin", "offsets.bin"}
    base_before = _tree_bytes(bv_idx, names=protected)
    assert {p.name for p in base_before} == protected
    orig_meta = json.loads((bv_idx / "index_metadata.json").read_text())

    with pytest.raises(diskgraph.DiskgraphDataError):
        diskgraph.build_versions(str(bv_idx), hist)
    assert json.loads(diskgraph.build_versions(str(bv_idx), hist, allow_mutable_fkeys=True))["status"] == "ok"
    assert _tree_bytes(bv_idx, names=protected, exclude_versions=True) == base_before

    stub = json.loads((bv_idx / "index_metadata.json").read_text())
    assert stub["format_version"] == 2
    assert stub["metadata_file"] == "index_metadata.v2.json"
    assert stub["index_build_id"] == orig_meta["index_build_id"]
    assert stub["required_features"] == ["versions/v2", "edge_versions/v1"]
    assert "node_types" not in stub

    v2_meta = json.loads((bv_idx / "index_metadata.v2.json").read_text())
    assert v2_meta["index_build_id"] == orig_meta["index_build_id"]
    assert v2_meta["required_features"] == ["versions/v2", "edge_versions/v1"]
    assert v2_meta["node_types"] == orig_meta["node_types"]
    assert v2_meta["edge_relations"] == orig_meta["edge_relations"]

    iwh_idx = tmp_path / "ver_iwh_idx"
    iwh_res = json.loads(diskgraph.ingest_with_history(cfg, hist, str(iwh_idx), mode="versions", allow_mutable_fkeys=True))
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
        rel_fwd, rel_rev = _find_rel(engine, "tickets", "groups"), _find_rel(engine, "groups", "tickets")
        t_nid, g_nid = _lookup_ids(engine, "tickets", [1, 2, 3, 4]), _lookup_ids(engine, "groups", [10, 20, 30])
        fwd_plan, rev_plan = _plan(rel_fwd, 1), _plan(rel_rev, 10)

        for (tpk, tau), exp_gpk in expected_fwd.items():
            nf, ef, feats = _sample_all(engine, {"tickets": [t_nid[tpk]]}, fwd_plan, {"tickets": [tau]}, fused=True)
            nu, eu, _ = _sample_all(engine, {"tickets": [t_nid[tpk]]}, fwd_plan, {"tickets": [tau]}, fused=False)
            assert (nf, ef) == (nu, eu)
            if exp_gpk is None:
                assert nf.get("groups", set()) == set() and ef.get(rel_fwd, set()) == set() and "groups" not in feats
            else:
                assert nf["groups"] == {g_nid[exp_gpk]}
                assert ef[rel_fwd] == {(t_nid[tpk], g_nid[exp_gpk])}
                assert (feats["groups"]["id"][0].as_py(), feats["groups"]["name"][0].as_py()) == (exp_gpk, group_names[exp_gpk])

        for (gpk, tau), exp_tpks in expected_rev.items():
            nf, ef, feats = _sample_all(engine, {"groups": [g_nid[gpk]]}, rev_plan, {"groups": [tau]}, fused=True)
            nu, eu, _ = _sample_all(engine, {"groups": [g_nid[gpk]]}, rev_plan, {"groups": [tau]}, fused=False)
            assert (nf, ef) == (nu, eu)
            exp_tnids = {t_nid[p] for p in exp_tpks}
            assert nf.get("tickets", set()) == exp_tnids
            assert ef.get(rel_rev, set()) == {(g_nid[gpk], n) for n in exp_tnids}
            if exp_tpks:
                assert set(feats["tickets"]["id"].to_pylist()) == exp_tpks
                assert set(feats["tickets"]["title"].to_pylist()) == {f"t{p}" for p in exp_tpks}
            else:
                assert "tickets" not in feats

        for seed_type, seed_id, plan, seed_ts in [
            ("tickets", t_nid[1], _plan(rel_fwd, 4, "uniform"), {"tickets": [1_500]}),
            ("groups", g_nid[20], _plan(rel_rev, 4, "uniform"), {"groups": [1_500]}),
            ("tickets", t_nid[1], fwd_plan, None),
            ("groups", g_nid[20], rev_plan, None),
        ]:
            for fused in (True, False):
                with pytest.raises(diskgraph.DiskgraphConfigError):
                    _sample_all(engine, {seed_type: [seed_id]}, plan, seed_ts, fused=fused)


def test_build_versions_mem_budget_spill_pit_reads(tmp_path):
    n_groups, n_tickets = 10, 200
    groups_p, tickets_p, audit_p = tmp_path / "groups.parquet", tmp_path / "tickets.parquet", tmp_path / "audit.parquet"

    pq.write_table(
        pa.table({"id": pa.array(list(range(1, n_groups + 1)), pa.int64()), "name": pa.array([f"G{g}" for g in range(1, n_groups + 1)], pa.string())}),
        groups_p,
    )
    final_groups = [((t * 3) % n_groups) + 1 for t in range(1, n_tickets + 1)]
    final_notes = [f"note-final-{t:04}-" + ("Z" * 600) for t in range(1, n_tickets + 1)]
    pq.write_table(
        pa.table({
            "id": pa.array(list(range(1, n_tickets + 1)), pa.int64()),
            "group_id": pa.array(final_groups, pa.int64()),
            "notes": pa.array(final_notes, pa.string()),
            "created_at": pa.array([10] * n_tickets, pa.timestamp("s")),
        }),
        tickets_p,
    )

    # >2 MiB audit payload forces spill at mem_budget_mb=1
    changes, init_groups, init_notes = [], {}, {}
    for t in range(1, n_tickets + 1):
        g0, g1 = (t % n_groups) + 1, final_groups[t - 1]
        n0, n1, n2 = f"note-init-{t:04}-" + ("A" * 600), f"note-mid-{t:04}-" + ("B" * 600), final_notes[t - 1]
        init_groups[t], init_notes[t] = g0, n0
        changes.extend([(t, "group_id", str(g0), str(g1), 1_000), (t, "notes", n0, n1, 500), (t, "notes", n1, n2, 1_500)])
    hist = _write_history(audit_p, changes)
    cfg = _graph_cfg(
        "py_versions_spill",
        4,
        groups_p,
        tickets_p,
        [{"name": "id", "dtype": "int64"}, {"name": "name", "dtype": "string"}],
        [
            {"name": "id", "dtype": "int64"},
            {"name": "group_id", "dtype": "int64"},
            {"name": "notes", "dtype": "string"},
            {"name": "created_at", "dtype": "timestamp"},
        ],
        {"src_column": "group_id", "dst_table": "groups", "bidirectional": True},
    )

    idx_bv = tmp_path / "idx_bv"
    diskgraph.ingest(cfg, str(idx_bv))
    rep_unspilled = json.loads(diskgraph.build_versions(str(idx_bv), hist, allow_mutable_fkeys=True))
    assert rep_unspilled["status"] == "ok"
    unspilled_tree = _tree_bytes(idx_bv / "versions")

    assert json.loads(diskgraph.build_versions(str(idx_bv), hist, allow_mutable_fkeys=True, mem_budget_mb=1)) == rep_unspilled
    assert _tree_bytes(idx_bv / "versions") == unspilled_tree

    idx_iwh = tmp_path / "idx_iwh"
    rep_iwh = json.loads(diskgraph.ingest_with_history(cfg, hist, str(idx_iwh), mode="versions", allow_mutable_fkeys=True, mem_budget_mb=1))
    assert rep_iwh["versions"]["status"] == "ok"

    all_t_pks = list(range(1, n_tickets + 1))
    for idx_dir in (idx_bv, idx_iwh):
        assert [p.name for p in idx_dir.iterdir() if p.name.startswith((".versions-", ".edge-"))] == []
        engine = diskgraph.SamplerEngine(str(idx_dir))
        t_nid, g_nid = _lookup_ids(engine, "tickets", all_t_pks), _lookup_ids(engine, "groups", list(range(1, n_groups + 1)))
        fwd_plan = _plan(_find_rel(engine, "tickets", "groups"), 1)
        rev_plan = _plan(_find_rel(engine, "groups", "tickets"), n_tickets + 1)

        for tpk in (1, 42, 137, 200):
            for tau, exp_g, exp_note in [
                (400, init_groups[tpk], init_notes[tpk]),
                (1_200, final_groups[tpk - 1], f"note-mid-{tpk:04}-" + ("B" * 600)),
                (2_000, final_groups[tpk - 1], final_notes[tpk - 1]),
            ]:
                nf, _, feats = _sample_all(engine, {"tickets": [t_nid[tpk]]}, fwd_plan, {"tickets": [tau]}, fused=True)
                assert nf["groups"] == {g_nid[exp_g]}
                assert feats["tickets"]["notes"][0].as_py() == exp_note

        nf_b, _, _ = _sample_all(engine, {"groups": [g_nid[1]]}, rev_plan, {"groups": [400]}, fused=True)
        nf_a, _, _ = _sample_all(engine, {"groups": [g_nid[1]]}, rev_plan, {"groups": [1_200]}, fused=True)
        assert nf_b.get("tickets", set()) == {t_nid[t] for t in all_t_pks if init_groups[t] == 1}
        assert nf_a.get("tickets", set()) == {t_nid[t] for t in all_t_pks if final_groups[t - 1] == 1}

    with pytest.raises(diskgraph.DiskgraphConfigError, match="mem_budget_mb must be >= 1"):
        diskgraph.build_versions(str(idx_bv), hist, allow_mutable_fkeys=True, mem_budget_mb=0)
    with pytest.raises(diskgraph.DiskgraphConfigError, match="mem_budget_mb must be >= 1"):
        diskgraph.ingest_with_history(cfg, hist, str(tmp_path / "idx_m0"), mode="versions", allow_mutable_fkeys=True, mem_budget_mb=0)
    assert json.loads(diskgraph.build_versions(str(idx_bv), hist, True, 1)) == rep_unspilled
