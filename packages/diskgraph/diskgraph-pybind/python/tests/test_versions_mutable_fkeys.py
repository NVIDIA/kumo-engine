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


def _find_rel(engine: diskgraph.SamplerEngine, src: str, dst: str) -> str:
    for rel in json.loads(engine.get_type_mapping())["edge_relations"]:
        if rel["src_type"] == src and rel["dst_type"] == dst:
            return rel["name"]
    raise AssertionError(f"no relation {src} -> {dst}")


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


def _versions_tree_bytes(index_dir: Path) -> dict[Path, bytes]:
    versions_dir = index_dir / "versions"
    return {
        p.relative_to(versions_dir): p.read_bytes()
        for p in versions_dir.rglob("*")
        if p.is_file()
    }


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

    # Default allow_mutable_fkeys=False refuses FK mutations in mode="versions"
    # and guides callers to pass allow_mutable_fkeys=True.
    refused_idx = tmp_path / "ver_refused_idx"
    with pytest.raises(diskgraph.DiskgraphDataError, match="allow_mutable_fkeys=True"):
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


def test_build_versions_mem_budget_spill_pit_reads(tmp_path):
    """diskgraph.build_versions(..., mem_budget_mb=1, allow_mutable_fkeys=True) spills bit-identically and serves exact PIT reads."""
    n_groups = 10
    n_tickets = 200
    groups_p = tmp_path / "groups.parquet"
    tickets_p = tmp_path / "tickets.parquet"
    audit_p = tmp_path / "audit.parquet"

    pq.write_table(
        pa.table({
            "id": pa.array(list(range(1, n_groups + 1)), pa.int64()),
            "name": pa.array([f"G{g}" for g in range(1, n_groups + 1)], pa.string()),
        }),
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

    # Generate > 2 MiB of audit changes (guaranteed to spill at mem_budget_mb=1).
    rows_key, rows_col, rows_old, rows_new, rows_ts = [], [], [], [], []
    init_groups = {}
    init_notes = {}
    for t in range(1, n_tickets + 1):
        g0 = (t % n_groups) + 1
        g1 = final_groups[t - 1]
        init_groups[t] = g0
        rows_key.append(t); rows_col.append("group_id"); rows_old.append(str(g0)); rows_new.append(str(g1)); rows_ts.append(1_000)

        n0 = f"note-init-{t:04}-" + ("A" * 600)
        n1 = f"note-mid-{t:04}-" + ("B" * 600)
        n2 = final_notes[t - 1]
        init_notes[t] = n0
        rows_key.append(t); rows_col.append("notes"); rows_old.append(n0); rows_new.append(n1); rows_ts.append(500)
        rows_key.append(t); rows_col.append("notes"); rows_old.append(n1); rows_new.append(n2); rows_ts.append(1_500)

    pq.write_table(
        pa.table({
            "key": pa.array(rows_key, pa.int64()),
            "column": pa.array(rows_col, pa.string()),
            "old_value": pa.array(rows_old, pa.string()),
            "new_value": pa.array(rows_new, pa.string()),
            "changed_at": pa.array(rows_ts, pa.timestamp("s")),
        }),
        audit_p,
    )

    cfg = json.dumps({
        "dataset_name": "py_versions_spill",
        "num_shards": 4,
        "tables": [
            {
                "name": "groups",
                "primary_key": "id",
                "columns": [
                    {"name": "id", "dtype": "int64"},
                    {"name": "name", "dtype": "string"},
                ],
                "source": {"type": "parquet", "paths": [str(groups_p)]},
            },
            {
                "name": "tickets",
                "primary_key": "id",
                "create_time": "created_at",
                "columns": [
                    {"name": "id", "dtype": "int64"},
                    {"name": "group_id", "dtype": "int64"},
                    {"name": "notes", "dtype": "string"},
                    {"name": "created_at", "dtype": "timestamp"},
                ],
                "fkeys": [
                    {"src_column": "group_id", "dst_table": "groups", "bidirectional": True}
                ],
                "source": {"type": "parquet", "paths": [str(tickets_p)]},
            },
        ],
    })
    hist = json.dumps({
        "tables": {
            "tickets": {
                "audit_log": {
                    "paths": [str(audit_p)],
                    "key": "key",
                    "changed_at": "changed_at",
                    "column": "column",
                    "old_value": "old_value",
                    "new_value": "new_value",
                }
            }
        }
    })

    # Path 1: ingest + build_versions unspilled vs mem_budget_mb=1 must be byte-identical.
    idx_bv = tmp_path / "idx_bv"
    diskgraph.ingest(cfg, str(idx_bv))
    rep_unspilled = json.loads(
        diskgraph.build_versions(str(idx_bv), hist, allow_mutable_fkeys=True)
    )
    assert rep_unspilled["status"] == "ok"
    unspilled_tree = _versions_tree_bytes(idx_bv)

    rep_bv = json.loads(
        diskgraph.build_versions(str(idx_bv), hist, allow_mutable_fkeys=True, mem_budget_mb=1)
    )
    assert rep_bv == rep_unspilled
    assert _versions_tree_bytes(idx_bv) == unspilled_tree

    # Path 2: ingest_with_history(..., mode="versions", allow_mutable_fkeys=True, mem_budget_mb=1)
    idx_iwh = tmp_path / "idx_iwh"
    rep_iwh = json.loads(
        diskgraph.ingest_with_history(
            cfg, hist, str(idx_iwh), mode="versions", allow_mutable_fkeys=True, mem_budget_mb=1
        )
    )
    assert rep_iwh["versions"]["status"] == "ok"

    for idx_dir in (idx_bv, idx_iwh):
        # Verify zero leftover temp/spill files or directories.
        leftovers = [p.name for p in idx_dir.iterdir() if p.name.startswith((".versions-", ".edge-"))]
        assert leftovers == []

        engine = diskgraph.SamplerEngine(str(idx_dir))
        rel_fwd = _find_rel(engine, "tickets", "groups")
        rel_rev = _find_rel(engine, "groups", "tickets")
        all_t_pks = list(range(1, n_tickets + 1))
        t_pks = [1, 42, 137, 200]
        g_pks = list(range(1, n_groups + 1))
        t_nid = dict(zip(all_t_pks, engine.lookup_node_ids("tickets", pa.array(all_t_pks, pa.int64()))))
        g_nid = dict(zip(g_pks, engine.lookup_node_ids("groups", pa.array(g_pks, pa.int64()))))

        fwd_plan = {
            "layers": [{
                "fanouts": {rel_fwd: {"fanout": 1, "mode": "temporal_most_recent", "absent_key_policy": "uniform_fallback"}},
                "default_fanout": None,
            }]
        }
        rev_plan = {
            "layers": [{
                "fanouts": {rel_rev: {"fanout": n_tickets + 1, "mode": "temporal_most_recent", "absent_key_policy": "uniform_fallback"}},
                "default_fanout": None,
            }]
        }
        for tpk in t_pks:
            # tau=400: before notes@500 and group_id@1000
            nf, _, feats = _sample_all(engine, {"tickets": [t_nid[tpk]]}, fwd_plan, {"tickets": [400]}, fused=True)
            assert nf["groups"] == {g_nid[init_groups[tpk]]}
            assert feats["tickets"]["notes"][0].as_py() == init_notes[tpk]

            # tau=1200: after group_id@1000, at mid notes (between 500 and 1500)
            nf, _, feats = _sample_all(engine, {"tickets": [t_nid[tpk]]}, fwd_plan, {"tickets": [1_200]}, fused=True)
            assert nf["groups"] == {g_nid[final_groups[tpk - 1]]}
            assert feats["tickets"]["notes"][0].as_py() == f"note-mid-{tpk:04}-" + ("B" * 600)

            # tau=2000: latest state
            nf, _, feats = _sample_all(engine, {"tickets": [t_nid[tpk]]}, fwd_plan, {"tickets": [2_000]}, fused=True)
            assert nf["groups"] == {g_nid[final_groups[tpk - 1]]}
            assert feats["tickets"]["notes"][0].as_py() == final_notes[tpk - 1]

        # Reverse PIT check: group 1's incoming tickets before and after group_id@1000.
        exp_before = {t_nid[t] for t in all_t_pks if init_groups[t] == 1}
        exp_after = {t_nid[t] for t in all_t_pks if final_groups[t - 1] == 1}
        nf_b, _, _ = _sample_all(engine, {"groups": [g_nid[1]]}, rev_plan, {"groups": [400]}, fused=True)
        nf_a, _, _ = _sample_all(engine, {"groups": [g_nid[1]]}, rev_plan, {"groups": [1_200]}, fused=True)
        assert nf_b.get("tickets", set()) == exp_before
        assert nf_a.get("tickets", set()) == exp_after

    # mem_budget_mb=0 must be rejected with DiskgraphConfigError in both entrypoints.
    with pytest.raises(diskgraph.DiskgraphConfigError, match="mem_budget_mb must be >= 1"):
        diskgraph.build_versions(str(idx_bv), hist, allow_mutable_fkeys=True, mem_budget_mb=0)
    with pytest.raises(diskgraph.DiskgraphConfigError, match="mem_budget_mb must be >= 1"):
        diskgraph.ingest_with_history(
            cfg, hist, str(tmp_path / "idx_m0"), mode="versions", allow_mutable_fkeys=True, mem_budget_mb=0
        )

    # Positional argument compatibility: build_versions(index_dir, history_json, allow_mutable_fkeys, mem_budget_mb)
    rep_pos = json.loads(diskgraph.build_versions(str(idx_bv), hist, True, 1))
    assert rep_pos == rep_unspilled
