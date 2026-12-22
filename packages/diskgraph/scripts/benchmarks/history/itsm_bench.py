#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end multi-table ITSM Change-Failure-Prediction (CFP) history benchmark.

Benchmarks `baseline`, `versions` (versions sidecar on `--base-state latest`),
`versions_mutfk` (sidecar + mutable FKs via `allow_mutable_fkeys=True`),
`event_table_ff`, and `event_table_ff_mutfk` across:
  1. Isolated-subprocess build (materialize + DiskGraph ingest, 50 ms Peak SSD poll).
  2. Point-in-time oracle verification (state transitions + forward/reverse mutable FK traversal).
  3. 3-hop CFP PyTorch HeteroGNN GPU/CPU training (optional cold NVMe + cgroup RAM cap).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ALL_MODES = [
    "baseline",
    "versions",
    "versions_mutfk",
    "event_table_ff",
    "event_table_ff_mutfk",
]


def _du_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def _read_proc_io() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for ln in Path("/proc/self/io").read_text(encoding="utf-8").splitlines():
            k, v = ln.split(":", 1)
            out[k.strip()] = int(v.strip())
    except OSError:
        pass
    return out


def _evict_page_cache(root: Path) -> int:
    """Advise kernel to drop cached pages for all files under `root`."""
    try:
        libc = ctypes.CDLL("libc.so.6")
    except OSError:
        return 0
    evicted = 0
    for dirpath, _, files in os.walk(root):
        for fn in files:
            p = os.path.join(dirpath, fn)
            try:
                fd = os.open(p, os.O_RDONLY)
                try:
                    sz = os.fstat(fd).st_size
                    if sz > 0:
                        libc.posix_fadvise(fd, ctypes.c_long(0), ctypes.c_long(sz), ctypes.c_int(4))
                        evicted += sz
                finally:
                    os.close(fd)
            except OSError:
                pass
    return evicted


def _to_seconds(arr: Any) -> Any:
    unit = arr.type.unit
    scale = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}[unit]
    return arr.cast("int64").to_numpy(zero_copy_only=False) // scale


def _find_rel(rels: list[dict[str, Any]], src: str, dst: str, substr: str | None = None) -> str | None:
    for r in rels:
        if r["src_type"] == src and r["dst_type"] == dst:
            if substr is None or substr in r["name"]:
                return r["name"]
    return None


def _build_cfp_plan(engine: Any, mode: str) -> tuple[dict[str, Any], list[str]]:
    """Build a realistic 3-hop CFP sampling plan adapted to the schema of `mode`."""
    rels = json.loads(engine.get_type_mapping())["edge_relations"]
    is_event = mode.startswith("event_table")
    is_mutfk = "mutfk" in mode
    is_versions = mode.startswith("versions")
    ev_fanout = 1
    non_temp_mode = "temporal_most_recent" if is_versions else "uniform"

    l0: dict[str, Any] = {}
    l1: dict[str, Any] = {}
    l2: dict[str, Any] = {}

    if is_event:
        r = _find_rel(rels, "change_request", "change_request__events")
        if r:
            l0[r] = {"fanout": ev_fanout, "mode": "temporal_most_recent", "absent_key_policy": "reject_plan"}
    for dst, f, m in [
        ("change_task", 3, "temporal_most_recent"),
        ("conflict", 2, "temporal_most_recent"),
        ("task_ci", 2, non_temp_mode),
    ]:
        r = _find_rel(rels, "change_request", dst)
        if r:
            l0[r] = {"fanout": f, "mode": m, "absent_key_policy": "uniform_fallback"}

    if is_event and is_mutfk:
        for dst, sub in [("cmdb_ci", "cmdb_ci"), ("sys_user_group", "assignment_group")]:
            r = _find_rel(rels, "change_request__events", dst, sub)
            if r:
                l1[r] = {"fanout": 1, "mode": "uniform", "absent_key_policy": "uniform_fallback"}
    else:
        for dst, sub in [("cmdb_ci", "cmdb_ci"), ("sys_user_group", "assignment_group")]:
            r = _find_rel(rels, "change_request", dst, sub)
            if r:
                l0[r] = {"fanout": 1, "mode": non_temp_mode, "absent_key_policy": "uniform_fallback"}

    r_tci = _find_rel(rels, "task_ci", "cmdb_ci", "ci_item")
    if r_tci:
        l1[r_tci] = {"fanout": 1, "mode": non_temp_mode, "absent_key_policy": "uniform_fallback"}

    if is_event:
        r = _find_rel(rels, "cmdb_ci", "cmdb_ci__events")
        if r:
            l2[r] = {"fanout": ev_fanout, "mode": "temporal_most_recent", "absent_key_policy": "uniform_fallback"}
    r_inc = _find_rel(rels, "cmdb_ci", "incident", "cmdb_ci")
    if r_inc:
        l2[r_inc] = {"fanout": 4, "mode": "temporal_most_recent", "absent_key_policy": "uniform_fallback"}
    r_rel = _find_rel(rels, "cmdb_ci", "cmdb_rel_ci")
    if r_rel:
        l2[r_rel] = {"fanout": 3, "mode": non_temp_mode, "absent_key_policy": "uniform_fallback"}

    layers = [{"fanouts": fm, "default_fanout": None} for fm in (l0, l1, l2) if fm]
    used_rels = [k for fm in (l0, l1, l2) for k in fm]
    return {"layers": layers}, used_rels


# ---------------------------------------------------------------------------
# Subprocess Worker: Build
# ---------------------------------------------------------------------------
def _worker_build(args: argparse.Namespace) -> None:
    import diskgraph

    data_dir = Path(args.data_dir)
    mode_dir = Path(args.mode_dir)
    idx_dir = mode_dir / "index"
    ev_dir = mode_dir / "events"
    cfg_json = (data_dir / "config.json").read_text(encoding="utf-8")

    io0 = _read_proc_io()
    t0 = time.perf_counter()
    t_mat = 0.0
    migrated_fkeys = 0
    event_rows = 0
    audited_tables = 0

    if args.mode == "baseline":
        diskgraph.ingest(cfg_json, str(idx_dir))
    elif args.mode == "versions":
        hist_json = (data_dir / "history_per_table_non_fk.json").read_text(encoding="utf-8")
        res = json.loads(
            diskgraph.ingest_with_history(
                cfg_json, hist_json, str(idx_dir), mode="versions", mem_budget_mb=args.mem_budget_mb
            )
        )
        audited_tables = len(res.get("versions", {}).get("tables", {}))
    elif args.mode == "versions_mutfk":
        uni = json.loads((data_dir / "history_unified_full.json").read_text(encoding="utf-8"))["audit_log"]
        meta_p = data_dir / "dataset_meta.json"
        if meta_p.exists():
            aud_tables = sorted(json.loads(meta_p.read_text(encoding="utf-8"))["sys_audit_full_by_table"].keys())
        else:
            aud_tables = sorted(
                json.loads((data_dir / "history_per_table_non_fk.json").read_text(encoding="utf-8"))["tables"].keys()
            )
        per_tbl_spec = {
            "audit_log": {
                "paths": uni["paths"],
                "table": uni["table_column"],
                "key": uni["key"],
                "column": uni["column"],
                "old_value": uni["old_value"],
                "new_value": uni["new_value"],
                "changed_at": uni["changed_at"],
            }
        }
        hist_json = json.dumps({"tables": {t: per_tbl_spec for t in aud_tables}})
        res = json.loads(
            diskgraph.ingest_with_history(
                cfg_json,
                hist_json,
                str(idx_dir),
                mode="versions",
                mem_budget_mb=args.mem_budget_mb,
                allow_mutable_fkeys=True,
            )
        )
        audited_tables = len(res.get("versions", {}).get("tables", {}))
    elif args.mode.startswith("event_table"):
        is_mutfk = "mutfk" in args.mode
        hist_name = "history_unified_full.json" if is_mutfk else "history_unified_non_fk.json"
        hist_json = (data_dir / hist_name).read_text(encoding="utf-8")
        tm0 = time.perf_counter()
        payload = json.loads(
            diskgraph.materialize_event_tables(
                cfg_json,
                hist_json,
                str(ev_dir),
                base_state=args.base_state,
                mem_budget_mb=args.mem_budget_mb,
                allow_mutable_fkeys=is_mutfk,
            )
        )
        t_mat = time.perf_counter() - tm0
        cfg_out = payload["config"]
        rep = payload["report"]["tables"]
        ev_tables = [t for t in cfg_out["tables"] if t["name"].endswith("__events")]
        audited_tables = len(ev_tables)
        migrated_fkeys = sum(max(0, len(t.get("fkeys", [])) - 1) for t in ev_tables)
        event_rows = sum(v["event_rows"] for v in rep.values())
        diskgraph.ingest(json.dumps(cfg_out), str(idx_dir))
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    t_total = time.perf_counter() - t0
    io1 = _read_proc_io()
    ru = resource.getrusage(resource.RUSAGE_SELF)
    out = {
        "materialize_s": round(t_mat, 3),
        "ingest_s": round(t_total - t_mat, 3),
        "total_build_s": round(t_total, 3),
        "cpu_pct": round(100.0 * (ru.ru_utime + ru.ru_stime) / max(t_total, 1e-6), 1),
        "peak_rss_mb": round(ru.ru_maxrss / 1024.0, 1),
        "ssd_read_mb": round((io1.get("read_bytes", 0) - io0.get("read_bytes", 0)) / 1e6, 1),
        "ssd_write_mb": round((io1.get("write_bytes", 0) - io0.get("write_bytes", 0)) / 1e6, 1),
        "index_ssd_mb": round(_du_bytes(idx_dir) / 1e6, 1),
        "ev_parquet_mb": round(_du_bytes(ev_dir) / 1e6, 1),
        "audited_tables": audited_tables,
        "migrated_fkeys": migrated_fkeys,
        "event_rows": event_rows,
    }
    print(json.dumps(out))


# ---------------------------------------------------------------------------
# Subprocess Worker: PIT Oracle Check
# ---------------------------------------------------------------------------
def _worker_oracle(args: argparse.Namespace) -> None:
    import diskgraph
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if not (args.mode.startswith("event_table") or args.mode.startswith("versions")):
        print(json.dumps({"skipped": True}))
        return

    data_dir = Path(args.data_dir)
    idx_dir = Path(args.mode_dir) / "index"
    eng = diskgraph.SamplerEngine(str(idx_dir))
    mapping = json.loads(eng.get_type_mapping())
    rels = mapping["edge_relations"]
    ntypes = mapping["node_types"]

    def sample_feats(seeds: dict[str, list[int]], plan: dict[str, Any], ts: dict[str, list[int]]) -> dict[str, pa.Table]:
        batches: dict[str, list[pa.RecordBatch]] = {}
        for ev in eng.sample(
            seeds, json.dumps(plan), fused=True,
            seed_timestamps=ts, swap_edge_direction=False,
            seed_timestamp_unit=diskgraph.TimeUnit.Seconds,
        ):
            if ev["type"] == "feature":
                batches.setdefault(ntypes[ev["type_id"]], []).append(ev["batch"])
        return {k: pa.Table.from_batches(v) for k, v in batches.items()}

    def sample_nodes(seeds: dict[str, list[int]], plan: dict[str, Any], ts: dict[str, list[int]]) -> dict[str, set[int]]:
        nodes: dict[str, set[int]] = {}
        for ev in eng.sample(
            seeds, json.dumps(plan), fused=False,
            seed_timestamps=ts, swap_edge_direction=False,
            seed_timestamp_unit=diskgraph.TimeUnit.Seconds,
        ):
            if ev["type"] == "node":
                nodes.setdefault(ntypes[ev["type_id"]], set()).update(ev["batch"]["id_b"].to_pylist())
        return nodes

    audit = pq.read_table(
        data_dir / "sys_audit.parquet",
        columns=["tablename", "documentid", "fieldname", "oldvalue", "newvalue", "sys_created_on"],
    )
    cr_aud = audit.filter(pc.equal(audit["tablename"], "change_request"))
    st_aud = cr_aud.filter(pc.equal(cr_aud["fieldname"], "state"))
    st_ts_s = _to_seconds(st_aud["sys_created_on"])
    n_st = min(50, st_aud.num_rows)

    if args.mode.startswith("versions"):
        plan_self: dict[str, Any] = {"layers": []}
        st_ok = 0
        for i in range(n_st):
            doc_id = st_aud["documentid"][i].as_py()
            old_v, new_v, ts_s = st_aud["oldvalue"][i].as_py(), st_aud["newvalue"][i].as_py(), int(st_ts_s[i])
            nid = eng.lookup_node_ids("change_request", pa.array([doc_id], pa.string()))[0]
            got_b = sample_feats({"change_request": [nid]}, plan_self, {"change_request": [ts_s - 1]})["change_request"]["state"][0].as_py()
            got_a = sample_feats({"change_request": [nid]}, plan_self, {"change_request": [ts_s]})["change_request"]["state"][0].as_py()
            if got_b == old_v and got_a == new_v:
                st_ok += 1

        out: dict[str, str] = {"state_exact": f"{st_ok}/{n_st}"}
        if "mutfk" in args.mode:
            ag_aud = cr_aud.filter(pc.equal(cr_aud["fieldname"], "assignment_group"))
            ag_ts_s = _to_seconds(ag_aud["sys_created_on"])
            cr_grp_rel = _find_rel(rels, "change_request", "sys_user_group", "assignment_group")
            grp_cr_rel = _find_rel(rels, "sys_user_group", "change_request", "assignment_group")
            assert cr_grp_rel is not None and grp_cr_rel is not None
            plan_fwd = {
                "layers": [{
                    "fanouts": {cr_grp_rel: {"fanout": 1, "mode": "temporal_most_recent", "absent_key_policy": "uniform_fallback"}},
                    "default_fanout": None,
                }]
            }
            plan_rev = {
                "layers": [{
                    "fanouts": {grp_cr_rel: {"fanout": 100_000, "mode": "temporal_most_recent", "absent_key_policy": "uniform_fallback"}},
                    "default_fanout": None,
                }]
            }
            n_fk = min(50, ag_aud.num_rows)
            fwd_ok = 0
            rev_ok = 0
            for i in range(n_fk):
                doc_id = ag_aud["documentid"][i].as_py()
                old_g, new_g, ts_s = ag_aud["oldvalue"][i].as_py(), ag_aud["newvalue"][i].as_py(), int(ag_ts_s[i])
                cr_nid = eng.lookup_node_ids("change_request", pa.array([doc_id], pa.string()))[0]
                g_b = sample_feats({"change_request": [cr_nid]}, plan_fwd, {"change_request": [ts_s - 1]})["sys_user_group"]["sys_id"][0].as_py()
                g_a = sample_feats({"change_request": [cr_nid]}, plan_fwd, {"change_request": [ts_s]})["sys_user_group"]["sys_id"][0].as_py()
                if g_b == old_g and g_a == new_g:
                    fwd_ok += 1

                old_g_nid, new_g_nid = eng.lookup_node_ids("sys_user_group", pa.array([old_g, new_g], pa.string()))
                old_before = sample_nodes({"sys_user_group": [old_g_nid]}, plan_rev, {"sys_user_group": [ts_s - 1]}).get("change_request", set())
                old_after = sample_nodes({"sys_user_group": [old_g_nid]}, plan_rev, {"sys_user_group": [ts_s]}).get("change_request", set())
                new_before = sample_nodes({"sys_user_group": [new_g_nid]}, plan_rev, {"sys_user_group": [ts_s - 1]}).get("change_request", set())
                new_after = sample_nodes({"sys_user_group": [new_g_nid]}, plan_rev, {"sys_user_group": [ts_s]}).get("change_request", set())
                if (
                    cr_nid in old_before
                    and cr_nid not in old_after
                    and cr_nid not in new_before
                    and cr_nid in new_after
                ):
                    rev_ok += 1
            out["mutfk_fwd_exact"] = f"{fwd_ok}/{n_fk}"
            out["mutfk_rev_exact"] = f"{rev_ok}/{n_fk}"
        print(json.dumps(out))
        return

    cr_ev_rel = _find_rel(rels, "change_request", "change_request__events")
    assert cr_ev_rel is not None

    plan_1hop = {"layers": [{"fanouts": {cr_ev_rel: {"fanout": 1, "mode": "temporal_most_recent", "absent_key_policy": "reject_plan"}}, "default_fanout": None}]}
    st_ok = 0
    for i in range(n_st):
        doc_id = st_aud["documentid"][i].as_py()
        old_v, new_v, ts_s = st_aud["oldvalue"][i].as_py(), st_aud["newvalue"][i].as_py(), int(st_ts_s[i])
        nid = eng.lookup_node_ids("change_request", pa.array([doc_id], pa.string()))[0]
        got_b = sample_feats({"change_request": [nid]}, plan_1hop, {"change_request": [ts_s - 1]})["change_request__events"]["state"][0].as_py()
        got_a = sample_feats({"change_request": [nid]}, plan_1hop, {"change_request": [ts_s]})["change_request__events"]["state"][0].as_py()
        if got_b == old_v and got_a == new_v:
            st_ok += 1

    fk_ok, n_fk = 0, 0
    if "mutfk" in args.mode:
        ag_aud = cr_aud.filter(pc.equal(cr_aud["fieldname"], "assignment_group"))
        ag_ts_s = _to_seconds(ag_aud["sys_created_on"])
        ev_grp_rel = _find_rel(rels, "change_request__events", "sys_user_group", "assignment_group")
        assert ev_grp_rel is not None
        plan_2hop = {"layers": [
            {"fanouts": {cr_ev_rel: {"fanout": 1, "mode": "temporal_most_recent", "absent_key_policy": "reject_plan"}}, "default_fanout": None},
            {"fanouts": {ev_grp_rel: {"fanout": 1, "mode": "uniform", "absent_key_policy": "uniform_fallback"}}, "default_fanout": None},
        ]}
        n_fk = min(50, ag_aud.num_rows)
        for i in range(n_fk):
            doc_id = ag_aud["documentid"][i].as_py()
            old_g, new_g, ts_s = ag_aud["oldvalue"][i].as_py(), ag_aud["newvalue"][i].as_py(), int(ag_ts_s[i])
            nid = eng.lookup_node_ids("change_request", pa.array([doc_id], pa.string()))[0]
            g_b = sample_feats({"change_request": [nid]}, plan_2hop, {"change_request": [ts_s - 1]})["sys_user_group"]["sys_id"][0].as_py()
            g_a = sample_feats({"change_request": [nid]}, plan_2hop, {"change_request": [ts_s]})["sys_user_group"]["sys_id"][0].as_py()
            if g_b == old_g and g_a == new_g:
                fk_ok += 1

    print(json.dumps({"state_exact": f"{st_ok}/{n_st}", "mutfk_2hop_exact": f"{fk_ok}/{n_fk}"}))


# ---------------------------------------------------------------------------
# Subprocess Worker: 3-Hop CFP PyTorch HeteroGNN Training
# ---------------------------------------------------------------------------
def _worker_train(args: argparse.Namespace) -> None:
    import diskgraph
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    import torch.nn as nn

    sys.path.insert(0, str(SCRIPT_DIR))
    from train_gpu import featurize_arrow_table

    data_dir = Path(args.data_dir)
    idx_dir = Path(args.mode_dir) / "index"
    if args.cold_sampling:
        _evict_page_cache(idx_dir)

    dev_str = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    device = torch.device(dev_str)
    use_cuda = device.type == "cuda"

    eng = diskgraph.SamplerEngine(str(idx_dir))
    ntypes = json.loads(eng.get_type_mapping())["node_types"]
    plan_dict, used_rels = _build_cfp_plan(eng, args.mode)
    plan_json = json.dumps(plan_dict)

    cr_tbl = pq.read_table(data_dir / "tables" / "change_request.parquet", columns=["sys_id", "start_date", "close_code"])
    total_needed = min(cr_tbl.num_rows, args.steps_per_epoch * args.batch_size)
    cr_ids_arr = cr_tbl["sys_id"].slice(0, total_needed).combine_chunks()
    seed_nids = np.asarray(eng.lookup_node_ids("change_request", cr_ids_arr), dtype=np.int64)
    seed_ts = _to_seconds(cr_tbl["start_date"].slice(0, total_needed))
    # Binary CFP target: 1.0 if close_code indicates issue/failure, else 0.0.
    # For --base-state initial, close_code is null in base rows and recorded in sys_audit.
    cc = cr_tbl["close_code"].slice(0, total_needed).to_pylist()
    if args.base_state == "initial":
        import pyarrow.compute as pc

        aud = pq.read_table(
            data_dir / "sys_audit.parquet",
            columns=["tablename", "documentid", "fieldname", "newvalue", "sys_created_on"],
        )
        cc_aud = aud.filter(
            pc.and_(
                pc.equal(aud["tablename"], "change_request"),
                pc.equal(aud["fieldname"], "close_code"),
            )
        )
        latest_cc: dict[str, tuple[int, str | None]] = {}
        cc_docs = cc_aud["documentid"].to_pylist()
        cc_vals = cc_aud["newvalue"].to_pylist()
        cc_ts = _to_seconds(cc_aud["sys_created_on"]).tolist()
        for doc_id, val, ts in zip(cc_docs, cc_vals, cc_ts):
            prev = latest_cc.get(doc_id)
            if prev is None or ts >= prev[0]:
                latest_cc[doc_id] = (ts, val)
        cc = [
            latest_cc[doc_id][1] if doc_id in latest_cc else base_val
            for doc_id, base_val in zip(cr_ids_arr.to_pylist(), cc)
        ]
    labels = np.array([1.0 if (v is not None and v != "Successful") else 0.0 for v in cc], dtype=np.float32)

    hidden = 64
    vocab_size = 1024

    class CFPTypeEnc(nn.Module):
        def __init__(self, n_num: int, n_cat: int) -> None:
            super().__init__()
            self.lin = nn.Linear(max(1, n_num), hidden)
            self.emb = nn.Embedding(vocab_size, hidden) if n_cat > 0 else None

        def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
            h = self.lin(x_num)
            if self.emb is not None and x_cat.shape[1] > 0:
                h = h + self.emb(x_cat).mean(dim=1)
            return torch.relu(h)

    class CFPHeteroGNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoders = nn.ModuleDict()
            self.agg = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))

        def ensure(self, nt: str, n_num: int, n_cat: int) -> CFPTypeEnc:
            if nt not in self.encoders:
                self.encoders[nt] = CFPTypeEnc(n_num, n_cat).to(device)
            return self.encoders[nt]

        def forward(self, feats: dict[str, tuple[torch.Tensor, torch.Tensor]], bs: int) -> torch.Tensor:
            ctx_vecs = []
            seed_h = None
            for nt, (xn, xc) in feats.items():
                h = self.ensure(nt, xn.shape[1], xc.shape[1])(xn, xc)
                if nt == "change_request":
                    seed_h = h[:bs]
                else:
                    ctx_vecs.append(h.mean(dim=0, keepdim=True))
            if seed_h is None:
                seed_h = torch.zeros((bs, hidden), device=device)
            ctx = torch.stack(ctx_vecs, dim=0).mean(dim=0).expand(seed_h.shape[0], -1) if ctx_vecs else torch.zeros_like(seed_h)
            return self.agg(torch.cat([seed_h, ctx], dim=1)).squeeze(-1)

    model = CFPHeteroGNN().to(device)
    opt: torch.optim.Optimizer | None = None
    registered_encoders: set[str] = set()
    loss_fn = nn.BCEWithLogitsLoss()
    n_steps = total_needed // args.batch_size
    rng = np.random.default_rng(123)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    epoch_stats: list[dict[str, Any]] = []
    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(total_needed)
        io0 = _read_proc_io()
        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        step_ms: list[float] = []
        data_s_tot = 0.0
        nodes_tot = 0
        t_ep0 = time.perf_counter()

        for step in range(n_steps):
            t_st0 = time.perf_counter()
            sl = perm[step * args.batch_size : (step + 1) * args.batch_size]
            s_nids = seed_nids[sl].tolist()
            s_ts = seed_ts[sl].tolist()
            y_np = labels[sl]

            batches: dict[str, list[pa.RecordBatch]] = {}
            for ev in eng.sample(
                {"change_request": s_nids},
                plan_json,
                fused=True,
                seed_timestamps={"change_request": s_ts},
                swap_edge_direction=False,
                seed_timestamp_unit=diskgraph.TimeUnit.Seconds,
            ):
                if ev["type"] == "feature":
                    batches.setdefault(ntypes[ev["type_id"]], []).append(ev["batch"])

            feats_gpu: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for nt, b_list in batches.items():
                tbl = pa.Table.from_batches(b_list)
                nodes_tot += tbl.num_rows
                if "close_code" in tbl.column_names:
                    tbl = tbl.drop(["close_code"])
                nm, cm = featurize_arrow_table(tbl, vocab_size=vocab_size)
                feats_gpu[nt] = (
                    torch.from_numpy(nm).to(device, non_blocking=use_cuda),
                    torch.from_numpy(cm).to(device, non_blocking=use_cuda),
                )
            y_t = torch.from_numpy(y_np).to(device, non_blocking=use_cuda)
            if use_cuda:
                torch.cuda.synchronize(device)
            t_data = time.perf_counter() - t_st0
            data_s_tot += t_data

            # Ensure lazy encoders initialized and registered with optimizer
            logits = model(feats_gpu, len(s_nids))
            if opt is None:
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                registered_encoders = set(model.encoders.keys())
            else:
                new_encs = set(model.encoders.keys()) - registered_encoders
                for enc_nt in sorted(new_encs):
                    opt.add_param_group({"params": list(model.encoders[enc_nt].parameters())})
                    registered_encoders.add(enc_nt)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(logits, y_t[: logits.shape[0]])
            loss.backward()
            opt.step()
            if use_cuda:
                torch.cuda.synchronize(device)
            step_ms.append((time.perf_counter() - t_st0) * 1000.0)

        t_ep = time.perf_counter() - t_ep0
        io1 = _read_proc_io()
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        epoch_stats.append({
            "epoch": ep,
            "steps_per_s": round(n_steps / max(t_ep, 1e-6), 2),
            "step_p50_ms": round(statistics.median(step_ms), 2) if step_ms else 0.0,
            "data_pct": round(100.0 * data_s_tot / max(t_ep, 1e-6), 1),
            "ssd_read_mb": round((io1.get("read_bytes", 0) - io0.get("read_bytes", 0)) / 1e6, 1),
            "ru_majflt": ru1.ru_majflt - ru0.ru_majflt,
            "peak_rss_mb": round(ru1.ru_maxrss / 1024.0, 1),
            "avg_nodes_per_batch": round(nodes_tot / max(n_steps, 1), 1),
            "gpu_peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if use_cuda else 0.0,
        })

    print(json.dumps({
        "device": str(device),
        "relations": len(used_rels),
        "epochs": epoch_stats,
        "final": epoch_stats[-1] if epoch_stats else {},
    }))


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def _run_subprocess(cmd: list[str], poll_dir: Path | None = None) -> tuple[dict[str, Any], float]:
    peak = [0]
    stop = threading.Event()
    t = None
    if poll_dir is not None:
        def poller() -> None:
            while not stop.is_set():
                b = _du_bytes(poll_dir)
                if b > peak[0]:
                    peak[0] = b
                stop.wait(0.05)
        t = threading.Thread(target=poller, daemon=True)
        t.start()

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if t is not None:
        stop.set()
        t.join()
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess failed ({proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr}")
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1]), round(peak[0] / 1e6, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-table ITSM CFP history benchmark suite.")
    ap.add_argument("--data-dir", type=Path, required=True, help="Dataset directory (generated if missing)")
    ap.add_argument("--work-dir", type=Path, required=True, help="Output directory for indexes and results.json")
    ap.add_argument("--scale", type=int, default=1, help="Dataset scale if generating (1=550K/2M, 10=5.5M/20M)")
    ap.add_argument("--base-state", choices=["latest", "initial"], default="latest")
    ap.add_argument("--force-gen", action="store_true", help="Regenerate dataset even if data-dir exists")
    ap.add_argument("--modes", default="baseline,versions,versions_mutfk,event_table_ff,event_table_ff_mutfk")
    ap.add_argument("--mem-budget-mb", type=int, default=512)
    ap.add_argument("--memory-max", default=None, help="Optional cgroup v2 MemoryMax cap for training (e.g. 2G)")
    ap.add_argument("--cold-sampling", action="store_true", help="Drop index page cache before training")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--steps-per-epoch", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--verify-oracle", action="store_true")
    ap.add_argument("--keep-indexes", action="store_true", help="Keep built indexes on disk after benchmark")
    # Internal worker dispatch flags
    ap.add_argument("--_worker", choices=["build", "oracle", "train"], default=None)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--mode-dir", default=None)
    args = ap.parse_args()

    if args._worker == "build":
        _worker_build(args)
        return
    if args._worker == "oracle":
        _worker_oracle(args)
        return
    if args._worker == "train":
        _worker_train(args)
        return

    # 1. Generate dataset if missing or forced
    if args.force_gen or not (args.data_dir / "config.json").exists():
        print(f"[gen] Generating ITSM CFP dataset (scale={args.scale}, base_state={args.base_state}) -> {args.data_dir}", flush=True)
        subprocess.run(
            [
                sys.executable, str(SCRIPT_DIR / "gen_itsm_cfp.py"),
                "--scale", str(args.scale), "--base-state", args.base_state,
                "--out-dir", str(args.data_dir),
            ],
            check=True,
        )
    else:
        meta_path = args.data_dir / "dataset_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_bs = meta.get("base_state")
            if meta_bs != args.base_state:
                raise SystemExit(
                    f"Existing dataset at {args.data_dir} has base_state={meta_bs!r}, "
                    f"which does not match --base-state {args.base_state!r}; pass --force-gen or matching --base-state"
                )

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ALL_MODES:
            raise SystemExit(f"Unsupported mode '{m}'. Choose from: {', '.join(ALL_MODES)}")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "data_dir": str(args.data_dir),
        "base_state": args.base_state,
        "memory_max": args.memory_max,
        "cold_sampling": args.cold_sampling,
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "batch_size": args.batch_size,
        "modes": {},
    }

    for mode in modes:
        if mode.startswith("versions") and args.base_state != "latest":
            print(f"[skip] {mode} requires --base-state latest (current: {args.base_state})", flush=True)
            results["modes"][mode] = {"skipped": f"{mode} requires --base-state latest"}
            continue

        mode_dir = args.work_dir / mode
        resolved_data = args.data_dir.resolve()
        resolved_mode = mode_dir.resolve()
        if resolved_data == resolved_mode or resolved_mode in resolved_data.parents:
            raise SystemExit(
                f"Refusing to delete {resolved_mode} because --data-dir ({resolved_data}) is inside it"
            )
        shutil.rmtree(mode_dir, ignore_errors=True)
        mode_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{mode}] Building index...", flush=True)
        build_cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--_worker", "build", "--mode", mode, "--mode-dir", str(mode_dir),
            "--data-dir", str(args.data_dir), "--work-dir", str(args.work_dir),
            "--base-state", args.base_state, "--mem-budget-mb", str(args.mem_budget_mb),
        ]
        b_res, peak_ssd_mb = _run_subprocess(build_cmd, poll_dir=mode_dir)
        final_mb = b_res["index_ssd_mb"] + b_res["ev_parquet_mb"]
        peak_ssd_mb = max(peak_ssd_mb, round(final_mb, 1))
        b_res["peak_ssd_mb"] = peak_ssd_mb
        b_res["peak_ssd_delta_mb"] = round(max(0.0, peak_ssd_mb - final_mb), 1)
        print(
            f"  build: mat={b_res['materialize_s']:.2f}s ing={b_res['ingest_s']:.2f}s "
            f"tot={b_res['total_build_s']:.2f}s | idx={b_res['index_ssd_mb']:.1f}MB "
            f"peak_ssd_delta={b_res['peak_ssd_delta_mb']:.1f}MB | rss={b_res['peak_rss_mb']:.0f}MB",
            flush=True,
        )

        o_res: dict[str, Any] = {}
        if args.verify_oracle:
            o_cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--_worker", "oracle", "--mode", mode, "--mode-dir", str(mode_dir),
                "--data-dir", str(args.data_dir), "--work-dir", str(args.work_dir),
            ]
            o_res, _ = _run_subprocess(o_cmd)
            if not o_res.get("skipped"):
                summary = " ".join(f"{k}={v}" for k, v in o_res.items())
                print(f"  oracle: {summary}", flush=True)

        train_cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--_worker", "train", "--mode", mode, "--mode-dir", str(mode_dir),
            "--data-dir", str(args.data_dir), "--work-dir", str(args.work_dir),
            "--base-state", args.base_state,
            "--epochs", str(args.epochs), "--steps-per-epoch", str(args.steps_per_epoch),
            "--batch-size", str(args.batch_size), "--device", args.device,
        ]
        if args.cold_sampling:
            train_cmd.append("--cold-sampling")
        if args.memory_max:
            train_cmd = [
                "systemd-run", "--user", "--scope", "-q",
                "-p", f"MemoryMax={args.memory_max}",
                "-p", "MemorySwapMax=0",
                "--",
            ] + train_cmd

        t_res, _ = _run_subprocess(train_cmd)
        fin = t_res["final"]
        print(
            f"  train ({t_res['device']}, {t_res['relations']} rels, cap={args.memory_max or 'none'}): "
            f"Ep{fin['epoch']} {fin['steps_per_s']:.2f} st/s | p50={fin['step_p50_ms']:.1f}ms "
            f"data={fin['data_pct']:.1f}% | SSD-R={fin['ssd_read_mb']:.0f}MB majflt={fin['ru_majflt']} "
            f"vram={fin['gpu_peak_vram_mb']:.0f}MB nodes/b={fin['avg_nodes_per_batch']:.0f}",
            flush=True,
        )
        results["modes"][mode] = {"build": b_res, "oracle": o_res, "train": t_res}

        if not args.keep_indexes:
            shutil.rmtree(mode_dir, ignore_errors=True)

    out_json = args.work_dir / "results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
