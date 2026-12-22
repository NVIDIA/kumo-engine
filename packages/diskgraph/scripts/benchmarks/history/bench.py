#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated-subprocess benchmark orchestrator for DiskGraph history modes."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sol as sol_mod  # noqa: E402
import train_gpu  # noqa: E402

VALID_MODES = ("baseline", "versions", "event_table_ff")
UNITS = {"s": ("seconds", 1), "sec": ("seconds", 1), "second": ("seconds", 1), "seconds": ("seconds", 1),
         "ms": ("milliseconds", 10**3), "millisecond": ("milliseconds", 10**3), "milliseconds": ("milliseconds", 10**3),
         "us": ("microseconds", 10**6), "microsecond": ("microseconds", 10**6), "microseconds": ("microseconds", 10**6),
         "ns": ("nanoseconds", 10**9), "nanosecond": ("nanoseconds", 10**9), "nanoseconds": ("nanoseconds", 10**9)}
ARROW_SCALE = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}
_SYSTEMD_OK: bool | None = None


def dir_size_bytes(path: Path | str) -> int:
    p = Path(path)
    if not p.exists(): return 0
    if p.is_file():
        try: return p.stat().st_size
        except OSError: return 0
    total = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            try: total += (Path(r) / f).stat().st_size
            except OSError: pass
    return total

mb = lambda b: round(float(b) / (1024.0 * 1024.0), 3)
pct_ms = lambda v, q: round(float(np.percentile(np.asarray(v, dtype=np.float64), q)), 3) if v else 0.0

def read_proc_io() -> dict[str, int]:
    out = {"read_bytes": 0, "write_bytes": 0}
    try:
        for line in Path("/proc/self/io").read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition(":")
            if k.strip() in out: out[k.strip()] = int(v.strip())
    except OSError: pass
    return out

def self_peak_rss_mb() -> float:
    hwm = 0
    try: hwm = next((int(l.split()[1]) for l in Path("/proc/self/status").read_text(encoding="utf-8").splitlines() if l.startswith("VmHWM:")), 0)
    except OSError: pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(max(hwm, ru if sys.platform.startswith("linux") else ru // 1024) / 1024.0, 2)

def parse_time_v(stderr: str) -> dict[str, Any]:
    pats = {"maxrss_kb": (r"Maximum resident set size \(kbytes\):\s*(\d+)", int), "cpu_user_s": (r"User time \(seconds\):\s*([0-9.]+)", float),
            "cpu_sys_s": (r"System time \(seconds\):\s*([0-9.]+)", float), "ru_majflt": (r"Major \(requiring I/O\) page faults:\s*(\d+)", int)}
    out = {k: fn(m.group(1)) for k, (pat, fn) in pats.items() if (m := re.search(pat, stderr))}
    if "maxrss_kb" in out: out["peak_rss_mb"] = round(out["maxrss_kb"] / 1024.0, 2)
    return out

def parse_cap_gb(cap: str | None) -> float | None:
    if not cap or not (m := re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*([kKmMgGtT]?)[iI]?[bB]?\s*", cap)): return None
    return float(m.group(1)) * {"K": 1 / 1024**2, "M": 1 / 1024, "G": 1.0, "T": 1024.0, "": 1 / 1024**3}[m.group(2).upper()]

def systemd_ok() -> bool:
    global _SYSTEMD_OK
    if _SYSTEMD_OK is None:
        try: _SYSTEMD_OK = bool(shutil.which("systemd-run")) and subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "true"], capture_output=True, timeout=10).returncode == 0
        except Exception: _SYSTEMD_OK = False
    return _SYSTEMD_OK

def evict_page_cache(paths: list[Path | str]) -> None:
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")): return
    for item in paths:
        if not (p := Path(item)).exists(): continue
        for fp in ([p] if p.is_file() else [Path(r) / f for r, _, fs in os.walk(p) for f in fs]):
            try:
                fd = os.open(str(fp), os.O_RDONLY)
                try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally: os.close(fd)
            except OSError: pass

def dg_unit(name: str):
    import diskgraph
    return {"seconds": diskgraph.TimeUnit.Seconds, "milliseconds": diskgraph.TimeUnit.Milliseconds,
            "microseconds": diskgraph.TimeUnit.Microseconds, "nanoseconds": diskgraph.TimeUnit.Nanoseconds}[name]

def ts_to_ticks(arr: pa.Array | pa.ChunkedArray, scale: int, ceil: bool = False) -> np.ndarray:
    arr = arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr
    dt, raw = arr.type, arr.cast(pa.int64()).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    if pa.types.is_timestamp(dt):
        s = ARROW_SCALE[dt.unit]
        return raw if s == scale else (raw * (scale // s) if scale > s else (-((-raw) // (s // scale)) if ceil else raw // (s // scale)))
    return raw * 86_400 * scale if pa.types.is_date32(dt) else raw


def run_worker(phase: str, payload: dict[str, Any], jobs_dir: Path, tag: str,
               memory_max: str | None = None, poll_dir: Path | None = None, tmp_dir: Path | None = None) -> dict[str, Any]:
    """Execute one phase in a fresh subprocess with optional 50ms Peak-SSD poller and cgroup cap."""
    jobs_dir.mkdir(parents=True, exist_ok=True)
    in_p, out_p = jobs_dir / f"{tag}_in.json", jobs_dir / f"{tag}_out.json"
    out_p.unlink(missing_ok=True); in_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    py_cmd = [sys.executable, str(Path(__file__).resolve()), "--_worker", phase, str(in_p), str(out_p)]
    use_tv = Path("/usr/bin/time").exists()
    cmd = ["/usr/bin/time", "-v", *py_cmd] if use_tv else py_cmd
    cg = bool(memory_max and systemd_ok())
    if cg: cmd = ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={memory_max}", "-p", "MemorySwapMax=0", "--", *cmd]
    env = os.environ.copy()
    if tmp_dir is not None: tmp_dir.mkdir(parents=True, exist_ok=True); env["TMPDIR"] = str(tmp_dir)
    pre_bytes = dir_size_bytes(poll_dir) if poll_dir is not None else 0
    peak_b, stop, poller = [pre_bytes], threading.Event(), None
    if poll_dir is not None:
        def _poll() -> None:
            while not stop.is_set():
                if (sz := dir_size_bytes(poll_dir)) > peak_b[0]: peak_b[0] = sz
                stop.wait(0.05)
        poller = threading.Thread(target=_poll, daemon=True); poller.start()
    t0 = time.perf_counter()
    try: proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    finally:
        if poller is not None: stop.set(); poller.join(timeout=2.0); peak_b[0] = max(peak_b[0], dir_size_bytes(poll_dir))
    wall_p, tv = time.perf_counter() - t0, (parse_time_v(proc.stderr) if use_tv else {})
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip()
        if out_p.exists():
            try: err = json.loads(out_p.read_text(encoding="utf-8")).get("error") or err
            except Exception: pass
        raise RuntimeError(f"Worker {phase} ({tag}) rc={proc.returncode}: {err[-2000:]}")
    res = json.loads(out_p.read_text(encoding="utf-8"))
    wt = res.pop("_worker_telemetry", {})
    ws = float(wt.get("wall_s", wall_p))
    cu, cs = float(wt.get("cpu_user_s", tv.get("cpu_user_s", 0.0))), float(wt.get("cpu_sys_s", tv.get("cpu_sys_s", 0.0)))
    peak_ssd_mb = mb(peak_b[0]) if poll_dir is not None else None
    peak_ssd_delta_mb = round(max(0.0, peak_ssd_mb - pre_bytes / (1024.0 ** 2)), 3) if peak_ssd_mb is not None else None
    tel = {"wall_s": round(ws, 4), "cpu_util_pct": round(100.0 * (cu + cs) / max(ws, 1e-6), 1),
           "peak_rss_mb": round(float(tv.get("peak_rss_mb") or wt.get("peak_rss_mb") or 0.0), 2),
           "ssd_read_mb": round(float(wt.get("ssd_read_mb", 0.0)), 3), "ssd_write_mb": round(float(wt.get("ssd_write_mb", 0.0)), 3),
           "ru_majflt": int(wt.get("ru_majflt") or tv.get("ru_majflt") or 0),
           "peak_ssd_mb": peak_ssd_mb, "peak_ssd_delta_mb": peak_ssd_delta_mb, "memory_max": memory_max if cg else None}
    res.update({"telemetry": tel, "peak_rss_mb": tel["peak_rss_mb"]}); res.setdefault("wall_s", tel["wall_s"])
    if poll_dir is not None:
        res["peak_ssd_mb"] = tel["peak_ssd_mb"]
        res["peak_ssd_delta_mb"] = tel["peak_ssd_delta_mb"]
    return res

def _stream_cols(paths: list[str], cols: list[str], max_rows: int) -> pa.Table:
    batches, got = [], 0
    for p in paths:
        pf = pq.ParquetFile(p)
        if not (avail := [c for c in cols if c in pf.schema_arrow.names]): continue
        for b in pf.iter_batches(batch_size=65_536, columns=avail):
            batches.append(b.slice(0, max_rows - got) if got + b.num_rows > max_rows else b)
            got += batches[-1].num_rows
            if got >= max_rows: return pa.Table.from_batches(batches)
    return pa.Table.from_batches(batches) if batches else pa.table({})


def _detect_entity_table(cfg: dict[str, Any], hist: dict[str, Any], explicit: str | None) -> str:
    if explicit:
        return explicit
    if t := next(iter((hist.get("tables") or {}).keys()), None):
        return t
    cfg_names = {t["name"] for t in cfg.get("tables", [])}
    aspec = hist.get("audit_log")
    if isinstance(aspec, dict) and (tbl_col := aspec.get("table_column")) and (apaths := aspec.get("paths") or []):
        atbl = _stream_cols(apaths, [tbl_col], 10_000)
        if atbl.num_rows > 0 and tbl_col in atbl.column_names:
            vals = [str(v) for v in pc.unique(atbl.column(tbl_col).combine_chunks()).drop_null().to_pylist()]
            if m := next((v for v in vals if v in cfg_names), None):
                return m
    return next((t["name"] for t in cfg["tables"] if t.get("primary_key")), cfg["tables"][0]["name"])


def prepare_workload(cfg: dict[str, Any], hist: dict[str, Any], entity: str, fact: str | None, fact_fk: str | None,
                     sample_batches: int, batch_size: int, seed: int, wdir: Path) -> dict[str, Any]:
    wdir.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(seed)
    ts_unit, ts_scale = UNITS[(cfg.get("timestamp_unit") or "seconds").strip().lower()]
    espec = next(t for t in cfg["tables"] if t["name"] == entity)
    pk, ct = espec["primary_key"], espec.get("create_time")
    ent_tbl = _stream_cols(espec["source"]["paths"], [pk] + ([ct] if ct else []), max(sample_batches * batch_size * 2, 100_000))
    pk_arr = ent_tbl.column(pk).combine_chunks(); pk_list, n_pool = pk_arr.to_pylist(), len(pk_arr)
    ct_map, ent_lo, ent_hi = {}, None, None
    if ct and ct in ent_tbl.column_names:
        cts = ts_to_ticks(ent_tbl.column(ct), ts_scale); ct_map, ent_lo, ent_hi = dict(zip(pk_list, cts.tolist())), int(cts.min()), int(cts.max())

    aspec = hist["audit_log"] if isinstance(hist.get("audit_log"), dict) else ((hist.get("tables") or {}).get(entity) or {}).get("audit_log") or {}
    tbl_col = aspec.get("table_column") if isinstance(hist.get("audit_log"), dict) else None
    mut_chg: dict[Any, list[int]] = defaultdict(list); mut_cols: set[str] = set(); aud_lo = aud_hi = None
    if (apaths := aspec.get("paths") or []) and aspec.get("key") and aspec.get("changed_at"):
        atbl = _stream_cols(apaths, [aspec["key"], aspec["changed_at"]] + ([aspec["column"]] if aspec.get("column") else []) + ([tbl_col] if tbl_col else []), 500_000)
        if tbl_col and tbl_col in atbl.column_names: atbl = atbl.filter(pc.equal(atbl.column(tbl_col), entity))
        if atbl.num_rows > 0:
            ak, at = atbl.column(aspec["key"]).combine_chunks().to_pylist(), ts_to_ticks(atbl.column(aspec["changed_at"]), ts_scale, ceil=True).tolist()
            aud_lo, aud_hi = min(at), max(at)
            if aspec.get("column") and aspec["column"] in atbl.column_names:
                mut_cols = {str(c) for c in pc.unique(atbl.column(aspec["column"]).combine_chunks()).drop_null().to_pylist()}
            pset = set(pk_list)
            for k, t in zip(ak, at):
                if k in pset: mut_chg[k].append(int(t))
            for k in mut_chg: mut_chg[k] = sorted(set(mut_chg[k]))

    fact_lo = fact_hi = None
    if fact and (fct := next(t for t in cfg["tables"] if t["name"] == fact).get("create_time")):
        ft = ts_to_ticks(_stream_cols(next(t for t in cfg["tables"] if t["name"] == fact)["source"]["paths"], [fct], 200_000).column(fct), ts_scale)
        if len(ft): fact_lo, fact_hi = int(ft.min()), int(ft.max())
    lows, highs = [x for x in (ent_lo, aud_lo, fact_lo) if x is not None], [x for x in (ent_hi, aud_hi, fact_hi) if x is not None]
    t_lo = min(lows) if lows else 0; t_hi = max((max(highs) if highs else 0), t_lo + 10_000 * ts_scale)
    mut_pks, unmut_pks, need = list(mut_chg.keys()), [k for k in pk_list if k not in mut_chg], sample_batches * batch_size

    c_pks, c_ts = [], []
    if mut_pks:
        for i in rng.integers(0, len(mut_pks), size=need // 2):
            pkv = mut_pks[int(i)]; ctv = ct_map.get(pkv, t_lo)
            tau = max(ctv, mut_chg[pkv][int(rng.integers(0, len(mut_chg[pkv])))] + int(rng.choice([-1, 0, 1, 60 * ts_scale, 3600 * ts_scale]))) if rng.random() < 0.6 else int(rng.integers(ctv, max(ctv + 1, t_hi + 1)))
            c_pks.append(pkv); c_ts.append(tau)
    for i in rng.integers(0, n_pool, size=need - len(c_pks)):
        pkv = pk_list[int(i)]; ctv = ct_map.get(pkv, t_lo); c_pks.append(pkv); c_ts.append(int(rng.integers(ctv, max(ctv + 1, t_hi + 1))))
    perm = rng.permutation(len(c_pks)); seeds_p, oracle_p = wdir / "sampling_seeds.parquet", wdir / "oracle_pairs.parquet"
    pq.write_table(pa.table({"pk": pa.array([c_pks[int(i)] for i in perm], pk_arr.type), "ts": pa.array([c_ts[int(i)] for i in perm], pa.int64())}), seeds_p)
    o_pks, o_ts, o_mut, late = [], [], [], t_hi + 1000 * ts_scale
    for pool, is_m, lim in ((mut_pks, True, 500), (unmut_pks, False, 200)):
        if not pool: continue
        for i in rng.choice(len(pool), size=min(len(pool), lim), replace=False):
            pkv = pool[int(i)]; ctv = ct_map.get(pkv, min(0, t_lo))
            taus = {ctv, late} | ({x for t in mut_chg[pkv][:4] for x in (max(ctv, t - 1), t, t + 1)} if is_m else {max(ctv, (t_lo + t_hi) // 2)})
            for tau in sorted(taus): o_pks.append(pkv); o_ts.append(int(tau)); o_mut.append(is_m)
    pq.write_table(pa.table({"pk": pa.array(o_pks, pk_arr.type), "ts": pa.array(o_ts, pa.int64()), "is_mutated": pa.array(o_mut, pa.bool_())}), oracle_p)
    alo, ahi = (max(t_lo, fact_lo) if fact_lo is not None else t_lo), (fact_hi if fact_hi is not None else t_hi)
    alo, ahi = (alo, ahi) if ahi > alo else (t_lo, t_hi); win = max((ahi - alo) // 10, 1)
    anchors = sorted({int(alo + (max(alo + 10, ahi - win) - alo) * (i + 1) / 11) for i in range(10)})
    if len(anchors) < 3: anchors = [int(alo + (i + 1) * max(1, win // 2)) for i in range(6)]
    na = len(anchors); iv = min(na - 1, max(2, int(round(na * 0.85)))); it = min(iv - 1, max(1, int(round(na * 0.7))))
    return {"entity_table": entity, "entity_pk": pk, "fact_table": fact, "fact_fk_col": fact_fk, "timestamp_unit": ts_unit,
            "mutated_columns": sorted(mut_cols), "sampling_seeds_path": str(seeds_p), "oracle_pairs_path": str(oracle_p),
            "ttgen": {"anchors": anchors, "window_ticks": int(win), "split_ranges": [[anchors[0] - 1, anchors[it - 1]], [anchors[it - 1] + 1, anchors[iv - 1]], [anchors[iv - 1] + 1, anchors[-1] + 1]]}}


def _lookup_pks(eng: Any, table: str, pk_arr: pa.Array) -> list[int]:
    out: list[int] = []
    for s in range(0, len(pk_arr), 100_000):
        for nid in eng.lookup_node_ids(table, pk_arr.slice(s, min(100_000, len(pk_arr) - s))):
            if nid is None: raise RuntimeError(f"PK lookup failed for {table}")
            out.append(int(nid))
    return out

def _plan(rels: dict[str, str | None], fanout: int, smode: str) -> str:
    pol = "uniform_fallback" if smode == "uniform" else "reject_plan"
    l0 = {k: v for k, v in ((rels["rev_events"], {"fanout": fanout, "mode": smode, "absent_key_policy": pol}),
                            (rels["rev_fact"], {"fanout": fanout, "mode": smode, "absent_key_policy": "uniform_fallback"})) if k}
    if not l0 and smode == "uniform":
        return json.dumps({"layers": [{"fanouts": {}, "default_fanout": {"fanout": fanout, "mode": "uniform", "absent_key_policy": "uniform_fallback"}}]})
    layers = ([{"fanouts": l0, "default_fanout": None}] if l0 else []) + (
        [{"fanouts": {rels["fwd_fact"]: {"fanout": 1, "mode": smode, "absent_key_policy": "uniform_fallback"}}, "default_fanout": None}] if rels["fwd_fact"] else [])
    return json.dumps({"layers": layers})

def _w_ingest(p: dict[str, Any]) -> dict[str, Any]:
    import diskgraph
    idx = Path(p["index_dir"]); shutil.rmtree(idx, ignore_errors=True); t0 = time.perf_counter()
    diskgraph.ingest(Path(p["config_path"]).read_text(encoding="utf-8"), str(idx))
    return {"ingest_s": round(time.perf_counter() - t0, 4), "index_ssd_mb": mb(dir_size_bytes(idx))}

def _w_iso_versions(p: dict[str, Any]) -> dict[str, Any]:
    import diskgraph
    idx = Path(p["index_dir"]); t0 = time.perf_counter()
    kw: dict[str, Any] = {}
    if p.get("mem_budget_mb") is not None:
        kw["mem_budget_mb"] = int(p["mem_budget_mb"])
    rep = json.loads(diskgraph.build_versions(str(idx), Path(p["history_path"]).read_text(encoding="utf-8"), **kw))
    return {"step": "iso_build_versions", "build_versions_s": round(time.perf_counter() - t0, 4),
            "versions_sidecar_mb": mb(dir_size_bytes(idx / "versions")), "index_ssd_mb": mb(dir_size_bytes(idx)), "report": rep}

def _w_iso_materialize(p: dict[str, Any]) -> dict[str, Any]:
    import diskgraph
    ev = Path(p["event_tables_dir"]); shutil.rmtree(ev, ignore_errors=True)
    kw = {"base_state": p["base_state"], "table_suffix": p["table_suffix"],
          **({"mem_budget_mb": int(p["mem_budget_mb"])} if p.get("mem_budget_mb") is not None else {})}
    t0 = time.perf_counter()
    mat = json.loads(diskgraph.materialize_event_tables(Path(p["config_path"]).read_text(encoding="utf-8"), Path(p["history_path"]).read_text(encoding="utf-8"), str(ev), **kw))
    dt, ev_mb = time.perf_counter() - t0, mb(dir_size_bytes(ev)); shutil.rmtree(ev, ignore_errors=True)
    return {"step": "iso_materialize_ff", "materialize_s": round(dt, 4), "event_parquet_mb": ev_mb, "report": mat.get("report")}

def _w_full_build(p: dict[str, Any]) -> dict[str, Any]:
    import diskgraph
    idx = Path(p["index_dir"]); shutil.rmtree(idx, ignore_errors=True)
    mode = p.get("mode", "event_table")
    kw: dict[str, Any] = {"mode": mode}
    if mode == "event_table":
        kw.update({"base_state": p["base_state"], "table_suffix": p["table_suffix"]})
    else:
        kw["base_state"] = "latest"
    if p.get("mem_budget_mb") is not None:
        kw["mem_budget_mb"] = int(p["mem_budget_mb"])
    t0 = time.perf_counter()
    diskgraph.ingest_with_history(Path(p["config_path"]).read_text(encoding="utf-8"), Path(p["history_path"]).read_text(encoding="utf-8"), str(idx), **kw)
    return {"full_build_s": round(time.perf_counter() - t0, 4), "index_ssd_mb": mb(dir_size_bytes(idx))}

def _discover_rels(eng: Any, entity: str, fact: str | None, evt: str) -> dict[str, str | None]:
    rev_ev = rev_f = fwd_f = None
    for r in json.loads(eng.get_type_mapping()).get("edge_relations") or []:
        s, d, n = r["src_type"], r["dst_type"], r["name"]
        if s == entity and d == evt and rev_ev is None: rev_ev = n
        if fact and s == entity and d == fact and rev_f is None: rev_f = n
        if fact and s == fact and d == entity and fwd_f is None: fwd_f = n
    return {"rev_events": rev_ev, "rev_fact": rev_f, "fwd_fact": fwd_f}


def _w_sample(p: dict[str, Any]) -> dict[str, Any]:
    import diskgraph
    cold, idx_dir, entity, fact = bool(p.get("cold")), p["index_dir"], p["entity_table"], p.get("fact_table")
    tu = dg_unit(p["timestamp_unit"])
    if cold: evict_page_cache([idx_dir])
    eng = diskgraph.SamplerEngine(idx_dir, random_seed=int(p["seed"]), num_threads=p.get("num_threads"))
    rels = _discover_rels(eng, entity, fact, f"{entity}{p['table_suffix']}")
    cp = Path(p["seed_cache"])
    if cp.exists():
        c = pq.read_table(cp); nids, taus = c.column("nid").combine_chunks().to_pylist(), c.column("ts").combine_chunks().to_pylist()
    else:
        st = pq.read_table(p["seeds_path"]); taus = st.column("ts").combine_chunks().to_pylist()
        nids = _lookup_pks(eng, entity, st.column("pk").combine_chunks())
        pq.write_table(pa.table({"nid": pa.array(nids, pa.int64()), "ts": pa.array(taus, pa.int64())}), cp)
    bs, nb = int(p["batch_size"]), int(p["sample_batches"])
    batches = [(nids[i * bs:(i + 1) * bs], taus[i * bs:(i + 1) * bs]) for i in range(nb) if i * bs < len(nids)]

    def _loop(plan: str, warm: int) -> dict[str, Any]:
        for j in range(min(warm, len(batches))):
            list(eng.sample({entity: batches[j][0]}, plan, fused=True, seed_timestamps={entity: batches[j][1]}, seed_timestamp_unit=tu))
        io0, ru0, lats, t0 = read_proc_io(), resource.getrusage(resource.RUSAGE_SELF), [], time.perf_counter()
        for bn, bt in batches:
            tb = time.perf_counter()
            for _ in eng.sample({entity: bn}, plan, fused=True, seed_timestamps={entity: bt}, seed_timestamp_unit=tu): pass
            lats.append((time.perf_counter() - tb) * 1000.0)
        ws, io1, ru1 = time.perf_counter() - t0, read_proc_io(), resource.getrusage(resource.RUSAGE_SELF)
        return {"bps": round(len(batches) / ws, 2) if ws > 0 else 0.0, "p50": pct_ms(lats, 50), "p95": pct_ms(lats, 95),
                "ssd_r": mb(max(0, io1["read_bytes"] - io0["read_bytes"])), "majflt": max(0, ru1.ru_majflt - ru0.ru_majflt)}

    warm = 0 if cold else 3
    if cold: evict_page_cache([idx_dir])
    r1 = _loop(_plan(rels, 1, "temporal_most_recent"), warm)
    if cold: evict_page_cache([idx_dir])
    r4 = _loop(_plan(rels, 4, "temporal_most_recent"), warm)
    uni_ok, uni_r = None, None
    if not cold:
        try: uni_r, uni_ok = _loop(_plan(rels, 4, "uniform"), warm), True
        except Exception: uni_ok = False
    return {"cold": cold, "temporal_f1_batches_per_s": r1["bps"], "temporal_f1_p50_ms": r1["p50"], "temporal_f1_p95_ms": r1["p95"],
            "temporal_f1_ssd_read_mb": r1["ssd_r"], "temporal_f1_majflt": r1["majflt"], "temporal_f4_batches_per_s": r4["bps"],
            "temporal_f4_p50_ms": r4["p50"], "uniform_supported": uni_ok, "uniform_batches_per_s": uni_r["bps"] if uni_r else None}


def _w_ttgen(p: dict[str, Any]) -> dict[str, Any]:
    import diskgraph
    tu, cfg = p["timestamp_unit"], p["ttgen"]
    b = diskgraph.DiskGraphTTBuilder(tu)
    b.temporal([int(a) for a in cfg["anchors"]], forecast_length=1, unit=tu); b.node_prediction()
    b.for_each(p["entity_table"], p["entity_pk"]); b.set_target_stype("numerical")
    if p.get("fact_table") and p.get("fact_fk_col"):
        b.aggregate("fact_count", diskgraph.EdgeRef(p["entity_table"], p["entity_pk"], p["fact_table"], p["fact_fk_col"]), "count", window=(0, int(cfg["window_ticks"])), window_unit=tu)
    else:
        b.column("entity_target", p["entity_table"], p["entity_pk"])
    b.split_ratio(diskgraph.SplitSpec(kind="TimeRangeSplit", ranges=[(int(lo), int(hi)) for lo, hi in cfg["split_ranges"]], is_temporal=True, timestamp_unit=tu, offset_unit=tu, unit=tu))
    t0 = time.perf_counter(); g = diskgraph.execute_tt_gen(b.build(), str(p["index_dir"]), p["tt_id"]); t1 = time.perf_counter()
    ing = diskgraph.execute_tt_ingest(staging_dir=str(g["staging_dir"]), index_path=str(p["index_dir"]), tt_id=p["tt_id"]); t2 = time.perf_counter()
    td = ing["task_dataset"]
    Path(p["manifest_path"]).write_text(json.dumps({"kind": "diskgraph_task_dataset", "graph": {"index_path": td["graph_index_path"]}, "stages": td["stages"], "task": {"is_temporal": True}}, indent=2), encoding="utf-8")
    return {"ttgen_s": round(t1 - t0, 4), "tt_ingest_s": round(t2 - t1, 4), "ttgen_rows": int(g["row_count"])}


def _w_oracle(p: dict[str, Any]) -> dict[str, Any]:
    import diskgraph
    ent, ev_tbl, tu = p["entity_table"], f"{p['entity_table']}{p['table_suffix']}", dg_unit(p["timestamp_unit"])
    ev, ee = diskgraph.SamplerEngine(p["versions_dir"], random_seed=0, num_threads=p.get("num_threads")), diskgraph.SamplerEngine(p["event_ff_dir"], random_seed=0, num_threads=p.get("num_threads"))
    vm, em = json.loads(ev.get_type_mapping()), json.loads(ee.get_type_mapping())
    v_tid, e_tid, ev_tid = vm["node_types"].index(ent), em["node_types"].index(ent), em["node_types"].index(ev_tbl)
    rev = next(r["name"] for r in em["edge_relations"] if r["src_type"] == ent and r["dst_type"] == ev_tbl)
    vp, ep = json.dumps({"layers": []}), json.dumps({"layers": [{"fanouts": {rev: {"fanout": 1, "mode": "temporal_most_recent", "absent_key_policy": "reject_plan"}}, "default_fanout": None}]})
    pt = pq.read_table(p["oracle_pairs_path"])
    taus, vnids, enids = pt.column("ts").combine_chunks().to_pylist(), _lookup_pks(ev, ent, pt.column("pk").combine_chunks()), _lookup_pks(ee, ent, pt.column("pk").combine_chunks())

    def _run(eng: Any, nids: list[int], ts: list[int], plan: str):
        ns, fs, es = defaultdict(list), defaultdict(list), defaultdict(list)
        for x in eng.sample({ent: nids}, plan, fused=True, seed_timestamps={ent: ts}, seed_timestamp_unit=tu):
            t = x["type"]
            if t == "feature":
                fs[x["type_id"]].append(x["batch"])
            elif t == "node":
                ns[x["type_id"]].append(x["batch"])
            elif t == "edge":
                es[x["rel_id"]].append(x["batch"])
        return (
            {k: pa.Table.from_batches(v) for k, v in ns.items()},
            {k: pa.Table.from_batches(v) for k, v in fs.items()},
            {k: pa.Table.from_batches(v) for k, v in es.items()},
        )

    def _rows(ft: pa.Table | None) -> list[dict[str, Any]]:
        if not ft or ft.num_rows == 0:
            return []
        cd = {f.name: (ft.column(f.name).cast(pa.int64()) if pa.types.is_timestamp(f.type) else ft.column(f.name)).to_pylist() for f in ft.schema}
        return [{c: v[i] for c, v in cd.items()} for i in range(ft.num_rows)]

    eq = lambda a, b: a == b or (isinstance(a, float) and isinstance(b, float) and ((math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)))
    req_cols: list[str] = list(p.get("mutated_columns") or [])
    matched = total = r_ok = r_tot = 0; cols: list[str] = list(req_cols); missing_cols: set[str] = set()
    for s in range(0, len(taus), 1024):
        e = min(s + 1024, len(taus))
        _, vf, _ = _run(ev, vnids[s:e], taus[s:e], vp)
        _, ef, ee_edges = _run(ee, enids[s:e], taus[s:e], ep)
        vr, ebr, eer = _rows(vf.get(v_tid)), _rows(ef.get(e_tid)), _rows(ef.get(ev_tid))
        src_to_ev: dict[int, int] = {}
        for et in ee_edges.values():
            if et.num_rows > 0:
                for a, b in zip(et.column("id_a").to_pylist(), et.column("id_b").to_pylist()):
                    src_to_ev[int(a)] = int(b)
        for i in range(e - s):
            vrow = vr[i] if i < len(vr) else None
            ev_i = src_to_ev.get(i)
            eb_row = ebr[i] if i < len(ebr) else {}
            ev_row = eer[ev_i] if (ev_i is not None and ev_i < len(eer)) else {}
            erow = {**eb_row, **ev_row}
            if not cols and vrow: cols = sorted(set(vrow) & set(erow))
            r_tot += 1
            if vrow is None or not ev_row: total += max(len(cols), 1); continue
            row_missing = [c for c in req_cols if c not in vrow or c not in erow]
            if row_missing:
                missing_cols.update(row_missing)
                total += len(cols)
                continue
            ok = all(eq(vrow.get(c), erow.get(c)) for c in cols)
            matched += sum(eq(vrow.get(c), erow.get(c)) for c in cols); total += len(cols); r_ok += int(ok)
    ok_all = total > 0 and matched == total and not missing_cols
    return {"status": "ok" if ok_all else "mismatch", "cell_matched": matched, "cell_total": total,
            "match_rate": round(matched / total, 6) if total else 0.0, "row_matched": r_ok, "row_total": r_tot,
            "compared_columns": cols, **({"missing_columns": sorted(missing_cols)} if missing_cols else {})}

WORKERS = {"ingest": _w_ingest, "iso_build_versions": _w_iso_versions, "iso_materialize": _w_iso_materialize,
           "full_build": _w_full_build, "sample": _w_sample, "ttgen": _w_ttgen, "train": train_gpu.run_train_worker, "oracle": _w_oracle}

def _dispatch(phase: str, in_p: str, out_p: str) -> int:
    io0, ru0, t0 = read_proc_io(), resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
    try:
        res = WORKERS[phase](json.loads(Path(in_p).read_text(encoding="utf-8")))
        io1, ru1 = read_proc_io(), resource.getrusage(resource.RUSAGE_SELF)
        res["_worker_telemetry"] = {"wall_s": round(time.perf_counter() - t0, 4), "cpu_user_s": round(max(0.0, ru1.ru_utime - ru0.ru_utime), 4),
                                    "cpu_sys_s": round(max(0.0, ru1.ru_stime - ru0.ru_stime), 4), "peak_rss_mb": self_peak_rss_mb(),
                                    "ssd_read_mb": mb(max(0, io1["read_bytes"] - io0["read_bytes"])), "ssd_write_mb": mb(max(0, io1["write_bytes"] - io0["write_bytes"])),
                                    "ru_majflt": max(0, ru1.ru_majflt - ru0.ru_majflt)}
        Path(out_p).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8"); return 0
    except Exception as exc:
        Path(out_p).write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}), encoding="utf-8"); return 1


def render_md(res: dict[str, Any]) -> str:
    f = lambda v, d=2, s="": "N/A" if v is None else (f"{v:,.{d}f}{s}" if isinstance(v, (int, float)) else str(v))
    cfg, modes = res["config"], list(res["modes"].keys())
    out = [
        "# DiskGraph History Benchmark Report", "",
        f"- Entity: `{cfg['entity_table']}` | Fact: `{cfg['event_fact_table']}` | Base: `{cfg['base_state']}` | "
        f"MemBudget: `{cfg['mem_budget_mb'] or 'auto'}` MB | Cold: `{cfg['cold_sampling']}` | Cap: `{cfg['memory_max'] or 'uncapped'}` | Device: `{cfg['device']}`", "",
        "## 1. Build & SSD Footprint (50ms Polled Peak SSD)", "",
        "| Mode | Iso Hist (s) | Full Build (s) | Peak SSD (MB) | Final Index (MB) | Sidecar (MB) | Event Parquet (MB) | Peak RSS (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *[f"| `{m}` | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP |" if res["modes"][m].get("skipped") else
          f"| `{m}` | ERR | ERR | ERR | ERR | ERR | ERR | ERR |" if (b := res["modes"][m].get("build") or {}).get("error") else
          f"| `{m}` | {f(b.get('iso_history_s'), 3)} | {f(b.get('total_build_s'), 3)} | {f(b.get('peak_ssd_mb'))} | {f(b.get('index_ssd_mb'))} | {f(b.get('versions_sidecar_mb'))} | {f(b.get('event_parquet_mb'))} | {f(b.get('peak_rss_mb'), 1)} |"
          for m in modes],
        "", "## 2. Isolated History Step Telemetry", "",
        "| Mode | Step | Wall (s) | CPU % | Peak RSS (MB) | Peak SSD (MB) | Peak SSD Delta (MB) | SSD R/W (MB) | MajFlt |", "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *[f"| `{m}` | SKIP | — | — | — | — | — | — | — |" if res["modes"][m].get("skipped") else
          f"| `{m}` | — | — | — | — | — | — | — | — |" if not (iso := res["modes"][m].get("iso_history")) or iso.get("error") else
          f"| `{m}` | `{iso.get('step')}` | {f(iso['telemetry']['wall_s'], 3)} | {f(iso['telemetry']['cpu_util_pct'], 1, '%')} | {f(iso['telemetry']['peak_rss_mb'], 1)} | {f(iso['telemetry']['peak_ssd_mb'])} | {f(iso['telemetry'].get('peak_ssd_delta_mb'))} | {f(iso['telemetry']['ssd_read_mb'])}/{f(iso['telemetry']['ssd_write_mb'])} | {iso['telemetry']['ru_majflt']} |"
          for m in modes],
        "", "## 3. Sampling & GPU Training", "",
        "| Mode | Warm f=1 (b/s, p50 ms) | Warm f=4 (b/s) | Cold f=1 (b/s, p50 ms, MajFlt) | Train (steps/s, p50 ms, Data%, VRAM MB) |", "|---|---:|---:|---:|---:|",
    ]
    for m in modes:
        if res["modes"][m].get("skipped"):
            out.append(f"| `{m}` | SKIP | SKIP | — | — |")
            continue
        s, cs, tr = res["modes"][m].get("sampling") or {}, res["modes"][m].get("cold_sampling") or {}, res["modes"][m].get("training") or {}
        w1 = "ERR" if s.get("error") else f"{f(s.get('temporal_f1_batches_per_s'), 1)} ({f(s.get('temporal_f1_p50_ms'))})"
        w4 = "ERR" if s.get("error") else f(s.get("temporal_f4_batches_per_s"), 1)
        c1 = "ERR" if cs.get("error") else ("—" if not cs else f"{f(cs.get('temporal_f1_batches_per_s'), 1)} ({f(cs.get('temporal_f1_p50_ms'))}, {cs.get('temporal_f1_majflt', 0)})")
        ts = "ERR" if tr.get("error") else ("—" if not tr else f"{f(tr.get('train_steps_per_s'), 1)} ({f(tr.get('step_p50_ms'))}, {f(tr.get('data_time_pct'), 0, '%')}, {f(tr.get('gpu_peak_vram_mb'), 0)})")
        out.append(f"| `{m}` | {w1} | {w4} | {c1} | {ts} |")
    if (orc := res.get("oracle")) and not orc.get("skipped") and not orc.get("error"):
        out += ["", f"## 4. Point-in-Time Oracle: **{orc['status'].upper()}** ({orc['cell_matched']:,}/{orc['cell_total']:,} cells, {orc['row_matched']:,}/{orc['row_total']:,} rows)"]
    if (sa := res.get("sol_analysis")) and isinstance(sa.get("comparison"), dict):
        out += ["", sa["comparison"]["markdown"]]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 4 and argv[0] == "--_worker":
        return _dispatch(argv[1], argv[2], argv[3])

    p = argparse.ArgumentParser(description="DiskGraph history benchmark orchestrator.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for flag, kw in (
        ("--config", {"required": True}), ("--history", {"required": True}), ("--work-dir", {"required": True}),
        ("--entity-table", {}), ("--event-fact-table", {}), ("--modes", {"default": ",".join(VALID_MODES)}),
        ("--base-state", {"choices": ("latest", "initial"), "default": "latest"}), ("--mem-budget-mb", {"type": int}),
        ("--num-threads", {"type": int}), ("--cold-sampling", {"action": "store_true"}), ("--memory-max", {}),
        ("--device", {"choices": ("auto", "cuda", "cpu"), "default": "auto"}), ("--train-steps", {"type": int, "default": 100}),
        ("--epochs", {"type": int, "default": 0}), ("--max-steps-per-epoch", {"type": int, "default": 0}),
        ("--sample-batches", {"type": int, "default": 200}), ("--batch-size", {"type": int, "default": 256}),
        ("--table-suffix", {"default": "__events"}), ("--seed", {"type": int, "default": 42}), ("--hw-profile", {}),
        ("--skip-train", {"action": "store_true"}), ("--skip-ttgen", {"action": "store_true"}), ("--skip-oracle", {"action": "store_true"}),
        ("--output-json", {}), ("--output-md", {}),
    ): p.add_argument(flag, **kw)
    args = p.parse_args(argv)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if bad := [m for m in modes if m not in VALID_MODES]: raise SystemExit(f"error: invalid modes {bad}; valid: {VALID_MODES}")

    cfg_p, hist_p, wdir = Path(args.config).resolve(), Path(args.history).resolve(), Path(args.work_dir).resolve()
    jobs_dir, cfg, hist = wdir / "_jobs", json.loads(cfg_p.read_text(encoding="utf-8")), json.loads(hist_p.read_text(encoding="utf-8"))
    entity = _detect_entity_table(cfg, hist, args.entity_table)
    fact, fact_fk = next(((t["name"], fk.get("src_column")) for t in cfg["tables"] if t["name"] != entity and (not args.event_fact_table or t["name"] == args.event_fact_table)
                          for fk in (t.get("fkeys") or []) if fk.get("dst_table") == entity), (None, None))
    wl = prepare_workload(cfg, hist, entity, fact, fact_fk, args.sample_batches, args.batch_size, args.seed, wdir / "_workload")
    results: dict[str, Any] = {"config": {**vars(args), "entity_table": entity, "event_fact_table": fact}, "modes": {}, "oracle": None, "sol_analysis": None}
    built: dict[str, Path] = {}

    for mode in modes:
        if mode == "versions" and args.base_state != "latest":
            reason = "versions requires --base-state latest"
            print(f"[warn] skipping mode='versions' for --base-state {args.base_state} ({reason})", file=sys.stderr, flush=True)
            results["modes"][mode] = {"skipped": True, "reason": reason}
            continue
        mdir = wdir / mode; mdir.mkdir(parents=True, exist_ok=True)
        idx_dir, tmp_dir, scache = mdir / "index", mdir / "_tmp", mdir / "seed_node_ids.parquet"; scache.unlink(missing_ok=True)
        shutil.rmtree(idx_dir, ignore_errors=True); shutil.rmtree(tmp_dir, ignore_errors=True); shutil.rmtree(mdir / "event_tables", ignore_errors=True)
        me: dict[str, Any] = {}; results["modes"][mode] = me; print(f"[bench][{mode}] Build...", flush=True)
        try:
            iso, ev_mb, side_mb, iso_s = None, 0.0, 0.0, 0.0
            if mode == "baseline":
                ing = run_worker("ingest", {"config_path": str(cfg_p), "index_dir": str(idx_dir)}, jobs_dir, f"{mode}_ing", None, mdir, tmp_dir)
                tot_s, idx_mb, peak_ssd, peak_rss = ing["ingest_s"], ing["index_ssd_mb"], ing["peak_ssd_mb"], ing["peak_rss_mb"]
            elif mode == "versions":
                ing = run_worker("ingest", {"config_path": str(cfg_p), "index_dir": str(idx_dir)}, jobs_dir, f"{mode}_ing", None, mdir, tmp_dir)
                iso = run_worker("iso_build_versions", {"index_dir": str(idx_dir), "history_path": str(hist_p), "mem_budget_mb": args.mem_budget_mb}, jobs_dir, f"{mode}_iso", None, mdir, tmp_dir)
                iso_s, side_mb, idx_mb, tot_s = iso["build_versions_s"], iso["versions_sidecar_mb"], iso["index_ssd_mb"], round(ing["ingest_s"] + iso["build_versions_s"], 4)
                peak_ssd, peak_rss = max(ing["peak_ssd_mb"], iso["peak_ssd_mb"]), max(ing["peak_rss_mb"], iso["peak_rss_mb"])
            else:
                common = {"config_path": str(cfg_p), "history_path": str(hist_p), "base_state": args.base_state, "table_suffix": args.table_suffix, "mem_budget_mb": args.mem_budget_mb}
                iso = run_worker("iso_materialize", {**common, "event_tables_dir": str(mdir / "event_tables")}, jobs_dir, f"{mode}_iso", None, mdir, tmp_dir)
                full = run_worker("full_build", {**common, "index_dir": str(idx_dir)}, jobs_dir, f"{mode}_full", None, mdir, tmp_dir)
                iso_s, ev_mb, tot_s, idx_mb = iso["materialize_s"], iso["event_parquet_mb"], full["full_build_s"], full["index_ssd_mb"]
                peak_ssd, peak_rss = max(iso["peak_ssd_mb"], full["peak_ssd_mb"]), max(iso["peak_rss_mb"], full["peak_rss_mb"])
            shutil.rmtree(tmp_dir, ignore_errors=True)
            me["iso_history"], me["build"] = iso, {"iso_history_s": iso_s, "total_build_s": tot_s, "peak_ssd_mb": peak_ssd, "index_ssd_mb": idx_mb,
                                                   "versions_sidecar_mb": side_mb, "event_parquet_mb": ev_mb, "peak_rss_mb": peak_rss}
            built[mode] = idx_dir
        except Exception as exc:
            me["build"] = {"error": str(exc)}; print(f"[bench][{mode}] Build FAILED: {exc}", file=sys.stderr, flush=True); continue

        sbase = {"index_dir": str(idx_dir), "entity_table": entity, "fact_table": fact, "table_suffix": args.table_suffix, "batch_size": args.batch_size,
                 "sample_batches": args.sample_batches, "timestamp_unit": wl["timestamp_unit"], "seeds_path": wl["sampling_seeds_path"], "seed_cache": str(scache), "seed": args.seed, "num_threads": args.num_threads}
        try: me["sampling"] = run_worker("sample", {**sbase, "cold": False}, jobs_dir, f"{mode}_warm", None)
        except Exception as exc: me["sampling"] = {"error": str(exc)}
        if args.cold_sampling:
            try: evict_page_cache([idx_dir]); me["cold_sampling"] = run_worker("sample", {**sbase, "cold": True}, jobs_dir, f"{mode}_cold", args.memory_max)
            except Exception as exc: me["cold_sampling"] = {"error": str(exc)}
        if not args.skip_ttgen:
            mp = mdir / "runtime_manifest.json"
            try:
                me["ttgen"] = run_worker("ttgen", {"index_dir": str(idx_dir), "tt_id": f"bench_tt_{mode}", "entity_table": entity, "entity_pk": wl["entity_pk"],
                                                   "fact_table": fact, "fact_fk_col": fact_fk, "timestamp_unit": wl["timestamp_unit"], "ttgen": wl["ttgen"], "manifest_path": str(mp)}, jobs_dir, f"{mode}_ttgen", args.memory_max)
            except Exception as exc: me["ttgen"] = {"error": str(exc)}
            if not args.skip_train and not me["ttgen"].get("error"):
                try:
                    me["training"] = run_worker("train", {"mode": mode, "index_dir": str(idx_dir), "runtime_manifest_path": str(mp), "entity_table": entity, "fact_table": fact,
                                                          "table_suffix": args.table_suffix, "batch_size": args.batch_size, "train_steps": args.train_steps, "epochs": args.epochs, "max_steps_per_epoch": args.max_steps_per_epoch, "device": args.device, "seed": args.seed, "num_threads": args.num_threads}, jobs_dir, f"{mode}_train", args.memory_max)
                except Exception as exc: me["training"] = {"error": str(exc)}

    if not args.skip_oracle and "versions" in built and "event_table_ff" in built:
        try: results["oracle"] = run_worker("oracle", {"versions_dir": str(built["versions"]), "event_ff_dir": str(built["event_table_ff"]), "entity_table": entity, "table_suffix": args.table_suffix,
                                                       "timestamp_unit": wl["timestamp_unit"], "oracle_pairs_path": wl["oracle_pairs_path"], "mutated_columns": wl["mutated_columns"], "num_threads": args.num_threads}, jobs_dir, "oracle")
        except Exception as exc: results["oracle"] = {"error": str(exc)}
    else: results["oracle"] = {"skipped": True}

    if (wlm_p := cfg_p.parent / "workload_meta.json").exists():
        try:
            wlm = json.loads(wlm_p.read_text(encoding="utf-8")); wlm.setdefault("avg_mutations", wlm.get("avg_mutations_realized", 10.0))
            if (bmb := (results["modes"].get("baseline") or {}).get("build", {}).get("index_ssd_mb")): wlm["base_index_bytes"] = bmb * 1024 * 1024
            wlm["batch_size"], wlm["ram_cap_gb"] = args.batch_size, (parse_cap_gb(args.memory_max) or 2.0)
            s = sol_mod.compute_sol(json.loads(Path(args.hw_profile).read_text(encoding="utf-8")) if args.hw_profile else sol_mod.default_hw_profile(), wlm)
            results["sol_analysis"] = {"sol": s, "comparison": sol_mod.compare_measured_vs_sol(results, s)}
        except Exception as exc: results["sol_analysis"] = {"error": str(exc)}

    md = render_md(results)
    out_j = Path(args.output_json).resolve() if args.output_json else (wdir / "results.json")
    out_m = Path(args.output_md).resolve() if args.output_md else out_j.with_suffix(".md")
    out_j.parent.mkdir(parents=True, exist_ok=True); out_j.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8"); out_m.write_text(md, encoding="utf-8")
    print("\n" + md + f"[bench] Saved {out_j} and {out_m}", flush=True)
    return 0 if built else 1


if __name__ == "__main__":
    raise SystemExit(main())
