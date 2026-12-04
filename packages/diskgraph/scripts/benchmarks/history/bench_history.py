#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproducible benchmark runner for DiskGraph history modes with Speed-of-Light analysis.

Compares four modes across isolated subprocesses:
  - baseline            : plain ingest without history
  - versions            : sidecar versions mode (ingest + isolated build_versions)
  - event_table_ff      : isolated materialize_event_tables(forward_filled) + ingest
  - event_table_sparse  : isolated materialize_event_tables(sparse) + ingest

Key features:
  - Isolated history step subprocesses (`iso_build_versions`, `iso_materialize_ff`,
    `iso_materialize_sparse`) so Peak RSS, CPU %, SSD I/O, and page faults are never
    masked by base ingest.
  - Optional `--memory-max <cap>` cgroup memory cap via `systemd-run --user --scope`
    (graceful fallback if unavailable) + per-file `os.posix_fadvise(POSIX_FADV_DONTNEED)`
    page-cache eviction before `--cold-sampling` NVMe measurements.
  - Full telemetry on every phase: wall time, user/sys CPU, CPU %, Peak RSS,
    `/proc/self/io` SSD read/write MB, and major/minor page faults (`ru_majflt`/`ru_minflt`).
  - TT-gen, PyTorch GNN training (`--device auto|cpu|cuda`), 100% point-in-time oracle
    (`event_table_ff` vs `versions`), and first-principles SoL efficiency comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import shutil
import statistics
import subprocess
import sys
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
import sol_model  # noqa: E402

VALID_MODES = ("baseline", "versions", "event_table_ff", "event_table_sparse")

UNIT_ALIASES: dict[str, tuple[str, int]] = {
    "s": ("seconds", 1),
    "sec": ("seconds", 1),
    "second": ("seconds", 1),
    "seconds": ("seconds", 1),
    "ms": ("milliseconds", 10**3),
    "millisecond": ("milliseconds", 10**3),
    "milliseconds": ("milliseconds", 10**3),
    "us": ("microseconds", 10**6),
    "microsecond": ("microseconds", 10**6),
    "microseconds": ("microseconds", 10**6),
    "ns": ("nanoseconds", 10**9),
    "nanosecond": ("nanoseconds", 10**9),
    "nanoseconds": ("nanoseconds", 10**9),
}

ARROW_UNIT_SCALE: dict[str, int] = {
    "s": 1,
    "ms": 10**3,
    "us": 10**6,
    "ns": 10**9,
}

_SYSTEMD_AVAILABLE_CACHE: bool | None = None


# ---------------------------------------------------------------------------
# System, cgroup, page-cache & telemetry helpers
# ---------------------------------------------------------------------------

def normalize_unit(unit: str | None) -> tuple[str, int]:
    key = (unit or "seconds").strip().lower()
    if key not in UNIT_ALIASES:
        raise ValueError(f"Unsupported timestamp_unit: {unit!r}")
    return UNIT_ALIASES[key]


def diskgraph_time_unit(unit_name: str):
    import diskgraph

    mapping = {
        "seconds": diskgraph.TimeUnit.Seconds,
        "milliseconds": diskgraph.TimeUnit.Milliseconds,
        "microseconds": diskgraph.TimeUnit.Microseconds,
        "nanoseconds": diskgraph.TimeUnit.Nanoseconds,
    }
    return mapping[unit_name]


def parse_memory_cap_to_gb(cap: str | None) -> float | None:
    if not cap:
        return None
    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*([kKmMgGtT]?)[iI]?[bB]?\s*", cap)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit == "K":
        return val / (1024.0 * 1024.0)
    if unit == "M":
        return val / 1024.0
    if unit == "G":
        return val
    if unit == "T":
        return val * 1024.0
    return val / (1024.0**3)


def systemd_scope_available() -> bool:
    global _SYSTEMD_AVAILABLE_CACHE
    if _SYSTEMD_AVAILABLE_CACHE is not None:
        return _SYSTEMD_AVAILABLE_CACHE
    if shutil.which("systemd-run") is None:
        _SYSTEMD_AVAILABLE_CACHE = False
        return False
    try:
        proc = subprocess.run(
            ["systemd-run", "--user", "--scope", "--quiet", "true"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        _SYSTEMD_AVAILABLE_CACHE = proc.returncode == 0
    except Exception:
        _SYSTEMD_AVAILABLE_CACHE = False
    return _SYSTEMD_AVAILABLE_CACHE


def evict_page_cache(paths: list[Path | str]) -> int:
    """Drop Linux page cache for every file under `paths` using POSIX_FADV_DONTNEED."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return 0
    evicted_files = 0
    for item in paths:
        p = Path(item)
        if not p.exists():
            continue
        files = [p] if p.is_file() else [Path(r) / f for r, _ds, fs in os.walk(p) for f in fs]
        for fp in files:
            try:
                fd = os.open(str(fp), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    evicted_files += 1
                finally:
                    os.close(fd)
            except OSError:
                pass
    return evicted_files


def dir_size_bytes(path: Path | str) -> int:
    p = Path(path)
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(p):
        for fname in files:
            fpath = Path(root) / fname
            try:
                total += fpath.stat().st_size
            except OSError:
                pass
    return total


def bytes_to_mb(num_bytes: int | float) -> float:
    return round(float(num_bytes) / (1024.0 * 1024.0), 3)


def read_proc_self_io() -> dict[str, int]:
    out = {"read_bytes": 0, "write_bytes": 0, "rchar": 0, "wchar": 0}
    try:
        with open("/proc/self/io", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split(":", 1)
                if len(parts) == 2:
                    k = parts[0].strip()
                    if k in out:
                        out[k] = int(parts[1].strip())
    except OSError:
        pass
    return out


def self_peak_rss_mb() -> float:
    """Read high-water mark RSS in MiB from Linux /proc/self/status and getrusage."""
    hwm_kb = 0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    hwm_kb = int(line.split()[1])
                    break
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ru_kb = ru if sys.platform.startswith("linux") else ru // 1024
    return round(max(hwm_kb, ru_kb) / 1024.0, 2)


def parse_time_v_metrics(stderr_text: str) -> dict[str, Any]:
    """Parse key resource metrics from `/usr/bin/time -v` stderr output."""
    out: dict[str, Any] = {}
    patterns = {
        "maxrss_kb": (r"Maximum resident set size \(kbytes\):\s*(\d+)", int),
        "cpu_user_s": (r"User time \(seconds\):\s*([0-9.]+)", float),
        "cpu_sys_s": (r"System time \(seconds\):\s*([0-9.]+)", float),
        "ru_majflt": (r"Major \(requiring I/O\) page faults:\s*(\d+)", int),
        "ru_minflt": (r"Minor \(reclaiming a frame\) page faults:\s*(\d+)", int),
    }
    for key, (pat, cast_fn) in patterns.items():
        m = re.search(pat, stderr_text)
        if m:
            out[key] = cast_fn(m.group(1))
    if "maxrss_kb" in out:
        out["peak_rss_mb"] = round(out["maxrss_kb"] / 1024.0, 2)
    return out


def arrow_ts_to_ticks(arr: pa.Array | pa.ChunkedArray, target_scale: int, ceil: bool = False) -> np.ndarray:
    """Convert an Arrow timestamp or integer array into int64 ticks at target_scale (per second)."""
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    dtype = arr.type
    if pa.types.is_timestamp(dtype):
        src_scale = ARROW_UNIT_SCALE[dtype.unit]
        raw = arr.cast(pa.int64()).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if src_scale == target_scale:
            return raw
        if target_scale > src_scale:
            return raw * (target_scale // src_scale)
        divisor = src_scale // target_scale
        return -((-raw) // divisor) if ceil else (raw // divisor)
    if pa.types.is_date32(dtype):
        days = arr.cast(pa.int64()).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        return days * 86_400 * target_scale
    if pa.types.is_integer(dtype):
        return arr.cast(pa.int64()).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    raise ValueError(f"Unsupported timestamp Arrow type: {dtype}")


def percentile_ms(samples_ms: list[float], q: float) -> float:
    if not samples_ms:
        return 0.0
    return round(float(np.percentile(np.asarray(samples_ms, dtype=np.float64), q)), 3)


def find_table_spec(config: dict[str, Any], name: str) -> dict[str, Any]:
    for t in config.get("tables", []):
        if t.get("name") == name:
            return t
    raise ValueError(
        f"Table {name!r} not found in config (available: {[t.get('name') for t in config.get('tables', [])]})"
    )


def resolve_fact_table(
    config: dict[str, Any],
    entity_table: str,
    explicit_fact_table: str | None,
) -> tuple[str | None, str | None]:
    if explicit_fact_table:
        spec = find_table_spec(config, explicit_fact_table)
        for fk in spec.get("fkeys") or []:
            if fk.get("dst_table") == entity_table:
                return explicit_fact_table, fk.get("src_column")
        raise ValueError(
            f"Fact table {explicit_fact_table!r} has no FK pointing to entity table {entity_table!r}"
        )
    for t in config.get("tables", []):
        if t.get("name") == entity_table:
            continue
        for fk in t.get("fkeys") or []:
            if fk.get("dst_table") == entity_table:
                return t["name"], fk.get("src_column")
    return None, None


def get_source_paths(table_spec: dict[str, Any]) -> list[str]:
    src = table_spec.get("source") or {}
    return [str(p) for p in (src.get("paths") or [])]


def compute_input_parquet_mb(config: dict[str, Any], history: dict[str, Any]) -> tuple[float, float]:
    base_bytes = 0
    for t in config.get("tables", []):
        for p in get_source_paths(t):
            base_bytes += dir_size_bytes(p)
    audit_bytes = 0
    for entry in (history.get("tables") or {}).values():
        for p in ((entry.get("audit_log") or {}).get("paths") or []):
            audit_bytes += dir_size_bytes(p)
    return bytes_to_mb(base_bytes), bytes_to_mb(audit_bytes)


def run_isolated_worker(
    phase: str,
    payload: dict[str, Any],
    jobs_dir: Path,
    tag: str,
    memory_max: str | None = None,
) -> dict[str, Any]:
    """Execute one phase in a fresh subprocess with `/usr/bin/time -v` + optional cgroup cap."""
    jobs_dir.mkdir(parents=True, exist_ok=True)
    in_path = jobs_dir / f"{tag}_in.json"
    out_path = jobs_dir / f"{tag}_out.json"
    if out_path.exists():
        out_path.unlink()
    in_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    py_cmd = [sys.executable, str(Path(__file__).resolve()), "--_worker", phase, str(in_path), str(out_path)]
    use_time_v = Path("/usr/bin/time").exists()
    cmd = ["/usr/bin/time", "-v", *py_cmd] if use_time_v else py_cmd

    cgroup_applied = False
    if memory_max:
        if systemd_scope_available():
            cmd = [
                "systemd-run",
                "--user",
                "--scope",
                "--quiet",
                f"-p",
                f"MemoryMax={memory_max}",
                "-p",
                "MemorySwapMax=0",
                "--",
                *cmd,
            ]
            cgroup_applied = True
        else:
            print(
                f"[bench] Warning: systemd-run --user --scope unavailable; running {tag} without MemoryMax={memory_max}",
                file=sys.stderr,
                flush=True,
            )

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    parent_wall_s = time.perf_counter() - t0
    tv = parse_time_v_metrics(proc.stderr) if use_time_v else {}

    if proc.returncode != 0:
        err_msg = proc.stderr.strip() or proc.stdout.strip()
        if out_path.exists():
            try:
                data = json.loads(out_path.read_text(encoding="utf-8"))
                if data.get("error"):
                    err_msg = data["error"]
            except Exception:
                pass
        raise RuntimeError(
            f"Worker phase={phase!r} tag={tag!r} failed (rc={proc.returncode}): {err_msg[-2500:]}"
        )

    result = json.loads(out_path.read_text(encoding="utf-8"))
    w_tel = result.pop("_worker_telemetry", {})

    wall_s = float(w_tel.get("wall_s", parent_wall_s))
    cpu_user_s = float(w_tel["cpu_user_s"]) if "cpu_user_s" in w_tel else float(tv.get("cpu_user_s", 0.0))
    cpu_sys_s = float(w_tel["cpu_sys_s"]) if "cpu_sys_s" in w_tel else float(tv.get("cpu_sys_s", 0.0))
    cpu_util_pct = round(100.0 * (cpu_user_s + cpu_sys_s) / max(wall_s, 1e-6), 1)
    peak_rss_mb = float(tv.get("peak_rss_mb") or w_tel.get("peak_rss_mb") or 0.0)
    ru_majflt = int(w_tel.get("ru_majflt", 0))
    if ru_majflt == 0:
        ru_majflt = int(tv.get("ru_majflt", 0))
    ru_minflt = int(w_tel.get("ru_minflt", 0))
    if ru_minflt == 0:
        ru_minflt = int(tv.get("ru_minflt", 0))

    telemetry = {
        "wall_s": round(wall_s, 4),
        "cpu_user_s": round(cpu_user_s, 4),
        "cpu_sys_s": round(cpu_sys_s, 4),
        "cpu_util_pct": cpu_util_pct,
        "peak_rss_mb": round(peak_rss_mb, 2),
        "ssd_read_mb": round(float(w_tel.get("ssd_read_mb", 0.0)), 3),
        "ssd_write_mb": round(float(w_tel.get("ssd_write_mb", 0.0)), 3),
        "ru_majflt": ru_majflt,
        "ru_minflt": ru_minflt,
        "cgroup_applied": cgroup_applied,
        "memory_max": memory_max if cgroup_applied else None,
    }
    result["telemetry"] = telemetry
    result.setdefault("wall_s", telemetry["wall_s"])
    result["peak_rss_mb"] = telemetry["peak_rss_mb"]
    return result


# ---------------------------------------------------------------------------
# Shared workload preparation (deterministic across all modes)
# ---------------------------------------------------------------------------

def stream_parquet_columns(paths: list[str], columns: list[str], max_rows: int) -> pa.Table:
    batches: list[pa.RecordBatch] = []
    collected = 0
    for p in paths:
        pf = pq.ParquetFile(p)
        avail = [c for c in columns if c in pf.schema_arrow.names]
        if not avail:
            continue
        for batch in pf.iter_batches(batch_size=65_536, columns=avail):
            if collected + batch.num_rows > max_rows:
                batch = batch.slice(0, max_rows - collected)
            batches.append(batch)
            collected += batch.num_rows
            if collected >= max_rows:
                return pa.Table.from_batches(batches)
    if not batches:
        raise RuntimeError(f"No rows read from parquet paths: {paths}")
    return pa.Table.from_batches(batches)


def prepare_shared_workload(
    config: dict[str, Any],
    history: dict[str, Any],
    entity_table: str,
    fact_table: str | None,
    fact_fk_col: str | None,
    sample_batches: int,
    batch_size: int,
    seed: int,
    workload_dir: Path,
) -> dict[str, Any]:
    """Build deterministic seed/timestamp workloads, oracle pairs, and TT-gen schedule."""
    workload_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ts_unit_name, ts_scale = normalize_unit(config.get("timestamp_unit", "seconds"))

    entity_spec = find_table_spec(config, entity_table)
    entity_pk = entity_spec.get("primary_key")
    if not entity_pk:
        raise ValueError(f"Entity table {entity_table!r} has no primary_key in config")
    entity_create_time = entity_spec.get("create_time")
    entity_paths = get_source_paths(entity_spec)

    total_needed_seeds = sample_batches * batch_size
    entity_pool_limit = max(total_needed_seeds * 2, 100_000)
    ent_cols = [entity_pk] + ([entity_create_time] if entity_create_time else [])
    ent_tbl = stream_parquet_columns(entity_paths, ent_cols, entity_pool_limit)
    pk_arr = ent_tbl.column(entity_pk).combine_chunks()
    pk_type = pk_arr.type
    pk_list = pk_arr.to_pylist()
    n_pool = len(pk_list)

    create_time_map: dict[Any, int] = {}
    if entity_create_time and entity_create_time in ent_tbl.column_names:
        ct_ticks = arrow_ts_to_ticks(ent_tbl.column(entity_create_time), ts_scale, ceil=False)
        for pk_val, ct_val in zip(pk_list, ct_ticks.tolist()):
            create_time_map[pk_val] = int(ct_val)
        ent_ct_min = int(ct_ticks.min())
        ent_ct_max = int(ct_ticks.max())
    else:
        ent_ct_min = 0
        ent_ct_max = 0

    hist_entry = (history.get("tables") or {}).get(entity_table) or {}
    audit_spec = hist_entry.get("audit_log") or {}
    audit_paths = [str(p) for p in audit_spec.get("paths") or []]
    audit_key_col = audit_spec.get("key")
    audit_ts_col = audit_spec.get("changed_at")
    audit_col_col = audit_spec.get("column")

    mutated_changes: dict[Any, list[int]] = defaultdict(list)
    mutated_columns: set[str] = set()
    audit_ts_min: int | None = None
    audit_ts_max: int | None = None

    if audit_paths and audit_key_col and audit_ts_col:
        read_cols = [audit_key_col, audit_ts_col] + ([audit_col_col] if audit_col_col else [])
        audit_tbl = stream_parquet_columns(audit_paths, read_cols, max_rows=500_000)
        a_keys = audit_tbl.column(audit_key_col).combine_chunks().to_pylist()
        a_ticks = arrow_ts_to_ticks(audit_tbl.column(audit_ts_col), ts_scale, ceil=True).tolist()
        if audit_col_col and audit_col_col in audit_tbl.column_names:
            for c in audit_tbl.column(audit_col_col).combine_chunks().to_pylist():
                if c is not None:
                    mutated_columns.add(str(c))
        if a_ticks:
            audit_ts_min = min(a_ticks)
            audit_ts_max = max(a_ticks)
        pool_set = set(pk_list)
        for k, t in zip(a_keys, a_ticks):
            if k in pool_set:
                mutated_changes[k].append(int(t))
        for k in mutated_changes:
            mutated_changes[k] = sorted(set(mutated_changes[k]))

    fact_ts_min: int | None = None
    fact_ts_max: int | None = None
    if fact_table:
        fact_spec = find_table_spec(config, fact_table)
        fact_ct = fact_spec.get("create_time")
        fact_paths = get_source_paths(fact_spec)
        if fact_ct and fact_paths:
            fact_tbl = stream_parquet_columns(fact_paths, [fact_ct], max_rows=200_000)
            f_ticks = arrow_ts_to_ticks(fact_tbl.column(fact_ct), ts_scale, ceil=False)
            if len(f_ticks) > 0:
                fact_ts_min = int(f_ticks.min())
                fact_ts_max = int(f_ticks.max())

    lows = [v for v in (ent_ct_min if entity_create_time else None, audit_ts_min, fact_ts_min) if v is not None]
    highs = [v for v in (ent_ct_max if entity_create_time else None, audit_ts_max, fact_ts_max) if v is not None]
    t_lo = min(lows) if lows else 0
    t_hi = max(highs) if highs else (10_000 * ts_scale)
    if t_hi <= t_lo:
        t_hi = t_lo + 10_000 * ts_scale
    span = t_hi - t_lo

    mutated_pks = list(mutated_changes.keys())
    mutated_set = set(mutated_pks)
    unmutated_pks = [k for k in pk_list if k not in mutated_set]

    # 1) sampling_seeds.parquet
    chosen_pks: list[Any] = []
    chosen_ts: list[int] = []
    half = total_needed_seeds // 2
    if mutated_pks:
        idx_m = rng.integers(0, len(mutated_pks), size=half)
        for i in idx_m:
            pk = mutated_pks[int(i)]
            ct = create_time_map.get(pk, t_lo)
            changes = mutated_changes[pk]
            if rng.random() < 0.6 and changes:
                base_t = changes[int(rng.integers(0, len(changes)))]
                offset = int(rng.choice([-1, 0, 1, 60 * ts_scale, 3600 * ts_scale]))
                tau = max(ct, base_t + offset)
            else:
                tau = int(rng.integers(ct, max(ct + 1, t_hi + 1)))
            chosen_pks.append(pk)
            chosen_ts.append(tau)

    rem = total_needed_seeds - len(chosen_pks)
    idx_all = rng.integers(0, n_pool, size=rem)
    for i in idx_all:
        pk = pk_list[int(i)]
        ct = create_time_map.get(pk, t_lo)
        tau = int(rng.integers(ct, max(ct + 1, t_hi + 1)))
        chosen_pks.append(pk)
        chosen_ts.append(tau)

    perm = rng.permutation(len(chosen_pks))
    chosen_pks = [chosen_pks[int(i)] for i in perm]
    chosen_ts = [chosen_ts[int(i)] for i in perm]

    sampling_seeds_path = workload_dir / "sampling_seeds.parquet"
    pq.write_table(
        pa.table({
            "pk": pa.array(chosen_pks, type=pk_type),
            "ts": pa.array(chosen_ts, type=pa.int64()),
        }),
        sampling_seeds_path,
    )

    # 2) oracle_pairs.parquet
    oracle_pks: list[Any] = []
    oracle_ts: list[int] = []
    oracle_is_mut: list[bool] = []
    late_ts = t_hi + 1000 * ts_scale

    max_mut_entities = min(len(mutated_pks), 500)
    if max_mut_entities > 0:
        sel_mut = rng.choice(len(mutated_pks), size=max_mut_entities, replace=False)
        for idx in sel_mut:
            pk = mutated_pks[int(idx)]
            ct = create_time_map.get(pk, min(0, t_lo))
            ticks = mutated_changes[pk]
            taus: set[int] = {ct, late_ts}
            for t in ticks[:4]:
                if t - 1 >= ct:
                    taus.add(t - 1)
                taus.add(t)
                taus.add(t + 1)
            for tau in sorted(taus):
                oracle_pks.append(pk)
                oracle_ts.append(int(tau))
                oracle_is_mut.append(True)

    max_unmut_entities = min(len(unmutated_pks), 200)
    if max_unmut_entities > 0:
        sel_unmut = rng.choice(len(unmutated_pks), size=max_unmut_entities, replace=False)
        for idx in sel_unmut:
            pk = unmutated_pks[int(idx)]
            ct = create_time_map.get(pk, min(0, t_lo))
            mid_ts = max(ct, t_lo + span // 2)
            for tau in sorted({ct, mid_ts, late_ts}):
                oracle_pks.append(pk)
                oracle_ts.append(int(tau))
                oracle_is_mut.append(False)

    oracle_pairs_path = workload_dir / "oracle_pairs.parquet"
    pq.write_table(
        pa.table({
            "pk": pa.array(oracle_pks, type=pk_type),
            "ts": pa.array(oracle_ts, type=pa.int64()),
            "is_mutated": pa.array(oracle_is_mut, type=pa.bool_()),
        }),
        oracle_pairs_path,
    )

    # 3) TT-gen anchors & split schedule
    anchor_lo = max(t_lo, fact_ts_min if fact_ts_min is not None else t_lo)
    anchor_hi = fact_ts_max if fact_ts_max is not None else t_hi
    if anchor_hi <= anchor_lo:
        anchor_lo, anchor_hi = t_lo, t_hi
    anchor_span = max(anchor_hi - anchor_lo, 20 * ts_scale)
    window_ticks = max(anchor_span // 10, 1)
    n_anchors = 10
    grid_hi = max(anchor_lo + n_anchors, anchor_hi - window_ticks)
    anchors = sorted({
        int(anchor_lo + (grid_hi - anchor_lo) * (i + 1) / (n_anchors + 1))
        for i in range(n_anchors)
    })
    if len(anchors) < 3:
        anchors = [int(anchor_lo + (i + 1) * max(1, window_ticks // 2)) for i in range(6)]

    n_a = len(anchors)
    i_train = max(1, int(round(n_a * 0.7)))
    i_val = max(i_train + 1, int(round(n_a * 0.85)))
    if i_val >= n_a:
        i_val = n_a - 1
    if i_train >= i_val:
        i_train = max(1, i_val - 1)

    split_ranges = [
        [int(anchors[0] - 1), int(anchors[i_train - 1])],
        [int(anchors[i_train - 1] + 1), int(anchors[i_val - 1])],
        [int(anchors[i_val - 1] + 1), int(anchors[-1] + 1)],
    ]

    meta = {
        "entity_table": entity_table,
        "entity_pk": entity_pk,
        "entity_create_time": entity_create_time,
        "fact_table": fact_table,
        "fact_fk_col": fact_fk_col,
        "timestamp_unit": ts_unit_name,
        "timestamp_scale": ts_scale,
        "t_lo": int(t_lo),
        "t_hi": int(t_hi),
        "mutated_columns": sorted(mutated_columns),
        "n_pool_entities": n_pool,
        "n_mutated_in_pool": len(mutated_pks),
        "sampling_seeds_path": str(sampling_seeds_path),
        "oracle_pairs_path": str(oracle_pairs_path),
        "ttgen": {
            "anchors": anchors,
            "window_ticks": int(window_ticks),
            "split_ranges": split_ranges,
        },
    }
    (workload_dir / "bench_workload_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Workers: Isolated History Step & Ingest
# ---------------------------------------------------------------------------

def worker_ingest(payload: dict[str, Any]) -> dict[str, Any]:
    import diskgraph

    config_json = Path(payload["config_path"]).read_text(encoding="utf-8")
    index_dir = Path(payload["index_dir"])
    entity_table = payload["entity_table"]
    table_suffix = payload["table_suffix"]

    if index_dir.exists():
        shutil.rmtree(index_dir)

    t0 = time.perf_counter()
    ingest_stats = json.loads(diskgraph.ingest(config_json, str(index_dir)))
    ingest_s = time.perf_counter() - t0

    idx_meta = json.loads(diskgraph.read_index_metadata(str(index_dir)))
    col_stats_present: dict[str, bool] = {}
    for nt in idx_meta.get("node_types", []):
        tname = nt["name"]
        try:
            cs = diskgraph.read_col_stats(str(index_dir), tname, "full")
            col_stats_present[tname] = cs is not None
        except Exception:
            col_stats_present[tname] = False

    event_table_name = f"{entity_table}{table_suffix}"
    node_counts = {
        nt["name"]: int(nt.get("max_id", -1)) + 1
        for nt in idx_meta.get("node_types", [])
    }

    return {
        "ingest_s": round(ingest_s, 4),
        "index_size_mb": bytes_to_mb(dir_size_bytes(index_dir)),
        "index_build_id": idx_meta.get("index_build_id"),
        "node_counts": node_counts,
        "has_event_table": event_table_name in node_counts,
        "col_stats_present": col_stats_present,
        "ingest_stats_summary": {
            k: ingest_stats.get(k) for k in ("dataset_name", "total_rows", "num_shards") if k in ingest_stats
        },
    }


def worker_iso_build_versions(payload: dict[str, Any]) -> dict[str, Any]:
    import diskgraph

    index_dir = Path(payload["index_dir"])
    history_json = Path(payload["history_path"]).read_text(encoding="utf-8")

    t0 = time.perf_counter()
    ver_report = json.loads(diskgraph.build_versions(str(index_dir), history_json))
    build_versions_s = time.perf_counter() - t0

    return {
        "step": "iso_build_versions",
        "build_versions_s": round(build_versions_s, 4),
        "versions_sidecar_mb": bytes_to_mb(dir_size_bytes(index_dir / "versions")),
        "index_size_mb": bytes_to_mb(dir_size_bytes(index_dir)),
        "versions_report": ver_report,
    }


def worker_iso_materialize(payload: dict[str, Any]) -> dict[str, Any]:
    import diskgraph

    config_json = Path(payload["config_path"]).read_text(encoding="utf-8")
    history_json = Path(payload["history_path"]).read_text(encoding="utf-8")
    event_tables_dir = Path(payload["event_tables_dir"])
    layout = payload["layout"]
    table_suffix = payload["table_suffix"]
    out_config_path = Path(payload["out_config_path"])
    out_meta_path = Path(payload["out_meta_path"])

    if event_tables_dir.exists():
        shutil.rmtree(event_tables_dir)

    t0 = time.perf_counter()
    mat_raw = diskgraph.materialize_event_tables(
        config_json,
        history_json,
        str(event_tables_dir),
        layout=layout,
        table_suffix=table_suffix,
    )
    materialize_s = time.perf_counter() - t0

    mat = json.loads(mat_raw)
    out_config_path.write_text(json.dumps(mat["config"], indent=2), encoding="utf-8")
    out_meta_path.write_text(json.dumps(mat, indent=2), encoding="utf-8")

    return {
        "step": "iso_materialize_ff" if layout == "forward_filled" else "iso_materialize_sparse",
        "layout": layout,
        "materialize_s": round(materialize_s, 4),
        "event_parquet_mb": bytes_to_mb(dir_size_bytes(event_tables_dir)),
        "event_table_report": mat.get("report"),
        "materialized_config_path": str(out_config_path),
    }


# ---------------------------------------------------------------------------
# Worker: SamplerEngine (Warm & Cold NVMe)
# ---------------------------------------------------------------------------

def discover_relations(engine, entity_table: str, fact_table: str | None, event_table: str) -> dict[str, Any]:
    mapping = json.loads(engine.get_type_mapping())
    rels = mapping.get("edge_relations") or []
    rev_events = None
    rev_fact = None
    fwd_fact = None
    for r in rels:
        src, dst, name = r["src_type"], r["dst_type"], r["name"]
        if src == entity_table and dst == event_table and rev_events is None:
            rev_events = name
        if fact_table:
            if src == entity_table and dst == fact_table and rev_fact is None:
                rev_fact = name
            if src == fact_table and dst == entity_table and fwd_fact is None:
                fwd_fact = name
    return {
        "rev_events": rev_events,
        "rev_fact": rev_fact,
        "fwd_fact": fwd_fact,
        "node_types": mapping.get("node_types", []),
    }


def lookup_pks_chunked(engine, table_name: str, pk_arr: pa.Array, chunk_size: int = 100_000) -> list[int]:
    out: list[int] = []
    n = len(pk_arr)
    for start in range(0, n, chunk_size):
        chunk = pk_arr.slice(start, min(chunk_size, n - start))
        ids = engine.lookup_node_ids(table_name, chunk)
        for idx, nid in enumerate(ids):
            if nid is None:
                raise RuntimeError(
                    f"PK lookup failed for {table_name} at offset {start + idx} (value={chunk[idx].as_py()!r})"
                )
            out.append(int(nid))
    return out


def build_sampler_plan_dict(
    rels: dict[str, Any],
    fanout: int,
    sampling_mode: str,
) -> dict[str, Any]:
    rev_events = rels["rev_events"]
    rev_fact = rels["rev_fact"]
    fwd_fact = rels["fwd_fact"]

    if sampling_mode == "uniform":
        policy = "uniform_fallback"
        layer0_fanouts: dict[str, Any] = {}
        if rev_events:
            layer0_fanouts[rev_events] = {"fanout": fanout, "mode": "uniform", "absent_key_policy": policy}
        if rev_fact:
            layer0_fanouts[rev_fact] = {"fanout": fanout, "mode": "uniform", "absent_key_policy": policy}
        if not layer0_fanouts:
            return {"layers": [{"fanouts": {}, "default_fanout": {"fanout": fanout, "mode": "uniform", "absent_key_policy": policy}}]}
        layers = [{"fanouts": layer0_fanouts, "default_fanout": None}]
        if fwd_fact:
            layers.append({"fanouts": {fwd_fact: {"fanout": 1, "mode": "uniform", "absent_key_policy": policy}}, "default_fanout": None})
        return {"layers": layers}

    layer0_fanouts = {}
    if rev_events:
        layer0_fanouts[rev_events] = {
            "fanout": fanout,
            "mode": "temporal_most_recent",
            "absent_key_policy": "reject_plan",
        }
    if rev_fact:
        layer0_fanouts[rev_fact] = {
            "fanout": fanout,
            "mode": "temporal_most_recent",
            "absent_key_policy": "uniform_fallback",
        }
    layers = []
    if layer0_fanouts:
        layers.append({"fanouts": layer0_fanouts, "default_fanout": None})
    if fwd_fact:
        layers.append({
            "fanouts": {
                fwd_fact: {
                    "fanout": 1,
                    "mode": "temporal_most_recent",
                    "absent_key_policy": "uniform_fallback",
                }
            },
            "default_fanout": None,
        })
    return {"layers": layers}


def run_sampler_loop(
    engine,
    entity_table: str,
    seed_batches: list[tuple[list[int], list[int]]],
    plan_json: str,
    use_timestamps: bool,
    ts_unit,
    warmup: int = 3,
) -> dict[str, Any]:
    def _one_batch(nids: list[int], taus: list[int]) -> int:
        kw: dict[str, Any] = {}
        if use_timestamps:
            kw = {
                "seed_timestamps": {entity_table: taus},
                "seed_timestamp_unit": ts_unit,
            }
        nodes_count = 0
        for ev in engine.sample({entity_table: nids}, plan_json, fused=True, **kw):
            if ev["type"] == "node":
                nodes_count += ev["batch"].num_rows
        return nodes_count

    n_warm = min(warmup, len(seed_batches))
    for i in range(n_warm):
        _one_batch(*seed_batches[i])

    io0 = read_proc_self_io()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    latencies_ms: list[float] = []
    total_nodes = 0
    t_total_0 = time.perf_counter()
    for nids, taus in seed_batches:
        t0 = time.perf_counter()
        total_nodes += _one_batch(nids, taus)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    wall_s = time.perf_counter() - t_total_0
    io1 = read_proc_self_io()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    n_batches = len(seed_batches)

    return {
        "batches": n_batches,
        "total_nodes": total_nodes,
        "wall_s": round(wall_s, 4),
        "batches_per_s": round(n_batches / wall_s, 2) if wall_s > 0 else 0.0,
        "nodes_per_s": round(total_nodes / wall_s, 1) if wall_s > 0 else 0.0,
        "p50_ms": percentile_ms(latencies_ms, 50),
        "p95_ms": percentile_ms(latencies_ms, 95),
        "avg_nodes_per_batch": round(total_nodes / n_batches, 2) if n_batches > 0 else 0.0,
        "loop_ssd_read_mb": bytes_to_mb(max(0, io1["read_bytes"] - io0["read_bytes"])),
        "loop_ru_majflt": max(0, ru1.ru_majflt - ru0.ru_majflt),
        "loop_ru_minflt": max(0, ru1.ru_minflt - ru0.ru_minflt),
    }


def worker_sample(payload: dict[str, Any]) -> dict[str, Any]:
    import diskgraph

    mode = payload["mode"]
    index_dir = payload["index_dir"]
    entity_table = payload["entity_table"]
    fact_table = payload["fact_table"]
    event_table = f"{entity_table}{payload['table_suffix']}"
    batch_size = int(payload["batch_size"])
    sample_batches = int(payload["sample_batches"])
    ts_unit = diskgraph_time_unit(payload["timestamp_unit"])
    seed = int(payload["seed"])
    num_threads = payload.get("num_threads")
    is_cold = bool(payload.get("cold", False))
    seed_cache_path = Path(payload["seed_node_ids_cache"])

    if is_cold:
        evict_page_cache([index_dir])

    engine = diskgraph.SamplerEngine(
        index_dir,
        random_seed=seed,
        num_threads=num_threads,
    )
    rels = discover_relations(engine, entity_table, fact_table, event_table)

    if seed_cache_path.exists():
        cached = pq.read_table(seed_cache_path)
        node_ids_all = cached.column("nid").combine_chunks().to_pylist()
        taus_all = cached.column("ts").combine_chunks().to_pylist()
    else:
        seeds_tbl = pq.read_table(payload["sampling_seeds_path"])
        pks = seeds_tbl.column("pk").combine_chunks()
        taus_all = seeds_tbl.column("ts").combine_chunks().to_pylist()
        node_ids_all = lookup_pks_chunked(engine, entity_table, pks)
        pq.write_table(
            pa.table({
                "nid": pa.array(node_ids_all, type=pa.int64()),
                "ts": pa.array(taus_all, type=pa.int64()),
            }),
            seed_cache_path,
        )

    seed_batches: list[tuple[list[int], list[int]]] = []
    for b in range(sample_batches):
        lo = b * batch_size
        hi = lo + batch_size
        if lo >= len(node_ids_all):
            break
        seed_batches.append((node_ids_all[lo:hi], taus_all[lo:hi]))

    warmup = 0 if is_cold else 3

    # 1) Temporal point-in-time fanout=1
    if is_cold:
        evict_page_cache([index_dir])
    plan_f1 = build_sampler_plan_dict(rels, fanout=1, sampling_mode="temporal_most_recent")
    res_f1 = run_sampler_loop(
        engine, entity_table, seed_batches, json.dumps(plan_f1), use_timestamps=True, ts_unit=ts_unit, warmup=warmup
    )

    # 2) Temporal trajectory fanout=4
    if is_cold:
        evict_page_cache([index_dir])
    plan_f4 = build_sampler_plan_dict(rels, fanout=4, sampling_mode="temporal_most_recent")
    res_f4 = run_sampler_loop(
        engine, entity_table, seed_batches, json.dumps(plan_f4), use_timestamps=True, ts_unit=ts_unit, warmup=warmup
    )

    # 3) Uniform sampling (skip in cold mode to keep cold telemetry focused on temporal queries)
    uniform_supported = None
    uniform_res: dict[str, Any] | None = None
    uniform_error: str | None = None
    if not is_cold:
        plan_uni = build_sampler_plan_dict(rels, fanout=4, sampling_mode="uniform")
        try:
            uniform_res = run_sampler_loop(
                engine, entity_table, seed_batches, json.dumps(plan_uni), use_timestamps=True, ts_unit=ts_unit, warmup=warmup
            )
            uniform_supported = True
        except (diskgraph.DiskgraphConfigError, diskgraph.DiskgraphDataError, Exception) as exc:
            uniform_supported = False
            uniform_error = f"{type(exc).__name__}: {exc}"

    return {
        "mode": mode,
        "cold": is_cold,
        "relations": {k: v for k, v in rels.items() if k != "node_types"},
        "temporal_f1_batches_per_s": res_f1["batches_per_s"],
        "temporal_f1_nodes_per_s": res_f1["nodes_per_s"],
        "temporal_f1_p50_ms": res_f1["p50_ms"],
        "temporal_f1_p95_ms": res_f1["p95_ms"],
        "temporal_f1_ssd_read_mb": res_f1["loop_ssd_read_mb"],
        "temporal_f1_majflt": res_f1["loop_ru_majflt"],
        "temporal_f1_detail": res_f1,
        "temporal_f4_batches_per_s": res_f4["batches_per_s"],
        "temporal_f4_nodes_per_s": res_f4["nodes_per_s"],
        "temporal_f4_p50_ms": res_f4["p50_ms"],
        "temporal_f4_p95_ms": res_f4["p95_ms"],
        "temporal_f4_ssd_read_mb": res_f4["loop_ssd_read_mb"],
        "temporal_f4_majflt": res_f4["loop_ru_majflt"],
        "temporal_f4_detail": res_f4,
        "uniform_supported": uniform_supported,
        "uniform_batches_per_s": uniform_res["batches_per_s"] if uniform_res else None,
        "uniform_p50_ms": uniform_res["p50_ms"] if uniform_res else None,
        "uniform_p95_ms": uniform_res["p95_ms"] if uniform_res else None,
        "uniform_error": uniform_error,
    }


# ---------------------------------------------------------------------------
# Workers: TT-gen + TT-ingest
# ---------------------------------------------------------------------------

def build_tt_plan_json(payload: dict[str, Any]) -> str:
    import diskgraph

    entity_table = payload["entity_table"]
    entity_pk = payload["entity_pk"]
    fact_table = payload["fact_table"]
    fact_fk_col = payload["fact_fk_col"]
    ts_unit_name = payload["timestamp_unit"]
    tt_cfg = payload["ttgen"]
    anchors = [int(a) for a in tt_cfg["anchors"]]
    window_ticks = int(tt_cfg["window_ticks"])
    split_ranges = [(int(lo), int(hi)) for lo, hi in tt_cfg["split_ranges"]]

    builder = diskgraph.DiskGraphTTBuilder(ts_unit_name)
    builder.temporal(anchors, forecast_length=1, unit=ts_unit_name)
    builder.node_prediction()
    builder.for_each(entity_table, entity_pk)
    builder.set_target_stype("numerical")
    if fact_table and fact_fk_col:
        builder.aggregate(
            "fact_count",
            diskgraph.EdgeRef(entity_table, entity_pk, fact_table, fact_fk_col),
            "count",
            window=(0, window_ticks),
            window_unit=ts_unit_name,
        )
    else:
        builder.column("entity_target", entity_table, entity_pk)

    builder.split_ratio(
        diskgraph.SplitSpec(
            kind="TimeRangeSplit",
            ranges=split_ranges,
            is_temporal=True,
            timestamp_unit=ts_unit_name,
            offset_unit=ts_unit_name,
            unit=ts_unit_name,
        )
    )
    return builder.build()


def worker_ttgen(payload: dict[str, Any]) -> dict[str, Any]:
    import diskgraph

    plan_json = build_tt_plan_json(payload)
    t0 = time.perf_counter()
    res = diskgraph.execute_tt_gen(plan_json, str(payload["index_dir"]), payload["tt_id"])
    ttgen_s = time.perf_counter() - t0
    return {
        "mode": payload["mode"],
        "tt_id": payload["tt_id"],
        "ttgen_s": round(ttgen_s, 4),
        "ttgen_rows": int(res["row_count"]),
        "staging_dir": str(res["staging_dir"]),
        "tt_parquet_path": str(res["tt_parquet_path"]),
    }


def worker_ttingest(payload: dict[str, Any]) -> dict[str, Any]:
    import diskgraph

    manifest_path = Path(payload["runtime_manifest_path"])
    t0 = time.perf_counter()
    res = diskgraph.execute_tt_ingest(
        staging_dir=str(payload["staging_dir"]),
        index_path=str(payload["index_dir"]),
        tt_id=payload["tt_id"],
    )
    tt_ingest_s = time.perf_counter() - t0
    td = res["task_dataset"]
    manifest = {
        "kind": "diskgraph_task_dataset",
        "graph": {"index_path": td["graph_index_path"]},
        "stages": td["stages"],
        "task": {"is_temporal": True},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    stage_counts = {
        stage: int(info.get("row_count", 0))
        for stage, info in (td.get("stages") or {}).items()
    }
    return {
        "tt_ingest_s": round(tt_ingest_s, 4),
        "runtime_manifest_path": str(manifest_path),
        "stage_counts": stage_counts,
    }


# ---------------------------------------------------------------------------
# Worker: PyTorch GNN Training Loop
# ---------------------------------------------------------------------------

def _hash_strings_to_buckets(arr: pa.Array, vocab_size: int = 1024) -> np.ndarray:
    vals = arr.to_pylist()
    out = np.zeros(len(vals), dtype=np.int64)
    for i, v in enumerate(vals):
        if v is not None:
            digest = hashlib.blake2b(str(v).encode("utf-8"), digest_size=8).digest()
            out[i] = (int.from_bytes(digest, "little") % (vocab_size - 1)) + 1
    return out


def _featurize_arrow_table(table: pa.Table, vocab_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    n = table.num_rows
    num_cols: list[np.ndarray] = []
    cat_cols: list[np.ndarray] = []

    for field in table.schema:
        col = table.column(field.name).combine_chunks()
        dtype = field.type
        if pa.types.is_floating(dtype) or pa.types.is_integer(dtype) or pa.types.is_boolean(dtype):
            arr = col.cast(pa.float32(), safe=False).fill_null(0.0).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            arr = np.sign(arr) * np.log1p(np.abs(arr))
            num_cols.append(arr)
        elif pa.types.is_timestamp(dtype) or pa.types.is_date(dtype):
            int_col = col.cast(pa.int32()).cast(pa.int64()) if pa.types.is_date32(dtype) else col.cast(pa.int64(), safe=False)
            arr = int_col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.float32)
            arr = np.sign(arr) * np.log1p(np.abs(arr))
            num_cols.append(arr)
        elif pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or pa.types.is_binary(dtype):
            cat_cols.append(_hash_strings_to_buckets(col, vocab_size=vocab_size))
        elif pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
            lens = pc.list_value_length(col).fill_null(0).cast(pa.float32(), safe=False).to_numpy(zero_copy_only=False)
            num_cols.append(np.log1p(np.maximum(lens.astype(np.float32, copy=False), 0.0)))

    num_mat = np.stack(num_cols, axis=1) if num_cols else np.zeros((n, 1), dtype=np.float32)
    cat_mat = np.stack(cat_cols, axis=1) if cat_cols else np.zeros((n, 0), dtype=np.int64)
    return num_mat, cat_mat


def _extract_target_vector(target_obj: Any, batch_len: int) -> np.ndarray:
    if target_obj is None:
        return np.zeros((batch_len,), dtype=np.float32)
    if isinstance(target_obj, pa.RecordBatch):
        col = target_obj.column(0)
    elif isinstance(target_obj, pa.ChunkedArray):
        col = target_obj.combine_chunks()
    elif isinstance(target_obj, pa.Array):
        col = target_obj
    else:
        return np.zeros((batch_len,), dtype=np.float32)
    if pa.types.is_floating(col.type) or pa.types.is_integer(col.type) or pa.types.is_boolean(col.type):
        arr = col.cast(pa.float32(), safe=False).fill_null(0.0).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.zeros((batch_len,), dtype=np.float32)


def worker_train(payload: dict[str, Any]) -> dict[str, Any]:
    import diskgraph
    import torch
    import torch.nn as nn

    mode = payload["mode"]
    manifest_path = payload["runtime_manifest_path"]
    index_dir = payload["index_dir"]
    entity_table = payload["entity_table"]
    fact_table = payload["fact_table"]
    event_table = f"{entity_table}{payload['table_suffix']}"
    batch_size = int(payload["batch_size"])
    train_steps = int(payload["train_steps"])
    seed = int(payload["seed"])
    num_threads = payload.get("num_threads")
    req_device = str(payload.get("device", "auto")).lower()

    torch.manual_seed(seed)
    if req_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")
        device = torch.device("cuda")
    elif req_device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sampler_probe = diskgraph.SamplerEngine(index_dir, random_seed=seed, num_threads=num_threads)
    rels = discover_relations(sampler_probe, entity_table, fact_table, event_table)
    del sampler_probe

    event_fanout = 4 if mode == "event_table_sparse" else 1
    use_native_options = hasattr(diskgraph, "FanoutSpec") and hasattr(diskgraph, "SamplingOptions")
    if use_native_options:
        layer0_fanouts: dict[str, Any] = {}
        if rels["rev_events"]:
            layer0_fanouts[rels["rev_events"]] = diskgraph.FanoutSpec(
                event_fanout, "temporal_most_recent", "reject_plan"
            )
        if rels["rev_fact"]:
            layer0_fanouts[rels["rev_fact"]] = diskgraph.FanoutSpec(
                4, "temporal_most_recent", "uniform_fallback"
            )
        layers = []
        if layer0_fanouts:
            layers.append(diskgraph.LayerSpec(fanouts=layer0_fanouts, default_fanout=None))
        if rels["fwd_fact"]:
            layers.append(
                diskgraph.LayerSpec(
                    fanouts={
                        rels["fwd_fact"]: diskgraph.FanoutSpec(
                            1, "temporal_most_recent", "uniform_fallback"
                        )
                    },
                    default_fanout=None,
                )
            )
        sampling_plan: Any = diskgraph.SamplingPlan(layers)
    else:
        layer0_dict: dict[str, Any] = {}
        if rels["rev_events"]:
            layer0_dict[rels["rev_events"]] = {
                "fanout": event_fanout,
                "mode": "temporal_most_recent",
                "absent_key_policy": "reject_plan",
            }
        if rels["rev_fact"]:
            layer0_dict[rels["rev_fact"]] = {
                "fanout": 4,
                "mode": "temporal_most_recent",
                "absent_key_policy": "uniform_fallback",
            }
        layers_dict = []
        if layer0_dict:
            layers_dict.append({"fanouts": layer0_dict, "default_fanout": None})
        if rels["fwd_fact"]:
            layers_dict.append({
                "fanouts": {
                    rels["fwd_fact"]: {
                        "fanout": 1,
                        "mode": "temporal_most_recent",
                        "absent_key_policy": "uniform_fallback",
                    }
                },
                "default_fanout": None,
            })
        sampling_plan = json.dumps({"layers": layers_dict})

    runtime_index = diskgraph.RuntimeIndex(
        manifest_path,
        rnd_seed=seed,
        num_threads=num_threads,
    )
    stage = "train"
    if runtime_index.stage_size(stage) == 0:
        manifest_data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        for cand, info in (manifest_data.get("stages") or {}).items():
            if int(info.get("row_count", 0)) > 0:
                stage = cand
                break

    vocab_size = 1024
    emb_dim = 8
    hidden_dim = 64

    class TableEncoder(nn.Module):
        def __init__(self, n_num: int, n_cat: int):
            super().__init__()
            self.n_cat = n_cat
            self.embs = nn.ModuleList([nn.Embedding(vocab_size, emb_dim) for _ in range(n_cat)])
            in_dim = n_num + n_cat * emb_dim
            self.proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
            )

        def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
            parts = [x_num]
            for j in range(self.n_cat):
                parts.append(self.embs[j](x_cat[:, j]))
            return self.proj(torch.cat(parts, dim=1))

    class CompactHeteroGNN(nn.Module):
        def __init__(self, ordered_tables: list[str]):
            super().__init__()
            self.ordered_tables = ordered_tables
            self.encoders = nn.ModuleDict()
            self.head = nn.Sequential(
                nn.Linear(hidden_dim * len(ordered_tables), hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

        def ensure_encoders(
            self,
            extracted_np: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
            opt: torch.optim.Optimizer,
            dev: torch.device,
        ) -> None:
            for t, (num_m, cat_m, _) in extracted_np.items():
                if t not in self.encoders and num_m.shape[0] > 0:
                    enc = TableEncoder(num_m.shape[1], cat_m.shape[1]).to(dev)
                    self.encoders[t] = enc
                    opt.add_param_group({"params": enc.parameters()})

        def forward(
            self,
            batch_len: int,
            feats: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        ) -> torch.Tensor:
            pooled: list[torch.Tensor] = []
            for t in self.ordered_tables:
                if t in feats and t in self.encoders and feats[t][0].shape[0] > 0:
                    x_num, x_cat, seed_idx = feats[t]
                    h = self.encoders[t](x_num, x_cat)
                    agg = torch.zeros((batch_len, hidden_dim), device=h.device, dtype=h.dtype)
                    cnt = torch.zeros((batch_len, 1), device=h.device, dtype=h.dtype)
                    agg.index_add_(0, seed_idx, h)
                    ones = torch.ones((seed_idx.shape[0], 1), device=h.device, dtype=h.dtype)
                    cnt.index_add_(0, seed_idx, ones)
                    agg = agg / cnt.clamp(min=1.0)
                    pooled.append(agg)
                else:
                    pooled.append(torch.zeros((batch_len, hidden_dim), device=device))
            return self.head(torch.cat(pooled, dim=1)).squeeze(-1)

    target_tables = [entity_table]
    if rels["rev_events"]:
        target_tables.append(event_table)
    if rels["rev_fact"] and fact_table:
        target_tables.append(fact_table)

    model = CompactHeteroGNN(target_tables).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    def _field(obj: Any, name: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    def _extract_batch_tensors(batch) -> tuple[int, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray]:
        task = _field(batch, "task")
        seed_node_ids = _field(task, "seed_node_ids")
        b_len = len(seed_node_ids)
        graphs = _field(batch, "graphs")
        graph = graphs["main"]
        batch_dict = _field(graph, "batch_dict")
        raw_features = _field(batch, "raw_features") or {}
        extracted: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for t in target_tables:
            block = raw_features.get(t)
            if block is None:
                continue
            rbs = _field(block, "record_batches")
            if not rbs:
                continue
            tbl = pa.Table.from_batches(rbs)
            num_mat, cat_mat = _featurize_arrow_table(tbl, vocab_size=vocab_size)
            b_idx_arr = batch_dict.get(t) if isinstance(batch_dict, dict) else None
            if b_idx_arr is not None:
                seed_idx = b_idx_arr.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            else:
                seed_idx = np.arange(tbl.num_rows, dtype=np.int64) % max(b_len, 1)
            m = min(len(seed_idx), num_mat.shape[0])
            if m > 0:
                seed_idx = np.clip(seed_idx[:m], 0, max(b_len - 1, 0))
                extracted[t] = (num_mat[:m], cat_mat[:m], seed_idx)
        y = _extract_target_vector(_field(task, "target"), b_len)
        return b_len, extracted, y

    warmup_steps = 2
    total_to_run = warmup_steps + train_steps
    completed_measured = 0
    total_samples_measured = 0
    step_times_ms: list[float] = []
    final_loss = 0.0
    t_loop_start: float | None = None

    epoch = 0
    step_idx = 0
    while step_idx < total_to_run:
        if use_native_options:
            iterator, _ = runtime_index.iter(
                diskgraph.SamplingOptions(
                    stage=stage,
                    batch_size=batch_size,
                    sampling_plan=sampling_plan,
                    shuffle=True,
                    rnd_seed=seed,
                    epoch=epoch,
                    drop_last=False,
                    fused=True,
                    entity_node_type=entity_table,
                )
            )
        else:
            iterator, _ = runtime_index.iter(
                stage=stage,
                batch_size=batch_size,
                sampling_plan=sampling_plan,
                num_workers=1,
                worker_id=0,
                shuffle=True,
                rnd_seed=seed,
                epoch=epoch,
                drop_last=False,
                fused=True,
                entity_node_type=entity_table,
            )
        epoch += 1
        had_batch = False
        for batch in iterator:
            had_batch = True
            t_step_0 = time.perf_counter()
            b_len, extracted_np, y_np = _extract_batch_tensors(batch)
            if b_len == 0:
                continue

            model.ensure_encoders(extracted_np, optimizer, device)
            feats_t = {
                t: (
                    torch.from_numpy(num_m).to(device),
                    torch.from_numpy(cat_m).to(device),
                    torch.from_numpy(s_idx).to(device),
                )
                for t, (num_m, cat_m, s_idx) in extracted_np.items()
            }
            y_t = torch.from_numpy(y_np).to(device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(b_len, feats_t)
            loss = loss_fn(preds, y_t)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach().item())
            step_ms = (time.perf_counter() - t_step_0) * 1000.0

            step_idx += 1
            if step_idx == warmup_steps:
                t_loop_start = time.perf_counter()
            elif step_idx > warmup_steps:
                completed_measured += 1
                total_samples_measured += b_len
                step_times_ms.append(step_ms)

            if step_idx >= total_to_run:
                break

        if not had_batch:
            break

    wall_s = (time.perf_counter() - t_loop_start) if t_loop_start is not None else 0.0
    if wall_s <= 0.0 and step_times_ms:
        wall_s = sum(step_times_ms) / 1000.0

    return {
        "mode": mode,
        "stage": stage,
        "event_fanout": event_fanout,
        "train_device": str(device),
        "train_steps_completed": completed_measured,
        "train_total_samples": total_samples_measured,
        "train_wall_s": round(wall_s, 4),
        "train_steps_per_s": round(completed_measured / wall_s, 2) if wall_s > 0 else 0.0,
        "train_samples_per_s": round(total_samples_measured / wall_s, 1) if wall_s > 0 else 0.0,
        "train_avg_step_ms": round(statistics.mean(step_times_ms), 3) if step_times_ms else 0.0,
        "train_p50_step_ms": percentile_ms(step_times_ms, 50),
        "train_p95_step_ms": percentile_ms(step_times_ms, 95),
        "train_final_loss": round(final_loss, 6),
    }


# ---------------------------------------------------------------------------
# Worker: Point-in-Time Correctness Oracle (event_table_ff vs versions)
# ---------------------------------------------------------------------------

def _normalize_py_val(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return "__NAN__"
    return val


def _values_equal(a: Any, b: Any) -> bool:
    na, nb = _normalize_py_val(a), _normalize_py_val(b)
    if na == nb:
        return True
    if isinstance(na, float) and isinstance(nb, float):
        return math.isclose(na, nb, rel_tol=1e-9, abs_tol=1e-12)
    return False


def _table_to_seed_rows(node_tbl: pa.Table | None, feat_tbl: pa.Table | None) -> dict[int, dict[str, Any]]:
    if node_tbl is None or feat_tbl is None or node_tbl.num_rows == 0:
        return {}
    seed_indices = node_tbl.column("id_a").to_pylist()
    col_data: dict[str, list[Any]] = {}
    for field in feat_tbl.schema:
        col = feat_tbl.column(field.name)
        if pa.types.is_timestamp(field.type):
            col_data[field.name] = col.cast(pa.int64()).to_pylist()
        else:
            col_data[field.name] = col.to_pylist()
    rows: dict[int, dict[str, Any]] = {}
    n = min(len(seed_indices), feat_tbl.num_rows)
    for row_i in range(n):
        rows[int(seed_indices[row_i])] = {c: vals[row_i] for c, vals in col_data.items()}
    return rows


def worker_oracle(payload: dict[str, Any]) -> dict[str, Any]:
    import diskgraph

    versions_index_dir = payload["versions_index_dir"]
    event_ff_index_dir = payload["event_ff_index_dir"]
    entity_table = payload["entity_table"]
    event_table = f"{entity_table}{payload['table_suffix']}"
    ts_unit = diskgraph_time_unit(payload["timestamp_unit"])
    oracle_pairs_path = payload["oracle_pairs_path"]
    mutated_columns = list(payload.get("mutated_columns") or [])
    num_threads = payload.get("num_threads")

    eng_ver = diskgraph.SamplerEngine(versions_index_dir, random_seed=0, num_threads=num_threads)
    eng_ev = diskgraph.SamplerEngine(event_ff_index_dir, random_seed=0, num_threads=num_threads)

    ver_map = json.loads(eng_ver.get_type_mapping())
    ev_map = json.loads(eng_ev.get_type_mapping())
    ver_ent_tid = ver_map["node_types"].index(entity_table)
    ev_ent_tid = ev_map["node_types"].index(entity_table)
    ev_evt_tid = ev_map["node_types"].index(event_table)

    rev_events = None
    for r in ev_map["edge_relations"]:
        if r["src_type"] == entity_table and r["dst_type"] == event_table:
            rev_events = r["name"]
            break
    if rev_events is None:
        raise RuntimeError(f"Could not find relation {entity_table} -> {event_table} in event_table_ff index")

    ver_plan = json.dumps({"layers": []})
    ev_plan = json.dumps({
        "layers": [{
            "fanouts": {
                rev_events: {
                    "fanout": 1,
                    "mode": "temporal_most_recent",
                    "absent_key_policy": "reject_plan",
                }
            },
            "default_fanout": None,
        }]
    })

    pairs_tbl = pq.read_table(oracle_pairs_path)
    pks_arr = pairs_tbl.column("pk").combine_chunks()
    pks_list = pks_arr.to_pylist()
    taus_list = pairs_tbl.column("ts").combine_chunks().to_pylist()
    is_mut_list = pairs_tbl.column("is_mutated").combine_chunks().to_pylist()

    ver_nids = lookup_pks_chunked(eng_ver, entity_table, pks_arr)
    ev_nids = lookup_pks_chunked(eng_ev, entity_table, pks_arr)

    chunk_size = 1024
    cell_matched = 0
    cell_total = 0
    row_matched = 0
    row_total = 0
    mut_row_matched = 0
    mut_row_total = 0
    unmut_row_matched = 0
    unmut_row_total = 0
    compared_cols: list[str] = []
    mismatches_sample: list[dict[str, Any]] = []

    def _sample_tables(engine, nids: list[int], taus: list[int], plan_json: str):
        feats: dict[int, list[pa.RecordBatch]] = defaultdict(list)
        nodes: dict[int, list[pa.RecordBatch]] = defaultdict(list)
        for ev in engine.sample(
            {entity_table: nids},
            plan_json,
            fused=True,
            seed_timestamps={entity_table: taus},
            seed_timestamp_unit=ts_unit,
        ):
            if ev["type"] == "feature":
                feats[ev["type_id"]].append(ev["batch"])
            elif ev["type"] == "node":
                nodes[ev["type_id"]].append(ev["batch"])
        return (
            {tid: pa.Table.from_batches(bs) for tid, bs in nodes.items()},
            {tid: pa.Table.from_batches(bs) for tid, bs in feats.items()},
        )

    for start in range(0, len(pks_list), chunk_size):
        end = min(start + chunk_size, len(pks_list))
        taus = taus_list[start:end]

        v_nodes, v_feats = _sample_tables(eng_ver, ver_nids[start:end], taus, ver_plan)
        e_nodes, e_feats = _sample_tables(eng_ev, ev_nids[start:end], taus, ev_plan)

        ver_rows = _table_to_seed_rows(v_nodes.get(ver_ent_tid), v_feats.get(ver_ent_tid))
        ev_base_rows = _table_to_seed_rows(e_nodes.get(ev_ent_tid), e_feats.get(ev_ent_tid))
        ev_evt_rows = _table_to_seed_rows(e_nodes.get(ev_evt_tid), e_feats.get(ev_evt_tid))

        for local_i in range(end - start):
            global_i = start + local_i
            pk_val = pks_list[global_i]
            tau_val = taus[local_i]
            is_mut = bool(is_mut_list[global_i])

            v_row = ver_rows.get(local_i)
            e_base = ev_base_rows.get(local_i, {})
            e_evt = ev_evt_rows.get(local_i, {})
            e_row = {**e_base, **e_evt}

            if not compared_cols and v_row is not None:
                if mutated_columns:
                    compared_cols = [c for c in mutated_columns if c in v_row]
                if not compared_cols:
                    compared_cols = sorted(set(v_row.keys()) & set(e_row.keys()))

            row_total += 1
            if is_mut:
                mut_row_total += 1
            else:
                unmut_row_total += 1

            if v_row is None or not e_evt:
                cell_total += max(len(compared_cols), 1)
                if len(mismatches_sample) < 10:
                    mismatches_sample.append({
                        "pk": pk_val,
                        "tau": tau_val,
                        "is_mutated": is_mut,
                        "reason": "missing_row",
                        "versions_present": v_row is not None,
                        "event_row_present": bool(e_evt),
                    })
                continue

            row_ok = True
            for col in compared_cols:
                cell_total += 1
                v_val = v_row.get(col)
                e_val = e_row.get(col)
                if _values_equal(v_val, e_val):
                    cell_matched += 1
                else:
                    row_ok = False
                    if len(mismatches_sample) < 10:
                        mismatches_sample.append({
                            "pk": pk_val,
                            "tau": tau_val,
                            "is_mutated": is_mut,
                            "column": col,
                            "versions_val": v_val,
                            "event_table_ff_val": e_val,
                        })

            if row_ok:
                row_matched += 1
                if is_mut:
                    mut_row_matched += 1
                else:
                    unmut_row_matched += 1

    match_rate = (cell_matched / cell_total) if cell_total > 0 else 0.0
    row_match_rate = (row_matched / row_total) if row_total > 0 else 0.0
    return {
        "status": "ok" if (cell_total > 0 and cell_matched == cell_total) else "mismatch",
        "matched": cell_matched,
        "total": cell_total,
        "match_rate": round(match_rate, 6),
        "row_matched": row_matched,
        "row_total": row_total,
        "row_match_rate": round(row_match_rate, 6),
        "mutated_row_matched": mut_row_matched,
        "mutated_row_total": mut_row_total,
        "unmutated_row_matched": unmut_row_matched,
        "unmutated_row_total": unmut_row_total,
        "compared_columns": compared_cols,
        "mismatches_sample": mismatches_sample,
    }


# ---------------------------------------------------------------------------
# Markdown report rendering
# ---------------------------------------------------------------------------

def _fmt(val: Any, suffix: str = "", digits: int = 2) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, int):
        return f"{val:,}{suffix}"
    if isinstance(val, float):
        return f"{val:,.{digits}f}{suffix}"
    return str(val)


def render_markdown_summary(results: dict[str, Any]) -> str:
    modes = list(results.get("modes", {}).keys())
    cfg = results.get("benchmark_config") or {}
    lines: list[str] = []
    lines.append("# DiskGraph History Modes Benchmark Report")
    lines.append("")
    lines.append(
        f"- Entity table: `{cfg.get('entity_table')}` | Fact table: `{cfg.get('event_fact_table')}` "
        f"| Batch size: `{cfg.get('batch_size')}` | Sample batches: `{cfg.get('sample_batches')}` "
        f"| Cold sampling: `{cfg.get('cold_sampling')}` | MemoryMax: `{cfg.get('memory_max') or 'uncapped'}`"
    )
    lines.append(
        f"- Input Parquet: base `{_fmt(cfg.get('base_parquet_mb'))} MB`, "
        f"audit `{_fmt(cfg.get('audit_parquet_mb'))} MB`"
    )
    lines.append("")

    # Table 1: End-to-End Build & SSD Footprint
    lines.append("## 1. End-to-End Build & SSD Footprint")
    lines.append("")
    lines.append(
        "| Mode | Materialize (s) | Ingest (s) | Build Versions (s) | Total Build (s) | "
        "Index (MB) | Versions Sidecar (MB) | Event Parquet (MB) | Total Output SSD (MB) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in modes:
        b = results["modes"][m].get("build") or {}
        if b.get("error"):
            lines.append(f"| `{m}` | ERR | ERR | ERR | ERR | ERR | ERR | ERR | ERR |")
            continue
        lines.append(
            f"| `{m}` | {_fmt(b.get('materialize_s'), digits=3)} | {_fmt(b.get('ingest_s'), digits=3)} "
            f"| {_fmt(b.get('build_versions_s'), digits=3)} | {_fmt(b.get('total_build_s'), digits=3)} "
            f"| {_fmt(b.get('index_size_mb'))} | {_fmt(b.get('versions_sidecar_mb'))} "
            f"| {_fmt(b.get('event_parquet_mb'))} | {_fmt(b.get('total_ssd_mb'))} |"
        )
    lines.append("")

    # Table 2: Isolated History Step Telemetry
    lines.append("## 2. Isolated History Step Telemetry")
    lines.append("")
    lines.append(
        "| Mode | Step | Wall (s) | CPU User / Sys (s) | CPU % | Peak RSS (MB) | "
        "SSD Read / Write (MB) | Major / Minor Faults |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for m in modes:
        iso = results["modes"][m].get("iso_history")
        if not iso:
            lines.append(f"| `{m}` | — | — | — | — | — | — | — |")
            continue
        if iso.get("error"):
            lines.append(f"| `{m}` | ERR | ERR | ERR | ERR | ERR | ERR | ERR |")
            continue
        t = iso.get("telemetry") or {}
        cpu_pair = f"{_fmt(t.get('cpu_user_s'))} / {_fmt(t.get('cpu_sys_s'))}"
        io_pair = f"{_fmt(t.get('ssd_read_mb'))} / {_fmt(t.get('ssd_write_mb'))}"
        flt_pair = f"{_fmt(t.get('ru_majflt'))} / {_fmt(t.get('ru_minflt'))}"
        lines.append(
            f"| `{m}` | `{iso.get('step')}` | {_fmt(t.get('wall_s'), digits=3)} | {cpu_pair} "
            f"| {_fmt(t.get('cpu_util_pct'), '%', 1)} | {_fmt(t.get('peak_rss_mb'), digits=1)} "
            f"| {io_pair} | {flt_pair} |"
        )
    lines.append("")

    # Table 3: Warm Sampling
    lines.append("## 3. Warm Sampling Throughput & Telemetry (`SamplerEngine`)")
    lines.append("")
    lines.append(
        "| Mode | Temp f=1 (b/s) | f=1 p50 / p95 (ms) | Temp f=4 (b/s) | f=4 p50 (ms) | "
        "Uniform? | CPU % | Peak RSS (MB) | SSD Read (MB) | Major Faults |"
    )
    lines.append("|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|")
    for m in modes:
        s = results["modes"][m].get("sampling") or {}
        if s.get("error"):
            lines.append(f"| `{m}` | ERR | ERR | ERR | ERR | ERR | ERR | ERR | ERR | ERR |")
            continue
        t = s.get("telemetry") or {}
        p50_95 = f"{_fmt(s.get('temporal_f1_p50_ms'))} / {_fmt(s.get('temporal_f1_p95_ms'))}"
        uni_sup = "yes" if s.get("uniform_supported") else ("refused" if s.get("uniform_supported") is False else "N/A")
        lines.append(
            f"| `{m}` | {_fmt(s.get('temporal_f1_batches_per_s'))} | {p50_95} "
            f"| {_fmt(s.get('temporal_f4_batches_per_s'))} | {_fmt(s.get('temporal_f4_p50_ms'))} "
            f"| {uni_sup} | {_fmt(t.get('cpu_util_pct'), '%', 1)} | {_fmt(t.get('peak_rss_mb'), digits=1)} "
            f"| {_fmt(t.get('ssd_read_mb'))} | {_fmt(t.get('ru_majflt'))} |"
        )
    lines.append("")

    # Table 4: Cold NVMe Sampling (if enabled)
    if cfg.get("cold_sampling"):
        lines.append("## 4. Cold NVMe Sampling (`POSIX_FADV_DONTNEED` + optional `MemoryMax` cgroup)")
        lines.append("")
        lines.append(
            "| Mode | Cgroup Cap | Temp f=1 (b/s) | f=1 p50 / p95 (ms) | Temp f=4 (b/s) | "
            "CPU % | Peak RSS (MB) | Worker SSD Read (MB) | f=1 Loop SSD Read (MB) | Major Faults |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in modes:
            cs = results["modes"][m].get("cold_sampling") or {}
            if cs.get("error"):
                lines.append(f"| `{m}` | ERR | ERR | ERR | ERR | ERR | ERR | ERR | ERR | ERR |")
                continue
            t = cs.get("telemetry") or {}
            p50_95 = f"{_fmt(cs.get('temporal_f1_p50_ms'))} / {_fmt(cs.get('temporal_f1_p95_ms'))}"
            cap_str = t.get("memory_max") or "uncapped"
            lines.append(
                f"| `{m}` | `{cap_str}` | {_fmt(cs.get('temporal_f1_batches_per_s'))} | {p50_95} "
                f"| {_fmt(cs.get('temporal_f4_batches_per_s'))} | {_fmt(t.get('cpu_util_pct'), '%', 1)} "
                f"| {_fmt(t.get('peak_rss_mb'), digits=1)} | {_fmt(t.get('ssd_read_mb'))} "
                f"| {_fmt(cs.get('temporal_f1_ssd_read_mb'))} | {_fmt(t.get('ru_majflt'))} |"
            )
        lines.append("")

    # Table 5: TT-Gen & PyTorch Training
    lines.append("## 5. TT-Gen & PyTorch GNN Training")
    lines.append("")
    lines.append(
        "| Mode | TT-Gen (s) | TT Rows | TT Peak RSS (MB) | Device | "
        "Train (steps/s) | Train (samples/s) | Train CPU % | Train Peak RSS (MB) |"
    )
    lines.append("|---|---:|---:|---:|:---:|---:|---:|---:|---:|")
    for m in modes:
        tt = results["modes"][m].get("ttgen") or {}
        tr = results["modes"][m].get("training") or {}
        tr_t = tr.get("telemetry") or {}
        lines.append(
            f"| `{m}` | {_fmt(tt.get('ttgen_s'), digits=3)} | {_fmt(tt.get('ttgen_rows'))} "
            f"| {_fmt(tt.get('peak_rss_mb'), digits=1)} | `{tr.get('train_device', 'N/A')}` "
            f"| {_fmt(tr.get('train_steps_per_s'))} | {_fmt(tr.get('train_samples_per_s'), digits=0)} "
            f"| {_fmt(tr_t.get('cpu_util_pct'), '%', 1)} | {_fmt(tr.get('peak_rss_mb'), digits=1)} |"
        )
    lines.append("")

    # Table 6: Point-in-Time Correctness Oracle
    oracle = results.get("oracle")
    if oracle is not None:
        lines.append("## 6. Point-in-Time Correctness Oracle (`event_table_ff` vs `versions`)")
        lines.append("")
        if oracle.get("skipped"):
            lines.append(f"- Skipped: {oracle.get('reason')}")
        elif oracle.get("error"):
            lines.append(f"- Error: {oracle.get('error')}")
        else:
            lines.append(
                f"- **Status**: `{oracle.get('status')}` — "
                f"Cells matched: **{oracle.get('matched', 0):,} / {oracle.get('total', 0):,}** "
                f"({oracle.get('match_rate', 0.0) * 100:.4f}%)"
            )
            lines.append(
                f"- **Rows matched**: {oracle.get('row_matched', 0):,} / {oracle.get('row_total', 0):,} "
                f"(mutated: {oracle.get('mutated_row_matched', 0):,}/{oracle.get('mutated_row_total', 0):,}, "
                f"unmutated: {oracle.get('unmutated_row_matched', 0):,}/{oracle.get('unmutated_row_total', 0):,})"
            )
            lines.append(f"- **Compared columns**: `{oracle.get('compared_columns', [])}`")
            if oracle.get("mismatches_sample"):
                lines.append(f"- **Sample mismatches**: `{json.dumps(oracle['mismatches_sample'][:3], default=str)}`")
        lines.append("")

    # Section 7: SoL comparison
    sol_comp = (results.get("sol_analysis") or {}).get("comparison") or {}
    if sol_comp.get("markdown"):
        lines.append(sol_comp["markdown"])

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Worker dispatcher & CLI
# ---------------------------------------------------------------------------

def dispatch_worker(phase: str, in_path: str, out_path: str) -> None:
    payload = json.loads(Path(in_path).read_text(encoding="utf-8"))
    handlers = {
        "ingest": worker_ingest,
        "iso_build_versions": worker_iso_build_versions,
        "iso_materialize": worker_iso_materialize,
        "sample": worker_sample,
        "ttgen": worker_ttgen,
        "ttingest": worker_ttingest,
        "train": worker_train,
        "oracle": worker_oracle,
    }
    if phase not in handlers:
        raise ValueError(f"Unknown worker phase: {phase}")

    io0 = read_proc_self_io()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.perf_counter()
    try:
        res = handlers[phase](payload)
    except BaseException as exc:
        err_payload = {
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "_worker_telemetry": {"peak_rss_mb": self_peak_rss_mb()},
        }
        Path(out_path).write_text(json.dumps(err_payload, indent=2, default=str), encoding="utf-8")
        sys.exit(1)

    wall_s = time.perf_counter() - t0
    io1 = read_proc_self_io()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    res["_worker_telemetry"] = {
        "wall_s": round(wall_s, 4),
        "cpu_user_s": round(max(0.0, ru1.ru_utime - ru0.ru_utime), 4),
        "cpu_sys_s": round(max(0.0, ru1.ru_stime - ru0.ru_stime), 4),
        "peak_rss_mb": self_peak_rss_mb(),
        "ssd_read_mb": bytes_to_mb(max(0, io1["read_bytes"] - io0["read_bytes"])),
        "ssd_write_mb": bytes_to_mb(max(0, io1["write_bytes"] - io0["write_bytes"])),
        "ru_majflt": max(0, ru1.ru_majflt - ru0.ru_majflt),
        "ru_minflt": max(0, ru1.ru_minflt - ru0.ru_minflt),
    }
    Path(out_path).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")


def _build_sol_workload_dict(
    config: dict[str, Any],
    history: dict[str, Any],
    entity_table: str,
    fact_table: str | None,
    results: dict[str, Any],
    workload_meta: dict[str, Any] | None,
    batch_size: int,
    memory_max: str | None,
) -> dict[str, Any]:
    base_b = int(round(results["benchmark_config"]["base_parquet_mb"] * 1024 * 1024))
    audit_b = int(round(results["benchmark_config"]["audit_parquet_mb"] * 1024 * 1024))

    if workload_meta:
        n_entities = int(workload_meta.get("n_entities", 1))
        total_rows = int(workload_meta.get("total_rows", n_entities))
        avg_mut = float(workload_meta.get("avg_mutations_realized", workload_meta.get("avg_mutations_target", 5.0)))
        distinct_ticks = float(workload_meta.get("distinct_ticks_per_entity", avg_mut))
        n_mutable = int(workload_meta.get("n_mutable_cols", 10))
        n_mutated = int(workload_meta.get("n_mutated_cols", 3))
        col_frac = float(workload_meta.get("col_frac", n_mutated / max(1, n_mutable)))
        unmut_frac = float(workload_meta.get("unmutated_frac", 0.15))
    else:
        ent_spec = find_table_spec(config, entity_table)
        n_entities = sum(pq.ParquetFile(p).metadata.num_rows for p in get_source_paths(ent_spec))
        total_rows = sum(
            pq.ParquetFile(p).metadata.num_rows
            for t in config.get("tables", [])
            for p in get_source_paths(t)
        )
        audit_paths = ((history.get("tables") or {}).get(entity_table) or {}).get("audit_log", {}).get("paths", [])
        n_audit = sum(pq.ParquetFile(p).metadata.num_rows for p in audit_paths if Path(p).exists())
        avg_mut = n_audit / max(1, n_entities)
        distinct_ticks = avg_mut * 0.9
        n_mutable = max(1, len(ent_spec.get("columns", [])) - 2)
        n_mutated = max(1, len(results["workload"].get("mutated_columns", [])))
        col_frac = n_mutated / n_mutable
        unmut_frac = 0.15

    # Estimate compact RowPack row byte widths from column types
    ent_spec = find_table_spec(config, entity_table)
    mut_set = set(results["workload"].get("mutated_columns", []))
    dtype_bytes = {
        "string": 6.0,
        "float64": 6.0,
        "float32": 4.0,
        "int64": 5.0,
        "int32": 4.0,
        "bool": 0.25,
        "timestamp": 6.0,
    }
    full_row_b = 8.0 + sum(dtype_bytes.get(str(c.get("ingested_dtype", "")).lower(), 6.0) for c in ent_spec.get("columns", []))
    mut_row_b = 8.0 + sum(
        dtype_bytes.get(str(c.get("ingested_dtype", "")).lower(), 6.0)
        for c in ent_spec.get("columns", [])
        if c["name"] in mut_set
    )
    single_cell_b = 8.0 + (mut_row_b - 8.0) / max(1, len(mut_set))

    base_index_mb = (results["modes"].get("baseline", {}).get("build") or {}).get("index_size_mb")
    ram_cap_gb = parse_memory_cap_to_gb(memory_max) or 2.0

    return {
        "n_entities": n_entities,
        "total_rows": total_rows,
        "avg_mutations": avg_mut,
        "distinct_ticks_per_entity": distinct_ticks,
        "n_mutable_cols": n_mutable,
        "n_mutated_cols": n_mutated,
        "col_frac": col_frac,
        "unmutated_frac": unmut_frac,
        "avg_full_row_bytes": round(full_row_b, 2),
        "avg_mut_row_bytes": round(mut_row_b, 2),
        "avg_single_cell_bytes": round(single_cell_b, 2),
        "audit_parquet_bytes": audit_b,
        "base_parquet_bytes": base_b,
        "base_index_bytes": int(round(base_index_mb * 1024 * 1024)) if base_index_mb else None,
        "batch_size": batch_size,
        "fanout": 1,
        "hops": 2 if fact_table else 1,
        "ram_cap_gb": round(ram_cap_gb, 3),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark DiskGraph history modes (baseline, versions, event_table_ff, "
            "event_table_sparse) with isolated history telemetry, cold NVMe sampling, "
            "cgroup RAM caps, oracle verification, and Speed-of-Light analysis."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", required=False, help="Path to DiskGraph ingest config JSON.")
    parser.add_argument("--history", required=False, help="Path to DiskGraph history spec JSON.")
    parser.add_argument("--work-dir", required=False, help="Working directory for indexes, staging, and reports.")
    parser.add_argument(
        "--modes",
        default="baseline,versions,event_table_ff,event_table_sparse",
        help=f"Comma-separated list of modes ({','.join(VALID_MODES)}).",
    )
    parser.add_argument("--entity-table", default=None, help="Audited entity table name (auto-detected from history.json if omitted).")
    parser.add_argument("--event-fact-table", default=None, help="Fact table with FK to entity table (auto-detected if omitted).")
    parser.add_argument("--sample-batches", type=int, default=200, help="Batches per sampling benchmark.")
    parser.add_argument("--batch-size", type=int, default=256, help="Seeds per batch for sampling & training.")
    parser.add_argument("--train-steps", type=int, default=100, help="Measured PyTorch training steps.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="PyTorch training device.")
    parser.add_argument(
        "--cold-sampling",
        action="store_true",
        help="Run BOTH warm sampling AND cold NVMe sampling (POSIX_FADV_DONTNEED + optional --memory-max).",
    )
    parser.add_argument(
        "--memory-max",
        default=None,
        help="Optional systemd cgroup MemoryMax cap for worker subprocesses (e.g. 512M, 1G, 2G, 4G).",
    )
    parser.add_argument("--hw-profile", default=None, help="Optional hardware profile JSON for SoL analysis.")
    parser.add_argument("--workload-meta", default=None, help="Optional workload_meta.json from gen_history_workload.py.")
    parser.add_argument("--skip-oracle", action="store_true", help="Skip event_table_ff vs versions oracle check.")
    parser.add_argument("--skip-ttgen", action="store_true", help="Skip TT-gen and training phases.")
    parser.add_argument("--skip-train", action="store_true", help="Skip PyTorch training phase.")
    parser.add_argument("--output-json", default=None, help="Output JSON path (default: <work-dir>/results.json).")
    parser.add_argument("--num-threads", type=int, default=None, help="Optional thread count for SamplerEngine/RuntimeIndex.")
    parser.add_argument("--table-suffix", default="__events", help="Event table suffix for event_table modes.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--_worker", nargs=3, metavar=("PHASE", "IN_JSON", "OUT_JSON"), help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args._worker is not None:
        dispatch_worker(*args._worker)
        return 0

    for req_flag in ("config", "history", "work_dir"):
        if not getattr(args, req_flag):
            raise SystemExit(f"error: --{req_flag.replace('_', '-')} is required")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    invalid = [m for m in modes if m not in VALID_MODES]
    if invalid:
        raise SystemExit(f"error: invalid mode(s) {invalid}; valid modes: {list(VALID_MODES)}")

    config_path = Path(args.config).resolve()
    history_path = Path(args.history).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir = work_dir / "_worker_jobs"
    workload_dir = work_dir / "_workload"
    output_json_path = Path(args.output_json).resolve() if args.output_json else (work_dir / "results.json")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    history = json.loads(history_path.read_text(encoding="utf-8"))

    entity_table = args.entity_table
    if not entity_table:
        hist_tables = list((history.get("tables") or {}).keys())
        if not hist_tables:
            raise SystemExit("error: --entity-table not provided and history.json has no tables")
        entity_table = hist_tables[0]

    fact_table, fact_fk_col = resolve_fact_table(config, entity_table, args.event_fact_table)
    base_parquet_mb, audit_parquet_mb = compute_input_parquet_mb(config, history)

    # Auto-discover workload_meta.json next to config if not explicitly specified
    wl_meta_path = Path(args.workload_meta).resolve() if args.workload_meta else (config_path.parent / "workload_meta.json")
    workload_meta = json.loads(wl_meta_path.read_text(encoding="utf-8")) if wl_meta_path.exists() else None

    print(
        f"[bench] Preparing shared workload: entity={entity_table}, fact={fact_table} "
        f"(fk={fact_fk_col}), modes={modes}, cold={args.cold_sampling}, memory_max={args.memory_max}",
        flush=True,
    )
    workload = prepare_shared_workload(
        config=config,
        history=history,
        entity_table=entity_table,
        fact_table=fact_table,
        fact_fk_col=fact_fk_col,
        sample_batches=args.sample_batches,
        batch_size=args.batch_size,
        seed=args.seed,
        workload_dir=workload_dir,
    )

    results: dict[str, Any] = {
        "benchmark_config": {
            "config_path": str(config_path),
            "history_path": str(history_path),
            "work_dir": str(work_dir),
            "modes": modes,
            "entity_table": entity_table,
            "event_fact_table": fact_table,
            "fact_fk_col": fact_fk_col,
            "sample_batches": args.sample_batches,
            "batch_size": args.batch_size,
            "train_steps": args.train_steps,
            "device": args.device,
            "cold_sampling": args.cold_sampling,
            "memory_max": args.memory_max,
            "cgroup_available": systemd_scope_available() if args.memory_max else None,
            "num_threads": args.num_threads,
            "table_suffix": args.table_suffix,
            "seed": args.seed,
            "base_parquet_mb": base_parquet_mb,
            "audit_parquet_mb": audit_parquet_mb,
        },
        "workload": workload,
        "modes": {},
        "oracle": None,
        "sol_analysis": None,
    }

    built_indexes: dict[str, Path] = {}

    for mode in modes:
        mode_dir = work_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        index_dir = mode_dir / "index"
        event_tables_dir = mode_dir / "event_tables"
        seed_cache_path = mode_dir / "seed_node_ids.parquet"
        if seed_cache_path.exists():
            seed_cache_path.unlink()

        mode_entry: dict[str, Any] = {}
        results["modes"][mode] = mode_entry

        # Phase 1: Isolated History Step + Ingest
        print(f"[bench][{mode}] Phase 1: Build (isolated history + ingest)...", flush=True)
        try:
            materialize_s = 0.0
            ingest_s = 0.0
            build_versions_s = 0.0
            event_parquet_mb = 0.0
            versions_sidecar_mb = 0.0
            iso_res: dict[str, Any] | None = None

            if mode == "baseline":
                ing_res = run_isolated_worker(
                    "ingest",
                    {
                        "config_path": str(config_path),
                        "index_dir": str(index_dir),
                        "entity_table": entity_table,
                        "table_suffix": args.table_suffix,
                    },
                    jobs_dir,
                    f"{mode}_ingest",
                    memory_max=args.memory_max,
                )
                ingest_s = ing_res["ingest_s"]
                index_size_mb = ing_res["index_size_mb"]
            elif mode == "versions":
                ing_res = run_isolated_worker(
                    "ingest",
                    {
                        "config_path": str(config_path),
                        "index_dir": str(index_dir),
                        "entity_table": entity_table,
                        "table_suffix": args.table_suffix,
                    },
                    jobs_dir,
                    f"{mode}_ingest",
                    memory_max=args.memory_max,
                )
                ingest_s = ing_res["ingest_s"]

                iso_res = run_isolated_worker(
                    "iso_build_versions",
                    {
                        "index_dir": str(index_dir),
                        "history_path": str(history_path),
                    },
                    jobs_dir,
                    f"{mode}_iso_build_versions",
                    memory_max=args.memory_max,
                )
                build_versions_s = iso_res["build_versions_s"]
                versions_sidecar_mb = iso_res["versions_sidecar_mb"]
                index_size_mb = iso_res["index_size_mb"]
            else:
                layout = "forward_filled" if mode == "event_table_ff" else "sparse"
                mat_cfg_path = mode_dir / "materialized_config.json"
                mat_meta_path = mode_dir / "materialized_meta.json"
                iso_res = run_isolated_worker(
                    "iso_materialize",
                    {
                        "config_path": str(config_path),
                        "history_path": str(history_path),
                        "event_tables_dir": str(event_tables_dir),
                        "layout": layout,
                        "table_suffix": args.table_suffix,
                        "out_config_path": str(mat_cfg_path),
                        "out_meta_path": str(mat_meta_path),
                    },
                    jobs_dir,
                    f"{mode}_iso_materialize",
                    memory_max=args.memory_max,
                )
                materialize_s = iso_res["materialize_s"]
                event_parquet_mb = iso_res["event_parquet_mb"]

                ing_res = run_isolated_worker(
                    "ingest",
                    {
                        "config_path": str(mat_cfg_path),
                        "index_dir": str(index_dir),
                        "entity_table": entity_table,
                        "table_suffix": args.table_suffix,
                    },
                    jobs_dir,
                    f"{mode}_ingest",
                    memory_max=args.memory_max,
                )
                ingest_s = ing_res["ingest_s"]
                index_size_mb = ing_res["index_size_mb"]

            total_build_s = round(materialize_s + ingest_s + build_versions_s, 4)
            total_ssd_mb = round(index_size_mb + event_parquet_mb, 3)
            mode_entry["iso_history"] = iso_res
            mode_entry["ingest"] = ing_res
            mode_entry["build"] = {
                "mode": mode,
                "materialize_s": round(materialize_s, 4),
                "ingest_s": round(ingest_s, 4),
                "build_versions_s": round(build_versions_s, 4),
                "total_build_s": total_build_s,
                "base_parquet_mb": base_parquet_mb,
                "audit_parquet_mb": audit_parquet_mb,
                "event_parquet_mb": event_parquet_mb,
                "versions_sidecar_mb": versions_sidecar_mb,
                "index_size_mb": index_size_mb,
                "total_ssd_mb": total_ssd_mb,
                "total_with_inputs_mb": round(base_parquet_mb + audit_parquet_mb + total_ssd_mb, 3),
                "peak_rss_mb": max(
                    float(ing_res.get("peak_rss_mb", 0.0)),
                    float(iso_res.get("peak_rss_mb", 0.0)) if iso_res else 0.0,
                ),
                "node_counts": ing_res.get("node_counts"),
                "has_event_table": ing_res.get("has_event_table"),
                "col_stats_present": ing_res.get("col_stats_present"),
            }
            built_indexes[mode] = index_dir
        except Exception as exc:
            mode_entry["build"] = {"error": str(exc)}
            print(f"[bench][{mode}] Build FAILED: {exc}", file=sys.stderr, flush=True)
            continue

        # Phase 2A: Warm Sampling
        print(f"[bench][{mode}] Phase 2A: Warm sampling...", flush=True)
        try:
            mode_entry["sampling"] = run_isolated_worker(
                "sample",
                {
                    "mode": mode,
                    "index_dir": str(index_dir),
                    "entity_table": entity_table,
                    "fact_table": fact_table,
                    "table_suffix": args.table_suffix,
                    "batch_size": args.batch_size,
                    "sample_batches": args.sample_batches,
                    "timestamp_unit": workload["timestamp_unit"],
                    "sampling_seeds_path": workload["sampling_seeds_path"],
                    "seed_node_ids_cache": str(seed_cache_path),
                    "seed": args.seed,
                    "num_threads": args.num_threads,
                    "cold": False,
                },
                jobs_dir,
                f"{mode}_warm_sample",
                memory_max=args.memory_max,
            )
        except Exception as exc:
            mode_entry["sampling"] = {"error": str(exc)}
            print(f"[bench][{mode}] Warm sampling FAILED: {exc}", file=sys.stderr, flush=True)

        # Phase 2B: Cold NVMe Sampling (evict page cache + MemoryMax cgroup)
        if args.cold_sampling:
            print(f"[bench][{mode}] Phase 2B: Cold NVMe sampling (evicting page cache)...", flush=True)
            try:
                evict_page_cache([index_dir])
                mode_entry["cold_sampling"] = run_isolated_worker(
                    "sample",
                    {
                        "mode": mode,
                        "index_dir": str(index_dir),
                        "entity_table": entity_table,
                        "fact_table": fact_table,
                        "table_suffix": args.table_suffix,
                        "batch_size": args.batch_size,
                        "sample_batches": args.sample_batches,
                        "timestamp_unit": workload["timestamp_unit"],
                        "sampling_seeds_path": workload["sampling_seeds_path"],
                        "seed_node_ids_cache": str(seed_cache_path),
                        "seed": args.seed,
                        "num_threads": args.num_threads,
                        "cold": True,
                    },
                    jobs_dir,
                    f"{mode}_cold_sample",
                    memory_max=args.memory_max,
                )
            except Exception as exc:
                mode_entry["cold_sampling"] = {"error": str(exc)}
                print(f"[bench][{mode}] Cold sampling FAILED: {exc}", file=sys.stderr, flush=True)

        # Phase 3: TT-gen + TT-ingest
        if not args.skip_ttgen:
            print(f"[bench][{mode}] Phase 3: TT-gen + TT-ingest...", flush=True)
            tt_id = f"bench_tt_{mode}"
            runtime_manifest_path = mode_dir / "runtime_manifest.json"
            tt_ready = False
            try:
                tt_res = run_isolated_worker(
                    "ttgen",
                    {
                        "mode": mode,
                        "index_dir": str(index_dir),
                        "tt_id": tt_id,
                        "entity_table": entity_table,
                        "entity_pk": workload["entity_pk"],
                        "fact_table": fact_table,
                        "fact_fk_col": fact_fk_col,
                        "timestamp_unit": workload["timestamp_unit"],
                        "ttgen": workload["ttgen"],
                    },
                    jobs_dir,
                    f"{mode}_ttgen",
                    memory_max=args.memory_max,
                )
                ing_tt = run_isolated_worker(
                    "ttingest",
                    {
                        "index_dir": str(index_dir),
                        "staging_dir": tt_res["staging_dir"],
                        "tt_id": tt_id,
                        "runtime_manifest_path": str(runtime_manifest_path),
                    },
                    jobs_dir,
                    f"{mode}_ttingest",
                    memory_max=args.memory_max,
                )
                tt_res["tt_ingest_s"] = ing_tt["tt_ingest_s"]
                tt_res["stage_counts"] = ing_tt["stage_counts"]
                mode_entry["ttgen"] = tt_res
                tt_ready = True
            except Exception as exc:
                mode_entry["ttgen"] = {"error": str(exc)}
                print(f"[bench][{mode}] TT-gen FAILED: {exc}", file=sys.stderr, flush=True)

            # Phase 4: PyTorch GNN Training Loop
            if tt_ready and not args.skip_train:
                print(f"[bench][{mode}] Phase 4: PyTorch GNN training ({args.device})...", flush=True)
                try:
                    mode_entry["training"] = run_isolated_worker(
                        "train",
                        {
                            "mode": mode,
                            "index_dir": str(index_dir),
                            "runtime_manifest_path": str(runtime_manifest_path),
                            "entity_table": entity_table,
                            "fact_table": fact_table,
                            "table_suffix": args.table_suffix,
                            "batch_size": args.batch_size,
                            "train_steps": args.train_steps,
                            "device": args.device,
                            "seed": args.seed,
                            "num_threads": args.num_threads,
                        },
                        jobs_dir,
                        f"{mode}_train",
                        memory_max=args.memory_max,
                    )
                except Exception as exc:
                    mode_entry["training"] = {"error": str(exc)}
                    print(f"[bench][{mode}] Training FAILED: {exc}", file=sys.stderr, flush=True)

    # Phase 5: Point-in-Time Correctness Oracle
    if args.skip_oracle:
        results["oracle"] = {"skipped": True, "reason": "--skip-oracle set"}
    elif "versions" in built_indexes and "event_table_ff" in built_indexes:
        print("[bench] Phase 5: Point-in-time correctness oracle (event_table_ff vs versions)...", flush=True)
        try:
            results["oracle"] = run_isolated_worker(
                "oracle",
                {
                    "versions_index_dir": str(built_indexes["versions"]),
                    "event_ff_index_dir": str(built_indexes["event_table_ff"]),
                    "entity_table": entity_table,
                    "table_suffix": args.table_suffix,
                    "timestamp_unit": workload["timestamp_unit"],
                    "oracle_pairs_path": workload["oracle_pairs_path"],
                    "mutated_columns": workload["mutated_columns"],
                    "num_threads": args.num_threads,
                },
                jobs_dir,
                "oracle",
            )
        except Exception as exc:
            results["oracle"] = {"error": str(exc)}
            print(f"[bench] Oracle FAILED: {exc}", file=sys.stderr, flush=True)
    else:
        results["oracle"] = {
            "skipped": True,
            "reason": "Both 'versions' and 'event_table_ff' must be built to run the oracle check.",
        }

    # Phase 6: Speed-of-Light (SoL) comparison
    try:
        hw = (
            json.loads(Path(args.hw_profile).read_text(encoding="utf-8"))
            if args.hw_profile
            else sol_model.default_hw_profile()
        )
        sol_workload = _build_sol_workload_dict(
            config=config,
            history=history,
            entity_table=entity_table,
            fact_table=fact_table,
            results=results,
            workload_meta=workload_meta,
            batch_size=args.batch_size,
            memory_max=args.memory_max,
        )
        sol = sol_model.compute_sol(hw, sol_workload)
        comp = sol_model.compare_measured_vs_sol(results, sol)
        results["sol_analysis"] = {"sol": sol, "comparison": comp}
    except Exception as exc:
        results["sol_analysis"] = {"error": str(exc)}

    md_summary = render_markdown_summary(results)
    results["markdown_summary"] = md_summary

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    md_path = output_json_path.with_suffix(".md")
    md_path.write_text(md_summary, encoding="utf-8")

    print("\n" + md_summary, flush=True)
    print(f"\n[bench] Wrote JSON results to {output_json_path}", flush=True)
    print(f"[bench] Wrote Markdown report to {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
