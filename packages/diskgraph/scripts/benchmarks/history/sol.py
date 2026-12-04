#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Analytical Speed-of-Light (SoL) calculator for DiskGraph history modes."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

MIB, GIB, GB = 1024.0**2, 1024.0**3, 1e9
CSR_E, CSR_N, VER_H, VER_D, F3_H = 16.0, 16.0, 16.0, 16.0, 12.0
PROC_RAM_B = 160 * 1024 * 1024
CPU_1T_FOLD, CPU_1T_PARSE, WARM_US = 0.25, 0.45, 0.35


def default_hw_profile() -> dict[str, Any]:
    return {"name": "generic_nvme_default", "seq_read_gbps": 6.0, "seq_write_gbps": 4.0,
            "rand4k_iops_16t": 200_000, "mem_bw_gbps": 64.0, "cpu_cores": max(1, os.cpu_count() or 8)}


def probe_hw_profile(probe_dir: Path | str | None = None, size_mb: int = 64) -> dict[str, Any]:
    """Optional quick probe of local sequential read/write GB/s and CPU count."""
    prof = {**default_hw_profile(), "name": "probed_local"}
    buf = os.urandom(1024 * 1024)
    fd, tmp = tempfile.mkstemp(prefix="dg_sol_probe_", dir=str(probe_dir) if probe_dir else None)
    try:
        t0 = time.perf_counter()
        for _ in range(size_mb): os.write(fd, buf)
        os.fsync(fd)
        dw = max(time.perf_counter() - t0, 1e-4)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.lseek(fd, 0, os.SEEK_SET)
        t1 = time.perf_counter()
        while os.read(fd, 1024 * 1024): pass
        dr = max(time.perf_counter() - t1, 1e-4)
        prof["seq_write_gbps"] = round(max(0.2, size_mb * MIB / dw / GB), 2)
        prof["seq_read_gbps"] = round(max(0.2, size_mb * MIB / dr / GB), 2)
    finally:
        os.close(fd); Path(tmp).unlink(missing_ok=True)
    return prof


_sd = lambda a, b: (a / b) if b > 0 else 0.0
_pl = lambda s, m: round(100.0 * s / m, 1) if (m and m > 0 and s > 0) else None
_ph = lambda s, m: round(100.0 * m / s, 1) if (m and m > 0 and s > 0) else None


def _storage_sol(wl: dict[str, Any]) -> dict[str, Any]:
    n, tot, mc = float(wl["n_entities"]), float(wl.get("total_rows", wl["n_entities"])), float(wl["avg_mutations"])
    mt = float(wl.get("distinct_ticks_per_entity", mc))
    rf = float(wl.get("avg_full_row_bytes", 180.0))
    rm = float(wl.get("avg_mut_row_bytes", max(24.0, rf * float(wl.get("col_frac", 0.25)) + 16.0)))
    rc = float(wl.get("avg_single_cell_bytes", 24.0))
    base = float(wl["base_index_bytes"]) if (wl.get("base_index_bytes") and float(wl["base_index_bytes"]) > 0) else (
        n * (rf + CSR_N + 24.0) + max(0.0, tot - n) * (72.0 + CSR_N + 2.0 * CSR_E))
    vs, f3 = n * VER_D + n * mt * (rf + VER_H), n * VER_D + n * mc * (rc + F3_H)
    bdrop = max(0.0, base - n * max(0.0, rm - 16.0))
    ff = bdrop + n * (1.0 + mt) * (CSR_E + CSR_N + rm)
    sp = bdrop + n * (CSR_E + CSR_N + rm) + n * mt * (CSR_E + CSR_N + rc + 16.0)
    _e = lambda tb, hb: {"total_index_bytes": int(round(tb)), "total_index_mb": round(tb / MIB, 2), "history_delta_bytes": int(round(hb)), "history_delta_mb": round(hb / MIB, 2), "amp_vs_baseline": round(_sd(tb, base), 2) if base > 0 else 1.0}
    return {"baseline": _e(base, 0.0), "versions": _e(base + vs, vs), "versions_f3_delta": _e(base + f3, f3), "event_table_ff": _e(ff, ff - base), "event_table_sparse": _e(sp, sp - base)}


def _build_sol(hw: dict[str, Any], wl: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
    sr, sw, mbw, cores = hw["seq_read_gbps"] * GB, hw["seq_write_gbps"] * GB, hw["mem_bw_gbps"] * GB, max(1, int(hw["cpu_cores"]))
    n, mc, cf = float(wl["n_entities"]), float(wl["avg_mutations"]), float(wl.get("col_frac", 0.25))
    mt, rf = float(wl.get("distinct_ticks_per_entity", mc)), float(wl.get("avg_full_row_bytes", 180.0))
    rm, rc = float(wl.get("avg_mut_row_bytes", max(24.0, rf * cf + 16.0))), float(wl.get("avg_single_cell_bytes", 24.0))
    aud_pq = float(wl.get("audit_parquet_bytes", max(1.0, n * mc * 48.0)))
    base_pq = float(wl.get("base_parquet_bytes", max(1.0, n * rf * 0.6)))
    aud_log, base_proj = max(aud_pq * 2.5, n * mc * 56.0), base_pq * min(1.0, max(0.10, cf + 0.12))

    def _c(ar: float, br: float, spill: float, ow: float, cw: float) -> dict[str, Any]:
        nvme = _sd(ar + br + spill, sr) + _sd(spill + ow, sw)
        mem = _sd(2.0 * (aud_log + br + ow), mbw)
        c1 = _sd(aud_pq, CPU_1T_PARSE * GB) + _sd(cw, CPU_1T_FOLD * GB)
        cmt = c1 / cores
        smt, s1t = max(nvme, mem, cmt), max(nvme, mem, c1)
        return {"sol_mt_s": round(smt, 4), "sol_1t_s": round(s1t, 4), "nvme_io_s": round(nvme, 4), "mem_bw_s": round(mem, 4),
                "cpu_1t_s": round(c1, 4), "cpu_mt_s": round(cmt, 4), "bottleneck_mt": "nvme_io" if smt == nvme else ("mem_bw" if smt == mem else "cpu_mt")}

    return {
        "versions": _c(aud_pq, n * rf, 0.0, float(st["versions"]["history_delta_bytes"]), aud_log + n * (1.0 + mt) * rf),
        "versions_f3_delta": _c(aud_pq, n * rm, 0.0, float(st["versions_f3_delta"]["history_delta_bytes"]), aud_log + n * mc * rc),
        "event_table_ff": _c(aud_pq, base_proj, aud_log + n * rm, max(1.0, n * (1.0 + mt) * rm * 0.45), aud_log + n * (1.0 + mt) * rm),
        "event_table_sparse": _c(aud_pq, base_proj, aud_log + n * rm, max(1.0, (n * rm + n * mt * (rc + 16.0)) * 0.45), aud_log + n * rm + n * mt * (rc + 16.0)),
    }


def _cold_sampling_sol(hw: dict[str, Any], wl: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
    iops, cores = float(hw["rand4k_iops_16t"]), max(1, int(hw["cpu_cores"]))
    bs, fo, hops = float(wl.get("batch_size", 256)), float(wl.get("fanout", 1)), int(wl.get("hops", 2))
    cache = max(0.0, float(wl.get("ram_cap_gb", 2.0)) * GIB - PROC_RAM_B)
    mut_f = max(0.0, min(1.0, 1.0 - float(wl.get("unmutated_frac", 0.15))))
    flkp = (1.0 + fo) if hops >= 2 else 0.0

    def _m(idx_b: float, extra: float) -> dict[str, Any]:
        hit = min(1.0, _sd(cache, max(1.0, idx_b)))
        lkp = bs * (1.0 + flkp + extra); flt = lkp * (1.0 - hit)
        io_s, cpu_s = _sd(flt, iops), (lkp * WARM_US * 1e-6) / min(cores, 16) + 0.00015
        cms = max(io_s, cpu_s) * 1000.0
        return {"cache_hit_ratio": round(hit, 4), "expected_4k_faults_per_batch": round(flt, 1),
                "cold_sol_p50_ms": round(cms, 3), "cold_sol_batches_per_s": round(_sd(1000.0, cms), 2),
                "warm_sol_p50_ms": round(cpu_s * 1000.0, 3), "warm_sol_batches_per_s": round(_sd(1000.0, cpu_s * 1000.0), 2)}

    return {m: _m(st[m]["total_index_bytes"], ex) for m, ex in (
        ("baseline", 0.0), ("versions", mut_f), ("versions_f3_delta", mut_f), ("event_table_ff", 1.0 + max(1.0, fo)), ("event_table_sparse", 1.0 + max(1.0, fo)))}


def compute_sol(hw: dict[str, Any] | None, workload: dict[str, Any]) -> dict[str, Any]:
    hw_m = {**default_hw_profile(), **(hw or {})}
    st = _storage_sol(workload)
    return {"hw_profile": hw_m, "workload_summary": {k: workload.get(k) for k in ("n_entities", "avg_mutations", "distinct_ticks_per_entity", "col_frac", "batch_size", "ram_cap_gb")},
            "storage_sol": st, "build_sol": _build_sol(hw_m, workload, st), "sampling_sol": _cold_sampling_sol(hw_m, workload, st)}


def compare_measured_vs_sol(measured: dict[str, Any], sol: dict[str, Any]) -> dict[str, Any]:
    mdata, rows = measured.get("modes", measured), {}
    for mode in ("baseline", "versions", "event_table_ff", "event_table_sparse"):
        if mode not in mdata: continue
        me = mdata[mode] or {}
        b, iso, cold = me.get("build") or {}, me.get("iso_history") or {}, me.get("cold_sampling") or me.get("sampling") or {}
        st, bd, sp = sol["storage_sol"][mode], sol["build_sol"].get(mode, {}), sol["sampling_sol"][mode]
        m_idx = b.get("index_ssd_mb") if b.get("index_ssd_mb") is not None else b.get("index_size_mb")
        m_hs = iso.get("wall_s") if iso.get("wall_s") is not None else (b.get("build_versions_s") if mode == "versions" else b.get("materialize_s"))
        m_bps = cold.get("temporal_f1_batches_per_s")
        rows[mode] = {"storage_measured_mb": m_idx, "storage_sol_mb": st["total_index_mb"], "storage_pct_of_sol": _pl(st["total_index_mb"], m_idx),
                      "build_measured_s": m_hs, "build_sol_mt_s": bd.get("sol_mt_s"), "build_sol_1t_s": bd.get("sol_1t_s"),
                      "build_pct_mt": _pl(bd.get("sol_mt_s", 0.0), m_hs), "build_pct_1t": _pl(bd.get("sol_1t_s", 0.0), m_hs),
                      "cold_measured_bps": m_bps, "cold_sol_bps": sp["cold_sol_batches_per_s"], "cold_pct_of_sol": _ph(sp["cold_sol_batches_per_s"], m_bps), "cache_hit_ratio": sp["cache_hit_ratio"]}
    _f = lambda v, d=2, s="": "N/A" if v is None else (f"{v:,.{d}f}{s}" if isinstance(v, (int, float)) else str(v))
    hw = sol["hw_profile"]
    md = ["## Speed-of-Light (SoL) Efficiency", "",
          f"HW: `{hw['name']}` ({hw['seq_read_gbps']}R/{hw['seq_write_gbps']}W GB/s, {hw['rand4k_iops_16t']:,} IOPS, {hw['cpu_cores']}c, RAM cap={sol['workload_summary'].get('ram_cap_gb', 2.0)} GiB)", "",
          "| Mode | Index Meas/SoL (MB) | Storage %SoL | Hist Build Meas/SoL-MT (s) | Build %SoL (MT/1T) | Cold Sample Meas/SoL (b/s) | Cold %SoL | Hit Est |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, r in rows.items():
        md.append(f"| `{mode}` | {_f(r['storage_measured_mb'])} / {_f(r['storage_sol_mb'])} | {_f(r['storage_pct_of_sol'], 1, '%')} | {_f(r['build_measured_s'], 3)} / {_f(r['build_sol_mt_s'], 3)} | {_f(r['build_pct_mt'], 1, '%')} / {_f(r['build_pct_1t'], 1, '%')} | {_f(r['cold_measured_bps'], 1)} / {_f(r['cold_sol_bps'], 1)} | {_f(r['cold_pct_of_sol'], 1, '%')} | {r['cache_hit_ratio']*100:.1f}% |")
    f3s, f3b, f3p = sol["storage_sol"]["versions_f3_delta"], sol["build_sol"]["versions_f3_delta"], sol["sampling_sol"]["versions_f3_delta"]
    md.append(f"| `versions_f3_delta` *(ref)* | — / {_f(f3s['total_index_mb'])} | — | — / {_f(f3b['sol_mt_s'], 3)} | — | — / {_f(f3p['cold_sol_batches_per_s'], 1)} | — | {f3p['cache_hit_ratio']*100:.1f}% |")
    return {"rows": rows, "markdown": "\n".join(md) + "\n"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="DiskGraph history SoL calculator.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--workload", required=True); p.add_argument("--hw-profile", default=None); p.add_argument("--probe-hw", action="store_true")
    p.add_argument("--measured", default=None); p.add_argument("--ram-cap-gb", type=float, default=None); p.add_argument("--batch-size", type=int, default=None); p.add_argument("--output-json", default=None)
    args = p.parse_args(argv)
    hw = json.loads(Path(args.hw_profile).read_text(encoding="utf-8")) if args.hw_profile else (probe_hw_profile() if args.probe_hw else default_hw_profile())
    wl = json.loads(Path(args.workload).read_text(encoding="utf-8"))
    wl.setdefault("avg_mutations", wl.get("avg_mutations_realized", 5.0))
    if args.ram_cap_gb is not None: wl["ram_cap_gb"] = args.ram_cap_gb
    if args.batch_size is not None: wl["batch_size"] = args.batch_size
    s = compute_sol(hw, wl); out: dict[str, Any] = {"sol": s}
    if args.measured:
        out["comparison"] = compare_measured_vs_sol(json.loads(Path(args.measured).read_text(encoding="utf-8")), s)
        print(out["comparison"]["markdown"])
    else:
        print(json.dumps(s, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
