#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""First-principles Speed-of-Light (SoL) analytical performance model for DiskGraph history.

Models hardware lower bounds across four designs:
  - `versions`          : current F1 full-row sidecar (`build_versions`)
  - `versions_f3_delta` : theoretical F3 column-delta sidecar (reference ceiling)
  - `event_table_ff`    : forward-filled materialized event table
  - `event_table_sparse`: sparse materialized event table

Computes analytical bounds for:
  1. Storage SoL (bytes & MiB on SSD)
  2. History Build SoL (seconds, decomposed into NVMe I/O, DRAM BW, 1-thread CPU, multi-thread CPU)
  3. Cold NVMe Sampling SoL (batches/s and p50 ms under a RAM / page-cache budget)

Also provides `compare_measured_vs_sol(measured, sol)` returning `% of SoL` efficiency
tables in both JSON and Markdown.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

MIB = 1024.0 * 1024.0
GIB = 1024.0 * 1024.0 * 1024.0
GB = 1e9

# Structural byte-cost constants matching DiskGraph on-disk layouts
CSR_EDGE_ENTRY_BYTES = 16  # 8B dst node_id + 8B temporal edge timestamp
CSR_NODE_OFFSET_BYTES = 16  # node directory entry + row offset pointer
VERSION_HDR_BYTES = 16  # 8B tick + 8B payload offset in versions sidecar
VERSION_DIR_PER_NODE_BYTES = 16  # per-node version range header
F3_DELTA_CELL_HDR_BYTES = 12  # 8B tick + 2B col_id + 2B len
PROCESS_RAM_OVERHEAD_BYTES = 160 * 1024 * 1024  # Python + PyArrow + runtime baseline

# Conservative single-core CPU throughput ceilings (GB/s of logical row/change processing)
# used to distinguish single-threaded CPU bottlenecks from multi-threaded / NVMe bounds.
CPU_1T_DECODE_ENCODE_GBPS = 0.25  # ~250 MB/s per core for Parquet/RowPack fold+encode
CPU_1T_PARQUET_PARSE_GBPS = 0.45  # ~450 MB/s per core for Snappy Parquet scan
WARM_NODE_LOOKUP_US = 0.35  # ~350 ns/node warm in-RAM sampling+feature assembly floor


def default_hw_profile() -> dict[str, Any]:
    """Return a sensible generic NVMe workstation/cloud hardware profile."""
    return {
        "name": "generic_nvme_default",
        "seq_read_gbps": 6.0,
        "seq_write_gbps": 4.0,
        "rand4k_iops_16t": 200_000,
        "mem_bw_gbps": 64.0,
        "cpu_cores": max(1, os.cpu_count() or 8),
    }


def _safe_div(num: float, den: float) -> float:
    return (num / den) if den > 0 else 0.0


def _pct_lower_is_better(sol_val: float, measured_val: float | None) -> float | None:
    if measured_val is None or measured_val <= 0 or sol_val <= 0:
        return None
    return round(100.0 * sol_val / measured_val, 2)


def _pct_higher_is_better(sol_val: float, measured_val: float | None) -> float | None:
    if measured_val is None or measured_val <= 0 or sol_val <= 0:
        return None
    return round(100.0 * measured_val / sol_val, 2)


def _storage_sol(workload: dict[str, Any]) -> dict[str, Any]:
    n = float(workload["n_entities"])
    total_rows = float(workload.get("total_rows", n))
    m_changes = float(workload["avg_mutations"])
    m_ticks = float(workload.get("distinct_ticks_per_entity", m_changes))
    r_full = float(workload.get("avg_full_row_bytes", 180.0))
    r_mut = float(workload.get("avg_mut_row_bytes", max(24.0, r_full * float(workload.get("col_frac", 0.25)) + 16.0)))
    r_cell = float(workload.get("avg_single_cell_bytes", 24.0))
    r_mut_payload = max(0.0, r_mut - 16.0)  # portion dropped from base entity table (pk+ts stay)

    # Estimate base index bytes if not explicitly supplied from a measured baseline build.
    if workload.get("base_index_bytes") and float(workload["base_index_bytes"]) > 0:
        base_index_bytes = float(workload["base_index_bytes"])
    else:
        fact_rows = max(0.0, total_rows - n)
        # Entities: RowPack + dir + PK hash index (~24B); facts: ~72B row + 2x CSR edges (fwd+rev)
        base_index_bytes = (
            n * (r_full + CSR_NODE_OFFSET_BYTES + 24.0)
            + fact_rows * (72.0 + CSR_NODE_OFFSET_BYTES + 2.0 * CSR_EDGE_ENTRY_BYTES)
        )

    # 1) baseline
    baseline_bytes = base_index_bytes

    # 2) versions (current F1 full-row sidecar)
    versions_sidecar_bytes = n * VERSION_DIR_PER_NODE_BYTES + n * m_ticks * (r_full + VERSION_HDR_BYTES)
    versions_total_bytes = base_index_bytes + versions_sidecar_bytes

    # 3) versions_f3_delta (theoretical column-delta sidecar)
    f3_sidecar_bytes = n * VERSION_DIR_PER_NODE_BYTES + n * m_changes * (r_cell + F3_DELTA_CELL_HDR_BYTES)
    f3_total_bytes = base_index_bytes + f3_sidecar_bytes

    # 4) event_table_ff: base drops mutated cols; event table holds (1 + m_ticks) rows per entity
    base_after_drop = max(0.0, base_index_bytes - n * r_mut_payload)
    ff_event_rows = n * (1.0 + m_ticks)
    ff_event_index_bytes = ff_event_rows * (CSR_EDGE_ENTRY_BYTES + CSR_NODE_OFFSET_BYTES + r_mut)
    ff_total_bytes = base_after_drop + ff_event_index_bytes

    # 5) event_table_sparse: v0 full mutated-col row + sparse delta rows per tick/change
    sp_v0_bytes = n * (CSR_EDGE_ENTRY_BYTES + CSR_NODE_OFFSET_BYTES + r_mut)
    sp_delta_bytes = n * m_ticks * (CSR_EDGE_ENTRY_BYTES + CSR_NODE_OFFSET_BYTES + r_cell + 16.0)
    sp_event_index_bytes = sp_v0_bytes + sp_delta_bytes
    sp_total_bytes = base_after_drop + sp_event_index_bytes

    def _entry(total_b: float, hist_b: float) -> dict[str, Any]:
        return {
            "total_index_bytes": int(round(total_b)),
            "total_index_mb": round(total_b / MIB, 3),
            "history_delta_bytes": int(round(hist_b)),
            "history_delta_mb": round(hist_b / MIB, 3),
            "amplification_vs_baseline": round(_safe_div(total_b, baseline_bytes), 3) if baseline_bytes > 0 else 1.0,
        }

    return {
        "baseline": _entry(baseline_bytes, 0.0),
        "versions": _entry(versions_total_bytes, versions_sidecar_bytes),
        "versions_f3_delta": _entry(f3_total_bytes, f3_sidecar_bytes),
        "event_table_ff": _entry(ff_total_bytes, ff_total_bytes - baseline_bytes),
        "event_table_sparse": _entry(sp_total_bytes, sp_total_bytes - baseline_bytes),
    }


def _build_sol(hw: dict[str, Any], workload: dict[str, Any], storage: dict[str, Any]) -> dict[str, Any]:
    seq_r_bps = float(hw["seq_read_gbps"]) * GB
    seq_w_bps = float(hw["seq_write_gbps"]) * GB
    mem_bps = float(hw["mem_bw_gbps"]) * GB
    cores = max(1, int(hw["cpu_cores"]))

    n = float(workload["n_entities"])
    m_changes = float(workload["avg_mutations"])
    m_ticks = float(workload.get("distinct_ticks_per_entity", m_changes))
    col_frac = float(workload.get("col_frac", 0.25))
    r_full = float(workload.get("avg_full_row_bytes", 180.0))
    r_mut = float(workload.get("avg_mut_row_bytes", max(24.0, r_full * col_frac + 16.0)))
    r_cell = float(workload.get("avg_single_cell_bytes", 24.0))

    audit_pq_b = float(workload.get("audit_parquet_bytes", max(1.0, n * m_changes * 48.0)))
    base_pq_b = float(workload.get("base_parquet_bytes", max(1.0, n * r_full * 0.6)))
    # Uncompressed logical audit bytes (~2.5x snappy parquet)
    audit_logical_b = max(audit_pq_b * 2.5, n * m_changes * 56.0)

    def _calc(
        audit_read_b: float,
        base_read_b: float,
        spill_bytes: float,
        output_write_b: float,
        cpu_work_bytes: float,
    ) -> dict[str, Any]:
        nvme_read_s = _safe_div(audit_read_b + base_read_b + spill_bytes, seq_r_bps)
        nvme_write_s = _safe_div(spill_bytes + output_write_b, seq_w_bps)
        nvme_io_s = nvme_read_s + nvme_write_s
        # Zero-spill theoretical lower bound (infinite RAM)
        nvme_zero_spill_s = _safe_div(audit_read_b + base_read_b, seq_r_bps) + _safe_div(output_write_b, seq_w_bps)
        mem_s = _safe_div(2.0 * (audit_logical_b + base_read_b + output_write_b), mem_bps)
        cpu_1t_s = (
            _safe_div(audit_pq_b, CPU_1T_PARQUET_PARSE_GBPS * GB)
            + _safe_div(cpu_work_bytes, CPU_1T_DECODE_ENCODE_GBPS * GB)
        )
        cpu_mt_s = cpu_1t_s / cores

        sol_mt_s = max(nvme_io_s, mem_s, cpu_mt_s)
        sol_1t_s = max(nvme_io_s, mem_s, cpu_1t_s)
        bottleneck_mt = (
            "nvme_io" if sol_mt_s == nvme_io_s else ("mem_bw" if sol_mt_s == mem_s else "cpu_mt")
        )
        return {
            "sol_mt_s": round(sol_mt_s, 4),
            "sol_1t_s": round(sol_1t_s, 4),
            "nvme_io_s": round(nvme_io_s, 4),
            "nvme_zero_spill_s": round(nvme_zero_spill_s, 4),
            "mem_bw_s": round(mem_s, 4),
            "cpu_1t_s": round(cpu_1t_s, 4),
            "cpu_mt_s": round(cpu_mt_s, 4),
            "bottleneck_mt": bottleneck_mt,
            "bytes": {
                "audit_read_mb": round(audit_read_b / MIB, 3),
                "base_proj_read_mb": round(base_read_b / MIB, 3),
                "spill_each_way_mb": round(spill_bytes / MIB, 3),
                "output_write_mb": round(output_write_b / MIB, 3),
            },
        }

    # 1) versions (F1 full-row sidecar): reads audit + base entity rows + writes full-row sidecar
    ver_out_b = float(storage["versions"]["history_delta_bytes"])
    ver_base_read_b = n * r_full
    ver_cpu_work = audit_logical_b + n * (1.0 + m_ticks) * r_full
    ver_build = _calc(
        audit_read_b=audit_pq_b,
        base_read_b=ver_base_read_b,
        spill_bytes=0.0,  # in-memory fold today; spill_bytes=0 is its pure SoL lower bound
        output_write_b=ver_out_b,
        cpu_work_bytes=ver_cpu_work,
    )

    # 2) versions_f3_delta (theoretical column-delta sidecar)
    f3_out_b = float(storage["versions_f3_delta"]["history_delta_bytes"])
    f3_base_read_b = n * r_mut
    f3_cpu_work = audit_logical_b + n * m_changes * r_cell
    f3_build = _calc(
        audit_read_b=audit_pq_b,
        base_read_b=f3_base_read_b,
        spill_bytes=0.0,
        output_write_b=f3_out_b,
        cpu_work_bytes=f3_cpu_work,
    )

    # 3) event_table_ff: reads audit + projected base cols, external hash-partition spill, writes event Parquet
    base_proj_b = base_pq_b * min(1.0, max(0.10, col_frac + 0.12))
    ff_parquet_out_b = max(1.0, n * (1.0 + m_ticks) * r_mut * 0.45)
    ff_spill_b = audit_logical_b + n * r_mut
    ff_cpu_work = audit_logical_b + n * (1.0 + m_ticks) * r_mut
    ff_build = _calc(
        audit_read_b=audit_pq_b,
        base_read_b=base_proj_b,
        spill_bytes=ff_spill_b,
        output_write_b=ff_parquet_out_b,
        cpu_work_bytes=ff_cpu_work,
    )

    # 4) event_table_sparse: same audit + base proj + spill, smaller sparse output Parquet
    sp_parquet_out_b = max(1.0, (n * r_mut + n * m_ticks * (r_cell + 16.0)) * 0.45)
    sp_spill_b = audit_logical_b + n * r_mut
    sp_cpu_work = audit_logical_b + n * r_mut + n * m_ticks * (r_cell + 16.0)
    sp_build = _calc(
        audit_read_b=audit_pq_b,
        base_read_b=base_proj_b,
        spill_bytes=sp_spill_b,
        output_write_b=sp_parquet_out_b,
        cpu_work_bytes=sp_cpu_work,
    )

    return {
        "versions": ver_build,
        "versions_f3_delta": f3_build,
        "event_table_ff": ff_build,
        "event_table_sparse": sp_build,
    }


def _cold_sampling_sol(hw: dict[str, Any], workload: dict[str, Any], storage: dict[str, Any]) -> dict[str, Any]:
    iops = float(hw["rand4k_iops_16t"])
    cores = max(1, int(hw["cpu_cores"]))
    batch_size = float(workload.get("batch_size", 256))
    fanout = float(workload.get("fanout", 1))
    hops = int(workload.get("hops", 2))
    ram_cap_gb = float(workload.get("ram_cap_gb", 2.0))
    unmut_frac = float(workload.get("unmutated_frac", 0.15))
    mut_frac = max(0.0, min(1.0, 1.0 - unmut_frac))

    # Effective Linux page cache available under ram_cap_gb
    effective_cache_b = max(0.0, ram_cap_gb * GIB - PROCESS_RAM_OVERHEAD_BYTES)

    # Base hop lookups per seed (entity row + optional fact hop)
    fact_hop_lookups = (1.0 + fanout) if hops >= 2 else 0.0

    def _mode_sampling(index_bytes: float, extra_lookups_per_seed: float) -> dict[str, Any]:
        hit_ratio = min(1.0, _safe_div(effective_cache_b, max(1.0, index_bytes)))
        miss_ratio = 1.0 - hit_ratio
        lookups_per_seed = 1.0 + fact_hop_lookups + extra_lookups_per_seed
        lookups_per_batch = batch_size * lookups_per_seed
        expected_faults_per_batch = lookups_per_batch * miss_ratio

        io_batch_s = _safe_div(expected_faults_per_batch, iops)
        # Warm CPU assembly floor parallelized across available cores (bounded by batch overhead)
        cpu_batch_s = (lookups_per_batch * WARM_NODE_LOOKUP_US * 1e-6) / min(cores, 16) + 0.00015
        cold_p50_ms = max(io_batch_s, cpu_batch_s) * 1000.0
        cold_bps = _safe_div(1000.0, cold_p50_ms)

        warm_p50_ms = cpu_batch_s * 1000.0
        warm_bps = _safe_div(1000.0, warm_p50_ms)
        return {
            "cache_hit_ratio": round(hit_ratio, 4),
            "lookups_per_seed": round(lookups_per_seed, 3),
            "expected_4k_faults_per_batch": round(expected_faults_per_batch, 2),
            "cold_sol_p50_ms": round(cold_p50_ms, 3),
            "cold_sol_batches_per_s": round(cold_bps, 2),
            "warm_sol_p50_ms": round(warm_p50_ms, 3),
            "warm_sol_batches_per_s": round(warm_bps, 2),
            "io_bound_cold": io_batch_s >= cpu_batch_s,
        }

    return {
        "baseline": _mode_sampling(
            storage["baseline"]["total_index_bytes"],
            extra_lookups_per_seed=0.0,
        ),
        # versions: 0 extra faults on unmutated nodes, +1 random fault on mutated nodes
        "versions": _mode_sampling(
            storage["versions"]["total_index_bytes"],
            extra_lookups_per_seed=1.0 * mut_frac,
        ),
        # versions_f3_delta: same fault pattern, smaller working set -> higher cache hit ratio
        "versions_f3_delta": _mode_sampling(
            storage["versions_f3_delta"]["total_index_bytes"],
            extra_lookups_per_seed=1.0 * mut_frac,
        ),
        # event_table_ff: every seed traverses extra reverse CSR edge + 1 event RowPack row
        "event_table_ff": _mode_sampling(
            storage["event_table_ff"]["total_index_bytes"],
            extra_lookups_per_seed=1.0 + max(1.0, fanout),
        ),
        # event_table_sparse: extra reverse CSR edge + fanout sparse event rows (typically f=4)
        "event_table_sparse": _mode_sampling(
            storage["event_table_sparse"]["total_index_bytes"],
            extra_lookups_per_seed=1.0 + max(1.0, fanout),
        ),
    }


def compute_sol(hw: dict[str, Any], workload: dict[str, Any]) -> dict[str, Any]:
    """Compute complete Speed-of-Light analytical bounds for Storage, Build, and Cold Sampling."""
    hw_merged = {**default_hw_profile(), **(hw or {})}
    storage = _storage_sol(workload)
    build = _build_sol(hw_merged, workload, storage)
    sampling = _cold_sampling_sol(hw_merged, workload, storage)
    return {
        "hw_profile": hw_merged,
        "workload_summary": {
            "n_entities": workload.get("n_entities"),
            "avg_mutations": workload.get("avg_mutations"),
            "distinct_ticks_per_entity": workload.get("distinct_ticks_per_entity"),
            "col_frac": workload.get("col_frac"),
            "batch_size": workload.get("batch_size", 256),
            "fanout": workload.get("fanout", 1),
            "hops": workload.get("hops", 2),
            "ram_cap_gb": workload.get("ram_cap_gb", 2.0),
        },
        "storage_sol": storage,
        "build_sol": build,
        "sampling_sol": sampling,
    }


def compare_measured_vs_sol(measured: dict[str, Any], sol: dict[str, Any]) -> dict[str, Any]:
    """Compare measured benchmark results against analytical SoL bounds.

    Returns structured per-mode `% of SoL` metrics plus a Markdown comparison table.
    `measured` can be either the full results dict from `bench_history.py` (with `"modes"`)
    or a direct `{mode: {...}}` dict.
    """
    modes_data = measured.get("modes", measured)
    rows: dict[str, dict[str, Any]] = {}

    for mode in ("baseline", "versions", "event_table_ff", "event_table_sparse"):
        if mode not in modes_data:
            continue
        m_entry = modes_data[mode] or {}
        b = m_entry.get("build") or {}
        iso = m_entry.get("iso_history") or {}
        cold = m_entry.get("cold_sampling") or m_entry.get("sampling") or {}

        st_sol = (sol.get("storage_sol") or {}).get(mode) or {}
        bd_sol = (sol.get("build_sol") or {}).get(mode) or {}
        sp_sol = (sol.get("sampling_sol") or {}).get(mode) or {}

        meas_index_mb = b.get("index_size_mb")
        meas_hist_s = iso.get("wall_s")
        if meas_hist_s is None:
            meas_hist_s = b.get("build_versions_s") if mode == "versions" else b.get("materialize_s")
        meas_cold_bps = cold.get("temporal_f1_batches_per_s")
        meas_cold_p50 = cold.get("temporal_f1_p50_ms")

        sol_index_mb = st_sol.get("total_index_mb")
        sol_build_mt_s = bd_sol.get("sol_mt_s")
        sol_build_1t_s = bd_sol.get("sol_1t_s")
        sol_cold_bps = sp_sol.get("cold_sol_batches_per_s")
        sol_cold_p50 = sp_sol.get("cold_sol_p50_ms")

        rows[mode] = {
            "storage_measured_mb": meas_index_mb,
            "storage_sol_mb": sol_index_mb,
            "storage_pct_of_sol": _pct_lower_is_better(sol_index_mb or 0.0, meas_index_mb),
            "history_build_measured_s": meas_hist_s,
            "history_build_sol_mt_s": sol_build_mt_s,
            "history_build_sol_1t_s": sol_build_1t_s,
            "history_build_pct_of_sol_mt": _pct_lower_is_better(sol_build_mt_s or 0.0, meas_hist_s),
            "history_build_pct_of_sol_1t": _pct_lower_is_better(sol_build_1t_s or 0.0, meas_hist_s),
            "cold_sample_measured_bps": meas_cold_bps,
            "cold_sample_sol_bps": sol_cold_bps,
            "cold_sample_pct_of_sol": _pct_higher_is_better(sol_cold_bps or 0.0, meas_cold_bps),
            "cold_sample_measured_p50_ms": meas_cold_p50,
            "cold_sample_sol_p50_ms": sol_cold_p50,
            "sol_cache_hit_ratio": sp_sol.get("cache_hit_ratio"),
            "sol_expected_4k_faults_per_batch": sp_sol.get("expected_4k_faults_per_batch"),
        }

    # Include theoretical F3 delta reference row for optimization headroom visibility
    f3_st = (sol.get("storage_sol") or {}).get("versions_f3_delta") or {}
    f3_bd = (sol.get("build_sol") or {}).get("versions_f3_delta") or {}
    f3_sp = (sol.get("sampling_sol") or {}).get("versions_f3_delta") or {}

    def _f(v: Any, digits: int = 2, suffix: str = "") -> str:
        if v is None:
            return "N/A"
        if isinstance(v, (int, float)):
            return f"{v:,.{digits}f}{suffix}"
        return str(v)

    md_lines = [
        "## Speed-of-Light (SoL) Efficiency Comparison",
        "",
        (
            f"Hardware profile: `{sol['hw_profile'].get('name', 'custom')}` "
            f"({sol['hw_profile']['seq_read_gbps']} GB/s read, "
            f"{sol['hw_profile']['seq_write_gbps']} GB/s write, "
            f"{sol['hw_profile']['rand4k_iops_16t']:,} 4KB IOPS, "
            f"{sol['hw_profile']['cpu_cores']} cores, "
            f"RAM cap={sol['workload_summary']['ram_cap_gb']} GiB)"
        ),
        "",
        (
            "| Mode | Index Meas / SoL (MB) | Storage % SoL | "
            "Hist Build Meas / SoL-MT (s) | Build % SoL (MT / 1T) | "
            "Cold Sample Meas / SoL (b/s) | Cold % SoL | Cache Hit (est) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for mode, r in rows.items():
        st_pair = f"{_f(r['storage_measured_mb'])} / {_f(r['storage_sol_mb'])}"
        bd_pair = f"{_f(r['history_build_measured_s'], 3)} / {_f(r['history_build_sol_mt_s'], 3)}"
        bd_pct = (
            f"{_f(r['history_build_pct_of_sol_mt'], 1, '%')} / "
            f"{_f(r['history_build_pct_of_sol_1t'], 1, '%')}"
        )
        sp_pair = f"{_f(r['cold_sample_measured_bps'], 1)} / {_f(r['cold_sample_sol_bps'], 1)}"
        hit_str = f"{(r['sol_cache_hit_ratio'] or 0.0) * 100:.1f}%"
        md_lines.append(
            f"| `{mode}` | {st_pair} | {_f(r['storage_pct_of_sol'], 1, '%')} | "
            f"{bd_pair} | {bd_pct} | {sp_pair} | {_f(r['cold_sample_pct_of_sol'], 1, '%')} | {hit_str} |"
        )

    md_lines.append(
        f"| `versions_f3_delta` *(theoretical)* | — / {_f(f3_st.get('total_index_mb'))} | — | "
        f"— / {_f(f3_bd.get('sol_mt_s'), 3)} | — | — / {_f(f3_sp.get('cold_sol_batches_per_s'), 1)} | — | "
        f"{(f3_sp.get('cache_hit_ratio') or 0.0) * 100:.1f}% |"
    )
    md_lines.append("")

    return {
        "rows": rows,
        "versions_f3_delta_reference": {
            "storage_sol": f3_st,
            "build_sol": f3_bd,
            "sampling_sol": f3_sp,
        },
        "markdown": "\n".join(md_lines),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="First-principles Speed-of-Light (SoL) calculator for DiskGraph history modes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--hw-profile", default=None, help="Path to hardware profile JSON.")
    parser.add_argument("--workload", required=True, help="Path to workload_meta.json (or custom workload stats JSON).")
    parser.add_argument("--measured", default=None, help="Optional benchmark results JSON to compute %% of SoL.")
    parser.add_argument("--ram-cap-gb", type=float, default=None, help="Override RAM cache cap (GiB) for cold sampling.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--output-json", default=None, help="Optional output JSON path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    hw = json.loads(Path(args.hw_profile).read_text(encoding="utf-8")) if args.hw_profile else default_hw_profile()
    wl = json.loads(Path(args.workload).read_text(encoding="utf-8"))

    # Normalize keys from gen_history_workload.py's workload_meta.json if present
    if "avg_mutations" not in wl and "avg_mutations_realized" in wl:
        wl["avg_mutations"] = wl["avg_mutations_realized"]
    if args.ram_cap_gb is not None:
        wl["ram_cap_gb"] = args.ram_cap_gb
    if args.batch_size is not None:
        wl["batch_size"] = args.batch_size

    sol = compute_sol(hw, wl)
    out: dict[str, Any] = {"sol": sol}
    if args.measured:
        meas = json.loads(Path(args.measured).read_text(encoding="utf-8"))
        comp = compare_measured_vs_sol(meas, sol)
        out["comparison"] = comp
        print(comp["markdown"])
    else:
        print(json.dumps(sol, indent=2))

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
