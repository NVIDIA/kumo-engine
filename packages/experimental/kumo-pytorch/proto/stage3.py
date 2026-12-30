# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage 3: T3, T5-T8 on a multi-GPU host, batches staged on the GPUs, H&M size M.

Run on the GPU host; ranks are ``torchrun --nproc-per-node=W`` with NCCL, each on GPU
``LOCAL_RANK`` (proto/bench_script.py with ``KUMO_BENCH_DEVICE=cuda``). The cluster file is
as for proto/stage2.py; ``{"kind": "subprocess"}`` for T3's colocated feeder.

    python proto/stage3.py --root ~/scratch/s3-m --size m --cluster sub.json --runs T3 --local
    python proto/stage3.py --root ~/scratch/s3-m --size m --cluster ec2.json --runs T8

Each line printed is one JSON summary: batches/s summed over ranks after staging (``load``)
and with a training step (``train``), mean GPU utilization, time to ready, and the feeders'
cores, host busy % and peak RSS during the training pass.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proto.bench import measure  # noqa: E402
from proto.gate import LOCAL  # noqa: E402
from proto.stage2 import runtime  # noqa: E402
from proto.workload import build  # noqa: E402

#: name: (workload, W, feeders, producers, channel), plan §3.1.
RUNS: Mapping[str, tuple[str, int, int, int, str]] = {
    "T3": ("gnn", 4, 1, 16, "shm"),
    "T5": ("gnn", 4, 2, 8, "flight"),
    "T6-flight": ("sequence", 4, 4, 8, "flight"),
    "T6-grpc": ("sequence", 4, 4, 8, "grpc"),
    "T7": ("gnn", 8, 4, 8, "flight"),
    "T8": ("sequence", 4, 2, 16, "tcp"),
}

#: Stage 3 passes: as stage 1-2 (batch size 256; sequence chunks of 8 batches).
PASSES: Mapping[str, Mapping[str, int]] = {
    "gnn": {"batch_size": 256},
    "sequence": {"batch_size": 256, "chunk_batches": 8},
}


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(result: Mapping[str, Any]) -> dict[str, Any]:
    """Sum rates over ranks; average GPU and decode figures; feeders as rank 0 saw them."""
    if "error" in result:
        return dict(result)
    records = result["records"]
    summary: dict[str, Any] = {
        "ranks": len(records),
        "ready_seconds": max(r["setup_seconds"] for r in records),
        "decode_ms_per_batch": _mean([r["decode_ms_per_batch"] for r in records]),
        "bytes_per_batch": _mean([r["bytes_per_batch"] for r in records]),
        "rank_peak_rss_gb": max(r["peak_rss_gb"] for r in records),
    }
    for name in ("load", "train"):
        passes = [r[name] for r in records]
        summary[name] = {
            "batches_per_second": sum(p["steady_batches_per_second"] for p in passes),
            "first_batch_seconds": max(p["first_batch_seconds"] for p in passes),
            "batches_per_rank": min(p["batches"] for p in passes),
            "gpu_util": _mean([p["gpu_util"] for p in passes]),
            "gpu_memory_mib": max(p["gpu_memory_mib"] for p in passes),
            "staging_wait_ms": _mean([p["staging_wait_ms_per_batch"] for p in passes]),
            "pin_ms": _mean([p["pin_ms_per_batch"] for p in passes]),
            "rank_cores": sum(p["rank_cores"] for p in passes),
            "rank_host_busy_percent": passes[0]["host_busy_percent"],
        }
        feeders = next((r[name]["feeders"] for r in records if r[name]["feeders"]), [])
        if feeders:
            summary[name]["feeders"] = {
                "count": len(feeders),
                "cores": sum(f["cores"] for f in feeders),
                "cores_per_feeder": _mean([f["cores"] for f in feeders]),
                "host_busy_percent": _mean([f["host_busy_percent"] for f in feeders]),
                "host_cpus": feeders[0]["host_cpus"],
                "peak_rss_gb_per_feeder": max(f["peak_rss_gb"] for f in feeders),
                "peak_rss_gb_total": sum(f["peak_rss_gb"] for f in feeders),
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--size", default="m")
    parser.add_argument("--cluster", type=Path, required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--batches", type=int, default=300)
    parser.add_argument("--world", type=int, default=0)
    parser.add_argument("--local", action="store_true", help="also measure Runtime.local() at the same W")
    args = parser.parse_args()
    cluster = json.loads(args.cluster.read_text())
    workload = build(args.root, args.size)
    for name in args.runs.split(","):
        contract, world, feeders, producers, channel = RUNS[name]
        world = args.world or world
        env = {"KUMO_BENCH_DEVICE": "cuda", "KUMO_BENCH_PASS": json.dumps(PASSES[contract])}
        if args.local:
            result = measure(workload.root, contract, world, dict(LOCAL), args.batches, env)
            print(json.dumps({"run": f"{name} local", "contract": contract, "world": world,
                              **summarize(result)}), flush=True)
        started = time.perf_counter()
        result = measure(
            workload.root, contract, world, runtime(cluster, feeders, producers, channel), args.batches, env
        )
        print(json.dumps({
            "run": name, "contract": contract, "world": world, "feeders": feeders,
            "producers": producers, "channel": channel, "wall_seconds": time.perf_counter() - started,
            **summarize(result),
        }), flush=True)


if __name__ == "__main__":
    main()
