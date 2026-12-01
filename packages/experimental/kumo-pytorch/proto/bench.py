# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T1, T2 and T9 (prototype plan §3.1) on one box; prints one JSON line per run.

    python proto/bench.py --root ~/scratch/s1-bench --size s --runs t1,t2,t9
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proto.workload import build  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
SCRIPT = PACKAGE / "proto" / "bench_script.py"
PASSES = {"gnn": {"batch_size": 256}, "sequence": {"batch_size": 256, "chunk_batches": 8}}


def config(feeders: int, producers: int, channel: str | None) -> dict[str, Any]:
    if channel is None:
        return {"cluster": {"kind": "local"}}
    return {
        "cluster": {"kind": "subprocess", "replicas": feeders, "channels": [channel]},
        "producers_per_feeder": producers,
        "channels": [channel],
    }


def measure(
    root: Path, contract: str, world: int, runtime: dict[str, Any], batches: int,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    out = Path(tempfile.mkdtemp(prefix="bench-"))
    env = {
        **os.environ,
        "KUMO_GATE_ROOT": str(root),
        "KUMO_GATE_OUT": str(out),
        "KUMO_GATE_CONTRACT": contract,
        "KUMO_RUNTIME": json.dumps(runtime),
        "KUMO_BENCH_BATCHES": str(batches),
        "KUMO_BENCH_PASS": json.dumps(PASSES[contract]),
        "PYTHONPATH": str(PACKAGE),
        "OMP_NUM_THREADS": "1",
        **(extra_env or {}),
    }
    if world == 1:
        command = [sys.executable, str(SCRIPT)]
    else:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        command = [sys.executable, "-m", "torch.distributed.run", f"--nproc-per-node={world}",
                   f"--master-port={port}", str(SCRIPT)]
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=3600)
    if done.returncode != 0:
        return {"error": done.stderr[-3000:]}
    ranks = [json.loads((out / f"rank{r}.json").read_text()) for r in range(world)]
    return {
        "ranks": world,
        "batches_per_second": sum(r["steady_batches_per_second"] for r in ranks),
        "first_batch_seconds": max(r["first_batch_seconds"] for r in ranks),
        "setup_seconds": max(r["setup_seconds"] for r in ranks),
        "bytes_per_batch": sum(r["bytes_per_batch"] for r in ranks) / world,
        "decode_ms_per_batch": sum(r["decode_ms_per_batch"] for r in ranks) / world,
        "batches": sum(r["batches"] for r in ranks),
        "records": ranks,
    }


RUNS: dict[str, list[tuple[str, str, int, int, int, str | None]]] = {
    # name, contract, W, feeders, producers, channel
    "t1": [
        (f"T1 {c} {ch or 'local'}", c, 1, 1, 1, ch)
        for c in ("gnn", "sequence") for ch in (None, "inprocess", "shm")
    ],
    "t2": [
        (f"T2 sequence W={w} {ch or 'local'}", "sequence", w, 2, 4, ch)
        for w in (2, 7) for ch in (None, "tcp")
    ],
    "t9": [
        (f"T9 sequence 1x8 {ch or 'local'}", "sequence", 1, 1, 8, ch)
        for ch in (None, "inprocess", "shm", "tcp", "grpc", "flight")
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--size", default="s")
    parser.add_argument("--runs", default="t1,t2,t9")
    parser.add_argument("--batches", type=int, default=150)
    args = parser.parse_args()
    workload = build(args.root, args.size)
    for group in args.runs.split(","):
        for name, contract, world, feeders, producers, channel in RUNS[group]:
            result = measure(workload.root, contract, world, config(feeders, producers, channel), args.batches)
            print(json.dumps({"run": name, "feeders": feeders, "producers": producers, **result}), flush=True)


if __name__ == "__main__":
    main()
