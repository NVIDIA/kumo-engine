# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Throughput of one rank (or W ranks under torchrun) under a runtime: the gate script, timed.

Environment as `proto.gate_script`, plus ``KUMO_BENCH_BATCHES`` (batches per rank).
Writes ``rank<r>.json``: time to first batch, steady batches/s, decode time and bytes.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kumo.settings  # noqa: E402
from kumo.pytorch.api import prepare  # noqa: E402
from kumo.pytorch.runtime import Runtime  # noqa: E402
from proto.workload import CONTRACTS, Workload  # noqa: E402


def main() -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group("gloo")
    rank = dist.get_rank() if world_size > 1 else 0
    workload = Workload(Path(os.environ["KUMO_GATE_ROOT"]))
    kumo.settings.configure(scratch_dir=workload.scratch)
    name = os.environ["KUMO_GATE_CONTRACT"]
    limit = int(os.environ.get("KUMO_BENCH_BATCHES", "200"))
    passes = json.loads(os.environ["KUMO_BENCH_PASS"])
    runtime = Runtime.from_config(json.loads(os.environ["KUMO_RUNTIME"]))
    record: dict[str, object] = {}
    started = time.perf_counter()
    with runtime:
        with prepare(CONTRACTS[name](), None, workload.engine()) as plan:
            task = plan.materialize(workload.anchors(), fit_split="train")
            ready = time.perf_counter()
            if world_size > 1:
                dist.barrier()
            begin = time.perf_counter()
            batches = task.batches(
                **passes, split="train", epoch=0, seed=1, shuffle=True, rank=rank,
                world_size=world_size, output_format="model",
            )
            times = []
            for count, _ in enumerate(batches, start=1):
                times.append(time.perf_counter())
                if count >= limit:
                    break
            batches.close()
            end = times[-1]
            record = {
                "rank": rank,
                "setup_seconds": ready - started,
                "first_batch_seconds": times[0] - begin,
                "batches": len(times),
                "steady_batches_per_second": (len(times) - 1) / (end - times[0]) if len(times) > 1 else 0.0,
                "wall_batches_per_second": len(times) / (end - begin),
                "received": runtime.stats.pipes.batches,
                "bytes_per_batch": runtime.stats.pipes.bytes / max(1, runtime.stats.pipes.batches),
                "decode_ms_per_batch": 1000 * runtime.stats.pipes.decode_seconds / max(1, runtime.stats.pipes.batches),
            }
            if world_size > 1:
                dist.barrier()
    out = Path(os.environ["KUMO_GATE_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"rank{rank}.json").write_text(json.dumps(record))
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
