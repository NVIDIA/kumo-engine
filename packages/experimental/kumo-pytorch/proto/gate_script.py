# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The correctness gate's training script: one script, unchanged under every runtime.

Run it as ``python proto/gate_script.py`` (one rank) or under ``torchrun`` (W ranks).
The runtime comes from ``KUMO_RUNTIME`` (a `Runtime.from_config` mapping, as a launcher
or platform would supply it); nothing else differs between local and remote runs. Each
rank writes what it saw: two shuffled epochs, then a mid-epoch resume of epoch 1.

    KUMO_GATE_ROOT     the workload root (`proto.workload.build`)
    KUMO_GATE_OUT      where rank r writes rank<r>.pt
    KUMO_GATE_CONTRACT gnn | sequence
    KUMO_RUNTIME       JSON runtime configuration; default local
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kumo.settings  # noqa: E402
from kumo.pytorch.api import prepare  # noqa: E402
from kumo.pytorch.runtime import Runtime  # noqa: E402
from proto.workload import CONTRACTS, PASSES, Workload  # noqa: E402

RESUME_AFTER = 2


def main() -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group("gloo")
    rank = dist.get_rank() if world_size > 1 else 0
    workload = Workload(Path(os.environ["KUMO_GATE_ROOT"]))
    kumo.settings.configure(scratch_dir=workload.scratch)
    name = os.environ["KUMO_GATE_CONTRACT"]
    runtime = Runtime.from_config(json.loads(os.environ.get("KUMO_RUNTIME", '{"cluster": {"kind": "local"}}')))

    def arguments(epoch: int) -> dict[str, object]:
        return {
            **PASSES[name],
            "split": "train",
            "epoch": epoch,
            "seed": 11,
            "shuffle": True,
            "rank": rank,
            "world_size": world_size,
            "output_format": "model",
        }

    started = time.perf_counter()
    batches = []
    with runtime:
        with prepare(CONTRACTS[name](), None, workload.engine()) as plan:
            task = plan.materialize(workload.anchors(), fit_split="train")
            first_batch = None
            for epoch in (0, 1):
                for batch in task.batches(**arguments(epoch)):  # type: ignore[arg-type]
                    if first_batch is None:
                        first_batch = time.perf_counter() - started
                    batches.append(batch)
            interrupted = task.batches(**arguments(1))  # type: ignore[arg-type]
            batches.extend(next(interrupted) for _ in range(RESUME_AFTER))
            resumed = task.batches(**arguments(1))  # type: ignore[arg-type]
            resumed.load_state_dict(interrupted.state_dict())
            interrupted.close()
            batches.extend(resumed)
            fingerprints = dict(task.fingerprints)
            fitted = task.fitted_state.to_dict()
            plan_runtime = repr(plan.runtime)
    out = Path(os.environ["KUMO_GATE_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "batches": batches,
            "fingerprints": fingerprints,
            "fitted_state": fitted,
            "runtime": plan_runtime,
            "seconds": time.perf_counter() - started,
            "first_batch": first_batch,
            "stats": vars(runtime.stats.pipes) | {"credits": runtime.stats.credits},
        },
        out / f"rank{rank}.pt",
    )
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
