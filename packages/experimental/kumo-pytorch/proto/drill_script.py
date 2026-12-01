# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The fault drills' training script: the gate's two shuffled epochs, checkpointed every step.

Like ``proto/gate_script.py`` (same environment variables), plus a simulated training
step (``KUMO_DRILL_STEP`` seconds) and smaller batches (``KUMO_DRILL_BATCH_SIZE``) so a drill can strike mid-epoch. Every step saves the
batch and a checkpoint (epoch, batches so far, the iterator's ``state_dict``) under
``KUMO_GATE_OUT/rank<r>/``; a restarted rank resumes from that checkpoint, as a training
job would. At the end each rank writes ``rank<r>.pt`` with every batch it took, in the
gate's record format.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kumo.settings  # noqa: E402
from kumo.pytorch.api import prepare  # noqa: E402
from kumo.pytorch.runtime import Runtime  # noqa: E402
from proto.workload import CONTRACTS, PASSES, Workload  # noqa: E402

EPOCHS = (0, 1)


def _save(path: Path, value: object) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _init_process_group(world_size: int) -> None:
    """Gloo over a store prefixed by the restart attempt.

    torchrun's store outlives a worker restart; without the prefix a restarted group's
    gloo setup could meet the previous attempt's keys and hang (FINDINGS-ft.md).
    """
    rank = int(os.environ["RANK"])
    agent = os.environ.get("TORCHELASTIC_USE_AGENT_STORE") == "True"
    store = dist.TCPStore(
        os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]), world_size,
        is_master=rank == 0 and not agent, timeout=dt.timedelta(minutes=5),
    )
    attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
    dist.init_process_group(
        "gloo", store=dist.PrefixStore(f"drill/attempt{attempt}", store), rank=rank, world_size=world_size
    )


def main() -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        _init_process_group(world_size)
    rank = dist.get_rank() if world_size > 1 else 0
    workload = Workload(Path(os.environ["KUMO_GATE_ROOT"]))
    kumo.settings.configure(scratch_dir=workload.scratch)
    name = os.environ["KUMO_GATE_CONTRACT"]
    step = float(os.environ.get("KUMO_DRILL_STEP", "0.1"))
    runtime = Runtime.from_config(json.loads(os.environ.get("KUMO_RUNTIME", '{"cluster": {"kind": "local"}}')))
    out = Path(os.environ["KUMO_GATE_OUT"])
    mine = out / f"rank{rank}"
    mine.mkdir(parents=True, exist_ok=True)
    (mine / "pid").write_text(str(os.getpid()))
    checkpoint = mine / "checkpoint.pt"
    state: dict[str, Any] = (
        torch.load(checkpoint, weights_only=False)
        if checkpoint.exists()
        else {"epoch": 0, "batches": 0, "iterator": None}
    )

    batch_size = os.environ.get("KUMO_DRILL_BATCH_SIZE")

    def arguments(epoch: int) -> dict[str, object]:
        return {
            **PASSES[name],
            **({"batch_size": int(batch_size)} if batch_size else {}),
            "split": "train",
            "epoch": epoch,
            "seed": 11,
            "shuffle": True,
            "rank": rank,
            "world_size": world_size,
            "output_format": "model",
        }

    taken = int(state["batches"])
    with runtime:
        with prepare(CONTRACTS[name](), None, workload.engine()) as plan:
            task = plan.materialize(workload.anchors(), fit_split="train")
            for epoch in EPOCHS:
                if epoch < state["epoch"]:
                    continue
                batches = task.batches(**arguments(epoch))  # type: ignore[arg-type]
                if epoch == state["epoch"] and state["iterator"] is not None:
                    batches.load_state_dict(state["iterator"])
                for batch in batches:
                    time.sleep(step)
                    torch.save(batch, mine / f"b{taken:05d}.pt")
                    taken += 1
                    _save(checkpoint, {"epoch": epoch, "batches": taken, "iterator": batches.state_dict()})
                    with open(mine / "steps.jsonl", "a") as log:
                        log.write(json.dumps({"batch": taken, "time": time.time(), "pid": os.getpid()}) + "\n")
                _save(checkpoint, {"epoch": epoch + 1, "batches": taken, "iterator": None})
            fingerprints = dict(task.fingerprints)
            fitted = task.fitted_state.to_dict()
    torch.save(
        {
            "batches": [torch.load(mine / f"b{i:05d}.pt", weights_only=False) for i in range(taken)],
            "fingerprints": fingerprints,
            "fitted_state": fitted,
        },
        out / f"rank{rank}.pt",
    )
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
