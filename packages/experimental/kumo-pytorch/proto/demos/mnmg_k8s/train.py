# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PRAGMA-style sequence pretraining under DDP; batches built on remote feeders.

    torchrun --nnodes=2 --nproc-per-node=4 --node-rank=<0|1> --master-addr=<node 0> \\
        train.py --runtime-config /etc/kumo/runtime.yaml --data /opt/kumo-demo/hm

Without ``--runtime-config``, `Runtime.local()` builds each rank's batches in that rank;
nothing else changes. Batches hold up to 256 customers and 2048 history tokens (the
contract's cap), dealt to ranks in chunks of 8 (scheme A): every rank takes the same
number of steps. The ``checks`` lines are the demo's evidence (demo_checks.py).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the package root: proto, e2e

import kumo.settings  # noqa: E402
from e2e.flows.hm_pragma import vocabulary_size  # noqa: E402
from kumo.pytorch.api import prepare  # noqa: E402
from kumo.pytorch.runtime import Runtime, RuntimeConfig  # noqa: E402
from proto.notebooks.lifecycle import PretrainModel, pretraining_contract  # noqa: E402
from proto.workload import Workload  # noqa: E402

from demo_checks import Checks  # noqa: E402

PASS = {"split": "train", "batch_size": 256, "chunk_batches": 8, "shuffle": True, "seed": 0, "output_format": "model"}


def main(args: argparse.Namespace) -> None:
    gpu = torch.cuda.is_available()
    dist.init_process_group("nccl" if gpu else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if gpu else torch.device("cpu")
    if gpu:
        torch.cuda.set_device(device)

    data = Workload(Path(args.data))  # H&M tables and their DiskGraph index, ingested earlier
    kumo.settings.configure(scratch_dir=data.scratch)
    contract, engine = pretraining_contract(), data.engine()
    runtime = (Runtime.from_config(RuntimeConfig.load(args.runtime_config))
               if args.runtime_config else Runtime.local())
    checks = Checks(rank, world)

    with runtime:
        with prepare(contract, None, engine) as plan:
            with plan.materialize(data.anchors(), fit_split="train") as task:
                checks.started(runtime, task)
                torch.manual_seed(0)
                model = DDP(PretrainModel(vocabulary_size(task.manifest)).to(device),
                            device_ids=[device.index] if gpu else None)
                optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
                for epoch in range(args.epochs):
                    batches = task.batches(**PASS, epoch=epoch, rank=rank, world_size=world)
                    for batch in checks.record(batches, epoch):
                        loss, _ = model(batch.to(device, non_blocking=True))
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                        checks.step(epoch, loss)
    checks.no_feeders_left()
    checks.equal_steps()
    checks.loss_curve()
    checks.identical_to_local(contract, engine, data.anchors(), PASS)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-config", help="a RuntimeConfig file; default: Runtime.local()")
    parser.add_argument("--data", required=True, help="the H&M workload root (proto.workload.build)")
    parser.add_argument("--epochs", type=int, default=2)
    main(parser.parse_args())
