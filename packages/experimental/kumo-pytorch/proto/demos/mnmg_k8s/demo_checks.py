# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The demo's evidence, kept out of train.py: what a reviewer checks, not what a user writes.

Every line it prints starts with ``[demo]``; rank 0 prints the cross-rank results.

1. the feeder pods k8s runs for this job, with their labels (job_id, slot, incarnation);
2. steps per rank per epoch, equal on every rank;
3. each rank's first batches compared byte for byte with `Runtime.local()`;
4. the loss per window of steps;
5. after the runtime is shut down, the feeder pods left (none).
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Mapping
from typing import Any

import torch
import torch.distributed as dist

from kumo.pytorch.api import AnchorTable, Batch, DataLoaderSpec, prepare
from kumo.pytorch.engine import Engine
from kumo.pytorch.runtime import Runtime
from kumo.pytorch.runtime.launchers.k8s import INCARNATION, JOB, SLOT, K8sLauncher
from kumo.pytorch.task import Task
from proto.gate import assert_identical

#: Batches per rank kept from epoch 0 and compared with `Runtime.local()`.
KEEP = 3
#: Steps per loss window.
WINDOW = 10


def say(message: str) -> None:
    print(f"[demo] {message}", flush=True)


class Checks:
    def __init__(self, rank: int, world_size: int) -> None:
        self.rank = rank
        self.world_size = world_size
        self.first: list[Batch] = []
        self.steps: dict[int, int] = {}
        self.padding: dict[int, int] = {}
        self.losses: dict[int, list[float]] = {}
        self.fingerprints: dict[str, str] = {}
        self.job_id = ""
        self.launcher: K8sLauncher | None = None

    # -- 1. feeders launched by k8s --------------------------------------------------------
    def started(self, runtime: Runtime, task: Task) -> None:
        self.fingerprints = dict(task.fingerprints)
        cluster = runtime.cluster
        if self.rank != 0 or cluster is None or not isinstance(cluster.launcher, K8sLauncher):
            return
        self.job_id, self.launcher = cluster.job_id, cluster.launcher
        say(f"1. feeder pods for job {self.job_id}, launched by rank 0 through the k8s launcher:")
        say(f"   {'pod':<44} {'node':<44} {'phase':<8} {'job_id':<36} slot incarnation")
        for pod in self._pods():
            labels = pod["metadata"]["labels"]
            say(
                f"   {pod['metadata']['name']:<44} {pod['spec'].get('nodeName', ''):<44} "
                f"{pod['status'].get('phase', ''):<8} {labels[JOB]:<36} {labels[SLOT]:>4} {labels[INCARNATION]:>11}"
            )
        topology = runtime.topology
        assert topology is not None
        say(f"   roster generation {topology.generation}: " + ", ".join(
            f"slot {f.slot} incarnation {f.incarnation} at {f.control}" for f in topology.feeders
        ))

    def _pods(self) -> list[dict[str, Any]]:
        assert self.launcher is not None
        listed = self.launcher._kubectl("get", "pods", "-l", f"{JOB}={self.job_id}", "-o", "json")
        return sorted(json.loads(listed)["items"], key=lambda pod: int(pod["metadata"]["labels"][SLOT]))

    # -- 2 and 4. steps and losses ---------------------------------------------------------
    def record(self, batches: Iterator[Batch], epoch: int) -> Iterator[Batch]:
        """The batches as delivered (on the CPU, before the step moves them)."""
        self.steps[epoch] = self.padding[epoch] = 0
        self.losses[epoch] = []
        for batch in batches:
            if epoch == 0 and len(self.first) < KEEP:
                self.first.append(batch)
            self.steps[epoch] += 1
            self.padding[epoch] += bool(batch.metadata["is_padding"].all())
            yield batch

    def step(self, epoch: int, loss: torch.Tensor) -> None:
        self.losses[epoch].append(float(loss.detach()))

    def equal_steps(self) -> None:
        everyone: list[Any] = [None] * self.world_size
        dist.all_gather_object(everyone, (dict(self.steps), dict(self.padding)))
        if self.rank != 0:
            return
        epochs = sorted(self.steps)
        say(f"2. steps per rank (W = {self.world_size}); padding batches in brackets:")
        for rank, (steps, padding) in enumerate(everyone):
            say(f"   rank {rank}: " + ", ".join(f"epoch {e} {steps[e]} [{padding[e]}]" for e in epochs))
        same = all(steps == everyone[0][0] for steps, _ in everyone)
        say(f"   every rank took the same number of steps: {'yes' if same else 'NO'}")
        assert same, "ranks took different numbers of steps"

    def loss_curve(self) -> None:
        """Rank 0's loss per window of steps."""
        if self.rank != 0:
            return
        say(f"4. training loss, mean per {WINDOW} steps (masked value + next article + 0.1 x contrastive):")
        first = last = None
        for epoch, losses in sorted(self.losses.items()):
            windows = [sum(losses[i:i + WINDOW]) / len(losses[i:i + WINDOW]) for i in range(0, len(losses), WINDOW)]
            say(f"   epoch {epoch}: " + " ".join(f"{value:.3f}" for value in windows))
            first = windows[0] if first is None else first
            last = windows[-1]
        assert first is not None and last is not None
        say(f"   first window {first:.3f} -> last window {last:.3f}: {'down' if last < first else 'NOT down'}")

    # -- 3. byte-identical to Runtime.local() ----------------------------------------------
    def identical_to_local(
        self,
        contract: DataLoaderSpec,
        engine: Engine,
        anchors: AnchorTable,
        arguments: Mapping[str, Any],
    ) -> None:
        """This rank's first batches of epoch 0, rebuilt in this process with no feeders."""
        error = ""
        try:
            with Runtime.local():
                with prepare(contract, None, engine) as plan:
                    with plan.materialize(anchors, fit_split="train") as task:
                        local = []
                        for batch in task.batches(**arguments, epoch=0, rank=self.rank, world_size=self.world_size):
                            local.append(batch)
                            if len(local) == len(self.first):
                                break
                        fingerprints = dict(task.fingerprints)
            assert fingerprints == self.fingerprints, f"fingerprints {self.fingerprints} != {fingerprints}"
            assert_identical(self.first, local, f"rank{self.rank}")
        except AssertionError as failed:
            error = str(failed)[:200]
        everyone: list[Any] = [None] * self.world_size
        dist.all_gather_object(everyone, (len(self.first), error))
        if self.rank != 0:
            return
        say(f"3. first {KEEP} batches of epoch 0 per rank vs Runtime.local() "
            "(every tensor's dtype, shape and bytes, metadata, key order, task fingerprints):")
        for rank, (count, failed) in enumerate(everyone):
            say(f"   rank {rank}: {count} batches {'✓ identical' if not failed else '✗ ' + failed}")
        assert not any(failed for _, failed in everyone), "a rank's batches differ from Runtime.local()"

    # -- 5. clean shutdown -----------------------------------------------------------------
    def no_feeders_left(self, wait: float = 120.0) -> None:
        """After the runtime's with block: the pods labelled with the job, polled until gone."""
        if self.rank != 0 or self.launcher is None:
            return
        started = time.monotonic()
        while (left := self._pods()) and time.monotonic() - started < wait:
            time.sleep(2)
        say(f"5. after shutdown: {len(left)} feeder pods labelled {JOB}={self.job_id}")
        for pod in left:
            say(f"   left: {pod['metadata']['name']}")
        assert not left, "feeder pods left behind"

