# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What demo.ipynb keeps out of its cells: the data, the rank functions and the checks.

Rank functions live here because spawned ranks import them (a function defined in a
cell can't be sent to a new interpreter).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import signal
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyarrow as pa
import torch

import kumo.settings
from e2e.flows.hm_pragma import vocabulary_size
from kumo.pytorch.api import Batch, DataLoaderSpec
from kumo.pytorch.feeder.service import index_key
from kumo.pytorch.runtime import DeviceStaging, LaunchHandle, RankContext, Runtime, current_runtime, spawn_ranks
from kumo.pytorch.runtime.launchers.subprocess import SubprocessLauncher
from kumo.pytorch.runtime.store import open_store
from kumo.pytorch.task import Task
from proto.gate import assert_identical
from proto.notebooks.lifecycle import PASS, PretrainModel, _wrap, pretraining_contract
from proto.workload import Workload, build

__all__ = [
    "EpochResult",
    "FirstBatches",
    "LostFeeder",
    "assert_identical",
    "feeders_left",
    "first_batches",
    "hm_dataset",
    "local_first_batches",
    "lose_feeder_mid_epoch",
    "pragma_contract",
    "roster",
    "run_on_ranks",
    "train_epoch",
    "wait_for_replacement",
]

#: H&M data and its DiskGraph index; generated and ingested on first use.
DATA = Path(os.environ.get("KUMO_DEMO_DATA", "data/hm"))
SIZE = os.environ.get("KUMO_DEMO_SIZE", "m")
_PROGRESS = "KUMO_DEMO_PROGRESS"


def hm_dataset() -> Workload:
    """H&M at ``$KUMO_DEMO_SIZE`` under ``$KUMO_DEMO_DATA``, with its DiskGraph index.

    The index is built here, once. Under a runtime with a store it is also published
    there, keyed by build ID, as the job that built it would; feeders fetch it from there.
    """
    with Runtime.local():
        workload = build(DATA, SIZE)
    kumo.settings.configure(scratch_dir=workload.scratch)
    cluster = current_runtime().cluster
    store = open_store(cluster.store) if cluster is not None else None
    if store is not None:
        store.publish(str(workload.index), index_key(str(workload.index)))
    return workload


def pragma_contract() -> DataLoaderSpec:
    """PRAGMA-style pretraining: up to 256 customers and 2048 history tokens per batch;
    targets masked values, next article and customer segment."""
    return pretraining_contract()


def run_on_ranks(fn, task: Task, *, world_size: int = 4) -> list:  # type: ignore[no-untyped-def]
    """Notebook convenience: run ``fn(rank)`` in ``world_size`` new rank processes.

    A notebook can't run under ``torchrun``, so this spawns the ranks itself, one per GPU
    (NCCL; gloo on CPU). Each attaches to the current runtime's feeders and adopts
    ``task`` as ``rank.tasks["task"]``. Returns each rank's result, by rank.
    """
    gpus = torch.cuda.device_count()
    backend = "nccl" if gpus >= world_size else "gloo"
    return spawn_ranks(_logged, fn, world_size=world_size, tasks={"task": task}, backend=backend)


def _logged(rank: RankContext, fn):  # type: ignore[no-untyped-def]
    """Native libraries' stderr to a per-rank log; Python errors still reach the notebook."""
    log = Path(tempfile.gettempdir(), f"kumo-demo-rank{rank.rank}.log")
    descriptor = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(descriptor, 2)
    os.close(descriptor)
    return fn(rank)


def _passes(task: Task, rank: RankContext, epoch: int = 0) -> Iterator[Batch]:
    return task.batches(
        **PASS,
        split="train",
        epoch=epoch,
        seed=0,
        shuffle=True,
        rank=rank.rank,
        world_size=rank.world_size,
        output_format="model",
    )


def _feed(digest: hashlib._Hash, value: object) -> None:
    if isinstance(value, torch.Tensor):
        digest.update(f"{value.dtype}{tuple(value.shape)}".encode())
        digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, pa.Array | pa.ChunkedArray):
        digest.update(f"{value.type}{value.to_pylist()!r}".encode())
    elif isinstance(value, Batch):
        for name in ("inputs", "targets", "metadata"):
            _feed(digest, getattr(value, name))
    elif isinstance(value, Mapping):
        for key in value:
            digest.update(repr(key).encode())
            _feed(digest, value[key])
    elif isinstance(value, list | tuple):
        digest.update(f"[{len(value)}]".encode())
        for item in value:
            _feed(digest, item)
    else:
        digest.update(repr(value).encode())


def batch_digest(batch: Batch) -> str:
    """SHA-256 over every tensor's dtype, shape and bytes, every metadata field, key order."""
    digest = hashlib.sha256()
    _feed(digest, batch)
    return digest.hexdigest()


@dataclass
class EpochResult:
    """One rank's epoch: steps taken, customers per batch, every batch's digest, losses."""

    rank: int
    steps: int = 0
    padding: int = 0  # steps on a padding batch, so every rank takes the same number
    customers: list[int] = field(default_factory=list)
    digests: list[str] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    routed_around: list[tuple[int, int]] = field(default_factory=list)  # (slot, incarnation)


def train_epoch(rank: RankContext) -> EpochResult:
    """Pretrain for one epoch (masked values + next article + contrastive, DDP), recording
    each batch as delivered, before it is staged on the GPU."""
    task = rank.tasks["task"]
    torch.manual_seed(0)
    model = _wrap(PretrainModel(vocabulary_size(task.manifest)), rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    result = EpochResult(rank.rank)
    progress = os.environ.get(_PROGRESS)

    def recorded() -> Iterator[Batch]:
        for batch in _passes(task, rank):
            padding = bool(batch.metadata["is_padding"].all())
            result.padding += padding
            result.customers.append(0 if padding else int((~batch.metadata["is_padding"]).sum()))
            result.digests.append(batch_digest(batch))
            yield batch

    batches = DeviceStaging(recorded(), rank.device) if rank.device.type == "cuda" else recorded()
    model.train()
    for batch in batches:
        loss, _ = model(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        result.losses.append(loss.item())
        result.steps += 1
        if progress and rank.rank == 0:
            Path(progress, "rank0").write_text(str(result.steps))
    close = getattr(batches, "close", None)
    if close is not None:
        close()
    result.routed_around = sorted({(slot, inc) for slot, inc, _ in rank.runtime._excluded})
    return result


@dataclass
class FirstBatches:
    fingerprints: dict[str, str]
    batches: list[Batch]


def first_batches(rank: RankContext, count: int = 3) -> FirstBatches:
    """The rank's first ``count`` batches of epoch 0, as delivered."""
    task = rank.tasks["task"]
    taken: list[Batch] = []
    iterator = _passes(task, rank)
    for batch in iterator:
        taken.append(batch)
        if len(taken) == count:
            break
    iterator.close()  # type: ignore[attr-defined]
    return FirstBatches(dict(task.fingerprints), taken)


def local_first_batches(task: Task, rank: int, *, world_size: int, count: int = 3) -> FirstBatches:
    """The same rank's first batches from a task materialized under `Runtime.local()`."""
    context = RankContext(rank, world_size, torch.device("cpu"), {"task": task}, Runtime.local(), 0.0, 0.0)
    return first_batches(context, count)


# -- the feeders, as the leader (this kernel) sees them -----------------------------------


def _handle(runtime: Runtime, slot: int) -> LaunchHandle | None:
    """What the leader launched for ``slot``'s current incarnation."""
    cluster = runtime.cluster
    assert cluster is not None
    with cluster._lock:
        member = cluster._members.get(slot)
        return member.handle if member is not None else None


def roster(runtime: Runtime) -> pd.DataFrame:
    """The leader's roster: which feeder serves each slot, and its incarnation."""
    cluster = runtime.cluster
    assert cluster is not None and cluster.topology is not None
    rows = []
    for feeder in cluster.topology.feeders:
        handle = _handle(runtime, feeder.slot)
        rows.append({
            "slot": feeder.slot,
            "incarnation": feeder.incarnation,
            "launched as": handle.id if handle is not None else "",
        })
    return pd.DataFrame(rows).set_index("slot")


@dataclass
class LostFeeder:
    slot: int
    incarnation: int = 0
    launched_as: str = ""
    at_step: int = 0  # rank 0's steps when the feeder was stopped


@contextlib.contextmanager
def lose_feeder_mid_epoch(runtime: Runtime, *, slot: int, after_steps: int) -> Iterator[LostFeeder]:
    """Stop ``slot``'s feeder without telling the runtime once rank 0 has taken
    ``after_steps`` steps: on EC2 its instance is terminated, as a host failure or a spot
    reclaim would; on one box its process group is killed."""
    cluster = runtime.cluster
    assert cluster is not None and cluster.launcher is not None
    lost = LostFeeder(slot)
    done = threading.Event()
    with tempfile.TemporaryDirectory() as progress:
        counter = Path(progress, "rank0")

        def strike() -> None:
            while not done.is_set():
                taken = int(counter.read_text() or 0) if counter.exists() else 0
                if taken >= after_steps:
                    handle = _handle(runtime, slot)
                    assert handle is not None
                    lost.incarnation, lost.launched_as, lost.at_step = (
                        handle.labels.incarnation, handle.id, taken,
                    )
                    if isinstance(cluster.launcher, SubprocessLauncher):
                        os.killpg(int(handle.id), signal.SIGKILL)
                    else:
                        cluster.launcher.stop([handle])
                    return
                time.sleep(0.02)

        os.environ[_PROGRESS] = progress
        striker = threading.Thread(target=strike, daemon=True)
        striker.start()
        try:
            yield lost
        finally:
            done.set()
            striker.join()
            os.environ.pop(_PROGRESS, None)
    if not lost.incarnation:
        raise RuntimeError(f"the epoch ended before rank 0 took {after_steps} steps")


def wait_for_replacement(runtime: Runtime, lost: LostFeeder, timeout: float = 900) -> None:
    """Until the leader's roster serves ``lost.slot`` from a newer incarnation."""
    cluster = runtime.cluster
    assert cluster is not None
    deadline = time.monotonic() + timeout
    while True:
        topology = cluster.topology
        feeder = topology.slot(lost.slot) if topology is not None else None
        if feeder is not None and feeder.incarnation > lost.incarnation:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(f"slot {lost.slot} was not replaced")
        time.sleep(1)


def feeders_left(runtimes: Sequence[Runtime], wait: float = 120) -> list[str]:
    """What the launcher still lists under these runtimes' job IDs (on EC2: instances
    tagged with the job, not yet shutting down), polled for up to ``wait`` seconds."""
    deadline = time.monotonic() + wait
    while True:
        left = []
        for runtime in runtimes:
            cluster = runtime.cluster
            assert cluster is not None and cluster.launcher is not None
            left += [handle.id for handle in cluster.launcher.find(cluster.job_id)]
        if not left or time.monotonic() > deadline:
            return left
        time.sleep(2)
