# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ranks spawned by a process that holds the runtime but is not a rank (a notebook kernel).

The kernel is the leader: it starts the runtime, prepares and materializes, and keeps the
feeders, plans and tasks across cells. Each training cell spawns W rank processes; they
form their own process group (for DDP), attach to the kernel's feeders with the runtime's
handle, and adopt the kernel's tasks. Ranks never launch, prepare, materialize or free
anything; the kernel frees tasks when its plans close and the feeders at ``shutdown()``.

    with prepare(contract, dataset, engine) as plan:
        task = plan.materialize(anchors, fit_split="train")
        results = spawn_ranks(train, config, world_size=4, tasks={"train": task})

``fn`` runs in a spawned interpreter, so it must be importable (a module function, not
one defined in a notebook cell); ``args`` and the results are pickled.
"""

from __future__ import annotations

import multiprocessing
import os
import pickle
import socket
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Generic, TypeVar

import torch
import torch.distributed as dist

from kumo.pytorch.runtime.runtime import (
    Runtime,
    RuntimeHandle,
    TaskHandle,
    current_runtime,
    set_runtime,
)
from kumo.pytorch.task import Task

__all__ = ["RankContext", "spawn_ranks"]

A = TypeVar("A")
R = TypeVar("R")


@dataclass
class RankContext:
    """What a spawned rank gets: its place in the group, its device, the adopted tasks."""

    rank: int
    world_size: int
    device: torch.device
    tasks: Mapping[str, Task]
    runtime: Runtime
    spawned_at: float  # time.time() in the kernel when it spawned the ranks
    attached_seconds: float  # process start to tasks adopted


@dataclass(frozen=True)
class _Launch(Generic[A, R]):
    fn: Callable[[RankContext, A], R]
    args: A
    runtime: RuntimeHandle
    tasks: Mapping[str, TaskHandle]
    world_size: int
    port: int
    backend: str
    spawned_at: float


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _rank_main(rank: int, launch: _Launch[A, R], results: multiprocessing.SimpleQueue) -> None:
    started = time.time()
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(launch.port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(launch.world_size),
    )
    runtime: Runtime | None = None
    tasks: dict[str, Task] = {}
    try:
        device = torch.device("cuda", rank) if launch.backend == "nccl" else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        if launch.world_size > 1:
            dist.init_process_group(
                launch.backend, device_id=device if device.type == "cuda" else None
            )
        runtime = Runtime.attach(launch.runtime)
        set_runtime(runtime)
        tasks = {name: runtime.adopt(handle) for name, handle in launch.tasks.items()}
        context = RankContext(
            rank,
            launch.world_size,
            device,
            tasks,
            runtime,
            launch.spawned_at,
            time.time() - started,
        )
        # Plain pickle copies tensors; the queue's own pickler would pass shared-memory
        # handles that die with this process.
        result = pickle.dumps(launch.fn(context, launch.args))
        if dist.is_initialized():
            dist.barrier()  # rank 0 hosts the group's store: it must not exit first
        results.put((rank, "ok", result))
    except BaseException:
        results.put((rank, "error", traceback.format_exc()))
    finally:
        for task in tasks.values():
            task.close()
        if runtime is not None:
            runtime.shutdown()
        if dist.is_initialized():
            dist.destroy_process_group()


def spawn_ranks(
    fn: Callable[[RankContext, A], R],
    args: A,
    *,
    world_size: int,
    tasks: Mapping[str, Task],
    backend: str = "nccl",
    runtime: Runtime | None = None,
    timeout: float = 7200.0,
) -> list[R]:
    """Run ``fn(context, args)`` in W new rank processes on this host; results by rank.

    The ranks attach to ``runtime`` (default: the current one, started if it isn't) and
    adopt ``tasks``, which must have been materialized under it. A failed rank stops the
    others and raises with its traceback.
    """
    runtime = runtime or current_runtime()
    if runtime.is_local:
        raise ValueError(
            "spawned ranks share the kernel's tasks through feeders; Runtime.local() has none "
            "(use Cluster.subprocess for a single-box notebook)"
        )
    runtime.start()
    launch = _Launch(
        fn,
        args,
        runtime.handle(),
        {name: runtime.share(task) for name, task in tasks.items()},
        world_size,
        _free_port(),
        backend,
        time.time(),
    )
    context = multiprocessing.get_context("spawn")
    results: multiprocessing.SimpleQueue = context.SimpleQueue()
    processes = [
        context.Process(target=_rank_main, args=(rank, launch, results), name=f"rank-{rank}")
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    collected: dict[int, R] = {}
    failure: str | None = None
    deadline = time.monotonic() + timeout
    try:
        while len(collected) < world_size and failure is None:
            if not results.empty():
                rank, status, value = results.get()
                if status == "ok":
                    collected[rank] = pickle.loads(value)
                else:
                    failure = f"rank {rank} failed:\n{value}"
                continue
            dead = [p for p in processes if p.exitcode not in (None, 0)]
            if dead:
                failure = f"{dead[0].name} exited with {dead[0].exitcode} before reporting"
            elif time.monotonic() > deadline:
                failure = f"ranks did not finish within {timeout:.0f}s"
            else:
                time.sleep(0.02)
    finally:
        if failure is not None:
            for process in processes:
                if process.is_alive():
                    process.terminate()
        for process in processes:
            process.join(timeout=60)
            if process.is_alive():
                process.kill()
    if failure is not None:
        raise RuntimeError(failure)
    return [collected[rank] for rank in range(world_size)]
