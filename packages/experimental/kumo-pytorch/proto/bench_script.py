# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Throughput of one rank (or W ranks under torchrun) under a runtime: the gate script, timed.

Environment as `proto.gate_script`, plus ``KUMO_BENCH_BATCHES`` (batches per rank).
Writes ``rank<r>.json``: time to first batch, steady batches/s, decode time and bytes.

With ``KUMO_BENCH_DEVICE=cuda`` (stage 3) each rank uses GPU ``LOCAL_RANK``, NCCL, and
`DeviceStaging`, and runs two passes: ``load`` (batches staged on the GPU, nothing else)
and ``train`` (a forward/backward/step of the package's H&M GNN or PRAGMA-style
masked-value model under DDP on each batch). Each pass records its GPU's utilization
from ``nvidia-smi``, the rank's CPU use and peak RSS, and on rank 0 the feeders' usage.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kumo.settings  # noqa: E402

from e2e.flows.common import is_positive  # noqa: E402
from e2e.flows.hm_gnn import PurchaseGNN  # noqa: E402
from e2e.flows.hm_pragma import MaskedValueModel, vocabulary_size  # noqa: E402
from kumo.pytorch.api import prepare  # noqa: E402
from kumo.pytorch.contract.batch import Batch  # noqa: E402
from kumo.pytorch.runtime import DeviceStaging, Runtime  # noqa: E402
from kumo.pytorch.task import Task  # noqa: E402
from proto.workload import CONTRACTS, Workload  # noqa: E402


class GpuSampler:
    """``nvidia-smi`` every 100 ms for one GPU: (time, utilization %, memory MiB)."""

    def __init__(self, index: int) -> None:
        self.samples: list[tuple[float, float, float]] = []
        self._process = subprocess.Popen(
            ["nvidia-smi", "-i", str(index), "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE, text=True,
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self._process.stdout is not None
        for line in self._process.stdout:
            parts = line.strip().split(",")
            if len(parts) == 2:
                self.samples.append((time.perf_counter(), float(parts[0]), float(parts[1])))

    def window(self, begin: float, end: float) -> dict[str, float]:
        inside = [(util, memory) for at, util, memory in self.samples if begin <= at <= end]
        if not inside:
            return {"gpu_util": -1.0, "gpu_memory_mib": -1.0, "gpu_samples": 0}
        return {
            "gpu_util": sum(util for util, _ in inside) / len(inside),
            "gpu_memory_mib": max(memory for _, memory in inside),
            "gpu_samples": len(inside),
        }

    def close(self) -> None:
        self._process.terminate()


class LossModule(nn.Module):
    """The workload's loss as ``forward``, so DDP sees every step."""

    def __init__(self, model: nn.Module, loss: Callable[[nn.Module, Batch], torch.Tensor]) -> None:
        super().__init__()
        self.model = model
        self._loss = loss

    def forward(self, batch: Batch) -> torch.Tensor:
        return self._loss(self.model, batch)


def training_step(name: str, task: Task, device: torch.device, world_size: int) -> Callable[[Batch], None]:
    torch.manual_seed(0)
    if name == "gnn":
        module = LossModule(
            PurchaseGNN(task.output_schema),
            lambda model, batch: nn.functional.binary_cross_entropy_with_logits(model(batch), is_positive(batch)),
        )
    else:
        module = LossModule(
            MaskedValueModel(vocabulary_size(task.manifest)),
            lambda model, batch: model.loss(batch),  # type: ignore[operator]
        )
    module = module.to(device)
    wrapped: nn.Module = (
        DistributedDataParallel(module, device_ids=[device.index], find_unused_parameters=True)
        if world_size > 1 else module
    )
    optimizer = torch.optim.Adam(wrapped.parameters(), lr=1e-3)

    def step(batch: Batch) -> None:
        loss = wrapped(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return step


def cpu_seconds() -> float:
    times = psutil.Process().cpu_times()
    return times.user + times.system


def host_busy_seconds() -> float:
    host = psutil.cpu_times()
    return host.user + host.system + host.nice + getattr(host, "irq", 0.0) + getattr(host, "softirq", 0.0)


def feeder_window(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per feeder over the pass: cores used by feeder + producers, host busy %, RSS and peak."""
    rows = []
    for first, last in zip(before, after, strict=True):
        seconds = max(1e-9, last["time"] - first["time"])
        rows.append({
            "feeder": first["feeder"],
            "host": first["host"],
            "cores": (last["cpu_seconds"] - first["cpu_seconds"]) / seconds,
            "host_busy_percent": 100 * (last["host_busy_seconds"] - first["host_busy_seconds"])
            / seconds / max(1, last["host_cpus"]),
            "host_cpus": last["host_cpus"],
            "rss_gb": last["rss_bytes"] / 2**30,
            "peak_rss_gb": last["peak_rss_bytes"] / 2**30,
            "host_memory_gb": last["host_memory_bytes"] / 2**30,
        })
    return rows


def staged_pass(
    batches: Iterator[Batch],
    *,
    limit: int,
    step: Callable[[Batch], None] | None,
    device: torch.device,
    runtime: Runtime,
    rank: int,
    world_size: int,
    sampler: GpuSampler,
) -> dict[str, Any]:
    staged = DeviceStaging(batches, device)
    if world_size > 1:
        dist.barrier()
    usage = runtime.feeder_usage() if rank == 0 and not runtime.is_local else []
    cpu, host = cpu_seconds(), host_busy_seconds()
    begin = time.perf_counter()
    times = []
    for count, batch in enumerate(staged, start=1):
        if step is not None:
            step(batch)
        times.append(time.perf_counter())
        if count >= limit:
            break
    torch.cuda.synchronize(device)
    times[-1] = end = time.perf_counter()
    cpu, host = cpu_seconds() - cpu, host_busy_seconds() - host
    feeders = feeder_window(usage, runtime.feeder_usage()) if usage else []
    staged.close()
    return {
        "first_batch_seconds": times[0] - begin,
        "batches": len(times),
        "steady_batches_per_second": (len(times) - 1) / (end - times[0]) if len(times) > 1 else 0.0,
        "staging_wait_ms_per_batch": 1000 * staged.stats.wait_seconds / max(1, staged.stats.batches),
        "pin_ms_per_batch": 1000 * staged.stats.pin_seconds / max(1, staged.stats.batches),
        "rank_cores": cpu / (end - begin),
        "host_busy_percent": 100 * host / (end - begin) / (psutil.cpu_count() or 1),
        "feeders": feeders,
        **sampler.window(times[0], end),
    }


def main() -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    on_gpu = os.environ.get("KUMO_BENCH_DEVICE", "") == "cuda"
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0"))) if on_gpu else None
    if device is not None:
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl" if on_gpu else "gloo", device_id=device)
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

            def batches(epoch: int) -> Any:
                return task.batches(
                    **passes, split="train", epoch=epoch, seed=1, shuffle=True, rank=rank,
                    world_size=world_size, output_format="model",
                )

            if device is not None:
                sampler = GpuSampler(device.index)
                common = {"limit": limit, "device": device, "runtime": runtime, "rank": rank,
                          "world_size": world_size, "sampler": sampler}
                load = staged_pass(batches(0), step=None, **common)
                step = training_step(name, task, device, world_size)
                train = staged_pass(batches(1), step=step, **common)
                sampler.close()
                record = {
                    "rank": rank,
                    "setup_seconds": ready - started,
                    "first_batch_seconds": load["first_batch_seconds"],
                    "batches": load["batches"],
                    "steady_batches_per_second": load["steady_batches_per_second"],
                    "load": load,
                    "train": train,
                    "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                }
            else:
                if world_size > 1:
                    dist.barrier()
                begin = time.perf_counter()
                cpu_batches = batches(0)
                times = []
                for count, _ in enumerate(cpu_batches, start=1):
                    times.append(time.perf_counter())
                    if count >= limit:
                        break
                cpu_batches.close()
                end = times[-1]
                record = {
                    "rank": rank,
                    "setup_seconds": ready - started,
                    "first_batch_seconds": times[0] - begin,
                    "batches": len(times),
                    "steady_batches_per_second": (len(times) - 1) / (end - times[0]) if len(times) > 1 else 0.0,
                    "wall_batches_per_second": len(times) / (end - begin),
                }
            record.update({
                "received": runtime.stats.pipes.batches,
                "bytes_per_batch": runtime.stats.pipes.bytes / max(1, runtime.stats.pipes.batches),
                "decode_ms_per_batch": 1000 * runtime.stats.pipes.decode_seconds / max(1, runtime.stats.pipes.batches),
            })
            if world_size > 1:
                dist.barrier()
    out = Path(os.environ["KUMO_GATE_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"rank{rank}.json").write_text(json.dumps(record))
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
