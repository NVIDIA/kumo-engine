# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Instrument an unchanged scale-bench runner on either side of PR600."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import pickle
import runpy
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

logger = logging.getLogger(__name__)
_BATCHES: list[dict[str, int | str]] = []
_OUT = Path()
_PACK_NS = 0
_CONFIGS: list[dict[str, object]] = []


def _stage() -> str:
    """Return the scale-bench stage currently being measured."""
    try:
        return (_OUT / ".stage").read_text().strip()
    except FileNotFoundError:
        return "initialization"


@dataclass
class _TimedPayload:
    payload: Any
    ready_ns: int
    collate_ns: int
    pack_ns: int
    pin_ns: int = 0

    def pin_memory(self) -> _TimedPayload:
        """Pin the original payload and record the staging-copy duration.

        Returns:
            This envelope after delegating to the payload's pinning method.
        """
        start = time.perf_counter_ns()
        self.payload = self.payload.pin_memory()
        self.pin_ns = time.perf_counter_ns() - start
        return self


@dataclass
class _TimedCollate:
    collate: Callable[[Any], Any]

    def __call__(self, batch: Any) -> _TimedPayload:
        start = time.perf_counter_ns()
        packed_before = _PACK_NS
        payload = self.collate(batch)
        ready = time.perf_counter_ns()
        return _TimedPayload(payload, ready, ready - start, _PACK_NS - packed_before)


@dataclass
class _TimedReceiver:
    iterator: Iterator[Any]
    phase: str = "unknown"

    def __getattr__(self, name: str) -> Any:
        return getattr(self.iterator, name)

    def __next__(self) -> Any:
        start = time.perf_counter_ns()
        envelope = next(self.iterator)
        received = time.perf_counter_ns()
        if not isinstance(envelope, _TimedPayload):
            raise TypeError("Expected instrumented worker payload")
        _BATCHES.append(
            {
                "stage": _stage(),
                "phase": self.phase,
                "iterator": id(self),
                "consumer_wait_ns": received - start,
                "ready_to_received_ns": received - envelope.ready_ns,
                "collate_ns": envelope.collate_ns,
                "pack_ns": envelope.pack_ns,
                "pin_ns": envelope.pin_ns,
            }
        )
        return envelope.payload


def _monitor(stop: threading.Event, output: Path) -> None:
    """Sample process-tree resources and cgroup counters until stopped."""
    root = psutil.Process()
    samples = 0
    with output.open("x") as stream:
        while not stop.is_set():
            totals = {"rss_bytes": 0, "fds": 0, "read_bytes": 0, "major_faults": 0}
            pss_bytes = 0
            for process in [root, *root.children(recursive=True)]:
                try:
                    totals["rss_bytes"] += process.memory_info().rss
                    totals["fds"] += process.num_fds()
                    totals["read_bytes"] += process.io_counters().read_bytes
                    stat = Path(f"/proc/{process.pid}/stat").read_text()
                    totals["major_faults"] += int(stat.rsplit(")", 1)[1].split()[9])
                    if samples % 10 == 0:
                        pss_bytes += process.memory_full_info().pss
                except (psutil.NoSuchProcess, ProcessLookupError, FileNotFoundError):
                    logger.debug("Process exited during resource sampling")
            cgroup = next(
                line.split(":", 2)[2]
                for line in Path("/proc/self/cgroup").read_text().splitlines()
                if line.startswith("0::")
            )
            cg = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
            memory_stat = dict(
                line.split() for line in (cg / "memory.stat").read_text().splitlines()
            )
            io_bytes = {"rbytes": 0, "wbytes": 0}
            for line in (cg / "io.stat").read_text().splitlines():
                for entry in line.split()[1:]:
                    key, value = entry.split("=")
                    if key in io_bytes:
                        io_bytes[key] += int(value)
            row = dict(
                cgroup_read_bytes=io_bytes["rbytes"],
                cgroup_write_bytes=io_bytes["wbytes"],
                time_ns=time.perf_counter_ns(),
                main_fds=root.num_fds(),
                stage=_stage(),
                **totals,
                cgroup_memory_bytes=int((cg / "memory.current").read_text()),
                cgroup_memory_peak_bytes=int((cg / "memory.peak").read_text()),
                cgroup_file_bytes=int(memory_stat.get("file", 0)),
                cgroup_anon_bytes=int(memory_stat.get("anon", 0)),
                cgroup_major_faults=int(memory_stat.get("pgmajfault", 0)),
                cgroup_refault_file=int(memory_stat.get("workingset_refault_file", 0)),
            )
            if samples % 10 == 0:
                row["pss_bytes"] = pss_bytes
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            samples += 1
            stop.wait(0.5)


def _install(workers: int, prefetch: int, pin: bool) -> None:
    """Instrument loader boundaries identically on baseline and candidate."""
    import kumo_core.diskgraph.lightning_data as module

    original_init = module._WorkerPoolDataLoader.__init__
    original_next = module._WorkerPoolIterator.__next__
    original_dm_init = module.DiskgraphLightningDataModule.__init__

    def loader_init(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs["collate_fn"] = _TimedCollate(kwargs["collate_fn"])
        original_init(self, *args, **kwargs)

    def next_batch(self: Any) -> Any:
        if self._iterator is not None and not isinstance(
            self._iterator, _TimedReceiver
        ):
            self._iterator = _TimedReceiver(self._iterator, self.phase)
        count = len(_BATCHES)
        start = time.perf_counter_ns()
        result = original_next(self)
        if len(_BATCHES) > count:
            _BATCHES[-1]["fetch_total_ns"] = time.perf_counter_ns() - start
            if hasattr(result, "node_items"):
                _BATCHES[-1]["sampled_nodes"] = sum(
                    int(store.num_nodes or 0) for store in result.node_stores
                )
                _BATCHES[-1]["sampled_edges"] = sum(
                    int(store.edge_index.shape[1])
                    for store in result.edge_stores
                    if "edge_index" in store
                )
                digest = hashlib.sha256()
                for node_type, store in result.node_items():
                    if "input_id" in store:
                        digest.update(node_type.encode())
                        digest.update(store.input_id.numpy().tobytes())
                _BATCHES[-1]["seed_signature"] = digest.hexdigest()
        return result

    def dm_init(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs.update(num_workers=workers, prefetch_factor=prefetch, pin_memory=pin)
        kwargs["runtime_options"] = {
            **(kwargs.get("runtime_options") or {}),
            "neg_rnd_seed": 7,
        }
        _CONFIGS.append(
            {
                key: kwargs.get(key)
                for key in (
                    "base_seed",
                    "runtime_options",
                    "train_batch_size",
                    "eval_batch_size",
                    "num_workers",
                    "prefetch_factor",
                    "pin_memory",
                    "task_type",
                )
            }
        )
        original_dm_init(self, *args, **kwargs)

    module._WorkerPoolDataLoader.__init__ = loader_init
    module._WorkerPoolIterator.__next__ = next_batch
    module.DiskgraphLightningDataModule.__init__ = dm_init
    if hasattr(module, "unpack_hetero_batch"):
        import kumo_core.diskgraph.packed_loader as packed_module

        original_pack = packed_module.pack_hetero_batch
        original_unpack = module.unpack_hetero_batch

        def pack(*args: Any, **kwargs: Any) -> Any:
            global _PACK_NS
            start = time.perf_counter_ns()
            result = original_pack(*args, **kwargs)
            _PACK_NS += time.perf_counter_ns() - start
            return result

        def unpack(batch: Any) -> Any:
            start = time.perf_counter_ns()
            result = original_unpack(batch)
            _BATCHES[-1]["unpack_ns"] = time.perf_counter_ns() - start
            return result

        packed_module.pack_hetero_batch = pack
        module.unpack_hetero_batch = unpack


def _freeze_training_table(path: Path) -> None:
    """Reuse identical prepared labels and splits for every measured trial."""
    from kumo.engine import PredictiveQuery

    original = PredictiveQuery.generate_training_table

    def generate(self: Any, snapshot: Any, *args: Any, **kwargs: Any) -> Any:
        if path.exists():
            with path.open("rb") as stream:
                table = pickle.load(stream)
            if table.query != self.query:
                raise ValueError("Frozen training table belongs to a different query")
            return table
        table = original(self, snapshot, *args, **kwargs)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            pickle.dump(table, stream)
        return table

    PredictiveQuery.generate_training_table = generate


def main() -> None:
    """Run scale-bench with loader instrumentation and persist raw evidence.

    Raises:
        ValueError: If worker or prefetch counts are not positive.
        SystemExit: If the underlying runner fails or its arguments are invalid.
    """
    global _OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--prefetch", type=int, required=True)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--profile-out", type=Path, required=True)
    parser.add_argument("--training-table-cache", type=Path)
    args, forwarded = parser.parse_known_args()
    if args.workers < 1 or args.prefetch < 1:
        raise ValueError("workers and prefetch must be positive")
    if forwarded and forwarded[0] == "--":
        forwarded.pop(0)
    _OUT = Path(forwarded[forwarded.index("--out") + 1])
    args.profile_out.mkdir(parents=True, exist_ok=False)
    _install(args.workers, args.prefetch, args.pin_memory)
    if args.training_table_cache is not None:
        _freeze_training_table(args.training_table_cache)
    import diskgraph
    import kumo_core
    import torch

    metadata = {
        "command": sys.argv,
        "core_file": kumo_core.__file__,
        "diskgraph_file": diskgraph.__file__,
        "torch": torch.__version__,
        "workers": args.workers,
        "prefetch": args.prefetch,
        "pin_memory": args.pin_memory,
        "pid": os.getpid(),
        "cgroup": Path("/proc/self/cgroup").read_text(),
    }
    (args.profile_out / "environment.json").write_text(json.dumps(metadata, indent=2))
    stop = threading.Event()
    executor = ThreadPoolExecutor(max_workers=1)
    monitor = executor.submit(_monitor, stop, args.profile_out / "resources.jsonl")
    sys.path.insert(0, str(args.runner.resolve().parent))
    sys.argv = [str(args.runner), *forwarded]
    try:
        runpy.run_path(str(args.runner), run_name="__main__")
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            gpu = {
                "device": torch.cuda.get_device_name(0),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            (args.profile_out / "cuda.json").write_text(json.dumps(gpu, indent=2))
        stop.set()
        executor.shutdown(wait=True)
        monitor.result()
        (args.profile_out / "loader-configs.json").write_text(
            json.dumps(_CONFIGS, indent=2, default=str)
        )
        with (args.profile_out / "batches.jsonl").open("x") as stream:
            for batch in _BATCHES:
                stream.write(json.dumps(batch) + "\n")


if __name__ == "__main__":
    # The runner replaces __main__; IPC envelopes need a stable import name.
    import profile_run

    profile_run.main()
