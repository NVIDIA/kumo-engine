# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fault drills (prototype plan §4.4): strike a running W-rank job mid-epoch, then compare.

A `Drill` runs ``proto/drill_script.py`` under ``torchrun`` in the background against
a subprocess cluster whose roster lives in a file store, and gives the kill hooks:
kill or pause a feeder or a producer (pids from the roster), and raise the rank-side
and leader-side flags `kumo.pytorch.runtime.faults` reads. Events from the leader, the
ranks and the drill itself land in one ``events.jsonl``, so recovery is timed on one clock.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from kumo.pytorch.runtime import wire
from kumo.pytorch.runtime.channels import get_channel
from kumo.pytorch.runtime.launchers.subprocess import SubprocessLauncher
from kumo.pytorch.runtime.roster import Roster, RosterStore
from kumo.pytorch.runtime.store import open_store
from proto.gate import PACKAGE

DRILL_SCRIPT = PACKAGE / "proto" / "drill_script.py"
#: Small batches, so an epoch has enough of them for a strike to land mid-pass.
BATCH_SIZE = 8

#: Fast enough for a drill: suspect on the first missed heartbeat, replace after 3 in 10 s.
POLICY: Mapping[str, object] = {
    "lease_grace": "20s",
    "suspect_window": "10s",
    "hedge_after": "2s",
    "heartbeat": "0.5s",
    "rpc_timeout": "1s",
    "strikes": 3,
}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class Drill:
    root: Path  # the workload root
    out: Path
    contract: str
    job_id: str
    world_size: int = 2
    feeders: int = 2
    producers: int = 2
    step: float = 0.2
    batch_size: int = BATCH_SIZE
    policy: Mapping[str, object] = field(default_factory=lambda: dict(POLICY))
    cluster: Mapping[str, object] = field(default_factory=lambda: {"kind": "subprocess"})
    store_uri: str = ""  # default: a file store under ``out``
    notebook: bool = False  # the script is the kernel and leader; spawn_ranks runs the ranks
    process: subprocess.Popen[bytes] | None = None

    @property
    def store(self) -> str:
        return self.store_uri or f"file://{self.out / 'store'}"

    @property
    def flags(self) -> Path:
        return self.out / "drill"

    def runtime(self) -> dict[str, Any]:
        return {
            "cluster": {
                **self.cluster,
                "replicas": self.feeders,
                "channels": ["tcp"],
                "store": self.store,
                "job_id": self.job_id,
                "policy": dict(self.policy),
            },
            "producers_per_feeder": self.producers,
            "channels": ["tcp"],
            "prefetch": "1",  # about two batches in flight per stream: a strike lands mid-pass
        }

    # -- running ------------------------------------------------------------------------
    def start(self, *, max_restarts: int = 0) -> None:
        self.flags.mkdir(parents=True, exist_ok=True)
        environment = {
            **os.environ,
            "KUMO_GATE_ROOT": str(self.root),
            "KUMO_GATE_OUT": str(self.out),
            "KUMO_GATE_CONTRACT": self.contract,
            "KUMO_RUNTIME": json.dumps(self.runtime()),
            "KUMO_DRILL_STEP": str(self.step),
            "KUMO_DRILL_BATCH_SIZE": str(self.batch_size),
            "KUMO_PROTO_DRILL_DIR": str(self.flags),
            "PYTHONPATH": str(PACKAGE),
            "OMP_NUM_THREADS": "1",
        }
        if self.notebook:
            environment["KUMO_DRILL_NOTEBOOK"] = str(self.world_size)
        command = [sys.executable, str(DRILL_SCRIPT)] if self.notebook else [
            sys.executable, "-m", "torch.distributed.run",
            f"--nproc-per-node={self.world_size}",
            "--rdzv-backend=c10d",
            f"--rdzv-endpoint=127.0.0.1:{_free_port()}",
            f"--max-restarts={max_restarts}",
            f"--rdzv-id={self.job_id}",
            str(DRILL_SCRIPT),
        ]
        log = open(self.out / "torchrun.log", "ab")
        self.process = subprocess.Popen(
            command, env=environment, stdout=log, stderr=log, start_new_session=True
        )
        self.mark("job started")

    def finish(self, timeout: float = 600) -> list[dict[str, Any]]:
        assert self.process is not None
        try:
            code = self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.cleanup()
            raise
        if code != 0:
            tail = (self.out / "torchrun.log").read_text()[-6000:]
            raise RuntimeError(f"drill job failed ({code}):\n{tail}")
        return [
            torch.load(self.out / f"rank{rank}.pt", weights_only=False)
            for rank in range(self.world_size)
        ]

    def kill_job(self) -> None:
        """SIGKILL torchrun and every rank: the whole job dies, feeders keep their leases."""
        assert self.process is not None
        pids = [self.rank_pid(rank) for rank in range(self.world_size)]
        os.killpg(self.process.pid, signal.SIGKILL)
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        self.process.wait()

    def cleanup(self) -> None:
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except OSError:
                pass
        if self.cluster.get("kind") != "subprocess":
            return
        launcher = SubprocessLauncher(self.root / "kumo" / "jobs")
        for handle in launcher.find(self.job_id):
            try:
                os.killpg(int(handle.id), signal.SIGCONT)
            except OSError:
                pass
        launcher.stop(launcher.find(self.job_id))

    # -- watching -----------------------------------------------------------------------
    def steps(self, rank: int) -> list[tuple[int, float]]:
        path = self.out / f"rank{rank}" / "steps.jsonl"
        if not path.exists():
            return []
        return [
            (int(line["batch"]), float(line["time"]))
            for line in map(json.loads, path.read_text().splitlines())
        ]

    def progress(self, rank: int) -> int:
        steps = self.steps(rank)
        return steps[-1][0] if steps else 0

    def wait_progress(self, rank: int, batches: int, timeout: float = 180) -> None:
        deadline = time.monotonic() + timeout
        while self.progress(rank) < batches:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError("the drill job ended before the strike")
            if time.monotonic() > deadline:
                raise TimeoutError(f"rank {rank} took fewer than {batches} batches in {timeout}s")
            time.sleep(0.05)

    def rank_pid(self, rank: int) -> int:
        return int((self.out / f"rank{rank}" / "pid").read_text())

    def events(self, kind: str | None = None, **match: object) -> list[dict[str, Any]]:
        path = self.flags / "events.jsonl"
        if not path.exists():
            return []
        found = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return [
            event for event in found
            if (kind is None or event["kind"] == kind)
            and all(event.get(key) == value for key, value in match.items())
        ]

    def wait_event(self, kind: str, timeout: float = 90, **match: object) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while not (found := self.events(kind, **match)):
            if time.monotonic() > deadline:
                raise TimeoutError(f"no {kind!r} event matching {match} in {timeout}s")
            time.sleep(0.1)
        return found[0]

    def mark(self, kind: str, **fields: object) -> float:
        now = time.time()
        self.flags.mkdir(parents=True, exist_ok=True)
        with open(self.flags / "events.jsonl", "a") as log:
            log.write(json.dumps({"time": now, "pid": os.getpid(), "kind": kind, **fields}) + "\n")
        return now

    def stall(self, since: float) -> float:
        """The longest wait any rank had for a batch after ``since``, beyond its usual step."""
        worst = 0.0
        for rank in range(self.world_size):
            times = [t for _, t in self.steps(rank)]
            gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
            usual = statistics.median(gaps) if gaps else 0.0
            after = [b - max(a, since) for a, b in zip(times, times[1:], strict=False) if b > since]
            if after:
                worst = max(worst, max(after) - usual)
        return round(worst, 2)

    # -- the kill hooks -----------------------------------------------------------------
    def roster(self) -> Roster:
        store = open_store(self.store)
        assert store is not None
        roster = RosterStore(store, self.job_id).latest()
        assert roster is not None, "no roster yet"
        return roster

    def wait_roster(self, timeout: float = 120) -> Roster:
        deadline = time.monotonic() + timeout
        while True:
            try:
                roster = self.roster()
                if all(record.state == "ready" for record in roster.slots):
                    return roster
            except AssertionError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("the roster never had every slot ready")
            time.sleep(0.1)

    def feeder_pid(self, slot: int) -> int:
        record = self.roster().slot(slot)
        assert record is not None
        return int(record.report["pid"])  # type: ignore[call-overload]

    def producer(self, slot: int, index: int) -> Mapping[str, Any]:
        record = self.roster().slot(slot)
        assert record is not None
        return record.report["producers"][index]  # type: ignore[index,no-any-return]

    def flag(self, name: str) -> None:
        self.flags.mkdir(parents=True, exist_ok=True)
        (self.flags / name).touch()

    def unflag(self, name: str) -> None:
        (self.flags / name).unlink(missing_ok=True)


def probe_fenced(endpoint: str, generation: int, timeout: float = 10) -> BaseException | None:
    """Open a stream on a (zombie) producer as a rank holding ``generation`` would.

    Returns the error the producer answered with (a `wire.FencedError` when fencing
    works), or None if it accepted the stream.
    """
    pipe = get_channel("tcp").connect(endpoint).open(
        {"mode": "deal", "task": "probe", "generation": generation}
    )
    result: list[BaseException | None] = []

    def receive() -> None:
        message = pipe.recv()
        if message is None or message.kind != wire.ERROR:
            result.append(None)
            return
        try:
            wire.raise_remote(message.header["reply"])
        except BaseException as error:
            result.append(error)

    reader = threading.Thread(target=receive, daemon=True)
    reader.start()
    reader.join(timeout)
    pipe.close()
    if not result:
        raise TimeoutError("the probed producer did not answer")
    return result[0]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return "\nState:\tZ" not in Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return True


def summary(drill: Drill, name: str, fault: float, **fields: object) -> dict[str, object]:
    """One drill's row for RESULTS-ft.md, appended to ``KUMO_DRILL_REPORT`` when set."""
    row: dict[str, object] = {"drill": name, "workload": drill.contract, "stall_s": drill.stall(fault), **fields}
    report = os.environ.get("KUMO_DRILL_REPORT")
    if report:
        with open(report, "a") as log:
            log.write(json.dumps(row, default=str) + "\n")
    return row


def events_after(drill: Drill, since: float, kinds: Sequence[str]) -> list[dict[str, Any]]:
    return [event for event in drill.events() if event["time"] >= since and event["kind"] in kinds]
