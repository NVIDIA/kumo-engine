# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Feeders as processes on this machine; labels live in pid files."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import kumo.settings
from kumo.pytorch.runtime.cluster import PYTHON, FeederLabels, FeederSpec, LaunchHandle


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return True
    return "\nState:\tZ" not in status


class SubprocessLauncher:
    """``launch`` returns once each process is spawned; the feeder reports its own ports."""

    def __init__(self, state_dir: str | Path | None = None) -> None:
        self._state_dir = Path(state_dir) if state_dir else None
        self._processes: dict[str, subprocess.Popen[bytes]] = {}

    def _dir(self, job_id: str) -> Path:
        root = self._state_dir or Path(kumo.settings.scratch_dir()) / "jobs"
        path = root / job_id / "pids"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def launch(self, specs: Sequence[FeederSpec]) -> list[LaunchHandle]:
        handles = []
        for spec in specs:
            command = [sys.executable if part == PYTHON else part for part in spec.command]
            command += ["--data-root", str(kumo.settings.scratch_dir())]
            process = subprocess.Popen(
                command,
                env={**os.environ, **spec.env},
                stdout=subprocess.DEVNULL,
                start_new_session=True,  # a feeder outlives its driver only by its lease
            )
            handle = LaunchHandle(str(process.pid), spec.labels)
            self._processes[handle.id] = process
            (self._dir(spec.labels.job_id) / f"{spec.labels.name()}.pid").write_text(
                json.dumps({"pid": process.pid, "name": spec.labels.name()})
            )
            handles.append(handle)
        return handles

    def alive(self, handle: LaunchHandle) -> bool:
        process = self._processes.get(handle.id)
        if process is not None:
            return process.poll() is None
        return _alive(int(handle.id))

    def stop(self, handles: Sequence[LaunchHandle]) -> None:
        for handle in handles:
            if self.alive(handle):
                try:
                    os.kill(int(handle.id), signal.SIGTERM)
                except OSError:
                    pass
        deadline = time.monotonic() + 10
        for handle in handles:
            while self.alive(handle) and time.monotonic() < deadline:
                time.sleep(0.05)
            if self.alive(handle):
                try:
                    os.kill(int(handle.id), signal.SIGKILL)
                except OSError:
                    pass
            process = self._processes.pop(handle.id, None)
            if process is not None:
                process.wait()
            (self._dir(handle.labels.job_id) / f"{handle.labels.name()}.pid").unlink(missing_ok=True)

    def find(self, job_id: str) -> list[LaunchHandle]:
        found = []
        for path in sorted(self._dir(job_id).glob("*.pid")):
            record = json.loads(path.read_text())
            if _alive(int(record["pid"])):
                found.append(LaunchHandle(str(record["pid"]), FeederLabels.parse(record["name"])))
            else:
                path.unlink(missing_ok=True)
        return found
