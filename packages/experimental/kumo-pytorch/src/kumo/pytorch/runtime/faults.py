# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deliberate faults for the gate's must-fail controls and the fault drills (prototype only).

``KUMO_PROTO_FAULT=broken_resume`` makes producers resume one batch late;
``KUMO_PROTO_FAULT=k_dealing`` makes producers deal chunk ``c`` shifted by ``c mod K``.
Both act only on the remote path, so the gate must catch them against `Runtime.local()`.

Drill hooks read flag files in ``KUMO_PROTO_DRILL_DIR``, which a drill creates mid-pass:
``drop-stream.rank<r>`` (claimed once: that rank closes one stream's socket),
``cut.rank<r>.slot<s>`` (rank r can't reach slot s while it exists) and
``lose-stop.slot<s>`` (the leader's stop of slot s's old incarnation is lost).
Events from the leader and the ranks go to ``events.jsonl`` there.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


def active(name: str) -> bool:
    return name in os.environ.get("KUMO_PROTO_FAULT", "").split(",")


def _drill_dir() -> Path | None:
    root = os.environ.get("KUMO_PROTO_DRILL_DIR")
    return Path(root) if root else None


def flag(name: str) -> bool:
    root = _drill_dir()
    return root is not None and (root / name).exists()


def claim(name: str) -> bool:
    """True once for each time a drill creates the flag ``name``."""
    root = _drill_dir()
    if root is None:
        return False
    try:
        os.rename(root / name, root / f"{name}.claimed.{os.getpid()}.{time.monotonic_ns()}")
    except OSError:
        return False
    return True


def record(kind: str, **fields: object) -> None:
    """Append one event (wall time, pid, kind, fields) to the drill's event log."""
    root = _drill_dir()
    if root is None:
        return
    line = json.dumps({"time": time.time(), "pid": os.getpid(), "kind": kind, **fields}, default=str)
    with open(root / "events.jsonl", "a") as log:
        log.write(line + "\n")
