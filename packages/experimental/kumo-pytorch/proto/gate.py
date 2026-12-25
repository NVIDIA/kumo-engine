# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the gate script under a runtime with W real processes, and compare runs byte for byte."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import torch

from kumo.pytorch.api import Batch

PACKAGE = Path(__file__).resolve().parents[1]
SCRIPT = PACKAGE / "proto" / "gate_script.py"
LOCAL: Mapping[str, Any] = {"cluster": {"kind": "local"}}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run(
    root: Path,
    out: Path,
    *,
    contract: str,
    world_size: int,
    runtime: Mapping[str, Any] = LOCAL,
    env: Mapping[str, str] | None = None,
    timeout: float = 1800,
    script: Path = SCRIPT,
) -> list[dict[str, Any]]:
    """Run the gate script once (``torchrun`` for W > 1); return every rank's record."""
    environment = {
        **os.environ,
        "KUMO_GATE_ROOT": str(root),
        "KUMO_GATE_OUT": str(out),
        "KUMO_GATE_CONTRACT": contract,
        "KUMO_RUNTIME": json.dumps(runtime),
        "PYTHONPATH": str(PACKAGE),
        "OMP_NUM_THREADS": "1",
        **(env or {}),
    }
    if world_size == 1:
        command = [sys.executable, str(script)]
    else:
        command = [
            sys.executable, "-m", "torch.distributed.run",
            f"--nproc-per-node={world_size}",
            f"--master-port={_free_port()}",
            str(script),
        ]
    done = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=timeout)
    if done.returncode != 0:
        raise RuntimeError(
            f"gate script failed ({done.returncode}) for {runtime}:\n{done.stderr[-6000:]}"
        )
    return [
        torch.load(out / f"rank{rank}.pt", weights_only=False) for rank in range(world_size)
    ]


def _bytes(tensor: torch.Tensor) -> bytes:
    if tensor.numel() == 0:
        return b""
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def assert_identical(actual: object, expected: object, path: str = "batch") -> None:
    """Every tensor's dtype, shape and bytes; every metadata field; dict key order."""
    assert type(actual) is type(expected), f"{path}: {type(actual)} != {type(expected)}"
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert actual.dtype == expected.dtype, f"{path}: dtype"
        assert actual.shape == expected.shape, f"{path}: shape {actual.shape} != {expected.shape}"
        assert _bytes(actual) == _bytes(expected), f"{path}: bytes"
    elif isinstance(expected, pa.Array | pa.ChunkedArray):
        assert actual.equals(expected), path  # type: ignore[union-attr]
    elif isinstance(expected, Batch):
        assert isinstance(actual, Batch)
        for name in ("inputs", "targets", "metadata"):
            assert_identical(getattr(actual, name), getattr(expected, name), f"{path}.{name}")
    elif isinstance(expected, Mapping):
        assert isinstance(actual, Mapping)
        assert list(actual) == list(expected), f"{path}: keys {list(actual)} != {list(expected)}"
        for key in expected:
            assert_identical(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list | tuple):
        assert isinstance(actual, Sequence)
        assert len(actual) == len(expected), f"{path}: length {len(actual)} != {len(expected)}"
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            assert_identical(left, right, f"{path}[{index}]")
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def compare(remote: Sequence[Mapping[str, Any]], local: Sequence[Mapping[str, Any]]) -> int:
    """Assert two runs saw the same thing on every rank; returns the batches compared."""
    assert len(remote) == len(local)
    compared = 0
    for rank, (actual, expected) in enumerate(zip(remote, local, strict=True)):
        assert actual["fingerprints"] == expected["fingerprints"], f"rank {rank}: fingerprints"
        assert actual["fitted_state"] == expected["fitted_state"], f"rank {rank}: fitted state"
        assert_identical(actual["batches"], expected["batches"], f"rank{rank}.batches")
        compared += len(expected["batches"])
    steps = {len(record["batches"]) for record in local}
    assert len(steps) == 1, f"ranks took different numbers of steps: {steps}"
    return compared
