# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Process-wide settings shared by the Kumo packages."""

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

_DEFAULT_SCRATCH_DIR = Path.home() / ".cache" / "kumo-engine"
_configured: Optional[Path] = None


@dataclass(frozen=True)
class ComputeClusterConfig:
    """Select disk-equipped remote nodes and reserve one worker per node.

    Args:
        num_workers: Number of distinct nodes; None selects all eligible nodes.
        worker_root: Persistent absolute directory on each worker's local disk.
        resources: Custom Ray resource reservations required by each worker.
        cpus_per_worker: CPU reservation; None reserves the node's CPU capacity.
    Raises:
        ValueError: If placement counts, resources, or scratch paths are invalid.
    """

    num_workers: int | None = None
    worker_root: str = "/tmp/kumo-compute"
    resources: dict[str, float] | None = None
    cpus_per_worker: float | None = None

    def __post_init__(self) -> None:
        """Validate placement values before submitting any actors.

        Raises:
            ValueError: If any resource reservation or local path is invalid.
        """
        if self.num_workers is not None and (
            type(self.num_workers) is not int or self.num_workers < 1
        ):
            raise ValueError("Worker count must be a positive integer")
        values = list((self.resources or {}).values())
        if self.cpus_per_worker is not None:
            values.append(self.cpus_per_worker)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for value in values
        ):
            raise ValueError("Worker resource reservations must be positive and finite")
        if any(
            not isinstance(name, str)
            or not name
            or name in {"CPU", "GPU", "memory", "object_store_memory"}
            for name in self.resources or {}
        ):
            raise ValueError("Use custom resource names; CPU has its own setting")
        if not Path(self.worker_root).is_absolute() or "://" in self.worker_root:
            raise ValueError("worker_root must be an absolute worker-local directory")


@dataclass(frozen=True)
class ArtifactRoot:
    """Durable cluster storage with optional connector authentication.

    Args:
        location: Local/shared path or object-store URI; connector-relative when
            a connector is supplied.
        connector: File/object-store connector passed unchanged to the runtime.
    """

    location: str
    connector: object | None = None


def configure(*, scratch_dir: Optional[Union[str, "os.PathLike[str]"]] = None) -> None:
    """Sets process-wide settings; call it once, early. `None` leaves a setting unchanged."""
    global _configured
    if scratch_dir is None:
        return
    text = os.fspath(scratch_dir)
    if text.startswith("@") or "://" in text:
        raise ValueError(
            f"scratch_dir must be a local filesystem path, not {text!r} -- "
            "DiskGraph ingest and training read and write it directly.")
    _configured = Path(text).expanduser()


def scratch_dir() -> Path:
    """The local directory DiskGraph ingest, training and prediction work in."""
    return _configured or _DEFAULT_SCRATCH_DIR
