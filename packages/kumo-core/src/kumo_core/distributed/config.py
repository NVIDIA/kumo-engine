# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Placement configuration independent of Engine and Ray imports."""

import math
from dataclasses import dataclass
from pathlib import Path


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
