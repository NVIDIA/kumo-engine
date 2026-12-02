# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtimes: where batches are built and how they reach the ranks (prototype, ARCH-04).

The script is the same under every runtime; only the runtime differs::

    runtime = Runtime(cluster=Cluster.subprocess(replicas=2), producers_per_feeder=4)
    with runtime:
        with prepare(contract, dataset, engine) as plan:
            task = plan.materialize(anchors, fit_split="train")
            for batch in task.batches(split="train", rank=r, world_size=w): ...
"""

from kumo.pytorch.runtime.cluster import (
    Cluster,
    FaultPolicy,
    FeederLabels,
    FeederSpec,
    LaunchEvent,
    LaunchHandle,
    Launcher,
    Resources,
)
from kumo.pytorch.runtime.ranks import RankContext, spawn_ranks
from kumo.pytorch.runtime.runtime import (
    Runtime,
    RuntimeConfig,
    RuntimeHandle,
    TaskHandle,
    current_runtime,
    set_runtime,
)
from kumo.pytorch.runtime.staging import DeviceStaging

__all__ = [
    "Cluster",
    "DeviceStaging",
    "FaultPolicy",
    "FeederLabels",
    "FeederSpec",
    "LaunchEvent",
    "LaunchHandle",
    "Launcher",
    "Resources",
    "RankContext",
    "Runtime",
    "RuntimeConfig",
    "RuntimeHandle",
    "TaskHandle",
    "current_runtime",
    "set_runtime",
    "spawn_ranks",
]
