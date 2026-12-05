# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Access the optional Ray dependency and caller-owned runtime."""

from types import ModuleType


def get_ray(*, require_initialized: bool = False) -> ModuleType:
    """Import Ray, optionally requiring an already initialized runtime.

    Args:
        require_initialized: Reject calls before the caller initializes Ray.

    Returns:
        The installed Ray module without starting or modifying its runtime.

    Raises:
        ModuleNotFoundError: Ray or one of its dependencies is missing. Only a
            missing Ray installation receives optional-extra installation help.
        RuntimeError: Initialization was required but Ray is not initialized.
    """
    try:
        import ray
    except ModuleNotFoundError as error:
        if error.name != "ray":
            raise
        raise ModuleNotFoundError(
            "Ray support requires kumo-core[ray] or kumo-engine[cluster].",
            name="ray",
        ) from error
    if require_initialized and not ray.is_initialized():
        raise RuntimeError("Initialize Ray before using cluster operations.")
    return ray


def available_node_cpus() -> dict[str, int]:
    """Read whole, currently unreserved Ray CPUs on each live node.

    Returns:
        Node IDs mapped to whole available CPU scheduling units. This snapshot
        already excludes actor reservations, including the preparation producer.

    Raises:
        ModuleNotFoundError: Ray is unavailable.
        RuntimeError: Ray is uninitialized or its resource query fails.
    """
    get_ray(require_initialized=True)
    from ray._private.state import available_resources_per_node

    return {
        node: max(0, int(resources.get("CPU", 0)))
        for node, resources in available_resources_per_node().items()
    }
