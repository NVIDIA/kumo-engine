# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launchers by name (the entry-point group ``kumo.pytorch.launchers`` later)."""

from __future__ import annotations

from collections.abc import Callable

from kumo.pytorch.runtime.cluster import Launcher

_REGISTRY: dict[str, Callable[..., Launcher]] = {}


def register_launcher(name: str, factory: Callable[..., Launcher]) -> None:
    _REGISTRY[name] = factory


def get_launcher(name: str, **options: object) -> Launcher:
    """Built-in launchers import their platform's client only when chosen."""
    if not _REGISTRY:
        from kumo.pytorch.runtime.launchers.subprocess import SubprocessLauncher

        register_launcher("subprocess", SubprocessLauncher)
    if name not in _REGISTRY and name in ("ray", "k8s", "ec2"):
        module = __import__(f"kumo.pytorch.runtime.launchers.{name}", fromlist=["_"])
        register_launcher(name, getattr(module, {"ray": "RayLauncher", "k8s": "K8sLauncher", "ec2": "Ec2Launcher"}[name]))
    return _REGISTRY[name](**options)
