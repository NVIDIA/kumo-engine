# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Feeders as Ray actors on an existing Ray cluster; labels are actor names.

Each feeder is one detached, named actor (``max_restarts=0``) that runs the feeder command
as its child and exits with it, which frees the actor's CPUs. Detached, because an actor
owned by rank 0 dies with rank 0, and feeders are meant to outlive a silent rank 0 by the
lease (F28). The child gets SIGTERM if the actor's process dies (``PR_SET_PDEATHSIG``).
"""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence

import ray
from ray.util.state import list_actors

from kumo.pytorch.runtime.cluster import (
    PYTHON,
    FeederLabels,
    FeederSpec,
    LaunchEvent,
    LaunchHandle,
)

_PR_SET_PDEATHSIG = 1


def _die_with_parent() -> None:
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)


@ray.remote(max_restarts=0, max_task_retries=0)
class FeederActor:
    """Holds one feeder process; ``run`` returns its exit code, then the actor exits."""

    def __init__(self, command: Sequence[str], env: Mapping[str, str], data_root: str) -> None:
        os.makedirs(data_root, exist_ok=True)
        argv = [sys.executable if part == PYTHON else part for part in command]
        self._process = subprocess.Popen(
            [*argv, "--data-root", data_root],
            env={**os.environ, **env},
            stdout=subprocess.DEVNULL,
            preexec_fn=_die_with_parent,
        )

    def node(self) -> str:
        return ray.get_runtime_context().get_node_id()

    def run(self) -> int:
        code = self._process.wait()
        ray.actor.exit_actor()
        return code


class RayLauncher:
    """``launch`` returns once the actors are created; Ray places them by ``num_cpus`` and
    ``custom_resources`` (e.g. one ``{"feeder_host": 1}`` per feeder node, to spread them)."""

    start_timeout = 300.0

    def __init__(
        self,
        address: str = "auto",
        namespace: str = "kumo-feeders",
        data_root: str = "/tmp/kumo-feeder",
        custom_resources: Mapping[str, float] | None = None,
    ) -> None:
        self.address = address
        self.namespace = namespace
        self.data_root = data_root
        self.custom_resources = dict(custom_resources or {})
        self._runs: dict[str, ray.ObjectRef] = {}

    def _connect(self) -> None:
        """Only the leader launches, so only it becomes a Ray driver, and only when it must."""
        if not ray.is_initialized():
            ray.init(address=self.address, namespace=self.namespace, log_to_driver=False)

    def launch(self, specs: Sequence[FeederSpec]) -> list[LaunchHandle]:
        self._connect()
        handles = []
        for spec in specs:
            name = spec.labels.name()
            actor = FeederActor.options(  # type: ignore[attr-defined]
                name=name,
                namespace=self.namespace,
                lifetime="detached",
                num_cpus=spec.resources.cpus,
                resources=self.custom_resources or None,
            ).remote(spec.command, dict(spec.env), f"{self.data_root}/{name}")
            self._runs[name] = actor.run.remote()
            handles.append(LaunchHandle(name, spec.labels))
        return handles

    def alive(self, handle: LaunchHandle) -> bool:
        run = self._runs.get(handle.id)
        if run is not None:
            ready, _ = ray.wait([run], timeout=0)
            return not ready
        return handle.id in {h.id for h in self.find(handle.labels.job_id)}

    def stop(self, handles: Sequence[LaunchHandle]) -> None:
        self._connect()
        for handle in handles:
            try:
                ray.kill(ray.get_actor(handle.id, namespace=self.namespace), no_restart=True)
            except ValueError:
                pass  # already gone
            self._runs.pop(handle.id, None)

    def find(self, job_id: str) -> list[LaunchHandle]:
        self._connect()
        prefix = FeederLabels.prefix(job_id)
        return [
            LaunchHandle(entry["name"], FeederLabels.parse(entry["name"]))
            for entry in ray.util.list_named_actors(all_namespaces=True)
            if entry["namespace"] == self.namespace and entry["name"].startswith(prefix)
        ]

    def events(self, handles: Sequence[LaunchHandle]) -> Iterator[LaunchEvent]:
        """One poll of the actors' states: ALIVE is running, DEAD is exited with Ray's cause."""
        self._connect()
        wanted = {handle.id: handle for handle in handles}
        for actor in list_actors(filters=[("ray_namespace", "=", self.namespace)], detail=True):
            handle = wanted.get(actor.name)
            if handle is None:
                continue
            if actor.state == "ALIVE":
                yield LaunchEvent(handle, "running", actor.node_id or "")
            elif actor.state == "DEAD":
                yield LaunchEvent(handle, "exited", str(actor.death_cause or ""))
            elif actor.state == "PENDING_CREATION":
                yield LaunchEvent(handle, "unschedulable", "waiting for resources")
