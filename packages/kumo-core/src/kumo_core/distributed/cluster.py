# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Driver-owned node selection and persistent remote worker lifecycle."""

import logging
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

from .config import ComputeClusterConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ComputeWorker:
    """Driver-side handle for one selected remote node.

    Args:
        node_id: Ray node selected for this worker.
        root: Persistent node-local artifact directory.
        cpus: Total CPU allocation for preparation and replication.
        actor: Ray handle of the persistent artifact worker.
            Engine may supply a receiver that also produces graph/task artifacts.
    """

    node_id: str
    root: str
    cpus: float
    # Ray generates actor methods dynamically; their signatures depend on the adapter.
    actor: Any


class WorkerPool:
    """Own remote workers without importing an SDK or managing Ray lifetime.

    Args:
        config: Node selection and per-worker CPU/storage configuration.
        worker_type: Artifact worker implementation supplied by the SDK.
    """

    def __init__(
        self,
        config: ComputeClusterConfig,
        *,
        worker_type: type,
    ) -> None:
        self.config = config
        self._worker_type = worker_type
        self._workers: list[ComputeWorker] = []
        self._active = False

    @property
    def workers(self) -> tuple[ComputeWorker, ...]:
        """Return immutable placement records for the selected workers."""
        return tuple(self._workers)

    @property
    def actors(self) -> list[Any]:
        """Return worker handles in worker order for direct actor RPCs."""
        return [worker.actor for worker in self._workers]

    def start(self) -> None:
        """Place one persistent worker on each selected node, excluding the driver.

        Raises:
            RuntimeError: If Ray is uninitialized, selection fails, or already active.
            Exception: Propagates actor startup errors after releasing created actors.
        """
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        if self._active:
            raise RuntimeError("Worker pool is already active")
        if not ray.is_initialized():
            raise RuntimeError("Initialize Ray before starting ComputeCluster")
        driver = ray.get_runtime_context().get_node_id()
        nodes = [
            node
            for node in ray.nodes()
            if node["Alive"]
            and node["NodeID"] != driver
            and node["Resources"].get("CPU", 0) > 0
            and (
                self.config.cpus_per_worker is None
                or node["Resources"]["CPU"] >= self.config.cpus_per_worker
            )
            and all(
                node["Resources"].get(key, 0) >= value
                for key, value in (self.config.resources or {}).items()
            )
        ]
        if not nodes or (
            self.config.num_workers is not None and len(nodes) < self.config.num_workers
        ):
            raise RuntimeError(
                "Not enough distinct remote Ray nodes with the requested resources"
            )
        actor_type: Any = ray.remote(self._worker_type)
        with ExitStack() as cleanup:
            cleanup.callback(self.close)
            for node in nodes[: self.config.num_workers]:
                cpus = (
                    node["Resources"]["CPU"]
                    if self.config.cpus_per_worker is None
                    else self.config.cpus_per_worker
                )
                actor = actor_type.options(
                    num_cpus=cpus,
                    resources=self.config.resources or {},
                    scheduling_strategy=NodeAffinitySchedulingStrategy(
                        node["NodeID"], soft=False
                    ),
                    max_restarts=0,
                    max_task_retries=0,
                ).remote(self.config.worker_root)
                self._workers.append(
                    ComputeWorker(node["NodeID"], self.config.worker_root, cpus, actor)
                )
            ray.get([actor.identity.remote() for actor in self.actors], timeout=60)
            self._active = True
            cleanup.pop_all()

    def require_active(self) -> None:
        """Check worker availability.

        Raises:
            RuntimeError: If the cluster has not started or has closed.
        """
        if not self._active or not self._workers:
            raise RuntimeError("Worker pool is closed or inactive")

    def close(self) -> None:
        """Release owned actors; retain cached files and caller-owned Ray runtime."""
        self._active = False
        workers, self._workers = self._workers, []
        if not workers:
            return
        import ray
        from ray.exceptions import RayError

        for worker in workers:
            try:
                ray.kill(worker.actor, no_restart=True)
            except RayError as error:
                logger.error(
                    "Could not release compute worker %s (%s)",
                    worker.node_id,
                    type(error).__name__,
                )
