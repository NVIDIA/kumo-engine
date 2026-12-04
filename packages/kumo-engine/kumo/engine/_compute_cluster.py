# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Remote preparation with a serial producer and bounded streaming replicas."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from kumoapi.data_source import (
    ADLSAmbientIdentityConfig,
    DatabricksAuthenticationKind,
    GoogleAmbientAuthentication,
    S3AmbientAuthentication,
)

from kumo.engine._artifact_publishers import ingest_table
from kumo.engine._artifact_repository import (
    _DOWNLOAD_WORKERS,
    ArtifactEvent,
    ArtifactHandle,
    ArtifactRepository,
)
from kumo.engine._mlops import MLOps, resolve
from kumo.engine._scratch import get_scratch_dir, scoped_scratch_dir
from kumo.engine.connector.base import Connector
from kumo.engine.pquery.training_table import TrainingTable, _table_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ComputeClusterConfig:
    """Configure preparation on an already initialized multi-node Ray cluster.

    Args:
        mlops: Shared artifact settings with snapshots and training tables enabled.
        replica_connector: Connector to the same root using read-only access. Required
            when the publisher carries explicit credentials; otherwise worker-local
            ambient authentication may be shared.

    Raises:
        ValueError: Required artifact storage is disabled.
        TypeError: mlops is not MLOps settings.
    """

    mlops: MLOps
    replica_connector: Connector | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mlops, MLOps):
            raise TypeError("compute_cluster.mlops must be kumo.MLOps settings.")
        publisher = self.mlops.root.connector
        reader = self.replica_connector
        principal = publisher._principal
        ambient = principal is None or (
            isinstance(principal.config, ADLSAmbientIdentityConfig)
            or isinstance(
                getattr(principal.config, "authentication", None),
                (S3AmbientAuthentication, GoogleAmbientAuthentication),
            )
            or getattr(principal.config, "authentication", None)
            == DatabricksAuthenticationKind.AMBIENT
        )
        same_identity = (
            principal is not None
            and reader is not None
            and reader._principal is not None
            and reader._principal.config == principal.config
            and reader._principal.credentials == principal.credentials
        )
        if not ambient and (reader is None or same_identity):
            raise ValueError(
                "Explicit publisher credentials or roles require a separate "
                "replica_connector with read-only access."
            )
        if reader is not None and (
            reader.source_type != publisher.source_type
            or reader.config != publisher.config
            or (
                principal is not None
                and reader._principal is not None
                and getattr(principal.config, "connection", None)
                != getattr(reader._principal.config, "connection", None)
            )
        ):
            raise ValueError("replica_connector must address the same artifact root.")
        if not {"snapshot", "training_table"} <= self.mlops.kinds:
            raise ValueError(
                "ComputeCluster needs snapshot and training_table storage."
            )


def _ray() -> Any:
    try:
        import ray
    except ImportError as error:
        raise ImportError("Cluster preparation needs kumo-engine[cluster].") from error
    return ray


class _Replica:
    def __init__(self, connector: Connector, path: str, uri: str, scratch: str) -> None:
        import kumo.settings

        kumo.settings.configure(scratch_dir=scratch)
        settings = MLOps(
            (connector, path),
            tracking=None,
            store=False,
            on_error="raise",
        )
        object.__setattr__(settings, "root", replace(settings.root, _uri=uri))
        self.repo = ArtifactRepository(settings)
        self.originals: dict[ArtifactHandle, Path] = {}

    def ready(self) -> bool:
        return True

    def receive(self, event: ArtifactEvent) -> None:
        self.repo.receive(event)

    def prepare(self, handle: ArtifactHandle, local: str | None = None) -> None:
        if local is not None:
            self.originals[handle] = Path(local)
        self.repo.load(handle, self.originals.get(handle))

    def load(self, handle: ArtifactHandle) -> Any:
        if handle.path != self.repo._path(handle.kind, handle.key):
            raise ValueError("Artifact handle is outside the configured artifact root.")
        return self.repo.load(handle, self.originals.get(handle))


class _Producer:
    def __init__(self, settings: MLOps, scratch: str, reader: Connector) -> None:
        import kumo.settings

        kumo.settings.configure(scratch_dir=scratch)
        self.settings = settings
        self.reader = reader
        self.scratch = scratch
        self.replicas: dict[str, Any] = {}
        self.rows: dict[ArtifactHandle, Any] = {}
        self.pending: list[Any] = []
        self._notification_lock = threading.Lock()
        self.max_pending = 16

    def replica_for(self, node: str) -> Any:
        from ray.util.scheduling_strategies import (
            NodeAffinitySchedulingStrategy,
        )

        ray = _ray()
        existing = self.replicas.get(node)
        if existing is not None:
            try:
                ray.get(existing.ready.remote())
                return existing
            except ray.exceptions.RayActorError:
                logger.warning("Replacing failed artifact replica on node %s", node)
                del self.replicas[node]
        actor = (
            ray.remote(_Replica)
            .options(
                num_cpus=0,
                max_restarts=0,
                max_concurrency=_DOWNLOAD_WORKERS,
                scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False),
            )
            .remote(
                self.reader,
                self.settings.root.path,
                self.settings.root._uri,
                self.scratch,
            )
        )
        try:
            ray.get(actor.ready.remote())
        except BaseException:
            ray.kill(actor, no_restart=True)
            raise
        self.replicas[node] = actor
        return actor

    def register(self) -> dict[str, Any]:
        live = {node["NodeID"] for node in _ray().nodes() if node["Alive"]}
        for node in self.replicas.keys() - live:
            del self.replicas[node]
        for node in live:
            self.replica_for(node)
        return self.replicas

    def _notify(self, event: ArtifactEvent) -> None:
        ray = _ray()
        producer_node = ray.get_runtime_context().get_node_id()
        with self._notification_lock:
            for node, replica in self.replicas.items():
                if node == producer_node:
                    continue
                self.pending.append(replica.receive.remote(event))
                if len(self.pending) >= self.max_pending:
                    done, self.pending = ray.wait(self.pending, num_returns=1)
                    ray.get(done)

    def _finish(self, artifact: Any, targets: dict[str, Any]) -> ArtifactHandle:
        ray = _ray()
        handle = artifact._artifact_handle
        if not isinstance(handle, ArtifactHandle):
            raise TypeError("Producer did not publish a pinned artifact.")
        ray.get(self.pending)
        self.pending.clear()
        local = str(
            artifact.index_path
            if handle.kind == "snapshot"
            else (
                artifact._ingested_path
                if handle.kind == "ingested_training_table"
                else artifact.staging_dir
            )
        )
        producer_node = ray.get_runtime_context().get_node_id()
        ray.get(
            [
                replica.prepare.remote(handle, local if node == producer_node else None)
                for node, replica in targets.items()
            ]
        )
        return handle

    def snapshot(
        self, graph: Any, precision: str, record_sources: bool
    ) -> ArtifactHandle:
        self.pending.clear()
        targets = dict(self.register())
        with scoped_scratch_dir(get_scratch_dir().resolve()):
            artifact = graph._snapshot_in_root(
                precision, record_sources, self.settings, (), self._notify
            )
        return self._finish(artifact, targets)

    def table(self, query: Any, snapshot: ArtifactHandle, plan: Any) -> ArtifactHandle:
        replica = self.replica_for(_ray().get_runtime_context().get_node_id())
        local_snapshot = _ray().get(replica.load.remote(snapshot))

        def reuse(table: TrainingTable, seed: int | None) -> TrainingTable | None:
            key = _table_id(table, local_snapshot, seed, None, custom=False)
            repo = ArtifactRepository(self.settings)
            handle = repo.lookup("training_table", key)
            if handle is None:
                return None
            loaded = self.rows.get(handle)
            if loaded is None:
                loaded = repo.load(handle)
            assert isinstance(loaded, TrainingTable)
            return loaded

        artifact = query._generate_training_table(
            local_snapshot, plan, self.settings, reuse
        )
        handle = ArtifactRepository(self.settings).publish_tt_rows(artifact)
        self.rows[handle] = replace(artifact, _artifact_handle=handle)
        return handle

    def ingest(
        self, rows: ArtifactHandle, snapshot: ArtifactHandle, tt_id: str
    ) -> ArtifactHandle:
        self.pending.clear()
        targets = dict(self.register())
        replica = self.replica_for(_ray().get_runtime_context().get_node_id())
        local_snapshot = _ray().get(replica.load.remote(snapshot))
        table = self.rows.get(rows)
        if table is None:
            table = ArtifactRepository(self.settings).load(rows)
        artifact = ingest_table(
            table, local_snapshot, self.settings, tt_id, self._notify
        )
        return self._finish(artifact, targets)

    def shutdown(self) -> None:
        for actor in self.replicas.values():
            _ray().kill(actor, no_restart=True)
        self.replicas.clear()


class _Loader:
    """Route loads without exporting producer operations to caller tasks.

    Args:
        producer: Internal producer actor used to locate node-local replicas.
    """

    def __init__(self, producer: Any) -> None:
        self.producer = producer

    def load(self, node: str, handle: ArtifactHandle) -> Any:
        """Restore an artifact on the requesting node through its replica.

        Args:
            node: Ray node ID of the requesting task.
            handle: Pinned artifact reference to restore.

        Returns:
            A verified node-local snapshot or training table.
        """
        ray = _ray()
        replica = ray.get(self.producer.replica_for.remote(node))
        return ray.get(replica.load.remote(handle))


@dataclass(frozen=True)
class ComputeClusterHandle:
    """Serializable actor reference for loading pinned artifacts on worker nodes."""

    _loader: Any

    def load(self, handle: ArtifactHandle) -> Any:
        """Load an artifact locally, registering newly joined nodes on demand.

        Args:
            handle: A snapshot or training table's artifact_handle.

        Returns:
            A complete node-local snapshot or training table.

        Raises:
            ValueError: Committed contents fail compatibility or integrity checks.
        """
        ray = _ray()
        node = ray.get_runtime_context().get_node_id()
        return ray.get(self._loader.load.remote(node, handle))


class ComputeCluster:
    """Process-owned remote producer; concurrent matching requests share a future."""

    def __init__(self, config: ComputeClusterConfig) -> None:
        ray = _ray()
        if not ray.is_initialized():
            raise RuntimeError("Initialize Ray before configuring compute_cluster.")
        driver = ray.get_runtime_context().get_node_id()
        workers = [
            node["NodeID"]
            for node in ray.nodes()
            if node["Alive"]
            and node["NodeID"] != driver
            and node["Resources"].get("CPU", 0) >= 1
        ]
        if not workers:
            raise RuntimeError(
                "ComputeCluster requires a CPU node other than the driver."
            )
        self.config = config
        self._lock = threading.Lock()
        self._inflight: dict[tuple, Future] = {}
        self._workers = workers
        self._broken = False
        self._closed = False
        self._start_producer()

    def _start_producer(self) -> None:
        from ray.util.scheduling_strategies import (
            In,
            NodeLabelSchedulingStrategy,
        )

        ray = _ray()
        nodes = [node for node in ray.nodes() if node["NodeID"] in self._workers]
        node_label = next(
            (
                key
                for key in ("ray.io/node-id", "ray.io/node_id")
                if nodes
                and all(
                    node.get("Labels", {}).get(key) == node["NodeID"] for node in nodes
                )
            ),
            None,
        )
        if node_label is None:
            raise RuntimeError("Remote CPU nodes must expose Ray node-ID labels.")
        settings = replace(
            self.config.mlops,
            tracking=None,
            registry=None,
            on_error="raise",
            store=("snapshot", "training_table"),
        )
        self.producer = (
            ray.remote(_Producer)
            .options(
                num_cpus=1,
                max_restarts=0,
                scheduling_strategy=NodeLabelSchedulingStrategy(
                    {node_label: In(*self._workers)}
                ),
            )
            .remote(
                settings,
                str(get_scratch_dir().resolve()),
                self.config.replica_connector or settings.root.connector,
            )
        )
        try:
            ray.get(self.producer.register.remote(), timeout=180)
            loader = (
                ray.remote(_Loader)
                .options(num_cpus=0, max_restarts=0, max_concurrency=16)
                .remote(self.producer)
            )
        except BaseException:
            ray.kill(self.producer, no_restart=True)
            raise
        self.handle = ComputeClusterHandle(loader)
        self._broken = False

    def _recover(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "ComputeCluster is shut down; configure a new cluster."
                )
            if self._broken:
                ray = _ray()
                driver = ray.get_runtime_context().get_node_id()
                workers = [
                    node["NodeID"]
                    for node in ray.nodes()
                    if node["Alive"]
                    and node["NodeID"] != driver
                    and node["Resources"].get("CPU", 0) >= 1
                ]
                if not workers:
                    raise RuntimeError("No remote CPU node available for preparation.")
                self._workers = workers
                # A replica failure can leave the old producer alive on its CPU.
                ray.kill(self.handle._loader, no_restart=True)
                ray.kill(self.producer, no_restart=True)
                self._start_producer()

    def _coalesce(
        self, key: tuple, operation: Callable[[Any, ComputeClusterHandle], Any]
    ) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "ComputeCluster is shut down; configure a new cluster."
                )
            future = self._inflight.get(key)
            owner = future is None
            if owner:
                producer, handle = self.producer, self.handle
                future = Future()
                self._inflight[key] = future
        assert future is not None
        if not owner:
            return future.result()
        try:
            result = operation(producer, handle)
            future.set_result(result)
            return result
        except BaseException as error:
            if isinstance(error, _ray().exceptions.RayActorError):
                with self._lock:
                    if producer is self.producer:
                        self._broken = True
            future.set_exception(error)
            raise
        finally:
            with self._lock:
                del self._inflight[key]

    def snapshot(
        self,
        graph: Any,
        precision: str,
        record_sources: bool,
        mlops: MLOps | None = None,
    ) -> Any:
        _validate_generation_mlops(mlops)
        self._recover()
        return self._coalesce(
            ("snapshot", graph.id, precision, record_sources),
            lambda producer, runtime: runtime.load(
                _ray().get(producer.snapshot.remote(graph, precision, record_sources))
            ),
        )

    def table(
        self, query: Any, snapshot: Any, plan: Any, mlops: MLOps | None = None
    ) -> Any:
        _validate_generation_mlops(mlops)
        query._require_matching_snapshot(snapshot)
        self._recover()
        handle = snapshot._artifact_handle
        if not isinstance(handle, ArtifactHandle):
            raise TypeError("Cluster preparation needs a cluster-published snapshot.")
        return self._coalesce(
            ("table", query.query, handle, repr(plan)),
            lambda producer, runtime: runtime.load(
                _ray().get(producer.table.remote(query, handle, plan))
            ),
        )

    def ingest(self, table: Any, snapshot: Any, tt_id: str) -> Any:
        """Ingest fit-selected rows remotely and restore the extension on each node.

        Args:
            table: Generated or loaded row table selected for the fit.
            snapshot: Cluster-published snapshot selected for the fit.
            tt_id: Per-fit extension identity used for retry-safe publication.

        Returns:
            Node-local table referencing a complete ingested sampling extension.

        Raises:
            TypeError: The fit snapshot is not published through cluster storage.
            ValueError: Native publication or restoration fails validation.
        """
        self._recover()
        snapshot_handle = snapshot.artifact_handle
        if not isinstance(snapshot_handle, ArtifactHandle):
            raise TypeError("Remote fit ingestion needs a cluster-published snapshot.")
        rows = table.artifact_handle
        if rows is None:
            rows = ArtifactRepository(self.config.mlops).publish_tt_rows(table)
        if rows.kind != "training_table":
            raise TypeError("Remote fit ingestion expects generated rows.")
        return self._coalesce(
            ("ingest", rows, snapshot_handle, tt_id),
            lambda producer, runtime: runtime.load(
                _ray().get(producer.ingest.remote(rows, snapshot_handle, tt_id))
            ),
        )

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        ray = _ray()
        try:
            ray.get(self.producer.shutdown.remote())
        except ray.exceptions.RayActorError:
            logger.warning("Producer was already unavailable during cluster shutdown")
        finally:
            ray.kill(self.handle._loader, no_restart=True)
            ray.kill(self.producer, no_restart=True)


_CURRENT: ComputeCluster | None = None
_CONFIG_LOCK = threading.RLock()


def configure_cluster(config: ComputeClusterConfig) -> None:
    """Create the process singleton; equal repeated configuration is a no-op."""
    global _CURRENT
    with _CONFIG_LOCK:
        if _CURRENT is not None:
            if _CURRENT.config != config:
                raise ValueError("Compute cluster is already configured differently.")
            return
        _CURRENT = ComputeCluster(config)


def _validate_generation_mlops(mlops: MLOps | None) -> None:
    if resolve(mlops) is not None:
        raise ValueError(
            "Cluster preparation cannot use mlops= or a kumo.mlops context."
        )


def compute_cluster() -> ComputeCluster | None:
    """Return the configured compute cluster for the current process.

    Returns:
        The cluster, or None when cluster execution is not configured.
    """
    return _CURRENT


def shutdown_compute_cluster() -> None:
    """Release owned actors and singleton state, keeping Ray and artifacts intact."""
    global _CURRENT
    with _CONFIG_LOCK:
        current, _CURRENT = _CURRENT, None
        if current is not None:
            current.shutdown()
