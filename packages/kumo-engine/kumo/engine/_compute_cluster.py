# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Remote preparation with a serial producer and bounded streaming replicas."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from kumo_core.diskgraph.batch_contract import BatchRequest, HeteroBatchPayload
from kumo_core.diskgraph.ray_sampling import _SamplerReplica
from kumo_core.ray_runtime import get_ray

from kumo.engine._artifact_repository import (
    _DOWNLOAD_WORKERS,
    ArtifactEvent,
    ArtifactHandle,
    ArtifactRepository,
)
from kumo.engine._mlops import MLOps, resolve
from kumo.engine._scratch import get_scratch_dir, scoped_scratch_dir
from kumo.engine.connector.base import Connector
from kumo.engine.graph import _DEFAULT_MAX_VERSIONS_PER_NODE, GraphSnapshot
from kumo.engine.pquery.training_table import TrainingTable

logger = logging.getLogger(__name__)
_DEFAULT_SAMPLING_THREADS = 2


@dataclass(frozen=True)
class ComputeClusterConfig:
    """Configure preparation and sampling on an initialized multi-node Ray cluster.

    Args:
        mlops: Shared artifact settings with snapshots and training tables enabled.
        sampling_threads: Native threads per sampler, defaulting to two.
            None also uses two. Each actor reserves one Ray CPU.

    Raises:
        ValueError: Required artifact storage is disabled.
        TypeError: mlops is not MLOps settings.
    """

    mlops: MLOps
    sampling_threads: int | None = _DEFAULT_SAMPLING_THREADS

    def __post_init__(self) -> None:
        if self.sampling_threads is not None and (
            type(self.sampling_threads) is not int or self.sampling_threads < 1
        ):
            raise ValueError("sampling_threads must be a positive integer.")
        if not isinstance(self.mlops, MLOps):
            raise TypeError("compute_cluster.mlops must be kumo.MLOps settings.")
        if not {"snapshot", "training_table"} <= self.mlops.kinds:
            raise ValueError(
                "ComputeCluster needs snapshot and training_table storage."
            )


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
    def __init__(self, settings: MLOps, scratch: str) -> None:
        import kumo.settings

        kumo.settings.configure(scratch_dir=scratch)
        self.settings = settings
        self.scratch = scratch
        self.replicas: dict[str, Any] = {}
        self.rows: dict[ArtifactHandle, Any] = {}
        self.pending: list[Any] = []
        self._notification_lock = threading.Lock()
        self.max_pending = 16
        self._sampler: _SamplerReplica | None = None
        self._sampling_owner: str | None = None

    def replica_for(self, node: str) -> Any:
        from ray.util.scheduling_strategies import (
            NodeAffinitySchedulingStrategy,
        )

        ray = get_ray()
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
                self.settings.root.connector,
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
        live = {node["NodeID"] for node in get_ray().nodes() if node["Alive"]}
        for node in self.replicas.keys() - live:
            del self.replicas[node]
        for node in live:
            self.replica_for(node)
        return self.replicas

    def node_id(self) -> str:
        """Return the ID of the node whose CPU reservation belongs to preparation."""
        return str(get_ray().get_runtime_context().get_node_id())

    def _notify(self, event: ArtifactEvent) -> None:
        ray = get_ray()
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
        ray = get_ray()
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
        self,
        graph: Any,
        precision: str,
        record_sources: bool,
        history: Any = None,
        history_mode: str = "versions",
        allow_mutable_fkeys: bool = False,
        max_versions_per_node: int | None = _DEFAULT_MAX_VERSIONS_PER_NODE,
        mem_budget_mb: int | None = None,
    ) -> ArtifactHandle:
        self.pending.clear()
        targets = dict(self.register())
        with scoped_scratch_dir(get_scratch_dir().resolve()):
            artifact = graph._snapshot_in_root(
                precision,
                record_sources,
                self.settings,
                (),
                self._notify,
                history=history,
                history_mode=history_mode,
                allow_mutable_fkeys=allow_mutable_fkeys,
                max_versions_per_node=max_versions_per_node,
                mem_budget_mb=mem_budget_mb,
            )
        return self._finish(artifact, targets)

    def table(
        self,
        query: Any,
        snapshot: ArtifactHandle,
        plan: Any,
        history_semantics: str = "window_end",
    ) -> ArtifactHandle:
        replica = self.replica_for(get_ray().get_runtime_context().get_node_id())
        local_snapshot = get_ray().get(replica.load.remote(snapshot))

        artifact = query._generate_training_table(
            local_snapshot,
            plan,
            self.settings,
            history_semantics=history_semantics,
        )
        handle = ArtifactRepository(self.settings).publish_tt_rows(artifact)
        self.rows[handle] = replace(artifact, _artifact_handle=handle)
        return handle

    def ingest_table(
        self,
        table: TrainingTable,
        snapshot: GraphSnapshot,
        tt_id: str,
    ) -> TrainingTable:
        """Ingest on the producer during fit and publish the native sampling extension.

        Args:
            table: Published generated rows selected by the fit.
            snapshot: Published graph selected by the fit.
            tt_id: Per-fit native extension identity, stable across transfer retries.

        Returns:
            Table carrying the published native extension reference and producer path.

        Raises:
            ValueError: Required references or a reused fit identity do not match.
            OSError: Publication fails.
            RuntimeError: Native ingestion fails.
        """
        from kumo_core.training.table import ingest_train_table

        if table.artifact_handle is None or snapshot.artifact_handle is None:
            raise ValueError("Remote ingestion needs published rows and snapshot.")
        repo = ArtifactRepository(self.settings, self._notify)
        previous = repo.lookup("ingested_training_table", tt_id)
        if previous is not None:
            metadata = repo.manifest(previous)["metadata"]
            if metadata["rows"] != asdict(table.artifact_handle) or metadata[
                "snapshot"
            ] != asdict(snapshot.artifact_handle):
                raise ValueError(
                    "Fit ingestion identity belongs to different rows or snapshot."
                )
            loaded = repo.load(previous)
            assert isinstance(loaded, TrainingTable)
            return loaded
        ingested = ingest_train_table(
            staging_dir=str(table.staging_dir),
            index_path=str(snapshot.index_path),
            tt_id=tt_id,
        )
        table = replace(table, _ingested_path=Path(ingested.extension_path))
        return replace(
            table, _artifact_handle=repo.publish_tt_ingested(table, snapshot, tt_id)
        )

    def ingest(
        self, rows: ArtifactHandle, snapshot: ArtifactHandle, tt_id: str
    ) -> ArtifactHandle:
        self.pending.clear()
        targets = dict(self.register())
        replica = self.replica_for(get_ray().get_runtime_context().get_node_id())
        local_snapshot = get_ray().get(replica.load.remote(snapshot))
        table = self.rows.get(rows)
        if table is None:
            table = ArtifactRepository(self.settings).load(rows)
        if not isinstance(table, TrainingTable):
            raise TypeError("Native ingestion requires a training table.")
        artifact = self.ingest_table(table, local_snapshot, tt_id)
        return self._finish(artifact, targets)

    def start_sampling(self, table: ArtifactHandle, spec: object, owner: str) -> None:
        """Reuse this actor's reserved CPU for sampling when other CPUs are busy.

        Args:
            table: Published native extension selected by the fit.
            spec: Serialized fitted encoder and native sampling configuration.
            owner: Fit identity fencing cleanup after failed or timed-out startup.

        Raises:
            RuntimeError: Another fit already owns this serial sampler.
            TypeError: The sampling configuration has an incompatible type.
        """
        from kumo.engine._sampling import _sampler_for_table, _SamplingSpec

        if self._sampler is not None:
            raise RuntimeError("The preparation CPU is already sampling another fit.")
        if not isinstance(spec, _SamplingSpec):
            raise TypeError("Expected a fit sampling configuration.")
        ray = get_ray()
        replica = self.replica_for(ray.get_runtime_context().get_node_id())
        self._sampler = _sampler_for_table(ray.get(replica.load.remote(table)), spec)
        self._sampling_owner = owner

    def ready(self) -> None:
        """Confirm that this producer has a fit-owned native sampler.

        Raises:
            RuntimeError: No fit currently owns a sampler on this actor.
        """
        if self._sampler is None:
            raise RuntimeError("The preparation actor has no active sampler.")
        self._sampler.ready()

    def sample(self, request: BatchRequest) -> HeteroBatchPayload:
        """Sample an explicit request serially using the existing CPU reservation.

        Args:
            request: Trainer-owned sampling request.

        Returns:
            Encoded CPU graph payload.

        Raises:
            RuntimeError: No fit currently owns a sampler on this actor.
        """
        if self._sampler is None:
            raise RuntimeError("The preparation actor has no active sampler.")
        return self._sampler.sample(request)

    def drain(self) -> None:
        """Fence earlier sampling calls on this serial preparation actor."""
        if self._sampler is not None:
            self._sampler.drain()

    def stop_sampling(self, owner: str) -> None:
        """Release this fit's sampler while retaining the preparation actor's CPU.

        Args:
            owner: Fit identity; stale cleanup leaves a different fit intact.
        """
        if self._sampling_owner == owner:
            self._sampler = None
            self._sampling_owner = None

    def shutdown(self) -> None:
        for actor in self.replicas.values():
            get_ray().kill(actor, no_restart=True)
        self.replicas.clear()


@dataclass(frozen=True)
class ComputeClusterHandle:
    """Serializable actor reference for loading pinned artifacts on worker nodes."""

    _producer: Any

    def load(self, handle: ArtifactHandle) -> Any:
        """Load an artifact locally, registering newly joined nodes on demand.

        Args:
            handle: A snapshot or training table's artifact_handle.

        Returns:
            A complete node-local snapshot or training table.

        Raises:
            ValueError: Committed contents fail compatibility or integrity checks.
        """
        ray = get_ray()
        node = ray.get_runtime_context().get_node_id()
        replica = ray.get(self._producer.replica_for.remote(node))
        return ray.get(replica.load.remote(handle))


class ComputeCluster:
    """Process-owned remote producer; concurrent matching requests share a future."""

    def __init__(self, config: ComputeClusterConfig) -> None:
        ray = get_ray(require_initialized=True)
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
        self._inflight: dict[object, Future] = {}
        self._workers = workers
        self._broken = False
        self._closed = False
        self._start_producer()

    def _start_producer(self) -> None:
        from ray.util.scheduling_strategies import (
            In,
            NodeLabelSchedulingStrategy,
        )

        ray = get_ray()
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
            )
        )
        try:
            ray.get(self.producer.register.remote(), timeout=180)
        except BaseException:
            ray.kill(self.producer, no_restart=True)
            raise
        self.handle = ComputeClusterHandle(self.producer)
        self._broken = False

    def _recover(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "ComputeCluster is shut down; configure a new cluster."
                )
            if self._broken:
                ray = get_ray()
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
                ray.kill(self.producer, no_restart=True)
                self._start_producer()

    def _coalesce(
        self, key: tuple | None, operation: Callable[[Any, ComputeClusterHandle], Any]
    ) -> Any:
        """Share keyed requests; dispatch independently when no key is supplied."""
        request_key = object() if key is None else key
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "ComputeCluster is shut down; configure a new cluster."
                )
            future = self._inflight.get(request_key)
            owner = future is None
            if owner:
                producer, handle = self.producer, self.handle
                future = Future()
                self._inflight[request_key] = future
        assert future is not None
        if not owner:
            return future.result()
        try:
            result = operation(producer, handle)
            future.set_result(result)
            return result
        except BaseException as error:
            if isinstance(error, get_ray().exceptions.RayActorError):
                with self._lock:
                    if producer is self.producer:
                        self._broken = True
            future.set_exception(error)
            raise
        finally:
            with self._lock:
                del self._inflight[request_key]

    def snapshot(
        self,
        graph: Any,
        precision: str,
        record_sources: bool,
        mlops: MLOps | None = None,
        *,
        history: Any = None,
        history_mode: str = "versions",
        allow_mutable_fkeys: bool = False,
        max_versions_per_node: int | None = _DEFAULT_MAX_VERSIONS_PER_NODE,
        mem_budget_mb: int | None = None,
    ) -> Any:
        from kumo.engine.graph import (
            _fingerprint_history_files,
            _normalize_history,
            _validate_history_options,
        )

        _validate_generation_mlops(mlops)
        _validate_history_options(
            history,
            history_mode,
            allow_mutable_fkeys,
            max_versions_per_node,
            mem_budget_mb,
        )
        self._recover()
        history_key = _normalize_history(history)
        coalesce_key: tuple[Any, ...] | None
        if history_key is not None:
            history_files, has_unknown = _fingerprint_history_files(
                json.loads(history_key)
            )
            if has_unknown:
                coalesce_key = None
            else:
                history_content_digest = hashlib.sha256(
                    json.dumps(
                        history_files,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                coalesce_key = (
                    "snapshot",
                    graph.id,
                    precision,
                    record_sources,
                    history_key,
                    history_content_digest,
                    history_mode,
                    bool(allow_mutable_fkeys),
                    max_versions_per_node,
                    mem_budget_mb,
                )
        else:
            coalesce_key = (
                "snapshot",
                graph.id,
                precision,
                record_sources,
                None,
                None,
                history_mode,
                bool(allow_mutable_fkeys),
                max_versions_per_node,
                mem_budget_mb,
            )
        return self._coalesce(
            coalesce_key,
            lambda producer, runtime: runtime.load(
                get_ray().get(
                    producer.snapshot.remote(
                        graph,
                        precision,
                        record_sources,
                        history,
                        history_mode,
                        allow_mutable_fkeys,
                        max_versions_per_node,
                        mem_budget_mb,
                    )
                )
            ),
        )

    def table(
        self,
        query: Any,
        snapshot: Any,
        plan: Any,
        mlops: MLOps | None = None,
        *,
        history_semantics: str = "window_end",
    ) -> Any:
        _validate_generation_mlops(mlops)
        query._require_matching_snapshot(snapshot)
        self._recover()
        handle = snapshot._artifact_handle
        if not isinstance(handle, ArtifactHandle):
            raise TypeError("Cluster preparation needs a cluster-published snapshot.")
        return self._coalesce(
            None,
            lambda producer, runtime: runtime.load(
                get_ray().get(
                    producer.table.remote(query, handle, plan, history_semantics)
                )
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
                get_ray().get(producer.ingest.remote(rows, snapshot_handle, tt_id))
            ),
        )

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        ray = get_ray()
        try:
            ray.get(self.producer.shutdown.remote())
        except ray.exceptions.RayActorError:
            logger.warning("Producer was already unavailable during cluster shutdown")
        finally:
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
