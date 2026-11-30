# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Remote artifact preparation and verified worker-local replication."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self
from uuid import uuid4

from kumo.engine._artifact_io import find_reference
from kumo.engine._manifest import write_manifest
from kumo.engine._mlops import MLOps
from kumo.engine._scratch import scoped_scratch_dir
from kumo.engine.artifacts import Artifact, SnapshotArtifact, TrainingTableArtifact
from kumo.engine.graph import Graph, GraphSnapshot, _lock, _snapshot_id
from kumo.engine.pquery import PredictiveQuery, TrainingTable
from kumo.engine.storage import ArtifactRoot, ArtifactStore
from kumo_core.artifacts import PROVENANCE_FILE
from kumo_core.distributed import ComputeClusterConfig, ComputeWorker, WorkerPool
from kumo_core.sources.transfer import discard_destination
from kumoapi.model_plan import TrainingTableGenerationPlan
from kumoapi.typing import TimestampPrecision, validate_timestamp_precision


@dataclass(frozen=True)
class ArtifactReplica:
    """Acknowledgement that a selected node resolved an artifact successfully.

    Args:
        node_id: Ray node containing the local replica.
        artifact: Durable artifact identity; no machine-local paths are returned.
    """

    node_id: str
    artifact: Artifact


class ArtifactReplicationError(RuntimeError):
    """Report incomplete placement without invalidating a durable artifact.

    Args:
        artifact: Already committed artifact that can be replicated again.
        failed_nodes: Nodes whose resolve operation failed.
    """

    def __init__(self, artifact: Artifact, failed_nodes: tuple[str, ...]) -> None:
        self.artifact = artifact
        self.failed_nodes = failed_nodes
        super().__init__(
            f"Artifact replication failed on {len(failed_nodes)} worker(s)"
        )


class _ArtifactWorker:
    def __init__(self, root: str) -> None:
        import ray

        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.node_id = ray.get_runtime_context().get_node_id()
        self._snapshots: dict[str, GraphSnapshot] = {}
        self._tables: dict[str, TrainingTable] = {}

    def identity(self) -> tuple[str, str]:
        """Return node placement and persistent scratch root.

        Returns:
            Ray node ID and its worker-local scratch directory.
        """
        return self.node_id, str(self.root)

    def _snapshot(
        self, store: ArtifactStore, artifact: SnapshotArtifact
    ) -> GraphSnapshot:
        key = artifact.location
        snapshot = self._snapshots.get(key)
        if snapshot is None:
            snapshot = store.restore_snapshot(artifact)
            self._snapshots[key] = snapshot
        elif artifact.manifest is not None and snapshot.manifest != artifact.manifest:
            write_manifest(snapshot.index_path / PROVENANCE_FILE, artifact.manifest)
        return snapshot

    def ensure(self, store: ArtifactStore, artifact: Artifact) -> ArtifactReplica:
        """Resolve and verify a durable publication on this worker.

        Args:
            store: Shared storage, resolved with worker-local authentication.
            artifact: Graph or table publication to cache.
        Returns:
            Acknowledgement after the artifact and its dependencies are ready.
        Raises:
            ValueError: If artifact integrity or graph compatibility fails.
            OSError: If restoration fails.
        """
        with scoped_scratch_dir(self.root):
            if isinstance(artifact, SnapshotArtifact):
                self._snapshot(store, artifact)
            elif artifact.location not in self._tables:
                from kumo.engine._artifact_io import restore_training_table

                snapshot = self._snapshot(store, artifact.snapshot)
                self._tables[artifact.location] = restore_training_table(
                    store, artifact, snapshot
                )
        return ArtifactReplica(self.node_id, artifact)

    def snapshot(
        self,
        store: ArtifactStore,
        graph: Graph,
        options: tuple[TimestampPrecision, bool],
    ) -> SnapshotArtifact:
        """Stage source identity, reuse a publication, or build and publish once.

        Args:
            store: Shared artifact storage.
            graph: Connector-backed graph readable by this worker.
            options: Timestamp precision and source-recording policy.
        Returns:
            Committed graph reference independent of replica readiness.
        Raises:
            ValueError: If graph or timestamp configuration is invalid.
            OSError: If source staging, ingest, or publication fails.
        """
        precision, record_sources = options
        validate_timestamp_precision(precision)
        graph.validate()
        for table in graph._named_tables.values():
            table.connector.validate_scratch_dir(self.root)
        staging = self.root / "staging" / uuid4().hex
        with scoped_scratch_dir(self.root), _lock(graph.id):
            try:
                sources = graph._stage_snapshot_sources(staging, record_sources)
                identity = _snapshot_id(graph.id, sources.data_version(precision))
                existing = find_reference(store, "snapshot", identity, SnapshotArtifact)
                if existing is not None and (
                    existing.manifest is not None
                    and existing.manifest.record_sources == record_sources
                ):
                    return existing
                snapshot = graph._snapshot_no_lock(
                    graph.id,
                    staging,
                    precision,
                    record_sources,
                    prepared=sources,
                    timed=True,
                )
                artifact = store.publish_snapshot(snapshot)
                self._snapshots[artifact.location] = snapshot
                return artifact
            finally:
                discard_destination(str(staging))

    def generate_training_table(
        self,
        store: ArtifactStore,
        snapshot: SnapshotArtifact,
        query: str,
        plan: TrainingTableGenerationPlan | None,
    ) -> TrainingTableArtifact:
        """Generate missing rows where the exact physical graph is cached.

        Args:
            store: Shared artifact storage.
            snapshot: Required physical graph publication.
            query: Predictive query to materialize.
            plan: Generation settings, or None for defaults.
        Returns:
            Committed portable table reference.
        Raises:
            ValueError: If query or generation settings are invalid.
            OSError: If graph restore, generation, or publication fails.
        """
        with scoped_scratch_dir(self.root):
            local = self._snapshot(store, snapshot)
            predictive_query = PredictiveQuery._from_snapshot(local, query)
            descriptor = predictive_query._describe_training_table(local, plan)
            key = f"{snapshot.location}/{descriptor.id}"
            existing = find_reference(
                store, "training_table", key, TrainingTableArtifact
            )
            if existing is not None:
                return existing
            table = predictive_query.generate_training_table(local, plan)
            artifact = store.publish_training_table(table, snapshot)
            self._tables[artifact.location] = table
            return artifact


class ComputeCluster:
    """Own remote artifact workers without owning the caller's Ray runtime.

    Args:
        config: Node placement and local cache configuration.
        artifact_store: Shared store, root location, or existing MLOps settings.
            Tracking and optional MLOps store policies do not control replication.
    """

    def __init__(
        self,
        config: ComputeClusterConfig,
        artifact_store: ArtifactStore | ArtifactRoot | MLOps,
    ) -> None:
        self.store = (
            artifact_store.root
            if isinstance(artifact_store, MLOps)
            else artifact_store
            if isinstance(artifact_store, ArtifactStore)
            else ArtifactStore(artifact_store)
        )
        self._runtime = WorkerPool(config, worker_type=_ArtifactWorker)

    @property
    def workers(self) -> tuple[ComputeWorker, ...]:
        """Return immutable placement records for selected workers."""
        return self._runtime.workers

    def start(self) -> None:
        """Start workers on selected remote nodes.

        Raises:
            RuntimeError: If Ray is uninitialized or eligible nodes are unavailable.
            Exception: Propagates actor startup failures after releasing owned actors.
        """
        self._runtime.start()

    def close(self) -> None:
        """Release owned actors, retaining durable artifacts, local caches, and Ray."""
        self._runtime.close()

    def __enter__(self) -> Self:
        """Start workers and return this explicitly owned cluster."""
        self.start()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release workers on normal exit and when the caller raises."""
        self.close()

    def snapshot(
        self,
        graph: Graph,
        *,
        timestamp_precision: TimestampPrecision = "seconds",
        record_sources: bool = True,
    ) -> SnapshotArtifact:
        """Build or reuse a graph remotely and commit it to shared storage.

        Args:
            graph: Connector-backed graph readable by the selected producer.
            timestamp_precision: Native index timestamp resolution.
            record_sources: Include source locations and SQL in provenance.
        Returns:
            Durable graph reference; call replicate() to place worker copies.
        Raises:
            RuntimeError: If the cluster is inactive.
            Exception: Propagates worker errors without invalidating the cluster.
        """
        import ray

        self._runtime.require_active()
        return ray.get(
            self.workers[0].actor.snapshot.remote(
                self.store, graph, (timestamp_precision, record_sources)
            )
        )

    def generate_training_table(
        self,
        snapshot: SnapshotArtifact,
        query: str,
        plan: TrainingTableGenerationPlan | None = None,
    ) -> TrainingTableArtifact:
        """Generate portable rows remotely, reusing committed publications.

        Args:
            snapshot: Exact graph build used for query execution.
            query: Predictive query to materialize.
            plan: Optional generation settings.
        Returns:
            Durable training-table reference; call replicate() to place copies.
        Raises:
            RuntimeError: If the cluster is inactive.
            Exception: Propagates worker errors without invalidating other artifacts.
        """
        import ray

        self._runtime.require_active()
        return ray.get(
            self.workers[0].actor.generate_training_table.remote(
                self.store, snapshot, query, plan
            )
        )

    def replicate(self, artifact: Artifact) -> tuple[ArtifactReplica, ...]:
        """Resolve an artifact and its dependencies on all selected workers.

        Repeating this operation reuses ready copies. A failed worker does not
        roll back durable publication or invalidate successful worker copies.

        Args:
            artifact: Committed graph or training-table publication.
        Returns:
            Ready replica acknowledgements in worker order.
        Raises:
            RuntimeError: If the cluster is inactive.
            ArtifactReplicationError: If any worker cannot resolve the artifact;
                its artifact attribute retains the publication for retry.
        """
        import ray
        from ray.exceptions import RayError

        self._runtime.require_active()
        pending = [
            (worker, worker.actor.ensure.remote(self.store, artifact))
            for worker in self.workers
        ]
        ready, failed = [], []
        first_error: RayError | None = None
        for worker, result in pending:
            try:
                ready.append(ray.get(result))
            except RayError as error:
                failed.append(worker.node_id)
                if first_error is None:
                    first_error = error
        if failed:
            raise ArtifactReplicationError(artifact, tuple(failed)) from first_error
        return tuple(ready)
