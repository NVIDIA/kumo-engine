# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Remote artifact preparation and verified worker-local replication."""

from __future__ import annotations

import json
import logging

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

from kumo_core.artifacts import PROVENANCE_FILE
from kumo_core.distributed import (
    ComputeClusterConfig,
    ComputeWorker,
    WorkerPool,
)
from kumo_core.distributed.replication import ArtifactReceiver, Replicator
from kumo_core.io.artifact import ArtifactFile
from kumo_core.sources.transfer import discard_destination
from kumoapi.model_plan import TrainingTableGenerationPlan
from kumoapi.typing import TimestampPrecision, validate_timestamp_precision
from pyarrow.fs import FileSystem

from kumo.engine._artifact_io import _artifact_key, find_reference
from kumo.engine._artifacts import (
    Artifact,
    SnapshotArtifact,
    TrainingTableArtifact,
)
from kumo.engine._manifest import write_manifest
from kumo.engine._mlops import MLOps
from kumo.engine._scratch import scoped_scratch_dir
from kumo.engine.graph import Graph, GraphSnapshot, _lock, _snapshot_id
from kumo.engine.pquery import PredictiveQuery, TrainingTable
from kumo.engine.storage import ArtifactRootLike, ArtifactStore
from kumo.engine.trainer.output_config import (
    SnapshotOutputConfig,
    TrainingTableOutputConfig,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArtifactReplica:
    """Acknowledgement that a selected node resolved an artifact successfully.

    Args:
        node_id: Ray node containing the local replica.
        artifact: Durable artifact identity; no machine-local paths are returned.
    """

    node_id: str
    artifact: GraphSnapshot | TrainingTable


@dataclass(frozen=True)
class _ArtifactReplica:
    node_id: str
    artifact: Artifact


class ArtifactReplicationError(RuntimeError):
    """Report incomplete placement without invalidating a durable artifact.

    Args:
        artifact: Already committed artifact that can be replicated again.
        failed_nodes: Nodes whose resolve operation failed.
    """

    def __init__(
        self, artifact: GraphSnapshot | TrainingTable, failed_nodes: tuple[str, ...]
    ) -> None:
        self.artifact = artifact
        self.failed_nodes = failed_nodes
        super().__init__(
            f"Artifact replication failed on {len(failed_nodes)} worker(s)"
        )


@dataclass(frozen=True)
class _CompletedArtifact:
    store: ArtifactStore
    artifact: Artifact


def _replica_filesystem(store: ArtifactStore, name: str) -> FileSystem:
    return store.filesystem(name)[0]


class _ArtifactWorker:
    """Engine artifact actor containing the shared core download receiver."""

    def __init__(self, root: str) -> None:
        self._receiver = ArtifactReceiver(root)
        from kumo.settings import configure

        configure(scratch_dir=self.root)
        self._snapshots: dict[str, GraphSnapshot] = {}
        self._tables: dict[str, TrainingTable] = {}

    @property
    def root(self) -> Path:
        """Return the persistent node-local artifact root."""
        return self._receiver.root

    @property
    def node_id(self) -> str:
        """Return the Ray node containing this artifact producer."""
        return self._receiver.node_id

    def begin(self, publication: str, filesystem: Callable[[str], FileSystem]) -> None:
        """Open a receiver publication using worker-local authentication.

        Args:
            publication: Unique transfer identity.
            filesystem: Serializable authenticated filesystem resolver.
        Raises:
            ValueError: If the publication is invalid or already open.
        """
        self._receiver.begin(publication, filesystem)

    def receive(self, publication: str, directory: str, entry: ArtifactFile) -> None:
        """Delegate one upload notification to the composed receiver.

        Args:
            publication: Open transfer identity.
            directory: Remote directory containing the uploaded file.
            entry: Expected relative file name, size, and checksum.
        Raises:
            ValueError: If the file is unsafe or already scheduled.
            KeyError: If the publication is not open.
        """
        self._receiver.receive(publication, directory, entry)

    def abort(self, publication: str) -> None:
        """Drain an unfinished publication without changing installed artifacts.

        Args:
            publication: Transfer to cancel; closed transfers are ignored.
        """
        self._receiver.abort(publication)

    def complete(
        self,
        publication: str,
        files: tuple[ArtifactFile, ...],
        completion: object,
    ) -> _ArtifactReplica:
        """Install a committed artifact from the files downloaded during upload.

        Args:
            publication: Transfer identity opened by the producer.
            files: Complete uploaded inventory.
            completion: Engine-owned store and durable reference.
        Returns:
            Ready worker acknowledgement after native validation.
        Raises:
            ValueError: If completion metadata or the inventory is inconsistent.
            OSError: If download or local installation fails.
        """
        from kumo.engine._artifact_io import (
            restore_snapshot,
            restore_training_table,
        )

        if not isinstance(completion, _CompletedArtifact):
            raise TypeError("Invalid replica completion metadata")
        prefetched = self._receiver.seal(publication, files)
        artifact, store = completion.artifact, completion.store
        if not files:
            return self.ensure(store, artifact)
        with scoped_scratch_dir(self.root):
            if isinstance(artifact, SnapshotArtifact):
                self._snapshots[_artifact_key(artifact)] = restore_snapshot(
                    store, artifact, prefetched=prefetched / "index"
                )
            else:
                if set(files) != set(artifact.files):
                    raise ValueError(
                        "Published table inventory differs from its downloads"
                    )
                if artifact.snapshot is None:
                    raise ValueError("Training table has no published graph dependency")
                snapshot = self._snapshot(store, artifact.snapshot)
                self._tables[_artifact_key(artifact)] = restore_training_table(
                    store, artifact, snapshot, prefetched=prefetched
                )
        return _ArtifactReplica(self.node_id, artifact)

    def identity(self) -> tuple[str, str]:
        """Return node placement and persistent scratch root.

        Returns:
            Ray node ID and its worker-local scratch directory.
        """
        return self.node_id, str(self.root)

    def _snapshot(
        self, store: ArtifactStore, artifact: SnapshotArtifact
    ) -> GraphSnapshot:
        key = _artifact_key(artifact)
        snapshot = self._snapshots.get(key)
        if snapshot is not None:
            try:
                metadata = json.loads(
                    (snapshot.index_path / "index_metadata.json").read_bytes()
                )
                if metadata.get("index_build_id") != artifact.build_id:
                    snapshot = None
            except (FileNotFoundError, json.JSONDecodeError):
                logger.warning("Reloading a missing or corrupt cached snapshot build")
                snapshot = None
        if snapshot is None:
            snapshot = store.restore_snapshot(artifact)
            self._snapshots[key] = snapshot
        elif artifact.manifest is not None and snapshot.manifest != artifact.manifest:
            write_manifest(snapshot.index_path / PROVENANCE_FILE, artifact.manifest)
        return snapshot

    def ensure(self, store: ArtifactStore, artifact: Artifact) -> _ArtifactReplica:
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
            else:
                from kumo.engine._artifact_io import restore_training_table

                if artifact.snapshot is None:
                    raise ValueError("Training table has no published graph dependency")
                snapshot = self._snapshot(store, artifact.snapshot)
                if _artifact_key(artifact) not in self._tables:
                    self._tables[_artifact_key(artifact)] = restore_training_table(
                        store, artifact, snapshot
                    )
        return _ArtifactReplica(self.node_id, artifact)

    def snapshot(
        self,
        store: ArtifactStore,
        graph: Graph,
        options: tuple[TimestampPrecision, bool],
        *,
        peers: list[Any] | None = None,
    ) -> SnapshotArtifact:
        """Stage source identity, reuse a publication, or build and publish once.

        Args:
            store: Shared artifact storage.
            graph: Connector-backed graph readable by this worker.
            options: Timestamp precision and source-recording policy.
            peers: Other selected worker actors notified after each uploaded file.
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
                with Replicator(
                    peers or [], partial(_replica_filesystem, store)
                ) as transfer:
                    artifact = store.publish_snapshot(
                        snapshot, on_file_uploaded=transfer.uploaded
                    )
                    self._snapshots[_artifact_key(artifact)] = snapshot
                    transfer.finish(_CompletedArtifact(store, artifact))
                return artifact
            finally:
                discard_destination(str(staging))

    def generate_training_table(
        self,
        store: ArtifactStore,
        snapshot: SnapshotArtifact,
        query: str,
        plan: TrainingTableGenerationPlan | None,
        *,
        peers: list[Any] | None = None,
    ) -> TrainingTableArtifact:
        """Generate missing rows where the exact physical graph is cached.

        Args:
            store: Shared artifact storage.
            snapshot: Required physical graph publication.
            query: Predictive query to materialize.
            plan: Generation settings, or None for defaults.
            peers: Other selected worker actors notified as portable parts upload.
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
            key = descriptor.id
            existing = find_reference(
                store, "training_table", key, TrainingTableArtifact
            )
            if existing is not None:
                from kumo.engine._artifact_io import _bind_training_table

                return _bind_training_table(store, existing, snapshot)
            table = predictive_query.generate_training_table(
                local, plan, mlops=MLOps(store, store=False)
            )
            with Replicator(
                peers or [], partial(_replica_filesystem, store)
            ) as transfer:
                artifact = store.publish_training_table(
                    table, snapshot, on_file_uploaded=transfer.uploaded
                )
                self._tables[_artifact_key(artifact)] = table
                transfer.finish(_CompletedArtifact(store, artifact))
            return artifact

    def export(
        self,
        store: ArtifactStore,
        artifact: Artifact,
        output: SnapshotOutputConfig | TrainingTableOutputConfig,
    ) -> str:
        """Export worker-local artifacts through their existing SDK exporters.

        Args:
            store: Shared publication storage.
            artifact: Committed snapshot or training table.
            output: Destination matching the artifact type.
        Returns:
            Exported connector location.
        Raises:
            TypeError: If the destination type does not match the artifact.
            OSError: If restoration or export fails.
        """
        with scoped_scratch_dir(self.root):
            self.ensure(store, artifact)
            if isinstance(artifact, SnapshotArtifact) and isinstance(
                output, SnapshotOutputConfig
            ):
                return self._snapshot(store, artifact).export(output)
            if isinstance(artifact, TrainingTableArtifact) and isinstance(
                output, TrainingTableOutputConfig
            ):
                return self._tables[_artifact_key(artifact)].export(output)
            raise TypeError("Export destination does not match the artifact type")


class ComputeCluster:
    """Artifact worker pool owned by process-wide settings.

    Args:
        config: Node placement and local cache configuration.
        artifact_root: URI/path, (connector, path) pair, or existing ArtifactStore,
            using the same inputs as MLOps. Tracking and optional MLOps store
            policies do not control replication.
    """

    def __init__(
        self,
        config: ComputeClusterConfig,
        artifact_root: ArtifactRootLike | ArtifactStore,
    ) -> None:
        self.store = (
            artifact_root
            if isinstance(artifact_root, ArtifactStore)
            else ArtifactStore(artifact_root)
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

    def require_matching_store(self, store: ArtifactStore) -> None:
        """Reject a second artifact location for remote operations.

        Args:
            store: Store from active MLOps settings or an existing artifact handle.
        Raises:
            ValueError: If the supplied store and cluster use different configured roots.
        """
        if not self.store.same_location(store):
            raise ValueError(
                "Artifact root conflicts with the configured ComputeCluster; "
                "use the same artifact_root for MLOps, handles, and the cluster"
            )

    def _check_storage(self) -> None:
        from kumo.engine._mlops import resolve

        active = resolve()
        if active is not None:
            self.require_matching_store(active.root)

    def snapshot(
        self,
        graph: Graph,
        *,
        timestamp_precision: TimestampPrecision = "seconds",
        record_sources: bool = True,
    ) -> GraphSnapshot:
        """Build or reuse a graph remotely and commit it to shared storage.

        Args:
            graph: Connector-backed graph readable by the selected producer.
            timestamp_precision: Native index timestamp resolution.
            record_sources: Include source locations and SQL in provenance.
        Returns:
            GraphSnapshot handle after selected workers have verified local copies.
        Raises:
            RuntimeError: If the cluster is inactive.
            Exception: Propagates worker errors without invalidating the cluster.
        """
        import ray

        self._runtime.require_active()
        self._check_storage()
        artifact = ray.get(
            self.workers[0].actor.snapshot.remote(
                self.store,
                graph,
                (timestamp_precision, record_sources),
                peers=self._runtime.actors[1:],
            )
        )
        snapshot = GraphSnapshot._from_artifact(artifact, self.store)
        self.replicate(snapshot)
        return snapshot

    def generate_training_table(
        self,
        snapshot: GraphSnapshot,
        query: str,
        plan: TrainingTableGenerationPlan | None = None,
    ) -> TrainingTable:
        """Generate portable rows remotely, reusing committed publications.

        Args:
            snapshot: Exact graph build used for query execution.
            query: Predictive query to materialize.
            plan: Optional generation settings.
        Returns:
            TrainingTable handle after selected workers are ready.
        Raises:
            RuntimeError: If the cluster is inactive.
            Exception: Propagates worker errors without invalidating other artifacts.
        """
        import ray

        self._runtime.require_active()
        self._check_storage()
        artifact = ray.get(
            self.workers[0].actor.generate_training_table.remote(
                self.store,
                self._reference(snapshot),
                query,
                plan,
                peers=self._runtime.actors[1:],
            )
        )
        table = TrainingTable._from_artifact(artifact, self.store)
        self.replicate(table)
        return table

    def replicate(
        self, artifact: GraphSnapshot | TrainingTable
    ) -> tuple[ArtifactReplica, ...]:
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
        self._check_storage()
        reference = self._reference(artifact)
        pending = [
            (worker, worker.actor.ensure.remote(self.store, reference))
            for worker in self.workers
        ]
        ready, failed = [], []
        first_error: RayError | None = None
        for worker, result in pending:
            try:
                receipt = ray.get(result)
                ready.append(ArtifactReplica(receipt.node_id, artifact))
            except RayError as error:
                failed.append(worker.node_id)
                if first_error is None:
                    first_error = error
        if failed:
            raise ArtifactReplicationError(artifact, tuple(failed)) from first_error
        return tuple(ready)

    def _reference(self, artifact: GraphSnapshot | TrainingTable) -> Artifact:
        if artifact._artifact is None or artifact._artifact_store is None:
            raise ValueError(
                "This operation requires an artifact prepared by a ComputeCluster"
            )
        self.require_matching_store(artifact._artifact_store)
        return artifact._artifact

    def _export(
        self,
        artifact: GraphSnapshot | TrainingTable,
        output: SnapshotOutputConfig | TrainingTableOutputConfig,
    ) -> str:
        import ray

        self._runtime.require_active()
        self._check_storage()
        reference = self._reference(artifact)
        return ray.get(
            self.workers[0].actor.export.remote(self.store, reference, output)
        )
