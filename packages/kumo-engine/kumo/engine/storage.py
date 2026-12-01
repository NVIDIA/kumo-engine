# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connector-backed artifact storage shared by MLOps and compute workers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

from kumo.engine._artifacts import SnapshotArtifact, TrainingTableArtifact
from kumo.engine.connector import Connector
from kumo_core.io.artifact import ArtifactFile
from pyarrow.fs import FileSystem

if TYPE_CHECKING:
    from kumo.engine.graph import GraphSnapshot
    from kumo.engine.pquery import TrainingTable

ArtifactRootLike: TypeAlias = str | tuple[object, str]


@dataclass(frozen=True, init=False)
class ArtifactStore:
    """Resolve a stage, volume, object-store URI, or shared filesystem root.

    Args:
        root: URI/path or a connector and connector-relative path. Filesystem
            clients are resolved on demand and are never serialized with the store.
    Raises:
        ValueError: If the location is empty, is not a file destination, or escapes
            its connector's configured root.
    """

    connector: Connector
    path: str
    _uri: str

    def __init__(self, root: ArtifactRootLike) -> None:
        from kumo.engine.connector import connector_for_root, is_file_destination

        if not root:
            raise ValueError("Artifact storage needs an artifact_root")
        if isinstance(root, str):
            if root.startswith("@"):
                raise ValueError("A stage artifact_root needs its connector")
            connector, path, uri = connector_for_root(root), "", root
        else:
            if not isinstance(root, tuple) or len(root) != 2:
                raise TypeError(
                    "artifact_root must be a URI/path or (connector, path) pair"
                )
            candidate, path = root
            if not isinstance(candidate, Connector) or not isinstance(path, str):
                raise ValueError(
                    "artifact_root needs a file location with a Connector and string path"
                )
            connector = candidate
            if not is_file_destination(connector, path):
                raise ValueError(
                    f"{type(connector).__name__} cannot hold files; "
                    "artifact_root needs a file location"
                )
            _require_within_root(connector, path)
            uri = path
        object.__setattr__(self, "connector", connector)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "_uri", uri)

    def same_location(self, other: ArtifactStore) -> bool:
        """Compare configured roots without opening clients or contacting storage.

        Args:
            other: MLOps or cluster store to compare.
        Returns:
            Whether connector configuration, account identity, and root agree.
        """
        identity = self.connector.identity
        other_identity = other.connector.identity
        return (
            self.connector.source_type == other.connector.source_type
            and self.connector.config == other.connector.config
            and self.path.rstrip("/") == other.path.rstrip("/")
            and (None if identity is None else identity._config)
            == (None if other_identity is None else other_identity._config)
        )

    def location(self, relative: str) -> str:
        """Return a connector-relative location.

        Args:
            relative: Suffix beneath this store, or empty for its root.
        Returns:
            Path accepted by this store's connector.
        """
        base = self.path.rstrip("/")
        return f"{base}/{relative}" if base else relative

    def uri(self, relative: str) -> str:
        """Return the display URI for a relative artifact location.

        Args:
            relative: Suffix beneath this store.
        Returns:
            URI for provenance and user-facing references.
        """
        base = self._uri.rstrip("/")
        return f"{base}/{relative}" if base else relative

    def filesystem(self, relative: str) -> tuple[FileSystem, str]:
        """Resolve authentication and filesystem paths in the calling process.

        Args:
            relative: Nonempty connector-relative suffix beneath this store.
        Returns:
            Authenticated filesystem and its resolved object path.
        Raises:
            ValueError: If the connector cannot resolve a file destination.
        """
        from kumo.engine.connector import file_store

        resolved = file_store(self.connector, self.location(relative))
        if resolved is None:
            raise ValueError("Artifact storage requires a file destination")
        return resolved

    def publish_snapshot(
        self,
        snapshot: GraphSnapshot,
        *,
        on_file_uploaded: Callable[[str, ArtifactFile], None] | None = None,
    ) -> SnapshotArtifact:
        """Publish a local graph using the MLOps snapshot format.

        Args:
            snapshot: Completed snapshot on the calling machine.
            on_file_uploaded: Notification after each shared object closes successfully.
        Returns:
            Durable physical build reference containing no worker-local paths.
        Raises:
            ValueError: If native identity is invalid.
            OSError: If publication fails.
        """
        from kumo.engine._artifact_io import publish_snapshot

        return publish_snapshot(self, snapshot, on_file_uploaded)

    def restore_snapshot(self, artifact: SnapshotArtifact) -> GraphSnapshot:
        """Restore a verified physical graph into this process's scratch root.

        Args:
            artifact: Published physical build reference.
        Returns:
            Snapshot with paths local to the caller.
        Raises:
            ValueError: If publication identity or native integrity differs.
            OSError: If loading fails.
        """
        from kumo.engine._artifact_io import restore_snapshot

        return restore_snapshot(self, artifact)

    def publish_training_table(
        self,
        table: TrainingTable,
        snapshot: SnapshotArtifact | GraphSnapshot,
        *,
        on_file_uploaded: Callable[[str, ArtifactFile], None] | None = None,
    ) -> TrainingTableArtifact:
        """Publish portable rows, attaching an available graph dependency.

        Args:
            table: Completed local training rows.
            snapshot: Producer graph or its published physical reference. A local
                graph is not uploaded implicitly.
            on_file_uploaded: Notification after each portable part finishes upload.
        Returns:
            Durable row inventory, provenance, and generation settings.
        Raises:
            ValueError: If the table has no identity or belongs to another graph.
            OSError: If publication fails.
        """
        from kumo.engine._artifact_io import publish_training_table

        return publish_training_table(self, table, snapshot, on_file_uploaded)

    def restore_training_table(self, artifact: TrainingTableArtifact) -> TrainingTable:
        """Restore a graph and verified rows into local training-table staging.

        Args:
            artifact: Published rows and their graph dependency.
        Returns:
            Training table with caller-local paths and published metadata.
        Raises:
            ValueError: If graph compatibility or row integrity fails.
            OSError: If download or normalization fails.
        """
        from kumo.engine._artifact_io import restore_training_table

        if artifact.snapshot is None:
            raise ValueError("Training table has no published graph dependency")
        return restore_training_table(
            self, artifact, self.restore_snapshot(artifact.snapshot)
        )


def _require_within_root(connector: Connector, path: str) -> None:
    from kumo_core.sources.object_store_sessions import ObjectStoreSessions

    sink = connector.sink_backend
    if not isinstance(sink, ObjectStoreSessions):
        return
    try:
        sink._resolved_directory(connector, path)
    except ValueError as error:
        target = sink._root_for(connector)
        within = (
            f"root_dir {sink.scheme}://{target.path}"
            if target is not None
            else "target"
        )
        raise ValueError(
            f"Invalid artifact_root {path!r} for {type(connector).__name__} "
            f"({within}): {error}"
        ) from error
