# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Upload notifications and publication-scoped verified peer downloads."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from uuid import uuid4

from kumo_core.io.artifact import ArtifactFile, download_file, relative_path
from kumo_core.sources.cpu import DOWNLOAD_OVERSUBSCRIPTION, download_workers
from kumo_core.sources.parallel import WorkCancelled
from pyarrow.fs import FileSystem

logger = logging.getLogger(__name__)


class Replicator:
    """Notify persistent actors after each successful object upload.

    Args:
        peers: Receiver actor handles, excluding the producing actor.
        filesystem: Serializable resolver for receiver-local authentication.
    """

    def __init__(
        self, peers: list[Any], filesystem: Callable[[str], FileSystem]
    ) -> None:
        import ray
        from ray.exceptions import RayError

        self._ray = ray
        self.publication = uuid4().hex
        self._peers = []
        self._pending: list[Any] = []
        self._files: list[ArtifactFile] = []
        self._lock = threading.Lock()
        self._accepting = True
        self._finished = False
        pending = [
            (peer, peer.begin.remote(self.publication, filesystem)) for peer in peers
        ]
        for peer, result in pending:
            try:
                ray.get(result)
                self._peers.append(peer)
            except RayError as error:
                logger.error(
                    "Could not initialize replica download (%s)", type(error).__name__
                )

    def __enter__(self) -> Self:
        """Keep receiver download pools open during publication."""
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Drain unfinished downloads without masking the producer's error."""
        from ray.exceptions import RayError

        with self._lock:
            self._accepting = False
        if not self._finished:
            for peer in self._peers:
                try:
                    self._ray.get(peer.abort.remote(self.publication))
                except RayError as error:
                    logger.error(
                        "Could not abort replica download (%s)", type(error).__name__
                    )

    def uploaded(self, directory: str, entry: ArtifactFile) -> None:
        """Broadcast an uploaded file without waiting for receiver disk I/O.

        Args:
            directory: Resolved shared directory containing entry.name.
            entry: Expected published file bytes, computed during upload.
        Raises:
            WorkCancelled: If the publication scope has already closed.
            Exception: Propagates actor submission failures.
        """
        with self._lock:
            if not self._accepting:
                raise WorkCancelled("artifact publication is closed")
            self._files.append(entry)
            self._pending.extend(
                peer.receive.remote(self.publication, directory, entry)
                for peer in self._peers
            )
            if len(self._pending) >= max(1, len(self._peers)) * 128:
                pending, self._pending = self._pending, []
                self._wait_notifications(pending)

    def _wait_notifications(self, pending: list[Any]) -> None:
        from ray.exceptions import RayError

        for result in pending:
            try:
                self._ray.get(result)
            except RayError as error:
                logger.error(
                    "Could not queue replica download (%s)", type(error).__name__
                )

    def finish(self, completion: object) -> None:
        """Drain notifications and ask peers to install an already committed artifact.

        Receiver errors are logged; the cluster's subsequent readiness check
        retries them against durable storage and reports unresolved placements.

        Args:
            completion: SDK-owned reference and store sent to receiver.complete.
        """
        from ray.exceptions import RayError

        with self._lock:
            self._accepting = False
            pending, self._pending = self._pending, []
        self._wait_notifications(pending)
        completed = [
            peer.complete.remote(self.publication, tuple(self._files), completion)
            for peer in self._peers
        ]
        for result in completed:
            try:
                self._ray.get(result)
            except RayError as error:
                logger.error(
                    "Replica requires recovery from shared storage (%s)",
                    type(error).__name__,
                )
        self._finished = True


@dataclass
class _Downloads:
    filesystem: Callable[[str], FileSystem]
    pool: ThreadPoolExecutor
    files: dict[str, tuple[ArtifactFile, Future[None]]] = field(default_factory=dict)


class ArtifactReceiver:
    """Receive verified files inside a worker actor while uploads continue.

    This regular Python component owns publication-scoped download pools; it is
    not a Ray actor. The containing actor forwards its replication RPCs here.

    Args:
        root: Persistent node-local scratch root.
    """

    def __init__(self, root: str) -> None:
        import ray

        context = ray.get_runtime_context()
        self.node_id = context.get_node_id()
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        cpus = context.get_assigned_resources().get("CPU", 1)
        self._download_limit = max(1, math.ceil(cpus * DOWNLOAD_OVERSUBSCRIPTION))
        self._downloads: dict[str, _Downloads] = {}

    def begin(self, publication: str, filesystem: Callable[[str], FileSystem]) -> None:
        """Open one publication's receiver pool.

        Args:
            publication: Unique transfer identity.
            filesystem: Worker-local authentication resolver.
        Raises:
            ValueError: If this publication is already open.
        """
        relative_path(publication)
        if publication in self._downloads:
            raise ValueError("Replica publication is already open")
        self._downloads[publication] = _Downloads(
            filesystem,
            ThreadPoolExecutor(
                max_workers=download_workers(self._download_limit),
                thread_name_prefix="kumo-artifact-download",
            ),
        )

    def receive(self, publication: str, directory: str, entry: ArtifactFile) -> None:
        """Acknowledge scheduling a download without blocking actor RPC handling.

        Args:
            publication: Open transfer identity.
            directory: Resolved remote directory.
            entry: Relative filename, byte size, and SHA-256.
        Raises:
            ValueError: If the filename was already scheduled.
            KeyError: If the publication is not open.
        """
        relative_path(entry.name)
        downloads = self._downloads[publication]
        if entry.name in downloads.files:
            raise ValueError("Replica file was already scheduled")
        future = downloads.pool.submit(
            self._download,
            downloads.filesystem,
            directory,
            entry,
            self.root / "downloads" / publication,
        )
        downloads.files[entry.name] = (entry, future)

    def _download(
        self,
        filesystem: Callable[[str], FileSystem],
        directory: str,
        entry: ArtifactFile,
        target: Path,
    ) -> None:
        download_file(filesystem(entry.name), directory, entry, target)

    def seal(self, publication: str, files: tuple[ArtifactFile, ...]) -> Path:
        """Wait for an exact verified inventory before allowing local installation.

        Args:
            publication: Open transfer identity.
            files: Complete producer inventory.
        Returns:
            Worker-local directory containing the downloaded inventory.
        Raises:
            ValueError: If scheduled files differ from the complete inventory.
            OSError: If any download fails.
        """
        downloads = self._downloads.pop(publication)
        try:
            if {name: entry for name, (entry, _) in downloads.files.items()} != {
                entry.name: entry for entry in files
            }:
                raise ValueError("Replica inventory is incomplete")
            for _, future in downloads.files.values():
                future.result()
        finally:
            downloads.pool.shutdown(wait=True, cancel_futures=True)
        return self.root / "downloads" / publication

    def abort(self, publication: str) -> None:
        """Cancel queued work and drain active downloads without installing files.

        Args:
            publication: Transfer to abandon; already closed transfers are ignored.
        """
        downloads = self._downloads.pop(publication, None)
        if downloads is not None:
            downloads.pool.shutdown(wait=True, cancel_futures=True)
