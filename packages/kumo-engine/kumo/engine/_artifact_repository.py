# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Artifact ingestion, publication, and restoration, independent of tracking."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from contextvars import copy_context
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from filelock import FileLock
from pyarrow.fs import FileSystem, FileType

from kumo.engine._mlops import MLOps
from kumo.engine._scratch import get_scratch_dir
from kumo.engine._snapshot_io import (
    _CHUNK,
    _location,
    _open_output,
    _read_json,
    _stopped,
    _transfer,
    _write,
)

if TYPE_CHECKING:
    from kumo.engine.graph import GraphSnapshot
    from kumo.engine.pquery.training_table import TrainingTable

logger = logging.getLogger(__name__)
_FORMAT = 1
_DOWNLOAD_WORKERS = 4
_DOWNLOAD_LOCKS = 64
_REFERENCE = "kumo_artifact.json"
_GENERATION = re.compile(r"[0-9a-f]{32}")
_KEY = re.compile(r"[a-zA-Z0-9_@-]+")


@dataclass(frozen=True)
class ArtifactHandle:
    """Credential-free generation reference for a snapshot, rows, or native extension."""

    kind: Literal["snapshot", "training_table", "ingested_training_table"]
    key: str
    generation: str
    path: str

    def __post_init__(self) -> None:
        if (
            self.kind not in ("snapshot", "training_table", "ingested_training_table")
            or not _KEY.fullmatch(self.key)
            or not _GENERATION.fullmatch(self.generation)
        ):
            raise ValueError("Malformed artifact handle.")


@dataclass(frozen=True)
class ArtifactEvent:
    """Storage notification emitted only after a file closes successfully."""

    action: Literal["start", "file", "commit", "abort"]
    handle: ArtifactHandle
    relative_path: str = ""
    size: int = 0


Observer = Callable[[ArtifactEvent], None]
ArtifactKind = Literal["snapshot", "training_table", "ingested_training_table"]
EventAction = Literal["start", "file", "commit", "abort"]


def _relative(name: str) -> str:
    if (
        not name
        or name.startswith("/")
        or "\\" in name
        or any(part in ("", ".", "..") for part in name.split("/"))
    ):
        raise ValueError(f"Invalid artifact relative path: {name!r}")
    return name


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _compatibility() -> dict[str, Any]:
    from kumo.engine._provenance import environment
    from kumo.engine._version import __version__

    build = environment()
    compatibility = {
        name: getattr(build, name)
        for name in (
            "kumo_engine",
            "build_commit",
            "diskgraph",
            "diskgraph_build_commit",
        )
    }
    compatibility["kumo_engine"] = __version__
    return compatibility


def _reference_generation(filesystem: FileSystem, root: str) -> str | None:
    marker = f"{root.rstrip('/')}/{_REFERENCE}"
    reference = _read_json(filesystem, marker)
    if reference is None and filesystem.get_file_info(marker).type is not FileType.File:
        return None
    if (
        not isinstance(reference, dict)
        or set(reference) != {"generation"}
        or not isinstance(reference["generation"], str)
        or not _GENERATION.fullmatch(reference["generation"])
    ):
        raise ValueError("Corrupt native artifact reference.")
    return reference["generation"]


class ArtifactRepository:
    """Publish artifacts and restore validated, node-local snapshots and tables.

    Args:
        settings: MLOps storage root and provenance settings.
        observer: Optional synchronous observer; it may apply backpressure.
    """

    def __init__(self, settings: MLOps, observer: Observer | None = None) -> None:
        self.settings = settings
        self.connector = settings.root.connector
        self.root = settings.root.path.rstrip("/")
        self.observer = observer
        self._rows: dict[tuple[Path, ArtifactHandle], TrainingTable] = {}
        self._download_slots = threading.BoundedSemaphore(_DOWNLOAD_WORKERS)
        self._row_lock = threading.Lock()

    def _notify(
        self, action: EventAction, handle: ArtifactHandle, name: str = "", size: int = 0
    ) -> None:
        if self.observer is not None:
            self.observer(ArtifactEvent(action, handle, name, size))

    def _path(self, kind: str, key: str) -> str:
        if kind not in (
            "snapshot",
            "training_table",
            "ingested_training_table",
        ) or not _KEY.fullmatch(key):
            raise ValueError("Invalid artifact kind or key.")
        folder = {
            "snapshot": "snapshots",
            "training_table": "training_tables",
            "ingested_training_table": "native_training_tables",
        }[kind]
        suffix = key.replace("@", "/") if kind == "snapshot" else key
        return "/".join(part for part in (self.root, folder, suffix) if part)

    def lookup(self, kind: ArtifactKind, key: str) -> ArtifactHandle | None:
        """Return a compatible committed handle, or None for an unpublished key.

        Raises:
            ValueError: A committed reference is corrupt or incompatible.
        """
        path = self._path(kind, key)
        filesystem, root = _location(self.connector, path)
        if kind == "snapshot":
            from kumo.engine._snapshot_io import read

            if (
                filesystem.get_file_info(f"{root}/kumo_snapshot.json").type
                is FileType.NotFound
            ):
                return None
            _, manifest = read(self.connector, path)
            return ArtifactHandle(kind, key, manifest["generation"], path)
        if kind == "training_table":
            if filesystem.get_file_info(f"{root}/_SUCCESS").type is FileType.NotFound:
                return None
            row_generation, _ = self._row_export(path, key)
            return ArtifactHandle(kind, key, row_generation, path)
        generation = _reference_generation(filesystem, root)
        if generation is None:
            return None
        handle = ArtifactHandle(kind, key, generation, path)
        self.manifest(handle)
        return handle

    def manifest(self, handle: ArtifactHandle) -> dict[str, Any]:
        """Read authoritative completion metadata for a pinned generation.

        Raises:
            ValueError: Metadata is missing, incompatible, or malformed.
        """
        if handle.kind == "snapshot":
            from kumo.engine._snapshot_io import read

            _, manifest = read(self.connector, handle.path)
            if (
                manifest["generation"] != handle.generation
                or manifest["snapshot_id"] != handle.key
            ):
                raise ValueError(
                    "The pinned snapshot generation is no longer available."
                )
            return manifest
        if handle.kind == "training_table":
            generation, provenance = self._row_export(handle.path, handle.key)
            if generation != handle.generation:
                raise ValueError(
                    "The pinned training-table export is no longer available."
                )
            return provenance
        filesystem, root = _location(self.connector, handle.path)
        manifest = _read_json(filesystem, f"{root}/{handle.generation}/inventory.json")
        if (
            not isinstance(manifest, dict)
            or manifest.get("format") != _FORMAT
            or manifest.get("handle") != asdict(handle)
            or manifest.get("compatibility") != _compatibility()
            or not isinstance(manifest.get("files"), dict)
            or not manifest["files"]
        ):
            raise ValueError(
                f"Corrupt or incompatible committed artifact {handle.key}."
            )
        for name, entry in manifest["files"].items():
            _relative(name)
            if (
                not isinstance(entry, dict)
                or type(entry.get("size")) is not int
                or entry["size"] < 0
                or not isinstance(entry.get("sha256"), str)
                or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
            ):
                raise ValueError(f"Corrupt artifact inventory for {handle.key}.")
        return manifest

    def _row_export(self, path: str, key: str) -> tuple[str, dict[str, Any]]:
        """Read existing export markers and provenance without adding a format."""
        from kumo_core.artifact_export import EXPORT_MARKER_NAME
        from kumo_core.artifacts import PROVENANCE_FILE

        filesystem, root = _location(self.connector, path)
        if filesystem.get_file_info(f"{root}/_SUCCESS").type is not FileType.File:
            raise ValueError("Training-table row export is incomplete.")
        with filesystem.open_input_stream(f"{root}/{EXPORT_MARKER_NAME}") as reader:
            marker = reader.read()
        with filesystem.open_input_stream(f"{root}/{PROVENANCE_FILE}") as reader:
            payload = reader.read()
        provenance = json.loads(payload)
        if (
            not re.fullmatch(b"[0-9a-f]{64}", marker)
            or not isinstance(provenance, dict)
            or provenance.get("kind") != "training_table"
            or provenance.get("id") != key
        ):
            raise ValueError("Invalid training-table row export identity.")
        from kumo.engine.pquery.training_table import _listed, _signature

        signature = json.dumps(
            _signature(_listed(filesystem, root)), default=str
        ).encode()
        return hashlib.sha256(marker + payload + signature).hexdigest()[:32], provenance

    def publish_snapshot(self, snapshot: GraphSnapshot) -> ArtifactHandle:
        """Publish a snapshot using the existing export format and completion marker.

        Args:
            snapshot: Complete local snapshot to publish.

        Returns:
            Handle pinned to the committed snapshot generation.

        Raises:
            RuntimeError: Snapshot export or completion metadata cannot be published.
        """
        from kumo_core.artifacts import PROVENANCE_FILE

        from kumo.engine._manifest import SnapshotManifest
        from kumo.engine._mlops import snapshot_path
        from kumo.engine._snapshot_io import export

        try:
            self.settings.locate(
                snapshot.index_path / PROVENANCE_FILE,
                SnapshotManifest,
                snapshot_path(snapshot),
            )
            path = self.settings.root.location("snapshots")
            export(snapshot, self.connector, path, self.observer)
            handle = self.lookup("snapshot", snapshot.id)
            if handle is None:
                raise ValueError("Snapshot export is incomplete.")
            return handle
        except Exception as error:
            raise RuntimeError(
                f"Could not store snapshot {snapshot.id} under the "
                f"artifact root: {error}"
            ) from error

    def publish_tt_rows(self, table: TrainingTable) -> ArtifactHandle:
        """Publish labeled rows once through the existing MLOps export format.

        Args:
            table: Generated table with a stable identity and staged rows.

        Returns:
            Pinned row-export handle. No replication notifications are emitted.

        Raises:
            ValueError: The table has no stable identity.
            RuntimeError: The export or its completion metadata cannot be published.
        """
        from kumo_core.artifacts import PROVENANCE_FILE

        from kumo.engine._manifest import TrainingTableManifest

        if table.id is None:
            raise ValueError("Row publication needs a training-table identity.")
        path = self.settings.root.location(f"training_tables/{table.id}/")
        try:
            self.settings.locate(
                table.staging_dir / PROVENANCE_FILE,
                TrainingTableManifest,
                f"training_tables/{table.id}",
            )
            filesystem, root = _location(self.connector, path)
            if filesystem.get_file_info(f"{root}/_SUCCESS").type is not FileType.File:
                table._upload(filesystem, f"{root}/")
            handle = self.lookup("training_table", table.id)
            if handle is None:
                raise ValueError("Training-table row export is incomplete.")
            return handle
        except Exception as error:
            raise RuntimeError(
                f"Could not store training table {table.id} under the "
                f"artifact root: {error}"
            ) from error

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

        from kumo.engine.pquery.training_table import TrainingTable

        if table.artifact_handle is None or snapshot.artifact_handle is None:
            raise ValueError("Remote ingestion needs published rows and snapshot.")
        previous = self.lookup("ingested_training_table", tt_id)
        if previous is not None:
            metadata = self.manifest(previous)["metadata"]
            if metadata["rows"] != asdict(table.artifact_handle) or metadata[
                "snapshot"
            ] != asdict(snapshot.artifact_handle):
                raise ValueError(
                    "Fit ingestion identity belongs to different rows or snapshot."
                )
            loaded = self.load(previous)
            assert isinstance(loaded, TrainingTable)
            return loaded
        ingested = ingest_train_table(
            staging_dir=str(table.staging_dir),
            index_path=str(snapshot.index_path),
            tt_id=tt_id,
        )
        table = replace(table, _ingested_path=Path(ingested.extension_path))
        return replace(
            table, _artifact_handle=self.publish_tt_ingested(table, snapshot, tt_id)
        )

    def publish_tt_ingested(
        self, table: TrainingTable, snapshot: GraphSnapshot, tt_id: str
    ) -> ArtifactHandle:
        """Publish an existing native extension with its graph and row bindings.

        Args:
            table: Ingested table retaining its published row handle.
            snapshot: Published snapshot used for native ingestion.
            tt_id: Per-fit native extension identity.

        Returns:
            Pinned native-extension handle after publication completes.

        Raises:
            ValueError: Rows, snapshot, native extension or build identity is missing.
            OSError: Native files or metadata cannot be read or published.
        """
        from kumo_core.io.json import to_json_dict
        from kumo_core.training.export import read_spec

        if (
            table._ingested_path is None
            or table.artifact_handle is None
            or table.artifact_handle.kind != "training_table"
            or snapshot.artifact_handle is None
        ):
            raise ValueError("Native publication needs ingested rows and a snapshot.")
        extension = table._ingested_path
        spec = read_spec(str(table.staging_dir))
        native = json.loads((extension / "diskgraph_manifest.json").read_text())
        for stage in spec["split_stages"]:
            stage["parts"] = native["task_dataset"]["stages"][stage["key"]]["parts"]
        provenance = table.manifest
        return self._publish_native(
            "ingested_training_table",
            tt_id,
            extension,
            {
                "id": table.id,
                "query": table.query,
                "required_stages": table.required_stages,
                "generation_plan": to_json_dict(table.generation_plan),
                "snapshot": asdict(snapshot.artifact_handle),
                "rows": asdict(table.artifact_handle),
                "index_build_id": _build_id(snapshot.index_path),
                "provenance": None if provenance is None else provenance.to_dict(),
                "ingest_spec": spec,
            },
        )

    def _publish_native(
        self, kind: ArtifactKind, key: str, source: Path, metadata: dict[str, Any]
    ) -> ArtifactHandle:
        """Publish complete native payloads with completion and reference last."""
        if kind != "ingested_training_table":
            raise ValueError("Snapshots and rows must use their existing exporters.")
        identity = hashlib.sha256(self._path(kind, key).encode()).hexdigest()
        locks = get_scratch_dir() / "artifacts" / "publication-locks"
        locks.mkdir(parents=True, exist_ok=True)
        with FileLock(str(locks / identity)):
            return self._publish(kind, key, source, metadata)

    def _publish(
        self, kind: ArtifactKind, key: str, source: Path, metadata: dict[str, Any]
    ) -> ArtifactHandle:
        previous = self.lookup(kind, key)
        if previous is not None:
            stored = self.manifest(previous)["metadata"]
            if any(
                stored.get(key) != metadata.get(key)
                for key in ("rows", "snapshot")
                if key in metadata or key in stored
            ):
                raise ValueError(
                    "Fit ingestion identity belongs to different rows or snapshot."
                )
            self.validate_remote(previous)
            return previous
        path = self._path(kind, key)
        handle = ArtifactHandle(kind, key, uuid4().hex, path)
        filesystem, root = _location(self.connector, path)
        base = f"{root}/{handle.generation}"
        inventory: dict[str, Any] = {}
        self._notify("start", handle)
        try:
            files = [file for file in source.rglob("*") if file.is_file()]
            sizes = {file: file.stat().st_size for file in files}
            files.sort(key=lambda file: -sizes[file])

            def upload(client: Any, local: Path, stop: threading.Event) -> tuple:
                name = _relative(local.relative_to(source).as_posix())
                size = sizes[local]
                checksum = hashlib.sha256()
                with (
                    local.open("rb") as reader,
                    _open_output(client, f"{base}/files/{name}", size) as writer,
                ):
                    while chunk := reader.read(_CHUNK):
                        _stopped(stop)
                        checksum.update(chunk)
                        writer.write(chunk)
                if size != local.stat().st_size:
                    raise OSError(f"Artifact file changed during publication: {name}")
                self._notify("file", handle, name, size)
                return name, {"size": size, "sha256": checksum.hexdigest()}

            inventory = dict(
                _transfer(
                    self.connector,
                    path,
                    files,
                    [sizes[file] for file in files],
                    upload,
                    "artifact publication",
                )
            )
            if not inventory:
                raise ValueError("Cannot publish an empty native artifact.")
            manifest = {
                "format": _FORMAT,
                "handle": asdict(handle),
                "compatibility": _compatibility(),
                "files": inventory,
                "metadata": metadata,
            }
            _write(filesystem, f"{base}/inventory.json", json.dumps(manifest).encode())
            reference = json.dumps({"generation": handle.generation}).encode()
            if filesystem.type_name == "local":
                temporary = f"{base}/reference.json"
                _write(filesystem, temporary, reference)
                filesystem.move(temporary, f"{root}/{_REFERENCE}")
            else:
                _write(filesystem, f"{root}/{_REFERENCE}", reference)
        except BaseException:
            self._notify("abort", handle)
            raise
        self._notify("commit", handle)
        return handle

    def load(
        self, handle: ArtifactHandle, local: Path | None = None
    ) -> GraphSnapshot | TrainingTable:
        """Restore a snapshot, generated rows, or a graph-bound native extension.

        Args:
            handle: Credential-free pinned generation reference.
            local: Original snapshot/native directory, avoiding its download.

        Returns:
            A node-local snapshot, generated-row table, or ingested sampling table.

        Raises:
            ValueError: Files, generation, or snapshot binding do not match.
            OSError: A required file cannot be restored.
        """
        from kumo_core.io.json import from_json_dict
        from kumo_core.model_plan import TrainingTableGenerationPlan

        from kumo.engine._manifest import TrainingTableManifest
        from kumo.engine.graph import GraphSnapshot
        from kumo.engine.pquery.training_table import TrainingTable

        manifest = self.manifest(handle)
        if handle.kind == "snapshot":
            from kumo.engine import _snapshot_io as snapshots
            from kumo.engine.graph import _store

            if local is None:
                _, root = snapshots._location(self.connector, handle.path)
                build = snapshots.exported_build_id(
                    self.connector, handle.path, f"{root}/{handle.generation}"
                )
                existing = _store().existing_build(build) if build is not None else None
                if existing is not None:
                    local = Path(existing.index_path)
            if local is not None:
                snapshots._verify(handle.path, local, manifest)
            directory = self.materialize(handle) if local is None else local
            snapshot = GraphSnapshot(
                manifest["snapshot_id"],
                directory,
                manifest["graph_config"],
                _version=manifest["data_version"],
                _artifact_handle=handle,
            )
            provenance = snapshot.manifest
            return replace(
                snapshot,
                record_sources=None
                if provenance is None
                else provenance.record_sources,
            )
        if handle.kind == "training_table":
            return self._load_rows(handle, manifest)
        metadata = manifest["metadata"]
        snapshot = self.load(ArtifactHandle(**metadata["snapshot"]))
        assert isinstance(snapshot, GraphSnapshot)
        if _build_id(snapshot.index_path) != metadata["index_build_id"]:
            raise ValueError(
                "Ingested training table belongs to a different snapshot build."
            )
        directory = self._install_extension(handle, snapshot, local, manifest)
        table = TrainingTable(
            query=metadata["query"],
            staging_dir=directory,
            train_table_path=directory / "tt.parquet",
            manifest_path=directory / "manifest.json",
            required_stages=tuple(metadata["required_stages"]),
            generation_plan=from_json_dict(
                metadata["generation_plan"], TrainingTableGenerationPlan
            ),
            id=metadata["id"],
            _artifact_handle=handle,
            _ingested_path=directory,
            _stored_manifest=(
                None
                if metadata.get("provenance") is None
                else TrainingTableManifest.from_dict(metadata["provenance"])
            ),
        )
        return table

    def _load_rows(
        self, handle: ArtifactHandle, manifest: dict[str, Any]
    ) -> TrainingTable:
        """Restore split-labeled exports locally without query generation or ingestion."""
        from kumo_core.io.json import from_json_dict
        from kumo_core.model_plan import TrainingTableGenerationPlan
        from kumo_core.training.custom_table import contract
        from kumoapi.model_plan import \
            TrainingTableGenerationPlan as PublicGenerationPlan
        from kumoapi.train import TrainingTableSpec
        from pyarrow import parquet

        from kumo.engine._manifest import TrainingTableManifest
        from kumo.engine._mlops import MLOps
        from kumo.engine.graph import GraphSnapshot
        from kumo.engine.pquery.predictive_query import PredictiveQuery
        from kumo.engine.pquery.training_table import TrainingTable, _listed

        with self._row_lock:
            cache_key = (get_scratch_dir().resolve(), handle)
            cached = self._rows.get(cache_key)
            if cached is not None and cached.staging_dir.is_dir():
                return cached
            provenance = TrainingTableManifest.from_dict(manifest)
            if (
                provenance.parents is None
                or provenance.query is None
                or provenance.generation_plan is None
            ):
                raise ValueError(
                    "Training-table export lacks reconstruction provenance."
                )
            parent = self.lookup("snapshot", provenance.parents.snapshot.id)
            if parent is None:
                raise ValueError("Training-table export's snapshot is not published.")
            snapshot = self.load(parent)
            assert isinstance(snapshot, GraphSnapshot)
            filesystem, root = _location(self.connector, handle.path)
            parts = [
                file
                for file in _listed(filesystem, root)
                if file.path.endswith(".parquet")
            ]
            if not parts:
                raise ValueError("Training-table export has no Parquet parts.")
            schema = parquet.read_schema(parts[0].path, filesystem=filesystem)
            weight = contract()["weight_output_column"]
            table = TrainingTable.from_source_table(
                self.connector[handle.path],
                TrainingTableSpec(
                    split_col="SPLIT",
                    weight_col=weight if weight in schema.names else None,
                ),
                pq=PredictiveQuery._from_snapshot(snapshot, provenance.query),
                snapshot=snapshot,
                plan=from_json_dict(provenance.generation_plan, PublicGenerationPlan),
                mlops=MLOps((self.connector, self.root), store=False),
            )
            self.manifest(handle)
            table = replace(
                table,
                id=handle.key,
                generation_plan=from_json_dict(
                    provenance.generation_plan, TrainingTableGenerationPlan
                ),
                _artifact_handle=handle,
                _stored_manifest=provenance,
            )
            self._rows[cache_key] = table
            return table

    def _install_extension(
        self,
        handle: ArtifactHandle,
        snapshot: GraphSnapshot,
        local: Path | None,
        manifest: dict[str, Any],
    ) -> Path:
        """Install verified native files with node-local paths without copying payloads."""
        from kumo_core.training.export import INGEST_SPEC

        target = (
            snapshot.index_path
            / "train_tables"
            / f"replica-{handle.key}-{handle.generation}"
        )
        if local == target:
            # Installed manifests have local bindings, unlike the published bytes.
            local = None
        native_manifest = target / "diskgraph_manifest.json"
        if (
            local is None
            and native_manifest.is_file()
            and _digest(native_manifest)
            == manifest["files"][native_manifest.name]["sha256"]
        ):
            local = target
        source = self.materialize(handle) if local is None else local
        if local is not None:
            self._verify(local, manifest)
        native = json.loads((source / "diskgraph_manifest.json").read_text())
        native["tt_id"] = target.name
        native["graph_index_path"] = str(snapshot.index_path)
        native["tt_extension_path"] = str(target)
        native["diskgraph_manifest_path"] = str(target / "diskgraph_manifest.json")
        task = native["task_dataset"]
        task["graph_index_path"] = str(snapshot.index_path)
        task["tt_extension_path"] = str(target)
        for stage in task["stages"].values():
            stage["index_path"] = str(target)
        spec = manifest["metadata"]["ingest_spec"]
        target.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{target}.lock"):
            if target.is_dir():
                self._verify(
                    target,
                    {
                        "files": {
                            name: entry
                            for name, entry in manifest["files"].items()
                            if name != "diskgraph_manifest.json"
                        }
                    },
                )
                if (
                    json.loads((target / "diskgraph_manifest.json").read_text())
                    != native
                ):
                    raise ValueError("Conflicting ingested training-table binding.")
                if json.loads((target / INGEST_SPEC).read_text()) != spec:
                    raise ValueError(
                        "Conflicting restored training-table export metadata."
                    )
                return target
            staging = target.with_name(f".{target.name}-{handle.generation}.loading")
            if staging.exists():
                shutil.rmtree(staging)
            shutil.copytree(source, staging, copy_function=os.link)
            # Break the hard link before rewriting the node-local path bindings.
            (staging / "diskgraph_manifest.json").unlink()
            (staging / "diskgraph_manifest.json").write_text(json.dumps(native))
            (staging / INGEST_SPEC).unlink(missing_ok=True)
            (staging / INGEST_SPEC).write_text(json.dumps(spec))
            os.replace(staging, target)
        return target

    def validate_remote(self, handle: ArtifactHandle) -> None:
        """Validate row-export identity or verify checksummed native payloads.

        Raises:
            ValueError: An export changed or a native payload is truncated or corrupt.
        """
        manifest = self.manifest(handle)
        if handle.kind == "training_table":
            return
        if handle.kind == "snapshot":
            from kumo.engine._snapshot_io import _index_files

            filesystem, root = _location(self.connector, handle.path)
            _, files, _ = _index_files(
                handle.path, f"{root}/{handle.generation}", manifest, self.connector
            )
            for name, size in files:
                if (
                    filesystem.get_file_info(
                        f"{root}/{handle.generation}/index/{name}"
                    ).size
                    != size
                ):
                    raise ValueError(f"Truncated snapshot file: {name}")
            return
        filesystem, root = _location(self.connector, handle.path)
        for name, expected in manifest["files"].items():
            checksum = hashlib.sha256()
            size = 0
            with filesystem.open_input_stream(
                f"{root}/{handle.generation}/files/{name}"
            ) as reader:
                while chunk := reader.read(_CHUNK):
                    size += len(chunk)
                    checksum.update(chunk)
            if size != expected["size"] or checksum.hexdigest() != expected["sha256"]:
                raise ValueError(f"Corrupt committed artifact file: {name}")

    def _cache(self, handle: ArtifactHandle) -> Path:
        namespace = hashlib.sha256(handle.path.encode()).hexdigest()[:16]
        return get_scratch_dir() / "artifacts" / namespace / handle.generation

    def receive(self, event: ArtifactEvent) -> None:
        """Stage completed files concurrently, deduplicating paths and fencing aborts.

        Raises:
            OSError: Download fails.
        """
        cache = self._cache(event.handle)
        cache.parent.mkdir(parents=True, exist_ok=True)
        aborted = cache.with_suffix(".aborted")
        if event.action == "abort":
            with FileLock(f"{cache}.lock"):
                aborted.touch()
                with _file_locks(cache, (), all_stripes=True):
                    staging = cache.with_suffix(".staging")
                    if staging.exists():
                        shutil.rmtree(staging)
            return
        if event.action != "file":
            return
        name = _relative(event.relative_path)
        with _file_locks(cache, [name]):
            if cache.exists() or aborted.exists():
                return
            self._fetch(event.handle, name, event.size, cache.with_suffix(".staging"))

    def _download_files(
        self,
        handle: ArtifactHandle,
        files: dict[str, int | dict[str, Any]],
        staging: Path,
    ) -> None:
        """Download missing files in parallel and join writers before releasing locks."""
        if not files:
            return
        with ThreadPoolExecutor(max_workers=min(_DOWNLOAD_WORKERS, len(files))) as pool:
            pending = [
                pool.submit(
                    copy_context().run, self._fetch, handle, name, entry, staging
                )
                for name, entry in files.items()
            ]
            try:
                for future in as_completed(pending):
                    future.result()
            except BaseException:
                for future in pending:
                    future.cancel()
                raise

    def _fetch(
        self,
        handle: ArtifactHandle,
        name: str,
        expected: int | dict[str, Any],
        staging: Path,
    ) -> None:
        with self._download_slots:
            target = staging / name
            size = expected if isinstance(expected, int) else expected["size"]
            checksum = None if isinstance(expected, int) else expected["sha256"]
            if (
                target.is_file()
                and target.stat().st_size == size
                and (checksum is None or _digest(target) == checksum)
            ):
                return
            target.parent.mkdir(parents=True, exist_ok=True)
            filesystem, root = _location(self.connector, handle.path)
            digest = hashlib.sha256()
            folder = "index" if handle.kind == "snapshot" else "files"
            remote = f"{root}/{handle.generation}/{folder}/{name}"
            with (
                filesystem.open_input_stream(remote) as reader,
                target.open("wb") as writer,
            ):
                while chunk := reader.read(_CHUNK):
                    if checksum is not None:
                        digest.update(chunk)
                    writer.write(chunk)
            if target.stat().st_size != size or (
                checksum is not None and digest.hexdigest() != checksum
            ):
                raise ValueError(f"Corrupt committed artifact file: {name}")

    def materialize(self, handle: ArtifactHandle) -> Path:
        """Restore exported rows or atomically reconcile a validated native replica.

        Returns:
            Node-local complete directory.

        Raises:
            ValueError: A committed artifact is corrupt or incompatible.
        """
        if handle.kind == "snapshot":
            return self._materialize_snapshot(handle)
        manifest = self.manifest(handle)
        if handle.kind == "training_table":
            return self._load_rows(handle, manifest).staging_dir
        cache = self._cache(handle)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{cache}.lock"):
            if cache.is_dir():
                self._verify(cache, manifest)
                return cache
            with _file_locks(cache, manifest["files"]):
                staging = cache.with_suffix(".staging")
                self._download_files(handle, manifest["files"], staging)
                os.replace(staging, cache)
        return cache

    def _materialize_snapshot(self, handle: ArtifactHandle) -> Path:
        from kumo_core.artifacts import PROVENANCE_FILE
        from kumo_core.diskgraph.snapshot import (
            DiskgraphIngestResult,
            write_diskgraph_success_marker,
        )

        from kumo.engine import _snapshot_io as snapshots

        manifest = self.manifest(handle)
        cache = self._cache(handle)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{cache}.lock"):
            if cache.is_dir():
                snapshots._verify(handle.path, cache, manifest)
                return cache
            _, root = _location(self.connector, handle.path)
            index_manifest, files, provenance = snapshots._index_files(
                handle.path, f"{root}/{handle.generation}", manifest, self.connector
            )
            with _file_locks(cache, dict(files)):
                staging = cache.with_suffix(".staging")
                self._download_files(handle, dict(files), staging)
                (staging / snapshots._INDEX_MANIFEST).write_bytes(index_manifest)
                write_diskgraph_success_marker(
                    str(staging), DiskgraphIngestResult.for_index(cache)
                )
                snapshots._verify(handle.path, staging, manifest)
                snapshots._check_readable(staging, manifest)
                if provenance is not None:
                    (staging / PROVENANCE_FILE).write_bytes(provenance)
                (staging / snapshots._EXPORT_IDENTITY).write_text(
                    snapshots.export_identity(manifest)
                )
                os.replace(staging, cache)
        return cache

    @staticmethod
    def _verify(directory: Path, manifest: dict[str, Any]) -> None:
        for name, entry in manifest["files"].items():
            path = directory / name
            if (
                not path.is_file()
                or path.stat().st_size != entry["size"]
                or _digest(path) != entry["sha256"]
            ):
                raise ValueError(f"Corrupt committed artifact file: {name}")


def _build_id(index: Path) -> str:
    build = json.loads((index / "index_metadata.json").read_text()).get(
        "index_build_id"
    )
    if not isinstance(build, str) or not build:
        raise ValueError("An ingested table needs the exact snapshot build identity.")
    return build


@contextmanager
def _file_locks(
    cache: Path, names: Iterable[str], *, all_stripes: bool = False
) -> Iterator[None]:
    """Fence each file against duplicate downloads and whole-artifact finalization."""
    directory = cache.with_suffix(".file-locks")
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        # Bound open lock files even for indexes containing thousands of parts.
        stripes = {
            int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")
            % _DOWNLOAD_LOCKS
            for name in names
        }
        for stripe in range(_DOWNLOAD_LOCKS) if all_stripes else sorted(stripes):
            locks.enter_context(FileLock(str(directory / str(stripe))))
        yield
