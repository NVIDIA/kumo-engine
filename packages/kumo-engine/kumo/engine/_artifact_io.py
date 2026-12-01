# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publish and restore artifacts using the existing MLOps layouts."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

from filelock import FileLock
from kumo.engine import _snapshot_io
from kumo.engine._artifacts import SnapshotArtifact, TrainingTableArtifact
from kumo.engine._manifest import embedded, manifest_bytes, write_manifest
from kumo.engine._scratch import get_scratch_dir
from kumo.engine.graph import GraphSnapshot
from kumo.engine.pquery import PredictiveQuery, TrainingTable
from kumo.engine.storage import ArtifactStore
from kumo_core.artifacts import PROVENANCE_FILE
from kumo_core.io.artifact import ArtifactFile, download_file, relative_path
from kumo_core.io.json import from_json_dict, to_json_dict
from kumo_core.io.transfer import check_cancelled, transfer_files
from kumo_core.training.custom_table import contract
from kumo_core.training.export import read_spec, stage_parts
from kumoapi.model_plan import TrainingTableGenerationPlan
from kumoapi.train import TrainingTableSpec
from pyarrow import parquet
from pyarrow.fs import FileInfo, FileSystem, FileType

logger = logging.getLogger(__name__)
Reference = TypeVar("Reference", SnapshotArtifact, TrainingTableArtifact)


def _reference_path(kind: str, key: str) -> str:
    identity = hashlib.sha256(key.encode()).hexdigest()
    return f"references/{kind}/{identity}.json"


def _write_reference(store: ArtifactStore, path: str, value: Reference) -> None:
    _write_metadata(
        store, path, json.dumps(to_json_dict(value), sort_keys=True).encode()
    )


def _write_metadata(store: ArtifactStore, path: str, payload: bytes) -> None:
    filesystem, destination = store.filesystem(path)
    if filesystem.type_name == "local":
        temporary = f"{destination}.{uuid4().hex}.tmp"
        _snapshot_io._write(filesystem, temporary, payload)
        filesystem.move(temporary, destination)
    else:
        _snapshot_io._write(filesystem, destination, payload)


def find_reference(
    store: ArtifactStore, kind: str, key: str, expected: type[Reference]
) -> Reference | None:
    """Read a committed artifact reference without loading its data.

    Args:
        store: Shared artifact storage.
        kind: Reference namespace.
        key: Logical identity within the namespace.
        expected: Concrete reference type.
    Returns:
        Committed reference, or None when it has not been published.
    Raises:
        ValueError: If stored metadata is malformed.
        OSError: If storage access fails.
    """
    filesystem, path = store.filesystem(_reference_path(kind, key))
    value = _snapshot_io._read_json(filesystem, path)
    if value is None:
        return None
    reference = from_json_dict(value, expected)
    relative_path(reference.location)
    if reference.id != key:
        raise ValueError("Artifact metadata has another logical identity")
    if isinstance(reference, SnapshotArtifact):
        try:
            root, marker = _snapshot_io.read(
                store.connector, store.location(reference.location)
            )
        except FileNotFoundError:
            return None
        if (
            marker["snapshot_id"] != reference.id
            or _snapshot_io.export_identity(marker) != reference.identity
        ):
            return None
        if reference.manifest is not None:
            filesystem, _ = store.filesystem(reference.location)
            if _snapshot_io._read_bytes(
                filesystem, f"{root}/{PROVENANCE_FILE}"
            ) != manifest_bytes(reference.manifest):
                return None
    elif isinstance(reference, TrainingTableArtifact):
        filesystem, root = store.filesystem(reference.location)
        if filesystem.get_file_info(f"{root}/_SUCCESS").type is not FileType.File:
            return None
        infos = filesystem.get_file_info(
            [f"{root}/{entry.name}" for entry in reference.files]
        )
        if any(
            info.type is not FileType.File or info.size != entry.size
            for info, entry in zip(infos, reference.files)
        ):
            return None
    return reference


def _artifact_key(reference: SnapshotArtifact | TrainingTableArtifact) -> str:
    """Distinguish cached publications even when they share an export path."""
    return hashlib.sha256(
        json.dumps(to_json_dict(reference), sort_keys=True).encode()
    ).hexdigest()


def publish_snapshot(
    store: ArtifactStore,
    snapshot: GraphSnapshot,
    on_file_uploaded: Callable[[str, ArtifactFile], None] | None = None,
) -> SnapshotArtifact:
    """Publish a snapshot at its existing MLOps export path.

    Args:
        store: Shared artifact storage.
        snapshot: Complete producer-local snapshot.
        on_file_uploaded: Notify receivers after each successful object close.
    Returns:
        Reference describing the committed native export and physical build.
    Raises:
        ValueError: If native identity is invalid or publication changes concurrently.
        OSError: If export or metadata publication fails.
    """
    from kumo.engine._mlops import snapshot_path

    location = snapshot_path(snapshot)
    manifest = snapshot.manifest
    if manifest is not None and manifest.location != store.uri(location):
        write_manifest(
            snapshot.index_path / PROVENANCE_FILE,
            replace(manifest, location=store.uri(location)),
        )
    metadata = json.loads((snapshot.index_path / "index_metadata.json").read_bytes())
    build_id = metadata["index_build_id"]
    relative_path(build_id)
    provenance = _snapshot_io._snapshot_manifest(snapshot)
    if not _snapshot_io._holds_copy(
        store.connector,
        store.location(location),
        snapshot.id,
        snapshot.index_path,
        provenance,
    ):
        _snapshot_io.export(
            snapshot,
            store.connector,
            store.location("snapshots"),
            on_file_uploaded=on_file_uploaded,
        )
    _, marker = _snapshot_io.read(store.connector, store.location(location))
    if not _snapshot_io.holds_export(snapshot.index_path, marker):
        raise ValueError("Snapshot publication changed during export; retry")
    reference = SnapshotArtifact(
        snapshot.id,
        build_id,
        location,
        _snapshot_io.export_identity(marker),
        snapshot.manifest,
        snapshot.graph_config,
        snapshot._data_version,
    )
    _write_reference(store, _reference_path("snapshot", snapshot.id), reference)
    return reference


def restore_snapshot(
    store: ArtifactStore,
    reference: SnapshotArtifact,
    *,
    prefetched: Path | None = None,
) -> GraphSnapshot:
    """Resolve a physical build into the caller's local snapshot cache.

    Args:
        store: Shared storage holding the publication.
        reference: Expected immutable graph build.
        prefetched: Verified receiver files already downloaded during publication.
    Returns:
        Verified snapshot with caller-local paths.
    Raises:
        ValueError: If the publication identity or physical build differs.
        OSError: If download or native verification fails.
    """
    relative_path(reference.location)
    path = store.location(reference.location)
    root, marker = _snapshot_io.read(store.connector, path)
    if (
        marker["snapshot_id"] != reference.id
        or _snapshot_io.export_identity(marker) != reference.identity
    ):
        raise ValueError("Snapshot publication identity changed")
    if prefetched is None:
        snapshot = GraphSnapshot.load_from_connector(store.connector, path=path)
    else:
        from kumo.engine.graph import _load_local

        result = _load_local(store.connector, path, root, marker, prefetched=prefetched)
        snapshot = GraphSnapshot(
            marker["snapshot_id"],
            Path(result.index_path),
            marker["graph_config"],
            _version=marker["data_version"],
        )
    metadata = json.loads((snapshot.index_path / "index_metadata.json").read_bytes())
    if metadata["index_build_id"] != reference.build_id:
        raise ValueError("Snapshot physical build differs from its publication")
    if reference.manifest is not None:
        write_manifest(snapshot.index_path / PROVENANCE_FILE, reference.manifest)
    return replace(
        snapshot,
        record_sources=(
            None if reference.manifest is None else reference.manifest.record_sources
        ),
    )


def publish_training_table(
    store: ArtifactStore,
    table: TrainingTable,
    snapshot: SnapshotArtifact | GraphSnapshot,
    on_file_uploaded: Callable[[str, ArtifactFile], None] | None = None,
) -> TrainingTableArtifact:
    """Publish portable training rows through the MLOps streaming exporter.

    Args:
        store: Shared artifact storage.
        table: Producer-local generated rows and effective generation settings.
        snapshot: Producer graph or its published physical reference. Local graphs
            are not uploaded; a matching graph publication is attached if available.
        on_file_uploaded: Notify receivers as portable parts finish uploading.
    Returns:
        Committed reference including checksums computed during upload.
    Raises:
        ValueError: If the table has no identity.
        OSError: If upload or reference publication fails.
    """
    if table.id is None:
        raise ValueError("Shared training tables require a generated identity")
    provenance = table.manifest
    if (
        provenance is not None
        and provenance.parents is not None
        and provenance.parents.snapshot.id != snapshot.id
    ):
        raise ValueError("Training table belongs to another graph snapshot")
    if isinstance(snapshot, SnapshotArtifact):
        dependency = snapshot
    else:
        dependency = find_reference(store, "snapshot", snapshot.id, SnapshotArtifact)
        metadata = json.loads(
            (snapshot.index_path / "index_metadata.json").read_bytes()
        )
        if dependency is not None and (
            dependency.build_id != metadata["index_build_id"]
            or (
                dependency.manifest is not None
                and snapshot.manifest is not None
                and dependency.manifest.record_sources
                != snapshot.manifest.record_sources
            )
        ):
            dependency = None
    location = f"training_tables/{table.id}"
    if provenance is not None and provenance.location != store.uri(location):
        write_manifest(
            table.staging_dir / PROVENANCE_FILE,
            replace(provenance, location=store.uri(location)),
        )
    existing = find_reference(store, "training_table", table.id, TrainingTableArtifact)
    filesystem, root = store.filesystem(location)
    if filesystem.get_file_info(f"{root}/_SUCCESS").type is FileType.File:
        if existing is not None:
            manifest = table.manifest
            if existing.manifest is not None and manifest is not None:
                manifest = replace(existing.manifest, parents=manifest.parents)
            reference = replace(existing, manifest=manifest, snapshot=dependency)
            return _bind_training_table(store, reference, dependency)
        files = _training_table_inventory(store, location)
    else:
        files = []

        def uploaded(entry: ArtifactFile) -> None:
            files.append(entry)
            if on_file_uploaded is not None:
                on_file_uploaded(root, entry)

        table._upload(filesystem, f"{root}/", uploaded)
    reference = TrainingTableArtifact(
        table.id,
        dependency,
        location,
        tuple(sorted(files, key=lambda item: item.name)),
        table.query,
        table.generation_plan,
        table.required_stages,
        table.manifest,
        table.tt_id,
    )
    return _bind_training_table(store, reference, dependency)


def _bind_training_table(
    store: ArtifactStore,
    reference: TrainingTableArtifact,
    snapshot: SnapshotArtifact | None,
) -> TrainingTableArtifact:
    """Refresh graph lineage and metadata while reusing published portable rows."""
    manifest = reference.manifest
    if snapshot is not None and snapshot.manifest is not None and manifest is not None:
        if manifest.parents is not None:
            manifest = replace(
                manifest,
                parents=replace(manifest.parents, snapshot=embedded(snapshot.manifest)),
            )
    reference = replace(reference, snapshot=snapshot, manifest=manifest)
    if manifest is not None:
        path = f"{reference.location}/{PROVENANCE_FILE}"
        filesystem, destination = store.filesystem(path)
        payload = manifest_bytes(manifest)
        try:
            previous = _snapshot_io._read_bytes(filesystem, destination)
        except FileNotFoundError:
            previous = None
        if previous != payload:
            _write_metadata(store, path, payload)
    _write_reference(store, _reference_path("training_table", reference.id), reference)
    return reference


def _training_table_inventory(
    store: ArtifactStore, location: str
) -> list[ArtifactFile]:
    """Adopt a completed MLOps export without copying its existing Parquet files."""
    from kumo.engine.pquery.training_table import _listed, _signature

    filesystem, root = store.filesystem(location)
    inventory = _listed(filesystem, root)
    parts = [
        info
        for info in inventory
        if info.type is FileType.File and info.path.endswith(".parquet")
    ]

    def checksum(
        client: FileSystem, info: FileInfo, stop: threading.Event
    ) -> ArtifactFile:
        check_cancelled(stop)
        with client.open_input_stream(info.path) as reader:
            digest = hashlib.file_digest(reader, "sha256").hexdigest()
        return ArtifactFile(info.base_name, info.size, digest)

    result = transfer_files(
        lambda: store.filesystem(location)[0],
        parts,
        [info.size for info in parts],
        checksum,
        "verify stored training rows",
    )
    if _signature(_listed(filesystem, root)) != _signature(inventory):
        raise RuntimeError("Training-table export changed during verification; retry")
    return result


def _verify_rows(root: Path, files: tuple[ArtifactFile, ...]) -> bool:
    for entry in files:
        path = root / relative_path(entry.name)
        try:
            if path.stat().st_size != entry.size:
                return False
            with path.open("rb") as reader:
                if hashlib.file_digest(reader, "sha256").hexdigest() != entry.sha256:
                    return False
        except FileNotFoundError:
            return False
    return bool(files)


def _download_rows(
    store: ArtifactStore,
    reference: TrainingTableArtifact,
    prefetched: Path | None,
) -> Path:
    relative_path(reference.location)
    identity = _artifact_key(reference)
    target = get_scratch_dir() / "artifacts" / identity
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target.with_suffix(".lock"))):
        if _verify_rows(target, reference.files):
            return target
        if target.exists():
            logger.warning("Retaining corrupt training-row cache for diagnosis")
            target.rename(target.with_name(f".{identity}.{uuid4().hex}.invalid"))
        staging = target.with_name(f".{identity}.{uuid4().hex}.loading")
        staging.mkdir()
        filesystem, root = store.filesystem(reference.location)
        if filesystem.get_file_info(f"{root}/_SUCCESS").type is not FileType.File:
            raise ValueError("Training-table publication is incomplete")

        def download(
            client: FileSystem, entry: ArtifactFile, stop: threading.Event
        ) -> None:
            check_cancelled(stop)
            if prefetched is not None:
                source = prefetched / relative_path(entry.name)
                if source.is_file() and source.stat().st_size == entry.size:
                    target_file = staging / entry.name
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(source, target_file)
                    return
            download_file(client, root, entry, staging)

        transfer_files(
            lambda: store.filesystem(reference.location)[0],
            reference.files,
            [entry.size for entry in reference.files],
            download,
            "load training rows",
        )
        staging.rename(target)
    return target


def restore_training_table(
    store: ArtifactStore,
    reference: TrainingTableArtifact,
    snapshot: GraphSnapshot,
    *,
    prefetched: Path | None = None,
) -> TrainingTable:
    """Restore verified portable rows into worker-local native staging.

    Args:
        store: Shared artifact storage.
        reference: Published training rows and their exact graph dependency.
        snapshot: Already resolved worker-local graph.
        prefetched: Verified portable files downloaded during publication.
    Returns:
        Local training table preserving its published identity and settings.
    Raises:
        ValueError: If graph identity or downloaded checksums differ.
        OSError: If transfer or normalization fails.
    """
    if reference.snapshot is None:
        raise ValueError("Training table has no published graph dependency")
    if snapshot.id != reference.snapshot.id:
        raise ValueError("Training table requires its published graph snapshot")
    metadata = json.loads((snapshot.index_path / "index_metadata.json").read_bytes())
    if metadata["index_build_id"] != reference.snapshot.build_id:
        raise ValueError("Training table requires its exact physical graph build")
    rows = _download_rows(store, reference, prefetched)
    with FileLock(str(rows.with_suffix(".normalize.lock"))):
        descriptor = rows / ".local-table-v2.json"
        if descriptor.is_file():
            table = from_json_dict(json.loads(descriptor.read_bytes()), TrainingTable)
            if not all(
                path.resolve().is_relative_to(get_scratch_dir().resolve())
                for path in (
                    table.staging_dir,
                    table.train_table_path,
                    table.manifest_path,
                )
            ):
                raise ValueError("Cached table staging escapes worker scratch")
            try:
                parts = stage_parts(read_spec(str(table.staging_dir)))
                if (
                    table.id == reference.id
                    and table.train_table_path.exists()
                    and table.manifest_path.is_file()
                    and all(
                        (table.staging_dir / relative_path(name)).is_file()
                        for paths in parts.values()
                        for name in paths
                    )
                ):
                    return table
            except FileNotFoundError:
                logger.warning("Rebuilding missing native training-table staging")
        output = rows.with_suffix(".artifacts")
        if output.exists():
            output.rename(output.with_name(f".{output.name}.{uuid4().hex}.invalid"))
        table = _normalize_rows(store, reference, snapshot, rows)
        temporary = descriptor.with_suffix(".tmp")
        temporary.write_text(json.dumps(to_json_dict(table)))
        temporary.replace(descriptor)
        return table


def _normalize_rows(
    store: ArtifactStore,
    reference: TrainingTableArtifact,
    snapshot: GraphSnapshot,
    rows: Path,
) -> TrainingTable:
    weight = contract()["weight_output_column"]
    schema = parquet.read_schema(rows / reference.files[0].name)
    from kumo.engine._provenance import stored_table

    table = TrainingTable._from_rows(
        rows,
        TrainingTableSpec(
            split_col="SPLIT", weight_col=(weight if weight in schema.names else None)
        ),
        pq=PredictiveQuery._from_snapshot(snapshot, reference.query),
        snapshot=snapshot,
        plan=from_json_dict(
            to_json_dict(reference.generation_plan), TrainingTableGenerationPlan
        ),
        version=reference.location,
        source=stored_table(
            store.connector,
            store.uri(reference.location),
            reference.location,
            record_sources=snapshot.record_sources is not False,
        ),
    )
    if reference.manifest is not None:
        write_manifest(table.staging_dir / PROVENANCE_FILE, reference.manifest)
    return replace(
        table,
        id=reference.id,
        generation_plan=reference.generation_plan,
        required_stages=reference.required_stages,
    )
