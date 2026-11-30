# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publish immutable artifacts through the existing MLOps export formats."""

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
from kumo.engine._manifest import write_manifest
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
from pyarrow.fs import FileSystem, FileType

logger = logging.getLogger(__name__)
Reference = TypeVar("Reference", SnapshotArtifact, TrainingTableArtifact)


def _reference_path(kind: str, key: str) -> str:
    identity = hashlib.sha256(key.encode()).hexdigest()
    return f"references/{kind}/{identity}.json"


def _write_reference(store: ArtifactStore, path: str, value: Reference) -> None:
    filesystem, destination = store.filesystem(path)
    payload = json.dumps(to_json_dict(value), sort_keys=True).encode()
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
    return None if value is None else from_json_dict(value, expected)


def publish_snapshot(
    store: ArtifactStore,
    snapshot: GraphSnapshot,
    on_file_uploaded: Callable[[str, ArtifactFile], None] | None = None,
) -> SnapshotArtifact:
    """Publish an immutable physical build using MLOps snapshot export.

    Args:
        store: Shared artifact storage.
        snapshot: Complete producer-local snapshot.
        on_file_uploaded: Notify receivers after each successful object close.
    Returns:
        Portable reference after durable publication, independent of worker copies.
    Raises:
        ValueError: If native build identity is missing or invalid.
        OSError: If export or reference publication fails.
    """
    metadata = json.loads((snapshot.index_path / "index_metadata.json").read_bytes())
    build_id = metadata["index_build_id"]
    relative_path(build_id)
    provenance = _snapshot_io._snapshot_manifest(snapshot)
    revision = hashlib.sha256(provenance).hexdigest()
    base = f"snapshots/builds/{build_id}/{revision}"
    location = _snapshot_io.export_location(snapshot, base)
    _snapshot_io.export(
        snapshot,
        store.connector,
        store.location(base),
        on_file_uploaded=on_file_uploaded,
    )
    _, marker = _snapshot_io.read(store.connector, store.location(location))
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
    snapshot: SnapshotArtifact,
    on_file_uploaded: Callable[[str, ArtifactFile], None] | None = None,
) -> TrainingTableArtifact:
    """Publish portable training rows through the MLOps streaming exporter.

    Args:
        store: Shared artifact storage.
        table: Producer-local generated rows and effective generation settings.
        snapshot: Exact physical graph against which the rows were generated.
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
    key = f"{snapshot.location}/{table.id}"
    existing = find_reference(store, "training_table", key, TrainingTableArtifact)
    if existing is not None:
        return existing
    # Unique immutable locations also isolate concurrent producers of the same plan.
    location = f"training_tables/{table.id}/builds/{uuid4().hex}"
    filesystem, root = store.filesystem(location)
    files: list[ArtifactFile] = []

    def uploaded(entry: ArtifactFile) -> None:
        files.append(entry)
        if on_file_uploaded is not None:
            on_file_uploaded(root, entry)

    table._upload(filesystem, f"{root}/", uploaded)
    reference = TrainingTableArtifact(
        table.id,
        snapshot,
        location,
        tuple(sorted(files, key=lambda item: item.name)),
        table.query,
        table.generation_plan,
        table.required_stages,
        table.manifest,
        table.tt_id,
    )
    _write_reference(store, _reference_path("training_table", key), reference)
    return reference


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
    identity = hashlib.sha256(
        json.dumps(to_json_dict(reference), sort_keys=True).encode()
    ).hexdigest()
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
