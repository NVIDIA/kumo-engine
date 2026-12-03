# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Existing snapshot exports and cluster-only ingested training-table replicas."""

import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, replace
from pathlib import Path

from filelock import FileLock
from kumo.engine._artifact_repository import (
    ArtifactEvent,
    ArtifactHandle,
    ArtifactRepository,
    EventAction,
    Observer,
    _digest,
    _relative,
)
from kumo.engine._manifest import TrainingTableManifest
from kumo.engine._mlops import MLOps
from kumo.engine.graph import GraphSnapshot
from kumo.engine.pquery.training_table import TrainingTable
from kumo_core.io.json import from_json_dict, to_json_dict
from kumo_core.model_plan import TrainingTableGenerationPlan
from kumo_core.training.export import INGEST_SPEC, read_spec

_OBSERVER: ContextVar[Observer | None] = ContextVar("artifact_observer", default=None)


@contextmanager
def observe_publication(observer: Observer) -> Iterator[None]:
    """Scope storage notifications to the current producer operation."""
    token = _OBSERVER.set(observer)
    try:
        yield
    finally:
        _OBSERVER.reset(token)


def publication_event(
    action: EventAction, handle: ArtifactHandle, name: str = "", size: int = 0
) -> None:
    """Notify cluster replicas after an existing snapshot export closes a file.

    Args:
        action: Start, completed file, commit, or abort notification.
        handle: Pinned export generation.
        name: Relative native file name for a file notification.
        size: Completed payload size in bytes.
    """
    observer = _OBSERVER.get()
    if observer is not None:
        observer(ArtifactEvent(action, handle, name, size))


def repository(settings: MLOps, observer: Observer | None = None) -> ArtifactRepository:
    """Create a storage-only repository from MLOps artifact settings."""
    return ArtifactRepository(
        settings.root.connector, settings.root.path, observer or _OBSERVER.get()
    )


def cached_table(
    settings: MLOps, table: TrainingTable, snapshot: GraphSnapshot, seed: int | None
) -> TrainingTable | None:
    """Find published generated rows during cluster preparation.

    Args:
        settings: Shared artifact root.
        table: Resolved query and generation settings.
        snapshot: Exact snapshot build used for generation.
        seed: Resolved random split seed, if any.

    Returns:
        Generated row table, or None outside cluster preparation or on a cache miss.

    Raises:
        ValueError: A committed extension or snapshot binding is invalid.
    """
    if _OBSERVER.get() is None:
        return None
    from kumo.engine.pquery.training_table import _table_id

    repo = repository(settings)
    key = _table_id(table, snapshot, seed, None, custom=False)
    handle = repo.lookup("training_table", key)
    if handle is None:
        return None
    table = load_artifact(repo, handle)
    assert isinstance(table, TrainingTable)
    return table


def publish_rows(table: TrainingTable, settings: MLOps) -> ArtifactHandle:
    """Persist generated rows for driver loading and fit-time producer recovery.

    Args:
        table: Generated table retaining its local row bundle.
        settings: Shared artifact root.

    Returns:
        Pinned generated-row reference. No native ingestion is performed.

    Raises:
        ValueError: The table has no stable identity.
        OSError: Publication fails.
    """
    if table.id is None:
        raise ValueError("Cluster ingestion needs a generated training-table identity.")
    table._store(settings)
    repo = ArtifactRepository(settings.root.connector, settings.root.path)
    return repo.publish(
        "training_table",
        table.id,
        table.staging_dir,
        {
            "id": table.id,
            "query": table.query,
            "train_table_path": table.train_table_path.relative_to(
                table.staging_dir
            ).as_posix(),
            "manifest_path": table.manifest_path.relative_to(
                table.staging_dir
            ).as_posix(),
            "required_stages": table.required_stages,
            "generation_plan": to_json_dict(table.generation_plan),
        },
    )


def ingest_table(
    table: TrainingTable, snapshot: GraphSnapshot, settings: MLOps, tt_id: str
) -> TrainingTable:
    """Ingest on the producer during fit and publish the native sampling extension.

    Args:
        table: Published generated rows selected by the fit.
        snapshot: Published graph selected by the fit.
        settings: Shared artifact root.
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
    repo = repository(settings)
    previous = repo.lookup("ingested_training_table", tt_id)
    if previous is not None:
        metadata = repo.manifest(previous)["metadata"]
        if metadata["rows"] != asdict(table.artifact_handle) or metadata[
            "snapshot"
        ] != asdict(snapshot.artifact_handle):
            raise ValueError(
                "Fit ingestion identity belongs to different rows or snapshot."
            )
        loaded = load_artifact(repo, previous)
        assert isinstance(loaded, TrainingTable)
        return loaded
    ingested = ingest_train_table(
        staging_dir=str(table.staging_dir),
        index_path=str(snapshot.index_path),
        tt_id=tt_id,
    )
    extension = Path(ingested.extension_path)
    spec = read_spec(str(table.staging_dir))
    native = json.loads((extension / "diskgraph_manifest.json").read_text())
    for stage in spec["split_stages"]:
        stage["parts"] = native["task_dataset"]["stages"][stage["key"]]["parts"]
    provenance = table.manifest
    handle = repo.publish(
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
    return replace(table, _ingested_path=extension, _artifact_handle=handle)


def _build_id(index: Path) -> str:
    build = json.loads((index / "index_metadata.json").read_text()).get(
        "index_build_id"
    )
    if not isinstance(build, str) or not build:
        raise ValueError("An ingested table needs the exact snapshot build identity.")
    return build


def _install_extension(
    repo: ArtifactRepository,
    handle: ArtifactHandle,
    snapshot: GraphSnapshot,
    local: Path | None = None,
) -> Path:
    """Install verified native files with node-local paths without copying payloads."""
    manifest = repo.manifest(handle)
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
    source = repo.materialize(handle) if local is None else local
    if local is not None:
        repo._verify(local, manifest)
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
            repo._verify(
                target,
                {
                    "files": {
                        name: entry
                        for name, entry in manifest["files"].items()
                        if name != "diskgraph_manifest.json"
                    }
                },
            )
            if json.loads((target / "diskgraph_manifest.json").read_text()) != native:
                raise ValueError("Conflicting ingested training-table binding.")
            if json.loads((target / INGEST_SPEC).read_text()) != spec:
                raise ValueError("Conflicting restored training-table export metadata.")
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


def load_artifact(
    repo: ArtifactRepository, handle: ArtifactHandle, local: Path | None = None
) -> GraphSnapshot | TrainingTable:
    """Restore an existing snapshot export or a graph-bound ingested extension.

    Args:
        repo: Authenticated storage repository.
        handle: Credential-free pinned generation reference.
        local: Producer snapshot directory, avoiding its download.

    Returns:
        A node-local GraphSnapshot or an already ingested TrainingTable.

    Raises:
        ValueError: Files, generation, or snapshot binding do not match.
        OSError: A required file cannot be restored.
    """
    manifest = repo.manifest(handle)
    if handle.kind == "snapshot":
        from kumo.engine import _snapshot_io as snapshots
        from kumo.engine.graph import _store

        if local is None:
            _, root = snapshots._location(repo.connector, handle.path)
            build = snapshots.exported_build_id(
                repo.connector, handle.path, f"{root}/{handle.generation}"
            )
            existing = _store().existing_build(build) if build is not None else None
            if existing is not None:
                local = Path(existing.index_path)
        if local is not None:
            if not snapshots.holds_export(local, manifest):
                raise ValueError("Local snapshot does not match the pinned export.")
            directory = local
        else:
            directory = repo.materialize(handle)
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
            record_sources=None if provenance is None else provenance.record_sources,
        )
    metadata = manifest["metadata"]
    if handle.kind == "training_table":
        directory = repo.materialize(handle) if local is None else local
        if local is not None:
            repo._verify(local, manifest)
        return TrainingTable(
            query=metadata["query"],
            staging_dir=directory,
            train_table_path=directory / _relative(metadata["train_table_path"]),
            manifest_path=directory / _relative(metadata["manifest_path"]),
            required_stages=tuple(metadata["required_stages"]),
            generation_plan=from_json_dict(
                metadata["generation_plan"], TrainingTableGenerationPlan
            ),
            id=metadata["id"],
            _artifact_handle=handle,
        )
    snapshot = load_artifact(repo, ArtifactHandle(**metadata["snapshot"]))
    assert isinstance(snapshot, GraphSnapshot)
    if _build_id(snapshot.index_path) != metadata["index_build_id"]:
        raise ValueError(
            "Ingested training table belongs to a different snapshot build."
        )
    directory = _install_extension(repo, handle, snapshot, local)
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
