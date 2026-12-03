# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Snapshot-bound native training-table preparation, independent of storage."""

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from filelock import FileLock
from kumo.engine.graph import GraphSnapshot
from kumo.engine.pquery.training_table import TrainingTable
from kumo_core.artifacts import PROVENANCE_FILE
from kumo_core.io.filesystem import atomic_write_bytes, fsync_directory
from kumo_core.sources.layout import confined
from kumo_core.task_dataset import _validate_binding
from kumo_core.training.export import INGEST_SPEC, read_spec

_PREPARED = "_kumo_ingested.json"


def index_build_id(index: Path) -> str:
    """Read the immutable native identity of a graph index.

    Args:
        index: Native snapshot directory.

    Returns:
        Native index build identity.

    Raises:
        ValueError: Native metadata has no build identity.
        OSError: Native metadata cannot be read.
    """
    build = json.loads((index / "index_metadata.json").read_text()).get(
        "index_build_id"
    )
    if not isinstance(build, str) or not build:
        raise ValueError("An ingested table needs the exact snapshot build identity.")
    return build


def rebind_manifest(native: dict[str, Any], index: Path, extension: Path) -> None:
    """Bind a native manifest to its installed local graph and extension paths.

    Args:
        native: Parsed native execution manifest, modified in place.
        index: Local snapshot directory.
        extension: Final extension directory.

    Raises:
        KeyError: Required native task metadata is missing.
    """
    native["tt_id"] = extension.name
    native["graph_index_path"] = str(index)
    native["tt_extension_path"] = str(extension)
    native["diskgraph_manifest_path"] = str(extension / "diskgraph_manifest.json")
    task = native["task_dataset"]
    task["graph_index_path"] = str(index)
    task["tt_extension_path"] = str(extension)
    for stage in task["stages"].values():
        stage["index_path"] = str(extension)


def _validate_extension(
    extension: Path, index: Path, table_id: str, build: str
) -> None:
    prepared = json.loads((extension / _PREPARED).read_text())
    if (
        prepared.get("format") != 1
        or prepared.get("id") != table_id
        or prepared.get("index_build_id") != build
        or not isinstance(prepared.get("files"), dict)
        or not prepared["files"]
    ):
        raise ValueError("Invalid or incompatible ingested training-table completion.")
    for name, size in prepared["files"].items():
        file = extension / confined(name)
        if type(size) is not int or size < 0 or file.stat().st_size != size:
            raise ValueError(f"Incomplete ingested training-table file: {name}")
    native = json.loads((extension / "diskgraph_manifest.json").read_text())
    _validate_binding(
        native,
        native["task_dataset"],
        graph_index_path=str(index),
        extension_path=str(extension),
        tt_id=table_id,
    )


def validate_ingested_table(table: TrainingTable, index: Path) -> Path:
    """Validate a prepared table before publishing it or materializing a fit.

    Args:
        table: Factory-created or restored training table.
        index: Snapshot selected by the caller.

    Returns:
        Complete local native extension directory.

    Raises:
        ValueError: The table is unprepared or belongs to another snapshot build.
        OSError: Required extension files are missing or unreadable.
        RuntimeError: Native manifest path bindings are invalid.
    """
    extension = table._ingested_path
    if extension is None or table.id is None or table._ingested_snapshot_build is None:
        raise ValueError(
            "TrainingTable is not ingested; use generate_training_table(), "
            "from_source_table(), or load_from_connector() before fit."
        )
    build = index_build_id(index)
    if build != table._ingested_snapshot_build:
        raise ValueError(
            "Ingested training table belongs to another snapshot build; "
            "generate a new table or reload exported rows against this snapshot."
        )
    _validate_extension(extension, index, table.id, build)
    return extension


def prepare_training_table(
    table: TrainingTable, snapshot: GraphSnapshot
) -> TrainingTable:
    """Ingest generated rows once and retain their original export interface.

    Args:
        table: Completed rows with logical identity and provenance.
        snapshot: Exact graph snapshot used to generate or normalize those rows.

    Returns:
        Table with a complete reusable native extension for sampling.

    Raises:
        ValueError: The table identity, existing extension, or snapshot is invalid.
        OSError: Native files or metadata cannot be prepared.
        RuntimeError: Native ingestion fails.
    """
    from kumo_core.training.table import ingest_train_table

    if table.id is None:
        raise ValueError("Training-table preparation needs a stable table identity.")
    build = index_build_id(snapshot.index_path)
    target = snapshot.index_path / "train_tables" / table.id
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{target}.lock"):
        if not target.exists():
            attempt_id = f"{table.id}-{uuid4().hex}"
            attempt = target.with_name(attempt_id)
            try:
                ingest_train_table(
                    staging_dir=str(table.staging_dir),
                    index_path=str(snapshot.index_path),
                    tt_id=attempt_id,
                )
                native = json.loads((attempt / "diskgraph_manifest.json").read_text())
                spec = read_spec(str(table.staging_dir))
                for stage in spec["split_stages"]:
                    stage["parts"] = native["task_dataset"]["stages"][stage["key"]][
                        "parts"
                    ]
                (attempt / INGEST_SPEC).write_text(json.dumps(spec))
                provenance = table.staging_dir / PROVENANCE_FILE
                if provenance.is_file():
                    shutil.copyfile(provenance, attempt / PROVENANCE_FILE)
                rebind_manifest(native, snapshot.index_path, target)
                (attempt / "diskgraph_manifest.json").write_text(json.dumps(native))
                files = {
                    file.relative_to(attempt).as_posix(): file.stat().st_size
                    for file in attempt.rglob("*")
                    if file.is_file() and file.name != "diskgraph_manifest.json"
                }
                atomic_write_bytes(
                    attempt / _PREPARED,
                    json.dumps(
                        {
                            "format": 1,
                            "id": table.id,
                            "index_build_id": build,
                            "files": files,
                        }
                    ).encode(),
                )
                os.rename(attempt, target)
                fsync_directory(target.parent)
            finally:
                if attempt.exists():
                    shutil.rmtree(attempt)
        _validate_extension(target, snapshot.index_path, table.id, build)
    return replace(table, _ingested_path=target, _ingested_snapshot_build=build)
