# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Snapshot-bound native training-table preparation, independent of storage."""

import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from kumo.engine.graph import GraphSnapshot
from kumo.engine.pquery.training_table import TrainingTable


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


def validate_ingested_table(table: TrainingTable, index: Path) -> Path:
    """Check that a prepared table belongs to the selected snapshot build.

    Args:
        table: Factory-created or restored training table.
        index: Snapshot selected by the caller.

    Returns:
        Native extension directory retained by the prepared table.

    Raises:
        ValueError: The table is unprepared or belongs to another snapshot build.
        OSError: Snapshot metadata is missing or unreadable.
    """
    extension = table._ingested_path
    if extension is None or table._ingested_snapshot_build is None:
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
    return extension


def prepare_training_table(
    table: TrainingTable, snapshot: GraphSnapshot
) -> TrainingTable:
    """Ingest this generation's rows directly into a fresh native extension.

    Args:
        table: Completed generated or normalized rows.
        snapshot: Exact graph snapshot used to generate or normalize those rows.

    Returns:
        Table referencing a new native extension reusable across its fits.
        Original row paths and logical identity remain unchanged.

    Raises:
        ValueError: Snapshot metadata has no native build identity.
        OSError: Snapshot metadata cannot be read.
        RuntimeError: Native ingestion fails.
    """
    from kumo_core.training.table import ingest_train_table

    build = index_build_id(snapshot.index_path)
    ingested = ingest_train_table(
        staging_dir=str(table.staging_dir),
        index_path=str(snapshot.index_path),
        tt_id=f"tt-{uuid4().hex}",
    )
    return replace(
        table,
        _ingested_path=Path(ingested.extension_path),
        _ingested_snapshot_build=build,
    )
