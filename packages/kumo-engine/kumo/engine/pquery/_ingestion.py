# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Snapshot identity checks for ingested training tables."""

import json
from pathlib import Path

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
