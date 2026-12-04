# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit-time native ingestion orchestration for the remote producer."""

from dataclasses import asdict, replace
from pathlib import Path

from kumo.engine._artifact_repository import (
    ArtifactRepository,
    Observer,
)
from kumo.engine._mlops import MLOps
from kumo.engine.graph import GraphSnapshot
from kumo.engine.pquery.training_table import TrainingTable


def ingest_table(
    table: TrainingTable,
    snapshot: GraphSnapshot,
    settings: MLOps,
    tt_id: str,
    observer: Observer | None = None,
) -> TrainingTable:
    """Ingest on the producer during fit and publish the native sampling extension.

    Args:
        table: Published generated rows selected by the fit.
        snapshot: Published graph selected by the fit.
        settings: Shared artifact root.
        tt_id: Per-fit native extension identity, stable across transfer retries.
        observer: Optional callback for completed publication events.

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
    repo = ArtifactRepository(settings, observer)
    previous = repo.lookup("ingested_training_table", tt_id)
    if previous is not None:
        metadata = repo.manifest(previous)["metadata"]
        if metadata["rows"] != asdict(table.artifact_handle) or metadata[
            "snapshot"
        ] != asdict(snapshot.artifact_handle):
            raise ValueError(
                "Fit ingestion identity belongs to different rows or snapshot."
            )
        loaded = repo.load(previous)
        assert isinstance(loaded, TrainingTable)
        return loaded
    ingested = ingest_train_table(
        staging_dir=str(table.staging_dir),
        index_path=str(snapshot.index_path),
        tt_id=tt_id,
    )
    table = replace(table, _ingested_path=Path(ingested.extension_path))
    return replace(
        table, _artifact_handle=repo.publish_tt_ingested(table, snapshot, tt_id)
    )
