# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cluster rows reuse existing MLOps exports without another publication."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from kumo_core.artifacts import PROVENANCE_FILE
from kumo_core.training.export import export_train_table
from kumoapi.train import TrainingTableSpec

import kumo.engine as kumo
from kumo.engine._artifact_repository import ArtifactRepository
from kumo.engine._scratch import scoped_scratch_dir


@pytest.mark.parametrize("mode", ["classification", "forecast", "weighted"])
def test_existing_row_export_restores_without_upload_or_ingestion(
    graph: kumo.Graph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Restore row values, split membership, plan and provenance from one export."""
    settings = kumo.MLOps(str(tmp_path / "storage"), on_error="raise")
    with scoped_scratch_dir(tmp_path / "producer"):
        snapshot = graph.snapshot(mlops=settings)
        query = kumo.PredictiveQuery(
            graph=graph,
            query=(
                "PREDICT COUNT(events.*, 0, 7, days) FORECAST 3 TIMEFRAMES "
                "FOR EACH users.ID"
                if mode == "forecast"
                else "PREDICT COUNT(events.*, 0, 7, days) > 0 FOR EACH users.ID"
            ),
        )
        table = query.generate_training_table(snapshot, mlops=settings)
        if mode == "weighted":
            rows = ds.dataset(
                export_train_table(
                    str(table.staging_dir), str(tmp_path / "weighted-input")
                )
            ).to_table()
            rows = rows.append_column("WEIGHT", pa.repeat(1.5, rows.num_rows))
            source = tmp_path / "input"
            source.mkdir()
            pq.write_table(rows, source / "weighted.parquet")
            table = kumo.TrainingTable.from_source_table(
                kumo.FileConnector(root_dir=str(source))["weighted.parquet"],
                TrainingTableSpec(split_col="SPLIT", weight_col="WEIGHT"),
                pq=query,
                snapshot=snapshot,
                mlops=settings,
            )
        expected = ds.dataset(
            export_train_table(str(table.staging_dir), str(tmp_path / "expected"))
        ).to_table()
    row_root = tmp_path / "storage/training_tables" / table.id
    before = {file.name: file.read_bytes() for file in row_root.iterdir()}
    monkeypatch.setattr(
        kumo.TrainingTable,
        "_upload",
        Mock(side_effect=AssertionError("rows uploaded twice")),
    )
    monkeypatch.setattr(
        "kumo.engine._artifact_repository.ArtifactRepository._publish_native",
        Mock(side_effect=AssertionError("extra cluster row publication")),
    )
    monkeypatch.setattr(
        "kumo_core.training.table.ingest_train_table",
        Mock(side_effect=AssertionError("loading rows performed ingestion")),
    )
    monkeypatch.setattr(
        "kumo.engine.pquery.predictive_query.generate_train_table",
        Mock(side_effect=AssertionError("loading rows reran query")),
    )
    handle = ArtifactRepository(settings).publish_tt_rows(table)
    assert handle.path.endswith(f"training_tables/{table.id}")
    repo = ArtifactRepository(settings)
    with scoped_scratch_dir(tmp_path / "driver"), kumo.mlops(settings):
        restored = repo.load(handle)
        actual = ds.dataset(
            export_train_table(str(restored.staging_dir), str(tmp_path / "actual"))
        ).to_table()
        assert repo.load(handle) is restored
        assert repo.materialize(handle) == restored.staging_dir
    assert restored.id == table.id
    assert restored.generation_plan == table.generation_plan
    assert restored.required_stages == table.required_stages
    assert restored.manifest == table.manifest
    assert restored._ingested_path is None
    # Native source-table loading normalizes numeric regression targets to float.
    actual = actual.cast(expected.schema)
    counts = [
        Counter(
            json.dumps(row, sort_keys=True, default=str)
            for batch in frame.to_batches(max_chunksize=10)
            for row in batch.to_pylist()
        )
        for frame in (expected, actual)
    ]
    assert counts[0]
    assert counts[0] == counts[1]
    assert before == {file.name: file.read_bytes() for file in row_root.iterdir()}
    assert not (tmp_path / "storage/generated_training_tables").exists()
    assert not list(row_root.rglob("inventory.json"))
    assert not list(row_root.rglob("kumo_artifact.json"))


@pytest.mark.parametrize("change", ["marker", "provenance", "part", "incomplete"])
def test_row_export_handle_rejects_replaced_or_incomplete_rows(
    graph: kumo.Graph, tmp_path: Path, change: str
) -> None:
    """Pinned row references reject changed export metadata and missing payloads."""
    settings = kumo.MLOps(str(tmp_path / "storage"), on_error="raise")
    with scoped_scratch_dir(tmp_path / "scratch"):
        snapshot = graph.snapshot(mlops=settings)
        query = kumo.PredictiveQuery(
            graph=graph,
            query="PREDICT COUNT(events.*, 0, 7, days) > 0 FOR EACH users.ID",
        )
        table = query.generate_training_table(snapshot, mlops=settings)
        handle = ArtifactRepository(settings).publish_tt_rows(table)
        root = tmp_path / "storage/training_tables" / table.id
        if change == "marker":
            (root / "_KUMO_EXPORT").write_text("f" * 64)
        elif change == "provenance":
            path = root / PROVENANCE_FILE
            path.write_bytes(path.read_bytes() + b"\n")
        elif change == "part":
            part = next(root.glob("*.parquet"))
            part.write_bytes(b"truncated")
        else:
            (root / "_SUCCESS").rename(root / "incomplete-success")
        with pytest.raises(ValueError, match="pinned training-table|incomplete"):
            ArtifactRepository(settings).load(handle)


def test_rows_restore_against_selected_snapshot_without_published_original(
    unpublished_rows_and_feature_graph: tuple[
        kumo.GraphSnapshot, kumo.TrainingTable, kumo.Graph
    ],
    tmp_path: Path,
) -> None:
    """Selected-snapshot loading preserves row provenance and separate cache entries."""
    original, rows, graph = unpublished_rows_and_feature_graph
    settings = kumo.MLOps(str(tmp_path / "storage"), on_error="raise")
    with scoped_scratch_dir(tmp_path / "selected"):
        selected = graph.snapshot(mlops=settings)
        repo = ArtifactRepository(settings)
        handle = repo.publish_tt_rows(rows)
        assert selected.id != original.id
        assert repo.lookup("snapshot", original.id) is None

        restored = repo.load(handle, snapshot=selected)

        assert isinstance(restored, kumo.TrainingTable)
        assert restored.id == rows.id
        assert restored.generation_plan == rows.generation_plan
        assert restored.required_stages == rows.required_stages
        assert restored.manifest == rows.manifest
        assert restored._ingested_path is None
        assert repo.load(handle, snapshot=selected) is restored
        with pytest.raises(ValueError, match="snapshot is not published"):
            repo.load(handle)
