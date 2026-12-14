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
    monkeypatch.setattr(
        kumo.TrainingTable,
        "from_source_table",
        Mock(side_effect=AssertionError("restoration prepared labels again")),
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
    assert json.loads((restored.staging_dir / PROVENANCE_FILE).read_text()) == (
        restored.manifest.to_dict()
    )
    assert restored._ingested_path is None
    assert actual.schema == expected.schema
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


def test_rows_restore_without_loading_any_snapshot(
    unpublished_rows_and_feature_graph: tuple[
        kumo.GraphSnapshot, kumo.TrainingTable, kumo.Graph
    ],
    tmp_path: Path,
) -> None:
    """Prepared exports restore independently of both original and fit snapshots."""
    original, rows, graph = unpublished_rows_and_feature_graph
    settings = kumo.MLOps(str(tmp_path / "storage"), on_error="raise")
    with scoped_scratch_dir(tmp_path / "selected"):
        selected = graph.snapshot(mlops=settings)
        repo = ArtifactRepository(settings)
        handle = repo.publish_tt_rows(rows)
        assert selected.id != original.id
        assert repo.lookup("snapshot", original.id) is None

        restored = repo.load(handle)

        assert isinstance(restored, kumo.TrainingTable)
        assert restored.id == rows.id
        assert restored.generation_plan == rows.generation_plan
        assert restored.required_stages == rows.required_stages
        assert restored.manifest == rows.manifest
        assert restored._ingested_path is None
        assert repo.load(handle) is restored
        assert repo.load(handle) is restored


def test_restored_rows_preserve_labels_when_fit_snapshot_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold and warm producer ingestion retain identical temporal link labels."""
    from dataclasses import replace
    from datetime import datetime
    from types import SimpleNamespace

    from kumo_core.training.table import ingest_train_table
    from kumoapi.graph import Edge
    from kumoapi.model_plan import TrainingTableGenerationPlan
    from kumoapi.typing import Stype

    from kumo.engine import _compute_cluster as cluster
    from kumo.engine._compute_cluster import _Producer

    settings = kumo.MLOps(str(tmp_path / "exports"), on_error="raise")
    source = tmp_path / "source"
    source.mkdir()
    pq.write_table(pa.table({"ID": [1, 2, 3]}), source / "users.parquet")
    pq.write_table(
        pa.table(
            {
                "ID": [1, 2, 3],
                "USER_ID": [1, 2, 3],
                "ITEM_ID": [11, 11, 12],
                "TS": [datetime(2024, 1, 9)] * 3,
            }
        ),
        source / "events.parquet",
    )
    connector = kumo.FileConnector(root_dir=str(source))
    users = kumo.Table.from_source_table(connector["users.parquet"], primary_key="ID")
    events = (
        kumo.Table.from_source_table(
            connector["events.parquet"], primary_key="ID", time_column="TS"
        )
        .with_column("USER_ID", stype=Stype.ID)
        .with_column("ITEM_ID", stype=Stype.ID)
    )

    def snapshot(name: str, target_creation: datetime) -> kumo.GraphSnapshot:
        pq.write_table(
            pa.table(
                {
                    "ID": [11, 12],
                    "TS": [datetime(2024, 1, 1), target_creation],
                }
            ),
            source / f"{name}.parquet",
        )
        items = kumo.Table.from_source_table(
            connector[f"{name}.parquet"], primary_key="ID", time_column="TS"
        )
        return kumo.Graph(
            tables={"users": users, "items": items, "events": events},
            edges=[
                Edge(src_table="events", fkey="USER_ID", dst_table="users"),
                Edge(src_table="events", fkey="ITEM_ID", dst_table="items"),
            ],
        ).snapshot(mlops=settings)

    with scoped_scratch_dir(tmp_path / "scratch"):
        original = snapshot("original", datetime(2024, 1, 1))
        selected = snapshot("selected", datetime(2024, 2, 1))
        query = "PREDICT LIST_DISTINCT(events.ITEM_ID, 0, 7, days) RANK TOP 2 FOR EACH users.ID"
        pq.write_table(
            pa.table(
                {
                    "ENTITY1": [1, 2, 3],
                    "TARGET1": [[11, 12]] * 3,
                    "TIMESTAMP": [datetime(2024, 1, 8)] * 3,
                    "SPLIT": [0, 1, 2],
                }
            ),
            source / "rows.parquet",
        )
        table = kumo.TrainingTable.from_source_table(
            connector["rows.parquet"],
            TrainingTableSpec(split_col="SPLIT"),
            pq=kumo.PredictiveQuery._from_snapshot(original, query),
            snapshot=original,
            plan=TrainingTableGenerationPlan(timeframe_step=7),
            mlops=settings,
        )
        repo = ArtifactRepository(settings)
        handle = repo.publish_tt_rows(table)
        # Show why using the external-source API for restoration is incorrect.
        reprocessed = kumo.TrainingTable.from_source_table(
            connector["rows.parquet"],
            TrainingTableSpec(split_col="SPLIT"),
            pq=kumo.PredictiveQuery._from_snapshot(selected, query),
            snapshot=selected,
            plan=TrainingTableGenerationPlan(timeframe_step=7),
        )
        monkeypatch.setattr(
            kumo.TrainingTable,
            "from_source_table",
            Mock(side_effect=AssertionError("restoration must not prepare rows")),
        )
        table = replace(table, _artifact_handle=handle)
        replica = SimpleNamespace(
            load=SimpleNamespace(remote=Mock(return_value=selected))
        )
        ray = SimpleNamespace(
            get=lambda value: value,
            get_runtime_context=lambda: SimpleNamespace(get_node_id=lambda: "producer"),
        )
        monkeypatch.setattr(cluster, "get_ray", lambda **kwargs: ray)
        results = []
        for name in ("warm", "cold", "reprocessed"):
            if name == "reprocessed":
                ingested = ingest_train_table(
                    staging_dir=str(reprocessed.staging_dir),
                    index_path=str(selected.index_path),
                    tt_id=name,
                )
                extension = Path(ingested.extension_path)
            else:
                producer = object.__new__(_Producer)
                producer.settings = settings
                producer.rows = {handle: table} if name == "warm" else {}
                producer.pending = []
                producer.register = Mock(return_value=[])
                producer.replica_for = Mock(return_value=replica)
                producer._notify = Mock()
                producer._finish = Mock(side_effect=lambda artifact, targets: artifact)
                artifact = producer.ingest(handle, selected.artifact_handle, name)
                extension = artifact._ingested_path
            results.append(
                {
                    stage: pq.read_table(
                        extension / f"{stage}_seeds/part-00000.parquet"
                    )
                    .select(["ENTITY1", "TIMESTAMP", "TARGET1"])
                    .to_pylist()
                    for stage in ("train", "val", "test")
                }
            )
        assert results[0] == results[1]
        assert results[0] != results[2]
        assert all(value[0]["TARGET1"] == [11, 12] for value in results[0].values())
        assert all(value[0]["TARGET1"] == [11] for value in results[2].values())


def test_export_restoration_rejects_missing_preparation_metadata() -> None:
    """Legacy row exports fail explicitly instead of running source preparation."""
    from kumo.engine._manifest import TrainingTableManifest

    filesystem = Mock()
    manifest = TrainingTableManifest(id="legacy", query="query", generation_plan={})

    with pytest.raises(ValueError, match="regenerate and export"):
        kumo.TrainingTable._from_export(filesystem, "export", manifest)

    assert not filesystem.mock_calls


def test_preparation_metadata_roundtrips_without_expanding_child_lineage() -> None:
    """Native preparation files belong to the table, not every derived model."""
    from kumo.engine._manifest import (
        PreparedTrainingTableBundle,
        TrainingTableManifest,
        embedded,
    )

    manifest = TrainingTableManifest(
        id="table",
        prepared_bundle=PreparedTrainingTableBundle(
            files={"stats.json": '{"rows": 1}'}, required_stages=["train"]
        ),
    )

    restored = TrainingTableManifest.from_dict(manifest.to_dict())

    assert restored == manifest
    assert restored.prepared_bundle.files == {"stats.json": '{"rows": 1}'}
    assert "prepared_bundle" not in embedded(manifest).to_dict()
