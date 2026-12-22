# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native extension replication preserves MLOps exports and avoids worker ingest."""

import json
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from kumoapi.model_plan import ModelPlan

import kumo.engine as kumo
from kumo.engine._artifact_repository import ArtifactEvent, ArtifactRepository
from kumo.engine._scratch import scoped_scratch_dir


def test_restore_ingested_table_without_generation_or_ingest(
    graph: kumo.Graph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fresh nodes restore native tables and materialize fits without ingesting rows."""
    from kumo_core.training import table as native_tables
    from kumo_core.training.workflow import TrainingWorkflowRequest

    from kumo.engine import _compute_cluster as cluster_module
    from kumo.engine.trainer.trainer import Trainer

    settings = kumo.MLOps(str(tmp_path / "storage"), on_error="raise")
    repo = ArtifactRepository(settings)
    producer_root = tmp_path / "producer"
    replica_root = tmp_path / "replica"
    received = []

    def receive(event: ArtifactEvent) -> None:
        with scoped_scratch_dir(replica_root):
            repo.receive(event)
        received.append(event)

    producer = object.__new__(cluster_module._Producer)
    producer.settings = settings
    producer._notify = receive

    with scoped_scratch_dir(producer_root):
        snapshot = graph._snapshot_in_root("seconds", True, settings, (), receive)
        loaded_snapshot = kumo.GraphSnapshot.load_from_connector(
            settings, id=snapshot.id
        )
        assert loaded_snapshot.artifact_handle == snapshot.artifact_handle
        query = kumo.PredictiveQuery(
            graph=graph,
            query="PREDICT COUNT(events.*, 0, 7, days) > 0 FOR EACH users.ID",
        )
        ingest = Mock(wraps=native_tables.ingest_train_table)
        monkeypatch.setattr(native_tables, "ingest_train_table", ingest)
        table = query.generate_training_table(snapshot, mlops=settings)
        assert ingest.call_count == 0
        assert table._ingested_path is None
        rows = tmp_path / "storage/training_tables" / table.id
        before = {p.name: p.read_bytes() for p in rows.iterdir() if p.is_file()}
        assert "_SUCCESS" in before
        assert table.artifact_handle is None
        rows_handle = repo.publish_tt_rows(table)
        table = replace(table, _artifact_handle=rows_handle)
        assert ingest.call_count == 0
        prepared = producer.ingest_table(table, snapshot, "tt-fit-example")
        handle = prepared.artifact_handle
        assert handle.kind == "ingested_training_table"
        extension = prepared._ingested_path
        native_before = {
            file.relative_to(extension): file.read_bytes()
            for file in extension.rglob("*")
            if file.is_file()
        }
        assert not (extension / "tt_ingest_spec.json").exists()
        assert (
            producer.ingest_table(table, snapshot, "tt-fit-example").artifact_handle
            == handle
        )
        assert ingest.call_count == 1
        monkeypatch.setattr(
            "kumo.engine.pquery.predictive_query.generate_train_table",
            Mock(side_effect=AssertionError("generation executed")),
        )
        # Existing exports do not suppress local or producer-side generation.
        with pytest.raises(AssertionError, match="generation executed"):
            query.generate_training_table(snapshot, mlops=settings)
        producer.rows = {}
        replica = Mock()
        replica.load.remote.return_value = snapshot
        producer.replica_for = Mock(return_value=replica)
        ray = Mock()
        ray.get.side_effect = lambda value: value
        with monkeypatch.context() as patch:
            patch.setattr(cluster_module, "get_ray", lambda **kwargs: ray)
            with pytest.raises(AssertionError, match="generation executed"):
                producer.table(query, snapshot.artifact_handle, None)
        cached = repo.load(handle)
        from kumo.engine._compute_cluster import _Replica

        producer_replica = object.__new__(_Replica)
        producer_replica.repo = repo
        producer_replica.originals = {}
        producer_replica.loaded = {}
        producer_replica._load_lock = threading.Lock()
        producer_replica.prepare(handle, str(cached._ingested_path))
        assert producer_replica.load(handle).artifact_handle == handle
        assert ingest.call_count == 1
        assert {
            file.relative_to(extension): file.read_bytes()
            for file in extension.rglob("*")
            if file.is_file()
        } == native_before
        producer_index = snapshot.index_path
    assert {p.name: p.read_bytes() for p in rows.iterdir() if p.is_file()} == before
    assert not list((tmp_path / "storage/snapshots").rglob("inventory.json"))
    assert not list((tmp_path / "storage/snapshots").rglob("kumo_artifact.json"))
    assert {event.handle.kind for event in received} == {
        "snapshot",
        "ingested_training_table",
    }
    monkeypatch.setattr(
        native_tables,
        "ingest_train_table",
        Mock(side_effect=AssertionError("worker ingested rows")),
    )
    monkeypatch.setattr(
        "kumo.engine.pquery.predictive_query.generate_train_table",
        Mock(side_effect=AssertionError("worker generated rows")),
    )
    with scoped_scratch_dir(replica_root):
        restored = repo.load(handle)
        local_snapshot = repo.load(snapshot.artifact_handle)
        assert local_snapshot.index_path != producer_index
        assert restored.staging_dir.parent == local_snapshot.index_path / "train_tables"
        native = json.loads(
            (restored.staging_dir / "diskgraph_manifest.json").read_text()
        )
        assert native["graph_index_path"] == str(local_snapshot.index_path)
        assert restored._ingested_path is not None
        assert not repo._cache(rows_handle).exists()
        assert restored.tt_id == table.tt_id
        assert restored.manifest == table.manifest
        request, _ = query._prepare_generation(
            local_snapshot, restored.generation_plan, tmp_path / "fit"
        )
        assert isinstance(request, TrainingWorkflowRequest)
        trainer = object.__new__(Trainer)
        trainer._embedding_models = {}
        materialized = trainer._materialize_training(
            request, restored, tmp_path / "fit", request.model_plan
        )
        assert materialized.train_table_extension_path == str(restored.staging_dir)
        assert materialized.task.split.stage_counts["train"] > 0
        from diskgraph import RuntimeIndex, SamplingOptions

        runtime = RuntimeIndex(materialized.runtime_manifest_path, num_threads=1)
        assert (
            next(
                iter(
                    runtime.iter(
                        SamplingOptions(
                            stage="train",
                            batch_size=4,
                            entity_node_type="users",
                        )
                    )
                )
            )
            is not None
        )
        assert repo.load(handle).staging_dir == restored.staging_dir


def test_snapshot_handle_rejects_a_replaced_generation(
    graph: kumo.Graph, tmp_path: Path
) -> None:
    """A pinned handle cannot silently follow a newer snapshot publication."""
    settings = kumo.MLOps(str(tmp_path / "storage"), on_error="raise")
    with scoped_scratch_dir(tmp_path / "producer"):
        snapshot = graph.snapshot(mlops=settings)
        handle = snapshot.artifact_handle
        marker = tmp_path / "storage" / handle.path / "kumo_snapshot.json"
        manifest = json.loads(marker.read_text())
        manifest["generation"] = "f" * 32
        marker.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="pinned snapshot generation"):
            ArtifactRepository(settings).load(handle)


@pytest.mark.parametrize("damage", [False, True])
def test_snapshot_replica_reconciles_missed_events_and_rejects_corrupt_files(
    graph: kumo.Graph, tmp_path: Path, damage: bool
) -> None:
    """Manifests recover missed events; corrupted partial files fail verification."""
    settings = kumo.MLOps(str(tmp_path / "storage"), on_error="raise")
    repo = ArtifactRepository(settings)
    replica_root = tmp_path / "replica"
    streamed = []

    def receive(event: ArtifactEvent) -> None:
        if event.action != "file" or streamed:
            return
        marker = tmp_path / "storage" / event.handle.path / "kumo_snapshot.json"
        assert not marker.exists()
        with scoped_scratch_dir(replica_root):
            repo.receive(event)
            staging = repo._cache(event.handle).with_suffix(".staging")
            file = staging / event.relative_path
            assert file.stat().st_size == event.size
            if damage:
                file.write_bytes(b"x" * event.size)
        streamed.append(event)

    with scoped_scratch_dir(tmp_path / "producer"):
        snapshot = graph._snapshot_in_root("seconds", True, settings, (), receive)
    assert streamed
    with scoped_scratch_dir(replica_root):
        if damage:
            with pytest.raises(ValueError, match="checksum"):
                repo.load(snapshot.artifact_handle)
            assert not repo._cache(snapshot.artifact_handle).exists()
            return
        restored = repo.load(snapshot.artifact_handle)
        assert isinstance(restored, kumo.GraphSnapshot)
        assert restored.id == snapshot.id
        assert restored.record_sources is True
        assert restored.index_path != snapshot.index_path


def test_local_rows_and_loading_defer_ingestion_until_fit(
    graph: kumo.Graph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both row factories remain usable before fit performs local native ingestion."""
    ingest = Mock(side_effect=RuntimeError("local-fit-ingestion-verified"))
    monkeypatch.setattr("kumo_core.training.table.ingest_train_table", ingest)
    monkeypatch.setattr("kumo_core.training.workflow.ingest_train_table", ingest)
    with scoped_scratch_dir(tmp_path / "scratch"):
        snapshot = graph.snapshot()
        query = kumo.PredictiveQuery(
            graph=graph,
            query="PREDICT COUNT(events.*, 0, 7, days) > 0 FOR EACH users.ID",
        )
        settings = kumo.MLOps(str(tmp_path / "rows"), on_error="raise")
        table = query.generate_training_table(snapshot, mlops=settings)
        loaded = kumo.TrainingTable.load_from_connector(
            settings,
            path=f"training_tables/{table.id}",
            pquery=query,
            snapshot=snapshot,
        )
        assert table._ingested_path is None and loaded._ingested_path is None
        ingest.assert_not_called()
        with pytest.raises(RuntimeError, match="local-fit-ingestion-verified"):
            kumo.Trainer(model_plan=ModelPlan(), accelerator="cpu").fit(
                loaded, snapshot=snapshot
            )
        ingest.assert_called_once()
