# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preparation owns native ingestion; fits only materialize ready tables."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import kumo.engine as kumo
import pytest
from kumo.engine.pquery import _ingestion
from kumo.engine.pquery.training_table import TrainingTable
from kumo_core.model_plan import TrainingTableGenerationPlan

PreparationInputs = tuple[kumo.GraphSnapshot, TrainingTable, Mock]


@pytest.fixture
def preparation_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> PreparationInputs:
    """Provide isolated rows and a native ingestion double that writes manifests."""
    index = tmp_path / "index"
    index.mkdir()
    (index / "index_metadata.json").write_text(json.dumps({"index_build_id": "build"}))
    snapshot = kumo.GraphSnapshot("graph@version", index, {})
    rows = tmp_path / "rows"
    rows.mkdir()
    (rows / "tt_ingest_spec.json").write_text(
        json.dumps(
            {
                "tt_id": "original-export-id",
                "split_stages": [{"key": "train", "parts": ["seed.parquet"]}],
            }
        )
    )
    table = TrainingTable(
        "query",
        rows / "tt.parquet",
        rows / "manifest.json",
        rows,
        ("train",),
        TrainingTableGenerationPlan(),
        id="tt-example",
    )

    def ingest(*, staging_dir: str, index_path: str, tt_id: str) -> SimpleNamespace:
        extension = Path(index_path) / "train_tables" / tt_id
        extension.mkdir(parents=True)
        (extension / "train").mkdir()
        (extension / "train/part.parquet").write_bytes(b"native seed bytes")
        (extension / "tt.parquet").mkdir()
        (extension / "tt.parquet/part.parquet").write_bytes(b"native row bytes")
        (extension / "manifest.json").write_text("{}")
        (extension / "stats.json").write_text("{}")
        native = {
            "tt_id": tt_id,
            "graph_index_path": index_path,
            "tt_extension_path": str(extension),
            "diskgraph_manifest_path": str(extension / "diskgraph_manifest.json"),
            "task_dataset": {
                "graph_index_path": index_path,
                "tt_extension_path": str(extension),
                "stages": {
                    "train": {
                        "index_path": str(extension),
                        "parts": ["train/part.parquet"],
                    }
                },
            },
        }
        (extension / "diskgraph_manifest.json").write_text(json.dumps(native))
        return SimpleNamespace(extension_path=str(extension))

    native = Mock(side_effect=ingest)
    monkeypatch.setattr("kumo_core.training.table.ingest_train_table", native)
    return snapshot, table, native


def test_concurrent_preparations_ingest_into_distinct_final_extensions(
    preparation_inputs: PreparationInputs,
) -> None:
    """Each preparation ingests its own rows without rewriting native bindings."""
    snapshot, table, native = preparation_inputs

    with ThreadPoolExecutor(4) as pool:
        prepared = list(
            pool.map(
                lambda _: _ingestion.prepare_training_table(table, snapshot), range(4)
            )
        )

    assert native.call_count == 4
    extensions = {result._ingested_path for result in prepared}
    assert len(extensions) == 4
    assert {path.name for path in extensions if path is not None} == {
        call.kwargs["tt_id"] for call in native.call_args_list
    }
    for result in prepared:
        extension = _ingestion.validate_ingested_table(result, snapshot.index_path)
        assert extension.parent == snapshot.index_path / "train_tables"
        assert result.id == table.id
        assert result.staging_dir == table.staging_dir
        assert result.train_table_path == table.train_table_path
        assert result.manifest_path == table.manifest_path
        assert result.tt_id == "original-export-id"
        native_manifest = json.loads(
            (extension / "diskgraph_manifest.json").read_text()
        )
        assert native_manifest["tt_id"] == extension.name
        assert native_manifest["tt_extension_path"] == str(extension)
        assert not (extension / "_kumo_ingested.json").exists()
    assert table._ingested_path is None


def test_failed_ingestion_can_retry_with_a_fresh_extension(
    preparation_inputs: PreparationInputs,
) -> None:
    """A failed ingest cannot cause a retry to reuse its partial extension."""
    snapshot, table, native = preparation_inputs
    ingest = native.side_effect
    failed_extensions: list[Path] = []

    def fail_ingest(*, staging_dir: str, index_path: str, tt_id: str) -> None:
        """Simulate native ingestion leaving partial output before failure."""
        extension = Path(index_path) / "train_tables" / tt_id
        extension.mkdir(parents=True)
        failed_extensions.append(extension)
        raise RuntimeError("ingest failed")

    native.side_effect = fail_ingest
    with pytest.raises(RuntimeError, match="ingest failed"):
        _ingestion.prepare_training_table(table, snapshot)
    assert table._ingested_path is None
    native.side_effect = ingest

    prepared = _ingestion.prepare_training_table(table, snapshot)

    assert native.call_count == 2
    assert prepared._ingested_path not in failed_extensions
    assert _ingestion.validate_ingested_table(prepared, snapshot.index_path).is_dir()


def test_new_preparation_does_not_reuse_or_overwrite_existing_rows(
    preparation_inputs: PreparationInputs,
) -> None:
    """Matching logical IDs cannot substitute old ingested rows for new rows."""
    snapshot, table, native = preparation_inputs
    prepared = _ingestion.prepare_training_table(table, snapshot)
    assert prepared._ingested_path is not None
    old_rows = prepared._ingested_path / "train/part.parquet"
    old_rows.write_bytes(b"previous generation")

    regenerated = _ingestion.prepare_training_table(table, snapshot)

    assert native.call_count == 2
    assert regenerated.id == prepared.id
    assert regenerated._ingested_path != prepared._ingested_path
    assert old_rows.read_bytes() == b"previous generation"
    assert regenerated._ingested_path is not None
    assert (regenerated._ingested_path / "train/part.parquet").read_bytes() == (
        b"native seed bytes"
    )


def test_fit_rejects_unprepared_tables_without_ingestion(
    preparation_inputs: PreparationInputs,
) -> None:
    """Manual row-only objects receive an actionable preparation error from fit."""
    snapshot, table, native = preparation_inputs
    trainer = object.__new__(kumo.Trainer)
    with pytest.raises(ValueError, match="not ingested; use generate_training_table"):
        trainer.fit(table, snapshot=snapshot)
    native.assert_not_called()


def test_exact_snapshot_build_is_required(
    preparation_inputs: PreparationInputs, tmp_path: Path
) -> None:
    """Equal logical snapshot identities do not authorize a different native build."""
    snapshot, table, native = preparation_inputs
    prepared = _ingestion.prepare_training_table(table, snapshot)
    other = tmp_path / "other"
    other.mkdir()
    (other / "index_metadata.json").write_text(json.dumps({"index_build_id": "other"}))
    with pytest.raises(ValueError, match="another snapshot build"):
        _ingestion.validate_ingested_table(prepared, other)
    trainer = object.__new__(kumo.Trainer)
    with pytest.raises(ValueError, match="another snapshot build"):
        trainer.fit(prepared, snapshot=replace(snapshot, index_path=other))
    assert native.call_count == 1


def test_each_generation_ingests_once_and_repeated_fits_reuse_its_extension(
    graph: kumo.Graph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real generated table supports independent fit metadata and native sampling."""
    from diskgraph import RuntimeIndex, SamplingOptions
    from kumo_core.training import table as native_tables

    snapshot = graph.snapshot()
    query = kumo.PredictiveQuery(
        graph=graph,
        query="PREDICT COUNT(events.*, 0, 7, days) > 0 FOR EACH users.ID",
    )
    native = Mock(wraps=native_tables.ingest_train_table)
    monkeypatch.setattr(native_tables, "ingest_train_table", native)
    table = query.generate_training_table(snapshot)
    repeated = query.generate_training_table(snapshot)
    assert native.call_count == 2
    assert table.id == repeated.id
    assert table._ingested_path != repeated._ingested_path
    assert table.tt_id != repeated.tt_id
    native.side_effect = AssertionError("fit ingested rows")
    trainer = object.__new__(kumo.Trainer)
    trainer._embedding_models = {}
    results = []
    for run in ("first", "second"):
        directory = tmp_path / run
        request, _ = query._prepare_generation(
            snapshot, table.generation_plan, directory
        )
        if run == "second":
            request = replace(request, model_plan=replace(request.model_plan))
            request.model_plan.optimization.max_epochs = 3
        results.append(
            trainer._materialize_training(request, table, directory, request.model_plan)
        )
    assert results[0].manifest_path != results[1].manifest_path
    assert (
        results[0].train_table_extension_path == results[1].train_table_extension_path
    )
    runtime = RuntimeIndex(results[1].runtime_manifest_path, num_threads=1)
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
    assert native.call_count == 2


def test_ingest_failure_is_not_an_optional_mlops_warning(
    graph: kumo.Graph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Storage warning policy cannot hide failure to prepare a sampling-ready table."""
    from kumo_core.training import table as native_tables

    snapshot = graph.snapshot()
    query = kumo.PredictiveQuery(
        graph=graph,
        query="PREDICT COUNT(events.*, 0, 7, days) > 0 FOR EACH users.ID",
    )
    monkeypatch.setattr(
        native_tables,
        "ingest_train_table",
        Mock(side_effect=RuntimeError("ingest failed")),
    )
    with pytest.raises(RuntimeError, match="ingest failed"):
        query.generate_training_table(
            snapshot, mlops=kumo.MLOps(str(tmp_path / "storage"), on_error="warn")
        )
