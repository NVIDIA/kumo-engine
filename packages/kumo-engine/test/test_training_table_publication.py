# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared portable-row publication through MLOps and compute storage."""

import json
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import Mock

import kumo.engine as kumo
import pyarrow as pa
import pytest
from kumo.engine import _artifact_io, config
from kumo.engine._artifacts import TrainingTableArtifact
from kumo.engine._scratch import scoped_scratch_dir
from pyarrow import parquet


@pytest.fixture
def local_training_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[kumo.GraphSnapshot, kumo.PredictiveQuery, kumo.TrainingTable]:
    """Generate real portable rows without an ambient cluster or MLOps context."""
    monkeypatch.setattr(config, "_cluster", None, raising=False)
    monkeypatch.setattr(
        "kumo.engine._mlops._CURRENT", ContextVar("table-mlops", default=None)
    )
    source = tmp_path / "source"
    source.mkdir()
    parquet.write_table(
        pa.table({"id": range(64), "target": [True, False] * 32}),
        source / "users.parquet",
    )
    connector = kumo.FileConnector(root_dir=str(source))
    graph = kumo.Graph(
        {
            "users": kumo.Table.from_source_table(
                connector["users.parquet"], primary_key="id"
            ).infer_metadata()
        }
    )
    with scoped_scratch_dir(tmp_path / "producer"):
        snapshot = graph.snapshot()
        query = kumo.PredictiveQuery(
            graph=graph, query="PREDICT users.target FOR EACH users.id"
        )
        table = query.generate_training_table(snapshot)
    return snapshot, query, table


@pytest.fixture(params=[False, True], ids=["uri", "connector-prefix"])
def table_store(tmp_path: Path, request: pytest.FixtureRequest) -> kumo.ArtifactStore:
    """Exercise URI roots and connector-relative prefixes."""
    if request.param:
        connector = kumo.FileConnector(root_dir=str(tmp_path / "bucket"))
        return kumo.ArtifactStore((connector, "nested/artifacts"))
    return kumo.ArtifactStore(str(tmp_path / "shared"))


def test_mlops_uses_the_shared_table_publisher() -> None:
    """MLOps delegates publication instead of managing a second export layout."""
    table = Mock(spec=kumo.TrainingTable)
    snapshot = Mock(spec=kumo.GraphSnapshot)
    settings = Mock(spec=kumo.MLOps)
    settings.root = Mock(spec=kumo.ArtifactStore)
    kumo.TrainingTable._store(table, settings, snapshot)
    settings.root.publish_training_table.assert_called_once_with(table, snapshot)
    settings.locate.assert_not_called()


@pytest.mark.parametrize("mlops_first", [False, True])
def test_both_apis_reuse_one_row_export(
    local_training_table: tuple[
        kumo.GraphSnapshot, kumo.PredictiveQuery, kumo.TrainingTable
    ],
    table_store: kumo.ArtifactStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mlops_first: bool,
) -> None:
    """Both publication orders retain the stable URL and upload portable rows once."""
    snapshot, query, table = local_training_table
    dependency = table_store.publish_snapshot(snapshot)
    upload = Mock(wraps=kumo.TrainingTable._upload)
    monkeypatch.setattr(
        kumo.TrainingTable, "_upload", lambda self, *args: upload(self, *args)
    )
    settings = kumo.MLOps(table_store, on_error="raise")
    for use_mlops in (mlops_first, not mlops_first):
        if use_mlops:
            table._store(settings, snapshot)
        else:
            table_store.publish_training_table(table, dependency)
    upload.assert_called_once()
    reference = _artifact_io.find_reference(
        table_store,
        "training_table",
        table.id,
        TrainingTableArtifact,
    )
    assert reference is not None and reference.snapshot == dependency
    assert table.manifest is not None
    assert table.manifest.location == table_store.uri(f"training_tables/{table.id}")
    with scoped_scratch_dir(tmp_path / "consumer"):
        restored = kumo.TrainingTable.load_from_connector(
            settings,
            path=f"training_tables/{table.id}",
            pquery=query,
            snapshot=snapshot,
        )
    assert restored.required_stages == table.required_stages
    assert restored.train_table_path.exists()


def test_rows_only_can_later_attach_a_graph_without_uploading_again(
    local_training_table: tuple[
        kumo.GraphSnapshot, kumo.PredictiveQuery, kumo.TrainingTable
    ],
    table_store: kumo.ArtifactStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Choosing only training-table storage never implicitly copies graph data."""
    snapshot, query, table = local_training_table
    settings = kumo.MLOps(table_store, store={"training_table"}, on_error="raise")
    upload = Mock(wraps=kumo.TrainingTable._upload)
    monkeypatch.setattr(
        kumo.TrainingTable, "_upload", lambda self, *args: upload(self, *args)
    )
    previous_manifest = snapshot.manifest
    query.generate_training_table(snapshot, mlops=settings)
    assert snapshot.manifest == previous_manifest
    filesystem, root = table_store.filesystem("snapshots")
    from pyarrow.fs import FileType

    assert filesystem.get_file_info(root).type is FileType.NotFound
    reference = _artifact_io.find_reference(
        table_store, "training_table", table.id, TrainingTableArtifact
    )
    assert reference is not None and reference.snapshot is None
    with pytest.raises(ValueError, match="no published graph"):
        table_store.restore_training_table(reference)
    dependency = table_store.publish_snapshot(snapshot)
    bound = table_store.publish_training_table(table, dependency)
    assert bound.snapshot == dependency and bound.location == reference.location
    upload.assert_called_once()


def test_publication_is_directly_readable_as_a_parquet_folder(
    local_training_table: tuple[
        kumo.GraphSnapshot, kumo.PredictiveQuery, kumo.TrainingTable
    ],
    table_store: kumo.ArtifactStore,
) -> None:
    """Standard Parquet readers see rows directly at the existing MLOps path."""
    snapshot, _, table = local_training_table
    reference = table_store.publish_training_table(table, snapshot)
    assert reference.location == f"training_tables/{table.id}"
    filesystem, root = table_store.filesystem(reference.location)
    assert parquet.read_table(root, filesystem=filesystem).num_rows > 0
    from pyarrow.fs import FileType

    assert (
        filesystem.get_file_info(f"{root}/kumo_training_table.json").type
        is FileType.NotFound
    )
    assert filesystem.get_file_info(f"{root}/builds").type is FileType.NotFound


def test_existing_flat_mlops_export_is_adopted_without_upload(
    local_training_table: tuple[
        kumo.GraphSnapshot, kumo.PredictiveQuery, kumo.TrainingTable
    ],
    table_store: kumo.ArtifactStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Older successful exports gain checked metadata without copying their rows."""
    snapshot, _, table = local_training_table
    filesystem, root = table_store.filesystem(f"training_tables/{table.id}")
    table._upload(filesystem, f"{root}/")
    monkeypatch.setattr(
        kumo.TrainingTable,
        "_upload",
        Mock(side_effect=AssertionError("duplicate upload")),
    )
    reference = table_store.publish_training_table(table, snapshot)
    assert reference.files
    assert all(len(entry.sha256) == 64 for entry in reference.files)


def test_metadata_retry_reuses_the_completed_row_export(
    local_training_table: tuple[
        kumo.GraphSnapshot, kumo.PredictiveQuery, kumo.TrainingTable
    ],
    table_store: kumo.ArtifactStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows committed before metadata failure are adopted on retry without an upload."""
    snapshot, _, table = local_training_table
    write = _artifact_io._write_reference
    monkeypatch.setattr(
        _artifact_io,
        "_write_reference",
        Mock(side_effect=OSError("metadata interrupted")),
    )
    with pytest.raises(OSError, match="metadata interrupted"):
        table_store.publish_training_table(table, snapshot)
    monkeypatch.setattr(_artifact_io, "_write_reference", write)
    monkeypatch.setattr(
        kumo.TrainingTable,
        "_upload",
        Mock(side_effect=AssertionError("duplicate upload")),
    )
    assert table_store.publish_training_table(table, snapshot).files


def test_reused_rows_refresh_the_current_source_recording_policy(
    local_training_table: tuple[
        kumo.GraphSnapshot, kumo.PredictiveQuery, kumo.TrainingTable
    ],
    table_store: kumo.ArtifactStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reusing flat Parquet files must not retain a previously unredacted sidecar."""
    snapshot, query, table = local_training_table
    settings = kumo.MLOps(table_store, store={"training_table"}, on_error="raise")
    table._store(settings, snapshot)
    monkeypatch.setattr(
        kumo.TrainingTable,
        "_upload",
        Mock(side_effect=AssertionError("duplicate upload")),
    )
    with scoped_scratch_dir(tmp_path / "producer"):
        redacted = query.graph.snapshot(record_sources=False)
        reused = query.generate_training_table(redacted, mlops=settings)
    assert reused.id == table.id
    filesystem, root = table_store.filesystem(f"training_tables/{table.id}")
    manifest = _artifact_io._snapshot_io._read_json(
        filesystem, f"{root}/_provenance.json"
    )
    assert manifest["parents"]["snapshot"]["record_sources"] is False
    assert str(tmp_path / "source") not in json.dumps(manifest)
