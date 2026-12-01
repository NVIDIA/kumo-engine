# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable SDK types and explicit access to caller-local artifact files."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import kumo.engine as kumo
import pytest
from kumo.engine._artifacts import SnapshotArtifact, TrainingTableArtifact
from kumo_core.io.artifact import ArtifactFile
from kumo_core.io.json import from_json_dict, to_json_dict
from kumo_core.model_plan import TrainingTableGenerationPlan

RemoteHandles = tuple[kumo.GraphSnapshot, kumo.TrainingTable, Mock]


@pytest.fixture
def remote_handles() -> RemoteHandles:
    """Build driver metadata without a filesystem or a Ray runtime."""
    store = Mock(spec=kumo.ArtifactStore)
    snapshot = SnapshotArtifact(
        "graph@version",
        "build",
        "snapshots/build",
        "checksum",
        None,
        {"name": "graph"},
        "full-version",
    )
    table = TrainingTableArtifact(
        "table",
        snapshot,
        "training_tables/table",
        (ArtifactFile("part.parquet", 12, "a" * 64),),
        "query",
        TrainingTableGenerationPlan(),
        ("train",),
        None,
        "native-table",
    )
    return (
        kumo.GraphSnapshot._from_artifact(snapshot, store),
        kumo.TrainingTable._from_artifact(table, store),
        store,
    )


def test_remote_metadata_needs_no_local_files(remote_handles: RemoteHandles) -> None:
    """Both result types expose metadata without reading worker paths."""
    snapshot, table, store = remote_handles

    assert type(snapshot) is kumo.GraphSnapshot
    assert type(table) is kumo.TrainingTable
    assert snapshot.id == "graph@version"
    assert snapshot._data_version == "full-version"
    assert snapshot.graph_config == {"name": "graph"}
    assert snapshot.manifest is None
    assert table.id == "table"
    assert table.tt_id == "native-table"
    assert table.query == "query"
    assert table.required_stages == ("train",)
    assert table.manifest is None
    assert replace(snapshot, record_sources=False)._artifact == snapshot._artifact
    assert replace(table, id="replacement")._artifact == table._artifact
    assert not store.method_calls


def test_remote_snapshot_paths_require_materialization(
    remote_handles: RemoteHandles,
) -> None:
    """A worker path is never presented as a caller-local path."""
    snapshot, _, store = remote_handles

    with pytest.raises(RuntimeError, match=r"snapshot.materialize_local\(\)"):
        _ = snapshot.index_path

    assert not store.method_calls


@pytest.mark.parametrize(
    "attribute", ["train_table_path", "manifest_path", "staging_dir"]
)
def test_remote_table_paths_require_materialization(
    remote_handles: RemoteHandles, attribute: str
) -> None:
    """Each filesystem property directs the caller to the explicit download API."""
    _, table, store = remote_handles

    with pytest.raises(RuntimeError, match=r"table.materialize_local\(\)"):
        getattr(table, attribute)

    assert not store.method_calls




def test_local_constructors_replacement_and_json_remain_usable(tmp_path: Path) -> None:
    """Native local consumers keep their constructors and dataclass operations."""
    snapshot = kumo.GraphSnapshot("graph@version", tmp_path / "index", {})
    table = kumo.TrainingTable(
        "query",
        tmp_path / "rows",
        tmp_path / "manifest",
        tmp_path / "staging",
        ("train",),
        TrainingTableGenerationPlan(),
        "table",
    )

    assert snapshot.materialize_local() is snapshot
    assert table.materialize_local() is table
    assert callable(table._store)
    assert (
        replace(snapshot, index_path=tmp_path / "other").index_path
        == tmp_path / "other"
    )
    replaced = replace(table, staging_dir=tmp_path / "other")
    assert replaced.staging_dir == tmp_path / "other"
    assert replaced.train_table_path == table.train_table_path
    assert (
        from_json_dict(to_json_dict(snapshot), kumo.GraphSnapshot).index_path
        == snapshot.index_path
    )
    assert (
        from_json_dict(to_json_dict(table), kumo.TrainingTable).staging_dir
        == table.staging_dir
    )




def test_public_namespace_does_not_expose_transport_records() -> None:
    """Publication records remain an implementation detail of the stable handles."""
    assert not hasattr(kumo, "SnapshotArtifact")
    assert not hasattr(kumo, "TrainingTableArtifact")




def test_incomplete_local_handles_are_rejected(tmp_path: Path) -> None:
    """Custom constructors reject missing metadata and partial local paths."""
    with pytest.raises(ValueError, match="snapshot requires"):
        kumo.GraphSnapshot("graph@version")
    with pytest.raises(ValueError, match="all three"):
        kumo.TrainingTable("query", staging_dir=tmp_path)
    with pytest.raises(ValueError, match="training table requires"):
        kumo.TrainingTable("query")
