# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One snapshot publisher using the existing MLOps native export layout."""

import json
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import Mock

import kumo.engine as kumo
import pyarrow as pa
import pytest
from kumo.engine import _artifact_io, _snapshot_io, config
from kumo.engine._artifacts import SnapshotArtifact
from kumo.engine._mlops import snapshot_path
from kumo.engine._scratch import scoped_scratch_dir
from pyarrow import parquet


@pytest.fixture
def publication_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> kumo.Graph:
    """Provide a native graph with no active cluster or ambient source storage."""
    monkeypatch.setattr(config, "_cluster", None, raising=False)
    monkeypatch.setattr(
        "kumo.engine._mlops._CURRENT",
        ContextVar("publication-mlops", default=None),
    )
    source = tmp_path / "source"
    source.mkdir()
    parquet.write_table(pa.table({"id": range(16)}), source / "users.parquet")
    connector = kumo.FileConnector(root_dir=str(source))
    return kumo.Graph(
        {
            "users": kumo.Table.from_source_table(
                connector["users.parquet"], primary_key="id"
            ).infer_metadata()
        }
    )


@pytest.fixture(params=[False, True], ids=["uri", "connector-prefix"])
def publication_store(
    tmp_path: Path, request: pytest.FixtureRequest
) -> kumo.ArtifactStore:
    """Exercise root URIs and connector-relative prefixes using local files."""
    if request.param:
        connector = kumo.FileConnector(root_dir=str(tmp_path / "bucket"))
        return kumo.ArtifactStore((connector, "nested/artifacts"))
    return kumo.ArtifactStore(str(tmp_path / "shared"))


def _build(graph: kumo.Graph, root: Path) -> kumo.GraphSnapshot:
    with scoped_scratch_dir(root):
        return graph.snapshot()


def test_mlops_delegates_to_the_store_publisher() -> None:
    """MLOps is a compatibility adapter, not a second publication implementation."""
    snapshot, settings = Mock(), Mock(spec=kumo.MLOps)
    settings.root = Mock(spec=kumo.ArtifactStore)
    _snapshot_io.store(snapshot, settings)
    settings.root.publish_snapshot.assert_called_once_with(snapshot)
    settings.locate.assert_not_called()


@pytest.mark.parametrize("mlops_first", [False, True])
def test_both_entry_points_reuse_one_physical_export(
    publication_graph: kumo.Graph,
    publication_store: kumo.ArtifactStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mlops_first: bool,
) -> None:
    """Alternating MLOps and cluster publication uploads bytes only once."""
    snapshot = _build(publication_graph, tmp_path / "producer")
    settings = kumo.MLOps(publication_store)
    upload = Mock(wraps=_snapshot_io.upload_files)
    monkeypatch.setattr(_snapshot_io, "upload_files", upload)
    for mlops in (mlops_first, not mlops_first):
        if mlops:
            _snapshot_io.store(snapshot, settings)
        else:
            publication_store.publish_snapshot(snapshot)
    upload.assert_called_once()
    expected = publication_store.uri(snapshot_path(snapshot))
    assert settings.snapshot_uri(snapshot.id) == expected
    manifest = snapshot.manifest
    assert manifest is not None and manifest.location == expected
    with scoped_scratch_dir(tmp_path / "consumer"):
        restored = kumo.GraphSnapshot.load_from_connector(settings, id=snapshot.id)
    assert restored.id == snapshot.id
    original = json.loads((snapshot.index_path / "index_metadata.json").read_bytes())
    loaded = json.loads((restored.index_path / "index_metadata.json").read_bytes())
    assert loaded["index_build_id"] == original["index_build_id"]


def test_legacy_native_exports_remain_loadable(
    publication_graph: kumo.Graph,
    publication_store: kumo.ArtifactStore,
    tmp_path: Path,
) -> None:
    """Direct native exports retain their existing loading behavior."""
    snapshot = _build(publication_graph, tmp_path / "producer")
    location = _snapshot_io.export(
        snapshot, publication_store.connector, publication_store.location("legacy")
    )
    with scoped_scratch_dir(tmp_path / "consumer"):
        restored = kumo.GraphSnapshot.load_from_connector(
            publication_store.connector, path=location
        )
    assert restored.id == snapshot.id


def test_publication_keeps_the_native_mlops_layout(
    publication_graph: kumo.Graph, publication_store: kumo.ArtifactStore, tmp_path: Path
) -> None:
    """The existing path contains a native marker and export generation directly."""
    snapshot = _build(publication_graph, tmp_path / "producer")
    reference = publication_store.publish_snapshot(snapshot)
    assert reference.location == snapshot_path(snapshot)
    filesystem, root = publication_store.filesystem(reference.location)
    marker = _snapshot_io._read_json(filesystem, f"{root}/kumo_snapshot.json")
    assert marker["format"] == 1
    assert (
        _snapshot_io.read(
            publication_store.connector, publication_store.location(reference.location)
        )[0]
        == f"{root}/{marker['generation']}"
    )
    from pyarrow.fs import FileType

    assert filesystem.get_file_info(f"{root}/builds").type is FileType.NotFound


def test_republication_rejects_superseded_physical_references(
    publication_graph: kumo.Graph, publication_store: kumo.ArtifactStore, tmp_path: Path
) -> None:
    """A replaced export remains usable by id and cannot impersonate the old build."""
    first = _build(publication_graph, tmp_path / "first")
    second = _build(publication_graph, tmp_path / "second")
    previous = publication_store.publish_snapshot(first)
    current = publication_store.publish_snapshot(second)
    assert (
        previous.location == current.location and previous.build_id != current.build_id
    )
    with scoped_scratch_dir(tmp_path / "consumer"):
        with pytest.raises(ValueError, match="identity changed"):
            publication_store.restore_snapshot(previous)
        restored = publication_store.restore_snapshot(current)
    assert (
        json.loads((restored.index_path / "index_metadata.json").read_bytes())[
            "index_build_id"
        ]
        == current.build_id
    )


def test_existing_mlops_export_is_reused_without_a_catalog(
    publication_graph: kumo.Graph,
    publication_store: kumo.ArtifactStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An export produced by the old MLOps layout needs no migration or bulk copy."""
    from kumo.engine._manifest import SnapshotManifest

    snapshot = _build(publication_graph, tmp_path / "producer")
    settings = kumo.MLOps(publication_store)
    settings.locate(
        snapshot.index_path / "_provenance.json",
        SnapshotManifest,
        snapshot_path(snapshot),
    )
    _snapshot_io.export(
        snapshot, publication_store.connector, publication_store.location("snapshots")
    )
    monkeypatch.setattr(
        _snapshot_io, "export", Mock(side_effect=AssertionError("duplicate export"))
    )
    reference = publication_store.publish_snapshot(snapshot)
    assert reference.location == snapshot_path(snapshot)


def test_catalog_cannot_select_a_superseded_export(
    publication_graph: kumo.Graph, publication_store: kumo.ArtifactStore, tmp_path: Path
) -> None:
    """A delayed metadata write cannot override the native export's commit marker."""
    first = publication_store.publish_snapshot(
        _build(publication_graph, tmp_path / "first")
    )
    second = publication_store.publish_snapshot(
        _build(publication_graph, tmp_path / "second")
    )
    _artifact_io._write_reference(
        publication_store, _artifact_io._reference_path("snapshot", first.id), first
    )
    assert (
        _artifact_io.find_reference(
            publication_store, "snapshot", first.id, SnapshotArtifact
        )
        is None
    )
    with scoped_scratch_dir(tmp_path / "consumer"):
        restored = kumo.GraphSnapshot.load_from_connector(
            kumo.MLOps(publication_store), id=first.id
        )
    assert (
        json.loads((restored.index_path / "index_metadata.json").read_bytes())[
            "index_build_id"
        ]
        == second.build_id
    )


def test_metadata_retry_reuses_the_completed_native_export(
    publication_graph: kumo.Graph,
    publication_store: kumo.ArtifactStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A metadata publication failure leaves an export reusable on the next call."""
    snapshot = _build(publication_graph, tmp_path / "producer")
    write = _artifact_io._write_reference
    monkeypatch.setattr(
        _artifact_io,
        "_write_reference",
        Mock(side_effect=OSError("metadata interrupted")),
    )
    with pytest.raises(OSError, match="metadata interrupted"):
        publication_store.publish_snapshot(snapshot)
    monkeypatch.setattr(_artifact_io, "_write_reference", write)
    monkeypatch.setattr(
        _snapshot_io, "export", Mock(side_effect=AssertionError("duplicate export"))
    )
    assert publication_store.publish_snapshot(snapshot).location == snapshot_path(
        snapshot
    )
