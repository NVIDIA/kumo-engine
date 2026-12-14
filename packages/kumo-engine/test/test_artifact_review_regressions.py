# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publication, integrity, and generation regressions from artifact review."""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
from kumo_core.diskgraph.snapshot import DiskgraphIngestResult

import kumo.engine as kumo
from kumo.engine import _snapshot_io as snapshots
from kumo.engine import graph as graph_module
from kumo.engine._artifact_repository import ArtifactEvent, ArtifactRepository
from kumo.engine._scratch import scoped_scratch_dir


@pytest.fixture
def exported(
    graph: kumo.Graph, tmp_path: Path
) -> Iterator[tuple[kumo.MLOps, kumo.GraphSnapshot]]:
    """Publish a small real snapshot in an isolated scratch root."""
    with scoped_scratch_dir(tmp_path / "scratch"):
        settings = kumo.MLOps(str(tmp_path / "exports"), on_error="raise")
        yield settings, graph.snapshot(mlops=settings)


def _binary_payload(index: Path) -> Path:
    """Select a nonempty indexed binary payload."""
    manifest = json.loads((index / "_MANIFEST.json").read_text())
    return next(
        index / entry["rel_path"]
        for entry in manifest["files"]
        if entry["rel_path"].endswith(".bin") and entry["size_bytes"]
    )


def _corrupt(path: Path) -> bytes:
    """Change a byte without changing file size and return the original bytes."""
    original = path.read_bytes()
    path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    return original


def test_snapshot_publication_repairs_missing_remote_file(
    exported: tuple[kumo.MLOps, kumo.GraphSnapshot], tmp_path: Path
) -> None:
    """A completion marker alone cannot make an incomplete export reusable."""
    settings, snapshot = exported
    repo = ArtifactRepository(settings)
    first = snapshot.artifact_handle
    root, _ = snapshots.read(repo.connector, first.path)
    file = _binary_payload(snapshot.index_path).relative_to(snapshot.index_path)
    missing = Path(root) / "index" / file
    missing.rename(tmp_path / "removed-payload.bin")
    second = repo.publish_snapshot(snapshot)
    assert second.generation != first.generation
    restored = repo.materialize(second)
    assert (restored / file).read_bytes() == (snapshot.index_path / file).read_bytes()


@pytest.mark.parametrize("cached", [False, True])
def test_snapshot_load_rejects_same_size_corruption(
    exported: tuple[kumo.MLOps, kumo.GraphSnapshot], cached: bool
) -> None:
    """Corrupt snapshots fail verification without repair or replacement."""
    settings, snapshot = exported
    repo = ArtifactRepository(settings)
    handle = snapshot.artifact_handle
    directory = repo.materialize(handle) if cached else snapshot.index_path
    file = _binary_payload(directory)
    _corrupt(file)
    damaged = file.read_bytes()
    if not cached:
        assert snapshots.holds_export(directory, repo.manifest(handle))

    with pytest.raises(ValueError, match="CRC|checksum|Corrupt|corrupt"):
        repo.load(handle, local=directory)
    if cached:
        with pytest.raises(ValueError, match="CRC|checksum|Corrupt|corrupt"):
            repo.materialize(handle)

    assert file.read_bytes() == damaged


def test_public_loader_pins_manifest_restored_after_generation_rotation(
    exported: tuple[kumo.MLOps, kumo.GraphSnapshot], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fallback import returns the newer manifest along with its native index."""
    settings, snapshot = exported
    connector = settings.root.connector
    path = snapshot.artifact_handle.path
    old_root, old = snapshots.read(connector, path)
    new = {**old, "generation": "f" * 32}
    new_root = str(Path(old_root).parent / new["generation"])
    store = Mock()
    store.staging_path.return_value = str(snapshot.index_path)
    store.import_staging_path.return_value = str(snapshot.index_path)
    store.publish_import.return_value = DiskgraphIngestResult.for_index(
        snapshot.index_path
    )
    monkeypatch.setattr(graph_module, "_store", lambda: store)
    monkeypatch.setattr(graph_module, "_loaded", lambda *args: None)
    monkeypatch.setattr(snapshots, "exported_build_id", lambda *args: None)
    monkeypatch.setattr(
        snapshots, "read", Mock(side_effect=[(old_root, old), (new_root, new)])
    )
    loading = Mock(side_effect=[FileNotFoundError("retired generation"), None])
    monkeypatch.setattr(snapshots, "load_into", loading)
    restored = kumo.GraphSnapshot.load_from_connector(settings, id=snapshot.id)
    assert restored.artifact_handle.generation == new["generation"]
    assert loading.call_count == 2


def test_snapshot_cache_hit_emits_completion(
    graph: kumo.Graph, exported: tuple[kumo.MLOps, kumo.GraphSnapshot]
) -> None:
    """Progress callbacks terminate on the remote-cache fast path."""
    settings, snapshot = exported
    events = []
    restored = graph.snapshot(mlops=settings, callbacks=[events.append])
    assert restored.id == snapshot.id
    assert events[0].name == "snapshot_started"
    assert events[-1].name == "snapshot_ended"
    assert events[-1].params["reused"] is True


def test_native_publication_checks_bindings_inside_lock(tmp_path: Path) -> None:
    """A raced publication cannot return another fit's row binding."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "payload.bin").write_bytes(b"native payload")
    repo = ArtifactRepository(kumo.MLOps(str(tmp_path / "exports")))
    first = repo._publish_native(
        "ingested_training_table",
        "fit",
        source,
        {"rows": {"id": "first"}, "snapshot": {"id": "graph"}},
    )
    assert repo.manifest(first)["metadata"]["rows"] == {"id": "first"}
    with pytest.raises(ValueError, match="different rows or snapshot"):
        repo._publish_native(
            "ingested_training_table",
            "fit",
            source,
            {"rows": {"id": "second"}, "snapshot": {"id": "graph"}},
        )


@pytest.mark.parametrize("kind", ["snapshot", "ingested_training_table"])
def test_commit_notification_failure_does_not_abort_committed_artifact(
    exported: tuple[kumo.MLOps, kumo.GraphSnapshot], tmp_path: Path, kind: str
) -> None:
    """Failed replication acknowledgement does not roll back completed storage publication."""
    _, snapshot = exported
    events = []

    def observe(event: ArtifactEvent) -> None:
        events.append(event.action)
        if event.action == "commit":
            raise OSError("replica unavailable")

    repo = ArtifactRepository(kumo.MLOps(str(tmp_path / "second-exports")), observe)
    if kind == "snapshot":
        key = snapshot.id
        with pytest.raises(RuntimeError, match="replica unavailable"):
            repo.publish_snapshot(snapshot)
    else:
        key = "fit"
        source = tmp_path / "native"
        source.mkdir()
        (source / "data.bin").write_bytes(b"native payload")
        with pytest.raises(OSError, match="replica unavailable"):
            repo._publish_native(kind, key, source, {})
    assert repo.lookup(kind, key) is not None
    assert "commit" in events
    assert "abort" not in events


def test_producer_generates_rows_even_with_an_existing_export(
    graph: kumo.Graph,
    exported: tuple[kumo.MLOps, kumo.GraphSnapshot],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Published rows and producer memory cannot suppress a new generation call."""
    from dataclasses import replace

    from kumo.engine import _compute_cluster as clusters
    from kumo.engine.pquery import predictive_query as queries

    settings, snapshot = exported
    query = kumo.PredictiveQuery(
        graph, "PREDICT COUNT(events.*, 0, 7, days) > 0 FOR EACH users.ID"
    )
    table = query.generate_training_table(snapshot, mlops=settings)
    handle = ArtifactRepository(settings).publish_tt_rows(table)
    producer = object.__new__(clusters._Producer)
    producer.settings = settings
    producer.rows = {handle: replace(table, _artifact_handle=handle)}
    replica = Mock()
    replica.load.remote.return_value = snapshot
    producer.replica_for = Mock(return_value=replica)
    ray = Mock()
    ray.get.side_effect = lambda value: value
    monkeypatch.setattr(clusters, "get_ray", lambda **kwargs: ray)
    generate = Mock(wraps=queries.generate_train_table)
    monkeypatch.setattr(queries, "generate_train_table", generate)
    monkeypatch.setattr(
        ArtifactRepository,
        "_load_rows",
        Mock(side_effect=AssertionError("generation restored existing rows")),
    )

    first = producer.table(query, snapshot.artifact_handle, None)
    first_directory = producer.rows[first].staging_dir
    second = producer.table(query, snapshot.artifact_handle, None)
    second_directory = producer.rows[second].staging_dir

    assert generate.call_count == 2
    assert len({table.staging_dir, first_directory, second_directory}) == 3
    assert all(
        path.is_dir() for path in (table.staging_dir, first_directory, second_directory)
    )
