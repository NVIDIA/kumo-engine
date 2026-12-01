# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared MLOps storage, exact physical builds, and recoverable replication."""

import json
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pyarrow as pa
import pytest
from pyarrow import parquet

import kumo.engine as kumo
from kumo.engine._artifact_io import _artifact_key, find_reference
from kumo.engine._artifacts import SnapshotArtifact, TrainingTableArtifact
from kumo.engine._scratch import scoped_scratch_dir
from kumo.engine.cluster import _ArtifactWorker


@pytest.fixture
def artifact_graph(tmp_path: Path) -> kumo.Graph:
    """Provide a small real native graph without external services."""
    source = tmp_path / "source"
    source.mkdir()
    parquet.write_table(
        pa.table({"id": range(64), "target": [True, False] * 32}),
        source / "users.parquet",
    )
    connector = kumo.FileConnector(root_dir=str(source))
    return kumo.Graph(
        tables={
            "users": kumo.Table.from_source_table(
                connector["users.parquet"], primary_key="id"
            ).infer_metadata()
        },
        edges=[],
    )


def _worker(root: Path, monkeypatch: pytest.MonkeyPatch) -> _ArtifactWorker:
    import ray

    monkeypatch.setattr("kumo.settings._configured", None)
    monkeypatch.setattr(
        ray,
        "get_runtime_context",
        lambda: SimpleNamespace(
            get_node_id=lambda: root.name, get_assigned_resources=lambda: {"CPU": 1}
        ),
    )
    return _ArtifactWorker(str(root))


def test_source_versions_are_stable_only_within_their_evidence() -> None:
    """Known versions reuse builds; unknown versions invalidate each new staging."""
    from kumo_core.sources.identity import SourceVersion

    from kumo.engine.graph import _SnapshotSources

    known = _SnapshotSources({"users": SourceVersion("v1", "exact")}, {}, {})
    assert known.data_version("seconds") == replace(known).data_version("seconds")
    assert known.data_version("seconds") != known.data_version("milliseconds")
    unknown = _SnapshotSources({"users": "v1"}, {}, {})
    assert unknown.data_version("seconds") == unknown.data_version("seconds")
    assert unknown.data_version("seconds") != _SnapshotSources(
        {"users": "v1"}, {}, {}
    ).data_version("seconds")


def test_source_privacy_is_preserved_across_publication_reuse(
    tmp_path: Path,
    artifact_graph: kumo.Graph,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A private graph cannot reuse table provenance from a recorded publication."""
    store = kumo.ArtifactStore(str(tmp_path / "shared"))
    worker = _worker(tmp_path / "producer", monkeypatch)
    public = worker.snapshot(store, artifact_graph, ("seconds", True))
    query = "PREDICT users.target FOR EACH users.id"
    first = worker.generate_training_table(store, public, query, None)
    private = worker.snapshot(store, artifact_graph, ("seconds", False))
    second = worker.generate_training_table(store, private, query, None)

    assert private.build_id == public.build_id
    assert private.location == public.location
    assert second.snapshot == private
    assert second.manifest.parents.snapshot.record_sources is False
    assert first.location == second.location
    assert first.files == second.files
    assert str(tmp_path / "source") not in json.dumps(second.manifest.to_dict())


def test_shared_store_preserves_training_weights_and_local_object_api(
    tmp_path: Path,
    artifact_graph: kumo.Graph,
) -> None:
    """Local publishers and restorers share the portable split and weight format."""
    from kumo_core.training.custom_table import contract
    from kumo_core.training.export import (
        export_train_table,
        read_spec,
        stage_parts,
    )
    from kumoapi.train import TrainingTableSpec

    store = kumo.ArtifactStore(str(tmp_path / "shared"))
    with scoped_scratch_dir(tmp_path / "producer"):
        snapshot = artifact_graph.snapshot()
        query = kumo.PredictiveQuery._from_snapshot(
            snapshot, "PREDICT users.target FOR EACH users.id"
        )
        generated = query.generate_training_table(snapshot)
        exported = export_train_table(
            str(generated.staging_dir), str(tmp_path / "exported")
        )
        rows = parquet.read_table(exported[0])
        weighted = rows.append_column(
            "WEIGHT", pa.repeat(pa.scalar(2.5), rows.num_rows)
        )
        weighted_source = tmp_path / "weighted-source"
        weighted_source.mkdir()
        parquet.write_table(weighted, weighted_source / "weighted.parquet")
        local = kumo.TrainingTable.from_source_table(
            kumo.FileConnector(root_dir=str(weighted_source))["weighted.parquet"],
            TrainingTableSpec(split_col="SPLIT", weight_col="WEIGHT"),
            pq=query,
            snapshot=snapshot,
        )
        snapshot_ref = store.publish_snapshot(snapshot)
        table_ref = store.publish_training_table(local, snapshot_ref)
    with scoped_scratch_dir(tmp_path / "consumer"):
        restored = store.restore_training_table(table_ref)

    parts = stage_parts(read_spec(str(restored.staging_dir)))
    column = contract()["weight_output_column"]
    for names in parts.values():
        for name in names:
            values = parquet.read_table(restored.staging_dir / name)[column]
            assert values.to_pylist() == [2.5] * len(values)
    assert restored.id == table_ref.id
    assert restored.manifest == table_ref.manifest
    assert restored.tt_id


@pytest.mark.parametrize("mode", ["empty", "duplicate", "invalid_checksum"])
def test_invalid_training_row_inventory_is_rejected(mode: str) -> None:
    """Artifact references cannot authorize empty, duplicate, or unverified files."""
    from kumo_core.io.artifact import ArtifactFile
    from kumo_core.model_plan import TrainingTableGenerationPlan

    snapshot = SnapshotArtifact(
        "graph@version", "build", "snapshot", "id", None, {}, "version"
    )
    good = ArtifactFile("part.parquet", 1, "a" * 64)
    inventory: tuple[ArtifactFile, ...] = ()
    if mode == "duplicate":
        inventory = (good, good)
    elif mode == "invalid_checksum":
        inventory = (replace(good, sha256="invalid"),)

    with pytest.raises(ValueError, match="inventory"):
        TrainingTableArtifact(
            "table",
            snapshot,
            "rows",
            inventory,
            "query",
            TrainingTableGenerationPlan(),
            (),
            None,
            "native-table",
        )


def test_cluster_table_uploads_are_parallel_and_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming table exports overlap file uploads within their allocated pool."""
    from contextlib import nullcontext
    from contextvars import ContextVar
    from threading import Barrier, Lock

    from kumo_core.io import artifact
    from kumo_core.io.artifact import ArtifactFile
    from pyarrow.fs import FileSystem, LocalFileSystem

    from kumo.engine.pquery.training_table import _move_each

    sources, destination = tmp_path / "source", tmp_path / "destination"
    sources.mkdir()
    destination.mkdir()
    parts = [sources / f"part-{index}.parquet" for index in range(4)]
    for part in parts:
        part.write_bytes(part.name.encode())
    monkeypatch.setattr(
        "kumo_core.sources.object_store.copies", lambda found: nullcontext(2)
    )
    original = artifact.upload_file
    context = ContextVar("table-upload-test", default="missing")
    token = context.set("caller")
    together, lock = Barrier(2), Lock()
    active = peak = 0

    def upload(
        filesystem: FileSystem, source: Path, target: str, *, checksum: bool = True
    ) -> ArtifactFile:
        nonlocal active, peak
        assert context.get() == "caller"
        with lock:
            active += 1
            peak = max(peak, active)
        together.wait(timeout=10)
        try:
            return original(filesystem, source, target, checksum=checksum)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(artifact, "upload_file", upload)
    notifications: list[ArtifactFile] = []
    try:
        _move_each(
            LocalFileSystem(),
            iter(map(str, parts)),
            f"{destination}/",
            notifications.append,
            worker_ceiling=2,
        )
    finally:
        context.reset(token)
    assert peak == 2
    assert {entry.name for entry in notifications} == {part.name for part in parts}
    assert len(list(destination.glob("*.parquet"))) == len(parts)


def test_reference_roundtrip_and_independent_physical_caches(
    tmp_path: Path,
    artifact_graph: kumo.Graph,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workers share one physical build and table identity across fresh local roots."""
    store = kumo.ArtifactStore(str(tmp_path / "shared"))
    producer = _worker(tmp_path / "producer", monkeypatch)
    receiver = _worker(tmp_path / "receiver", monkeypatch)
    with scoped_scratch_dir(receiver.root):
        independent = artifact_graph.snapshot()
    first = producer.snapshot(store, artifact_graph, ("seconds", True))
    original_build = independent.index_path
    assert (
        json.loads((original_build / "index_metadata.json").read_bytes())[
            "index_build_id"
        ]
        != first.build_id
    )
    from kumo_core.diskgraph import ingest

    monkeypatch.setattr(
        ingest,
        "execute_diskgraph_ingest",
        Mock(side_effect=AssertionError("Rebuilt an existing durable snapshot")),
    )
    assert receiver.identity() == ("receiver", str(receiver.root))
    assert receiver.ensure(store, first).artifact == first
    assert receiver.snapshot(store, artifact_graph, ("seconds", True)) == first
    resolved = receiver._snapshots[_artifact_key(first)]
    assert resolved.index_path.is_relative_to(receiver.root)
    assert (
        json.loads((resolved.index_path / "index_metadata.json").read_bytes())[
            "index_build_id"
        ]
        == first.build_id
    )
    assert original_build.is_dir()
    query = "PREDICT users.target FOR EACH users.id"
    table = producer.generate_training_table(store, first, query, None)
    assert (
        find_reference(
            store,
            "training_table",
            table.id,
            TrainingTableArtifact,
        )
        == table
    )
    receipt = receiver.ensure(store, table)
    restored = receiver._tables[_artifact_key(table)]
    assert receipt.artifact == table
    assert restored.id == table.id
    assert restored.generation_plan == table.generation_plan
    assert restored.required_stages == table.required_stages
    assert restored.manifest == table.manifest
    assert restored.tt_id
    assert restored.staging_dir.is_relative_to(receiver.root)
    assert not {"index_path", "staging_dir", "train_table_path"} & {
        field.name for field in fields(table)
    }
    from kumo.engine.pquery import predictive_query

    monkeypatch.setattr(
        predictive_query,
        "generate_train_table",
        Mock(side_effect=AssertionError("Regenerated existing published rows")),
    )
    assert receiver.generate_training_table(store, first, query, None) == table
    restarted = _worker(receiver.root, monkeypatch)
    assert restarted.ensure(store, table).artifact == table
    assert restarted._tables[_artifact_key(table)].id == table.id


def test_corrupt_rows_are_rejected_before_native_normalization(
    tmp_path: Path,
    artifact_graph: kumo.Graph,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Published file hashes detect corruption before a receiver exposes the table."""
    store = kumo.ArtifactStore(str(tmp_path / "shared"))
    producer = _worker(tmp_path / "producer", monkeypatch)
    receiver = _worker(tmp_path / "receiver", monkeypatch)
    snapshot = producer.snapshot(store, artifact_graph, ("seconds", True))
    artifact = producer.generate_training_table(
        store, snapshot, "PREDICT users.target FOR EACH users.id", None
    )
    filesystem, path = store.filesystem(f"{artifact.location}/{artifact.files[0].name}")
    with filesystem.open_output_stream(path) as writer:
        writer.write(b"corrupt")

    with pytest.raises(ValueError, match="checksum"):
        receiver.ensure(store, artifact)

    assert artifact.location not in receiver._tables
    assert list((receiver.root / "artifacts").rglob("*.partial"))


def test_physical_build_mismatch_is_rejected(
    tmp_path: Path,
    artifact_graph: kumo.Graph,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Logical graph identity alone cannot authorize a native table dependency."""
    store = kumo.ArtifactStore(str(tmp_path / "shared"))
    worker = _worker(tmp_path / "producer", monkeypatch)
    artifact = worker.snapshot(store, artifact_graph, ("seconds", True))
    with (
        scoped_scratch_dir(tmp_path / "receiver"),
        pytest.raises(ValueError, match="physical build"),
    ):
        store.restore_snapshot(replace(artifact, build_id="other-build"))


def test_request_error_does_not_invalidate_worker(
    tmp_path: Path,
    artifact_graph: kumo.Graph,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invalid query leaves the worker usable for later valid requests."""
    worker = _worker(tmp_path / "producer", monkeypatch)
    store = kumo.ArtifactStore(str(tmp_path / "shared"))
    snapshot = worker.snapshot(store, artifact_graph, ("seconds", True))
    with pytest.raises(ValueError):
        worker.generate_training_table(store, snapshot, "invalid", None)
    artifact = worker.generate_training_table(
        store, snapshot, "PREDICT users.target FOR EACH users.id", None
    )
    assert worker.ensure(store, artifact).artifact == artifact


def test_artifact_worker_composes_receiver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Producer RPCs delegate to a receiver without inheriting its implementation."""
    from kumo_core.distributed.replication import ArtifactReceiver
    from kumo_core.io.artifact import ArtifactFile

    worker = _worker(tmp_path / "worker", monkeypatch)
    assert not isinstance(worker, ArtifactReceiver)
    assert isinstance(worker._receiver, ArtifactReceiver)
    receiver = worker._receiver
    methods = {name: Mock() for name in ("begin", "receive", "abort")}
    for name, method in methods.items():
        monkeypatch.setattr(receiver, name, method)
    filesystem = Mock()
    entry = ArtifactFile("data", 4, "digest")

    worker.begin("publication", filesystem)
    worker.receive("publication", "remote", entry)
    worker.abort("publication")

    methods["begin"].assert_called_once_with("publication", filesystem)
    methods["receive"].assert_called_once_with("publication", "remote", entry)
    methods["abort"].assert_called_once_with("publication")
    assert worker.identity() == (receiver.node_id, str(receiver.root))


def test_matching_mlops_does_not_duplicate_cluster_publication(
    tmp_path: Path, artifact_graph: kumo.Graph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ambient MLOps context cannot publish a second copy during worker generation."""
    from kumo.engine import _snapshot_io

    store = kumo.ArtifactStore(str(tmp_path / "shared"))
    producer = _worker(tmp_path / "producer", monkeypatch)
    upload = Mock(wraps=_snapshot_io.upload_files)
    monkeypatch.setattr(_snapshot_io, "upload_files", upload)
    monkeypatch.setattr(
        _snapshot_io,
        "store",
        Mock(side_effect=AssertionError("Duplicate snapshot store")),
    )
    monkeypatch.setattr(
        kumo.TrainingTable,
        "_store",
        Mock(side_effect=AssertionError("Duplicate training-table store")),
    )
    with kumo.mlops(kumo.MLOps(store)):
        snapshot = producer.snapshot(store, artifact_graph, ("seconds", True))
        table = producer.generate_training_table(
            store, snapshot, "PREDICT users.target FOR EACH users.id", None
        )
        assert producer.snapshot(store, artifact_graph, ("seconds", True)) == snapshot
        assert (
            producer.generate_training_table(
                store, snapshot, "PREDICT users.target FOR EACH users.id", None
            )
            == table
        )

    upload.assert_called_once()
    assert len(list((tmp_path / "shared/snapshots").rglob("kumo_snapshot.json"))) == 1
    assert len(list((tmp_path / "shared/training_tables").rglob("_SUCCESS"))) == 1

@pytest.mark.parametrize("root", [(object(), "path"), ("connector", "path"), (object(), 1), (object(),)])
def test_storage_rejects_invalid_root_pairs(root: object) -> None:
    """MLOps and the store reject malformed connector/path pairs consistently."""
    from typing import cast

    from kumo.engine.storage import ArtifactRootLike

    for factory in (kumo.ArtifactStore, kumo.MLOps):
        with pytest.raises((TypeError, ValueError), match="artifact_root"):
            factory(cast(ArtifactRootLike, root))

def test_worker_binds_rows_only_mlops_publication_without_regeneration(
    tmp_path: Path, artifact_graph: kumo.Graph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker reuses MLOps rows and attaches its exact published graph dependency."""
    store = kumo.ArtifactStore(str(tmp_path / "shared"))
    producer = _worker(tmp_path / "producer", monkeypatch)
    query_text = "PREDICT users.target FOR EACH users.id"
    with scoped_scratch_dir(producer.root):
        local = artifact_graph.snapshot()
        query = kumo.PredictiveQuery(graph=artifact_graph, query=query_text)
        table = query.generate_training_table(
            local, mlops=kumo.MLOps(store, store={"training_table"}, on_error="raise")
        )
        snapshot = store.publish_snapshot(local)
    monkeypatch.setattr(
        kumo.PredictiveQuery,
        "generate_training_table",
        Mock(side_effect=AssertionError("Rows were regenerated")),
    )
    monkeypatch.setattr(
        kumo.TrainingTable,
        "_upload",
        Mock(side_effect=AssertionError("Rows were uploaded again")),
    )
    bound = producer.generate_training_table(store, snapshot, query_text, None)
    assert bound.id == table.id and bound.snapshot == snapshot
    assert len(list((tmp_path / "shared/training_tables").rglob("_SUCCESS"))) == 1

def test_worker_does_not_reuse_a_replaced_physical_build_at_the_same_path(
    tmp_path: Path, artifact_graph: kumo.Graph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached logical path cannot make one physical build impersonate another."""
    store = kumo.ArtifactStore(str(tmp_path / "shared"))
    producer = _worker(tmp_path / "producer", monkeypatch)
    receiver = _worker(tmp_path / "receiver", monkeypatch)
    first = producer.snapshot(store, artifact_graph, ("seconds", True))
    receiver.ensure(store, first)
    cached = receiver._snapshots[_artifact_key(first)]
    with scoped_scratch_dir(tmp_path / "other"):
        second = store.publish_snapshot(artifact_graph.snapshot())
    assert first.location == second.location and first.build_id != second.build_id
    metadata_path = cached.index_path / "index_metadata.json"
    metadata = json.loads(metadata_path.read_bytes())
    metadata["index_build_id"] = second.build_id
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="identity changed"):
        receiver.ensure(store, first)
