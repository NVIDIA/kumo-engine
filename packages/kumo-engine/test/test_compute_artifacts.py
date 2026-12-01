# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared MLOps storage, exact physical builds, and recoverable replication."""

from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pytest
from pyarrow import parquet

import kumo.engine as kumo
from kumo.engine._artifacts import SnapshotArtifact, TrainingTableArtifact
from kumo.engine._scratch import scoped_scratch_dir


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

@pytest.mark.parametrize("root", [(object(), "path"), ("connector", "path"), (object(), 1), (object(),)])
def test_storage_rejects_invalid_root_pairs(root: object) -> None:
    """MLOps and the store reject malformed connector/path pairs consistently."""
    from typing import cast

    from kumo.engine.storage import ArtifactRootLike

    for factory in (kumo.ArtifactStore, kumo.MLOps):
        with pytest.raises((TypeError, ValueError), match="artifact_root"):
            factory(cast(ArtifactRootLike, root))
