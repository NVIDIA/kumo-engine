# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Singleton ownership and one authoritative artifact root for remote operations."""

from pathlib import Path
from unittest.mock import Mock

import pytest

import kumo.engine as kumo
from kumo import settings
from kumo.engine import config
from kumo.engine._artifacts import SnapshotArtifact


@pytest.fixture(autouse=True)
def isolated_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate singleton state while avoiding external Ray infrastructure."""
    monkeypatch.setattr(config, "_cluster", None)
    monkeypatch.setattr(settings, "_configured", None)
    monkeypatch.setattr(kumo.ComputeCluster, "start", Mock())
    monkeypatch.setattr(kumo.ComputeCluster, "close", Mock())


def test_settings_own_singleton_and_scratch_updates_keep_it(tmp_path: Path) -> None:
    """Configure creates one pool, scratch-only changes preserve it, and None closes it."""
    root = str(tmp_path / "shared")
    settings.configure(
        cluster_config=settings.ComputeClusterConfig(), artifact_root=root
    )
    first = kumo.get_compute_cluster()
    settings.configure(scratch_dir=tmp_path / "scratch")
    assert kumo.get_compute_cluster() is first
    assert settings.scratch_dir() == tmp_path / "scratch"
    kumo.configure(cluster_config=None)
    first.close.assert_called_once()
    with pytest.raises(RuntimeError, match="No ComputeCluster"):
        kumo.get_compute_cluster()


def test_reconfiguration_releases_old_pool(tmp_path: Path) -> None:
    """Replacing singleton settings releases actor ownership before starting a new pool."""
    settings.configure(
        cluster_config=settings.ComputeClusterConfig(), artifact_root=str(tmp_path)
    )
    first = kumo.get_compute_cluster()
    settings.configure(
        cluster_config=settings.ComputeClusterConfig(num_workers=2),
        artifact_root=str(tmp_path),
    )
    assert kumo.get_compute_cluster() is not first
    first.close.assert_called_once()


def test_init_defaults_back_to_local_execution(tmp_path: Path) -> None:
    """The compatibility init entry point closes an existing global pool by default."""
    settings.configure(
        cluster_config=settings.ComputeClusterConfig(), artifact_root=str(tmp_path)
    )
    kumo.init()
    assert config._get_compute_cluster() is None


def test_failed_replacement_keeps_scratch_override_and_clears_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed startup releases the old singleton without rolling back scratch config."""
    settings.configure(
        cluster_config=settings.ComputeClusterConfig(),
        artifact_root=str(tmp_path / "shared"),
    )
    previous = kumo.get_compute_cluster()
    monkeypatch.setattr(
        kumo.ComputeCluster,
        "start",
        Mock(side_effect=RuntimeError("worker startup failed")),
    )
    with pytest.raises(RuntimeError, match="worker startup"):
        settings.configure(
            scratch_dir=tmp_path / "scratch",
            cluster_config=settings.ComputeClusterConfig(),
            artifact_root=str(tmp_path / "shared"),
        )
    previous.close.assert_called_once()
    assert config._get_compute_cluster() is None
    assert settings.scratch_dir() == tmp_path / "scratch"


def test_matching_mlops_context_uses_the_cluster_root(tmp_path: Path) -> None:
    """One shared artifact_root supplies MLOps and the singleton without duplicate roots."""
    root = str(tmp_path)
    settings.configure(
        cluster_config=settings.ComputeClusterConfig(), artifact_root=root
    )
    cluster = kumo.get_compute_cluster()
    with kumo.mlops(kumo.MLOps(root)):
        cluster._check_storage()


def test_mismatched_mlops_context_is_rejected(tmp_path: Path) -> None:
    """A conflicting active MLOps root fails before a remote operation can run."""
    settings.configure(
        cluster_config=settings.ComputeClusterConfig(),
        artifact_root=str(tmp_path / "cluster"),
    )
    with (
        pytest.raises(ValueError, match="conflicts"),
        kumo.mlops(kumo.MLOps(str(tmp_path / "other"))),
    ):
        pytest.fail("Conflicting MLOps context was entered")


def test_configuring_cluster_in_conflicting_mlops_keeps_existing_pool(
    tmp_path: Path,
) -> None:
    """A rejected artifact-root change leaves the existing singleton untouched."""
    root = str(tmp_path / "cluster")
    settings.configure(
        cluster_config=settings.ComputeClusterConfig(), artifact_root=root
    )
    previous = kumo.get_compute_cluster()
    with kumo.mlops(kumo.MLOps(root)), pytest.raises(ValueError, match="conflicts"):
        settings.configure(
            cluster_config=settings.ComputeClusterConfig(),
            artifact_root=str(tmp_path / "other"),
        )
    assert kumo.get_compute_cluster() is previous
    previous.close.assert_not_called()


def test_graph_and_query_use_singleton_and_validate_mlops_roots(
    graph: kumo.Graph,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normal graph/query APIs route through global compute without per-call roots."""
    cluster = Mock(spec=kumo.ComputeCluster)
    monkeypatch.setattr(config, "_cluster", cluster)
    artifact = kumo.GraphSnapshot._from_artifact(
        SnapshotArtifact(
            f"{graph.id}@version",
            "build",
            "snapshot",
            "id",
            None,
            graph._graph_config,
            "version",
        ),
        kumo.ArtifactStore("/shared"),
    )
    cluster.snapshot.return_value = artifact
    assert graph.snapshot() == artifact
    query = kumo.PredictiveQuery(
        graph, "PREDICT COUNT(events.*, 0, 7, days) > 0 FOR EACH users.ID"
    )
    assert (
        query.generate_training_table(artifact)
        is cluster.generate_training_table.return_value
    )
    mlops = Mock(spec=kumo.MLOps)
    mlops.root = Mock()
    assert graph.snapshot(mlops=mlops) == artifact
    cluster.require_matching_store.assert_called_with(mlops.root)
    assert (
        query.generate_training_table(artifact, mlops=mlops)
        is cluster.generate_training_table.return_value
    )
    cluster.require_matching_store.assert_called_with(mlops.root)
    cluster.require_matching_store.side_effect = ValueError("Artifact root conflicts")
    with pytest.raises(ValueError, match="conflicts"):
        graph.snapshot(mlops=mlops)
    with pytest.raises(ValueError, match="conflicts"):
        query.generate_training_table(artifact, mlops=mlops)


@pytest.mark.parametrize(
    "arguments",
    [
        {"artifact_root": "s3://bucket/root"},
        {"cluster_config": settings.ComputeClusterConfig()},
        {"cluster_config": None, "artifact_root": "s3://bucket/root"},
    ],
)
def test_incomplete_cluster_configuration_is_rejected(
    arguments: dict[str, object],
) -> None:
    """Storage overrides cannot exist independently of a cluster selection."""
    with pytest.raises(ValueError):
        settings.configure(**arguments)


@pytest.mark.parametrize("remote", [False, True])
def test_snapshot_only_dispatches_to_selected_execution_path(
    graph: kumo.Graph, monkeypatch: pytest.MonkeyPatch, remote: bool
) -> None:
    """The public snapshot method delegates its complete execution to one helper."""
    cluster = Mock() if remote else None
    monkeypatch.setattr(config, "_get_compute_cluster", lambda: cluster)
    local, distributed = Mock(), Mock()
    monkeypatch.setattr(kumo.Graph, "_snapshot_local", local)
    monkeypatch.setattr(kumo.Graph, "_snapshot_on_cluster", distributed)
    result = graph.snapshot(timestamp_precision="milliseconds", record_sources=False)
    if remote:
        assert result is distributed.return_value
        distributed.assert_called_once_with(cluster, ("milliseconds", False), None, ())
        local.assert_not_called()
    else:
        assert result is local.return_value
        local.assert_called_once_with("milliseconds", False, None, ())
        distributed.assert_not_called()


@pytest.mark.parametrize("connector_pair", [False, True])
def test_existing_root_inputs_are_shared_by_mlops_and_compute(
    tmp_path: Path, connector_pair: bool
) -> None:
    """MLOps, direct clusters, and singleton setup share one root input contract."""
    root = (
        (kumo.FileConnector(root_dir=str(tmp_path)), "artifacts")
        if connector_pair
        else str(tmp_path / "artifacts")
    )
    mlops = kumo.MLOps(artifact_root=root)
    direct = kumo.ComputeCluster(settings.ComputeClusterConfig(), artifact_root=root)
    settings.configure(
        cluster_config=settings.ComputeClusterConfig(), artifact_root=root
    )
    configured = kumo.get_compute_cluster()

    assert configured.store.same_location(mlops.root)
    assert direct.store.same_location(mlops.root)
    assert not hasattr(kumo, "ArtifactRoot")
    assert not hasattr(settings, "ArtifactRoot")
