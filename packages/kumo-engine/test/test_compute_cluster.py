# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cluster configuration, routing, request coalescing, and Ray integration."""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from kumoapi.model_plan import ModelPlan

import kumo.engine as kumo
from kumo.engine import _compute_cluster as cluster_module
from kumo.engine._artifact_repository import ArtifactEvent, ArtifactHandle


def test_cluster_requires_both_storage_kinds(tmp_path: Path) -> None:
    """Incomplete MLOps settings fail before actor allocation."""
    with pytest.raises(ValueError, match="snapshot and training_table"):
        kumo.ComputeClusterConfig(kumo.MLOps(str(tmp_path), store={"snapshot"}))


def test_singleton_equal_configuration_and_shutdown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Repeated configuration creates one runtime; shutdown owns only its actors."""
    monkeypatch.setattr(cluster_module, "_CURRENT", None)
    runtime = Mock()
    constructor = Mock(return_value=runtime)
    monkeypatch.setattr(cluster_module, "ComputeCluster", constructor)
    config = kumo.ComputeClusterConfig(kumo.MLOps(str(tmp_path)))
    runtime.config = config
    cluster_module.configure_cluster(config)
    cluster_module.configure_cluster(config)
    assert constructor.call_count == 1
    assert kumo.compute_cluster() is runtime
    other = kumo.ComputeClusterConfig(kumo.MLOps(str(tmp_path / "other")))
    with pytest.raises(ValueError, match="differently"):
        cluster_module.configure_cluster(other)
    kumo.shutdown_compute_cluster()
    runtime.shutdown.assert_called_once()
    assert kumo.compute_cluster() is None


@pytest.mark.parametrize("operation", ["snapshot", "table"])
def test_mlops_context_is_rejected_only_for_cluster_preparation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, operation: str
) -> None:
    """Generation owns MLOps checks; cluster lookup remains valid during fits."""
    runtime = object.__new__(cluster_module.ComputeCluster)
    monkeypatch.setattr(cluster_module, "_CURRENT", runtime)
    settings = kumo.MLOps(str(tmp_path))
    method = getattr(runtime, operation)
    arguments = (
        (Mock(), "seconds", True) if operation == "snapshot" else (Mock(), Mock(), None)
    )
    with pytest.raises(ValueError, match="cannot use"):
        method(*arguments, mlops=settings)
    with kumo.mlops(settings):
        assert kumo.compute_cluster() is runtime
        with pytest.raises(ValueError, match="cannot use"):
            method(*arguments)


def test_matching_concurrent_calls_share_one_generation() -> None:
    """All waiting callers receive the same object from one producer request."""
    runtime = object.__new__(cluster_module.ComputeCluster)
    runtime._lock = threading.Lock()
    runtime._inflight = {}
    entered = threading.Event()
    release = threading.Event()
    result = object()
    calls = []

    def generate():
        calls.append(1)
        entered.set()
        assert release.wait(5)
        return result

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(runtime._coalesce, ("same",), generate)
        assert entered.wait(5)
        # Hold the request open until the second caller has selected the future.
        original_result = next(iter(runtime._inflight.values())).result
        waiting = threading.Event()

        def await_result(*args, **kwargs):
            waiting.set()
            return original_result(*args, **kwargs)

        next(iter(runtime._inflight.values())).result = await_result
        second = pool.submit(runtime._coalesce, ("same",), generate)
        assert waiting.wait(5)
        release.set()
        assert first.result() is result and second.result() is result
    assert calls == [1]
    assert runtime._inflight == {}


def test_notification_queue_applies_backpressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each replica submission observes the fixed pending task limit."""
    producer = object.__new__(cluster_module._Producer)
    ray = Mock()
    ray.get_runtime_context.return_value.get_node_id.return_value = "producer"
    ray.wait.side_effect = lambda tasks, num_returns: (tasks[:1], tasks[1:])
    monkeypatch.setattr(cluster_module, "_ray", lambda: ray)
    producer.replicas = {"replica": Mock(), "producer": Mock()}
    producer.pending = []
    producer._notification_lock = threading.Lock()
    producer.max_pending = 2
    handle = ArtifactHandle("snapshot", "example", "a" * 32, "snapshots/example")
    for _ in range(20):
        producer._notify(ArtifactEvent("file", handle, "file.bin", 1))
        assert len(producer.pending) < producer.max_pending
    assert ray.wait.call_count == 19
    producer.replicas["producer"].receive.remote.assert_not_called()


def test_no_driver_fallback_on_single_node(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A driver-only Ray topology cannot run preparation."""
    ray = pytest.importorskip("ray")
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        ray, "get_runtime_context", lambda: Mock(get_node_id=lambda: "driver")
    )
    monkeypatch.setattr(
        ray,
        "nodes",
        lambda: [
            {
                "NodeID": "driver",
                "Alive": True,
                "Resources": {"CPU": 8},
            }
        ],
    )
    with pytest.raises(RuntimeError, match="other than the driver"):
        cluster_module.ComputeCluster(
            kumo.ComputeClusterConfig(kumo.MLOps(str(tmp_path)))
        )


@pytest.mark.skipif(
    os.environ.get("KUMO_RAY_INTEGRATION") != "1",
    reason="opt-in local multi-node Ray smoke test",
)
def test_multinode_native_preparation(
    graph: kumo.Graph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run native preparation, streaming replicas, reuse, and a newly joined node."""
    import ray
    from ray.cluster_utils import Cluster
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    topology = Cluster()
    topology.add_node(num_cpus=0, include_dashboard=False)
    topology.add_node(num_cpus=1)
    ray.init(address=topology.address, log_to_driver=False)
    try:
        settings = kumo.MLOps(str(tmp_path / "shared"), on_error="raise")
        kumo.configure(
            scratch_dir=tmp_path / "scratch",
            compute_cluster=kumo.ComputeClusterConfig(settings),
        )
        for source in graph._named_tables.values():
            source.connector.__dict__["source_backend"] = Mock(
                get_data_version=Mock(side_effect=AssertionError("driver source read")),
                prepare_ingest=Mock(side_effect=AssertionError("driver generation")),
            )
        monkeypatch.setattr(
            "kumo.engine._artifact_repository._open_output",
            Mock(side_effect=AssertionError("driver upload")),
        )
        monkeypatch.setattr(
            "kumo.engine._snapshot_io._open_output",
            Mock(side_effect=AssertionError("driver snapshot upload")),
        )
        monkeypatch.setattr(
            "kumo.engine.pquery.predictive_query.generate_train_table",
            Mock(side_effect=AssertionError("driver table generation")),
        )
        monkeypatch.setattr(
            "kumo_core.training.table.ingest_train_table",
            Mock(side_effect=AssertionError("driver table ingestion")),
        )
        snapshot = graph.snapshot()
        assert snapshot.artifact_handle is not None
        query = kumo.PredictiveQuery(
            graph=graph,
            query="PREDICT COUNT(events.*, 0, 7, days) > 0 FOR EACH users.ID",
        )
        table = query.generate_training_table(snapshot)
        assert table._ingested_path is None
        assert table.artifact_handle.kind == "training_table"
        assert table.manifest.location == settings.root.uri(
            f"training_tables/{table.id}"
        )
        assert snapshot.manifest.location == settings.snapshot_uri(snapshot)
        repeated = query.generate_training_table(snapshot)
        assert repeated.artifact_handle == table.artifact_handle
        assert repeated.required_stages == table.required_stages
        assert repeated.generation_plan == table.generation_plan
        cluster = kumo.compute_cluster()
        assert cluster is not None
        runtime = cluster.handle
        original_producer = cluster.producer
        driver_node = ray.get_runtime_context().get_node_id()
        replica = ray.get(original_producer.replica_for.remote(driver_node))
        original_get = ray.get
        failed_replica = False

        def wait_for_actor_death(actor: ray.actor.ActorHandle) -> None:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    original_get(actor.__ray_ready__.remote(), timeout=30)
                except ray.exceptions.RayActorError:
                    return
                time.sleep(0.01)
            pytest.fail("Killed actor remained alive")

        def kill_replica_during_load(
            reference: object, *args: object, **kwargs: object
        ) -> object:
            nonlocal failed_replica
            result = original_get(reference, *args, **kwargs)
            if getattr(result, "_actor_id", None) == replica._actor_id:
                ray.kill(replica, no_restart=True)
                wait_for_actor_death(replica)
                failed_replica = True
            return result

        with monkeypatch.context() as loading_patch:
            loading_patch.setattr(ray, "get", kill_replica_during_load)
            with pytest.raises(ray.exceptions.RayActorError):
                query.generate_training_table(snapshot)
        assert failed_replica
        assert cluster._broken
        # Keep an explicit reference to prove recovery frees the producer's CPU.
        original_get(original_producer.register.remote(), timeout=30)

        def bounded_get(reference: object, *args: object, **kwargs: object) -> object:
            kwargs.setdefault("timeout", 180)
            return original_get(reference, *args, **kwargs)

        with monkeypatch.context() as recovery_patch:
            recovery_patch.setattr(ray, "get", bounded_get)
            assert (
                query.generate_training_table(snapshot).artifact_handle
                == table.artifact_handle
            )
        assert cluster.producer._actor_id != original_producer._actor_id
        wait_for_actor_death(original_producer)
        runtime = cluster.handle

        plan = ModelPlan()
        plan.training_job.disable_explain = True
        plan.optimization.max_epochs = 1
        plan.optimization.max_steps_per_epoch = 2
        trainer = kumo.Trainer(model_plan=plan, accelerator="cpu")
        with kumo.mlops(kumo.MLOps(str(tmp_path / "models"), store=())):
            trainer.fit(table, snapshot=snapshot)
        assert trainer.result is not None
        assert trainer.result.bundle_dir.is_dir()
        assert trainer.result.metrics
        assert trainer.result.snapshot_id == snapshot.id
        ingested = cluster.ingest(table, snapshot, "tt-smoke-fit")
        assert ingested.artifact_handle.kind == "ingested_training_table"
        assert ingested._ingested_path.is_dir()
        before = {node["NodeID"] for node in ray.nodes() if node["Alive"]}
        topology.add_node(num_cpus=1)
        topology.wait_for_nodes()
        node = next(
            node["NodeID"]
            for node in ray.nodes()
            if node["Alive"] and node["NodeID"] not in before
        )

        @ray.remote
        def load_on_worker(loader, handle):
            loaded = loader.load(handle)
            return (
                loaded.id,
                loaded.train_table_path.exists(),
                loaded._ingested_path is not None,
            )

        loaded = ray.get(
            load_on_worker.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False),
            ).remote(runtime, ingested.artifact_handle)
        )
        assert loaded == (table.id, True, True)
        replicas = ray.get(runtime._producer.register.remote())
        ray.kill(replicas[node], no_restart=True)
        wait_for_actor_death(replicas[node])
        assert (
            query.generate_training_table(snapshot).artifact_handle
            == table.artifact_handle
        )
        ray.kill(runtime._producer, no_restart=True)
        wait_for_actor_death(runtime._producer)
        with pytest.raises(ray.exceptions.RayActorError):
            query.generate_training_table(snapshot)
        assert (
            query.generate_training_table(snapshot).artifact_handle
            == table.artifact_handle
        )
        recovered = cluster.ingest(table, snapshot, "tt-recovered-fit")
        assert recovered._ingested_path.is_dir()

    finally:
        try:
            kumo.shutdown_compute_cluster()
        finally:
            ray.shutdown()
            topology.shutdown()
