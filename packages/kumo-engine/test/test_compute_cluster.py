# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cluster configuration, routing, request coalescing, and Ray integration."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from kumoapi.model_plan import ModelPlan
from torch.utils.data import DataLoader, TensorDataset

import kumo.engine as kumo
from kumo.engine import _compute_cluster as cluster_module
from kumo.engine._artifact_repository import ArtifactEvent, ArtifactHandle
from kumo.engine._scratch import get_scratch_dir


@pytest.mark.parametrize("timeout", [0, -1, True, "60"])
def test_startup_timeout_must_be_positive_or_none(tmp_path: Path, timeout: object) -> None:
    """Startup waits are unbounded by default and reject non-positive limits."""
    assert kumo.ComputeClusterConfig(kumo.MLOps(str(tmp_path))).startup_timeout is None
    assert (
        kumo.ComputeClusterConfig(
            kumo.MLOps(str(tmp_path)), startup_timeout=30
        ).startup_timeout
        == 30
    )
    with pytest.raises(ValueError, match="startup_timeout"):
        kumo.ComputeClusterConfig(kumo.MLOps(str(tmp_path)), startup_timeout=timeout)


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
    runtime._closed = False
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


def test_matching_keyed_requests_share_one_operation() -> None:
    """Keyed snapshot and ingestion requests share a single producer operation."""
    runtime = object.__new__(cluster_module.ComputeCluster)
    runtime._closed = False
    runtime._lock = threading.Lock()
    runtime._inflight = {}
    runtime.producer = Mock()
    runtime.handle = Mock()
    entered = threading.Event()
    release = threading.Event()
    result = object()
    calls = []

    def generate(_producer: object, _handle: object) -> object:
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


def test_matching_concurrent_table_calls_generate_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matching public generation requests each reach the producer independently."""
    runtime = object.__new__(cluster_module.ComputeCluster)
    runtime._closed = False
    runtime._lock = threading.Lock()
    runtime._inflight = {}
    runtime._recover = Mock()
    runtime.producer = Mock()
    runtime.handle = Mock()
    runtime.handle.load.side_effect = lambda value: value
    both_calls = threading.Barrier(2)

    def generate(*args: object) -> object:
        both_calls.wait(timeout=5)
        return object()

    runtime.producer.table.remote.side_effect = generate
    ray = Mock()
    ray.get.side_effect = lambda value: value
    ray.exceptions.RayActorError = RuntimeError
    monkeypatch.setattr(cluster_module, "get_ray", lambda **kwargs: ray)
    handle = ArtifactHandle("snapshot", "graph@data", "a" * 32, "snapshots/graph/data")
    snapshot = Mock(_artifact_handle=handle)
    query = Mock(query="PREDICT COUNT(events.*) FOR EACH users.ID")

    with ThreadPoolExecutor(2) as pool:
        calls = [pool.submit(runtime.table, query, snapshot, None) for _ in range(2)]
        results = [call.result(timeout=10) for call in calls]

    assert results[0] is not results[1]
    assert runtime.producer.table.remote.call_count == 2
    assert not runtime._inflight


def test_notification_queue_applies_backpressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each replica submission observes the fixed pending task limit."""
    producer = object.__new__(cluster_module._Producer)
    ray = Mock()
    ray.get_runtime_context.return_value.get_node_id.return_value = "producer"
    ray.wait.side_effect = lambda tasks, num_returns: (tasks[:1], tasks[1:])
    monkeypatch.setattr(cluster_module, "get_ray", lambda **kwargs: ray)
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


def test_multinode_native_preparation(
    unpublished_rows_and_feature_graph: tuple[
        kumo.GraphSnapshot, kumo.TrainingTable, kumo.Graph
    ],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run native preparation, streaming replicas, reuse, and a newly joined node."""
    import ray
    from ray.cluster_utils import Cluster
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    original_snapshot, local_rows, graph = unpublished_rows_and_feature_graph
    topology = Cluster(shutdown_at_exit=False)
    topology.add_node(
        num_cpus=0, include_dashboard=False, object_store_memory=100 * 1024**2
    )
    busy_node = topology.add_node(num_cpus=1, object_store_memory=100 * 1024**2)
    topology.add_node(num_cpus=1, object_store_memory=100 * 1024**2)
    ray.init(address=topology.address, log_to_driver=False)
    previous_scratch = get_scratch_dir()

    @ray.remote(num_cpus=1)
    class Busy:
        """Reserve the first eligible worker CPU for the placement regression."""

        def ready(self) -> bool:
            """Report that this actor owns its CPU reservation."""
            return True

    busy = Busy.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(
            busy_node.node_id, soft=False
        )
    ).remote()
    ray.get(busy.ready.remote())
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
        original_get = ray.get

        def wait_for_actor_death(actor: ray.actor.ActorHandle) -> None:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    original_get(actor.__ray_ready__.remote(), timeout=30)
                except ray.exceptions.RayActorError:
                    return
                time.sleep(0.01)
            pytest.fail("Killed actor remained alive")

        def kill_replica_after_lookup(
            reference: object, *args: object, **kwargs: object
        ) -> object:
            result = original_get(reference, *args, **kwargs)
            if isinstance(result, ray.actor.ActorHandle):
                ray.kill(result, no_restart=True)
                wait_for_actor_death(result)
            return result

        with monkeypatch.context() as failure_patch:
            failure_patch.setattr(ray, "get", kill_replica_after_lookup)
            with pytest.raises(ray.exceptions.RayActorError):
                query.generate_training_table(snapshot)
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
        repo = cluster_module.ArtifactRepository(settings)
        assert snapshot.id != original_snapshot.id
        assert repo.lookup("snapshot", original_snapshot.id) is None
        with kumo.mlops(kumo.MLOps(str(tmp_path / "models"), store=())):
            trainer.fit(local_rows, snapshot=snapshot)
        assert repo.lookup("snapshot", original_snapshot.id) is None
        assert trainer.result is not None
        assert trainer.result.bundle_dir.is_dir()
        assert trainer.result.metrics
        assert trainer.result.snapshot_id == snapshot.id
        ingested = cluster.ingest(table, snapshot, "tt-smoke-fit")
        assert ingested.artifact_handle.kind == "ingested_training_table"
        assert ingested._ingested_path.is_dir()
        before = {node["NodeID"] for node in ray.nodes() if node["Alive"]}
        topology.add_node(num_cpus=1, object_store_memory=100 * 1024**2)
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
        replicas = ray.get(cluster.producer.register.remote())
        ray.kill(replicas[node], no_restart=True)
        wait_for_actor_death(replicas[node])
        assert (
            query.generate_training_table(snapshot).artifact_handle
            == table.artifact_handle
        )
        ray.kill(cluster.producer, no_restart=True)
        wait_for_actor_death(cluster.producer)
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
            kumo.configure(scratch_dir=previous_scratch)

    # Inherited Ray atexit callbacks can destroy GCS clients after a local fork.
    loader: DataLoader[tuple[torch.Tensor, ...]] = DataLoader(
        TensorDataset(torch.arange(4)),
        batch_size=2,
        num_workers=1,
        multiprocessing_context="fork",
    )
    assert [batch[0].tolist() for batch in loader] == [[0, 1], [2, 3]]


def test_stale_failure_does_not_break_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An old producer's delayed failure cannot invalidate its replacement."""

    class ActorUnavailable(RuntimeError):
        """Stand in for Ray actor errors without starting a cluster."""

    ray = Mock()
    ray.exceptions.RayActorError = ActorUnavailable
    monkeypatch.setattr(cluster_module, "get_ray", lambda **kwargs: ray)
    runtime = object.__new__(cluster_module.ComputeCluster)
    runtime._closed = False
    runtime._lock = threading.Lock()
    runtime._inflight = {}
    runtime.producer = object()
    runtime.handle = object()
    runtime._broken = False
    old = runtime.producer
    entered = threading.Event()
    release = threading.Event()

    def fail(producer: object, handle: object) -> None:
        assert producer is old
        entered.set()
        assert release.wait(5)
        raise ActorUnavailable("old producer failed")

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(runtime._coalesce, ("old",), fail)
        try:
            assert entered.wait(5)
            with runtime._lock:
                runtime.producer = object()
                runtime.handle = object()
                runtime._broken = False
        finally:
            release.set()
        with pytest.raises(ActorUnavailable):
            future.result(timeout=5)
    assert not runtime._broken


def test_table_graph_validation_precedes_remote_dispatch(tmp_path: Path) -> None:
    """Invalid graph/snapshot pairs fail before dispatch to the producer."""
    runtime = object.__new__(cluster_module.ComputeCluster)
    runtime._closed = False
    runtime._recover = Mock()
    runtime._coalesce = Mock()
    handle = ArtifactHandle("snapshot", "graph-a@" + "a" * 16, "a" * 32, "snapshots/a")
    snapshot = kumo.GraphSnapshot(
        handle.key, tmp_path, {}, _version="a" * 64, _artifact_handle=handle
    )
    query = kumo.PredictiveQuery(
        Mock(id="graph-b"), "PREDICT COUNT(events.*) FOR EACH users.ID"
    )
    with pytest.raises(ValueError, match="graph"):
        runtime.table(query, snapshot, None)
    runtime._coalesce.assert_not_called()


@pytest.mark.parametrize("authentication", ["key", "role"])
def test_trusted_cluster_accepts_the_publishers_identity(
    monkeypatch: pytest.MonkeyPatch,
    authentication: str,
) -> None:
    """Trusted replicas use the publisher's configured key or role."""
    from kumo.engine.connector import S3Connector, S3Identity

    monkeypatch.setattr("kumo.engine._mlops._require_writable", Mock())
    identity = (
        S3Identity(access_key_id="publisher", secret_access_key="publisher")
        if authentication == "key"
        else S3Identity(role_arn="arn:aws:iam::123456789012:role/publisher")
    )
    publisher = S3Connector(root_dir="s3://test-bucket/artifacts", identity=identity)
    settings = kumo.MLOps((publisher, "runs"))

    config = kumo.ComputeClusterConfig(settings)

    assert config.mlops.root.connector is publisher


def test_replica_skips_publication_write_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replicas load artifacts without repeating the publication write probe."""
    previous = get_scratch_dir()
    connector = kumo.FileConnector(root_dir=str(tmp_path))
    monkeypatch.setattr(
        "kumo.engine._mlops._require_writable",
        Mock(side_effect=AssertionError("replica attempted write probe")),
    )
    try:
        replica = cluster_module._Replica(
            connector, "", str(tmp_path), str(tmp_path / "scratch")
        )
        assert not replica.repo.settings.kinds
    finally:
        kumo.configure(scratch_dir=previous)


def test_loading_handle_resolves_the_requesting_nodes_replica(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The handle uses the producer to locate the caller's local artifact replica."""
    producer, replica, restored = Mock(), Mock(), object()
    ray = Mock()
    ray.get_runtime_context.return_value.get_node_id.return_value = "requesting-node"
    ray.get.side_effect = [replica, restored]
    monkeypatch.setattr(cluster_module, "get_ray", lambda **kwargs: ray)
    handle = ArtifactHandle("snapshot", "graph@data", "a" * 32, "snapshots/graph/data")
    runtime = cluster_module.ComputeClusterHandle(producer)

    assert runtime.load(handle) is restored

    producer.replica_for.remote.assert_called_once_with("requesting-node")
    replica.load.remote.assert_called_once_with(handle)


@pytest.mark.parametrize("node_label", ["ray.io/node-id", "ray.io/node_id"])
def test_producer_scheduling_supports_ray_node_label_versions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, node_label: str
) -> None:
    """Both supported Ray node-ID spellings constrain placement to CPU workers."""
    pytest.importorskip("ray")
    runtime = object.__new__(cluster_module.ComputeCluster)
    runtime._closed = False
    runtime.config = kumo.ComputeClusterConfig(kumo.MLOps(str(tmp_path)))
    runtime._workers = ["worker-a", "worker-b"]
    ray = Mock()
    ray.nodes.return_value = [
        {"NodeID": node, "Labels": {node_label: node}} for node in runtime._workers
    ]
    monkeypatch.setattr(cluster_module, "get_ray", lambda **kwargs: ray)

    runtime._start_producer()

    strategy = ray.remote.return_value.options.call_args_list[0].kwargs[
        "scheduling_strategy"
    ]
    expression = strategy.hard[0]
    assert expression.key == node_label
    assert set(expression.operator.values) == set(runtime._workers)
    ray.get.assert_called_once()
    assert ray.get.call_args.kwargs["timeout"] is None


def test_shutdown_prevents_retained_cluster_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retained runtime cannot recreate actors after its owner shuts it down."""
    runtime = object.__new__(cluster_module.ComputeCluster)
    runtime._closed = False
    runtime._lock = threading.Lock()
    runtime.producer = Mock()
    runtime.handle = Mock()
    runtime._broken = True
    ray = Mock()
    ray.exceptions.RayActorError = RuntimeError
    monkeypatch.setattr(cluster_module, "get_ray", lambda **kwargs: ray)
    runtime._start_producer = Mock()

    runtime.shutdown()
    runtime.shutdown()

    with pytest.raises(RuntimeError, match="shut down"):
        runtime._recover()
    with pytest.raises(RuntimeError, match="shut down"):
        runtime._coalesce(("unused",), Mock())
    runtime._start_producer.assert_not_called()
    assert ray.kill.call_count == 1


def test_replica_rejects_artifact_paths_outside_its_root(tmp_path: Path) -> None:
    """A loading handle does not expand the configured artifact namespace."""
    replica = object.__new__(cluster_module._Replica)
    replica.repo = cluster_module.ArtifactRepository(kumo.MLOps(str(tmp_path)))
    replica.originals = {}
    handle = ArtifactHandle("snapshot", "graph@data", "a" * 32, "/elsewhere/snapshot")

    with pytest.raises(ValueError, match="outside the configured"):
        replica.load(handle)


def _ready_samplers(count: int) -> list[Mock]:
    samplers = []
    for index in range(count):
        sampler = Mock()
        sampler.ready.remote.return_value = f"ready-{index}"
        samplers.append(sampler)
    return samplers


def test_sampler_startup_waits_without_a_limit_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without startup_timeout, sampler readiness is polled until every actor opens."""
    ray_module = pytest.importorskip("ray")
    from kumo.engine import _sampling

    ray = Mock()
    ray.exceptions = ray_module.exceptions
    ray.wait.side_effect = lambda pending, **kwargs: (pending[:1], pending[1:])
    monkeypatch.setattr(_sampling, "get_ray", lambda **kwargs: ray)

    _sampling._wait_ready(_ready_samplers(3), None)

    assert ray.wait.call_count == 3
    assert all(
        call.kwargs["timeout"] <= _sampling._READY_LOG_INTERVAL
        for call in ray.wait.call_args_list
    )


def test_sampler_startup_honors_an_explicit_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured startup_timeout fails when samplers never become ready."""
    ray_module = pytest.importorskip("ray")
    from kumo.engine import _sampling

    ray = Mock()
    ray.exceptions = ray_module.exceptions
    ray.wait.side_effect = lambda pending, **kwargs: ([], pending)
    monkeypatch.setattr(_sampling, "get_ray", lambda **kwargs: ray)

    with pytest.raises(ray_module.exceptions.GetTimeoutError, match="2 of 2"):
        _sampling._wait_ready(_ready_samplers(2), 0.01)
