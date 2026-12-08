# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SDK sampling placement, artifact rebinding, and fit lifecycle regression tests."""

import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from diskgraph.runtime_batch import RuntimeBatch
from kumo_core.diskgraph.lightning_data import DiskgraphTaskBatchIterable
from kumo_core.diskgraph.ray_sampling import SamplerActor
from kumo_core.training.runtime import LocalDiskgraphTrainingRuntime
from torch_geometric.data import HeteroData

import kumo.engine as kumo
from kumo.engine import _sampling
from kumo.engine._artifact_repository import ArtifactHandle
from kumo.engine._compute_cluster import ComputeCluster
from kumo.engine._scratch import get_scratch_dir


def test_runtime_sampling_context_owns_fit_and_failure() -> None:
    """A runtime context encloses model work and unwinds when the fit fails."""
    events = []

    @contextmanager
    def sampling(module: object) -> Iterator[None]:
        events.append(("start", module))
        try:
            yield
        finally:
            events.append(("stop", module))

    module = Mock()
    runtime = LocalDiskgraphTrainingRuntime(sampling)
    assert runtime.uses_remote_sampling
    assert not LocalDiskgraphTrainingRuntime().uses_remote_sampling
    with pytest.raises(RuntimeError, match="fit failed"), runtime.sampling(module):
        events.append(("fit", module))
        raise RuntimeError("fit failed")
    assert events == [(event, module) for event in ("start", "fit", "stop")]
    with LocalDiskgraphTrainingRuntime().sampling(module):
        assert module.sampling_backend is not None


def test_node_local_manifest_rebinds_only_path_prefixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Different node paths preserve seed metadata, bucket paths, and features."""
    extension = tmp_path / "local" / "train_tables" / "restored"
    extension.mkdir(parents=True)
    graph = str(tmp_path / "local")
    (extension / "diskgraph_manifest.json").write_text(
        json.dumps({"graph_index_path": graph})
    )
    monkeypatch.setattr(_sampling, "get_scratch_dir", lambda: tmp_path)
    runtime = {
        "graph": {"index_path": "/driver/graph"},
        "stages": {
            "train": {
                "index_path": "/driver/graph/train_tables/task",
                "table_name": "seeds",
                "row_count": 3,
                "sample_weight_index": {
                    "path": "/driver/graph/train_tables/task/weights.bin"
                },
            }
        },
        "feature": "/driver/graphical",
    }
    path = _sampling._local_manifest(json.dumps(runtime), extension)
    local = json.loads(path.read_text())
    assert local["graph"]["index_path"] == graph
    assert local["feature"] == "/driver/graphical"
    stage = local["stages"]["train"]
    assert stage["index_path"] == str(extension)
    assert stage["sample_weight_index"]["path"] == str(extension / "weights.bin")
    assert stage["table_name"] == "seeds" and stage["row_count"] == 3
    stages = runtime["stages"]
    assert isinstance(stages, dict)
    stages["val"] = {"index_path": "/other"}
    with pytest.raises(ValueError, match="one fit-selected"):
        _sampling._local_manifest(json.dumps(runtime), extension)


def test_cluster_sampler_restores_before_opening_native_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Actors construct native samplers only after verified node-local restoration."""
    extension = tmp_path / "train_tables" / "task"
    extension.mkdir(parents=True)
    (extension / "diskgraph_manifest.json").write_text(
        json.dumps({"graph_index_path": str(tmp_path)})
    )
    (tmp_path / "index_metadata.json").write_text("{}")
    manifest = json.dumps(
        {
            "graph": {"index_path": "/driver/graph"},
            "stages": {"train": {"index_path": "/driver/graph/train_tables/task"}},
        }
    )
    handle = Mock()
    handle.load.return_value = Mock(spec=kumo.TrainingTable, _ingested_path=extension)
    constructor = Mock()
    monkeypatch.setattr(_sampling, "_SamplerReplica", constructor)
    monkeypatch.setattr(_sampling, "get_scratch_dir", lambda: tmp_path)
    spec = _sampling._SamplingSpec(
        manifest,
        Mock(),
        42,
        1,
    )
    table = ArtifactHandle("ingested_training_table", "fit", "a" * 32, "tables/fit")
    actor = _sampling._ClusterSampler(handle, table, spec)
    handle.load.assert_called_once_with(table)
    config = constructor.call_args.args[0]
    config.verify()
    assert config.batch_encoder is spec.encoder
    actor.ready()
    request = Mock()
    assert actor.sample(request) is constructor.return_value.sample.return_value
    actor.drain()
    constructor.return_value.ready.assert_called_once()
    constructor.return_value.drain.assert_called_once()
    handle.load.return_value = Mock(spec=kumo.TrainingTable, _ingested_path=None)
    with pytest.raises(TypeError, match="ingested training table"):
        _sampling._ClusterSampler(handle, table, spec)


@pytest.mark.parametrize("threads", [None, 2])
@pytest.mark.parametrize("failure", [None, "startup", "fit", "drain"])
def test_sampling_context_placement_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str | None,
    threads: int | None,
) -> None:
    """Use free CPUs on heterogeneous workers and clean up every exit path."""
    graph = tmp_path / "graph"
    graph.mkdir()
    (graph / "index_metadata.json").write_text("{}")
    manifest = tmp_path / "runtime.json"
    manifest.write_text(json.dumps({"graph": {"index_path": str(graph)}}))
    module = Mock(sampling_backend=None, base_seed=42, num_workers=4)
    module.task_manifest.runtime_manifest_path = str(manifest)
    cluster = Mock(spec=ComputeCluster)
    cluster.config = kumo.ComputeClusterConfig(
        kumo.MLOps(str(tmp_path)), sampling_threads=threads
    )
    cluster.handle = Mock()
    cluster.producer = Mock()
    cluster.producer.node_id.remote.return_value = "b" * 56
    ray = Mock()
    ray.get_runtime_context.return_value.get_node_id.return_value = "a" * 56
    ray.nodes.return_value = [
        {"NodeID": node, "Alive": True, "Resources": {"CPU": cpus}}
        for node, cpus in (("a" * 56, 8), ("b" * 56, 8), ("c" * 56, 4), ("d" * 56, 8))
    ]
    actor = ray.remote.return_value.options.return_value.remote.return_value

    def get(value: object, **kwargs: object) -> object:
        if isinstance(value, list) and failure == "startup":
            raise RuntimeError("startup failed")
        return value

    ray.get.side_effect = get
    monkeypatch.setattr(_sampling, "get_ray", lambda **kwargs: ray)
    monkeypatch.setattr(
        _sampling,
        "available_node_cpus",
        lambda: {
            "a" * 56: 8,
            "b" * 56: 2,
            "c" * 56: 3,
            "d" * 56: 0,
        },
    )
    strategies = ModuleType("ray.util.scheduling_strategies")
    strategies.__dict__["NodeAffinitySchedulingStrategy"] = Mock(
        side_effect=lambda node, soft: SimpleNamespace(node_id=node, soft=soft)
    )
    monkeypatch.setitem(sys.modules, strategies.__name__, strategies)
    table = ArtifactHandle("ingested_training_table", "fit", "a" * 32, "tables/fit")

    def run() -> None:
        with _sampling.sampling_context(cluster, table, module):
            assert module.sampling_backend.replicas == (actor,) * 5
            assert module.sampling_backend.num_threads == threads
            assert module.num_workers == 4
            if failure == "drain":
                module.shutdown_dataloader_workers.side_effect = RuntimeError(
                    "drain failed"
                )
            if failure == "fit":
                raise RuntimeError("fit failed")

    if failure is None:
        run()
    else:
        with pytest.raises(RuntimeError, match=f"{failure} failed"):
            run()
    assert module.sampling_backend is None
    assert ray.kill.call_count == 5
    ray.kill.assert_called_with(actor, no_restart=True)
    submitted = ray.remote.return_value.options.return_value.remote.call_args_list
    assert [call.args[2].num_threads for call in submitted] == (
        [2, 2, 3, 3, 3] if threads is None else [threads] * 5
    )
    placements = ray.remote.return_value.options.call_args_list
    assert [call.kwargs["scheduling_strategy"].node_id for call in placements] == (
        ["b" * 56] * 2 + ["c" * 56] * 3
    )
    placement = ray.remote.return_value.options.call_args.kwargs
    assert placement["scheduling_strategy"].node_id == "c" * 56
    assert placement["num_cpus"] == 1
    ray.shutdown.assert_not_called()


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_sampling_threads_validation(tmp_path: Path, threads: object) -> None:
    """Reject CPU reservations that cannot describe a native sampler."""
    with pytest.raises(ValueError, match="positive integer"):
        kumo.ComputeClusterConfig(
            kumo.MLOps(str(tmp_path)), sampling_threads=cast(int, threads)
        )


@pytest.mark.parametrize("released", [False, True])
def test_sampler_cleanup_waits_for_cpu_release(
    monkeypatch: pytest.MonkeyPatch, released: bool
) -> None:
    """Fence the next fit on resource release and bound a failed shutdown wait."""
    ray = Mock()
    actor = Mock()
    query = Mock(side_effect=[{"worker": 0}, {"worker": 1}])
    sleep = Mock()
    monkeypatch.setattr(_sampling, "get_ray", lambda: ray)
    monkeypatch.setattr(_sampling, "available_node_cpus", query)
    monkeypatch.setattr(_sampling.time, "sleep", sleep)
    monkeypatch.setattr(
        _sampling.time, "monotonic", Mock(side_effect=[0, 0 if released else 301])
    )
    if released:
        _sampling._stop_samplers([actor], {"worker": 1})
        sleep.assert_called_once_with(0.05)
        assert query.call_count == 2
    else:
        with pytest.raises(TimeoutError, match="not released"):
            _sampling._stop_samplers([actor], {"worker": 1})
        sleep.assert_not_called()
    ray.kill.assert_called_once_with(actor, no_restart=True)


def test_sampler_cleanup_allows_removed_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A departed worker cannot retain schedulable CPU reservations."""
    ray = Mock()
    actor = Mock()
    monkeypatch.setattr(_sampling, "get_ray", lambda: ray)
    monkeypatch.setattr(_sampling, "available_node_cpus", dict)
    _sampling._stop_samplers([actor], {"departed": 2})
    ray.kill.assert_called_once_with(actor, no_restart=True)


@pytest.mark.skipif(
    os.environ.get("KUMO_RAY_INTEGRATION") != "1", reason="opt-in local Ray fit"
)
@pytest.mark.parametrize(
    "worker_cpus,model_module",
    [((2, 1), None), ((1,), None), ((1,), "two_tower")],
)
def test_public_fit_uses_remote_sampling(
    worker_cpus: tuple[int, ...],
    model_module: str | None,
    unpublished_rows_and_feature_graph: tuple[
        kumo.GraphSnapshot, kumo.TrainingTable, kumo.Graph
    ],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Train through the public SDK while forbidding driver-side training sampling."""
    import ray
    from kumoapi.model_plan import ModelPlan
    from ray.cluster_utils import Cluster

    _, rows, graph = unpublished_rows_and_feature_graph
    if model_module == "two_tower":
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq
        from kumoapi.graph import Edge
        from kumoapi.typing import Stype

        source = tmp_path / "data"
        events = pq.read_table(source / "events.parquet")
        pq.write_table(
            events.append_column("ITEM_ID", pa.array(np.arange(len(events)) % 20)),
            source / "linked_events.parquet",
        )
        pq.write_table(pa.table({"ID": np.arange(20)}), source / "items.parquet")
        connector = kumo.FileConnector(root_dir=str(source))
        graph = kumo.Graph(
            tables={
                **graph._named_tables,
                "items": kumo.Table.from_source_table(
                    connector["items.parquet"], primary_key="ID"
                ),
                "events": kumo.Table.from_source_table(
                    connector["linked_events.parquet"],
                    primary_key="EID",
                    time_column="TS",
                )
                .with_column("USER_ID", stype=Stype.ID)
                .with_column("ITEM_ID", stype=Stype.ID),
            },
            edges=[
                *graph.edges,
                Edge(src_table="events", fkey="ITEM_ID", dst_table="items"),
            ],
        )
    previous_scratch = get_scratch_dir()
    topology = Cluster()
    topology.add_node(num_cpus=0, include_dashboard=False)
    for cpus in worker_cpus:
        topology.add_node(num_cpus=cpus)
    ray.init(address=topology.address, log_to_driver=False)
    original_iter = DiskgraphTaskBatchIterable.__iter__
    remote_epochs: list[tuple[SamplerActor, ...]] = []

    def remote_only(
        self: DiskgraphTaskBatchIterable,
    ) -> Iterator[RuntimeBatch | HeteroData]:
        if "train" in self.stages:
            assert self.sampling_backend is not None
            remote_epochs.append(self.sampling_backend.replicas)
        return original_iter(self)

    monkeypatch.setattr(DiskgraphTaskBatchIterable, "__iter__", remote_only)
    try:
        kumo.configure(
            scratch_dir=tmp_path / "scratch",
            compute_cluster=kumo.ComputeClusterConfig(
                kumo.MLOps(str(tmp_path / "storage"), on_error="raise")
            ),
        )
        snapshot = graph.snapshot()
        if model_module == "two_tower":
            rows = kumo.PredictiveQuery(
                graph=graph,
                query=(
                    "PREDICT LIST_DISTINCT(events.ITEM_ID, 0, 7, days) "
                    "RANK TOP 10 FOR EACH users.ID"
                ),
            ).generate_training_table(snapshot)
        plan = ModelPlan()
        if model_module is not None:
            plan.model_architecture.module = model_module
        plan.training_job.disable_explain = True
        plan.training_job.num_experiments = 1
        plan.training_job.refit_trainval = True
        plan.training_job.refit_full = True
        plan.optimization.max_epochs = 2
        plan.optimization.max_steps_per_epoch = 3
        trainer = kumo.Trainer(model_plan=plan, accelerator="cpu")
        trainer.fit(rows, snapshot=snapshot)
        assert len(set(remote_epochs)) == (3 if sum(worker_cpus) > 1 else 1)
        assert trainer.result is not None and trainer.result.metrics
        for actors in remote_epochs:
            assert len(actors) == max(1, sum(worker_cpus) - 1)
            for actor in actors:
                expected = (
                    ray.exceptions.RayActorError
                    if sum(worker_cpus) > 1
                    else ray.exceptions.RayTaskError
                )
                with pytest.raises(expected):
                    ray.get(actor.ready.remote(), timeout=30)
    finally:
        kumo.shutdown_compute_cluster()
        ray.shutdown()
        topology.shutdown()
        kumo.configure(scratch_dir=previous_scratch)


@pytest.mark.parametrize("failure", [None, "startup", "fit", "drain"])
def test_producer_cpu_can_sample_without_another_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    """A single-CPU worker reuses its serial preparation actor during fit."""
    manifest = tmp_path / "runtime.json"
    manifest.write_text("{}")
    module = Mock(sampling_backend=None, base_seed=42, num_workers=4)
    module.task_manifest.runtime_manifest_path = str(manifest)
    cluster = Mock(spec=ComputeCluster)
    cluster.config = kumo.ComputeClusterConfig(kumo.MLOps(str(tmp_path)))
    cluster.handle, cluster.producer = Mock(), Mock()
    ray = Mock()
    ray.get_runtime_context.return_value.get_node_id.return_value = "driver"
    ray.nodes.return_value = [
        {"NodeID": "driver", "Alive": True, "Resources": {"CPU": 0}},
        {"NodeID": "worker", "Alive": True, "Resources": {"CPU": 1}},
    ]
    monkeypatch.setattr(_sampling, "get_ray", lambda **kwargs: ray)
    monkeypatch.setattr(_sampling, "available_node_cpus", lambda: {"worker": 0})
    table = ArtifactHandle("ingested_training_table", "fit", "a" * 32, "tables/fit")

    def get(value: object, **kwargs: object) -> object:
        if (
            failure == "startup"
            and value is cluster.producer.start_sampling.remote.return_value
        ):
            raise TimeoutError("startup failed")
        return value

    ray.get.side_effect = get

    def run() -> None:
        with _sampling.sampling_context(cluster, table, module):
            assert module.sampling_backend.replicas == (cluster.producer,)
            assert module.num_workers == 4
            cluster.producer.start_sampling.remote.assert_called_once()
            assert (
                cluster.producer.start_sampling.remote.call_args.args[1].num_threads
                == 1
            )
            if failure == "fit":
                raise RuntimeError("fit failed")
            if failure == "drain":
                module.shutdown_dataloader_workers.side_effect = RuntimeError(
                    "drain failed"
                )

    if failure is None:
        run()
    else:
        with pytest.raises((RuntimeError, TimeoutError), match=f"{failure} failed"):
            run()
    assert module.sampling_backend is None
    cluster.producer.stop_sampling.remote.assert_called_once()
    ray.remote.assert_not_called()
    ray.kill.assert_not_called()


def test_serial_producer_sampling_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """A preparation actor releases a fit's native state without losing its CPU."""
    from kumo.engine import _compute_cluster

    producer = object.__new__(_compute_cluster._Producer)
    producer._sampler = None
    producer._sampling_owner = None
    replica, sampler, restored = Mock(), Mock(), Mock()
    monkeypatch.setattr(producer, "replica_for", Mock(return_value=replica))
    ray = Mock()
    ray.get.return_value = restored
    monkeypatch.setattr(_compute_cluster, "get_ray", lambda: ray)
    constructor = Mock(return_value=sampler)
    monkeypatch.setattr(_sampling, "_sampler_for_table", constructor)
    spec = _sampling._SamplingSpec("{}", Mock(), 42, 1)
    table = ArtifactHandle("ingested_training_table", "fit", "a" * 32, "tables/fit")
    with pytest.raises(RuntimeError, match="no active sampler"):
        producer.ready()
    producer.start_sampling(table, spec, "fit")
    constructor.assert_called_once_with(restored, spec)
    with pytest.raises(RuntimeError, match="already sampling"):
        producer.start_sampling(table, spec, "fit")
    producer.ready()
    request = Mock()
    assert producer.sample(request) is sampler.sample.return_value
    producer.drain()
    sampler.ready.assert_called_once()
    sampler.sample.assert_called_once_with(request)
    sampler.drain.assert_called_once()
    producer.stop_sampling("other-fit")
    assert producer._sampler is sampler
    producer.stop_sampling("fit")
    producer.drain()
    assert producer._sampler is None
    with pytest.raises(RuntimeError, match="no active sampler"):
        producer.sample(request)
    ray.kill.assert_not_called()
