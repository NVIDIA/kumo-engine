# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit-scoped sampling over cluster-published native extensions."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import cast

from filelock import FileLock
from kumo_core.diskgraph.batch_contract import ArtifactIdentity, BatchRequest
from kumo_core.diskgraph.batch_encoder import RuntimeBatchEncoder
from kumo_core.diskgraph.lightning_data import DiskgraphLightningDataModule
from kumo_core.diskgraph.ray_sampling import (
    HeteroBatchPayload,
    RayBackendConfig,
    ReplicaConfig,
    SamplerActor,
    _SamplerReplica,
)

from kumo.engine._artifact_repository import ArtifactHandle
from kumo.engine._compute_cluster import (
    ComputeCluster,
    ComputeClusterHandle,
    _ray,
)
from kumo.engine._scratch import get_scratch_dir
from kumo.engine.pquery.training_table import TrainingTable


@dataclass(frozen=True)
class _SamplingSpec:
    """Trainer metadata and fitted state shared by one fit's sampler pool."""

    runtime_manifest: str
    encoder: RuntimeBatchEncoder
    artifacts: ArtifactIdentity
    engine_seed: int
    num_threads: int


def _local_manifest(manifest: str, extension: Path) -> Path:
    """Bind runtime paths to a verified node-local native extension.

    Args:
        manifest: Trainer runtime manifest serialized as JSON.
        extension: Restored native extension bound to its local graph.

    Returns:
        Cached local runtime manifest preserving all non-path task metadata.

    Raises:
        OSError: Local native metadata cannot be read or written.
        ValueError: A stage refers to a different native extension.
    """
    runtime = json.loads(manifest)
    native = json.loads((extension / "diskgraph_manifest.json").read_text())
    graph = native["graph_index_path"]
    original_graph = runtime["graph"]["index_path"]
    original_extensions = {stage["index_path"] for stage in runtime["stages"].values()}
    if len(original_extensions) != 1:
        raise ValueError("Remote sampling requires one fit-selected native extension.")
    original_extension = original_extensions.pop()

    def rebind(value: object) -> object:
        if isinstance(value, dict):
            return {key: rebind(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rebind(item) for item in value]
        if isinstance(value, str):
            for original, local in (
                (original_extension, str(extension)),
                (original_graph, graph),
            ):
                if value == original or value.startswith(f"{original}/"):
                    suffix = value[len(original):]
                    return f"{local}{suffix}"
        return value

    contents = json.dumps(rebind(runtime), sort_keys=True)
    directory = get_scratch_dir() / "sampling" / sha256(contents.encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "runtime_manifest.json"
    with FileLock(f"{path}.lock"):
        if path.is_file():
            if path.read_text() != contents:
                raise ValueError("Cached sampling manifest differs from its identity.")
        else:
            path.write_text(contents)
    return path


class _ClusterSampler:
    """Restore verified artifacts on the placed node, then sample and encode."""

    def __init__(
        self, cluster: ComputeClusterHandle, table: ArtifactHandle, spec: _SamplingSpec
    ) -> None:
        restored = cluster.load(table)
        if not isinstance(restored, TrainingTable) or restored._ingested_path is None:
            raise TypeError("Remote sampling requires an ingested training table.")
        path = _local_manifest(spec.runtime_manifest, restored._ingested_path)
        native = json.loads(
            (restored._ingested_path / "diskgraph_manifest.json").read_text()
        )
        snapshot = Path(native["graph_index_path"]) / "index_metadata.json"
        artifacts = ArtifactIdentity(
            sha256(snapshot.read_bytes()).hexdigest(),
            sha256(path.read_bytes()).hexdigest(),
            spec.artifacts.mapping_digest,
        )
        self.sampler = _SamplerReplica(
            ReplicaConfig(
                str(path),
                str(snapshot),
                artifacts,
                spec.engine_seed,
                spec.num_threads,
                spec.encoder,
            )
        )

    def ready(self) -> None:
        """Confirm that the verified node-local sampler is open."""
        self.sampler.ready()

    def sample(self, request: BatchRequest) -> HeteroBatchPayload:
        """Return the encoded graph for an explicit logical batch request."""
        return self.sampler.sample(request)

    def drain(self) -> None:
        """Confirm completion of all earlier serial sampling calls."""
        self.sampler.drain()


@contextmanager
def sampling_context(
    cluster: ComputeCluster,
    table: ArtifactHandle | None,
    datamodule: DiskgraphLightningDataModule,
) -> Iterator[None]:
    """Own one remote sampler per eligible worker for a fit or refit.

    Args:
        cluster: Configured preparation runtime with caller-owned Ray lifetime.
        table: Published native extension selected by this fit.
        datamodule: Initialized trainer module containing fitted encoders.

    Yields:
        Control while its training loader samples and encodes on remote nodes.

    Raises:
        ValueError: No native extension or eligible sampling workers are available.
        RuntimeError: Ray is unavailable or sampler startup fails.
    """
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    if table is None or table.kind != "ingested_training_table":
        raise ValueError("Cluster sampling requires a published native extension.")
    if datamodule.sampling_backend is not None:
        raise ValueError("The training module already owns a sampling backend.")
    cluster._recover()
    ray = _ray()
    driver = ray.get_runtime_context().get_node_id()
    producer = ray.get(cluster.producer.node_id.remote())
    threads = cluster.config.sampling_threads
    nodes = [
        node["NodeID"]
        for node in ray.nodes()
        if node["Alive"]
        and node["NodeID"] != driver
        and node["Resources"].get("CPU", 0) >= threads + (node["NodeID"] == producer)
    ]
    if not nodes:
        raise ValueError("No remote worker has enough CPUs for sampling_threads.")
    manifest = Path(datamodule.task_manifest.runtime_manifest_path).read_text()
    encoder = datamodule.remote_batch_encoder()
    graph = json.loads(manifest)["graph"]["index_path"]
    artifacts = ArtifactIdentity(
        sha256((Path(graph) / "index_metadata.json").read_bytes()).hexdigest(),
        sha256(manifest.encode()).hexdigest(),
        sha256(ray.cloudpickle.dumps(encoder)).hexdigest(),
    )
    spec = _SamplingSpec(manifest, encoder, artifacts, datamodule.base_seed, threads)
    actors: list[SamplerActor] = []
    with ExitStack() as cleanup:
        actor_class = ray.remote(_ClusterSampler)
        for node in nodes:
            actor = cast(
                SamplerActor,
                actor_class.options(
                    num_cpus=threads,
                    max_concurrency=1,
                    max_restarts=0,
                    max_task_retries=0,
                    scheduling_strategy=NodeAffinitySchedulingStrategy(
                        node, soft=False
                    ),
                ).remote(cluster.handle, table, spec),
            )
            cleanup.callback(ray.kill, actor, no_restart=True)
            actors.append(actor)
        ray.get([actor.ready.remote() for actor in actors], timeout=300)
        datamodule.shutdown_dataloader_workers()
        datamodule.num_workers = 0
        datamodule.sampling_backend = RayBackendConfig(
            tuple(actors), artifacts, datamodule.base_seed, threads
        )
        try:
            yield
        finally:
            try:
                datamodule.shutdown_dataloader_workers()
            finally:
                datamodule.sampling_backend = None
