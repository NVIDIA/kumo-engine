# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Phase-scoped sampling over cluster-published native extensions."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from filelock import FileLock
from kumo_core.diskgraph.batch_contract import BatchRequest
from kumo_core.diskgraph.batch_encoder import RuntimeBatchEncoder
from kumo_core.diskgraph.lightning_data import DiskgraphLightningDataModule
from kumo_core.diskgraph.ray_sampling import (
    HeteroBatchPayload,
    RayBackendConfig,
    ReplicaConfig,
    SamplerActor,
    _SamplerReplica,
)
from kumo_core.io.json import to_json_dict
from kumo_core.model_plan import TrainingTableGenerationPlan
from kumo_core.ray_runtime import available_node_cpus, get_ray
from kumo_core.task_dataset import TaskDatasetMaterializeResult
from kumo_core.training.export import read_spec
from kumo_core.training.runtime import LocalDiskgraphTrainingRuntime

from kumo.engine._artifact_repository import ArtifactHandle, ArtifactRepository
from kumo.engine._compute_cluster import (
    _DEFAULT_SAMPLING_THREADS,
    ComputeCluster,
    ComputeClusterHandle,
)
from kumo.engine._scratch import get_scratch_dir
from kumo.engine.graph import GraphSnapshot
from kumo.engine.pquery.prediction_table import PredictionTable
from kumo.engine.pquery.training_table import TrainingTable

logger = logging.getLogger(__name__)
_READY_LOG_INTERVAL = 60.0


def prediction_runtime(
    cluster: ComputeCluster,
    snapshot: GraphSnapshot,
    table: PredictionTable,
    materialized: TaskDatasetMaterializeResult,
) -> LocalDiskgraphTrainingRuntime:
    """Publish prediction-native files and bind scoring to cluster sampling.

    Args:
        cluster: Caller-owned preparation and sampling cluster.
        snapshot: Published snapshot selected for scoring.
        table: Generated prediction rows and their query.
        materialized: Prediction-only task bundle with an ingested extension.

    Returns:
        Runtime owning samplers for the newly materialized prediction task.

    Raises:
        ValueError: The snapshot is not cluster-published.
        OSError: Required native metadata or publication files are inaccessible.
    """
    if snapshot.artifact_handle is None:
        raise ValueError("Cluster prediction needs a cluster-published snapshot.")
    runtime = json.loads(Path(materialized.runtime_manifest_path).read_text())
    extension = Path(runtime["stages"]["predict"]["index_path"])
    native = json.loads((extension / "diskgraph_manifest.json").read_text())
    graph_metadata = json.loads(
        (snapshot.index_path / "index_metadata.json").read_text()
    )
    spec = read_spec(str(table.staging_dir))
    spec["split_stages"] = [
        {"key": stage, "parts": details["parts"]}
        for stage, details in native["task_dataset"]["stages"].items()
    ]
    handle = ArtifactRepository(cluster.config.mlops)._publish_native(
        "ingested_training_table",
        native["tt_id"],
        extension,
        {
            "id": native["tt_id"],
            "query": table.query,
            "required_stages": ["predict"],
            "generation_plan": to_json_dict(TrainingTableGenerationPlan()),
            "snapshot": asdict(snapshot.artifact_handle),
            "index_build_id": graph_metadata["index_build_id"],
            "provenance": None,
            "ingest_spec": spec,
        },
    )
    return LocalDiskgraphTrainingRuntime(partial(sampling_context, cluster, handle))


@dataclass(frozen=True)
class _SamplingSpec:
    """Trainer metadata and fitted state shared by one phase's sampler pool."""

    runtime_manifest: str
    encoder: RuntimeBatchEncoder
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
                    start = len(original)
                    suffix = value[start:]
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


def _sampler_for_table(restored: TrainingTable, spec: _SamplingSpec) -> _SamplerReplica:
    """Bind a restored table to a native sampler on its owning node."""
    if not isinstance(restored, TrainingTable) or restored._ingested_path is None:
        raise TypeError("Remote sampling requires an ingested training table.")
    path = _local_manifest(spec.runtime_manifest, restored._ingested_path)
    native = json.loads(
        (restored._ingested_path / "diskgraph_manifest.json").read_text()
    )
    snapshot = Path(native["graph_index_path"]) / "index_metadata.json"
    return _SamplerReplica(
        ReplicaConfig(
            str(path),
            str(snapshot),
            sha256(snapshot.read_bytes()).hexdigest(),
            sha256(path.read_bytes()).hexdigest(),
            spec.engine_seed,
            spec.num_threads,
            spec.encoder,
        )
    )


class _ClusterSampler:
    """Restore verified artifacts on the placed node, then sample and encode."""

    def __init__(
        self, cluster: ComputeClusterHandle, table: ArtifactHandle, spec: _SamplingSpec
    ) -> None:
        self.sampler = _sampler_for_table(cluster.load(table), spec)

    def ready(self) -> None:
        """Confirm that the verified node-local sampler is open."""
        self.sampler.ready()

    def sample(self, request: BatchRequest) -> HeteroBatchPayload:
        """Return the encoded graph for an explicit logical batch request."""
        return self.sampler.sample(request)

    def drain(self) -> None:
        """Confirm completion of all earlier serial sampling calls."""
        self.sampler.drain()


def _stop_samplers(actors: Sequence[SamplerActor]) -> None:
    """Request termination of owned actors, logging disposal failures.

    Args:
        actors: Owned samplers, including actors whose startup failed.

    All actors receive a termination attempt before the bounded wait. Unconfirmed
    actors are never reused; cleanup cannot replace a completed phase's outcome.
    """
    if not actors:
        return
    ray = get_ray()
    for actor in actors:
        try:
            ray.kill(actor, no_restart=True)
        except (ray.exceptions.RayError, RuntimeError, OSError):
            logger.warning("Failed to terminate an owned sampling actor", exc_info=True)
    deadline = time.monotonic() + 300
    for actor in actors:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning("Timed out confirming sampling actor termination")
                return
            try:
                ray.get(actor.ready.remote(), timeout=remaining)
            except ray.exceptions.RayActorError:
                break
            except ray.exceptions.GetTimeoutError:
                logger.warning("Timed out confirming sampling actor termination")
                return
            except (ray.exceptions.RayError, RuntimeError, OSError):
                logger.warning(
                    "Could not confirm sampling actor termination", exc_info=True
                )
                break
            time.sleep(0.05)


def _wait_ready(replicas: Sequence[SamplerActor], timeout: float | None) -> None:
    """Wait for every sampler to open, logging progress while restores run.

    Args:
        replicas: Samplers whose node-local artifacts are being restored.
        timeout: Seconds before failing, or None to wait without a limit.

    Raises:
        ray.exceptions.GetTimeoutError: Samplers were not ready within timeout.
        ray.exceptions.RayError: A sampler failed to start.
    """
    ray = get_ray()
    started = time.monotonic()
    next_log = started + _READY_LOG_INTERVAL
    pending = [actor.ready.remote() for actor in replicas]
    total = len(pending)
    while pending:
        now = time.monotonic()
        wait = max(0.0, next_log - now)
        if timeout is not None:
            remaining = timeout - (now - started)
            if remaining <= 0:
                raise ray.exceptions.GetTimeoutError(
                    f"{len(pending)} of {total} samplers were not ready "
                    f"after {timeout:g} s."
                )
            wait = min(wait, remaining)
        done, pending = ray.wait(pending, num_returns=1, timeout=wait)
        ray.get(done)
        if pending and time.monotonic() >= next_log:
            logger.info(
                "%d of %d samplers ready after %.0f s",
                total - len(pending),
                total,
                time.monotonic() - started,
            )
            next_log += _READY_LOG_INTERVAL
    logger.info("%d samplers ready after %.0f s", total, time.monotonic() - started)


def _stop_producer_sampling(cluster: ComputeCluster, producer: Any, owner: str) -> None:
    """Release owned producer state, retiring an uncertain producer for recovery.

    Args:
        cluster: Runtime owning the serial preparation actor.
        producer: Ray actor captured when this phase acquired its sampling state.
        owner: Phase identity fencing stale cleanup requests.
    """
    ray = get_ray()
    try:
        ray.get(producer.stop_sampling.remote(owner), timeout=300)
    except (ray.exceptions.RayError, RuntimeError, OSError):
        with cluster._lock:
            if cluster.producer is producer:
                cluster._broken = True
        logger.warning(
            "Could not release producer sampling state; recovery required",
            exc_info=True,
        )


@contextmanager
def sampling_context(
    cluster: ComputeCluster,
    table: ArtifactHandle | None,
    datamodule: DiskgraphLightningDataModule,
) -> Iterator[None]:
    """Own one sampler per available remote CPU for training or scoring.

    Args:
        cluster: Configured preparation runtime with caller-owned Ray lifetime.
        table: Published native extension selected by this phase.
        datamodule: Initialized trainer module containing fitted encoders.

    Yields:
        Control while task loaders sample and encode on remote nodes.

    Raises:
        ValueError: The native extension is missing or a backend is already attached.
        RuntimeError: Ray is unavailable, sampler startup fails, or another fit owns
            the preparation actor when no other sampling CPU is free.
    """
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    if table is None or table.kind != "ingested_training_table":
        raise ValueError("Cluster sampling requires a published native extension.")
    if datamodule.sampling_backend is not None:
        raise ValueError("The training module already owns a sampling backend.")
    cluster._recover()
    ray = get_ray()
    driver = ray.get_runtime_context().get_node_id()
    available = available_node_cpus()
    nodes = [
        (node["NodeID"], available.get(node["NodeID"], 0))
        for node in ray.nodes()
        if node["Alive"]
        and node["NodeID"] != driver
        and available.get(node["NodeID"], 0) > 0
    ]
    manifest = Path(datamodule.task_manifest.runtime_manifest_path).read_text()
    encoder = datamodule.remote_batch_encoder()
    threads = cluster.config.sampling_threads or _DEFAULT_SAMPLING_THREADS
    task_digest = sha256(manifest.encode()).hexdigest()
    actors: list[SamplerActor] = []
    with ExitStack() as cleanup:
        cleanup.callback(_stop_samplers, actors)
        replicas: list[SamplerActor] = []
        if not nodes:
            spec = _SamplingSpec(
                manifest,
                encoder,
                datamodule.base_seed,
                threads,
            )
            producer = cluster.producer
            owner = uuid.uuid4().hex
            cleanup.callback(_stop_producer_sampling, cluster, producer, owner)
            ray.get(
                producer.start_sampling.remote(table, spec, owner),
                timeout=cluster.config.startup_timeout,
            )
            replicas.append(cast(SamplerActor, producer))
        actor_class = ray.remote(_ClusterSampler) if nodes else None
        for node, cpus in nodes:
            spec = _SamplingSpec(manifest, encoder, datamodule.base_seed, threads)
            assert actor_class is not None
            for _ in range(cpus):
                actor = cast(
                    SamplerActor,
                    actor_class.options(
                        num_cpus=1,
                        max_concurrency=1,
                        max_restarts=0,
                        max_task_retries=0,
                        scheduling_strategy=NodeAffinitySchedulingStrategy(
                            node, soft=False
                        ),
                    ).remote(cluster.handle, table, spec),
                )
                actors.append(actor)
                replicas.append(actor)
        _wait_ready(replicas, cluster.config.startup_timeout)
        datamodule.shutdown_dataloader_workers()
        datamodule.sampling_backend = RayBackendConfig(
            tuple(replicas),
            task_digest,
            datamodule.base_seed,
            threads,
        )
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            try:
                datamodule.shutdown_dataloader_workers()
            except (ray.exceptions.RayError, RuntimeError, OSError):
                if not failed:
                    raise
                logger.warning(
                    "Failed to drain sampling while handling a phase error",
                    exc_info=True,
                )
            finally:
                datamodule.sampling_backend = None
