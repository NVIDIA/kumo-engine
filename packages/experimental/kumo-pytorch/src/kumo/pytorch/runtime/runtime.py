# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`Runtime`: where batches are built and how they reach the ranks; ambient, captured at prepare.

``current_runtime()`` is the innermost ``with runtime:`` block (a ContextVar), else the
session runtime ``set_runtime`` set (every thread), else `Runtime.local()`. ``prepare``
reads it once; the plan, its tasks and their iterators keep it (``plan.runtime``).

Lifecycle: created → running (``start()``, or the first ``prepare`` under it) → shut
down (``shutdown()``, the owning ``with`` block, or the finalizer), once. A ``with``
block on a runtime that isn't running yet owns it. Under a process group rank 0 leads:
it launches, prepares and materializes on the owner feeder, and hands the topology and
the task to the other ranks through the group's store; they attach.
"""

from __future__ import annotations

import contextvars
import dataclasses
import hashlib
import logging
import threading
import uuid
import warnings
import weakref
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from kumo.pytorch.anchors import AnchorTable, SplitSelection, split_selection
from kumo.pytorch.artifact import FittedState
from kumo.pytorch.assembly import _fingerprint, fit_plan
from kumo.pytorch.column_stats import LATEST_ANCHOR
from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.contract.sample import BuiltSample, SampleRequest, SampleSpec
from kumo.pytorch.contract.schema import DataSchema
from kumo.pytorch.data.model import ModelSourceBatch
from kumo.pytorch.dataset import Dataset, Parquet, TableSource, _local_parquet_files
from kumo.pytorch.dealing import DealIterator, DealState
from kumo.pytorch.engine import Engine
from kumo.pytorch.runtime import wire
from kumo.pytorch.runtime.channels import Connection, get_channel, here
from kumo.pytorch.runtime.cluster import (
    Artifact,
    ArtifactSet,
    Cluster,
    FeederRef,
    ReplicaManifest,
    Resources,
    Topology,
)
from kumo.pytorch.runtime.control import each
from kumo.pytorch.runtime.delivery import (
    DealtPass,
    DeliveryStats,
    Stream,
    parse_bytes,
    striped_pass,
)
from kumo.pytorch.runtime.rendezvous import Rendezvous
from kumo.pytorch.runtime.shipping import (
    TaskRecipe,
    engine_spec,
    foreign_values,
    in_memory_sources,
    restore_state,
    ship_dataset,
    ship_state,
)
from kumo.pytorch.spec import DataLoaderSpec, ValidationIssue
from kumo.pytorch.task import Task

logger = logging.getLogger(__name__)

__all__ = ["Runtime", "RuntimeHandle", "TaskHandle", "current_runtime", "set_runtime"]

#: Channel preference when the runtime names none: same-host first, then the network.
DEFAULT_CHANNELS = ("shm", "flight", "grpc", "tcp")

_NOT_HOSTED = "is not available on a hosted task: its data lives on the feeders"


class Runtime:
    """Where batches are built, by how many producers, and how they reach the ranks.

    :param cluster: where feeders run (`Cluster.subprocess`, `Cluster.endpoints`, ...).
    :param prefetch: byte budget per rank for batches in flight, split across its streams.
    :param producers_per_feeder: P; K = P x N producers in all.
    :param channels: channel preference order; default: same-host channels, then Flight.
    """

    def __init__(
        self,
        *,
        cluster: Cluster,
        prefetch: str | int = "2Gi",
        producers_per_feeder: int = 1,
        channels: Sequence[str] | None = None,
    ) -> None:
        if producers_per_feeder < 1:
            raise ValueError("producers_per_feeder must be at least 1")
        self.cluster: Cluster | None = cluster
        self.prefetch = parse_bytes(prefetch)
        self.producers_per_feeder = producers_per_feeder
        self.channels = tuple(channels) if channels is not None else None
        self._state: Literal["created", "running", "shut down"] = "created"
        self._lock = threading.RLock()
        self._owners: list[tuple[contextvars.Token, bool]] = []
        self._rendezvous: Rendezvous | None = None
        self._topology: Topology | None = None
        self._active: Cluster | None = None
        self._connections: dict[tuple[str, int], tuple[str, Connection]] = {}
        self._opened: set[tuple[str, int, str]] = set()
        self._finalizer: weakref.finalize | None = None
        self.stats = DeliveryStats()

    # -- construction ------------------------------------------------------------------
    @staticmethod
    def local() -> Runtime:
        """Build batches in the calling process, as without a runtime; the default."""
        return _LOCAL

    @staticmethod
    def from_config(config: Mapping[str, Any]) -> Runtime:
        """A runtime from declared configuration (``{"cluster": {"kind": ...}, ...}``)."""
        cluster = dict(config.get("cluster", {"kind": "local"}))
        kind = cluster.pop("kind")
        if kind == "local":
            return Runtime.local()
        if isinstance(cluster.get("resources"), Mapping):
            cluster["resources"] = Resources(**cluster["resources"])
        factories = {
            "subprocess": Cluster.subprocess,
            "endpoints": Cluster.endpoints,
            "ray": Cluster.ray,
            "k8s": Cluster.k8s,
            "ec2": Cluster.ec2,
        }
        if kind not in factories:
            raise ValueError(f"unknown cluster kind {kind!r}; known: {sorted(factories)}")
        built = factories[kind](**cluster)
        return Runtime(
            cluster=built,
            prefetch=config.get("prefetch", "2Gi"),
            producers_per_feeder=int(config.get("producers_per_feeder", 1)),
            channels=config.get("channels"),
        )

    @property
    def is_local(self) -> bool:
        return self.cluster is None

    @property
    def running(self) -> bool:
        return self._state == "running"

    @property
    def topology(self) -> Topology | None:
        return self._topology

    def __repr__(self) -> str:
        if self.is_local:
            return "Runtime.local()"
        return (
            f"Runtime({self.cluster!r}, producers_per_feeder={self.producers_per_feeder}, "
            f"channels={self.channels}, {self._state})"
        )

    # -- lifecycle ---------------------------------------------------------------------
    def start(self) -> None:
        """Launch or attach now rather than at the first prepare; a no-op when running.

        Collective under a process group: every rank calls it (or prepares), rank 0
        launches and publishes the topology, the other ranks attach to it.
        """
        if self.is_local:
            return
        with self._lock:
            if self._state == "running":
                return
            if self._state == "shut down":
                raise RuntimeError("this runtime was shut down; build a new one")
            assert self.cluster is not None
            rendezvous = Rendezvous()
            key = f"{rendezvous.namespace}/topology"
            if rendezvous.leader:
                try:
                    topology = self.cluster.start(self.producers_per_feeder)
                except BaseException as error:
                    rendezvous.fail(key, error)
                    raise
                rendezvous.publish(key, topology)
                active = self.cluster
            else:
                topology = rendezvous.wait(key)
                active = Cluster.attached(topology)
            self._rendezvous = rendezvous
            self._topology = topology
            self._active = active
            self._state = "running"
            self._finalizer = weakref.finalize(
                self, _finalize, _Running(rendezvous, topology, active, self._connections)
            )
            logger.info("runtime started: %r with %d feeders", self, len(topology.feeders))

    def shutdown(self) -> None:
        """Close sessions; stop launched feeders, or detach from attached ones. Final."""
        if self.is_local:
            return
        with self._lock:
            if self._state == "shut down":
                return
            was_running = self._state == "running"
            self._state = "shut down"
            if self._finalizer is not None:
                self._finalizer.detach()
        if not was_running:
            return
        assert self._rendezvous and self._topology and self._active
        _release(_Running(self._rendezvous, self._topology, self._active, self._connections))

    def __enter__(self) -> Runtime:
        token = _CURRENT.set(self)
        self._owners.append((token, not self.is_local and self._state == "created"))
        return self

    def __exit__(self, *exception: object) -> None:
        token, owns = self._owners.pop()
        _CURRENT.reset(token)
        if owns:
            self.shutdown()

    # -- what prepare and materialize call ---------------------------------------------
    def check(self, contract: DataLoaderSpec, dataset: Dataset | None) -> tuple[ValidationIssue, ...]:
        """Shippability: only data crosses to a feeder, never code or in-memory rows."""
        if self.is_local:
            return ()
        issues = foreign_values(contract)
        if dataset is not None:
            issues.extend(in_memory_sources(dataset.tables, "dataset"))
        return tuple(issues)

    def check_anchors(self, anchors: AnchorTable) -> tuple[ValidationIssue, ...]:
        if self.is_local:
            return ()
        return tuple(in_memory_sources({"": anchors.source}, "anchors.source"))  # type: ignore[dict-item]

    def open(
        self, engine: Engine, dataset: Dataset | None, contract: DataLoaderSpec, inference: bool, **options: Any
    ) -> Any:
        """The plan's source: ``engine.open`` here, or a hosted source on the feeders."""
        if self.is_local:
            return engine.open(dataset, contract.schema, **options)
        if self._state == "shut down":
            raise RuntimeError("runtime shut down: plans prepared under it cannot run")
        self.start()
        return HostedSource(self, engine, dataset, contract, inference)

    # -- ranks outside the leader's process (a notebook kernel's spawned ranks) --------
    def handle(self) -> RuntimeHandle:
        """What a rank process needs to attach to this running runtime; picklable."""
        if self.is_local:
            raise ValueError("Runtime.local() has no feeders to attach to")
        rendezvous, topology, _ = self._require_running()
        if not rendezvous.leader:
            raise RuntimeError("only the leader's runtime hands out a handle")
        return RuntimeHandle(topology, self.prefetch, self.producers_per_feeder, self.channels)

    @staticmethod
    def attach(handle: RuntimeHandle) -> Runtime:
        """A rank's runtime on the leader's feeders: running, never launches or releases.

        Shutting it down closes this process's connections only; the leader frees tasks
        and feeders.
        """
        runtime = Runtime(
            cluster=Cluster.attached(handle.topology),
            prefetch=handle.prefetch,
            producers_per_feeder=handle.producers_per_feeder,
            channels=handle.channels,
        )
        with runtime._lock:
            runtime._rendezvous = Rendezvous(follower=True)
            runtime._topology = handle.topology
            runtime._active = runtime.cluster
            runtime._state = "running"
            runtime._finalizer = weakref.finalize(
                runtime,
                _release,
                _Running(
                    runtime._rendezvous, handle.topology, runtime._active, runtime._connections
                ),
            )
        return runtime

    def share(self, task: Task) -> TaskHandle:
        """A materialized task, for ranks attached with `attach`; picklable."""
        hosted = task._hosted
        if not isinstance(hosted, _HostedTask) or hosted._runtime is not self:
            raise ValueError("share takes a task materialized under this runtime")
        return TaskHandle(task.contract, hosted._handoff)

    def adopt(self, handle: TaskHandle) -> Task:
        """The leader's task in this rank: the same fitted state, batches from the feeders."""
        self._require_running()
        hosted = _HostedTask(self, handle.handoff)
        task = _rebuild_task(handle.contract, handle.handoff, hosted)
        if dict(task.fingerprints) != dict(handle.handoff.fingerprints):
            raise RuntimeError("the shared task does not match the one rebuilt here")
        return task

    def feeder_health(self) -> list[dict[str, Any]]:
        """Per feeder: live producers, sessions, open plans and tasks, index fetches."""
        _, topology, _ = self._require_running()

        def health(feeder: object) -> dict[str, Any]:
            assert isinstance(feeder, FeederRef)
            sample = self._control(feeder).call("health")
            assert isinstance(sample, Mapping)
            return {"feeder": feeder.id, "host": feeder.host, "pid": feeder.pid, **sample}

        return each(list(topology.feeders), health)

    def feeder_usage(self) -> list[dict[str, Any]]:
        """Per feeder: CPU seconds and resident memory (now and peak) of the feeder and its
        producers, and its host's busy CPU seconds, each at the time of the call."""
        _, topology, _ = self._require_running()

        def usage(feeder: object) -> dict[str, Any]:
            assert isinstance(feeder, FeederRef)
            sample = self._control(feeder).call("usage")
            assert isinstance(sample, Mapping)
            return {"feeder": feeder.id, "host": feeder.host, **sample}

        return each(list(topology.feeders), usage)

    # -- internals used by hosted sources and tasks ------------------------------------
    def _require_running(self) -> tuple[Rendezvous, Topology, Cluster]:
        if self._state != "running":
            raise RuntimeError("runtime shut down" if self._state == "shut down" else "runtime not started")
        assert self._rendezvous and self._topology and self._active
        return self._rendezvous, self._topology, self._active

    def _control(self, feeder: FeederRef) -> Any:
        _, topology, active = self._require_running()
        control = active.control(feeder)
        control.session = topology.session
        return control

    def _connection(self, feeder: FeederRef, producer: int) -> tuple[str, Connection]:
        """Per (rank, feeder): the first preferred channel the feeder serves and can reach."""
        key = (feeder.id, producer)
        with self._lock:
            if key in self._connections:
                return self._connections[key]
            served = feeder.producers[producer].endpoints
            for name in self.channels or DEFAULT_CHANNELS:
                if name not in served:
                    continue
                channel = get_channel(name)
                if channel.reachable(feeder.host, here()):
                    self._connections[key] = (name, channel.connect(served[name]))
                    return self._connections[key]
            raise RuntimeError(
                f"no channel reaches feeder {feeder.id}: it serves {sorted(served)}, "
                f"the runtime prefers {list(self.channels or DEFAULT_CHANNELS)}"
            )


@dataclass(frozen=True)
class RuntimeHandle:
    """A running runtime's topology and delivery settings, for `Runtime.attach`."""

    topology: Topology
    prefetch: int
    producers_per_feeder: int
    channels: tuple[str, ...] | None


@dataclass(frozen=True)
class TaskHandle:
    """A materialized hosted task, for `Runtime.adopt` in another process."""

    contract: DataLoaderSpec
    handoff: _Handoff


@dataclass
class _Running:
    """What a running runtime holds; enough to shut it down after it is collected."""

    rendezvous: Rendezvous
    topology: Topology
    active: Cluster
    connections: dict


def _release(running: _Running) -> None:
    for _, connection in list(running.connections.values()):
        try:
            connection.close()
        except Exception:
            pass
    running.connections.clear()
    rendezvous, topology, active = running.rendezvous, running.topology, running.active
    if not rendezvous.leader:
        rendezvous.arrive("closed")
        return
    if not rendezvous.wait_arrivals("closed", rendezvous.world - 1):
        logger.warning("not every rank shut down its runtime; releasing the feeders anyway")
    for _, control in active.iter_feeders(topology):
        try:
            control.session = topology.session
            control.call("close_session")
        except Exception:
            pass
    active.release()


def _finalize(running: _Running) -> None:
    warnings.warn("a running Runtime was never shut down; shutting it down now", stacklevel=1)
    _release(running)


class _LocalRuntime(Runtime):
    def __init__(self) -> None:
        self.cluster = None
        self.prefetch = 0
        self.producers_per_feeder = 1
        self.channels = None
        self._state = "running"
        self._owners = []
        self._lock = threading.RLock()
        self.stats = DeliveryStats()


_LOCAL: Runtime = _LocalRuntime()
_CURRENT: contextvars.ContextVar[Runtime | None] = contextvars.ContextVar(
    "kumo_runtime", default=None
)
_SESSION: Runtime | None = None


def current_runtime() -> Runtime:
    """The innermost ``with`` block's runtime, else the session runtime, else local."""
    inner = _CURRENT.get()
    if inner is not None:
        return inner
    if _SESSION is not None:
        return _SESSION
    return _LOCAL


def set_runtime(runtime: Runtime | None) -> None:
    """Make ``runtime`` the session runtime for every thread; ``None`` clears it."""
    global _SESSION
    _SESSION = runtime


# -- hosted source and task ---------------------------------------------------------------


@dataclass(frozen=True)
class _Handoff:
    """What rank 0 hands the other ranks after materializing: the task, opened everywhere."""

    key: str
    recipe: TaskRecipe
    recipes: Mapping[str, TaskRecipe]  # feeder id -> its relocated recipe
    fingerprints: Mapping[str, str]
    splits: tuple[str, ...]


class HostedSource:
    """A plan's source when its runtime has a cluster: it refuses reads and hosts tasks."""

    def __init__(
        self,
        runtime: Runtime,
        engine: Engine,
        dataset: Dataset | None,
        contract: DataLoaderSpec,
        inference: bool,
    ) -> None:
        self._runtime = runtime
        self._engine = engine_spec(engine)
        self._dataset = dataset
        self._plan_id: str | None = None
        self._index: str | None = None
        self._replicas: ReplicaManifest | None = None
        self._tasks: list[_HostedTask] = []
        rendezvous, topology, active = runtime._require_running()
        if rendezvous.leader:
            owner = topology.owner()
            opened = runtime._control(owner).call(
                "open_plan",
                contract=contract,
                engine=self._engine,
                dataset=ship_dataset(dataset),
                inference=inference,
            )
            assert isinstance(opened, Mapping)
            self._plan_id, self._index = str(opened["plan"]), str(opened["index"])
            index = Artifact(str(opened["key"]), self._index)
            self._replicas = active.replicate(
                ArtifactSet((index,)), owner, topology.replicas_of(owner)
            )

    # A SampleSource whose reads are refused: no data on the driver.
    def build(self, spec: SampleSpec, requests: Sequence[SampleRequest]) -> list[BuiltSample]:
        raise ValueError(f"building samples {_NOT_HOSTED}")

    def build_model(self, spec: SampleSpec, requests: Sequence[SampleRequest]) -> ModelSourceBatch:
        raise ValueError(f"building samples {_NOT_HOSTED}")

    def host_materialize(
        self,
        contract: DataLoaderSpec,
        anchors: AnchorTable | Sequence[SampleRequest],
        *,
        fit_split: object,
        fitted: FittedState | None,
        inference: bool,
        plan_inference: bool,
        encoder_cutoff: object = LATEST_ANCHOR,
    ) -> Task:
        runtime = self._runtime
        rendezvous, topology, active = runtime._require_running()
        if not isinstance(anchors, AnchorTable):
            raise ValueError("a hosted plan materializes an AnchorTable, not Python requests")
        issues = runtime.check_anchors(anchors)
        if issues:
            from kumo.pytorch.spec import ValidationError

            raise ValidationError(issues)
        call = _fingerprint((contract.fingerprint, anchors, fit_split, inference))
        key = rendezvous.call_key("materialize")
        if rendezvous.leader:
            try:
                handoff = self._materialize(
                    contract, anchors, fit_split, fitted, inference, encoder_cutoff
                )
            except BaseException as error:
                rendezvous.fail(key, error)
                raise
            rendezvous.publish(key, handoff, call)
        else:
            handoff = rendezvous.wait(key, call)
        hosted = _HostedTask(runtime, handoff)
        self._tasks.append(hosted)
        task = _rebuild_task(contract, handoff, hosted)
        if dict(task.fingerprints) != dict(handoff.fingerprints):
            raise RuntimeError(
                "the feeder's task does not match the one rebuilt here: "
                f"feeder {dict(handoff.fingerprints)}, here {dict(task.fingerprints)}"
            )
        return task

    def _materialize(
        self,
        contract: DataLoaderSpec,
        anchors: AnchorTable,
        fit_split: object,
        fitted: FittedState | None,
        inference: bool,
        encoder_cutoff: object,
    ) -> _Handoff:
        runtime = self._runtime
        _, topology, active = runtime._require_running()
        owner = topology.owner()
        staged = _stage_anchors(runtime, topology, anchors)
        info = runtime._control(owner).call(
            "materialize",
            plan=self._plan_id,
            anchors=staged.get(owner.id, anchors),
            fit_split=fit_split,
            fitted=None if fitted is None else ship_state(fitted),
            inference=inference,
            encoder_cutoff=wire.LATEST if encoder_cutoff is LATEST_ANCHOR else encoder_cutoff,
        )
        recipe: TaskRecipe = info.recipe  # type: ignore[attr-defined]
        replicas = topology.replicas_of(owner)
        locations: dict[str, dict[str, str]] = {
            feeder.id: dict(self._replicas.locations.get(feeder.id, {})) if self._replicas else {}
            for feeder in topology.feeders
        }
        if owner.id in staged:
            owner_path = staged[owner.id].source.path  # type: ignore[union-attr]
            for feeder in topology.feeders:
                locations[feeder.id][owner_path] = staged[feeder.id].source.path  # type: ignore[union-attr]
        enriched = info.artifacts.get("anchors")  # type: ignore[attr-defined]
        if enriched is not None:
            item = Artifact(f"anchors-{info.fingerprints['task'][:24]}", enriched)  # type: ignore[attr-defined]
            copied = active.replicate(ArtifactSet((item,)), owner, replicas)
            for feeder_id, paths in copied.locations.items():
                locations[feeder_id].update(paths)
        recipes = {feeder.id: recipe.relocated(locations[feeder.id]) for feeder in topology.feeders}
        key = uuid.uuid4().hex

        def open_on(feeder: object) -> Mapping[str, str]:
            assert isinstance(feeder, FeederRef)
            opened = runtime._control(feeder).call("open_task", key=key, recipe=recipes[feeder.id])
            assert isinstance(opened, Mapping)
            return opened

        expected = dict(info.fingerprints)  # type: ignore[attr-defined]
        for feeder, found in zip(topology.feeders, each(list(topology.feeders), open_on), strict=True):
            if dict(found) != expected:
                raise RuntimeError(
                    f"feeder {feeder.id} opened a task that differs from the owner's: "
                    f"{dict(found)} vs {expected}"
                )
        return _Handoff(key, recipe, recipes, expected, tuple(info.splits))  # type: ignore[attr-defined]

    def close(self) -> None:
        for task in self._tasks:
            task.close()
        self._tasks.clear()


class _HostedAnchors:
    """The task's anchors as the feeders hold them; only counts are answered remotely."""

    def __init__(self, task: _HostedTask, splits: tuple[str, ...]) -> None:
        self._task = task
        self._splits = splits
        self._counts: dict[SplitSelection, int] = {}

    def splits(self) -> tuple[str, ...]:
        return self._splits

    def count(self, selection: SplitSelection) -> int:
        if selection not in self._counts:
            self._counts[selection] = self._task.count(selection)
        return self._counts[selection]

    def order(self, *args: object, **kwargs: object) -> Iterator[int]:
        raise ValueError(f"anchor order {_NOT_HOSTED}")

    def fetch(self, *args: object, **kwargs: object) -> Sequence[SampleRequest]:
        raise ValueError(f"anchor rows {_NOT_HOSTED}")

    def close(self) -> None:
        self._task.close()


class _HostedTask:
    """A hosted `Task`'s backend: routes K producer streams and merges them in order."""

    def __init__(self, runtime: Runtime, handoff: _Handoff) -> None:
        self._runtime = runtime
        self._handoff = handoff
        self._closed = False
        _, topology, _ = runtime._require_running()
        self._topology = topology
        self.producers = sum(len(feeder.producers) for feeder in topology.feeders)

    def _route(self, producer: int) -> tuple[FeederRef, int]:
        """Producer k runs on feeder k mod N, as that feeder's producer k // N."""
        feeders = self._topology.feeders
        return feeders[producer % len(feeders)], producer // len(feeders)

    def _open(self, producer: int, request: Mapping[str, Any]) -> Any:
        feeder, local = self._route(producer)
        runtime = self._runtime
        name, connection = runtime._connection(feeder, local)
        full_key = f"{self._topology.session}/{self._handoff.key}"
        opened = (feeder.id, local, full_key)
        if name == "inprocess" and opened not in runtime._opened:
            connection.open_task(full_key, self._handoff.recipes[feeder.id])
            runtime._opened.add(opened)
        return connection.open({**request, "task": full_key})

    def count(self, selection: SplitSelection) -> int:
        owner = self._topology.owner()
        value = self._runtime._control(owner).call(
            "count", key=self._handoff.key, split=selection
        )
        assert isinstance(value, int)
        return value

    def host_batches(self, arguments: Mapping[str, object], start: int) -> Iterator[Batch]:
        rank = int(arguments["rank"])  # type: ignore[arg-type]
        count = self.producers
        streams = []
        for offset in range(count):
            producer = (rank + offset) % count
            pipe = self._open(
                producer,
                {
                    "mode": "stripes",
                    "arguments": dict(arguments),
                    "first": start + offset,
                    "step": count,
                    "start": start,
                },
            )
            streams.append(
                Stream(pipe, budget=self._runtime.prefetch, streams=count, stats=self._runtime.stats)
            )
        self._runtime.stats.streams += count
        return striped_pass(streams)

    def host_deal(
        self, arguments: Mapping[str, object], *, chunk_anchors: int, start: DealState | None
    ) -> DealIterator:
        total = self.count(split_selection(arguments["split"]))  # type: ignore[arg-type]
        chunks = -(-total // chunk_anchors)
        count = self.producers

        def open_stream(producer: int, counts: Any, first_chunk: int) -> Stream:
            pipe = self._open(
                producer,
                {
                    "mode": "deal",
                    "arguments": dict(arguments),
                    "rank": arguments["rank"],
                    "world_size": arguments["world_size"],
                    "producers": count,
                    "producer": producer,
                    "chunk_anchors": chunk_anchors,
                    "first_chunk": first_chunk,
                },
            )
            return Stream(
                pipe,
                budget=self._runtime.prefetch,
                streams=count,
                counts=counts,
                stats=self._runtime.stats,
            )

        self._runtime.stats.streams += count
        return DealtPass(
            open_stream,
            chunks=chunks,
            producers=count,
            rank=int(arguments["rank"]),  # type: ignore[arg-type]
            world_size=int(arguments["world_size"]),  # type: ignore[arg-type]
            start=start,
        )

    def close(self) -> None:
        """Every rank arrives; rank 0 frees the feeders' task once all have (not before)."""
        if self._closed or not self._runtime.running:
            return
        self._closed = True
        rendezvous, topology, _ = self._runtime._require_running()
        name = f"task/{self._handoff.key}/closed"
        rendezvous.arrive(name)
        if not rendezvous.leader:
            return
        runtime, key = self._runtime, self._handoff.key

        def close_when_all_closed() -> None:
            if not rendezvous.wait_arrivals(name, rendezvous.world, timeout=3600):
                return  # left for close_session at shutdown
            for feeder in topology.feeders:
                try:
                    runtime._control(feeder).call("close_task", key=key)
                except Exception:
                    pass

        if not rendezvous.shared:
            close_when_all_closed()
        else:
            threading.Thread(target=close_when_all_closed, name="close-task", daemon=True).start()


class _NoSource:
    def build(self, spec: SampleSpec, requests: Sequence[SampleRequest]) -> list[BuiltSample]:
        raise ValueError(f"building samples {_NOT_HOSTED}")

    def build_model(self, spec: SampleSpec, requests: Sequence[SampleRequest]) -> ModelSourceBatch:
        raise ValueError(f"building samples {_NOT_HOSTED}")


def _stage_anchors(runtime: Runtime, topology: Topology, anchors: AnchorTable) -> dict[str, AnchorTable]:
    """Copy local anchor Parquet to feeders on other hosts; each gets its own path (F27).

    Empty when every feeder shares this host. Files go inline over the control face, keyed
    by their digest, so a feeder that already holds them keeps its copy.
    """
    source = anchors.source
    if not isinstance(source, Parquet) or all(f.host == here() for f in topology.feeders):
        return {}
    paths = _local_parquet_files(source.path)
    files = {Path(path).name: Path(path).read_bytes() for path in paths}
    digest = hashlib.sha256(b"".join(files[name] for name in sorted(files))).hexdigest()[:24]
    single = len(paths) == 1 and not Path(source.path).is_dir()

    def stage(feeder: object) -> str:
        assert isinstance(feeder, FeederRef)
        if feeder.host == here():
            return source.path
        return str(runtime._control(feeder).call("stage_input", name=f"anchors-{digest}", files=files, single=single))

    staged = each(list(topology.feeders), stage)
    return {
        feeder.id: dataclasses.replace(anchors, source=dataclasses.replace(source, path=path))
        for feeder, path in zip(topology.feeders, staged, strict=True)
    }


def _rebuild_task(contract: DataLoaderSpec, handoff: _Handoff, hosted: _HostedTask) -> Task:
    """The owner's task here: the same fitted state, with batches from the feeders."""
    state = restore_state(contract, handoff.recipe.state)
    assembler = fit_plan(
        contract.sample,
        contract.batch,
        (),
        _NoSource(),
        schema_fingerprint=_fingerprint(contract.schema),
        contract_fingerprint=contract.fingerprint,
        contract=contract,
        input_state=state._input_state,
        target_encoders=state._target_encoders if state.has_targets else {},
        inference=handoff.recipe.inference,
    )
    return Task(
        contract=contract,
        assembler=assembler,
        anchors=_HostedAnchors(hosted, handoff.splits),  # type: ignore[arg-type]
        dataset_fingerprint=handoff.fingerprints["dataset"],
        anchors_fingerprint=handoff.fingerprints["anchors"],
        fit=state._fit,
        has_targets=state.has_targets,
        hosted=hosted,
    )
