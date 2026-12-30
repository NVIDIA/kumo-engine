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
import json
import logging
import threading
import uuid
import warnings
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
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
from kumo.pytorch.runtime import faults, wire
from kumo.pytorch.runtime.channels import Connection, Pipe, get_channel, here
from kumo.pytorch.runtime.cluster import (
    Artifact,
    ArtifactSet,
    Cluster,
    FaultPolicy,
    FeederRef,
    Resources,
    Topology,
    parse_duration,
)
from kumo.pytorch.runtime.control import each
from kumo.pytorch.runtime.delivery import (
    DealtPass,
    DeliveryStats,
    Stream,
    StreamStalled,
    _Counts,
    parse_bytes,
    striped_pass,
)
from kumo.pytorch.runtime.rendezvous import Rendezvous
from kumo.pytorch.runtime.shipping import (
    TaskRecipe,
    engine_spec,
    foreign_values,
    in_memory_sources,
    index_key,
    restore_state,
    ship_dataset,
    ship_state,
)
from kumo.pytorch.spec import DataLoaderSpec, ValidationIssue
from kumo.pytorch.task import Task

logger = logging.getLogger(__name__)

__all__ = ["Runtime", "RuntimeConfig", "RuntimeHandle", "TaskHandle", "current_runtime", "set_runtime"]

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
        self._connections: dict[str, tuple[str, Connection]] = {}
        self._opened: set[tuple[str, int, str]] = set()
        self._rejoins: dict[str, Callable[[FeederRef], None]] = {}
        self._excluded: set[tuple[int, int, int]] = set()  # (slot, incarnation, producer)
        self._retried: set[tuple[int, int, int]] = set()
        self._finalizer: weakref.finalize | None = None
        self.stats = DeliveryStats()

    # -- construction ------------------------------------------------------------------
    @staticmethod
    def local() -> Runtime:
        """Build batches in the calling process, as without a runtime; the default."""
        return _LOCAL

    @staticmethod
    def from_config(config: RuntimeConfig | Mapping[str, Any]) -> Runtime:
        """A runtime from declared configuration: a `RuntimeConfig`, or its mapping
        (``{"cluster": {"kind": ...}, ...}``)."""
        if not isinstance(config, RuntimeConfig):
            config = RuntimeConfig.parse(config)
        cluster = dict(config.cluster)
        kind = cluster.pop("kind")
        if kind == "local":
            return Runtime.local()
        if isinstance(cluster.get("resources"), Mapping):
            cluster["resources"] = Resources(**cluster["resources"])
        if isinstance(cluster.get("policy"), Mapping):
            cluster["policy"] = FaultPolicy(**cluster["policy"])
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
            prefetch=config.prefetch,
            producers_per_feeder=config.producers_per_feeder,
            channels=config.channels,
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
                    topology = self.cluster.start(
                        self.producers_per_feeder,
                        on_change=lambda changed: rendezvous.set_latest("roster", changed),
                        rejoin=self._rejoin,
                        reports=rendezvous.reports,
                    )
                except BaseException as error:
                    rendezvous.fail(key, error)
                    raise
                rendezvous.set_latest("roster", topology)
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

    def check_remote(
        self,
        engine: Engine,
        dataset: Dataset | None,
        contract: DataLoaderSpec,
        *,
        anchors: AnchorTable | None = None,
        inference: bool = False,
    ) -> tuple[ValidationIssue, ...]:
        """Delegate validation of a remote snapshot engine to the owner feeder (F6)."""
        if self._state == "shut down":
            raise RuntimeError("runtime shut down: checks under it cannot run")
        self.start()
        _, topology, _ = self._require_running()
        owner = topology.owner()
        issues = self._control(owner).call(
            "check",
            contract=contract,
            engine=engine_spec(engine),
            dataset=ship_dataset(dataset),
            anchors=anchors,
            inference=inference,
        )
        assert isinstance(issues, tuple)
        return issues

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
        rendezvous, _, active = self._require_running()
        if not rendezvous.leader:
            raise RuntimeError("only the leader's runtime hands out a handle")
        return RuntimeHandle(
            self._latest_topology(),
            self.prefetch,
            self.producers_per_feeder,
            self.channels,
            active.policy,
            rendezvous.serve_followers(),
        )

    @staticmethod
    def attach(handle: RuntimeHandle) -> Runtime:
        """A rank's runtime on the leader's feeders: running, never launches or releases.

        It follows the leader's roster and reports feeders it can't use to the leader, as
        a rank under torchrun does. Shutting it down closes this process's connections
        only; the leader frees tasks and feeders.
        """
        runtime = Runtime(
            cluster=Cluster.attached(handle.topology, handle.policy),
            prefetch=handle.prefetch,
            producers_per_feeder=handle.producers_per_feeder,
            channels=handle.channels,
        )
        with runtime._lock:
            runtime._rendezvous = Rendezvous(follower=handle.followers)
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

    def _latest_topology(self) -> Topology:
        """The newest roster generation this rank has seen (rank 0: its own)."""
        rendezvous, topology, active = self._require_running()
        latest = active.topology if rendezvous.leader else rendezvous.latest("roster")
        if isinstance(latest, Topology) and latest.generation >= topology.generation:
            self._topology = latest
        return self._topology  # type: ignore[return-value]

    def _rejoin(self, feeder: FeederRef) -> None:
        """Rank 0: bring a replacement feeder to every open plan and task before it serves."""
        for step in list(self._rejoins.values()):
            step(feeder)

    def _report(self, slot: int, incarnation: int, kind: str) -> None:
        rendezvous, _, _ = self._require_running()
        rendezvous.report(slot, incarnation, kind)

    def _connection(self, feeder: FeederRef, producer: int) -> tuple[str, Connection]:
        """Per (rank, producer): the first preferred channel the producer serves and can reach."""
        served = feeder.producers[producer].endpoints
        key = repr(sorted(served.items()))
        with self._lock:
            if key in self._connections:
                return self._connections[key]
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
class RuntimeConfig:
    """A runtime, declared; ``Runtime.from_config(RuntimeConfig.load("runtime.yaml"))``.

    ``cluster`` is ``kind`` (local, subprocess, endpoints, ray, k8s, ec2) plus that
    factory's arguments; a relative ``pod_template`` is relative to the file.
    """

    cluster: Mapping[str, Any] = field(default_factory=lambda: {"kind": "local"})
    prefetch: str | int = "2Gi"
    producers_per_feeder: int = 1
    channels: tuple[str, ...] | None = None

    @staticmethod
    def load(path: str | Path) -> RuntimeConfig:
        """From a YAML (needs PyYAML) or ``.json`` file."""
        source = Path(path)
        text = source.read_text()
        if source.suffix == ".json":
            raw = json.loads(text)
        else:
            import yaml  # optional dependency: only YAML configuration needs it

            raw = yaml.safe_load(text)
        return RuntimeConfig.parse(raw, base=source.parent)

    @staticmethod
    def parse(raw: Mapping[str, Any], *, base: Path | None = None) -> RuntimeConfig:
        """Checked before anything launches: unknown settings and a missing kind fail here."""
        known = {item.name for item in dataclasses.fields(RuntimeConfig)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown runtime settings {unknown}; known: {sorted(known)}")
        cluster = dict(raw.get("cluster") or {"kind": "local"})
        if "kind" not in cluster:
            raise ValueError("the runtime's cluster needs a kind")
        template = cluster.get("pod_template")
        if isinstance(template, str) and base is not None and not Path(template).is_absolute():
            cluster["pod_template"] = str(base / template)
        channels = raw.get("channels")
        return RuntimeConfig(
            cluster=cluster,
            prefetch=raw.get("prefetch", "2Gi"),
            producers_per_feeder=int(raw.get("producers_per_feeder", 1)),
            channels=None if channels is None else tuple(channels),
        )


@dataclass(frozen=True)
class RuntimeHandle:
    """A running runtime's topology, delivery settings and fault policy, for `Runtime.attach`.

    ``followers``: where the leader publishes roster generations and takes reports.
    """

    topology: Topology
    prefetch: int
    producers_per_feeder: int
    channels: tuple[str, ...] | None
    policy: FaultPolicy
    followers: tuple[str, int]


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
    for _, control in active.iter_feeders(active.topology or topology):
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
class _PreparedPlan:
    """What rank 0 hands the other ranks after opening the plan on the owner feeder (F6)."""

    plan_id: str
    contract: DataLoaderSpec
    snapshot: Artifact
    dataset_fingerprint: str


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
        self._artifact: Artifact | None = None
        self._locations: dict[str, dict[str, str]] = {}  # feeder id -> owner path -> its copy
        self._tasks: list[_HostedTask] = []
        self._closed = False
        self._name = f"plan/{uuid.uuid4().hex}"
        self._opening: dict[str, Any] = {
            "contract": contract,
            "engine": self._engine,
            "dataset": ship_dataset(dataset),
            "inference": inference,
        }
        rendezvous, topology, active = runtime._require_running()
        snapshot_ref = None if self._engine.snapshot is None else index_key(self._engine.snapshot)
        call = _fingerprint(
            (
                contract,
                self._engine.name,
                dict(self._engine.config),
                snapshot_ref,
                self._opening["dataset"],
                inference,
            )
        )
        key = rendezvous.call_key("prepare")
        self._rendezvous_key = key
        if rendezvous.leader:
            try:
                owner = topology.owner()
                opened = runtime._control(owner).call("open_plan", **self._opening)
                assert isinstance(opened, Mapping)
                self._plan_id, self._index = str(opened["plan"]), str(opened["index"])
                self._artifact = Artifact(str(opened["key"]), self._index)
                replicas = active.replicate(
                    ArtifactSet((self._artifact,)), owner, topology.replicas_of(owner)
                )
                self._locations = {fid: dict(paths) for fid, paths in replicas.locations.items()}
                runtime._rejoins[self._name] = self._rejoin
                resolved_contract = opened.get("contract")
                assert isinstance(resolved_contract, DataLoaderSpec)
                prepared = _PreparedPlan(
                    plan_id=self._plan_id,
                    contract=resolved_contract,
                    snapshot=self._artifact,
                    dataset_fingerprint=str(opened["dataset_fingerprint"]),
                )
            except BaseException as error:
                rendezvous.fail(key, error)
                raise
            rendezvous.publish(key, prepared, call)
        else:
            prepared = rendezvous.wait(key, call)
            self._plan_id = prepared.plan_id
            self._artifact = prepared.snapshot
            self._index = prepared.snapshot.path
        self.resolved_contract: DataLoaderSpec = prepared.contract
        self.remote_snapshot: Artifact = prepared.snapshot
        self.artifact_identity: str = prepared.dataset_fingerprint
        self._opening["contract"] = self.resolved_contract

    def _rejoin(self, feeder: FeederRef) -> None:
        """A replacement feeder gets the index (the owner slot also reopens the plan)."""
        runtime = self._runtime
        _, topology, active = runtime._require_running()
        assert self._artifact is not None and self._index is not None
        if feeder.slot == 0:
            opened = runtime._control(feeder).call("open_plan", **self._opening)
            assert isinstance(opened, Mapping)
            self._plan_id = str(opened["plan"])
            self._locations[feeder.id] = {self._index: str(opened["index"])}
        else:
            self._locations[feeder.id] = dict(active.fetch_to(feeder, (self._artifact,)))

    # A SampleSource whose reads are refused: no data on the driver.
    def build(self, spec: SampleSpec, requests: Sequence[SampleRequest]) -> list[BuiltSample]:
        raise ValueError(f"building samples {_NOT_HOSTED}")

    def build_model(self, spec: SampleSpec, requests: Sequence[SampleRequest]) -> ModelSourceBatch:
        raise ValueError(f"building samples {_NOT_HOSTED}")

    def host_preview(self, requests: Sequence[SampleRequest], *, seed: int = 0) -> Any:
        _, topology, _ = self._runtime._require_running()
        owner = topology.owner()
        return self._runtime._control(owner).call(
            "preview_plan",
            plan=self._plan_id,
            requests=tuple(requests),
            seed=seed,
        )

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
        materialized_anchors: AnchorTable | tuple[SampleRequest, ...]
        if isinstance(anchors, AnchorTable):
            issues = runtime.check_anchors(anchors)
            if issues:
                from kumo.pytorch.spec import ValidationError

                raise ValidationError(issues)
            materialized_anchors = anchors
        else:
            materialized_anchors = tuple(anchors)
        call = _fingerprint(
            (
                contract.fingerprint,
                materialized_anchors,
                fit_split,
                None if fitted is None else fitted.fingerprint,
                inference,
            )
        )
        key = rendezvous.call_key("materialize")
        if rendezvous.leader:
            try:
                handoff = self._materialize(
                    contract, materialized_anchors, fit_split, fitted, inference, encoder_cutoff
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
        anchors: AnchorTable | tuple[SampleRequest, ...],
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
            feeder.id: dict(self._locations.get(feeder.id, {})) for feeder in topology.feeders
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

        def rejoin(feeder: FeederRef) -> None:
            moved = dict(self._locations.get(feeder.id, {}))
            restaged = _stage_anchors(runtime, dataclasses.replace(topology, feeders=(feeder,)), anchors)
            if feeder.id in restaged and owner.id in staged:
                moved[staged[owner.id].source.path] = restaged[feeder.id].source.path  # type: ignore[union-attr]
            found = open_on_with(feeder, recipe.relocated(moved))
            if dict(found) != expected:
                raise RuntimeError(f"replacement {feeder.id} opened a different task: {dict(found)}")

        def open_on_with(feeder: FeederRef, relocated: TaskRecipe) -> Mapping[str, str]:
            opened = runtime._control(feeder).call("open_task", key=key, recipe=relocated)
            assert isinstance(opened, Mapping)
            return opened

        runtime._rejoins[f"task/{key}"] = rejoin
        return _Handoff(key, recipe, recipes, expected, tuple(info.splits))  # type: ignore[attr-defined]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for task in self._tasks:
            task.close()
        self._tasks.clear()
        self._runtime._rejoins.pop(self._name, None)
        if not self._runtime.running or self._plan_id is None:
            return
        rendezvous, _, _ = self._runtime._require_running()
        name = f"{self._rendezvous_key}/closed"
        rendezvous.arrive(name)
        if not rendezvous.leader:
            return
        runtime, plan_id = self._runtime, self._plan_id

        def close_when_all_closed() -> None:
            if not rendezvous.wait_arrivals(name, rendezvous.world, timeout=3600):
                return
            if not runtime.running:
                return
            try:
                owner = runtime._latest_topology().owner()
                runtime._control(owner).call("close_plan", plan=plan_id)
            except Exception:
                pass

        if not rendezvous.shared:
            close_when_all_closed()
        else:
            threading.Thread(target=close_when_all_closed, name="close-plan", daemon=True).start()


class _HostedAnchors:
    """The task's anchors as the feeders hold them; only counts are answered remotely."""

    def __init__(self, task: _HostedTask, splits: tuple[str, ...], *, is_requests: bool = False) -> None:
        self._task = task
        self._splits = splits
        self.is_requests = is_requests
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
    """A hosted `Task`'s backend: routes K producer streams and merges them in order.

    Logical stream k goes to slot k mod N, producer k // N, as the newest roster this
    rank has seen fills that slot. When a stream fails the rank retries the same
    producer once (a dropped connection), then routes stream k to another producer on
    its own, excludes the failed one and reports it to the leader. No other rank is
    involved: batches are pure, so the new producer sends the same bytes.
    """

    def __init__(self, runtime: Runtime, handoff: _Handoff) -> None:
        self._runtime = runtime
        self._handoff = handoff
        self._closed = False
        _, topology, _ = runtime._require_running()
        self._session = topology.session
        self._per_feeder = runtime.producers_per_feeder
        self.producers = topology.replicas * self._per_feeder
        assert runtime.cluster is not None
        hedge = runtime.cluster.policy.hedge_after
        self._stall_after = parse_duration(hedge) if hedge else None

    def _candidates(self, k: int, slots: int) -> list[tuple[int, int]]:
        """Its own producer first, then the same producer index on other feeders, then the rest."""
        home, local = k % slots, k // slots
        order = [(home, local)]
        for step in range(1, slots):
            order += [((home + step) % slots, (local + j) % self._per_feeder) for j in range(self._per_feeder)]
        order += [(home, (local + j) % self._per_feeder) for j in range(1, self._per_feeder)]
        return order

    def _connect(
        self,
        feeder: FeederRef,
        local: int,
        request: Mapping[str, Any],
        make: Callable[[Pipe, int], Stream],
        rank: int,
        generation: int,
    ) -> Stream:
        if faults.flag(f"cut.rank{rank}.slot{feeder.slot}"):
            raise ConnectionRefusedError(f"drill: rank {rank} cut from slot {feeder.slot}")
        runtime = self._runtime
        name, connection = runtime._connection(feeder, local)
        full_key = f"{self._session}/{self._handoff.key}"
        opened = (feeder.control, local, full_key)
        if name == "inprocess":
            generation = 0  # producers hosted in this rank hold no lease to fence
            if opened not in runtime._opened:
                connection.open_task(full_key, self._handoff.recipes[feeder.id])
                runtime._opened.add(opened)
        pipe = connection.open({**request, "task": full_key, "generation": generation})
        stream = make(pipe, feeder.slot)
        stream.target = (feeder.slot, feeder.incarnation, local)
        faults.record("stream opened", rank=rank, target=stream.target, generation=generation)
        return stream

    def _fenced(self, target: object) -> bool:
        """The leader no longer serves this (slot, incarnation, producer): its slot is empty
        or holds a newer incarnation in the newest roster this rank has seen."""
        if not isinstance(target, tuple):
            return False
        feeder = self._runtime._latest_topology().slot(target[0])
        return feeder is None or feeder.incarnation != target[1]

    def _exclude(self, target: tuple[int, int, int], error: BaseException, rank: int) -> None:
        """Stop using a producer; a stalled one takes its whole feeder with it (it is paused)."""
        slot, incarnation, local = target
        runtime = self._runtime
        stalled = isinstance(error, StreamStalled)
        locals_ = range(self._per_feeder) if stalled else (local,)
        with runtime._lock:
            fresh = not any((slot, incarnation, p) in runtime._excluded for p in range(self._per_feeder))
            runtime._excluded.update((slot, incarnation, p) for p in locals_)
        faults.record("excluded", rank=rank, target=target, stalled=stalled, error=repr(error))
        if fresh:
            runtime._report(slot, incarnation, "slow" if stalled else "unreachable")

    def _open_stream(
        self,
        k: int,
        rank: int,
        request: Mapping[str, Any],
        make: Callable[[Pipe, int], Stream],
        failure: tuple[Stream, BaseException] | None,
    ) -> Stream:
        runtime = self._runtime
        topology = runtime._latest_topology()
        error: BaseException | None = None
        if failure is not None:
            failed, error = failure
            target = failed.target
            assert isinstance(target, tuple)
            faults.record("stream failed", rank=rank, stream=k, target=target, error=repr(error))
            retry = isinstance(error, ConnectionError) and not isinstance(error, wire.FencedError)
            feeder = topology.slot(target[0])
            if retry and target not in runtime._retried and feeder is not None and feeder.incarnation == target[1]:
                runtime._retried.add(target)
                try:
                    stream = self._connect(feeder, target[2], request, make, rank, topology.generation)
                    faults.record("reconnected", rank=rank, stream=k, target=target)
                    return stream
                except Exception as again:
                    error = again
            self._exclude(target, error, rank)
        if topology.failed:
            raise RuntimeError(f"the leader failed the job: {topology.failed}")
        for slot, local in self._candidates(k, topology.replicas):
            feeder = topology.slot(slot)
            if feeder is None or local >= len(feeder.producers):
                continue
            target = (slot, feeder.incarnation, local)
            if target in runtime._excluded:
                continue
            try:
                stream = self._connect(feeder, local, request, make, rank, topology.generation)
            except Exception as failed_open:
                error = failed_open
                self._exclude(target, failed_open, rank)
                continue
            if failure is not None:
                faults.record("rerouted", rank=rank, stream=k, to=target, generation=topology.generation)
            return stream
        raise RuntimeError(f"rank {rank} can reach no feeder for stream {k}") from error

    def count(self, selection: SplitSelection) -> int:
        owner = self._runtime._latest_topology().owner()
        value = self._runtime._control(owner).call(
            "count", key=self._handoff.key, split=selection
        )
        assert isinstance(value, int)
        return value

    def host_preview(self, requests: Sequence[SampleRequest], *, seed: int = 0) -> Any:
        owner = self._runtime._latest_topology().owner()
        return self._runtime._control(owner).call(
            "preview_task",
            key=self._handoff.key,
            requests=tuple(requests),
            seed=seed,
        )

    def host_request_batches(
        self, requests: Sequence[SampleRequest], arguments: Mapping[str, object]
    ) -> Iterator[Batch]:
        owner = self._runtime._latest_topology().owner()
        batches = self._runtime._control(owner).call(
            "request_batches",
            key=self._handoff.key,
            requests=tuple(requests),
            arguments=dict(arguments),
        )
        assert isinstance(batches, list)
        return iter(batches)

    def host_batches(self, arguments: Mapping[str, object], start: int) -> Iterator[Batch]:
        rank = int(arguments["rank"])  # type: ignore[arg-type]
        count = self.producers
        runtime = self._runtime

        def make(pipe: Pipe, slot: int) -> Stream:
            return Stream(
                pipe, budget=runtime.prefetch, streams=count, stats=runtime.stats,
                stall_after=self._stall_after, rank=rank, slot=slot, fenced=self._fenced,
            )

        def open_stream(k: int, taken: int, failure: tuple[Stream, BaseException] | None) -> Stream:
            request = {
                "mode": "stripes",
                "arguments": dict(arguments),
                "first": start + k + taken * count,
                "step": count,
                "start": start,
            }
            return self._open_stream((rank + k) % count, rank, request, make, failure)

        runtime.stats.streams += count
        return striped_pass(open_stream, count)

    def host_deal(
        self, arguments: Mapping[str, object], *, chunk_anchors: int, start: DealState | None
    ) -> DealIterator:
        total = self.count(split_selection(arguments["split"]))  # type: ignore[arg-type]
        chunks = -(-total // chunk_anchors)
        count = self.producers
        rank = int(arguments["rank"])  # type: ignore[arg-type]
        runtime = self._runtime

        def open_stream(
            producer: int, counts: _Counts, first_chunk: int, failure: tuple[Stream, BaseException] | None
        ) -> Stream:
            def make(pipe: Pipe, slot: int) -> Stream:
                return Stream(
                    pipe, budget=runtime.prefetch, streams=count, counts=counts, stats=runtime.stats,
                    stall_after=self._stall_after, rank=rank, slot=slot, fenced=self._fenced,
                )

            request = {
                "mode": "deal",
                "arguments": dict(arguments),
                "rank": rank,
                "world_size": arguments["world_size"],
                "producers": count,
                "producer": producer,
                "chunk_anchors": chunk_anchors,
                "first_chunk": first_chunk,
            }
            return self._open_stream(producer, rank, request, make, failure)

        runtime.stats.streams += count
        return DealtPass(
            open_stream,
            chunks=chunks,
            producers=count,
            rank=rank,
            world_size=int(arguments["world_size"]),  # type: ignore[arg-type]
            start=start,
        )

    def close(self) -> None:
        """Every rank arrives; rank 0 frees the feeders' task once all have (not before)."""
        if self._closed or not self._runtime.running:
            return
        self._closed = True
        rendezvous, _, _ = self._runtime._require_running()
        name = f"task/{self._handoff.key}/closed"
        rendezvous.arrive(name)
        if not rendezvous.leader:
            return
        runtime, key = self._runtime, self._handoff.key
        runtime._rejoins.pop(f"task/{key}", None)

        def close_when_all_closed() -> None:
            if not rendezvous.wait_arrivals(name, rendezvous.world, timeout=3600):
                return  # left for close_session at shutdown
            if not runtime.running:
                return
            for feeder in runtime._latest_topology().feeders:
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


def _stage_anchors(
    runtime: Runtime, topology: Topology, anchors: AnchorTable | Sequence[SampleRequest]
) -> dict[str, AnchorTable]:
    """Copy local anchor Parquet to feeders on other hosts; each gets its own path (F27).

    Empty when every feeder shares this host or when the anchor path lives on the feeders
    rather than on this trainer (F6). Files go inline over the control face, keyed by
    their digest, so a feeder that already holds them keeps its copy.
    """
    if not isinstance(anchors, AnchorTable):
        return {}
    source = anchors.source
    if not isinstance(source, Parquet) or "://" in source.path or all(f.host == here() for f in topology.feeders):
        return {}
    try:
        paths = _local_parquet_files(source.path)
    except FileNotFoundError:
        return {}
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
        anchors=_HostedAnchors(
            hosted,
            handoff.splits,
            is_requests=not isinstance(handoff.recipe.anchors, AnchorTable),
        ),  # type: ignore[arg-type]
        dataset_fingerprint=handoff.fingerprints["dataset"],
        anchors_fingerprint=handoff.fingerprints["anchors"],
        fit=state._fit,
        has_targets=state.has_targets,
        hosted=hosted,
    )
