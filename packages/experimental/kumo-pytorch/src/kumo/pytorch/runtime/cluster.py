# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`Cluster`: where feeders run and where their data lives. `Cluster` decides, `Launcher` executes.

One concrete class in every environment. On rank 0 it launches feeders through its
launcher (or attaches to running ones), waits for their ready reports, checks versions,
keeps their leases, moves artifacts through the store, and releases them. It never
sees a contract, task or batch.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import kumo.settings
from kumo.pytorch.__about__ import __version__
from kumo.pytorch.runtime.control import ControlClient, each
from kumo.pytorch.runtime.store import ArtifactStore, open_store

_START_TIMEOUT = 180.0
#: The interpreter a feeder command names; each launcher maps it to its environment's.
PYTHON = "python"


def parse_duration(value: str | float) -> float:
    """``"5m"`` → 300.0 seconds."""
    if isinstance(value, int | float):
        return float(value)
    match = re.fullmatch(r"\s*([\d.]+)\s*(ms|s|m|h)?\s*", value)
    if match is None:
        raise ValueError(f"not a duration: {value!r}")
    scale = {"ms": 0.001, "s": 1, "m": 60, "h": 3600, None: 1}[match.group(2)]
    return float(match.group(1)) * scale


@dataclass(frozen=True)
class Resources:
    cpus: int = 0
    memory: str = ""
    local_disk: str = ""


@dataclass(frozen=True)
class FaultPolicy:
    """Defaults; rarely set. Only ``lease_grace`` acts in this prototype."""

    min_feeders: int | None = None
    replacements: int = 8
    suspect_window: str = "60s"
    hedge_after: str | None = None
    lease_grace: str = "5m"


@dataclass(frozen=True)
class FeederLabels:
    """Applied to every launched resource; `Launcher.find` lists by them."""

    job_id: str
    slot: int
    incarnation: int

    def name(self) -> str:
        return f"kumo-feeder.{self.job_id}.{self.slot}.{self.incarnation}"

    @staticmethod
    def prefix(job_id: str) -> str:
        return f"kumo-feeder.{job_id}."

    @staticmethod
    def parse(name: str) -> FeederLabels:
        _, job_id, slot, incarnation = name.rsplit(".", 3)
        return FeederLabels(job_id, int(slot), int(incarnation))


@dataclass(frozen=True)
class FeederSpec:
    """What every launcher has to start: one command, labelled.

    The command is host-neutral: it starts with `PYTHON` and leaves out ``--data-root``;
    the launcher supplies its environment's interpreter and its local disk (F26).
    """

    command: Sequence[str]
    env: Mapping[str, str]
    resources: Resources
    labels: FeederLabels
    version: str
    channels: Sequence[str]
    producers: int = 1


@dataclass(frozen=True)
class LaunchHandle:
    id: str
    labels: FeederLabels


@dataclass(frozen=True)
class LaunchEvent:
    handle: LaunchHandle
    kind: Literal["running", "exited", "preempting", "evicted", "unschedulable"]
    detail: str


class Launcher(Protocol):
    """The per-platform adapter: start one command per spec, stop, list by label.

    Optional, read with ``getattr``: ``alive(handle) -> bool``, ``events(handles)``,
    ``start_timeout`` (seconds a feeder may take to report ready; booting a machine is slow).
    """

    def launch(self, specs: Sequence[FeederSpec]) -> Sequence[LaunchHandle]: ...

    def stop(self, handles: Sequence[LaunchHandle]) -> None: ...

    def find(self, job_id: str) -> Sequence[LaunchHandle]: ...


@dataclass(frozen=True)
class ProducerRef:
    pid: int
    control: str
    endpoints: Mapping[str, str]  # channel name -> address


@dataclass(frozen=True)
class FeederRef:
    id: str  # "g0", "g1", ...
    control: str
    host: str
    group: int
    partition: int
    owned: bool
    producers: tuple[ProducerRef, ...]
    pid: int = 0

    @property
    def endpoints(self) -> Mapping[str, tuple[str, ...]]:
        """Channel name → one address per producer, as the feeder reported them."""
        names = self.producers[0].endpoints if self.producers else {}
        return {name: tuple(p.endpoints[name] for p in self.producers) for name in names}


@dataclass(frozen=True)
class Topology:
    feeders: tuple[FeederRef, ...]
    replicas: int
    session: str
    partitions: int = 1

    def owner(self) -> FeederRef:
        return self.feeders[0]

    def replicas_of(self, owner: FeederRef) -> tuple[FeederRef, ...]:
        return tuple(feeder for feeder in self.feeders if feeder.id != owner.id)


@dataclass(frozen=True)
class Artifact:
    key: str
    path: str


@dataclass(frozen=True)
class ArtifactSet:
    items: tuple[Artifact, ...]


@dataclass(frozen=True)
class ReplicaManifest:
    locations: Mapping[str, Mapping[str, str]]  # feeder id -> owner path -> local path


@dataclass
class _Started:
    handles: list[LaunchHandle] = field(default_factory=list)
    controls: dict[str, ControlClient] = field(default_factory=dict)


class Cluster:
    """Decides which feeders exist and keeps them so; one class, never subclassed."""

    def __init__(
        self,
        launcher: Launcher | None,
        *,
        replicas: int,
        store: str | None = None,
        job_id: str | None = None,
        policy: FaultPolicy | None = None,
        channels: Sequence[str] = ("tcp", "flight"),
        host: str = "0.0.0.0",
        advertise: str = "auto",
        resources: Resources | None = None,
        urls: Sequence[str] = (),
        topology: Topology | None = None,
    ) -> None:
        if replicas < 1:
            raise ValueError("a cluster needs at least one feeder")
        self.launcher = launcher
        self.replicas = replicas
        self.store = store
        self.job_id = job_id or os.environ.get("TORCHELASTIC_RUN_ID") or uuid.uuid4().hex[:12]
        if self.job_id == "none":
            self.job_id = uuid.uuid4().hex[:12]
        self.policy = policy or FaultPolicy()
        self.channels = tuple(channels)
        self.host = host
        self.advertise = advertise
        self.resources = resources or Resources()
        self._store: ArtifactStore | None = open_store(store)
        self._nonce = uuid.uuid4().hex[:8]
        self._urls = tuple(urls)
        self._topology = topology
        self._started = _Started()
        self._lease_stop = threading.Event()
        self._lock = threading.Lock()

    # -- factories ---------------------------------------------------------------------
    @staticmethod
    def subprocess(
        replicas: int = 1,
        *,
        store: str | None = None,
        job_id: str | None = None,
        policy: FaultPolicy | None = None,
        channels: Sequence[str] = ("shm", "tcp", "grpc", "flight", "inprocess"),
    ) -> Cluster:
        """Feeders as processes on this machine: local multi-GPU, development, tests."""
        from kumo.pytorch.runtime.launchers.subprocess import SubprocessLauncher

        return Cluster(
            SubprocessLauncher(), replicas=replicas, store=store, job_id=job_id, policy=policy,
            channels=channels, host="127.0.0.1", advertise="127.0.0.1",
        )

    @staticmethod
    def ray(
        replicas: int,
        *,
        store: str,
        resources: Resources | None = None,
        job_id: str | None = None,
        policy: FaultPolicy | None = None,
        channels: Sequence[str] = ("tcp", "flight"),
        **launcher: object,
    ) -> Cluster:
        """Feeders as Ray actors (``max_restarts=0``) on an existing Ray cluster."""
        from kumo.pytorch.runtime.launchers.ray import RayLauncher  # optional dependency: ray

        return Cluster(
            RayLauncher(**launcher),  # type: ignore[arg-type]
            replicas=replicas, store=store, job_id=job_id, policy=policy, channels=channels,
            resources=resources,
        )

    @staticmethod
    def k8s(
        replicas: int,
        *,
        image: str,
        context: str,
        store: str,
        resources: Resources | None = None,
        job_id: str | None = None,
        policy: FaultPolicy | None = None,
        channels: Sequence[str] = ("tcp", "flight"),
        **launcher: object,
    ) -> Cluster:
        """Feeders as bare pods (``restartPolicy: Never``) in one kube context."""
        from kumo.pytorch.runtime.launchers.k8s import K8sLauncher

        return Cluster(
            K8sLauncher(image=image, context=context, **launcher),  # type: ignore[arg-type]
            replicas=replicas, store=store, job_id=job_id, policy=policy, channels=channels,
            resources=resources,
        )

    @staticmethod
    def ec2(
        replicas: int,
        *,
        instance_type: str,
        store: str,
        resources: Resources | None = None,
        job_id: str | None = None,
        policy: FaultPolicy | None = None,
        channels: Sequence[str] = ("tcp", "flight"),
        **launcher: object,
    ) -> Cluster:
        """Feeders on plain EC2 instances, tagged, terminated when the feeder exits."""
        from kumo.pytorch.runtime.launchers.ec2 import Ec2Launcher  # optional dependency: boto3

        return Cluster(
            Ec2Launcher(instance_type=instance_type, **launcher),  # type: ignore[arg-type]
            replicas=replicas, store=store, job_id=job_id, policy=policy, channels=channels,
            resources=resources,
        )

    @staticmethod
    def endpoints(urls: Sequence[str], *, store: str | None = None) -> Cluster:
        """Attached: feeders run as someone else's service; never launched or stopped."""
        return Cluster(None, replicas=len(urls), store=store, urls=urls)

    @staticmethod
    def attached(topology: Topology) -> Cluster:
        """Non-zero ranks: the leader's topology, with no launch, stop or replace rights."""
        return Cluster(None, replicas=topology.replicas, topology=topology)

    @property
    def kind(self) -> str:
        if self._topology is not None:
            return "attached"
        return "endpoints" if self.launcher is None else type(self.launcher).__name__

    # -- lifecycle ---------------------------------------------------------------------
    def start(self, producers: int) -> Topology:
        """Launch (or attach), wait for ready reports, check versions, start leases."""
        if self._topology is not None:
            return self._topology
        if self.launcher is None:
            controls = [ControlClient(url) for url in self._urls]
            reports = each(controls, lambda control: control.call("hello"))  # type: ignore[union-attr]
            return self._adopt(reports, owned=False)
        stale = self.launcher.find(self.job_id)
        if stale:
            self.launcher.stop(stale)  # no re-adoption yet: anything left over is an orphan
        ttl = parse_duration(self.policy.lease_grace)
        labels = [FeederLabels(self.job_id, slot, 1) for slot in range(self.replicas)]
        specs = [self._spec(label, producers, ttl) for label in labels]
        self._started.handles = list(self.launcher.launch(specs))
        reports = each(list(self._started.handles), self._wait_report)  # type: ignore[arg-type]
        topology = self._adopt(reports, owned=True)
        self._start_leases(ttl)
        return topology

    def _report_path(self, labels: FeederLabels) -> str:
        """Where a feeder leaves its ready report: in the store, else in this host's scratch.

        The launch nonce keeps a restarted job (same ID, incarnation 1 again) from reading
        a report its predecessor left behind.
        """
        name = f"jobs/{self.job_id}/ready/{labels.name()}.{self._nonce}.json"
        if self._store is not None:
            return name
        path = Path(kumo.settings.scratch_dir()) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)

    def _read_report(self, path: str) -> str | None:
        if self._store is not None:
            return self._store.get_text(path)
        return Path(path).read_text() if Path(path).exists() else None

    def _spec(self, labels: FeederLabels, producers: int, ttl: float) -> FeederSpec:
        command = [
            PYTHON, "-m", "kumo.pytorch.feeder",
            "--listen", f"{self.host}:0",
            "--advertise", self.advertise,
            "--job-id", self.job_id,
            "--slot", str(labels.slot),
            "--incarnation", str(labels.incarnation),
            "--producers", str(producers),
            "--channels", ",".join(self.channels),
            "--report", self._report_path(labels),
            "--lease-ttl", str(ttl),
        ]
        if self.store is not None:
            command += ["--store", self.store]
        resources = self.resources
        if resources.cpus == 0:
            resources = Resources(producers + 1, resources.memory, resources.local_disk)
        return FeederSpec(command, {}, resources, labels, __version__, self.channels, producers)

    def _wait_report(self, handle: LaunchHandle) -> Mapping[str, object]:
        path = self._report_path(handle.labels)
        timeout = float(getattr(self.launcher, "start_timeout", _START_TIMEOUT))
        interval = 0.05 if self._store is None else 1.0
        deadline = time.monotonic() + timeout
        alive = getattr(self.launcher, "alive", None)
        while (text := self._read_report(path)) is None:
            if time.monotonic() > deadline:
                raise TimeoutError(f"feeder {handle.labels.name()} did not report ready in {timeout:.0f}s")
            if alive is not None and not alive(handle):
                raise RuntimeError(f"feeder {handle.labels.name()} exited before reporting ready")
            time.sleep(interval)
        return json.loads(text)

    def _adopt(self, reports: Sequence[Mapping[str, object]], *, owned: bool) -> Topology:
        feeders = []
        for group, report in enumerate(reports):
            if report["version"] != __version__:
                raise RuntimeError(
                    f"feeder {group} runs kumo-pytorch {report['version']}, this is {__version__}"
                )
            control = str(report["control"])
            self._started.controls[f"g{group}"] = ControlClient(control)
            producers = tuple(
                ProducerRef(int(p["pid"]), str(p["control"]), dict(p["endpoints"]))  # type: ignore[index]
                for p in report["producers"]  # type: ignore[union-attr]
            )
            feeders.append(
                FeederRef(
                    id=f"g{group}",
                    control=control,
                    host=str(report["host"]),
                    group=group,
                    partition=0,
                    owned=owned,
                    producers=producers,
                    pid=int(report["pid"]),  # type: ignore[arg-type]
                )
            )
        return Topology(tuple(feeders), replicas=len(feeders), session=uuid.uuid4().hex)

    def _start_leases(self, ttl: float) -> None:
        if ttl <= 0:
            return

        def renew() -> None:
            while not self._lease_stop.wait(ttl / 4):
                for control in list(self._started.controls.values()):
                    try:
                        control.call("renew_lease", ttl=ttl)
                    except Exception:
                        pass  # health and replacement are later stages

        threading.Thread(target=renew, name="lease-keeper", daemon=True).start()

    def control(self, feeder: FeederRef) -> ControlClient:
        with self._lock:
            if feeder.id not in self._started.controls:
                self._started.controls[feeder.id] = ControlClient(feeder.control)
            return self._started.controls[feeder.id]

    def replicate(
        self, artifacts: ArtifactSet, source: FeederRef, targets: Sequence[FeederRef]
    ) -> ReplicaManifest:
        """Source publishes, targets fetch and verify; one box without a store shares paths."""
        own = {item.path: item.path for item in artifacts.items}
        if self.store is None or not targets:
            return ReplicaManifest({feeder.id: own for feeder in (source, *targets)})
        for item in artifacts.items:
            self.control(source).call("publish", path=item.path, key=item.key, store=self.store)

        def fetch(feeder: object) -> Mapping[str, str]:
            assert isinstance(feeder, FeederRef)
            return {
                item.path: str(self.control(feeder).call("fetch", key=item.key, store=self.store))
                for item in artifacts.items
            }

        fetched = each(list(targets), fetch)
        return ReplicaManifest(
            {source.id: own, **{t.id: paths for t, paths in zip(targets, fetched, strict=True)}}
        )

    def health(self) -> Mapping[str, object]:
        return {
            feeder_id: control.call("health")
            for feeder_id, control in self._started.controls.items()
        }

    def release(self) -> None:
        """Stop owned feeders; detach from attached ones."""
        self._lease_stop.set()
        controls = list(self._started.controls.values())
        if self.launcher is not None:
            for control in controls:
                try:
                    control.call("shutdown")
                except Exception:
                    pass
            self.launcher.stop(self._started.handles)
        for control in controls:
            control.close()
        self._started = _Started()

    def iter_feeders(self, topology: Topology) -> Iterator[tuple[FeederRef, ControlClient]]:
        for feeder in topology.feeders:
            yield feeder, self.control(feeder)

    def __repr__(self) -> str:
        return f"Cluster({self.kind}, replicas={self.replicas}, store={self.store!r}, job_id={self.job_id!r})"


def store_for(uri: str | None) -> object:
    return open_store(uri)
