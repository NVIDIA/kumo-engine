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

import dataclasses
import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import kumo.settings
from kumo.pytorch.__about__ import __version__
from kumo.pytorch.runtime import faults
from kumo.pytorch.runtime.control import ControlClient, each
from kumo.pytorch.runtime.roster import Roster, RosterStore, SlotRecord, SlotState
from kumo.pytorch.runtime.store import ArtifactStore, FileArtifactStore, open_store

logger = logging.getLogger(__name__)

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
    """Defaults; rarely set (Fault tolerance sketch §7).

    ``strikes`` signals within ``suspect_window`` drain and replace a feeder; one signal
    makes it suspect. A process the launcher reports exited is replaced at once.
    ``heartbeat`` is the leader's reconcile period and ``rpc_timeout`` bounds each lease
    call, so a paused feeder counts as a missed heartbeat rather than a hung leader.
    """

    min_feeders: int | None = None
    replacements: int = 8
    suspect_window: str = "60s"
    hedge_after: str | None = None
    lease_grace: str = "5m"
    strikes: int = 3
    heartbeat: str = "1s"
    rpc_timeout: str = "2s"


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
    id: str  # "g<slot>": the same for every incarnation of a slot
    control: str
    host: str
    group: int  # the slot
    partition: int
    owned: bool
    producers: tuple[ProducerRef, ...]
    pid: int = 0
    incarnation: int = 1

    @property
    def slot(self) -> int:
        return self.group

    @property
    def endpoints(self) -> Mapping[str, tuple[str, ...]]:
        """Channel name → one address per producer, as the feeder reported them."""
        names = self.producers[0].endpoints if self.producers else {}
        return {name: tuple(p.endpoints[name] for p in self.producers) for name in names}


@dataclass(frozen=True)
class Topology:
    """One roster generation as the ranks use it: the slots' serving incarnations."""

    feeders: tuple[FeederRef, ...]  # serving feeders, by slot; a fenced slot is absent
    replicas: int  # N slots
    session: str
    partitions: int = 1
    generation: int = 0
    failed: str = ""  # why the leader gave up, once it has

    def owner(self) -> FeederRef:
        return self.slot(0) or self.feeders[0]

    def slot(self, slot: int) -> FeederRef | None:
        for feeder in self.feeders:
            if feeder.slot == slot:
                return feeder
        return None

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


#: (slot, incarnation) -> the ranks that reported it unreachable or slow.
Reports = Callable[[Sequence[tuple[int, int]]], Mapping[tuple[int, int], frozenset[int]]]


@dataclass
class _Member:
    """One slot's serving (or launching) incarnation, as the leader tracks it."""

    slot: int
    incarnation: int
    state: SlotState
    handle: LaunchHandle | None = None
    report: Mapping[str, object] = field(default_factory=dict)
    ref: FeederRef | None = None
    strikes: list[float] = field(default_factory=list)
    reported: frozenset[int] = frozenset()

    def record(self) -> SlotRecord:
        handle = "" if self.handle is None else self.handle.id
        return SlotRecord(self.slot, self.incarnation, self.state, handle, self.report)


class Cluster:
    """Decides which feeders exist and keeps them so; one class, never subclassed.

    On rank 0 it is the leader: it writes the roster (the store, by generation), renews
    leases that carry the generation, and runs a reconcile loop that marks feeders
    suspect, drains and replaces them, and stops anything labelled with the job that the
    roster doesn't name. A restarted leader with the same ``job_id`` re-adopts the
    feeders its predecessor left running.
    """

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
        self._attached = topology is not None
        self._lock = threading.RLock()
        self._commit_lock = threading.Lock()
        self._controls: dict[str, ControlClient] = {}
        self._members: dict[int, _Member] = {}
        self._launched: list[LaunchHandle] = []
        self._rosters: RosterStore | None = None
        self._generation = 0
        self._session = uuid.uuid4().hex
        self._producers = 1
        self._replacements = 0
        self._replacing: set[int] = set()
        self._failed = ""
        self._below_since: float | None = None
        self._stop = threading.Event()
        self._on_change: Callable[[Topology], None] | None = None
        self._rejoin: Callable[[FeederRef], None] | None = None
        self._reports: Reports | None = None
        self._workers: list[threading.Thread] = []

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
        store: str,
        pod_template: str | Mapping[str, object] | None = None,
        image: str | None = None,
        context: str | None = None,
        resources: Resources | None = None,
        job_id: str | None = None,
        policy: FaultPolicy | None = None,
        channels: Sequence[str] = ("tcp", "flight"),
        **launcher: object,
    ) -> Cluster:
        """Feeders as bare pods (``restartPolicy: Never``) in one kube context, or in this
        pod's cluster when ``context`` is None. ``pod_template``: a Pod manifest (file or
        mapping) carrying the image, node selector, tolerations, service account, volumes."""
        from kumo.pytorch.runtime.launchers.k8s import K8sLauncher

        return Cluster(
            K8sLauncher(image=image, context=context, pod_template=pod_template, **launcher),  # type: ignore[arg-type]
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
    def attached(topology: Topology, policy: FaultPolicy | None = None) -> Cluster:
        """Non-zero ranks: the leader's topology, with no launch, stop or replace rights."""
        return Cluster(None, replicas=topology.replicas, topology=topology, policy=policy)

    @property
    def kind(self) -> str:
        if self._attached:
            return "attached"
        return "endpoints" if self.launcher is None else type(self.launcher).__name__

    # -- lifecycle ---------------------------------------------------------------------
    @property
    def topology(self) -> Topology | None:
        """The current roster generation as ranks use it."""
        return self._topology

    def _seconds(self, value: str | None) -> float:
        return 0.0 if value is None else parse_duration(value)

    def start(
        self,
        producers: int,
        *,
        on_change: Callable[[Topology], None] | None = None,
        rejoin: Callable[[FeederRef], None] | None = None,
        reports: Reports | None = None,
    ) -> Topology:
        """Re-adopt or launch, wait for ready reports, write the roster, start reconciling.

        ``on_change`` gets every later roster generation (rank 0 publishes it to the
        ranks); ``rejoin`` brings a replacement feeder to the runtime's open tasks before
        it serves; ``reports`` reads what the ranks reported.
        """
        if self._topology is not None:
            return self._topology
        if self.launcher is None:
            controls = [ControlClient(url) for url in self._urls]
            reports_ = each(controls, lambda control: control.call("hello"))  # type: ignore[union-attr]
            self._topology = self._attach(reports_)
            return self._topology
        self._producers = producers
        self._on_change, self._rejoin, self._reports = on_change, rejoin, reports
        self._rosters = RosterStore(self._roster_backend(), self.job_id)
        previous = self._rosters.latest()
        found = {(h.labels.slot, h.labels.incarnation): h for h in self.launcher.find(self.job_id)}
        adopted = self._readopt(previous, found)
        keep = {(m.slot, m.incarnation) for m in adopted}
        orphans = [handle for key, handle in found.items() if key not in keep]
        if orphans:
            faults.record("stopped orphans", job=self.job_id, handles=[h.labels.name() for h in orphans])
            self.launcher.stop(orphans)
        self._generation = 0 if previous is None else previous.generation
        for member in adopted:
            self._members[member.slot] = member
        missing = [slot for slot in range(self.replicas) if slot not in self._members]
        for slot in missing:
            earlier = None if previous is None else previous.slot(slot)
            incarnation = 1 if earlier is None else earlier.incarnation + 1
            self._members[slot] = _Member(slot, incarnation, "launching")
        # Claim the next generation before touching any lease: a leader that lost the
        # conditional write must not have renewed feeders at a generation it doesn't own.
        self._commit("start", renew=False)
        for member in adopted:
            self._renew(member, self._generation)
            self._control_at(str(member.report["control"])).call("reset")
        if missing:
            ttl = self._seconds(self.policy.lease_grace)
            launching = [self._members[slot] for slot in missing]
            specs = [
                self._spec(FeederLabels(self.job_id, m.slot, m.incarnation), producers, ttl)
                for m in launching
            ]
            handles = list(self.launcher.launch(specs))
            self._launched.extend(handles)
            for member, handle in zip(launching, handles, strict=True):
                member.handle = handle
            for member, report in zip(launching, each(handles, self._wait_report), strict=True):  # type: ignore[arg-type]
                member.report = report
                member.ref = self._ref(member, report)
                member.state = "ready"
        topology = self._commit("ready")
        faults.record(
            "leader started", job=self.job_id, generation=self._generation,
            adopted=[m.slot for m in adopted], launched=missing,
        )
        threading.Thread(target=self._reconcile_loop, name="kumo-reconcile", daemon=True).start()
        return topology

    def _roster_backend(self) -> ArtifactStore:
        """The roster lives in the artifact store; one box without a store uses scratch."""
        if self._store is not None:
            return self._store
        return FileArtifactStore(Path(kumo.settings.scratch_dir()))

    def _readopt(self, previous: Roster | None, found: Mapping[tuple[int, int], LaunchHandle]) -> list[_Member]:
        """The previous leader's feeders that are still running and answer, by slot."""
        if previous is None or self.launcher is None:
            return []
        timeout = self._seconds(self.policy.rpc_timeout)
        adopted = []
        for record in previous.slots:
            handle = found.get((record.slot, record.incarnation))
            if handle is None or record.state not in ("ready", "suspect") or not record.report:
                continue
            try:
                report = self._control_at(str(record.report["control"])).call_within(timeout, "hello")
            except Exception:
                continue
            assert isinstance(report, Mapping)
            if (report.get("job_id"), report.get("slot"), report.get("incarnation")) != (
                self.job_id, record.slot, record.incarnation,
            ) or report.get("version") != __version__:
                continue
            member = _Member(record.slot, record.incarnation, "ready", handle, dict(report))
            member.ref = self._ref(member, report)
            adopted.append(member)
        return adopted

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

    def _wait_report(self, handle: LaunchHandle) -> dict[str, object]:
        path = self._report_path(handle.labels)
        timeout = float(getattr(self.launcher, "start_timeout", _START_TIMEOUT))
        interval = 0.05 if self._store is None else 1.0
        deadline = time.monotonic() + timeout
        alive = getattr(self.launcher, "alive", None)
        while (text := self._read_report(path)) is None:
            if self._stop.is_set():
                raise RuntimeError("the cluster was released while a feeder started")
            if time.monotonic() > deadline:
                raise TimeoutError(f"feeder {handle.labels.name()} did not report ready in {timeout:.0f}s")
            if alive is not None and not alive(handle):
                raise RuntimeError(f"feeder {handle.labels.name()} exited before reporting ready")
            time.sleep(interval)
        return json.loads(text)

    def _ref(self, member: _Member, report: Mapping[str, object]) -> FeederRef:
        if report["version"] != __version__:
            raise RuntimeError(
                f"feeder slot {member.slot} runs kumo-pytorch {report['version']}, this is {__version__}"
            )
        producers = tuple(
            ProducerRef(int(p["pid"]), str(p["control"]), dict(p["endpoints"]))  # type: ignore[index]
            for p in report["producers"]  # type: ignore[union-attr]
        )
        return FeederRef(
            id=f"g{member.slot}",
            control=str(report["control"]),
            host=str(report["host"]),
            group=member.slot,
            partition=0,
            owned=True,
            producers=producers,
            pid=int(report["pid"]),  # type: ignore[call-overload]
            incarnation=member.incarnation,
        )

    def _attach(self, reports: Sequence[Mapping[str, object]]) -> Topology:
        """Attached feeders: no launcher, no roster; they are never replaced or stopped."""
        feeders = []
        for slot, report in enumerate(reports):
            member = _Member(slot, 1, "ready", None, report)
            feeders.append(dataclasses.replace(self._ref(member, report), owned=False))
        return Topology(tuple(feeders), replicas=len(feeders), session=self._session)

    # -- the roster ---------------------------------------------------------------------
    def _build_topology(self) -> Topology:
        serving = sorted(
            (m.ref for m in self._members.values() if m.state in ("ready", "suspect") and m.ref),
            key=lambda ref: ref.slot,
        )
        return Topology(
            tuple(serving), replicas=self.replicas, session=self._session,
            generation=self._generation, failed=self._failed,
        )

    def _commit(self, why: str, *, renew: bool = True) -> Topology:
        """Write the next generation, renew serving leases at it, then tell the ranks.

        Leases first, ranks second: a feeder refuses a stream that carries a newer
        generation than its lease, so ranks must not see generation g before every
        serving feeder holds it.
        """
        assert self._rosters is not None
        with self._commit_lock:
            with self._lock:
                generation = self._generation + 1
                roster = Roster(
                    self.job_id, generation,
                    tuple(self._members[slot].record() for slot in sorted(self._members)),
                    self._failed,
                )
            if not self._rosters.write(roster):
                faults.record("superseded", job=self.job_id, generation=generation)
                self._stop.set()
                raise RuntimeError(
                    f"another leader wrote roster generation {generation} for job {self.job_id}"
                )
            with self._lock:
                self._generation = generation
                serving = [m for m in self._members.values() if m.state in ("ready", "suspect")]
            if renew:
                each(serving, lambda member: self._renew(member, generation))  # type: ignore[arg-type]
            with self._lock:
                topology = self._topology = self._build_topology()
            faults.record("roster", why=why, generation=generation, slots=[
                (m.slot, m.incarnation, m.state) for m in roster.slots
            ])
            if self._on_change is not None and why != "start":
                self._on_change(topology)
            return topology

    def _renew(self, member: _Member, generation: int) -> Mapping[str, object] | None:
        if not member.report:
            return None
        try:
            reply = self._control_at(str(member.report["control"])).call_within(
                self._seconds(self.policy.rpc_timeout), "renew_lease",
                ttl=self._seconds(self.policy.lease_grace), generation=generation,
            )
        except Exception:
            return None
        return reply if isinstance(reply, Mapping) else {"accepted": True}

    # -- reconcile ------------------------------------------------------------------------
    def _reconcile_loop(self) -> None:
        period = self._seconds(self.policy.heartbeat)
        ticks = 0
        while not self._stop.wait(period):
            try:
                self._reconcile(sweep=ticks % 5 == 0)
            except Exception:
                logger.exception("reconcile failed")
            ticks += 1

    def _reconcile(self, *, sweep: bool) -> None:
        assert self.launcher is not None
        now = time.monotonic()
        window = self._seconds(self.policy.suspect_window)
        with self._lock:
            members = [m for m in self._members.values() if m.state in ("ready", "suspect")]
            generation = self._generation
        reported = self._reports([(m.slot, m.incarnation) for m in members]) if self._reports else {}
        alive = getattr(self.launcher, "alive", None)
        for member in members:
            if alive is not None and member.handle is not None and not alive(member.handle):
                faults.record("exited", slot=member.slot, incarnation=member.incarnation)
                self._start_replace(member, "exited")
                continue
            reply = self._renew(member, generation)
            reasons = []
            if reply is None:
                reasons.append("missed heartbeat")
            elif not reply.get("accepted", True):
                faults.record("superseded", slot=member.slot, generation=generation)
                self._stop.set()
                return
            elif int(reply.get("producers_alive", self._producers)) < self._producers:  # type: ignore[call-overload]
                reasons.append("producer lost")
            ranks = reported.get((member.slot, member.incarnation), frozenset())
            fresh = ranks - member.reported
            member.reported = ranks
            if fresh:
                if 0 in ranks or len(ranks) >= 2 or reply is None:
                    reasons.append(f"reported by ranks {sorted(ranks)}")
                else:
                    # One rank can't reach a feeder the leader reaches: that rank's path.
                    faults.record("path fault", slot=member.slot, ranks=sorted(fresh))
            if reasons:
                self._strike(member, reasons, now, window)
            elif member.state == "suspect" and (not member.strikes or now - member.strikes[-1] > window):
                member.state = "ready"
                member.strikes.clear()
                faults.record("recovered", slot=member.slot, incarnation=member.incarnation)
        if sweep:
            self._sweep()
        self._check_minimum(now, window)

    def _strike(self, member: _Member, reasons: list[str], now: float, window: float) -> None:
        member.strikes = [t for t in member.strikes if now - t <= window] + [now]
        if member.state == "ready":
            member.state = "suspect"
            faults.record("suspect", slot=member.slot, incarnation=member.incarnation, reasons=reasons)
        if len(member.strikes) >= self.policy.strikes:
            self._start_replace(member, ", ".join(reasons))

    def _sweep(self) -> None:
        """Stop anything labelled with this job that the roster doesn't name: zombies, orphans."""
        assert self.launcher is not None
        with self._lock:
            current = {(m.slot, m.incarnation) for m in self._members.values() if m.state != "fenced"}
            busy = set(self._replacing)
        stray = [
            handle for handle in self.launcher.find(self.job_id)
            if (handle.labels.slot, handle.labels.incarnation) not in current
            and handle.labels.slot not in busy
            and not faults.flag(f"lose-stop.slot{handle.labels.slot}")
        ]
        if stray:
            faults.record("stopped strays", handles=[h.labels.name() for h in stray])
            self.launcher.stop(stray)

    def _check_minimum(self, now: float, window: float) -> None:
        with self._lock:
            serving = sum(1 for m in self._members.values() if m.state in ("ready", "suspect"))
        needed = self.policy.min_feeders or 1
        if serving >= needed:
            self._below_since = None
            return
        if self._below_since is None:
            self._below_since = now
        elif now - self._below_since > window and not self._failed:
            self._failed = f"fewer than {needed} feeders for longer than {self.policy.suspect_window}"
            faults.record("job failed", reason=self._failed)
            self._commit("failed")

    # -- replacement ----------------------------------------------------------------------
    def _start_replace(self, member: _Member, reason: str) -> None:
        with self._lock:
            if member.slot in self._replacing or self._members.get(member.slot) is not member:
                return
            self._replacing.add(member.slot)
            member.state = "draining"
        faults.record("draining", slot=member.slot, incarnation=member.incarnation, reason=reason)
        worker = threading.Thread(
            target=self._replace, args=(member, reason), name="kumo-replace", daemon=True
        )
        self._workers.append(worker)
        worker.start()

    def _replace(self, old: _Member, reason: str) -> None:
        """Fence the old incarnation (out of the roster, lease never renewed), launch the next."""
        assert self.launcher is not None
        started = time.monotonic()
        try:
            old.state = "fenced"
            self._commit("fence")
            faults.record("fenced", slot=old.slot, incarnation=old.incarnation, generation=self._generation)
            if old.handle is not None:
                if faults.flag(f"lose-stop.slot{old.slot}"):
                    faults.record("stop lost", slot=old.slot, incarnation=old.incarnation)
                else:
                    threading.Thread(target=self.launcher.stop, args=([old.handle],), daemon=True).start()
            incarnation = old.incarnation
            while not self._stop.is_set():
                if self._replacements >= self.policy.replacements:
                    faults.record("replacement budget spent", slot=old.slot)
                    return
                self._replacements += 1
                incarnation += 1
                member = _Member(old.slot, incarnation, "launching")
                with self._lock:
                    self._members[old.slot] = member
                ttl = self._seconds(self.policy.lease_grace)
                spec = self._spec(FeederLabels(self.job_id, old.slot, incarnation), self._producers, ttl)
                with self._lock:
                    if self._stop.is_set():
                        return
                    (handle,) = self.launcher.launch([spec])
                    self._launched.append(handle)
                member.handle = handle
                try:
                    member.report = self._wait_report(handle)
                    member.ref = self._ref(member, member.report)
                    if self._rejoin is not None:
                        self._rejoin(member.ref)
                except Exception as error:
                    faults.record("replacement failed", slot=old.slot, incarnation=incarnation, error=repr(error))
                    member.state = "fenced"
                    self.launcher.stop([handle])
                    continue
                member.state = "ready"
                self._commit("replaced")
                faults.record(
                    "replaced", slot=old.slot, incarnation=incarnation, reason=reason,
                    seconds=round(time.monotonic() - started, 3), generation=self._generation,
                )
                return
        except Exception:
            logger.exception("replacing feeder slot %d failed", old.slot)
        finally:
            with self._lock:
                self._replacing.discard(old.slot)

    # -- control --------------------------------------------------------------------------
    def _control_at(self, url: str) -> ControlClient:
        with self._lock:
            if url not in self._controls:
                self._controls[url] = ControlClient(url)
            return self._controls[url]

    def control(self, feeder: FeederRef) -> ControlClient:
        return self._control_at(feeder.control)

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

    def fetch_to(self, feeder: FeederRef, items: Sequence[Artifact]) -> Mapping[str, str]:
        """A replacement feeder's copies of artifacts already committed to the store."""
        if self.store is None:
            return {item.path: item.path for item in items}
        return {
            item.path: str(self.control(feeder).call("fetch", key=item.key, store=self.store))
            for item in items
        }

    def health(self) -> Mapping[str, object]:
        return {
            url: control.call("health") for url, control in list(self._controls.items())
        }

    def release(self) -> None:
        """Stop owned feeders (every incarnation ever launched); detach from attached ones."""
        with self._lock:
            self._stop.set()
        for worker in self._workers:
            worker.join(timeout=30)
        with self._lock:
            controls = list(self._controls.values())
            serving = [m for m in self._members.values() if m.state in ("ready", "suspect")]
            handles = [m.handle for m in self._members.values() if m.handle is not None]
        if self.launcher is not None:
            for member in serving:
                try:
                    self._control_at(str(member.report["control"])).call_within(
                        self._seconds(self.policy.rpc_timeout), "shutdown"
                    )
                except Exception:
                    pass
            launched = {h.id: h for h in [*self._launched, *handles]}
            self.launcher.stop(list(launched.values()))
        for control in controls:
            control.close()
        with self._lock:
            self._controls.clear()
            self._members.clear()
            self._launched.clear()

    def iter_feeders(self, topology: Topology) -> Iterator[tuple[FeederRef, ControlClient]]:
        for feeder in topology.feeders:
            yield feeder, self.control(feeder)

    def __repr__(self) -> str:
        return f"Cluster({self.kind}, replicas={self.replicas}, store={self.store!r}, job_id={self.job_id!r})"
