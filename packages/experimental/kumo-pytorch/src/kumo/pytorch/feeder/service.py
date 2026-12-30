# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The feeder service: control and task faces over Flight, and P producer processes.

Control: ``hello``, ``renew_lease``, ``reset``, ``publish``, ``fetch``, ``usage``,
``shutdown``. Task: ``open_plan`` and ``materialize`` (the owner, called by rank 0),
``open_task`` (every feeder: forwarded to its producers through the pure open path), ``count``, ``close_*``.
The data face is the producers' channels. Every task call carries the runtime's session.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil
import pyarrow as pa
import pyarrow.flight as flight

import kumo.pytorch.engines  # noqa: F401  (registers the built-in engines)
from kumo.pytorch.__about__ import __version__
from kumo.pytorch.column_stats import LATEST_ANCHOR
from kumo.pytorch.preparation import Plan, prepare
from kumo.pytorch.runtime import wire
from kumo.pytorch.runtime.channels import here
from kumo.pytorch.runtime.control import ControlClient, each
from kumo.pytorch.runtime.shipping import (
    EngineSpec,
    TaskRecipe,
    index_key,
    open_dataset,
    open_engine,
    restore_state,
    ship_state,
)
from kumo.pytorch.runtime.store import ArtifactStore, open_store
from kumo.pytorch.spec import DataLoaderSpec
from kumo.pytorch.task import Task


def _fence(client: ControlClient, generation: int) -> None:
    try:
        client.call_within(2.0, "fence", generation=generation)
    except Exception:
        pass  # a dead producer: health reports it, the leader decides


@dataclass
class _Session:
    plans: dict[str, tuple[Plan, EngineSpec]] = field(default_factory=dict)
    tasks: dict[str, Task] = field(default_factory=dict)


class _Usage:
    """CPU seconds and resident memory of this feeder and its producers; the peak is sampled."""

    def __init__(self, interval: float = 0.5) -> None:
        self._process = psutil.Process()
        self._interval = interval
        self._peak_rss = 0
        self._lock = threading.Lock()
        threading.Thread(target=self._watch, name="usage", daemon=True).start()

    def _tree(self) -> tuple[float, int]:
        cpu, rss = 0.0, 0
        for process in [self._process, *self._process.children(recursive=True)]:
            try:
                times = process.cpu_times()
                cpu += times.user + times.system
                rss += process.memory_info().rss
            except psutil.Error:
                continue
        return cpu, rss

    def _watch(self) -> None:
        while True:
            _, rss = self._tree()
            with self._lock:
                self._peak_rss = max(self._peak_rss, rss)
            time.sleep(self._interval)

    def sample(self) -> dict[str, float | int]:
        cpu, rss = self._tree()
        host = psutil.cpu_times()
        with self._lock:
            self._peak_rss = max(self._peak_rss, rss)
            peak = self._peak_rss
        return {
            "time": time.time(),
            "cpu_seconds": cpu,
            "rss_bytes": rss,
            "peak_rss_bytes": peak,
            "host_cpus": psutil.cpu_count() or 0,
            "host_busy_seconds": host.user + host.system + host.nice + getattr(host, "irq", 0.0)
            + getattr(host, "softirq", 0.0),
            "host_memory_bytes": psutil.virtual_memory().total,
        }


@dataclass(frozen=True)
class Materialized:
    """What the owner returns from ``materialize``: state, identity and its artifacts."""

    task_id: str
    recipe: TaskRecipe
    fingerprints: Mapping[str, str]
    splits: tuple[str, ...]
    artifacts: Mapping[str, str]  # "index" / "anchors" -> path on the owner


class FeederService(flight.FlightServerBase):
    def __init__(
        self,
        location: str,
        *,
        host: str,
        advertise: str,
        data_root: str,
        labels: Mapping[str, object],
        lease_ttl: float,
        store: str | None = None,
    ) -> None:
        super().__init__(location)
        self._host = host
        self._advertise = advertise
        self._store_uri = store
        self._store: ArtifactStore | None = open_store(store)
        self._data_root = data_root
        self._labels = dict(labels)
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()
        self._producers: list[dict[str, Any]] = []
        self._processes: list[subprocess.Popen[str]] = []
        self._clients: list[ControlClient] = []
        self._lease_ttl = lease_ttl
        self._renewed = time.monotonic()
        self._usage = _Usage()
        self._calls: dict[str, int] = {}
        self._call_seconds: dict[str, float] = {}
        self._generation = 0
        self._actions: dict[str, Callable[[Mapping[str, Any]], object]] = {
            "hello": self._hello,
            "health": self._health,
            "renew_lease": self._renew_lease,
            "reset": self._reset,
            "check": self._check,
            "open_plan": self._open_plan,
            "close_plan": self._close_plan,
            "preview_plan": self._preview_plan,
            "materialize": self._materialize,
            "open_task": self._open_task,
            "count": self._count,
            "preview_task": self._preview_task,
            "request_batches": self._request_batches,
            "publish": self._publish,
            "fetch": self._fetch,
            "stage_input": self._stage_input,
            "close_task": self._close_task,
            "close_session": self._close_session,
            "producer_stats": self._producer_stats,
            "usage": lambda body: self._usage.sample(),
            "shutdown": self._shutdown,
        }

    # -- start -------------------------------------------------------------------------
    def start_producers(self, count: int, channels: Sequence[str], torch_threads: int) -> None:
        def launch(_: object) -> tuple[subprocess.Popen[str], dict[str, Any]]:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "kumo.pytorch.feeder.producers",
                    "--host",
                    self._host,
                    "--advertise",
                    self._advertise,
                    "--data-root",
                    self._data_root,
                    "--channels",
                    ",".join(channels),
                    "--parent-pid",
                    str(os.getpid()),
                    "--torch-threads",
                    str(torch_threads),
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
            assert process.stdout is not None
            line = process.stdout.readline().strip()
            if not line.startswith(wire.READY + " "):
                process.kill()
                raise RuntimeError(f"a producer did not start: {line!r}")
            return process, json.loads(line.split(" ", 1)[1])

        started = each(list(range(count)), launch)
        for process, info in started:
            self._processes.append(process)
            self._producers.append(info)
            self._clients.append(ControlClient(info["control"]))

    def report(self, path: str | None) -> dict[str, Any]:
        """Tell the cluster where this feeder listens; a launcher never discovers ports.

        With a store, the report goes there (``path`` is relative to it): the one place
        both the feeder and rank 0 can reach. Without one, ``path`` is a local file.
        """
        ready = {
            **self._labels,
            "generation": self._generation,
            "control": f"grpc+tcp://{self._advertise}:{self.port}",
            "host": here(),
            "pid": os.getpid(),
            "version": __version__,
            "producers": self._producers,
        }
        if path and self._store is not None:
            self._store.put_text(path, json.dumps(ready))
        elif path:
            temporary = f"{path}.{os.getpid()}.tmp"
            Path(temporary).write_text(json.dumps(ready))
            os.replace(temporary, path)
        return ready

    def watch_lease(self) -> None:
        """Exit, with the producers, once nobody has renewed the lease for ``lease_ttl``."""
        if self._lease_ttl <= 0:
            return

        def watch() -> None:
            while True:
                time.sleep(min(1.0, self._lease_ttl / 4))
                if time.monotonic() - self._renewed > self._lease_ttl:
                    self._stop_producers()
                    os._exit(3)

        threading.Thread(target=watch, name="lease", daemon=True).start()

    # -- flight -----------------------------------------------------------------------
    def do_action(
        self, context: flight.ServerCallContext, action: flight.Action
    ) -> Any:
        try:
            body = wire.loads(action.body.to_pybytes())
            assert isinstance(body, Mapping)
            started = time.monotonic()
            reply = wire.Reply("ok", self._actions[action.type](body))
            with self._lock:
                self._calls[action.type] = self._calls.get(action.type, 0) + 1
                self._call_seconds[action.type] = (
                    self._call_seconds.get(action.type, 0.0) + time.monotonic() - started
                )
        except BaseException as error:
            reply = wire.error_reply(error)
        yield flight.Result(pa.py_buffer(wire.dumps(reply)))

    def _session(self, body: Mapping[str, Any]) -> _Session:
        with self._lock:
            return self._sessions.setdefault(str(body["session"]), _Session())

    # -- control face -----------------------------------------------------------------
    def _hello(self, body: Mapping[str, Any]) -> dict[str, Any]:
        return self.report(None)

    def _health(self, body: Mapping[str, Any]) -> dict[str, Any]:
        alive = [process.poll() is None for process in self._processes]
        with self._lock:
            sessions = list(self._sessions.values())
            calls, seconds = dict(self._calls), dict(self._call_seconds)
        return {
            "producers_alive": sum(alive),
            "sessions": len(sessions),
            "open_plans": sum(len(session.plans) for session in sessions),
            "open_tasks": sum(len(session.tasks) for session in sessions),
            "calls": calls,
            "call_seconds": seconds,
        }

    def _renew_lease(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Renew at the leader's roster generation; a lease from an older generation is refused.

        A newer generation goes to the producers first, so a rank holding it is served.
        """
        generation = int(body.get("generation", 0))
        alive = sum(process.poll() is None for process in self._processes)
        if generation < self._generation:
            return {"accepted": False, "generation": self._generation, "producers_alive": alive}
        if generation > self._generation:
            each(self._clients, lambda client: _fence(client, generation))  # type: ignore[arg-type]
            self._generation = generation
        self._renewed = time.monotonic()
        return {"accepted": True, "generation": generation, "producers_alive": alive}

    def _reset(self, body: Mapping[str, Any]) -> None:
        """Drop every session: a re-adopting leader's predecessor never closed its own."""
        with self._lock:
            sessions = list(self._sessions)
        for session in sessions:
            self._close_session({"session": session})

    def _store_for(self, body: Mapping[str, Any]) -> ArtifactStore:
        uri = body.get("store") or self._store_uri
        store = open_store(None if uri is None else str(uri))
        if store is None:
            raise ValueError("this feeder was started without an artifact store")
        return store

    def _publish(self, body: Mapping[str, Any]) -> str:
        return self._store_for(body).publish(str(body["path"]), str(body["key"])).digest

    def _fetch(self, body: Mapping[str, Any]) -> str:
        local = Path(self._data_root) / "replicas" / str(body["key"])
        return self._store_for(body).fetch(str(body["key"]), str(local))

    def _stage_input(self, body: Mapping[str, Any]) -> str:
        """Write files rank 0 sent inline (its local anchors); returns their path here."""
        root = Path(self._data_root) / "inputs" / str(body["name"])
        files: Mapping[str, bytes] = body["files"]
        if not root.exists():
            staging = root.with_name(f".{root.name}.{uuid.uuid4().hex[:8]}")
            staging.mkdir(parents=True)
            for name, data in files.items():
                (staging / Path(name).name).write_bytes(data)
            os.replace(staging, root)
        return str(root / next(iter(files))) if body.get("single") else str(root)

    def _local_engine(self, spec: EngineSpec) -> EngineSpec:
        """An index outside this feeder's data root comes from the store, keyed by build ID.

        Outside covers both "not on this host" and "visible, but under another Kumo root",
        which DiskGraph refuses to open (F5). If this feeder already holds that build ID
        under its own ``data_root`` (``indexes/<id>`` or ``replicas/index-<id>``), reuse it
        even when the trainer rank passed a non-existent or foreign snapshot path (F6).
        """
        if spec.snapshot is None:
            return spec
        data_root = Path(self._data_root).resolve()
        snapshot_path = Path(spec.snapshot)
        if snapshot_path.exists() and snapshot_path.resolve().is_relative_to(data_root):
            return spec.at(str(snapshot_path.resolve()))
        build_id = spec.snapshot.rstrip("/").rsplit("/", 1)[-1]
        for candidate in (
            data_root / "indexes" / build_id,
            data_root / "replicas" / index_key(spec.snapshot),
        ):
            if (candidate / "diskgraph_config.json").is_file():
                return spec.at(str(candidate))
        if self._store is None:
            if not snapshot_path.resolve().is_relative_to(data_root):
                raise ValueError(
                    f"feeder does not hold snapshot build {build_id!r} under {data_root} "
                    "and has no artifact store configured"
                )
            return spec
        return spec.at(self._fetch({"key": index_key(spec.snapshot)}))

    def _producer_stats(self, body: Mapping[str, Any]) -> list[object]:
        return each(self._clients, lambda client: client.call("stats"))  # type: ignore[union-attr]

    def _shutdown(self, body: Mapping[str, Any]) -> None:
        def stop() -> None:
            time.sleep(0.1)
            self._stop_producers()
            os._exit(0)

        threading.Thread(target=stop, daemon=True).start()

    def _stop_producers(self) -> None:
        for process in self._processes:
            if process.poll() is None:
                process.terminate()
        for process in self._processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()

    # -- task face --------------------------------------------------------------------
    def _check(self, body: Mapping[str, Any]) -> tuple[Any, ...]:
        from kumo.pytorch.preparation import _check as check_local
        from kumo.pytorch.runtime.runtime import Runtime
        from kumo.pytorch.spec import ValidationIssue

        contract = body["contract"]
        assert isinstance(contract, DataLoaderSpec)
        spec = body["engine"]
        assert isinstance(spec, EngineSpec)
        try:
            spec = self._local_engine(spec)
            engine = open_engine(spec)
        except (ValueError, OSError) as error:
            return (ValidationIssue("schema", str(error)),)
        with Runtime.local():
            _, issues = check_local(
                contract,
                open_dataset(body["dataset"]),
                engine,
                anchors=body.get("anchors"),
                inference=bool(body["inference"]),
            )
        return issues

    def _open_plan(self, body: Mapping[str, Any]) -> dict[str, Any]:
        from kumo.pytorch.runtime.runtime import Runtime

        contract = body["contract"]
        assert isinstance(contract, DataLoaderSpec)
        spec = body["engine"]
        assert isinstance(spec, EngineSpec)
        key = None if spec.snapshot is None else index_key(spec.snapshot)
        spec = self._local_engine(spec)
        engine = open_engine(spec)
        with Runtime.local():
            plan = prepare(
                contract,
                open_dataset(body["dataset"]),
                engine,
                inference=bool(body["inference"]),
            )
        if body["dataset"] is not None and plan.contract.fingerprint != contract.fingerprint:
            plan.close()
            raise ValueError("the feeder resolved the contract differently from the driver")
        plan_id = uuid.uuid4().hex
        self._session(body).plans[plan_id] = (plan, spec)
        index = str(Path(engine.index).resolve())  # type: ignore[attr-defined]
        return {
            "plan": plan_id,
            "index": index,
            "key": key or index_key(index),
            "contract": plan.contract,
            "dataset_fingerprint": plan._dataset_fingerprint,
        }

    def _materialize(self, body: Mapping[str, Any]) -> Materialized:
        session = self._session(body)
        plan, spec = session.plans[str(body["plan"])]
        anchors = body["anchors"]
        shipped = body["fitted"]
        cutoff = body.get("encoder_cutoff", wire.LATEST)
        task = plan.materialize(
            anchors,
            fit_split=body["fit_split"],
            fitted=None if shipped is None else restore_state(plan.contract, shipped),
            inference=bool(body["inference"]),
            encoder_cutoff=LATEST_ANCHOR if cutoff == wire.LATEST else cutoff,
        )
        task_id = uuid.uuid4().hex
        session.tasks[task_id] = task
        index = str(Path(plan.engine.index).resolve())  # type: ignore[attr-defined]
        # Main's materialization folds enriched anchors into the task's own stage index
        # and keeps no Parquet of them, so producers re-derive values from the shipped
        # anchors with the owner's fitted state (proto/FINDINGS.md, F7).
        artifacts = {"index": index}
        recipe = TaskRecipe(
            contract=plan.contract,
            engine=spec.at(index),
            anchors=anchors,
            state=ship_state(task.fitted_state),
            inference=task.inference,
            plan_inference=plan.inference,
        )
        return Materialized(
            task_id=task_id,
            recipe=recipe,
            fingerprints=dict(task.fingerprints),
            splits=tuple(task._anchors.splits()),
            artifacts=artifacts,
        )

    def _open_task(self, body: Mapping[str, Any]) -> dict[str, str]:
        key = f"{body['session']}/{body['key']}"
        recipe = body["recipe"]
        found = each(
            self._clients,
            lambda client: client.call("open_task", key=key, recipe=recipe),  # type: ignore[union-attr]
        )
        first = dict(found[0])  # type: ignore[call-overload]
        for other in found[1:]:
            if dict(other) != first:  # type: ignore[call-overload]
                raise RuntimeError(f"producers opened different tasks: {first} vs {dict(other)}")  # type: ignore[call-overload]
        return first

    def _close_plan(self, body: Mapping[str, Any]) -> None:
        session = self._session(body)
        entry = session.plans.pop(str(body["plan"]), None)
        if entry is not None:
            entry[0].close()
            for task_id in [k for k, task in session.tasks.items() if not task._finalizer.alive]:
                session.tasks.pop(task_id, None)

    def _preview_plan(self, body: Mapping[str, Any]) -> Any:
        from kumo.pytorch.anchors import ALL_ANCHORS
        from kumo.pytorch.runtime.runtime import Runtime

        session = self._session(body)
        plan, _ = session.plans[str(body["plan"])]
        requests = tuple(body["requests"])
        seed = int(body.get("seed", 0))
        with Runtime.local():
            task = plan.materialize(requests, fit_split=ALL_ANCHORS)
            try:
                return task.preview(requests, seed=seed)
            finally:
                task.close()

    def _count(self, body: Mapping[str, Any]) -> int:
        value = self._clients[0].call(
            "count", key=f"{body['session']}/{body['key']}", split=body["split"]
        )
        assert isinstance(value, int)
        return value

    def _preview_task(self, body: Mapping[str, Any]) -> Any:
        return self._clients[0].call(
            "preview_task",
            key=f"{body['session']}/{body['key']}",
            requests=body["requests"],
            seed=int(body.get("seed", 0)),
        )

    def _request_batches(self, body: Mapping[str, Any]) -> Any:
        return self._clients[0].call(
            "request_batches",
            key=f"{body['session']}/{body['key']}",
            requests=body["requests"],
            arguments=body["arguments"],
        )

    def _close_task(self, body: Mapping[str, Any]) -> None:
        key = f"{body['session']}/{body['key']}"
        each(self._clients, lambda client: client.call("close_task", key=key))  # type: ignore[union-attr]

    def _close_session(self, body: Mapping[str, Any]) -> None:
        with self._lock:
            session = self._sessions.pop(str(body["session"]), None)
        if session is not None:
            for task in session.tasks.values():
                task.close()
            for plan, _ in session.plans.values():
                plan.close()
        prefix = f"{body['session']}/"
        each(self._clients, lambda client: client.call("close_prefix", prefix=prefix))  # type: ignore[union-attr]
