# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The feeder: runs the ordinary local prepare, materialize and batches, and streams them."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import uuid
from types import SimpleNamespace
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field

import pyarrow as pa
import pyarrow.flight as flight

import kumo.settings

import kumo.pytorch.engines  # noqa: F401  (registers the built-in engines)
from kumo.pytorch.anchors import AnchorTable
from kumo.pytorch.artifact import FittedState
from kumo.pytorch.assembly import restore_fitted_state
from kumo.pytorch.column_stats import LATEST_ANCHOR
from kumo.pytorch.dataset import Dataset, Parquet
from kumo.pytorch.engine import engine_from_name
from kumo.pytorch.engines.distributed import wire
from kumo.pytorch.preparation import Plan, prepare
from kumo.pytorch.spec import DataLoaderSpec
from kumo.pytorch.task import Task


@dataclass(frozen=True)
class ShippedState:
    """Fitted state as data: the written values, length summary and fit record."""

    values: Mapping[str, object]
    fit: Mapping[str, object]
    has_targets: bool
    input_fingerprint: str
    contract_fingerprint: str


@dataclass(frozen=True)
class HostedTaskInfo:
    """What the driver needs to rebuild a hosted task: its state and identity."""

    task_id: str
    state: ShippedState
    fingerprints: Mapping[str, str]
    inference: bool
    splits: tuple[str, ...]


@dataclass(frozen=True)
class Producer:
    """One producer process of a feeder: the port it serves on and its process ID."""

    port: int
    pid: int


@dataclass
class _Session:
    plans: dict[str, Plan] = field(default_factory=dict)
    tasks: dict[str, Task] = field(default_factory=dict)


def ship_state(state: FittedState) -> ShippedState:
    return ShippedState(
        values=state.to_dict(),
        fit=dict(state._fit),
        has_targets=state.has_targets,
        input_fingerprint=state.input_fingerprint,
        contract_fingerprint=state.contract_fingerprint,
    )


def restore_state(contract: DataLoaderSpec, shipped: ShippedState) -> FittedState:
    input_state, target_encoders, _, _ = restore_fitted_state(contract, shipped.values)
    return FittedState(
        input_fingerprint=shipped.input_fingerprint,
        contract_fingerprint=shipped.contract_fingerprint,
        _input_state=input_state,
        _target_encoders=target_encoders if shipped.has_targets else None,
        _serialized=shipped.values,
        _fit=shipped.fit,  # type: ignore[arg-type]
    )


def _dataset(tables: Mapping[str, Mapping[str, object]]) -> Dataset:
    return Dataset(
        {
            name: Parquet(path=str(source["path"]), columns=dict(source["columns"]))  # type: ignore[arg-type]
            for name, source in tables.items()
        }
    )


def open_engine(
    spec: wire.EngineSpec, dataset: Mapping[str, Mapping[str, object]] | None
) -> tuple[object, Dataset | None]:
    """The engine a spec describes, and the dataset to prepare with (none for a snapshot)."""

    if spec.snapshot is not None:
        from kumo.pytorch.engines.diskgraph import DiskGraphEngine

        engine = DiskGraphEngine.from_snapshot(
            SimpleNamespace(index_path=spec.snapshot, id=None), **spec.config  # type: ignore[arg-type]
        )
        return engine, None
    return engine_from_name(spec.name, **spec.config), (
        None if dataset is None else _dataset(dataset)
    )


def launch_feeder(host: str, parent_pid: int) -> tuple[subprocess.Popen[str], str]:
    """Start ``python -m kumo.pytorch.feeder`` on ``host``; return it and the URL it serves."""

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "kumo.pytorch.feeder",
            "--listen",
            f"{host}:0",
            "--parent-pid",
            str(parent_pid),
            "--data-root",
            str(kumo.settings.scratch_dir()),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    line = process.stdout.readline().strip()
    prefix = wire.LISTENING + " "
    if not line.startswith(prefix):
        process.kill()
        raise RuntimeError(f"the feeder did not start (exit code {process.poll()}): {line!r}")
    return process, line[len(prefix) :]


def stop_processes(processes: list[subprocess.Popen[str]]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class FeederServer(flight.FlightServerBase):
    """Serves control actions and one batch stream per ``do_get``.

    A feeder is also its own first producer; ``hello`` with ``producers=K`` starts
    K - 1 more producer processes on the same host, each an independent server.
    """

    def __init__(self, location: str, host: str) -> None:
        super().__init__(location)
        self._host = host
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()
        self._producers: list[Producer] = []
        self._children: list[subprocess.Popen[str]] = []
        self._actions: dict[str, Callable[[Mapping[str, object]], object]] = {
            "hello": self._hello,
            "open_plan": self._open_plan,
            "materialize": self._materialize,
            "count": self._count,
            "close_task": self._close_task,
            "close_plan": self._close_plan,
            "open_task": self._open_task,
            "close_session": self._close_session,
            "shutdown": self._shutdown,
        }

    def do_action(
        self, context: flight.ServerCallContext, action: flight.Action
    ) -> Iterator[flight.Result]:
        try:
            body = wire.loads(action.body.to_pybytes())
            assert isinstance(body, Mapping)
            payload = wire.dumps(wire.Reply("ok", self._actions[action.type](body)))
        except BaseException as error:
            payload = wire.error_reply(error)
        yield flight.Result(pa.py_buffer(payload))

    def do_get(
        self, context: flight.ServerCallContext, ticket: flight.Ticket
    ) -> flight.GeneratorStream:
        request = wire.loads(ticket.ticket)
        assert isinstance(request, Mapping)
        return flight.GeneratorStream(wire.STREAM_SCHEMA, self._stream(request))

    def _stream(self, request: Mapping[str, object]) -> Iterator[pa.RecordBatch]:
        try:
            task = self._task(request)
            arguments = request["arguments"]
            assert isinstance(arguments, Mapping)
            first, step = request["first"], request["step"]
            assert isinstance(first, int) and isinstance(step, int)
            for batch in task.batches(**arguments)._strided(first, step):
                yield wire.record(wire.BATCH, wire.encode_batch(batch))
        except BaseException as error:
            yield wire.record(wire.ERROR, wire.error_reply(error))

    def _session(self, body: Mapping[str, object]) -> _Session:
        with self._lock:
            return self._sessions.setdefault(str(body["session"]), _Session())

    def _task(self, body: Mapping[str, object]) -> Task:
        task = self._session(body).tasks.get(str(body["task"]))
        if task is None:
            raise ValueError(f"the feeder holds no task {body['task']!r}; it was closed")
        return task

    def _hello(self, body: Mapping[str, object]) -> tuple[Producer, ...]:
        wanted = body.get("producers", 1)
        assert isinstance(wanted, int) and wanted >= 1
        with self._lock:
            if not self._producers:
                self._producers.append(Producer(self.port, os.getpid()))
            while len(self._producers) < wanted:
                process, url = launch_feeder(self._host, os.getpid())
                self._children.append(process)
                self._producers.append(Producer(int(url.rsplit(":", 1)[1]), process.pid))
            return tuple(self._producers[:wanted])

    def _open_plan(self, body: Mapping[str, object]) -> str:
        contract = body["contract"]
        assert isinstance(contract, DataLoaderSpec)
        spec = body["engine"]
        assert isinstance(spec, wire.EngineSpec)
        engine, dataset = open_engine(spec, body["dataset"])  # type: ignore[arg-type]
        plan = prepare(contract, dataset, engine, inference=bool(body["inference"]))
        if plan.contract.fingerprint != contract.fingerprint:
            plan.close()
            raise ValueError("the feeder resolved the contract differently from the driver")
        plan_id = uuid.uuid4().hex
        self._session(body).plans[plan_id] = plan
        return plan_id

    def _materialize(self, body: Mapping[str, object]) -> HostedTaskInfo:
        session = self._session(body)
        plan = session.plans[str(body["plan"])]
        anchors = body["anchors"]
        assert isinstance(anchors, AnchorTable | tuple)
        shipped = body["fitted"]
        fitted = (
            None if shipped is None else restore_state(plan.contract, shipped)  # type: ignore[arg-type]
        )
        task = plan.materialize(
            anchors,  # type: ignore[arg-type]
            fit_split=body["fit_split"],  # type: ignore[arg-type]
            fitted=fitted,
            inference=bool(body["inference"]),
            encoder_cutoff=(
                LATEST_ANCHOR
                if body.get("encoder_cutoff", wire.LATEST) == wire.LATEST
                else body["encoder_cutoff"]
            ),
        )
        task_id = uuid.uuid4().hex
        session.tasks[task_id] = task
        return HostedTaskInfo(
            task_id=task_id,
            state=ship_state(task.fitted_state),
            fingerprints=dict(task.fingerprints),
            inference=task.inference,
            splits=tuple(task._anchors.splits()),
        )

    def _open_task(self, body: Mapping[str, object]) -> HostedTaskInfo:
        """A replica's task, opened from the owner's fitted state and anchors; it never refits."""
        if body["fitted"] is None or body["fit_split"] is not None:
            raise ValueError("open_task takes the owner's fitted state and no fit_split")
        return self._materialize(body)

    def _count(self, body: Mapping[str, object]) -> int:
        return self._task(body).count(body["split"])  # type: ignore[arg-type]

    def _close_task(self, body: Mapping[str, object]) -> None:
        task = self._session(body).tasks.pop(str(body["task"]), None)
        if task is not None:
            task.close()

    def _close_plan(self, body: Mapping[str, object]) -> None:
        plan = self._session(body).plans.pop(str(body["plan"]), None)
        if plan is not None:
            plan.close()

    def _close_session(self, body: Mapping[str, object]) -> None:
        with self._lock:
            session = self._sessions.pop(str(body["session"]), None)
        if session is None:
            return
        for task in session.tasks.values():
            task.close()
        for plan in session.plans.values():
            plan.close()

    def _shutdown(self, body: Mapping[str, object]) -> None:
        stop_processes(self._children)
        threading.Thread(target=self.shutdown, daemon=True).start()


def watch_parent(parent_pid: int, interval: float = 0.5) -> None:
    """Exit the process once ``parent_pid`` is gone, so a killed driver leaves no feeder."""

    def watch() -> None:
        while True:
            if os.getppid() != parent_pid:
                os._exit(0)
            time.sleep(interval)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()
