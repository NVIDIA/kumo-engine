# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Producers: open tasks through the pure open path and serve batch streams over channels.

A producer process holds a `ProducerHost` (its open tasks and a shared chunk cache) and
serves every channel its feeder was launched with. The stream protocol is the server
half of the delivery layer: batches go out only against credits, and under global
dealing each chunk is built once and shared by every rank's stream.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from kumo.pytorch.anchors import split_selection
from kumo.pytorch.dealing import ChunkBuilder, owner_rank
from kumo.pytorch.runtime import faults, wire
from kumo.pytorch.runtime.channels import Message, Pipe
from kumo.pytorch.runtime.shipping import TaskRecipe, open_recipe
from kumo.pytorch.task import Task

#: Built chunks a producer keeps for ranks that have not taken their share yet.
CHUNK_CACHE = int(os.environ.get("KUMO_CHUNK_CACHE", "64"))
#: How many of its own chunks a producer builds ahead of the furthest one asked for.
BUILD_AHEAD = int(os.environ.get("KUMO_BUILD_AHEAD", "2"))


@dataclass
class _Opened:
    task: Task
    close: Any
    fingerprints: Mapping[str, str]


class ProducerHost:
    """Tasks open in one producer, and the chunks built for them."""

    def __init__(self, cache_chunks: int = CHUNK_CACHE) -> None:
        self._tasks: dict[str, _Opened] = {}
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple, list[wire.Payload]] = OrderedDict()
        self._building: dict[tuple, threading.Event] = {}
        self._builders: dict[tuple, ChunkBuilder] = {}
        self._cache_chunks = cache_chunks
        self._task_locks: dict[str, threading.Lock] = {}
        self.built = 0
        self.generation = 0

    def task_lock(self, key: str) -> threading.Lock:
        """Builds of one task run one at a time: a DiskGraph source keeps per-call state."""
        with self._lock:
            return self._task_locks.setdefault(key, threading.Lock())

    def open_task(self, key: str, recipe: TaskRecipe) -> Mapping[str, str]:
        with self._lock:
            opened = self._tasks.get(key)
        if opened is not None:
            return opened.fingerprints
        task, close = open_recipe(recipe)
        opened = _Opened(task, close, dict(task.fingerprints))
        with self._lock:
            if key in self._tasks:
                close()
                return self._tasks[key].fingerprints
            self._tasks[key] = opened
        return opened.fingerprints

    def task(self, key: str) -> Task:
        with self._lock:
            opened = self._tasks.get(key)
        if opened is None:
            raise ValueError(f"this producer holds no task {key!r}; it was closed")
        return opened.task

    def close_task(self, key: str) -> None:
        with self._lock:
            opened = self._tasks.pop(key, None)
            for cached in [k for k in self._cache if k[0] == key]:
                del self._cache[cached]
            for cached in [k for k in self._builders if k[0] == key]:
                del self._builders[cached]
        if opened is not None:
            opened.close()

    def close_prefix(self, prefix: str) -> None:
        with self._lock:
            keys = [key for key in self._tasks if key.startswith(prefix)]
        for key in keys:
            self.close_task(key)

    def builder(self, key: str, arguments: Mapping[str, Any], chunk_anchors: int) -> ChunkBuilder:
        ident = (key, _freeze(arguments), chunk_anchors)
        with self._lock:
            builder = self._builders.get(ident)
        if builder is None:
            task = self.task(key)
            with self.task_lock(key):
                builder = self._new_builder(task, arguments, chunk_anchors)
            with self._lock:
                builder = self._builders.setdefault(ident, builder)
        return builder

    def _new_builder(
        self, task: Task, arguments: Mapping[str, Any], chunk_anchors: int
    ) -> ChunkBuilder:
        builder = task._chunk_builder(
                split_selection(arguments["split"]),  # type: ignore[arg-type]
                chunk_anchors=chunk_anchors,
                batch_size=arguments["batch_size"],  # type: ignore[arg-type]
                epoch=arguments["epoch"],  # type: ignore[arg-type]
                seed=arguments["seed"],  # type: ignore[arg-type]
                shuffle=arguments["shuffle"],  # type: ignore[arg-type]
                drop_last=_drop_last(task, arguments),
                output_format=arguments["output_format"],  # type: ignore[arg-type]
            )
        builder._positions()
        return builder

    def chunk(
        self, key: str, arguments: Mapping[str, Any], chunk_anchors: int, chunk: int
    ) -> list[wire.Payload]:
        """Chunk ``chunk``'s batches, built once however many streams ask for it."""
        ident = (key, _freeze(arguments), chunk_anchors, chunk)
        while True:
            with self._lock:
                cached = self._cache.get(ident)
                if cached is not None:
                    self._cache.move_to_end(ident)
                    return cached
                event = self._building.get(ident)
                if event is None:
                    event = self._building[ident] = threading.Event()
                    mine = True
                else:
                    mine = False
            if not mine:
                event.wait()
                continue
            try:
                builder = self.builder(key, arguments, chunk_anchors)
                with self.task_lock(key):
                    built = [wire.Payload(batch) for batch in builder.build(chunk)]
                with self._lock:
                    self.built += 1
                    self._cache[ident] = built
                    while len(self._cache) > self._cache_chunks:
                        self._cache.popitem(last=False)
                return built
            finally:
                with self._lock:
                    del self._building[ident]
                event.set()

    def padding(self, key: str, arguments: Mapping[str, Any], chunk_anchors: int) -> wire.Payload:
        builder = self.builder(key, arguments, chunk_anchors)
        with self.task_lock(key):
            return wire.Payload(builder.padding())

    def close(self) -> None:
        with self._lock:
            keys = list(self._tasks)
        for key in keys:
            self.close_task(key)


def _freeze(arguments: Mapping[str, Any]) -> tuple:
    """The pass's content key: a chunk is the same for every rank, so rank and W are left out."""
    return tuple(
        sorted(
            (key, repr(value))
            for key, value in arguments.items()
            if key not in {"rank", "world_size"}
        )
    )


def _drop_last(task: Task, arguments: Mapping[str, Any]) -> bool | None:
    drop_last = arguments.get("drop_last")
    if drop_last is None and task.inference:
        return False
    return drop_last  # type: ignore[return-value]


class _Credits:
    """Batches this stream may still send; the rank grants one per batch it takes."""

    def __init__(self) -> None:
        self._available = 0
        self._closed = False
        self._condition = threading.Condition()

    def grant(self, count: int) -> None:
        with self._condition:
            self._available += count
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def take(self) -> bool:
        with self._condition:
            while self._available == 0 and not self._closed:
                self._condition.wait()
            if self._closed:
                return False
            self._available -= 1
            return True


def serve_stream(host: ProducerHost, request: Mapping[str, Any], pipe: Pipe) -> None:
    """One (rank, producer) stream: its batches against credits, until done or closed."""

    if int(request.get("generation", 0)) > host.generation:
        pipe.send(wire.ERROR, {"reply": wire.error_reply(wire.FencedError(
            f"fenced: this feeder's lease is at roster generation {host.generation}, "
            f"the request carries {request['generation']}"
        ))})
        return
    credits = _Credits()
    wants: list[Mapping[str, Any] | None] = []
    wanted = threading.Condition()
    furthest = [-1]

    def read() -> None:
        while True:
            message: Message | None = pipe.recv()
            if message is None:
                break
            if message.kind == wire.CREDIT:
                credits.grant(int(message.header["count"]))
            elif message.kind == wire.WANT:
                with wanted:
                    wants.append(message.header)
                    furthest[0] = max(furthest[0], int(message.header["chunk"]))
                    wanted.notify_all()
        credits.close()
        with wanted:
            wants.append(None)
            wanted.notify_all()

    threading.Thread(target=read, name="stream-reader", daemon=True).start()
    try:
        if request["mode"] == "stripes":
            _serve_stripes(host, request, pipe, credits)
        else:
            _serve_deal(host, request, pipe, credits, wants, wanted, furthest)
    except BaseException as error:
        try:
            pipe.send(wire.ERROR, {"reply": wire.error_reply(error)})
        except Exception:
            pass


def _serve_stripes(
    host: ProducerHost, request: Mapping[str, Any], pipe: Pipe, credits: _Credits
) -> None:
    """Fixed-size batches: this producer's stripe of one rank's pass, from batch ``first``."""
    task = host.task(request["task"])
    first, step = int(request["first"]), int(request["step"])
    if faults.active("broken_resume") and int(request.get("start", 0)) > 0:
        first += step
    lock = host.task_lock(request["task"])
    batches = task.batches(**request["arguments"])._strided(first, step)
    while credits.take():
        try:
            with lock:
                batch = next(batches)
        except StopIteration:
            pipe.send(wire.DONE, {})
            return
        pipe.send(wire.BATCH, {}, wire.Payload(batch))


def _serve_deal(
    host: ProducerHost,
    request: Mapping[str, Any],
    pipe: Pipe,
    credits: _Credits,
    wants: list[Mapping[str, Any] | None],
    wanted: threading.Condition,
    furthest: list[int],
) -> None:
    """Global dealing: counts of this producer's chunks as they finish, shares on request."""
    key, arguments = request["task"], request["arguments"]
    rank, world = int(request["rank"]), int(request["world_size"])
    producers, index = int(request["producers"]), int(request["producer"])
    chunk_anchors, first_chunk = int(request["chunk_anchors"]), int(request["first_chunk"])
    chunks = host.builder(key, arguments, chunk_anchors).chunks
    stop = threading.Event()
    k_dependent = faults.active("k_dealing")

    def build_ahead() -> None:
        # The first chunk this producer owns at or after first_chunk.
        chunk = first_chunk + (index - first_chunk) % producers
        try:
            while chunk < chunks and not stop.is_set():
                with wanted:
                    while (
                        chunk > max(furthest[0], first_chunk) + BUILD_AHEAD * producers
                        and not stop.is_set()
                    ):
                        wanted.wait(timeout=0.5)
                if stop.is_set():
                    return
                built = host.chunk(key, arguments, chunk_anchors, chunk)
                if stop.is_set():
                    return
                pipe.send(wire.COUNT, {"chunk": chunk, "count": len(built)})
                chunk += producers
        except BaseException as error:
            if not stop.is_set():
                pipe.send(wire.ERROR, {"reply": wire.error_reply(error)})

    ahead = threading.Thread(target=build_ahead, name="build-ahead", daemon=True)
    ahead.start()
    try:
        position = 0
        while True:
            with wanted:
                while position >= len(wants):
                    wanted.wait()
                want = wants[position]
            position += 1
            if want is None:
                return
            chunk, offset, skip = int(want["chunk"]), int(want["offset"]), int(want["skip"])
            if faults.active("broken_resume") and skip > 0:
                skip += 1
            if chunk < 0:
                if not credits.take():
                    return
                pipe.send(wire.BATCH, {"chunk": chunk, "index": 0}, host.padding(key, arguments, chunk_anchors))
                pipe.send(wire.END, {"chunk": chunk, "count": 0})
                continue
            built = host.chunk(key, arguments, chunk_anchors, chunk)
            for j, payload in enumerate(built):
                shift = chunk % producers if k_dependent else 0
                if owner_rank(offset + j + shift, world) != rank:
                    continue
                if skip:
                    skip -= 1
                    continue
                if not credits.take():
                    return
                pipe.send(wire.BATCH, {"chunk": chunk, "index": j}, payload)
            pipe.send(wire.END, {"chunk": chunk, "count": len(built)})
    finally:
        stop.set()
        with wanted:
            wanted.notify_all()
        # The channel may free the stream once this returns; a send after that crashes (Flight).
        ahead.join()


# -- the producer process ----------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m kumo.pytorch.feeder.producers")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--advertise", default=None, help="address reported to ranks; default --host")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--channels", default="tcp")
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args(argv)

    import pyarrow as pa
    import pyarrow.flight as flight
    import torch

    import kumo.pytorch.engines  # noqa: F401  (registers the built-in engines)
    import kumo.settings
    from kumo.pytorch.runtime.channels import get_channel, here

    torch.set_num_threads(args.torch_threads)
    kumo.settings.configure(scratch_dir=args.data_root)
    host = ProducerHost()

    class Control(flight.FlightServerBase):
        def do_action(self, context, action):  # type: ignore[no-untyped-def]
            try:
                body = wire.loads(action.body.to_pybytes())
                assert isinstance(body, Mapping)
                if action.type == "open_task":
                    value: object = host.open_task(body["key"], body["recipe"])
                elif action.type == "close_task":
                    value = host.close_task(body["key"])
                elif action.type == "close_prefix":
                    value = host.close_prefix(body["prefix"])
                elif action.type == "count":
                    value = host.task(body["key"]).count(body["split"])
                elif action.type == "preview_task":
                    with host.task_lock(body["key"]):
                        value = host.task(body["key"]).preview(
                            body["requests"], seed=int(body.get("seed", 0))
                        )
                elif action.type == "request_batches":
                    with host.task_lock(body["key"]):
                        value = list(
                            host.task(body["key"]).request_batches(
                                body["requests"], **body["arguments"]
                            )
                        )
                elif action.type == "stats":
                    value = {"built": host.built, "pid": os.getpid()}
                elif action.type == "fence":
                    host.generation = max(host.generation, int(body["generation"]))
                    value = host.generation
                elif action.type == "ping":
                    value = os.getpid()
                else:
                    raise ValueError(f"unknown producer action {action.type!r}")
                reply = wire.Reply("ok", value)
            except BaseException as error:
                reply = wire.error_reply(error)
            yield flight.Result(pa.py_buffer(wire.dumps(reply)))

    control = Control(f"grpc+tcp://{args.host}:0")
    advertise = args.advertise or args.host
    endpoints: dict[str, str] = {}
    served = []
    for name in [name for name in args.channels.split(",") if name]:
        channel = get_channel(name)
        endpoint = channel.serve(lambda request, pipe: serve_stream(host, request, pipe), args.host)
        endpoints[name] = endpoint.replace(f"//{args.host}:", f"//{advertise}:", 1)
        served.append(channel)
    _watch_parent(args.parent_pid)
    print(
        wire.READY
        + " "
        + json.dumps(
            {
                "control": f"grpc+tcp://{advertise}:{control.port}",
                "pid": os.getpid(),
                "host": here(),
                "endpoints": endpoints,
            }
        ),
        flush=True,
    )
    sys.stdout = sys.stderr
    control.serve()


def _watch_parent(parent_pid: int, interval: float = 0.5) -> None:
    """Exit once the feeder that started this producer is gone."""

    def watch() -> None:
        while True:
            if os.getppid() != parent_pid:
                os._exit(0)
            time.sleep(interval)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


if __name__ == "__main__":
    main()
