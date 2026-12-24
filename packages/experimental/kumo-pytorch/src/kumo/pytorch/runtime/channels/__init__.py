# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Channels: what moves the bytes of one (rank, producer) stream, under the delivery layer.

A channel only carries messages in both directions. Credits, the ordered merge, dealing
and resume are the delivery layer's (`kumo.pytorch.runtime.delivery`), the same over
every channel. Channels are registered by name; a producer serves the ones its feeder
was launched with and reports one endpoint for each.
"""

from __future__ import annotations

import queue
import socket
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.runtime import wire

__all__ = [
    "Channel",
    "Connection",
    "Message",
    "Pipe",
    "PipeStats",
    "available_channels",
    "get_channel",
    "here",
    "register_channel",
]


def here() -> str:
    """This host, as feeders report theirs; same-host channels compare these."""
    return socket.gethostname()


@dataclass(frozen=True)
class Message:
    kind: int
    header: Mapping[str, Any]
    batch: Batch | None = None


@dataclass
class PipeStats:
    """What a receiving pipe measured: batches, payload bytes and time spent decoding."""

    batches: int = 0
    bytes: int = 0
    decode_seconds: float = 0.0

    def add(self, other: PipeStats) -> None:
        self.batches += other.batches
        self.bytes += other.bytes
        self.decode_seconds += other.decode_seconds


@dataclass
class Pipe:
    """One duplex stream session. Subclasses move frames; this class codes batches."""

    stats: PipeStats = field(default_factory=PipeStats)

    def __post_init__(self) -> None:
        self._send_lock = threading.Lock()

    # -- transport, per channel -------------------------------------------------------
    def _send_frame(self, kind: int, header: dict, body: wire.WireBuffer | None) -> None:
        raise NotImplementedError

    def _recv_frame(self) -> tuple[int, dict, Any] | None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    # -- payload coding; shared memory and in process override these ------------------
    def _encode(self, header: dict, payload: wire.Payload) -> tuple[dict, wire.WireBuffer | None]:
        return header, payload.data()

    def _decode(self, header: Mapping[str, Any], body: Any) -> tuple[Batch, int]:
        return wire.decode_batch(body), len(body)

    # -- what the delivery layer calls ------------------------------------------------
    def send(self, kind: int, header: Mapping[str, Any], payload: wire.Payload | None = None) -> None:
        body: wire.WireBuffer | None = None
        out = dict(header)
        if payload is not None:
            out, body = self._encode(out, payload)
        with self._send_lock:
            self._send_frame(kind, out, body)

    def recv(self) -> Message | None:
        """The next message, or None once the other side has closed."""
        received = self._recv_frame()
        if received is None:
            return None
        kind, header, body = received
        if kind != wire.BATCH:
            return Message(kind, header)
        start = time.perf_counter()
        batch, size = self._decode(header, body)
        self.stats.decode_seconds += time.perf_counter() - start
        self.stats.batches += 1
        self.stats.bytes += size
        return Message(kind, header, batch)


class Connection(Protocol):
    """One rank's connection to one producer endpoint; streams open on it."""

    def open(self, request: Mapping[str, Any]) -> Pipe: ...

    def open_task(self, key: str, recipe: object) -> None: ...

    def close(self) -> None: ...


Handler = Callable[[Mapping[str, Any], Pipe], None]


class Channel(Protocol):
    name: str

    def serve(self, handler: Handler, host: str) -> str:
        """Serve streams in a producer; returns the endpoint it reports."""
        ...

    def connect(self, endpoint: str) -> Connection: ...

    def reachable(self, feeder_host: str, host: str) -> bool: ...

    def stop(self) -> None: ...


class QueuePipe(Pipe):
    """Two in-memory queues; frames pass by reference."""

    def __init__(self, inbox: queue.Queue, outbox: queue.Queue) -> None:
        super().__init__()
        self._inbox = inbox
        self._outbox = outbox

    def _send_frame(self, kind: int, header: dict, body: Any) -> None:
        self._outbox.put((kind, header, body))

    def _recv_frame(self) -> tuple[int, dict, Any] | None:
        return self._inbox.get()

    def close(self) -> None:
        self._outbox.put(None)


_REGISTRY: dict[str, Callable[[], Channel]] = {}


def register_channel(name: str, factory: Callable[[], Channel]) -> None:
    """Register a channel by name (the entry-point group ``kumo.pytorch.channels`` later)."""
    _REGISTRY[name] = factory


def get_channel(name: str) -> Channel:
    _load_builtin()
    try:
        return _REGISTRY[name]()
    except KeyError:
        raise ValueError(f"unknown channel {name!r}; known: {sorted(_REGISTRY)}") from None


def available_channels() -> tuple[str, ...]:
    _load_builtin()
    return tuple(_REGISTRY)


def _load_builtin() -> None:
    if _REGISTRY:
        return
    from kumo.pytorch.runtime.channels import flight, grpc, inprocess, shm, tcp

    register_channel("inprocess", inprocess.InProcessChannel)
    register_channel("shm", shm.SharedMemoryChannel)
    register_channel("tcp", tcp.SocketChannel)
    register_channel("grpc", grpc.GrpcChannel)
    register_channel("flight", flight.FlightChannel)
