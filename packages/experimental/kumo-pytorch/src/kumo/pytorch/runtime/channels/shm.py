# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared memory: batch bytes go into a shared segment; a Unix socket carries only its name."""

from __future__ import annotations

import os
import socket
import tempfile
import uuid
from collections.abc import Mapping
from multiprocessing import shared_memory
from typing import Any

from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.runtime import wire
from kumo.pytorch.runtime.channels import Handler
from kumo.pytorch.runtime.channels.tcp import SocketConnection, SocketPipe, serve_socket


class SharedMemoryPipe(SocketPipe):
    def _encode(self, header: dict, payload: wire.Payload) -> tuple[dict, wire.WireBuffer | None]:
        data = payload.data()
        segment = shared_memory.SharedMemory(create=True, size=max(1, len(data)), track=False)
        try:
            segment.buf[: len(data)] = data
        finally:
            segment.close()
        return {**header, "shm": (segment.name, len(data))}, None

    def _decode(self, header: Mapping[str, Any], body: Any) -> tuple[Batch, int]:
        name, size = header["shm"]
        segment = shared_memory.SharedMemory(name=name, track=False)
        try:
            batch = wire.decode_batch(segment.buf[:size], copy=True)
        finally:
            segment.close()
            segment.unlink()
        return batch, size


class SharedMemoryChannel:
    """``shm:///path.sock``: same host only."""

    name = "shm"

    def __init__(self) -> None:
        self._listener: socket.socket | None = None
        self._path: str | None = None

    def serve(self, handler: Handler, host: str) -> str:
        self._path = os.path.join(tempfile.gettempdir(), f"kumo-shm-{uuid.uuid4().hex[:12]}.sock")
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(self._path)
        self._listener.listen(256)
        serve_socket(self._listener, handler, SharedMemoryPipe)
        return f"shm://{self._path}"

    def connect(self, endpoint: str) -> SocketConnection:
        return SocketConnection(endpoint.removeprefix("shm://"), socket.AF_UNIX, SharedMemoryPipe)

    def reachable(self, feeder_host: str, host: str) -> bool:
        return feeder_host == host

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.close()
        if self._path is not None and os.path.exists(self._path):
            os.unlink(self._path)
