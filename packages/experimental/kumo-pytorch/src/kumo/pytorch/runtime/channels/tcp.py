# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain socket framing over TCP (and, for `shm`, over a Unix socket)."""

from __future__ import annotations

import socket
import threading
from collections.abc import Mapping
from typing import Any

import numpy as np

from kumo.pytorch.runtime import wire
from kumo.pytorch.runtime.channels import Handler, Pipe

_SMALL_FRAME_BYTES = 4096


class SocketPipe(Pipe):
    """Length-prefixed frames on one stream socket, both directions.

    ``close`` half-closes (sends FIN) and the reading thread, which reads until the peer
    closes too, closes the descriptor. Two failure modes this avoids: closing with
    unread bytes in the receive buffer makes the kernel send RST, which drops the tail
    the peer has not read yet (its last batches and end marker); and closing under a
    reader about to call ``recv`` lets a new socket reuse the descriptor number.
    """

    def __init__(self, sock: socket.socket) -> None:
        super().__init__()
        self._sock = sock
        self._state = threading.Lock()
        self._closing = False
        self._ended = False

    def _send_frame(self, kind: int, header: dict, body: wire.WireBuffer | None) -> None:
        prefix, head, payload = wire.frame(kind, header, body)
        if len(payload) == 0:
            self._sock.sendall(b"".join((prefix, head)))
            return
        if len(payload) <= _SMALL_FRAME_BYTES:
            self._sock.sendall(b"".join((prefix, head, payload)))
            return
        self._sock.sendall(b"".join((prefix, head)))
        self._sock.sendall(payload)

    def _read(self, size: int) -> memoryview | None:
        buffer: bytearray | np.ndarray = (
            bytearray(size) if size <= _SMALL_FRAME_BYTES else np.empty(size, dtype=np.uint8)
        )
        view = memoryview(buffer)
        got = 0
        while got < size:
            try:
                count = self._sock.recv_into(view[got:])
            except OSError:
                count = 0
            if count == 0:
                self._end()
                return None
            got += count
        return view

    def _end(self) -> None:
        with self._state:
            self._ended = True
            if self._closing:
                self._sock.close()

    def _recv_frame(self) -> tuple[int, dict, Any] | None:
        prefix = self._read(wire.FRAME_SIZE)
        if prefix is None:
            return None
        kind, head, body = wire.unframe_prefix(prefix)
        rest = self._read(head + body)
        if rest is None:
            return None
        header = wire.loads(rest[:head])
        assert isinstance(header, dict)
        return kind, header, rest[head:]

    def close(self) -> None:
        with self._state:
            if self._closing:
                return
            self._closing = True
            try:
                self._sock.shutdown(socket.SHUT_WR)  # the reader drains until the peer closes
            except OSError:
                pass
            if self._ended:
                self._sock.close()


def serve_socket(listener: socket.socket, handler: Handler, make_pipe: type[SocketPipe]) -> None:
    """Accept connections forever; each runs one stream session on its own thread."""

    def session(conn: socket.socket) -> None:
        pipe = make_pipe(conn)
        try:
            first = pipe.recv()
            if first is None or first.kind != wire.OPEN:
                return
            handler(first.header, pipe)
        finally:
            pipe.close()

    def accept() -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            if conn.family != socket.AF_UNIX:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=session, args=(conn,), daemon=True).start()

    threading.Thread(target=accept, name="channel-accept", daemon=True).start()


class SocketConnection:
    def __init__(self, address: tuple[str, int] | str, family: int, make_pipe: type[SocketPipe]):
        self._address = address
        self._family = family
        self._make_pipe = make_pipe

    def open(self, request: Mapping[str, Any]) -> Pipe:
        sock = socket.socket(self._family, socket.SOCK_STREAM)
        sock.connect(self._address)
        if self._family != socket.AF_UNIX:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        pipe = self._make_pipe(sock)
        pipe.send(wire.OPEN, request)
        return pipe

    def open_task(self, key: str, recipe: object) -> None:
        pass

    def close(self) -> None:
        pass


class SocketChannel:
    """``tcp://host:port``: Arrow-free socket framing, for when Flight's overhead shows."""

    name = "tcp"

    def __init__(self) -> None:
        self._listener: socket.socket | None = None

    def serve(self, handler: Handler, host: str) -> str:
        self._listener = socket.create_server((host, 0), backlog=256)
        serve_socket(self._listener, handler, SocketPipe)
        return f"tcp://{host}:{self._listener.getsockname()[1]}"

    def connect(self, endpoint: str) -> SocketConnection:
        host, _, port = endpoint.removeprefix("tcp://").rpartition(":")
        return SocketConnection((host, int(port)), socket.AF_INET, SocketPipe)

    def reachable(self, feeder_host: str, host: str) -> bool:
        return True

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.close()
