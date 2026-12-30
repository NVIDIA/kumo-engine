# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arrow Flight: one ``DoExchange`` per stream; batches as one binary column, headers as metadata."""

from __future__ import annotations

import queue
import struct
import threading
from collections.abc import Mapping
from typing import Any

import pyarrow as pa
import pyarrow.flight as flight

from kumo.pytorch.runtime import wire
from kumo.pytorch.runtime.channels import Handler, Pipe

_SCHEMA = pa.schema([("payload", pa.large_binary())])
_BINARY_OFFSETS = struct.Struct("<qq")


def _metadata(kind: int, header: dict) -> pa.Buffer:
    return pa.py_buffer(b"".join(wire.frame(kind, header, None)))


class _ServerPipe(Pipe):
    def __init__(self, reader: flight.MetadataRecordBatchReader, writer: Any) -> None:
        super().__init__()
        self._writer = writer
        self._inbox: queue.Queue = queue.Queue()
        self._drained = threading.Event()

        def pump() -> None:
            while True:
                try:
                    chunk = reader.read_chunk()
                except (StopIteration, flight.FlightError, OSError, pa.ArrowException):
                    break
                if chunk.app_metadata is not None:
                    self._inbox.put(wire.split_frame(chunk.app_metadata.to_pybytes()))
            self._inbox.put(None)
            self._drained.set()

        threading.Thread(target=pump, daemon=True).start()

    def _send_frame(self, kind: int, header: dict, body: wire.WireBuffer | None) -> None:
        if body is None:
            self._writer.write_metadata(_metadata(kind, header))
            return
        offsets = pa.py_buffer(_BINARY_OFFSETS.pack(0, len(body)))
        column = pa.Array.from_buffers(pa.large_binary(), 1, [None, offsets, pa.py_buffer(body)])
        batch = pa.record_batch([column], schema=_SCHEMA)
        self._writer.write_with_metadata(batch, _metadata(kind, header))

    def _recv_frame(self) -> tuple[int, dict, Any] | None:
        return self._inbox.get()

    def close(self) -> None:
        pass

    def wait_drained(self, timeout: float) -> None:
        """Hold the call open until the rank half-closes: the reader dies with the call (F31)."""
        self._drained.wait(timeout)


class _ClientPipe(Pipe):
    def __init__(self, writer: Any, reader: Any) -> None:
        super().__init__()
        self._writer = writer
        self._reader = reader
        self._closed = False

    def _send_frame(self, kind: int, header: dict, body: wire.WireBuffer | None) -> None:
        self._writer.write_metadata(_metadata(kind, header))

    def _recv_frame(self) -> tuple[int, dict, Any] | None:
        try:
            chunk = self._reader.read_chunk()
        except (StopIteration, flight.FlightError, OSError, pa.ArrowException):
            return None
        kind, header, _ = wire.split_frame(chunk.app_metadata.to_pybytes())
        body = None if chunk.data is None else chunk.data.column(0)[0].as_buffer()
        return kind, header, body

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._writer.done_writing()
        except Exception:
            pass
        try:
            self._reader.cancel()
        except Exception:
            pass


class _Server(flight.FlightServerBase):
    def __init__(self, location: str, handler: Handler) -> None:
        super().__init__(location)
        self._handler = handler

    def do_exchange(self, context, descriptor, reader, writer):  # type: ignore[no-untyped-def]
        request = wire.loads(descriptor.command)
        assert isinstance(request, Mapping)
        writer.begin(_SCHEMA)
        pipe = _ServerPipe(reader, writer)
        try:
            self._handler(request, pipe)
        finally:
            pipe.wait_drained(timeout=60.0)


class _Connection:
    def __init__(self, location: str) -> None:
        self._client = flight.FlightClient(location)

    def open(self, request: Mapping[str, Any]) -> Pipe:
        writer, reader = self._client.do_exchange(
            flight.FlightDescriptor.for_command(wire.dumps(dict(request)))
        )
        writer.begin(_SCHEMA)
        return _ClientPipe(writer, reader)

    def open_task(self, key: str, recipe: object) -> None:
        pass

    def close(self) -> None:
        self._client.close()


class FlightChannel:
    """``flight://host:port`` (gRPC over TCP)."""

    name = "flight"

    def __init__(self) -> None:
        self._server: _Server | None = None

    def serve(self, handler: Handler, host: str) -> str:
        self._server = _Server(f"grpc+tcp://{host}:0", handler)
        threading.Thread(target=self._server.serve, daemon=True).start()
        return f"flight://{host}:{self._server.port}"

    def connect(self, endpoint: str) -> _Connection:
        return _Connection("grpc+tcp://" + endpoint.removeprefix("flight://"))

    def reachable(self, feeder_host: str, host: str) -> bool:
        return True

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
