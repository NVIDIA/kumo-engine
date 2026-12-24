# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""gRPC: one bidirectional streaming call per stream, raw frames as messages."""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import grpc as grpclib

from kumo.pytorch.runtime import wire
from kumo.pytorch.runtime.channels import Handler, Pipe

_METHOD = "/kumo.pytorch.Producer/Stream"
_OPTIONS = [
    ("grpc.max_send_message_length", -1),
    ("grpc.max_receive_message_length", -1),
]


class _GrpcPipe(Pipe):
    def __init__(self, incoming: Iterator[bytes], outgoing: queue.Queue) -> None:
        super().__init__()
        self._incoming = incoming
        self._outgoing = outgoing
        self._closed = False

    def _send_frame(self, kind: int, header: dict, body: wire.WireBuffer | None) -> None:
        self._outgoing.put(b"".join(wire.frame(kind, header, body)))

    def _recv_frame(self) -> tuple[int, dict, Any] | None:
        try:
            data = next(self._incoming)
        except (StopIteration, grpclib.RpcError, ValueError):
            return None
        return wire.split_frame(data)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._outgoing.put(None)


def _drain(outgoing: queue.Queue) -> Iterator[bytes]:
    while True:
        item = outgoing.get()
        if item is None:
            return
        yield item


class _Connection:
    def __init__(self, target: str) -> None:
        self._channel = grpclib.insecure_channel(target, options=_OPTIONS)
        self._call = self._channel.stream_stream(
            _METHOD, request_serializer=None, response_deserializer=None
        )

    def open(self, request: Mapping[str, Any]) -> Pipe:
        outgoing: queue.Queue = queue.Queue()
        responses = self._call(_drain(outgoing))
        pipe = _ClientPipe(responses, outgoing)
        pipe.send(wire.OPEN, request)
        return pipe

    def open_task(self, key: str, recipe: object) -> None:
        pass

    def close(self) -> None:
        self._channel.close()


class _ClientPipe(_GrpcPipe):
    def __init__(self, responses: Any, outgoing: queue.Queue) -> None:
        super().__init__(responses, outgoing)
        self._responses = responses

    def close(self) -> None:
        super().close()
        self._responses.cancel()


class GrpcChannel:
    """``grpc://host:port``."""

    name = "grpc"

    def __init__(self) -> None:
        self._server: grpclib.Server | None = None

    def serve(self, handler: Handler, host: str) -> str:
        def stream(requests: Iterator[bytes], context: grpclib.ServicerContext) -> Iterator[bytes]:
            outgoing: queue.Queue = queue.Queue()
            pipe = _GrpcPipe(requests, outgoing)
            first = pipe.recv()
            if first is None or first.kind != wire.OPEN:
                return

            def run() -> None:
                try:
                    handler(first.header, pipe)
                finally:
                    pipe.close()

            threading.Thread(target=run, daemon=True).start()
            yield from _drain(outgoing)

        self._server = grpclib.server(ThreadPoolExecutor(max_workers=256), options=_OPTIONS)
        self._server.add_generic_rpc_handlers(
            (
                grpclib.method_handlers_generic_handler(
                    "kumo.pytorch.Producer",
                    {"Stream": grpclib.stream_stream_rpc_method_handler(stream)},
                ),
            )
        )
        port = self._server.add_insecure_port(f"{host}:0")
        self._server.start()
        return f"grpc://{host}:{port}"

    def connect(self, endpoint: str) -> _Connection:
        return _Connection(endpoint.removeprefix("grpc://"))

    def reachable(self, feeder_host: str, host: str) -> bool:
        return True

    def stop(self) -> None:
        if self._server is not None:
            self._server.stop(grace=None)
