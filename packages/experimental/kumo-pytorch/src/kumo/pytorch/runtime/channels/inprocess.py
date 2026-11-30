# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In process: the feeder's producers run as threads of the rank; batches pass by reference.

Only a feeder on this host can be reached this way, since the in-process producers open
the feeder's task from its artifacts on the shared filesystem.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Mapping
from typing import Any

from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.runtime import wire
from kumo.pytorch.runtime.channels import Handler, Pipe, QueuePipe

_HOSTS: dict[str, Any] = {}
_LOCK = threading.Lock()


class _InProcessPipe(QueuePipe):
    def _encode(self, header: dict, payload: wire.Payload) -> tuple[dict, Any]:
        return header, payload.batch

    def _decode(self, header: Mapping[str, Any], body: Any) -> tuple[Batch, int]:
        return body, 0


class _Connection:
    def __init__(self, key: str) -> None:
        from kumo.pytorch.feeder.producers import ProducerHost, serve_stream

        with _LOCK:
            if key not in _HOSTS:
                _HOSTS[key] = ProducerHost()
            self._host = _HOSTS[key]
        self._serve = serve_stream

    def open(self, request: Mapping[str, Any]) -> Pipe:
        to_server: queue.Queue = queue.Queue()
        to_client: queue.Queue = queue.Queue()
        server = _InProcessPipe(to_server, to_client)
        client = _InProcessPipe(to_client, to_server)

        def run() -> None:
            try:
                self._serve(self._host, request, server)
            finally:
                server.close()

        threading.Thread(target=run, name="inprocess-producer", daemon=True).start()
        return client

    def open_task(self, key: str, recipe: object) -> None:
        self._host.open_task(key, recipe)

    def close(self) -> None:
        pass


class InProcessChannel:
    """``inprocess://host/feeder``: no serialization, no copy."""

    name = "inprocess"

    def serve(self, handler: Handler, host: str) -> str:
        import uuid

        return f"inprocess://{host}/{uuid.uuid4().hex[:12]}"

    def connect(self, endpoint: str) -> _Connection:
        return _Connection(endpoint)

    def reachable(self, feeder_host: str, host: str) -> bool:
        return feeder_host == host

    def stop(self) -> None:
        pass
