# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Control and task calls: small RPCs over Arrow Flight actions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import pyarrow.flight as flight

from kumo.pytorch.runtime import wire

Result = TypeVar("Result")


class ControlClient:
    """One feeder's (or producer's) control face."""

    def __init__(self, url: str, session: str = "control") -> None:
        self.url = url
        self.session = session
        self._client = flight.FlightClient(url)

    def call(self, action: str, **body: object) -> object:
        return self.call_within(None, action, **body)

    def call_within(self, timeout: float | None, action: str, **body: object) -> object:
        """``call``, failing with a timeout error after ``timeout`` seconds (a paused feeder)."""
        options = flight.FlightCallOptions(timeout=timeout) if timeout else None
        results = self._client.do_action(
            flight.Action(action, wire.dumps({"session": self.session, **body})), options=options
        )
        reply = wire.loads(next(iter(results)).body.to_pybytes())
        assert isinstance(reply, wire.Reply)
        if reply.status == "error":
            wire.raise_remote(reply)
        return reply.value

    def wait_ready(self, timeout: float) -> None:
        self._client.wait_for_available(timeout=timeout)

    def close(self) -> None:
        self._client.close()


def each(items: Sequence[object], call: Callable[[object], Result]) -> list[Result]:
    """``call`` on every item at once, results in order."""
    if len(items) <= 1:
        return [call(item) for item in items]
    with ThreadPoolExecutor(max_workers=len(items)) as pool:
        return list(pool.map(call, items))
