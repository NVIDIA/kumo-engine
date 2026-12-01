# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank 0 hands results to the other ranks through the process group's store.

Keys are namespaced per runtime (the n-th runtime this process starts) and per call
(the n-th prepare or materialize under it), so every rank must make the same runtime
calls in the same order; each value carries a fingerprint of the call, checked on read.
"""

from __future__ import annotations

import datetime as dt
import itertools
import time
from typing import Any

from kumo.pytorch.runtime import wire

_RUNTIMES = itertools.count()


def process_group() -> tuple[int, int, Any]:
    """(rank, world size, the default group's store), or (0, 1, None) without a group."""
    try:
        import torch.distributed as dist
    except ImportError:
        return 0, 1, None
    if not (dist.is_available() and dist.is_initialized()):
        return 0, 1, None
    world = dist.get_world_size()
    if world == 1:
        return 0, 1, None
    return dist.get_rank(), world, dist.distributed_c10d._get_default_store()


class Rendezvous:
    """``follower``: a rank attached to a leader outside its process group (a notebook
    kernel); it never leads, and shares nothing through the group's store."""

    def __init__(self, timeout: float = 1800.0, *, follower: bool = False) -> None:
        self.rank, self.world, self._store = process_group()
        self._follower = follower
        if follower:
            self._store = None
        self.namespace = f"kumo/runtime/{next(_RUNTIMES)}"
        self._timeout = timeout
        self._calls: dict[str, itertools.count] = {}

    @property
    def leader(self) -> bool:
        return self.rank == 0 and not self._follower

    @property
    def shared(self) -> bool:
        return self._store is not None

    def call_key(self, kind: str) -> str:
        counter = self._calls.setdefault(kind, itertools.count())
        return f"{self.namespace}/{kind}/{next(counter)}"

    def publish(self, key: str, value: object, fingerprint: str = "") -> None:
        if self._store is not None:
            self._store.set(key, wire.dumps((fingerprint, value)))

    def fail(self, key: str, error: BaseException) -> None:
        if self._store is not None:
            self._store.set(key, wire.dumps(("__error__", wire.error_reply(error))))

    def wait(self, key: str, fingerprint: str = "") -> Any:
        assert self._store is not None
        self._store.wait([key], dt.timedelta(seconds=self._timeout))
        found, value = wire.loads(self._store.get(key))
        if found == "__error__":
            wire.raise_remote(value)
        if found != fingerprint:
            raise RuntimeError(
                f"rank {self.rank} made a different runtime call than rank 0 at {key}: "
                "every rank must run the same prepare and materialize calls in the same order"
            )
        return value

    def arrive(self, name: str) -> None:
        if self._store is not None:
            self._store.add(f"{self.namespace}/{name}", 1)

    def wait_arrivals(self, name: str, count: int, timeout: float = 120.0) -> bool:
        if self._store is None:
            return True
        deadline = time.monotonic() + timeout
        while self._store.add(f"{self.namespace}/{name}", 0) < count:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return True
