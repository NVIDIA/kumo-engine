# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank 0 hands results to the other ranks through the process group's store.

Keys are namespaced per runtime (the n-th runtime this process starts) and per call
(the n-th prepare or materialize under it), so every rank must make the same runtime
calls in the same order; each value carries a fingerprint of the call, checked on read.
Under torchrun the store can outlive a worker restart (the agent hosts it), so keys are
namespaced by the restart count too.

The same store carries the fault-tolerance traffic: rank 0 publishes each roster
generation, and ranks report feeders they can't reach for the leader to aggregate.
"""

from __future__ import annotations

import datetime as dt
import itertools
import os
import time
from collections.abc import Mapping, Sequence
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
    def __init__(self, timeout: float = 1800.0) -> None:
        self.rank, self.world, self._store = process_group()
        attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
        self.namespace = f"kumo/runtime/{attempt}/{next(_RUNTIMES)}"
        self._timeout = timeout
        self._calls: dict[str, itertools.count] = {}
        self._latest: dict[str, object] = {}
        self._reported: set[tuple[int, int, int]] = set()

    @property
    def leader(self) -> bool:
        return self.rank == 0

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

    # -- fault tolerance ---------------------------------------------------------------
    def set_latest(self, name: str, value: object) -> None:
        """Overwrite ``name`` (rank 0: the current roster generation)."""
        self._latest[name] = value
        if self._store is not None:
            self._store.set(f"{self.namespace}/latest/{name}", wire.dumps(value))

    def latest(self, name: str) -> Any:
        if self._store is None or self.leader:
            return self._latest.get(name)
        key = f"{self.namespace}/latest/{name}"
        if not self._store.check([key]):
            return None
        return wire.loads(self._store.get(key))

    def report(self, slot: int, incarnation: int, kind: str) -> None:
        """Tell the leader this rank can't use (slot, incarnation): unreachable or slow."""
        self._reported.add((slot, incarnation, self.rank))
        if self._store is not None:
            self._store.set(f"{self.namespace}/report/{slot}.{incarnation}/rank{self.rank}", kind)

    def reports(self, members: Sequence[tuple[int, int]]) -> Mapping[tuple[int, int], frozenset[int]]:
        """Leader: which ranks reported each (slot, incarnation)."""
        found: dict[tuple[int, int], frozenset[int]] = {}
        for slot, incarnation in members:
            ranks = {r for s, i, r in self._reported if (s, i) == (slot, incarnation)}
            if self._store is not None:
                ranks |= {
                    rank for rank in range(self.world)
                    if self._store.check([f"{self.namespace}/report/{slot}.{incarnation}/rank{rank}"])
                }
            if ranks:
                found[(slot, incarnation)] = frozenset(ranks)
        return found
