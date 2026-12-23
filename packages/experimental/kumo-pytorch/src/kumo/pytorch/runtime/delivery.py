# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The delivery layer, rank side: credits, the prefetch budget, the ordered merge, resume.

One stream per (rank, producer), over whichever channel the runtime picked. A stream's
producer may have at most its credits' worth of batches in flight or buffered here; the
rank grants one credit back for every batch the merge takes, so memory is bounded by
credits and a slow training step stops the producers. Credits are sized from
``prefetch``, a byte budget per rank split across its K streams.

Two pass shapes:
- **stripes** (fixed-size batches): producer k builds the rank's batches
  ``start + k, start + k + K, ...``; the merge takes them round robin.
- **dealt** (length-capped, scheme A): producer k builds chunks ``c = k mod K`` once for
  every rank, reports each chunk's batch count as soon as it is built, and streams a
  rank its share of a chunk when the rank asks with the chunk's global offset.

A stream that fails (an error, EOF before its end marker, or no message for
``stall_after`` seconds) is reopened through the pass's ``open_stream`` callback, which
picks the same producer or another one; the pass re-asks exactly what that stream still
owed, from the rank's position. Batches are pure, so any producer sends the same bytes.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Generator, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.dealing import DealIterator, DealState
from kumo.pytorch.runtime import faults, wire
from kumo.pytorch.runtime.channels import Message, Pipe, PipeStats

_UNITS = {"": 1, "Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "Ti": 2**40, "K": 10**3, "M": 10**6, "G": 10**9}

#: Credits per stream before the first batch's size is known.
INITIAL_CREDITS = 2
MAX_CREDITS = 64
#: Reopened streams one pass may use before it gives up and raises.
REROUTES = 16
#: How often a waiting rank checks whether the leader fenced the stream's feeder.
FENCE_CHECK = 1.0


class StreamStalled(TimeoutError):
    """A stream sent nothing for ``stall_after`` seconds while the rank waited on it."""


class StreamClosed(ConnectionError):
    """A stream ended without its end marker (F24): a failed stream, not a short pass."""


def parse_bytes(value: str | int) -> int:
    """``"2Gi"`` → 2147483648."""
    if isinstance(value, int):
        return value
    text = value.strip()
    for suffix in sorted(_UNITS, key=len, reverse=True):
        if suffix and text.endswith(suffix):
            return int(float(text[: -len(suffix)]) * _UNITS[suffix])
    return int(text)


@dataclass
class DeliveryStats:
    """What one rank's passes received: batches, bytes, decode time and credits granted."""

    pipes: PipeStats = field(default_factory=PipeStats)
    credits: int = 0
    streams: int = 0


class Stream:
    """The rank half of one stream: a pump thread, a FIFO of messages, and credits."""

    def __init__(
        self,
        pipe: Pipe,
        *,
        budget: int,
        streams: int,
        counts: _Counts | None = None,
        stats: DeliveryStats,
        stall_after: float | None = None,
        rank: int | None = None,
        slot: int | None = None,
        fenced: Callable[[object], bool] | None = None,
    ) -> None:
        self._pipe = pipe
        self._stall_after = stall_after or None
        self._fenced = fenced
        self.rank = rank
        self.slot = slot
        self.target: object = None  # what the runtime opened it on; read back on failure
        self._inbox: queue.Queue[Message | BaseException | None] = queue.Queue()
        self._budget = budget
        self._streams = streams
        self._counts = counts
        self._stats = stats
        self._sized = False
        self._granted = 0
        self._closed = False
        self.grant(INITIAL_CREDITS)
        self._thread = threading.Thread(target=self._pump, name="stream-pump", daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        try:
            while True:
                message = self._pipe.recv()
                if message is None:
                    self._inbox.put(None)
                    return
                if message.kind == wire.COUNT and self._counts is not None:
                    self._counts.put(int(message.header["chunk"]), int(message.header["count"]))
                    continue
                if message.kind == wire.ERROR:
                    reply = message.header["reply"]
                    try:
                        wire.raise_remote(reply)
                    except BaseException as error:
                        self._inbox.put(error)
                    return
                self._inbox.put(message)
        except BaseException as error:
            self._inbox.put(error)

    def grant(self, count: int) -> None:
        if count <= 0 or self._closed:
            return
        self._granted += count
        self._stats.credits += count
        try:
            self._pipe.send(wire.CREDIT, {"count": count})
        except Exception:
            pass  # the producer finished its stream; failures surface on take()

    def send(self, kind: int, header: Mapping[str, Any]) -> None:
        try:
            self._pipe.send(kind, header)
        except Exception:
            pass  # a broken stream: take() surfaces it

    def _drill(self) -> None:
        if self.rank is None:
            return
        if faults.claim(f"drop-stream.rank{self.rank}"):
            faults.record("drill: stream dropped", rank=self.rank, slot=self.slot, target=self.target)
            self._pipe.close()
        if self.slot is not None and faults.flag(f"cut.rank{self.rank}.slot{self.slot}"):
            self._pipe.close()
            raise ConnectionResetError(f"drill: rank {self.rank} cut from slot {self.slot}")

    def take(self) -> Message | None:
        """The next message; a batch taken returns its credit to the producer."""
        self._drill()
        deadline = None if self._stall_after is None else time.monotonic() + self._stall_after
        while True:
            wait = FENCE_CHECK if self._fenced is not None else None
            if deadline is not None:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise StreamStalled(f"no message for {self._stall_after:.1f}s")
                wait = left if wait is None else min(wait, left)
            try:
                item = self._inbox.get(timeout=wait)
                break
            except queue.Empty:
                # A host that vanished may never reset the connection: follow the roster.
                if self._fenced is not None and self._fenced(self.target):
                    raise wire.FencedError(f"the leader fenced {self.target}") from None
        if isinstance(item, BaseException):
            raise item
        if item is not None and item.kind == wire.BATCH:
            self._resize()
            self.grant(1)
        return item

    def _resize(self) -> None:
        """Once a batch's size is known, top credits up to what the byte budget allows."""
        if self._sized:
            return
        stats = self._pipe.stats
        if stats.batches == 0:
            return
        self._sized = True
        size = stats.bytes / stats.batches
        if size <= 0:
            return
        target = int(min(MAX_CREDITS, max(1, self._budget // (self._streams * size))))
        self.grant(target - self._granted)

    @property
    def stats(self) -> PipeStats:
        return self._pipe.stats

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stats.pipes.add(self._pipe.stats)
        self._pipe.close()


class _Counts:
    """Chunk batch counts as producers report them; every rank sees every count."""

    def __init__(self) -> None:
        self._counts: dict[int, int] = {}
        self._condition = threading.Condition()

    def put(self, chunk: int, count: int) -> None:
        with self._condition:
            previous = self._counts.setdefault(chunk, count)
            if previous != count:
                raise RuntimeError(f"chunk {chunk} reported {count} batches, earlier {previous}")
            self._condition.notify_all()

    def get(self, chunk: int) -> int | None:
        with self._condition:
            return self._counts.get(chunk)


#: open_stream(k, taken, failure): stream k of a striped pass, resuming after ``taken`` of
#: its batches; ``failure`` is the stream that failed and why, or None for the first open.
OpenStriped = Callable[[int, int, "tuple[Stream, BaseException] | None"], Stream]
#: open_stream(k, counts, first_chunk, failure): stream k of a dealt pass.
OpenDealt = Callable[[int, "_Counts", int, "tuple[Stream, BaseException] | None"], Stream]


class StripedPass(Iterator[Batch]):
    """Fixed-size batches: stream k carries batches ``start + k + nK``, merged round robin."""

    def __init__(self, open_stream: OpenStriped, producers: int) -> None:
        self._open = open_stream
        self._taken = [0] * producers
        self._streams = [open_stream(k, 0, None) for k in range(producers)]
        self._next = 0
        self._reroutes = 0
        self._done = False

    def __iter__(self) -> StripedPass:
        return self

    def __next__(self) -> Batch:
        if self._done:
            raise StopIteration
        k = self._next
        while True:
            stream = self._streams[k]
            try:
                message = stream.take()
                if message is None:
                    raise StreamClosed("a producer stream closed before its end marker")
            except Exception as error:
                self._reopen(k, stream, error)
                continue
            if message.kind == wire.DONE:
                self.close()
                raise StopIteration
            if message.kind != wire.BATCH:
                self.close()
                raise RuntimeError(f"unexpected stream message {message.kind}")
            assert message.batch is not None
            self._taken[k] += 1
            self._next = (k + 1) % len(self._streams)
            return message.batch

    def _reopen(self, k: int, stream: Stream, error: BaseException) -> None:
        self._reroutes += 1
        stream.close()
        if self._reroutes > REROUTES:
            self.close()
            raise error
        try:
            self._streams[k] = self._open(k, self._taken[k], (stream, error))
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._done = True
        for stream in self._streams:
            stream.close()


def striped_pass(open_stream: OpenStriped, producers: int) -> StripedPass:
    return StripedPass(open_stream, producers)


class DealtPass(DealIterator):
    """Global dealing over K remote producers: the rank's batches in global order."""

    def __init__(
        self,
        open_stream: OpenDealt,
        *,
        chunks: int,
        producers: int,
        rank: int,
        world_size: int,
        start: DealState | None,
    ) -> None:
        start = start or DealState()
        self._counts = _Counts()
        self._producers = producers
        self._open = open_stream
        self._streams: list[Stream] = [
            open_stream(k, self._counts, start.chunk, None) for k in range(producers)
        ]
        self._wanted: dict[int, int] = {}
        self._lookahead = producers
        self._reroutes = 0
        super().__init__(
            chunks,
            rank=rank,
            world_size=world_size,
            share=self._share,
            padding=self._padding,
            start=start,
        )

    def _want(self, chunk: int, offset: int, skip: int) -> None:
        if chunk in self._wanted:
            if self._wanted[chunk] != offset:
                raise RuntimeError(
                    f"chunk {chunk} was asked for at offset {self._wanted[chunk]}, now {offset}"
                )
            return
        self._wanted[chunk] = offset
        self._streams[chunk % self._producers].send(
            wire.WANT, {"chunk": chunk, "offset": offset, "skip": skip}
        )

    def _ask_ahead(self, chunk: int, offset: int) -> None:
        """Ask for later chunks whose offsets the reported counts already fix."""
        for later in range(chunk + 1, min(self._chunks, chunk + 1 + self._lookahead)):
            count = self._counts.get(later - 1)
            if count is None:
                return
            offset += count
            self._want(later, offset, 0)

    def _reopen(self, k: int, error: BaseException, chunk: int, skip: int) -> None:
        """Reopen stream k from ``chunk`` and re-ask every chunk it still owes this rank."""
        self._reroutes += 1
        failed = self._streams[k]
        failed.close()
        if self._reroutes > REROUTES:
            raise error
        stream = self._open(k, self._counts, chunk, (failed, error))
        self._streams[k] = stream
        for owed in sorted(c for c in self._wanted if c >= chunk and c % self._producers == k):
            stream.send(
                wire.WANT,
                {"chunk": owed, "offset": self._wanted[owed], "skip": skip if owed == chunk else 0},
            )

    def _share(self, chunk: int, offset: int, skip: int) -> Generator[Batch, None, int]:
        self._want(chunk, offset, skip)
        self._ask_ahead(chunk, offset)
        k = chunk % self._producers
        taken = 0
        while True:
            try:
                message = self._streams[k].take()
                if message is None:
                    raise StreamClosed(f"the stream for chunk {chunk} closed before its end marker")
            except Exception as error:
                self._reopen(k, error, chunk, skip + taken)
                continue
            if message.header.get("chunk") != chunk:
                raise RuntimeError(f"expected chunk {chunk}, got {dict(message.header)}")
            if message.kind == wire.END:
                count = int(message.header["count"])
                self._counts.put(chunk, count)
                self._ask_ahead(chunk, offset)
                return count
            assert message.batch is not None
            taken += 1
            yield message.batch

    def _padding(self) -> Batch:
        while True:
            stream = self._streams[0]
            stream.send(wire.WANT, {"chunk": -1, "offset": 0, "skip": 0})
            try:
                message = stream.take()
                if message is None or message.kind != wire.BATCH or message.batch is None:
                    raise StreamClosed("no padding batch")
                end = stream.take()
                if end is None or end.kind != wire.END:
                    raise StreamClosed("the padding batch had no end marker")
            except Exception as error:
                self._reopen(0, error, self._chunks, 0)
                continue
            return message.batch

    def close(self) -> None:
        super().close()
        for stream in self._streams:
            stream.close()

    def __next__(self) -> Batch:
        try:
            return super().__next__()
        except StopIteration:
            self.close()
            raise
        except BaseException:
            self.close()
            raise
