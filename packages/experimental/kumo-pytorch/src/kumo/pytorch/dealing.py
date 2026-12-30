# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scheme A, global dealing: length-capped batches dealt to W ranks with no dealer process.

The epoch's shuffled order (all ranks together) is cut into chunks of ``C`` anchors.
Chunk ``c`` packs on its own into ``B_c`` batches; batch ``j`` of chunk ``c`` is global
batch ``g = O_c + j`` with ``O_c = B_0 + ... + B_{c-1}``, and global batch ``g`` belongs
to rank ``g mod W``. Ranks that end one batch short take one padding batch, so every
rank takes ``ceil(G / W)`` steps. A rank's position is ``(c, O_c, p)``: the chunk it is
in, that chunk's first global index, and how many of its own batches of that chunk it
has taken (at ``c == chunks``, whether it has taken its padding batch).

Content depends only on the order and the chunk size, never on who builds a chunk, so
the same arithmetic runs in process (`Runtime.local()`) and across remote producers.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

from kumo.pytorch.anchors import SplitSelection

if TYPE_CHECKING:
    from kumo.pytorch.contract.batch import Batch
    from kumo.pytorch.task import Task

__all__ = ["ChunkBuilder", "DealIterator", "DealState", "deal", "owner_rank", "steps"]

#: share(c, O_c, skip) yields the rank's batches of chunk c after its first ``skip``, then
#: returns B_c, the chunk's batch count.
Share = Callable[[int, int, int], Generator["Batch", None, int]]


@dataclass(frozen=True)
class DealState:
    """A rank's resume position under global dealing."""

    chunk: int = 0
    offset: int = 0
    position: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def owner_rank(global_index: int, world_size: int) -> int:
    """The rank global batch ``global_index`` is dealt to."""
    return global_index % world_size


def steps(total: int, world_size: int) -> int:
    """Steps every rank takes when ``total`` batches are dealt over ``world_size`` ranks."""
    return -(-total // world_size)


def owned(total: int, rank: int, world_size: int) -> int:
    """How many of ``total`` dealt batches belong to ``rank``."""
    return max(0, -(-(total - rank) // world_size))


class DealIterator(Iterator["Batch"]):
    """One rank's batches in global order, from per-chunk shares, then its padding batch."""

    def __init__(
        self,
        chunks: int,
        *,
        rank: int,
        world_size: int,
        share: Share,
        padding: Callable[[], Batch],
        start: DealState | None = None,
    ) -> None:
        start = start or DealState()
        if not 0 <= start.chunk <= chunks:
            raise ValueError(f"resume chunk {start.chunk} is outside 0..{chunks}")
        self._chunks = chunks
        self._rank = rank
        self._world = world_size
        self._share = share
        self._padding = padding
        self._state = start
        self._generator = self._run()

    def state(self) -> DealState:
        """The position after the last batch returned."""
        return self._state

    def __iter__(self) -> DealIterator:
        return self

    def __next__(self) -> Batch:
        return next(self._generator)

    def close(self) -> None:
        self._generator.close()

    def _run(self) -> Iterator[Batch]:
        chunk, offset, position = self._state.chunk, self._state.offset, self._state.position
        while chunk < self._chunks:
            share = self._share(chunk, offset, position)
            taken = position
            while True:
                try:
                    batch = next(share)
                except StopIteration as done:
                    count = done.value
                    break
                taken += 1
                self._state = DealState(chunk, offset, taken)
                yield batch
            if not isinstance(count, int):
                raise RuntimeError(f"chunk {chunk} ended without its batch count")
            chunk, offset, position = chunk + 1, offset + count, 0
            self._state = DealState(chunk, offset, 0)
        if position == 0 and owned(offset, self._rank, self._world) < steps(offset, self._world):
            batch = self._padding()
            self._state = DealState(chunk, offset, 1)
            yield batch


def deal(
    chunks: int,
    *,
    rank: int,
    world_size: int,
    share: Share,
    padding: Callable[[], Batch],
    start: DealState | None = None,
) -> DealIterator:
    """Rank ``rank``'s pass: chunks in order, its share of each, then padding if short."""
    return DealIterator(
        chunks, rank=rank, world_size=world_size, share=share, padding=padding, start=start
    )


def share_of(
    batches: Sequence[Batch], offset: int, skip: int, *, rank: int, world_size: int
) -> Generator[Batch, None, int]:
    """A built chunk's batches that belong to ``rank``, after its first ``skip``."""
    seen = 0
    for index, batch in enumerate(batches):
        if owner_rank(offset + index, world_size) != rank:
            continue
        seen += 1
        if seen > skip:
            yield batch
    return len(batches)


class ChunkBuilder:
    """Builds chunk ``c`` of one pass: the content any producer, local or remote, emits.

    The pass is the task's anchors in ``split``, in the epoch's order for one rank of
    one (the order every rank shares), cut into chunks of ``chunk_anchors``. A chunk is
    fetched and packed on its own; ``drop_last`` applies only to the last chunk, so at
    ``world_size == 1`` the pass equals today's single-rank pass.
    """

    def __init__(
        self,
        task: Task,
        selection: SplitSelection,
        *,
        chunk_anchors: int,
        batch_size: int | None,
        epoch: int,
        seed: int,
        shuffle: bool,
        drop_last: bool | None,
        output_format: Literal["inspectable", "model"],
    ) -> None:
        if chunk_anchors <= 0:
            raise ValueError("chunk_anchors must be positive")
        self._task = task
        self._selection = selection
        self._chunk = chunk_anchors
        self._options: dict[str, Any] = {
            "batch_size": batch_size,
            "epoch": epoch,
            "seed": seed,
            "output_format": output_format,
        }
        self._shuffle = shuffle
        self._drop_last = drop_last
        self._order: list[int] | None = None
        self._count = task._anchors.count(selection)
        self.chunks = -(-self._count // chunk_anchors)

    def _positions(self) -> list[int]:
        if self._order is None:
            self._order = list(
                self._task._anchors.order(
                    self._selection,
                    seed=self._options["seed"],
                    epoch=self._options["epoch"],
                    shuffle=self._shuffle,
                    rank=0,
                    world_size=1,
                )
            )
            if len(self._order) != self._count:
                raise RuntimeError("the anchor order does not cover every anchor once")
        return self._order

    def build(self, chunk: int) -> list[Batch]:
        """Every batch of chunk ``chunk``, in order."""
        from kumo.pytorch.task import _surface_padding

        if not 0 <= chunk < self.chunks:
            raise IndexError(f"chunk {chunk} is outside 0..{self.chunks - 1}")
        positions = self._positions()[chunk * self._chunk : (chunk + 1) * self._chunk]
        requests = self._task._anchors.fetch(self._selection, positions)
        final = chunk == self.chunks - 1
        return [
            _surface_padding(batch)
            for batch in self._task._assembler.batches(
                requests, drop_last=self._drop_last if final else False, **self._options
            )
        ]

    def padding(self) -> Batch:
        """The padding batch: the epoch's first anchor alone, marked ``is_padding``."""
        from kumo.pytorch.task import _mark_padding, _surface_padding

        requests = _mark_padding(
            self._task._anchors.fetch(self._selection, self._positions()[:1]), [True]
        )
        (batch,) = list(self._task._assembler.batches(requests, drop_last=False, **self._options))
        return _surface_padding(batch)


def local_share(builder: ChunkBuilder, *, rank: int, world_size: int) -> Share:
    """Shares computed in this process: each rank packs every chunk and keeps its own."""

    def share(chunk: int, offset: int, skip: int) -> Generator[Batch, None, int]:
        batches = builder.build(chunk)
        return (yield from share_of(batches, offset, skip, rank=rank, world_size=world_size))

    return share
