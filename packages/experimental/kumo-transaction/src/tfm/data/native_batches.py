# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Continuous native iteration with bounded CPU lookahead.

The adapter consumes delivered tensors, not source-event IDs. The task remains
owned by its caller: close batches before closing the task or its index.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from inspect import GEN_CLOSED, getgeneratorstate
from threading import get_ident
from typing import Any, Protocol, cast

import torch

from tfm.contracts.training import TrainableBatch


class NativeTask(Protocol):
    """The small native-task capability consumed without importing its backend."""

    def count(self, split: str | tuple[str, ...]) -> int: ...

    def batches(self, **kwargs: Any) -> Iterator[Any]: ...


class _ConsumerIterator[BatchT](Iterator[BatchT]):
    """Keep generator execution and shutdown on the thread that reserved it."""

    def __init__(self, source: Generator[BatchT, None, None], owner: int) -> None:
        self.source, self.owner = source, owner

    def __next__(self) -> BatchT:
        if get_ident() != self.owner:
            raise RuntimeError("Native batch iteration must run on the consumer thread")
        return next(self.source)

    def close(self) -> None:
        if get_ident() != self.owner:
            raise RuntimeError("Native batch close must run on the consumer thread")
        self.source.close()


class NativeBatches[BatchT: TrainableBatch]:
    """One native iterator per stage and epoch; native seed/epoch owns anchor ordering.

    ``adapter`` must return owned, validated CPU tensors. Grouped, direct
    sequence training can prefetch up to eight adapted minibatches. Other
    paths prefetch one. Grouped, direct hybrid delivery may also read one raw
    batch ahead while adapting. Closing waits for the producer and closes its
    iterator before the caller may close the task. Concurrent consumers are rejected.

    Example::

        with NativeBatches(task, tensor_adapter, batch_size=64, seed=42) as batches:
            trainer.fit(model, batches, shuffle=False, ...)

    A rank view uses the native task's rank/world-size selection, without
    materializing or shuffling a Python list of minibatches.
    """

    owns_batch_order = True

    def __init__(
        self,
        task: NativeTask,
        adapter: Callable[[Any], BatchT],
        *,
        split: str | tuple[str, ...] = "train",
        batch_size: int,
        seed: int,
        shuffle: bool = True,
        rank: int = 0,
        world_size: int = 1,
        retrieval_group_size: int = 1,
        direct_adapter: bool = False,
        post_adapt: Callable[[BatchT], BatchT] | None = None,
    ) -> None:
        if batch_size < 1 or world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Native batches require positive sizes and a valid rank")
        self.task, self.adapter = task, adapter
        self.retrieval_group_size = retrieval_group_size if world_size == 1 else 1
        self.direct_adapter = direct_adapter and world_size == 1
        self.post_adapt = post_adapt
        self.split, self.batch_size = split, batch_size
        self.seed, self.shuffle = seed, shuffle
        self.rank, self.world_size = rank, world_size
        splits = (split,) if isinstance(split, str) else split
        counts = [task.count(part) for part in splits]
        self.owned_samples = sum(
            max(0, (count - rank + world_size - 1) // world_size) for count in counts
        )
        self._split_samples = tuple((count + world_size - 1) // world_size for count in counts)
        self.samples = sum(self._split_samples)
        self._consumer_thread: int | None = None
        self.epoch = 0
        self._active: Generator[BatchT, None, None] | None = None
        self._closed = False

    def __len__(self) -> int:
        return sum(
            (count + self.batch_size - 1) // self.batch_size for count in self._split_samples
        )

    def __enter__(self) -> NativeBatches[BatchT]:
        if self._closed:
            raise ValueError("Native batch source is closed")
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def for_rank(self, rank: int, world_size: int) -> NativeBatches[BatchT]:
        """An independently owned producer using the same fitted native task."""
        if self._closed or self._active is not None:
            raise ValueError("Create native rank views before iteration")
        return NativeBatches(
            self.task,
            self.adapter,
            split=self.split,
            batch_size=self.batch_size,
            seed=self.seed,
            shuffle=self.shuffle,
            rank=rank,
            world_size=world_size,
            retrieval_group_size=self.retrieval_group_size,
            direct_adapter=self.direct_adapter,
            post_adapt=self.post_adapt,
        )

    def __iter__(self) -> Iterator[BatchT]:
        if self._closed:
            raise ValueError("Native batch source is closed")
        if self._active is not None and getgeneratorstate(self._active) == GEN_CLOSED:
            self._active = None
        if self._active is not None:
            raise ValueError("Native batch source already has an active iterator")
        self._consumer_thread = get_ident()
        epoch = self.epoch if self.shuffle else 0
        self.epoch += 1
        self._active = self._iterate(epoch)
        return _ConsumerIterator(self._active, self._consumer_thread)

    def _iterate(self, epoch: int) -> Generator[BatchT, None, None]:
        if self._consumer_thread != get_ident():
            raise RuntimeError("Native batch iteration and close must run on the consumer thread")
        source: Iterator[Any] | None = None
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tfm-native-batch")
        reader = worker
        lookahead = 1
        if self.direct_adapter and self.retrieval_group_size > 1:
            from tfm.data.native_tensors import NativeTensorAdapter

            if type(self.adapter) is NativeTensorAdapter:
                mode = cast(NativeTensorAdapter, self.adapter).mode
                if mode == "hybrid":
                    reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tfm-native-read")
                elif mode == "sequence" and self.split == "train":
                    lookahead = min(8, self.retrieval_group_size - 1)

        pending: deque[Future[BatchT | None]] = deque()
        read_pending: Future[Any] | None = None

        def read() -> Any:
            nonlocal source
            if source is None:

                def stages() -> Iterator[Any]:
                    # Shared-graph stages have distinct cutoffs. Keep each
                    # stage's native iterator continuous without mixing a
                    # partial tail with a different temporal context.
                    splits = (self.split,) if isinstance(self.split, str) else self.split
                    for split in splits:
                        iterator = iter(
                            self.task.batches(
                                split=split,
                                batch_size=self.batch_size,
                                seed=self.seed,
                                epoch=epoch,
                                shuffle=self.shuffle,
                                drop_last=False,
                                rank=self.rank,
                                world_size=self.world_size,
                                output_format="model",
                                **(
                                    {"retrieval_group_size": self.retrieval_group_size}
                                    if self.retrieval_group_size > 1
                                    else {}
                                ),
                                **({"model_adapter": self.adapter} if self.direct_adapter else {}),
                            )
                        )
                        try:
                            yield from iterator
                        finally:
                            close = getattr(iterator, "close", None)
                            if callable(close):
                                close()

                source = stages()
            return next(source, None)

        @torch.inference_mode(False)
        @torch.no_grad()
        def read_ahead() -> Any:
            return read()

        @torch.inference_mode(False)
        @torch.no_grad()
        def fetch() -> BatchT | None:
            nonlocal read_pending
            if read_pending is None:
                value = read()
            else:
                value = read_pending.result()
                if value is not None:
                    read_pending = reader.submit(read_ahead)
            if value is None:
                return None
            batch = self.adapter(value)
            return batch if self.post_adapt is None else self.post_adapt(batch)

        def close_source() -> None:
            close = getattr(source, "close", None)
            if callable(close):
                close()

        emitted = False
        try:
            if reader is not worker:
                read_pending = reader.submit(read_ahead)
            for _ in range(lookahead):
                pending.append(worker.submit(fetch))
            while (batch := pending.popleft().result()) is not None:
                emitted = True
                pending.append(worker.submit(fetch))
                yield batch
            if self.samples and not emitted:
                raise ValueError("Native task returned an empty epoch for a nonempty split")
        finally:
            while pending:
                pending.popleft().cancel()
            try:
                if reader is not worker:
                    worker.shutdown(wait=True, cancel_futures=True)
                    if read_pending is not None:
                        read_pending.cancel()
                # Serialize closure after any in-flight read on the producer.
                reader.submit(close_source).result()
            finally:
                reader.shutdown(wait=True, cancel_futures=True)
                self._active = None

    def close(self) -> None:
        """Stop lookahead and release its tensors before task/index teardown."""
        active = self._active
        if active is not None:
            if self._consumer_thread != get_ident():
                raise RuntimeError("Native batch close must run on the consumer thread")
            # Keep ownership until shutdown has acknowledged all producers.
            active.close()
            self._active = None
        self._closed = True
