# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device staging on the rank: batches pinned and copied to a GPU ahead of the training step.

It wraps any batch iterator, local or remote, so it sits above the delivery layer rather
than in it. A background thread takes the next batch, pins it and issues the copy on a side
CUDA stream; the consumer's stream waits only for that copy. The thread runs ``depth``
batches ahead of the consumer, so the resume position travels with each batch and
``state_dict`` reports the position after the last batch the consumer took.
Load a saved position into the source before wrapping it.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

import torch

from kumo.pytorch.contract.batch import Batch

__all__ = ["DeviceStaging", "StagingStats"]


@dataclass
class StagingStats:
    """Consumer wait for a staged batch, and the staging thread's pin and copy-issue time."""

    batches: int = 0
    wait_seconds: float = 0.0
    pin_seconds: float = 0.0
    copy_seconds: float = 0.0


@dataclass
class _Staged:
    batch: Batch
    ready: torch.cuda.Event
    state: Mapping[str, Any] | None


def _tensors(value: object) -> Iterator[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _tensors(item)
    elif is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            yield from _tensors(getattr(value, item.name))


class DeviceStaging(Iterator[Batch]):
    """``batches`` on ``device``, staged ``depth`` ahead on a side stream."""

    def __init__(
        self, batches: Iterator[Batch], device: torch.device | str, *, depth: int = 2
    ) -> None:
        self._device = torch.device(device)
        if self._device.type != "cuda":
            raise ValueError(f"device staging needs a CUDA device, got {self._device}")
        self._source = batches
        self._queue: queue.Queue[_Staged | BaseException | None] = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._state = self._source_state()
        self._finished = False
        self.stats = StagingStats()
        self._thread = threading.Thread(target=self._run, name="device-staging", daemon=True)
        self._thread.start()

    def _source_state(self) -> Mapping[str, Any] | None:
        state_dict = getattr(self._source, "state_dict", None)
        return state_dict() if state_dict is not None else None

    def _put(self, item: _Staged | BaseException | None) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        try:
            torch.cuda.set_device(self._device)
            stream = torch.cuda.Stream(self._device)
            for batch in self._source:
                state = self._source_state()
                started = time.perf_counter()
                pinned = batch.pin_memory()
                pinned_at = time.perf_counter()
                with torch.cuda.stream(stream):
                    staged = pinned.to(self._device, non_blocking=True)
                    ready = torch.cuda.Event()
                    ready.record(stream)
                self.stats.pin_seconds += pinned_at - started
                self.stats.copy_seconds += time.perf_counter() - pinned_at
                if not self._put(_Staged(staged, ready, state)):
                    return
            self._put(None)
        except BaseException as error:
            self._put(error)

    def __iter__(self) -> DeviceStaging:
        return self

    def __next__(self) -> Batch:
        if self._finished:
            raise StopIteration
        started = time.perf_counter()
        item = self._queue.get()
        self.stats.wait_seconds += time.perf_counter() - started
        if item is None:
            self._finished = True
            raise StopIteration
        if isinstance(item, BaseException):
            self._finished = True
            raise item
        current = torch.cuda.current_stream(self._device)
        current.wait_event(item.ready)
        for tensor in _tensors(item.batch):
            if tensor.is_cuda:
                tensor.record_stream(current)
        self._state = item.state
        self.stats.batches += 1
        return item.batch

    def state_dict(self) -> Mapping[str, Any] | None:
        """The source's resume position after the last batch taken here, not the staged ones."""
        return self._state

    def close(self) -> None:
        """Stop staging and close the source; batches staged but not taken are dropped."""
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=30)
        close = getattr(self._source, "close", None)
        if close is not None:
            close()

