# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bound worker-owned shared buffers and acknowledge only completed CPU copies."""

from __future__ import annotations

import ctypes
import os
import threading
import weakref
from collections import deque
from dataclasses import dataclass, replace
from itertools import count
from multiprocessing.connection import Connection
from multiprocessing.context import BaseContext

import torch
from torch import Tensor
from torch_geometric.data import HeteroData

from kumo_core.diskgraph.hetero_batch import (
    BufferRequirement,
    PackedHeteroBatch,
    pack_hetero_batch,
)

_Acknowledgement = tuple[int, int]

_POOL_IDS = count()
_POOLS: weakref.WeakValueDictionary[tuple[int, int], _PackedBufferPool] = (
    weakref.WeakValueDictionary()
)


def _allocate_shared_buffers(
    requirements: tuple[BufferRequirement, ...],
) -> tuple[Tensor, ...]:
    return tuple(
        torch.empty(item.elements, dtype=item.dtype, device="cpu").share_memory_()
        for item in requirements
    )


@dataclass(frozen=True, slots=True)
class _BufferLease:
    """Identify one published slot version and its used buffer prefixes."""

    pool: tuple[int, int]
    slot: tuple[int, int]  # Worker and worker-local slot.
    version: tuple[int, int]  # Storage generation and per-slot message sequence.
    lengths: tuple[int, ...]
    registration: bool


@dataclass(frozen=True, slots=True)
class _PoolChannels:
    """Share bounded acknowledgements and a lock-free shutdown flag with workers."""

    identity: tuple[int, int]
    returned: tuple[
        tuple[
            Connection[_Acknowledgement, _Acknowledgement],
            Connection[_Acknowledgement, _Acknowledgement],
        ],
        ...,
    ]
    stopped: ctypes.c_bool
    slots: int
    max_slot_bytes: int


@dataclass(slots=True)
class _Slot:
    """Retain one worker allocation until its published contents are copied."""

    buffers: tuple[Tensor, ...] = ()
    generation: int = 0
    sequence: int = 0
    published_generation: int = 0
    pending: bool = False


@dataclass(slots=True)
class _Registration:
    """Keep main-process mappings and the last accepted message sequence."""

    version: tuple[int, int]
    buffers: tuple[Tensor, ...]


class _WorkerBuffers:
    """Acquire exclusive slots and publish storage only on first use or growth."""

    def __init__(self, channels: _PoolChannels, worker: int) -> None:
        self.channels = channels
        self.worker = worker
        self.slots = [_Slot() for _ in range(channels.slots)]
        self.available = deque(range(channels.slots))
        self._current = -1
        self._one_off = False

    def _acquire(self) -> int:
        while not self.channels.stopped.value:
            if self.available:
                return self.available.popleft()
            receiver = self.channels.returned[self.worker][0]
            if not receiver.poll(0.1):
                continue
            index, sequence = receiver.recv()
            if not 0 <= index < len(self.slots):
                raise RuntimeError("Invalid shared-buffer acknowledgement")
            slot = self.slots[index]
            if not slot.pending or sequence != slot.sequence:
                raise RuntimeError("Stale or duplicate shared-buffer acknowledgement")
            slot.pending = False
            self.available.append(index)
        raise InterruptedError("Shared-buffer pool is closing")

    def _allocate(
        self, requirements: tuple[BufferRequirement, ...]
    ) -> tuple[Tensor, ...]:
        slot = self.slots[self._current]
        if (
            slot.generation
            and len(slot.buffers) == len(requirements)
            and all(
                buffer.dtype == item.dtype and buffer.numel() >= item.elements
                for buffer, item in zip(slot.buffers, requirements, strict=True)
            )
        ):
            return tuple(
                buffer.narrow(0, 0, item.elements)
                for buffer, item in zip(slot.buffers, requirements, strict=True)
            )
        previous = {buffer.dtype: buffer for buffer in slot.buffers}
        capacities = tuple(
            max(
                (
                    1
                    << (
                        max(65536, item.elements * item.dtype.itemsize) - 1
                    ).bit_length()
                )
                // item.dtype.itemsize,
                previous[item.dtype].numel() if item.dtype in previous else 0,
            )
            for item in requirements
        )
        if (
            sum(
                length * item.dtype.itemsize
                for length, item in zip(capacities, requirements, strict=True)
            )
            > self.channels.max_slot_bytes
        ):
            # Large batches remain valid, but cannot permanently enlarge the pool.
            self._one_off = True
            return _allocate_shared_buffers(requirements)
        compatible = len(slot.buffers) == len(requirements) and all(
            buffer.dtype == item.dtype and buffer.numel() >= length
            for buffer, item, length in zip(
                slot.buffers, requirements, capacities, strict=False
            )
        )
        if slot.generation == 0 or not compatible:
            slot.buffers = tuple(
                previous[item.dtype]
                if item.dtype in previous and previous[item.dtype].numel() >= length
                else torch.empty(length, dtype=item.dtype, device="cpu").share_memory_()
                for item, length in zip(requirements, capacities, strict=True)
            )
            slot.generation += 1
        return tuple(
            buffer.narrow(0, 0, item.elements)
            for buffer, item in zip(slot.buffers, requirements, strict=True)
        )

    def pack(self, data: HeteroData) -> tuple[PackedHeteroBatch, _BufferLease | None]:
        """Pack a graph into a free slot, retaining ownership until acknowledged.

        Args:
            data: Encoded CPU graph accepted by the heterogeneous batch codec.

        Returns:
            Packed metadata and a lease, or independent storage for an oversized
            batch. Reused storage handles are omitted from the packed message.

        Raises:
            InterruptedError: If shutdown cancels a wait for a free slot.
            RuntimeError: If an invalid acknowledgement is received.
            ValueError: If the graph is unsuitable for CPU tensor packing.
        """
        index = self._acquire()
        self._current = index
        self._one_off = False
        published = False
        try:
            packed = pack_hetero_batch(data, allocate=self._allocate)
            if self._one_off:
                return packed, None
            slot = self.slots[index]
            registration = slot.generation != slot.published_generation
            lease = _BufferLease(
                self.channels.identity,
                (self.worker, index),
                (slot.generation, slot.sequence + 1),
                tuple(buffer.numel() for buffer in packed.buffers),
                registration,
            )
            message = replace(packed, buffers=slot.buffers if registration else ())
            slot.sequence += 1
            slot.published_generation = slot.generation
            slot.pending = True
            published = True
            return message, lease
        finally:
            self._current = -1
            if not published:
                self.available.appendleft(index)


class _PackedBufferPool:
    """Retain main-process mappings and return slots after owned CPU copies.

    Args:
        workers: Number of producing processes.
        context: Matching DataLoader multiprocessing context.
        slots: Maximum number of outstanding reusable batches per worker.
        max_slot_bytes: Maximum retained capacity per slot, excluding one-off batches.

    Raises:
        ValueError: If a worker, slot or capacity limit is nonpositive.
    """

    def __init__(
        self,
        workers: int,
        context: BaseContext,
        slots: int = 2,
        max_slot_bytes: int = 128 * 1024 * 1024,
    ) -> None:
        if workers < 1 or slots < 1 or max_slot_bytes < 1:
            raise ValueError("Shared-buffer pool limits must be positive")
        self.channels = _PoolChannels(
            (os.getpid(), next(_POOL_IDS)),
            tuple(context.Pipe(duplex=False) for _ in range(workers)),
            context.RawValue(ctypes.c_bool, False),
            slots,
            max_slot_bytes,
        )
        self._cache: dict[tuple[int, int], _Registration] = {}
        self._active: dict[tuple[int, int], tuple[int, int]] = {}
        self._lock = threading.Lock()
        self.closed = False
        self._statistics = dict(
            registrations=0, reuses=0, retained_bytes=0, peak_bytes=0
        )
        _POOLS[self.channels.identity] = self

    @staticmethod
    def for_lease(lease: _BufferLease) -> _PackedBufferPool:
        """Find the live main-process owner of a worker's lease.

        Args:
            lease: Token received from a local DataLoader worker.

        Returns:
            The owner retaining this loader's shared-memory mappings.

        Raises:
            RuntimeError: If the pool is closed, missing or owned by another process.
        """
        pool = _POOLS.get(lease.pool)
        if lease.pool[0] != os.getpid() or pool is None or pool.closed:
            raise RuntimeError("Shared-buffer pool is unavailable in this process")
        return pool

    @property
    def statistics(self) -> dict[str, int]:
        """Return a snapshot of registration, reuse and retained-capacity counters."""
        with self._lock:
            return self._statistics.copy()

    def _resolve(
        self, batch: PackedHeteroBatch, lease: _BufferLease
    ) -> tuple[Tensor, ...]:
        worker, index = lease.slot
        if (
            self.closed
            or lease.pool != self.channels.identity
            or not 0 <= worker < len(self.channels.returned)
            or not 0 <= index < self.channels.slots
            or lease.slot in self._active
        ):
            raise RuntimeError("Invalid or already active shared-buffer lease")
        previous = self._cache.get(lease.slot)
        generation, sequence = lease.version
        if sequence != (previous.version[1] + 1 if previous is not None else 1):
            raise RuntimeError("Stale or out-of-order shared-buffer lease")
        if lease.registration:
            if generation <= (previous.version[0] if previous is not None else 0):
                raise RuntimeError("Stale shared-buffer registration")
            buffers = batch.buffers
        else:
            if previous is None or generation != previous.version[0] or batch.buffers:
                raise RuntimeError("Missing or stale shared-buffer registration")
            buffers = previous.buffers
        if len(buffers) != len(lease.lengths) or any(
            buffer.device.type != "cpu"
            or buffer.ndim != 1
            or not buffer.is_contiguous()
            or length < 0
            or length > buffer.numel()
            for buffer, length in zip(buffers, lease.lengths, strict=False)
        ):
            raise ValueError("Invalid shared-buffer lengths or storage")
        if lease.registration:
            old_bytes = (
                sum(
                    buffer.numel() * buffer.element_size()
                    for buffer in previous.buffers
                )
                if previous is not None
                else 0
            )
            capacity = sum(buffer.numel() * buffer.element_size() for buffer in buffers)
            self._statistics["retained_bytes"] += capacity - old_bytes
            self._statistics["peak_bytes"] = max(
                self._statistics["peak_bytes"], self._statistics["retained_bytes"]
            )
            self._statistics["registrations"] += 1
        else:
            self._statistics["reuses"] += 1
        self._cache[lease.slot] = _Registration(lease.version, buffers)
        self._active[lease.slot] = lease.version
        return tuple(
            buffer.narrow(0, 0, length)
            for buffer, length in zip(buffers, lease.lengths, strict=True)
        )

    def copy_out(
        self, batch: PackedHeteroBatch, lease: _BufferLease, pin_memory: bool = False
    ) -> PackedHeteroBatch:
        """Copy used prefixes into owned memory before returning a worker slot.

        Args:
            batch: Metadata, layouts and optional newly registered shared buffers.
            lease: Slot version and active lengths for this batch.
            pin_memory: Allocate pinned destination buffers when True.

        Returns:
            A batch whose buffers are independent of reusable worker storage.

        Raises:
            RuntimeError: If the lease is stale, active, unknown, or pinning fails.
            ValueError: If buffer lengths or storage are invalid.
        """
        with self._lock:
            buffers = self._resolve(batch, lease)
        try:
            owned = tuple(
                buffer.pin_memory() if pin_memory else buffer.clone()
                for buffer in buffers
            )
            return replace(batch, buffers=owned)
        finally:
            with self._lock:
                if not self.closed:
                    del self._active[lease.slot]
                    self.channels.returned[lease.slot[0]][1].send(
                        (lease.slot[1], lease.version[1])
                    )

    def stop(self) -> None:
        """Cancel blocked producers without waiting on a process-owned lock."""
        self.channels.stopped.value = True

    def close(self) -> None:
        """Cancel production and release mappings and acknowledgement channels."""
        self.stop()
        with self._lock:
            if self.closed:
                return
            self.closed = True
            _POOLS.pop(self.channels.identity, None)
            self._cache.clear()
            self._active.clear()
            self._statistics["retained_bytes"] = 0
            for receiver, sender in self.channels.returned:
                receiver.close()
                sender.close()
