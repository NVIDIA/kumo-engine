# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack local worker results before IPC and reconstruct them in the consumer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Generic, TypeVar

from torch.utils.data import get_worker_info
from torch_geometric.data import HeteroData

from kumo_core.diskgraph._buffer_pool import (
    _allocate_shared_buffers,
    _BufferLease,
    _PackedBufferPool,
    _PoolChannels,
    _WorkerBuffers,
)
from kumo_core.diskgraph.hetero_batch import (
    PackedHeteroBatch,
    pack_hetero_batch,
)

_Input = TypeVar("_Input")


@dataclass(frozen=True, slots=True)
class _PackedLoaderBatch:
    """Let PyTorch pin physical dtype buffers before graph reconstruction."""

    batch: PackedHeteroBatch
    lease: _BufferLease | None = None

    def materialize(self) -> _PackedLoaderBatch:
        """Return a batch with owned CPU storage, releasing any worker lease.

        Returns:
            An envelope safe to retain after the worker overwrites its slot.

        Raises:
            RuntimeError: If a pooled lease is unavailable or stale.
            ValueError: If registered storage or lengths are invalid.
        """
        if self.lease is None:
            return self
        pool = _PackedBufferPool.for_lease(self.lease)
        return _PackedLoaderBatch(pool.copy_out(self.batch, self.lease))

    def pin_memory(self) -> _PackedLoaderBatch:
        """Return an envelope with each dtype buffer pinned once.

        Returns:
            A new envelope with unchanged metadata and tensor layouts.

        Raises:
            RuntimeError: If pinning fails or a pooled lease is unavailable or stale.
            ValueError: If registered storage or lengths are invalid.
        """
        if self.lease is not None:
            pool = _PackedBufferPool.for_lease(self.lease)
            return _PackedLoaderBatch(pool.copy_out(self.batch, self.lease, True))
        return _PackedLoaderBatch(
            replace(
                self.batch,
                buffers=tuple(buffer.pin_memory() for buffer in self.batch.buffers),
            )
        )


@dataclass(slots=True)
class _PackedCollate(Generic[_Input]):
    """Encode a worker result and pack directly into its shared CPU buffers."""

    collate: Callable[[_Input], HeteroData]
    channels: _PoolChannels | None = None
    _worker_buffers: _WorkerBuffers | None = field(default=None, init=False, repr=False)

    def __call__(self, batch: _Input) -> _PackedLoaderBatch:
        """Encode input and pack it into shared worker-owned storage.

        Args:
            batch: Original sampler input accepted by the wrapped collator.

        Returns:
            Metadata and dtype buffers, or a registered reusable slot lease.

        Raises:
            RuntimeError: If pooled collation runs outside a DataLoader worker.
            InterruptedError: If shutdown cancels a wait for a reusable slot.
            ValueError: If the encoded graph cannot be packed.
        """
        data = self.collate(batch)
        if self.channels is None:
            return _PackedLoaderBatch(
                pack_hetero_batch(data, allocate=_allocate_shared_buffers)
            )
        worker = get_worker_info()
        if worker is None:
            raise RuntimeError("Pooled collation must run inside a DataLoader worker")
        if self._worker_buffers is None:
            self._worker_buffers = _WorkerBuffers(self.channels, worker.id)
        packed, lease = self._worker_buffers.pack(data)
        return _PackedLoaderBatch(packed, lease)
