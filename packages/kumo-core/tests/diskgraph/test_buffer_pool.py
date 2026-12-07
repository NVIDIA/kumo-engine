# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise shared-slot ownership, bounded growth and consumer isolation."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from kumo_core.diskgraph import _buffer_pool
from kumo_core.diskgraph._buffer_pool import _PackedBufferPool, _WorkerBuffers
from kumo_core.diskgraph.hetero_batch import (
    BufferAllocator,
    PackedHeteroBatch,
    unpack_hetero_batch,
)
from kumo_core.diskgraph.packed_loader import _PackedCollate, _PackedLoaderBatch
from torch import Tensor
from torch.utils.data import DataLoader
from torch_geometric.data import HeteroData


def _graph(length: int, value: float = 1.0) -> HeteroData:
    graph = HeteroData()
    graph["node"].x = torch.full((length,), value)
    graph["node"].alias = graph["node"].x
    graph["node"].ids = torch.arange(length)
    return graph


@pytest.fixture
def pool() -> Iterator[_PackedBufferPool]:
    """Close all process channels and retained mappings after each test."""
    owner = _PackedBufferPool(1, torch.multiprocessing.get_context("fork"), slots=1)
    try:
        yield owner
    finally:
        owner.close()


def test_reuse_growth_and_retained_consumers(pool: _PackedBufferPool) -> None:
    """Register only initial storage/growth and preserve older returned batches."""
    worker = _WorkerBuffers(pool.channels, 0)
    pointers: list[int] = []
    retained: list[HeteroData] = []
    for index, length in enumerate((100, 40, 20000, 10)):
        batch, lease = worker.pack(_graph(length, float(index)))
        assert lease is not None
        assert lease.registration is (index in (0, 2))
        assert bool(batch.buffers) is lease.registration
        pointers.append(worker.slots[0].buffers[0].data_ptr())
        owned = pool.copy_out(batch, lease)
        assert all(buffer.numel() == length for buffer in owned.buffers)
        graph = unpack_hetero_batch(owned)
        assert graph["node"].x is graph["node"].alias
        retained.append(graph)
    assert pointers[0] == pointers[1]
    assert pointers[1] != pointers[2]
    assert pointers[2] == pointers[3]
    assert pool.statistics["registrations"] == 2
    assert pool.statistics["reuses"] == 2
    for index, graph in enumerate(retained):
        torch.testing.assert_close(
            graph["node"].x, torch.full_like(graph["node"].x, index)
        )


def test_dtype_growth_retains_sufficient_buffers(pool: _PackedBufferPool) -> None:
    """Growing one dtype does not replace sufficient capacity for another."""
    worker = _WorkerBuffers(pool.channels, 0)
    first = _graph(20000)
    first["node"].ids = torch.arange(5)
    batch, lease = worker.pack(first)
    assert lease is not None
    pointer = worker.slots[0].buffers[0].data_ptr()
    pool.copy_out(batch, lease)
    second = _graph(5)
    second["node"].ids = torch.arange(20000)

    batch, lease = worker.pack(second)

    assert lease is not None and lease.registration
    assert worker.slots[0].buffers[0].data_ptr() == pointer
    result = unpack_hetero_batch(pool.copy_out(batch, lease))
    torch.testing.assert_close(result["node"].ids, second["node"].ids)


def test_dtype_changes_and_empty_batches(pool: _PackedBufferPool) -> None:
    """Handle empty graphs, empty tensors, dtype removal and dtype reordering."""
    worker = _WorkerBuffers(pool.channels, 0)
    values = [HeteroData(), HeteroData(), _graph(0), _graph(4)]
    changed = HeteroData()
    changed["node"].flag = torch.tensor([True, False])
    changed["node"].ids = torch.arange(2)
    values.extend([changed, _graph(2)])
    for graph in values:
        batch, lease = worker.pack(graph)
        assert lease is not None
        result = unpack_hetero_batch(pool.copy_out(batch, lease))
        assert result.node_types == graph.node_types
        for original, restored in zip(
            graph.node_stores, result.node_stores, strict=True
        ):
            for key, value in original.items():
                torch.testing.assert_close(restored[key], value)


def test_pool_buffers_ignore_ambient_device(pool: _PackedBufferPool) -> None:
    """Shared and consumer-owned buffers remain CPU tensors under another device."""
    source = _graph(4)
    worker = _WorkerBuffers(pool.channels, 0)
    with torch.device("meta"):
        batch, lease = worker.pack(source)
        assert lease is not None
        copied = pool.copy_out(batch, lease)

    assert all(buffer.device.type == "cpu" for buffer in batch.buffers + copied.buffers)
    torch.testing.assert_close(unpack_hetero_batch(copied)["node"].x, source["node"].x)


def test_oversized_batches_bypass_retention() -> None:
    """Serve larger batches without permanently growing or rejecting them."""
    owner = _PackedBufferPool(
        1, torch.multiprocessing.get_context("fork"), slots=1, max_slot_bytes=131072
    )
    worker = _WorkerBuffers(owner.channels, 0)
    try:
        first, lease = worker.pack(_graph(2))
        assert lease is not None
        owner.copy_out(first, lease)
        original_capacity = owner.statistics["retained_bytes"]

        large, lease = worker.pack(_graph(20000, 9.0))
        assert lease is None
        retained = unpack_hetero_batch(large)
        small, lease = worker.pack(_graph(2, 4.0))
        assert lease is not None and not lease.registration
        owner.copy_out(small, lease)

        assert owner.statistics["retained_bytes"] == original_capacity
        torch.testing.assert_close(retained["node"].x, torch.full((20000,), 9.0))
    finally:
        owner.close()


def test_invalid_messages_do_not_acknowledge_slots(pool: _PackedBufferPool) -> None:
    """Reject stale/replayed messages, missing registrations and invalid lengths."""
    worker = _WorkerBuffers(pool.channels, 0)
    batch, lease = worker.pack(_graph(2))
    assert lease is not None
    pool.copy_out(batch, lease)
    with pytest.raises(RuntimeError, match="Stale or out-of-order"):
        pool.copy_out(batch, lease)
    batch, lease = worker.pack(_graph(2))
    assert lease is not None
    with pytest.raises(RuntimeError, match="Missing or stale"):
        pool.copy_out(batch, replace(lease, version=(99, 2)))
    with pytest.raises(RuntimeError, match="Invalid"):
        pool.copy_out(batch, replace(lease, slot=(10, 0)))
    with pytest.raises(ValueError, match="lengths"):
        pool.copy_out(batch, replace(lease, lengths=(-1, 2)))
    result = unpack_hetero_batch(pool.copy_out(batch, lease))
    torch.testing.assert_close(result["node"].x, torch.ones(2))


def test_packing_failure_does_not_publish_storage(
    pool: _PackedBufferPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed pack returns its slot and the next success registers its storage."""
    worker = _WorkerBuffers(pool.channels, 0)
    original = _buffer_pool.pack_hetero_batch

    def fail_after_allocating(
        data: HeteroData, allocate: BufferAllocator
    ) -> PackedHeteroBatch:
        original(data, allocate=allocate)
        raise ValueError("packing sentinel")

    with monkeypatch.context() as scoped:
        scoped.setattr(_buffer_pool, "pack_hetero_batch", fail_after_allocating)
        with pytest.raises(ValueError, match="packing sentinel"):
            worker.pack(_graph(3))

    batch, lease = worker.pack(_graph(3))
    assert lease is not None and lease.registration
    result = unpack_hetero_batch(pool.copy_out(batch, lease))
    torch.testing.assert_close(result["node"].x, torch.ones(3))


def test_cancellation_unblocks_waiting_worker(pool: _PackedBufferPool) -> None:
    """Cancel backpressure without depending on a process-owned event lock."""
    worker = _WorkerBuffers(pool.channels, 0)
    worker.pack(_graph(2))
    entered = threading.Event()
    cancelled = threading.Event()

    def wait_for_slot() -> None:
        entered.set()
        with pytest.raises(InterruptedError, match="closing"):
            worker.pack(_graph(2))
        cancelled.set()

    thread = threading.Thread(target=wait_for_slot)
    thread.start()
    try:
        assert entered.wait(timeout=3)
        assert not cancelled.wait(timeout=0.05)
        pool.stop()
        thread.join(timeout=3)
        assert not thread.is_alive() and cancelled.is_set()
    finally:
        pool.stop()
        thread.join(timeout=3)


def test_close_during_pinning_preserves_copy_and_deadline(
    pool: _PackedBufferPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing never waits on an in-flight pin operation or returns its slot early."""
    worker = _WorkerBuffers(pool.channels, 0)
    batch, lease = worker.pack(_graph(2))
    assert lease is not None
    entered = threading.Event()
    release = threading.Event()
    copied: list[_PackedLoaderBatch] = []

    def pin(tensor: Tensor) -> Tensor:
        entered.set()
        assert release.wait(timeout=3)
        return tensor.clone()

    monkeypatch.setattr(Tensor, "pin_memory", pin)

    def copy() -> None:
        copied.append(_PackedLoaderBatch(batch, lease).pin_memory())

    thread = threading.Thread(target=copy)
    thread.start()
    try:
        assert entered.wait(timeout=3)
        with pytest.raises(RuntimeError, match="already active"):
            pool.copy_out(batch, lease)
        pool.close()
        assert pool.statistics["retained_bytes"] == 0
        assert all(
            endpoint.closed
            for endpoints in pool.channels.returned
            for endpoint in endpoints
        )
        with pytest.raises(RuntimeError, match="unavailable"):
            _PackedBufferPool.for_lease(lease)
    finally:
        release.set()
        thread.join(timeout=3)
    assert not thread.is_alive()
    assert copied[0].lease is None
    torch.testing.assert_close(
        unpack_hetero_batch(copied[0].batch)["node"].x, torch.ones(2)
    )


@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_real_workers_reuse_and_preserve_retained_batches(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retain older graphs while receiving metadata-only reused worker slots."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    context = torch.multiprocessing.get_context(method)
    owner = _PackedBufferPool(2, context, slots=1)
    try:
        loader = DataLoader(
            [4, 2, 3, 1, 5, 2],
            batch_size=None,
            num_workers=2,
            multiprocessing_context=context,
            collate_fn=_PackedCollate(_graph, owner.channels),
        )
        results: list[HeteroData] = []
        for envelope in loader:
            assert isinstance(envelope, _PackedLoaderBatch)
            results.append(unpack_hetero_batch(envelope.materialize().batch))
        assert [result["node"].x.numel() for result in results] == [4, 2, 3, 1, 5, 2]
        assert owner.statistics["registrations"] == 2
        assert owner.statistics["reuses"] == 4
        for result in results:
            torch.testing.assert_close(
                result["node"].ids, torch.arange(result["node"].x.numel())
            )
    finally:
        owner.close()


@pytest.mark.parametrize("workers,slots,budget", [(0, 1, 1), (1, 0, 1), (1, 1, 0)])
def test_invalid_pool_limits(workers: int, slots: int, budget: int) -> None:
    """Reject invalid allocation limits before creating process resources."""
    with pytest.raises(ValueError, match="positive"):
        _PackedBufferPool(
            workers, torch.multiprocessing.get_context("fork"), slots, budget
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_real_pin_thread_releases_worker_slots() -> None:
    """PyTorch's actual pin thread resolves handles and returns owned pinned buffers."""
    owner = _PackedBufferPool(2, torch.multiprocessing.get_context("fork"), slots=1)
    try:
        loader = DataLoader(
            [4, 2, 3, 1, 5, 2],
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            multiprocessing_context="fork",
            collate_fn=_PackedCollate(_graph, owner.channels),
        )
        for envelope in loader:
            assert isinstance(envelope, _PackedLoaderBatch)
            assert envelope.lease is None
            assert all(buffer.is_pinned() for buffer in envelope.batch.buffers)
            result = unpack_hetero_batch(envelope.batch)
            torch.testing.assert_close(
                result["node"].x, torch.ones_like(result["node"].x)
            )
        assert owner.statistics["reuses"] == 4
    finally:
        owner.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_delayed_cuda_copy_survives_worker_overwrite(pool: _PackedBufferPool) -> None:
    """Recycling shared slots cannot overwrite the pinned source of queued DMA."""
    worker = _WorkerBuffers(pool.channels, 0)
    stream = torch.cuda.Stream()
    results: list[Tensor] = []
    for index in range(12):
        batch, lease = worker.pack(_graph(65536, float(index)))
        assert lease is not None
        envelope = _PackedLoaderBatch(batch, lease).pin_memory()
        graph = unpack_hetero_batch(envelope.batch)
        with torch.cuda.stream(stream):
            torch.cuda._sleep(10_000_000)
            results.append(graph["node"].x.to("cuda", non_blocking=True))
        del envelope, graph
    stream.synchronize()
    for index, result in enumerate(results):
        torch.testing.assert_close(result.cpu(), torch.full((65536,), float(index)))
