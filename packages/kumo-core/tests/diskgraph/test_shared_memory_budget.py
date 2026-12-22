# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate packed allocation budgets without exhausting the host's SHM."""

from __future__ import annotations

import mmap
from unittest.mock import Mock

import pytest
import torch
from kumo_core.diskgraph import hetero_batch, packed_loader
from kumo_core.diskgraph.hetero_batch import coalesce_hetero_batch
from kumo_core.diskgraph.packed_loader import _PackedCollate
from torch_geometric.data import HeteroData


@pytest.mark.parametrize("workers", [1, 2, 4, 16])
@pytest.mark.parametrize("prefetch", [1, 2, 8])
def test_budget_accounts_for_prefetch_and_consumer_batches(
    monkeypatch: pytest.MonkeyPatch,
    workers: int,
    prefetch: int,
) -> None:
    """Divide free space among outstanding batches and retain allocator headroom."""
    free = 2 * 1024**3
    monkeypatch.setattr(packed_loader, "_dev_shm_bytes", lambda: free)
    collate = _PackedCollate[int](lambda rows: HeteroData())

    limited = collate.with_shared_memory_budget(workers, prefetch)

    assert limited.shared_memory_limit == (free * 9 // 10) // (workers * prefetch + 2)
    assert collate.shared_memory_limit is None
    assert limited(1).shared_memory_limit == limited.shared_memory_limit


@pytest.mark.parametrize("workers,prefetch", [(0, 1), (1, 0), (-1, 2)])
def test_invalid_worker_or_prefetch_counts_are_rejected(
    workers: int, prefetch: int
) -> None:
    """A budget must describe a real subprocess pool and positive prefetch depth."""
    with pytest.raises(ValueError, match="must be positive"):
        _PackedCollate[int](lambda rows: HeteroData()).with_shared_memory_budget(
            workers, prefetch
        )


def test_unknown_shm_capacity_preserves_collator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Platforms without a SHM filesystem retain the existing transport path."""
    monkeypatch.setattr(packed_loader, "_dev_shm_bytes", lambda: None)
    collate = _PackedCollate[int](lambda rows: HeteroData())
    assert collate.with_shared_memory_budget(2, 2) is collate


def test_large_expanded_payload_fails_before_shared_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Count logical packed bytes even when an expanded source owns four bytes."""
    data = HeteroData()
    original = torch.zeros(1).expand(80 * 1024**2)
    data["node"].x = original
    allocate = Mock(side_effect=AssertionError("must validate before allocation"))
    monkeypatch.setattr(torch.UntypedStorage, "_new_shared", allocate)
    monkeypatch.setattr(hetero_batch, "_dev_shm_bytes", lambda: 2 * 1024**3)

    with pytest.raises(RuntimeError, match="prefetch_factor"):
        coalesce_hetero_batch(data, shared_memory_limit=256 * 1024**2)

    allocate.assert_not_called()
    assert data["node"].x is original


def test_page_rounding_and_metadata_apply_to_each_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiny tensors in different dtype buffers still consume separate pages."""
    data = HeteroData()
    data["node"].x = torch.ones(1)
    data["node"].n_id = torch.ones(1, dtype=torch.long)
    monkeypatch.setattr(hetero_batch, "_dev_shm_bytes", lambda: 1024**3)

    with pytest.raises(RuntimeError, match=f"requires {4 * mmap.PAGESIZE} bytes"):
        coalesce_hetero_batch(data, shared_memory_limit=3 * mmap.PAGESIZE)

    coalesce_hetero_batch(data, shared_memory_limit=4 * mmap.PAGESIZE)
    assert data["node"].x.is_shared()
    assert data["node"].n_id.is_shared()


def test_current_free_space_is_rechecked_before_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another SHM user's allocations can invalidate the pool's starting budget."""
    data = HeteroData()
    data["node"].x = torch.ones(1)
    allocate = Mock(side_effect=AssertionError("no available SHM"))
    monkeypatch.setattr(torch.UntypedStorage, "_new_shared", allocate)
    monkeypatch.setattr(hetero_batch, "_dev_shm_bytes", lambda: 0)

    with pytest.raises(RuntimeError, match="0-byte budget"):
        coalesce_hetero_batch(data, shared_memory_limit=1024**3)

    allocate.assert_not_called()


def test_repeated_tensor_aliases_are_budgeted_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated references consume one slice, preserving the coalescer's memo."""
    data = HeteroData()
    data["node"].x = torch.ones(1)
    data["node"].alias = data["node"].x
    monkeypatch.setattr(hetero_batch, "_dev_shm_bytes", lambda: 1024**3)

    coalesce_hetero_batch(data, shared_memory_limit=2 * mmap.PAGESIZE)

    assert data["node"].x is data["node"].alias


def test_empty_graph_fits_zero_budget() -> None:
    """Graphs without tensor storage require no SHM allocation."""
    graph = HeteroData()
    assert coalesce_hetero_batch(graph, shared_memory_limit=0) is graph


def test_negative_budget_is_rejected() -> None:
    """Reject malformed internal budgets before mutating the graph."""
    with pytest.raises(ValueError, match="nonnegative"):
        coalesce_hetero_batch(HeteroData(), shared_memory_limit=-1)
