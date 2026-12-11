# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed transfer preserves storage layout and retained tensor lifetimes."""

from __future__ import annotations

import gc
import weakref
from typing import cast
from unittest.mock import patch

import pytest
import torch
from kumo_core.diskgraph.hetero_batch import _map_tensors, coalesce_hetero_batch
from kumo_core.diskgraph.packed_loader import (
    _copy_packed_tensors,
    _PackedHeteroData,
    _receive_batch,
    as_packed_hetero_data,
)
from kumo_core.training.config import LoaderKwargs
from torch import Tensor
from torch_geometric.data import HeteroData


def _graph() -> _PackedHeteroData:
    """Return two packed dtypes with aliases, strides, and private edge views."""
    graph = HeteroData()
    graph["node"].x = torch.arange(24, dtype=torch.float32).view(4, 6)
    graph["node"].y = torch.arange(4)
    graph["node"].alias = graph["node"].y
    graph["node", "link", "node"].edge_index = torch.tensor([[0, 1], [1, 2]])
    result = _receive_batch(coalesce_hetero_batch(graph))
    assert isinstance(result, _PackedHeteroData)
    result["node"].strided = result["node"].x[:, ::2]
    result["node", "link", "node"]._orig_edge_index = result[
        "node", "link", "node"
    ].edge_index[:, :1]
    return result


def test_loader_defaults_to_pinning() -> None:
    """Enable cached pinned allocation while retaining the explicit opt-out."""
    assert LoaderKwargs.cast({"num_workers": 0}).pin_memory is True
    assert (
        LoaderKwargs.cast({"num_workers": 0, "pin_memory": False}).pin_memory is False
    )


def test_transfer_copies_once_per_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock CUDA transfers to verify two physical copies and view reconstruction."""
    graph = _graph()
    calls: list[tuple[int, torch.device, bool]] = []

    def transfer(tensor: Tensor, device: torch.device, *, non_blocking: bool) -> Tensor:
        calls.append((tensor.numel(), device, non_blocking))
        return tensor.clone()

    monkeypatch.setattr(Tensor, "to", transfer)
    assert graph.to("cuda", non_blocking=True) is graph
    assert len(calls) == 2
    assert all(
        device.type == "cuda" and asynchronous for _, device, asynchronous in calls
    )
    assert graph["node"].y is graph["node"].alias
    assert graph["node"].strided.stride() == (6, 2)
    assert graph["node"].x.untyped_storage()._cdata == (
        graph["node"].strided.untyped_storage()._cdata
    )
    edge = graph["node", "link", "node"]
    assert edge.edge_index.untyped_storage()._cdata == (
        edge._orig_edge_index.untyped_storage()._cdata
    )


def test_mapping_releases_callbacks_without_cyclic_gc() -> None:
    """A recursive visitor must not retain a staging buffer until cyclic GC."""
    graph = _graph()
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:

        def transform(tensor: Tensor) -> Tensor:
            return tensor

        callback = weakref.ref(transform)
        _map_tensors(graph, transform)
        del transform
        assert callback() is None
    finally:
        if enabled:
            gc.enable()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_async_pinned_transfer_and_retained_labels() -> None:
    """Keep retained labels valid while releasing the full packed GPU storage."""
    graph = _graph()
    expected = graph["node"].x.clone()
    graph.pin_memory()
    pinned = graph["node"].x
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        graph.to("cuda", non_blocking=True)
        done = stream.record_event()
    torch.cuda.current_stream().wait_event(done)
    torch.testing.assert_close(graph["node"].x.cpu(), expected)
    assert pinned.is_pinned()
    assert graph["node"].y is graph["node"].alias
    retained = _copy_packed_tensors(graph["node"].y, graph)
    assert retained.untyped_storage()._cdata != graph["node"].y.untyped_storage()._cdata
    assert retained.untyped_storage().nbytes() == 4 * retained.element_size()
    graph["node"].y.fill_(99)
    torch.testing.assert_close(retained.cpu(), torch.arange(4))
    from kumo_core.train.base_module import _to_cpu

    with patch.object(Tensor, "clone", side_effect=AssertionError("Redundant clone")):
        output = _to_cpu({"y": graph["node"].y}, graph)
    assert output["y"].device.type == "cpu"


def test_marking_preserves_graph_ownership_and_store_cycles() -> None:
    """Remote decoders can adopt existing packed buffers without another copy."""
    graph = HeteroData()
    graph["node"].x = torch.arange(6, dtype=torch.float32).view(3, 2)
    graph["node"].y = torch.arange(3)
    graph.payload_metadata = {"self": graph}
    coalesce_hetero_batch(graph)
    values = graph["node"].x
    store = graph["node"]

    marked = as_packed_hetero_data(graph)

    assert marked is graph
    assert marked["node"] is store
    assert marked["node"].x is values
    assert marked.payload_metadata["self"] is graph
    assert store._parent() is marked
    assert len(marked._packed_storages) == 2
    assert as_packed_hetero_data(marked) is marked


def test_marking_rejects_specialized_graph_types() -> None:
    """Preserve custom graph behavior rather than silently replacing its class."""

    class _CustomHeteroData(HeteroData):
        """Represent a user graph with its own behavior."""

    with pytest.raises(TypeError, match="native HeteroData"):
        as_packed_hetero_data(_CustomHeteroData())
    with pytest.raises(TypeError, match="native HeteroData"):
        as_packed_hetero_data(cast(HeteroData, object()))


def test_selective_transfer_keeps_only_existing_packed_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Independent selected values avoid clones while untouched packed views do not."""
    graph = _graph()
    calls: list[Tensor] = []

    def transfer(tensor: Tensor, *args: object, **kwargs: object) -> Tensor:
        calls.append(tensor)
        return tensor.clone()

    monkeypatch.setattr(Tensor, "to", transfer)
    graph.to("cuda", "x", non_blocking=True)

    assert len(calls) == 1
    assert _copy_packed_tensors(graph["node"].x, graph) is graph["node"].x
    target = graph["node"].y
    assert _copy_packed_tensors(target, graph) is not target
    strided = graph["node"].strided
    assert _copy_packed_tensors(strided, graph) is not strided


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_blocking_transfer_releases_original_packed_cpu_storage() -> None:
    """Legacy per-tensor GPU copies do not retain unused CPU backing buffers."""
    graph = _graph()
    original = weakref.ref(graph["node"].x.untyped_storage())
    graph.to("cuda")
    gc.collect()
    assert original() is None
    assert _copy_packed_tensors(graph["node"].y, graph) is graph["node"].y


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_same_device_bulk_transfer_is_a_no_op() -> None:
    """An already transferred packed graph keeps its tensors and backing storage."""
    graph = _graph()
    graph.pin_memory().to("cuda:0", non_blocking=True)
    values = graph["node"].x
    buffers = set(graph._packed_storages)

    graph.to("cuda:0", non_blocking=True)

    assert graph["node"].x is values
    assert set(graph._packed_storages) == buffers
