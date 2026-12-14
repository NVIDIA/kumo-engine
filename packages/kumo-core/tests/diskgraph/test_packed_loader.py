# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native HeteroData worker transport and storage-level pinning."""

from __future__ import annotations

import io
import os
import pickle
import threading
from multiprocessing import get_context
from multiprocessing.reduction import ForkingPickler
from typing import cast
from unittest.mock import patch

import pyarrow as pa
import pytest
import torch
from kumo_core.diskgraph import packed_loader
from kumo_core.diskgraph.packed_loader import (
    _copy_packed_tensors,
    _PackedCollate,
    _PackedHeteroData,
)
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.pin_memory import pin_memory
from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter
from torch_frame import TensorFrame, stype
from torch_frame.data import MultiNestedTensor
from torch_geometric.data import HeteroData


def _collate(rows: object) -> HeteroData:
    """Build a graph from the scalar input used by an unbatched DataLoader."""
    assert isinstance(rows, int)
    data = HeteroData()
    data.worker_pid = os.getpid()
    values = torch.arange(rows)
    data["node"].n_id = values
    data["node"].alias = values
    data["node"].pkey = pa.array([str(row) for row in range(rows)])
    data["node"].tf = TensorFrame(
        {
            stype.numerical: torch.ones(rows, 1),
            stype.multicategorical: MultiNestedTensor(
                num_rows=rows,
                num_cols=1,
                values=values,
                offset=torch.arange(rows + 1),
            ),
        },
        {stype.numerical: ["value"], stype.multicategorical: ["category"]},
        num_rows=rows,
    )
    edge = data["node", "links", "node"]
    edge.edge_index = torch.stack((values, values.roll(1)))
    edge._orig_edge_index = edge.edge_index[:, ::2]
    data.original_edges = edge._orig_edge_index
    return data


def _roundtrip(result: object) -> HeteroData:
    """Run the actual multiprocessing reducers while retaining the source owner."""
    data = pickle.loads(ForkingPickler.dumps(result))
    assert isinstance(data, HeteroData)
    return data


def test_collator_defers_packing_until_multiprocessing_serialization() -> None:
    """Collation borrows the graph; the scoped reducer creates shared storage."""
    collate = pickle.loads(pickle.dumps(_PackedCollate(_collate)))
    with patch.object(
        packed_loader,
        "coalesce_hetero_batch",
        wraps=packed_loader.coalesce_hetero_batch,
    ) as coalesce:
        pending = collate(2)
        assert not pending.data["node"].n_id.is_shared()
        coalesce.assert_not_called()
        result = _roundtrip(pending)
        coalesce.assert_called_once_with(pending.data)
    assert type(result) is _PackedHeteroData
    assert result["node"].n_id.is_shared()
    assert result["node"].tf.feat_dict[stype.numerical].is_shared()
    assert result["node"].n_id is result["node"].alias


@pytest.mark.parametrize("rows", [0, 3])
def test_real_worker_preserves_graph_arrow_aliases_and_ragged(rows: int) -> None:
    """Use real subprocess pickling without a transport envelope or decoder."""
    loader: DataLoader[int] = DataLoader(
        cast(Dataset[int], [rows]),
        batch_size=None,
        num_workers=1,
        collate_fn=_PackedCollate(_collate),
        multiprocessing_context="fork",
    )
    results = list(loader)
    result = results[0]
    assert isinstance(result, HeteroData)
    assert isinstance(result, _PackedHeteroData)
    assert result.worker_pid != os.getpid()
    assert result["node"].n_id.is_shared()
    assert result["node"].n_id is result["node"].alias
    assert result["node"].pkey.equals(_collate(rows)["node"].pkey)
    torch.testing.assert_close(result["node"].n_id, torch.arange(rows))
    ragged = result["node"].tf.feat_dict[stype.multicategorical]
    assert ragged.num_rows == rows
    assert ragged.values is result["node"].n_id
    torch.testing.assert_close(ragged.offset, torch.arange(rows + 1))
    assert all(store._parent() is result for store in result.stores)
    assert result.original_edges is result["node", "links", "node"]._orig_edge_index
    torch.testing.assert_close(result.original_edges, _collate(rows).original_edges)
    if rows:
        retained = _copy_packed_tensors(result["node"].n_id[:1], result)
        assert (
            retained.untyped_storage()._cdata
            != result["node"].n_id.untyped_storage()._cdata
        )
        torch.testing.assert_close(retained, result["node"].n_id[:1])
        assert result["node"].n_id.untyped_storage()._cdata == (
            result["node", "links", "node"].edge_index.untyped_storage()._cdata
        )


def test_pytorch_pins_backing_storages_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin physical buffers after ordinary unpickling, preserving every alias."""
    loader: DataLoader[int] = DataLoader(
        cast(Dataset[int], [3]),
        batch_size=None,
        num_workers=1,
        collate_fn=_PackedCollate(_collate),
        multiprocessing_context="fork",
    )
    (result,) = loader
    before = result["node"].n_id.clone()
    pinned_bases: list[Tensor] = []

    def fake_pin(tensor: Tensor) -> Tensor:
        pinned_bases.append(tensor)
        return tensor.clone()

    monkeypatch.setattr(Tensor, "pin_memory", fake_pin)
    pinned = pin_memory(result)

    assert pinned is result
    assert len(pinned_bases) == 2
    assert pinned["node"].n_id is pinned["node"].alias
    assert (
        pinned["node"].n_id
        is pinned["node"].tf.feat_dict[stype.multicategorical].values
    )
    assert pinned["node"].n_id.untyped_storage().nbytes() == pinned_bases[0].numel() * 8
    torch.testing.assert_close(pinned["node"].n_id, before)
    torch.testing.assert_close(
        pinned["node"].tf.feat_dict[stype.multicategorical].offset, torch.arange(4)
    )


def test_pinning_covers_private_runtime_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep directional edges pinned and aliased when they are outside store items."""
    graph = _collate(3)
    store = graph["node", "links", "node"]
    store.edge_index = torch.tensor([[0, 1], [1, 0]])
    store._orig_edge_index = store.edge_index[:, :1]
    graph.original = store._orig_edge_index
    pinned: list[Tensor] = []

    def fake_pin(tensor: Tensor) -> Tensor:
        result = tensor.clone()
        pinned.append(result)
        return result

    monkeypatch.setattr(Tensor, "pin_memory", fake_pin)
    data = _roundtrip(_PackedCollate[None](lambda _: graph)(None))
    data.pin_memory()

    assert len(pinned) == 2
    assert data.original is data[store._key]._orig_edge_index
    assert data.original.untyped_storage()._cdata in {
        base.untyped_storage()._cdata for base in pinned
    }
    torch.testing.assert_close(data.original, torch.tensor([[0], [1]]))


def test_empty_graph() -> None:
    """Support an empty packed graph and its no-op pinning hook."""
    result = _roundtrip(_PackedCollate[None](lambda _: HeteroData())(None))
    assert isinstance(result, _PackedHeteroData)
    assert result.pin_memory() is result


def test_shared_buffers_use_cpu_under_ambient_device() -> None:
    """Explicit CPU allocation survives a non-CPU ambient torch device."""
    graph = _collate(2)
    with torch.device("meta"):
        result = _roundtrip(_PackedCollate[None](lambda _: graph)(None))
    assert result["node"].n_id.device.type == "cpu"
    assert result["node"].n_id.is_shared()
    torch.testing.assert_close(result["node"].n_id, torch.arange(2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Pinned allocator needs CUDA")
def test_actual_pinned_storages_and_ragged_values() -> None:
    """Exercise real pinned allocation when a compatible GPU is available."""
    loader: DataLoader[int] = DataLoader(
        cast(Dataset[int], [3]),
        batch_size=None,
        num_workers=1,
        pin_memory=True,
        collate_fn=_PackedCollate(_collate),
        multiprocessing_context="fork",
    )
    (data,) = loader
    assert data["node"].n_id.is_pinned()
    assert data["node"].tf.feat_dict[stype.numerical].is_pinned()
    assert data["node"].tf.feat_dict[stype.multicategorical].offset.is_pinned()
    assert data["node"].alias is data["node"].n_id


def test_packing_runs_in_feeder_while_worker_collates_next_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Block the first pack until the worker has built its next graph."""
    second_collated = get_context("fork").Event()
    original_coalesce = packed_loader.coalesce_hetero_batch

    def collate(rows: object) -> HeteroData:
        data = _collate(rows)
        if rows == 2:
            second_collated.set()
        return data

    def coalesce(data: HeteroData) -> HeteroData:
        data.packing_thread = threading.current_thread().name
        data.packing_pid = os.getpid()
        if data["node"].n_id.numel() == 1:
            assert second_collated.wait(10), "Packing blocked the worker's next collate"
        return original_coalesce(data)

    monkeypatch.setattr(packed_loader, "coalesce_hetero_batch", coalesce)
    loader: DataLoader[int] = DataLoader(
        cast(Dataset[int], [1, 2]),
        batch_size=None,
        num_workers=1,
        prefetch_factor=2,
        timeout=15,
        collate_fn=_PackedCollate(collate),
        multiprocessing_context="fork",
    )
    results = list(loader)
    assert [result["node"].n_id.numel() for result in results] == [1, 2]
    for result in results:
        assert result.packing_thread == "QueueFeederThread"
        assert result.packing_pid == result.worker_pid != os.getpid()


@pytest.mark.parametrize("workers", [1, 2])
def test_variable_batches_keep_independent_shared_storages(workers: int) -> None:
    """Receive changing shapes without sharing storage across in-flight batches."""
    sizes = [0, 5, 1, 9]
    loader: DataLoader[int] = DataLoader(
        cast(Dataset[int], sizes),
        batch_size=None,
        num_workers=workers,
        timeout=15,
        collate_fn=_PackedCollate(_collate),
        multiprocessing_context="fork",
    )
    results = list(loader)
    nonempty = []
    for size, result in zip(sizes, results, strict=True):
        assert type(result) is _PackedHeteroData
        torch.testing.assert_close(result["node"].n_id, torch.arange(size))
        if size:
            nonempty.append(result["node"].n_id)
    assert len({tensor.untyped_storage()._cdata for tensor in nonempty}) == 3


def test_native_graph_cycles_survive_pending_wrapper() -> None:
    """Use native pickle memoization for graph references and shared containers."""
    graph = _collate(2)
    graph.loop = graph
    graph.nested = [graph, graph["node"].n_id]
    data = _roundtrip(_PackedCollate[None](lambda _: graph)(None))
    assert data.loop is data
    assert data.nested[0] is data
    assert data.nested[1] is data["node"].n_id
    assert all(store._parent() is data for store in data.stores)


def test_one_handle_per_dtype_and_no_global_heterodata_reducer() -> None:
    """Use two storage handles while leaving ordinary graph serialization alone."""
    from multiprocessing import reduction

    original_dup = reduction.DupFd
    with patch.object(reduction, "DupFd", wraps=original_dup) as dup:
        data = _roundtrip(_PackedCollate(_collate)(3))
        assert dup.call_count == 2
    assert data["node"].n_id is data["node"].alias
    assert HeteroData not in ForkingPickler(io.BytesIO()).dispatch_table


def _collate_with_invalid_tensor(rows: object) -> HeteroData:
    """Return one graph that fails only when its deferred packing begins."""
    data = _collate(rows)
    if rows == 1:
        data["node"].invalid = torch.ones(1, requires_grad=True)
    return data


def test_feeder_validation_error_reaches_reader_without_dropping_batch() -> None:
    """Forward the original traceback and leave the next queued result readable."""
    loader: DataLoader[int] = DataLoader(
        cast(Dataset[int], [1, 2]),
        batch_size=None,
        num_workers=1,
        timeout=15,
        collate_fn=_PackedCollate(_collate_with_invalid_tensor),
        multiprocessing_context="fork",
    )
    iterator = iter(loader)
    try:
        with pytest.raises(
            ValueError, match="dense CPU tensors without gradients"
        ) as exc:
            next(iterator)
        assert "DataLoader queue feeder" in str(exc.value)
        data = next(iterator)
        assert type(data) is _PackedHeteroData
        torch.testing.assert_close(data["node"].n_id, torch.arange(2))
        with pytest.raises(StopIteration):
            next(iterator)
    finally:
        cast(_MultiProcessingDataLoaderIter, iterator)._shutdown_workers()
