# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native HeteroData worker transport and storage-level pinning."""

from __future__ import annotations

import os
import pickle
from typing import cast

import pyarrow as pa
import pytest
import torch
from kumo_core.diskgraph.packed_loader import _PackedCollate, _PinnableHeteroData
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.pin_memory import pin_memory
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
    return data


def test_collator_pickles_and_returns_graph_directly() -> None:
    """Return a native graph whose logical tensors share their dtype buffers."""
    collate = pickle.loads(pickle.dumps(_PackedCollate(_collate)))
    result = collate(2)
    assert type(result) is HeteroData
    assert result["node"].n_id.is_shared()
    assert result["node"].tf.feat_dict[stype.numerical].is_shared()
    assert result["node"].n_id is result["node"].alias


@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("pin", [False, True])
def test_real_worker_preserves_graph_arrow_aliases_and_ragged(
    rows: int, pin: bool
) -> None:
    """Use real subprocess pickling without a transport envelope or decoder."""
    loader: DataLoader[int] = DataLoader(
        cast(Dataset[int], [rows]),
        batch_size=None,
        num_workers=1,
        collate_fn=_PackedCollate(_collate, pin_memory=pin),
        multiprocessing_context="fork",
    )
    results = list(loader)
    result = results[0]
    assert isinstance(result, HeteroData)
    assert isinstance(result, _PinnableHeteroData) is pin
    assert result.worker_pid != os.getpid()
    assert result["node"].n_id.is_shared()
    assert result["node"].n_id is result["node"].alias
    assert result["node"].pkey.equals(_collate(rows)["node"].pkey)
    torch.testing.assert_close(result["node"].n_id, torch.arange(rows))
    ragged = result["node"].tf.feat_dict[stype.multicategorical]
    assert ragged.num_rows == rows
    assert ragged.values is result["node"].n_id
    torch.testing.assert_close(ragged.offset, torch.arange(rows + 1))
    if pin:
        assert all(store._parent() is result for store in result.stores)


def test_pytorch_pins_backing_storages_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin physical buffers after ordinary unpickling, preserving every alias."""
    loader: DataLoader[int] = DataLoader(
        cast(Dataset[int], [3]),
        batch_size=None,
        num_workers=1,
        collate_fn=_PackedCollate(_collate, pin_memory=True),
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
    data = _PackedCollate[None](lambda _: graph, pin_memory=True)(None)
    data.pin_memory()

    assert len(pinned) == 2
    assert data.original is data[store._key]._orig_edge_index
    assert data.original.untyped_storage()._cdata in {
        base.untyped_storage()._cdata for base in pinned
    }
    torch.testing.assert_close(data.original, torch.tensor([[0], [1]]))


def test_empty_graph() -> None:
    """Support graphs without tensors through both native and pinnable paths."""
    for requested_pin in (False, True):
        result = _PackedCollate[None](lambda _: HeteroData(), pin_memory=requested_pin)(
            None
        )
        assert isinstance(result, HeteroData)
        if requested_pin:
            assert result.pin_memory() is result


def test_shared_buffers_use_cpu_under_ambient_device() -> None:
    """Explicit CPU allocation survives a non-CPU ambient torch device."""
    graph = _collate(2)
    with torch.device("meta"):
        result = _PackedCollate[None](lambda _: graph)(None)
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
        collate_fn=_PackedCollate(_collate, pin_memory=True),
        multiprocessing_context="fork",
    )
    (data,) = loader
    assert data["node"].n_id.is_pinned()
    assert data["node"].tf.feat_dict[stype.numerical].is_pinned()
    assert data["node"].tf.feat_dict[stype.multicategorical].offset.is_pinned()
    assert data["node"].alias is data["node"].n_id
