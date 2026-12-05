# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Worker transport and dtype-level pinning for packed local batches."""

from __future__ import annotations

import os
import pickle
from dataclasses import replace

import pyarrow as pa
import pytest
import torch
from kumo_core.diskgraph.hetero_batch import unpack_hetero_batch
from kumo_core.diskgraph.packed_loader import (
    _allocate_shared_buffers,
    _PackedCollate,
    _PackedLoaderBatch,
)
from torch import Tensor
from torch.utils.data import DataLoader
from torch.utils.data._utils.pin_memory import pin_memory
from torch_frame import TensorFrame, stype
from torch_frame.data import MultiNestedTensor
from torch_geometric.data import HeteroData


def _collate(rows: int) -> HeteroData:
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


def test_collator_pickle_and_shared_allocation() -> None:
    """Return shared dtype bases through a picklable collator."""
    collate = pickle.loads(pickle.dumps(_PackedCollate(_collate)))
    envelope = collate(2)
    assert len(envelope.batch.buffers) == 2
    assert all(
        buffer.numel() == 0 or buffer.is_shared() for buffer in envelope.batch.buffers
    )
    assert _allocate_shared_buffers(()) == ()


@pytest.mark.parametrize("rows", [0, 3])
def test_real_worker_preserves_arrow_aliases_and_ragged(rows: int) -> None:
    """Retain encoded graph contents after real subprocess IPC."""
    loader = DataLoader(
        [rows],
        batch_size=None,
        num_workers=1,
        collate_fn=_PackedCollate(_collate),
        multiprocessing_context="fork",
    )
    # Exhausting the iterator also verifies normal PyTorch worker teardown.
    results = list(loader)
    envelope = results[0]
    assert isinstance(envelope, _PackedLoaderBatch)
    assert all(
        buffer.numel() == 0 or buffer.is_shared() for buffer in envelope.batch.buffers
    )
    data = unpack_hetero_batch(envelope.batch)
    assert isinstance(data, HeteroData)
    assert data.worker_pid != os.getpid()
    assert data["node"].n_id is data["node"].alias
    assert data["node"].pkey.equals(_collate(rows)["node"].pkey)
    torch.testing.assert_close(data["node"].n_id, torch.arange(rows))
    ragged = data["node"].tf.feat_dict[stype.multicategorical]
    assert ragged.num_rows == rows
    torch.testing.assert_close(ragged.offset, torch.arange(rows + 1))


def test_pytorch_pins_dtype_bases_before_reconstruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pin each physical buffer once and reconstruct views of pinned storage."""
    envelope = _PackedCollate(_collate)(3)
    pinned_bases: list[Tensor] = []

    def fake_pin(tensor: Tensor) -> Tensor:
        pinned_bases.append(tensor)
        return tensor.clone()

    monkeypatch.setattr(Tensor, "pin_memory", fake_pin)
    pinned = pin_memory(envelope)
    assert isinstance(pinned, _PackedLoaderBatch)
    assert pinned is not envelope
    assert pinned.batch.metadata is envelope.batch.metadata
    assert pinned.batch.layouts is envelope.batch.layouts
    assert len(pinned_bases) == len(envelope.batch.buffers) == 2
    assert all(
        actual is expected
        for actual, expected in zip(pinned_bases, envelope.batch.buffers, strict=True)
    )
    data = unpack_hetero_batch(pinned.batch)
    assert isinstance(data, HeteroData)
    assert data["node"].n_id is data["node"].alias
    assert data["node"].n_id.untyped_storage().data_ptr() in {
        buffer.untyped_storage().data_ptr() for buffer in pinned.batch.buffers
    }


def test_empty_graph() -> None:
    """Handle tensor-free graphs through the packed transport."""

    def empty_collate(batch: None) -> HeteroData:
        return HeteroData()

    empty = _PackedCollate(empty_collate)(None)
    assert empty.batch.buffers == ()
    assert isinstance(unpack_hetero_batch(empty.batch), HeteroData)


def test_decode_preserves_validation_error() -> None:
    """Propagate invalid packed layouts to the managed consumer."""
    envelope = _PackedCollate(_collate)(2)
    broken = _PackedLoaderBatch(replace(envelope.batch, buffers=()))
    with pytest.raises(ValueError):
        unpack_hetero_batch(broken.batch)


def test_shared_buffers_use_cpu_under_ambient_device() -> None:
    """Keep worker allocations on shared CPU storage under another device."""
    graph = _collate(2)

    with torch.device("meta"):
        envelope = _PackedCollate[None](lambda _: graph)(None)
        result = unpack_hetero_batch(envelope.batch)

    assert all(buffer.device.type == "cpu" for buffer in envelope.batch.buffers)
    assert all(buffer.is_shared() for buffer in envelope.batch.buffers)
    torch.testing.assert_close(result["node"].n_id, graph["node"].n_id)
