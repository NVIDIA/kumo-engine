# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dtype-coalesced NumPy transport and reconstruction without tensor copies."""

import gc
import sys
import warnings
from dataclasses import replace

import numpy as np
import pytest
import torch
from kumo_core.diskgraph.hetero_wire import pack_python_hetero, unpack_python_hetero
from numpy.typing import NDArray
from torch_geometric.data import HeteroData


def _graph() -> HeteroData:
    graph = HeteroData()
    graph["node"].num_nodes = 2
    graph["node"].n_id = torch.tensor([2, 3])
    graph["node"].batch = torch.tensor([0, 1])
    graph["node"].value = torch.tensor([1.5, 2.5])
    return graph


def test_buffer_count_depends_on_dtypes_not_tensor_count() -> None:
    """One hundred logical tensors share one physical dtype allocation."""
    graph = _graph()
    for index in range(100):
        graph["node"][f"feature_{index}"] = torch.ones(2)
    metadata, buffers = pack_python_hetero(graph)
    assert len(buffers) == 2 and len(metadata.layouts) == 103
    assert (
        len(
            {
                layout.buffer
                for layout in metadata.layouts
                if layout.dtype == torch.float32
            }
        )
        == 1
    )
    assert (
        len(
            {
                layout.buffer
                for layout in metadata.layouts
                if layout.dtype == torch.int64
            }
        )
        == 1
    )
    result = unpack_python_hetero(metadata, buffers)
    assert any(np.shares_memory(result["node"].feature_99.numpy(), b) for b in buffers)
    assert not any(np.shares_memory(graph["node"].value.numpy(), b) for b in buffers)


@pytest.mark.parametrize(
    "dtype", [torch.bool, torch.int32, torch.float16, torch.bfloat16, torch.complex64]
)
def test_wire_preserves_numeric_dtypes(dtype: torch.dtype) -> None:
    """Raw byte views retain numeric types, including NumPy-incompatible bfloat16."""
    graph = HeteroData()
    graph["node"].values = torch.tensor([0, 1], dtype=dtype)
    graph["node"].scalar = torch.tensor(1, dtype=dtype)
    graph["node"].empty = torch.empty((0, 3), dtype=dtype)
    metadata, buffers = pack_python_hetero(graph)
    assert len(buffers) == 1 and buffers[0].dtype == np.uint8
    result = unpack_python_hetero(metadata, buffers)
    for key in ("values", "scalar", "empty"):
        assert result["node"][key].dtype == dtype
        torch.testing.assert_close(result["node"][key], graph["node"][key])


def test_received_views_keep_readonly_storage_and_aliases_alive() -> None:
    """Ray-style buffers can outlive the response while preserving tensor aliases."""
    graph = _graph()
    graph.shared = graph["node"].n_id
    metadata, buffers = pack_python_hetero(graph)
    for buffer in buffers:
        buffer.flags.writeable = False
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="The given NumPy array is not writable"
        )
        result = unpack_python_hetero(metadata, buffers)
    assert result.shared is result["node"].n_id
    assert any(np.shares_memory(result.shared.numpy(), b) for b in buffers)
    del graph, metadata, buffers
    gc.collect()
    assert result.shared.tolist() == [2, 3]


def test_wire_rejects_non_native_byte_order() -> None:
    """Raw bytes cannot silently change values between different host byte orders."""
    metadata, buffers = pack_python_hetero(_graph())
    metadata = replace(
        metadata, byteorder="big" if sys.byteorder == "little" else "little"
    )
    with pytest.raises(ValueError, match="byte order"):
        unpack_python_hetero(metadata, buffers)


@pytest.mark.parametrize(
    "failure",
    ["dtype", "rank", "stride", "alignment", "capacity", "overlap", "quantized"],
)
def test_wire_rejects_invalid_physical_buffers(failure: str) -> None:
    """Reject malformed physical storage before interpreting logical tensor views."""
    metadata, buffers = pack_python_hetero(_graph())
    if failure == "dtype":
        buffers[0] = buffers[0].astype(np.int8)
    elif failure == "rank":
        buffers[0] = buffers[0].reshape(2, -1)
    elif failure == "stride":
        buffers[0] = buffers[0][::2]
    elif failure == "alignment":
        buffers[0] = np.zeros(buffers[0].size + 1, dtype=np.uint8)[1:]
    elif failure == "capacity":
        buffers[0] = buffers[0][:-1]
    elif failure == "overlap":
        storage: NDArray[np.uint8] = np.zeros(
            max(b.size for b in buffers), dtype=np.uint8
        )
        buffers = [storage[: b.size] for b in buffers]
    else:
        metadata = replace(metadata, dtypes=(torch.qint8, *metadata.dtypes[1:]))
    with pytest.raises((TypeError, ValueError)):
        unpack_python_hetero(metadata, buffers)
