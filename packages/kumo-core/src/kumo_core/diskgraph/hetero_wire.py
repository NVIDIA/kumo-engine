# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dtype-coalesced heterogeneous graph buffers for Ray's NumPy transport."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from torch_geometric.data import HeteroData

from kumo_core.diskgraph.hetero_batch import (
    HeteroBatchMetadata,
    PackedHeteroBatch,
    TensorLayout,
    pack_hetero_batch,
    unpack_hetero_batch,
)

TensorBuffer: TypeAlias = NDArray[np.uint8]
_GRAPH_WIRE_VERSION = 2
_QUANTIZED_DTYPES = frozenset(
    (torch.qint8, torch.quint8, torch.qint32, torch.quint4x2, torch.quint2x4)
)


@dataclass(frozen=True, slots=True)
class HeteroMetadata:
    """Graph structure and views into one physical allocation per Torch dtype.

    Args:
        version: Graph wire schema version.
        graph: Transport-independent graph and feature metadata.
        layouts: Logical tensor offsets, shapes, and buffer indices.
        dtypes: Torch dtype for each physical NumPy byte buffer.
        byteorder: Producer byte order, which must match the consumer.
    """

    version: int
    graph: HeteroBatchMetadata
    layouts: tuple[TensorLayout, ...]
    dtypes: tuple[torch.dtype, ...]
    byteorder: Literal["little", "big"]


def pack_python_hetero(data: HeteroData) -> tuple[HeteroMetadata, list[TensorBuffer]]:
    """Coalesce CPU tensors by dtype and expose their storage as NumPy bytes.

    Args:
        data: CPU graph supported by the shared heterogeneous batch packer.

    Returns:
        Typed metadata and one flat NumPy byte view per Torch dtype. Packing
        copies each unique logical tensor once; exposing the buffers adds no copy.
        Byte views also support Torch dtypes without a NumPy equivalent.

    Raises:
        TypeError: The input is not HeteroData.
        ValueError: Tensor placement, layout, or graph structure is invalid.
        NotImplementedError: A graph attribute has an unsupported Python type.
    """
    packed = pack_hetero_batch(data)
    metadata = HeteroMetadata(
        _GRAPH_WIRE_VERSION,
        packed.metadata,
        packed.layouts,
        tuple(buffer.dtype for buffer in packed.buffers),
        sys.byteorder,
    )
    return metadata, [buffer.view(torch.uint8).numpy() for buffer in packed.buffers]


def unpack_python_hetero(
    metadata: HeteroMetadata, buffers: list[TensorBuffer]
) -> HeteroData:
    """Reconstruct CPU tensor views directly from dtype-coalesced Ray buffers.

    Args:
        metadata: Typed structure and tensor layouts emitted by the packer.
        buffers: Flat byte arrays, potentially read-only Ray object-store views.
            Consumers must clone before writing into received tensor storage.

    Returns:
        Graph containers whose tensor views retain the received NumPy owners.
        Neither tensor values nor dtype buffers are copied during reconstruction.

    Raises:
        TypeError: Metadata, dtype, or buffer types are invalid.
        ValueError: Versions, alignment, capacities, or graph layouts differ.
    """
    if not isinstance(metadata, HeteroMetadata) or not isinstance(buffers, list):
        raise TypeError("Heterogeneous wire requires HeteroMetadata and a buffer list")
    if type(metadata.version) is not int or metadata.version != _GRAPH_WIRE_VERSION:
        raise ValueError("Unsupported heterogeneous wire version")
    if metadata.byteorder != sys.byteorder:
        raise ValueError("Heterogeneous buffer byte order differs from this host")
    if not isinstance(metadata.dtypes, tuple) or len(metadata.dtypes) != len(buffers):
        raise ValueError("Heterogeneous buffer count differs from dtype metadata")
    tensors: list[torch.Tensor] = []
    for dtype, array in zip(metadata.dtypes, buffers, strict=True):
        if not isinstance(dtype, torch.dtype):
            raise TypeError("Expected a Torch buffer dtype")
        if dtype in _QUANTIZED_DTYPES:
            raise ValueError("Quantized wire buffers are unsupported")
        if (
            not isinstance(array, np.ndarray)
            or array.dtype != np.uint8
            or array.ndim != 1
            or not array.flags.c_contiguous
        ):
            raise TypeError("Expected contiguous one-dimensional NumPy byte buffers")
        if array.size % dtype.itemsize or (
            array.size and array.ctypes.data % dtype.itemsize
        ):
            raise ValueError(
                "Heterogeneous buffer size or alignment differs from dtype"
            )
        tensors.append(torch.from_numpy(array).view(dtype))
    return unpack_hetero_batch(
        PackedHeteroBatch(metadata.graph, metadata.layouts, tuple(tensors))
    )
