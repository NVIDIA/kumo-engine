# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack remote sampler tensors by dtype and restore writable receiver storage."""

from __future__ import annotations

import io
import math
import pickle
from enum import Enum
from types import FunctionType
from typing import TypeAlias, cast

import numpy as np
import torch
from ray.cloudpickle import CloudPickler
from torch import Tensor
from torch_geometric.data import HeteroData

from kumo_core.diskgraph.hetero_batch import _TENSOR_CONTAINERS, _map_tensors
from kumo_core.diskgraph.packed_loader import (
    _PackedHeteroData,
    as_packed_hetero_data,
)
from kumo_core.ray_runtime import get_ray
from kumo_core.ray_tensor_serialization import (
    _deserialize_tensor,
    _serialize_tensor,
    _TensorPayload,
)

_TensorReference: TypeAlias = tuple[int, int, int, tuple[int, ...]]
_BatchPayload: TypeAlias = tuple[bytes, tuple[_TensorPayload, ...]]


class _BatchPickler(CloudPickler):
    """Serialize graph state while replacing tensor objects with compact views."""

    def __init__(
        self, stream: io.BytesIO, packed_ids: set[int], *, pack_by_dtype: bool = True
    ) -> None:
        super().__init__(stream, protocol=pickle.HIGHEST_PROTOCOL)
        self.references: dict[int, _TensorReference] = {}
        self.groups: list[list[Tensor]] = []
        self.lengths: list[int] = []
        self.packed_ids = packed_ids
        self.pack_by_dtype = pack_by_dtype
        self.opaque_metadata = False
        self.dtype_indices: dict[torch.dtype, int] = {}

    def persistent_id(self, value: object) -> _TensorReference | None:
        """Record each dense CPU tensor once, preserving repeated references.

        Args:
            value: Object visited by the metadata pickler.

        Returns:
            Tensor identity, dtype-buffer index, offset and shape, or None.

        Raises:
            ValueError: If a tensor cannot be represented as detached CPU values.
        """
        if not isinstance(value, Tensor):
            return None
        identity = id(value)
        if identity in self.references:
            return self.references[identity]
        if (
            value.device.type != "cpu"
            or value.layout != torch.strided
            or value.is_quantized
            or value.is_nested
            or value.requires_grad
        ):
            raise ValueError("Ray sampling tensors must be detached, dense CPU tensors")
        packable = self.pack_by_dtype and identity in self.packed_ids
        index = self.dtype_indices.get(value.dtype) if packable else None
        if index is None:
            index = len(self.groups)
            self.groups.append([])
            self.lengths.append(0)
            if packable:
                self.dtype_indices[value.dtype] = index
        reference = (
            len(self.references),
            index,
            self.lengths[index],
            tuple(value.shape),
        )
        self.references[identity] = reference
        self.groups[index].append(value)
        self.lengths[index] += value.numel()
        return reference

    def reducer_override(
        self, value: object
    ) -> tuple[type[HeteroData], tuple[()], dict[str, object]]:
        """Omit receiver-local storage records when forwarding a packed graph.

        Args:
            value: Object considered for ordinary pickle reduction.

        Returns:
            Native graph construction and state, or NotImplemented.
        """
        if type(value) in (HeteroData, _PackedHeteroData):
            state = vars(value).copy()
            state.pop("_packed_storages", None)
            return HeteroData, (), state
        if not isinstance(value, (*_TENSOR_CONTAINERS, type, Enum)) and (
            isinstance(value, FunctionType)
            or bool(getattr(value, "__dict__", None))
            or bool(getattr(type(value), "__slots__", None))
            or (isinstance(value, tuple) and type(value) is not tuple)
            or (isinstance(value, np.ndarray) and value.dtype.hasobject)
        ):
            self.opaque_metadata = True
        return super().reducer_override(value)


def _serialize_batch(data: HeteroData) -> _BatchPayload:
    """Pack graph tensor values by dtype while preserving native metadata.

    Graphs with opaque Python metadata use independent tensor buffers because
    the model-input traversal cannot rebind hidden aliases during pinning. This
    preserves bounded storage ownership for retained custom metadata.

    Args:
        data: Read-only sampler graph, including TorchFrame and Arrow metadata.

    Returns:
        Pickled graph metadata and NumPy-backed dtype buffers for Ray transport.

    Raises:
        ValueError: If a tensor is not detached, dense CPU data.
        pickle.PicklingError: If graph metadata cannot be pickled.
    """
    packed_ids: set[int] = set()

    def record(tensor: Tensor) -> Tensor:
        packed_ids.add(id(tensor))
        return tensor

    _map_tensors(data, record)
    with io.BytesIO() as stream:
        pickler = _BatchPickler(stream, packed_ids)
        pickler.dump(data)
        if pickler.opaque_metadata:
            stream.seek(0)
            stream.truncate()
            pickler = _BatchPickler(stream, packed_ids, pack_by_dtype=False)
            pickler.dump(data)
        metadata = stream.getvalue()
    buffers = []
    for tensors, elements in zip(pickler.groups, pickler.lengths, strict=True):
        buffer = torch.empty(elements, dtype=tensors[0].dtype, device="cpu")
        offset = 0
        for tensor in tensors:
            view = buffer.narrow(0, offset, tensor.numel()).view(tensor.shape)
            view.copy_(tensor)
            offset += tensor.numel()
        buffers.append(_serialize_tensor(buffer))
    return metadata, tuple(buffers)


class _BatchUnpickler(pickle.Unpickler):
    """Restore graph tensor views into independently owned dtype buffers."""

    def __init__(self, stream: io.BytesIO, buffers: tuple[Tensor, ...]) -> None:
        super().__init__(stream)
        self.buffers = buffers
        self.tensors: dict[int, Tensor] = {}
        self.references: dict[int, _TensorReference] = {}

    def persistent_load(self, reference: object) -> Tensor:
        """Validate a tensor reference and reconstruct its contiguous logical view.

        Args:
            reference: Tensor identity, dtype-buffer index, offset and shape.

        Returns:
            A writable tensor sharing the receiver-owned dtype buffer.

        Raises:
            ValueError: If the reference has an invalid shape, index, or bounds.
        """
        if not isinstance(reference, tuple) or len(reference) != 4:
            raise ValueError("Invalid packed tensor reference")
        identity, index, offset, shape = reference
        if (
            any(type(value) is not int for value in (identity, index, offset))
            or identity < 0
            or not 0 <= index < len(self.buffers)
            or offset < 0
            or not isinstance(shape, tuple)
            or any(type(size) is not int or size < 0 for size in shape)
        ):
            raise ValueError("Invalid packed tensor reference")
        elements = math.prod(shape)
        if offset + elements > self.buffers[index].numel():
            raise ValueError("Packed tensor view exceeds its dtype buffer")
        if identity in self.references and self.references[identity] != reference:
            raise ValueError("Conflicting packed tensor identity")
        if identity not in self.tensors:
            self.references[identity] = reference
            self.tensors[identity] = (
                self.buffers[index].narrow(0, offset, elements).view(shape)
            )
        return self.tensors[identity]


def _deserialize_batch(payload: _BatchPayload) -> HeteroData:
    """Copy Ray arrays into writable dtype buffers and restore a packed graph.

    Args:
        payload: Metadata bytes and NumPy-backed dtype buffers from the actor.

    Returns:
        Packed HeteroData supporting storage-level pinning and async CUDA copies.
        No returned tensor retains a Ray object-store allocation.

    Raises:
        ValueError: If buffers or tensor references are invalid.
        TypeError: If metadata does not contain HeteroData.
        pickle.UnpicklingError: If graph metadata is malformed.
    """
    metadata, arrays = payload
    buffers = tuple(_deserialize_tensor(array) for array in arrays)
    if any(buffer.ndim != 1 for buffer in buffers):
        raise ValueError("Packed dtype buffers must be one-dimensional")
    with io.BytesIO(metadata) as stream:
        data = _BatchUnpickler(stream, buffers).load()
    if not isinstance(data, HeteroData):
        raise TypeError("Packed Ray payload did not contain HeteroData")
    return as_packed_hetero_data(cast(HeteroData, data))


def register_ray_batch_serializer() -> None:
    """Register packed sampler graph transport in an initialized Ray process.

    Actors register this codec before returning encoded graphs. Ray transports
    each dtype's NumPy array out of band and includes the reconstruction callback,
    so trainers do not need process-global serializer registration. Decoding
    copies the buffers into writable CPU storage; the loader subsequently
    pins those storages using PyTorch's caching allocator before GPU transfer.

    Raises:
        ModuleNotFoundError: Ray is not installed.
        RuntimeError: Ray is uninitialized or serializer registration fails.
    """
    ray = get_ray(require_initialized=True)
    ray.util.register_serializer(
        HeteroData, serializer=_serialize_batch, deserializer=_deserialize_batch
    )
