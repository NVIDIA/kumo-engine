# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coalesce CPU graph tensors while retaining native HeteroData pickling."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import torch
from torch import Tensor
from torch_frame import TensorFrame
from torch_frame.data import MultiEmbeddingTensor, MultiNestedTensor
from torch_geometric.data import HeteroData
from torch_geometric.data.storage import BaseStorage

_TENSOR_CONTAINERS = (
    HeteroData,
    BaseStorage,
    TensorFrame,
    MultiNestedTensor,
    MultiEmbeddingTensor,
)


def _map_tensors(data: HeteroData, transform: Callable[[Tensor], Tensor]) -> None:
    """Transform tensor leaves once, preserving shared containers and aliases."""
    memo: dict[int, tuple[object, object]] = {}

    def visit(value: object) -> object:
        identity = id(value)
        if identity in memo:
            return memo[identity][1]
        if isinstance(value, Tensor):
            result = transform(value)
            memo[identity] = (value, result)
            return result
        if isinstance(value, dict):
            memo[identity] = (value, value)
            for key, item in value.items():
                value[key] = visit(item)
        elif isinstance(value, list):
            memo[identity] = (value, value)
            for index, item in enumerate(value):
                value[index] = visit(item)
        elif type(value) is tuple:
            items = tuple(visit(item) for item in value)
            # A mutable child may have visited this tuple through a cycle.
            if identity in memo:
                return memo[identity][1]
            result_tuple = (
                value
                if all(a is b for a, b in zip(items, value, strict=True))
                else items
            )
            memo[identity] = (value, result_tuple)
            return result_tuple
        elif isinstance(value, _TENSOR_CONTAINERS):
            memo[identity] = (value, value)
            visit(vars(value))
        return value

    # Traversing graph/store state also covers private runtime tensor fields.
    visit(data)


def coalesce_hetero_batch(data: HeteroData) -> HeteroData:
    """Replace graph tensors in place with views of shared CPU dtype buffers.

    Tensor values are copied once into one buffer per dtype. Repeated tensor
    objects retain identity; distinct views become independent contiguous slices.
    Builtin dictionaries, lists, tuples and TorchFrame containers are traversed.
    Other metadata objects are retained for ordinary PyG/PyTorch pickling.
    Callers must keep the graph read-only until asynchronous delivery completes.

    Args:
        data: Worker-owned graph whose tensor leaves are dense CPU tensors.

    Returns:
        The same graph, with tensors owning their shared backing storage.

    Raises:
        TypeError: If data is not a HeteroData graph.
        ValueError: If a tensor is non-CPU, sparse, nested, quantized, or requires
            gradients. Validation finishes before tensor references are replaced.
    """
    if not isinstance(data, HeteroData):
        raise TypeError("Expected a HeteroData graph")
    groups: dict[torch.dtype, list[Tensor]] = defaultdict(list)

    def collect(tensor: Tensor) -> Tensor:
        if (
            tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.is_nested
            or tensor.is_quantized
            or tensor.requires_grad
        ):
            raise ValueError(
                "Batch tensors must be dense CPU tensors without gradients"
            )
        groups[tensor.dtype].append(tensor)
        return tensor

    _map_tensors(data, collect)
    replacements: dict[int, Tensor] = {}
    for dtype, tensors in groups.items():
        elements = sum(tensor.numel() for tensor in tensors)
        buffer = torch.empty(0, dtype=dtype, device="cpu")
        # Sharing a full private allocation would copy its unused contents first.
        storage = torch.UntypedStorage._new_shared(
            elements * buffer.element_size(), device="cpu"
        )
        buffer.set_(storage, 0, (elements,), (1,))
        offset = 0
        for tensor in tensors:
            view = buffer.narrow(0, offset, tensor.numel()).view(tensor.shape)
            view.copy_(tensor)
            replacements[id(tensor)] = view
            offset += tensor.numel()
    _map_tensors(data, lambda tensor: replacements[id(tensor)])
    return data


def _pin_hetero_batch(data: HeteroData) -> None:
    """Pin each backing storage once and rebind all graph views in place."""
    buffers: dict[tuple[torch.dtype, int], Tensor] = {}

    def pin(tensor: Tensor) -> Tensor:
        storage = tensor.untyped_storage()
        key = (tensor.dtype, storage._cdata)
        if key not in buffers:
            base = tensor.as_strided(
                (storage.nbytes() // tensor.element_size(),), (1,), storage_offset=0
            )
            buffers[key] = base.pin_memory()
        return buffers[key].as_strided(
            tensor.shape, tensor.stride(), storage_offset=tensor.storage_offset()
        )

    _map_tensors(data, pin)
