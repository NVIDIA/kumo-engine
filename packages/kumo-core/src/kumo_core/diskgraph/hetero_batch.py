# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Describe heterogeneous CPU batches and coalesce their tensors by dtype."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from itertools import pairwise
from typing import Literal, TypeAlias, cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import torch
from kumoapi.typing import Stype
from torch import Tensor
from torch_frame import TensorFrame, stype
from torch_frame.data import MultiEmbeddingTensor, MultiNestedTensor
from torch_frame.typing import TensorData
from torch_geometric.data import HeteroData

_SCHEMA_VERSION = 2
_FEATURE_NAMES = frozenset(kind.value for kind in Stype)


@dataclass(frozen=True, slots=True)
class TensorReference:
    """Identify one logical tensor; repeated references retain object identity.

    Args:
        index: Position in the logical batch's tensor tuple.
    """

    index: int


@dataclass(frozen=True, slots=True)
class _SequenceMetadata:
    items: tuple[MetadataValue, ...]
    is_tuple: bool


@dataclass(frozen=True, slots=True)
class _MappingMetadata:
    items: tuple[tuple[MetadataKey, MetadataValue], ...]


@dataclass(frozen=True, slots=True)
class _FrameMetadata:
    features: _MappingMetadata
    columns: _MappingMetadata
    target: MetadataValue
    rows: int
    extras: _MappingMetadata


@dataclass(frozen=True, slots=True)
class _NestedMetadata:
    kind: Literal["nested", "embedding"]
    rows: int
    columns: int
    values: TensorReference
    offset: TensorReference


MetadataKey: TypeAlias = (
    str
    | int
    | float
    | complex
    | bool
    | bytes
    | None
    | Enum
    | np.generic
    | tuple["MetadataKey", ...]
)
MetadataLeaf: TypeAlias = (
    str
    | int
    | float
    | complex
    | bool
    | bytes
    | None
    | Enum
    | np.generic
    | npt.NDArray[np.generic]
    | pa.Array
    | pa.ChunkedArray
    | pa.Table
    | pa.RecordBatch
)
MetadataValue: TypeAlias = (
    MetadataLeaf
    | TensorReference
    | _SequenceMetadata
    | _MappingMetadata
    | _FrameMetadata
    | _NestedMetadata
)


@dataclass(frozen=True, slots=True)
class HeteroBatchMetadata:
    """Transport-independent node, edge and global-store structure.

    Args:
        version: Structure schema version, independent of transport framing.
        globals: Global HeteroData attributes.
        nodes: Ordered node names and their attributes.
        edges: Ordered edge-type triples and their attributes.

    Containers are snapshots. Arrow and NumPy metadata buffers are borrowed;
    callers must keep mutable metadata read-only throughout delivery.
    """

    version: int
    globals: _MappingMetadata
    nodes: tuple[tuple[str, _MappingMetadata], ...]
    edges: tuple[tuple[tuple[str, str, str], _MappingMetadata], ...]


@dataclass(frozen=True, slots=True)
class HeteroBatch:
    """Logical batch with original tensor objects and separate metadata.

    Args:
        metadata: Structure produced by :func:`describe_hetero_batch`.
        tensors: Unique dense CPU tensors in reference order, without copying.
    """

    metadata: HeteroBatchMetadata
    tensors: tuple[Tensor, ...]


@dataclass(frozen=True, slots=True)
class BufferRequirement:
    """Minimum allocation for a single dtype.

    Args:
        dtype: Required Torch dtype.
        elements: Minimum one-dimensional tensor length, in elements.
    """

    dtype: torch.dtype
    elements: int


@dataclass(frozen=True, slots=True)
class TensorLayout:
    """Locate one logical tensor inside a dtype buffer.

    Args:
        buffer: Physical buffer index; shared by tensors of the same dtype.
        offset: Starting element offset, not a byte offset.
        shape: Original tensor dimensions, including empty or scalar shapes.
        dtype: Required physical buffer dtype.
    """

    buffer: int
    offset: int
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True, slots=True)
class PackedHeteroBatch:
    """Batch metadata, logical tensor layouts and dtype-coalesced CPU storage.

    Args:
        metadata: Transport-independent graph metadata.
        layouts: One physical descriptor per logical tensor reference.
        buffers: One flat CPU buffer per dtype, possibly with spare capacity.

    Restored tensors retain storage ownership. Allocator callers are responsible
    for leases: retaining a view does not prevent a pool overwriting its storage.
    """

    metadata: HeteroBatchMetadata
    layouts: tuple[TensorLayout, ...]
    buffers: tuple[Tensor, ...]


BufferAllocator: TypeAlias = Callable[
    [tuple[BufferRequirement, ...]], tuple[Tensor, ...]
]
_LEAF_TYPES = (
    str,
    int,
    float,
    complex,
    bool,
    bytes,
    type(None),
    Enum,
    np.generic,
    np.ndarray,
    pa.Array,
    pa.ChunkedArray,
    pa.Table,
    pa.RecordBatch,
)
_FRAME_FIELDS = {"feat_dict", "col_names_dict", "y", "_num_rows", "_col_to_stype_idx"}


def _check_tensor(tensor: Tensor) -> None:
    """Reject tensor layouts unsuitable for read-only CPU batch transport."""
    if (
        not isinstance(tensor, Tensor)
        or tensor.device.type != "cpu"
        or tensor.layout != torch.strided
        or tensor.is_quantized
        or tensor.is_nested
        or tensor.requires_grad
    ):
        raise ValueError("Batch tensors must be dense CPU tensors without gradients")


def _key(value: object) -> MetadataKey:
    """Validate dictionary keys without replacing enum or tuple identities."""
    if isinstance(value, tuple):
        return tuple(_key(item) for item in value)
    if isinstance(value, (str, int, float, complex, bool, bytes, Enum, np.generic)):
        return value
    if value is None:
        return None
    raise NotImplementedError(f"Unsupported batch metadata key: {type(value).__name__}")


class _Encoder:
    """Collect tensor references and snapshot supported metadata containers."""

    def __init__(self) -> None:
        self.tensors: list[Tensor] = []
        self.indices: dict[int, TensorReference] = {}
        self.active: set[int] = set()

    def reference(self, tensor: Tensor) -> TensorReference:
        """Validate and register a tensor once, preserving repeated identities."""
        identity = id(tensor)
        if identity not in self.indices:
            _check_tensor(tensor)
            self.indices[identity] = TensorReference(len(self.tensors))
            self.tensors.append(tensor)
        return self.indices[identity]

    def mapping(self, values: dict[object, object]) -> _MappingMetadata:
        """Snapshot dictionary entries while retaining their iteration order."""
        return _MappingMetadata(
            tuple((_key(k), self.encode(v)) for k, v in values.items())
        )

    def encode(self, value: object) -> MetadataValue:
        """Encode feature containers, nested metadata and tensor references."""
        if isinstance(value, Tensor):
            return self.reference(value)
        if isinstance(value, _LEAF_TYPES):
            return cast(MetadataLeaf, value)
        identity = id(value)
        if identity in self.active:
            raise ValueError("Cyclic batch metadata is unsupported")
        self.active.add(identity)
        try:
            if isinstance(value, dict):
                return self.mapping(value)
            if isinstance(value, (list, tuple)):
                return _SequenceMetadata(
                    tuple(self.encode(v) for v in value), isinstance(value, tuple)
                )
            if isinstance(value, TensorFrame):
                return _FrameMetadata(
                    self.mapping(cast(dict[object, object], value.feat_dict)),
                    self.mapping(cast(dict[object, object], value.col_names_dict)),
                    self.encode(value.y),
                    value.num_rows,
                    self.mapping(
                        {k: v for k, v in vars(value).items() if k not in _FRAME_FIELDS}
                    ),
                )
            if isinstance(value, (MultiNestedTensor, MultiEmbeddingTensor)):
                if set(vars(value)) - {"num_rows", "num_cols", "values", "offset"}:
                    raise NotImplementedError(
                        "Extra nested-tensor attributes are unsupported"
                    )
                return _NestedMetadata(
                    "nested" if isinstance(value, MultiNestedTensor) else "embedding",
                    value.num_rows,
                    value.num_cols,
                    self.reference(value.values),
                    self.reference(value.offset),
                )
        finally:
            self.active.remove(identity)
        raise NotImplementedError(
            f"Unsupported batch attribute: {type(value).__name__}"
        )


def describe_hetero_batch(data: HeteroData) -> HeteroBatch:
    """Extract reusable graph metadata and tensor references without copying.

    Args:
        data: CPU graph with TensorFrame features and supported metadata values.

    Returns:
        Structure snapshot and unique original tensors, usable without packing.

    Raises:
        TypeError: If data is not HeteroData.
        ValueError: If tensor placement/layout or graph structure is invalid.
        NotImplementedError: If an attribute has an unsupported Python type.
    """
    if not isinstance(data, HeteroData):
        raise TypeError("Expected HeteroData")
    encoder = _Encoder()
    metadata = HeteroBatchMetadata(
        _SCHEMA_VERSION,
        encoder.mapping(dict(data._global_store.items())),
        tuple(
            (name, encoder.mapping(dict(data[name].items())))
            for name in data.node_types
        ),
        tuple(
            (
                edge,
                encoder.mapping(
                    dict(data[edge].items())
                    | (
                        {"_orig_edge_index": data[edge]._orig_edge_index}
                        if hasattr(data[edge], "_orig_edge_index")
                        else {}
                    )
                ),
            )
            for edge in data.edge_types
        ),
    )
    _check_structure(metadata)
    return HeteroBatch(metadata, tuple(encoder.tensors))


def _nonnegative(value: object) -> bool:
    """Accept nonnegative Python integers, excluding Boolean sentinels."""
    return type(value) is int and value >= 0


def _check_structure(metadata: HeteroBatchMetadata) -> None:
    """Validate schema version, unique stores and declared edge endpoints."""
    if not isinstance(metadata, HeteroBatchMetadata):
        raise TypeError("Expected HeteroBatchMetadata")
    if type(metadata.version) is not int or metadata.version != _SCHEMA_VERSION:
        raise ValueError("Unsupported heterogeneous batch version")
    if not isinstance(metadata.nodes, tuple) or not isinstance(metadata.edges, tuple):
        raise TypeError("Graph stores must use immutable tuples")
    nodes: set[str] = set()
    for name, _ in metadata.nodes:
        if not isinstance(name, str) or name in nodes:
            raise ValueError("Invalid or duplicate node name")
        nodes.add(name)
    edges: set[tuple[str, str, str]] = set()
    for edge, _ in metadata.edges:
        if (
            not isinstance(edge, tuple)
            or len(edge) != 3
            or not all(isinstance(name, str) for name in edge)
            or edge in edges
            or edge[0] not in nodes
            or edge[2] not in nodes
        ):
            raise ValueError("Invalid edge type or undeclared endpoint")
        edges.add(edge)


class _Decoder:
    """Restore metadata containers using cached logical tensor objects."""

    def __init__(self, tensors: tuple[Tensor, ...]) -> None:
        self.tensors = tensors
        self.used: set[int] = set()

    def mapping(self, metadata: _MappingMetadata) -> dict[MetadataKey, object]:
        """Decode entries, rejecting duplicate or invalid keys."""
        if not isinstance(metadata, _MappingMetadata) or not isinstance(
            metadata.items, tuple
        ):
            raise TypeError("Expected mapping metadata")
        result: dict[MetadataKey, object] = {}
        for key, value in metadata.items:
            key = _key(key)
            if key in result:
                raise ValueError("Duplicate batch metadata key")
            result[key] = self.decode(value)
        return result

    def decode(self, value: MetadataValue) -> object:
        """Resolve references and reconstruct supported frame/metadata objects."""
        if isinstance(value, TensorReference):
            if not _nonnegative(value.index) or value.index >= len(self.tensors):
                raise ValueError("Invalid logical tensor reference")
            self.used.add(value.index)
            return self.tensors[value.index]
        if isinstance(value, _MappingMetadata):
            return self.mapping(value)
        if isinstance(value, _SequenceMetadata):
            if not isinstance(value.items, tuple) or type(value.is_tuple) is not bool:
                raise ValueError("Invalid sequence metadata")
            items = tuple(self.decode(item) for item in value.items)
            return items if value.is_tuple else list(items)
        if isinstance(value, _FrameMetadata):
            if not _nonnegative(value.rows):
                raise ValueError("Invalid feature row count")
            features = self.mapping(value.features)
            columns = self.mapping(value.columns)
            for kind, names in columns.items():
                if not isinstance(kind, (Stype, stype)) and not (
                    isinstance(kind, str) and kind in _FEATURE_NAMES
                ):
                    raise ValueError("Unknown TensorFrame feature kind")
                if not isinstance(names, list) or any(
                    not isinstance(n, str) for n in names
                ):
                    raise ValueError("TensorFrame column names must be string lists")
            for feature in features.values():
                if isinstance(feature, dict):
                    if any(
                        not isinstance(k, str) or not isinstance(v, MultiNestedTensor)
                        for k, v in feature.items()
                    ):
                        raise ValueError("Invalid tokenized feature dictionary")
                elif not isinstance(
                    feature, (Tensor, MultiNestedTensor, MultiEmbeddingTensor)
                ):
                    raise TypeError("Unsupported TensorFrame feature value")
            target = self.decode(value.target)
            if target is not None and not isinstance(target, Tensor):
                raise TypeError("TensorFrame target must be a tensor or None")
            try:
                frame = TensorFrame(
                    cast(dict[stype, TensorData], features),
                    cast(dict[stype, list[str]], columns),
                    y=target,
                    num_rows=value.rows,
                )
            except (
                AssertionError,
                AttributeError,
                KeyError,
                TypeError,
                ValueError,
            ) as error:
                raise ValueError("Invalid TensorFrame feature layout") from error
            extras = self.mapping(value.extras)
            if any(not isinstance(key, str) or key in _FRAME_FIELDS for key in extras):
                raise ValueError("Invalid extra TensorFrame attribute")
            for key, item in extras.items():
                setattr(frame, cast(str, key), item)
            return frame
        if isinstance(value, _NestedMetadata):
            if (
                not _nonnegative(value.rows)
                or not _nonnegative(value.columns)
                or value.kind not in ("nested", "embedding")
            ):
                raise ValueError("Invalid nested tensor metadata")
            values, offset = self.decode(value.values), self.decode(value.offset)
            if not isinstance(values, Tensor) or not isinstance(offset, Tensor):
                raise TypeError("Nested values and offsets must be tensors")
            if offset.dtype != torch.int64 or offset.ndim != 1:
                raise ValueError("Nested offsets must be one-dimensional int64")
            nested = value.kind == "nested"
            empty_embedding = not nested and values.ndim == 1 and values.numel() == 0
            if (nested and values.ndim != 1) or (
                not nested
                and not empty_embedding
                and (values.ndim != 2 or values.shape[0] != value.rows)
            ):
                raise ValueError("Invalid nested tensor value shape")
            expected = value.rows * value.columns + 1 if nested else value.columns + 1
            offsets = offset.numpy(force=True)
            if len(offsets) != expected:
                raise ValueError("Invalid nested tensor offset count")
            if empty_embedding:
                valid_end = value.rows == 0 or offsets[-1] == 0
            else:
                end = values.numel() if nested else values.shape[1]
                valid_end = offsets[-1] == end
            if offsets[0] != 0 or not valid_end or np.any(offsets[1:] < offsets[:-1]):
                raise ValueError("Invalid nested tensor offsets")
            constructor = MultiNestedTensor if nested else MultiEmbeddingTensor
            try:
                return constructor(value.rows, value.columns, values, offset)
            except (AssertionError, IndexError, TypeError, ValueError) as error:
                raise ValueError("Invalid nested tensor layout") from error
        if isinstance(value, _LEAF_TYPES):
            return value
        raise TypeError("Unsupported batch metadata value")


def restore_hetero_batch(batch: HeteroBatch) -> HeteroData:
    """Rebuild graph containers around logical tensor objects without copying.

    Args:
        batch: Metadata and CPU tensors, including remote-transport results.

    Returns:
        New graph containers retaining the input tensor and metadata owners.

    Raises:
        TypeError: If container types are unsupported.
        ValueError: If schema, references, tensors or feature layouts are invalid.
    """
    if not isinstance(batch, HeteroBatch) or not isinstance(batch.tensors, tuple):
        raise TypeError("Expected HeteroBatch with a tensor tuple")
    _check_structure(batch.metadata)
    for tensor in batch.tensors:
        _check_tensor(tensor)
    decoder = _Decoder(batch.tensors)
    stores: list[
        tuple[str | tuple[str, str, str] | None, dict[MetadataKey, object]]
    ] = [(None, decoder.mapping(batch.metadata.globals))]
    stores.extend(
        (name, decoder.mapping(attributes)) for name, attributes in batch.metadata.nodes
    )
    stores.extend(
        (edge, decoder.mapping(attributes)) for edge, attributes in batch.metadata.edges
    )
    if decoder.used != set(range(len(batch.tensors))):
        raise ValueError("Unreferenced logical tensors")
    if any(not isinstance(key, str) for _, attrs in stores for key in attrs):
        raise ValueError("Graph attribute names must be strings")
    if set(stores[0][1]) & {name for name, _ in batch.metadata.nodes}:
        raise ValueError("Global attributes cannot mask node stores")
    data = HeteroData()
    for name, attributes in stores:
        store = data._global_store if name is None else data[name]
        if isinstance(name, tuple) and "_orig_edge_index" in attributes:
            store._orig_edge_index = attributes.pop("_orig_edge_index")
        store.update(attributes)
    return data


def _span(tensor: Tensor) -> tuple[int, int]:
    """Return the byte span touched by a tensor, including strided gaps."""
    if not tensor.numel():
        return 0, 0
    elements = 1 + sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
    )
    start = tensor.data_ptr()
    return start, start + elements * tensor.element_size()


def _check_buffer_ranges(
    buffers: tuple[Tensor, ...], sources: tuple[Tensor, ...]
) -> None:
    """Reject overlapping destination capacities and source storage spans."""
    destinations = sorted(span for b in buffers if (span := _span(b))[0] != span[1])
    if any(left[1] > right[0] for left, right in pairwise(destinations)):
        raise ValueError("Packed buffer capacities overlap")
    inputs = sorted(span for t in sources if (span := _span(t))[0] != span[1])
    index = 0
    for start, end in destinations:
        while index < len(inputs) and inputs[index][1] <= start:
            index += 1
        if index < len(inputs) and inputs[index][0] < end:
            raise ValueError("Allocator buffers overlap source tensors")


def _check_buffers(buffers: tuple[Tensor, ...]) -> None:
    """Validate flat native CPU dtype allocations before accessing their views."""
    if not isinstance(buffers, tuple):
        raise TypeError("Packed buffers must be a tuple")
    dtypes: set[torch.dtype] = set()
    for buffer in buffers:
        _check_tensor(buffer)
        if (
            buffer.ndim != 1
            or not buffer.is_contiguous()
            or buffer.is_conj()
            or buffer.is_neg()
            or buffer.dtype in dtypes
        ):
            raise ValueError("Expected one contiguous flat buffer per dtype")
        dtypes.add(buffer.dtype)
    _check_buffer_ranges(buffers, ())


def pack_hetero_batch(
    data: HeteroData,
    *,
    allocate: BufferAllocator | None = None,
) -> PackedHeteroBatch:
    """Copy graph tensors once into flat dtype buffers, retaining Arrow metadata.

    Args:
        data: Read-only CPU batch supported by :func:`describe_hetero_batch`.
        allocate: Optional allocator receiving minimum per-dtype capacities.
            Returned writable flat CPU tensors may be oversized or shared-memory backed.
            Their capacities must not overlap each other or source tensor spans.

    Returns:
        Packed values and view descriptors. Default buffers are ordinary CPU
        allocations; a local IPC transport can share them. Original strides and
        storage aliases between distinct tensors are normalized, while repeated
        references to the same tensor remain aliases.

    Raises:
        TypeError: If input or allocator container types are invalid.
        ValueError: If tensor layouts, capacities or storage ownership are invalid.
        NotImplementedError: If batch metadata has unsupported types.
    """
    described = describe_hetero_batch(data)
    sizes: dict[torch.dtype, int] = {}
    for tensor in described.tensors:
        sizes[tensor.dtype] = sizes.get(tensor.dtype, 0) + tensor.numel()
    requirements = tuple(
        BufferRequirement(dtype, count) for dtype, count in sizes.items()
    )
    buffers = (
        tuple(
            torch.empty(r.elements, dtype=r.dtype, device="cpu") for r in requirements
        )
        if allocate is None
        else allocate(requirements)
    )
    _check_buffers(buffers)
    if len(buffers) != len(requirements):
        raise ValueError("Allocator buffer count differs from dtype requirements")
    for buffer, requirement in zip(buffers, requirements, strict=True):
        if buffer.dtype != requirement.dtype or buffer.numel() < requirement.elements:
            raise ValueError("Allocator dtype or capacity differs from requirements")
    _check_buffer_ranges(buffers, described.tensors)
    indices = {dtype: index for index, dtype in enumerate(sizes)}
    offsets = [0] * len(buffers)
    layouts: list[TensorLayout] = []
    for tensor in described.tensors:
        index = indices[tensor.dtype]
        offset = offsets[index]
        shape = tuple(tensor.shape)
        buffers[index].narrow(0, offset, tensor.numel()).view(shape).copy_(tensor)
        layouts.append(TensorLayout(index, offset, shape, tensor.dtype))
        offsets[index] += tensor.numel()
    return PackedHeteroBatch(described.metadata, tuple(layouts), buffers)


def unpack_hetero_batch(batch: PackedHeteroBatch) -> HeteroData:
    """Validate packed descriptors and reconstruct zero-copy graph tensor views.

    Args:
        batch: Packed representation produced by :func:`pack_hetero_batch`.

    Returns:
        HeteroData whose tensors retain their dtype-buffer allocations.

    Raises:
        TypeError: If the metadata or buffer container types are unsupported.
        ValueError: If versions, layouts, ranges, references or dtypes are invalid.
    """
    if not isinstance(batch, PackedHeteroBatch) or not isinstance(batch.layouts, tuple):
        raise TypeError("Expected PackedHeteroBatch with a layout tuple")
    _check_structure(batch.metadata)
    _check_buffers(batch.buffers)
    tensors: list[Tensor] = []
    used_buffers: set[int] = set()
    spans: dict[int, list[tuple[int, int]]] = {}
    for layout in batch.layouts:
        if not isinstance(layout, TensorLayout):
            raise TypeError("Expected TensorLayout")
        if (
            not _nonnegative(layout.buffer)
            or layout.buffer >= len(batch.buffers)
            or not _nonnegative(layout.offset)
            or not isinstance(layout.shape, tuple)
            or any(
                not _nonnegative(size) or size > sys.maxsize for size in layout.shape
            )
        ):
            raise ValueError("Invalid packed tensor buffer, offset or shape")
        buffer = batch.buffers[layout.buffer]
        count = math.prod(layout.shape)
        if buffer.dtype != layout.dtype or layout.offset + count > buffer.numel():
            raise ValueError("Packed tensor dtype or range differs from buffer")
        used_buffers.add(layout.buffer)
        if count:
            spans.setdefault(layout.buffer, []).append(
                (layout.offset, layout.offset + count)
            )
        tensors.append(buffer.narrow(0, layout.offset, count).view(layout.shape))
    for ranges in spans.values():
        ranges.sort()
        if any(left[1] > right[0] for left, right in pairwise(ranges)):
            raise ValueError("Distinct packed tensor ranges overlap")
    if used_buffers != set(range(len(batch.buffers))):
        raise ValueError("Unreferenced packed buffers")
    return restore_hetero_batch(HeteroBatch(batch.metadata, tuple(tensors)))
