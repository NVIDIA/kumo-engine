# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lossless heterogeneous batch metadata and dtype-buffer packing."""

from __future__ import annotations

import gc
import pickle
from dataclasses import FrozenInstanceError, replace
from enum import Enum
from typing import cast

import numpy as np
import pyarrow as pa
import pytest
import torch
from kumo_core.diskgraph.hetero_batch import (
    BufferRequirement,
    describe_hetero_batch,
    pack_hetero_batch,
    restore_hetero_batch,
    unpack_hetero_batch,
)
from kumoapi.typing import Stype
from torch import Tensor
from torch_frame import TensorFrame, stype
from torch_frame.data import MultiEmbeddingTensor, MultiNestedTensor
from torch_geometric.data import HeteroData


class _Stage(Enum):
    """Exercise enum keys independently of string-valued feature kinds."""

    TRAIN = "train"


def _graph() -> HeteroData:
    """Return a CPU graph spanning the runtime's encoded feature layouts."""
    data = HeteroData()
    shared = torch.tensor([11, 12], dtype=torch.int64)
    data.shared = shared
    data.description = {_Stage.TRAIN: ("train", [None, True, 3.5])}
    data.catalog = pa.table({"id": pa.array([2**63 + 11, None], type=pa.uint64())})
    node = data["entities"]
    node.n_id = shared
    node.alias = shared
    node.num_nodes = 2
    node.batch_size = 2
    node.num_sampled_nodes = [2, 0]
    node.mask = torch.tensor([True, False])
    node.scalar = torch.tensor(4.0)
    node.empty = torch.empty((0, 3))
    node.strided = torch.arange(8, dtype=torch.float32).reshape(2, 4)[:, ::2]
    node.pkey = pa.array([2**63 + 11, None], type=pa.uint64())
    nested = MultiNestedTensor(
        num_rows=2,
        num_cols=1,
        values=torch.tensor([1, 2], dtype=torch.int64),
        offset=torch.tensor([0, 2, 2], dtype=torch.int64),
    )
    node.y = nested
    node.tf = TensorFrame(
        {
            Stype.numerical: torch.tensor([[1.5], [float("nan")]]),
            Stype.categorical: torch.tensor([[1], [0]], dtype=torch.int64),
            Stype.timestamp: torch.arange(32).reshape(2, 1, 16),
            Stype.multicategorical: nested,
            Stype.text: MultiNestedTensor(
                num_rows=2,
                num_cols=1,
                values=torch.tensor([3, 4, 5], dtype=torch.int64),
                offset=torch.tensor([0, 2, 3], dtype=torch.int64),
            ),
            Stype.sequence: MultiEmbeddingTensor(
                num_rows=2,
                num_cols=1,
                values=torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
                offset=torch.tensor([0, 2], dtype=torch.int64),
            ),
        },
        {
            kind: [kind.value]
            for kind in (
                Stype.numerical,
                Stype.categorical,
                Stype.timestamp,
                Stype.multicategorical,
                Stype.text,
                Stype.sequence,
            )
        },
        y=shared,
        num_rows=2,
    )
    node.tf._unsupported_feat_dict = {"raw": np.array(["raw", None], dtype=object)}
    data["empty"].num_nodes = 0
    data["empty"].batch_size = 0
    data["empty"].pkey = pa.nulls(0)
    data["empty"].tf = TensorFrame({}, {}, num_rows=0)
    data["featureless"].num_nodes = 0
    edge = data["entities", "owns", "entities"]
    edge.edge_index = torch.tensor([[0, 1], [1, 0]])
    edge.num_sampled_edges = [2]
    edge.weight = torch.tensor([0.25, 0.75])
    edge.metadata = {"enabled": True}
    return data


def _assert_value(actual: object, expected: object) -> None:
    """Compare supported batch objects, including exact nullable key values."""
    if isinstance(expected, Tensor):
        assert isinstance(actual, Tensor)
        assert actual.dtype == expected.dtype
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    elif isinstance(expected, (pa.Array, pa.ChunkedArray, pa.Table)):
        assert isinstance(actual, (pa.Array, pa.ChunkedArray, pa.Table))
        assert type(actual) is type(expected)
        assert actual.equals(expected)
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, (MultiNestedTensor, MultiEmbeddingTensor)):
        assert isinstance(actual, (MultiNestedTensor, MultiEmbeddingTensor))
        assert type(actual) is type(expected)
        assert actual.num_rows == expected.num_rows
        assert actual.num_cols == expected.num_cols
        _assert_value(actual.values, expected.values)
        _assert_value(actual.offset, expected.offset)
    elif isinstance(expected, TensorFrame):
        assert isinstance(actual, TensorFrame)
        assert actual.num_rows == expected.num_rows
        assert actual.col_names_dict == expected.col_names_dict
        for kind in expected.feat_dict:
            _assert_value(actual.feat_dict[kind], expected.feat_dict[kind])
        _assert_value(actual.y, expected.y)
        if hasattr(expected, "_unsupported_feat_dict"):
            _assert_value(
                actual._unsupported_feat_dict, expected._unsupported_feat_dict
            )
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert list(actual) == list(expected)
        for key in expected:
            _assert_value(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple))
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for one, two in zip(actual, expected, strict=True):
            _assert_value(one, two)
    else:
        assert type(actual) is type(expected)
        assert actual == expected


def _assert_graph(actual: HeteroData, expected: HeteroData) -> None:
    """Compare store order and every graph attribute after reconstruction."""
    assert actual.node_types == expected.node_types
    assert actual.edge_types == expected.edge_types
    _assert_value(dict(actual._global_store), dict(expected._global_store))
    for key in (*expected.node_types, *expected.edge_types):
        _assert_value(dict(actual[key]), dict(expected[key]))


def _single_tensor_graph() -> HeteroData:
    """Return one contiguous feature tensor for layout and allocator tests."""
    graph = HeteroData()
    graph["rows"].x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    return graph


@pytest.mark.parametrize("packed", [False, True])
def test_roundtrip_all_features_and_metadata(packed: bool) -> None:
    """Keep every runtime feature, key, global attribute and empty store intact."""
    graph = _graph()
    if packed:
        result = unpack_hetero_batch(pack_hetero_batch(graph))
    else:
        result = restore_hetero_batch(describe_hetero_batch(graph))
    _assert_graph(result, graph)
    assert "tf" not in result["featureless"]
    assert "pkey" not in result["featureless"]
    assert result.description[_Stage.TRAIN] == ("train", [None, True, 3.5])


def test_description_borrows_tensors_without_contiguous_copies() -> None:
    """Metadata extraction retains original tensor objects and strided views."""
    graph = _graph()
    batch = describe_hetero_batch(graph)
    assert batch.metadata.version == 2
    assert any(value is graph["entities"].strided for value in batch.tensors)
    assert len({id(value) for value in batch.tensors}) == len(batch.tensors)
    assert not graph["entities"].strided.is_contiguous()


def test_tensor_identity_aliases_survive_packing() -> None:
    """Mirrored LP/seed tensors are restored once and reused by all references."""
    graph = _graph()
    decoded = unpack_hetero_batch(pack_hetero_batch(graph))
    assert decoded.shared is decoded["entities"].n_id
    assert decoded.shared is decoded["entities"].alias
    assert decoded.shared is decoded["entities"].tf.y
    assert decoded["entities"].y.values is (
        decoded["entities"].tf.feat_dict[Stype.multicategorical].values
    )


@pytest.mark.parametrize(
    "dtype",
    [
        torch.bool,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ],
)
def test_dtype_values_and_one_buffer_per_dtype(dtype: torch.dtype) -> None:
    """Copy dense numeric and mask tensors without NumPy dtype coercion."""
    graph = HeteroData()
    graph["rows"].first = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    graph["rows"].second = torch.tensor([1, 0], dtype=dtype)
    packed = pack_hetero_batch(graph)
    assert len(packed.buffers) == 1
    assert packed.buffers[0].dtype == dtype
    assert packed.buffers[0].numel() == 6
    _assert_graph(unpack_hetero_batch(packed), graph)


def test_distinct_views_are_read_only_value_preserving_inputs() -> None:
    """Packing preserves values while normalizing distinct transposed views."""
    graph = HeteroData()
    base = torch.arange(12).reshape(3, 4)
    graph["rows"].base = base
    graph["rows"].transpose = base.T
    graph["rows"].slice = base[:, ::2]
    decoded = unpack_hetero_batch(pack_hetero_batch(graph))
    _assert_graph(decoded, graph)
    assert decoded["rows"].transpose.is_contiguous()
    assert decoded["rows"].slice.is_contiguous()
    torch.testing.assert_close(base, torch.arange(12).reshape(3, 4))


def test_pack_copies_tensor_values_and_captures_container_metadata() -> None:
    """Later source changes cannot alter packed tensors or nested list structure."""
    graph = _single_tensor_graph()
    graph["rows"].labels = ["first", {"split": ["train"]}]
    expected = graph["rows"].x.clone()
    packed = pack_hetero_batch(graph)
    graph["rows"].x.fill_(99)
    graph["rows"].labels[1]["split"].append("changed")
    decoded = unpack_hetero_batch(packed)
    torch.testing.assert_close(decoded["rows"].x, expected)
    assert decoded["rows"].labels == ["first", {"split": ["train"]}]


def test_unpacked_views_retain_buffer_owner_after_collection() -> None:
    """Returned views stay valid after the envelope and source graph are freed."""
    graph = _single_tensor_graph()
    packed = pack_hetero_batch(graph)
    decoded = unpack_hetero_batch(packed)
    assert decoded["rows"].x.untyped_storage().data_ptr() == (
        packed.buffers[0].untyped_storage().data_ptr()
    )
    del graph, packed
    gc.collect()
    torch.testing.assert_close(
        decoded["rows"].x, torch.arange(6, dtype=torch.float32).reshape(2, 3)
    )


def test_pickle_roundtrip_preserves_tensor_and_arrow_values() -> None:
    """The envelope remains portable through ordinary trusted local IPC."""
    graph = _graph()
    serialized = pickle.dumps(pack_hetero_batch(graph), protocol=5)
    decoded = unpack_hetero_batch(pickle.loads(serialized))
    _assert_graph(decoded, graph)
    assert decoded.shared is decoded["entities"].n_id


def test_arrow_keys_are_not_materialized_or_float_coerced() -> None:
    """Keep uint64/null keys and chunked strings in their Arrow representations."""
    graph = _single_tensor_graph()
    keys = pa.array([2**63 + 11, None], type=pa.uint64())
    graph["rows"].pkey = keys
    graph.strings = pa.chunked_array([["a"], [None]], type=pa.large_string())
    decoded = unpack_hetero_batch(pack_hetero_batch(graph))
    assert decoded["rows"].pkey.equals(keys)
    assert decoded["rows"].pkey.buffers()[-1].address == keys.buffers()[-1].address
    assert decoded.strings.equals(graph.strings)


def test_empty_graph_and_scalar_empty_tensors() -> None:
    """Support empty graphs and zero-dimensional or zero-element tensor shapes."""
    empty = pack_hetero_batch(HeteroData())
    assert empty.buffers == ()
    assert empty.layouts == ()
    assert unpack_hetero_batch(empty).node_types == []
    graph = HeteroData()
    graph["rows"].scalar = torch.tensor(3, dtype=torch.int64)
    graph["rows"].empty = torch.empty((2, 0, 3), dtype=torch.float32)
    graph["rows"].empty_bool = torch.empty((0,), dtype=torch.bool)
    _assert_graph(unpack_hetero_batch(pack_hetero_batch(graph)), graph)


def test_allocator_can_return_oversized_shared_buffers() -> None:
    """Honor allocator capacities and leave unused prefixes/tails untouched."""
    graph = _single_tensor_graph()
    requests: list[tuple[BufferRequirement, ...]] = []
    allocated: list[Tensor] = []

    def allocate(requirements: tuple[BufferRequirement, ...]) -> tuple[Tensor, ...]:
        requests.append(requirements)
        for requirement in requirements:
            allocated.append(
                torch.full(
                    (requirement.elements + 8,), 7, dtype=requirement.dtype
                ).share_memory_()
            )
        return tuple(allocated)

    packed = pack_hetero_batch(graph, allocate=allocate)
    assert len(requests) == 1
    assert len(requests[0]) == 1
    assert requests[0][0] == BufferRequirement(torch.float32, 6)
    assert packed.buffers[0] is allocated[0]
    assert packed.buffers[0].is_shared()
    torch.testing.assert_close(packed.buffers[0][6:], torch.full((8,), 7.0))
    _assert_graph(unpack_hetero_batch(packed), graph)


@pytest.mark.parametrize("failure", ["count", "capacity", "dtype", "stride"])
def test_invalid_allocator_buffers_rejected(failure: str) -> None:
    """Reject allocator responses that cannot represent the requested tensors."""

    def allocate(requirements: tuple[BufferRequirement, ...]) -> tuple[Tensor, ...]:
        requirement = requirements[0]
        if failure == "count":
            return ()
        if failure == "capacity":
            return (torch.empty(requirement.elements - 1),)
        if failure == "dtype":
            return (torch.empty(requirement.elements, dtype=torch.int64),)
        return (torch.empty(requirement.elements * 2)[::2],)

    with pytest.raises((TypeError, ValueError)):
        pack_hetero_batch(_single_tensor_graph(), allocate=allocate)


def test_allocator_must_not_overwrite_source_storage() -> None:
    """Overlapping allocator storage fails before altering the input tensor."""
    graph = _single_tensor_graph()
    source = graph["rows"].x.clone()

    def allocate(requirements: tuple[BufferRequirement, ...]) -> tuple[Tensor, ...]:
        assert requirements[0].elements == 6
        return (graph["rows"].x.reshape(-1),)

    with pytest.raises(ValueError):
        pack_hetero_batch(graph, allocate=allocate)
    torch.testing.assert_close(graph["rows"].x, source)


@pytest.mark.parametrize(
    "tensor",
    [
        torch.ones(2, requires_grad=True),
        torch.empty(2, device="meta"),
        torch.sparse_coo_tensor([[0]], [1.0], size=(2,)),
        torch.quantize_per_tensor(torch.ones(2), 1.0, 0, torch.qint8),
    ],
)
def test_unsupported_source_tensors_rejected(tensor: Tensor) -> None:
    """Fail explicitly for device, gradient, sparse or quantized source tensors."""
    graph = HeteroData()
    graph["rows"].x = tensor
    with pytest.raises((TypeError, ValueError)):
        pack_hetero_batch(graph)


@pytest.mark.parametrize("failure", ["offset", "shape", "buffer", "dtype", "version"])
def test_invalid_packed_layout_rejected(failure: str) -> None:
    """Reject descriptors that cannot safely address the packed numeric buffers."""
    packed = pack_hetero_batch(_single_tensor_graph())
    layout = packed.layouts[0]
    if failure == "version":
        broken = replace(packed, metadata=replace(packed.metadata, version=999))
    else:
        if failure == "offset":
            layout = replace(layout, offset=-1)
        elif failure == "shape":
            layout = replace(layout, shape=(7,))
        elif failure == "buffer":
            layout = replace(layout, buffer=len(packed.buffers))
        else:
            layout = replace(layout, dtype=torch.int64)
        broken = replace(packed, layouts=(layout,))
    with pytest.raises((TypeError, ValueError)):
        unpack_hetero_batch(broken)


def test_missing_layout_and_unused_buffer_rejected() -> None:
    """Detect incomplete tensor descriptors and unexpected physical buffers."""
    packed = pack_hetero_batch(_single_tensor_graph())
    with pytest.raises((TypeError, ValueError)):
        unpack_hetero_batch(replace(packed, layouts=()))
    with pytest.raises((TypeError, ValueError)):
        unpack_hetero_batch(replace(packed, buffers=packed.buffers + (torch.empty(1),)))


def test_metadata_records_are_frozen() -> None:
    """Reject accidental schema changes while a batch is being transferred."""
    packed = pack_hetero_batch(_single_tensor_graph())
    for record, attribute in (
        (packed.metadata, "version"),
        (packed.layouts[0], "offset"),
    ):
        with pytest.raises(FrozenInstanceError):
            setattr(record, attribute, 3)


def test_allocator_receives_variable_batch_capacities() -> None:
    """Request current sizes on each call without assuming fixed graph shapes."""
    observed: list[int] = []

    def allocate(requirements: tuple[BufferRequirement, ...]) -> tuple[Tensor, ...]:
        assert len(requirements) == 1
        observed.append(requirements[0].elements)
        return tuple(
            torch.empty(requirement.elements + 2, dtype=requirement.dtype)
            for requirement in requirements
        )

    for rows in (2, 5, 1):
        graph = HeteroData()
        graph["rows"].x = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3)
        packed = pack_hetero_batch(graph, allocate=allocate)
        _assert_graph(unpack_hetero_batch(packed), graph)
    assert observed == [6, 15, 3]


@pytest.mark.parametrize("failure", ["decreasing", "dtype", "rank"])
def test_invalid_nested_offsets_rejected(failure: str) -> None:
    """Reject corrupt ragged offsets beyond the constructors' weak assertions."""
    nested = MultiNestedTensor(
        num_rows=2,
        num_cols=1,
        values=torch.tensor([1, 2]),
        offset=torch.tensor([0, 2, 2]),
    )
    if failure == "decreasing":
        nested.offset = torch.tensor([0, 3, 2])
    elif failure == "dtype":
        nested.offset = nested.offset.float()
    else:
        nested.values = nested.values.reshape(1, 2)
    graph = HeteroData()
    graph["rows"].y = nested
    with pytest.raises((ValueError, TypeError)):
        unpack_hetero_batch(pack_hetero_batch(graph))


def test_invalid_embedding_offsets_rejected() -> None:
    """Reject column offsets extending beyond the embedding's feature width."""
    nested = MultiEmbeddingTensor(
        num_rows=2,
        num_cols=1,
        values=torch.ones(2, 2),
        offset=torch.tensor([0, 2]),
    )
    nested.offset = torch.tensor([0, 9])
    graph = HeteroData()
    graph["rows"].features = nested
    with pytest.raises((ValueError, TypeError)):
        unpack_hetero_batch(pack_hetero_batch(graph))


def test_native_tokenized_feature_dictionary_roundtrip() -> None:
    """Retain token IDs and attention masks under native TorchFrame enum keys."""
    offset = torch.tensor([0, 2, 3])
    token_ids = MultiNestedTensor(
        num_rows=2,
        num_cols=1,
        values=torch.tensor([7, 8, 9]),
        offset=offset,
    )
    attention_mask = MultiNestedTensor(
        num_rows=2,
        num_cols=1,
        values=torch.tensor([True, True, False]),
        offset=offset,
    )
    graph = HeteroData()
    graph["rows"].tf = TensorFrame(
        {
            stype.text_tokenized: {
                "input_ids": token_ids,
                "attention_mask": attention_mask,
            }
        },
        {stype.text_tokenized: ["text"]},
        num_rows=2,
    )
    decoded = unpack_hetero_batch(pack_hetero_batch(graph))
    _assert_graph(decoded, graph)
    key = next(iter(decoded["rows"].tf.feat_dict))
    assert key is stype.text_tokenized
    features = decoded["rows"].tf.feat_dict[key]
    assert features["input_ids"].offset is features["attention_mask"].offset


@pytest.mark.parametrize("cycle", ["dict", "list", "frame"])
def test_cyclic_metadata_rejected(cycle: str) -> None:
    """Fail explicitly when extra attributes reference their containing objects."""
    graph = _single_tensor_graph()
    if cycle == "dict":
        values: dict[str, object] = {}
        values["self"] = values
        graph["rows"].metadata = values
    elif cycle == "list":
        items: list[object] = []
        items.append(items)
        graph["rows"].metadata = items
    else:
        graph["rows"].tf = TensorFrame({}, {}, num_rows=2)
        graph["rows"].tf.extra = {"self": graph["rows"].tf}
    with pytest.raises(ValueError, match="Cyclic"):
        pack_hetero_batch(graph)


def test_global_attributes_cannot_mask_node_stores() -> None:
    """Reject conflicting global/node names with a contract error."""
    packed = pack_hetero_batch(_single_tensor_graph())
    global_attributes = replace(packed.metadata.globals, items=(("rows", 3),))
    metadata = replace(packed.metadata, globals=global_attributes)
    with pytest.raises(ValueError):
        unpack_hetero_batch(replace(packed, metadata=metadata))


@pytest.mark.parametrize("failure", ["column_name", "feature_value"])
def test_invalid_frame_fields_rejected(failure: str) -> None:
    """Reject malformed feature metadata before TensorFrame attribute access."""
    frame = TensorFrame(
        {Stype.numerical: torch.ones(2, 1)},
        {Stype.numerical: ["value"]},
        num_rows=2,
    )
    if failure == "column_name":
        frame.col_names_dict[Stype.numerical] = cast(list[str], [17])
    else:
        frame.feat_dict[Stype.numerical] = np.ones((2, 1))
    graph = HeteroData()
    graph["rows"].tf = frame
    with pytest.raises((TypeError, ValueError)):
        unpack_hetero_batch(pack_hetero_batch(graph))


@pytest.mark.parametrize("kind", ["nested", "embedding"])
@pytest.mark.parametrize("empty_dimension", ["rows", "columns", "both"])
def test_standard_empty_multitensor_slices_roundtrip(
    kind: str,
    empty_dimension: str,
) -> None:
    """Keep the rank-one empty values generated by standard multi-tensor slices."""
    source: MultiNestedTensor | MultiEmbeddingTensor
    if kind == "nested":
        source = MultiNestedTensor(
            num_rows=2,
            num_cols=2,
            values=torch.tensor([1, 2, 3]),
            offset=torch.tensor([0, 1, 1, 3, 3]),
        )
    else:
        source = MultiEmbeddingTensor.from_tensor_list(
            [torch.ones(2, 2), torch.ones(2, 1)]
        )
    if empty_dimension in {"rows", "both"}:
        source = source.narrow(dim=0, start=0, length=0)
    if empty_dimension in {"columns", "both"}:
        source = source.narrow(dim=1, start=0, length=0)
    assert source.values.ndim == 1
    assert source.values.numel() == 0
    graph = HeteroData()
    graph["rows"].features = source
    _assert_graph(unpack_hetero_batch(pack_hetero_batch(graph)), graph)


def test_standard_empty_sequence_tensor_frame_roundtrip() -> None:
    """Retain sequence column widths when row filtering produces an empty frame."""
    source = MultiEmbeddingTensor.from_tensor_list(
        [torch.ones(2, 2), torch.ones(2, 1)]
    ).narrow(dim=0, start=0, length=0)
    graph = HeteroData()
    graph["rows"].tf = TensorFrame(
        {Stype.sequence: source},
        {Stype.sequence: ["first", "second"]},
        num_rows=0,
    )
    _assert_graph(unpack_hetero_batch(pack_hetero_batch(graph)), graph)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_roundtrip_preserves_original_directional_edges(
    packed: bool, empty: bool
) -> None:
    """Retain private directional edges separately from bidirectional edges."""
    graph = HeteroData()
    graph["node"].num_nodes = 2
    edge_type = ("node", "links", "node")
    store = graph[edge_type]
    store.edge_index = torch.tensor([[0, 1], [1, 0]])
    original = (
        torch.empty((2, 0), dtype=torch.int64) if empty else store.edge_index[:, :1]
    )
    store._orig_edge_index = original
    graph.original_edges = original
    assert "_orig_edge_index" not in store

    result = (
        unpack_hetero_batch(pack_hetero_batch(graph))
        if packed
        else restore_hetero_batch(describe_hetero_batch(graph))
    )

    torch.testing.assert_close(result[edge_type].edge_index, store.edge_index)
    torch.testing.assert_close(result[edge_type]._orig_edge_index, original)
    assert "_orig_edge_index" not in result[edge_type]
    assert result[edge_type]._orig_edge_index is result.original_edges


def test_default_buffers_use_cpu_under_ambient_device() -> None:
    """Pack CPU input even when the ambient allocation device is not CPU."""
    graph = _single_tensor_graph()

    with torch.device("meta"):
        packed = pack_hetero_batch(graph)
        result = unpack_hetero_batch(packed)

    assert all(buffer.device.type == "cpu" for buffer in packed.buffers)
    _assert_graph(result, graph)
