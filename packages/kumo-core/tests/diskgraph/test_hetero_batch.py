# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lossless heterogeneous batch metadata and dtype-buffer packing."""

from __future__ import annotations

import gc
import pickle
from enum import Enum
from typing import cast

import numpy as np
import pyarrow as pa
import pytest
import torch
from kumo_core.diskgraph.hetero_batch import coalesce_hetero_batch
from kumoapi.typing import Stype
from torch import Tensor
from torch_frame import TensorFrame, stype
from torch_frame.data import MultiEmbeddingTensor, MultiNestedTensor
from torch_geometric.data import HeteroData


def test_shared_buffers_are_allocated_without_moving_private_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid the extra full-buffer copy performed by Tensor.share_memory_()."""
    data = HeteroData()
    data["rows"].x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    expected = data["rows"].x.clone()

    def reject_move(tensor: Tensor) -> Tensor:
        pytest.fail(
            "Allocate shared storage directly instead of moving private storage"
        )

    monkeypatch.setattr(Tensor, "share_memory_", reject_move)
    coalesce_hetero_batch(data)
    assert data["rows"].x.is_shared()
    torch.testing.assert_close(data["rows"].x, expected)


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


def test_native_graph_and_metadata_are_retained() -> None:
    """Coalesce in place without reconstructing metadata or feature containers."""
    data = _graph()
    expected = _graph()
    frame = data["entities"].tf
    keys = data["entities"].pkey
    description = data.description

    result = coalesce_hetero_batch(data)

    assert result is data
    assert type(result) is HeteroData
    assert result["entities"].tf is frame
    assert result["entities"].pkey is keys
    assert result.description is description
    _assert_graph(result, expected)
    assert "tf" not in result["featureless"]


def test_aliases_and_shared_feature_objects() -> None:
    """Visit aliased ragged containers once and preserve all tensor identities."""
    data = coalesce_hetero_batch(_graph())

    assert data.shared is data["entities"].n_id
    assert data.shared is data["entities"].alias
    assert data.shared is data["entities"].tf.y
    assert data["entities"].y is data["entities"].tf.feat_dict[Stype.multicategorical]
    assert data["entities"].y.values.is_shared()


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
        torch.complex64,
    ],
)
def test_one_shared_storage_per_dtype(dtype: torch.dtype) -> None:
    """Store distinct logical tensors in non-overlapping slices of one buffer."""
    data = HeteroData()
    first = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    second = torch.tensor([1, 0], dtype=dtype)
    data["rows"].first, data["rows"].second = first, second

    coalesce_hetero_batch(data)

    actual = data["rows"]
    assert actual.first.is_shared() and actual.second.is_shared()
    assert (
        actual.first.untyped_storage()._cdata == actual.second.untyped_storage()._cdata
    )
    assert actual.first.untyped_storage().nbytes() == 6 * first.element_size()
    assert actual.second.storage_offset() == first.numel()
    torch.testing.assert_close(actual.first, first)
    torch.testing.assert_close(actual.second, second)
    actual.first.fill_(0)
    torch.testing.assert_close(actual.second, second)


def test_strided_sources_are_copied_without_modification() -> None:
    """Normalize distinct views while preserving values and the source allocation."""
    data = HeteroData()
    source = torch.arange(12).reshape(3, 4)
    data["rows"].base = source
    data["rows"].transpose = source.T
    data["rows"].slice = source[:, ::2]

    coalesce_hetero_batch(data)

    torch.testing.assert_close(data["rows"].base, source)
    torch.testing.assert_close(data["rows"].transpose, source.T)
    torch.testing.assert_close(data["rows"].slice, source[:, ::2])
    assert data["rows"].transpose.is_contiguous()
    assert data["rows"].slice.is_contiguous()
    data["rows"].base.fill_(99)
    torch.testing.assert_close(source, torch.arange(12).reshape(3, 4))


def test_empty_graph_scalar_and_empty_tensors() -> None:
    """Handle tensor-free graphs and retain empty/scalar shapes and dtypes."""
    data = HeteroData()
    assert coalesce_hetero_batch(data) is data
    data["rows"].scalar = torch.tensor(3)
    data["rows"].empty = torch.empty(2, 0, 3)
    data["rows"].empty_alias = data["rows"].empty
    data["rows"].empty_bool = torch.empty(0, dtype=torch.bool)

    coalesce_hetero_batch(data)

    assert data["rows"].scalar.shape == ()
    assert data["rows"].scalar.item() == 3
    assert data["rows"].empty.shape == (2, 0, 3)
    assert data["rows"].empty is data["rows"].empty_alias
    assert data["rows"].empty_bool.dtype == torch.bool


def test_views_own_storage_after_graph_collection() -> None:
    """Keep tensor values alive without a catalog or external buffer owner."""
    data = coalesce_hetero_batch(_single_tensor_graph())
    tensor = data["rows"].x
    del data
    gc.collect()
    torch.testing.assert_close(
        tensor, torch.arange(6, dtype=torch.float32).reshape(2, 3)
    )


def test_native_pickle_preserves_graph_values_and_aliases() -> None:
    """Send the graph itself through native pickling, including Arrow metadata."""
    data = coalesce_hetero_batch(_graph())

    result = pickle.loads(pickle.dumps(data, protocol=5))

    assert type(result) is HeteroData
    _assert_graph(result, data)
    assert result.shared is result["entities"].n_id
    assert result.shared is result["entities"].tf.y


@pytest.mark.parametrize("empty", [False, True])
def test_private_directional_edges_are_coalesced(empty: bool) -> None:
    """Retain private runtime fields and their aliases through normal pickling."""
    data = HeteroData()
    store = data["node", "links", "node"]
    store.edge_index = torch.tensor([[0, 1], [1, 0]])
    original = torch.empty(2, 0, dtype=torch.long) if empty else store.edge_index[:, :1]
    store._orig_edge_index = original
    store._runtime_tensor = original
    data.original_edges = original
    object.__setattr__(data, "_private_original", original)

    coalesce_hetero_batch(data)
    result = pickle.loads(pickle.dumps(data))

    torch.testing.assert_close(result[store._key]._orig_edge_index, original)
    assert "_orig_edge_index" not in result[store._key]
    assert result[store._key]._orig_edge_index is result.original_edges
    assert result[store._key]._runtime_tensor is result.original_edges
    assert result._private_original is result.original_edges
    assert store._orig_edge_index.is_shared()


def test_ambient_device_does_not_change_cpu_buffers() -> None:
    """Allocate shared CPU storage even under a different default device."""
    data = _single_tensor_graph()
    with torch.device("meta"):
        coalesce_hetero_batch(data)
    assert data["rows"].x.device.type == "cpu"
    assert data["rows"].x.is_shared()


@pytest.mark.parametrize("kind", ["grad", "device", "sparse", "quantized", "nested"])
def test_unsupported_tensors_fail_before_replacement(kind: str) -> None:
    """Reject unsupported leaves without leaving earlier fields half-coalesced."""
    tensors = {
        "grad": lambda: torch.ones(2, requires_grad=True),
        "device": lambda: torch.empty(2, device="meta"),
        "sparse": lambda: torch.ones(2).to_sparse(),
        "quantized": lambda: torch.quantize_per_tensor(
            torch.ones(2), 1.0, 0, torch.qint8
        ),
        "nested": lambda: torch.nested.nested_tensor([torch.ones(1), torch.ones(2)]),
    }
    data = _single_tensor_graph()
    source = data["rows"].x
    data["rows"].bad = tensors[kind]()
    with pytest.raises(ValueError, match="dense CPU"):
        coalesce_hetero_batch(data)
    assert data["rows"].x is source
    assert not source.is_shared()


def test_cyclic_and_repeated_metadata_containers() -> None:
    """Preserve native picklable cycles, including tuples through mutable children."""
    data = _single_tensor_graph()
    values: list[object] = []
    pair = (values, data["rows"].x)
    values.append(pair)
    data.first = pair
    data.second = pair
    data["rows"].tf = TensorFrame({}, {}, num_rows=2)
    data["rows"].tf.extra = {"frame": data["rows"].tf, "tensor": data["rows"].x}

    coalesce_hetero_batch(data)

    assert data.first is data.second
    assert data.first[0][0] is data.first
    assert data.first[1] is data["rows"].x
    assert data["rows"].tf.extra["frame"] is data["rows"].tf
    assert data["rows"].tf.extra["tensor"] is data["rows"].x


def test_tokenized_features_preserve_shared_offsets() -> None:
    """Coalesce token IDs and masks while keeping a shared offsets tensor."""
    offset = torch.tensor([0, 2, 3])
    ids = MultiNestedTensor(2, 1, torch.tensor([7, 8, 9]), offset)
    mask = MultiNestedTensor(2, 1, torch.tensor([True, True, False]), offset)
    data = HeteroData()
    data["rows"].tf = TensorFrame(
        {stype.text_tokenized: {"input_ids": ids, "attention_mask": mask}},
        {stype.text_tokenized: ["text"]},
        num_rows=2,
    )

    coalesce_hetero_batch(data)

    assert ids.offset is mask.offset
    assert ids.values.is_shared() and mask.values.is_shared()
    torch.testing.assert_close(ids.values, torch.tensor([7, 8, 9]))


@pytest.mark.parametrize("kind", ["nested", "embedding"])
@pytest.mark.parametrize("dimension", ["rows", "columns", "both"])
def test_empty_ragged_and_embedding_slices(kind: str, dimension: str) -> None:
    """Preserve standard empty TorchFrame representations without decoding them."""
    source = (
        MultiNestedTensor(2, 2, torch.tensor([1, 2, 3]), torch.tensor([0, 1, 1, 3, 3]))
        if kind == "nested"
        else MultiEmbeddingTensor.from_tensor_list([torch.ones(2, 2), torch.ones(2, 1)])
    )
    if dimension in {"rows", "both"}:
        source = source.narrow(dim=0, start=0, length=0)
    if dimension in {"columns", "both"}:
        source = source.narrow(dim=1, start=0, length=0)
    data = HeteroData()
    data["rows"].features = source

    coalesce_hetero_batch(data)

    assert data["rows"].features is source
    assert source.values.numel() == 0


def test_reject_non_graph_collator_output() -> None:
    """Fail in the worker when a runtime collator returns another value type."""
    with pytest.raises(TypeError, match="HeteroData"):
        coalesce_hetero_batch(cast(HeteroData, None))


def test_non_tensor_metadata_uses_native_pickle_behavior() -> None:
    """Keep opaque pickleable metadata without an allowlist or custom schema."""
    data = _single_tensor_graph()
    metadata = range(3)
    data.extra_metadata = metadata
    coalesce_hetero_batch(data)
    assert data.extra_metadata is metadata
    restored = pickle.loads(pickle.dumps(data))
    assert restored.extra_metadata == metadata
