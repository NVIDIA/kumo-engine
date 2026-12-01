# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target conversion from Arrow buffers to task tensors."""

import pyarrow as pa
import pytest
import torch
from kumo_core.diskgraph.runtime_adapter import _shape_target
from kumo_core.encoders.target.categorical import CategoricalTargetEncoder
from kumo_core.encoders.target.multicategorical import MultiCategoricalTargetEncoder
from kumo_core.encoders.tensor_mapper import (
    CategoricalTensorMapper,
    MultiCategoricalTensorMapper,
)
from kumoapi.task import TaskType
from torch_frame.data import MultiNestedTensor


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize(
    "list_type",
    [pa.list_(pa.float32()), pa.large_list(pa.float32()), pa.list_(pa.float32(), 2)],
)
def test_dense_targets_preserve_slice_and_shape(
    chunked: bool, list_type: pa.DataType
) -> None:
    """Dense targets retain only the selected rows across Arrow list types."""
    target = pa.array([[9, 9], [1, 2], [3, 4], [9, 9]], type=list_type).slice(1, 2)
    if chunked:
        target = pa.chunked_array([target.slice(0, 1), target.slice(1)])

    result = _shape_target(target, "regression")

    assert isinstance(result, torch.Tensor)
    torch.testing.assert_close(result, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize(
    "task_type", ["multilabel_classification", "multilabel_ranking"]
)
def test_multilabel_offsets_skip_nulls(
    chunked: bool, encoded: bool, task_type: str
) -> None:
    """Null parents and children do not contribute labels or shift offsets."""
    target = pa.array([[9], [1, None, 2], [], None, [2], [9]]).slice(1, 4)
    if chunked:
        target = pa.chunked_array([target.slice(0, 2), target.slice(2)])
    encoder = (
        MultiCategoricalTargetEncoder(
            MultiCategoricalTensorMapper([[2, 10], [1, 5]], sep="|")
        )
        if encoded
        else None
    )

    result = _shape_target(target, task_type, encoder)

    assert isinstance(result, MultiNestedTensor)
    torch.testing.assert_close(
        result.values, torch.tensor([1, 0, 0] if encoded else [1, 2, 2])
    )
    torch.testing.assert_close(result.offset, torch.tensor([0, 2, 2, 2, 3]))


def test_multilabel_strings_preserve_mapping_and_separator() -> None:
    """String splitting drops empty tokens and maps numeric string labels."""
    target = pa.chunked_array([["1;;2", ""], [None, "2;"]])
    encoder = MultiCategoricalTargetEncoder(
        MultiCategoricalTensorMapper([[2, 10], [1, 5]], sep=";")
    )

    result = _shape_target(target, "multilabel_classification", encoder)

    assert isinstance(result, MultiNestedTensor)
    torch.testing.assert_close(result.values, torch.tensor([1, 0, 0]))
    torch.testing.assert_close(result.offset, torch.tensor([0, 2, 2, 2, 3]))


def test_categorical_numeric_string_mapping() -> None:
    """Chunked numeric strings follow the encoder's category order."""
    encoder = CategoricalTargetEncoder(
        TaskType.MULTICLASS_CLASSIFICATION,
        CategoricalTensorMapper([[2, 10], [1, 5]]),
    )

    result = _shape_target(
        pa.chunked_array([["1"], ["2", "1"]]), "multiclass_classification", encoder
    )

    assert isinstance(result, torch.Tensor)
    torch.testing.assert_close(result, torch.tensor([[1], [0], [1]]))


@pytest.mark.parametrize(
    "target",
    [
        pa.array([], type=pa.list_(pa.int64())),
        pa.array([[], []], type=pa.list_(pa.int64())),
    ],
)
def test_empty_dense_targets(target: pa.Array) -> None:
    """Empty dense targets retain their row dimension."""
    result = _shape_target(target, None)

    assert isinstance(result, torch.Tensor)
    assert result.shape == ((0,) if len(target) == 0 else (2, 0))


def test_ragged_dense_targets_raise() -> None:
    """Dense tensors reject targets with differing row widths."""
    with pytest.raises(ValueError, match="equal-length"):
        _shape_target(pa.array([[1], [2, 3]]), "regression")


@pytest.mark.parametrize("target", [pa.array(["1", "01"]), pa.array([["1"], ["01"]])])
def test_multilabel_mapping_coercion_is_per_row(target: pa.Array) -> None:
    """Rows may require different conversions to match mixed label types."""
    encoder = MultiCategoricalTargetEncoder(
        MultiCategoricalTensorMapper([[1, 10], ["01", 5]], sep="|")
    )

    result = _shape_target(target, "multilabel_classification", encoder)

    assert isinstance(result, MultiNestedTensor)
    torch.testing.assert_close(result.values, torch.tensor([0, 1]))
    torch.testing.assert_close(result.offset, torch.tensor([0, 1, 2]))


@pytest.mark.parametrize(
    "task_type", ["static_link_prediction", "temporal_link_prediction"]
)
def test_link_prediction_preserves_large_integer_ids(task_type: str) -> None:
    """Link prediction IDs retain int64 precision and a flat shape."""
    result = _shape_target(pa.array([2**54 + 1, 2**54 + 3]), task_type)

    assert isinstance(result, torch.Tensor)
    torch.testing.assert_close(result, torch.tensor([2**54 + 1, 2**54 + 3]))


def test_dense_float32_target_shares_arrow_buffer() -> None:
    """Contiguous float32 targets need no allocation for the tensor values."""
    target = pa.array([[1.0, 2.0], [3.0, 4.0]], type=pa.list_(pa.float32()))

    result = _shape_target(target, "regression")

    assert isinstance(result, torch.Tensor)
    assert result.data_ptr() == target.values.buffers()[1].address


def test_multilabel_unknown_label_raises() -> None:
    """Unmapped labels keep the multilabel validation error."""
    encoder = MultiCategoricalTargetEncoder(
        MultiCategoricalTensorMapper([["known", 10]], sep="|")
    )

    with pytest.raises(ValueError, match="multilabel target.*unknown"):
        _shape_target(pa.array([["unknown"]]), "multilabel_classification", encoder)
