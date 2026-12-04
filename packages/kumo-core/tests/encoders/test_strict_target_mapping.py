# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict supervised-label conversion through the shared Arrow mappers."""

import json

import pyarrow as pa
import pytest
import torch
from kumo_core.encoders.target.base import TargetEncoder
from kumo_core.encoders.target.multicategorical import MultiCategoricalTargetEncoder
from kumo_core.encoders.tensor_mapper import (
    CategoricalTensorMapper,
    MultiCategoricalTensorMapper,
)
from kumoapi.encoder import Index, MultiCategorical
from kumoapi.task import TaskType
from kumoapi.typing import ColStatType


@pytest.mark.parametrize("dictionary", [False, True])
@pytest.mark.parametrize("labels", [["known", "unknown"], ["known", None], [None]])
def test_strict_categorical_rejects_invalid_labels(
    dictionary: bool, labels: list[str | None]
) -> None:
    """Unknown and null supervised classes fail before reaching the loss."""
    mapper = CategoricalTensorMapper([["known", 10]], strict=True)
    values = pa.array(labels, type=pa.string())
    if dictionary:
        values = values.dictionary_encode()

    with pytest.raises(ValueError, match="Target labels|must not contain null"):
        mapper(values)


def test_dictionary_unused_unknown_category_is_allowed() -> None:
    """Validate referenced dictionary codes rather than unused dictionary values."""
    mapper = CategoricalTensorMapper([["known", 10]], strict=True)
    values = pa.DictionaryArray.from_arrays([0, 0], ["known", "unused"])

    result = mapper(values)

    torch.testing.assert_close(result, torch.zeros(2, 1, dtype=torch.long))


@pytest.mark.parametrize("dtype", [pa.int64(), pa.uint64()])
def test_typed_json_vocabulary_matches_integer_targets(dtype: pa.DataType) -> None:
    """JSON category pairs preserve integer IDs without float precision loss."""
    category_counts = json.loads(f"[[{2**63 - 1}, 10], [0, 5]]")
    mapper = CategoricalTensorMapper(category_counts, strict=True)

    result = mapper(pa.array([0, 2**63 - 1], type=dtype))

    torch.testing.assert_close(result, torch.tensor([[1], [0]]))


@pytest.mark.parametrize(
    "values",
    [pa.array(["c1|c5"]), pa.array([["c1", "c5"]]), pa.array(["c1 | c4"])],
)
def test_strict_multilabel_rejects_unknown_labels(values: pa.Array) -> None:
    """Unknown labels cannot silently select the final multi-hot class."""
    mapper = MultiCategoricalTensorMapper(
        [["c1", 10], ["c2", 8], ["c3", 6], ["c4", 4]], sep="|", strict=True
    )

    with pytest.raises(ValueError, match="not present in target encoder mapping"):
        mapper(values)

    assert mapper._is_string_dtype is None


@pytest.mark.parametrize(
    "values",
    [
        pa.array([["c1", None], [], None, ["c4"]]),
        pa.array(["c1", "", None, "c4"]),
    ],
)
def test_strict_multilabel_missing_rows_have_no_positive_labels(
    values: pa.Array,
) -> None:
    """Null and empty entries produce zero rows instead of the final class."""
    mapper = MultiCategoricalTensorMapper([["c1", 10], ["c4", 4]], sep="|", strict=True)
    encoder = MultiCategoricalTargetEncoder(mapper)

    result = encoder.encode_tensor(mapper(values))

    torch.testing.assert_close(
        result, torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
    )


def test_all_null_batch_does_not_choose_multilabel_decode_format() -> None:
    """A later valid string batch determines string prediction reconstruction."""
    mapper = MultiCategoricalTensorMapper([["c1", 10]], sep="|", strict=True)
    missing = mapper(pa.nulls(2))
    assert missing.values.numel() == 0
    assert mapper._is_string_dtype is None

    mapper(pa.array(["c1"]))

    assert mapper._is_string_dtype is True


@pytest.mark.parametrize("multilabel", [False, True])
def test_only_target_mapper_construction_enables_strictness(multilabel: bool) -> None:
    """Target factories enable validation while feature mappers stay permissive."""
    config: Index | MultiCategorical
    feature_mapper: CategoricalTensorMapper | MultiCategoricalTensorMapper
    if multilabel:
        config = MultiCategorical()
        config._stats = {
            ColStatType.MULTI_CATEGORY_COUNTS: [["known", 10]],
            ColStatType.MULTI_CATEGORIES_SEPARATOR: "|",
        }
        task_type = TaskType.MULTILABEL_CLASSIFICATION
        feature_mapper = MultiCategoricalTensorMapper([["known", 10]], sep="|")
    else:
        config = Index()
        config._stats = {ColStatType.CATEGORY_COUNTS: [["known", 10]]}
        task_type = TaskType.MULTICLASS_CLASSIFICATION
        feature_mapper = CategoricalTensorMapper([["known", 10]])
    encoder = TargetEncoder.from_encoder(task_type, config)
    values = pa.array(["unknown"])

    with pytest.raises(ValueError, match="not present in target encoder mapping"):
        encoder.tensor_mapper(values)
    result = feature_mapper(values)

    indices = result if isinstance(result, torch.Tensor) else result.values
    assert indices.view(-1).tolist() == [-1]


def test_strict_integer_multilabel_preserves_precision_with_null_children() -> None:
    """Dropping null children must not round large integer labels through floats."""
    mapper = MultiCategoricalTensorMapper(
        [[2**63 - 1, 10], [0, 5]], sep="|", strict=True
    )
    values = pa.array([[2**63 - 1, None], [], [0]], type=pa.list_(pa.int64()))

    result = mapper(values)

    torch.testing.assert_close(result.values, torch.tensor([0, 1]))
    torch.testing.assert_close(result.offset, torch.tensor([0, 1, 1, 2]))


def test_unknown_target_error_deduplicates_labels() -> None:
    """Repeated invalid rows report each sampled label once."""
    encoder = TargetEncoder.from_encoder(
        TaskType.MULTICLASS_CLASSIFICATION,
        Index(_stats={ColStatType.CATEGORY_COUNTS: [["known", 10]]}),
    )

    with pytest.raises(ValueError) as error:
        encoder.tensor_mapper(pa.array(["unknown", "unknown", "other"]))

    assert str(error.value).endswith("['unknown', 'other']")
