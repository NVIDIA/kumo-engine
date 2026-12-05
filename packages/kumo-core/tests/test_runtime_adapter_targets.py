# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target conversion at the runtime adapter's seed-table boundary."""

from unittest.mock import patch

import pyarrow as pa
import pytest
import torch
from kumo_core.diskgraph.runtime_adapter import NormalizedTask, _attach_seed_table
from kumo_core.encoders.target.base import TargetEncoder
from kumo_core.encoders.target.numerical import NumericalTargetEncoder
from kumoapi.encoder import Index, MultiCategorical
from kumoapi.task import TaskType
from kumoapi.typing import ColStatType
from torch_frame.data import MultiNestedTensor
from torch_geometric.data import HeteroData


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize(
    ("task_type", "target", "encoder"),
    [
        ("regression", pa.array([1.0, None, 3.0]), NumericalTargetEncoder(10, 2)),
        (None, pa.array([1.0, 2.0]), NumericalTargetEncoder(10, 2)),
        (
            "multiclass_classification",
            pa.array(["known", "other", "known"]),
            TargetEncoder.from_encoder(
                TaskType.MULTICLASS_CLASSIFICATION,
                Index(
                    _stats={ColStatType.CATEGORY_COUNTS: [["known", 10], ["other", 5]]}
                ),
                target_dtype=pa.string(),
            ),
        ),
        (
            "multilabel_classification",
            pa.array(["known;other", "", None, "other"]),
            TargetEncoder.from_encoder(
                TaskType.MULTILABEL_CLASSIFICATION,
                MultiCategorical(
                    _stats={
                        ColStatType.MULTI_CATEGORY_COUNTS: [
                            ["known", 10],
                            ["other", 5],
                        ],
                        ColStatType.MULTI_CATEGORIES_SEPARATOR: ";",
                    }
                ),
                target_dtype=pa.string(),
            ),
        ),
        (
            "multilabel_ranking",
            pa.array(["known;other", "", None]),
            TargetEncoder.from_encoder(
                TaskType.MULTILABEL_RANKING,
                MultiCategorical(
                    _stats={
                        ColStatType.MULTI_CATEGORY_COUNTS: [
                            ["known", 10],
                            ["other", 5],
                        ],
                        ColStatType.MULTI_CATEGORIES_SEPARATOR: ";",
                    }
                ),
                target_dtype=pa.string(),
            ),
        ),
    ],
)
def test_seed_target_uses_tensor_mapper(
    chunked: bool,
    task_type: str | None,
    target: pa.Array | pa.ChunkedArray,
    encoder: TargetEncoder,
) -> None:
    """Delegate Arrow conversion without applying the later training transform."""
    if chunked:
        target = pa.chunked_array([target.slice(0, 1), target.slice(1)])
    expected = encoder.tensor_mapper(target)
    task = NormalizedTask(input_ids=None, seed_node_id=None, target=target)
    hetero = HeteroData()

    with (
        patch.object(
            encoder.tensor_mapper, "forward", wraps=encoder.tensor_mapper.forward
        ) as mapper,
        patch.object(encoder, "encode_tensor") as encode_tensor,
    ):
        _attach_seed_table(
            hetero, task, "train_table", task_type=task_type, target_encoder=encoder
        )

    mapper.assert_called_once()
    encode_tensor.assert_not_called()
    result = hetero["train_table"].y
    if isinstance(expected, MultiNestedTensor):
        assert isinstance(result, MultiNestedTensor)
        torch.testing.assert_close(result.values, expected.values)
        torch.testing.assert_close(result.offset, expected.offset)
    else:
        torch.testing.assert_close(result, expected, equal_nan=True)


@pytest.mark.parametrize(
    "task_type", ["static_link_prediction", "temporal_link_prediction"]
)
@pytest.mark.parametrize("chunked", [False, True])
def test_link_prediction_bypasses_mapper(task_type: str, chunked: bool) -> None:
    """LP targets remain flat int64 node IDs without invoking the mapper."""
    target = pa.array([2**54 + 1, 2**54 + 3], type=pa.int64())
    if chunked:
        target = pa.chunked_array([target.slice(0, 1), target.slice(1)])
    task = NormalizedTask(input_ids=None, seed_node_id=None, target=target)
    hetero = HeteroData()
    encoder = NumericalTargetEncoder(0, 1)

    with patch.object(encoder.tensor_mapper, "forward") as mapper:
        _attach_seed_table(
            hetero, task, "train_table", task_type=task_type, target_encoder=encoder
        )

    mapper.assert_not_called()
    torch.testing.assert_close(
        hetero["train_table"].y, torch.tensor([2**54 + 1, 2**54 + 3])
    )


@pytest.mark.parametrize(
    "task_type",
    ["static_link_prediction", "temporal_link_prediction", "forecasting", "regression"],
)
def test_absent_target_does_not_attach_y(task_type: str) -> None:
    """Unlabeled batches do not require an encoder or attach target tensors."""
    hetero = HeteroData()
    task = NormalizedTask(input_ids=None, seed_node_id=None)

    _attach_seed_table(hetero, task, "train_table", task_type=task_type)

    assert "y" not in hetero["train_table"]


def test_forecasting_skips_target_without_encoder() -> None:
    """Forecasting keeps its separate sequence supervision path."""
    hetero = HeteroData()
    task = NormalizedTask(
        input_ids=None, seed_node_id=None, target=pa.array([[1.0, 2.0]])
    )

    _attach_seed_table(hetero, task, "train_table", task_type="forecasting")

    assert "y" not in hetero["train_table"]


def test_supervised_target_requires_encoder() -> None:
    """A missing supervised target encoder raises a clear configuration error."""
    task = NormalizedTask(input_ids=None, seed_node_id=None, target=pa.array([1.0]))

    with pytest.raises(ValueError, match="target encoder is required"):
        _attach_seed_table(HeteroData(), task, "train_table", task_type="regression")
