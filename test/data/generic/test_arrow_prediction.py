# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify Arrow binary prediction values, schema, and validation."""

import pyarrow as pa
import pytest
import torch
from kumo_core.diskgraph.arrow_prediction import binary_prediction_table


@pytest.mark.parametrize(
    "keys",
    [
        pa.array([2**63 + 1, None, 9], type=pa.uint64()),
        pa.array(["a", None, "c"], type=pa.string()),
        pa.array(["a", None, "c"], type=pa.large_string()),
    ],
)
def test_binary_arrow_output(keys: pa.Array) -> None:
    """Preserve exact keys and add Boolean labels and float32 probabilities."""
    base = pa.table({"ENTITY": keys})
    labels = torch.tensor([False, True, False])
    scores = torch.tensor([[0.8, 0.2], [0.1, 0.9], [0.6, 0.4]])

    result = binary_prediction_table(base, labels, scores)

    assert result.column_names == ["ENTITY", "TARGET_PRED", "False_PROB", "True_PROB"]
    assert result.column("ENTITY").combine_chunks().equals(keys)
    assert result.column("ENTITY").chunk(0).buffers()[-1].address == (
        keys.buffers()[-1].address
    )
    assert result.column("TARGET_PRED").to_pylist() == [False, True, False]
    assert result.schema.field("TARGET_PRED").type == pa.bool_()
    for index, name in enumerate(["False_PROB", "True_PROB"]):
        assert result.schema.field(name).type == pa.float32()
        assert (
            result.column(name)
            .combine_chunks()
            .equals(pa.array(scores[:, index].numpy()))
        )


def test_binary_arrow_empty_output() -> None:
    """Preserve a stable schema for an empty typed prediction batch."""
    result = binary_prediction_table(
        pa.table({"ENTITY": pa.array([], type=pa.int64())}),
        torch.empty(0, dtype=torch.bool),
        torch.empty(0, 2),
    )

    assert result.num_rows == 0
    assert result.schema.field("True_PROB").type == pa.float32()


def test_binary_arrow_invalid_shapes() -> None:
    """Reject mismatched row counts instead of writing misaligned predictions."""
    with pytest.raises(ValueError, match="seed row count"):
        binary_prediction_table(
            pa.table({"ENTITY": [1, 2]}),
            torch.tensor([True]),
            torch.zeros(2, 2),
        )


def test_binary_arrow_invalid_dtypes() -> None:
    """Reject undecoded labels that would change the prediction output type."""
    with pytest.raises(TypeError, match="Boolean"):
        binary_prediction_table(
            pa.table({"ENTITY": [1]}), torch.tensor([1]), torch.zeros(1, 2)
        )


def test_suppress_binary_labels() -> None:
    """Keep score-only binary output labels nullable without a DataFrame."""
    result = binary_prediction_table(
        pa.table({"ENTITY": [1, 2]}),
        torch.tensor([False, True]),
        torch.tensor([[0.8, 0.2], [0.1, 0.9]]),
        binary_labels=False,
    )
    assert result.column("TARGET_PRED").type == pa.bool_()
    assert result.column("TARGET_PRED").null_count == 2
    assert result.column("True_PROB").to_pylist() == pytest.approx([0.2, 0.9])


@pytest.fixture
def auto_setup_kumo_backend() -> bool:
    """Keep these pure unit tests independent of external services."""
    return False
