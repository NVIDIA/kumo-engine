# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arrow evaluation formatting without a trainer runtime."""

import gc
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pytest
import torch
from kumo_core.encoders.target.categorical import CategoricalTargetEncoder
from kumo_core.encoders.target.numerical import NumericalTargetEncoder
from kumo_core.encoders.tensor_mapper import CategoricalTensorMapper
from kumo_core.train.formatting import (
    _arrow_target_classes,
    _classification_prediction_table,
    _decode_arrow_target,
    _seed_time_to_datetime64_ns,
)
from kumo_core.types import TaskType


@pytest.mark.parametrize('forecast', [False, True])
@pytest.mark.parametrize('log_transform', [False, True])
def test_decode_numerical_arrow_targets(
    forecast: bool,
    log_transform: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decode numerical targets and horizon tensors without the pandas mapper."""
    encoder = NumericalTargetEncoder(offset=3.0, scale=2.0, log_transform=log_transform)
    values = torch.tensor([[0.0, 1.0], [2.0, float('nan')]])
    if not forecast:
        values = values.reshape(-1, 1)
    expected = encoder.decode_tensor(values).numpy().reshape(-1)

    def reject_backward(tensor: torch.Tensor) -> None:
        raise AssertionError('Arrow decoding must not call the pandas mapper')

    monkeypatch.setattr(encoder.tensor_mapper, 'backward', reject_backward)
    decoded = _decode_arrow_target(encoder, values)

    assert isinstance(decoded, pa.Array)
    assert decoded.null_count == 1
    np.testing.assert_allclose(decoded.to_numpy(zero_copy_only=False), expected)


@pytest.mark.parametrize('mixed', [False, True])
def test_decode_categorical_arrow_targets(mixed: bool) -> None:
    """Mixed vocabularies normalize once and negative target indices stay null."""
    names = [1, 'two', 3] if mixed else [1, 2, 3]
    encoder = CategoricalTargetEncoder(
        TaskType.MULTICLASS_CLASSIFICATION,
        CategoricalTensorMapper([[name, 10 - i] for i, name in enumerate(names)]),
    )
    classes = _arrow_target_classes(encoder)

    decoded = _decode_arrow_target(encoder, torch.tensor([[2], [-1], [0]]), classes)

    assert decoded.to_pylist() == (['3', None, '1'] if mixed else [3, None, 1])
    assert classes.type == (pa.string() if mixed else pa.int64())


def test_decode_binary_arrow_targets_respects_reversed_mapping() -> None:
    """Binary target decoding honors the encoder's frequency-sorted vocabulary."""
    encoder = CategoricalTargetEncoder(
        TaskType.BINARY_CLASSIFICATION,
        CategoricalTensorMapper([['True', 10], ['False', 2]]),
    )

    decoded = _decode_arrow_target(encoder, torch.tensor([[0], [1]]))

    assert decoded.to_pylist() == ['False', 'True']


@pytest.mark.parametrize(
    'task_type',
    [
        TaskType.MULTICLASS_CLASSIFICATION,
        TaskType.MULTILABEL_CLASSIFICATION,
        TaskType.MULTILABEL_RANKING,
    ],
)
@pytest.mark.parametrize('top_k', [1, 2, 5])
def test_arrow_class_rows_preserve_keys_scores_and_eval_labels(
    task_type: TaskType,
    top_k: int,
) -> None:
    """Top-k rows preserve large nullable keys and align labels with class scores."""
    base = pa.table({'ENTITY': pa.array([2**63 + 1, None], type=pa.uint64())})
    prob = torch.tensor([[0.8, 0.2, 0.5], [0.1, 0.9, 0.4]])
    pred = torch.tensor([[1, 0, 0], [0, 1, 1]])
    label = torch.tensor([[0, 1, 1], [1, 0, 1]])
    classes = pa.array(['A', 'B', 'C'])

    table = _classification_prediction_table(
        base, {'prob': prob, 'pred': pred, 'label': label}, classes, task_type, top_k
    )

    k = min(top_k, 3)
    positions = [[0, 2, 1][:k], [1, 2, 0][:k]]
    assert table['ENTITY'].to_pylist() == [2**63 + 1] * k + [None] * k
    assert table['CLASS'].to_pylist() == [
        classes[index].as_py() for row in positions for index in row
    ]
    np.testing.assert_allclose(
        table['SCORE'].to_numpy(),
        [prob[row, index] for row in range(2) for index in positions[row]],
    )
    if task_type == TaskType.MULTICLASS_CLASSIFICATION:
        assert 'LABEL' not in table.column_names
        assert table['PREDICTED'].to_pylist() == ([True] + [False] * (k - 1)) * 2
    else:
        assert table['LABEL'].to_pylist() == [
            bool(label[row, index]) for row in range(2) for index in positions[row]
        ]
        if task_type == TaskType.MULTILABEL_CLASSIFICATION:
            assert table['PREDICTED'].to_pylist() == [
                bool(pred[row, index]) for row in range(2) for index in positions[row]
            ]
        else:
            assert 'PREDICTED' not in table.column_names
            assert table.column_names[-1] == 'LABEL'


def test_arrow_prediction_class_rows_do_not_add_eval_labels() -> None:
    """The prediction path keeps its original schema when no eval label is given."""
    table = _classification_prediction_table(
        pa.table({'ENTITY': [1]}),
        {'prob': torch.tensor([[0.9, 0.1]]), 'pred': torch.tensor([[1, 0]])},
        pa.array(['A', 'B']),
        TaskType.MULTILABEL_CLASSIFICATION,
        2,
    )

    assert table.column_names == ['ENTITY', 'PREDICTED', 'CLASS', 'SCORE']


def test_empty_arrow_class_rows_keep_typed_schema() -> None:
    """Empty evaluation batches retain key, label and class column types."""
    table = _classification_prediction_table(
        pa.table({'ENTITY': pa.array([], type=pa.uint64())}),
        {
            'prob': torch.empty(0, 2),
            'pred': torch.empty(0, 2),
            'label': torch.empty(0, 2),
        },
        pa.array(['A', 'B']),
        TaskType.MULTILABEL_CLASSIFICATION,
        2,
    )

    assert table.num_rows == 0
    assert table['ENTITY'].type == pa.uint64()
    assert table['LABEL'].type == pa.bool_()
    assert table['CLASS'].type == pa.string()


@pytest.mark.parametrize('values', [[], [0, 1, -1], [1_406_073_600_000_000_001]])
def test_seed_time_to_datetime64_ns_preserves_nanoseconds(values: list[int]) -> None:
    """Seed timestamps preserve epoch values, signed offsets and ns precision."""
    time = torch.tensor(values, dtype=torch.int64)

    timestamps = _seed_time_to_datetime64_ns(time)

    assert isinstance(timestamps, pa.Array)
    assert timestamps.type == pa.timestamp('ns')
    assert timestamps.cast(pa.int64()).to_pylist() == values


def test_seed_time_to_datetime64_ns_moves_tensor_to_cpu() -> None:
    """Accelerator-backed output is detached and moved to CPU before conversion."""
    time = Mock(spec=torch.Tensor)
    time.detach.return_value.cpu.return_value = torch.tensor(
        [1_406_073_600_000_000_001]
    )

    timestamps = _seed_time_to_datetime64_ns(time)

    time.detach.assert_called_once_with()
    time.detach.return_value.cpu.assert_called_once_with()
    time.numpy.assert_not_called()
    assert timestamps.cast(pa.int64()).to_pylist() == [1_406_073_600_000_000_001]


def test_seed_time_to_datetime64_ns_shares_cpu_buffer() -> None:
    """Arrow retains a contiguous CPU tensor buffer without copying its values."""
    time = torch.tensor([1_406_073_600_000_000_001], dtype=torch.int64)

    timestamps = _seed_time_to_datetime64_ns(time)
    assert timestamps.buffers()[1].address == time.data_ptr()
    del time
    gc.collect()

    assert timestamps.cast(pa.int64()).to_pylist() == [1_406_073_600_000_000_001]


def test_seed_time_to_datetime64_ns_accepts_strided_tensor() -> None:
    """Strided CPU tensor views preserve selected nanosecond timestamps."""
    time = torch.tensor([0, 1, 2, 3], dtype=torch.int64)[::2]

    timestamps = _seed_time_to_datetime64_ns(time)

    assert timestamps.cast(pa.int64()).to_pylist() == [0, 2]


def test_seed_time_to_datetime64_ns_preserves_missing_timestamps() -> None:
    """The int64 NaT sentinel retains its existing meaning as a missing time."""
    time = torch.tensor([0, torch.iinfo(torch.int64).min], dtype=torch.int64)

    timestamps = _seed_time_to_datetime64_ns(time)

    assert timestamps.type == pa.timestamp('ns')
    assert timestamps.cast(pa.int64()).to_pylist() == [0, None]
