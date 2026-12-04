# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Normalize stored target vocabularies using physical training-table types."""

from unittest.mock import Mock

import pyarrow as pa
import pytest
import torch
from kumo_core.encoders.config import EncodersConfig, TargetEncoderConfig
from kumo_core.encoders.target.base import TargetEncoder
from kumo_core.encoders.target.categorical import CategoricalTargetEncoder
from kumo_core.encoders.target.multicategorical import MultiCategoricalTargetEncoder
from kumo_core.task_dataset import DiskgraphTaskManifest
from kumoapi.encoder import Index, MultiCategorical
from kumoapi.task import TaskType
from kumoapi.typing import ColStatType
from pydantic import TypeAdapter


@pytest.mark.parametrize(
    ("dtype", "stored_labels", "targets"),
    [
        (pa.int64(), ["2", "0", "1"], [2, 0, 1]),
        (pa.int64(), [2, 0, 1], [2, 0, 1]),
        (pa.int64(), [str(2**63 - 1), "0", "-1"], [2**63 - 1, 0, -1]),
        (pa.uint64(), [2**63, 0], [2**63, 0]),
        (pa.uint64(), [2**64 - 1, 0], [2**64 - 1, 0]),
        (pa.uint64(), [str(2**63), "0"], [2**63, 0]),
        (pa.uint64(), [str(2**64 - 1), "0"], [2**64 - 1, 0]),
        (pa.float64(), ["2.5", "0", "1"], [2.5, 0.0, 1.0]),
        (pa.bool_(), ["true", "false"], [True, False]),
        (pa.bool_(), [True, False], [True, False]),
        (pa.string(), ["002", "0", "1"], ["002", "0", "1"]),
        (pa.binary(), ["002", "0", "1"], [b"002", b"0", b"1"]),
    ],
)
def test_restored_target_vocabulary_uses_physical_dtype(
    dtype: pa.DataType,
    stored_labels: list[str | int | float | bool],
    targets: list[str | bytes | int | float | bool],
) -> None:
    """Old and typed encoders.json retain class IDs when rebuilt for a table."""
    counts = [[label, 10 - index] for index, label in enumerate(stored_labels)]
    config = EncodersConfig(
        target=TargetEncoderConfig(
            "TARGET", Index(_stats={ColStatType.CATEGORY_COUNTS: counts})
        )
    )
    serde = TypeAdapter(EncodersConfig)
    restored = serde.validate_json(serde.dump_json(config))
    assert restored.target is not None
    encoder = TargetEncoder.from_encoder(
        TaskType.MULTICLASS_CLASSIFICATION,
        restored.target.encoder,
        target_dtype=dtype,
    )
    assert isinstance(encoder, CategoricalTargetEncoder)

    result = encoder.tensor_mapper(pa.array(targets, type=dtype))

    torch.testing.assert_close(result.view(-1), torch.arange(len(targets)))
    assert encoder.tensor_mapper.mapping.tolist() == targets
    assert restored.target.encoder._stats[ColStatType.CATEGORY_COUNTS] == counts


def test_binary_normalization_preserves_checkpoint_orientation() -> None:
    """Converting vocabulary types must not reverse a saved binary model's head."""
    config = Index(_stats={ColStatType.CATEGORY_COUNTS: [["2", 10], ["10", 5]]})
    original = TargetEncoder.from_encoder(TaskType.BINARY_CLASSIFICATION, config)
    normalized = TargetEncoder.from_encoder(
        TaskType.BINARY_CLASSIFICATION, config, target_dtype=pa.int64()
    )
    assert isinstance(normalized, CategoricalTargetEncoder)
    assert isinstance(original, CategoricalTargetEncoder)

    result = normalized.encode_tensor(normalized.tensor_mapper(pa.array([2, 10])))
    expected = original.encode_tensor(original.tensor_mapper(pa.array(["2", "10"])))

    torch.testing.assert_close(result, expected)
    assert normalized.decode(torch.tensor([[0], [1]])).tolist() == [10, 2]


@pytest.mark.parametrize("dtype", [pa.int64(), pa.string()])
def test_multilabel_vocabulary_uses_list_element_type(dtype: pa.DataType) -> None:
    """List targets retain class order, missing rows, and unknown-label checks."""
    config = MultiCategorical(
        _stats={
            ColStatType.MULTI_CATEGORY_COUNTS: [["2", 10], ["0", 5]],
            ColStatType.MULTI_CATEGORIES_SEPARATOR: "|",
        }
    )
    encoder = TargetEncoder.from_encoder(
        TaskType.MULTILABEL_CLASSIFICATION, config, target_dtype=pa.list_(dtype)
    )
    assert isinstance(encoder, MultiCategoricalTargetEncoder)
    labels = [2, 0] if pa.types.is_integer(dtype) else ["2", "0"]

    mapped = encoder.tensor_mapper(pa.array([labels, [], None], type=pa.list_(dtype)))
    result = encoder.encode_tensor(mapped)

    torch.testing.assert_close(
        result, torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    )
    unknown = 5 if pa.types.is_integer(dtype) else "5"
    with pytest.raises(ValueError, match="not present in target encoder mapping"):
        encoder.tensor_mapper(pa.array([[unknown]], type=pa.list_(dtype)))


def test_invalid_vocabulary_fails_during_construction() -> None:
    """Invalid persisted labels fail before a mapper can publish invalid IDs."""
    config = Index(_stats={ColStatType.CATEGORY_COUNTS: [["invalid", 10]]})

    with pytest.raises(ValueError, match="Target vocabulary cannot be converted"):
        TargetEncoder.from_encoder(
            TaskType.MULTICLASS_CLASSIFICATION, config, target_dtype=pa.int64()
        )


@pytest.mark.parametrize("labeled", [False, True])
def test_manifest_reads_actual_target_dtype(
    monkeypatch: pytest.MonkeyPatch, labeled: bool
) -> None:
    """Seed schemas override legacy string metadata without reading target rows."""
    runtime = {
        "table": {"columns": {"primary_target": "TARGET1"}},
        "graph": {"index_path": "/graph"},
        "stages": {
            "train": {"index_path": "train_tables/tt", "table_name": "train_seeds"}
        },
    }
    schema = pa.schema([("ENTITY1", pa.int64())])
    if labeled:
        schema = schema.append(pa.field("TARGET1", pa.int64()))
    read_schema = Mock(return_value=schema)
    monkeypatch.setattr(
        "kumo_core.task_dataset._load_manifest_json", Mock(return_value=runtime)
    )
    monkeypatch.setattr("kumo_core.task_dataset.pq.read_schema", read_schema)
    manifest = DiskgraphTaskManifest(
        manifest_path="/bundle/manifest.json",
        runtime_manifest_path="/bundle/runtime_manifest.json",
        manifest={},
        metadata={},
        feature_schema={"target_encoder_input": {"dtype": "string"}},
        graph_runtime_metadata={},
    )

    result = manifest.target_dtype

    assert result == (pa.int64() if labeled else None)
    read_schema.assert_called_once_with(
        "/graph/train_tables/tt/train_seeds/part-00000.parquet"
    )


def test_trainer_normalizes_a_restored_vocabulary_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resume uses saved counts and the current table's schema, then caches the mapper."""
    from kumo_core.train.diskgraph_nested_trainer import DiskgraphNestedTrainer

    trainer = object.__new__(DiskgraphNestedTrainer)
    trainer.task = Mock(task_type=TaskType.MULTICLASS_CLASSIFICATION)
    trainer.encoders = EncodersConfig(
        target=TargetEncoderConfig(
            "TARGET",
            Index(_stats={ColStatType.CATEGORY_COUNTS: [["2", 10], ["0", 5]]}),
        )
    )
    assert trainer.encoders.target is not None
    trainer.encoders.target.record_dtype(pa.int64())
    trainer._target_encoder = None
    trainer.diskgraph_task_dataset_bundle_dir = "/bundle"
    load = Mock(side_effect=AssertionError("Prediction must use persisted dtype"))
    monkeypatch.setattr(DiskgraphTaskManifest, "load", load)

    encoder = trainer.target_encoder

    assert encoder is trainer.target_encoder
    assert isinstance(encoder, CategoricalTargetEncoder)
    torch.testing.assert_close(
        encoder.tensor_mapper(pa.array([2, 0])), torch.tensor([[0], [1]])
    )
    load.assert_not_called()


def test_typed_null_multilabel_batch_selects_list_decoding() -> None:
    """Typed all-null list inputs establish list decoding for numeric categories."""
    config = MultiCategorical(
        _stats={
            ColStatType.MULTI_CATEGORY_COUNTS: [["42", 10]],
            ColStatType.MULTI_CATEGORIES_SEPARATOR: "|",
        }
    )
    encoder = TargetEncoder.from_encoder(
        TaskType.MULTILABEL_CLASSIFICATION,
        config,
        target_dtype=pa.list_(pa.int64()),
    )
    encoder.tensor_mapper(pa.array([None], type=pa.list_(pa.int64())))

    result = encoder.decode(torch.tensor([[1.0]]))

    assert result.iloc[0].tolist() == [42]


@pytest.mark.parametrize("stored_as_strings", [False, True])
def test_unsigned_multilabel_vocabulary_preserves_full_range(
    stored_as_strings: bool,
) -> None:
    """Native and saved unsigned classes retain exact IDs through multi-hot encoding."""
    labels = [2**64 - 1, 2**63, 0]
    counts = [
        [str(label) if stored_as_strings else label, 10 - index]
        for index, label in enumerate(labels)
    ]
    config = MultiCategorical(
        _stats={
            ColStatType.MULTI_CATEGORY_COUNTS: counts,
            ColStatType.MULTI_CATEGORIES_SEPARATOR: "|",
        }
    )
    encoder = TargetEncoder.from_encoder(
        TaskType.MULTILABEL_CLASSIFICATION,
        config,
        target_dtype=pa.list_(pa.uint64()),
    )
    assert isinstance(encoder, MultiCategoricalTargetEncoder)
    targets = pa.array([[2**64 - 1, 2**63], [0], []], type=pa.list_(pa.uint64()))

    result = encoder.encode_tensor(encoder.tensor_mapper(targets))

    assert encoder.tensor_mapper.mapping.tolist() == labels
    torch.testing.assert_close(
        result, torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    )


@pytest.mark.parametrize(
    ("label", "dtype"),
    [(-1, pa.uint64()), (2**64, pa.uint64()), (2**63, pa.int64()), (1.5, pa.int64())],
)
def test_target_vocabulary_rejects_overflow_and_fractional_integer_labels(
    label: float, dtype: pa.DataType
) -> None:
    """Explicit integer construction must preserve overflow and truncation checks."""
    config = Index(_stats={ColStatType.CATEGORY_COUNTS: [[label, 10], [0, 5]]})

    with pytest.raises(ValueError, match="Target vocabulary cannot be converted"):
        TargetEncoder.from_encoder(
            TaskType.MULTICLASS_CLASSIFICATION, config, target_dtype=dtype
        )
