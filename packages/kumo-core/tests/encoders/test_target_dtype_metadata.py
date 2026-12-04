# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model encoder metadata preserves target types without prediction labels."""

from unittest.mock import Mock

import pyarrow as pa
import pytest
import torch
from kumo_core.encoders.config import EncodersConfig, TargetEncoderConfig
from kumo_core.encoders.target.categorical import CategoricalTargetEncoder
from kumo_core.encoders.target.multicategorical import MultiCategoricalTargetEncoder
from kumoapi.encoder import Index, MultiCategorical
from kumoapi.task import TaskType
from kumoapi.typing import ColStatType
from pydantic import TypeAdapter, ValidationError


@pytest.mark.parametrize(
    ("dtype", "encoded"),
    [
        (pa.int64(), "int64"),
        (pa.uint64(), "uint64"),
        (pa.float32(), "float"),
        (pa.bool_(), "bool"),
        (pa.string(), "string"),
        (pa.binary(), "binary"),
        (pa.duration("ns"), "duration[ns]"),
        (pa.list_(pa.int64()), ["list", "int64"]),
        (pa.large_list(pa.string()), ["large_list", "string"]),
        (pa.list_(pa.int64(), 2), ["fixed_size_list", "int64", 2]),
        (
            pa.dictionary(pa.int32(), pa.string()),
            ["dictionary", "int32", "string", False],
        ),
        (
            pa.dictionary(pa.int32(), pa.string(), ordered=True),
            ["dictionary", "int32", "string", True],
        ),
    ],
)
def test_target_dtype_metadata_round_trip(
    dtype: pa.DataType, encoded: str | list[str | int | bool]
) -> None:
    """Readable scalar aliases and tagged arrays survive JSON serialization."""
    config = EncodersConfig(target=TargetEncoderConfig("TARGET", Index()))
    assert config.target is not None
    config.target.record_dtype(dtype)
    serde = TypeAdapter(EncodersConfig)

    payload = serde.dump_python(config, mode="json")
    restored = serde.validate_json(serde.dump_json(config))

    assert payload["target"]["target_dtype"] == encoded
    assert restored.schema_version == 2
    assert restored.target is not None
    assert restored.target.arrow_dtype == dtype


def test_unversioned_metadata_loads_as_version_one() -> None:
    """Old encoder files remain readable and explicitly lack target dtype metadata."""
    config = EncodersConfig(target=TargetEncoderConfig("TARGET", Index()))
    serde = TypeAdapter(EncodersConfig)
    legacy = serde.dump_python(config, mode="json")
    legacy.pop("schema_version")
    legacy["target"].pop("target_dtype")

    restored = serde.validate_python(legacy)

    assert restored.schema_version == 1
    assert restored.target is not None
    assert restored.target.arrow_dtype is None


def test_future_encoder_metadata_version_is_rejected() -> None:
    """A future metadata schema must not be silently interpreted as version two."""
    with pytest.raises(ValidationError, match="schema_version"):
        TypeAdapter(EncodersConfig).validate_python({"schema_version": 3})


@pytest.mark.parametrize(
    "encoded",
    [
        "unknown_type",
        [],
        ["list"],
        ["list", "unknown_type"],
        ["unknown_container", "int64"],
        ["list", "int64", 2],
        ["fixed_size_list", "int64", -1],
        ["fixed_size_list", "int64", True],
        ["dictionary", "string", "string", False],
        ["dictionary", "int32", "string", "false"],
    ],
)
def test_corrupt_target_dtype_metadata_is_rejected(
    encoded: str | list[str | int | bool],
) -> None:
    """Malformed dtype metadata fails explicitly rather than defaulting to strings."""
    config = TargetEncoderConfig("TARGET", Index(), target_dtype=encoded)

    with pytest.raises(ValueError, match="Invalid saved target dtype metadata"):
        _ = config.arrow_dtype


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("already_recorded", [False, True])
def test_training_persists_dtype_before_saving_encoder_metadata(
    monkeypatch: pytest.MonkeyPatch, resumed: bool, already_recorded: bool
) -> None:
    """New fits and resumed checkpoints save a dtype for unlabeled prediction."""
    import kumo_core.automl.auto_trainer as automl
    import kumo_core.train.trainer as trainer_module

    config = EncodersConfig(
        target=TargetEncoderConfig(
            "TARGET", Index(_stats={ColStatType.CATEGORY_COUNTS: [["2", 10], ["0", 5]]})
        ),
        schema_version=1,
    )
    assert config.target is not None
    if already_recorded:
        config.target.record_dtype(pa.int64())
    load_manifest = Mock(return_value=Mock(target_dtype=pa.int64()))
    saved: list[bytes] = []

    def capture_metadata(value: EncodersConfig, path: str) -> None:
        """Capture serialized model metadata without writing to a filesystem."""
        assert path == "/runs/task/automl/encoders.json"
        saved.append(TypeAdapter(EncodersConfig).dump_json(value))

    monkeypatch.setattr(automl, "load_encoders", Mock(return_value=config))
    monkeypatch.setattr(automl.DiskgraphTaskManifest, "load", load_manifest)
    monkeypatch.setattr(automl, "apply_na_strategy", Mock())
    monkeypatch.setattr(automl, "apply_encoder_overrides", Mock())
    monkeypatch.setattr(trainer_module, "save_json", capture_metadata)
    trainer = object.__new__(automl.AutoTrainer)
    trainer.checkpoint_path = "/old/checkpoint.ckpt" if resumed else None
    trainer.checkpoint_encoder_dir = "/old"
    trainer.root_dir = "/runs"
    trainer.task = Mock()
    trainer.task.name = "task"
    trainer.diskgraph_task_dataset_bundle_dir = "/labeled-bundle"
    trainer.space = Mock()
    trainer.space.column_processing.get_encoder_overrides.return_value = {}

    trainer._resolve_encoders()
    restored = TypeAdapter(EncodersConfig).validate_json(saved[0])

    assert restored.schema_version == 2
    assert restored.target is not None
    assert restored.target.arrow_dtype == pa.int64()
    if already_recorded:
        load_manifest.assert_not_called()
    else:
        load_manifest.assert_called_once_with("/labeled-bundle/manifest.json")


@pytest.mark.parametrize("multilabel", [False, True])
@pytest.mark.parametrize("record_dtype", [False, True])
def test_prediction_restores_label_types_without_reading_target_rows(
    monkeypatch: pytest.MonkeyPatch, multilabel: bool, record_dtype: bool
) -> None:
    """Reloaded models use saved types; legacy vocabularies decode to strings."""
    from kumo_core.task_dataset import DiskgraphTaskManifest
    from kumo_core.train.diskgraph_nested_trainer import DiskgraphNestedTrainer

    config = (
        MultiCategorical(
            _stats={
                ColStatType.MULTI_CATEGORY_COUNTS: [["2", 10], ["0", 5]],
                ColStatType.MULTI_CATEGORIES_SEPARATOR: "|",
            }
        )
        if multilabel
        else Index(_stats={ColStatType.CATEGORY_COUNTS: [["2", 10], ["0", 5]]})
    )
    encoders = EncodersConfig(target=TargetEncoderConfig("TARGET", config))
    assert encoders.target is not None
    if record_dtype:
        encoders.target.record_dtype(pa.list_(pa.int64()) if multilabel else pa.int64())
    serde = TypeAdapter(EncodersConfig)
    payload = serde.dump_python(encoders, mode="json")
    if not record_dtype:
        payload.pop("schema_version")
        payload["target"].pop("target_dtype")
    trainer = object.__new__(DiskgraphNestedTrainer)
    trainer.task = Mock(
        task_type=(
            TaskType.MULTILABEL_CLASSIFICATION
            if multilabel
            else TaskType.MULTICLASS_CLASSIFICATION
        )
    )
    trainer.encoders = serde.validate_python(payload)
    trainer._target_encoder = None
    trainer.diskgraph_task_dataset_bundle_dir = "/unlabeled-prediction-bundle"
    load = Mock(side_effect=AssertionError("Prediction must not read target rows"))
    monkeypatch.setattr(DiskgraphTaskManifest, "load", load)

    encoder = trainer.target_encoder
    assert encoder is not None
    assert isinstance(encoder, CategoricalTargetEncoder | MultiCategoricalTargetEncoder)
    if multilabel:
        result = encoder.decode(torch.tensor([[1.0, 0.0]]))
        if record_dtype:
            assert result.iloc[0].tolist() == [2]
        else:
            assert result.iloc[0] == "2"
    else:
        result = encoder.decode(torch.tensor([[0]]))
        assert result.tolist() == ([2] if record_dtype else ["2"])
    assert encoder.tensor_mapper.mapping.tolist() == (
        [2, 0] if record_dtype else ["2", "0"]
    )
    load.assert_not_called()


def test_legacy_numeric_vocabulary_defaults_to_string_output() -> None:
    """Missing dtype metadata explicitly selects strings even for JSON numbers."""
    from kumo_core.train.diskgraph_nested_trainer import DiskgraphNestedTrainer

    trainer = object.__new__(DiskgraphNestedTrainer)
    trainer.task = Mock(task_type=TaskType.MULTICLASS_CLASSIFICATION)
    trainer.encoders = EncodersConfig(
        target=TargetEncoderConfig(
            "TARGET", Index(_stats={ColStatType.CATEGORY_COUNTS: [[2, 10], [0, 5]]})
        ),
        schema_version=1,
    )
    trainer._target_encoder = None

    encoder = trainer.target_encoder
    assert encoder is not None
    result = encoder.decode(torch.tensor([[0], [1]]))

    assert result.tolist() == ["2", "0"]


@pytest.mark.parametrize(
    "dtype",
    [pa.timestamp("ns", tz="UTC"), pa.struct([("value", pa.int64())])],
)
def test_unsupported_dtype_is_rejected_before_recording(dtype: pa.DataType) -> None:
    """Unsupported aliases fail without modifying an existing configuration."""
    config = TargetEncoderConfig("TARGET", Index(), target_dtype="int64")

    with pytest.raises(ValueError, match="Unsupported target dtype metadata"):
        config.record_dtype(dtype)

    assert config.arrow_dtype == pa.int64()
