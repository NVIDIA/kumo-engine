# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prediction formatting must retain Arrow keys without pandas batch frames."""

from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from kumo_core.encoders.target.base import TargetEncoder
from kumo_core.encoders.target.categorical import CategoricalTargetEncoder
from kumo_core.encoders.target.multicategorical import MultiCategoricalTargetEncoder
from kumo_core.encoders.target.numerical import NumericalTargetEncoder
from kumo_core.encoders.tensor_mapper import (
    CategoricalTensorMapper,
    MultiCategoricalTensorMapper,
)
from kumo_core.evaluation.distribution import NormalDistribution
from kumo_core.score_counts import Counts
from kumo_core.train.diskgraph_nested_trainer import (
    DiskgraphNestedTrainer,
    _classification_prediction_table,
)
from kumo_core.train.formatting import format_prediction
from kumo_core.train.loss import DistributionLoss, MultiQuantileLoss
from kumo_core.train.output import PredOutput
from kumo_core.types import TaskType


def _predict(
    output_dir: Path,
    prediction: dict[str, object],
    encoder: TargetEncoder,
    task_type: TaskType,
    options: dict[str, Any] | None = None,
) -> PredOutput:
    """Run the real output callback with mocked inference and a local writer.

    Args:
        output_dir: Directory for output artifacts.
        prediction: Single model batch to format.
        encoder: Fitted target encoder.
        task_type: Task to format.
        options: Prediction options, with an optional model loss override.

    Returns:
        The final batch produced by the prediction writer.
    """
    options = dict(options or {})
    day = 86_400_000_000_000
    model = SimpleNamespace(
        eval_top_k=None,
        loss=options.pop("loss", object()),
        get_future_unix=lambda time: time.reshape(-1, 1) + torch.tensor([day, 2 * day]),
    )
    trainer = SimpleNamespace(
        task=SimpleNamespace(task_type=task_type),
        target_encoder=encoder,
        predict_setup=Mock(),
        _preprocess_top_k=lambda value: value,
        datamodule=SimpleNamespace(
            _seed_node_type="entities",
            time_col_dict={"entities": "EVENT_TIME"},
            predict_dataloader=lambda: [object()],
            defer_dataloader_worker_shutdown=lambda _: nullcontext(),
            shutdown_dataloader_workers=Mock(),
        ),
        pl_model=model,
        pl_trainer=SimpleNamespace(
            callbacks=[], predict=Mock(return_value=[prediction])
        ),
        best_ckpt="/unused/checkpoint",
    )
    return DiskgraphNestedTrainer.predict(
        cast(DiskgraphNestedTrainer, trainer),
        output_dir=str(output_dir),
        task=SimpleNamespace(train_table=SimpleNamespace(foreign_key_columns=("ID",))),
        **options,
    )


@pytest.mark.parametrize(
    "task_type",
    [
        TaskType.MULTICLASS_CLASSIFICATION,
        TaskType.MULTILABEL_CLASSIFICATION,
        TaskType.MULTILABEL_RANKING,
    ],
)
@pytest.mark.parametrize(
    "labels",
    [
        ["one", "two", "three"],
        [b"one", b"two", b"three"],
        [b"\xff", b"\xfe", b"\x80"],
        [1, "two", 3],
        [10, 20, 30],
        [True, False],
    ],
)
def test_classification_output_without_pandas_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task_type: TaskType,
    labels: list[object],
) -> None:
    """Keep class typing, top-k order, indicators, nullable keys and embeddings."""
    categories = [[label, 10 - index] for index, label in enumerate(labels)]
    if task_type == TaskType.MULTICLASS_CLASSIFICATION:
        encoder = CategoricalTargetEncoder(
            task_type, CategoricalTensorMapper(categories)
        )
    else:
        encoder = MultiCategoricalTargetEncoder(
            MultiCategoricalTensorMapper(categories, sep="|")
        )
    mapping = encoder.tensor_mapper.mapping
    expected_indices = [1, 0, 2, 1] if len(labels) == 3 else [1, 0, 1, 0]
    expected_classes = mapping.to_numpy()[expected_indices]
    if mapping.dtype == object:
        expected_classes = np.asarray(
            [None if pd.isna(value) else str(value) for value in expected_classes],
            dtype=object,
        )
    expected = pa.array(expected_classes, from_pandas=True)
    keys = pa.chunked_array([[2**63 + 5], [None]], type=pa.uint64())
    pred = (
        torch.tensor([[1], [2]])
        if task_type == TaskType.MULTICLASS_CLASSIFICATION
        else torch.tensor([[True, False, True], [False, True, True]])[:, : len(labels)]
    )
    embedding = torch.tensor([[1.0, 2.0], [3.0, float("nan")]])
    prediction = {
        "pkey": keys,
        "time": torch.tensor([1_600_000_000_000_000_000] * 2),
        "pred": pred,
        "prob": torch.tensor([[0.3, 0.6, 0.1], [0.1, 0.2, 0.7]])[:, : len(labels)],
        "embedding": embedding,
    }
    forbidden = Mock(side_effect=AssertionError("pandas formatting was used"))
    monkeypatch.setattr(encoder, "decode", forbidden)
    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "__init__", forbidden)
        patch.setattr(pd.Series, "__init__", forbidden)
        output = _predict(
            tmp_path,
            prediction,
            encoder,
            task_type,
            {
                "top_k": 2,
                "return_embeddings": True,
                "job_start_time": "2026-06-04T12:00:00+03:00",
            },
        )

    assert output.table.column("ID").type == pa.uint64()
    assert output.table.column("ID").to_pylist() == [2**63 + 5] * 2 + [None] * 2
    assert output.table.column("CLASS").combine_chunks().equals(expected)
    assert output.table.column("SCORE").to_pylist() == pytest.approx(
        [0.6, 0.3, 0.7, 0.2] if len(labels) == 3 else [0.6, 0.3, 0.2, 0.1]
    )
    if task_type == TaskType.MULTICLASS_CLASSIFICATION:
        assert output.table.column("PREDICTED").to_pylist() == [True, False] * 2
    elif task_type == TaskType.MULTILABEL_CLASSIFICATION:
        assert output.table.column("PREDICTED").to_pylist() == (
            [False, True, True, True]
            if len(labels) == 3
            else [False, True, True, False]
        )
    else:
        assert "PREDICTED" not in output.table.column_names
    assert output.table.column("JOB_TIMESTAMP")[0].as_py() == datetime(2026, 6, 4, 12)
    assert output.embedding is not None
    assert output.embedding.column("ID").equals(keys)
    assert output.embedding.column("EMBEDDING").to_pylist() == [[1.0, 2.0], [3.0, None]]
    forbidden.assert_not_called()


@pytest.mark.parametrize("task_type", [TaskType.REGRESSION, TaskType.FORECASTING])
@pytest.mark.parametrize("distribution", [False, True])
def test_numerical_quantiles_without_pandas_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task_type: TaskType,
    distribution: bool,
) -> None:
    """Decode and sort quantiles, preserving forecast row and horizon alignment."""
    steps = 2 if task_type == TaskType.FORECASTING else 1
    encoder = NumericalTargetEncoder(offset=10.0, scale=2.0)
    loss = (
        DistributionLoss(task_type, NormalDistribution())
        if distribution
        else MultiQuantileLoss(task_type)
    )
    levels = loss.distribution.quantiles if distribution else loss.quantiles
    quantiles = torch.arange(2 * steps * len(levels), dtype=torch.float32)
    quantiles = quantiles.reshape(2, steps, -1).flip(-1)
    pred = torch.arange(2 * steps, dtype=torch.float32).reshape(2, steps)
    times = torch.tensor([1_600_000_000_000_000_000, 1_700_000_000_000_000_000])
    prediction = {
        "pkey": pa.array([2**63 + 5, None], type=pa.uint64()),
        "time": times,
        "pred": {"loc": pred} if distribution else pred,
        "prob": quantiles,
        "embedding": torch.ones(2, 3),
    }
    base = pa.table({"ID": prediction["pkey"]}).to_pandas(types_mapper=pd.ArrowDtype)
    base["EVENT_TIME"] = times.numpy().astype("datetime64[ns]")
    future = times.reshape(-1, 1) + torch.tensor(
        [86_400_000_000_000, 172_800_000_000_000]
    )
    expected = pa.Table.from_pandas(
        format_prediction(
            df=base,
            target_col_name="TARGET",
            target_encoder=encoder,
            task_type=task_type,
            pred=pred,
            prob=quantiles,
            quantiles=quantiles,
            quantile_names=[str(level) for level in levels],
            time_col_name="EVENT_TIME",
            out_timestamps=future.flatten(),
        ),
        preserve_index=False,
    )
    counts = Counts({"target": (0.0, 11.0, 13.0, 15.0, 17.0)})
    forbidden = Mock(side_effect=AssertionError("pandas formatting was used"))
    monkeypatch.setattr(encoder, "decode", forbidden)
    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "__init__", forbidden)
        patch.setattr(pd.Series, "__init__", forbidden)
        output = _predict(
            tmp_path,
            prediction,
            encoder,
            task_type,
            {
                "loss": loss,
                "return_embeddings": True,
                "prediction_counts": counts,
                "output_extra_fields": {"EMBEDDINGS": ["ANCHOR_TIMESTAMP"]}
                if steps == 2
                else None,
            },
        )

    np.testing.assert_array_equal(
        output.table.column("TARGET_PRED").to_numpy(),
        (pred * 2 + 10).numpy().reshape(-1),
    )
    assert output.table.equals(expected, check_metadata=False)
    for index, level in enumerate(levels):
        np.testing.assert_array_equal(
            output.table.column("q_" + str(level)).to_numpy(),
            (quantiles.sort(dim=-1).values[:, :, index] * 2 + 10).numpy().reshape(-1),
        )
    assert output.table.num_rows == 2 * steps
    assert output.embedding is not None
    assert output.embedding.num_rows == 2
    if steps == 2:
        assert counts.arrays["TARGET_PRED_h1"].sum() == 2
        assert counts.arrays["TARGET_PRED_h2"].sum() == 2
        np.testing.assert_array_equal(
            output.table.column("ANCHOR_TIMESTAMP").cast(pa.int64()).to_numpy(),
            np.repeat(times.numpy(), 2),
        )
        assert "EVENT_TIME" not in output.embedding.column_names
    forbidden.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1])
def test_classification_rejects_nonpositive_top_k(top_k: int) -> None:
    """Reject invalid limits before building class rows."""
    with pytest.raises(ValueError, match="top_k.*greater than 0"):
        _classification_prediction_table(
            pa.table({"ID": [1]}),
            {"prob": torch.tensor([[0.3, 0.7]])},
            pa.array(["a", "b"]),
            TaskType.MULTILABEL_RANKING,
            top_k,
        )


@pytest.mark.parametrize("top_k", [1, 3, 8])
def test_classification_top_k_preserves_nullable_classes(top_k: int) -> None:
    """Cap top-k and repeat typed nullable keys without losing null labels."""
    base = pa.table({"ID": pa.array([2**63 + 1, None], type=pa.uint64())})
    result = _classification_prediction_table(
        base,
        {"prob": torch.tensor([[0.2, 0.7, 0.1], [0.8, 0.15, 0.05]])},
        pa.array([10, None, 30], type=pa.int64()),
        TaskType.MULTILABEL_RANKING,
        top_k,
    )

    k = min(top_k, 3)
    assert result.num_rows == 2 * k
    assert result.column("ID").type == pa.uint64()
    assert result.column("ID").to_pylist() == [2**63 + 1] * k + [None] * k
    assert result.column("CLASS").type == pa.int64()
    assert result.column("CLASS").to_pylist() == (
        [None, 10, 30][:k] + [10, None, 30][:k]
    )


@pytest.mark.parametrize("boolean_predictions", [False, True])
@pytest.mark.parametrize("retained", [False, True])
def test_binary_output_without_pandas_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boolean_predictions: bool,
    retained: bool,
) -> None:
    """Keep binary labels and probability columns without Series decoding."""
    encoder = CategoricalTargetEncoder(
        TaskType.BINARY_CLASSIFICATION,
        CategoricalTensorMapper([[False, 10], [True, 20]]),
    )
    pred = (
        torch.tensor([[True], [False]])
        if boolean_predictions
        else torch.tensor([[0], [1]])
    )
    expected_labels = (
        pred.numpy().reshape(-1).tolist()
        if boolean_predictions
        else encoder.decode(pred).tolist()
    )
    prediction = {
        "pkey": pa.array([1, None], type=pa.int64()),
        "pred": pred,
        "prob": torch.tensor([[0.1, 0.9], [0.8, 0.2]]),
        "embedding": torch.ones(2, 3),
        "prediction_id": ["first", "second"],
    }
    forbidden = Mock(side_effect=AssertionError("pandas formatting was used"))
    monkeypatch.setattr(encoder, "decode", forbidden)
    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "__init__", forbidden)
        patch.setattr(pd.Series, "__init__", forbidden)
        patch.setattr("kumo_core.explain.removal_capture.RemovalCapture", Mock(return_value=object()))
        output = _predict(tmp_path, prediction, encoder, TaskType.BINARY_CLASSIFICATION,
                          {"return_embeddings": True, "removal_capture": {} if retained else None})
    assert ("prediction_id" in output.table.column_names) == retained
    assert output.embedding is not None
    assert "prediction_id" not in output.embedding.column_names

    assert output.table.column("TARGET_PRED").to_pylist() == expected_labels
    assert output.table.column("False_PROB").to_pylist() == pytest.approx([0.1, 0.8])
    assert output.table.column("True_PROB").to_pylist() == pytest.approx([0.9, 0.2])
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    "job_start_time",
    [
        pd.Timestamp("2026-06-04T12:00:00.123456789"),
        pd.Timestamp("2026-06-04T12:00:00.123456789+03:00"),
        pd.Timestamp("2026-06-04T12:00:00.123456789-07:00"),
        pd.Timestamp("2026-06-04T12:00:00.123456789+05:30"),
        pd.Timestamp("2026-06-04T12:00:00.123456789", tz="America/New_York"),
        pd.Timestamp("2026-06-04T12:00:00.123456789", tz="Europe/Berlin"),
        "2026-06-04T12:00:00.123456789",
        "2026-06-04T12:00:00.123456789+03:00",
        "2026-06-04T12:00:00.123456789-07:00",
        "2026-06-04T12:00:00.123456789+05:30",
        "2026-06-04T12:00:00.123456789Z",
        np.datetime64("2026-06-04T12:00:00.123456789"),
    ],
)
def test_prediction_job_timestamp_preserves_nanoseconds(
    tmp_path: Path,
    job_start_time: pd.Timestamp | str | np.datetime64,
) -> None:
    """Keep nanoseconds and local wall time in prediction and embedding metadata."""
    output = _predict(
        tmp_path,
        {
            "pkey": pa.array([1, 2]),
            "pred": torch.tensor([[1.0], [2.0]]),
            "embedding": torch.tensor([[1.0], [2.0]]),
        },
        NumericalTargetEncoder(offset=0.0, scale=1.0),
        TaskType.REGRESSION,
        {"job_start_time": job_start_time, "return_embeddings": True},
    )

    expected = pd.Timestamp("2026-06-04T12:00:00.123456789").value
    assert output.embedding is not None
    saved_embeddings = pq.read_table(tmp_path / "embeddings.parquet")
    for table in (output.table, output.embedding, saved_embeddings):
        timestamps = table.column("JOB_TIMESTAMP")
        assert timestamps.type == pa.timestamp("ns")
        assert timestamps.cast(pa.int64()).to_pylist() == [expected, expected]
