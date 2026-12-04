# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise integer categorical targets through the installed public Engine API."""

from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from kumoapi.model_plan import ModelPlan, TrainingTableGenerationPlan
from kumoapi.train import TrainingTableSpec
from wheel_gpu_smoke import make_plan

import kumo.engine as kumo
from kumo.engine._scratch import get_scratch_dir


@pytest.fixture(scope="module")
def integer_graph(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[kumo.Graph, kumo.GraphSnapshot]]:
    """Build a local graph with integer binary and multiclass target columns."""
    root = tmp_path_factory.mktemp("integer-categorical-targets")
    previous = get_scratch_dir()
    kumo.configure(scratch_dir=root / "scratch")
    try:
        data = root / "data"
        data.mkdir()
        users = pa.table(
            {
                "id": range(96),
                "binary": [2 if index % 2 else 10 for index in range(96)],
                "tier": [(11, 23, 47)[index % 3] for index in range(96)],
                "feature": [float(index % 7) for index in range(96)],
            }
        )
        events = [(user, day) for user in range(96) for day in range(30)]
        pq.write_table(users, data / "users.parquet")
        pq.write_table(
            pa.table(
                {
                    "id": range(len(events)),
                    "user_id": [user for user, _ in events],
                    "time": pa.array(
                        [
                            datetime(2024, 1, 1) + timedelta(days=day)
                            for _, day in events
                        ],
                        type=pa.timestamp("ns"),
                    ),
                    "tier": [(11, 23, 47)[user % 3] for user, _ in events],
                }
            ),
            data / "events.parquet",
        )
        connector = kumo.FileConnector(root_dir=str(data))
        graph = kumo.Graph(
            {
                "users": kumo.Table.from_source_table(
                    connector["users"], primary_key="id"
                )
                .with_column("binary", stype="categorical")
                .with_column("tier", stype="categorical"),
                "events": kumo.Table.from_source_table(
                    connector["events"], primary_key="id", time_column="time"
                )
                .with_column("user_id", stype="ID")
                .with_column("tier", stype="categorical"),
            },
            edges=[kumo.Edge("events", "user_id", "users")],
        )
        yield graph, graph.snapshot()
    finally:
        kumo.configure(scratch_dir=previous)


def _small_plan(task_type: str) -> ModelPlan:
    """Select a deterministic one-step CPU model without explanation work."""
    plan = make_plan("binary" if task_type == "binary_classification" else "multiclass")
    plan.optimization.max_epochs = 1
    plan.optimization.min_steps_per_epoch = 1
    plan.optimization.max_steps_per_epoch = 1
    plan.optimization.max_val_steps = 2
    plan.optimization.max_test_steps = 2
    plan.optimization.batch_size = [32]
    return plan


def _prediction_rows(
    result: kumo.PredictionResult, task_type: str, labels: tuple[int, ...]
) -> pa.Table:
    """Check bounded outputs: integer classes or boolean predicate predictions."""
    binary = task_type == "binary_classification"
    assert result.num_rows == (3 if binary else 3 * len(labels))
    columns = (
        ["ENTITY", "TARGET_PRED", "True_PROB"]
        if binary
        else ["ENTITY", "CLASS", "SCORE"]
    )
    tables = []
    for path in result.files:
        with pq.ParquetFile(path) as source:
            tables.append(source.read(columns=columns))
    rows = pa.concat_tables(tables)
    label = "TARGET_PRED" if binary else "CLASS"
    if binary:
        assert pa.types.is_boolean(rows.schema.field(label).type)
        assert rows[label].null_count == 0
    else:
        assert pa.types.is_integer(rows.schema.field(label).type)
        assert set(rows[label].to_pylist()) == set(labels)
    score = "True_PROB" if binary else "SCORE"
    assert np.isfinite(rows[score].to_numpy()).all()
    keys = [("ENTITY", "ascending")]
    if not binary:
        keys.append(("CLASS", "ascending"))
    return rows.take(pc.sort_indices(rows, sort_keys=keys))


@pytest.mark.parametrize(
    ("target", "task_type", "custom"),
    [
        ("users.binary", "multiclass_classification", False),
        ("users.tier", "multiclass_classification", False),
        ("FIRST(events.tier, 0, 1, days)", "multiclass_classification", False),
        ("users.binary = 2", "binary_classification", True),
        ("users.tier", "multiclass_classification", True),
    ],
    ids=[
        "static-two-class",
        "static-multiclass",
        "temporal-first",
        "custom-binary",
        "custom-multiclass",
    ],
)
def test_integer_categorical_fit_predict_and_reload(
    integer_graph: tuple[kumo.Graph, kumo.GraphSnapshot],
    tmp_path: Path,
    target: str,
    task_type: str,
    custom: bool,
) -> None:
    """Integer targets train and retain the query's output types after model reload."""
    graph, snapshot = integer_graph
    query = kumo.PredictiveQuery(graph, f"PREDICT {target} FOR EACH users.id")
    assert query.get_task_type().value == task_type
    temporal = target.startswith("FIRST")
    classes = (2, 10) if "binary" in target else (11, 23, 47)
    connector = kumo.FileConnector(root_dir=str(tmp_path))
    if custom:
        labels = (
            [2 if index % 2 else 10 for index in range(96)]
            if task_type == "binary_classification"
            else [(11, 23, 47)[index % 3] for index in range(96)]
        )
        pq.write_table(
            pa.table(
                {
                    "ENTITY1": range(96),
                    "TARGET1": labels,
                    "SPLIT": [0] * 48 + [1] * 24 + [2] * 24,
                }
            ),
            tmp_path / "training.parquet",
        )
        table = kumo.TrainingTable.from_source_table(
            connector["training"],
            TrainingTableSpec(split_col="SPLIT"),
            pq=query,
            snapshot=snapshot,
        )
    else:
        generation = TrainingTableGenerationPlan(
            split=(
                "TimeRangeSplit([('2024-01-01', '2024-01-10'), "
                "('2024-01-10', '2024-01-20'), ('2024-01-20', '2024-01-30')], "
                "timeframe=1, flexible_boundaries=False)"
                if temporal
                else "RandomSplit([0.5, 0.25, 0.25])"
            ),
        )
        if temporal:
            generation.timeframe_step = 3
        table = query.generate_training_table(snapshot, plan=generation)
    trainer = kumo.Trainer(_small_plan(task_type), accelerator="cpu")
    fitted = trainer.fit(table, snapshot=snapshot)
    inputs = pa.table({"ENTITY1": [0, 1, 2]})
    if temporal:
        inputs = inputs.append_column(
            "TIMESTAMP", pa.array([datetime(2024, 1, 20)] * 3, type=pa.timestamp("ns"))
        )
    pq.write_table(inputs, tmp_path / "prediction.parquet")
    before = _prediction_rows(
        trainer.predict(
            snapshot=snapshot,
            entities=connector["prediction"],
            num_classes_to_return=None
            if task_type == "binary_classification"
            else len(classes),
            binary_classification_threshold=0.5,
        ),
        task_type,
        classes,
    )
    restored = kumo.Trainer.load(fitted.bundle_dir, accelerator="cpu")
    after = _prediction_rows(
        restored.predict(
            snapshot=snapshot,
            entities=connector["prediction"],
            num_classes_to_return=None
            if task_type == "binary_classification"
            else len(classes),
            binary_classification_threshold=0.5,
        ),
        task_type,
        classes,
    )

    label = "TARGET_PRED" if task_type == "binary_classification" else "CLASS"
    score = "True_PROB" if task_type == "binary_classification" else "SCORE"
    assert before[label].equals(after[label])
    np.testing.assert_allclose(
        before[score].to_numpy(), after[score].to_numpy(), atol=0.005, rtol=0
    )
