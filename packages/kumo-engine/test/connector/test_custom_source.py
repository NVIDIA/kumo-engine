# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from decimal import Decimal
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from kumoapi.train import TrainingTableSpec

from kumo.engine.pquery._custom_source import (
    validate_prediction_source,
    validate_training_source,
)


class _EntityTable:
    primary_key = "id"
    time_column = None

    @staticmethod
    def column(name):
        assert name == "id"
        return SimpleNamespace(dtype="int64")


class _Graph:
    @staticmethod
    def table(name):
        assert name == "users"
        return _EntityTable()


_QUERY = SimpleNamespace(
    task_type="binary_classification",
    query_type="static",
    entity_table="users",
    list_distinct_target_is_array=False,
)


def test_training_source_defers_negative_weights_to_ingestion(
        tmp_path, monkeypatch):
    def unexpected_scan(*args, **kwargs):
        raise AssertionError("source validation must not scan rows")

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", unexpected_scan)
    source = tmp_path / "negative.parquet"
    pq.write_table(
        pa.table({
            "ENTITY1": [1, 2],
            "TARGET1": [0, 1],
            "WEIGHT": [-1.0, 1.0],
        }),
        source,
    )

    validate_training_source(
        source,
        _QUERY,
        _Graph(),
        TrainingTableSpec(weight_col="WEIGHT"),
    )


def test_prediction_source_defers_null_entity_keys_to_ingestion(tmp_path):
    source = tmp_path / "null-key.parquet"
    pq.write_table(pa.table({"ENTITY1": pa.array([1, None])}), source)

    validate_prediction_source(source, _QUERY, _Graph())


@pytest.mark.parametrize("prediction", [False, True])
def test_validation_defers_later_part_contents(
        tmp_path, monkeypatch, prediction):
    def unexpected_scan(*args, **kwargs):
        raise AssertionError("source validation must not scan rows")

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", unexpected_scan)
    first = {"ENTITY1": [1, 2]}
    second = {"ENTITY1": pa.array([None], pa.int64())}
    if not prediction:
        first["TARGET1"] = [0, 1]
        second["TARGET1"] = [1]
    pq.write_table(pa.table(first), tmp_path / "part-0.parquet")
    pq.write_table(pa.table(second), tmp_path / "part-1.parquet")
    if prediction:
        validate_prediction_source(tmp_path, _QUERY, _Graph())
    else:
        validate_training_source(tmp_path, _QUERY, _Graph(), TrainingTableSpec())


def test_training_validation_allows_empty_part(tmp_path):
    table = pa.table({"ENTITY1": [1, 2], "TARGET1": [0, 1]})
    pq.write_table(table.slice(0, 0), tmp_path / "part-0.parquet")
    pq.write_table(table, tmp_path / "part-1.parquet")
    validate_training_source(tmp_path, _QUERY, _Graph(), TrainingTableSpec())


def test_training_validation_rejects_schema_mismatch(tmp_path):
    pq.write_table(pa.table({
        "ENTITY1": [1],
        "TARGET1": [0]
    }), tmp_path / "part-0.parquet")
    pq.write_table(pa.table({"ENTITY1": [2]}), tmp_path / "part-1.parquet")
    with pytest.raises(ValueError, match="matching schemas"):
        validate_training_source(tmp_path, _QUERY, _Graph(),
                                 TrainingTableSpec())


def test_validation_casts_decimal_entity_keys_to_int64(tmp_path):
    # Snowflake unloads every NUMBER(p,0) key as decimal128(38,0).
    keys = [Decimal(2**62), None, Decimal(-7)]
    pq.write_table(
        pa.table({
            "ENTITY1": pa.array(keys, pa.decimal128(38, 0)),
            "ENTITY": pa.array(keys, pa.decimal128(38, 0)),
            "TARGET1": [0, 1, 0],
        }), tmp_path / "part-0.parquet")
    pq.write_table(
        pa.table({
            "ENTITY1": pa.array([Decimal(3)], pa.decimal256(40, 0)),
            "ENTITY": pa.array([Decimal(3)], pa.decimal128(38, 0)),
            "TARGET1": [1],
        }), tmp_path / "part-1.parquet")

    validate_training_source(tmp_path, _QUERY, _Graph(), TrainingTableSpec())

    first = pq.read_table(tmp_path / "part-0.parquet")
    assert first.schema.field("ENTITY1").type == pa.int64()
    assert first["ENTITY1"].to_pylist() == [2**62, None, -7]
    # `ENTITY` is a feature column spelled like a key; it stays as stored.
    assert first.schema.field("ENTITY").type == pa.decimal128(38, 0)
    second = pq.read_table(tmp_path / "part-1.parquet")
    assert second["ENTITY1"].to_pylist() == [3]


def test_fractional_decimal_entity_keys_stay_rejected(tmp_path):
    source = tmp_path / "scaled.parquet"
    pq.write_table(
        pa.table({"ENTITY1": pa.array([Decimal("1.5")], pa.decimal128(9, 1))}),
        source)

    with pytest.raises(ValueError, match=r"decimal128\(9, 1\)"):
        validate_prediction_source(source, _QUERY, _Graph())


def test_out_of_range_decimal_entity_key_is_refused(tmp_path):
    source = tmp_path / "oversized.parquet"
    stored = pa.table(
        {"ENTITY1": pa.array([Decimal(1), Decimal(2**63)],
                             pa.decimal128(38, 0))})
    pq.write_table(stored, source)

    with pytest.raises(ValueError, match="outside the int64 range"):
        validate_prediction_source(source, _QUERY, _Graph())

    assert pq.read_table(source).equals(stored)
    assert [path.name for path in tmp_path.iterdir()] == ["oversized.parquet"]
