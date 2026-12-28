# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Polymorphic schema resolution through `Engine.resolve_schema`."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kumo.pytorch import api, materialization
from kumo.pytorch.contract.schema import DataSchema
from kumo.pytorch.dataset import Dataset
from kumo.pytorch.engine import Engine


def _contract(columns=None):
    return api.DataLoaderSpec(
        schema=api.DataSchema(
            tables=(
                api.TableSpec(
                    name="users",
                    primary_key="id",
                    columns=columns,
                    time_column=api.NON_TEMPORAL,
                ),
            )
        ),
        sample=api.SampleSpec(
            entity=api.EntitySpec(table="users"),
            entity_values={"value": api.Field(column="value")},
        ),
        batch=api.BatchSpec(
            inputs={
                "values": api.Input(
                    source=api.EntitySource(),
                    representation=api.Fields(
                        fields=(api.Encode(field="value", encoding=api.Raw()),)
                    ),
                    layout=api.Separate(),
                )
            }
        ),
    )


class _CustomResolvingEngine:
    """Custom Engine whose resolve_schema supplies types without touching Parquet."""

    name = "custom_resolver"

    def __init__(self, resolved_columns: dict[str, api.DType]) -> None:
        self._resolved_columns = resolved_columns
        self.resolve_calls: list[tuple[DataSchema, Dataset | None]] = []
        self.opened_schemas: list[DataSchema] = []

    def resolve_schema(self, schema: DataSchema, dataset: Dataset | None) -> DataSchema:
        self.resolve_calls.append((schema, dataset))
        tables = tuple(
            replace(table, columns=dict(self._resolved_columns))
            if table.columns is None or any(v is None for v in table.columns.values())
            else table
            for table in schema.tables
        )
        return replace(schema, tables=tables)

    def open(self, dataset: Dataset, schema: DataSchema):
        self.opened_schemas.append(schema)
        return api.InMemoryEngine().open(dataset, schema)

    def materialize_anchors(self, table):
        return api.InMemoryEngine().materialize_anchors(table)


def test_custom_engine_receives_resolve_schema_from_check_and_prepare() -> None:
    resolved_types = {"id": api.DType("int64"), "value": api.DType("float64")}
    engine = _CustomResolvingEngine(resolved_types)
    assert isinstance(engine, Engine)

    contract = _contract(columns=None)
    dataset = api.Dataset({"users": api.InMemoryRows([{"id": 1, "value": 1.5}])})

    with patch.object(
        Dataset, "resolve_schema", side_effect=AssertionError("Dataset.resolve_schema called")
    ):
        assert api.check(contract, dataset, engine) == ()
        assert len(engine.resolve_calls) == 1
        assert engine.resolve_calls[0] == (contract.schema, dataset)

        with api.prepare(contract, dataset, engine) as plan:
            assert len(engine.resolve_calls) == 2
            assert len(engine.opened_schemas) == 1
            assert engine.opened_schemas[0].tables[0].columns == resolved_types
            assert plan.contract.schema.tables[0].columns == resolved_types
            requests = (api.SampleRequest(sample_id="s1", entity_id=1, as_of_time=0),)
            with plan.materialize(requests) as task:
                batch = next(task.request_batches(requests, batch_size=1))
                assert batch.inputs["values"]["value"]["values"].tolist() == [1.5]


def test_in_memory_and_diskgraph_engines_resolve_identically(tmp_path, monkeypatch) -> None:
    pytest.importorskip("diskgraph")
    import kumo.settings

    monkeypatch.setattr(kumo.settings, "_configured", tmp_path / "scratch")
    parts = tmp_path / "users"
    parts.mkdir()
    pq.write_table(
        pa.table(
            {
                "phys_id": pa.array([1, 2], type=pa.int64()),
                "phys_value": pa.array([1.5, 2.5], type=pa.float64()),
            }
        ),
        parts / "part-000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "phys_id": pa.array([3], type=pa.int64()),
                "phys_value": pa.array([3.5], type=pa.float64()),
            }
        ),
        parts / "part-001.parquet",
    )
    dataset = api.Dataset(
        {"users": api.Parquet(str(parts), columns={"phys_id": "id", "phys_value": "value"})}
    )

    unresolved_contract = _contract(columns=None)
    partial_contract = _contract(columns={"id": api.DType("int64"), "value": None})

    expected = dataset.resolve_schema(unresolved_contract.schema)
    in_memory_engine = api.InMemoryEngine()
    fresh_dg = api.DiskGraphEngine(num_threads=2)

    assert in_memory_engine.resolve_schema(unresolved_contract.schema, dataset) == expected
    assert in_memory_engine.resolve_schema(partial_contract.schema, dataset) == expected
    assert fresh_dg.resolve_schema(unresolved_contract.schema, dataset) == expected
    assert fresh_dg.resolve_schema(partial_contract.schema, dataset) == expected

    with api.prepare(unresolved_contract, dataset, fresh_dg) as plan:
        assert plan.contract.schema == expected

    snapshot = SimpleNamespace(index_path=fresh_dg.index, id="snap@v1", graph_config={})
    snapshot_dg = api.DiskGraphEngine.from_snapshot(snapshot, num_threads=1)
    assert snapshot_dg.resolve_schema(unresolved_contract.schema, None) == expected
    assert snapshot_dg.resolve_schema(partial_contract.schema, None) == expected
    assert snapshot_dg.resolve_schema(expected, None) == expected
    with pytest.raises(ValueError, match="does not accept Dataset"):
        snapshot_dg.resolve_schema(unresolved_contract.schema, dataset)


@pytest.mark.parametrize(
    "columns",
    [
        None,
        {"id": api.DType("int64"), "value": None},
        {"id": api.DType("int64"), "value": api.DType("float64")},
    ],
    ids=["undeclared", "partial", "full"],
)
def test_diskgraph_prepare_does_not_read_parquet_footers_twice(
    tmp_path, monkeypatch, columns
) -> None:
    diskgraph = pytest.importorskip("diskgraph")
    import kumo.settings

    monkeypatch.setattr(kumo.settings, "_configured", tmp_path / "scratch")
    parts = tmp_path / "users"
    parts.mkdir()
    for i in range(4):
        pq.write_table(
            pa.table({"id": [i + 1], "value": [float(i + 1)]}),
            parts / f"part-{i:03d}.parquet",
        )
    dataset = api.Dataset({"users": api.Parquet(str(parts))})
    contract = _contract(columns=columns)
    engine = api.DiskGraphEngine(num_threads=2)

    rust_calls: list[list[str]] = []
    original_rust = diskgraph.read_parquet_schema_parallel

    def counting_rust(paths, num_threads=None):
        rust_calls.append(list(paths))
        return original_rust(paths, num_threads=num_threads)

    monkeypatch.setattr(diskgraph, "read_parquet_schema_parallel", counting_rust)
    with patch(
        "pyarrow.parquet.read_schema", side_effect=AssertionError("unexpected PyArrow footer read")
    ):
        with api.prepare(contract, dataset, engine) as plan:
            assert plan.contract.schema.tables[0].columns == {
                "id": api.DType("int64"),
                "value": api.DType("float64"),
            }

    # Each shard footer is read exactly once (either in resolve_schema and reused by
    # _compile_diskgraph_config, or solely in _compile_diskgraph_config when fully declared).
    assert len(rust_calls) == 1
    assert len(rust_calls[0]) == 4


def test_diskgraph_resolve_schema_falls_back_to_pyarrow_when_native_unavailable(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "users.parquet"
    pq.write_table(pa.table({"id": [1], "value": [1.5]}), path)
    dataset = api.Dataset({"users": api.Parquet(str(path))})
    contract = _contract(columns=None)

    monkeypatch.setattr(materialization, "_import_diskgraph", lambda: SimpleNamespace())
    engine = api.DiskGraphEngine()
    resolved = engine.resolve_schema(contract.schema, dataset)
    assert resolved.tables[0].columns == {
        "id": api.DType("int64"),
        "value": api.DType("float64"),
    }


def test_diskgraph_schema_cache_invalidates_when_parquet_changes(tmp_path, monkeypatch) -> None:
    pytest.importorskip("diskgraph")
    import kumo.settings

    monkeypatch.setattr(kumo.settings, "_configured", tmp_path / "scratch")
    path = tmp_path / "users.parquet"
    pq.write_table(pa.table({"id": [1], "value": [1.5]}), path)
    dataset = api.Dataset({"users": api.Parquet(str(path))})
    engine = api.DiskGraphEngine(num_threads=1)

    first = engine.resolve_schema(_contract(columns=None).schema, dataset)
    assert first.tables[0].columns["value"] == api.DType("float64")

    # Overwrite the Parquet file with a different physical type and size/mtime.
    pq.write_table(pa.table({"id": [1, 2], "value": ["alpha", "beta"]}), path)
    second = engine.resolve_schema(_contract(columns=None).schema, dataset)
    assert second.tables[0].columns["value"] == api.DType("string")

    # A contract still declaring float64 must fail compilation against the updated file.
    with pytest.raises(ValueError, match=r"users\.value.*declared.*physical"):
        api.prepare(
            _contract(columns={"id": api.DType("int64"), "value": api.DType("float64")}),
            dataset,
            engine,
        )
