# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entity-value lineage describes the rows behind each aggregate exactly."""

from __future__ import annotations

from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kumo.pytorch import api

DAY = 86_400
USERS = [{"id": user, "segment": ("a", "b")[user % 2]} for user in (1, 2, 3)]
ORDERS = [
    {"id": 100 * user + day, "user": user, "time": day * DAY, "amount": float(day % 7)}
    for user in (1, 2, 3)
    for day in range(0, 60, user + 1)
]
SCHEMA = api.DataSchema(
    tables=(
        api.TableSpec(
            "users",
            "id",
            {"id": api.DType("int64"), "segment": api.DType("string")},
            time_column=api.NON_TEMPORAL,
        ),
        api.TableSpec(
            "orders",
            "id",
            {
                "id": api.DType("int64"),
                "user": api.DType("int64"),
                "time": api.DType("timestamp", unit="s", timezone="UTC"),
                "amount": api.DType("float64"),
            },
            time_column="time",
        ),
    ),
    relations=(api.RelationSpec("orders", "users", "id", "orders", "user"),),
)
AT = 50 * DAY


def _contract(filtered: bool, max_samples: int = 3) -> api.DataLoaderSpec:
    # DiskGraph refuses row filters, so only the in-memory engine checks them.
    recent = api.Rows(
        ("orders",),
        time=api.TimeWindow("time", start=-30 * DAY, stop=0),
        filters=(api.RowFilter("amount", "greater_than", 1.0),) if filtered else (),
    )
    sample = api.SampleSpec(
        api.EntitySpec("users"),
        entity_values={
            "segment": api.Field("segment"),
            "count": api.Aggregate(recent, "count"),
            "total": api.Aggregate(recent, "sum", "amount"),
            "mean": api.Derived("divide", ("total", "count")),
            "busy": api.Compare(api.Aggregate(recent, "count"), "greater_than", 3),
        },
    )
    return api.DataLoaderSpec(
        SCHEMA,
        sample,
        api.BatchSpec(
            inputs={
                "user": api.Input(
                    api.EntitySource(),
                    api.Fields(
                        (
                            api.Encode("segment", api.Vocabulary()),
                            api.Encode("count", api.Raw()),
                            api.Encode("mean", api.Raw()),
                            api.Encode("busy", api.Raw()),
                        )
                    ),
                    api.Separate(),
                )
            },
            batching=api.Batching(max_samples=max_samples),
        ),
    )


def _batch(engine: str, tmp_path) -> api.Batch:
    if engine == "in_memory":
        dataset = api.Dataset(
            {"users": api.InMemoryRows(USERS), "orders": api.InMemoryRows(ORDERS)}
        )
        anchors = api.AnchorTable(
            api.InMemoryRows([{"id": user, "at": AT} for user in (1, 2, 3)]), "id", "at"
        )
        bound = api.InMemoryEngine()
    else:
        pytest.importorskip("diskgraph")
        orders = pa.Table.from_pylist(ORDERS).set_column(
            2, "time", pa.array([row["time"] for row in ORDERS], type=pa.timestamp("s", tz="UTC"))
        )
        pq.write_table(pa.Table.from_pylist(USERS), tmp_path / "users.parquet")
        pq.write_table(orders, tmp_path / "orders.parquet")
        pq.write_table(pa.table({"id": [1, 2, 3], "at": [AT] * 3}), tmp_path / "anchors.parquet")
        dataset = api.Dataset(
            {name: api.Parquet(str(tmp_path / f"{name}.parquet")) for name in ("users", "orders")}
        )
        anchors = api.AnchorTable(api.Parquet(str(tmp_path / "anchors.parquet")), "id", "at")
        bound = api.DiskGraphEngine(num_threads=1, num_shards=1)
    with api.prepare(_contract(engine == "in_memory"), dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (batch,) = task.batches(provenance=True)
            return batch


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_lineage_queries_reproduce_the_aggregates(tmp_path, engine):
    batch = _batch(engine, tmp_path)
    values = batch.metadata["provenance"].values
    assert set(values) == {"segment", "count", "mean", "total", "busy"}
    segment = values["segment"].to_pylist()
    assert [row["key"] for row in segment] == [1, 2, 3]
    assert {(row["kind"], row["table"], row["column"]) for row in segment} == {
        ("field", "users", "segment")
    }
    count = values["count"].to_pylist()
    observed = batch.inputs["user"]["count"]["values"].tolist()
    for row, user in zip(count, (1, 2, 3), strict=True):
        assert (row["kind"], row["table"], row["path"], row["operation"]) == (
            "aggregate",
            "orders",
            ["orders"],
            "count",
        )
        filtered = engine == "in_memory"
        assert row["filters"] == (["amount greater_than 1.0"] if filtered else [])
        assert (row["start"], row["stop"]) == (AT - 30 * DAY, AT)
        matching = [
            order
            for order in ORDERS
            if order["user"] == user
            and row["start"] < order["time"] <= row["stop"]
            and (order["amount"] > 1.0 or not filtered)
        ]
        assert len(matching) == observed[row["sample"]]
    mean = values["mean"].to_pylist()[0]
    assert (mean["kind"], mean["operation"], mean["inputs"]) == (
        "derived",
        "divide",
        ["total", "count"],
    )
    busy = values["busy"].to_pylist()[0]
    assert (busy["kind"], busy["operation"]) == ("compare", "count greater_than 3")


def _lineage(engine, tmp_path, entity_values, *, users=USERS, orders=ORDERS, schema=SCHEMA):
    """One batch over every user, reading ``entity_values`` raw."""
    inputs = {
        "user": api.Input(
            api.EntitySource(),
            api.Fields(tuple(api.Encode(name, api.Raw()) for name in entity_values)),
            api.Separate(),
        )
    }
    contract = api.DataLoaderSpec(
        schema,
        api.SampleSpec(api.EntitySpec("users"), entity_values=entity_values),
        api.BatchSpec(inputs=inputs, batching=api.Batching(max_samples=len(users))),
    )
    ids = [user["id"] for user in users]
    if engine == "in_memory":
        dataset = api.Dataset(
            {"users": api.InMemoryRows(users), "orders": api.InMemoryRows(orders)}
        )
        anchors = api.AnchorTable(
            api.InMemoryRows([{"id": user, "at": AT} for user in ids]), "id", "at"
        )
        bound = api.InMemoryEngine()
    else:
        pytest.importorskip("diskgraph")
        tables = {
            "users": pa.Table.from_pylist(users, schema=schema_arrow(schema, "users")),
            "orders": pa.Table.from_pylist(orders, schema=schema_arrow(schema, "orders")),
        }
        for name, table in tables.items():
            pq.write_table(table, tmp_path / f"{name}.parquet")
        pq.write_table(
            pa.table({"id": pa.array(ids, tables["users"]["id"].type), "at": [AT] * len(ids)}),
            tmp_path / "anchors.parquet",
        )
        dataset = api.Dataset(
            {name: api.Parquet(str(tmp_path / f"{name}.parquet")) for name in tables}
        )
        anchors = api.AnchorTable(api.Parquet(str(tmp_path / "anchors.parquet")), "id", "at")
        bound = api.DiskGraphEngine(num_threads=1, num_shards=1)
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (batch,) = task.batches(provenance=True)
    return batch


def schema_arrow(schema, name):
    table = next(table for table in schema.tables if table.name == name)
    return pa.schema([(column, dtype.to_arrow()) for column, dtype in table.columns.items()])


def test_lineage_follows_batch_sizes():
    # Batches of 2, 1, then 2 again: each table has one row per sample.
    dataset = api.Dataset({"users": api.InMemoryRows(USERS), "orders": api.InMemoryRows(ORDERS)})
    anchors = api.AnchorTable(
        api.InMemoryRows([{"id": user, "at": AT} for user in (1, 2, 3)]), "id", "at"
    )
    contract = _contract(True, max_samples=2)
    with api.prepare(contract, dataset, api.InMemoryEngine()) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            batches = [*task.batches(provenance=True), *task.batches(provenance=True)]
    assert [batch.batch_size for batch in batches] == [2, 1, 2, 1]
    for batch in batches:
        ids = batch.metadata["entity_ids"].tolist()
        for table in batch.metadata["provenance"].values.values():
            assert table.column("key").to_pylist() == ids
            assert table.column("sample").to_pylist() == list(range(len(ids)))
            assert table.column("stop").to_pylist() in ([AT] * len(ids), [None] * len(ids))
            assert len(set(table.column("operation").to_pylist())) == 1


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_rows_without_a_window_report_the_inherited_clock(tmp_path, engine):
    batch = _lineage(engine, tmp_path, {"all": api.Aggregate(api.Rows(("orders",)), "count")})
    observed = batch.inputs["user"]["all"]["values"].tolist()
    for row in batch.metadata["provenance"].values["all"].to_pylist():
        assert (row["window_column"], row["start"], row["stop"]) == ("time", None, AT)
        user = row["key"]
        matching = [o for o in ORDERS if o["user"] == user and o["time"] <= row["stop"]]
        assert len(matching) == observed[row["sample"]]


def test_active_intervals_appear_in_the_lineage(tmp_path):
    # DiskGraph refuses active intervals.
    orders = [{**order, "until": order["time"] + 5 * DAY} for order in ORDERS]
    table = next(table for table in SCHEMA.tables if table.name == "orders")
    clock = api.DType("timestamp", unit="s", timezone="UTC")
    schema = api.DataSchema(
        tables=(
            next(table for table in SCHEMA.tables if table.name == "users"),
            replace(table, columns={**table.columns, "until": clock}),
        ),
        relations=SCHEMA.relations,
    )
    rows = api.Rows(("orders",), active=api.ActiveInterval("time", "until"))
    batch = _lineage(
        "in_memory",
        tmp_path,
        {"active": api.Aggregate(rows, "count")},
        orders=orders,
        schema=schema,
    )
    observed = batch.inputs["user"]["active"]["values"].tolist()
    for row in batch.metadata["provenance"].values["active"].to_pylist():
        assert row["filters"] == [
            "time less_than as_of_time",
            "until is_null_or_greater_than as_of_time",
        ]
        user = row["key"]
        matching = [o for o in orders if o["user"] == user and o["time"] < AT < o["until"]]
        assert len(matching) == observed[row["sample"]]


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_uint64_entity_keys_keep_their_type(tmp_path, engine):
    ids = [2**63, 2**64 - 1]
    users = [{"id": user, "segment": "a"} for user in ids]
    table = next(table for table in SCHEMA.tables if table.name == "users")
    schema = api.DataSchema(
        tables=(
            replace(table, columns={**table.columns, "id": api.DType("uint64")}),
            next(table for table in SCHEMA.tables if table.name == "orders"),
        ),
        relations=(),
    )
    # DiskGraph needs a row in every table; this order belongs to no user.
    orders = [{"id": 1, "user": 0, "time": 0, "amount": 1.0}]
    batch = _lineage(
        engine,
        tmp_path,
        {"segment": api.Field("segment")},
        users=users,
        orders=orders,
        schema=schema,
    )
    keys = batch.metadata["provenance"].values["segment"]["key"]
    assert keys.type == pa.uint64() and keys.to_pylist() == ids
