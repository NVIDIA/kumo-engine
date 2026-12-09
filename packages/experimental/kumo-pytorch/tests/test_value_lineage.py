# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entity-value lineage describes the rows behind each aggregate exactly."""

from __future__ import annotations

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


def _contract(filtered: bool) -> api.DataLoaderSpec:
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
            batching=api.Batching(max_samples=3),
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
