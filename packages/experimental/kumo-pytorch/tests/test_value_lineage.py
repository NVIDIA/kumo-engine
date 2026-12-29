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


def _lineage(
    engine, tmp_path, entity_values, *, users=USERS, orders=ORDERS, schema=SCHEMA, reads=None
):
    """One batch over every user, reading ``reads`` (default: ``entity_values``) raw."""
    inputs = {
        "user": api.Input(
            api.EntitySource(),
            api.Fields(tuple(api.Encode(name, api.Raw()) for name in reads or entity_values)),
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


def _reduce(operation: str, values: list) -> float:
    present = [value for value in values if value is not None]
    if operation == "count":
        return len(values)
    if operation == "sum":
        return sum(present)
    if operation == "mean":
        return sum(present) / len(present)
    if operation == "max":
        return max(present)
    raise AssertionError(f"no hand reduction for {operation!r}")


def _replay(query: dict, rows: list[dict]) -> float:
    """Apply a lineage query to the rows its window and filters select, by hand."""
    for layer in query["groups"] or ():
        grouped: dict[tuple, list[dict]] = {}
        for row in rows:
            grouped.setdefault(tuple(row[key] for key in layer["keys"]), []).append(row)
        rows = [
            {
                **dict(zip(layer["keys"], key, strict=True)),
                **{
                    item["name"]: _reduce(
                        item["operation"],
                        [member.get(item["column"]) for member in members],
                    )
                    for item in layer["values"]
                },
            }
            for key, members in grouped.items()
        ]
    return _reduce(query["operation"], [row.get(query["column"]) for row in rows])


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_grouped_lineage_names_every_reduction(tmp_path, engine):
    schema = replace(
        SCHEMA,
        tables=tuple(
            replace(table, columns={**table.columns, "kind": api.DType("string")})
            if table.name == "orders"
            else table
            for table in SCHEMA.tables
        ),
    )
    users = [{"id": 1, "segment": "a"}, {"id": 2, "segment": "b"}]
    orders = [
        {"id": i, "user": user, "time": time, "amount": amount, "kind": kind}
        for i, (user, time, amount, kind) in enumerate(
            [
                (1, 10, 2.0, "a"),
                (1, 20, 8.0, "a"),
                (1, 30, 4.0, "b"),
                (1, AT + 1, 99.0, "b"),  # after the anchor
                (2, 10, 1.0, "a"),
            ]
        )
    ]
    by_kind = ("user", "kind")

    def reduced(operation):
        grouped = api.GroupBy(
            api.Rows(("orders",)), by_kind, {"r": api.Reduce(operation, "amount")}
        )
        return api.Aggregate(grouped, "sum", "r")

    counts = api.GroupBy(api.Rows(("orders",)), by_kind, {"n": api.Reduce("count")})
    values = {
        "sum_of_means": reduced("mean"),
        "sum_of_maxes": reduced("max"),
        "nested": api.Aggregate(
            api.GroupBy(counts, ("user",), {"top": api.Reduce("max", "n")}), "sum", "top"
        ),
    }
    batch = _lineage(engine, tmp_path, values, users=users, orders=orders, schema=schema)
    lineage = batch.metadata["provenance"].values
    # Hand values: user 1 has kind a (2, 8) and kind b (4); user 2 kind a (1).
    expected = {"sum_of_means": [9.0, 1.0], "sum_of_maxes": [12.0, 1.0], "nested": [2, 1]}
    for name in values:
        observed = batch.inputs["user"][name]["values"].tolist()
        assert observed == expected[name]
        for query in lineage[name].to_pylist():
            assert query["group_by"] == [key for group in query["groups"] for key in group["keys"]]
            selected = [
                order
                for order in orders
                if order["user"] == query["key"] and order[query["window_column"]] <= query["stop"]
            ]
            assert _replay(query, selected) == observed[query["sample"]]
    assert lineage["nested"]["groups"][0].as_py() == [
        {"keys": ["user", "kind"], "values": [{"name": "n", "operation": "count", "column": None}]},
        {"keys": ["user"], "values": [{"name": "top", "operation": "max", "column": "n"}]},
    ]


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_aggregate_lineage_says_whether_visits_are_distinct(tmp_path, engine):
    # NON_TEMPORAL intermediate tables; the final Rows has its own window.
    schema = replace(
        SCHEMA,
        tables=tuple(
            replace(table, time_column=api.NON_TEMPORAL) if table.name == "orders" else table
            for table in SCHEMA.tables
        ),
    )
    users = [{"id": 1, "segment": "a"}, {"id": 2, "segment": "b"}]
    orders = [
        {"id": i, "user": user, "time": i, "amount": float(i)}
        for i, user in enumerate((1, 1, 2, 2, 2), start=1)
    ]
    path = ("orders", "orders", "orders")
    values = {
        name: api.Aggregate(api.Rows(path, time=api.TimeWindow("time"), distinct=flag), "count")
        for name, flag in (("distinct", True), ("visits", False))
    }
    batch = _lineage(engine, tmp_path, values, users=users, orders=orders, schema=schema)
    lineage = batch.metadata["provenance"].values
    for name in values:
        observed = batch.inputs["user"][name]["values"].tolist()
        for query in lineage[name].to_pylist():
            assert query["distinct"] == (name == "distinct")
            # users -> orders -> users -> orders, walked by hand.
            visits = [
                last
                for first in orders
                if first["user"] == query["key"]
                for last in orders
                if last["user"] == first["user"] and last["time"] <= query["stop"]
            ]
            hand = len({order["id"] for order in visits}) if query["distinct"] else len(visits)
            assert hand == observed[query["sample"]]
    # Two orders visited twice each for user 1, three visited three times for user 2.
    assert batch.inputs["user"]["visits"]["values"].tolist() == [4, 9]


def test_field_lineage_reports_its_clock(tmp_path):
    # DiskGraph refuses joined fields and field time columns.
    clock = api.DType("timestamp", unit="s", timezone="UTC")
    schema = replace(
        SCHEMA,
        tables=tuple(
            replace(table, columns={**table.columns, "other_time": clock})
            if table.name == "orders"
            else table
            for table in SCHEMA.tables
        ),
    )
    users = [{"id": 1, "segment": "a"}, {"id": 2, "segment": "b"}]
    orders = [
        {"id": 1, "user": 1, "time": 10, "other_time": 30, "amount": 2.0},
        {"id": 2, "user": 1, "time": 30, "other_time": 10, "amount": 8.0},
        {"id": 3, "user": 1, "time": AT + 1, "other_time": AT + 1, "amount": 99.0},
        {"id": 4, "user": 2, "time": 20, "other_time": 40, "amount": 5.0},
    ]

    def latest(**options):
        return api.Field("amount", ("orders",), selection="latest", **options)

    values = {
        "by_time": latest(time_column="time"),
        "by_other_time": latest(time_column="other_time"),
        "inherited": latest(),
        "segment": api.Field("segment"),
    }
    batch = _lineage("in_memory", tmp_path, values, users=users, orders=orders, schema=schema)
    lineage = batch.metadata["provenance"].values
    expected = {"by_time": [8.0, 5.0], "by_other_time": [2.0, 5.0], "inherited": [8.0, 5.0]}
    for name, hand in expected.items():
        observed = batch.inputs["user"][name]["values"].tolist()
        assert observed == hand
        for query in lineage[name].to_pylist():
            assert query["start"] is None and query["stop"] == AT
            column = query["window_column"]
            eligible = [
                order
                for order in orders
                if order["user"] == query["key"] and order[column] <= query["stop"]
            ]
            chosen = max(eligible, key=lambda order: order[column])
            assert chosen[query["column"]] == observed[query["sample"]]
    assert lineage["inherited"]["window_column"].to_pylist() == ["time", "time"]
    segment = lineage["segment"].to_pylist()[0]
    assert (segment["window_column"], segment["stop"]) == (None, None)


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_window_bounds_beyond_int64_keep_the_rows_they_select(tmp_path, engine):
    # In-memory clocks tick in seconds; DiskGraph ticks in this nanosecond clock.
    unit, scale = ("s", 1) if engine == "in_memory" else ("ns", 10**9)
    low = -(2**63)
    schema = replace(
        SCHEMA,
        tables=tuple(
            replace(
                table,
                columns={
                    **table.columns,
                    "time": api.DType("timestamp", unit=unit, timezone="UTC"),
                },
            )
            if table.name == "orders"
            else table
            for table in SCHEMA.tables
        ),
    )
    users = [{"id": 1, "segment": "a"}]
    orders = [
        {"id": 1, "user": 1, "time": 10 * scale, "amount": 1.0},
        {"id": 2, "user": 1, "time": (AT + 1) * scale, "amount": 1.0},  # after the anchor
    ]
    # Offsets whose displacement alone leaves int64: `fits` still lands inside
    # it, `open` starts before every timestamp, `empty` stops before all of them.
    far = -(2**63) // scale - 10**6
    windows = {
        "fits": (far, 0),
        "open": (2 * far, 0),
        "empty": (4 * far, 2 * far),
    }
    values = {
        name: api.Aggregate(
            api.Rows(("orders",), time=api.TimeWindow("time", start, stop)), "count"
        )
        for name, (start, stop) in windows.items()
    }
    batch = _lineage(engine, tmp_path, values, users=users, orders=orders, schema=schema)
    anchor = AT * scale
    # Python integers, independently of the engine's arithmetic.
    exact = {
        name: (anchor + start * scale, anchor + stop * scale)
        for name, (start, stop) in windows.items()
    }
    assert low <= exact["fits"][0] and exact["open"][0] < low and exact["empty"][1] < low
    expected = {"fits": (exact["fits"][0], anchor), "open": (None, anchor), "empty": (low, low)}
    for name in windows:
        observed = batch.inputs["user"][name]["values"].tolist()
        (query,) = batch.metadata["provenance"].values[name].to_pylist()
        assert (query["start"], query["stop"]) == expected[name]
        start, stop = exact[name]
        hand = [order for order in orders if start < order["time"] <= stop]
        assert len(hand) == observed[0] == {"fits": 1, "open": 1, "empty": 0}[name]
        # The reported int64 window selects the same rows as the exact one.
        reported = [
            order
            for order in orders
            if (query["start"] is None or query["start"] < order["time"])
            and order["time"] <= query["stop"]
        ]
        assert reported == hand


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_derived_lineage_keeps_the_constants_it_reads(tmp_path, engine):
    values = {
        "count": api.Aggregate(api.Rows(("orders",)), "count"),
        "factor": api.Constant(3, api.DType("int64")),
        "offset": api.Constant(0.5, api.DType("float64")),
        "missing": api.Constant(None, api.DType("int64")),  # a typed NULL
        "weighted": api.Derived("multiply", ("count", "factor")),
        "shifted": api.Derived("add", ("weighted", "offset")),
        "unknown": api.Derived("multiply", ("count", "missing")),
    }
    # The input reads only derived values; the constants arrive as their inputs.
    reads = ("shifted", "unknown")
    batch = _lineage(engine, tmp_path, values, reads=reads)
    lineage = batch.metadata["provenance"].values
    assert set(lineage) == set(values)
    operations = {"add": lambda a, b: a + b, "multiply": lambda a, b: a * b}

    def replay(name, sample):
        """Recompute a value from its lineage closure and the source rows alone."""
        query = lineage[name].to_pylist()[sample]
        if query["kind"] == "constant":
            return query["value"]
        if query["kind"] == "aggregate":
            return sum(
                1
                for order in ORDERS
                if order["user"] == query["key"] and order[query["window_column"]] <= query["stop"]
            )
        operands = [replay(item, sample) for item in query["inputs"]]
        if any(operand is None for operand in operands):
            return None
        return operations[query["operation"]](*operands)

    for name in reads:
        observed = batch.inputs["user"][name]
        for sample, (value, valid) in enumerate(
            zip(observed["values"].tolist(), observed["valid"].tolist(), strict=True)
        ):
            assert replay(name, sample) == (value if valid else None)
    # Hand value for user 1: 26 orders by day 50, so 26 * 3 + 0.5.
    assert batch.inputs["user"]["shifted"]["values"].tolist()[0] == 78.5
    types = {name: lineage[name].schema.field("value").type for name in values}
    assert (types["factor"], types["offset"], types["missing"]) == (
        pa.int64(),
        pa.float64(),
        pa.int64(),
    )
    assert lineage["missing"]["value"].null_count == len(USERS)
    assert types["count"] == pa.null() and lineage["count"]["value"].null_count == len(USERS)
