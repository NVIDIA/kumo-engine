# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``Task.intervene`` rebuilds a split over source data with columns permuted or overridden."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from kumo.pytorch import api
from kumo.pytorch.interventions import DropRelation, DropTable, Override, Permute, Rewrite

UTC = "UTC"
DAY = 86_400
CUTOFFS = {"train": (20 * DAY,), "test": (40 * DAY, 50 * DAY)}


def _tables(seed: int = 0) -> dict[str, pa.Table]:
    rng = np.random.default_rng(seed)
    users = 6
    orders = 60
    visits = 20
    return {
        "users": pa.table(
            {
                "id": list(range(users)),
                "segment": [["a", "b", "c"][i % 3] for i in range(users)],
                "age": [20 + 7 * i for i in range(users)],
            }
        ),
        "orders": pa.table(
            {
                "id": [f"o{i:03d}" for i in range(orders)],
                "user": rng.integers(0, users, orders).tolist(),
                "time": pa.array(
                    np.sort(rng.integers(0, 60 * DAY, orders)), type=pa.timestamp("s", tz=UTC)
                ),
                "value": rng.normal(10, 3, orders).round(2).tolist(),
                "kind": rng.choice(["x", "y", "z"], orders).tolist(),
            }
        ),
        "visits": pa.table(
            {
                "id": list(range(100, 100 + visits)),
                "user": rng.integers(0, users, visits).tolist(),
                "time": pa.array(rng.integers(0, 60 * DAY, visits), type=pa.timestamp("s", tz=UTC)),
                "value": rng.normal(0, 1, visits).round(2).tolist(),
                "kind": rng.choice(["w", "v"], visits).tolist(),
            }
        ),
    }


def _events(key: str) -> dict[str, api.DType]:
    return {
        "id": api.DType(key),
        "user": api.DType("int64"),
        "time": api.DType("timestamp", unit="s", timezone=UTC),
        "value": api.DType("float64"),
        "kind": api.DType("string"),
    }


SCHEMA = api.DataSchema(
    tables=(
        api.TableSpec(
            "users",
            "id",
            {"id": api.DType("int64"), "segment": api.DType("string"), "age": api.DType("int64")},
            time_column=api.NON_TEMPORAL,
        ),
        api.TableSpec("orders", "id", _events("string"), time_column="time"),
        api.TableSpec("visits", "id", _events("int64"), time_column="time"),
    ),
    relations=tuple(
        api.RelationSpec(name, "users", "id", name, "user") for name in ("orders", "visits")
    ),
)
RECENT = api.Rows(("orders",), time=api.TimeWindow("time", -7 * DAY, 0))
VALUES = {
    "age": api.Field("age"),
    "segment": api.Field("segment"),
    "recent_orders": api.Aggregate(RECENT, "count"),
    "recent_total": api.Aggregate(RECENT, "sum", "value"),
    "visit_kinds": api.Aggregate(api.Rows(("visits",)), "count_distinct", "kind"),
}


def _contract(schema: api.DataSchema = SCHEMA) -> api.DataLoaderSpec:
    spaces = {
        "tokens": api.IdSpace(specials={"pad": "pad", "unknown": "unknown", "missing": "missing"})
    }

    def token(field: str, encoding: api.ValueEncoding) -> api.Encode:
        return api.Encode(field, encoding, id_space="tokens")

    sample = api.SampleSpec(
        api.EntitySpec("users"),
        entity_values=VALUES,
        events={
            name: api.EventSpec(
                api.Rows((name,), time=api.TimeWindow("time", None, 0)),
                {"value": api.Field("value"), "kind": api.Field("kind")},
            )
            for name in ("orders", "visits")
        },
    )
    return api.DataLoaderSpec(
        schema,
        sample,
        api.BatchSpec(
            inputs={
                "history": api.Input(
                    api.EventSource(("orders", "visits"), max_events=5, keep="last"),
                    api.Fields((api.Encode("value", api.Raw()),)),
                    api.Padded(),
                ),
                "stream": api.Input(
                    api.EventSource(("orders", "visits")),
                    api.Fields(
                        (token("kind", api.Vocabulary()), token("value", api.Buckets(4))),
                        row=api.Tokens(),
                        history=api.Flatten(max_tokens=12, keep="last"),
                        field_names="fields",
                        field_space="tokens",
                    ),
                    api.Packed(),
                ),
                "profile": api.Input(
                    api.EntitySource(),
                    api.Fields(
                        (
                            api.Encode("age", api.Raw()),
                            api.Encode("recent_orders", api.Raw()),
                            api.Encode("recent_total", api.Raw()),
                            api.Encode("visit_kinds", api.Raw()),
                            token("segment", api.Vocabulary()),
                        )
                    ),
                    api.Separate(),
                ),
            },
            id_spaces=spaces,
            field_names={"fields": api.FieldNames()},
            batching=api.Batching(max_samples=4),
        ),
    )


def _anchor_rows() -> list[dict]:
    return [
        {"sid": f"{split}-{at}-{user}", "id": user, "at": at, "split": split}
        for split, cutoffs in CUTOFFS.items()
        for at in cutoffs
        for user in range(6)
    ]


def _binding(engine: str, tables: dict[str, pa.Table], directory: Path):
    if engine == "in_memory":
        dataset = api.Dataset({n: api.InMemoryRows(t.to_pylist()) for n, t in tables.items()})
        anchors = api.AnchorTable(
            api.InMemoryRows(_anchor_rows()), "id", "at", sample_id="sid", split="split"
        )
        return dataset, anchors, api.InMemoryEngine()
    pytest.importorskip("diskgraph")
    directory.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, table in tables.items():
        pq.write_table(table, directory / f"{name}.parquet")
        sources[name] = api.Parquet(str(directory / f"{name}.parquet"))
    pq.write_table(pa.Table.from_pylist(_anchor_rows()), directory / "anchors.parquet")
    anchors = api.AnchorTable(
        api.Parquet(str(directory / "anchors.parquet")), "id", "at", sample_id="sid", split="split"
    )
    return api.Dataset(sources), anchors, api.DiskGraphEngine(num_threads=1, num_shards=1)


def _tensors(value, prefix=""):
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, dict):
        for key in sorted(value):
            yield from _tensors(value[key], f"{prefix}.{key}")


def _same_batches(left: list[api.Batch], right: list[api.Batch]) -> None:
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
        assert [str(s) for s in a.metadata["sample_ids"]] == [
            str(s) for s in b.metadata["sample_ids"]
        ]
        x, y = dict(_tensors(a.inputs)), dict(_tensors(b.inputs))
        assert x.keys() == y.keys()
        for name in x:
            assert x[name].shape == y[name].shape, name
            assert torch.equal(x[name], y[name]), name


def _reference(engine, data, fitted, directory, contract=None, **options):
    """``Task.batches`` of the test split, prepared on ``data`` from scratch."""
    dataset, anchors, bound = _binding(engine, data, directory)
    with api.prepare(contract or _contract(), dataset, bound, inference=True) as plan:
        with plan.materialize(anchors, fitted=fitted, inference=True) as task:
            return list(task.batches(split="test", shuffle=False, **options))


def _physical(tables, interventions, record, permutations) -> dict[str, pa.Table]:
    """The stored tables rewritten by hand from the interventions and reported donors."""
    data = dict(tables)
    relations = {relation.name: relation for relation in SCHEMA.relations}

    def put(name: str, column: str, values) -> None:
        table = data[name]
        data[name] = table.set_column(table.schema.get_field_index(column), column, values)

    for item, columns, donors in zip(
        interventions, record["columns"].to_pylist(), permutations, strict=True
    ):
        if isinstance(item, Permute):
            rows = pa.array(donors["donor_row"].to_numpy())
            for column in columns:
                put(item.table, column, data[item.table][column].take(rows))
        elif isinstance(item, Override):
            put(item.table, item.column, pa.array([item.value] * len(data[item.table])))
        else:
            cleared = (
                [relations[item.relation]]
                if isinstance(item, DropRelation)
                else [r for r in SCHEMA.relations if item.table in (r.left_table, r.right_table)]
            )
            for relation in cleared:  # the users side is the primary key
                table = data[relation.right_table]
                put(relation.right_table, relation.right_key, pa.nulls(len(table), pa.int64()))
    return data


def _check_donors(item: Permute, donors: pa.Table, table: pa.Table, cuts) -> None:
    """Each donor shares its row's group, and no anchor sees a later donor's value."""
    width = {"7d": 7 * DAY, "10d": 10 * DAY, "30d": 30 * DAY, None: None}[item.bucket]
    rows = donors.to_pylist()
    stored = table.to_pylist()
    assert sorted(row["donor_row"] for row in rows) == list(range(len(rows))) or (
        item.rule == "earlier"
    )
    for row in rows:
        mine, theirs = stored[row["row"]], stored[row["donor_row"]]
        assert all(mine[name] == theirs[name] for name in item.within)
        if row["time"] is None:  # a table without a clock
            continue
        if width is not None:
            assert row["time"] // width == row["donor_time"] // width
        if item.rule == "earlier":
            assert row["donor_time"] <= row["time"]
        for cut in cuts:  # an anchor at ``cut`` sees the row, so it must see the donor
            if row["time"] <= cut:
                assert row["donor_time"] <= cut


ROUTES = [
    pytest.param("in_memory", "inspectable", id="in_memory"),
    pytest.param("diskgraph", "inspectable", id="diskgraph-inspectable"),
    pytest.param("diskgraph", "model", id="diskgraph-model"),
]


@pytest.mark.parametrize("engine,output_format", ROUTES)
@pytest.mark.parametrize(
    "interventions",
    [
        pytest.param([Permute("orders", ("value",))], id="permute-value"),
        pytest.param([Permute("orders", ("value", "kind"), bucket="10d")], id="joint"),
        pytest.param([Permute("users", ("age", "segment"))], id="entity"),
        pytest.param([Permute("visits", rule="earlier", bucket=None)], id="table-earlier"),
        pytest.param([Override("orders", "value", 3.5)], id="override"),
        pytest.param([DropTable("visits")], id="drop-table"),
        pytest.param([DropRelation("orders")], id="drop-relation"),
        pytest.param(
            [Permute("orders", ("kind",), within=("user",)), Override("users", "age", 40)],
            id="composed",
        ),
    ],
)
def test_intervened_split_equals_preparing_on_a_rewritten_copy(
    engine, output_format, interventions, tmp_path
):
    tables = _tables()
    dataset, anchors, bound = _binding(engine, tables, tmp_path / "data")
    with api.prepare(_contract(), dataset, bound) as plan:
        with plan.materialize(anchors, fit_split="train") as task:
            fitted = task.fitted_state
            unchanged = list(task.batches(split="test", shuffle=False))
            with task.intervene(interventions, split="test", seed=3) as view:
                got = list(view.batches(output_format=output_format))
                record, permutations = view.record, view.permutations
            with task.intervene(interventions, split="test", seed=3, mode="rewrite") as copy:
                rewritten = list(copy.batches(output_format=output_format))
    for item, donors in zip(interventions, permutations, strict=True):
        if isinstance(item, Permute):
            _check_donors(item, donors, tables[item.table], CUTOFFS["test"])
    data = _physical(tables, interventions, record, permutations)
    expected = _reference(engine, data, fitted, tmp_path / "copy", output_format=output_format)
    _same_batches(got, expected)
    _same_batches(rewritten, expected)
    with pytest.raises(AssertionError):  # the intervention changed something
        _same_batches(got, unchanged)


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_permuting_a_relation_key_rewires_rows_in_rewrite_mode(engine, tmp_path):
    """Each order moves to another user from its time bucket, as a rewritten copy would have it."""
    tables = _tables()
    dataset, anchors, bound = _binding(engine, tables, tmp_path / "data")
    item = [Permute("orders", ("user",))]
    with api.prepare(_contract(), dataset, bound) as plan:
        with plan.materialize(anchors, fit_split="train") as task:
            fitted = task.fitted_state
            with pytest.raises(ValueError, match="decides which rows"):
                task.intervene(item, split="test")
            with task.intervene(item, split="test", seed=2, mode="rewrite") as copy:
                rewritten = list(copy.batches())
                record, permutations = copy.record, copy.permutations
    assert record["rows_changed"][0].as_py() > 0
    _check_donors(item[0], permutations[0], tables["orders"], CUTOFFS["test"])
    data = _physical(tables, item, record, permutations)
    _same_batches(rewritten, _reference(engine, data, fitted, tmp_path / "copy"))


def test_rewrite_keeps_millisecond_clocks_on_diskgraph(tmp_path):
    """Sub-second clocks are rewritten in their stored type; the Python view refuses them."""
    ms = api.DType("timestamp", unit="ms", timezone=UTC)
    schema = api.DataSchema(
        tables=tuple(
            replace(t, columns={**t.columns, "time": ms}) if t.name != "users" else t
            for t in SCHEMA.tables
        ),
        relations=SCHEMA.relations,
    )
    tables = _tables()
    for name in ("orders", "visits"):
        time = tables[name]["time"].cast(pa.int64()).to_numpy() * 1000 + 737
        index = tables[name].schema.get_field_index("time")
        tables[name] = tables[name].set_column(
            index, "time", pa.array(time, pa.timestamp("ms", tz=UTC))
        )
    dataset, anchors, bound = _binding("diskgraph", tables, tmp_path / "data")
    item = [Permute("orders", ("value", "kind"), bucket="7d")]
    with api.prepare(_contract(schema), dataset, bound) as plan:
        with plan.materialize(anchors, fit_split="train") as task:
            fitted = task.fitted_state
            with pytest.raises(api.ValidationError, match="whole-second clocks"):
                task.intervene(item, split="test")
            with task.intervene(item, split="test", seed=5, mode="rewrite") as copy:
                rewritten = list(copy.batches(output_format="model"))
                record, permutations = copy.record, copy.permutations
                assert copy.tables["orders"]["time"].equals(tables["orders"]["time"])
    _check_donors(item[0], permutations[0], tables["orders"], CUTOFFS["test"])
    data = _physical(tables, item, record, permutations)
    expected = _reference(
        "diskgraph", data, fitted, tmp_path / "copy", _contract(schema), output_format="model"
    )
    _same_batches(rewritten, expected)


def _dataset(tables):
    return api.Dataset({n: api.InMemoryRows(t.to_pylist()) for n, t in tables.items()})


def test_a_seed_repeats_the_permutation_and_its_batches(tmp_path):
    dataset, anchors, bound = _binding("in_memory", _tables(), tmp_path)
    item = [Permute("orders", ("value",))]
    with api.prepare(_contract(), dataset, bound) as plan:
        with plan.materialize(anchors, fit_split="train") as task:
            first = task.intervene(item, split="test", seed=1)
            again = task.intervene(item, split="test", seed=1)
            other = task.intervene(item, split="test", seed=2)
            _same_batches(list(first.batches()), list(again.batches()))
            empty = list(task.intervene([], split="test").batches())
            _same_batches(empty, list(task.batches(split="test", shuffle=False)))
    assert first.permutations[0].equals(again.permutations[0])
    assert not first.permutations[0].equals(other.permutations[0])
    assert first.record.to_pylist() == [
        {
            "intervention": 0,
            "kind": "Permute",
            "target": "orders",
            "columns": ["value"],
            "value": None,
            "rows_changed": first.record["rows_changed"][0].as_py(),
            "groups": first.record["groups"][0].as_py(),
            "seed": 1,
        }
    ]
    assert [r.sample_id for r in first.requests] == [
        f"test-{at}-{user}" for at in CUTOFFS["test"] for user in range(6)
    ]


def test_no_anchor_sees_a_value_dated_after_its_as_of_time():
    """The rows an anchor sees could only take values from later rows; the cut keeps them apart."""
    times = [5, 8, 30, 35, 40]  # days; the anchor's as-of time is day 10
    tables = {
        "users": pa.table({"id": [0], "segment": ["a"], "age": [30]}),
        "orders": pa.table(
            {
                "id": [f"o{i}" for i in range(len(times))],
                "user": [0] * len(times),
                "time": pa.array([t * DAY for t in times], type=pa.timestamp("s", tz=UTC)),
                "value": [1.0, 1.0, 99.0, 98.0, 97.0],
                "kind": ["x"] * len(times),
            }
        ),
        "visits": _tables()["visits"].slice(0, 0),
    }
    rows = [{"sid": split, "id": 0, "at": 10 * DAY, "split": split} for split in ("fit", "x")]
    anchors = api.AnchorTable(api.InMemoryRows(rows), "id", "at", sample_id="sid", split="split")
    item = Permute("orders", ("value",), bucket="60d")  # one bucket holds all five rows
    leaks = 0
    with api.prepare(_contract(), _dataset(tables), api.InMemoryEngine()) as plan:
        with plan.materialize(anchors, fit_split="fit") as task:
            for seed in range(20):
                run = task.intervene([item], split="x", seed=seed)
                (batch,) = run.batches()
                assert set(batch.inputs["history"]["value"]["values"].flatten().tolist()) <= {
                    0.0,
                    1.0,
                }
                record = run.permutations[0].to_pylist()
                assert [row["donor_time"] <= 10 * DAY for row in record[:2]] == [True, True]
                # The same draw without the cut would give the anchor a later row's value.
                uncut = Rewrite(SCHEMA, _dataset(tables), [item], cuts=[], seed=seed)
                leaks += any(
                    row["donor_time"] > 10 * DAY for row in uncut.permutations[0][:2].to_pylist()
                )
                earlier = replace(item, bucket=None, rule="earlier")
                drawn = Rewrite(SCHEMA, _dataset(tables), [earlier], cuts=[], seed=seed)
                assert all(r["donor_time"] <= r["time"] for r in drawn.permutations[0].to_pylist())
    assert leaks >= 15


@pytest.mark.parametrize(
    "item,message",
    [
        (Permute("nope"), "unknown table"),
        (Permute("orders", ("time",)), "is the clock"),
        (Permute("orders", ("id",)), "is the primary key"),
        (Permute("orders", ("user",)), "decides which rows"),
        (Permute("orders", ("value",), within=("nope",)), "has no column"),
        (Permute("orders", ("value",), bucket="soon"), "bucket"),
        (Override("users", "age", "old"), "users.age"),
        (DropTable("users"), "entity table"),
        (DropRelation("nope"), "unknown relation"),
        (Permute("events"), "no primary key"),
        (DropTable("events"), "no primary key"),
    ],
)
def test_interventions_are_checked_before_any_row_is_read(item, message):
    from kumo.pytorch.interventions import check_interventions

    events = api.TableSpec("events", None, _events("int64"), time_column="time")
    schema = replace(
        SCHEMA,
        tables=(*SCHEMA.tables, events),
        relations=(*SCHEMA.relations, api.RelationSpec("events", "users", "id", "events", "user")),
    )
    with pytest.raises(ValueError, match=message):
        check_interventions(schema, _contract().sample, [item], "view")
    if "primary key" in message and "is the" not in message:
        check_interventions(schema, _contract().sample, [item], "rewrite")


TS = api.DType("timestamp", unit="s", timezone=UTC)
STORED = pa.timestamp("s", tz=UTC)


def _two_clocks(engine: str, directory: Path):
    """Orders declared by ``ingested`` but read by ``time``; one user anchored at second 10."""
    schema = api.DataSchema(
        tables=(
            api.TableSpec(
                "users",
                "id",
                {"id": api.DType("int64"), "age": api.DType("int64")},
                time_column=api.NON_TEMPORAL,
            ),
            api.TableSpec(
                "orders",
                "id",
                {
                    "id": api.DType("int64"),
                    "user": api.DType("int64"),
                    "time": TS,
                    "ingested": TS,
                    "value": api.DType("float64"),
                },
                time_column="ingested",
            ),
        ),
        relations=(api.RelationSpec("orders", "users", "id", "orders", "user"),),
    )
    sample = api.SampleSpec(
        api.EntitySpec("users"),
        entity_values={"age": api.Field("age")},
        events={
            "orders": api.EventSpec(
                api.Rows(("orders",), time=api.TimeWindow("time", None, 0)),
                {"value": api.Field("value")},
            )
        },
    )
    batch = api.BatchSpec(
        inputs={
            "history": api.Input(
                api.EventSource(("orders",)),
                api.Fields((api.Encode("value", api.Raw()),)),
                api.Padded(),
            )
        },
        batching=api.Batching(max_samples=4),
    )
    times = [2, 4, 6, 12, 14, 16]  # three before the as-of time, three after
    tables = {
        "users": pa.table({"id": [0], "age": [30]}),
        "orders": pa.table(
            {
                "id": list(range(6)),
                "user": [0] * 6,
                "time": pa.array(times, STORED),
                "ingested": pa.array([20 + t for t in times], STORED),  # all after it
                "value": [1.0, 2.0, 3.0, 97.0, 98.0, 99.0],
            }
        ),
    }
    rows = [{"sid": split, "id": 0, "at": 10, "split": split} for split in ("fit", "test")]
    directory.mkdir(parents=True, exist_ok=True)
    if engine == "in_memory":
        dataset = api.Dataset({n: api.InMemoryRows(t.to_pylist()) for n, t in tables.items()})
        anchors = api.AnchorTable(
            api.InMemoryRows(rows), "id", "at", sample_id="sid", split="split"
        )
        bound = api.InMemoryEngine()
    else:
        pytest.importorskip("diskgraph")
        for name, table in tables.items():
            pq.write_table(table, directory / f"{name}.parquet")
        pq.write_table(pa.Table.from_pylist(rows), directory / "anchors.parquet")
        dataset = api.Dataset({n: api.Parquet(str(directory / f"{n}.parquet")) for n in tables})
        anchors = api.AnchorTable(
            api.Parquet(str(directory / "anchors.parquet")),
            "id",
            "at",
            sample_id="sid",
            split="split",
        )
        bound = api.DiskGraphEngine(num_threads=1, num_shards=1)
    return api.DataLoaderSpec(schema, sample, batch), tables, dataset, anchors, bound


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
@pytest.mark.parametrize("mode", ["view", "rewrite"])
def test_donors_are_cut_on_the_clock_the_sample_reads(engine, mode, tmp_path):
    """The window reads ``time``, not the declared ``ingested``: no value from after second 10."""
    contract, tables, dataset, anchors, bound = _two_clocks(engine, tmp_path / "data")
    item = Permute("orders", ("value",), bucket=None)
    moved = 0
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split="fit") as task:
            fitted = task.fitted_state
            for seed in range(8):
                with task.intervene([item], split="test", seed=seed, mode=mode) as run:
                    (batch,) = run.batches()
                    seen = batch.inputs["history"]["value"]["values"].flatten().tolist()
                    donors = run.permutations[0]
                assert sorted(seen) == [1.0, 2.0, 3.0]
                record = donors.to_pylist()
                moved += sum(row["donor_row"] != row["row"] for row in record)
                # ``time`` is reported, as the clock the sample reads.
                assert [row["time"] for row in record] == [2, 4, 6, 12, 14, 16]
                assert all((r["time"] <= 10) == (r["donor_time"] <= 10) for r in record)
                rewritten = dict(tables)
                values = tables["orders"]["value"].take(pa.array(donors["donor_row"].to_numpy()))
                rewritten["orders"] = tables["orders"].set_column(4, "value", values)
                if seed < 2:  # a copy rewritten by hand and prepared from scratch agrees
                    _, _, data, anchors2, bound2 = _two_clocks(engine, tmp_path / f"{mode}{seed}")
                    if engine == "in_memory":
                        data = _dataset(rewritten)
                    else:
                        path = tmp_path / f"{mode}{seed}" / "orders.parquet"
                        pq.write_table(rewritten["orders"], path)
                    with api.prepare(contract, data, bound2, inference=True) as copy:
                        with copy.materialize(anchors2, fitted=fitted, inference=True) as again:
                            (expected,) = again.batches(split="test", shuffle=False)
                    _same_batches([batch], [expected])
    assert moved > 0


@pytest.mark.parametrize(
    "sample,item,message",
    [
        pytest.param(
            replace(
                _contract().sample,
                neighborhoods={
                    "g": api.NeighborhoodSpec(
                        (api.GraphLayer((api.GraphSample("orders", 3, "forward", "uniform"),)),)
                    )
                },
            ),
            Permute("orders", ("value",)),
            "uniform hop 'orders'",
            id="uniform-hop",
        ),
        pytest.param(
            replace(
                _contract().sample,
                events={
                    "orders": api.EventSpec(
                        api.Rows(("orders",), time=api.TimeWindow("time", None, 0)),
                        {"value": api.Field("value")},
                    ),
                    "visits": api.EventSpec(
                        api.Rows(("orders", "orders", "visits")), {"value": api.Field("value")}
                    ),
                },
            ),
            Permute("orders", ("user",)),
            "follows its key",
            id="key-followed-through",
        ),
        pytest.param(
            replace(
                _contract().sample,
                events={
                    "orders": api.EventSpec(
                        api.Rows(("orders",), time=api.TimeWindow("time", None, 0)),
                        {"value": api.Field("value")},
                    ),
                    "late": api.EventSpec(
                        api.Rows(("orders",), time=api.TimeWindow("ingested", None, 0)),
                        {"value": api.Field("value")},
                    ),
                },
            ),
            Permute("orders", ("value",), rule="earlier"),
            "do not order its rows",
            id="earlier-over-two-clocks",
        ),
    ],
)
def test_permutations_no_clock_dates_are_refused(sample, item, message):
    from kumo.pytorch.interventions import check_interventions

    orders = next(t for t in SCHEMA.tables if t.name == "orders")
    schema = replace(
        SCHEMA,
        tables=tuple(
            replace(t, columns={**t.columns, "ingested": TS}) if t is orders else t
            for t in SCHEMA.tables
        ),
    )
    with pytest.raises(ValueError, match=message):
        check_interventions(schema, sample, [item], "rewrite")
    # The same permutation under the plain contract is accepted.
    check_interventions(schema, _contract().sample, [replace(item, rule="cut")], "rewrite")


def test_an_entity_row_dated_after_its_anchor_keeps_its_values():
    """An anchor reads its own entity row whatever its date; such a row neither gives nor takes."""
    from kumo.pytorch.interventions import permute_clocks

    users = next(t for t in SCHEMA.tables if t.name == "users")
    dated = replace(users, columns={**users.columns, "joined": TS}, time_column="joined")
    schema = replace(SCHEMA, tables=tuple(dated if t is users else t for t in SCHEMA.tables))
    tables = _tables()
    joined = [5, 5, 5, 50, 50, 50]  # users 3-5 join after their as-of time 20 below
    tables["users"] = tables["users"].append_column("joined", pa.array(joined, STORED))
    item = Permute("users", ("age",), bucket=None)
    sample = _contract().sample
    assert permute_clocks(schema, sample, item).own
    anchors = dict.fromkeys(range(6), 20)
    for seed in range(10):
        rewrite = Rewrite(
            schema, _dataset(tables), [item], cuts=[20], seed=seed, sample=sample, anchors=anchors
        )
        record = rewrite.permutations[0].to_pylist()
        assert [row["donor_row"] for row in record[3:]] == [3, 4, 5]
        assert {row["donor_row"] for row in record[:3]} == {0, 1, 2}


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_a_view_reads_about_what_its_samples_hold(engine, tmp_path):
    """One user, ``n`` orders and an anchor after each; every sample holds one order.

    A view used to rebuild every anchor's whole history before the first batch,
    ``n * (n + 1) / 2`` events. Now each batch reads only its own anchors' windows.
    """
    schema = api.DataSchema(
        tables=(
            api.TableSpec(
                "users",
                "id",
                {"id": api.DType("int64"), "age": api.DType("int64")},
                time_column=api.NON_TEMPORAL,
            ),
            api.TableSpec(
                "orders",
                "id",
                {
                    "id": api.DType("int64"),
                    "user": api.DType("int64"),
                    "time": TS,
                    "value": api.DType("float64"),
                },
                time_column="time",
            ),
        ),
        relations=(api.RelationSpec("orders", "users", "id", "orders", "user"),),
    )
    sample = api.SampleSpec(
        api.EntitySpec("users"),
        entity_values={"age": api.Field("age")},
        events={
            "orders": api.EventSpec(
                api.Rows(("orders",), time=api.TimeWindow("time", -1, 0)),
                {"value": api.Field("value")},
            )
        },
    )
    contract = api.DataLoaderSpec(
        schema,
        sample,
        api.BatchSpec(
            inputs={
                "history": api.Input(
                    api.EventSource(("orders",)),
                    api.Fields((api.Encode("value", api.Raw()),)),
                    api.Padded(),
                ),
                "profile": api.Input(
                    api.EntitySource(), api.Fields((api.Encode("age", api.Raw()),)), api.Separate()
                ),
            },
            batching=api.Batching(max_samples=16),
        ),
    )
    n = 300
    tables = {
        "users": pa.table({"id": [0], "age": [30]}),
        "orders": pa.table(
            {
                "id": list(range(n)),
                "user": [0] * n,
                "time": pa.array(range(1, n + 1), STORED),
                "value": [float(i) for i in range(n)],
            }
        ),
    }
    rows = [{"sid": "fit", "id": 0, "at": 1, "split": "fit"}]
    rows += [{"sid": f"t{i}", "id": 0, "at": i, "split": "test"} for i in range(1, n + 1)]
    if engine == "in_memory":
        dataset = _dataset(tables)
        anchors = api.AnchorTable(
            api.InMemoryRows(rows), "id", "at", sample_id="sid", split="split"
        )
        bound = api.InMemoryEngine()
    else:
        pytest.importorskip("diskgraph")
        for name, table in tables.items():
            pq.write_table(table, tmp_path / f"{name}.parquet")
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / "anchors.parquet")
        dataset = api.Dataset({n: api.Parquet(str(tmp_path / f"{n}.parquet")) for n in tables})
        anchors = api.AnchorTable(
            api.Parquet(str(tmp_path / "anchors.parquet")),
            "id",
            "at",
            sample_id="sid",
            split="split",
        )
        bound = api.DiskGraphEngine(num_threads=1, num_shards=1)
    item = [Override("users", "age", 40)]
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split="fit") as task:
            source = task._assembler._source
            build, built = source.build, []

            def counted(spec, requests):
                samples = build(spec, requests)
                built.append((len(requests), sum(len(s.history.events) for s in samples)))
                return samples

            source.build = counted
            with task.intervene(item, split="test") as run:
                first = next(iter(run.batches(batch_size=1)))
                assert built == [(1, 1)]
                built.clear()
                got = list(run.batches())
            with task.intervene(item, split="test", mode="rewrite") as copy:
                expected = list(copy.batches())
    # Each sample holds one order, and the reads hold one per anchor.
    assert sum(events for _, events in built) == n
    assert sum(requests for requests, _ in built) == n
    assert list(first.metadata["sample_ids"]) == ["t1"]
    _same_batches(got, expected)


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
@pytest.mark.parametrize("mode", ["view", "rewrite"])
def test_intervened_samples_join_to_labels_by_sample_id(engine, mode, tmp_path):
    """Length bucketing reorders a split whose lengths changed; ``sample_ids`` join it back."""
    contract = _contract()
    batching = api.Batching(max_samples=4, length_input="history", bucket_by_length=True)
    contract = replace(contract, batch=replace(contract.batch, batching=batching))
    tables = _tables()
    item = [DropTable("orders")]
    dataset, anchors, bound = _binding(engine, tables, tmp_path / "data")
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split="train") as task:
            fitted = task.fitted_state
            before = [
                s
                for b in task.batches(split="test", shuffle=False)
                for s in b.metadata["sample_ids"]
            ]
            with task.intervene(item, split="test", mode=mode) as run:
                got = list(run.batches())
                requests = [r.sample_id for r in run.requests]
                record, permutations = run.record, run.permutations
    after = [s for b in got for s in b.metadata["sample_ids"]]
    assert requests == [f"test-{at}-{user}" for at in CUTOFFS["test"] for user in range(6)]
    assert sorted(after) == sorted(before) == sorted(requests)
    assert after != before  # positions no longer match the unchanged task
    data = _physical(tables, item, record, permutations)
    expected = _reference(engine, data, fitted, tmp_path / "copy", contract)

    def by_id(batches):
        rows = {}
        for batch in batches:
            values = batch.inputs["profile"]
            for index, sample_id in enumerate(batch.metadata["sample_ids"]):
                rows[sample_id] = {
                    name: tensor[index].tolist()
                    for name, tensor in _tensors(values)
                    if tensor.dim()
                }
        return rows

    assert by_id(got) == by_id(expected)
