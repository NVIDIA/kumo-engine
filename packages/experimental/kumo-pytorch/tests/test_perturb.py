# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``Task.perturb`` rebuilds one anchor's sample from edited source rows."""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from kumo.pytorch import api
from kumo.pytorch.edits import DeleteRows, InsertRow, SetCell, ShiftTime
from tests.test_provenance import AT, ROUTES, SCHEMA, TABLES, _binding, _contract

RECENT = api.Rows(("orders",), time=api.TimeWindow("time", -60, 0))
VALUES = {
    "recent_orders": api.Aggregate(RECENT, "count"),
    "recent_total": api.Aggregate(RECENT, "sum", "value"),
    "visit_kinds": api.Aggregate(api.Rows(("visits",)), "count_distinct", "kind"),
}


def _with_values() -> api.DataLoaderSpec:
    contract = _contract()
    profile = api.Input(
        api.EntitySource(),
        api.Fields(tuple(api.Encode(name, api.Raw()) for name in VALUES)),
        api.Separate(),
    )
    return replace(
        contract,
        sample=replace(contract.sample, entity_values=VALUES),
        batch=replace(contract.batch, inputs={**contract.batch.inputs, "profile": profile}),
    )


def _tensors(value, prefix=""):
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, dict):
        for key in sorted(value):
            yield from _tensors(value[key], f"{prefix}.{key}")


def _inputs(batch: api.Batch) -> dict[str, torch.Tensor]:
    return dict(_tensors(batch.inputs))


def _variants(task, request, variants, **options) -> list[dict[str, torch.Tensor]]:
    """Each sample's inputs, built as a batch of one."""
    return [_inputs(batch) for batch in task.perturb(request, variants, batch_size=1, **options)]


def _same(left: dict, right: dict) -> bool:
    return left.keys() == right.keys() and all(
        left[name].shape == right[name].shape and torch.equal(left[name], right[name])
        for name in left
    )


def _expected(plan, fitted, engine, tmp_path, user, at=AT, **options) -> api.Batch:
    """``Task.batches`` for one anchor, through a fresh inference task over ``plan``'s data."""
    if engine == "in_memory":
        anchors = api.AnchorTable(api.InMemoryRows([{"id": user, "at": at}]), "id", "at")
    else:
        path = tmp_path / f"anchor-{user}-{at}.parquet"
        pq.write_table(pa.table({"id": [user], "at": [at]}), path)
        anchors = api.AnchorTable(api.Parquet(str(path)), "id", "at")
    with plan.materialize(anchors, fitted=fitted, inference=True) as task:
        (batch,) = task.batches(**options)
    return batch


def _task(engine: str, tmp_path: Path, contract=None, tables=None):
    import tests.test_provenance as fixture

    original = fixture.TABLES
    fixture.TABLES = tables or TABLES
    try:
        dataset, anchors, bound = _binding(engine, tmp_path)
    finally:
        fixture.TABLES = original
    return api.prepare(contract or _with_values(), dataset, bound), anchors


@pytest.mark.parametrize("engine,output_format", ROUTES)
def test_sample_zero_is_the_unedited_request(engine, output_format, tmp_path):
    plan, anchors = _task(engine, tmp_path)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        for user in (1, 2):
            request = api.SampleRequest("a", user, AT)
            expected = _expected(
                plan, task.fitted_state, engine, tmp_path, user, output_format=output_format
            )
            for perturbed in ("inspectable", "model"):
                (batch,) = task.perturb(request, [[]], output_format=perturbed)
                assert batch.batch_size == 2
                assert batch.metadata["variants"] == [0, 1]
                assert batch.metadata["anchors"] == [0, 0]
                assert batch.metadata["edits"].num_rows == 0
                built = _variants(task, request, [[]], output_format=perturbed)
                assert _same(built[0], _inputs(expected))
                assert _same(built[1], _inputs(expected))


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
@pytest.mark.parametrize("table,key", [("orders", "o4"), ("orders", "o2"), ("visits", 100)])
def test_deleting_a_row_equals_preparing_without_it(engine, table, key, output_format, tmp_path):
    """The variant equals a task over the stored data minus that row, with the same fitted state."""
    request = api.SampleRequest("a", 1, AT)
    plan, anchors = _task(engine, tmp_path / "full")
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        fitted = task.fitted_state
        edits = [[DeleteRows(table, [key])]]
        (batch,) = task.perturb(request, edits, output_format=output_format)
        built = _variants(task, request, edits, output_format=output_format)
    edited = dict(TABLES)
    rows = TABLES[table]
    edited[table] = rows.filter(pa.array([value != key for value in rows["id"].to_pylist()]))
    plan, anchors = _task(engine, tmp_path / "edited", tables=edited)
    with plan:
        expected = _expected(plan, fitted, engine, tmp_path, 1)
    assert _same(built[1], _inputs(expected))
    assert not _same(built[0], _inputs(expected))
    assert batch.metadata["edits"]["applied"].to_pylist() == [True]


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_deleting_the_newest_event_refills_the_window(engine, output_format, tmp_path):
    plan, anchors = _task(engine, tmp_path)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        request = api.SampleRequest("a", 1, AT)
        (batch,) = task.perturb(
            request,
            [[DeleteRows("orders", ["o4"])]],
            output_format=output_format,
            provenance=True,
        )
    history = batch.inputs["history"]["value"]["values"]
    # Keeps the newest three of o0..o4 (10..50) and visit 100 (22).
    assert history[0].tolist() == [2.0, 3.0, 4.0]
    assert history[1].tolist() == [1000.0, 2.0, 3.0]
    events = batch.metadata["provenance"].events["history"].to_pylist()
    kept = [(row["key"], row["excluded"]) for row in events if row["sample"] == 1]
    assert ("o4", False) not in kept and ("100", False) in kept


def _apply(rows: dict[str, list[dict]], edits) -> dict[str, list[dict]]:
    """The edits, applied in plain Python, for an independent recount."""
    rows = {name: [dict(row) for row in items] for name, items in rows.items()}
    for edit in edits:
        items = rows[edit.table]
        if isinstance(edit, DeleteRows):
            rows[edit.table] = [row for row in items if row["id"] not in edit.keys]
        elif isinstance(edit, ShiftTime):
            for row in items:
                if row["id"] in edit.keys:
                    row["time"] += dt.timedelta(seconds=edit.delta)
        elif isinstance(edit, SetCell):
            for row in items:
                if row["id"] == edit.key:
                    row[edit.column] = edit.value
        else:
            items.append(dict(edit.row, time=dt.datetime.fromtimestamp(edit.row["time"], dt.UTC)))
    return rows


def _expected_values(rows: dict[str, list[dict]], user: int) -> list[float]:
    at = dt.datetime.fromtimestamp(AT, dt.UTC)
    recent = [
        row
        for row in rows["orders"]
        if row["user"] == user and at - dt.timedelta(seconds=60) < row["time"] <= at
    ]
    visits = {row["kind"] for row in rows["visits"] if row["user"] == user and row["time"] <= at}
    return [float(len(recent)), float(sum(row["value"] for row in recent)), float(len(visits))]


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_aggregates_match_a_plain_recount_for_random_edits(engine, output_format, tmp_path):
    source = {name: table.to_pylist() for name, table in TABLES.items()}
    generator = random.Random(7)
    variants = []
    for _ in range(40):
        edits = []
        for _ in range(generator.randint(1, 3)):
            choice = generator.randrange(4)
            order = generator.choice(source["orders"])
            if choice == 0:
                edits.append(DeleteRows("orders", [order["id"]]))
            elif choice == 1:
                edits.append(ShiftTime("orders", [order["id"]], generator.choice([-40, -15, 15])))
            elif choice == 2:
                edits.append(
                    SetCell("orders", order["id"], "value", float(generator.randint(0, 9)))
                )
            else:
                edits.append(
                    InsertRow(
                        "visits",
                        {
                            "id": 500 + len(variants) * 10 + len(edits),
                            "user": 1,
                            "time": generator.randint(1, 99),
                            "value": 0.0,
                            "kind": generator.choice("wxyz"),
                        },
                    )
                )
        variants.append(edits)
    plan, anchors = _task(engine, tmp_path)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        (batch,) = task.perturb(
            api.SampleRequest("a", 1, AT), variants, output_format=output_format
        )
    profile = batch.inputs["profile"]
    names = list(VALUES)
    for index, edits in enumerate(variants, start=1):
        # A shift past the as-of time drops the row, which the recount reads as gone.
        edited = _apply(
            source,
            [
                replace(edit, delta=edit.seconds) if isinstance(edit, ShiftTime) else edit
                for edit in edits
            ],
        )
        at = dt.datetime.fromtimestamp(AT, dt.UTC)
        edited["orders"] = [row for row in edited["orders"] if row["time"] <= at]
        got = [float(profile[name]["values"][index]) for name in names]
        assert got == _expected_values(edited, 1), edits


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_edits_never_reach_past_the_as_of_time(engine, output_format, tmp_path):
    plan, anchors = _task(engine, tmp_path)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        request = api.SampleRequest("a", 1, 30)
        reference = _expected(plan, task.fitted_state, engine, tmp_path, 1, at=30)
        variants = [
            [DeleteRows("orders", ["o4"])],  # at 50: never read
            [ShiftTime("orders", ["o4"], -40)],  # would move to 10, but is never read
            [ShiftTime("orders", ["o1"], 15)],  # 20 -> 35: dropped
            [InsertRow("orders", {"id": "n", "user": 1, "time": 31, "value": 9.0, "kind": "a"})],
        ]
        (batch,) = task.perturb(request, variants, output_format=output_format)
        built = _variants(task, request, variants, output_format=output_format)
    edits = batch.metadata["edits"].to_pylist()
    assert [row["applied"] for row in edits] == [False, False, True, False]
    assert "no row the anchor reads" in edits[0]["reason"]
    assert "no row the anchor reads" in edits[1]["reason"]
    assert "dropped: 'o1'" in edits[2]["reason"]
    assert edits[3]["reason"] == "dated after the as-of time; not added"
    for sample in (1, 2, 4):
        assert _same(built[sample], _inputs(reference))
    assert not _same(built[3], _inputs(reference))


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
def test_an_edit_that_changes_nothing_is_reported(output_format):
    plan, anchors = _task("in_memory", Path("unused"))
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        # o0 is read by "nested", so set its value to itself: the sample does not change.
        (batch,) = task.perturb(
            api.SampleRequest("a", 1, AT),
            [[SetCell("orders", "o0", "kind", "a")]],
            output_format=output_format,
        )
    (row,) = batch.metadata["edits"].to_pylist()
    assert row["applied"] is False
    assert row["reason"] == "the sample is the same as sample 0"


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_keyless_rows_are_addressed_by_their_provenance_row_id(engine, output_format, tmp_path):
    keyless = api.DataSchema(
        tables=tuple(
            replace(
                table,
                primary_key=None,
                columns={k: v for k, v in table.columns.items() if k != "id"},
            )
            if table.name == "visits"
            else table
            for table in SCHEMA.tables
        ),
        relations=SCHEMA.relations,
    )
    contract = replace(_contract(), schema=keyless)
    tables = dict(TABLES, visits=TABLES["visits"].drop_columns(["id"]))
    plan, anchors = _task(engine, tmp_path, contract=contract, tables=tables)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        request = api.SampleRequest("a", 2, AT)
        (reference,) = task.request_batches([request], provenance=True)
        events = reference.metadata["provenance"].events["history"].to_pylist()
        (visit,) = [
            int(row["key"]) for row in events if row["table"] == "visits" and row["time"] == 60
        ]
        (batch,) = task.perturb(
            request,
            [[DeleteRows("visits", [visit])]],
            output_format=output_format,
            provenance=True,
        )
    assert batch.metadata["edits"]["applied"].to_pylist() == [True]
    events = batch.metadata["provenance"].events["history"].to_pylist()

    # The history mixes string and integer keys, so provenance lists them as text.
    def visits(sample):
        return {
            row["key"] for row in events if row["sample"] == sample and row["table"] == "visits"
        }

    assert str(visit) in visits(0)
    assert str(visit) not in visits(1)


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
def test_serving_perturb_matches_task_perturb(output_format):
    plan, anchors = _task("in_memory", Path("unused"))
    variants = [[DeleteRows("orders", ["o3"])], [ShiftTime("visits", [100], "-1m")]]
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        request = api.SampleRequest("a", 1, AT)
        (expected,) = task.perturb(request, variants, output_format=output_format)
        expected_inputs = _variants(task, request, variants, output_format=output_format)
        server = api.ServingAssembler(task.to_artifact())
    rows = {
        name: [row for row in table.to_pylist() if row.get("user", row["id"]) == 1]
        for name, table in TABLES.items()
    }
    (batch,) = server.perturb(rows, request, variants, output_format=output_format)
    built = [
        _inputs(item)
        for item in server.perturb(
            rows, request, variants, batch_size=1, output_format=output_format
        )
    ]
    assert all(_same(left, right) for left, right in zip(built, expected_inputs, strict=True))
    assert batch.metadata["edits"].equals(expected.metadata["edits"])


@pytest.mark.parametrize(
    "edit,message",
    [
        (DeleteRows("nope", [1]), "unknown table 'nope'"),
        (DeleteRows("orders", [3]), "key 3 is not a valid string orders.id"),
        (SetCell("orders", "o1", "id", "x"), "is the primary key"),
        (SetCell("orders", "o1", "colour", "x"), "has no column 'colour'"),
        (SetCell("orders", "o1", "value", "high"), "'high' is not a valid float64 value"),
        (SetCell("orders", "o1", "time", None), "is the clock"),
        (ShiftTime("users", [1], "1d"), "has no clock to shift"),
        (ShiftTime("orders", ["o1"], "a week"), "must be a timedelta"),
        (InsertRow("orders", {"user": 1, "time": 5}), "needs primary key orders.id"),
    ],
)
def test_edits_are_checked_before_any_row_is_read(edit, message):
    plan, anchors = _task("in_memory", Path("unused"))
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        with pytest.raises(ValueError, match=message.replace("(", r"\(")):
            task.perturb(api.SampleRequest("a", 1, AT), [[], [edit]])
        assert "variants[1][0]" in str(_raised(task, edit))
        with pytest.raises(ValueError, match="cannot delete the anchor's own users row"):
            task.perturb(api.SampleRequest("a", 1, AT), [[DeleteRows("users", [1])]])


def _raised(task, edit) -> Exception:
    try:
        task.perturb(api.SampleRequest("a", 1, AT), [[], [edit]])
    except ValueError as error:
        return error
    raise AssertionError("not refused")


# A contract whose parts the model output can't build from row masks alone: an
# event field read through a relation, a two-hop aggregate, and values of the
# entity row an edit may change.
PROFILE = api.TableSpec(
    "users",
    "id",
    {"id": api.DType("int64"), "tier": api.DType("string"), "score": api.DType("float64")},
    time_column=api.NON_TEMPORAL,
)
JOINED_VALUES = {
    **VALUES,
    "tier": api.Field("tier"),
    "score": api.Field("score"),
    "boost": api.Derived("add", ("score", "recent_orders")),
    "all_total": api.Aggregate(api.Rows(("orders",)), "sum", "value"),
    "big_orders": api.Compare(
        api.Aggregate(api.Rows(("orders",)), "max", "value"), "greater_than", 5.0
    ),
    "two_hops": api.Aggregate(api.Rows(("orders", "orders", "visits")), "count"),
    "busy": api.Compare(api.Aggregate(RECENT, "count"), "greater_than", 2),
    "most_of_a_kind": api.Aggregate(
        api.GroupBy(api.Rows(("orders",)), ("kind",), {"n": api.Reduce("count")}), "max", "n"
    ),
}


def _joined() -> tuple[api.DataLoaderSpec, dict[str, pa.Table]]:
    contract = _contract()
    schema = replace(
        contract.schema,
        tables=tuple(PROFILE if t.name == "users" else t for t in contract.schema.tables),
    )
    events = dict(contract.sample.events)
    events["orders"] = replace(
        events["orders"],
        fields={**events["orders"].fields, "tier": api.Field("tier", path=("orders",))},
    )
    token = api.Encode("tier", api.Vocabulary(), id_space="tokens")
    inputs = {
        **contract.batch.inputs,
        "profile": api.Input(
            api.EntitySource(),
            api.Fields(
                (
                    *(
                        api.Encode(name, api.Raw())
                        for name in JOINED_VALUES
                        if name not in {"tier", "big_orders", "busy"}
                    ),
                    api.Encode("big_orders", api.Vocabulary()),
                    api.Encode("busy", api.Vocabulary()),
                    token,
                )
            ),
            api.Separate(),
        ),
        "tiers": api.Input(
            api.EventSource(("orders",)),
            api.Fields((token,), row=api.Tokens()),
            api.Nested(fields=api.Padded(), events=api.Padded()),
        ),
    }
    contract = replace(
        contract,
        schema=schema,
        sample=replace(contract.sample, entity_values=JOINED_VALUES, events=events),
        batch=replace(contract.batch, inputs=inputs),
    )
    users = pa.table({"id": [1, 2], "tier": ["gold", "silver"], "score": [0.5, 2.0]})
    return contract, dict(TABLES, users=users)


def _random_edits(generator: random.Random, count: int) -> list[list]:
    orders = TABLES["orders"].to_pylist()
    variants = []
    for index in range(count):
        edits = []
        for _ in range(generator.randint(0, 3)):
            order = generator.choice(orders)["id"]
            choice = generator.randrange(7)
            if choice == 0:
                edits.append(DeleteRows("orders", generator.sample([o["id"] for o in orders], 3)))
            elif choice == 1:
                edits.append(ShiftTime("orders", [order], generator.choice([-40, -15, 15, 60])))
            elif choice == 2:
                edits.append(SetCell("orders", order, "value", float(generator.randint(0, 9))))
            elif choice == 3:
                edits.append(SetCell("users", 1, generator.choice(["tier", "score"]), None))
            elif choice == 4:
                edits.append(SetCell("users", 1, "tier", generator.choice(["gold", "new"])))
            elif choice == 5:
                edits.append(DeleteRows("visits", [100]))
            else:
                row = {"id": 500 + index * 10 + len(edits), "user": 1, "value": 0.0}
                row.update(time=generator.randint(1, 120), kind=generator.choice("wxyz"))
                edits.append(InsertRow("visits", row))
        variants.append(edits)
    return variants


def _joined_server() -> tuple[api.ServingAssembler, dict[str, list[dict]]]:
    """Serving, since `Task.perturb` reads no path that ends at a table without a clock."""
    contract, tables = _joined()
    plan, anchors = _task("in_memory", Path("unused"), contract=contract, tables=tables)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        server = api.ServingAssembler(task.to_artifact())
    return server, {name: table.to_pylist() for name, table in tables.items()}


def test_model_output_equals_inspectable_for_random_edits():
    server, rows = _joined_server()
    variants = _random_edits(random.Random(11), 120)
    for user in (1, 2):
        request = api.SampleRequest("a", user, AT)
        for batch_size in (None, 7):
            options = {"batch_size": batch_size, "provenance": True}
            inspectable = server.perturb(rows, request, variants, **options)
            model = server.perturb(rows, request, variants, output_format="model", **options)
            if True:
                for left, right in zip(inspectable, model, strict=True):
                    assert _same(_inputs(left), _inputs(right))
                    assert left.metadata["edits"].equals(right.metadata["edits"])
                    assert left.metadata["sample_ids"] == right.metadata["sample_ids"]
                    events = [
                        batch.metadata["provenance"].events["history"] for batch in (left, right)
                    ]
                    kept = [
                        item.filter(pa.compute.invert(item["excluded"]))
                        .select(["sample", "table", "key", "time"])
                        .to_pylist()
                        for item in events
                    ]
                    assert kept[0] == kept[1]


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
def test_several_anchors_in_one_call(output_format):
    server, rows = _joined_server()
    generator = random.Random(5)
    items = [
        (api.SampleRequest("first", 1, AT), _random_edits(generator, 6)),
        (api.SampleRequest("second", 2, 40), [[DeleteRows("orders", ["o5"])], []]),
        (api.SampleRequest("third", 1, 45), []),
    ]
    batches = server.perturb_many(rows, items, batch_size=4, output_format=output_format)
    alone = [
        server.perturb(rows, request, variants, output_format=output_format, batch_size=1)
        for request, variants in items
    ]
    ids = [sample for batch in batches for sample in batch.metadata["sample_ids"]]
    assert ids == [f"first:{k}" for k in range(7)] + ["second:0", "second:1", "second:2", "third:0"]
    assert [a for batch in batches for a in batch.metadata["anchors"]] == [0] * 7 + [1] * 3 + [2]
    assert [v for batch in batches for v in batch.metadata["variants"]] == [*range(7), 0, 1, 2, 0]
    expected = [_inputs(batch) for batches in alone for batch in batches]
    flat = [
        {name: value[row : row + 1] for name, value in _inputs(batch).items()}
        for batch in batches
        for row in range(batch.batch_size)
    ]
    for got, want in zip(flat, expected, strict=True):
        for name in (".profile.boost.values", ".profile.two_hops.values", ".history.value.values"):
            assert torch.equal(got[name], want[name]), name
    edits = pa.concat_tables([batch.metadata["edits"] for batch in batches]).to_pylist()
    second = [row for row in edits if row["anchor"] == 1]
    assert [(row["variant"], row["applied"]) for row in second] == [(1, True)]


@pytest.mark.parametrize("keep", ["first", "last"])
@pytest.mark.parametrize("order", ["ascending", "descending"])
def test_model_output_applies_event_limits_to_each_variant(keep, order):
    """With one limited input per event, model output selects each variant's window itself."""
    contract = _contract(keep=keep, order=order)
    history = contract.batch.inputs["history"]
    contract = replace(contract, batch=replace(contract.batch, inputs={"history": history}))
    variants = _random_edits(random.Random(2), 60) + [
        [DeleteRows("orders", ["o4"])],
        [DeleteRows("orders", ["o0"])],
    ]
    plan, anchors = _task("in_memory", Path("unused"), contract=contract)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        server = api.ServingAssembler(task.to_artifact())
    rows = {name: table.to_pylist() for name, table in TABLES.items()}
    variants = [[edit for edit in edits if edit.table != "users"] for edits in variants]
    for user in (2, 1):
        request = api.SampleRequest("a", user, AT)
        (inspectable,) = server.perturb(rows, request, variants)
        (model,) = server.perturb(rows, request, variants, output_format="model")
        assert _same(_inputs(inspectable), _inputs(model))
        assert inspectable.metadata["edits"].equals(model.metadata["edits"])
    # For user 1, a row outside the window the model reads is still in the sample.
    applied = model.metadata["edits"]["applied"].to_pylist()
    outside = "o0" if keep == "last" else "o4"
    assert applied[-1 if outside == "o0" else -2] is True


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
def test_an_edit_outside_the_model_window_is_applied(output_format):
    """Applied unless the whole sample, not only what the batch reads, is unchanged."""
    contract = _contract()
    history = contract.batch.inputs["history"]
    contract = replace(contract, batch=replace(contract.batch, inputs={"history": history}))
    plan, anchors = _task("in_memory", Path("unused"), contract=contract)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        request = api.SampleRequest("a", 1, AT)
        (unedited,) = task.perturb(request, [[]], provenance=True)
        events = unedited.metadata["provenance"].events["history"]
        dropped = events.filter(events["excluded"])["key"].to_pylist()
        assert "o0" in dropped
        variants = [
            [SetCell("orders", "o0", "value", -1.0)],  # in the sample, not in the batch
            [SetCell("orders", "o0", "kind", "a")],  # its own value: nothing changes
        ]
        (batch,) = task.perturb(request, variants, output_format=output_format)
        (other,) = task.perturb(request, variants, output_format="inspectable")
    report = batch.metadata["edits"].to_pylist()
    assert [row["applied"] for row in report] == [True, False]
    assert report[1]["reason"] == "the sample is the same as sample 0"
    assert batch.metadata["edits"].equals(other.metadata["edits"])


def test_several_anchors_read_their_own_rows():
    plan, anchors = _task("in_memory", Path("unused"))
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        items = [
            (api.SampleRequest("a", 1, AT), [[DeleteRows("orders", ["o4"])]]),
            (api.SampleRequest("b", 2, AT), [[DeleteRows("orders", ["o7"])], []]),
        ]
        (batch,) = task.perturb_many(items, output_format="model")
        alone = [task.perturb(request, variants)[0] for request, variants in items]
    values = batch.inputs["history"]["value"]["values"]
    assert torch.equal(
        values, torch.cat([item.inputs["history"]["value"]["values"] for item in alone])
    )
    assert batch.metadata["edits"]["applied"].to_pylist() == [True, True]


def test_several_anchors_are_checked_first():
    plan, anchors = _task("in_memory", Path("unused"))
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        good = (api.SampleRequest("a", 1, AT), [[DeleteRows("orders", ["o1"])]])
        with pytest.raises(ValueError, match=r"anchors\[1\]: variants\[0\]\[0\]: unknown table"):
            task.perturb_many([good, (api.SampleRequest("b", 2, AT), [[DeleteRows("x", [1])]])])
        with pytest.raises(ValueError, match="sample ID 'a:0' is repeated"):
            task.perturb_many([good, good])
        with pytest.raises(TypeError, match=r"anchors\[0\] must be a \(SampleRequest, variants\)"):
            task.perturb_many([api.SampleRequest("a", 1, AT)])
        with pytest.raises(ValueError, match="at least one"):
            task.perturb_many([])


def _edited_orders(edits) -> dict[str, pa.Table]:
    """``TABLES`` with ``edits`` to orders applied in plain Python; an insert is appended."""
    rows = TABLES["orders"].to_pylist()
    for edit in edits:
        if isinstance(edit, DeleteRows):
            rows = [row for row in rows if row["id"] not in edit.keys]
        elif isinstance(edit, InsertRow):
            rows.append(dict(edit.row))
        else:
            rows = [
                dict(row, **{edit.column: edit.value}) if row["id"] == edit.key else row
                for row in rows
            ]
    return dict(TABLES, orders=pa.Table.from_pylist(rows, schema=TABLES["orders"].schema))


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_later_edits_see_a_deleted_row_inserted_again(engine, output_format, tmp_path):
    """Delete, insert the same key, then edit it: equal to preparing the edited rows."""
    replacement = dict(TABLES["orders"].to_pylist()[4], value=99.0)
    replace_row = [DeleteRows("orders", ["o4"]), InsertRow("orders", replacement)]
    variants = [
        replace_row,
        [*replace_row, SetCell("orders", "o4", "value", 123.0)],
        [*replace_row, DeleteRows("orders", ["o4"])],
    ]
    request = api.SampleRequest("a", 1, AT)
    plan, anchors = _task(engine, tmp_path / "full")
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        fitted = task.fitted_state
        (batch,) = task.perturb(request, variants, output_format=output_format)
        built = _variants(task, request, variants, output_format=output_format)
        with pytest.raises(ValueError, match="repeats orders key 'o4'"):
            task.perturb(
                request,
                [[*replace_row, InsertRow("orders", replacement)]],
                output_format=output_format,
            )
    assert batch.metadata["edits"]["applied"].to_pylist() == [True] * 8
    for index, edits in enumerate(variants, start=1):
        plan, _anchors = _task(engine, tmp_path / f"edited-{index}", tables=_edited_orders(edits))
        with plan:
            expected = _expected(plan, fitted, engine, tmp_path / f"edited-{index}", 1)
        assert _same(built[index], _inputs(expected)), edits
    history = [batch.inputs["history"]["value"]["values"][index].tolist() for index in (1, 2, 3)]
    assert history == [[2.0, 3.0, 99.0], [2.0, 3.0, 123.0], [1000.0, 2.0, 3.0]]


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
def test_inserted_keyless_rows_keep_their_own_row_ids(output_format):
    """Deleting an inserted keyless row does not give its row ID to the next insert."""
    keyless = api.DataSchema(
        tables=tuple(
            replace(
                table,
                primary_key=None,
                columns={k: v for k, v in table.columns.items() if k != "id"},
            )
            if table.name == "visits"
            else table
            for table in SCHEMA.tables
        ),
        relations=SCHEMA.relations,
    )
    contract = replace(_contract(), schema=keyless)
    tables = dict(TABLES, visits=TABLES["visits"].drop_columns(["id"]))
    plan, anchors = _task("in_memory", Path("unused"), contract=contract, tables=tables)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        server = api.ServingAssembler(task.to_artifact())
    rows = {name: table.to_pylist() for name, table in tables.items()}

    def visit(time, value):
        return InsertRow("visits", {"user": 1, "time": time, "value": value, "kind": "w"})

    # The three stored visits are rows 0..2, so the inserts are rows 3, 4 and 5.
    edits = [visit(91, 7.0), visit(92, 8.0), DeleteRows("visits", [3]), visit(93, 9.0)]
    request = api.SampleRequest("a", 1, AT)
    (_reference, batch) = server.perturb(
        rows, request, [edits], batch_size=1, output_format=output_format
    )
    assert batch.inputs["history"]["value"]["values"][0].tolist() == [4.0, 8.0, 9.0]


# A user reads its account and its own txns; txns also carry an account.
LINK_TS = api.DType("timestamp", unit="s", timezone="UTC")
LINKED = api.DataSchema(
    tables=(
        api.TableSpec(
            "users",
            "id",
            {"id": api.DType("int64"), "account": api.DType("int64")},
            time_column=api.NON_TEMPORAL,
        ),
        api.TableSpec(
            "accounts",
            "id",
            {"id": api.DType("int64"), "time": LINK_TS, "amount": api.DType("float64")},
            time_column="time",
        ),
        api.TableSpec(
            "txns",
            "id",
            {
                "id": api.DType("string"),
                "user": api.DType("int64"),
                "account": api.DType("int64"),
                "time": LINK_TS,
                "value": api.DType("float64"),
            },
            time_column="time",
        ),
    ),
    relations=(
        api.RelationSpec("account", "users", "account", "accounts", "id"),
        api.RelationSpec("txns", "users", "id", "txns", "user"),
    ),
)
LINKED_TABLES = {
    "users": pa.table({"id": [1, 2], "account": [10, 20]}),
    "accounts": pa.table(
        {
            "id": [10, 20, 30],
            "time": pa.array([10, 20, 200], type=pa.timestamp("s", tz="UTC")),
            "amount": [1.0, 99.0, 7.0],
        }
    ),
    "txns": pa.table(
        {
            "id": ["t1", "t2", "t3"],
            "user": [1, 2, 2],
            "account": [10, 20, 20],
            "time": pa.array([30, 40, 50], type=pa.timestamp("s", tz="UTC")),
            "value": [1.0, 2.0, 3.0],
        }
    ),
}


def _linked_contract(schema=LINKED, **paths) -> api.DataLoaderSpec:
    paths = {"account": ("account", "amount"), "txns": ("txns", "value"), **paths}
    events = {
        name: api.EventSpec(api.Rows(tuple(path)), {field: api.Field(field)})
        for name, (*path, field) in paths.items()
    }
    inputs = {
        name: api.Input(
            api.EventSource((name,)), api.Fields((api.Encode(field, api.Raw()),)), api.Padded()
        )
        for name, (*_path, field) in paths.items()
    }
    sample = api.SampleSpec(api.EntitySpec("users"), events=events)
    return api.DataLoaderSpec(schema, sample, api.BatchSpec(inputs=inputs))


def _linked_plan(engine: str, tables: dict[str, pa.Table], path: Path, contract=None):
    if engine == "in_memory":
        rows = {name: api.InMemoryRows(table.to_pylist()) for name, table in tables.items()}
        anchors = api.AnchorTable(api.InMemoryRows([{"id": 1, "at": AT}]), "id", "at")
        bound = api.InMemoryEngine()
        dataset = api.Dataset(rows)
    else:
        pytest.importorskip("diskgraph")
        path.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            pq.write_table(table, path / f"{name}.parquet")
        pq.write_table(pa.table({"id": [1], "at": [AT]}), path / "anchors.parquet")
        anchors = api.AnchorTable(api.Parquet(str(path / "anchors.parquet")), "id", "at")
        bound = api.DiskGraphEngine(num_threads=1, num_shards=1)
        dataset = api.Dataset({name: api.Parquet(str(path / f"{name}.parquet")) for name in tables})
    return api.prepare(contract or _linked_contract(), dataset, bound), anchors


def _linked_apply(edits) -> dict[str, pa.Table]:
    """``LINKED_TABLES`` with ``edits`` applied in plain Python; an insert is appended."""
    rows = {name: table.to_pylist() for name, table in LINKED_TABLES.items()}
    for edit in edits:
        if isinstance(edit, InsertRow):
            row = dict(edit.row)
            if "time" in row:
                row["time"] = dt.datetime.fromtimestamp(row["time"], dt.UTC)
            rows[edit.table].append(row)
        else:
            rows[edit.table] = [
                dict(row, **{edit.column: edit.value}) if row["id"] == edit.key else row
                for row in rows[edit.table]
            ]
    return {
        name: pa.Table.from_pylist(items, schema=LINKED_TABLES[name].schema)
        for name, items in rows.items()
    }


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_an_edited_foreign_key_reads_what_the_new_key_reaches(engine, output_format, tmp_path):
    """Each variant equals preparing the edited rows, though no path reached the new rows."""
    account_40 = InsertRow("accounts", {"id": 40, "time": 5, "amount": 4.0})
    variants = [
        [SetCell("users", 1, "account", 20)],
        [SetCell("users", 1, "account", 30)],  # account 30 is after the as-of time
        [account_40],  # not linked: no change
        [account_40, SetCell("users", 1, "account", 40)],
        [SetCell("txns", "t2", "user", 1)],  # another user's txn
        [
            SetCell("users", 1, "account", 20),
            SetCell("txns", "t3", "user", 1),
            SetCell("txns", "t3", "value", 33.0),
        ],
        [InsertRow("txns", {"id": "t9", "user": 1, "time": 70, "value": 9.0})],
    ]
    request = api.SampleRequest("a", 1, AT)
    plan, anchors = _linked_plan(engine, LINKED_TABLES, tmp_path / "base")
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        fitted = task.fitted_state
        (batch,) = task.perturb(request, variants, output_format=output_format)
        built = _variants(task, request, variants, output_format=output_format)
        # Keys of rows the anchor does not read are still taken.
        for table, row in [("accounts", {"id": 20, "time": 5}), ("txns", {"id": "t2", "time": 5})]:
            with pytest.raises(ValueError, match=f"repeats {table} key {row['id']!r}"):
                task.perturb(request, [[InsertRow(table, row)]], output_format=output_format)
    applied = batch.metadata["edits"]["applied"].to_pylist()
    assert applied == [True, True, False, True, True, True, True, True, True, True]
    amounts = batch.inputs["account"]["amount"]["values"]
    assert [amounts[index].tolist() for index in (1, 4, 6)] == [[99.0], [4.0], [99.0]]
    assert batch.inputs["account"]["valid"][2].tolist() == [False]
    values = batch.inputs["txns"]["value"]["values"]
    assert [values[index].tolist() for index in (5, 6)] == [[1.0, 2.0], [1.0, 33.0]]
    for index, edits in enumerate(variants, start=1):
        path = tmp_path / f"edited-{index}"
        plan, anchors = _linked_plan(engine, _linked_apply(edits), path)
        with plan, plan.materialize(anchors, fitted=fitted, inference=True) as task:
            (expected,) = task.batches(batch_size=1)
        assert _same(built[index], _inputs(expected)), edits


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
def test_links_task_perturb_cannot_fetch_are_refused(output_format):
    """A link found by a non-key column, and a path of several relations, are refused."""
    by_account = api.RelationSpec("by_account", "users", "account", "txns", "account")
    schema = replace(LINKED, relations=(*LINKED.relations, by_account))
    contracts = {
        "cannot find the txns rows whose account is 20": _linked_contract(
            schema, shared=("by_account", "value")
        ),
        r"relation paths of one relation, not \['txns', 'txns', 'account'\]": _linked_contract(
            two_hops=("txns", "txns", "account", "amount")
        ),
    }
    for message, contract in contracts.items():
        plan, anchors = _linked_plan("in_memory", LINKED_TABLES, Path("unused"), contract)
        with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            server = api.ServingAssembler(task.to_artifact())
            edits = [[SetCell("users", 1, "account", 20)]]
            request = api.SampleRequest("a", 1, AT)
            with pytest.raises(ValueError, match=message):
                task.perturb(request, edits, output_format=output_format)
        rows = {name: table.to_pylist() for name, table in LINKED_TABLES.items()}
        server.perturb(rows, request, edits, output_format=output_format)  # serving has the rows
