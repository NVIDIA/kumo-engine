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
            (batch,) = task.perturb(request, [[]])
            assert batch.batch_size == 2
            assert batch.metadata["variants"] == [0, 1]
            assert batch.metadata["edits"].num_rows == 0
            built = _variants(task, request, [[]])
            assert _same(built[0], _inputs(expected))
            assert _same(built[1], _inputs(expected))


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
@pytest.mark.parametrize("table,key", [("orders", "o4"), ("orders", "o2"), ("visits", 100)])
def test_deleting_a_row_equals_preparing_without_it(engine, table, key, tmp_path):
    """The variant equals a task over the stored data minus that row, with the same fitted state."""
    request = api.SampleRequest("a", 1, AT)
    plan, anchors = _task(engine, tmp_path / "full")
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        fitted = task.fitted_state
        (batch,) = task.perturb(request, [[DeleteRows(table, [key])]])
        built = _variants(task, request, [[DeleteRows(table, [key])]])
    edited = dict(TABLES)
    rows = TABLES[table]
    edited[table] = rows.filter(pa.array([value != key for value in rows["id"].to_pylist()]))
    plan, anchors = _task(engine, tmp_path / "edited", tables=edited)
    with plan:
        expected = _expected(plan, fitted, engine, tmp_path, 1)
    assert _same(built[1], _inputs(expected))
    assert not _same(built[0], _inputs(expected))
    assert batch.metadata["edits"]["applied"].to_pylist() == [True]


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_deleting_the_newest_event_refills_the_window(engine, tmp_path):
    plan, anchors = _task(engine, tmp_path)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        request = api.SampleRequest("a", 1, AT)
        (batch,) = task.perturb(request, [[DeleteRows("orders", ["o4"])]], provenance=True)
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


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_aggregates_match_a_plain_recount_for_random_edits(engine, tmp_path):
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
        (batch,) = task.perturb(api.SampleRequest("a", 1, AT), variants)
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


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_edits_never_reach_past_the_as_of_time(engine, tmp_path):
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
        (batch,) = task.perturb(request, variants)
        built = _variants(task, request, variants)
    edits = batch.metadata["edits"].to_pylist()
    assert [row["applied"] for row in edits] == [False, False, True, False]
    assert "no row the anchor reads" in edits[0]["reason"]
    assert "no row the anchor reads" in edits[1]["reason"]
    assert "dropped: 'o1'" in edits[2]["reason"]
    assert edits[3]["reason"] == "dated after the as-of time; not added"
    for sample in (1, 2, 4):
        assert _same(built[sample], _inputs(reference))
    assert not _same(built[3], _inputs(reference))


def test_an_edit_that_changes_nothing_is_reported():
    plan, anchors = _task("in_memory", Path("unused"))
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        # o0 is read by "nested", so set its value to itself: the sample does not change.
        (batch,) = task.perturb(
            api.SampleRequest("a", 1, AT), [[SetCell("orders", "o0", "kind", "a")]]
        )
    (row,) = batch.metadata["edits"].to_pylist()
    assert row["applied"] is False
    assert row["reason"] == "the sample is the same as sample 0"


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_keyless_rows_are_addressed_by_their_provenance_row_id(engine, tmp_path):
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
        (batch,) = task.perturb(request, [[DeleteRows("visits", [visit])]], provenance=True)
    assert batch.metadata["edits"]["applied"].to_pylist() == [True]
    events = batch.metadata["provenance"].events["history"].to_pylist()

    # The history mixes string and integer keys, so provenance lists them as text.
    def visits(sample):
        return {
            row["key"] for row in events if row["sample"] == sample and row["table"] == "visits"
        }

    assert str(visit) in visits(0)
    assert str(visit) not in visits(1)


def test_serving_perturb_matches_task_perturb():
    plan, anchors = _task("in_memory", Path("unused"))
    variants = [[DeleteRows("orders", ["o3"])], [ShiftTime("visits", [100], "-1m")]]
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        request = api.SampleRequest("a", 1, AT)
        (expected,) = task.perturb(request, variants)
        expected_inputs = _variants(task, request, variants)
        server = api.ServingAssembler(task.to_artifact())
    rows = {
        name: [row for row in table.to_pylist() if row.get("user", row["id"]) == 1]
        for name, table in TABLES.items()
    }
    (batch,) = server.perturb(rows, request, variants)
    built = [_inputs(item) for item in server.perturb(rows, request, variants, batch_size=1)]
    assert all(_same(left, right) for left, right in zip(built, expected_inputs, strict=True))
    assert batch.metadata["edits"].equals(expected.metadata["edits"])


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


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_later_edits_see_a_deleted_row_inserted_again(engine, tmp_path):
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
        (batch,) = task.perturb(request, variants)
        built = _variants(task, request, variants)
        with pytest.raises(ValueError, match="repeats orders key 'o4'"):
            task.perturb(request, [[*replace_row, InsertRow("orders", replacement)]])
    assert batch.metadata["edits"]["applied"].to_pylist() == [True] * 8
    for index, edits in enumerate(variants, start=1):
        plan, _anchors = _task(engine, tmp_path / f"edited-{index}", tables=_edited_orders(edits))
        with plan:
            expected = _expected(plan, fitted, engine, tmp_path / f"edited-{index}", 1)
        assert _same(built[index], _inputs(expected)), edits
    history = [batch.inputs["history"]["value"]["values"][index].tolist() for index in (1, 2, 3)]
    assert history == [[2.0, 3.0, 99.0], [2.0, 3.0, 123.0], [1000.0, 2.0, 3.0]]


def test_inserted_keyless_rows_keep_their_own_row_ids():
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
    (_reference, batch) = server.perturb(rows, api.SampleRequest("a", 1, AT), [edits], batch_size=1)
    assert batch.inputs["history"]["value"]["values"][0].tolist() == [4.0, 8.0, 9.0]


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
