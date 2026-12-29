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


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_an_edited_foreign_key_reads_what_the_new_key_reaches(engine, tmp_path):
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
        (batch,) = task.perturb(request, variants)
        built = _variants(task, request, variants)
        # Keys of rows the anchor does not read are still taken.
        for table, row in [("accounts", {"id": 20, "time": 5}), ("txns", {"id": "t2", "time": 5})]:
            with pytest.raises(ValueError, match=f"repeats {table} key {row['id']!r}"):
                task.perturb(request, [[InsertRow(table, row)]])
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


def test_the_request_key_is_normalized_as_its_column_declares(tmp_path):
    """Users keyed by a whole-second timestamp: ticks, or an instant that rounds to the
    stored key, name user 1 as native lookup does, and the edited account is read.

    In memory only: DiskGraph refuses a timestamp primary key when it builds its index.
    """
    engine = "in_memory"
    schema = replace(
        LINKED,
        tables=tuple(
            replace(table, columns={**table.columns, "id": LINK_TS})
            if table.name == "users"
            else replace(table, columns={**table.columns, "user": LINK_TS})
            if table.name == "txns"
            else table
            for table in LINKED.tables
        ),
    )
    contract = _linked_contract(schema)
    seconds = LINK_TS.to_arrow()
    tables = dict(
        LINKED_TABLES,
        users=LINKED_TABLES["users"].set_column(0, "id", pa.array([1, 2], seconds)),
        txns=LINKED_TABLES["txns"].set_column(1, "user", pa.array([1, 2, 2], seconds)),
    )
    keys = [1, dt.datetime.fromtimestamp(1, dt.UTC), dt.datetime.fromtimestamp(0.5, dt.UTC)]
    edits = [[SetCell("users", 1, "account", 20)]]
    plan, anchors = _linked_plan(engine, tables, tmp_path / "base", contract)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        fitted = task.fitted_state
        requests = [api.SampleRequest("a", key, AT) for key in keys]
        native = [_inputs(next(task.request_batches([item], batch_size=1))) for item in requests]
        built = [_variants(task, item, edits) for item in requests]
        server = api.ServingAssembler(task.to_artifact())
    rows = {name: table.to_pylist() for name, table in tables.items()}
    served = [_inputs(batch) for batch in server.perturb(rows, requests[0], edits, batch_size=1)]
    # Reference: user 1's account set to 20 in the source, prepared afresh.
    users = [dict(row, account=20) if row["account"] == 10 else row for row in rows["users"]]
    edited = dict(tables, users=pa.Table.from_pylist(users, schema=tables["users"].schema))
    plan, anchors = _linked_plan(engine, edited, tmp_path / "edited", contract)
    with plan, plan.materialize(anchors, fitted=fitted, inference=True) as reference:
        (expected,) = reference.batches(batch_size=1)
    expected = _inputs(expected)
    assert expected[".account.amount.values"].tolist() == [[99.0]]
    assert _same(served[1], expected)
    for unedited, (sample_0, sample_1) in zip(native, built, strict=True):
        assert _same(sample_0, unedited) and not _same(sample_0, expected)
        assert _same(sample_1, expected)


def test_links_task_perturb_cannot_fetch_are_refused():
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
                task.perturb(request, edits)
        rows = {name: table.to_pylist() for name, table in LINKED_TABLES.items()}
        server.perturb(rows, request, edits)  # serving has the rows


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_no_edit_brings_in_a_row_dated_after_the_as_of_time(engine, tmp_path):
    """Serving given every stored row, and the task, never move a later row into the past."""
    request = api.SampleRequest("a", 1, 30)
    variants = [
        [ShiftTime("orders", ["o4"], -25)],  # 50 -> 25
        [SetCell("orders", "o4", "time", 25)],
        [SetCell("orders", "o3", "value", 9.0), ShiftTime("orders", ["o3"], -20)],  # 40 -> 20
    ]
    plan, anchors = _task(engine, tmp_path)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        # Fresh inference over the stored rows: o3 and o4 are after 30, so no variant differs.
        reference = _inputs(_expected(plan, task.fitted_state, engine, tmp_path, 1, at=30))
        server = api.ServingAssembler(task.to_artifact())
        (task_batch,) = task.perturb(request, variants)
        task_built = _variants(task, request, variants)
    rows = {name: table.to_pylist() for name, table in TABLES.items()}
    (serving_batch,) = server.perturb(rows, request, variants)
    serving_built = [
        _inputs(item) for item in server.perturb(rows, request, variants, batch_size=1)
    ]
    for built in (task_built, serving_built):
        assert all(_same(sample, reference) for sample in built)
    for batch in (task_batch, serving_batch):
        edits = batch.metadata["edits"].to_pylist()
        assert [row["applied"] for row in edits] == [False] * 4
        assert all("no row the anchor reads has key" in row["reason"] for row in edits)


def _recorded_txns():
    """LINKED, with txns clocked by ``recorded`` but read by ``time``."""
    schema = replace(
        LINKED,
        tables=tuple(
            replace(table, columns={**table.columns, "recorded": LINK_TS}, time_column="recorded")
            if table.name == "txns"
            else table
            for table in LINKED.tables
        ),
    )
    recorded = pa.array([200, 40, 50], type=LINK_TS.to_arrow())
    tables = dict(LINKED_TABLES, txns=LINKED_TABLES["txns"].append_column("recorded", recorded))
    contract = _linked_contract(schema)
    events = dict(contract.sample.events)
    by_time = api.Rows(("txns",), time=api.TimeWindow("time", None, 0))
    events["txns"] = replace(events["txns"], rows=by_time)
    return replace(contract, sample=replace(contract.sample, events=events)), tables


def _seconds(column, value):
    """A time column's integer seconds as a datetime, for building an Arrow table."""
    if column in ("time", "recorded") and isinstance(value, int):
        return dt.datetime.fromtimestamp(value, dt.UTC)
    return value


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_rows_are_dated_by_the_clock_the_sample_reads_them_by(engine, tmp_path):
    """t1 is recorded at 200, after the as-of time, but the sample reads txns by ``time`` (30)."""
    contract, tables = _recorded_txns()
    variants = [
        [SetCell("txns", "t1", "value", 9.0)],
        [ShiftTime("txns", ["t1"], -150)],  # moves ``recorded``, which no read uses
        [SetCell("txns", "t1", "time", 150)],  # read after the as-of time: dropped
        [InsertRow("txns", {"id": "t9", "user": 1, "time": 60, "recorded": 300, "value": 7.0})],
    ]
    request = api.SampleRequest("a", 1, AT)
    plan, anchors = _linked_plan(engine, tables, tmp_path / "base", contract=contract)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        fitted = task.fitted_state
        (batch,) = task.perturb(request, variants)
        built = _variants(task, request, variants)
        server = api.ServingAssembler(task.to_artifact())
        edits = batch.metadata["edits"].to_pylist()
        assert [row["applied"] for row in edits] == [True, False, True, True]
        assert edits[1]["reason"] == "the sample is the same as sample 0"
        assert edits[2]["reason"] == "moved after the as-of time, so dropped: 't1'"
        values = batch.inputs["txns"]["value"]["values"]
        assert values[1].tolist()[:1] == [9.0] and values[4].tolist() == [1.0, 7.0]
        with pytest.raises(ValueError, match="txns.time is a clock the sample reads"):
            task.perturb(request, [[SetCell("txns", "t1", "time", None)]])
    rows = {name: table.to_pylist() for name, table in tables.items()}
    served = [_inputs(item) for item in server.perturb(rows, request, variants, batch_size=1)]
    for index, edits in enumerate(variants, start=1):
        # The edits applied to the stored rows in plain Python, then prepared afresh.
        txns = tables["txns"].to_pylist()
        for edit in edits:
            if isinstance(edit, InsertRow):
                txns.append({name: _seconds(name, value) for name, value in edit.row.items()})
            elif isinstance(edit, ShiftTime):
                txns[0]["recorded"] += dt.timedelta(seconds=edit.seconds)
            else:
                txns[0][edit.column] = _seconds(edit.column, edit.value)
        edited = dict(tables, txns=pa.Table.from_pylist(txns, schema=tables["txns"].schema))
        path = tmp_path / f"edited-{index}"
        plan, anchors = _linked_plan(engine, edited, path, contract=contract)
        with plan, plan.materialize(anchors, fitted=fitted, inference=True) as task:
            (expected,) = task.batches(batch_size=1)
        assert _same(built[index], _inputs(expected)), edits
        assert _same(served[index], _inputs(expected)), edits


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_a_row_after_the_as_of_time_keeps_its_key(engine, tmp_path):
    """o4 is at 50, after 30: inserting another o4 repeats its key unless o4 is deleted first."""
    request = api.SampleRequest("a", 1, 30)
    replacement = dict(TABLES["orders"].to_pylist()[4], time=_seconds("time", 25), value=99.0)
    insert = [InsertRow("orders", replacement)]
    variants = [[DeleteRows("orders", ["o4"]), *insert]]
    plan, anchors = _task(engine, tmp_path / "full")
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        fitted = task.fitted_state
        server = api.ServingAssembler(task.to_artifact())
        with pytest.raises(ValueError, match="repeats orders key 'o4'"):
            task.perturb(request, [insert])
        built = _variants(task, request, variants)
    rows = {name: table.to_pylist() for name, table in TABLES.items()}
    with pytest.raises(ValueError, match="repeats orders key 'o4'"):
        server.perturb(rows, request, [insert])
    served = [_inputs(item) for item in server.perturb(rows, request, variants, batch_size=1)]
    # The stored orders with o4 replaced, prepared afresh.
    plan, _anchors = _task(engine, tmp_path / "edited", tables=_edited_orders(variants[0]))
    with plan:
        expected = _inputs(_expected(plan, fitted, engine, tmp_path / "edited", 1, at=30))
    assert _same(built[1], expected) and _same(served[1], expected)
    assert not _same(built[0], expected)


def _keyless_visits():
    """The provenance fixture with ``visits`` keyless: the contract and its tables."""
    schema = replace(
        SCHEMA,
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
    )
    return replace(_contract(), schema=schema), dict(
        TABLES, visits=TABLES["visits"].drop_columns(["id"])
    )


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_a_named_keyless_row_the_anchor_does_not_read_is_fetched(engine, tmp_path):
    """Moving user 2's visit to user 1 by its row ID equals preparing the moved visit."""
    contract, tables = _keyless_visits()
    request = api.SampleRequest("a", 1, AT)
    plan, anchors = _task(engine, tmp_path / "base", contract=contract, tables=tables)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        fitted = task.fitted_state
        (other,) = task.request_batches([api.SampleRequest("b", 2, AT)], provenance=True)
        events = other.metadata["provenance"].events["history"].to_pylist()
        (visit,) = [
            int(row["key"]) for row in events if row["table"] == "visits" and row["time"] == 60
        ]
        stored = task._assembler._source.source_rows("visits", pa.array([visit]))
        assert stored["value"].to_pylist() == [1002.0]
        variants = [[SetCell("visits", visit, "user", 1)], [DeleteRows("visits", [99])]]
        (batch,) = task.perturb(request, variants)
        built = _variants(task, request, variants)
    edits = batch.metadata["edits"].to_pylist()
    assert [row["applied"] for row in edits] == [True, False]
    assert edits[1]["reason"] == "no row the anchor reads has key 99"
    # The stored visits with that one (value 1002) moved to user 1, prepared afresh.
    visits = [
        dict(row, user=1) if row["value"] == 1002.0 else row for row in tables["visits"].to_pylist()
    ]
    edited = dict(tables, visits=pa.Table.from_pylist(visits, schema=tables["visits"].schema))
    plan, _anchors = _task(engine, tmp_path / "edited", contract=contract, tables=edited)
    with plan:
        expected = _inputs(_expected(plan, fitted, engine, tmp_path / "edited", 1))
    assert _same(built[1], expected)
    assert not _same(built[0], expected)
    assert _same(built[2], built[0])


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_inserted_keyless_rows_take_ids_past_every_stored_row(engine, tmp_path):
    """The task fetches only user 1's visit (row 0), yet inserts take rows 3, 4 and 5."""
    contract, tables = _keyless_visits()
    request = api.SampleRequest("a", 1, AT)

    def visit(time, value):
        return InsertRow("visits", {"user": 1, "time": time, "value": value, "kind": "w"})

    def visit_ids(batch, sample):
        events = batch.metadata["provenance"].events["history"].to_pylist()
        return {
            (row["key"], row["time"])
            for row in events
            if row["sample"] == sample and row["table"] == "visits" and not row["excluded"]
        }

    edits = [visit(91, 7.0), visit(92, 8.0), DeleteRows("visits", [3]), visit(93, 9.0)]
    plan, anchors = _task(engine, tmp_path / "base", contract=contract, tables=tables)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        fitted = task.fitted_state
        built = _variants(task, request, [edits])
        (batch,) = task.perturb(request, [edits], provenance=True)
        # Row 2 is user 2's: fetching it for another variant changes no insert's ID.
        (alone,) = task.perturb(request, [[visit(91, 7.0)]], provenance=True)
        (together,) = task.perturb(
            request, [[visit(91, 7.0)], [SetCell("visits", 2, "value", 17.0)]], provenance=True
        )
        server = api.ServingAssembler(task.to_artifact())
    assert batch.metadata["edits"]["applied"].to_pylist() == [True] * 4
    assert visit_ids(batch, 1) >= {("4", 92), ("5", 93)}
    assert ("3", 91) in visit_ids(alone, 1) and ("3", 91) in visit_ids(together, 1)
    # Reference: every stored visit given to serving, and a fresh preparation of the
    # source with rows 3 and 4 appended, row 3 removed and row 5 appended.
    rows = {name: table.to_pylist() for name, table in tables.items()}
    (_unedited, served) = server.perturb(rows, request, [edits], batch_size=1)
    edited = [*rows["visits"], dict(edits[1].row), dict(edits[3].row)]
    edited = dict(tables, visits=pa.Table.from_pylist(edited, schema=tables["visits"].schema))
    plan, _anchors = _task(engine, tmp_path / "edited", contract=contract, tables=edited)
    with plan:
        expected = _inputs(_expected(plan, fitted, engine, tmp_path / "edited", 1))
    assert _same(built[1], expected) and _same(_inputs(served), expected)
    assert batch.inputs["history"]["value"]["values"][1].tolist() == [4.0, 8.0, 9.0]


def test_subsecond_clocks_are_refused_by_name(tmp_path):
    """DiskGraph keeps nanoseconds, the in-memory builder behind every variant does not."""
    ns = api.DType("timestamp", unit="ns", timezone="UTC")
    schema = replace(
        LINKED,
        tables=tuple(
            replace(table, columns={**table.columns, "time": ns}) if table.name == "txns" else table
            for table in LINKED.tables
        ),
    )
    times = pa.array([30_000_000_001, 40_000_000_001, 50_000_000_001], type=ns.to_arrow())
    tables = dict(LINKED_TABLES, txns=LINKED_TABLES["txns"].set_column(3, "time", times))
    request = api.SampleRequest("a", 1, AT)
    plan, anchors = _linked_plan("diskgraph", tables, tmp_path, contract=_linked_contract(schema))
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        (batch,) = task.request_batches([request], batch_size=1)
        assert batch.inputs["txns"]["value"]["values"].tolist() == [[1.0]]
        message = "does not support subsecond timestamps yet: txns.time is declared in 'ns' ticks"
        with pytest.raises(ValueError, match=message) as raised:
            task.perturb(request, [])
    assert "DiskGraphEngine" not in str(raised.value)
