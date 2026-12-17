# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explanation units: declared on the contract, resolved per request, removed as one edit."""

from __future__ import annotations

import datetime as dt
import json
import random
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kumo.pytorch import api, datasets
from tests.test_perturb import _expected, _inputs, _same, _task, _variants, _with_values
from tests.test_provenance import AT, TABLES

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
UTC = dt.UTC
UNITS = {
    "kind": api.Unit("orders", group_by="kind"),
    "day": api.Unit("orders", bucket="day"),
    "order": api.Unit("orders", each_row=True, within="kind"),
    "visits": api.Unit("visits"),
}


def _history_only(units=UNITS) -> api.DataLoaderSpec:
    """Only the ``history`` input, which keeps the newest 3 events of each user."""
    contract = _with_values()
    inputs = {"history": contract.batch.inputs["history"]}
    batch = replace(contract.batch, inputs=inputs, id_spaces={}, field_names={})
    return replace(contract, batch=batch, units=units)


# -- declaration -------------------------------------------------------------------


def test_units_round_trip_and_leave_the_training_fingerprints_alone():
    plain = _with_values()
    declared = replace(plain, units=UNITS)
    assert "units" not in plain.to_dict()
    assert declared.fingerprint == plain.fingerprint
    assert declared.input_fingerprint == plain.input_fingerprint
    restored = api.DataLoaderSpec.from_json(declared.to_json())
    assert restored.units == UNITS
    assert restored.units_fingerprint == declared.units_fingerprint
    reordered = replace(plain, units=dict(reversed(list(UNITS.items()))))
    assert reordered.units_fingerprint == declared.units_fingerprint
    changed = replace(plain, units={**UNITS, "kind": api.Unit("orders", group_by="value")})
    assert changed.units_fingerprint != declared.units_fingerprint
    assert (
        plain.units_fingerprint
        == api.DataLoaderSpec.from_json(
            replace(plain, units=api.default_units(plain)).to_json()
        ).units_fingerprint
    )
    assert "unit kind: orders by kind" in declared.explain()
    assert "unit order: orders each row, within kind" in declared.explain()


@pytest.mark.parametrize("name", ["pragma-fraud", "churn", "hm-recommendation"])
def test_saved_example_contracts_serialize_byte_for_byte(name):
    text = (EXAMPLES / name / "contract.json").read_text()
    contract = api.DataLoaderSpec.from_json(text)
    assert contract.units == {}
    assert contract.to_json() + "\n" == text
    payload = json.dumps(json.loads(text), sort_keys=True, allow_nan=False).encode()
    import hashlib

    assert contract.fingerprint == "sha256:" + hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize(
    "arguments,message",
    [
        ({"group_by": "kind", "bucket": "day"}, "set at most one"),
        ({"bucket": "fortnight"}, "must be one of hour, day, week, month"),
        ({"column": "kind", "within": "x"}, "cannot be within"),
        ({"group_by": ""}, "non-empty string"),
    ],
)
def test_unit_declarations_are_checked_when_built(arguments, message):
    with pytest.raises(ValueError, match=message):
        api.Unit("orders", **arguments)


@pytest.mark.parametrize(
    "unit,message",
    [
        (api.Unit("nope"), "unknown table 'nope'"),
        (api.Unit("orders", group_by="colour"), "'orders' has no column 'colour'"),
        (api.Unit("users", bucket="day"), "no clock to bucket"),
        (api.Unit("users", each_row=True), "is the sample's entity table"),
        (api.Unit("orders", column="time"), "is the table's key or clock"),
        (api.Unit("orders", group_by="kind", within="nope"), "no unit 'nope'"),
        (api.Unit("orders", group_by="kind", within="visits"), "is not on table 'orders'"),
    ],
)
def test_unit_declarations_are_checked_against_the_contract(unit, message):
    contract = replace(_with_values(), units={**UNITS, "bad": unit})
    with pytest.raises(api.ValidationError, match=message) as raised:
        contract.validate()
    assert "units.bad" in str(raised.value)
    plan, anchors = _task("in_memory", Path("unused"))
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        with pytest.raises(api.ValidationError, match=message):
            task.units(api.SampleRequest("a", 1, AT), units={**UNITS, "bad": unit})


def test_cyclic_units_are_refused():
    units = {
        "a": api.Unit("orders", group_by="kind", within="b"),
        "b": api.Unit("orders", bucket="day", within="a"),
    }
    with pytest.raises(api.ValidationError, match="cycle"):
        replace(_with_values(), units=units).validate()


def test_default_units():
    assert api.default_units(_with_values()) == {
        "orders": api.Unit("orders"),
        "orders.row": api.Unit("orders", each_row=True, within="orders"),
        "visits": api.Unit("visits"),
        "visits.row": api.Unit("visits", each_row=True, within="visits"),
    }
    fraud = api.DataLoaderSpec.from_json((EXAMPLES / "pragma-fraud" / "contract.json").read_text())
    assert sorted(api.default_units(fraud)) == [
        "transactions",
        "transactions.row",
        "users.birth_year",
        "users.country",
        "users.home_currency",
        "users.risk_segment",
    ]


# -- resolution --------------------------------------------------------------------


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_units_group_the_rows_the_request_may_read(engine, tmp_path):
    plan, anchors = _task(engine, tmp_path, contract=_history_only())
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        units = task.units(api.SampleRequest("a", 1, AT))
    assert units.fingerprint == _history_only().units_fingerprint
    summary = units.to_arrow().select(["unit", "label", "parent", "rows", "in_input", "truncated"])
    # User 1 reads o0..o4 (times 10..50) and visit 100 (22); history keeps the newest 3.
    assert summary.to_pylist() == [
        {**row, "parent": parent}
        for row, parent in zip(
            [
                {
                    "unit": "day",
                    "label": "1970-01-01T00:00:00+00:00",
                    "rows": 5,
                    "in_input": 3,
                    "truncated": 2,
                },
                {"unit": "kind", "label": "a", "rows": 2, "in_input": 1, "truncated": 1},
                {"unit": "kind", "label": "b", "rows": 2, "in_input": 1, "truncated": 1},
                {"unit": "kind", "label": "c", "rows": 1, "in_input": 1, "truncated": 0},
                {"unit": "order", "label": "o0", "rows": 1, "in_input": 0, "truncated": 1},
                {"unit": "order", "label": "o2", "rows": 1, "in_input": 1, "truncated": 0},
                {"unit": "order", "label": "o1", "rows": 1, "in_input": 0, "truncated": 1},
                {"unit": "order", "label": "o4", "rows": 1, "in_input": 1, "truncated": 0},
                {"unit": "order", "label": "o3", "rows": 1, "in_input": 1, "truncated": 0},
                {"unit": "visits", "label": "visits", "rows": 1, "in_input": 0, "truncated": 1},
            ],
            [None, None, None, None, 1, 1, 2, 2, 3, None],
            strict=True,
        )
    ]
    (kind_a,) = units.find("kind", "a")
    assert (kind_a.keys, kind_a.in_input, kind_a.truncated) == (("o0", "o2"), ("o2",), ("o0",))
    assert kind_a.edits() == (api.DeleteRows("orders", ("o0", "o2")),)
    assert units[kind_a.parent if kind_a.parent is not None else 1] is kind_a
    assert [item.path for item in units.of("order")][:2] == [("a", "o0"), ("a", "o2")]
    assert units.find("day", "1970-01-01T00:00:00+00:00") == units.find(
        "day", dt.datetime(1970, 1, 1, tzinfo=UTC)
    )


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_removing_a_unit_equals_deleting_its_rows_from_the_source(engine, tmp_path):
    """One RemoveUnit equals DeleteRows of its keys, and a task over the data without them."""
    request = api.SampleRequest("a", 1, AT)
    contract = _history_only()
    plan, anchors = _task(engine, tmp_path / "full", contract=contract)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        fitted = task.fitted_state
        variants = [[api.RemoveUnit("kind", "b")], [api.DeleteRows("orders", ["o1", "o4"])]]
        (batch,) = task.perturb(request, variants, provenance=True)
        built = _variants(task, request, variants)
    assert batch.metadata["edits"].select(["kind", "table", "applied"]).to_pylist() == [
        {"kind": "RemoveUnit", "table": "orders", "applied": True},
        {"kind": "DeleteRows", "table": "orders", "applied": True},
    ]
    events = batch.metadata["provenance"].events["history"].to_pylist()
    # Removing o4 lets visit 100 back into the newest three.
    assert {row["key"] for row in events if row["sample"] == 1 and not row["excluded"]} == {
        "o2",
        "o3",
        "100",
    }
    edited = dict(TABLES)
    keep = [key not in ("o1", "o4") for key in TABLES["orders"]["id"].to_pylist()]
    edited["orders"] = TABLES["orders"].filter(pa.array(keep))
    plan, anchors = _task(engine, tmp_path / "edited", contract=contract, tables=edited)
    with plan:
        expected = _inputs(_expected(plan, fitted, engine, tmp_path, 1))
    assert _same(built[1], expected)
    assert _same(built[2], expected)
    assert not _same(built[0], expected)


def test_remove_unit_reports_and_refusals():
    plan, anchors = _task("in_memory", Path("unused"), contract=_history_only())
    request = api.SampleRequest("a", 1, AT)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        (batch,) = task.perturb(
            request,
            [
                [api.RemoveUnit("kind", "zz")],
                [api.RemoveUnit("kind", "c"), api.DeleteRows("orders", ["o3"])],
            ],
        )
        with pytest.raises(ValueError, match=r"variants\[0\]\[0\]: unknown unit 'nope'"):
            task.perturb(request, [[api.RemoveUnit("nope", 1)]])
        # Default units apply when the call names its own.
        (defaults,) = task.perturb(
            request, [[api.RemoveUnit("orders", "orders")]], units=api.default_units(_with_values())
        )
    assert batch.metadata["edits"].select(["variant", "applied", "reason"]).to_pylist() == [
        {"variant": 1, "applied": False, "reason": "no 'kind' unit has label 'zz'"},
        {"variant": 2, "applied": True, "reason": None},
        {"variant": 2, "applied": False, "reason": "no row the anchor reads has key 'o3'"},
    ]
    assert defaults.metadata["edits"]["applied"].to_pylist() == [True]


def test_units_within_a_parent_split_at_its_boundary():
    """A visit that crosses midnight is two visits within days, and one visit on its own."""
    plan, anchors = _task("in_memory", Path("unused"), contract=_history_only())
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        server = api.ServingAssembler(task.to_artifact())
    day = 86_400
    times = {"o0": day - 100, "o1": day + 100, "o2": 2 * day + 5, "o3": 8 * day}
    orders = [
        {
            "id": key,
            "user": 1,
            "time": dt.datetime.fromtimestamp(at, UTC),
            "value": 1.0,
            "kind": "s1",
        }
        for key, at in times.items()
    ]
    orders[2]["kind"] = orders[3]["kind"] = "s2"
    rows = {"users": [{"id": 1}], "orders": orders, "visits": []}
    units = {
        "week": api.Unit("orders", bucket="week"),
        "day": api.Unit("orders", bucket="day", within="week"),
        "visit": api.Unit("orders", group_by="kind", within="day"),
        "session": api.Unit("orders", group_by="kind"),
    }
    resolved = server.units(rows, api.SampleRequest("a", 1, 9 * day), units=units)
    weeks = resolved.of("week")
    # 1970-01-01 is a Thursday; its week starts on Monday 1969-12-29.
    assert [item.label for item in weeks] == [
        dt.datetime(1969, 12, 29, tzinfo=UTC),
        dt.datetime(1970, 1, 5, tzinfo=UTC),
    ]
    assert [(item.path[-1], item.keys) for item in resolved.of("visit")] == [
        ("s1", ("o0",)),
        ("s1", ("o1",)),
        ("s2", ("o2",)),
        ("s2", ("o3",)),
    ]
    for visit in resolved.of("visit"):
        day_unit = resolved[visit.parent]
        assert day_unit.unit == "day" and set(visit.keys) <= set(day_unit.keys)
        assert resolved[day_unit.parent].unit == "week"
    assert [item.keys for item in resolved.find("session", "s1")] == [("o0", "o1")]
    assert [item.keys for item in resolved.find("visit", "s1")] == [("o0",), ("o1",)]
    request = api.SampleRequest("a", 1, 9 * day)
    (batch,) = server.perturb(
        rows,
        request,
        [[api.RemoveUnit("visit", "s1")], [api.DeleteRows("orders", ["o0", "o1"])]],
        units=units,
        batch_size=None,
    )
    assert batch.batch_size == 3
    left, right = (
        _inputs(item)
        for item in server.perturb(
            rows,
            request,
            [[api.RemoveUnit("visit", "s1")], [api.DeleteRows("orders", ["o0", "o1"])]],
            units=units,
            batch_size=1,
        )[1:]
    )
    assert _same(left, right)


def test_an_artifact_keeps_its_units(tmp_path):
    plan, anchors = _task("in_memory", tmp_path, contract=_history_only(units={}))
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        fitted = task.fitted_state
    # Fitted state from the contract without units is reused once units are added.
    plan, anchors = _task("in_memory", tmp_path, contract=_history_only())
    with plan, plan.materialize(anchors, fitted=fitted, inference=True) as task:
        task.to_artifact().save(tmp_path / "artifact")
        expected = task.units(api.SampleRequest("a", 1, AT))
    artifact = api.Artifact.load(tmp_path / "artifact")
    assert artifact.contract.units == UNITS
    server = api.ServingAssembler(artifact)
    rows = {
        name: [row for row in table.to_pylist() if row.get("user", row["id"]) == 1]
        for name, table in TABLES.items()
    }
    assert server.units(rows, api.SampleRequest("a", 1, AT)) == expected


def test_a_request_without_rows_has_no_units():
    plan, anchors = _task("in_memory", Path("unused"))
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        assert len(task.units(api.SampleRequest("early", 2, 5))) == 0


# -- real data: the fraud contract over the banking dataset ---------------------------


def _week(times):
    return times.dt.floor("D") - __import__("pandas").to_timedelta(times.dt.weekday, unit="D")


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_fraud_units_match_a_pandas_grouping(engine, tmp_path):
    """Per-device, per-merchant, per-week and day-within-week units of the PRAGMA fraud
    contract equal a pandas grouping of the transactions Parquet, for many anchors."""
    pd = pytest.importorskip("pandas")
    if engine == "diskgraph":
        pytest.importorskip("diskgraph")
    data = datasets.banking(tmp_path / "banking", seed=0)
    units = {
        "device": api.Unit("transactions", group_by="device_id"),
        "merchant": api.Unit("transactions", group_by="merchant_id"),
        "week": api.Unit("transactions", bucket="week"),
        "day": api.Unit("transactions", bucket="day", within="week"),
    }
    grouping = {
        "device": lambda d: [d.device_id],
        "merchant": lambda d: [d.merchant_id],
        "week": lambda d: [_week(d.occurred_at)],
        "day": lambda d: [_week(d.occurred_at), d.occurred_at.dt.floor("D")],
    }
    contract = api.DataLoaderSpec.from_json((EXAMPLES / "pragma-fraud/contract.json").read_text())
    contract = replace(contract, units=units)

    def source(path):
        if engine == "in_memory":
            return api.InMemoryRows(pq.read_table(path).to_pylist())
        return api.Parquet(str(path))

    dataset = api.Dataset({name: source(data.table(name)) for name in ("users", "transactions")})
    anchors = api.AnchorTable(
        source(data.anchors), "user_id", "cutoff", sample_id="sample_id", split="split"
    )
    engine_ = api.InMemoryEngine() if engine == "in_memory" else api.DiskGraphEngine()
    transactions = pq.read_table(data.table("transactions")).to_pandas()
    transactions["occurred_at"] = pd.to_datetime(transactions["occurred_at"], utc=True)
    picks = pq.read_table(data.anchors).to_pandas().sample(n=25, random_state=0)
    rng = random.Random(0)
    truncated = 0
    with api.prepare(contract, dataset, engine_) as plan:
        with plan.materialize(anchors, fit_split="train") as task:
            for anchor in picks.itertuples():
                request = api.SampleRequest(anchor.sample_id, anchor.user_id, anchor.cutoff)
                resolved = task.units(request)
                cutoff = pd.Timestamp(anchor.cutoff)
                cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff
                mine = transactions[
                    (transactions.user_id == anchor.user_id) & (transactions.occurred_at <= cutoff)
                ]
                for name, keys in grouping.items():
                    expected = {}
                    if len(mine):
                        for group, rows in mine.groupby(keys(mine), dropna=False):
                            group = group if isinstance(group, tuple) else (group,)
                            path = tuple(
                                value.to_pydatetime() if isinstance(value, pd.Timestamp) else value
                                for value in group
                            )
                            expected[path] = set(rows.transaction_id)
                    assert {item.path: set(item.keys) for item in resolved.of(name)} == expected
                truncated += sum(len(item.truncated) for item in resolved.of("week"))
                devices = resolved.of("device")
                if devices:
                    device = rng.choice(devices)
                    keys = mine[mine.device_id == device.label].transaction_id.tolist()
                    variants = [
                        [api.RemoveUnit("device", device.label)],
                        [api.DeleteRows("transactions", keys)],
                    ]
                    built = _variants(task, request, variants)
                    assert _same(built[1], built[2])
            # Default units: an entity column clears to null; rows sit within their table.
            defaults = api.default_units(contract)
            anchor = next(picks.itertuples())
            request = api.SampleRequest(anchor.sample_id, int(anchor.user_id), anchor.cutoff)
            resolved = task.units(request, units=defaults)
            (country,) = resolved.of("users.country")
            assert country.edits() == (api.SetCell("users", anchor.user_id, "country", None),)
            rows = resolved.of("transactions.row")
            (table,) = resolved.of("transactions")
            assert [item.keys[0] for item in rows] == list(table.keys)
            assert {resolved[item.parent].unit for item in rows} == {"transactions"}
            variants = [
                [api.RemoveUnit("users.country", "country")],
                [api.SetCell("users", anchor.user_id, "country", None)],
            ]
            built = _variants(task, request, variants, units=defaults)
            assert _same(built[1], built[2]) and not _same(built[0], built[1])
    assert truncated > 0  # some histories exceed the input's event limit


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_remove_unit_is_the_same_in_both_formats_and_in_perturb_many(engine, tmp_path):
    """A RemoveUnit builds what its row edits build, in either format and with other anchors."""
    units = {**UNITS, "visit_kind": api.Unit("visits", column="kind")}
    contract = replace(_with_values(), units=units)
    plan, anchors = _task(engine, tmp_path, contract=contract)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        items = []
        for user in (1, 2):
            request = api.SampleRequest(f"u{user}", user, AT)
            resolved = task.units(request)
            removals = [[api.RemoveUnit(item.unit, item.label)] for item in resolved]
            removals.append([api.RemoveUnit("kind", "b"), api.RemoveUnit("visits", "visits")])
            expanded = [
                [
                    edit
                    for unit in edits
                    for item in resolved.find(unit.unit, unit.label)
                    for edit in item.edits()
                ]
                for edits in removals
            ]
            inspectable = _variants(task, request, removals)
            model = _variants(task, request, removals, output_format="model")
            rows = _variants(task, request, expanded, output_format="model")
            assert len(inspectable) == len(removals) + 1
            for left, middle, right in zip(inspectable, model, rows, strict=True):
                assert _same(left, middle)
                assert _same(left, right)
            items.append((request, removals, inspectable))
        batches = task.perturb_many(
            [(request, removals) for request, removals, _ in items],
            batch_size=1,
            output_format="model",
        )
    together = [_inputs(batch) for batch in batches]
    alone = [built for _, _, inspectable in items for built in inspectable]
    assert len(together) == len(alone)
    assert all(_same(left, right) for left, right in zip(together, alone, strict=True))
    # Removing a unit changes the input, so the comparison is not vacuous.
    assert not all(_same(alone[0], built) for built in alone[1:])
