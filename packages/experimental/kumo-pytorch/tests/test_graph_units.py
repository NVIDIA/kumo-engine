# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explanation units over tables a graph neighborhood reaches.

Each unit's rows are checked against a plain walk of the stored tables, and
removing a unit against a task prepared again on the data without its rows.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import pytest

from kumo.pytorch import api
from tests.test_perturb_graph import (
    UTC,
    _apply,
    _binding,
    _contract,
    _inputs,
    _neighborhood,
    _reference,
    _same,
    _tables,
)

CASES = [
    pytest.param("in_memory", "relations", None, id="in_memory-recent"),
    pytest.param("in_memory", "relations", "uniform", id="in_memory-uniform"),
    pytest.param("diskgraph", "relations", None, id="diskgraph-relations"),
    pytest.param("diskgraph", "sampled", None, id="diskgraph-sampled"),
]
UNITS = {
    "txns": api.Unit("txns"),
    "merchants": api.Unit("merchants"),
    "tags": api.Unit("tags"),
    "payee": api.Unit("txns", group_by="merchant"),
    "risk": api.Unit("merchants", column="risk"),
}


def _reach(tables, user: int, at: int, *, any_time: bool) -> dict[str, set]:
    """Rows the three hops can visit with no fanout limit, by a plain walk."""
    cutoff = dt.datetime.fromtimestamp(at, UTC)
    txns = tables["txns"].to_pylist()

    def dated(row):
        return any_time or row["time"] <= cutoff

    first = [row for row in txns if row["user"] == user and dated(row)]
    merchants = {row["merchant"] for row in first}
    third = [row for row in txns if row["merchant"] in merchants and dated(row)]
    tags = [i for i, row in enumerate(tables["tags"].to_pylist()) if row["merchant"] in merchants]
    return {
        "txns": {row["id"] for row in first + third},
        "merchants": merchants,
        "tags": set(tags),
    }


def test_graph_tables_get_default_units_and_can_be_declared():
    contract = _contract()
    assert api.default_units(contract) == {
        "merchants": api.Unit("merchants"),
        "tags": api.Unit("tags"),
        "txns": api.Unit("txns"),
    }
    replace(contract, units=UNITS).validate()


@pytest.mark.parametrize("engine,topology,strategy", CASES)
def test_removing_a_graph_unit_equals_preparing_without_its_rows(
    engine, topology, strategy, tmp_path
):
    tables = _tables(1)
    # DiskGraph refuses replaying an overflowing uniform hop after a row is
    # removed (see the limitations page), so there the tags hop keeps every tag.
    tags = 2 if engine == "in_memory" else 20
    contract = _contract(topology, _neighborhood(strategy, tags=tags))
    user, at = 2, 700
    reach = _reach(tables, user, at, any_time=strategy == "uniform")
    dataset, anchors, bound = _binding(engine, tables, tmp_path / "stored", user, at)
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            fitted = task.fitted_state
            (stored,) = task.batches(batch_size=1, output_format="inspectable", provenance=True)
            request = api.SampleRequest(stored.metadata["sample_ids"][0], user, at)
            units = task.units(request, units=UNITS)
            variants = [[api.RemoveUnit(item.unit, item.label)] for item in units]
            built = [
                _inputs(batch)
                for batch in task.perturb(request, variants, batch_size=1, units=UNITS)
            ]
    by_unit = {name: units.of(name) for name in UNITS}
    for name in ("txns", "merchants", "tags"):
        (whole,) = by_unit[name]
        assert set(whole.keys) == reach[name]
    nodes = stored.metadata["provenance"].nodes["graph"]
    assert set(by_unit["txns"][0].in_input) == set(nodes["txns"]["key"].to_pylist())
    payee = {item.label: set(item.keys) for item in by_unit["payee"]}
    expected = {}
    for row in tables["txns"].to_pylist():
        if row["id"] in reach["txns"]:
            expected.setdefault(row["merchant"], set()).add(row["id"])
    assert payee == expected
    (risk,) = by_unit["risk"]
    assert set(risk.keys) == reach["merchants"]

    changed = set()
    for index, item in enumerate(units, start=1):
        if item.column is None:
            edits = [api.DeleteRows(item.table, sorted(_rows_of(item, tables, reach)))]
        else:
            edits = [api.SetCell(item.table, key, item.column, None) for key in risk.keys]
        edited = _apply(tables, edits, at, future=strategy == "uniform")
        expected_batch = _reference(
            engine, contract, edited, tmp_path / f"unit-{index}", user, at, fitted
        )
        assert _same(built[index], _inputs(expected_batch)), item
        if not _same(built[index], built[0]):
            changed.add(item.unit)
    assert {"txns", "merchants", "tags", "risk"} <= changed


def _rows_of(item, tables, reach) -> set:
    """The unit's rows, from the plain walk rather than the unit itself."""
    if item.unit == "payee":
        rows = tables["txns"].to_pylist()
        return {
            row["id"]
            for row in rows
            if row["id"] in reach["txns"] and row["merchant"] == item.label
        }
    return reach[item.table]
