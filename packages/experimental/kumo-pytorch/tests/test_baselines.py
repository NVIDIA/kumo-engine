# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Baselines per column and field, and the background sample saved with the artifact."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kumo.pytorch import api
from kumo.pytorch.baselines import Background
from tests.test_perturb import _expected, _inputs, _same, _task, _variants, _with_values
from tests.test_provenance import AT, TABLES

ENGINES = ["in_memory", "diskgraph"]
ROOT = Path(__file__).resolve().parents[1]

# orders: o0..o7 at 10, 20, 30, 40, 50, 15, 25, 35 with value 0.0..7.0.
ORDER_TIMES = dict(zip(TABLES["orders"]["value"].to_pylist(), [10, 20, 30, 40, 50, 15, 25, 35]))


def _anchors(engine: str, tmp_path: Path) -> api.AnchorTable:
    """Twenty anchors, the first twelve in "train" (as-of 20..75), the rest in "test"."""
    rows = [
        {"id": 1 + i % 2, "at": 20 + 5 * i, "split": "train" if i < 12 else "test"}
        for i in range(20)
    ]
    if engine == "in_memory":
        return api.AnchorTable(api.InMemoryRows(rows), "id", "at", split="split")
    path = tmp_path / "many-anchors.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return api.AnchorTable(api.Parquet(str(path)), "id", "at", split="split")


def _dataset(engine: str, tmp_path: Path, tables=TABLES) -> api.Dataset:
    if engine == "in_memory":
        return api.Dataset({name: api.InMemoryRows(t.to_pylist()) for name, t in tables.items()})
    return api.Dataset(
        {name: api.Parquet(str(tmp_path / f"{name}.parquet")) for name in tables}
    )  # written by _task


def _key(request: api.SampleRequest) -> tuple:
    return request.sample_id, request.entity_id, request.as_of_time, request.split


@pytest.mark.parametrize("engine", ENGINES)
def test_background_is_seeded_and_survives_save_and_load(engine, tmp_path):
    plan, _ = _task(engine, tmp_path)
    with plan, plan.materialize(_anchors(engine, tmp_path), fit_split="train") as task:
        first = task.background(5, seed=3)
        again = task.background(5, seed=3)
        other = task.background(5, seed=4)
        everything = task.background(100, seed=3)
        artifact = task.to_artifact().with_background(first)
    assert first == again and first.fingerprint == again.fingerprint
    assert [_key(r) for r in first.requests] != [_key(r) for r in other.requests]
    assert len(first.requests) == 5 and len(everything.requests) == 12
    assert {r.split for r in everything.requests} == {"train"}
    assert first.population == 12 and first.split == ["train"]
    assert first.cutoff == 75  # latest train as-of, not the test anchors'
    artifact.save(tmp_path / "artifact")
    loaded = api.Artifact.load(tmp_path / "artifact")
    assert loaded.background == first
    assert loaded == artifact
    assert [_key(r) for r in loaded.background.requests] == [_key(r) for r in first.requests]


def test_background_repeats_across_processes(tmp_path):
    script = f"""
import json, sys
sys.path[:0] = [{str(ROOT / "src")!r}, {str(ROOT)!r}]
from pathlib import Path
from kumo.pytorch import api
from tests.test_baselines import _anchors
from tests.test_perturb import _task
root = Path({str(tmp_path)!r})
plan, _ = _task("in_memory", root)
with plan, plan.materialize(_anchors("in_memory", root), fit_split="train") as task:
    print(json.dumps(task.background(5, seed=11).to_dict()))
"""
    outputs = [
        subprocess.run(
            [sys.executable, "-c", script], check=True, capture_output=True, text=True, cwd=ROOT
        ).stdout.strip()
        for _ in range(2)
    ]
    assert outputs[0] == outputs[1]
    plan, _ = _task("in_memory", tmp_path)
    with plan, plan.materialize(_anchors("in_memory", tmp_path), fit_split="train") as task:
        assert Background.from_dict(json.loads(outputs[0])) == task.background(5, seed=11)


def test_artifacts_without_a_background_still_load(tmp_path):
    plan, anchors = _task("in_memory", tmp_path)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        artifact = task.to_artifact()
        background = task.background(1)
    artifact.save(tmp_path / "old")
    assert not (tmp_path / "old" / "background.json").exists()
    assert api.Artifact.load(tmp_path / "old").background is None
    # A background file the manifest does not record is refused, as is an edited one.
    artifact.with_background(background).save(tmp_path / "new")
    (tmp_path / "old" / "background.json").write_text(
        (tmp_path / "new" / "background.json").read_text()
    )
    with pytest.raises(ValueError, match="background.json does not match"):
        api.Artifact.load(tmp_path / "old")
    path = tmp_path / "new" / "background.json"
    path.write_text(path.read_text().replace('"seed": 0', '"seed": 1'))
    with pytest.raises(ValueError, match="background.json does not match"):
        api.Artifact.load(tmp_path / "new")
    path.unlink()
    with pytest.raises(FileNotFoundError, match="background.json"):
        api.Artifact.load(tmp_path / "new")


@pytest.mark.parametrize("engine", ENGINES)
def test_marginal_draws_never_come_from_after_the_as_of_time(engine, tmp_path):
    plan, anchors = _task(engine, tmp_path)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        baselines = api.Baselines(
            task, {("orders", "value"): api.Marginal()}, dataset=_dataset(engine, tmp_path)
        )
    early = api.SampleRequest("early", 1, 25)
    drawn = {
        baselines.value(early, "orders", f"o{key}", "value", draw=draw)
        for key in range(8)
        for draw in range(50)
    }
    assert drawn == {v for v, t in ORDER_TIMES.items() if t <= 25} == {0.0, 1.0, 5.0, 6.0}
    late = api.SampleRequest("late", 1, AT)
    assert {baselines.value(late, "orders", "o0", "value", draw=d) for d in range(200)} == set(
        ORDER_TIMES
    )
    with pytest.raises(ValueError, match="no orders.value value is dated at or before"):
        baselines.value(api.SampleRequest("first", 1, 9), "orders", "o0", "value")


@pytest.mark.parametrize("engine", ENGINES)
def test_marginal_draws_stop_at_the_background_cutoff(engine, tmp_path):
    plan, _ = _task(engine, tmp_path)
    with plan, plan.materialize(_anchors(engine, tmp_path), fit_split="train") as task:
        background = replace(task.background(5), cutoff=30)
        baselines = api.Baselines(
            task,
            {("orders", "value"): api.Marginal()},
            dataset=_dataset(engine, tmp_path),
            background=background,
        )
    request = api.SampleRequest("late", 1, AT)
    drawn = {baselines.value(request, "orders", "o0", "value", draw=d) for d in range(200)}
    assert drawn == {v for v, t in ORDER_TIMES.items() if t <= 30}


def test_marginal_draws_are_reproducible(tmp_path):
    plan, anchors = _task("in_memory", tmp_path)
    columns = {("orders", "value"): api.Marginal(), ("orders", "kind"): api.Marginal()}
    dataset = _dataset("in_memory", tmp_path)
    request = api.SampleRequest("a", 1, AT)
    cells = [(table, f"o{key}", column) for key in range(5) for table, column in columns]
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        artifact = task.to_artifact().with_background(task.background(2, seed=5))
        artifact.save(tmp_path / "artifact")
        loaded = api.Artifact.load(tmp_path / "artifact")

        def draws(source, order):
            baselines = api.Baselines(
                source,
                columns,
                dataset=dataset,
                seed=7,
                background=artifact.background,
                population=task,
            )
            return {cell: baselines.value(request, *cell, draw=d) for cell in order for d in (0, 1)}

        before = draws(artifact, cells)
        assert draws(loaded, cells[::-1]) == before
        assert draws(loaded, cells) == before
        assert draws(task, cells) == before
        other = api.Baselines(loaded, columns, dataset=dataset, seed=8, population=task)
        assert {cell: other.value(request, *cell) for cell in cells} != {
            cell: before[cell] for cell in cells
        }
        with pytest.raises(ValueError, match="pass population="):
            api.Baselines(loaded, columns, dataset=dataset)


def _split_anchors(engine: str, tmp_path: Path) -> api.AnchorTable:
    """User 1 at 25 trains; user 2 at 100 is held out."""
    rows = [{"id": 1, "at": 25, "split": "train"}, {"id": 2, "at": 100, "split": "test"}]
    if engine == "in_memory":
        return api.AnchorTable(api.InMemoryRows(rows), "id", "at", split="split")
    path = tmp_path / "split-anchors.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return api.AnchorTable(api.Parquet(str(path)), "id", "at", split="split")


@pytest.mark.parametrize("engine", ENGINES)
def test_marginal_draws_come_only_from_rows_the_fit_split_reads(engine, tmp_path):
    """Held-out users' rows, and the fit anchors' rows after their as-of, are never drawn."""
    plan, _ = _task(engine, tmp_path)
    raw = TABLES["orders"].to_pylist()  # as stored, for either engine

    def fit_values(at: int) -> set:  # rows training user 1 reads at 25, dated by ``at``
        return {r["value"] for r in raw if r["user"] == 1 and r["time"].timestamp() <= min(25, at)}

    with plan, plan.materialize(_split_anchors(engine, tmp_path), fit_split="train") as task:
        background = task.background()
        artifact = task.to_artifact().with_background(background)
        sources = [
            api.Baselines(
                task, {("orders", "value"): api.Marginal()}, dataset=_dataset(engine, tmp_path)
            ),
            api.Baselines(
                artifact,
                {("orders", "value"): api.Marginal()},
                dataset=_dataset(engine, tmp_path),
                background=background,
                population=task,
            ),
        ]
        within = api.Baselines(
            task,
            {("orders", "value"): api.Marginal(within="kind")},
            dataset=_dataset(engine, tmp_path),
        )
    assert fit_values(AT) == {0.0, 1.0} and fit_values(15) == {0.0}
    for baselines in sources:
        for user in (1, 2):
            for at in (AT, 15):
                request = api.SampleRequest("r", user, at)
                drawn = {
                    baselines.value(request, "orders", "o0", "value", draw=d) for d in range(200)
                }
                assert drawn == fit_values(at), (user, at)
        assert baselines.record()["cutoff"].to_pylist() == [25]
    # o5 has kind "a", as o0 does; o1 has kind "b". Only o0 is an "a" the fit split reads.
    request = api.SampleRequest("r", 2, AT)
    assert {within.value(request, "orders", "o5", "value", draw=d) for d in range(50)} == {0.0}
    assert {within.value(request, "orders", "o4", "value", draw=d) for d in range(50)} == {1.0}


def test_reference_times_and_unusual_values_are_recorded_as_tagged_json(tmp_path):
    plan, anchors = _task("in_memory", tmp_path)
    when = dt.datetime(1970, 1, 1, 0, 0, 30, tzinfo=dt.UTC)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        baselines = api.Baselines(
            task,
            {
                ("orders", "time"): api.Reference(when),
                ("orders", "kind"): api.Reference("a"),
                ("orders", "value"): api.Reference(float("nan")),
            },
        )
        request = api.SampleRequest("a", 1, AT)
        changed = baselines.edits(request, [("orders", "o0", "time"), ("orders", "o0", "kind")])
        (batch,) = task.perturb(request, [list(changed.edits)])
    assert changed.edits[0] == api.SetCell("orders", "o0", "time", when)
    assert batch.metadata["edits"]["applied"].to_pylist() == [True, True]
    values = [json.loads(text) for text in baselines.record()["value"].to_pylist()]
    assert values == [{"$timestamp": when.isoformat()}, "a", {"$float": "nan"}]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("column", ["value", "kind"])
def test_a_baseline_through_perturb_equals_repreparing_with_the_cell_replaced(
    engine, column, tmp_path
):
    """SetCell edits from a baseline give the batch of the data with that cell replaced."""
    request = api.SampleRequest("a", 1, AT)
    plan, anchors = _task(engine, tmp_path / "full")
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        fitted = task.fitted_state
        baselines = api.Baselines(
            task,
            {("orders", column): api.Marginal(), ("visits", column): api.Missing()},
            dataset=_dataset(engine, tmp_path / "full"),
            seed=2,
        )
        changed = baselines.edits(request, [("orders", "o4", column), ("visits", 100, column)])
        built = _variants(task, request, [list(changed.edits)])
    drawn = changed.edits[0].value
    assert drawn != TABLES["orders"][column][4].as_py()  # seed 2 draws another value
    assert changed.edits[1].value is None
    assert changed.record["baseline"].to_pylist() == ["Marginal", "Missing"]
    edited = dict(TABLES)
    for table, key, value in (("orders", "o4", drawn), ("visits", 100, None)):
        rows = edited[table].to_pylist()
        for row in rows:
            if row["id"] == key:
                row[column] = value
        edited[table] = pa.Table.from_pylist(rows, schema=TABLES[table].schema)
    plan, _ = _task(engine, tmp_path / "edited", tables=edited)
    with plan:
        expected = _expected(plan, fitted, engine, tmp_path, 1)
    assert _same(built[1], _inputs(expected))
    assert not _same(built[0], _inputs(expected))


def test_reference_and_missing_need_no_data_and_are_recorded(tmp_path):
    plan, anchors = _task("in_memory", tmp_path)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        background = task.background(2)
        baselines = api.Baselines(
            task,
            {("orders", "value"): api.Reference(0), ("orders", "kind"): api.Missing()},
            background=background,
        )
        request = api.SampleRequest("a", 1, AT)
        changed = baselines.edits(request, [("orders", "o1", "value"), ("orders", "o2", "kind")])
        (batch,) = task.perturb(request, [list(changed.edits)])
    assert changed.edits == (
        api.SetCell("orders", "o1", "value", 0.0),
        api.SetCell("orders", "o2", "kind", None),
    )
    assert batch.metadata["edits"]["applied"].to_pylist() == [True, True]
    record = baselines.record().to_pylist()
    assert record == [
        {
            "level": "source",
            "table": "orders",
            "column": "value",
            "input": None,
            "field": None,
            "baseline": "Reference",
            "value": "0.0",
            "within": None,
            "id": None,
            "role": None,
            "trained_with_mask": None,
            "seed": 0,
            "cutoff": AT,
            "background": background.fingerprint,
        },
        {**record[0], "column": "kind", "baseline": "Missing", "value": None},
    ]


def test_baselines_are_checked_against_the_schema(tmp_path):
    plan, anchors = _task("in_memory", tmp_path)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        for columns, message in [
            ({("nope", "value"): api.Missing()}, "unknown table 'nope'"),
            ({("orders", "nope"): api.Missing()}, "has no column 'nope'"),
            ({("orders", "id"): api.Missing()}, "is the primary key"),
            ({("orders", "time"): api.Missing()}, "is the clock"),
            ({("orders", "value"): api.Reference("x")}, "value"),
            ({("orders", "kind"): api.Mask()}, "key it by \\(input, field\\)"),
            ({("orders", "kind"): api.Marginal()}, "pass dataset="),
        ]:
            with pytest.raises(ValueError, match=message):
                api.Baselines(task, columns)
        with pytest.raises(ValueError, match="has no mask or unknown ID"):
            api.Baselines(task, fields={("history", "value"): api.Mask()})
        with pytest.raises(ValueError, match="input fields take Mask"):
            api.Baselines(task, fields={("stream", "kind"): api.Missing()})


def _masked_contract(target: bool) -> api.DataLoaderSpec:
    contract = _with_values()
    specials = {"pad": "pad", "unknown": "unknown", "missing": "missing", "mask": "mask"}
    batch = replace(contract.batch, id_spaces={"tokens": api.IdSpace(specials=specials)})
    if target:
        masked = api.MaskedValuesTarget("stream", 0.5, 0.0, 0.0, fields=("kind",))
        batch = replace(batch, targets={"masked": masked})
    return replace(contract, batch=batch)


def test_mask_uses_the_mask_id_and_warns_when_training_never_masked(tmp_path):
    plan, anchors = _task("in_memory", tmp_path)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        with pytest.warns(api.MaskBaselineWarning, match="stream.kind uses its unknown ID"):
            baselines = api.Baselines(task, fields={("stream", "kind"): api.Mask()})
        unknown = task.spaces["tokens"].roles["unknown"]
        assert baselines.mask_id("stream", "kind") == unknown
        with pytest.warns(api.MaskBaselineWarning, match="nested.kind uses its unknown ID"):
            assert api.Baselines(task, fields={("nested", "kind"): api.Mask()})
    for target in (False, True):
        plan, anchors = _task("in_memory", tmp_path, contract=_masked_contract(target))
        with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            mask = task.spaces["tokens"].roles["mask"]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                baselines = api.Baselines(
                    task.to_artifact(),
                    fields={("stream", "kind"): api.Mask(), ("stream", "value"): api.Mask()},
                )
        messages = [str(w.message) for w in caught if w.category is api.MaskBaselineWarning]
        assert baselines.mask_id("stream", "kind") == mask
        assert [m.split(" uses")[0] for m in messages] == (
            ["Mask on stream.value"] if target else ["Mask on stream.kind", "Mask on stream.value"]
        )
        record = baselines.record().to_pylist()
        assert [(r["field"], r["id"], r["role"], r["trained_with_mask"]) for r in record] == [
            ("kind", mask, "mask", target),
            ("value", mask, "mask", False),
        ]


@pytest.mark.parametrize("engine", ENGINES)
def test_conditional_marginal_draws_within_the_row_group(engine, tmp_path):
    plan, anchors = _task(engine, tmp_path)
    with plan, plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
        baselines = api.Baselines(
            task,
            {("orders", "value"): api.Marginal(within="kind")},
            dataset=_dataset(engine, tmp_path),
        )
        with pytest.raises(ValueError, match="within must name another column"):
            api.Baselines(task, {("orders", "kind"): api.Marginal(within="kind")}, dataset=1)
    late, early = api.SampleRequest("a", 1, AT), api.SampleRequest("b", 1, 25)
    # o4 is kind "b", like o1 (time 20, value 1.0) and nothing else.
    assert {baselines.value(late, "orders", "o4", "value", draw=d) for d in range(50)} == {1.0, 4.0}
    assert {baselines.value(early, "orders", "o4", "value", draw=d) for d in range(50)} == {1.0}
    assert baselines.record()["within"].to_pylist() == ["kind"]
    with pytest.raises(ValueError, match="with kind 'c' is dated at or before"):
        baselines.value(early, "orders", "o3", "value")
    with pytest.raises(ValueError, match="no row with key 'o9'"):
        baselines.value(late, "orders", "o9", "value")


def test_stored_clocks_round_up_to_the_second_as_the_engines_read_them():
    import datetime as dt

    from kumo.pytorch.baselines import _epoch_seconds

    instants = [25_000, 25_001, 25_999, None]  # milliseconds
    seconds, valid = _epoch_seconds(pa.array(instants, pa.timestamp("ms", tz="UTC")))
    assert seconds[:3].tolist() == [25, 26, 26] and valid.tolist() == [True] * 3 + [False]
    days, _ = _epoch_seconds(pa.array([dt.date(1970, 1, 2)]))
    assert days.tolist() == [86_400]
