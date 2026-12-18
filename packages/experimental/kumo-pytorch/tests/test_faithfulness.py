# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The faithfulness harness: curves through perturb, orderings, flips, noise, canaries, seeds."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import kumo.pytorch as kp
from kumo.pytorch import explain
from kumo.pytorch.serving import ServingAssembler
from tests import lifecycle_app as shop

DAY = shop.DAY
AT = shop.TRAIN_AT
USER = 6  # four purchases before AT
WEEK = kp.Rows(("user_purchases",), kp.TimeWindow("at", -7 * DAY, 0))


def _contract() -> kp.DataLoaderSpec:
    """The shop contract plus ``week``, purchases in the 7 days before the cutoff."""
    contract = shop.contract()
    week = kp.Input(kp.EntitySource(), kp.Fields((kp.Encode("week", kp.Raw()),)), kp.Separate())
    sample = contract.sample
    values = {**sample.entity_values, "week": kp.Aggregate(WEEK, "count", dtype=kp.DType("int64"))}
    return replace(
        contract,
        sample=replace(sample, entity_values=values),
        batch=replace(contract.batch, inputs={**contract.batch.inputs, "week": week}),
    )


class Counter:
    """A "model" whose score is the 7-day purchase count, so every score is a plain recount."""

    output_names = ("week",)

    def score(self, batch):
        return batch.inputs["week"]["week"]["values"].float().reshape(-1, 1)


def _recount(rows, removed=(), shift=0):
    times = [r["at"] - shift for r in rows if r["purchase_id"] not in removed]
    return float(sum(AT - 7 * DAY < t <= AT for t in times))


def _history(user=USER):
    rows = shop.tables()["purchases"]
    return sorted(
        (r for r in rows if r["user_id"] == user and r["at"] <= AT), key=lambda r: r["at"]
    )


@pytest.fixture(scope="module")
def task():
    tables = shop.tables()
    training = shop.anchors(AT, split="train")
    with kp.prepare(_contract(), shop.dataset(tables), kp.InMemoryEngine()) as plan:
        with plan.materialize(training, fit_split="train") as task:
            yield task


@pytest.fixture
def model(task):
    torch.manual_seed(0)
    return shop.ActivityModel(task.output_schema).eval()


REQUEST = kp.SampleRequest("u6", USER, AT)


def _units(task, request=REQUEST):
    (batch,) = task.perturb(request, [], provenance=True)
    return explain.event_units(batch, "recent")


def test_event_units_are_the_rows_in_the_sample(task):
    units = _units(task)
    rows = _history()
    assert {u.label for u in units} == {f"purchases:{r['purchase_id']}" for r in rows}
    assert explain.oldest_first(units) == tuple(f"purchases:{r['purchase_id']}" for r in rows)
    assert explain.newest_first(units) == explain.oldest_first(units)[::-1]
    assert all(isinstance(u.edits[0], kp.DeleteRows) for u in units)
    assert explain.random_order(units, 3) == explain.random_order(units, 3)
    assert sorted(explain.random_order(units, 3)) == sorted(u.label for u in units)


def test_deletion_insertion_and_aging_match_a_recount(task):
    units = _units(task)
    rows = _history()
    check = explain.Faithfulness(Counter(), task, REQUEST, units)
    order = explain.newest_first(units)
    keys = [int(label.split(":")[1]) for label in order]
    deletion = check.deletion(order, ordering="newest_first")
    assert deletion.steps == tuple(range(len(units) + 1))
    assert deletion.scores == tuple(_recount(rows, keys[:k]) for k in deletion.steps)
    insertion = check.insertion(order)
    assert insertion.scores == tuple(_recount(rows, keys[k:]) for k in insertion.steps)
    assert insertion.scores[-1] == deletion.scores[0] == check.reference
    assert insertion.scores[0] == deletion.scores[-1] == 0
    # Mean of the trapezoids over steps scaled to [0, 1].
    y = np.array(deletion.scores)
    assert deletion.area == pytest.approx(np.mean((y[1:] + y[:-1]) / 2))
    aging = check.aging([0, "1d", 3 * DAY, "7d"])
    assert aging.scores == tuple(_recount(rows, shift=s) for s in (0, DAY, 3 * DAY, 7 * DAY))
    newest = order[:1]
    aged = check.aging(["2d"], units=newest)
    assert aged.scores == (
        _recount([r for r in rows if r["purchase_id"] != keys[0]])
        + (AT - 7 * DAY < rows[-1]["at"] - 2 * DAY),
    )


def test_scores_are_cached_and_built_in_one_perturb_call(task, monkeypatch):
    units = _units(task)
    check = explain.Faithfulness(Counter(), task, REQUEST, units)
    calls = []
    original = task.perturb
    monkeypatch.setattr(
        task, "perturb", lambda *a, **k: calls.append(len(a[1])) or original(*a, **k)
    )
    report = check.report("counter", {u.label: float(i) for i, u in enumerate(units)}, seeds=(0, 1))
    n = len(units)
    assert len(calls) == 1 and calls[0] == check.variants_built <= 2 * 5 * (n + 1)
    check.deletion(explain.newest_first(units))
    assert len(calls) == 1  # already built
    assert report.schema == explain.REPORT_SCHEMA
    # deletion and insertion for: attribution, newest, oldest, random x 2
    assert report.num_rows == 10
    assert set(report["check"].to_pylist()) == {"deletion", "insertion"}
    assert (
        report.filter(pa.compute.equal(report["subject"], "random"))["seed"].to_pylist()
        == [0, 1] * 2
    )


def test_deletions_to_flip_is_the_first_crossing(task):
    units = _units(task)
    rows = _history()
    check = explain.Faithfulness(Counter(), task, REQUEST, units)
    order = explain.newest_first(units)
    keys = [int(label.split(":")[1]) for label in order]
    counts = [_recount(rows, keys[:k]) for k in range(len(keys) + 1)]
    threshold = counts[0] - 0.5
    assert check.deletions_to_flip(order, threshold) == next(
        k for k, value in enumerate(counts) if value < threshold
    )
    assert check.deletions_to_flip(order, -1.0) is None
    report = check.report("counter", {}, seeds=(0,), threshold=threshold, insertion=False)
    flips = report.filter(pa.compute.equal(report["check"], "deletions_to_flip"))
    assert flips.num_rows == 4 and flips["reference"].to_pylist() == [counts[0]] * 4


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_a_deletion_curve_equals_scoring_re_prepared_data(engine, tmp_path, model):
    """Each step equals a fresh inference task over the stored rows minus the deleted ones."""
    tables = shop.tables()
    contract = _contract()

    def bound(rows, name):
        if engine == "in_memory":
            anchors = kp.InMemoryRows([{"id": USER, "at": AT, "split": "train"}])
            table = kp.AnchorTable(anchors, "id", "at", split="split")
            return shop.dataset(rows), table, kp.InMemoryEngine()
        folder = tmp_path / name
        folder.mkdir()
        types = {t.name: t for t in contract.schema.tables}
        paths = {}
        for table, items in rows.items():
            schema = pa.schema([(c, d.to_arrow()) for c, d in types[table].columns.items()])
            pq.write_table(pa.Table.from_pylist(items, schema), folder / f"{table}.parquet")
            paths[table] = kp.Parquet(str(folder / f"{table}.parquet"))
        anchors = folder / "anchors.parquet"
        pq.write_table(pa.table({"id": [USER], "at": [AT], "split": ["train"]}), anchors)
        table = kp.AnchorTable(kp.Parquet(str(anchors)), "id", "at", split="split")
        return kp.Dataset(paths), table, kp.DiskGraphEngine()

    dataset, anchors, eng = bound(tables, "full")
    adapter = explain.ModuleAdapter(model, ["active"])
    with (
        kp.prepare(contract, dataset, eng) as plan,
        plan.materialize(anchors, fit_split="train") as t,
    ):
        fitted = t.fitted_state
        units = _units(t)
        check = explain.Faithfulness(adapter, t, REQUEST, units)
        curve = check.deletion(explain.oldest_first(units), steps=3)
    for k in curve.steps:
        removed = {int(label.split(":")[1]) for label in curve.order[:k]}
        edited = {
            **tables,
            "purchases": [r for r in tables["purchases"] if r["purchase_id"] not in removed],
        }
        dataset, anchors, eng = bound(edited, f"step{k}")
        with kp.prepare(contract, dataset, eng) as plan:
            with plan.materialize(anchors, fitted=fitted, inference=True) as fresh:
                (batch,) = fresh.batches()
        assert batch.batch_size == 1
        assert adapter.score(batch)[0, 0].item() == pytest.approx(curve.scores[k], abs=1e-5)


def test_serving_rows_give_the_same_curves(task, model):
    adapter = explain.ModuleAdapter(model, ["active"])
    units = _units(task)
    order = explain.newest_first(units)
    server = ServingAssembler(task.to_artifact())
    rows = shop.rows_for(USER, AT)
    from_task = explain.Faithfulness(adapter, task, REQUEST, units).deletion(order)
    from_rows = explain.Faithfulness(adapter, server, REQUEST, units, rows=rows).deletion(order)
    np.testing.assert_allclose(from_task.scores, from_rows.scores, atol=1e-6)


def test_attributions_per_unit_from_decode_and_their_order(task, model):
    adapter = explain.ModuleAdapter(model, ["active"], embeddings=["category"])
    units = _units(task)
    (batch,) = task.perturb(REQUEST, [], provenance=True)
    embeddings = adapter.embed(batch)
    attribution = {"category": embeddings["category"] * 2.0}
    decoded = explain.decode(batch, attribution, embeddings.paths)
    totals = explain.unit_attributions(decoded, units)
    rows = decoded.filter(pa.compute.equal(decoded["sample"], 0)).to_pylist()
    for unit in units:
        key = unit.label.split(":")[1]
        expected = sum(r["attribution"] for r in rows if str(r["key"]) == key)
        assert totals[unit.label] == pytest.approx(expected)
    order = explain.by_attribution(totals, units)
    assert [totals[label] for label in order] == sorted(totals.values(), reverse=True)
    with pytest.raises(ValueError, match="do not exist"):
        explain.by_attribution({"purchases:0": 1.0}, units)
    check = explain.Faithfulness(adapter, task, REQUEST, units, output="active")
    with pytest.raises(ValueError, match="every unit exactly once"):
        check.deletion(order[:-1])
    with pytest.raises(ValueError, match="unknown output"):
        explain.Faithfulness(adapter, task, REQUEST, units, output="churn")


def test_single_deletions_are_leave_one_out(task):
    units = _units(task)
    rows = _history()
    drops = explain.Faithfulness(Counter(), task, REQUEST, units).single_deletions()
    reference = _recount(rows)
    for unit in units:
        key = int(unit.label.split(":")[1])
        assert drops[unit.label] == reference - _recount(rows, {key})


def test_rank_agreement_matches_a_hand_computation():
    left = {"a": 4.0, "b": 3.0, "c": 2.0, "d": 1.0}
    assert explain.rank_agreement(left, left, k=2) == {
        "rank_correlation": 1.0,
        "top_k_agreement": 1.0,
    }
    reverse = {key: -value for key, value in left.items()}
    assert explain.rank_agreement(left, reverse, k=2) == {
        "rank_correlation": -1.0,
        "top_k_agreement": 0.0,
    }
    # Ties take their mean rank: ranks (3, 1.5, 1.5, 0) against (3, 2, 1, 0).
    tied = {"a": 4.0, "b": 2.0, "c": 2.0, "d": 1.0}
    expected = np.corrcoef([3, 1.5, 1.5, 0], [3, 2, 1, 0])[0, 1]
    assert explain.rank_agreement(tied, left)["rank_correlation"] == pytest.approx(expected)
    assert math.isnan(explain.rank_agreement(dict.fromkeys(left, 1.0), left)["rank_correlation"])
    table = explain.seed_report("m", {"s1": [left, reverse, left]}, k=2)
    assert table.schema == explain.REPORT_SCHEMA
    assert table["subject"].to_pylist() == [
        "seed 0 vs seed 1",
        "seed 0 vs seed 1",
        "seed 0 vs seed 2",
        "seed 0 vs seed 2",
        "seed 1 vs seed 2",
        "seed 1 vs seed 2",
    ]


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_a_noise_column_reaches_the_batch_and_its_share_is_reported(engine, tmp_path):
    contract = shop.contract()
    tables = shop.tables()
    if engine == "in_memory":
        dataset, eng = shop.dataset(tables), kp.InMemoryEngine()
    else:
        types = {t.name: t for t in contract.schema.tables}
        sources = {}
        for name, rows in tables.items():
            schema = pa.schema([(c, d.to_arrow()) for c, d in types[name].columns.items()])
            pq.write_table(pa.Table.from_pylist(rows, schema), tmp_path / f"{name}.parquet")
            sources[name] = kp.Parquet(str(tmp_path / f"{name}.parquet"))
        dataset, eng = kp.Dataset(sources), kp.DiskGraphEngine()
    noisy, copy = explain.add_noise_column(
        contract,
        dataset,
        "purchases",
        tmp_path / "noise",
        inputs=["recent"],
        encoding=kp.Raw(),
        seed=3,
    )
    assert "noise" in {t.name: t for t in noisy.schema.tables}["purchases"].columns
    assert "noise" in noisy.sample.events["purchases"].fields
    if engine == "in_memory":
        noise = [row["noise"] for row in copy.tables["purchases"].rows]
        assert copy.tables["users"] is dataset.tables["users"]
    else:
        noise = pq.read_table(tmp_path / "noise" / "purchases.parquet")["noise"].to_pylist()
    np.testing.assert_array_equal(noise, np.random.default_rng(3).integers(0, 10, len(noise)))
    training = shop.anchors(AT, split="train")
    if engine == "diskgraph":
        path = tmp_path / "anchors.parquet"
        pq.write_table(
            pa.table(
                {
                    "id": [r.entity_id for r in training],
                    "at": [AT] * len(training),
                    "split": ["train"] * len(training),
                }
            ),
            path,
        )
        training = kp.AnchorTable(kp.Parquet(str(path)), "id", "at", split="split")
    with kp.prepare(noisy, copy, eng) as plan, plan.materialize(training, fit_split="train") as t:
        (batch,) = t.perturb(REQUEST, [], provenance=True)
    purchases = (
        copy.tables["purchases"].rows
        if engine == "in_memory"
        else pq.read_table(copy.tables["purchases"].path).to_pylist()
    )
    by_key = {row["purchase_id"]: row["noise"] for row in purchases}
    events = [
        r for r in batch.metadata["provenance"].events["recent"].to_pylist() if r["sample"] == 0
    ]
    values = batch.inputs["recent"]["noise"]["values"]
    assert [by_key[int(r["key"])] for r in events] == values[0, : len(events)].int().tolist()
    ones = {
        "recent.noise.values": torch.ones(values.shape),
        "recent.amount.values": torch.full(values.shape, 3.0),
    }
    decoded = explain.decode(batch, ones).filter(pa.compute.field("valid"))
    report = explain.noise_report("ones", decoded, "noise")
    assert report["value"].to_pylist() == [0.25]  # |1| against |3| per event
    assert report["reference"].to_pylist() == [0.5]
    with pytest.raises(ValueError, match="already has a column"):
        explain.add_noise_column(noisy, copy, "purchases", tmp_path / "again")


def test_canaries_are_planted_in_a_copy_with_their_answer_key(tmp_path):
    contract = shop.contract()
    tables = shop.tables()
    types = {t.name: t for t in contract.schema.tables}
    sources = {}
    for name, rows in tables.items():
        schema = pa.schema([(c, d.to_arrow()) for c, d in types[name].columns.items()])
        pq.write_table(pa.Table.from_pylist(rows, schema), tmp_path / f"{name}.parquet")
        sources[name] = kp.Parquet(str(tmp_path / f"{name}.parquet"))
    dataset = kp.Dataset(sources)
    copy, key = explain.plant_canaries(
        contract,
        dataset,
        "purchases",
        tmp_path / "canary",
        entity_column="user_id",
        trigger={"category": "gift card"},
        outcome={"amount": 999.0},
        entities=[1, 3, 4],
        episodes=2,
        delay=("1d", "3d"),
        outcome_probability=1.0,
        start=10 * DAY,
        stop=20 * DAY,
        seed=0,
    )
    assert pq.read_table(tmp_path / "canary" / "canaries.parquet").equals(key)
    assert key["episode"].to_pylist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    planted = pq.read_table(copy.tables["purchases"].path).to_pylist()
    assert len(planted) == len(tables["purchases"]) + 12
    by_key = {row["purchase_id"]: row for row in planted}
    owners = {}
    for row in tables["purchases"]:
        owners.setdefault(row["user_id"], []).append(row)
    for entry, follow in zip(key.to_pylist()[::2], key.to_pylist()[1::2]):
        trigger, outcome = by_key[entry["key"]], by_key[follow["key"]]
        assert entry["role"] == "trigger" and follow["role"] == "outcome"
        assert trigger["category"] == "gift card" and outcome["amount"] == 999.0
        assert int(entry["entity"]) == trigger["user_id"] == outcome["user_id"]
        seconds = int(trigger["at"].timestamp())
        assert 10 * DAY <= seconds == entry["time"] <= 20 * DAY
        assert DAY <= follow["time"] - entry["time"] <= 3 * DAY
        # other columns come from one of that user's real rows
        assert trigger["amount"] in {row["amount"] for row in owners[trigger["user_id"]]}
    assert min(key["key"].to_pylist()) == len(tables["purchases"]) + 1
    with pytest.raises(ValueError, match="may not set"):
        explain.plant_canaries(
            contract,
            dataset,
            "purchases",
            tmp_path / "x",
            entity_column="user_id",
            trigger={"at": 0},
        )


def test_score_by_time_since_an_event(task):
    keys = [r["purchase_id"] for r in _history()]
    (batch,) = task.perturb(REQUEST, [[kp.DeleteRows("purchases", keys[-1:])]], provenance=True)
    elapsed = explain.elapsed_since(batch, "recent", keys[-1:])
    assert elapsed == [AT - _history()[-1]["at"], None]
    newest_two = explain.elapsed_since(batch, "recent", keys[-2:])
    assert newest_two == [AT - _history()[-1]["at"], AT - _history()[-2]["at"]]
    table = explain.score_by_elapsed(
        [10.0, 20.0, None, 5.0], [0.9, 0.5, 0.1, 0.7], [1, 0, 0, 1], [0, 15, 30]
    )
    assert table.to_pylist() == [
        {
            "start": 0.0,
            "stop": 15.0,
            "anchors": 2,
            "mean_score": pytest.approx(0.8),
            "label_rate": 1.0,
        },
        {"start": 15.0, "stop": 30.0, "anchors": 1, "mean_score": 0.5, "label_rate": 0.0},
        {"start": None, "stop": None, "anchors": 1, "mean_score": 0.1, "label_rate": 0.0},
    ]


def test_resolved_units_are_converted_to_edit_groups(task):
    """Weeks from `Task.units` become edit groups; each drop matches a plain recount."""
    weeks = {"week": kp.Unit("purchases", bucket="week")}
    resolved = task.units(REQUEST, units=weeks)
    with pytest.raises(TypeError, match="edit_groups"):
        explain.Faithfulness(Counter(), task, REQUEST, resolved)
    groups = explain.edit_groups(resolved)
    rows = _history()
    by_week: dict[int, list] = {}
    for row in rows:  # Monday-based UTC weeks; the epoch was a Thursday
        by_week.setdefault((row["at"] // DAY + 3) // 7, []).append(row)
    assert len(groups) == len(by_week)
    drops = explain.Faithfulness(Counter(), task, REQUEST, groups).single_deletions()
    for group, members in zip(groups, by_week.values(), strict=True):
        start = dt.datetime.fromtimestamp(
            ((members[0]["at"] // DAY + 3) // 7 * 7 - 3) * DAY, dt.UTC
        )
        assert group.label == f"week:{start.isoformat()}"
        assert group.time == max(row["at"] for row in members)
        removed = {row["purchase_id"] for row in members}
        assert drops[group.label] == _recount(rows) - _recount(rows, removed)


def test_a_row_in_overlapping_units_counts_toward_each():
    decoded = pa.table(
        {
            "sample": [0, 0, 1],
            "table": ["t", "t", "t"],
            "key": [1, 2, 1],
            "attribution": [3.0, 7.0, 5.0],
        }
    )
    units = [
        explain.EditGroup("all", (kp.DeleteRows("t", [1, 2]),)),
        explain.EditGroup("first", (kp.DeleteRows("t", [1]),)),
    ]
    assert explain.unit_attributions(decoded, units) == {"all": 10.0, "first": 3.0}
    assert explain.unit_attributions(decoded, units[::-1]) == {"first": 3.0, "all": 10.0}


def test_rank_agreement_leaves_out_non_finite_values():
    nan = math.nan
    left = {"a": 4.0, "b": 3.0, "c": 2.0, "d": 1.0}
    for result in (
        explain.rank_agreement(dict.fromkeys(left, nan), dict.fromkeys(left, nan)),
        explain.rank_agreement(dict.fromkeys(left, nan), left),
    ):
        assert math.isnan(result["rank_correlation"]) and math.isnan(result["top_k_agreement"])
    # "b" is undefined on one side: the others are compared alone, ranks (2, 1, 0) both.
    partial = {**left, "b": math.inf}
    reverse = {key: -value for key, value in left.items()}
    assert explain.rank_agreement(partial, left, k=2) == {
        "rank_correlation": 1.0,
        "top_k_agreement": 1.0,
    }
    assert explain.rank_agreement(partial, reverse, k=2)["rank_correlation"] == -1.0
    single = {"a": 1.0, "b": nan}
    assert math.isnan(explain.rank_agreement(single, single)["rank_correlation"])


def _string_key_contract() -> kp.DataLoaderSpec:
    contract = shop.contract()
    tables = tuple(
        replace(t, columns={**t.columns, "purchase_id": kp.DType("string")})
        if t.name == "purchases"
        else t
        for t in contract.schema.tables
    )
    return replace(contract, schema=replace(contract.schema, tables=tables))


@pytest.mark.parametrize("keys", [["9", "10"], ["purchase-A", "canary-0"]])
def test_canaries_get_new_string_keys(keys, tmp_path):
    contract = _string_key_contract()
    rows = {
        "users": [{"user_id": 1, "segment": "casual"}],
        "purchases": [
            {
                "purchase_id": key,
                "user_id": 1,
                "at": 100 * (i + 1),
                "category": "books",
                "amount": 2.0,
            }
            for i, key in enumerate(keys)
        ],
    }
    copy, answer = explain.plant_canaries(
        contract,
        shop.dataset(rows),
        "purchases",
        tmp_path,
        entity_column="user_id",
        trigger={"category": "CANARY"},
        entities=[1],
        episodes=3,
        start=100,
        stop=200,
    )
    planted = [row["purchase_id"] for row in copy.tables["purchases"].rows]
    assert len(set(planted)) == len(planted) == 5
    assert planted[:2] == keys and answer["key"].to_pylist() == planted[2:]
    assert answer.schema.field("key").type == pa.string()
    for row in copy.tables["purchases"].rows[2:]:
        assert row["category"] == "CANARY"
    with kp.prepare(contract, copy, kp.InMemoryEngine()) as plan:  # keys must be unique
        with plan.materialize([kp.SampleRequest("s", 1, 300, split="train")], fit_split="train"):
            pass


def test_canary_columns_and_values_are_checked_before_anything_is_planted(tmp_path):
    options = {"entity_column": "user_id", "entities": [1], "episodes": 1}
    data = shop.dataset(shop.tables())
    with pytest.raises(ValueError, match=r"trigger sets \['catgory'\]"):
        explain.plant_canaries(
            shop.contract(), data, "purchases", tmp_path, trigger={"catgory": "x"}, **options
        )
    with pytest.raises(ValueError, match="outcome"):
        explain.plant_canaries(
            shop.contract(),
            data,
            "purchases",
            tmp_path,
            trigger={"category": "x"},
            outcome={"amount": "not a number"},
            **options,
        )
    assert not any(tmp_path.iterdir())
