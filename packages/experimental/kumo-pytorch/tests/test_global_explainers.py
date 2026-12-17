# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Permutation importance and effect curves, against scoring a rewritten copy of the data."""

from __future__ import annotations

import hashlib

import numpy as np
import pyarrow as pa
import pytest
import torch

from kumo.pytorch import api, explain
from kumo.pytorch.interventions import DropTable, Permute
from tests.test_interventions import _binding, _contract, _physical, _reference, _tables

AGE, TOTAL, KINDS = 0.05, 0.2, 1.0


class Linear:
    """A score linear in the profile's age, 7-day order total and count of visit kinds."""

    output_names = ("score",)

    def score(self, batch):
        p = batch.inputs["profile"]
        values = (
            AGE * p["age"]["values"].double()
            + TOTAL * p["recent_total"]["values"].double()
            + KINDS * p["visit_kinds"]["values"].double()
        )
        return values.unsqueeze(1)


def neg_mse(labels, scores):
    return -float(np.mean((labels - scores) ** 2))


def parity(batch):
    return np.array([int(e) % 2 for e in batch.metadata["entity_ids"]], dtype=float) * 4


def _scores(batches):
    with torch.no_grad():
        return {
            str(sid): float(value)
            for batch in batches
            for sid, value in zip(
                batch.metadata["sample_ids"], Linear().score(batch)[:, 0].tolist(), strict=True
            )
        }


@pytest.fixture(params=["in_memory", "diskgraph"], scope="module")
def setup(request, tmp_path_factory):
    engine = request.param
    tables = _tables()
    dataset, anchors, bound = _binding(engine, tables, tmp_path_factory.mktemp(engine))
    with api.prepare(_contract(), dataset, bound) as plan:
        with plan.materialize(anchors, fit_split="train") as task:
            yield engine, tables, task


def _copy_scores(setup, data, tmp_path):
    engine, _, task = setup
    return _scores(_reference(engine, data, task.fitted_state, tmp_path))


def test_permutation_importance_equals_scoring_rewritten_copies(setup, tmp_path):
    engine, tables, task = setup
    seeds = (0, 1)
    (record,) = explain.permutation_importance(
        Linear(), task, metric=neg_mse, labels=parity, seeds=seeds, bucket="10d"
    )
    assert record.scope == "global" and record.method == "permutation_importance"
    groups = record.parameters["groups"]
    values = {name: a.value for name, a in zip(groups, record.attributions, strict=True)}
    # Keys, clocks and relation keys are not permuted; window time columns neither (view).
    assert {"column:users.id", "column:orders.time", "column:orders.user"} <= set(
        record.parameters["skipped"]
    )
    # Columns the score never reads have no importance; age and the order totals do.
    assert values["column:users.segment"] == 0 and values["column:orders.kind"] == 0
    assert values["column:users.age"] > 0 and values["column:orders.value"] != 0
    # A unit permutes its column, or its table for a row unit; the same run is reused.
    assert values["unit:users.age"] == values["column:users.age"]
    assert values["unit:orders"] == values["table:orders"] != 0

    # Independent reference: the reported permutation applied to a copy by hand,
    # prepared from scratch with the fitted state, scored and measured.
    unchanged = _scores(task.batches(split="test", shuffle=False))
    order = sorted(unchanged)
    labels = {
        str(s): float(y)
        for b in task.batches(split="test", shuffle=False)
        for s, y in zip(b.metadata["sample_ids"], parity(b), strict=True)
    }
    truth = np.array([labels[s] for s in order])
    base = neg_mse(truth, np.array([unchanged[s] for s in order]))
    assert record.prediction == pytest.approx(base)
    checked = ["column:users.age", "column:orders.value", "table:visits"]
    for name in checked:
        detail = groups[name]
        (item,) = [
            Permute(**{k: v for k, v in i.items() if k != "kind"}) for i in detail["interventions"]
        ]
        for seed, run, drop in zip(seeds, detail["runs"], detail["drops"], strict=True):
            with task.intervene([item], split="test", seed=seed) as again:
                record_table, permutations = again.record, again.permutations
            donors = permutations[0]["donor_row"].to_numpy().astype(np.int64)
            assert run["record"][0]["donors"] == (
                "sha256:" + hashlib.sha256(np.ascontiguousarray(donors).tobytes()).hexdigest()
            )
            data = _physical(tables, [item], record_table, permutations)
            copy = _copy_scores(setup, data, tmp_path / f"{name}-{seed}")
            expected = base - neg_mse(truth, np.array([copy[s] for s in order]))
            assert drop == pytest.approx(expected, abs=1e-9)
        assert detail["mean"] == pytest.approx(np.mean(detail["drops"]))
        assert detail["std"] == pytest.approx(np.std(detail["drops"]))


def test_permutation_importance_of_named_groups(setup):
    _, _, task = setup
    (record,) = explain.permutation_importance(
        Linear(),
        task,
        metric=neg_mse,
        labels=parity,
        groups={
            "profile": [Permute("users", ("age", "segment"))],
            "no visits": DropTable("visits"),
        },
        seeds=(3,),
    )
    assert [a.label for a in record.attributions] == ["profile", "no visits"]
    dropped = record.parameters["groups"]["no visits"]
    assert dropped["interventions"] == ({"kind": "DropTable", "table": "visits"},)
    assert dropped["drops"] != (0.0,)
    # Records round-trip through Parquet and JSON.
    again = explain.Explanations.read_parquet(explain.Explanations([record]).parquet_bytes())
    assert again[0] == record
    assert explain.Explanations.from_json(explain.Explanations([record]).to_json())[0] == record


def test_effect_curves_equal_scoring_overridden_copies(setup, tmp_path):
    engine, tables, task = setup
    grid = [20, 33, 55]
    curves = explain.effect_curves(Linear(), task, "users", "age", grid=grid, bins=3)
    pdp, ale, *ice = curves
    assert (pdp.method, ale.method) == ("pdp", "ale") and {r.method for r in ice} == {"ice"}
    references = {}
    for value in sorted(set(grid) | set(ale.parameters["edges"])):
        data = dict(tables)
        users = data["users"]
        data["users"] = users.set_column(
            users.schema.get_field_index("age"), "age", pa.array([value] * len(users))
        )
        references[value] = _copy_scores(setup, data, tmp_path / f"age-{value}")
    for record in ice:
        got = {a.label: a.value for a in record.attributions}
        assert got == pytest.approx({v: references[v][str(record.sample_id)] for v in grid})
    assert [a.value for a in pdp.attributions] == pytest.approx(
        [np.mean(list(references[v].values())) for v in grid]
    )
    # The score is linear in age, so ALE rises by AGE per year between edges,
    # and is centered so its mean at the anchors' own ages is zero: it equals
    # AGE * (age - mean age), as the score minus its mean over the anchors does.
    edges = ale.parameters["edges"]
    effect = [a.value for a in ale.attributions]
    assert np.diff(effect) == pytest.approx(AGE * np.diff(edges))
    ages = dict(zip(tables["users"]["id"].to_pylist(), tables["users"]["age"].to_pylist()))
    observed = np.array([ages[record.entity_id] for record in ice], float)
    assert effect == pytest.approx(AGE * (np.array(edges) - observed.mean()))
    assert np.interp(observed, edges, effect).mean() == pytest.approx(0, abs=1e-9)
    assert sum(ale.parameters["counts"]) == len(ice)


def test_effect_curves_of_an_event_column(setup, tmp_path):
    engine, tables, task = setup
    pdp, *ice = explain.effect_curves(Linear(), task, "orders", "value", grid_size=3)
    grid = pdp.parameters["grid"]
    assert len(grid) == 3 and list(grid) == sorted(grid)
    data = dict(tables)
    orders = data["orders"]
    data["orders"] = orders.set_column(
        orders.schema.get_field_index("value"), "value", pa.array([grid[-1]] * len(orders))
    )
    reference = _copy_scores(setup, data, tmp_path / "orders")
    assert {str(r.sample_id): r.attributions[-1].value for r in ice} == pytest.approx(reference)
    with pytest.raises(ValueError, match="ALE needs a numeric column of the entity table"):
        explain.effect_curves(Linear(), task, "orders", "value", kinds=["ale"])
    curves = explain.effect_curves(Linear(), task, "users", "segment", kinds=["pdp"])
    assert [a.label for a in curves[0].attributions] == ["a", "b", "c"]


def test_rewrite_mode_gives_the_view_s_importance(setup):
    _, _, task = setup
    options = {"metric": neg_mse, "labels": parity, "seeds": (1,), "by": ["column"]}
    (view,) = explain.permutation_importance(Linear(), task, **options)
    (rewrite,) = explain.permutation_importance(Linear(), task, mode="rewrite", **options)
    shared = set(view.parameters["groups"]) & set(rewrite.parameters["groups"])
    assert "column:users.age" in shared
    for name in shared:
        assert rewrite.parameters["groups"][name]["mean"] == pytest.approx(
            view.parameters["groups"][name]["mean"], abs=1e-9
        )
    # Rewrite also permutes relation keys, which the view refuses.
    assert "column:orders.user" in rewrite.parameters["groups"]
    assert "column:orders.user" in view.parameters["skipped"]
