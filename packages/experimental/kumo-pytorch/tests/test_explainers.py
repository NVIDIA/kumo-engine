# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference explainers: KernelSHAP, leave-one-out, field Shapley, integrated gradients."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch

import kumo.pytorch as kp
from kumo.pytorch import explain
from kumo.pytorch.serving import ServingAssembler
from tests import lifecycle_app as shop
from tests.test_faithfulness import AT, DAY, USER, Counter, _contract, _history

REQUEST = kp.SampleRequest("u6", USER, AT)
ROWS = "purchases.row"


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


def _in_week(user=USER):
    return {r["purchase_id"]: float(AT - 7 * DAY < r["at"] <= AT) for r in _history(user)}


def _values(record):
    return {a.label: a.value for a in record.attributions}


@pytest.mark.parametrize("exact", [None, 0])
def test_kernel_shap_of_a_count_is_one_per_counted_row(task, exact):
    """The 7-day count is additive over rows: each counted row is worth 1, the rest 0."""
    (record,) = explain.kernel_shap(
        Counter(), task, REQUEST, players=ROWS, budget=64, exact=exact, seed=3
    )
    assert _values(record) == pytest.approx(_in_week())
    assert record.prediction == sum(_in_week().values())
    assert record.baseline_score == 0
    assert abs(record.residual) < 1e-9
    assert record.method == "kernel_shap" and record.additive
    assert record.parameters["exact"] is (exact is None)
    assert set(record.units) == {ROWS}
    assert all(a.unit == ROWS and a.keys == (a.label,) for a in record.attributions)


def test_leave_one_out_and_the_deletion_check(task):
    (record,) = explain.leave_one_out(Counter(), task, REQUEST, players=ROWS)
    assert _values(record) == pytest.approx(_in_week())
    assert record.residual is None
    check = record.parameters["faithfulness"]
    assert check["check"] == "deletion" and check["seeds"] == (0, 1, 2)
    assert set(check["area"]) == {"attribution", "newest_first", "random"}
    # Removing the counted rows first lowers the count fastest.
    assert check["area"]["attribution"] <= min(
        check["area"]["newest_first"], check["area"]["random"]
    )
    counted = int(sum(_in_week().values()))
    assert check["curves"]["attribution"][: counted + 1] == tuple(range(counted, -1, -1))
    assert len(check["curves"]) == 2 + 3


def test_several_anchors_in_one_call_equal_one_at_a_time(task, model):
    adapter = explain.ModuleAdapter(model, ["active"])
    requests = [kp.SampleRequest(f"u{user}", user, AT) for user in (4, 6, 9)]
    together = explain.kernel_shap(adapter, task, requests, budget=128, exact=0, seed=1)
    for request, record in zip(requests, together, strict=True):
        (alone,) = explain.kernel_shap(adapter, task, request, budget=128, exact=0, seed=1)
        # Batch composition can move the scores by float rounding only.
        assert [a.value for a in record.attributions] == pytest.approx(
            [a.value for a in alone.attributions], abs=1e-5
        )
        assert [a.label for a in record.attributions] == [a.label for a in alone.attributions]
        assert record.sample_id == request.sample_id and abs(record.residual) < 1e-6
    # Default players are the leaves: each purchase and the segment column.
    assert {a.unit for a in together[1].attributions} == {ROWS, "users.segment"}


def test_a_serving_assembler_gives_the_task_s_records(task, model):
    adapter = explain.ModuleAdapter(model, ["active"])
    server = ServingAssembler(task.to_artifact())
    rows = shop.rows_for(USER, AT)
    served = explain.kernel_shap(adapter, server, REQUEST, rows=rows, players=ROWS, budget=64)
    local = explain.kernel_shap(adapter, task, REQUEST, players=ROWS, budget=64)
    assert [a.value for a in served[0].attributions] == pytest.approx(
        [a.value for a in local[0].attributions], abs=1e-6
    )
    assert served[0].identity.contract == local[0].identity.contract
    with pytest.raises(ValueError, match="needs rows="):
        explain.kernel_shap(adapter, server, REQUEST)
    with pytest.raises(ValueError, match="rows= is for a ServingAssembler"):
        explain.kernel_shap(adapter, task, REQUEST, rows=rows)


def test_serving_explains_within_its_budget(task, model):
    adapter = explain.ModuleAdapter(model, ["active"])
    server = ServingAssembler(task.to_artifact())
    rows = shop.rows_for(USER, AT)

    def shapley(server, rows, request, budget):
        return explain.kernel_shap(adapter, server, request, rows=rows, budget=32, exact=0)[0]

    (batch,) = server.assemble(rows, [REQUEST], explain=shapley, explain_budget=200)
    (record,) = batch.metadata["explanations"]
    assert record.method == "kernel_shap" and abs(record.residual) < 1e-6
    with pytest.raises(ValueError, match="explain_budget"):
        server.assemble(rows, [REQUEST], explain=shapley, explain_budget=10)


def test_field_shapley_of_one_column_is_its_marginal_effect(task, model):
    adapter = explain.ModuleAdapter(model, ["active"])
    baselines = kp.Baselines(
        task, {("users", "segment"): kp.Marginal()}, dataset=shop.dataset(shop.tables())
    )
    (record,) = explain.field_shapley(adapter, task, REQUEST, baselines, draws=8)
    (attribution,) = record.attributions
    assert (attribution.unit, attribution.column) == ("users.segment", "segment")
    variants = [
        [
            kp.SetCell(
                "users", USER, "segment", baselines.value(REQUEST, "users", USER, "segment", draw=d)
            )
        ]
        for d in range(8)
    ]
    (batch,) = task.perturb(REQUEST, variants, output_format="model")
    scores = adapter.score(batch)[:, 0].double()
    assert attribution.value == pytest.approx(float(scores[0] - scores[1:].mean()), abs=1e-6)
    assert record.baselines[0]["baseline"] == "Marginal"
    assert record.parameters["draws"] == 8
    with pytest.raises(ValueError, match="no baseline"):
        explain.field_shapley(adapter, task, REQUEST, kp.Baselines(task))


def test_integrated_gradients_are_complete_and_sum_into_units(task, model):
    adapter = explain.ModuleAdapter(model, ["active"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kp.MaskBaselineWarning)
        baselines = kp.Baselines(task, fields={("recent", "category"): kp.Mask()})
    (record,) = explain.integrated_gradients(adapter, task, REQUEST, baselines, steps=256)
    assert record.parameters["embeddings"] == ("category",)
    gap = record.prediction - record.baseline_score
    assert abs(record.residual) < 1e-3 * max(1.0, abs(gap))
    rows = {a.label: a.value for a in record.attributions if a.unit == ROWS}
    assert set(rows) == set(_in_week())  # every purchase is a player, in the input or not
    # A hand-written IG over the category embedding gives the same total.
    (batch,) = task.perturb(REQUEST, [], output_format="model")
    x = model.category(batch.inputs["recent"]["category"]["values"]).detach()
    masked = torch.full_like(
        batch.inputs["recent"]["category"]["values"], baselines.mask_id("recent", "category")
    )
    b = model.category(masked).detach()
    total = 0.0
    for step in range(256):
        point = (b + (step + 0.5) / 256 * (x - b)).requires_grad_(True)
        score = adapter.score_from_embeddings(batch, {"category": point})[0, 0]
        (grad,) = torch.autograd.grad(score, point)
        total += float(((x - b) * grad).sum()) / 256
    assert math.fsum(a.value for a in record.attributions) == pytest.approx(total, abs=1e-5)


def test_records_round_trip_and_name_the_model(task, model, tmp_path):
    adapter = explain.ModuleAdapter(model, ["active"])
    records = explain.kernel_shap(adapter, task, REQUEST, budget=32, exact=0)
    assert records[0].identity == explain.ModelIdentity.of(task, model.state_dict())
    assert explain.Explanations.from_json(records.to_json()) == records
    records.write_parquet(tmp_path / "records.parquet")
    assert explain.Explanations.read_parquet(tmp_path / "records.parquet") == records


def test_refusals(task):
    with pytest.raises(ValueError, match="unknown player units"):
        explain.kernel_shap(Counter(), task, REQUEST, players="visits")
    units = {"all": kp.Unit("purchases"), "each": kp.Unit("purchases", each_row=True)}
    with pytest.raises(ValueError, match="players overlap"):
        explain.kernel_shap(Counter(), task, REQUEST, units=units, players=["all", "each"])
    with pytest.raises(ValueError, match="budget"):
        explain.kernel_shap(Counter(), task, REQUEST, budget=1)
    with pytest.raises(ValueError, match="distinct sample IDs"):
        explain.kernel_shap(Counter(), task, [REQUEST, REQUEST])


def test_sampled_coalitions_pair_each_with_its_complement():
    from kumo.pytorch.explain.explainers import _coalitions

    z, exact = _coalitions(20, 102, 10, seed=5)
    assert not exact and z.shape == (102, 20)
    half = (102 - 2) // 2
    assert (z[:half] == ~z[half : 2 * half]).all()
    assert not z[-2].any() and z[-1].all()
    again, _ = _coalitions(20, 102, 10, seed=5)
    assert (z == again).all()
    one, exact = _coalitions(1, 102, 0, seed=5)
    assert exact and one.tolist() == [[False], [True]]
    full, exact = _coalitions(4, 102, 10, seed=5)
    assert exact and len({tuple(row) for row in full}) == 16
    assert np.isclose(full.sum(), 4 * 8)
