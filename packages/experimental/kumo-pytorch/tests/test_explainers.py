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


class LinearCategory(torch.nn.Module):
    """Sums a weight per category ID over real events; weight ``i`` is ``i``, so IG is exact."""

    def __init__(self, size):
        super().__init__()
        self.category = torch.nn.Embedding(size, 1)
        with torch.no_grad():
            self.category.weight[:, 0] = torch.arange(size, dtype=torch.float32)

    def forward(self, batch):
        recent = batch.inputs["recent"]
        return (self.category(recent["category"]["values"]).squeeze(-1) * recent["valid"]).sum(1)


def _bound(engine, contract, tmp_path):
    """The shop data on ``engine``, with every user anchored at ``AT`` for training."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    tables = shop.tables()
    users = sorted({r.entity_id for r in shop.anchors(AT, split="train")})
    if engine == "in_memory":
        return shop.dataset(tables), shop.anchors(AT, split="train"), kp.InMemoryEngine()
    types = {t.name: t for t in contract.schema.tables}
    sources = {}
    for name, rows in tables.items():
        schema = pa.schema([(c, d.to_arrow()) for c, d in types[name].columns.items()])
        pq.write_table(pa.Table.from_pylist(rows, schema), tmp_path / f"{name}.parquet")
        sources[name] = kp.Parquet(str(tmp_path / f"{name}.parquet"))
    anchors = {"id": users, "at": [AT] * len(users), "split": ["train"] * len(users)}
    pq.write_table(pa.table(anchors), tmp_path / "anchors.parquet")
    table = kp.AnchorTable(kp.Parquet(str(tmp_path / "anchors.parquet")), "id", "at", split="split")
    return kp.Dataset(sources), table, kp.DiskGraphEngine()


def _by_hand(task, request, mask):
    """One anchor's score, baseline score and IG per purchase for `LinearCategory`, by hand."""
    (batch,) = task.perturb(request, [], output_format="model", provenance=True)
    recent = batch.inputs["recent"]
    ids = recent["category"]["values"][0].tolist()
    valid = recent["valid"][0].tolist()
    events = batch.metadata["provenance"].events["recent"].to_pylist()
    keys = {r["position"]: r["key"] for r in events if not r["excluded"]}
    rows = {keys[p]: float(i - mask) for p, (i, v) in enumerate(zip(ids, valid)) if v}
    score = float(sum(i for i, v in zip(ids, valid) if v))
    return score, score - sum(rows.values()), rows


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
@pytest.mark.parametrize(
    "batching",
    [
        pytest.param(
            kp.Batching(max_samples=16, bucket_by_length=True, length_input="recent"), id="bucketed"
        ),
        pytest.param(
            kp.Batching(max_samples=16, max_tokens=8, length_input="recent"), id="token-budget"
        ),
    ],
)
def test_integrated_gradients_follow_each_batch_s_anchors(engine, batching, tmp_path):
    """Length bucketing reorders anchors and a token budget splits them; IG keeps each its own."""
    from dataclasses import replace

    if engine == "diskgraph":
        pytest.importorskip("diskgraph")
    contract = _contract()
    contract = replace(contract, batch=replace(contract.batch, batching=batching))
    dataset, anchors, engine_ = _bound(engine, contract, tmp_path)
    requests = [kp.SampleRequest(f"u{user}", user, AT) for user in (9, 6, 4, 3)]
    with kp.prepare(contract, dataset, engine_) as plan:
        with plan.materialize(anchors, fit_split="train") as task:
            size = task.output_schema["inputs"]["recent"]["category"]["vocabulary_size"]
            adapter = explain.ModuleAdapter(LinearCategory(size).eval(), ["score"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", kp.MaskBaselineWarning)
                baselines = kp.Baselines(task, fields={("recent", "category"): kp.Mask()})
            mask = baselines.mask_id("recent", "category")
            batches = task.perturb_many([(r, []) for r in requests], output_format="model")
            layout = [list(b.metadata["anchors"]) for b in batches]
            assert layout != [[0, 1, 2, 3]]  # the batches do reorder or split the anchors
            records = explain.integrated_gradients(
                adapter, task, requests, baselines, steps=4, faithfulness=False, batch_size=2
            )
            for request, record in zip(requests, records, strict=True):
                score, baseline, rows = _by_hand(task, request, mask)
                assert record.sample_id == request.sample_id
                assert record.prediction == pytest.approx(score)
                assert record.baseline_score == pytest.approx(baseline)
                got = {a.label: a.value for a in record.attributions if a.unit == ROWS}
                assert {k: v for k, v in got.items() if k in rows} == pytest.approx(rows)
                assert abs(record.residual) < 1e-9


def test_integrated_gradients_attribute_a_null_field_to_its_row(task):
    """A real purchase with no category moves from the mask to the missing ID; padding does not."""
    server = ServingAssembler(task.to_artifact())
    rows = shop.rows_for(USER, AT)
    null = rows["purchases"][0]["purchase_id"]
    rows["purchases"][0]["category"] = None
    (batch,) = server.perturb(rows, REQUEST, [], output_format="model")
    recent = batch.inputs["recent"]
    assert recent["valid"][0, 0] and not recent["category"]["valid"][0, 0]
    size = task.output_schema["inputs"]["recent"]["category"]["vocabulary_size"]
    adapter = explain.ModuleAdapter(LinearCategory(size).eval(), ["score"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kp.MaskBaselineWarning)
        baselines = kp.Baselines(task, fields={("recent", "category"): kp.Mask()})
    mask = baselines.mask_id("recent", "category")
    ids = recent["category"]["values"][0].tolist()
    real = recent["valid"][0].tolist()
    (record,) = explain.integrated_gradients(
        adapter, server, REQUEST, baselines, rows=rows, steps=1, faithfulness=False
    )
    assert record.prediction == sum(i for i, v in zip(ids, real) if v)
    assert record.baseline_score == mask * sum(real)
    values = _values(record)
    assert values[null] == ids[0] - mask  # the missing ID's weight minus the mask's
    assert record.residual == pytest.approx(0, abs=1e-9)


def test_integrated_gradients_of_an_entity_column(task):
    """An entity value names its column without a table; IG puts it in the column's unit."""

    class LinearSegment(torch.nn.Module):
        def __init__(self, size):
            super().__init__()
            self.segment = torch.nn.Embedding(size, 1)
            with torch.no_grad():
                self.segment.weight[:, 0] = torch.arange(size, dtype=torch.float32)

        def forward(self, batch):
            return self.segment(batch.inputs["user"]["segment"]["values"]).reshape(-1)

    size = task.output_schema["inputs"]["user"]["segment"]["vocabulary_size"]
    adapter = explain.ModuleAdapter(LinearSegment(size).eval(), ["score"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kp.MaskBaselineWarning)
        baselines = kp.Baselines(task, fields={("user", "segment"): kp.Mask()})
    (batch,) = task.perturb(REQUEST, [], output_format="model")
    segment = int(batch.inputs["user"]["segment"]["values"][0])
    (record,) = explain.integrated_gradients(
        adapter, task, REQUEST, baselines, steps=2, faithfulness=False
    )
    (column,) = [a for a in record.attributions if a.unit == "users.segment"]
    assert column.value == segment - baselines.mask_id("user", "segment")
    assert record.residual == pytest.approx(0, abs=1e-9)


def test_an_anchor_with_no_players_has_an_empty_explanation(task):
    """A cold-start anchor (no purchases yet) has no row players; its score is its baseline."""
    request = kp.SampleRequest("cold", USER, 0)
    for method in (explain.kernel_shap, explain.leave_one_out):
        (record,) = method(Counter(), task, request, players=ROWS)
        assert record.attributions == ()
        assert record.prediction == 0.0
        check = record.parameters["faithfulness"]
        assert check["curves"]["attribution"] == (0.0,)
    (record,) = explain.kernel_shap(Counter(), task, request, players=ROWS)
    assert record.baseline_score == 0.0 and record.residual == 0.0


@pytest.mark.parametrize("budget", [2, 3])
def test_kernel_shap_refuses_a_budget_too_small_to_sample(task, budget):
    model = shop.ActivityModel(task.output_schema).eval()
    adapter = explain.ModuleAdapter(model, ["active"])
    with pytest.raises(ValueError, match=f"budget {budget} cannot sample"):
        explain.kernel_shap(adapter, task, REQUEST, budget=budget, exact=0)
    (record,) = explain.kernel_shap(adapter, task, REQUEST, budget=4, exact=0, faithfulness=False)
    assert record.parameters["coalitions"] <= 4


class ContextCounter:
    """The 7-day count plus the request's ``offset`` metadata, which a request carries."""

    output_names = ("score",)

    def score(self, batch):
        offsets = torch.tensor([m.get("offset", 0.0) for m in batch.metadata["request_metadata"]])
        week = batch.inputs["week"]["week"]["values"].float().reshape(-1)
        return (week + offsets).reshape(-1, 1)


def test_the_deletion_check_scores_the_explained_requests(task):
    """The check starts at the record's own prediction: the request keeps its metadata."""
    request = kp.SampleRequest("context", USER, AT, metadata={"offset": 100.0})
    counted = sum(_in_week().values())
    for method in (explain.kernel_shap, explain.leave_one_out):
        (record,) = method(ContextCounter(), task, request, players=ROWS)
        curve = record.parameters["faithfulness"]["curves"]["attribution"]
        assert record.prediction == curve[0] == 100.0 + counted
        assert curve[-1] == 100.0  # every purchase deleted, the offset stays
    bare = explain.kernel_shap(ContextCounter(), task, request, players=ROWS, faithfulness=False)
    checked = explain.deletion_check(ContextCounter(), task, bare, [request], players=ROWS)
    assert checked[0].parameters["faithfulness"]["curves"]["attribution"][0] == 100.0 + counted
    other = kp.SampleRequest("context", USER + 1, AT)
    with pytest.raises(ValueError, match="its record for"):
        explain.deletion_check(ContextCounter(), task, bare, [other], players=ROWS)
