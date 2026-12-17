# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model adapter protocol, its gradients, the provenance decoder and the Captum/SHAP bridges."""

from __future__ import annotations

import itertools
import math
import sys
import types

import numpy as np
import pytest
import torch
from torch import nn

import kumo.pytorch as kp
from kumo.pytorch import explain
from kumo.pytorch.architectures import for_classification
from kumo.pytorch.models.protocols import LabeledBatch
from kumo.pytorch.serving import ServingAssembler
from tests import lifecycle_app as shop
from tests import test_candidates, test_provenance
from tests.reference_models.architecture_definitions import CLASSIFICATION_TASKS
from tests.reference_models.fixtures import _tables, architecture_for, model_task, requests_for

PATHS = (("user", "purchases_so_far", "values"), ("recent", "amount", "values"))
EMBEDDINGS = ("segment", "category", *PATHS)
USER = 5  # two purchases before TRAIN_AT, keys 19 and 20


@pytest.fixture(scope="module")
def shop_task():
    torch.manual_seed(0)
    training = shop.anchors(shop.TRAIN_AT, split="train")
    with kp.prepare(shop.contract(), shop.dataset(shop.tables()), kp.InMemoryEngine()) as plan:
        with plan.materialize(training, fit_split="train") as task:
            yield task


@pytest.fixture
def model(shop_task):
    torch.manual_seed(0)
    return shop.ActivityModel(shop_task.output_schema).eval()


REQUEST = kp.SampleRequest("u5", USER, shop.TRAIN_AT)
VARIANTS = [
    [kp.SetCell("users", USER, "segment", "loyal")],
    [kp.DeleteRows("purchases", [19])],
    [kp.SetCell("purchases", 20, "amount", 500.0)],
]


def _variants(task, **options) -> kp.Batch:
    (batch,) = task.perturb(REQUEST, VARIANTS, **options)
    return batch


def test_a_user_model_scores_every_variant_of_one_anchor_in_one_call(shop_task, model):
    adapter = explain.ModuleAdapter(model, ["active"])
    assert isinstance(adapter, explain.ModelAdapter)
    assert isinstance(adapter, explain.GradientAdapter)
    batch = _variants(shop_task)
    scores = adapter.score(batch)
    assert scores.shape == (4, 1) and not scores.requires_grad
    alone = [adapter.score(b) for b in shop_task.perturb(REQUEST, VARIANTS, batch_size=1)]
    torch.testing.assert_close(scores, torch.cat(alone))
    with torch.no_grad():
        torch.testing.assert_close(scores[:, 0], model(batch))
    assert len(set(scores[:, 0].tolist())) == 4  # every edit moves the score


def test_any_object_with_scores_and_names_is_a_model_adapter(shop_task):
    class Constant:
        output_names = ("a", "b")

        def score(self, batch):
            return torch.zeros(batch.batch_size, 2)

    assert isinstance(Constant(), explain.ModelAdapter)
    assert not isinstance(Constant(), explain.GradientAdapter)


@pytest.mark.parametrize("name", tuple(CLASSIFICATION_TASKS))
def test_reference_architectures_score_perturb_batches_without_user_code(name):
    with model_task(name, targets=False) as task:
        torch.manual_seed(0)
        architecture = architecture_for(task, name)
        model = for_classification(architecture, CLASSIFICATION_TASKS[name]).eval()
        features = None
        tabular = CLASSIFICATION_TASKS[name].tabular_fusion
        if tabular is not None:

            def features(batch):
                return {
                    "tabular_numerical": torch.zeros(batch.batch_size, 4),
                    "tabular_categorical": torch.zeros(batch.batch_size, 2, dtype=torch.long),
                }

        request = requests_for(name)[0]
        server = ServingAssembler(task.to_artifact())
        (traced,) = server.perturb(_tables(), request, [], provenance=True)
        first = next(iter(traced.metadata["provenance"].events.values()))
        edit = kp.DeleteRows(first["table"][0].as_py(), [first["key"][0].as_py()])
        (batch,) = server.perturb(_tables(), request, [[edit]])
        assert batch.metadata["edits"]["applied"].to_pylist() == [True]

        adapter = explain.for_architecture(model, architecture.adapt, features=features)
        scores = adapter.score(batch)
        assert adapter.output_names == ("class_0", "class_1")
        labeled = LabeledBatch(
            architecture.adapt(batch),
            torch.zeros(2, dtype=torch.long),
            features(batch) if features else {},
        )
        with torch.no_grad():
            expected = model(labeled).predictions["class_logits"]
        torch.testing.assert_close(scores, expected)
        assert not torch.equal(scores[0], scores[1])

        embeddings = adapter.embed(batch)
        assert embeddings
        torch.testing.assert_close(adapter.score_from_embeddings(batch, embeddings), scores)

        encoder = explain.for_architecture(
            architecture.model.eval(), architecture.adapt, readout="entity"
        )
        assert encoder.score(batch).shape == (2, 24)


def test_training_mode_is_refused(shop_task, model):
    adapter = explain.ModuleAdapter(model, ["active"], embeddings=EMBEDDINGS)
    batch = _variants(shop_task)
    embeddings = adapter.embed(batch)
    model.head.train()  # one submodule left in training mode is enough
    for call in (
        lambda: adapter.score(batch),
        lambda: adapter.embed(batch),
        lambda: adapter.score_from_embeddings(batch, embeddings),
    ):
        with pytest.raises(RuntimeError, match=r"inference mode.*model.eval\(\).*head"):
            call()
    model.eval()
    assert adapter.score(batch).shape == (4, 1)


def test_scores_are_checked_against_the_batch_and_output_names(shop_task, model):
    batch = _variants(shop_task)
    with pytest.raises(ValueError, match=r"shape \(4, 1\); expected \(4, 2\)"):
        explain.ModuleAdapter(model, ["a", "b"]).score(batch)
    with pytest.raises(ValueError, match="unique"):
        explain.ModuleAdapter(model, ["a", "a"])
    with pytest.raises(ValueError, match="no submodule 'missing'"):
        explain.ModuleAdapter(model, ["a"], embeddings=["missing"])
    adapter = explain.ModuleAdapter(model, ["a"], embeddings=EMBEDDINGS)
    embeddings = adapter.embed(batch)
    with pytest.raises(KeyError, match="unknown embedding"):
        adapter.score_from_embeddings(batch, {"head": embeddings["segment"]})
    with pytest.raises(ValueError, match="has shape"):
        adapter.score_from_embeddings(batch, {"segment": embeddings["segment"][:2]})
    with pytest.raises(ValueError, match=r"called 1 times"):
        adapter.score_from_embeddings(batch, {"category[1]": embeddings["category"]})
    with pytest.raises(TypeError, match="not float"):
        explain.ModuleAdapter(model, ["a"], embeddings=[("user", "segment", "values")]).embed(batch)


def test_embeddings_name_their_batch_inputs(shop_task, model):
    adapter = explain.ModuleAdapter(model, ["active"], embeddings=EMBEDDINGS)
    batch = _variants(shop_task)
    embeddings = adapter.embed(batch)
    assert embeddings.paths == {
        "segment": ("user", "segment", "values"),
        "category": ("recent", "category", "values"),
        "user.purchases_so_far.values": PATHS[0],
        "recent.amount.values": PATHS[1],
    }
    assert embeddings["category"].shape == (4, 2, 8)
    with torch.no_grad():
        torch.testing.assert_close(
            embeddings["category"], model.category(batch.inputs["recent"]["category"]["values"])
        )
    # The default is every nn.Embedding.
    assert set(explain.ModuleAdapter(model, ["active"]).embed(batch)) == {"segment", "category"}


def test_gradients_through_embeddings_match_autograd_on_the_full_model(shop_task, model):
    adapter = explain.ModuleAdapter(model, ["active"], embeddings=EMBEDDINGS)
    batch = _variants(shop_task)
    embeddings = adapter.embed(batch)
    leaves = {name: tensor.clone().requires_grad_(True) for name, tensor in embeddings.items()}
    scores = adapter.score_from_embeddings(batch, leaves)
    torch.testing.assert_close(scores, adapter.score(batch))
    ours = torch.autograd.grad(scores.sum(), list(leaves.values()))

    # Reference: plain autograd on the unmodified model, retaining the module outputs.
    captured = {}
    handles = [
        getattr(model, name).register_forward_hook(
            lambda module, args, output, name=name: captured.setdefault(name, output)
        )
        for name in ("segment", "category")
    ]
    inputs = {
        "user": {**batch.inputs["user"]},
        "recent": {**batch.inputs["recent"]},
    }
    floats = {}
    for path in PATHS:
        node = {**inputs[path[0]][path[1]]}
        node["values"] = floats[".".join(path)] = node["values"].clone().requires_grad_(True)
        inputs[path[0]][path[1]] = node
    try:
        reference = model(kp.Batch(inputs, batch.targets, batch.metadata))
    finally:
        for handle in handles:
            handle.remove()
    expected = torch.autograd.grad(
        reference.sum(), [captured["segment"], captured["category"], *floats.values()]
    )
    for got, want in zip(ours, expected, strict=True):
        torch.testing.assert_close(got, want)


def _integrated_gradients(function, output: int, steps: int):
    """Midpoint-rule integrated gradients from a zero baseline, stacking steps like Captum."""

    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    scaled = [
        torch.cat([alpha * x for alpha in alphas]).requires_grad_(True) for x in function.inputs
    ]
    grads = torch.autograd.grad(function(*scaled)[:, output].sum(), scaled)
    return [
        g.reshape(steps, *x.shape).mean(0) * x for g, x in zip(grads, function.inputs, strict=True)
    ]


def test_integrated_gradients_through_the_adapter_are_complete(shop_task, model):
    model.head[1] = nn.Tanh().eval()  # smooth, so the midpoint rule converges fast
    adapter = explain.ModuleAdapter(model, ["active"], embeddings=EMBEDDINGS)
    batch = _variants(shop_task, provenance=True)
    function = explain.DenseFunction(adapter, batch)
    attributions = _integrated_gradients(function, 0, steps=256)
    table = function.decode(attributions)
    with torch.no_grad():
        delta = (function(*function.inputs) - function(*map(torch.zeros_like, function.inputs)))[
            :, 0
        ]
    samples = np.array(table["sample"].to_pylist())
    values = np.array(table["attribution"].to_pylist())
    for sample in range(batch.batch_size):
        assert values[samples == sample].sum() == pytest.approx(float(delta[sample]), abs=1e-4)
    assert values[samples == 0].sum() != pytest.approx(0.0, abs=1e-3)


def test_decode_names_the_source_rows_of_padded_packed_and_nested_inputs(tmp_path):
    engines = ["in_memory"]
    try:
        import diskgraph  # noqa: F401

        engines.append("diskgraph")
    except ImportError:
        pass
    events = {}
    for name in ("orders", "visits"):
        for row in test_provenance.TABLES[name].to_pylist():
            if row["time"].timestamp() <= test_provenance.AT:
                events.setdefault(row["user"], []).append((row["time"], name, row))
    expected_last3 = {
        index: [(t, str(row["id"])) for _, t, row in sorted(events[user], key=lambda e: e[0])][-3:]
        for index, user in enumerate((1, 2))
    }
    expected_orders = {
        index: [row["id"] for _, table, row in sorted(events[user]) if table == "orders"]
        for index, user in enumerate((1, 2))
    }
    rows = {  # provenance keys are strings when one input reads int and string keys
        (name, str(row["id"])): row
        for name in ("orders", "visits")
        for row in test_provenance.TABLES[name].to_pylist()
    }
    for engine in engines:
        formats = ("inspectable", "model") if engine == "diskgraph" else ("inspectable",)
        for output_format in formats:
            (batch,) = test_provenance._batches(
                test_provenance._contract(),
                engine,
                tmp_path / engine / output_format,
                provenance=True,
                output_format=output_format,
            )
            leaves = {
                "history.value.values": batch.inputs["history"]["value"]["values"],
                "stream": batch.inputs["stream"]["value_ids"],
                "nested": batch.inputs["nested"]["value_ids"],
            }
            paths = {"stream": ("stream", "value_ids"), "nested": ("nested", "value_ids")}
            table = explain.decode(batch, {n: t.double() for n, t in leaves.items()}, paths)
            records = [r for r in table.to_pylist() if r["valid"]]

            history = [r for r in records if r["name"] == "history.value.values"]
            for sample in (0, 1):
                got = [(r["table"], r["key"]) for r in history if r["sample"] == sample]
                assert got == expected_last3[sample], (engine, output_format)
            for r in history:  # the decoded row holds the value the model saw
                assert r["attribution"] == rows[(r["table"], r["key"])]["value"]
                assert r["field"] == "value" and r["kind"] == "event"

            stream = [r for r in records if r["name"] == "stream"]
            kind_ids = {}
            for r in stream:
                assert r["column"] == f"{r['table']}.{r['field']}"
                if r["field"] == "kind":
                    kind = rows[(r["table"], r["key"])]["kind"]
                    assert kind_ids.setdefault(kind, r["attribution"]) == r["attribution"]
            assert len(set(kind_ids.values())) == len(kind_ids)  # one ID per kind
            for sample in (0, 1):
                keys = sorted({(r["table"], r["key"]) for r in stream if r["sample"] == sample})
                assert keys == sorted(expected_last3[sample])

            nested = [r for r in records if r["name"] == "nested"]
            for sample in (0, 1):
                got = [r["key"] for r in nested if r["sample"] == sample]
                assert got == expected_orders[sample]
            nested_ids = {}
            for r in nested:
                kind = rows[("orders", str(r["key"]))]["kind"]
                assert nested_ids.setdefault(kind, r["attribution"]) == r["attribution"]
                assert r["column"] == "orders.kind"
            assert len(set(nested_ids.values())) == len(nested_ids)


def test_decode_entity_values_and_requires_provenance(shop_task, model):
    adapter = explain.ModuleAdapter(model, ["active"], embeddings=EMBEDDINGS)
    batch = _variants(shop_task, provenance=True)
    embeddings = adapter.embed(batch)
    table = explain.decode(batch, embeddings, embeddings.paths)
    segment = [r for r in table.to_pylist() if r["name"] == "segment"]
    assert [(r["sample"], r["table"], r["key"], r["column"]) for r in segment] == [
        (s, "users", USER, "segment") for s in range(4)
    ]
    count = [r for r in table.to_pylist() if r["name"] == "user.purchases_so_far.values"]
    assert {(r["table"], r["operation"]) for r in count} == {("purchases", "count")}
    amounts = [r for r in table.to_pylist() if r["name"] == "recent.amount.values" and r["valid"]]
    assert [(r["sample"], r["key"]) for r in amounts] == [
        (0, 19),
        (0, 20),
        (1, 19),
        (1, 20),
        (2, 20),  # purchase 19 deleted
        (3, 19),
        (3, 20),
    ]
    with pytest.raises(ValueError, match="provenance=True"):
        explain.decode(_variants(shop_task), embeddings, embeddings.paths)
    with pytest.raises(ValueError, match="not computed from a batch input"):
        explain.positions(batch, {"x": None})
    with pytest.raises(ValueError, match="must start with"):
        explain.decode(batch, {"segment": torch.zeros(3)}, embeddings.paths)


@pytest.fixture
def fake_captum(monkeypatch):
    class IntegratedGradients:
        def __init__(self, forward_func):
            self.forward_func = forward_func

        def attribute(self, inputs, target=0, n_steps=50):
            return tuple(_integrated_gradients(self.forward_func, target, n_steps))

    attr = types.ModuleType("captum.attr")
    attr.IntegratedGradients = IntegratedGradients
    captum = types.ModuleType("captum")
    captum.attr = attr
    monkeypatch.setitem(sys.modules, "captum", captum)
    monkeypatch.setitem(sys.modules, "captum.attr", attr)


def test_captum_bridge_with_a_stand_in_for_captum(shop_task, model, fake_captum):
    # Captum is not installed in the test environment; the stand-in follows its
    # forward_func contract, including stacking integration steps on dim 0.
    model.head[1] = nn.Tanh().eval()
    adapter = explain.ModuleAdapter(model, ["active"], embeddings=EMBEDDINGS)
    batch = _variants(shop_task, provenance=True)
    table = explain.captum_attribute(adapter, batch, output="active", n_steps=128)
    assert table.column_names[-1] == "attribution"
    with torch.no_grad():
        scores = adapter.score(batch)[:, 0]
        zeros = {n: torch.zeros_like(t) for n, t in adapter.embed(batch).items()}
        baseline = adapter.score_from_embeddings(batch, zeros)[:, 0]
    samples = np.array(table["sample"].to_pylist())
    values = np.array(table["attribution"].to_pylist())
    for sample in range(batch.batch_size):
        assert values[samples == sample].sum() == pytest.approx(
            float(scores[sample] - baseline[sample]), abs=1e-3
        )


def test_bridges_explain_the_missing_library(shop_task, model, monkeypatch):
    monkeypatch.setitem(sys.modules, "captum", None)
    monkeypatch.setitem(sys.modules, "shap", None)
    adapter = explain.ModuleAdapter(model, ["active"])
    batch = _variants(shop_task, provenance=True)
    with pytest.raises(ImportError, match="pip install captum"):
        explain.captum_attribute(adapter, batch)
    with pytest.raises(ImportError, match="pip install shap"):
        explain.shap_attribute(adapter, batch, 0)


@pytest.fixture(params=["list", "array"])
def fake_shap(monkeypatch, request):
    """Exact Shapley values by enumeration, returned in either SHAP output format."""

    class KernelExplainer:
        def __init__(self, function, background):
            self.function, self.background = function, background

        def shap_values(self, instance):
            features = instance.shape[1]
            values = np.zeros((features, self.function(instance).shape[1]))
            for i in range(features):
                others = [j for j in range(features) if j != i]
                for size in range(features):
                    weight = (
                        math.factorial(size)
                        * math.factorial(features - size - 1)
                        / math.factorial(features)
                    )
                    for subset in itertools.combinations(others, size):
                        mask = np.zeros((1, features))
                        mask[0, list(subset)] = 1
                        without = self.function(mask)[0]
                        mask[0, i] = 1
                        values[i] += weight * (self.function(mask)[0] - without)
            if request.param == "list":
                return [values[None, :, k] for k in range(values.shape[1])]
            return values[None]

    shap = types.ModuleType("shap")
    shap.KernelExplainer = KernelExplainer
    monkeypatch.setitem(sys.modules, "shap", shap)


def test_shap_bridge_with_a_stand_in_for_shap(shop_task, model, fake_shap):
    adapter = explain.ModuleAdapter(model, ["active"], embeddings=EMBEDDINGS)
    batch = _variants(shop_task, provenance=True)
    table = explain.shap_attribute(adapter, batch, 2)
    # Sample 2 deleted purchase 19: the segment, the count, and purchase 20's two fields.
    assert [(r["name"], r["key"]) for r in table.to_pylist()] == [
        ("segment", USER),
        ("category", 20),
        ("user.purchases_so_far.values", USER),
        ("recent.amount.values", 20),
    ]
    function = explain.MaskFunction(adapter, batch, 2)
    full, empty = function(function.instance)[0, 0], function(function.background)[0, 0]
    assert full == pytest.approx(float(adapter.score(batch)[2, 0]), abs=1e-6)
    assert sum(table["attribution"].to_pylist()) == pytest.approx(full - empty, abs=1e-6)


def test_candidate_adapter_scores_each_candidate_slot():
    class Ranker(nn.Module):
        def forward(self, batch):
            return batch.inputs["items"]["prior_views"]["values"]

    contract = test_candidates._contract()
    requests = test_candidates.REQUESTS
    with test_candidates.PLANS.prepare(contract, requests) as plan:
        batch = next(plan.request_batches(requests, batch_size=2))
    adapter = explain.CandidateAdapter(
        Ranker().eval(), input="items", candidate_set="items", max_candidates=3
    )
    assert adapter.output_names == ("candidate_0", "candidate_1", "candidate_2")
    scores = adapter.score(batch)
    assert torch.equal(scores.isnan(), torch.tensor([[False, False, True], [False, True, True]]))
    assert scores[0, :2].tolist() == [1.0, 2.0] and scores[1, 0].item() == 0.0
    assert adapter.candidate_ids(batch) == ((10, 11), (12,))
    with pytest.raises(ValueError, match="max_candidates is 1"):
        explain.CandidateAdapter(
            Ranker().eval(), input="items", candidate_set="items", max_candidates=1
        ).score(batch)
