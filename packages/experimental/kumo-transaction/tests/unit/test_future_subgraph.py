# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
import torch
from pydantic import ValidationError

from tfm.config import RecipeConfig
from tfm.contracts.graph import FutureSubgraphTargets, GraphAnchor, utc_us
from tfm.data.graph import FutureTargetTransform
from tfm.objectives.future_subgraph import FutureSubgraph


def target() -> FutureSubgraphTargets:
    now = datetime(2024, 1, 1, tzinfo=UTC)
    return FutureSubgraphTargets(
        tuple(GraphAnchor(str(i), str(i), now) for i in range(3)),
        torch.tensor([[0.0, 7.0, 9.0], [3.0, 7.0, 9.0], [8.0, float("nan"), 9.0]]),
        torch.tensor([[True, True, False], [True, True, False], [True, False, True]]),
        ("amount", "constant", "missing"),
        1,
        0,
        torch.tensor([utc_us(now) + 1] * 3),
        utc_us(now + timedelta(days=1)),
    )


def test_transform_train_statistics_schema_order_and_no_validation_refit() -> None:
    raw = target()
    fitted = FutureTargetTransform.fit(raw)
    assert fitted.selected == (0,)
    expected = torch.tensor([0.0, 3.0, 8.0]).log1p()
    torch.testing.assert_close(fitted.mean, expected.mean()[None])
    torch.testing.assert_close(fitted.scale, expected.std(correction=0)[None])
    normalized = fitted.apply(raw)
    torch.testing.assert_close(
        normalized.values[:, 0], (expected - expected.mean()) / expected.std(correction=0)
    )
    changed = replace(raw, values=torch.full_like(raw.values, 1000.0))
    fitted.apply(changed)
    torch.testing.assert_close(fitted.mean, expected.mean()[None])
    with pytest.raises(ValueError, match="schema/order"):
        fitted.apply(replace(raw, columns=tuple(reversed(raw.columns))))
    with pytest.raises(ValueError, match="nonconstant"):
        FutureTargetTransform.fit(replace(raw, values=torch.ones_like(raw.values)))


def test_masked_loss_uses_valid_entries_and_detached_targets() -> None:
    raw = target()
    prediction = torch.ones_like(raw.values, requires_grad=True)
    loss = FutureSubgraph().loss(prediction, raw)
    loss.backward()
    assert prediction.grad is not None
    assert prediction.grad[~raw.valid].count_nonzero() == 0
    assert float(loss.detach()) == pytest.approx(
        float((prediction.detach()[raw.valid] - raw.values[raw.valid]).square().mean())
    )
    with pytest.raises(ValueError, match="gradients"):
        replace(raw, values=raw.values.requires_grad_())


def graph_config(payload=None):
    return RecipeConfig.model_validate({"recipe_family": "graph", **(payload or {})})


def test_graph_configuration_refuses_unsupported_semantics() -> None:
    with pytest.raises(ValidationError, match="requires binary"):
        graph_config(
            {
                "model": {
                    "composition": {
                        "granularity": {"type": "gnn_sequence"},
                        "objective": "future_subgraph",
                    }
                }
            }
        )
    with pytest.raises(ValidationError):
        graph_config({"model": {"composition": {"objective": "next_event_fields"}}})
    with pytest.raises(ValidationError, match="eager"):
        graph_config({"training": {"backend": "ddp"}})
    with pytest.raises(ValidationError):
        graph_config({"evaluation": {"surprise": True}})


def test_shared_sampling_clock_and_repeated_root_contract_without_engine() -> None:
    from tfm.data.graph import GraphLink, GraphRow, GraphSampler, GraphTable, RelationalGraph

    now = datetime(2024, 1, 2, tzinfo=UTC)
    role = ("users", "events", "events")
    graph = RelationalGraph(
        (GraphTable("users", ("x",), immutable=True), GraphTable("events", ("x",))),
        (role,),
        (GraphRow("users", "u", {"x": 1.0}), GraphRow("events", "e", {"x": 2.0}, now, now)),
        (GraphLink(role, "u", "e", now),),
        frozenset({"fraud"}),
        now,
    )
    sampler = GraphSampler(graph, depth=1, fanout=2)
    anchors = (GraphAnchor("a", "u", now), GraphAnchor("b", "u", now))
    shared, disjoint = (
        sampler.sample(anchors, "users", sharing="shared"),
        sampler.sample(anchors, "users"),
    )
    assert len(shared.node_features["events"]) == 1
    assert len(disjoint.node_features["events"]) == 2
    assert shared.root_index.tolist() == [0, 0]
    assert shared.anchors == disjoint.anchors == anchors
    with pytest.raises(ValueError, match="identical cutoffs"):
        replace(shared, anchors=(anchors[0], replace(anchors[1], cutoff=now + timedelta(days=1))))
    with pytest.raises(ValueError, match="observation windows"):
        replace(shared, anchors=(anchors[0], replace(anchors[1], observation_start=now)))


def test_graph_mode_configuration_is_explicit() -> None:
    default = graph_config()
    assert default.training.objective == default.model.composition.objective == "binary"
    assert default.model.composition.attention == "sdpa"
    assert default.model.composition.granularity.trim
    with pytest.raises(ValidationError, match="must equal"):
        graph_config({"training": {"objective": "future_subgraph"}})
    hybrid = graph_config(
        {
            "model": {"composition": {"granularity": {"type": "gnn_sequence"}}},
            "training": {"objective": "future_subgraph"},
        }
    )
    assert hybrid.model.composition.objective == "binary"
    with pytest.raises(ValidationError, match="requires binary"):
        graph_config(
            {
                "model": {
                    "composition": {
                        "granularity": {"type": "gnn_sequence"},
                        "objective": "future_subgraph",
                    }
                }
            }
        )


@pytest.mark.parametrize("helper", ["fit", "apply", "loss"])
@pytest.mark.parametrize("mutation", ["values", "valid", "available_us", "requires_grad"])
def test_public_future_helpers_reject_mutated_targets(helper, mutation):
    raw = target()
    fitted = FutureTargetTransform.fit(raw)
    if mutation == "requires_grad":
        raw.values.requires_grad_()
    elif mutation == "valid":
        raw.valid.logical_not_()
    else:
        getattr(raw, mutation).add_(1)
    prediction = torch.zeros_like(raw.values, requires_grad=True)
    with pytest.raises(ValueError, match="mutated"):
        if helper == "fit":
            FutureTargetTransform.fit(raw)
        elif helper == "apply":
            fitted.apply(raw)
        else:
            FutureSubgraph().loss(prediction, raw)
    assert raw.values.grad is None and prediction.grad is None


def test_hop_balancing_averages_valid_entries_within_each_hop() -> None:
    raw = target()
    raw = replace(raw, values=torch.zeros_like(raw.values), columns=("1/a", "1/b", "3/c"))
    prediction = torch.tensor([[2.0, 1.0, 10.0], [2.0, 1.0, 10.0], [2.0, 10.0, 4.0]])
    assert FutureSubgraph().loss(prediction, raw).item() == pytest.approx(30 / 6)
    assert FutureSubgraph(hop_balanced=True).loss(prediction, raw).item() == pytest.approx(
        (14 / 5 + 16) / 2
    )
    with pytest.raises(ValueError, match="positive hop prefix"):
        FutureSubgraph(hop_balanced=True).loss(prediction, target())


def test_categorical_kl_averages_observed_groups_and_combines_with_numeric_loss() -> None:
    raw = replace(
        target(),
        columns=("1/amount", "a/x", "a/unseen", "b/x", "b/y", "b/unseen"),
        values=torch.tensor(
            [
                [0.0, 0.25, 0.75, 1.0, 0.0, 0.0],
                [0.0, float("nan"), 0.0, 0.0, 0.5, 0.5],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
        valid=torch.tensor(
            [
                [True, True, True, True, True, True],
                [False, False, False, True, True, True],
                [False, True, True, False, False, False],
            ]
        ),
        categorical_groups=(2, 3),
    )
    logits = torch.tensor([[2.0, 1.0, 2.0, 1.0, 2.0, 3.0]] * 3, requires_grad=True)
    objective = FutureSubgraph(hop_balanced=True, categorical_groups=(2, 3))
    terms = [
        torch.nn.functional.kl_div(
            logits[row, cols].log_softmax(dim=-1),
            raw.values[row, cols],
            reduction="sum",
        )
        for row, cols in [(0, slice(1, 3)), (0, slice(3, 6)), (1, slice(3, 6)), (2, slice(1, 3))]
    ]
    kl = torch.stack(terms).mean()
    loss = objective.loss(logits, raw.for_execution(torch.device("cpu")))
    torch.testing.assert_close(loss, (4 + kl) / 2)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad[~raw.valid].count_nonzero() == 0
    only_categorical = raw.valid.clone()
    only_categorical[:, 0] = False
    torch.testing.assert_close(objective.loss(logits, replace(raw, valid=only_categorical)), kl)
    masked_logits = torch.full_like(logits, float("nan"), requires_grad=True)
    zero = objective.loss(masked_logits, replace(raw, valid=torch.zeros_like(raw.valid)))
    assert zero.requires_grad and zero.item() == 0
    zero.backward()
    assert masked_logits.grad is not None and masked_logits.grad.count_nonzero() == 0

    bad = raw.valid.clone()
    bad[0, 1] = False
    with pytest.raises(ValueError, match="wholly"):
        replace(raw, valid=bad)
    with pytest.raises(ValueError, match="sum to one"):
        replace(raw, values=raw.values * 2)
    with pytest.raises(ValueError, match="categorical layout"):
        FutureSubgraph().loss(logits, raw)


def test_future_loss_options_are_opt_in_and_validate_native_categorical_support() -> None:
    assert "future_subgraph_hop_balanced" not in graph_config().model_dump_resolved()["training"]
    raw = {
        "data": {"loader": "kumo_pytorch"},
        "training": {
            "objective": "future_subgraph",
            "future_subgraph_hop_balanced": True,
            "future_subgraph_categorical_kl": True,
        },
        "model": {"composition": {"objective": "future_subgraph"}},
    }
    assert graph_config(raw).model_dump_resolved()["training"]["future_subgraph_categorical_kl"]
    with pytest.raises(ValidationError, match="kumo_pytorch"):
        graph_config({**raw, "data": {"loader": "python"}})
    with pytest.raises(ValidationError, match="training.objective: future_subgraph"):
        graph_config({"training": {"future_subgraph_hop_balanced": True}})


def test_categorical_layout_size_is_sum_of_unequal_vocabulary_widths() -> None:
    raw = target()
    widths = (1024,) + (3,) * 100
    values = torch.zeros((3, sum(widths)))
    groups = torch.tensor((0,) + widths[:-1]).cumsum(0)
    values[:, groups] = 1
    mixed = replace(
        raw,
        columns=tuple(str(i) for i in range(sum(widths))),
        values=values,
        valid=torch.ones_like(values, dtype=torch.bool),
        categorical_groups=widths,
    )
    assert [indices.shape for indices in mixed.category_indices] == [(1, 1024), (100, 3)]
    assert sum(indices.numel() for indices in mixed.category_indices) == sum(widths)
    expected = (torch.tensor(1024.0).log() + 100 * torch.tensor(3.0).log()) / 101
    objective = FutureSubgraph(categorical_groups=widths)
    torch.testing.assert_close(objective.loss(torch.zeros_like(values), mixed), expected)
