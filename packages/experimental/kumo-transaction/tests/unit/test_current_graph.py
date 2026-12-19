# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from tfm.config import RecipeConfig
from tfm.contracts.graph import (
    STATIC_TIME,
    CurrentGraphTargets,
    FutureSubgraphTargets,
    GraphAnchor,
    GraphBatch,
    GraphTrainingBatch,
    utc_us,
)
from tfm.contracts.relational import RelationalForeignKey, RelationalTable
from tfm.contracts.table_source import TableSource
from tfm.data.current_graph import CurrentGraphBuilder
from tfm.data.graph import FutureTargetTransform, order_graph_by_hop
from tfm.experimental import CurrentGraph
from tfm.features.schema_agnostic import NUMBER, TEXT, TypedGraphSchema
from tfm.objectives.future_subgraph import FutureSubgraph


def fixture(
    amounts=(2.0, 4.0, 99.0), categories=(10, 20, 30), *, depth=1, categorical=True, present=None
):
    anchor = GraphAnchor("a", "u", datetime(2024, 1, 2, tzinfo=UTC))
    now = utc_us(anchor.cutoff)
    root = RelationalTable("users", ("id",), immutable=True)
    child = RelationalTable(
        "events",
        ("id",),
        numeric={"amount": "amount"},
        categorical={"kind": "kind"},
        event_time="time",
        available_at="time",
    )
    source = TableSource(
        (root, child),
        (RelationalForeignKey("events", "users", "events", ("owner",)),),
        {"users": Path("unused-users.parquet"), "events": Path("unused-events.parquet")},
    )
    schema = TypedGraphSchema(
        {"users": (), "events": ((0, NUMBER), (1, TEXT))},
        {("users", "events", "events"): 0, ("events", "rev_events", "users"): 1},
        torch.zeros(32, 384),
        0,
    )
    n = len(amounts)
    edge = torch.tensor([[0] * n, list(range(n))], dtype=torch.long)
    graph = GraphBatch(
        (anchor,),
        "users",
        {
            "users": torch.ones(1, 1),
            "events": torch.tensor(
                [
                    [x, p, c, float(c >= 0)]
                    for x, p, c in zip(amounts, present or [1.0] * n, categories, strict=True)
                ],
                dtype=torch.float32,
            ).reshape(n, 4),
        },
        {"users": torch.tensor([0]), "events": torch.zeros(n, dtype=torch.long)},
        {"users": torch.tensor([STATIC_TIME]), "events": torch.full((n,), now - 1)},
        {("users", "events", "events"): edge, ("events", "rev_events", "users"): edge.flip(0)},
        {role: torch.full((n,), now - 1) for role in schema.roles},
        torch.tensor([0]),
    )
    builder = CurrentGraphBuilder(
        source, schema, depth=depth, partition_end_us=now, categorical_kl=categorical
    )
    return builder, graph


def test_reconstructs_only_delivered_input_and_trimmed_edges():
    # The actual sampled input contains two rows. There is no source lookup or
    # unbounded teacher traversal that can add the omitted 99-valued row.
    builder, graph = fixture((2.0, 4.0), (10, 20))
    raw, counts = builder.raw(graph)
    assert raw.horizon_us == raw.label_delay_us == 0
    assert raw.available_us.tolist() == [utc_us(graph.anchors[0].cutoff)]
    torch.testing.assert_close(
        raw.values[0], torch.tensor([2, 2, 6, 3, 2, 4, 2**0.5], dtype=torch.float64)
    )
    assert raw.valid.all()
    assert list(counts[0].values())[0] == {"10": 1, "20": 1}
    trimmed, _ = builder.raw(order_graph_by_hop(graph, 1))
    torch.testing.assert_close(trimmed.values, raw.values)
    assert torch.equal(trimmed.valid, raw.valid)
    GraphTrainingBatch(graph, raw)


@pytest.mark.parametrize(
    "amounts,present,mask",
    [
        ((), (), [True, True, True, False, False, False, False]),
        ((0.0,), (0.0,), [True, True, False, False, False, False, False]),
        ((2.0,), (1.0,), [True, True, True, True, True, True, False]),
    ],
)
def test_empty_missing_and_singleton_masks_match_future_aggregates(amounts, present, mask):
    builder, graph = fixture(amounts, (10,) * len(amounts), present=present)
    raw, _ = builder.raw(graph)
    assert raw.valid[0].tolist() == mask


def test_fit_train_only_normalization_and_categories_with_validation_unseen():
    builder, train = fixture((2.0, 4.0), (10, 20))
    other = replace(
        train,
        node_features={
            **train.node_features,
            "events": train.node_features["events"] * torch.tensor([2.0, 1.0, 1.0, 1.0]),
        },
    )
    transform = builder.fit([train, other])
    left, _ = builder.raw(train)
    right, _ = builder.raw(other)
    stacked = replace(
        left,
        anchors=(left.anchors[0], replace(left.anchors[0], sample_id="b")),
        values=torch.cat((left.values, right.values)),
        valid=torch.cat((left.valid, right.valid)),
        available_us=left.available_us.repeat(2),
    )
    expected = FutureTargetTransform.fit(stacked)
    assert transform.selected == expected.selected
    torch.testing.assert_close(transform.mean, expected.mean)
    torch.testing.assert_close(transform.scale, expected.scale)
    validation = replace(
        train,
        node_features={
            **train.node_features,
            "events": torch.tensor([[500.0, 1.0, 30.0, 1.0], [0.0, 0.0, 0.0, 0.0]]),
        },
    )
    normalized = builder.normalized(validation, transform)
    assert normalized.categorical_groups == (3,)
    assert normalized.values[0, -3:].tolist() == [0.0, 0.0, 1.0]
    assert builder.categories.vocabularies[0].categories == ("10", "20")
    assert normalized.valid[0, -3:].all()
    assert isinstance(normalized, CurrentGraphTargets)
    assert not normalized.values.requires_grad


def test_current_loss_and_gradients_equal_existing_balanced_mse_and_kl():
    builder, graph = fixture((2.0, 4.0), (10, 20))
    raw, _ = builder.raw(graph)
    current = replace(
        raw,
        values=torch.cat((raw.values.float(), torch.tensor([[0.25, 0.75]])), dim=1),
        valid=torch.cat((raw.valid, torch.ones(1, 2, dtype=torch.bool)), dim=1),
        columns=raw.columns + ("1/cat/a", "1/cat/b"),
        categorical_groups=(2,),
    )
    future = FutureSubgraphTargets(
        current.anchors,
        current.values,
        current.valid,
        current.columns,
        1,
        0,
        current.available_us + 1,
        current.partition_end_us + 1,
        (2,),
    )
    torch.manual_seed(0)
    a = torch.randn_like(current.values, requires_grad=True)
    b = a.detach().clone().requires_grad_()
    first, second = CurrentGraph(True, (2,)), FutureSubgraph(True, (2,))
    torch.testing.assert_close(first.loss(a, current), second.loss(b, future))
    first.loss(a, current).backward()
    second.loss(b, future).backward()
    torch.testing.assert_close(a.grad, b.grad)
    with pytest.raises(ValueError, match="sampled input targets"):
        first.loss(a, future)
    with pytest.raises(ValueError, match="requires future targets"):
        second.loss(b, current)
    with pytest.raises(ValueError, match="zero horizon"):
        replace(current, horizon_us=1)
    with pytest.raises(ValueError, match="at the input cutoff"):
        replace(current, available_us=current.available_us - 1)


def test_current_defaults_preserve_all_future_hyperparameters_and_round_trip():
    raw = {
        "recipe_family": "graph",
        "data": {},
        "model": {"composition": {"granularity": {"encoder_type": "schema_agnostic"}}},
        "runtime": {"stage": "pretrain"},
    }
    future = RecipeConfig.model_validate(raw).model_dump_resolved()
    current = RecipeConfig.model_validate(
        {**raw, "training": {"objective": "current_graph"}}
    ).model_dump_resolved()
    assert (
        current["training"]["objective"]
        == current["model"]["composition"]["objective"]
        == "current_graph"
    )
    restored = RecipeConfig.model_validate(current)
    assert restored.model_dump_resolved() == current
    current["training"]["objective"] = current["model"]["composition"]["objective"] = (
        "future_subgraph"
    )
    assert current == future
    for update in (
        {"encoder_type": "gnn_encoder"},
        {"schema_agnostic_fields": "projected"},
        {"target_depth": 2},
    ):
        config = restored.model_dump_resolved()
        config["model"]["composition"]["granularity"].update(update)
        with pytest.raises(ValidationError, match="CurrentGraph requires"):
            RecipeConfig.model_validate(config)


def test_shared_graphs_aggregate_per_root_and_deduplicate_hop_terminals():
    builder, graph = fixture((2.0, 4.0), (10, 20), depth=3)
    edges = torch.tensor([[0, 1, 1], [0, 0, 1]])
    roles = tuple(graph.edge_index)
    graph = replace(
        graph,
        anchors=(
            graph.anchors[0],
            replace(graph.anchors[0], sample_id="b", entity_id="v"),
            replace(graph.anchors[0], sample_id="c"),
        ),
        node_features={**graph.node_features, "users": torch.ones(2, 1)},
        node_sample={
            "users": torch.zeros(2, dtype=torch.long),
            "events": torch.zeros(2, dtype=torch.long),
        },
        node_available_us={**graph.node_available_us, "users": torch.full((2,), STATIC_TIME)},
        edge_index={roles[0]: edges, roles[1]: edges.flip(0)},
        edge_available_us={
            role: torch.full((3,), utc_us(graph.anchors[0].cutoff) - 1) for role in roles
        },
        root_index=torch.tensor([0, 1, 0]),
        sharing="shared",
    )
    targets, _ = builder.raw(graph)
    assert targets.values[:, 0].tolist() == [1.0, 2.0, 1.0]
    assert targets.values[:, 14].tolist() == [2.0, 1.0, 2.0]
    torch.testing.assert_close(targets.values[0], targets.values[2])
    trimmed, _ = builder.raw(order_graph_by_hop(graph, 3))
    torch.testing.assert_close(trimmed.values, targets.values)


def test_current_graph_wholly_masked_loss_is_differentiable_zero():
    builder, graph = fixture((2.0, 4.0), (10, 20))
    targets, _ = builder.raw(graph)
    targets = replace(
        targets,
        valid=torch.zeros_like(targets.valid),
        values=torch.full_like(targets.values, float("nan")),
    )
    prediction = torch.ones_like(targets.values, requires_grad=True)
    loss = CurrentGraph(hop_balanced=True).loss(prediction, targets)
    loss.backward()
    assert loss.item() == 0
    assert torch.equal(prediction.grad, torch.zeros_like(prediction))


def test_current_respects_existing_declared_numeric_target_fields():
    builder, graph = fixture((2.0, 4.0), (10, 20))
    table = builder.tables["events"]
    source = TableSource(
        tuple(builder.tables.values()),
        (RelationalForeignKey("events", "users", "events", ("owner",)),),
        {name: Path("unused.parquet") for name in builder.tables},
        future_numeric={table.name: {"amount": "amount"}},
    )
    # Match FutureSubgraph's explicit output aliases instead of adding targets
    # for every other numeric field present in the encoder.
    schema = TypedGraphSchema(
        {"users": (), "events": ((0, NUMBER), (1, TEXT))},
        {role: i for i, role in enumerate(builder.directed)},
        torch.zeros(32, 384),
        0,
    )
    declared = CurrentGraphBuilder(
        source,
        schema,
        depth=1,
        partition_end_us=utc_us(graph.anchors[0].cutoff),
        categorical_kl=False,
    )
    raw, _ = declared.raw(graph)
    assert raw.columns[1] == "1/users/events/events/amount/finite_count"


def test_current_graph_inverse_roles_follow_fk_declarations():
    builder, graph = fixture((2.0,), (10,))
    # A physical role itself may start with rev_. Only the FK declaration
    # identifies its inverse; stripping a prefix would invent another role.
    role = RelationalForeignKey("rev_payments", "users", "events", ("owner",))
    forward = ("users", role.name, "events")
    reverse = ("events", f"rev_{role.name}", "users")
    source = TableSource(
        tuple(
            replace(table, immutable=False, event_time="at", available_at="at")
            if table.name == "users"
            else table
            for table in builder.tables.values()
        ),
        (role,),
        {name: Path("unused") for name in builder.tables},
    )
    schema = TypedGraphSchema(
        {"users": (), "events": ((0, NUMBER), (1, TEXT))},
        {forward: 0, reverse: 1},
        torch.zeros(32, 384),
        0,
    )
    builder = CurrentGraphBuilder(
        source,
        schema,
        depth=1,
        partition_end_us=utc_us(graph.anchors[0].cutoff),
        categorical_kl=False,
    )
    assert builder.inverse[forward] == reverse
    assert builder.inverse[reverse] == forward
    edge = next(iter(graph.edge_index.values()))
    graph = replace(
        graph,
        root_type="events",
        root_index=torch.tensor([0]),
        edge_index={forward: edge, reverse: edge.flip(0)},
        edge_available_us={
            forward: next(iter(graph.edge_available_us.values())),
            reverse: next(iter(graph.edge_available_us.values())),
        },
    )
    full, _ = builder.raw(graph)
    assert full.values[0, -1].item() == 1.0
    trimmed, _ = builder.raw(order_graph_by_hop(graph, 1))
    torch.testing.assert_close(full.values, trimmed.values)
