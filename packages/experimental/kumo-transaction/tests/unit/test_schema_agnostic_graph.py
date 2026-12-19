# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, date, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from pydantic import ValidationError

from tfm.compositions.gnn import GNNEncoder
from tfm.config import GranularityConfig, RecipeConfig
from tfm.contracts.errors import SchemaError
from tfm.contracts.graph import (
    STATIC_TIME,
    CurrentGraphTargets,
    FutureSubgraphTargets,
    GraphAnchor,
    GraphBatch,
    GraphTrainingBatch,
    utc_us,
)
from tfm.contracts.relational import RelationalTable
from tfm.contracts.table_source import TableSource
from tfm.data.schema_agnostic import prepare_typed_graph
from tfm.features.schema_agnostic import DATE, NUMBER, TEXT, TEXT_WIDTH, TypedGraphSchema
from tfm.layers.gnn import GNNEncoderModel
from tfm.layers.schema_agnostic import SchemaAgnosticGraphEncoder
from tfm.objectives.current_graph import CurrentGraph
from tfm.objectives.future_subgraph import FutureSubgraph


def test_typed_sidecars_follow_native_row_ids_and_keep_missing_values(tmp_path):
    table = RelationalTable(
        "items",
        ("id",),
        numeric={"amount": "amount"},
        categorical={"kind": "kind", "day": "day"},
        text={"note": "note"},
        immutable=True,
    )
    path = tmp_path / "items.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [0, 1],
                "amount": [13.0, 22.0],
                "kind": ["credit", None],
                "day": [None, date(1970, 1, 3)],
                "note": ["", "note"],
            }
        ),
        path,
    )
    words = []

    def embed(texts):
        words.extend(texts)
        return torch.ones(len(texts), TEXT_WIDTH)

    source = TableSource((table,), (), {"items": path})
    rows = prepare_typed_graph(source, tmp_path / "sidecars", embed_text=embed)
    assert [kind for _, kind in rows.schema.fields["items"]] == [NUMBER, TEXT, DATE, TEXT]
    assert "items: kind" in words and "credit" in words
    cols = rows.features("items", torch.tensor([1, 0]))
    assert cols["typed-present:0"]["values"].tolist() == [0.0, 1.0]
    assert cols["typed-value:0"]["values"].tolist() == [0.0, words.index("credit")]
    assert cols["typed-value:1"]["values"].tolist() == [2.0, 0.0]
    assert cols["typed-present:2"]["values"].tolist() == [1.0, 1.0]
    projected = TableSource(
        (table,), (), {"items": path}, graph_numeric={"items": {"value": "amount"}}
    )
    restricted = prepare_typed_graph(projected, tmp_path / "projected", embed_text=embed)
    assert restricted.schema.fields["items"] == ((1, NUMBER),)
    assert restricted.features("items", torch.tensor([0])) == {}
    expanded = prepare_typed_graph(
        projected, tmp_path / "table-fields", embed_text=embed, use_table_features=True
    )
    assert expanded.schema.fields == rows.schema.fields
    torch.testing.assert_close(
        expanded.features("items", torch.tensor([1, 0]))["typed-value:1"]["values"],
        cols["typed-value:1"]["values"],
    )
    with pytest.raises(SchemaError, match="outside the typed sidecar"):
        rows.features("items", torch.tensor([-1]))
    invalid = RelationalTable("items", ("id",), text={"identifier": "id"}, immutable=True)
    with pytest.raises(SchemaError, match="cannot be model inputs"):
        prepare_typed_graph(
            TableSource((invalid,), (), {"items": path}), tmp_path / "invalid", embed_text=embed
        )


def _fixture(root: str, child: str, role: str, order: list[int]):
    relations = ((root, role, child), (child, f"rev_{role}", root))
    spec = GNNEncoder(
        ((root, 6), (child, 1)), relations, root, (relations[1],), depth=2, trim=False
    )
    source = torch.tensor([[15.0, 1.0, 5.0, 1.0, 17.0, 1.0]]).reshape(1, 3, 2)
    types = ((1, NUMBER), (2, TEXT), (3, DATE))
    schema = TypedGraphSchema(
        {root: tuple(types[i] for i in order), child: ()},
        dict(zip(relations, (4, 6), strict=True)),
        torch.arange(8 * TEXT_WIDTH).reshape(8, TEXT_WIDTH).float().sin(),
        7,
    )
    cutoff = datetime(2025, 1, 1, tzinfo=UTC)
    graph = GraphBatch(
        anchors=(GraphAnchor("sample", "entity", cutoff),),
        root_type=root,
        node_features={root: source[:, order].reshape(1, 6), child: torch.ones(1, 1)},
        node_sample={name: torch.tensor([0]) for name in (root, child)},
        node_available_us={name: torch.tensor([STATIC_TIME]) for name in (root, child)},
        edge_index={edge: torch.zeros(2, 1, dtype=torch.long) for edge in relations},
        edge_available_us={edge: torch.tensor([STATIC_TIME]) for edge in relations},
        root_index=torch.tensor([0]),
    )
    return spec, schema, graph


def test_shared_encoder_weights_invariant_to_column_order_and_rebind_to_other_schema():
    torch.manual_seed(0)
    spec, schema, graph = _fixture("users", "accounts", "holds", [0, 1, 2])
    other, other_schema, other_graph = _fixture("people", "products", "owns", [2, 0, 1])
    first = SchemaAgnosticGraphEncoder(spec, schema)
    second = SchemaAgnosticGraphEncoder(other, other_schema)
    state = first.state_dict()
    assert not any("semantic" in name or "headers_" in name or "role_ids" in name for name in state)
    second.load_state_dict(state, strict=True)
    torch.testing.assert_close(first(graph), second(other_graph))


@pytest.mark.parametrize("current", [False, True])
def test_pretraining_masks_observed_cells_and_updates_shared_parameters(current):
    torch.manual_seed(0)
    spec, schema, graph = _fixture("users", "accounts", "holds", [0, 1, 2])
    cols = ("1/count", "1/category=a", "1/category=b")
    targets = (CurrentGraphTargets if current else FutureSubgraphTargets)(
        graph.anchors,
        torch.tensor([[0.6, 0.25, 0.75]]),
        torch.ones(1, 3, dtype=torch.bool),
        cols,
        0 if current else 1,
        0,
        torch.tensor([utc_us(graph.anchors[0].cutoff) + (0 if current else 1)]),
        utc_us(graph.anchors[0].cutoff) + 1,
        categorical_groups=(2,),
    )
    encoder = SchemaAgnosticGraphEncoder(spec, schema)
    model = GNNEncoderModel(
        spec, cols, (CurrentGraph if current else FutureSubgraph)(True, (2,)), encoder=encoder
    )
    batch = GraphTrainingBatch(graph, targets)
    output = model(batch)
    assert output.loss is not None and output.losses["masked_rows"].isfinite()
    output.loss.backward()
    assert encoder.rows.transformer.linear1.weight.grad is not None
    assert encoder.layers[0].gate.weight.grad is not None
    assert encoder.semantic.grad is None
    assert "masked_rows" not in model.eval()(batch).losses


def test_config_refuses_schema_agnostic_python_loader():
    with pytest.raises(ValidationError, match="requires a native graph-only"):
        RecipeConfig.model_validate(
            {
                "recipe_family": "graph",
                "data": {"loader": "python"},
                "model": {
                    "composition": {
                        "granularity": {"type": "gnn_encoder", "encoder_type": "schema_agnostic"}
                    }
                },
            }
        )


def test_schema_agnostic_fields_preserve_legacy_config_serialization():
    legacy = GranularityConfig(type="gnn_encoder").model_dump(mode="json")
    assert "schema_agnostic_fields" not in legacy
    shared = GranularityConfig(type="gnn_encoder", encoder_type="schema_agnostic")
    assert shared.model_dump(mode="json")["schema_agnostic_fields"] == "projected"
    shared = shared.model_copy(update={"schema_agnostic_fields": "table"})
    assert shared.model_dump(mode="json")["schema_agnostic_fields"] == "table"


def _schema_recipe(**training):
    return {
        "recipe_family": "graph",
        "data": {},
        "model": {"composition": {"granularity": {"encoder_type": "schema_agnostic"}}},
        "runtime": {"stage": "pretrain"},
        "training": training,
    }


def test_schema_agnostic_pretraining_defaults_to_typed_balanced_future_prediction():
    config = RecipeConfig.model_validate(_schema_recipe())
    gran = config.model.composition.granularity
    assert gran.schema_agnostic_fields == "table"
    assert (gran.hidden_size, gran.depth, gran.fanout, gran.target_depth) == (512, 6, 10, 6)
    assert config.data.horizon_days == 30
    assert config.training.objective == config.model.composition.objective == "future_subgraph"
    assert config.training.future_subgraph_hop_balanced
    assert config.training.future_subgraph_categorical_kl
    assert config.training.max_epochs == 60
    assert config.training.learning_rate == 0.001
    assert config.training.batch_size == 32
    assert config.training.precision == "bf16"
    assert config.training.shuffle
    assert config.training.optimizer.weight_decay == 0.002
    assert config.training.optimizer.max_grad_norm == 1.0
    resolved = config.model_dump_resolved()
    assert "max_steps" not in resolved["training"]
    assert RecipeConfig.model_validate(resolved).model_dump_resolved() == resolved


def test_schema_agnostic_overrides_survive_resolved_config_reload():
    raw = _schema_recipe(
        max_steps=4,
        learning_rate=0.0003,
        future_subgraph_hop_balanced=False,
        future_subgraph_categorical_kl=False,
        optimizer={"weight_decay": 0, "max_grad_norm": None},
    )
    raw["model"]["composition"]["granularity"]["schema_agnostic_fields"] = "projected"
    config = RecipeConfig.model_validate(raw)
    assert config.model.composition.granularity.schema_agnostic_fields == "projected"
    assert config.training.max_steps == 4
    assert config.training.max_epochs is None
    assert config.training.learning_rate == 0.0003
    assert not config.training.future_subgraph_hop_balanced
    assert not config.training.future_subgraph_categorical_kl
    assert config.training.optimizer.weight_decay == 0
    assert config.training.optimizer.max_grad_norm is None
    resolved = config.model_dump_resolved()
    assert RecipeConfig.model_validate(resolved).model_dump_resolved() == resolved


def test_epoch_budget_requires_a_single_budget_and_the_schema_agnostic_pretrain_stage():
    with pytest.raises(ValidationError, match="Set only one"):
        RecipeConfig.model_validate(_schema_recipe(max_epochs=2, max_steps=4))
    with pytest.raises(ValidationError, match="requires native schema-agnostic pretraining"):
        RecipeConfig.model_validate(
            {"recipe_family": "graph", "data": {}, "training": {"max_epochs": 2}}
        )
