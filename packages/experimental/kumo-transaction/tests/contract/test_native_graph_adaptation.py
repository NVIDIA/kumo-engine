# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable tensor graph sharing and native-buffer ownership without a backend."""

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tfm.contracts.errors import SchemaError
from tfm.contracts.graph import GraphAnchor
from tfm.contracts.relational import RelationalForeignKey, RelationalTable
from tfm.contracts.table_source import TableSource
from tfm.data._graph_union import _first_occurrences, share_graph
from tfm.data.native_source import AVAILABLE_US
from tfm.data.native_tensors import NativeTensorAdapter


def delivery():
    anchors = tuple(
        GraphAnchor(str(i), owner, datetime(2024, 1, 1, tzinfo=UTC))
        for i, owner in enumerate(("a", "b", "a"))
    )
    nodes = {}
    for name, ids in (("users", [9, 3, 9]), ("events", [8, 5, 8])):
        nodes[name] = {
            "ids": torch.tensor(ids),
            "batch": torch.arange(3),
            "features": {
                "key": {"values": torch.tensor(ids), "valid": torch.ones(3, dtype=torch.bool)},
                "x": {
                    "values": torch.tensor([1.0, 2.0, 1.0], dtype=torch.float64),
                    "valid": torch.ones(3, dtype=torch.bool),
                },
                AVAILABLE_US: {
                    "values": torch.tensor([100, 110, 120]),
                    "valid": torch.ones(3, dtype=torch.bool),
                },
            },
        }
    tables = (
        RelationalTable("users", ("key",), numeric={"x": "x"}, immutable=True),
        RelationalTable("events", ("key",), numeric={"x": "x"}, event_time="at", available_at="at"),
    )
    source = TableSource(
        tables,
        (RelationalForeignKey("owns", "users", "events", ("owner",)),),
        {t.name: Path("unused") for t in tables},
    )
    raw = SimpleNamespace(
        inputs={
            "graph": {
                "nodes": nodes,
                "edges": {
                    "owns": {
                        "source_type": "users",
                        "destination_type": "events",
                        "index": torch.tensor([[0, 1, 2], [0, 1, 2]]),
                    }
                },
            }
        },
        metadata={"sample_ids": tuple(a.sample_id for a in anchors)},
    )
    return source, raw, anchors, (9, 3, 9)


@pytest.mark.parametrize("sharing", ["shared", "disjoint"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_graph_owns_masked_stacked_features_and_detaches_buffers(sharing, dtype):
    source, raw, anchors, roots = delivery()
    field = raw.inputs["graph"]["nodes"]["events"]["features"]["x"]
    field["values"] = torch.tensor(
        [float("nan"), float("inf"), -3.0], dtype=dtype, requires_grad=True
    )
    field["valid"] = torch.tensor([True, False, True])
    expected = torch.tensor([[0.0, 0.0], [0.0, 0.0], [-3.0, 1.0]])
    adapter = NativeTensorAdapter(
        source, root="users", mode="graph", sharing=sharing, hop_trim=False
    )
    batch = adapter.graph(raw, anchors, roots)
    torch.testing.assert_close(
        batch.node_features["events"],
        expected[:2] if sharing == "shared" else expected,
        rtol=0,
        atol=0,
    )
    assert not batch.node_features["events"].requires_grad
    # Neither preparing features nor mutating the final batch may write into a
    # delivered values/mask buffer. Mutating delivery afterward is harmless.
    assert torch.isnan(field["values"][0])
    assert torch.isinf(field["values"][1])
    with torch.no_grad():
        field["values"].fill_(7)
        field["valid"].fill_(False)
    batch.assert_validated()
    torch.testing.assert_close(
        batch.node_features["events"],
        expected[:2] if sharing == "shared" else expected,
        rtol=0,
        atol=0,
    )
    batch.node_features["events"].zero_()
    assert torch.equal(field["values"], torch.full((3,), 7.0, dtype=dtype))


@pytest.mark.parametrize("observed", [False, True])
def test_native_float32_overflow_keeps_observation_rule(observed):
    source, raw, anchors, roots = delivery()
    field = raw.inputs["graph"]["nodes"]["events"]["features"]["x"]
    field["values"][0] = 1e100
    field["valid"][0] = observed
    adapter = NativeTensorAdapter(source, root="users", mode="graph", hop_trim=False)
    if observed:
        with pytest.raises(SchemaError, match="overflows float32"):
            adapter.graph(raw, anchors, roots)
    else:
        batch = adapter.graph(raw, anchors, roots)
        assert batch.node_features["events"][0].tolist() == [0, 0]


def test_explicit_graph_features_still_reject_nonfinite_values():
    source, raw, anchors, roots = delivery()
    source = replace(source, graph_numeric={"users": {"x": "x"}, "events": {"x": "x"}})
    raw.inputs["graph"]["nodes"]["events"]["features"]["x"]["values"][0] = float("nan")
    with pytest.raises(SchemaError, match="finite and present"):
        NativeTensorAdapter(source, root="users", mode="graph").graph(raw, anchors, roots)


def test_tensor_union_preserves_first_node_edge_clock_and_repeated_root_order():
    source, raw, anchors, roots = delivery()
    graph = NativeTensorAdapter(source, root="users", mode="graph", hop_trim=False).graph(
        raw, anchors, roots
    )
    shared = share_graph(graph, raw.inputs["graph"]["nodes"])
    assert shared.root_index.tolist() == [0, 1, 0]
    assert shared.node_features["users"][:, 0].tolist() == [1, 2]
    assert shared.node_available_us["events"].tolist() == [100, 110]
    for role, index in shared.edge_index.items():
        assert index.tolist() == [[0, 1], [0, 1]]
        assert shared.edge_available_us[role].tolist() == [100, 110]
    # Even a value-preserving write invalidates the source before unioning.
    graph.edge_index["users", "owns", "events"].add_(0)
    with pytest.raises(ValueError, match="mutated"):
        share_graph(graph, raw.inputs["graph"]["nodes"])


def test_invalid_duplicate_edges_fail_before_sharing_can_hide_them(monkeypatch):
    import tfm.data.native_tensors as module

    source, raw, anchors, roots = delivery()
    role = raw.inputs["graph"]["edges"]["owns"]
    role["index"] = torch.tensor([[0, 0, 1, 2], [0, 0, 1, 2]])

    def forbidden(*args):
        raise AssertionError("Malformed graph reached sharing")

    monkeypatch.setattr(module, "_share_graph", forbidden)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        NativeTensorAdapter(source, root="users", mode="graph", sharing="shared").graph(
            raw, anchors, roots
        )


def test_stable_pair_union_fallback_preserves_large_signed_integer_identities():
    values = torch.tensor([[2**62, 1], [1, 2**62], [2**62, 1], [-1, 2**62]])
    first, inverse = _first_occurrences(values)
    assert first.tolist() == [0, 1, 3]
    assert inverse.tolist() == [0, 1, 0, 2]
    assert torch.equal(values[first][inverse], values)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_tensor_hop_order_keeps_shortest_paths_stable_ties_and_edge_clocks(depth):
    from tfm.contracts.graph import GraphBatch
    from tfm.data.graph import order_graph_by_hop

    anchors = tuple(GraphAnchor(str(i), "root", datetime(2024, 1, 1, tzinfo=UTC)) for i in range(3))
    forward = ("nodes", "link", "nodes")
    reverse = ("nodes", "rev_link", "nodes")
    edges = torch.tensor([[1, 4, 5, 3, 2, 0], [4, 5, 0, 2, 5, 2]])
    original = GraphBatch(
        anchors,
        "nodes",
        {"nodes": torch.arange(6).float().unsqueeze(1), "empty": torch.empty((0, 1))},
        {"nodes": torch.zeros(6, dtype=torch.long), "empty": torch.empty(0, dtype=torch.long)},
        {"nodes": torch.full((6,), 10), "empty": torch.empty(0, dtype=torch.long)},
        {forward: edges, reverse: edges.flip(0)},
        {forward: torch.arange(100, 106), reverse: torch.arange(100, 106)},
        torch.tensor([1, 3, 1]),
        sharing="shared",
    )
    if depth == 1:
        with pytest.raises(ValueError, match="exceeds requested hop depth"):
            order_graph_by_hop(original, depth)
        return
    actual = order_graph_by_hop(original, depth)
    assert actual.node_features["nodes"].flatten().tolist() == [1, 3, 2, 4, 0, 5]
    assert actual.root_index.tolist() == [0, 1, 0]
    assert actual.node_hop["nodes"].tolist() == [0, 0, 1, 1, 2, 2]
    assert actual.num_sampled_nodes["nodes"] == (2, 2, 2) + (0,) * (depth - 2)
    assert actual.num_sampled_nodes["empty"] == (0,) * (depth + 1)
    if depth == 2:
        assert actual.edge_index[forward].tolist() == [[0, 1, 4], [3, 2, 2]]
        assert actual.edge_available_us[forward].tolist() == [100, 103, 105]
        assert actual.edge_available_us[reverse].tolist() == [100, 103, 101, 104]
    actual.assert_validated()


def test_hop_order_rejects_disconnected_nodes():
    from tfm.contracts.graph import GraphBatch
    from tfm.data.graph import order_graph_by_hop

    original = GraphBatch(
        (GraphAnchor("one", "root", datetime(2024, 1, 1, tzinfo=UTC)),),
        "nodes",
        {"nodes": torch.zeros((2, 1))},
        {"nodes": torch.zeros(2, dtype=torch.long)},
        {"nodes": torch.zeros(2, dtype=torch.long)},
        {},
        {},
        torch.tensor([0]),
    )
    with pytest.raises(ValueError, match="unreachable"):
        order_graph_by_hop(original, 2)


@pytest.mark.parametrize("sharing", ["shared", "disjoint"])
@pytest.mark.parametrize("trim", [False, True])
def test_current_graph_trains_from_owned_native_input_tensors(sharing, trim):
    from tfm.compositions.gnn import GNNEncoder
    from tfm.contracts.graph import GraphTrainingBatch, utc_us
    from tfm.data.current_graph import CurrentGraphBuilder
    from tfm.data.schema_agnostic import TypedGraphRows
    from tfm.features.schema_agnostic import NUMBER, TypedGraphSchema
    from tfm.layers.gnn import GNNEncoderModel
    from tfm.layers.schema_agnostic import SchemaAgnosticGraphEncoder
    from tfm.objectives.current_graph import CurrentGraph
    from tfm.training.selection import validation_loss

    torch.manual_seed(42)
    source, raw, anchors, roots = delivery()
    relations = (("users", "owns", "events"), ("events", "rev_owns", "users"))
    schema = TypedGraphSchema(
        {t.name: ((0, NUMBER),) for t in source.tables},
        {r: i for i, r in enumerate(relations)},
        torch.randn(3, 384),
        2,
    )
    adapter = NativeTensorAdapter(
        source,
        root="users",
        mode="graph",
        sharing=sharing,
        hop_trim=trim,
        typed_rows=TypedGraphRows(schema, {}),
        raw_graph_features=True,
    )
    graph = adapter.graph(raw, anchors, roots)
    builder = CurrentGraphBuilder(
        source,
        schema,
        depth=1,
        partition_end_us=utc_us(anchors[0].cutoff),
        categorical_kl=False,
    )
    transform = builder.fit([graph])
    targets = builder.normalized(graph, transform)
    # These targets own their values even after delivered buffers are reused.
    raw.inputs["graph"]["nodes"]["events"]["features"]["x"]["values"].fill_(500)
    spec = GNNEncoder(
        (("users", 2), ("events", 2)),
        relations,
        "users",
        foreign_key_relations=(("events", "rev_owns", "users"),),
        hidden_size=16,
        depth=1,
        trim=trim,
    )
    model = GNNEncoderModel(
        spec,
        targets.columns,
        objective=CurrentGraph(hop_balanced=True),
        encoder=SchemaAgnosticGraphEncoder(spec, schema),
    )
    batch = GraphTrainingBatch(graph, targets)
    output = model(batch)
    assert output.predictions["current_graph"].shape == targets.values.shape
    assert output.loss is not None and output.loss.isfinite()
    assert "masked_rows" in output.losses
    output.loss.backward()
    assert model.head.weight.grad is not None
    assert model.encoder.layers[0].gate.weight.grad is not None
    if sharing == "disjoint":
        assert validation_loss(model, [batch], torch.device("cpu")) >= 0
