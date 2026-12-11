# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from kumo_core.explain import walk_degree_t
from kumo_core.explain.walk_attribution import (
    DEGREE_T_METHOD,
    LEGACY_METHOD,
    WEIGHT_GAMMA_METHOD,
    WalkAttributionConfig,
    method_module,
)
from kumo_core.explain.walk_binary import Selection
from kumo_core.explain.walk_enumerate import enumerate_walks
from kumo_core.explain.walk_graph import GraphCapture
from kumo_core.explain.walk_schema import walk_key
from kumo_core.modeling.gnn.hetero import HeteroGNN, HeteroLinear
from kumo_core.modeling.heads.node_prediction import NodePredHead
from torch_geometric.nn.module_dict import ModuleDict

FK = ("transactions", "customer_id", "customer")
REVERSE = ("customer", "rev_customer_id", "transactions")
ARTICLE_REVERSE = ("article", "rev_article_id", "transactions")
ARTICLE_FK = ("transactions", "article_id", "article")


def _edge(layer, relation, occurrence):
    return (layer, "relation", *relation, occurrence)


def _self(layer, table, occurrence):
    return (layer, "self_update", table, "", table, occurrence)


# With unit weights, no biases and positive features, a walk's relevance is
# its source feature divided by the destination in-degree at each mean
# aggregation along it.
EXPECTED_WALKS = {
    (_edge(1, ARTICLE_REVERSE, 0), _edge(2, FK, 0)): 2.0,
    (_edge(1, REVERSE, 0), _edge(2, FK, 0)): 0.5,
    (_edge(1, REVERSE, 1), _edge(2, FK, 1)): 0.5,
    (_edge(1, FK, 0), _self(2, "customer", 0)): 1.0,
    (_edge(1, FK, 1), _self(2, "customer", 0)): 1.5,
    (_self(1, "customer", 0), _self(2, "customer", 0)): 1.0,
    (_self(1, "transactions", 0), _edge(2, FK, 0)): 1.0,
    (_self(1, "transactions", 1), _edge(2, FK, 1)): 1.5,
}


def _two_hop_walks(device, max_walks=100):
    features = {
        table: torch.tensor(values, device=device)
        for table, values in {
            "customer": [[1.0]],
            "transactions": [[2.0], [3.0]],
            "article": [[4.0]],
        }.items()
    }
    edges = {
        FK: torch.tensor([[0, 1], [0, 0]], device=device),
        REVERSE: torch.tensor([[0, 0], [0, 1]], device=device),
        ARTICLE_REVERSE: torch.tensor([[0], [0]], device=device),
        ARTICLE_FK: torch.empty((2, 0), dtype=torch.long, device=device),
    }
    nodes = {"customer": [1, 0, 0], "transactions": [0, 2, 0], "article": [0, 0, 1]}
    edge_counts = {
        FK: [2, 0],
        REVERSE: [0, 2],
        ARTICLE_REVERSE: [0, 1],
        ARTICLE_FK: [0, 0],
    }
    module = torch.nn.Module()
    module.entity_table_name = "customer"
    module.train_table_name = "task"
    module.model = HeteroGNN(
        1,
        2,
        metadata=(list(features), list(edges)),
        aggr=["mean"],
        norm=None,
        bias=False,
        learn_skip=True,
        act="relu",
    )
    module.head = NodePredHead(1, 1, num_layers=1, norm=None, param_keys=[], bias=False)
    module.to(device).eval()
    config = WalkAttributionConfig(method=DEGREE_T_METHOD)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.fill_(1.0)
        with GraphCapture(module, config) as capture:
            hidden = module.model(features, edges, nodes, edge_counts)
            output = module.head(hidden["customer"][:1])
    assert output.item() == 9.0
    computation = capture.computation()
    rule = walk_degree_t.make_rule(
        computation, Selection("regression", 0, 1, None), config
    )
    result = enumerate_walks(computation, rule, max_walks=max_walks)
    assert sum(w.relevance for w in result.walks) + sum(
        p.mass for p in result.prefixes) == pytest.approx(output.item())
    assert result.complete == (max_walks == 100)
    return sorted((walk_key(walk.steps), walk.relevance) for walk in result.walks)


@pytest.mark.parametrize("max_walks", [1, 6, 100])
def test_two_hop_degree_t(max_walks):
    walks = _two_hop_walks("cpu", max_walks)
    if max_walks == 100:
        assert walks == sorted(EXPECTED_WALKS.items())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_two_hop_degree_t_on_cuda():
    assert _two_hop_walks("cuda") == sorted(EXPECTED_WALKS.items())


@pytest.mark.parametrize("method,sign,max_walks,expected", [
    (LEGACY_METHOD, 1, 100, (-68 / 5, 51 / 10, -51 / 20, -17 / 20)),
    (WEIGHT_GAMMA_METHOD, 1, 100, (-238 / 15, 119 / 10, -119 / 20, -119 / 60)),
    (LEGACY_METHOD, -1, 100, (51 / 5, -153 / 40, 153 / 80, 51 / 80)),
    (WEIGHT_GAMMA_METHOD, -1, 100, (119 / 10, -357 / 40, 357 / 80, 119 / 80)),
    (LEGACY_METHOD, 1, 1, (-68 / 5, 51 / 10, -51 / 20, -17 / 20)),
    (LEGACY_METHOD, -1, 1, (51 / 5, -153 / 40, 153 / 80, 51 / 80)),
])
def test_signed_gamma_accounting(method, sign, expected, max_walks):
    # h = (-2)*(-4) + 3*(-2) + 1 + .5 = 3.5; z = -3*h + 2 = -8.5.
    # Expected values are (self walk, relation walk, MP bias, MP stabilizer)
    # for gamma=epsilon=1, including the sign folded into the head weights.
    features = {"customer": torch.tensor([[-2.]], dtype=torch.float64),
                "transactions": torch.tensor([[3.]], dtype=torch.float64)}
    edges = {FK: torch.tensor([[0], [0]])}
    module = torch.nn.Module()
    module.entity_table_name = "customer"
    module.model = HeteroGNN(
        1, 1, metadata=(list(features), list(edges)),
        aggr=["mean"], norm=None, act=None, bias=True)
    module.head = NodePredHead(1, 1, num_layers=1, norm=None, param_keys=[])
    module.double().eval()
    with torch.no_grad():
        root_skip = module.model.root_skips[0]
        assert isinstance(root_skip, HeteroLinear)
        root = root_skip.lin_dict["customer"]
        root.weight.fill_(-4)
        root.bias.fill_(1)
        hetero_conv = module.model.hetero_convs[0]
        assert isinstance(hetero_conv, ModuleDict)
        relation = hetero_conv[FK].lin
        relation.weight.fill_(-2)
        relation.bias.fill_(0.5)
        module.head.mlp.lins[0].weight.fill_(-3)
        module.head.mlp.lins[0].bias.fill_(2)
        config = WalkAttributionConfig(method=method, gamma=1, epsilon=1)
        with GraphCapture(module, config) as capture:
            output = module.head(module.model(features, edges)["customer"])
    assert output.item() == -8.5
    computation = capture.computation()
    rule = method_module(method).make_rule(
        computation, Selection("regression", 0, sign, None), config)
    result = enumerate_walks(computation, rule, max_walks=max_walks)
    head_bias, head_stabilizer = (
        (68 / 15, -17 / 15) if sign == 1 else (-17 / 20, 17 / 40))
    assert result.bias["head"] == pytest.approx(head_bias)
    assert result.stabilizer["head"] == pytest.approx(head_stabilizer)
    if max_walks == 100:
        assert result.complete
        assert [w.relevance for w in result.walks] == pytest.approx(expected[:2])
        assert result.bias["message_passing"] == pytest.approx(expected[2])
        assert result.stabilizer["message_passing"] == pytest.approx(expected[3])
    else:
        assert not result.complete and not result.walks
        assert len(result.prefixes) == 1
        assert result.prefixes[0].mass == pytest.approx(sum(expected))
        assert result.bias["message_passing"] == 0
        assert result.stabilizer["message_passing"] == 0
    assert (sum(w.relevance for w in result.walks)
            + sum(p.mass for p in result.prefixes)
            + sum(result.bias.values()) + sum(result.stabilizer.values())) == pytest.approx(
                sign * output.item())
