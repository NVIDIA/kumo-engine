# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from kumo_core.explain import walk_degree_t
from kumo_core.explain.walk_attribution import DEGREE_T_METHOD, WalkAttributionConfig
from kumo_core.explain.walk_binary import Selection
from kumo_core.explain.walk_enumerate import enumerate_walks
from kumo_core.explain.walk_graph import GraphCapture
from kumo_core.explain.walk_schema import walk_key
from kumo_core.modeling.gnn.hetero import HeteroGNN
from kumo_core.modeling.heads.node_prediction import NodePredHead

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


def _two_hop_walks(device):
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
    result = enumerate_walks(computation, rule, max_walks=100)
    assert result.complete
    return sorted((walk_key(walk.steps), walk.relevance) for walk in result.walks)


def test_two_hop_degree_t():
    assert _two_hop_walks("cpu") == sorted(EXPECTED_WALKS.items())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_two_hop_degree_t_on_cuda():
    assert _two_hop_walks("cuda") == sorted(EXPECTED_WALKS.items())
