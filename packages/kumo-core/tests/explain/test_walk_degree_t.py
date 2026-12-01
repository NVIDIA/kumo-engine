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


def _two_hop_walks(device):
    fk = ("transactions", "customer_id", "customer")
    reverse = ("customer", "rev_customer_id", "transactions")
    article_reverse = ("article", "rev_article_id", "transactions")
    article_fk = ("transactions", "article_id", "article")
    features = {
        table: torch.tensor(values, device=device)
        for table, values in {
            "customer": [[1.0]],
            "transactions": [[2.0], [3.0]],
            "article": [[4.0]],
        }.items()
    }
    edges = {
        fk: torch.tensor([[0, 1], [0, 0]], device=device),
        reverse: torch.tensor([[0, 0], [0, 1]], device=device),
        article_reverse: torch.tensor([[0], [0]], device=device),
        article_fk: torch.empty((2, 0), dtype=torch.long, device=device),
    }
    nodes = {"customer": [1, 0, 0], "transactions": [0, 2, 0], "article": [0, 0, 1]}
    edge_counts = {
        fk: [2, 0],
        reverse: [0, 2],
        article_reverse: [0, 1],
        article_fk: [0, 0],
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
    return {walk_key(walk.steps): walk.relevance for walk in result.walks}


def test_two_hop_degree_t():
    walks = _two_hop_walks("cpu")
    assert len(walks) == 8
    assert sum(walks.values()) == 9.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_two_hop_degree_t_cuda_matches_cpu():
    assert _two_hop_walks("cuda") == _two_hop_walks("cpu")
