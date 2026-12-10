# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable CPU tensor unions shared by native graph adapters."""

from collections.abc import Mapping
from typing import Any

import torch

from tfm.contracts.errors import SchemaError
from tfm.contracts.graph import GraphBatch, utc_us


def _first_occurrences(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable first-row selection and inverse, with an integer-pair overflow fallback."""
    _unique, inverse = (
        torch.unique(values, return_inverse=True)
        if values.ndim == 1
        else torch.unique(values, dim=0, return_inverse=True)
    )
    first = torch.full((len(_unique),), len(values), dtype=torch.long)
    first.scatter_reduce_(0, inverse, torch.arange(len(values)), reduce="amin")
    order = first.argsort()
    remap = torch.empty_like(order)
    remap[order] = torch.arange(len(order))
    return first[order], remap[inverse]


def share_graph(batch: GraphBatch, nodes: Mapping[str, Any]) -> GraphBatch:
    """Share validated CPU nodes/edges, retaining their first delivery order."""
    batch.assert_validated()
    if len({utc_us(anchor.cutoff) for anchor in batch.anchors}) != 1:
        raise SchemaError("Shared native graphs require identical anchor cutoffs")
    first, inverse = {}, {}
    for name, node in nodes.items():
        first[name], inverse[name] = _first_occurrences(node["ids"])
    edges, clocks = {}, {}
    for role, index in batch.edge_index.items():
        source, _, target = role
        remapped = torch.stack((inverse[source][index[0]], inverse[target][index[1]]))
        source_size, target_size = len(first[source]), len(first[target])
        keys = (
            remapped[0] * target_size + remapped[1]
            if source_size * target_size <= torch.iinfo(torch.int64).max
            else remapped.T
        )
        chosen, _inverse = _first_occurrences(keys)
        edges[role], clocks[role] = remapped[:, chosen], batch.edge_available_us[role][chosen]
    return GraphBatch(
        batch.anchors,
        batch.root_type,
        {n: batch.node_features[n][indices] for n, indices in first.items()},
        {n: torch.zeros(len(indices), dtype=torch.long) for n, indices in first.items()},
        {n: batch.node_available_us[n][indices] for n, indices in first.items()},
        edges,
        clocks,
        inverse[batch.root_type][batch.root_index],
        sharing="shared",
    )
