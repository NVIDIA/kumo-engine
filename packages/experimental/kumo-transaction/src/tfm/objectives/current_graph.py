# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct sampled input aggregates with the existing graph loss."""

from dataclasses import dataclass, field

from torch import Tensor

from tfm.contracts.graph import CurrentGraphTargets, FutureSubgraphTargets
from tfm.objectives.future_subgraph import FutureLossTotals, FutureSubgraph


@dataclass(frozen=True)
class CurrentGraph(FutureSubgraph):
    """Predict aggregates of the exact sampled graph available at cutoff t.

    Required output: predictions['current_graph'] with shape [B,K]. Targets have
    zero horizon/delay and are detached before row masking. Numeric signed-log
    normalization and categorical support fit training inputs only. Gradients
    reach the heads and GNN, including the existing masked-row auxiliary loss.
    Numeric hop balancing and categorical KL are identical to FutureSubgraph.
    """

    name: str = field(default="current_graph", init=False)

    def loss_totals(self, prediction: Tensor, targets: FutureSubgraphTargets) -> FutureLossTotals:
        if not isinstance(targets, CurrentGraphTargets):
            raise ValueError("CurrentGraph requires sampled input targets")
        return super().loss_totals(prediction, targets)

    def horizon_semantics(self) -> str:
        return "zero horizon and delay; reconstruct sampled input aggregates"

    def cutoff_semantics(self) -> str:
        return "encoder rows and edges available <= cutoff; targets use those same inputs"

    def leakage_checks(self) -> str:
        return (
            "sampled input membership, detached targets, train-only transforms and category support"
        )
