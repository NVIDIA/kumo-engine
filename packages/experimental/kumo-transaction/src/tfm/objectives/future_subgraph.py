# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Future-subgraph aggregate forecasting, with separate detached target tensors."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

import torch
from torch import Tensor

from tfm.contracts.graph import FutureSubgraphTargets


@lru_cache(maxsize=64)
def _hop_columns(columns: tuple[str, ...]) -> tuple[tuple[int, ...], ...]:
    by_hop: dict[int, list[int]] = defaultdict(list)
    for index, column in enumerate(columns):
        prefix, separator, _ = column.partition("/")
        if not separator or not prefix.isdecimal() or int(prefix) < 1:
            raise ValueError("Hop balancing requires a positive hop prefix on each numeric column")
        by_hop[int(prefix)].append(index)
    return tuple(tuple(indices) for indices in by_hop.values())


@dataclass(frozen=True)
class FutureLossTotals:
    """Additive loss numerators and counts, one per numeric hop and optional KL term."""

    sums: Tensor
    counts: Tensor

    def __add__(self, other: FutureLossTotals) -> FutureLossTotals:
        return FutureLossTotals(self.sums + other.sums, self.counts + other.counts)


@dataclass(frozen=True)
class FutureSubgraph:
    """Predict standardized signed-log aggregates in (t,t+H] from a graph at t.

    Required output: `predictions['future_subgraph']` with shape `[B,K]`. Horizon and delay are
    mandatory target metadata; a regression head and GNN receive gradients.
    Membership is sampled at t+H only in label construction. Future rows never
    enter the encoder. Train-only target normalization is fitted upstream.
    Wholly masked batches have differentiable zero loss and no optimizer update.
    Hop balancing averages MSE within each observed hop and then across hops.
    Optional categorical groups use KL(target || softmax(logits)), averaged over
    observed rows and groups. Active numeric and categorical terms have equal weight.
    """

    hop_balanced: bool = False
    categorical_groups: tuple[int, ...] = ()

    name: str = field(default="future_subgraph", init=False)
    support_tier: str = field(default="experimental", init=False)

    def loss(self, prediction: Tensor, targets: FutureSubgraphTargets) -> Tensor:
        return self.reduce(self.loss_totals(prediction, targets))

    def loss_totals(self, prediction: Tensor, targets: FutureSubgraphTargets) -> FutureLossTotals:
        """Return sufficient statistics for the batch or a streamed validation split."""
        targets.assert_validated()
        if self.name == "future_subgraph" and targets.horizon_us <= 0:
            raise ValueError("FutureSubgraph requires future targets")
        if prediction.shape != targets.values.shape:
            raise ValueError("FutureSubgraph prediction shape differs from targets")
        if targets.categorical_groups != self.categorical_groups:
            raise ValueError("FutureSubgraph categorical layout differs from the objective")
        width = targets.numeric_width
        numeric_valid = targets.valid[:, :width]
        # Keep invalid target NaNs out of autograd without indexing on device data.
        actual = torch.where(numeric_valid, targets.values[:, :width], 0.0)
        diff = torch.where(numeric_valid, prediction[:, :width] - actual, 0.0)
        square = diff.square()
        if self.hop_balanced and width:
            hops = _hop_columns(targets.columns[:width])
            counts = torch.stack([numeric_valid[:, cols].sum() for cols in hops])
            sums = torch.stack([square[:, cols].sum() for cols in hops])
        else:
            sums, counts = square.sum().reshape(1), numeric_valid.sum().reshape(1)
        if not self.categorical_groups:
            return FutureLossTotals(sums, counts)

        categorical_sums, categorical_counts = [], []
        for indices in targets.category_indices:
            observed = targets.valid[:, indices[:, 0]]
            logits = torch.where(observed[:, :, None], prediction.float()[:, indices], 0.0)
            log_probs = logits.log_softmax(dim=-1)
            probabilities = torch.where(
                observed[:, :, None], targets.values[:, indices].float(), 0.0
            )
            log_probs = torch.where(probabilities > 0, log_probs, 0.0)
            kl = torch.special.xlogy(probabilities, probabilities) - probabilities * log_probs
            categorical_sums.append(kl.sum())
            categorical_counts.append(observed.sum())
        return FutureLossTotals(
            torch.cat((sums, torch.stack(categorical_sums).sum().reshape(1))),
            torch.cat((counts, torch.stack(categorical_counts).sum().reshape(1))),
        )

    def reduce(self, totals: FutureLossTotals) -> Tensor:
        """Average populated numeric hops and combine active objective families."""
        averages = totals.sums / totals.counts.clamp_min(1)
        if not self.categorical_groups:
            return averages.sum() / (totals.counts > 0).sum().clamp_min(1)
        numeric_hops = (totals.counts[:-1] > 0).sum()
        numeric = averages[:-1].sum() / numeric_hops.clamp_min(1)
        active = (numeric_hops > 0).to(numeric.dtype) + (totals.counts[-1] > 0).to(numeric.dtype)
        return (numeric + averages[-1]) / active.clamp_min(1)

    def target_level(self) -> str:
        return "sequence"

    def horizon_semantics(self) -> str:
        return "target.horizon_us: terminal event times in (cutoff, cutoff+horizon]"

    def cutoff_semantics(self) -> str:
        return "encoder availability <= cutoff; label membership <= cutoff+horizon"

    def gradient(self) -> str:
        return "prediction heads and GNN only; no gradients into labels or target transforms"

    def leakage_checks(self) -> str:
        return "separate graph/target batches, complete horizons, availability bounds, train-only transforms"

    def required_outputs(self) -> tuple[str, ...]:
        return ("embeddings", "predictions", "loss", "losses")
