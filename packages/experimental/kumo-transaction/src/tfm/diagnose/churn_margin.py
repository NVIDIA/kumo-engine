# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native TreeSHAP contributions for a row scored by the fitted churn bundle."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tfm.diagnose.scalar_cost import measure_scalar_cost
from tfm.inference.churn_bundle import SCORE_ATOL, ChurnParityError, ChurnScorer, ChurnScores

MARGIN_ATOL = 1e-5


@dataclass(frozen=True)
class ChurnMargin:
    """Terms are signed log-odds, in the feature order used by the booster."""

    baseline: float
    margin: float
    score: float
    terms: pd.DataFrame
    checks: dict[str, float | int | None]

    def top_coordinates(self, n: int = 3) -> list[int]:
        """Select embedding terms by absolute contribution, with index order breaking ties."""
        if n < 1:
            raise ValueError("n must be positive")
        embeddings = self.terms.query("kind == 'embedding'")
        order = np.argsort(-np.abs(embeddings["contribution"].to_numpy()), kind="stable")
        return embeddings.iloc[order[:n]]["coordinate"].astype(int).tolist()


def churn_margin(scorer: ChurnScorer, result: ChurnScores, row: int = 0) -> ChurnMargin:
    """Explain the same raw inputs, embedding values, and trees used to score this row."""
    from xgboost import DMatrix

    if not 0 <= row < len(result.scores):
        raise IndexError(f"Churn row {row} is outside the scoring result")
    raw, embedding = result.raw_features[row], result.embeddings[row]
    if len(raw) != len(scorer.feature_names) or len(embedding) != scorer.n_embedding_features:
        raise ValueError("Scored features differ in width from the loaded churn bundle")
    with measure_scalar_cost() as costs:
        features = np.concatenate((raw, embedding)).astype(np.float32)
        classifier = scorer.classifier
        booster = classifier.get_booster()
        matrix = DMatrix(features[None, :], feature_names=booster.feature_names)
        # sklearn prediction honors early stopping when the loaded classifier records it.
        best = getattr(classifier, "best_iteration", None)
        iterations = (0, 0 if best is None else int(best) + 1)
        margin = float(booster.predict(matrix, output_margin=True, iteration_range=iterations)[0])
        shap = np.asarray(
            booster.predict(matrix, pred_contribs=True, iteration_range=iterations)[0],
            dtype=np.float64,
        )
    if shap.shape != (len(features) + 1,):
        raise ValueError("Expected one TreeSHAP term per input and a binary classifier baseline")
    score = float(result.scores["churn_score"].iloc[row])
    reconstructed = float(shap.sum())
    linked = float(np.exp(-np.logaddexp(0.0, -margin)))
    margin_gap, score_gap = abs(reconstructed - margin), abs(linked - score)
    if not (margin_gap <= MARGIN_ATOL and score_gap <= SCORE_ATOL):
        raise ChurnParityError(
            f"Churn explanation failed replay: margin gap {margin_gap:g} "
            f"(limit {MARGIN_ATOL:g}), score gap {score_gap:g} (limit {SCORE_ATOL:g})."
        )
    dimensions = list(range(len(embedding)))
    terms = pd.DataFrame(
        {
            "kind": ["raw"] * len(raw) + ["embedding"] * len(embedding),
            "feature": [*scorer.feature_names, *(f"[USR] {index}" for index in dimensions)],
            "coordinate": pd.array([None] * len(raw) + dimensions, dtype="Int64"),
            "value": features,
            "contribution": shap[:-1],
        }
    )
    return ChurnMargin(
        baseline=float(shap[-1]),
        margin=margin,
        score=score,
        terms=terms,
        checks={
            **costs,
            "reconstructed_margin": reconstructed,
            "margin_abs_diff": margin_gap,
            "margin_atol": MARGIN_ATOL,
            "logistic_score": linked,
            "score_abs_diff": score_gap,
            "score_atol": SCORE_ATOL,
        },
    )
