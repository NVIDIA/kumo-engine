# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest

from tfm.diagnose.churn_margin import churn_margin
from tfm.inference.churn_bundle import ChurnParityError, ChurnScorer, ChurnScores, classifier_scores


def test_tree_terms_replay_the_selected_row_and_keep_feature_order() -> None:
    xgb = pytest.importorskip("xgboost")
    rng = np.random.default_rng(42)
    features = rng.normal(size=(96, 6)).astype(np.float32)
    labels = (features[:, 0] + 2 * features[:, 4] > 0).astype(int)
    classifier = xgb.XGBClassifier(n_estimators=6, max_depth=3, n_jobs=1, random_state=42)
    classifier.fit(features, labels)
    raw, embeddings = features[:2, :2], features[:2, 2:]
    scores = classifier_scores(classifier, raw, embeddings)
    scorer = cast(
        ChurnScorer,
        SimpleNamespace(
            classifier=classifier, feature_names=("amount", "currency"), n_embedding_features=4
        ),
    )
    result = ChurnScores(pd.DataFrame({"churn_score": scores}), raw, embeddings)
    explanation = churn_margin(scorer, result, row=1)
    assert explanation.baseline + explanation.terms.contribution.sum() == pytest.approx(
        float(classifier.predict(features[1:2], output_margin=True)[0]), abs=1e-5
    )
    assert explanation.score == pytest.approx(scores[1], abs=1e-6)
    assert explanation.terms.feature.tolist() == [
        "amount",
        "currency",
        "[USR] 0",
        "[USR] 1",
        "[USR] 2",
        "[USR] 3",
    ]
    np.testing.assert_array_equal(explanation.terms.value, features[1])
    expected = np.argsort(-np.abs(explanation.terms.contribution.to_numpy()[2:]), kind="stable")
    assert explanation.top_coordinates() == expected[:3].tolist()
    result.scores.loc[1, "churn_score"] = 0.5
    with pytest.raises(ChurnParityError, match="score gap"):
        churn_margin(scorer, result, row=1)
