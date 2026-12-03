# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Binary classification cards: Classification cutoff and Scores against
outcomes, both from the published model's holdout predictions.

The cutoff card carries the confusion counts at the grid cutoffs of both
positive classes; the front end derives each cutoff's rates and texts.
"""

import math
from fractions import Fraction
from typing import Any, Optional

import numpy as np

from kumo.engine._explainability import _format as fmt
from kumo.engine._explainability._run import Run, tenths

GRID = [Fraction(i, 100) for i in range(101)]
SCORE_BIN = 0.02


def counts(scores: np.ndarray, positive: np.ndarray,
           grid: list[float]) -> list[list[int]]:
    """``[tp, fp, fn, tn]`` at each grid cutoff, counting ``score > t``."""
    hits, misses = np.sort(scores[positive]), np.sort(scores[~positive])
    tp = len(hits) - np.searchsorted(hits, grid, side='right')
    fp = len(misses) - np.searchsorted(misses, grid, side='right')
    return np.stack([tp, fp, len(hits) - tp, len(misses) - fp], axis=1).tolist()


def _curves(scores: np.ndarray, positive: np.ndarray) -> dict[str, float]:
    order = np.argsort(-scores, kind='mergesort')
    ends = np.r_[np.where(np.diff(scores[order]))[0], len(scores) - 1]
    tps = np.cumsum(positive[order])[ends].astype(float)
    fps = (ends + 1) - tps
    out = {}
    if tps[-1] > 0:
        recall = tps / tps[-1]
        precision = tps / (tps + fps)
        out['ap'] = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
        if fps[-1] > 0:
            # Trapezoid area, which counts tied scores half, for runs whose
            # published AUROC is not stored.
            fpr, tpr = np.r_[0.0, fps / fps[-1]], np.r_[0.0, recall]
            out['auroc'] = float(np.sum(
                np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    return out


def _class(run: Run, positive: bool, auroc: Optional[float],
           grid: list[float]) -> dict[str, Any]:
    holdout = run.holdout
    assert holdout is not None
    name, other = str(positive), str(not positive)
    target = holdout['TARGET'].astype(bool).to_numpy()
    hits = target if positive else ~target
    share = float(hits.mean())
    rows = counts(holdout['True_PROB'].to_numpy(dtype=float), target, grid)
    if not positive:
        # Match ClassificationEvaluationResponse's reversed class counts.
        rows = [[tn, fn, fp, tp] for tp, fp, fn, tn in reversed(rows)]
    curves = _curves(holdout[f'{name}_PROB'].to_numpy(dtype=float), hits)
    auroc = curves.get('auroc') if auroc is None else auroc
    return dict(
        name=name, share=share, counts=rows,
        auroc_callout=None if auroc is None else f'AUROC {fmt.number(auroc)}',
        ap_callout=None
        if 'ap' not in curves else f'AP {fmt.number(curves["ap"])}',
        matrix_rows=[f'actual {name}', f'actual {other}'],
        matrix_columns=[f'predicted {name}', f'predicted {other}'])


def cutoff_card(run: Run) -> Optional[dict[str, Any]]:
    if run.task_type != 'binary_classification' or run.holdout is None:
        return None
    published = run.metrics.get('test_refit_auroc',
                                run.metrics.get('test_auroc'))
    views = [
        dict(id='matrix', label='Confusion matrix'),
        dict(id='roc', label='ROC', x='false positive rate',
             y='true positive rate'),
        dict(id='pr', label='Precision-recall', x='recall', y='precision'),
        dict(id='gain', label='Cumulative gain',
             x=f'share of {run.entities} flagged',
             y='share of positives captured'),
    ]
    threshold = (Fraction(1, 2) if run.binary_threshold is None else
                 Fraction(str(run.binary_threshold)))
    # Keep the grid symmetric so reversing its indices also swaps the
    # confusion counts at the configured cutoff, including ties.
    points = sorted(set(GRID) | {threshold, 1 - threshold})
    grid = [float(point) for point in points]
    return dict(
        title='Classification cutoff', grid=grid,
        grid_text=[f'{t:.2f}' if round(t, 2) == t else str(t) for t in grid],
        default=points.index(threshold), classes=[
            _class(run, positive, published, grid) for positive in (True, False)
        ], views=views, coverage=run.holdout_coverage())


def _distribution(run: Run, scores: np.ndarray,
                  target: np.ndarray) -> dict[str, Any]:
    low = math.floor(scores.min() / SCORE_BIN + 1e-9)
    high = max(math.ceil(scores.max() / SCORE_BIN - 1e-9), low + 1)
    edges = np.round(np.arange(low, high + 1) * SCORE_BIN, 2)
    series = []
    for name, mask in (('True', target), ('False', ~target)):
        median = float(np.median(scores[mask])) if mask.any() else None
        series.append(
            dict(
                name=f'actual {name}', counts=np.histogram(scores[mask],
                                                           edges)[0].tolist(),
                median=median, median_callout=None
                if median is None else f'median {fmt.number(median)}'))
    total = np.histogram(scores, edges)[0]
    i = int(np.argmax(total))
    return dict(
        id='outcome', label='Scores by outcome',
        x='Predicted probability of True', y='Number of cases',
        edges=edges.tolist(), series=series, tallest=i,
        tallest_callout=(f'{total[i]:,} {run.entities} '
                         f'({fmt.percent(total[i] / len(scores))}) score '
                         f'{edges[i]:.2f} to {edges[i + 1]:.2f}'))


def scores_card(run: Run) -> Optional[dict[str, Any]]:
    if run.task_type != 'binary_classification' or run.holdout is None:
        return None
    target = run.holdout['TARGET'].astype(bool).to_numpy()
    scores = run.holdout['True_PROB'].to_numpy(dtype=float)
    by_tenth = tenths(run.holdout['ENTITY'].to_numpy(), scores,
                      target.astype(float), 'observed', 'Overall positive rate',
                      percentage=True)
    by_tenth.update(
        label='By predicted probability',
        x='Cases by predicted probability (low to high)', y='Positive rate (%)',
        series=['Mean predicted probability', 'Actual positive rate'])
    return dict(title='Scores against outcomes',
                views=[by_tenth, _distribution(run, scores, target)],
                coverage=run.holdout_coverage())
