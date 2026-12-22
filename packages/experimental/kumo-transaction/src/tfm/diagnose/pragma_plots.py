# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Figures for the experimental PRAGMA-like explanation notebook."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from tfm.diagnose.churn_margin import ChurnMargin

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def plot_churn_margin(result: ChurnMargin) -> Figure:
    """Waterfall from the tree baseline to the raw margin, retaining omitted terms in sums."""
    import matplotlib.pyplot as plt

    changes: list[tuple[str, float]] = []
    for kind, count in (("raw", 4), ("embedding", 3)):
        group = result.terms.loc[
            (result.terms["kind"] == kind) & result.terms["contribution"].ne(0)
        ]
        order = np.argsort(-np.abs(group["contribution"].to_numpy()), kind="stable")
        changes.extend(
            (str(term.feature), float(term.contribution))
            for term in group.iloc[order[:count]].itertuples()
        )
        rest = group.iloc[order[count:]]
        if len(rest):
            changes.append((f"Other {kind} features ({len(rest)})", float(rest.contribution.sum())))
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(changes) + 2.3), layout="constrained")
    ax.axvline(0, color="0.65", lw=0.8)
    ax.barh(0, result.baseline, color="#334155")
    current = result.baseline
    for i, (_, change) in enumerate(changes, start=1):
        ax.plot([current, current], [i - 1, i], color="0.7", lw=0.8, zorder=0)
        ax.barh(i, change, left=current, color="#b54434" if change > 0 else "#246899")
        current += change
    ax.barh(len(changes) + 1, result.margin, color="#334155")
    ax.set_yticks(
        range(len(changes) + 2), ["Tree baseline", *[label for label, _ in changes], "Raw margin"]
    )
    ax.invert_yaxis()
    ax.set_xlabel("Six-month churn margin (log-odds)")
    title = f"Baseline {result.baseline:.3f} to margin {result.margin:.3f}   |   score {result.score:.4f}"
    if not changes:
        title += "\nEvery feature contribution is zero"
    ax.set_title(title)
    return fig


def plot_event_fields(
    table: pd.DataFrame, title: str, unit: str, *, include_profile: bool = False
) -> Figure:
    """Sum signed key and value relevance by field. Optionally show a separate profile row."""
    import matplotlib.pyplot as plt

    fields = table.loc[table["component"].isin(["key", "value"])]
    rows = fields.loc[fields["scope"] == "event"]
    grid = rows.pivot_table(index="event", columns="field", values="relevance", aggfunc="sum")
    if grid.empty:
        raise ValueError("No visible event fields to plot")
    if include_profile:
        profile = fields.loc[fields["scope"] == "profile"].groupby("field")["relevance"].sum()
        if not profile.empty:
            grid = pd.concat([grid, profile.to_frame("Profile").T])
    scale = max(float(np.nanmax(np.abs(grid.to_numpy()))), np.finfo(float).eps)
    fig, ax = plt.subplots(
        figsize=(
            max(6, min(20, len(grid.columns) * 0.75)),
            max(2.7, min(18, len(grid) * 0.47 + 2)),
        ),
        layout="constrained",
    )
    colors = plt.get_cmap("RdBu_r").with_extremes(bad="#c6c9cc")
    mesh = ax.imshow(grid.to_numpy(), aspect="auto", cmap=colors, vmin=-scale, vmax=scale)
    ax.set_xticks(range(len(grid.columns)), grid.columns, rotation=45, ha="right")
    step = max(1, int(np.ceil(len(grid) / 30)))
    ticks = list(range(0, len(grid), step))
    if grid.index[-1] == "Profile" and ticks[-1] != len(grid) - 1:
        ticks.append(len(grid) - 1)
    ax.set_yticks(ticks, grid.index[ticks].astype(str))
    ax.set_ylabel("Event index or profile" if include_profile else "Event index (oldest first)")
    ax.set_title(title)
    fig.colorbar(mesh, ax=ax, label=f"Signed relevance ({unit})")
    return fig


def plot_faithfulness(summary: pd.DataFrame) -> Figure:
    """Original-prediction change after masking each fraction of ranked field values."""
    import matplotlib.pyplot as plt

    targets = {
        "masked_logit": "Masked value logit",
        "usr_coordinate": "[USR] coordinate",
        "churn_margin": "Churn margin",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
    for ax, (target, title) in zip(axes, targets.items(), strict=True):
        rows = summary.loc[summary["target"] == target].sort_values(by="fraction")
        for ranking, curve in rows.groupby("ranking", sort=True):
            x = curve["fraction"].to_numpy()
            (line,) = ax.plot(
                x, curve["mean_abs_change"], marker=".", label=str(ranking).replace("_", " ")
            )
            ax.fill_between(
                x,
                curve["ci_low"].to_numpy(),
                curve["ci_high"].to_numpy(),
                color=line.get_color(),
                alpha=0.12,
            )
        ax.set(
            xlabel="Fraction of eligible fields perturbed",
            ylabel="Mean absolute change",
            title=title,
        )
    axes[0].legend(fontsize=8)
    return fig
