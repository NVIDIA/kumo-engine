# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the fitted PRAGMA-like churn classifier and its evaluation records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from tfm.config import RecipeConfig
from tfm.contracts.errors import UnsupportedCombinationError
from tfm.contracts.schema import EntityProfile
from tfm.inference.churn_bundle import (
    CHURN_BUNDLE_FORMAT,
    CHURN_BUNDLE_VERSION,
    churn_bundle_problems,
    read_churn_bundle,
    write_churn_bundle,
)
from tfm.runtime.common import stage
from tfm.runtime.evaluate import ScoringExport


def export_churn_bundle(
    run_dir: Path,
    config: RecipeConfig,
    export: ScoringExport,
    metrics: Mapping[str, Mapping[str, float]],
    profiles: Sequence[EntityProfile],
    *,
    recipe: str,
    device: torch.device,
) -> dict[str, Any]:
    """Write `run_dir/churn_bundle` from `export`; return what `probe_manifest.json` records.

    `profiles` are the ones the arm's raw features read, and `device` the one
    the evaluation embedded on. A run of another composition
    (`churn_bundle_problems`), without the churn arm, or whose checkpoint is not
    bound to its tokenizer state and config, writes none and records why.
    """
    problems = churn_bundle_problems(config)
    if problems:
        reason = "No churn bundle: " + "; ".join(problems) + "."
        stage(f"evaluate: {reason}")
        return {"written": False, "reason": reason}
    task = export.task
    if export.fitted is None or task is None or task.eval_vectors is None:
        reason = f"No churn bundle: the {export.arm} arm did not run."
        stage(f"evaluate: {reason}")
        return {"written": False, "reason": reason}
    try:
        path = write_churn_bundle(
            run_dir,
            config=config,
            recipe=recipe,
            device=device,
            fitted=export.fitted,
            metrics=metrics.get(export.arm, {}),
            train_sequences=task.train_sequences,
            train_labels=task.y_train,
            eval_sequences=task.eval_sequences,
            eval_labels=task.y_eval,
            eval_batch=task.eval_batch,
            eval_vectors=task.eval_vectors,
            profiles={profile.entity_id: profile for profile in profiles},
        )
    except UnsupportedCombinationError as exc:
        stage(f"evaluate: {exc}")
        return {"written": False, "reason": str(exc)}
    manifest = read_churn_bundle(run_dir)
    stage(f"evaluate: wrote the {export.arm} churn bundle to {path}")
    return {
        "written": True,
        "path": path.name,
        "format": CHURN_BUNDLE_FORMAT,
        "format_version": CHURN_BUNDLE_VERSION,
        "arm": export.arm,
        "heldout_rows": manifest["heldout"]["rows"],
        "heldout_positive": manifest["heldout"]["positive"],
        "train_rows": manifest["train"]["rows"],
    }
