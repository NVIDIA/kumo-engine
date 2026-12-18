# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A model adapter protocol so explainers can call any model, bridges to Captum and SHAP,
reference explainers, and checks that an attribution is faithful to the model.

Explainers depend only on `ModelAdapter` (scores) and `GradientAdapter`
(scores from input embeddings), never on model internals. `kernel_shap`,
`leave_one_out`, `field_shapley` and `integrated_gradients` explain over
explanation units; `permutation_importance` and `effect_curves` explain a whole
split through `Task.intervene`. `Explanation` records their results in one format, tied to
the model, and saved with the artifact.
"""

from kumo.pytorch.explain.adapter import (
    CandidateAdapter,
    Embeddings,
    GradientAdapter,
    ModelAdapter,
    ModuleAdapter,
    require_inference,
)
from kumo.pytorch.explain.bridges import (
    DenseFunction,
    MaskFunction,
    captum_attribute,
    shap_attribute,
)
from kumo.pytorch.explain.decode import decode, positions
from kumo.pytorch.explain.explainers import (
    deletion_check,
    effect_curves,
    field_shapley,
    integrated_gradients,
    kernel_shap,
    leave_one_out,
    permutation_importance,
)
from kumo.pytorch.explain.faithfulness import (
    REPORT_SCHEMA,
    Curve,
    EditGroup,
    Faithfulness,
    add_noise_column,
    by_attribution,
    edit_groups,
    elapsed_since,
    event_units,
    newest_first,
    noise_report,
    oldest_first,
    plant_canaries,
    random_order,
    rank_agreement,
    score_by_elapsed,
    seed_report,
    unit_attributions,
)
from kumo.pytorch.explain.records import (
    Attribution,
    Explanation,
    Explanations,
    ModelIdentity,
    weights_fingerprint,
)
from kumo.pytorch.explain.reference import for_architecture

__all__ = [
    "ModelAdapter",
    "GradientAdapter",
    "ModuleAdapter",
    "CandidateAdapter",
    "Embeddings",
    "for_architecture",
    "require_inference",
    "decode",
    "positions",
    "DenseFunction",
    "MaskFunction",
    "captum_attribute",
    "shap_attribute",
    "Explanation",
    "Attribution",
    "Explanations",
    "ModelIdentity",
    "weights_fingerprint",
    "EditGroup",
    "edit_groups",
    "event_units",
    "unit_attributions",
    "by_attribution",
    "newest_first",
    "oldest_first",
    "random_order",
    "Faithfulness",
    "Curve",
    "REPORT_SCHEMA",
    "rank_agreement",
    "seed_report",
    "add_noise_column",
    "noise_report",
    "plant_canaries",
    "elapsed_since",
    "score_by_elapsed",
    "kernel_shap",
    "leave_one_out",
    "field_shapley",
    "integrated_gradients",
    "deletion_check",
    "permutation_importance",
    "effect_curves",
]
