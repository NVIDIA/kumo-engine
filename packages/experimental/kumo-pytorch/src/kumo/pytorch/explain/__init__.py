# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A model adapter protocol so explainers can call any model, and bridges to Captum and SHAP.

Explainers depend only on `ModelAdapter` (scores) and `GradientAdapter`
(scores from input embeddings), never on model internals.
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
]
