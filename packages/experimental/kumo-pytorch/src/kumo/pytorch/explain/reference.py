# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapters for the reference architectures in `kumo.pytorch.architectures`."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import torch

from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.explain.adapter import ModuleAdapter, Path
from kumo.pytorch.models.model import MultiObjectiveModel
from kumo.pytorch.models.protocols import LabeledBatch
from kumo.pytorch.objectives import ClassificationObjective


def for_architecture(
    model: MultiObjectiveModel,
    adapt: Callable[[Batch], Any],
    *,
    readout: Literal["classification", "entity"] = "classification",
    class_names: Sequence[str] | None = None,
    features: Callable[[Batch], Mapping[str, torch.Tensor]] | None = None,
    embeddings: Sequence[str | Path] | None = None,
) -> ModuleAdapter:
    """A `ModuleAdapter` for a reference-architecture model, with no user code.

    ``readout="classification"`` scores the class logits of a model from
    `for_classification`; ``"entity"`` returns the encoder's entity
    representation, one output per dimension, for example to explain a
    pre-trained encoder. The batch goes through ``adapt`` (`Architecture.adapt`)
    and is wrapped in a `LabeledBatch` with placeholder labels, which the
    readout never reads. Embeddings default to every ``nn.Embedding`` in the
    model; since ``adapt`` reshapes the inputs, their ``paths`` are ``None``.

    :param model: the architecture's model, or one from `for_classification`.
    :param adapt: `Architecture.adapt`, from a `Batch` to the model's batch.
    :param readout: ``"classification"`` or ``"entity"``.
    :param class_names: names of the classes; default ``class_0`` and onward.
    :param features: tabular features for a `TabularFusionConfig` encoder.
    :param embeddings: as for `ModuleAdapter`.
    """

    def entity(batch: Batch) -> torch.Tensor:
        inputs = adapt(batch)
        labels = torch.zeros(batch.batch_size, dtype=torch.long)
        wrapped = LabeledBatch(inputs, labels, dict(features(batch)) if features else {})
        return model.encode(wrapped).representations["entity"]

    if readout == "entity":
        width = getattr(model.encoder, "output_width", None)
        if width is None:
            raise TypeError("the entity readout requires an encoder with output_width")
        names: Sequence[str] = [f"entity_{index}" for index in range(int(width))]
        forward = entity
    elif readout == "classification":
        head = model.objectives["classification"] if "classification" in model.objectives else None
        if not isinstance(head, ClassificationObjective):
            raise TypeError("the classification readout requires a model from for_classification")
        classes = head.projection.out_features
        names = class_names if class_names is not None else [f"class_{i}" for i in range(classes)]
        if len(names) != classes:
            raise ValueError(f"class_names has {len(names)} names for {classes} classes")

        def forward(batch: Batch) -> torch.Tensor:
            return head.projection(entity(batch))
    else:
        raise ValueError(f"unknown readout {readout!r}; use 'classification' or 'entity'")
    return ModuleAdapter(model, names, forward=forward, embeddings=embeddings)
