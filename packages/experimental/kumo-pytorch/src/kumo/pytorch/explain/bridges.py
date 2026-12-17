# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bridges from a `GradientAdapter` to tensor-based explainers such as Captum and SHAP.

Captum and SHAP are optional: the bridges are plain callables, and only
`captum_attribute` and `shap_attribute` import those libraries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.explain.adapter import GradientAdapter
from kumo.pytorch.explain.decode import decode, positions


def _output_index(adapter: GradientAdapter, output: int | str) -> int:
    if isinstance(output, str):
        if output not in adapter.output_names:
            raise ValueError(f"unknown output {output!r}; outputs are {adapter.output_names}")
        return adapter.output_names.index(output)
    if not 0 <= output < len(adapter.output_names):
        raise ValueError(f"output {output} is out of range for {len(adapter.output_names)}")
    return output


class DenseFunction:
    """One batch's embeddings as dense tensors, and the model as a function of them.

    ``inputs`` are the embeddings in ``names`` order, and calling the function
    with tensors shaped like them returns the scores
    ``[batch_size, outputs]``, with gradients. This is the ``forward_func``
    and ``inputs`` Captum expects. Tensors that stack ``k`` copies of the
    inputs along the first dimension, as Captum does for integration steps,
    give ``k`` stacked score blocks. `decode` maps attributions back to source
    rows.

    :param adapter: the model.
    :param batch: the batch, built with ``provenance=True`` to decode.
    :param embeddings: names to keep from ``adapter.embed(batch)``; all by default.
    """

    def __init__(
        self, adapter: GradientAdapter, batch: Batch, *, embeddings: Sequence[str] | None = None
    ) -> None:
        computed = adapter.embed(batch)
        names = tuple(computed) if embeddings is None else tuple(embeddings)
        missing = [name for name in names if name not in computed]
        if missing:
            raise KeyError(f"unknown embeddings {missing}; the model has {sorted(computed)}")
        self.adapter, self.batch, self.names = adapter, batch, names
        self.inputs: tuple[torch.Tensor, ...] = tuple(computed[name] for name in names)
        paths = getattr(computed, "paths", {})
        self.paths = {name: paths.get(name) for name in names}

    def __call__(self, *tensors: torch.Tensor) -> torch.Tensor:
        if len(tensors) != len(self.inputs):
            raise ValueError(f"expected {len(self.inputs)} tensors, one per embedding")
        copies = set()
        for name, tensor, base in zip(self.names, tensors, self.inputs, strict=True):
            rows = base.shape[0] if base.ndim else 1
            if tuple(tensor.shape[1:]) != tuple(base.shape[1:]) or tensor.shape[0] % rows:
                raise ValueError(
                    f"{name!r} has shape {tuple(tensor.shape)}; expected copies of "
                    f"{tuple(base.shape)} stacked on the first dimension"
                )
            copies.add(tensor.shape[0] // rows)
        if len(copies) != 1:
            raise ValueError("every tensor must stack the same number of copies")
        (count,) = copies
        blocks = [torch.chunk(tensor, count) for tensor in tensors] if count > 1 else None
        scores = [
            self.adapter.score_from_embeddings(
                self.batch,
                dict(zip(self.names, tensors if blocks is None else [b[k] for b in blocks])),
            )
            for k in range(count)
        ]
        return scores[0] if count == 1 else torch.cat(scores)

    def decode(self, attributions: torch.Tensor | Sequence[torch.Tensor]) -> Any:
        """`decode` for attributions given in ``names`` order, as Captum returns them."""

        if isinstance(attributions, torch.Tensor):
            attributions = (attributions,)
        return decode(self.batch, dict(zip(self.names, attributions, strict=True)), self.paths)


class MaskFunction:
    """The model on one sample as a function of which of its input elements are kept.

    Features are the sample's valid input elements (`positions`), one per
    token, event field or entity value an embedding covers. Calling it with
    masks ``[n, features]`` (1 keeps an element, 0 replaces its embedding with
    the baseline) returns that sample's scores ``[n, outputs]`` as NumPy, the
    function SHAP's ``KernelExplainer`` takes, with ``background`` and
    ``instance`` as its data. Masking an embedding is a model-side
    perturbation; to remove the source rows themselves, use `Task.perturb`.

    :param adapter: the model.
    :param batch: the batch, built with ``provenance=True``.
    :param sample: the sample to explain.
    :param baselines: per embedding name, the tensor masked elements take;
        zeros by default.
    :param embeddings: names whose elements are features; all by default.
        The others keep their values.
    """

    def __init__(
        self,
        adapter: GradientAdapter,
        batch: Batch,
        sample: int,
        *,
        baselines: Mapping[str, torch.Tensor] | None = None,
        embeddings: Sequence[str] | None = None,
    ) -> None:
        if not 0 <= sample < batch.batch_size:
            raise ValueError(f"sample {sample} is out of range for {batch.batch_size}")
        computed = adapter.embed(batch)
        names = tuple(computed) if embeddings is None else tuple(embeddings)
        missing = [name for name in names if name not in computed]
        if missing:
            raise KeyError(f"unknown embeddings {missing}; the model has {sorted(computed)}")
        paths = getattr(computed, "paths", {})
        table = positions(batch, {name: paths.get(name) for name in names})
        keep = np.array(table["sample"].to_pylist()) == sample
        keep &= np.array([v is not False for v in table["valid"].to_pylist()], dtype=bool)
        self.adapter, self.batch, self.sample = adapter, batch, sample
        self.embeddings = {name: computed[name] for name in names}
        self.baselines = {
            name: (baselines or {}).get(name, torch.zeros_like(tensor))
            for name, tensor in self.embeddings.items()
        }
        self.positions = table.filter(keep)
        self._features = [
            (name, tuple(index))
            for name, index in zip(
                self.positions["name"].to_pylist(), self.positions["index"].to_pylist()
            )
        ]

    @property
    def background(self) -> np.ndarray:
        """One row with every element masked."""

        return np.zeros((1, len(self._features)))

    @property
    def instance(self) -> np.ndarray:
        """One row with every element kept."""

        return np.ones((1, len(self._features)))

    def __call__(self, masks: Any) -> np.ndarray:
        masks = np.asarray(masks, dtype=float).reshape(-1, len(self._features))
        rows = []
        for mask in masks:
            masked = {name: tensor.clone() for name, tensor in self.embeddings.items()}
            for keep, (name, index) in zip(mask, self._features):
                if keep < 0.5:
                    masked[name][index] = self.baselines[name][index]
            with torch.no_grad():
                scores = self.adapter.score_from_embeddings(self.batch, masked)
            rows.append(scores[self.sample].detach().double().cpu().numpy())
        return np.stack(rows) if rows else np.zeros((0, len(self.adapter.output_names)))

    def decode(self, values: Any) -> Any:
        """`positions` of the features, with one ``attribution`` per feature."""

        import pyarrow as pa

        array = np.asarray(values, dtype=float).reshape(-1)
        if array.shape[0] != len(self._features):
            raise ValueError(f"expected {len(self._features)} values, got {array.shape[0]}")
        return self.positions.append_column("attribution", pa.array(array))


def captum_attribute(
    adapter: GradientAdapter,
    batch: Batch,
    method: str = "IntegratedGradients",
    *,
    output: int | str = 0,
    embeddings: Sequence[str] | None = None,
    **kwargs: Any,
) -> Any:
    """Run a Captum attribution method on the adapter's embeddings and `decode` the result.

    ``method`` names a class in ``captum.attr`` that takes ``forward_func``;
    ``kwargs`` go to its ``attribute`` (for example ``baselines`` and
    ``n_steps``). Requires Captum.

    :param output: the output to explain, by index or name.
    """

    try:
        from captum import attr
    except ImportError as error:
        raise ImportError("captum_attribute requires Captum: pip install captum") from error
    function = DenseFunction(adapter, batch, embeddings=embeddings)
    explainer = getattr(attr, method)(function)
    result = explainer.attribute(function.inputs, target=_output_index(adapter, output), **kwargs)
    return function.decode(result)


def shap_attribute(
    adapter: GradientAdapter,
    batch: Batch,
    sample: int,
    *,
    output: int | str = 0,
    baselines: Mapping[str, torch.Tensor] | None = None,
    embeddings: Sequence[str] | None = None,
    **kwargs: Any,
) -> Any:
    """Kernel SHAP over one sample's input elements, through `MaskFunction`.

    ``kwargs`` go to ``KernelExplainer.shap_values`` (for example
    ``nsamples``). Returns the features' `positions` with an ``attribution``
    column. Requires SHAP.

    :param output: the output to explain, by index or name.
    :param baselines: as for `MaskFunction`.
    :param embeddings: as for `MaskFunction`.
    """

    try:
        import shap
    except ImportError as error:
        raise ImportError("shap_attribute requires SHAP: pip install shap") from error
    function = MaskFunction(adapter, batch, sample, baselines=baselines, embeddings=embeddings)
    index = _output_index(adapter, output)
    values = shap.KernelExplainer(function, function.background).shap_values(
        function.instance, **kwargs
    )
    if isinstance(values, list):  # older SHAP: one array per output
        values = values[index]
    values = np.asarray(values)
    if values.ndim == 3:  # newer SHAP: [rows, features, outputs]
        values = values[..., index]
    return function.decode(values)
