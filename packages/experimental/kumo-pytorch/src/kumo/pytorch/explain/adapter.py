# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model adapter protocol and an adapter for any PyTorch module that reads a `Batch`."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn

from kumo.pytorch.contract.batch import Batch

Path = tuple[str, ...]


@runtime_checkable
class ModelAdapter(Protocol):
    """What an explainer needs from a model: one score per sample and output.

    ``score`` returns a float tensor of shape ``[batch.batch_size,
    len(output_names)]``, computed without gradients from a model in
    evaluation mode. ``output_names`` name its columns: classes, a regression
    target or candidate slots.
    """

    output_names: tuple[str, ...]

    def score(self, batch: Batch) -> torch.Tensor:
        """Scores ``[batch.batch_size, len(output_names)]``, without gradients."""
        ...


@runtime_checkable
class GradientAdapter(ModelAdapter, Protocol):
    """A `ModelAdapter` that exposes its input embeddings, for gradient methods.

    ``embed`` returns the tensors the model computes from the batch's inputs
    (for example, the output of an ``nn.Embedding``), and
    ``score_from_embeddings`` scores the batch with some of them replaced, with
    gradients, so attributions can be taken with respect to each embedding.
    """

    def embed(self, batch: Batch) -> Mapping[str, torch.Tensor]:
        """The model's input embeddings for ``batch``, by name, detached."""
        ...

    def score_from_embeddings(
        self, batch: Batch, embeddings: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        """Scores with the given embeddings in place of the model's own, with gradients."""
        ...


class Embeddings(dict[str, torch.Tensor]):
    """Input embeddings by name, and the batch input each one was computed from.

    ``paths[name]`` is the input's path in ``Batch.inputs``, such as
    ``("recent", "category", "values")``, or ``None`` when the embedded tensor
    is not a batch input (for example, after the model reshaped it).
    """

    def __init__(
        self, tensors: Mapping[str, torch.Tensor], paths: Mapping[str, Path | None]
    ) -> None:
        super().__init__(tensors)
        self.paths: dict[str, Path | None] = dict(paths)


def require_inference(model: nn.Module, method: str = "explanation") -> None:
    """Refuse to explain a model with any module in training mode."""

    training = [name or type(model).__name__ for name, m in model.named_modules() if m.training]
    if training:
        raise RuntimeError(
            f"{method} requires a model in inference mode; call model.eval() first "
            f"(training: {', '.join(training[:3])}{', ...' if len(training) > 3 else ''})"
        )


def batch_leaves(value: Any, prefix: Path = ()) -> Iterator[tuple[Path, torch.Tensor]]:
    """Every tensor in a nested input mapping, with its path."""

    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from batch_leaves(item, (*prefix, str(key)))


def leaf(batch: Batch, path: Path) -> torch.Tensor:
    """The tensor at ``path`` in ``batch.inputs``."""

    value: Any = batch.inputs
    for part in path:
        if not isinstance(value, Mapping) or part not in value:
            raise KeyError(f"batch has no input at {'.'.join(path)!r}")
        value = value[part]
    if not isinstance(value, torch.Tensor):
        raise KeyError(f"batch input {'.'.join(path)!r} is not a tensor")
    return value


def replace_leaves(batch: Batch, values: Mapping[Path, torch.Tensor]) -> Batch:
    """``batch`` with the inputs at the given paths replaced; other inputs are shared."""

    def rebuild(node: Any, prefix: Path) -> Any:
        hits = {path for path in values if path[: len(prefix)] == prefix}
        if not hits:
            return node
        if prefix in values:
            return values[prefix]
        return {key: rebuild(item, (*prefix, key)) for key, item in node.items()}

    for path in values:
        original = leaf(batch, path)
        if tuple(values[path].shape) != tuple(original.shape):
            raise ValueError(
                f"replacement for {'.'.join(path)!r} has shape {tuple(values[path].shape)}, "
                f"expected {tuple(original.shape)}"
            )
    return Batch(rebuild(batch.inputs, ()), batch.targets, batch.metadata)


_CALL = re.compile(r"^(.*)\[(\d+)\]$")


class ModuleAdapter:
    """Adapt a PyTorch module that reads a `Batch` to `GradientAdapter`.

    Scores come from ``forward(batch)``, by default ``model(batch)``; a 1-D
    result is one output. ``score`` and ``embed`` run under
    ``torch.no_grad()``; every method refuses a model with a module in
    training mode.

    Embeddings come from two kinds of sources, and the model needs no changes:

    - a submodule, named as in ``model.named_modules()``: its output is the
      embedding, read and replaced with forward hooks. A module called more
      than once per forward pass gives one embedding per call,
      ``"name[0]"``, ``"name[1]"`` and so on, in call order. When the module's
      first argument is a batch input, ``Embeddings.paths`` records which.
    - a float batch input, given as a path tuple such as
      ``("user", "purchases_so_far", "values")``: the input itself, named
      ``"user.purchases_so_far.values"``, replaced in a copy of the batch.

    By default every ``nn.Embedding`` in ``model`` is a source.

    :param model: the module; it must be in evaluation mode when called.
    :param output_names: names of the score columns.
    :param forward: computes the scores from a batch using ``model``.
    :param embeddings: submodule names and input paths to expose; ``None``
        for every ``nn.Embedding``.
    """

    def __init__(
        self,
        model: nn.Module,
        output_names: Sequence[str],
        *,
        forward: Callable[[Batch], torch.Tensor] | None = None,
        embeddings: Sequence[str | Path] | None = None,
    ) -> None:
        names = tuple(str(name) for name in output_names)
        if not names:
            raise ValueError("a model adapter needs at least one output name")
        if len(set(names)) != len(names):
            raise ValueError("output names must be unique")
        self.model = model
        self.output_names = names
        self._forward = forward if forward is not None else model
        modules = dict(model.named_modules())
        if embeddings is None:
            embeddings = [name for name, m in modules.items() if isinstance(m, nn.Embedding)]
        self._modules: dict[str, nn.Module] = {}
        self._paths: dict[str, Path] = {}
        for source in embeddings:
            if isinstance(source, str):
                if source not in modules:
                    raise ValueError(f"model has no submodule {source!r}")
                self._modules[source] = modules[source]
            else:
                path = tuple(source)
                self._paths[".".join(path)] = path
        clash = set(self._modules) & set(self._paths)
        if clash:
            raise ValueError(f"embedding names are both a module and an input: {sorted(clash)}")

    def _scores(self, batch: Batch) -> torch.Tensor:
        scores = self._forward(batch)
        if not isinstance(scores, torch.Tensor):
            raise TypeError(f"the model returned {type(scores).__name__}, not a tensor")
        if scores.ndim == 1:
            scores = scores.unsqueeze(-1)
        expected = (batch.batch_size, len(self.output_names))
        if tuple(scores.shape) != expected:
            raise ValueError(
                f"the model returned scores of shape {tuple(scores.shape)}; expected {expected} "
                "(samples, outputs)"
            )
        return scores.float()

    def score(self, batch: Batch) -> torch.Tensor:
        """Scores ``[batch_size, len(output_names)]``, without gradients."""

        require_inference(self.model, "score")
        with torch.no_grad():
            return self._scores(batch)

    def embed(self, batch: Batch) -> Embeddings:
        """The model's input embeddings for ``batch``, detached."""

        require_inference(self.model, "embed")
        identity = {id(tensor): path for path, tensor in batch_leaves(batch.inputs)}
        tensors: dict[str, torch.Tensor] = {}
        paths: dict[str, Path | None] = {}
        calls: dict[str, list[tuple[torch.Tensor, Path | None]]] = {n: [] for n in self._modules}

        def recorder(name: str):
            def hook(module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
                if not isinstance(output, torch.Tensor):
                    raise TypeError(f"embedding module {name!r} must return a tensor")
                source = args[0] if args and isinstance(args[0], torch.Tensor) else None
                path = identity.get(id(source)) if source is not None else None
                calls[name].append((output.detach(), path))

            return hook

        handles = [m.register_forward_hook(recorder(n)) for n, m in self._modules.items()]
        try:
            with torch.no_grad():
                self._scores(batch)
        finally:
            for handle in handles:
                handle.remove()
        for name, recorded in calls.items():
            for index, (tensor, path) in enumerate(recorded):
                key = name if len(recorded) == 1 else f"{name}[{index}]"
                tensors[key], paths[key] = tensor, path
        for name, path in self._paths.items():
            value = leaf(batch, path)
            if not value.is_floating_point():
                raise TypeError(
                    f"input {name!r} is {value.dtype}, not float; expose the module that "
                    "embeds it instead"
                )
            tensors[name], paths[name] = value.detach(), path
        return Embeddings(tensors, paths)

    def score_from_embeddings(
        self, batch: Batch, embeddings: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        """Scores with the given embeddings in place of the model's own.

        Gradients flow to the given tensors unless called under
        ``torch.no_grad()``. Embeddings not given are computed as usual.
        """

        require_inference(self.model, "score_from_embeddings")
        by_module: dict[str, dict[int | None, torch.Tensor]] = {}
        inputs: dict[Path, torch.Tensor] = {}
        for key, tensor in embeddings.items():
            if key in self._paths:
                inputs[self._paths[key]] = tensor
                continue
            match = _CALL.match(key)
            name, call = (match[1], int(match[2])) if match else (key, None)
            if name not in self._modules:
                raise KeyError(f"unknown embedding {key!r}")
            by_module.setdefault(name, {})[call] = tensor
        counts = dict.fromkeys(by_module, 0)

        def replacer(name: str):
            def hook(module: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
                index = counts[name]
                counts[name] += 1
                given = by_module[name]
                value = given.get(index, given.get(None) if index == 0 else None)
                if value is None:
                    return None
                if tuple(value.shape) != tuple(output.shape):
                    label = name if None in given else f"{name}[{index}]"
                    raise ValueError(
                        f"embedding {label!r} has shape {tuple(value.shape)}, "
                        f"expected {tuple(output.shape)}"
                    )
                return value.to(output.dtype)

            return hook

        handles = [self._modules[n].register_forward_hook(replacer(n)) for n in by_module]
        try:
            scores = self._scores(replace_leaves(batch, inputs) if inputs else batch)
        finally:
            for handle in handles:
                handle.remove()
        for name, given in by_module.items():
            used = counts[name]
            wanted = [index for index in given if index is not None and index >= used]
            if (None in given and used != 1) or wanted:
                raise ValueError(
                    f"module {name!r} was called {used} times, which does not match the "
                    f"embeddings given for it: {sorted(map(str, given))}"
                )
        return scores


class CandidateAdapter(ModuleAdapter):
    """A `ModuleAdapter` for a ranking model that scores each candidate of one set.

    The model returns ``[batch_size, candidates]`` scores, padded like the
    candidate input; the adapter pads them to ``max_candidates`` columns, named
    ``candidate_0`` and onward, with NaN for slots without a candidate.
    `candidate_ids` gives each sample's candidate IDs in column order.

    :param input: the `CandidateSource` input whose ``valid`` marks real slots.
    :param candidate_set: the `CandidateSetSpec` name in
        ``metadata["candidate_entity_ids"]``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        input: str,
        candidate_set: str,
        max_candidates: int,
        forward: Callable[[Batch], torch.Tensor] | None = None,
        embeddings: Sequence[str | Path] | None = None,
    ) -> None:
        if max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        raw = forward if forward is not None else model
        self.input, self.candidate_set, self.max_candidates = input, candidate_set, max_candidates

        def padded(batch: Batch) -> torch.Tensor:
            scores = raw(batch)
            valid = batch.inputs[input]["valid"]
            if tuple(scores.shape) != tuple(valid.shape):
                raise ValueError(
                    f"candidate scores have shape {tuple(scores.shape)}; expected "
                    f"{tuple(valid.shape)}, the shape of {input!r} valid"
                )
            if scores.shape[1] > max_candidates:
                raise ValueError(
                    f"batch has {scores.shape[1]} candidate slots; max_candidates is "
                    f"{max_candidates}"
                )
            scores = scores.float().masked_fill(~valid.bool(), float("nan"))
            return nn.functional.pad(scores, (0, max_candidates - scores.shape[1]), value=torch.nan)

        super().__init__(
            model,
            [f"candidate_{slot}" for slot in range(max_candidates)],
            forward=padded,
            embeddings=embeddings,
        )

    def candidate_ids(self, batch: Batch) -> tuple[tuple[Any, ...], ...]:
        """Each sample's candidate IDs, aligned with the score columns."""

        return tuple(batch.metadata["candidate_entity_ids"][self.candidate_set])
