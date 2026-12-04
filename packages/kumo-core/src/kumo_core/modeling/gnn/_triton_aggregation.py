# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fuse configurable finite FP32 COO reductions and first-order gradients."""

from typing import cast

import torch
import triton
import triton.language as tl
from torch import Tensor

_SUM = tl.constexpr(0)
_MEAN = tl.constexpr(1)
_MIN = tl.constexpr(2)
_MAX = tl.constexpr(3)
_STD = tl.constexpr(4)
_REDUCTIONS = ("sum", "mean", "min", "max", "std")


@triton.jit
def _edge_indices(
    edges: tl.tensor, edge: tl.tensor, shape: tl.tuple
) -> tuple[tl.tensor, tl.tensor, tl.tensor]:
    edge_count, destinations, sources = shape
    active = edge < edge_count
    source = tl.load(edges + edge, active, other=0)
    target = tl.load(edges + edge_count + edge, active, other=0)
    source = tl.where(source < 0, source + sources, source)
    in_bounds = (
        (source >= 0) & (source < sources) & (target >= 0) & (target < destinations)
    )
    tl.device_assert((~active) | in_bounds, "COO index out of bounds")
    return source, target, active & in_bounds


@triton.jit
def _initialize(
    workspace: tl.tuple,
    shape: tl.tuple,
    statistics_const: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    statistics, counts = workspace
    elements, rows = shape
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    for slot in tl.static_range(len(statistics_const)):
        initial = 0.0
        if statistics_const[slot] == _MIN:
            initial = float("inf")
        elif statistics_const[slot] == _MAX:
            initial = -float("inf")
        tl.store(statistics + slot * elements + offset, initial, offset < elements)
    tl.store(counts + offset, 0, offset < rows)


@triton.jit(debug=True)
def _accumulate(
    inputs: tl.tuple,
    workspace: tl.tuple,
    shape: tl.tuple,
    configuration: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    channels_const: tl.constexpr = configuration[0]
    statistics_const: tl.constexpr = configuration[1]
    features, edges = inputs
    statistics, counts = workspace
    destinations = shape[1]
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    edge, channel = offset // channels_const, offset % channels_const
    source, target, valid = _edge_indices(edges, edge, shape)
    value = tl.load(features + source * channels_const + channel, valid, other=0)
    index = target * channels_const + channel
    elements = destinations * channels_const
    for slot in tl.static_range(len(statistics_const)):
        pointer = statistics + slot * elements + index
        if statistics_const[slot] == _SUM:
            tl.atomic_add(pointer, value, valid, sem="relaxed")
        elif statistics_const[slot] == _STD:
            tl.atomic_add(pointer, value * value, valid, sem="relaxed")
        elif statistics_const[slot] == _MIN:
            tl.atomic_min(pointer, value, valid, sem="relaxed")
        else:
            tl.atomic_max(pointer, value, valid, sem="relaxed")
    tl.atomic_add(counts + target, 1, valid & (channel == 0), sem="relaxed")


@triton.jit
def _finalize(
    workspace: tl.tuple,
    output: tl.tensor,
    destinations: tl.tensor,
    configuration: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    channels_const: tl.constexpr = configuration[0]
    statistics_const: tl.constexpr = configuration[1]
    reductions: tl.constexpr = configuration[2]
    statistics, counts = workspace
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    elements = destinations * channels_const
    valid = offset < elements
    row, channel = offset // channels_const, offset % channels_const
    count = tl.load(counts + row, valid, other=0)
    total = tl.full((block_size,), 0, tl.float32)
    square = tl.full((block_size,), 0, tl.float32)
    minimum = tl.full((block_size,), 0, tl.float32)
    maximum = tl.full((block_size,), 0, tl.float32)
    for slot in tl.static_range(len(statistics_const)):
        value = tl.load(statistics + slot * elements + offset, valid, other=0)
        if statistics_const[slot] == _SUM:
            total = value
        elif statistics_const[slot] == _STD:
            square = value
        elif statistics_const[slot] == _MIN:
            minimum = tl.where(count > 0, value, 0)
        else:
            maximum = tl.where(count > 0, value, 0)
    mean = tl.div_rn(total, tl.maximum(count, 1).to(tl.float32))
    deviation = tl.full((block_size,), 0, tl.float32)
    for slot in tl.static_range(len(statistics_const)):
        if statistics_const[slot] == _STD:
            # Moment subtraction amplifies division error for small variance.
            square_mean = tl.div_rn(square, tl.maximum(count, 1).to(tl.float32))
            deviation = tl.sqrt_rn(tl.maximum(square_mean - mean * mean, 1.0e-5))
            deviation = tl.where(deviation <= 0.0031622776601683794, 0, deviation)
            tl.store(statistics + slot * elements + offset, deviation, valid)
    index = row * len(reductions) * channels_const + channel
    for slot in tl.static_range(len(reductions)):
        if reductions[slot] == _SUM:
            value = total
        elif reductions[slot] == _MEAN:
            value = mean
        elif reductions[slot] == _MIN:
            value = minimum
        elif reductions[slot] == _MAX:
            value = maximum
        else:
            value = deviation
        tl.store(output + index + slot * channels_const, value, valid)


@triton.jit
def _initialize_backward(
    buffers: tl.tuple, shape: tl.tuple, block_size: tl.constexpr
) -> None:
    gradient, ties = buffers
    sources, tie_elements = shape
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    tl.store(gradient + offset, 0, offset < sources)
    tl.store(ties + offset, 0, offset < tie_elements)


@triton.jit(debug=True)
def _count_ties(
    inputs: tl.tuple,
    ties: tl.tensor,
    shape: tl.tuple,
    configuration: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    channels_const: tl.constexpr = configuration[0]
    statistics_const: tl.constexpr = configuration[1]
    extrema: tl.constexpr = configuration[3]
    features, edges, statistics = inputs
    destinations = shape[1]
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    edge, channel = offset // channels_const, offset % channels_const
    source, target, valid = _edge_indices(edges, edge, shape)
    value = tl.load(features + source * channels_const + channel, valid, other=0)
    index = target * channels_const + channel
    elements = destinations * channels_const
    for tie_slot in tl.static_range(len(extrema)):
        for slot in tl.static_range(len(statistics_const)):
            if statistics_const[slot] == extrema[tie_slot]:
                extreme = tl.load(statistics + slot * elements + index, valid, other=0)
                tl.atomic_add(
                    ties + tie_slot * elements + index,
                    1,
                    valid & (value == extreme),
                    sem="relaxed",
                )


@triton.jit(debug=True)
def _backward(
    inputs: tl.tuple,
    result: tl.tensor,
    shape: tl.tuple,
    configuration: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    channels_const: tl.constexpr = configuration[0]
    statistics_const: tl.constexpr = configuration[1]
    reductions: tl.constexpr = configuration[2]
    extrema: tl.constexpr = configuration[3]
    features, edges, statistics, counts, ties, gradient = inputs
    destinations = shape[1]
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    edge, channel = offset // channels_const, offset % channels_const
    source, target, valid = _edge_indices(edges, edge, shape)
    value = tl.load(features + source * channels_const + channel, valid, other=0)
    index = target * channels_const + channel
    elements = destinations * channels_const
    count = tl.maximum(tl.load(counts + target, valid, other=1), 1)
    total = tl.full((block_size,), 0, tl.float32)
    deviation = tl.full((block_size,), 0, tl.float32)
    for slot in tl.static_range(len(statistics_const)):
        if statistics_const[slot] == _SUM:
            total = tl.load(statistics + slot * elements + index, valid, other=0)
        elif statistics_const[slot] == _STD:
            deviation = tl.load(statistics + slot * elements + index, valid, other=0)
    mean = tl.div_rn(total, count.to(tl.float32))
    delta = tl.full((block_size,), 0, tl.float32)
    for reduction_slot in tl.static_range(len(reductions)):
        upstream = tl.load(
            gradient
            + target * len(reductions) * channels_const
            + reduction_slot * channels_const
            + channel,
            valid,
            other=0,
        )
        if reductions[reduction_slot] == _SUM:
            delta += upstream
        elif reductions[reduction_slot] == _MEAN:
            delta += upstream / count
        elif reductions[reduction_slot] == _STD:
            delta += tl.where(
                deviation > 0,
                upstream * (value - mean) / (count * tl.maximum(deviation, 1.0e-5)),
                0,
            )
        else:
            for tie_slot in tl.static_range(len(extrema)):
                if extrema[tie_slot] == reductions[reduction_slot]:
                    for slot in tl.static_range(len(statistics_const)):
                        if statistics_const[slot] == extrema[tie_slot]:
                            extreme = tl.load(
                                statistics + slot * elements + index, valid, other=0
                            )
                    # Native scatter_reduce includes its initial zero in zero ties.
                    tie_count = tl.load(
                        ties + tie_slot * elements + index, valid, other=0
                    ) + (extreme == 0).to(tl.int32)
                    delta += tl.where(
                        value == extreme, upstream / tl.maximum(tie_count, 1), 0
                    )
    tl.atomic_add(
        result + source * channels_const + channel, delta, valid, sem="relaxed"
    )


class _AggregationContext(torch.autograd.function.FunctionCtx):
    saved_tensors: tuple[Tensor, ...]
    reductions: tuple[int, ...]
    statistics: tuple[int, ...]
    destinations: int


class _FusedAggregation(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _AggregationContext,
        features: Tensor,
        edges: Tensor,
        destinations: int,
        reductions: tuple[int, ...],
    ) -> Tensor:
        """Compute reductions and retain tensors needed by first-order backward.

        Args:
            ctx: Autograd context owning saved feature, edge and result tensors.
            features: Contiguous CUDA FP32 source features.
            edges: Contiguous CUDA int64 COO adjacency.
            destinations: Number of output rows.
            reductions: Ordered reduction identifiers, including repetitions.

        Returns:
            Concatenated requested reductions for each destination.
        """
        channels = features.size(1)
        elements = destinations * channels
        statistics_names = tuple(
            name
            for name in (_SUM.value, _STD.value, _MIN.value, _MAX.value)
            if name in reductions
            or (
                name == _SUM.value
                and (_MEAN.value in reductions or _STD.value in reductions)
            )
        )
        statistics = features.new_empty((len(statistics_names), destinations, channels))
        counts = torch.empty(destinations, device=features.device, dtype=torch.int32)
        output = features.new_empty((destinations, len(reductions) * channels))
        configuration = (channels, statistics_names, reductions)
        with torch.cuda.device(features.device):
            if elements:
                _initialize[(triton.cdiv(elements, 256),)](
                    (statistics, counts),
                    (elements, destinations),
                    statistics_names,
                    256,
                )
                if edges.size(1):
                    _accumulate[(triton.cdiv(edges.size(1) * channels, 256),)](
                        (features, edges),
                        (statistics, counts),
                        (edges.size(1), destinations, features.size(0)),
                        configuration,
                        256,
                    )
                _finalize[(triton.cdiv(elements, 256),)](
                    (statistics, counts),
                    output,
                    destinations,
                    configuration,
                    256,
                    # Triton launch option, outside the kernel's typed signature.
                    enable_fp_fusion=False,  # ty: ignore[unknown-argument]
                )
        ctx.save_for_backward(features, edges, statistics, counts)
        ctx.reductions = reductions
        ctx.statistics = statistics_names
        ctx.destinations = destinations
        return output

    @staticmethod
    def backward(
        ctx: _AggregationContext, *grad_outputs: Tensor
    ) -> tuple[Tensor, None, None, None]:
        """Accumulate feature gradients, including extrema tie counts.

        Args:
            ctx: Context saved by forward.
            grad_outputs: Upstream gradient of the single concatenated output.

        Returns:
            Source feature gradients and None for nondifferentiable arguments.

        Raises:
            RuntimeError: If higher-order gradients are requested.
        """
        (gradient,) = grad_outputs
        if torch.is_grad_enabled():
            raise RuntimeError("Fused aggregation supports first-order gradients only")
        features, edges, statistics, counts = ctx.saved_tensors
        channels = features.size(1)
        destinations = ctx.destinations
        extrema = tuple(
            name for name in (_MIN.value, _MAX.value) if name in ctx.reductions
        )
        configuration = (channels, ctx.statistics, ctx.reductions, extrema)
        result = torch.empty_like(features)
        ties = torch.empty(
            (len(extrema), destinations, channels),
            device=features.device,
            dtype=torch.int32,
        )
        elements = max(features.numel(), ties.numel())
        with torch.cuda.device(features.device):
            if elements:
                _initialize_backward[(triton.cdiv(elements, 256),)](
                    (result, ties), (features.numel(), ties.numel()), 256
                )
            if edges.size(1):
                grid = (triton.cdiv(edges.size(1) * channels, 256),)
                if extrema:
                    _count_ties[grid](
                        (features, edges, statistics),
                        ties,
                        (edges.size(1), destinations, features.size(0)),
                        configuration,
                        256,
                    )
                _backward[grid](
                    (features, edges, statistics, counts, ties, gradient.contiguous()),
                    result,
                    (edges.size(1), destinations, features.size(0)),
                    configuration,
                    256,
                    # Triton launch option, outside the kernel's typed signature.
                    enable_fp_fusion=False,  # ty: ignore[unknown-argument]
                )
        return result, None, None, None


def aggregate(
    features: Tensor,
    edges: Tensor,
    destinations: int,
    reductions: tuple[str, ...] = ("sum", "mean", "min", "max", "std"),
) -> Tensor:
    """Compute requested reductions without edge-feature intermediates.

    Args:
        features: Finite CUDA FP32 source features, shape [sources, channels].
        edges: CUDA int64 source/destination indices, shape [2, edges]. Negative
            source indices wrap as in PyTorch; destinations must be nonnegative.
        destinations: Destination count, including empty rows.
        reductions: Nonempty ordered selection of sum, mean, min, max and std.
            Repetitions are supported.

    Returns:
        Requested reductions concatenated along the feature dimension.

    Raises:
        ValueError: If devices, dtypes, shapes or destination count are unsupported.
        RuntimeError: If higher-order gradients are requested, or asynchronously
            on CUDA synchronization when a source or destination is out of bounds.
    """
    if not reductions or any(name not in _REDUCTIONS for name in reductions):
        raise ValueError("Expected nonempty reductions from sum, mean, min, max, std")
    if (
        features.device.type != "cuda"
        or features.dtype != torch.float32
        or features.ndim != 2
        or features.size(1) == 0
        or edges.device != features.device
        or edges.dtype != torch.int64
        or edges.ndim != 2
        or edges.size(0) != 2
        or destinations < 0
        or (destinations == 0 and edges.size(1) != 0)
    ):
        raise ValueError("Expected finite CUDA FP32 features and int64 COO edges")
    return cast(
        Tensor,
        _FusedAggregation.apply(
            features.contiguous(),
            edges.contiguous(),
            destinations,
            tuple(_REDUCTIONS.index(name) for name in reductions),
        ),
    )
