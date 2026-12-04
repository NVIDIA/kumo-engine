# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fuse five finite FP32 COO reductions and their first-order gradients."""

from typing import cast

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _initialize(workspace: tl.tuple, shape: tl.tuple, block_size: tl.constexpr) -> None:
    statistics, counts = workspace
    elements, rows = shape
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    valid = offset < elements
    tl.store(statistics + offset, 0, valid)
    tl.store(statistics + elements + offset, 0, valid)
    tl.store(statistics + 2 * elements + offset, float("inf"), valid)
    tl.store(statistics + 3 * elements + offset, -float("inf"), valid)
    tl.store(counts + offset, 0, offset < rows)


@triton.jit
def _accumulate(
    inputs: tl.tuple,
    workspace: tl.tuple,
    shape: tl.tuple,
    channels_const: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    features, edges = inputs
    statistics, counts = workspace
    edge_count, destinations = shape
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    edge, channel = offset // channels_const, offset % channels_const
    valid = edge < edge_count
    source = tl.load(edges + edge, valid, other=0)
    target = tl.load(edges + edge_count + edge, valid, other=0)
    value = tl.load(features + source * channels_const + channel, valid, other=0)
    index = target * channels_const + channel
    elements = destinations * channels_const
    tl.atomic_add(statistics + index, value, valid, sem="relaxed")
    tl.atomic_add(statistics + elements + index, value * value, valid, sem="relaxed")
    tl.atomic_min(statistics + 2 * elements + index, value, valid, sem="relaxed")
    tl.atomic_max(statistics + 3 * elements + index, value, valid, sem="relaxed")
    tl.atomic_add(counts + target, 1, valid & (channel == 0), sem="relaxed")


@triton.jit
def _finalize(
    workspace: tl.tuple,
    output: tl.tensor,
    destinations: tl.tensor,
    channels_const: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    statistics, counts = workspace
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    elements = destinations * channels_const
    valid = offset < elements
    row, channel = offset // channels_const, offset % channels_const
    count = tl.load(counts + row, valid, other=0)
    denominator = tl.maximum(count, 1)
    total = tl.load(statistics + offset, valid, other=0)
    square = tl.load(statistics + elements + offset, valid, other=0)
    minimum = tl.load(statistics + 2 * elements + offset, valid, other=0)
    maximum = tl.load(statistics + 3 * elements + offset, valid, other=0)
    # Moment subtraction amplifies division error when the variance is small.
    mean = tl.div_rn(total, denominator.to(tl.float32))
    square_mean = tl.div_rn(square, denominator.to(tl.float32))
    deviation = tl.sqrt_rn(tl.maximum(square_mean - mean * mean, 1.0e-5))
    deviation = tl.where(deviation <= 0.0031622776601683794, 0, deviation)
    index = row * 5 * channels_const + channel
    tl.store(output + index, total, valid)
    tl.store(output + index + channels_const, mean, valid)
    tl.store(
        output + index + 2 * channels_const, tl.where(count > 0, minimum, 0), valid
    )
    tl.store(
        output + index + 3 * channels_const, tl.where(count > 0, maximum, 0), valid
    )
    tl.store(output + index + 4 * channels_const, deviation, valid)


@triton.jit
def _initialize_backward(
    buffers: tl.tuple, shape: tl.tuple, block_size: tl.constexpr
) -> None:
    gradient, ties = buffers
    sources, destinations = shape
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    tl.store(gradient + offset, 0, offset < sources)
    tl.store(ties + offset, 0, offset < 2 * destinations)


@triton.jit
def _count_ties(
    inputs: tl.tuple,
    ties: tl.tensor,
    shape: tl.tuple,
    channels_const: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    features, edges, output = inputs
    edge_count, destinations = shape
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    edge, channel = offset // channels_const, offset % channels_const
    valid = edge < edge_count
    source = tl.load(edges + edge, valid, other=0)
    target = tl.load(edges + edge_count + edge, valid, other=0)
    value = tl.load(features + source * channels_const + channel, valid, other=0)
    index = target * 5 * channels_const + channel
    minimum = tl.load(output + index + 2 * channels_const, valid, other=0)
    maximum = tl.load(output + index + 3 * channels_const, valid, other=0)
    tie_index = target * channels_const + channel
    tl.atomic_add(ties + tie_index, 1, valid & (value == minimum), sem="relaxed")
    tl.atomic_add(
        ties + destinations * channels_const + tie_index,
        1,
        valid & (value == maximum),
        sem="relaxed",
    )


@triton.jit
def _backward(
    inputs: tl.tuple,
    result: tl.tensor,
    shape: tl.tuple,
    channels_const: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    features, edges, output, counts, ties, gradient = inputs
    edge_count, destinations = shape
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    edge, channel = offset // channels_const, offset % channels_const
    valid = edge < edge_count
    source = tl.load(edges + edge, valid, other=0)
    target = tl.load(edges + edge_count + edge, valid, other=0)
    value = tl.load(features + source * channels_const + channel, valid, other=0)
    index = target * 5 * channels_const + channel
    count = tl.load(counts + target, valid, other=1)
    mean = tl.load(output + index + channels_const, valid, other=0)
    minimum = tl.load(output + index + 2 * channels_const, valid, other=0)
    maximum = tl.load(output + index + 3 * channels_const, valid, other=0)
    deviation = tl.load(output + index + 4 * channels_const, valid, other=0)
    gsum = tl.load(gradient + index, valid, other=0)
    gmean = tl.load(gradient + index + channels_const, valid, other=0)
    gmin = tl.load(gradient + index + 2 * channels_const, valid, other=0)
    gmax = tl.load(gradient + index + 3 * channels_const, valid, other=0)
    gstd = tl.load(gradient + index + 4 * channels_const, valid, other=0)
    tie_index = target * channels_const + channel
    min_count = tl.load(ties + tie_index, valid, other=0) + (minimum == 0).to(tl.int32)
    max_count = tl.load(
        ties + destinations * channels_const + tie_index, valid, other=0
    ) + (maximum == 0).to(tl.int32)
    delta = gsum + gmean / tl.maximum(count, 1)
    delta += tl.where(
        deviation > 0,
        gstd * (value - mean) / (tl.maximum(count, 1) * tl.maximum(deviation, 1.0e-5)),
        0,
    )
    # Native scatter_reduce backward includes its initial zero in zero-valued ties.
    delta += tl.where(value == minimum, gmin / tl.maximum(min_count, 1), 0)
    delta += tl.where(value == maximum, gmax / tl.maximum(max_count, 1), 0)
    tl.atomic_add(
        result + source * channels_const + channel, delta, valid, sem="relaxed"
    )


class _AggregationContext(torch.autograd.function.FunctionCtx):
    saved_tensors: tuple[Tensor, ...]


class _FiveWayAggregation(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _AggregationContext, features: Tensor, edges: Tensor, destinations: int
    ) -> Tensor:
        """Compute reductions and retain tensors needed by first-order backward.

        Args:
            ctx: Autograd context owning saved feature, edge and result tensors.
            features: Contiguous CUDA FP32 source features.
            edges: Contiguous CUDA int64 COO adjacency.
            destinations: Number of output rows.

        Returns:
            Concatenated five-way reductions for each destination.
        """
        channels = features.size(1)
        elements = destinations * channels
        statistics = features.new_empty((4, destinations, channels))
        counts = torch.empty(destinations, device=features.device, dtype=torch.int32)
        output = features.new_empty((destinations, 5 * channels))
        if elements:
            _initialize[(triton.cdiv(elements, 256),)](
                (statistics, counts), (elements, destinations), 256
            )
            if edges.size(1):
                _accumulate[(triton.cdiv(edges.size(1) * channels, 256),)](
                    (features, edges),
                    (statistics, counts),
                    (edges.size(1), destinations),
                    channels,
                    256,
                )
            _finalize[(triton.cdiv(elements, 256),)](
                (statistics, counts),
                output,
                destinations,
                channels,
                256,
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(features, edges, output, counts)
        return output

    @staticmethod
    def backward(
        ctx: _AggregationContext, gradient: Tensor
    ) -> tuple[Tensor, None, None]:
        """Accumulate feature gradients, including extrema tie counts.

        Args:
            ctx: Context saved by forward.
            gradient: Upstream gradient of the concatenated output.

        Returns:
            Source feature gradients and None for nondifferentiable arguments.

        Raises:
            RuntimeError: If higher-order gradients are requested.
        """
        if torch.is_grad_enabled():
            raise RuntimeError("Fused aggregation supports first-order gradients only")
        features, edges, output, counts = ctx.saved_tensors
        channels = features.size(1)
        destinations = output.size(0)
        result = torch.empty_like(features)
        ties = torch.empty(
            (2, destinations, channels), device=features.device, dtype=torch.int32
        )
        elements = max(features.numel(), ties.numel())
        if elements:
            _initialize_backward[(triton.cdiv(elements, 256),)](
                (result, ties), (features.numel(), destinations * channels), 256
            )
        if edges.size(1):
            grid = (triton.cdiv(edges.size(1) * channels, 256),)
            _count_ties[grid](
                (features, edges, output),
                ties,
                (edges.size(1), destinations),
                channels,
                256,
            )
            _backward[grid](
                (features, edges, output, counts, ties, gradient.contiguous()),
                result,
                (edges.size(1), destinations),
                channels,
                256,
                enable_fp_fusion=False,
            )
        return result, None, None


def aggregate(features: Tensor, edges: Tensor, destinations: int) -> Tensor:
    """Compute native five-way aggregation without edge-feature intermediates.

    Args:
        features: Finite CUDA FP32 source features, shape [sources, channels].
        edges: CUDA int64 source/destination indices, shape [2, edges].
        destinations: Destination count, including empty rows.

    Returns:
        Concatenated sum, mean, minimum, maximum and thresholded standard deviation.

    Raises:
        ValueError: If devices, dtypes, shapes or destination count are unsupported.
        RuntimeError: If higher-order gradients are requested.
    """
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
        _FiveWayAggregation.apply(
            features.contiguous(), edges.contiguous(), destinations
        ),
    )
