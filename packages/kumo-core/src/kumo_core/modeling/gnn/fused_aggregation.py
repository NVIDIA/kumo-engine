# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dispatch supported FK-to-PK reductions to an optional Triton implementation."""

from collections.abc import Callable
from functools import lru_cache

import torch
import torch_geometric.typing
from torch import Tensor
from torch.nn.modules import module as module_hooks
from torch_geometric.nn import (
    Aggregation,
    MaxAggregation,
    MeanAggregation,
    MinAggregation,
    MultiAggregation,
    StdAggregation,
    SumAggregation,
)

_REDUCTIONS = {
    SumAggregation: "sum",
    MeanAggregation: "mean",
    MinAggregation: "min",
    MaxAggregation: "max",
    StdAggregation: "std",
}


@lru_cache(maxsize=1)
def _load_kernel() -> Callable[[Tensor, Tensor, int, tuple[str, ...]], Tensor] | None:
    try:
        from kumo_core.modeling.gnn._triton_aggregation import aggregate
    except ModuleNotFoundError as error:
        if error.name != "triton":
            raise
        return None
    return aggregate


def try_fused_aggregation(
    aggregation: Aggregation,
    features: Tensor,
    edges: Tensor,
    destinations: int,
) -> Tensor | None:
    """Reduce supported CUDA batches, or leave them to the existing PyG path.

    Args:
        aggregation: A sum, mean, min, max or std aggregation, or their unique
            concatenated combination, including its mode and std options.
        features: Source node features; the fast path requires finite CUDA FP32.
        edges: CUDA int64 COO indices with the same device as features.
        destinations: Number of destination nodes.

    Returns:
        Concatenated reductions, or None if Triton or this configuration is
        unsupported. CPU execution never imports Triton.

    Raises:
        RuntimeError: If an eligible kernel fails to compile or execute, or
            higher-order gradients are requested. Such failures are not hidden.
    """
    if (
        not features.is_cuda
        or torch.version.hip is not None
        or features.dtype != torch.float32
        or features.ndim != 2
        or features.size(1) == 0
        or edges.device != features.device
        or edges.dtype != torch.int64
        or edges.ndim != 2
        or edges.size(0) != 2
        or torch.are_deterministic_algorithms_enabled()
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or torch.onnx.is_in_onnx_export()
        # torch-scatter uses different extrema tie gradients during training.
        or (torch_geometric.typing.WITH_TORCH_SCATTER and features.requires_grad)
        or module_hooks._global_forward_hooks
        or module_hooks._global_forward_pre_hooks
        or module_hooks._global_backward_hooks
        or module_hooks._global_backward_pre_hooks
        or any(
            module._forward_hooks
            or module._forward_pre_hooks
            or module._backward_hooks
            or module._backward_pre_hooks
            for module in aggregation.modules()
        )
    ):
        return None
    if type(aggregation) is MultiAggregation:
        if aggregation.mode != "cat":
            return None
        aggregators = tuple(aggregation.aggrs)
    else:
        aggregators = (aggregation,)
    if not aggregators or any(
        type(item) not in _REDUCTIONS
        or (type(item) is StdAggregation and item.var_aggr.semi_grad)
        for item in aggregators
    ):
        return None
    reductions = tuple(_REDUCTIONS[type(item)] for item in aggregators)
    # PyG's fused aggregator indexes repeated operators by their last occurrence.
    if len(set(reductions)) != len(reductions):
        return None
    kernel = _load_kernel()
    return None if kernel is None else kernel(features, edges, destinations, reductions)
