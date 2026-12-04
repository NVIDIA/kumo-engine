# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check fused COO reductions against native scatter and real model parameters."""

import pytest
import torch
from torch import Tensor

aggregate = pytest.importorskip("kumo_core.modeling.gnn._triton_aggregation").aggregate

CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires GPU")


def reference(features: Tensor, edges: Tensor, destinations: int) -> Tensor:
    """Compute the native scatter formulation independently.

    Args:
        features: Source feature matrix.
        edges: Source and destination COO indices, including duplicate edges.
        destinations: Number of output nodes.

    Returns:
        Concatenated five-way reduction with native tie gradients.
    """
    messages = features[edges[0]]
    index = edges[1, :, None].expand_as(messages)
    shape = destinations, features.size(1)
    count = (
        features.new_zeros(destinations)
        .scatter_add_(0, edges[1], features.new_ones(edges.size(1)))
        .clamp_min(1)[:, None]
    )
    total = features.new_zeros(shape).scatter_add_(0, index, messages)
    mean = total / count
    minimum = features.new_zeros(shape).scatter_reduce_(
        0, index, messages, reduce="amin", include_self=False
    )
    maximum = features.new_zeros(shape).scatter_reduce_(
        0, index, messages, reduce="amax", include_self=False
    )
    square = features.new_zeros(shape).scatter_add_(0, index, messages.square()) / count
    deviation = (square - mean.square()).clamp_min(1e-5).sqrt()
    deviation = deviation.masked_fill(deviation <= 1e-5**0.5, 0)
    return torch.cat((total, mean, minimum, maximum, deviation), 1)


@CUDA_REQUIRED
@pytest.mark.parametrize("channels", [1, 7, 32, 128])
@pytest.mark.parametrize("distribution", ["random", "zeros", "ties", "negative"])
def test_values_and_gradients(channels: int, distribution: str) -> None:
    """Preserve duplicates, zero ties, empty rows and irregular feature widths.

    Args:
        channels: Feature width.
        distribution: Values stressing extrema and standard deviation gradients.
    """
    torch.manual_seed(11)
    source = torch.randn(17, channels, device="cuda")
    if distribution == "zeros":
        source.zero_()
    elif distribution == "ties":
        source.fill_(2)
        source[3] = 3
    elif distribution == "negative":
        source = -source.abs()
    source.requires_grad_()
    expected_source = source.detach().clone().requires_grad_()
    edges = torch.tensor(
        [[0, 1, 1, 2, 3, 4, 5, 7], [0, 0, 0, 1, 1, 3, 3, 3]], device="cuda"
    )

    actual = aggregate(source, edges, 6)
    expected = reference(expected_source, edges, 6)
    weights = torch.randn_like(actual)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(source.grad, expected_source.grad, atol=2e-5, rtol=2e-4)


@CUDA_REQUIRED
@pytest.mark.parametrize("distribution", ["random", "negative"])
def test_small_variance_regression(distribution: str) -> None:
    """Preserve FP32 moments and gradients for nearly equal duplicate messages.

    Args:
        distribution: Signed or negative features from the failing seed.
    """
    torch.manual_seed(31)
    features = torch.randn(17, 128, device="cuda")
    if distribution == "negative":
        features = -features.abs()
    features.requires_grad_()
    expected_features = features.detach().clone().requires_grad_()
    edges = torch.tensor([[0, 1, 1, 2, 3, 4, 5], [0, 0, 0, 1, 1, 3, 3]], device="cuda")

    actual = aggregate(features, edges, 6)
    expected = reference(expected_features, edges, 6)
    upstream = torch.randn_like(expected)
    (actual * upstream).sum().backward()
    (expected * upstream).sum().backward()

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(
        features.grad, expected_features.grad, atol=2e-5, rtol=2e-4
    )


@CUDA_REQUIRED
@pytest.mark.parametrize("difference", [0.0, 0.006, 0.0064, 0.01, 0.02])
def test_standard_deviation_threshold(difference: float) -> None:
    """Match the std cutoff and gradients above and below its variance threshold.

    Args:
        difference: Separation between two nearly equal source features.
    """
    features = torch.tensor(
        [[1.0], [1.0 + difference]], device="cuda", requires_grad=True
    )
    expected_features = features.detach().clone().requires_grad_()
    edges = torch.tensor([[0, 1], [0, 0]], device="cuda")

    actual = aggregate(features, edges, 2)
    expected = reference(expected_features, edges, 2)
    actual[:, 4:].sum().backward()
    expected[:, 4:].sum().backward()

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(
        features.grad, expected_features.grad, atol=2e-5, rtol=2e-4
    )


@CUDA_REQUIRED
@pytest.mark.parametrize("destinations", [0, 5])
def test_empty_graph(destinations: int) -> None:
    """Return empty-row zeros and zero source gradients for empty adjacency.

    Args:
        destinations: Output row count.
    """
    features = torch.randn(7, 3, device="cuda", requires_grad=True)
    edges = torch.empty((2, 0), dtype=torch.int64, device="cuda")

    output = aggregate(features, edges, destinations)
    output.sum().backward()

    torch.testing.assert_close(output, torch.zeros_like(output))
    torch.testing.assert_close(features.grad, torch.zeros_like(features))


@CUDA_REQUIRED
def test_skewed_noncontiguous_and_unused_sources() -> None:
    """Exercise long rows, noncontiguous sources and repeated source accumulation."""
    torch.manual_seed(4)
    source = torch.randn(13, 41, device="cuda").T.requires_grad_()
    expected_source = source.detach().clone().requires_grad_()
    edges = torch.stack(
        (
            torch.randint(0, 30, (2049,), device="cuda"),
            torch.zeros(2049, device="cuda", dtype=torch.int64),
        )
    )

    actual = aggregate(source, edges, 5)
    expected = reference(expected_source, edges, 5)
    weights = torch.randn_like(actual)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()

    torch.testing.assert_close(actual, expected, atol=3e-4, rtol=5e-4)
    torch.testing.assert_close(source.grad, expected_source.grad, atol=3e-4, rtol=5e-4)


def test_cpu_input_rejected() -> None:
    """Reject unsupported devices instead of silently changing execution."""
    with pytest.raises(ValueError, match="CUDA FP32"):
        aggregate(torch.ones(2, 3), torch.zeros(2, 1, dtype=torch.int64), 1)


@CUDA_REQUIRED
def test_higher_order_gradients_rejected() -> None:
    """Fail explicitly when a caller requests unsupported gradient graphs."""
    features = torch.randn(4, 3, device="cuda", requires_grad=True)
    edges = torch.tensor([[0, 1, 2], [0, 0, 1]], device="cuda")
    output = aggregate(features, edges, 2)

    with pytest.raises(RuntimeError, match="first-order gradients only"):
        torch.autograd.grad(output.sum(), features, create_graph=True)
