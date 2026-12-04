# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check optional dispatch and integration with FK-to-PK convolution."""

import sys
from collections.abc import Iterator
from unittest.mock import Mock

import pytest
import torch
import torch_geometric.typing
from kumo_core.modeling.gnn import fused_aggregation
from kumo_core.modeling.gnn.hetero import ForeignKeyToPrimaryKeyConv
from torch_geometric.nn import (
    Aggregation,
    MeanAggregation,
    MultiAggregation,
    StdAggregation,
    VarAggregation,
)

_REDUCTIONS = ["sum", "mean", "min", "max", "std"]
_CUDA_REQUIRED = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires CUDA"
)


@pytest.fixture(autouse=True)
def clear_kernel_cache() -> Iterator[None]:
    """Isolate optional-dependency lookup between dispatch tests."""
    fused_aggregation._load_kernel.cache_clear()
    yield
    fused_aggregation._load_kernel.cache_clear()


def test_missing_triton(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing optional Triton returns no kernel rather than breaking imports."""
    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.delitem(
        sys.modules, "kumo_core.modeling.gnn._triton_aggregation", raising=False
    )

    assert fused_aggregation._load_kernel() is None


def test_cpu_does_not_load_triton(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU forward and backward keep working without looking up Triton."""
    load = Mock(side_effect=AssertionError("CPU must not load Triton"))
    monkeypatch.setattr(fused_aggregation, "_load_kernel", load)
    layer = ForeignKeyToPrimaryKeyConv(3, 2, _REDUCTIONS)
    features = torch.randn(4, 3, requires_grad=True)
    edges = torch.tensor([[0, 1, 2], [0, 0, 1]])

    layer(features, torch.empty(2, 0), edges).sum().backward()

    assert features.grad is not None
    load.assert_not_called()


@_CUDA_REQUIRED
def test_cuda_without_triton(monkeypatch: pytest.MonkeyPatch) -> None:
    """Eligible CUDA batches still use PyG when Triton is not installed."""
    monkeypatch.setattr(fused_aggregation, "_load_kernel", lambda: None)
    layer = ForeignKeyToPrimaryKeyConv(3, 2, _REDUCTIONS).cuda()
    features = torch.randn(4, 3, device="cuda", requires_grad=True)
    edges = torch.tensor([[0, 1, 2], [0, 0, 1]], device="cuda")
    expected = layer.lin(layer.aggr(features[edges[0]], edges[1], dim_size=2))

    actual = layer(features, torch.empty(2, 0, device="cuda"), edges)
    actual.sum().backward()

    torch.testing.assert_close(actual, expected)
    assert features.grad is not None


@_CUDA_REQUIRED
def test_compiled_convolution_keeps_pyg_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve full graph tracing without entering the custom autograd kernel."""
    load = Mock(side_effect=AssertionError("Compilation must retain PyG"))
    monkeypatch.setattr(fused_aggregation, "_load_kernel", load)
    layer = ForeignKeyToPrimaryKeyConv(3, 2, _REDUCTIONS).cuda()
    features = torch.randn(4, 3, device="cuda", requires_grad=True)
    edges = torch.tensor([[0, 1, 2], [0, 0, 1]], device="cuda")
    target = torch.empty(2, 0, device="cuda")
    compiled = torch.compile(layer, backend="eager", fullgraph=True)

    actual = compiled(features, target, edges)
    actual.sum().backward()

    assert actual.shape == (2, 2)
    assert features.grad is not None
    load.assert_not_called()


@_CUDA_REQUIRED
@pytest.mark.parametrize(
    "case",
    [
        "dtype",
        "unsupported",
        "repeated",
        "single_unsupported",
        "single_semi_grad",
        "semi_grad_first",
        "single_custom",
        "mode",
        "semi_grad",
        "hook",
        "backward_pre_hook",
        "scatter",
        "deterministic",
        "compile",
        "custom",
    ],
)
def test_unsupported_configuration_falls_back(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Leave unsupported precision, aggregation and execution semantics to PyG."""
    monkeypatch.setattr(torch_geometric.typing, "WITH_TORCH_SCATTER", False)
    aggregation: Aggregation = MultiAggregation(_REDUCTIONS)
    features = torch.randn(4, 3, device="cuda", requires_grad=True)
    edges = torch.tensor([[0, 1, 2], [0, 0, 1]], device="cuda")
    if case == "dtype":
        features = features.double()
    elif case == "unsupported":
        aggregation = MultiAggregation(["sum", "var"])
    elif case == "repeated":
        aggregation = MultiAggregation(["std", "min", "sum", "std"])
    elif case == "single_unsupported":
        aggregation = VarAggregation()
    elif case == "single_semi_grad":
        aggregation = StdAggregation(semi_grad=True)
    elif case == "semi_grad_first":
        aggregation = MultiAggregation(
            ["std", "sum"], aggrs_kwargs=[{"semi_grad": True}, {}]
        )
    elif case == "single_custom":

        class CustomMeanAggregation(MeanAggregation):
            """Preserve overridden implementations of otherwise supported reductions."""

        aggregation = CustomMeanAggregation()
    elif case == "mode":
        aggregation = MultiAggregation(_REDUCTIONS, mode="sum")
    elif case == "semi_grad":
        aggregation = MultiAggregation(
            _REDUCTIONS, aggrs_kwargs=[{}, {}, {}, {}, {"semi_grad": True}]
        )
    elif case == "hook":
        aggregation.aggrs[0].register_forward_hook(lambda *_: None)
    elif case == "backward_pre_hook":
        aggregation.register_full_backward_pre_hook(lambda *_: None)
    elif case == "scatter":
        monkeypatch.setattr(torch_geometric.typing, "WITH_TORCH_SCATTER", True)
    elif case == "deterministic":
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    elif case == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif case == "custom":

        class CustomAggregation(MultiAggregation):
            """A custom implementation must retain its forward behavior."""

        aggregation = CustomAggregation(_REDUCTIONS)
    load = Mock(side_effect=AssertionError("Unsupported batch must use PyG"))
    monkeypatch.setattr(fused_aggregation, "_load_kernel", load)

    assert (
        fused_aggregation.try_fused_aggregation(aggregation, features, edges, 2) is None
    )
    load.assert_not_called()


@_CUDA_REQUIRED
def test_global_module_hook_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Global module instrumentation must still observe aggregation calls."""
    load = Mock(side_effect=AssertionError("Global hooks must retain PyG"))
    monkeypatch.setattr(fused_aggregation, "_load_kernel", load)
    aggregation: Aggregation = MultiAggregation(_REDUCTIONS)
    features = torch.randn(4, 3, device="cuda")
    edges = torch.tensor([[0, 1, 2], [0, 0, 1]], device="cuda")

    with torch.nn.modules.module.register_module_forward_hook(lambda *_: None):
        result = fused_aggregation.try_fused_aggregation(
            aggregation, features, edges, 2
        )

    assert result is None
    load.assert_not_called()


@_CUDA_REQUIRED
@pytest.mark.parametrize(
    "reductions",
    [
        _REDUCTIONS,
        ["sum", "mean", "max"],
        ["std", "min", "sum"],
        list(reversed(_REDUCTIONS)),
        ["min", "max"],
        ["std"],
        *_REDUCTIONS,
    ],
)
def test_convolution_values_and_parameter_gradients(
    monkeypatch: pytest.MonkeyPatch,
    reductions: str | list[str],
) -> None:
    """Preserve automatic dispatch, outputs and gradients for each selection.

    Args:
        monkeypatch: Fixture isolating dispatch and optional scatter behavior.
        reductions: Single or concatenated aggregation configuration.
    """
    pytest.importorskip("triton")
    monkeypatch.setattr(torch_geometric.typing, "WITH_TORCH_SCATTER", False)
    torch.manual_seed(3)
    layer = ForeignKeyToPrimaryKeyConv(7, 5, reductions).cuda()
    source = torch.randn(9, 7, device="cuda", requires_grad=True)
    target = torch.empty(6, 0, device="cuda")
    edges = torch.tensor([[0, 1, 1, 2, 3, 4], [0, 0, 0, 1, 1, 3]], device="cuda")
    expected = layer.lin(layer.aggr(source[edges[0]], edges[1], dim_size=6))
    expected.sum().backward()
    gradients = []
    for parameter in layer.parameters():
        assert parameter.grad is not None
        gradients.append(parameter.grad.clone())
    assert source.grad is not None
    expected_source = source.grad.clone()
    layer.zero_grad(set_to_none=True)
    source.grad = None
    kernel = Mock(wraps=fused_aggregation._load_kernel())
    monkeypatch.setattr(fused_aggregation, "_load_kernel", lambda: kernel)

    actual = layer(source, target, edges)
    actual.sum().backward()

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(source.grad, expected_source, atol=2e-5, rtol=2e-4)
    for parameter, gradient in zip(layer.parameters(), gradients, strict=True):
        torch.testing.assert_close(parameter.grad, gradient, atol=2e-5, rtol=2e-4)
    kernel.assert_called_once()
    selected = (reductions,) if isinstance(reductions, str) else tuple(reductions)
    assert kernel.call_args.args[-1] == selected


@pytest.mark.parametrize("bias", [False, True])
def test_empty_edges_preserve_bias_and_gradients(bias: bool) -> None:
    """Empty adjacency bypasses aggregation and trains only an existing bias."""
    layer = ForeignKeyToPrimaryKeyConv(3, 2, _REDUCTIONS, bias=bias)
    source = torch.randn(4, 3, requires_grad=True)
    edges = torch.empty((2, 0), dtype=torch.long)

    actual = layer(source, torch.empty(5, 0), edges)

    torch.testing.assert_close(actual, layer.empty_output(5))
    if bias:
        actual.sum().backward()
        torch.testing.assert_close(layer.lin.bias.grad, torch.full((2,), 5.0))
    assert source.grad is None
    assert layer.lin.weight.grad is None
