# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ordered allocation, accounting and native-helper boundary controls."""

import torch
from kumo_core.explain import record_relevance as rr
from kumo_core.explain.ordered_affine import ordered_sum


def test_affine_accounting_and_coordinate_order():
    torch.manual_seed(41)
    x = torch.randn(13, dtype=torch.float64)
    w = torch.randn(7, 13, dtype=torch.float64)
    b = torch.randn(7, dtype=torch.float64)
    output = w @ x + b
    relevance = torch.randn(7, dtype=torch.float64)
    allocation = rr.affine(x, w, b, output, relevance, operator_id="affine")
    expected = torch.zeros(13, dtype=torch.float64)
    q = relevance / allocation.denominator
    for i in range(7):
        expected = expected + w[i] * q[i]
    assert torch.equal(allocation.reverse_coefficient, expected)
    total = (
        allocation.inputs.sum()
        + allocation.bias.sum()
        + allocation.stabilizer.sum()
        + allocation.propagated_defect.sum()
    )
    torch.testing.assert_close(total, relevance.sum(), atol=1e-12, rtol=1e-12)


def test_helper_refuses_unsafe_shapes_and_dtypes():
    for w, s in [
        (torch.ones(2, 3), torch.ones(2)),
        (torch.ones(2, 3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)),
    ]:
        try:
            ordered_sum(w, s)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted unsafe native pointer inputs")


def test_exact_max_tie_uses_first_captured_occurrence():
    x = torch.tensor([2.0, 2.0, 1.0], dtype=torch.float64)
    result = rr.reducer(
        "max",
        x,
        torch.tensor([2.0], dtype=torch.float64),
        torch.tensor([3.0], dtype=torch.float64),
        operator_id="max",
    )
    assert result.inputs[0] != 0 and result.inputs[1] == 0 and result.inputs[2] == 0
