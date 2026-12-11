# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ordered allocation, accounting and native-helper boundary controls."""

import torch
import os
import shutil
import subprocess
from pathlib import Path
import pytest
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


@pytest.fixture(scope="module", autouse=True)
def reference_helper(tmp_path_factory):
    if os.environ.get("KUMO_RELEVANCE_AFFINE_LIBRARY"):
        yield
        return
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("reference kernel tests require a C compiler")
    source = Path(rr.__file__).with_name("ordered_affine.c")
    library = tmp_path_factory.mktemp("ordered-affine") / "helper.so"
    subprocess.run(
        [
            compiler,
            "-O2",
            "-fPIC",
            "-shared",
            "-fno-fast-math",
            "-ffp-contract=off",
            str(source),
            "-o",
            str(library),
        ],
        check=True,
    )
    os.environ["KUMO_RELEVANCE_AFFINE_LIBRARY"] = str(library)
    try:
        yield
    finally:
        os.environ.pop("KUMO_RELEVANCE_AFFINE_LIBRARY", None)


def test_helper_keeps_cpu_storage_under_ambient_device():
    weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64, device="cpu")
    scale = torch.tensor([2.0, 3.0], dtype=torch.float64, device="cpu")
    with torch.device("meta"):
        result = ordered_sum(weight, scale)
    assert result.device.type == "cpu"
    torch.testing.assert_close(result, torch.tensor([11.0, 16.0], dtype=torch.float64))


def test_helper_resolves_negative_views():
    weight = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    scale = torch.tensor([3.0], dtype=torch.float64)
    torch.testing.assert_close(
        ordered_sum(torch._neg_view(weight), scale),
        torch.tensor([-3.0, -6.0], dtype=torch.float64),
    )


@pytest.mark.parametrize("transpose", [0.5, 1, "yes", None])
def test_helper_rejects_non_boolean_direction(transpose):
    with pytest.raises(ValueError, match="transpose must be a bool"):
        ordered_sum(
            torch.ones(2, 3, dtype=torch.float64),
            torch.ones(3, dtype=torch.float64),
            transpose=transpose,
        )
