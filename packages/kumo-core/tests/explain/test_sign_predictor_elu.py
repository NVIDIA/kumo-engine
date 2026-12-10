# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ELU derivative and magnitude-wrapper transfer controls."""

import numpy as np
import torch
import torch.nn.functional as F
from kumo_core.explain import sign_predictor as sp
from kumo_core.explain import sign_predictor_capture as capture
import importlib.util
from pathlib import Path

_fixture_spec = importlib.util.spec_from_file_location(
    "sign_predictor_test_fixtures",
    Path(__file__).with_name("test_sign_predictor_capture.py"),
)
fixture = importlib.util.module_from_spec(_fixture_spec)
_fixture_spec.loader.exec_module(fixture)


def test_elu_jet_against_autograd():
    torch.manual_seed(18)
    torch.set_num_threads(1)
    z = torch.randn(3, 8, dtype=torch.float64)
    gamma = torch.randn(8, dtype=torch.float64)
    beta = torch.randn(8, dtype=torch.float64)
    u, v = torch.randn_like(z), torch.randn_like(z)
    y = F.layer_norm(z, (8,), gamma, beta, 1e-5)
    first, second = sp.ln_activation_jet2(u, v, z, y, gamma, 1e-5, "ln_elu")

    def f(t):
        return F.elu(F.layer_norm(z + t * u - t * t * v, (8,), gamma, beta, 1e-5))

    zero = torch.tensor(0.0, dtype=torch.float64)
    d1 = torch.func.jacrev(f)(zero)
    d2 = torch.func.jacrev(torch.func.jacrev(f))(zero)
    torch.testing.assert_close(first, d1, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(second, -0.5 * d2, atol=1e-12, rtol=1e-12)


def test_elu_native_capture_and_batch_parity():
    torch.set_num_threads(1)
    module = fixture.make_module(
        8, ("sum", "mean", "max"), "ln_gelu", torch.float64, 19
    )

    # Same synthetic topology; replace every activation before the original pass.
    def replace(m):
        for name, child in list(m.named_children()):
            if isinstance(child, torch.nn.GELU):
                setattr(m, name, torch.nn.ELU())
            else:
                replace(child)

    replace(module.model)
    replace(module.head)
    module.model.act = "elu"
    module.model.eval()
    module.head.eval()
    profile = fixture.profile(8, ("sum", "mean", "max"), "ln_elu", torch.float64)
    cut, owners, protected = fixture.random_sample(8, torch.float64, 119)
    trace, _ = capture.capture_original(module, cut, profile=profile)

    for batch_size in (1, 64):
        combined = sp.explain(trace, owners, protected, batch_size=batch_size)
        standalone = sp.estimate(trace, owners, protected, batch_size=batch_size)
        np.testing.assert_array_equal(
            standalone.scores["sign_predictor"], combined.scores["sign_predictor"]
        )
        for key, values in standalone.diagnostics.items():
            np.testing.assert_array_equal(values, combined.diagnostics[key])

    a = sp.explain(trace, owners, protected, batch_size=1)
    b = sp.explain(trace, owners, protected, batch_size=64)
    np.testing.assert_allclose(
        a.scores["sign_predictor"], b.scores["sign_predictor"], atol=1e-12, rtol=1e-12
    )


def test_sign_wrapper_preserves_zero_estimate_magnitude():
    result = capture.Explanation(
        owners=["positive", "negative", "zero"],
        scores={"sign_predictor": np.array([2.0, -1.0, 0.0])},
        diagnostics={},
    )
    actual, fallbacks = sp.signed_relevance(
        {"positive": -3.0, "negative": 4.0, "zero": -5.0}, result
    )
    assert actual == {"positive": 3.0, "negative": -4.0, "zero": -5.0}
    assert fallbacks == 1
    result.scores["sign_predictor"][0] = np.nan
    try:
        sp.signed_relevance({"positive": 1.0}, result)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted nonfinite estimate")
