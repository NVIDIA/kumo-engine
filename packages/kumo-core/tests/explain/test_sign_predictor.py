# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic sign-predictor controls with exact removal and Taylor oracles."""

import inspect
import itertools

from kumo_core.explain import sign_predictor as c3
import importlib.util
from pathlib import Path

_fixture_spec = importlib.util.spec_from_file_location(
    "sign_predictor_test_fixtures",
    Path(__file__).with_name("test_sign_predictor_capture.py"),
)
t1 = importlib.util.module_from_spec(_fixture_spec)
_fixture_spec.loader.exec_module(t1)
import torch
import torch.nn.functional as F
from torch.func import jvp

nl = c3.nl
F64 = torch.float64

if not __debug__:
    raise RuntimeError("tests require assertions")


# ---------------------------------------------------------------------------
# Test-only oracle: the fixed family F(t) evaluated at shifted states.
# native_c3 never imports or calls this.
# ---------------------------------------------------------------------------


def homotopy(trace, occ, t):
    """F(t): shock t*dA at aggregate coordinates, retained membership, surviving rows."""
    rem = {s: torch.zeros(trace.num_nodes[s], dtype=torch.bool) for s in trace.tables}
    for s, i in occ:
        rem[s][i] = True
    h = {s: v.to(F64) for s, v in trace.layers[0].h.items()}
    for lt in trace.layers:
        new = {}
        for tt in lt.z:
            n = lt.n_dst[tt]
            z = h[tt][:n] @ lt.root_w[tt].to(F64).T + lt.root_b[tt].to(F64)
            for edge in trace.relations:
                s, _, dst_t = edge
                if dst_t != tt:
                    continue
                src, dst = lt.edges[edge]
                alive = ~rem[s][src]
                kinds = ("gather",) if edge in trace.gather else trace.aggr
                orig = lt.h[s].to(F64)

                def agg(values, idx):
                    return torch.cat(
                        [nl._aggregate(k, values, idx, n) for k in kinds], 1
                    )

                shock = agg(orig[src], dst) - agg(orig[src[alive]], dst[alive])
                a = agg(h[s][src[alive]], dst[alive]) + t * shock
                z = z + a @ lt.rel_w[edge].to(F64).T + lt.rel_b[edge].to(F64)
            if trace.post == "ln_gelu":
                z = F.gelu(
                    F.layer_norm(
                        z,
                        (z.size(1),),
                        lt.ln_w[tt].to(F64),
                        lt.ln_b[tt].to(F64),
                        lt.ln_eps[tt],
                    )
                )
            new[tt] = z
        h = new
    ht = trace.head
    seed_t, seed_r = trace.seed
    u = h[seed_t][seed_r] @ ht.w1.to(F64).T + ht.b1.to(F64)
    if trace.head_post == "ln_gelu":
        u = F.gelu(
            F.layer_norm(u, (u.numel(),), ht.ln_w.to(F64), ht.ln_b.to(F64), ht.ln_eps)
        )
    return float(u @ ht.w2.to(F64).T + ht.b2.to(F64))


def taylor_fit(trace, occ, s0=0.01):
    """Fit D(s) = F(1) - F(1-s) = a1 s + a2 s^2 + a3 s^3 + a4 s^4 on s0/2^k."""
    f1 = homotopy(trace, occ, 1.0)
    ss = [s0 / 2**k for k in range(4)]
    A = torch.tensor([[s**p for p in range(1, 5)] for s in ss], dtype=F64)
    D = torch.tensor([f1 - homotopy(trace, occ, 1.0 - s) for s in ss], dtype=F64)
    coef = torch.linalg.solve(A, D)
    return float(coef[0]), float(coef[1])


def row_hessian_contraction(fn, z, a):
    """D^2 fn(z)[a, a] for a row-wise map, by reverse-over-reverse autograd."""
    x = z.detach().clone().requires_grad_(True)
    out = fn(x)
    cols = []
    for c in range(out.size(1)):
        (gx,) = torch.autograd.grad(
            out[:, c].sum(), x, create_graph=True, retain_graph=True
        )
        (hx,) = torch.autograd.grad((gx * a).sum(), x, retain_graph=True)
        cols.append((hx * a).sum(1))
    return torch.stack(cols, 1).detach()


def post_fn(module, i, t):
    post = module.model.post_convs[i].layer_dict[t]
    return lambda v: post[1](post[0](v))


# ---------------------------------------------------------------------------


def test_ln_gelu_jet_matches_autograd_and_finite_differences():
    """J b - (1/2) D^2 f[a, a] by nested autograd JVP, and O(eps^3) finite-difference remainder."""
    prof = t1.profile(8, ("sum", "mean", "max"), "ln_gelu", F64)
    module = t1.make_module(8, prof.aggr, "ln_gelu", F64, 3)
    cut, owners, protected = t1.random_sample(8, F64, 7)
    trace, _ = nl.capture_original(module, cut, profile=prof)
    g = torch.Generator().manual_seed(2)
    worst, worst_first, worst_fd, ratios = 0.0, 0.0, 0.0, []
    cases = []
    for i, lt in enumerate(trace.layers):
        for t, z in lt.z.items():
            if z.size(0):
                cases.append(
                    (post_fn(module, i, t), z, lt.y[t], lt.ln_w[t], lt.ln_eps[t])
                )
    ht = trace.head
    norm, act = module.head.mlp.norms[0], module.head.mlp.act
    cases.append(
        (
            lambda v: act(norm(v)),
            ht.u.unsqueeze(0),
            ht.y.unsqueeze(0),
            ht.ln_w,
            ht.ln_eps,
        )
    )
    _ = torch.randn(cases[0][1].shape, generator=g, dtype=F64)
    for fn, z, y, gamma, eps in cases:
        a = torch.randn(z.shape, generator=g, dtype=F64)
        b = torch.randn(z.shape, generator=g, dtype=F64)
        _, jb = jvp(fn, (z,), (b,))
        haa = row_hessian_contraction(fn, z, a)
        with torch.no_grad():
            fd = (fn(z + 1e-4 * a) - 2 * fn(z) + fn(z - 1e-4 * a)) / 1e-8
        worst_fd = max(worst_fd, float((haa - fd).abs().max()))
        hu, hv = c3.ln_activation_jet2(a, b, z, y, gamma, eps, "ln_gelu")
        _, ja = jvp(fn, (z,), (a,))
        c1u, _ = nl._ln_gelu_jvp(a, z, y, gamma, eps, "ln_gelu")
        worst = max(
            worst,
            float((hv - (jb - 0.5 * haa)).abs().max()),
            float((hu - ja).abs().max()),
        )
        worst_first = max(worst_first, float((hu - c1u).abs().max()))
        _, h2 = c3.ln_activation_jet2(
            a, torch.zeros_like(a), z, y, gamma, eps, "ln_gelu"
        )
        rem = []
        for eps_ in (1e-2, 5e-3):
            with torch.no_grad():
                exact = fn(z) - fn(z - eps_ * a)
            rem.append(float((exact - (eps_ * hu + eps_**2 * h2)).abs().max()))
        ratios.append(rem[0] / rem[1])
    assert worst < 1e-11, worst
    assert worst_fd < 1e-5, worst_fd
    assert worst_first == 0.0, worst_first
    assert all(6.0 < r < 10.0 for r in ratios), ratios


def test_affine_exact_c3_equals_c1_with_graph_coverage():
    """Affine sum/mean/gather: v == 0, c3 == truth; duplicates, empty groups, removed destinations."""
    worst, coverage = 0.0, dict(dup=0, empty=0, dest=0, gather=0, mean=0, returning=0)
    exact_parity = True
    for seed in range(12):
        prof = t1.profile(5, ("sum", "mean"), "identity", F64)
        module = t1.make_module(5, prof.aggr, "identity", F64, seed)
        cut, owners, protected = t1.random_sample(5, F64, 100 + seed)
        trace, _ = nl.capture_original(module, cut, profile=prof)
        res = c3.explain(
            trace,
            owners,
            protected,
            batch_size=3,
            variants=("c1", "c2", "sign_predictor"),
        )
        truth = t1.oracle(module, cut, owners)
        d = res.diagnostics
        assert (d["sign_predictor_second"] == 0).all()
        exact_parity &= bool((d["sign_predictor_first"] == res.scores["c1"]).all())
        for n, o in enumerate(res.owners):
            worst = max(
                worst,
                abs(res.scores["sign_predictor"][n] - truth[o]) / (1 + abs(truth[o])),
            )
        coverage["dup"] += int((d["occurrences"] > 1).sum())
        coverage["dest"] += int((d["removed_destination_rows"] > 0).sum())
        coverage["gather"] += int((d["gather_parent_losses"] > 0).sum())
        coverage["mean"] += int((d["mean_degree_changes"] > 0).sum())
        coverage["returning"] += int((d["c2_returning_rows"] > 0).sum())
        coverage["empty"] += t1._empty_group_owners(cut, owners)
    assert worst < 1e-10, worst
    assert all(v > 0 for v in coverage.values()), coverage


def test_returning_path_sibling_denominator_and_affine_max_ties():
    """Reuse the C1 hand-built controls: C3 must stay exact on each affine construction."""
    out = {}
    meta = (["n"], [("n", "link", "n")])
    # two-node returning path (exact -1)
    prof = t1.profile(1, ("sum",), "identity", F64)
    module = t1.make_module(1, ("sum",), "identity", F64, 0, meta=meta)
    m = module.model
    with torch.no_grad():
        for lin in m.lins[0].lin_dict.values():
            lin.weight.fill_(1.0), lin.bias.zero_()
        for i, w in enumerate((1.0, 1.0, -1.25)):
            m.root_skips[i].lin_dict["n"].weight.fill_(w)
            m.root_skips[i].lin_dict["n"].bias.zero_()
            conv = m.hetero_convs[i][("n", "link", "n")]
            conv.lin.weight.fill_(1.0), conv.lin.bias.zero_()
        for lin in module.head.mlp.lins:
            lin.weight.fill_(1.0), lin.bias.zero_()
    module.entity_table_name = "n"
    cut = dict(
        x_dict={"n": torch.tensor([[0.0], [2.0]], dtype=F64)},
        edge_index_dict={("n", "link", "n"): torch.tensor([[1, 0], [0, 1]])},
        num_sampled_nodes_dict={"n": [1, 1, 0, 0]},
        num_sampled_edges_dict={("n", "link", "n"): [1, 1, 0]},
    )
    trace, _ = nl.capture_original(module, cut, table="n", profile=prof)
    res = c3.explain(trace, {"target": [("n", 1)]}, [("n", 0)])
    assert res.scores["sign_predictor"][0] == -1.0
    out["returning_path"] = float(res.scores["sign_predictor"][0])
    # affine sum/max distinct-record ties (C1's tie fixture, rebuilt through its oracle)
    prof = t1.profile(4, ("sum", "max"), "identity", F64)
    module = t1.make_module(4, ("sum", "max"), "identity", F64, 11)
    fb = torch.tensor([-0.5, 1.0, -2.0, 0.3], dtype=F64)
    fc = torch.tensor([-1.0, -0.2, -3.0, -0.7], dtype=F64)
    x = {
        "a": torch.randn(1, 4, dtype=F64),
        "b": torch.stack([fb, fb]),
        "c": torch.stack([fc, fc]),
    }
    E = lambda pairs: torch.tensor(pairs, dtype=torch.long).reshape(2, -1)  # noqa: E731
    ei = {
        ("b", "a_id", "a"): E([[0, 1], [0, 0]]),
        ("a", "rev_a_id", "b"): E([[0, 0], [0, 1]]),
        ("c", "a_id", "a"): E([[], []]),
        ("a", "rev_a_id", "c"): E([[], []]),
        ("c", "b_id", "b"): E([[0, 1], [0, 1]]),
        ("b", "rev_b_id", "c"): E([[0, 1], [0, 1]]),
    }
    nse = {e: [0, 0, 0] for e in ei}
    nse[("b", "a_id", "a")] = [2, 0, 0]
    nse[("a", "rev_a_id", "b")] = [0, 2, 0]
    nse[("c", "b_id", "b")] = [0, 2, 0]
    nse[("b", "rev_b_id", "c")] = [0, 0, 2]
    cut = dict(
        x_dict=x,
        edge_index_dict=ei,
        num_sampled_nodes_dict={
            "a": [1, 0, 0, 0],
            "b": [0, 2, 0, 0],
            "c": [0, 0, 2, 0],
        },
        num_sampled_edges_dict=nse,
    )
    trace, _ = nl.capture_original(module, cut, profile=prof)
    owners = {"b1": [("b", 0)], "b2": [("b", 1)], "c1": [("c", 0)], "c2": [("c", 1)]}
    truth = t1.oracle(module, cut, owners)
    res = c3.explain(trace, owners, [("a", 0)])
    for n, o in enumerate(res.owners):
        assert abs(res.scores["sign_predictor"][n] - truth[o]) < 1e-12 * (
            1 + abs(truth[o])
        ), o
    out["affine_max_ties"] = {
        o: float(res.scores["sign_predictor"][n]) for n, o in enumerate(res.owners)
    }


def test_max_jet_double_ties_lexicographic_and_order_invariant():
    """Brute force max_w(h - s u - s^2 v) at small s, with ties in h and in (h, u)."""
    h = torch.tensor(
        [[2.0, 1.0], [2.0, 1.0], [2.0, 0.0], [1.0, 1.0], [2.0, 1.0]], dtype=F64
    )
    u = torch.tensor(
        [[0.5, 3.0], [0.5, 1.0], [0.9, 1.0], [-9.0, 1.0], [0.7, 2.0]], dtype=F64
    )
    v = torch.tensor(
        [[4.0, 0.0], [-2.0, 5.0], [0.0, 0.0], [0.0, 0.0], [-8.0, -1.0]], dtype=F64
    )
    alive = torch.tensor([True, True, True, True, True])
    s = 1e-3
    # channel 0: h winners rows 0,1,2,4; min u 0.5 ties rows 0,1; min v there -2 (row 3 is below).
    # channel 1: h winners rows 0,1,3,4; min u 1.0 ties rows 1,3; min v there 0 (row 2 is below).
    expected_u = torch.tensor([0.5, 1.0], dtype=F64)
    expected_v = torch.tensor([-2.0, 0.0], dtype=F64)
    results = []
    for perm in itertools.permutations(range(5)):
        p = torch.tensor(perm)
        hp, up, vp = h[p], u[p], v[p]
        g = hp.max(0).values
        win = alive[p].unsqueeze(1) & (hp == g)
        pk = torch.zeros(5, dtype=torch.long)
        Tu, Tv, n_tie = c3.max_jet2(up, vp, win, pk, 1)
        results.append((Tu, Tv))
        brute = (hp - s * up - s * s * vp).max(0).values
        approx = g - s * Tu[0] - s * s * Tv[0]
        assert (brute - approx).abs().max() < 1e-15, (perm, brute, approx)
    for Tu, Tv in results:
        assert torch.equal(Tu[0], expected_u) and torch.equal(Tv[0], expected_v), (
            Tu,
            Tv,
        )
    empty = c3.max_jet2(u[:0], v[:0], torch.zeros(0, 2, dtype=torch.bool), pk[:0], 1)
    assert empty[0].abs().sum() == 0 and empty[1].abs().sum() == 0


def test_homotopy_taylor_coefficients_endpoints_and_cubic_failure():
    """Nonlinear sum/mean/max: sign_predictor_first/sign_predictor_second equal the family's Taylor coefficients."""
    stats = dict(
        owners=0,
        c1_correct=0,
        sign_predictor_correct=0,
        sign_predictor_reverses_correct_c1=0,
        sign_predictor_fixes_c1=0,
    )
    worst_fit, worst_end, worst_remainder = 0.0, 0.0, 0.0
    switches_by_one_percent = (
        0  # max winner changes within s <= 0.01 break the local fit
    )
    for seed in range(4):
        prof = t1.profile(6, ("sum", "mean", "max"), "ln_gelu", F64)
        module = t1.make_module(6, prof.aggr, "ln_gelu", F64, 200 + seed)
        cut, owners, protected = t1.random_sample(6, F64, 210 + seed, unique=True)
        trace, raw = nl.capture_original(module, cut, profile=prof)
        truth = t1.oracle(module, cut, owners)
        res = c3.explain(trace, owners, protected)
        d = res.diagnostics
        for n, o in enumerate(res.owners):
            occ = owners[o]
            f1, f0 = homotopy(trace, occ, 1.0), homotopy(trace, occ, 0.0)
            worst_end = max(worst_end, abs(f1 - raw), abs((f1 - f0) - truth[o]))
            a1, a2 = taylor_fit(trace, occ, s0=1e-3)
            scale = 1 + abs(a1) + abs(a2)
            b1, b2 = taylor_fit(trace, occ, s0=1e-2)
            switches_by_one_percent += abs(b2 - a2) > 1e-4 * scale
            worst_fit = max(
                worst_fit,
                abs(d["sign_predictor_first"][n] - a1) / scale,
                abs(d["sign_predictor_second"][n] - a2) / scale,
            )
            assert d["sign_predictor_first"][n] == res.scores["c1"][n] or abs(
                d["sign_predictor_first"][n] - res.scores["c1"][n]
            ) < 1e-13 * (1 + abs(res.scores["c1"][n]))
            worst_remainder = max(
                worst_remainder, abs(res.scores["sign_predictor"][n] - truth[o])
            )
            if truth[o] != 0:
                stats["owners"] += 1
                ok1 = (res.scores["c1"][n] > 0) == (truth[o] > 0)
                ok3 = (res.scores["sign_predictor"][n] > 0) == (truth[o] > 0)
                stats["c1_correct"] += ok1
                stats["sign_predictor_correct"] += ok3
                stats["sign_predictor_reverses_correct_c1"] += ok1 and not ok3
                stats["sign_predictor_fixes_c1"] += ok3 and not ok1
    assert worst_end < 1e-12, worst_end
    assert worst_fit < 1e-6, worst_fit
    assert switches_by_one_percent > 0  # documents the winner-switch failure mode
    assert worst_remainder > 1e-6  # nonlinear: degree-two truncation is not exact


def test_end_to_end_lexicographic_max_ties_match_taylor():
    """Duplicate-structure nonlinear fixtures with retained max ties in u (pools of two records)."""
    lex_owners, worst = 0, 0.0
    for seed in (0, 3, 7):
        prof = t1.profile(6, ("sum", "mean", "max"), "ln_gelu", F64)
        module = t1.make_module(6, prof.aggr, "ln_gelu", F64, 300 + seed)
        cut, owners, protected = t1.random_sample(6, F64, 310 + seed, pools=(2, 2))
        trace, _ = nl.capture_original(module, cut, profile=prof)
        res = c3.explain(trace, owners, protected)
        d = res.diagnostics
        for n, o in enumerate(res.owners):
            if d["sign_predictor_lex_v_channels"][n] == 0:
                continue
            lex_owners += 1
            a1, a2 = taylor_fit(trace, owners[o], s0=1e-3)
            scale = 1 + abs(a1) + abs(a2)
            worst = max(
                worst,
                abs(d["sign_predictor_first"][n] - a1) / scale,
                abs(d["sign_predictor_second"][n] - a2) / scale,
            )
    assert lex_owners > 0
    assert worst < 1e-6, worst


def test_batch_size_invariance_and_float32_shape():
    prof = t1.profile(
        16, ("sum", "mean", "max"), "ln_gelu", torch.float32, name="T3-SHAPE-F32"
    )
    module = t1.make_module(16, prof.aggr, "ln_gelu", torch.float32, 70)
    cut, owners, protected = t1.random_sample(16, torch.float32, 71, pools=(6, 8))
    trace, _ = nl.capture_original(module, cut, profile=prof)
    runs = {
        bs: c3.explain(trace, owners, protected, batch_size=bs) for bs in (1, 3, 1000)
    }
    ref = runs[1]
    worst, exact = 0.0, True
    for bs, res in runs.items():
        assert res.owners == ref.owners
        for v in ("c1", "sign_predictor"):
            diff = abs(res.scores[v] - ref.scores[v]).max()
            worst = max(worst, float(diff))
            exact &= bool((res.scores[v] == ref.scores[v]).all())
    assert worst < 1e-12, worst
    assert ref.summary["sign_predictor_all_finite"] and len(ref.records()) == len(
        owners
    )
    for (
        bs,
        res,
    ) in runs.items():  # c1 equals the unchanged module at the same batch size
        base = nl.explain(trace, owners, protected, batch_size=bs, variants=("c1",))
        assert (base.scores["c1"] == res.scores["c1"]).all(), bs


def test_no_scorer_api_and_no_model_calls():
    params = list(inspect.signature(c3.explain).parameters)
    assert params == list(inspect.signature(nl.explain).parameters), params
    prof = t1.profile(5, ("sum", "mean", "max"), "ln_gelu", F64)
    module = t1.make_module(5, prof.aggr, "ln_gelu", F64, 80)
    cut, owners, protected = t1.random_sample(5, F64, 81)
    trace, _ = nl.capture_original(module, cut, profile=prof)
    before = c3.explain(trace, owners, protected)
    original_call = torch.nn.Module.__call__
    original_ln, original_gelu = F.layer_norm, F.gelu

    def refuse(*a, **k):
        raise AssertionError("explain must not call a module or nonlinear primal")

    torch.nn.Module.__call__ = refuse
    F.layer_norm = F.gelu = refuse
    try:
        del module
        after = c3.explain(trace, owners, protected)
    finally:
        torch.nn.Module.__call__ = original_call
        F.layer_norm, F.gelu = original_ln, original_gelu
    for v in before.scores:
        assert (before.scores[v] == after.scores[v]).all()
    with open(c3.__file__) as stream:
        source = stream.read()
    for banned in ("layer_norm(", "gelu(", "capture_original(", "oracle", "homotopy"):
        assert banned not in source, banned


def test_refusals_nonfinite_and_zero_retention():
    refusals = []
    prof = t1.profile(5, ("sum", "mean", "max"), "ln_gelu", F64)
    module = t1.make_module(5, prof.aggr, "ln_gelu", F64, 90)
    cut, owners, protected = t1.random_sample(5, F64, 91)
    trace, _ = nl.capture_original(module, cut, profile=prof)
    for kwargs, label in (
        (dict(variants=("c1",)), "c3 missing"),
        (dict(variants=("sign_predictor", "bogus")), "unknown variant"),
    ):
        try:
            c3.explain(trace, owners, protected, **kwargs)
        except ValueError:
            refusals.append(label)
        else:
            raise AssertionError(label)
    try:
        c3.explain(trace, dict(list(owners.items())[1:]), protected)
    except ValueError:
        refusals.append("incomplete owner list (unchanged C1 validation)")
    else:
        raise AssertionError("incomplete")
    bad = __import__("copy").deepcopy(trace)
    bad.post = "relu"
    try:
        c3.explain(bad, owners, protected)
    except nl.UnsupportedArchitecture:
        refusals.append("unsupported post operator")
    else:
        raise AssertionError("post")
    nan = __import__("copy").deepcopy(trace)
    for t in nan.layers[-1].z:
        nan.layers[-1].z[t][:] = float("nan")
    try:
        c3.explain(nan, owners, protected)
    except FloatingPointError:
        refusals.append("non-finite output")
    else:
        raise AssertionError("nan")
    res = nl.Explanation(
        owners=["x", "y", "z"],
        scores={"sign_predictor": __import__("numpy").array([1e30, -2.0, 0.0])},
        diagnostics={},
    )
    out = nl.magnitude_preserving(
        {"x": -3.0, "y": 0.25, "z": 7.0}, res, variant="sign_predictor"
    )
    assert out == {"x": 3.0, "y": -0.25, "z": 0.0}


def test_owner_iterators_preserve_second_order_masks():
    torch.set_num_threads(1)
    prof = t1.profile(5, ("sum", "mean"), "identity", F64)
    module = t1.make_module(5, prof.aggr, "identity", F64, 0)
    cut, owners, protected = t1.random_sample(5, F64, 100)
    trace, _ = nl.capture_original(module, cut, profile=prof)
    expected = c3.explain(trace, owners, protected)
    actual = c3.explain(trace, {k: iter(v) for k, v in owners.items()}, iter(protected))
    assert actual.owners == expected.owners
    assert (actual.scores["sign_predictor"] == expected.scores["sign_predictor"]).all()


def test_standalone_matches_combined_without_first_order_pass(monkeypatch):
    import numpy as np

    torch.set_num_threads(1)
    for post in ("identity", "ln_gelu"):
        prof = t1.profile(5, ("sum", "mean", "max"), post, F64)
        module = t1.make_module(5, prof.aggr, post, F64, 80)
        cut, owners, protected = t1.random_sample(5, F64, 81)
        trace, _ = nl.capture_original(module, cut, profile=prof)
        for batch_size in (1, 64):
            expected = c3.explain(
                trace, owners, protected, batch_size=np.int64(batch_size)
            )
            with monkeypatch.context() as patch:

                def forbidden(*args, **kwargs):
                    raise AssertionError("standalone must not run C1 or a model")

                patch.setattr(nl, "explain", forbidden)
                patch.setattr(nl, "_propagate", forbidden)
                patch.setattr(torch.nn.Module, "_call_impl", forbidden)
                actual = c3.estimate(
                    trace,
                    {key: iter(rows) for key, rows in owners.items()},
                    iter(protected),
                    batch_size=batch_size,
                )
            assert actual.owners == expected.owners
            assert set(actual.scores) == {"sign_predictor"}
            np.testing.assert_array_equal(
                actual.scores["sign_predictor"], expected.scores["sign_predictor"]
            )
            for key, values in actual.diagnostics.items():
                np.testing.assert_array_equal(values, expected.diagnostics[key])


def test_standalone_ownership_refusals_and_empty_result():
    import copy
    import pytest

    torch.set_num_threads(1)
    prof = t1.profile(5, ("sum", "mean", "max"), "ln_gelu", F64)
    module = t1.make_module(5, prof.aggr, "ln_gelu", F64, 90)
    cut, owners, protected = t1.random_sample(5, F64, 91)
    trace, _ = nl.capture_original(module, cut, profile=prof)
    for batch_size in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="batch_size"):
            c3.estimate(trace, owners, protected, batch_size=batch_size)
    with pytest.raises(ValueError, match="protected"):
        c3.estimate(trace, {"target": [trace.seed]}, complete=False)
    with pytest.raises(ValueError, match="no listed owner"):
        c3.estimate(trace, dict(list(owners.items())[1:]), protected)
    first_rows = next(iter(owners.values()))
    with pytest.raises(ValueError, match="two owners"):
        c3.estimate(trace, {"a": first_rows, "b": first_rows}, complete=False)
    with pytest.raises(ValueError, match="outside the cut"):
        c3.estimate(trace, {"bad": [(trace.seed[0], -1)]}, complete=False)
    bad = copy.deepcopy(trace)
    bad.post = "relu"
    with pytest.raises(nl.UnsupportedArchitecture):
        c3.estimate(bad, owners, protected)
    bad = copy.deepcopy(trace)
    for values in bad.layers[-1].z.values():
        values[:] = float("nan")
    with pytest.raises(FloatingPointError):
        c3.estimate(bad, owners, protected)
    empty = c3.estimate(trace, {}, complete=False)
    assert empty.owners == []
    assert empty.scores["sign_predictor"].size == 0
    assert empty.summary["sign_predictor_all_finite"]
