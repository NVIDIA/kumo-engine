# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sign predictor: degree-two original-state removal recurrence.

For the fixed family with shock t*dA at native aggregate-output coordinates
(t = 1 original, t = 0 the native removed graph), C1 is u = F'(1-) and

    sign_predictor = u + v,    v = -(1/2) F''(1-),

carried as jets (u, v) on surviving rows.  Affine/reducer stages transport
both with retained membership; the shock enters u only.  Smooth primitives g
at captured original primals: u' = J u, v' = J v - (1/2) H[u, u].  Retained
max: lexicographic minimum of (u, v) over tied original winners.  See record_relevance.md.

``explain`` has C1's signature and accepts no model, score, label or scorer.
The first-order diagnostic pass is also computed separately.
"""

from __future__ import annotations

from collections import defaultdict
import math
import time

import numpy as np
import torch

from kumo_core.explain import sign_predictor_capture as nl

F64 = torch.float64
C1_VARIANTS = ("c1", "c2", "c1_first_tie")
SIGN_PREDICTOR_DIAG = (
    "sign_predictor_first",
    "sign_predictor_second",
    "sign_predictor_sign_change_vs_c1",
    "sign_predictor_v_ratio_max",
    "sign_predictor_lex_v_channels",
)


def ln_activation_jet2(du, dv, z, y, gamma, eps, post):
    """Second-order jet of GELU/ELU(LayerNorm(.)) at captured primals ``z``, ``y``.

    Returns (h_u, h_v): h_u = J du, h_v = J dv - (1/2) H[du, du].
    """
    if post == "identity":
        return du, dv
    if post not in ("ln_gelu", "ln_elu"):
        raise nl.UnsupportedArchitecture(f"post operator {post!r} unsupported")
    z = z.to(F64)
    gamma = gamma.to(F64)
    xc = z - z.mean(-1, keepdim=True)
    sigma = torch.sqrt((xc * xc).mean(-1, keepdim=True) + eps)
    xhat = xc / sigma
    a = du - du.mean(-1, keepdim=True)
    b = dv - dv.mean(-1, keepdim=True)
    m = (xhat * a).mean(-1, keepdim=True)
    ja = (a - xhat * m) / sigma
    jb = (b - xhat * (xhat * b).mean(-1, keepdim=True)) / sigma
    haa = (
        -2.0 * m * a + 3.0 * m * m * xhat - (a * a).mean(-1, keepdim=True) * xhat
    ) / (sigma * sigma)
    y = y.to(F64)
    phi = torch.exp(-0.5 * y * y) / math.sqrt(2.0 * math.pi)
    gprime = 0.5 * (1.0 + torch.erf(y / math.sqrt(2.0))) + y * torch.exp(
        -0.5 * y * y
    ) / math.sqrt(
        2.0 * math.pi
    )  # C1's exact expression, for bitwise first-order parity
    gsecond = phi * (2.0 - y * y)
    if post == "ln_elu":
        gprime = torch.where(y > 0, torch.ones_like(y), torch.exp(y))
        yu0 = gamma * ja
        gsecond = torch.where(
            (y < 0) | ((y == 0) & (yu0 > 0)), torch.exp(y), torch.zeros_like(y)
        )
    yu = gamma * ja
    yv = gamma * (jb - 0.5 * haa)
    return gprime * gamma * ja, gprime * yv - 0.5 * gsecond * yu * yu


def max_jet2(du, dv, win, pk, K):
    """Lexicographic min of (du, dv) over winners ``win`` per key; empty keys give zero."""
    inf = torch.tensor(math.inf, dtype=F64)
    umin = nl._seg(torch.where(win, du, inf), pk, K, "amin")
    tie_u = win & (du == umin[pk])
    vmin = nl._seg(torch.where(tie_u, dv, inf), pk, K, "amin")
    n_tie = nl._seg(tie_u.to(F64), pk, K, "sum")
    umin = torch.where(torch.isinf(umin), torch.zeros_like(umin), umin)
    vmin = torch.where(torch.isinf(vmin), torch.zeros_like(vmin), vmin)
    return umin, vmin, n_tie


def _rms_ratio(hu, hv):
    nu = torch.sqrt((hu * hu).mean(-1))
    nv = torch.sqrt((hv * hv).mean(-1))
    return torch.where(
        nu > 0, nv / torch.where(nu > 0, nu, torch.ones_like(nu)), torch.zeros_like(nu)
    )


def _propagate2(trace, plan, removed, diag):
    """Batch (u, v) jet propagation with retained membership for masks ``removed`` [B, total]."""
    offsets, _, reach, members = plan
    B = removed.size(0)
    d = trace.head.x.numel()
    state = {}  # table -> (owner, local, U[K, d], V[K, d])
    for i, lt in enumerate(trace.layers):
        idxmap = {}
        for s in trace.tables:
            m = torch.full((B, lt.h[s].size(0)), -1, dtype=torch.long)
            if s in state:
                b, loc = state[s][0], state[s][1]
                m[b, loc] = torch.arange(len(b))
            idxmap[s] = m
        contrib = defaultdict(list)
        for t in trace.tables:
            if t in state:
                b, loc, U, V = state[t]
                keep = loc < lt.n_dst[t]
                keep[keep.clone()] = reach[i][t][loc[keep]]
                if keep.any():
                    w = lt.root_w[t].to(F64).T
                    contrib[t].append((b[keep], loc[keep], U[keep] @ w, V[keep] @ w))
        for edge in trace.relations:
            s, _, t = edge
            e = lt.edges[edge]
            if e.size(1) == 0 or lt.n_dst[t] == 0:
                continue
            src, dst = e
            rem_src = removed[:, offsets[s] + src]
            rem_dst = removed[:, offsets[t] + dst]
            act_src = idxmap[s][:, src] >= 0
            key_edge = (act_src | rem_src) & ~rem_dst & reach[i][t][dst].unsqueeze(0)
            kb, ke = key_edge.nonzero(as_tuple=True)
            if kb.numel() == 0:
                continue
            n_t = lt.n_dst[t]
            codes = torch.unique(kb * n_t + dst[ke])
            kb, kv = codes // n_t, codes % n_t
            K = len(codes)
            order, ptr = members[i][edge]
            pk, pe, _ = nl._expand(ptr, order, kv)
            pb, pu = kb[pk], src[pe]
            rem_m = removed[pb, offsets[s] + pu]
            alive = ~rem_m
            hv = lt.h[s][pu].to(F64)
            j = idxmap[s][pb, pu]
            du = torch.zeros(len(pb), d, dtype=F64)
            dv = torch.zeros(len(pb), d, dtype=F64)
            if (j >= 0).any():
                du[j >= 0] = state[s][2][j[j >= 0]]
                dv[j >= 0] = state[s][3][j[j >= 0]]
            n_rem = torch.zeros(K, dtype=F64).index_add_(0, pk, rem_m.to(F64))
            sk = ((n_rem > 0) & ~removed[kb, offsets[t] + kv]).unsqueeze(1).to(F64)
            ones = torch.ones(len(pk), 1, dtype=F64)
            ub, vb = [], []
            kinds = ("gather",) if edge in trace.gather else trace.aggr
            for kind in kinds:
                if kind in ("sum", "gather"):
                    Tu = nl._seg(du * alive.unsqueeze(1), pk, K, "sum")
                    Tv = nl._seg(dv * alive.unsqueeze(1), pk, K, "sum")
                    dA = nl._seg(hv * rem_m.unsqueeze(1), pk, K, "sum") * sk
                elif kind == "mean":
                    c_all = nl._seg(ones, pk, K, "sum")
                    c_alive = nl._seg(ones * alive.unsqueeze(1), pk, K, "sum")
                    Tu = nl._seg(du * alive.unsqueeze(1), pk, K, "sum") / c_alive.clamp(
                        min=1
                    )
                    Tv = nl._seg(dv * alive.unsqueeze(1), pk, K, "sum") / c_alive.clamp(
                        min=1
                    )
                    m_all = nl._seg(hv, pk, K, "sum") / c_all.clamp(min=1)
                    m_alive = nl._seg(
                        hv * alive.unsqueeze(1), pk, K, "sum"
                    ) / c_alive.clamp(min=1)
                    dA = (m_all - m_alive) * sk
                elif kind == "max":
                    neg = torch.tensor(-math.inf, dtype=F64)
                    g_all = nl._seg(hv, pk, K, "amax")
                    g_alive = nl._seg(
                        torch.where(alive.unsqueeze(1), hv, neg), pk, K, "amax"
                    )
                    g_alive0 = torch.where(
                        torch.isinf(g_alive), torch.zeros_like(g_alive), g_alive
                    )
                    dA = (g_all - g_alive0) * sk
                    win = alive.unsqueeze(1) & (hv == g_alive[pk])
                    Tu, Tv, n_tie = max_jet2(du, dv, win, pk, K)
                    diag["sign_predictor_lex_v_channels"].index_add_(
                        0, kb, (n_tie > 1).sum(1)
                    )
                else:
                    raise nl.UnsupportedArchitecture(f"reducer {kind!r} unsupported")
                ub.append(Tu + dA)
                vb.append(Tv)
            w = lt.rel_w[edge].to(F64).T
            contrib[t].append((kb, kv, torch.cat(ub, 1) @ w, torch.cat(vb, 1) @ w))
        new_state = {}
        for t in trace.tables:
            if not contrib[t]:
                continue
            n_t = lt.n_dst[t]
            b = torch.cat([c[0] for c in contrib[t]])
            v = torch.cat([c[1] for c in contrib[t]])
            codes, inv = torch.unique(b * n_t + v, return_inverse=True)
            dzu = torch.zeros(len(codes), d, dtype=F64).index_add_(
                0, inv, torch.cat([c[2] for c in contrib[t]])
            )
            dzv = torch.zeros(len(codes), d, dtype=F64).index_add_(
                0, inv, torch.cat([c[3] for c in contrib[t]])
            )
            kb, kv = codes // n_t, codes % n_t
            y = lt.y[t][kv] if lt.y is not None else None
            hu, hv2 = ln_activation_jet2(
                dzu, dzv, lt.z[t][kv], y, lt.ln_w.get(t), lt.ln_eps.get(t), trace.post
            )
            nl._amax_into(diag["sign_predictor_v_ratio_max"], kb, _rms_ratio(hu, hv2))
            nz = (hu != 0).any(1) | (hv2 != 0).any(1)
            if nz.any():
                new_state[t] = (kb[nz], kv[nz], hu[nz], hv2[nz])
        state = new_state
    ht = trace.head
    seed_t, seed_r = trace.seed
    first = torch.zeros(B, dtype=F64)
    second = torch.zeros(B, dtype=F64)
    if seed_t in state:
        b, loc, U, V = state[seed_t]
        sel = loc == seed_r
        b, U, V = b[sel], U[sel], V[sel]
        w1 = ht.w1.to(F64).T
        gu, gv = U @ w1, V @ w1
        if trace.head_post in ("ln_gelu", "ln_elu"):
            n = len(b)
            gu, gv = ln_activation_jet2(
                gu,
                gv,
                ht.u.unsqueeze(0).expand(n, -1),
                ht.y.unsqueeze(0).expand(n, -1),
                ht.ln_w,
                ht.ln_eps,
                trace.head_post,
            )
        elif trace.head_post != "identity":
            raise nl.UnsupportedArchitecture(
                f"head post {trace.head_post!r} unsupported"
            )
        nl._amax_into(diag["sign_predictor_v_ratio_max"], b, _rms_ratio(gu, gv))
        w2 = ht.w2.to(F64).T
        first[b] = (gu @ w2).squeeze(1)
        second[b] = (gv @ w2).squeeze(1)
    return first, second


def _occurrence_masks(trace, plan, owner_occurrences, owners):
    offsets = plan[0]
    return [
        torch.tensor(
            sorted({offsets[t] + int(i) for t, i in owner_occurrences[o]}),
            dtype=torch.long,
        )
        for o in owners
    ]


def _estimate_terms(trace, plan, occ, batch_size):
    total = plan[1]
    n = len(occ)
    first = np.zeros(n)
    second = np.zeros(n)
    diag = {
        "sign_predictor_v_ratio_max": torch.zeros(n, dtype=F64),
        "sign_predictor_lex_v_channels": torch.zeros(n, dtype=torch.long),
    }
    for lo in range(0, n, batch_size):
        hi = min(n, lo + batch_size)
        removed = torch.zeros(hi - lo, total, dtype=torch.bool)
        for k in range(lo, hi):
            removed[k - lo, occ[k]] = True
        local = {k: torch.zeros(hi - lo, dtype=v.dtype) for k, v in diag.items()}
        f, s = _propagate2(trace, plan, removed, local)
        first[lo:hi] = f.numpy()
        second[lo:hi] = s.numpy()
        for k in diag:
            diag[k][lo:hi] = local[k]
    sign_predictor = first + second
    bad = int(
        (~np.isfinite(sign_predictor)).sum()
        + (~np.isfinite(first)).sum()
        + (~np.isfinite(second)).sum()
    )
    if bad:
        raise FloatingPointError(
            f"{bad} non-finite Sign predictor values; refusing to return them"
        )
    return first, second, sign_predictor, diag


def explain(
    trace,
    owner_occurrences,
    protected_occurrences=(),
    *,
    batch_size=64,
    variants=("c1", "sign_predictor"),
    complete=True,
):
    """C1 and Sign predictor raw-logit presence-effect estimates for every owner.

    Inputs are the captured trace and occurrence bookkeeping only.
    """
    owner_occurrences = {
        owner: tuple(rows) for owner, rows in owner_occurrences.items()
    }
    protected_occurrences = tuple(protected_occurrences)
    started = time.monotonic()
    if "sign_predictor" not in variants or any(
        v not in (*C1_VARIANTS, "sign_predictor") for v in variants
    ):
        raise ValueError(
            f"variants must include 'sign_predictor' and be drawn from {[*C1_VARIANTS, 'sign_predictor']}"
        )
    if trace.post not in ("ln_gelu", "ln_elu", "identity") or trace.head_post not in (
        "ln_gelu",
        "ln_elu",
        "identity",
    ):
        raise nl.UnsupportedArchitecture(
            f"post {trace.post!r}/{trace.head_post!r} unsupported"
        )
    c1_variants = tuple(["c1"] + [v for v in C1_VARIANTS[1:] if v in variants])
    base = nl.explain(
        trace,
        owner_occurrences,
        protected_occurrences,
        batch_size=batch_size,
        variants=c1_variants,
        complete=complete,
    )
    c1_seconds = time.monotonic() - started
    t0 = time.monotonic()
    plan = nl._plan(trace)
    owners = base.owners
    occ = _occurrence_masks(trace, plan, owner_occurrences, owners)
    n = len(owners)
    first, second, sign_predictor, diag = _estimate_terms(trace, plan, occ, batch_size)
    sign_predictor_seconds = time.monotonic() - t0
    c1 = base.scores["c1"]
    scores = {v: base.scores[v] for v in c1_variants if v in variants}
    scores["sign_predictor"] = sign_predictor
    diagnostics = dict(base.diagnostics)
    diagnostics.update(
        sign_predictor_first=first,
        sign_predictor_second=second,
        sign_predictor_sign_change_vs_c1=(
            np.sign(sign_predictor) != np.sign(c1)
        ).astype(np.int64),
        sign_predictor_v_ratio_max=diag["sign_predictor_v_ratio_max"].numpy(),
        sign_predictor_lex_v_channels=diag["sign_predictor_lex_v_channels"].numpy(),
    )
    summary = dict(base.summary)
    summary.update(
        variants=list(scores),
        sign_predictor_first_vs_c1_max_abs=float(np.abs(first - c1).max())
        if n
        else 0.0,
        sign_predictor_first_equals_c1_exactly=bool((first == c1).all()),
        sign_predictor_sign_changes_vs_c1=int(
            diagnostics["sign_predictor_sign_change_vs_c1"].sum()
        ),
        sign_predictor_exact_zero_count=int((sign_predictor == 0).sum()),
        sign_predictor_all_finite=True,
        sign_predictor_seconds={
            "c1_module_explain": c1_seconds,
            "sign_predictor_jets": sign_predictor_seconds,
        },
        sign_predictor_numeric_policy="float64 second-order jets at native float32 captured primals",
        sign_predictor_module_sha256=nl._sha(__file__),
        c1_module_sha256=nl._sha(nl.__file__),
    )
    summary["seconds"] = dict(
        summary["seconds"],
        sign_predictor=sign_predictor_seconds,
        total=time.monotonic() - started,
    )
    return nl.Explanation(
        owners=owners, scores=scores, diagnostics=diagnostics, summary=summary
    )


def estimate(
    trace, owner_occurrences, protected_occurrences=(), *, batch_size=64, complete=True
):
    """Estimate original-minus-removed raw scores without relevance or a C1 pass.

    Use a trace from capture_original and verified physical-record ownership.
    The prediction seed is always retained. Other fixed context must be protected.
    First/second terms and C3 diagnostics are returned in the Explanation format.
    """
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer")
    started = time.monotonic()
    if trace.post not in ("ln_gelu", "ln_elu", "identity") or trace.head_post not in (
        "ln_gelu",
        "ln_elu",
        "identity",
    ):
        raise nl.UnsupportedArchitecture("unsupported captured post operator")
    protected = (*protected_occurrences, trace.seed)
    plan, owners, occ, _, _, unlisted = nl._prepare_owners(
        trace, owner_occurrences, protected, complete
    )
    first, second, effects, diag = _estimate_terms(trace, plan, occ, batch_size)
    return nl.Explanation(
        owners=owners,
        scores={"sign_predictor": effects},
        diagnostics={
            "sign_predictor_first": first,
            "sign_predictor_second": second,
            **{key: value.numpy() for key, value in diag.items()},
        },
        summary={
            "owners": len(owners),
            "variants": ["sign_predictor"],
            "batch_size": batch_size,
            "unlisted_unprotected_occurrences": len(unlisted),
            "trace_profile": trace.profile,
            "trace_checks": trace.checks,
            "sign_predictor_all_finite": True,
            "sign_predictor_exact_zero_count": int((effects == 0).sum()),
            "numeric_policy": "float64 second-order terms at captured primals",
            "seconds": {"total": time.monotonic() - started},
        },
    )


def signed_relevance(relevance, result):
    """Preserve relevance magnitudes; retain original sign on a zero estimate.

    Returns the owner-keyed relevance and the number of zero-estimate fallbacks.
    Only owners admitted by the sign predictor are returned.
    """
    scores = result.scores["sign_predictor"]
    if len(scores) != len(result.owners) or not np.isfinite(scores).all():
        raise ValueError("requires one finite sign estimate per owner")
    output = {}
    fallbacks = 0
    for owner, score in zip(result.owners, scores):
        original = float(relevance[owner])
        if not math.isfinite(original):
            raise ValueError("requires finite original relevance")
        fallbacks += int(score == 0)
        output[owner] = original if score == 0 else math.copysign(abs(original), score)
    return output, fallbacks
