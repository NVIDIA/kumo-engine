# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finite whole-record removal estimates from a captured native GNN."""

from __future__ import annotations

import importlib
import math
import time
from collections import defaultdict

import numpy as np
import torch
from kumo_core.explain import removal_estimator_capture as nl

F64 = torch.float64



def _layer_norm_jet2(du, dv, z, eps):
    """LayerNorm jet before the learned affine transformation."""
    z = z.to(F64)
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
    return ja, jb - 0.5 * haa


def ln_activation_jet2(du, dv, z, y, gamma, eps, post, var=None):
    """Second-order jet of act(norm(.)) at captured primals ``z``, ``y``.

    ``post`` follows ``parse_post``: LayerNorm, eval BatchNorm (affine, zero
    Hessian, needs running ``var``) or no norm, then ReLU, LeakyReLU, ELU or
    GELU.  Returns (h_u, h_v): h_u = J du, h_v = J dv - (1/2) H[du, du], with
    kinks resolved on the side the removal moves (``nl._act_derivs``).
    """
    if post == "identity":
        return du, dv
    kind, act = nl.parse_post(post)
    if kind == "layer_norm":
        gamma = gamma.to(F64)
        ja, jv = _layer_norm_jet2(du, dv, z, eps)
        scale, base = gamma, ja
        yu, yv = gamma * ja, gamma * jv
    elif kind == "batch_norm":
        scale = gamma.to(F64) / torch.sqrt(var.to(F64) + eps)
        base, yu, yv = du, scale * du, scale * dv
    else:
        scale, base, yu, yv = None, du, du, dv
    # gprime is C1's exact expression, for bitwise first-order parity.
    gprime, gsecond = nl._act_derivs(y.to(F64), yu, yv, act)
    hu = gprime * du if scale is None else gprime * scale * base
    return hu, gprime * yv - 0.5 * gsecond * yu * yu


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


def _head_jet2(ht, head_post, U, V):
    """Project seed-row jets through the captured binary head."""
    gu, gv = U, V
    n = len(U)
    ratio = U.new_zeros(n)
    for hl in nl._head_layers(ht):
        w = nl._tangent_weight(hl.w, gu.size(1)).T
        gu, gv = ln_activation_jet2(
            gu @ w,
            gv @ w,
            hl.u.unsqueeze(0).expand(n, -1),
            hl.y.unsqueeze(0).expand(n, -1),
            hl.norm_w,
            hl.eps,
            head_post,
            var=hl.var,
        )
        ratio = torch.maximum(ratio, _rms_ratio(gu, gv))
    w2 = nl._tangent_weight(ht.w2, gu.size(1)).T
    return (gu @ w2).squeeze(1), (gv @ w2).squeeze(1), ratio


def _head_gauss2(ht, post, displacement):
    """Two-node Gauss integral of the captured float64 head's directional Jacobian."""
    kind, act = nl.parse_post(post)
    result = displacement.new_zeros(len(displacement))
    for t in (0.5 - 0.5 / math.sqrt(3), 0.5 + 0.5 / math.sqrt(3)):
        x, tangent = ht.x.to(F64) - t * displacement, displacement
        if ht.time_enc is not None:
            enc = ht.time_enc.to(F64).expand(len(x), -1)
            x = torch.cat([x, enc], dim=1)
            tangent = torch.cat([tangent, torch.zeros_like(enc)], dim=1)
        for hl in nl._head_layers(ht):
            z = nl.F.linear(x, hl.w.to(F64), hl.b.to(F64))
            params = [
                p.to(F64) if isinstance(p, torch.Tensor) else p
                for p in (hl.norm_w, hl.norm_b, hl.eps, hl.mean, hl.var)
            ]
            y = nl._apply_norm(z, kind, *params)
            tangent = nl._ln_gelu_jvp(
                tangent @ hl.w.to(F64).T, z, y, params[0], hl.eps, post, var=hl.var
            )[0]
            x = nl._apply_act(y, act)
        result += 0.5 * (tangent @ ht.w2.to(F64).T).squeeze(1)
    return result


def _post_endpoint_effect(lt, table, rows, post, displacement):
    """Native post endpoint difference at an approximate pre-post displacement."""
    if post == "identity":
        return displacement
    z = lt.z[table][rows]
    kind, act = nl.parse_post(post)
    params = (
        lt.ln_w.get(table),
        lt.ln_b.get(table),
        lt.ln_eps.get(table),
        (lt.bn_mean or {}).get(table),
        (lt.bn_var or {}).get(table),
    )
    endpoint = (z.to(F64) - displacement).to(z.dtype)
    original = nl._apply_act(nl._apply_norm(z, kind, *params), act)
    removed = nl._apply_act(nl._apply_norm(endpoint, kind, *params), act)
    effect = original.to(F64) - removed.to(F64)
    return torch.where(
        (displacement != 0).any(-1, keepdim=True), effect, torch.zeros_like(effect)
    )


def _native_reducer(kind, values, index, size, *, _cache=None):
    """Reduce an expanded reached pool in its captured native dtype."""
    if kind == "pow_sum":
        return nl._seg(values * values, index, size, "sum")
    if kind in ("var", "std"):
        if _cache is None:
            variance = nl._seg_var(values, index, size)[0]
        else:
            if "variance" not in _cache:
                _cache["variance"] = nl._seg_var(values, index, size)[0]
            variance = _cache["variance"]
        return variance if kind == "var" else nl._std(variance, nl._std_keep(variance))
    reduce = "amax" if kind == "max" else "amin"
    out = nl._seg(values, index, size, reduce)
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


def _propagate2(trace, plan, removed, diag):
    """Propagate finite removal displacements over retained membership."""
    finite_post = head_gauss2 = True
    offsets, _, reach, members = plan
    B = removed.size(0)
    d = trace.head.x.numel()
    state = {}  # table -> (owner, local, U[K, d], V[K, d])
    residual = {}  # finite endpoint correction, separate from derivative jets
    for i, lt in enumerate(trace.layers):
        idxmap = {}
        for s in trace.tables:
            m = torch.full((B, lt.h[s].size(0)), -1, dtype=torch.long)
            if s in state:
                b, loc = state[s][0], state[s][1]
                m[b, loc] = torch.arange(len(b))
            idxmap[s] = m
        contrib = defaultdict(list)
        rcontrib = defaultdict(list)
        for t in trace.tables:
            if t in state:
                b, loc, U, V = state[t]
                keep = loc < lt.n_dst[t]
                keep[keep.clone()] = reach[i][t][loc[keep]]
                if keep.any():
                    w = lt.root_w[t].to(F64).T
                    contrib[t].append((b[keep], loc[keep], U[keep] @ w, V[keep] @ w))
                    if finite_post:
                        rcontrib[t].append(residual[t][keep] @ w)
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
            if finite_post:
                dr = torch.zeros_like(du)
                if (j >= 0).any():
                    dr[j >= 0] = residual[s][j[j >= 0]]
            rb = []
            n_rem = torch.zeros(K, dtype=F64).index_add_(0, pk, rem_m.to(F64))
            sk = ((n_rem > 0) & ~removed[kb, offsets[t] + kv]).unsqueeze(1).to(F64)
            ones = torch.ones(len(pk), 1, dtype=F64)
            ub, vb = [], []
            kinds = (
                ("gather",)
                if edge in trace.gather
                else nl.effective_reducers(trace.aggr)
            )
            spread_cache = {}
            native_pool = endpoint_pool = endpoint_index = None
            full_reducer_cache, endpoint_reducer_cache = {}, {}
            linear_sums = None
            for kind in kinds:
                if kind in ("sum", "gather", "mean") and linear_sums is None:
                    linear_sums = (
                        nl._seg(du * alive.unsqueeze(1), pk, K, "sum"),
                        nl._seg(dv * alive.unsqueeze(1), pk, K, "sum"),
                        nl._seg(dr * alive.unsqueeze(1), pk, K, "sum") if finite_post else None,
                    )
                if kind in ("sum", "gather"):
                    assert linear_sums is not None
                    Tu, Tv = linear_sums[:2]
                    dA = nl._seg(hv * rem_m.unsqueeze(1), pk, K, "sum") * sk
                elif kind == "pow_sum":  # sum_i h_i^2: u = 2 h u_i, v = 2 h v_i - u_i^2
                    a = alive.unsqueeze(1)
                    Tu = 2.0 * nl._seg(hv * du * a, pk, K, "sum")
                    Tv = nl._seg((2.0 * hv * dv - du * du) * a, pk, K, "sum")
                    dA = nl._seg(hv * hv * rem_m.unsqueeze(1), pk, K, "sum") * sk
                elif kind == "mean":
                    assert linear_sums is not None
                    c_all = nl._seg(ones, pk, K, "sum")
                    c_alive = nl._seg(ones * alive.unsqueeze(1), pk, K, "sum")
                    Tu = linear_sums[0] / c_alive.clamp(min=1)
                    Tv = linear_sums[1] / c_alive.clamp(min=1)
                    m_all = nl._seg(hv, pk, K, "sum") / c_all.clamp(min=1)
                    m_alive = nl._seg(
                        hv * alive.unsqueeze(1), pk, K, "sum"
                    ) / c_alive.clamp(min=1)
                    dA = (m_all - m_alive) * sk
                elif kind in ("var", "std"):
                    dA, Tu, Tv, _, _ = nl._spread(
                        kind, hv, lt.h[s][pu], pk, K, alive, alive, sk, du, dv,
                        _cache=spread_cache,
                    )
                elif kind in ("max", "min"):
                    # min(h) = -max(-h): lexicographic max of (u, v) over tied minima.
                    hs, us, vs = (hv, du, dv) if kind == "max" else (-hv, -du, -dv)
                    neg = torch.tensor(-math.inf, dtype=F64)
                    g_all = nl._seg(hs, pk, K, "amax")
                    g_alive = nl._seg(
                        torch.where(alive.unsqueeze(1), hs, neg), pk, K, "amax"
                    )
                    g_alive0 = torch.where(
                        torch.isinf(g_alive), torch.zeros_like(g_alive), g_alive
                    )
                    dA = (g_all - g_alive0) * sk
                    win = alive.unsqueeze(1) & (hs == g_alive[pk])
                    Tu, Tv, n_tie = max_jet2(us, vs, win, pk, K)
                    if kind == "min":
                        Tu, Tv, dA = -Tu, -Tv, -dA
                    diag["tied_curvature_channels"].index_add_(
                        0, kb, (n_tie > 1).sum(1)
                    )
                else:
                    raise nl.UnsupportedArchitecture(f"reducer {kind!r} unsupported")
                if finite_post:
                    if kind in ("sum", "gather", "mean"):
                        assert linear_sums is not None
                        Tr = linear_sums[2]
                        if kind == "mean":
                            Tr = Tr / c_alive.clamp(min=1)
                    else:
                        if native_pool is None:
                            native_pool = lt.h[s][pu]
                            endpoint_pool = (hv - (du + dv + dr)).to(native_pool.dtype)[alive]
                            endpoint_index = pk[alive]
                        full = _native_reducer(
                            kind, native_pool, pk, K, _cache=full_reducer_cache
                        ).to(F64)
                        retained = _native_reducer(
                            kind, endpoint_pool, endpoint_index, K, _cache=endpoint_reducer_cache
                        ).to(F64)
                        Tr = full - retained - (Tu + dA) - Tv
                    rb.append(Tr)
                ub.append(Tu + dA)
                vb.append(Tv)
            w = lt.rel_w[edge].to(F64).T
            contrib[t].append((kb, kv, torch.cat(ub, 1) @ w, torch.cat(vb, 1) @ w))
            if finite_post:
                rcontrib[t].append(torch.cat(rb, 1) @ w)
        new_state = {}
        new_residual = {}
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
                dzu,
                dzv,
                lt.z[t][kv],
                y,
                lt.ln_w.get(t),
                lt.ln_eps.get(t),
                trace.post,
                var=(lt.bn_var or {}).get(t),
            )
            nl._amax_into(diag["curvature_ratio_max"], kb, _rms_ratio(hu, hv2))
            nz = (hu != 0).any(1) | (hv2 != 0).any(1)
            if finite_post:
                dzr = torch.zeros_like(dzu).index_add_(0, inv, torch.cat(rcontrib[t]))
                correction = (
                    dzr
                    if trace.post == "identity"
                    else _post_endpoint_effect(lt, t, kv, trace.post, dzu + dzv + dzr)
                    - hu
                    - hv2
                )
                nz |= (correction != 0).any(1)
            if nz.any():
                new_state[t] = (kb[nz], kv[nz], hu[nz], hv2[nz])
                if finite_post:
                    new_residual[t] = correction[nz]
        state = new_state
        residual = new_residual
    ht = trace.head
    seed_t, seed_r = trace.seed
    first = torch.zeros(B, dtype=F64)
    second = torch.zeros(B, dtype=F64)
    if seed_t in state:
        b, loc, U, V = state[seed_t]
        sel = loc == seed_r
        b, U, V = b[sel], U[sel], V[sel]
        first[b], second[b], ratio = _head_jet2(ht, trace.head_post, U, V)
        nl._amax_into(diag["curvature_ratio_max"], b, ratio)
        if finite_post:
            R = residual[seed_t][sel]
            # At head activation kinks use the R-directed one-sided Jacobian.
            diag["finite_post_correction"][b] = _head_jet2(
                ht, trace.head_post, R, torch.zeros_like(R)
            )[0]
            if head_gauss2:
                diag["head_gauss2_effect"][b] = _head_gauss2(
                    ht, trace.head_post, U + V + R
                )
                diag["head_gauss2_rows"][b] = 2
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


@torch.no_grad()
def estimate(
    trace,
    owner_occurrences,
    protected_occurrences=(),
    *,
    batch_size=64,
    diagnostics=False,
    complete=True,
):
    """Estimate WITHOUT-minus-ORIGINAL raw effects for independent record removals.

    All occurrences of each physical owner are removed together; owners are
    evaluated separately. Unsupported inputs and nonfinite results raise an
    explicit error. No exact scorer is called or substituted.
    """
    started = time.monotonic()
    owner_occurrences = {owner: tuple(rows) for owner, rows in owner_occurrences.items()}
    protected_occurrences = tuple(protected_occurrences)
    nl.parse_post(trace.post)
    nl.parse_post(trace.head_post)
    plan = nl._plan(trace)
    base = nl._first_order(
        trace, owner_occurrences, protected_occurrences,
        batch_size=batch_size, complete=complete,
        _diagnostics=diagnostics, _prepared_plan=plan,
    )
    owners = base.owners
    occ = _occurrence_masks(trace, plan, owner_occurrences, owners)
    n = len(owners)
    effects = np.zeros(n)
    exported = dict(base.diagnostics) if diagnostics else {}
    for name in ("first_order", "second_order", "finite_correction"):
        if diagnostics:
            exported[name] = np.zeros(n)
    for lo in range(0, n, batch_size):
        hi = min(n, lo + batch_size)
        removed = torch.zeros(hi - lo, plan[1], dtype=torch.bool)
        for k in range(lo, hi):
            removed[k - lo, occ[k]] = True
        local = {
            "curvature_ratio_max": torch.zeros(hi-lo, dtype=F64),
            "tied_curvature_channels": torch.zeros(hi-lo, dtype=torch.long),
            "finite_post_correction": torch.zeros(hi-lo, dtype=F64),
            "head_gauss2_effect": torch.zeros(hi-lo, dtype=F64),
            "head_gauss2_rows": torch.zeros(hi-lo, dtype=torch.long),
        }
        first, second = _propagate2(trace, plan, removed, local)
        if not all(torch.isfinite(value).all() for value in
                   (first, second, local["finite_post_correction"], local["head_gauss2_effect"])):
            raise FloatingPointError("nonfinite record removal estimate")
        effects[lo:hi] = -local["head_gauss2_effect"].numpy()
        if diagnostics:
            exported["first_order"][lo:hi] = -first.numpy()
            exported["second_order"][lo:hi] = -second.numpy()
            exported["finite_correction"][lo:hi] = -local["finite_post_correction"].numpy()
    return nl.Explanation(
        owners=owners, scores={"raw_change": effects}, diagnostics=exported,
        summary={"method": "record_removal_estimator", "owners": n,
                 "all_finite": True, "diagnostics": diagnostics,
                 "elapsed_seconds": time.monotonic()-started},
    )


@torch.no_grad()
def estimate_removals(
    module, batch, occurrences, protected, *, raw, diagnostics=False, complete=True,
):
    """Adapt a retained native batch to independent record-removal estimates."""
    seed_time = batch[module.train_table_name].get('time')
    encoded = module.encoder(batch.tf_dict, batch.batch_dict,
                             batch.collect('time', True), seed_time)
    seed_batch_size = encoded.pop(module.train_table_name).size(0)
    cut = {
        'x_dict': encoded,
        'batch_size': seed_batch_size,
        'edge_index_dict': batch.collect('edge_index', True),
        'num_sampled_nodes_dict': batch.collect('num_sampled_nodes', True),
        'num_sampled_edges_dict': batch.collect('num_sampled_edges', True),
        'seed_time': seed_time,
    }
    RemovalError = importlib.import_module("kumo_core.explain.record_removal").RemovalError

    try:
        trace, captured_raw = nl.capture_original(module, cut)
        if float(captured_raw) != raw:
            raise RemovalError('replay_mismatch', 'Estimator capture differs from retained raw prediction')
        result = estimate(trace, occurrences, protected, diagnostics=diagnostics, complete=complete)
    except nl.UnsupportedArchitecture as error:
        raise RemovalError('unsupported_profile', str(error)) from error
    except FloatingPointError as error:
        raise RemovalError('nonfinite_output', str(error)) from error
    changes = {owner: float(change) for owner, change in zip(result.owners, result.scores['raw_change'])}
    details = ({'owners': result.owners,
                'values': {k: v.tolist() for k, v in result.diagnostics.items()},
                'summary': result.summary} if diagnostics else {})
    return changes, details
