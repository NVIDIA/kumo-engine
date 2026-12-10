# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deletion-aware local reducer tangent (C1) and original-membership control (C2).

Native T3 HeteroGNN layer i, destination occurrence v of table t:

    z_v = W_root,t h_v + b_root,t + sum_r W_r A_r(M_r(v); h) + b_r
    h'_v = GELU(LayerNorm(z_v))            (Dropout is the identity in eval)

For one physical owner with occurrence set O, with original states h and
observed pre-activations z, C1 propagates delta = h(original) - h(without O):

    delta^(0)_v = 0 for every surviving row (per-row encoder and pre-MP layer)
    dA_r(v)     = A_r(M; h) - A_r(M \\ O; h)          exact, original states
    T_r(v)      = J_A(M \\ O; h)[delta]                 retained membership
    dz_v        = W_root delta_v + sum_r W_r (dA_r(v) + T_r(v))
    delta'_v    = J_GELU(y_v) J_LN(z_v) dz_v           original primals only
    s           = J_head(observed seed primals) delta_seed

for surviving destinations v only; removed destinations carry no state.
Sum, mean and gather tangents are linear.  The max tangent is the one-sided
directional derivative in the removal direction -delta, i.e. per channel the
MIN delta over surviving original tied maxima (``tie='min'``); ``tie='first'``
is the separately named first-tied-member control.  Empty aggregates are the
native zero.  C2 uses the same shocks at surviving destinations but transports
through ORIGINAL membership, denominators, winners and destinations.

``capture_original`` performs the only native model call.  ``explain`` is pure
tensor arithmetic on the snapshot and accepts no labels, scores or model.
Derivative arithmetic is float64 on native float32 primals and weights.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import inspect
import math
import resource
import time

import numpy as np
import torch
import torch.nn.functional as F

HETERO_SHA256 = "423e6d99df82fc0d1b70df28514093f7389f36af9e33a087c9dd6c61de28f7a1"
F64 = torch.float64


class UnsupportedArchitecture(ValueError):
    """The module or cut does not match the declared profile."""


@dataclass(frozen=True)
class Profile:
    name: str
    channels: int
    num_mp_layers: int
    num_pre_mp_layers: int
    aggr: tuple
    post: str  # 'ln_gelu' or 'identity'
    head_post: str  # 'ln_gelu' or 'identity'
    dtype: torch.dtype
    require_single_thread: bool
    hetero_sha256: str = HETERO_SHA256
    deterministic: bool = False


GELU_PROFILE = Profile(
    name="gelu-256-three-layer",
    channels=256,
    num_mp_layers=3,
    num_pre_mp_layers=1,
    aggr=("sum", "mean", "max"),
    post="ln_gelu",
    head_post="ln_gelu",
    dtype=torch.float32,
    require_single_thread=True,
)


ELU_PROFILE = Profile(
    name="elu-128-two-layer",
    channels=128,
    num_mp_layers=2,
    num_pre_mp_layers=2,
    aggr=("sum", "mean", "max"),
    post="ln_elu",
    head_post="ln_elu",
    dtype=torch.float32,
    require_single_thread=True,
)


@dataclass
class LayerTrace:
    h: dict  # table -> [n_src, d] original source states h^(i)
    z: dict  # table -> [n_dst, d] observed pre-activation
    y: dict  # table -> [n_dst, d] observed LayerNorm output (GELU input) or None
    n_dst: dict
    edges: dict  # edge type -> [2, E] long, native layer-i trimmed order
    root_w: dict
    root_b: dict
    rel_w: dict
    rel_b: dict
    ln_w: dict
    ln_b: dict
    ln_eps: dict


@dataclass
class HeadTrace:
    x: torch.Tensor  # seed embedding row [d]
    w1: torch.Tensor
    b1: torch.Tensor
    u: torch.Tensor  # observed first linear output (LayerNorm input)
    ln_w: torch.Tensor | None
    ln_b: torch.Tensor | None
    ln_eps: float | None
    y: torch.Tensor | None  # observed LayerNorm output (GELU input)
    w2: torch.Tensor
    b2: torch.Tensor


@dataclass
class Trace:
    profile: str
    post: str
    head_post: str
    aggr: tuple
    tables: tuple
    num_nodes: dict
    seed: tuple
    relations: tuple
    gather: frozenset
    layers: list
    head: HeadTrace
    raw: float
    calls: dict
    checks: dict
    source_sha256: str


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


def _sha(path):
    with open(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def _refuse(condition, message):
    if condition:
        raise UnsupportedArchitecture(message)


def _check_post(layers, profile, what):
    kinds = [type(m).__name__ for m in layers]
    if profile.post in ("ln_gelu", "ln_elu"):
        _refuse(
            kinds
            != ["LayerNorm", "GELU" if profile.post == "ln_gelu" else "ELU", "Dropout"],
            f"{what}: expected LayerNorm, GELU, Dropout; got {kinds}",
        )
        norm, act = layers[0], layers[1]
        _refuse(
            getattr(norm, "mode", None) != "node",
            f"{what}: LayerNorm must be node mode",
        )
        _refuse(
            norm.weight is None or norm.bias is None,
            f"{what}: LayerNorm must be affine",
        )
        _refuse(
            (getattr(act, "approximate", None) != "none")
            if profile.post == "ln_gelu"
            else (getattr(act, "alpha", None) != 1.0),
            f"{what}: requires exact GELU or ELU(alpha=1)",
        )
    else:
        _refuse(
            kinds != ["Dropout"],
            f"{what}: identity profile expects Dropout only; got {kinds}",
        )


def _check_model(model, profile):
    from kumo_core.modeling.gnn.hetero import (
        ForeignKeyToPrimaryKeyConv,
        HeteroGNN,
        HeteroLinear,
        PrimaryKeyToForeignKeyConv,
    )
    from torch_geometric.nn import MultiAggregation

    _refuse(type(model) is not HeteroGNN, "requires native HeteroGNN")
    _refuse(
        _sha(inspect.getfile(HeteroGNN)) != profile.hetero_sha256,
        "HeteroGNN source hash differs",
    )
    expect = dict(
        channels=profile.channels,
        num_mp_layers=profile.num_mp_layers,
        num_pre_mp_layers=profile.num_pre_mp_layers,
        act={"ln_gelu": "gelu", "ln_elu": "elu"}.get(profile.post),
        act_first=False,
        norm="layer_norm" if profile.post in ("ln_gelu", "ln_elu") else None,
        bias=True,
        learn_skip=True,
        deterministic=profile.deterministic,
    )
    for key, value in expect.items():
        _refuse(
            getattr(model, key) != value,
            f"HeteroGNN.{key}={getattr(model, key)!r}, profile needs {value!r}",
        )
    _refuse(
        tuple(model.aggr) != tuple(profile.aggr),
        f"aggregation {model.aggr} differs from profile",
    )
    _refuse(model.aggr_kwargs, "aggregation kwargs unsupported")
    for i in range(model.num_pre_mp_layers):
        _refuse(
            type(model.lins[i]) is not HeteroLinear, "pre-MP layer must be HeteroLinear"
        )
        for key, layers in model.post_lins[i].layer_dict.items():
            _check_post(list(layers), profile, f"post_lins.{i}.{key}")
    names = {
        "sum": "SumAggregation",
        "mean": "MeanAggregation",
        "max": "MaxAggregation",
    }
    for i, convs in enumerate(model.hetero_convs):
        _refuse(
            type(model.root_skips[i]) is not HeteroLinear, "root skips must be learned"
        )
        for key, layers in model.post_convs[i].layer_dict.items():
            _check_post(list(layers), profile, f"post_convs.{i}.{key}")
        for edge, conv in convs.items():
            if edge[1].startswith("rev_"):
                _refuse(
                    type(conv) is not PrimaryKeyToForeignKeyConv,
                    f"{edge} must be a gather",
                )
            else:
                _refuse(
                    type(conv) is not ForeignKeyToPrimaryKeyConv,
                    f"{edge} must be FK conv",
                )
                aggr = conv.aggr
                _refuse(
                    type(aggr) is not MultiAggregation or aggr.mode != "cat",
                    "requires cat MultiAggregation",
                )
                kinds = [type(a).__name__ for a in aggr.aggrs]
                _refuse(
                    kinds != [names[k] for k in profile.aggr],
                    f"{edge}: aggregators {kinds}",
                )
            _refuse(conv.lin.bias is None, "relation projections must have biases")


def _check_head(head, profile):
    from kumo_core.modeling.heads.node_prediction import NodePredHead
    from torch_geometric.nn import MLP

    _refuse(type(head) is not NodePredHead, "requires native NodePredHead")
    _refuse(
        head.pred_time_encoder is not None or head.prediction_time_encodings,
        "time encodings unsupported",
    )
    _refuse(
        list(head.param_keys or []) != [] or head.out_channels != 1,
        "requires one binary raw output",
    )
    mlp = head.mlp
    _refuse(
        type(mlp) is not MLP or mlp.act_first or not mlp.plain_last,
        "requires plain-last MLP",
    )
    _refuse(len(mlp.lins) != 2 or len(mlp.norms) != 1, "requires a two-linear head")
    _refuse(
        any(type(lin).__name__ != "Linear" or lin.bias is None for lin in mlp.lins),
        "head linears need biases",
    )
    if profile.head_post in ("ln_gelu", "ln_elu"):
        norm = mlp.norms[0]
        _refuse(
            type(norm).__name__ != "LayerNorm" or norm.mode != "node",
            "head norm must be node LayerNorm",
        )
        _refuse(
            norm.weight is None or norm.bias is None, "head LayerNorm must be affine"
        )
        _refuse(
            (
                type(mlp.act).__name__ != "GELU"
                or getattr(mlp.act, "approximate", None) != "none"
            )
            if profile.head_post == "ln_gelu"
            else (
                type(mlp.act).__name__ != "ELU"
                or getattr(mlp.act, "alpha", None) != 1.0
            ),
            "head act must be exact GELU",
        )
    else:
        _refuse(
            type(mlp.norms[0]).__name__ != "Identity" or mlp.act is not None,
            "identity head expected",
        )


def _trimmed(cut, num_layers):
    """Native HeteroGNN prefix trimming, replicated for verification."""
    nodes = {
        k: list(v) + [0] * max(num_layers + 1 - len(v), 0)
        for k, v in cut["num_sampled_nodes_dict"].items()
    }
    counts = {
        k: list(v) + [0] * max(num_layers - len(v), 0)
        for k, v in cut["num_sampled_edges_dict"].items()
    }
    edges = dict(cut["edge_index_dict"])
    sizes = {k: v.size(0) for k, v in cut["x_dict"].items()}
    out = []
    for i in range(num_layers):
        dst = {k: n - nodes[k][-(i + 1)] for k, n in sizes.items()}
        if i > 0:
            edges = {k: e[:, : e.size(1) - counts[k][-i]] for k, e in edges.items()}
        out.append((dst, edges))
        sizes = dst
    return out


def _aggregate(kind, values, dst, n_dst):
    """Native-convention reducer in float64; empty groups are zero."""
    d = values.size(1)
    out = torch.zeros(n_dst, d, dtype=F64)
    if values.size(0) == 0:
        return out
    if kind in ("sum", "mean", "gather"):
        out.index_add_(0, dst, values)
        if kind == "mean":
            count = torch.zeros(n_dst, dtype=F64).index_add_(
                0, dst, torch.ones(len(dst), dtype=F64)
            )
            out = out / count.clamp(min=1).unsqueeze(1)
        return out
    full = torch.full((n_dst, d), -math.inf, dtype=F64)
    full.scatter_reduce_(
        0, dst.unsqueeze(1).expand(-1, d), values, "amax", include_self=True
    )
    return torch.where(torch.isinf(full), torch.zeros_like(full), full)


def capture_original(module, cut, *, table=None, row=0, profile=GELU_PROFILE):
    """Run ONE original postencoder forward and return ``(trace, raw)``."""
    model, head = module.model, module.head
    table = module.entity_table_name if table is None else table
    _check_model(model, profile)
    _check_head(head, profile)
    hooks = torch.nn.modules.module
    _refuse(
        bool(hooks._global_forward_pre_hooks or hooks._global_forward_hooks),
        "global hooks present",
    )
    for root in (model, head):
        for m in root.modules():
            _refuse(m.training, "every module must be in eval mode")
            _refuse(
                bool(m._forward_hooks or m._forward_pre_hooks),
                "pre-existing module hooks present",
            )
    if profile.require_single_thread:
        _refuse(
            torch.get_num_threads() != 1,
            "T3 profile requires torch.get_num_threads() == 1",
        )
    for key in (
        "x_dict",
        "edge_index_dict",
        "num_sampled_nodes_dict",
        "num_sampled_edges_dict",
    ):
        _refuse(cut.get(key) is None, f"cut lacks {key}; trimming counts are required")
    x_dict = cut["x_dict"]
    _refuse(
        any(
            v.dtype != profile.dtype or v.device.type != "cpu" for v in x_dict.values()
        ),
        "cut dtype/device",
    )
    _refuse(
        table not in x_dict or not 0 <= row < x_dict[table].size(0),
        "seed row outside cut",
    )
    _refuse(
        row >= cut["num_sampled_nodes_dict"][table][0],
        "seed row outside the retained seed prefix",
    )
    L = model.num_mp_layers
    expected = _trimmed(cut, L)

    rec = defaultdict(dict)
    calls = defaultdict(int)
    handles = []

    def hook(name, fn):
        def wrapped(*args):
            calls[name] += 1
            fn(*args)

        return wrapped

    try:
        handles.append(
            model.register_forward_pre_hook(hook("model", lambda m, a: None))
        )
        if model.num_pre_mp_layers:
            handles.append(
                model.post_lins[-1].register_forward_hook(
                    hook(
                        "pre",
                        lambda m, a, o: rec["h0"].update(
                            {k: v.detach().clone() for k, v in o.items()}
                        ),
                    )
                )
            )
        for i in range(L):
            handles.append(
                model.post_convs[i].register_forward_pre_hook(
                    hook(
                        f"z{i}",
                        lambda m, a, i=i: rec[f"z{i}"].update(
                            {k: v.detach().clone() for k, v in a[0].items()}
                        ),
                    )
                )
            )
            handles.append(
                model.post_convs[i].register_forward_hook(
                    hook(
                        f"h{i + 1}",
                        lambda m, a, o, i=i: rec[f"h{i + 1}"].update(
                            {k: v.detach().clone() for k, v in o.items()}
                        ),
                    )
                )
            )
            if profile.post in ("ln_gelu", "ln_elu"):
                for key, layers in model.post_convs[i].layer_dict.items():
                    handles.append(
                        layers[0].register_forward_hook(
                            lambda m, a, o, i=i, key=key: rec[f"y{i}"].__setitem__(
                                key, o.detach().clone()
                            )
                        )
                    )
            for edge, conv in model.hetero_convs[i].items():
                handles.append(
                    conv.register_forward_pre_hook(
                        lambda m, a, i=i, edge=edge: rec[f"e{i}"].__setitem__(
                            edge, (a[0].size(0), a[1].size(0), a[2].detach().clone())
                        )
                    )
                )
        mlp = head.mlp
        handles.append(
            head.register_forward_pre_hook(
                hook(
                    "head",
                    lambda m, a: rec["head"].__setitem__("x", a[0].detach().clone()),
                )
            )
        )
        handles.append(
            mlp.lins[0].register_forward_hook(
                lambda m, a, o: rec["head"].__setitem__("u", o.detach().clone())
            )
        )
        if profile.head_post in ("ln_gelu", "ln_elu"):
            handles.append(
                mlp.norms[0].register_forward_hook(
                    lambda m, a, o: rec["head"].__setitem__("y", o.detach().clone())
                )
            )
        with torch.no_grad():
            out = model(
                dict(x_dict),
                dict(cut["edge_index_dict"]),
                {k: list(v) for k, v in cut["num_sampled_nodes_dict"].items()},
                {k: list(v) for k, v in cut["num_sampled_edges_dict"].items()},
            )
            raw_t = head(out[table][row : row + 1])
    finally:
        for h in handles:
            h.remove()
    _refuse(
        dict(calls)
        != {
            "model": 1,
            **({"pre": 1} if model.num_pre_mp_layers else {}),
            **{f"z{i}": 1 for i in range(L)},
            **{f"h{i + 1}": 1 for i in range(L)},
            "head": 1,
        },
        f"unexpected native call counts {dict(calls)}",
    )
    _refuse(raw_t.shape != (1, 1), "head did not return one raw output")
    raw = float(raw_t.item())

    h_prev = (
        rec["h0"]
        if model.num_pre_mp_layers
        else {k: v.detach().clone() for k, v in x_dict.items()}
    )
    layers, checks = [], {"z_reconstruction_max_rel": [], "ln_gelu_bitwise": True}
    gather = frozenset(e for e in cut["edge_index_dict"] if e[1].startswith("rev_"))
    relations = tuple(cut["edge_index_dict"])
    for i in range(L):
        dst_sizes, edges = expected[i]
        z, h_next = rec[f"z{i}"], rec[f"h{i + 1}"]
        _refuse(
            set(z) != set(h_prev) or any(z[k].size(0) != dst_sizes[k] for k in z),
            f"layer {i} trimming mismatch",
        )
        _refuse(
            set(rec[f"e{i}"]) != set(relations),
            f"layer {i} relation inventory mismatch",
        )
        for edge, (n_src, n_dst, index) in rec[f"e{i}"].items():
            s, _, t = edge
            _refuse(
                n_src != h_prev[s].size(0) or n_dst != dst_sizes[t],
                f"layer {i} {edge} shape mismatch",
            )
            _refuse(
                not torch.equal(index, edges[edge]),
                f"layer {i} {edge} edge trimming mismatch",
            )
            if edge in gather and index.size(1):
                _refuse(
                    int(torch.bincount(index[1]).max()) > 1,
                    f"layer {i} {edge}: gather with several parents",
                )
        convs, roots, post = (
            model.hetero_convs[i],
            model.root_skips[i],
            model.post_convs[i],
        )
        lt = LayerTrace(
            h={k: v for k, v in h_prev.items()},
            z=z,
            y=rec.get(f"y{i}") if profile.post in ("ln_gelu", "ln_elu") else None,
            n_dst=dict(dst_sizes),
            edges={e: edges[e].clone() for e in relations},
            root_w={k: roots.lin_dict[k].weight.detach().clone() for k in z},
            root_b={k: roots.lin_dict[k].bias.detach().clone() for k in z},
            rel_w={e: convs[e].lin.weight.detach().clone() for e in relations},
            rel_b={e: convs[e].lin.bias.detach().clone() for e in relations},
            ln_w={},
            ln_b={},
            ln_eps={},
        )
        if profile.post in ("ln_gelu", "ln_elu"):
            for k in z:
                norm = post.layer_dict[k][0]
                lt.ln_w[k] = norm.weight.detach().clone()
                lt.ln_b[k] = norm.bias.detach().clone()
                lt.ln_eps[k] = float(norm.eps)
                y_re = F.layer_norm(
                    z[k], (z[k].size(1),), norm.weight, norm.bias, norm.eps
                )
                same = torch.equal(y_re, lt.y[k]) and torch.equal(
                    (F.gelu(lt.y[k]) if profile.post == "ln_gelu" else F.elu(lt.y[k])),
                    h_next[k],
                )
                checks["ln_gelu_bitwise"] &= bool(same)
        else:
            checks["ln_gelu_bitwise"] &= all(torch.equal(z[k], h_next[k]) for k in z)
        checks["z_reconstruction_max_rel"].append(
            _reconstruction_error(lt, profile.aggr, gather)
        )
        layers.append(lt)
        h_prev = h_next
    _refuse(
        not checks["ln_gelu_bitwise"],
        "captured post-layer primals do not reproduce native outputs",
    )
    tol = 1e-4 if profile.dtype == torch.float32 else 1e-10
    _refuse(
        max(checks["z_reconstruction_max_rel"]) > tol,
        f"reducer semantics mismatch: {checks}",
    )

    hr = rec["head"]
    mlp = head.mlp
    _refuse(
        not torch.equal(hr["x"], h_prev[table][row : row + 1]),
        "head input is not the seed row",
    )
    ht = HeadTrace(
        x=hr["x"][0],
        w1=mlp.lins[0].weight.detach().clone(),
        b1=mlp.lins[0].bias.detach().clone(),
        u=hr["u"][0],
        ln_w=mlp.norms[0].weight.detach().clone()
        if profile.head_post in ("ln_gelu", "ln_elu")
        else None,
        ln_b=mlp.norms[0].bias.detach().clone()
        if profile.head_post in ("ln_gelu", "ln_elu")
        else None,
        ln_eps=float(mlp.norms[0].eps)
        if profile.head_post in ("ln_gelu", "ln_elu")
        else None,
        y=hr["y"][0] if profile.head_post in ("ln_gelu", "ln_elu") else None,
        w2=mlp.lins[1].weight.detach().clone(),
        b2=mlp.lins[1].bias.detach().clone(),
    )
    if profile.head_post in ("ln_gelu", "ln_elu"):
        norm = mlp.norms[0]
        y_re = F.layer_norm(
            hr["u"], (hr["u"].size(1),), norm.weight, norm.bias, norm.eps
        )
        checks["head_bitwise"] = bool(
            torch.equal(y_re, hr["y"])
            and torch.equal(
                F.linear(
                    (
                        F.gelu(hr["y"])
                        if profile.head_post == "ln_gelu"
                        else F.elu(hr["y"])
                    ),
                    ht.w2,
                    ht.b2,
                ),
                raw_t,
            )
        )
    else:
        checks["head_bitwise"] = bool(
            torch.equal(F.linear(hr["u"], ht.w2, ht.b2), raw_t)
        )
    _refuse(
        not checks["head_bitwise"],
        "captured head primals do not reproduce the raw output",
    )
    trace = Trace(
        profile=profile.name,
        post=profile.post,
        head_post=profile.head_post,
        aggr=tuple(profile.aggr),
        tables=tuple(x_dict),
        num_nodes={k: v.size(0) for k, v in x_dict.items()},
        seed=(table, row),
        relations=relations,
        gather=gather,
        layers=layers,
        head=ht,
        raw=raw,
        calls={"model": calls["model"], "head": calls["head"]},
        checks=checks,
        source_sha256=_sha(__file__),
    )
    return trace, raw


def _reconstruction_error(lt, aggr, gather):
    """Max |z_obs - z_float64(captured h, edges, weights)| / (1 + max |z_obs|) over tables."""
    worst = 0.0
    for t, z in lt.z.items():
        rec = lt.h[t][: lt.n_dst[t]].to(F64) @ lt.root_w[t].to(F64).T + lt.root_b[t].to(
            F64
        )
        for e in lt.edges:
            s, _, tt = e
            if tt != t:
                continue
            src, dst = lt.edges[e]
            vals = lt.h[s].to(F64)[src]
            if e in gather:
                a = _aggregate("gather", vals, dst, lt.n_dst[t])
            else:
                a = torch.cat([_aggregate(k, vals, dst, lt.n_dst[t]) for k in aggr], 1)
            rec = rec + a @ lt.rel_w[e].to(F64).T + lt.rel_b[e].to(F64)
        if z.numel():
            scale = 1.0 + float(z.abs().max())
            worst = max(worst, float((rec - z.to(F64)).abs().max()) / scale)
    return worst


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def _ln_gelu_jvp(dz, z, y, gamma, eps, post):
    """J_GELU(y) J_LN(z) dz at observed primals; also returns rms(centered dz)/sigma."""
    if post == "identity":
        return dz, torch.zeros(dz.size(0), dtype=F64)
    z = z.to(F64)
    xc = z - z.mean(-1, keepdim=True)
    sigma = torch.sqrt((xc * xc).mean(-1, keepdim=True) + eps)
    xhat = xc / sigma
    dzc = dz - dz.mean(-1, keepdim=True)
    dxhat = (dzc - xhat * (xhat * dzc).mean(-1, keepdim=True)) / sigma
    y = y.to(F64)
    gprime = 0.5 * (1.0 + torch.erf(y / math.sqrt(2.0))) + y * torch.exp(
        -0.5 * y * y
    ) / math.sqrt(2.0 * math.pi)
    if post == "ln_elu":
        gprime = torch.where(y > 0, torch.ones_like(y), torch.exp(y))
    ratio = torch.sqrt((dzc * dzc).mean(-1)) / sigma.squeeze(-1)
    return gprime * gamma.to(F64) * dxhat, ratio


def _plan(trace):
    """Owner-independent indexing: offsets, member CSR and seed reachability."""
    offsets, total = {}, 0
    for t in trace.tables:
        offsets[t] = total
        total += trace.num_nodes[t]
    L = len(trace.layers)
    reach = [None] * L
    seed_t, seed_r = trace.seed
    reach[L - 1] = {
        t: torch.zeros(trace.layers[L - 1].n_dst[t], dtype=torch.bool)
        for t in trace.tables
    }
    reach[L - 1][seed_t][seed_r] = True
    for i in range(L - 2, -1, -1):
        nxt = trace.layers[i + 1]
        r = {
            t: torch.zeros(trace.layers[i].n_dst[t], dtype=torch.bool)
            for t in trace.tables
        }
        for t in trace.tables:
            n = nxt.n_dst[t]
            r[t][:n] |= reach[i + 1][t]
        for (s, rel, t), e in nxt.edges.items():
            if e.size(1):
                r[s][e[0][reach[i + 1][t][e[1]]]] = True
        reach[i] = r
    members = []
    for lt in trace.layers:
        m = {}
        for edge, e in lt.edges.items():
            dst = e[1]
            order = torch.sort(dst, stable=True).indices
            ptr = torch.zeros(lt.n_dst[edge[2]] + 1, dtype=torch.long)
            if dst.numel():
                ptr[1:] = torch.cumsum(
                    torch.bincount(dst, minlength=lt.n_dst[edge[2]]), 0
                )
            m[edge] = (order, ptr)
        members.append(m)
    return offsets, total, reach, members


def _expand(ptr, order, keys_v):
    """All member edges (in native edge order) of each key's destination."""
    start, stop = ptr[keys_v], ptr[keys_v + 1]
    deg = stop - start
    pk = torch.repeat_interleave(torch.arange(len(keys_v)), deg)
    if pk.numel() == 0:
        return pk, pk.clone(), deg
    first = torch.repeat_interleave(start - torch.cumsum(deg, 0) + deg, deg)
    pe = order[first + torch.arange(pk.numel())]
    return pk, pe, deg


def _seg(values, index, size, reduce):
    """Segment reduction over rows of ``values`` [P, d] into ``size`` keys."""
    d = values.size(1)
    if reduce == "sum":
        return torch.zeros(size, d, dtype=values.dtype).index_add_(0, index, values)
    fill = math.inf if reduce == "amin" else -math.inf
    out = torch.full((size, d), fill, dtype=values.dtype)
    if values.numel():
        out.scatter_reduce_(
            0, index.unsqueeze(1).expand(-1, d), values, reduce, include_self=True
        )
    return out


def _propagate(trace, plan, removed, owner_of, membership, tie, diag):
    """Batch tangent propagation for removal masks ``removed`` [B, total]."""
    offsets, _, reach, members = plan
    B = removed.size(0)
    d = trace.head.x.numel()
    # state: table -> (owner, local, value[K, d])
    state = {}
    for i, lt in enumerate(trace.layers):
        idxmap = {}
        for s in trace.tables:
            m = torch.full((B, lt.h[s].size(0)), -1, dtype=torch.long)
            if s in state:
                b, loc, _ = state[s]
                m[b, loc] = torch.arange(len(b))
            idxmap[s] = m
        contrib = defaultdict(list)
        shock_contrib = defaultdict(list)
        for t in trace.tables:
            if t in state:
                b, loc, val = state[t]
                keep = loc < lt.n_dst[t]
                keep[keep.clone()] = reach[i][t][loc[keep]]
                if keep.any():
                    contrib[t].append(
                        (b[keep], loc[keep], val[keep] @ lt.root_w[t].to(F64).T)
                    )
        for edge in trace.relations:
            s, _, t = edge
            e = lt.edges[edge]
            if e.size(1) == 0 or lt.n_dst[t] == 0:
                continue
            src, dst = e
            rem_src = removed[:, offsets[s] + src]
            rem_dst = removed[:, offsets[t] + dst]
            act_src = idxmap[s][:, src] >= 0
            ok = reach[i][t][dst].unsqueeze(0)
            if membership == "retained":
                key_edge = (act_src | rem_src) & ~rem_dst & ok
            else:
                key_edge = (act_src | (rem_src & ~rem_dst)) & ok
            kb, ke = key_edge.nonzero(as_tuple=True)
            if kb.numel() == 0:
                continue
            n_t = lt.n_dst[t]
            codes = torch.unique(kb * n_t + dst[ke])
            kb, kv = codes // n_t, codes % n_t
            K = len(codes)
            order, ptr = members[i][edge]
            pk, pe, _ = _expand(ptr, order, kv)
            pb, pu = kb[pk], src[pe]
            rem_m = removed[pb, offsets[s] + pu]
            alive_s = ~rem_m
            alive_t = alive_s if membership == "retained" else torch.ones_like(alive_s)
            hv = lt.h[s][pu].to(F64)
            j = idxmap[s][pb, pu]
            dv = torch.zeros(len(pb), d, dtype=F64)
            if (j >= 0).any():
                dv[j >= 0] = state[s][2][j[j >= 0]]
            n_rem = torch.zeros(K, dtype=F64).index_add_(0, pk, rem_m.to(F64))
            shock = (n_rem > 0) & ~removed[kb, offsets[t] + kv]
            sk = shock.unsqueeze(1).to(F64)
            ones = torch.ones(len(pk), 1, dtype=F64)
            blocks, shocks = [], []
            kinds = ("gather",) if edge in trace.gather else trace.aggr
            for kind in kinds:
                if kind in ("sum", "gather"):
                    T = _seg(dv * alive_t.unsqueeze(1), pk, K, "sum")
                    dA = _seg(hv * rem_m.unsqueeze(1), pk, K, "sum") * sk
                elif kind == "mean":
                    c_all = _seg(ones, pk, K, "sum")
                    c_alive = _seg(ones * alive_s.unsqueeze(1), pk, K, "sum")
                    c_t = c_alive if membership == "retained" else c_all
                    T = _seg(dv * alive_t.unsqueeze(1), pk, K, "sum") / c_t.clamp(min=1)
                    m_all = _seg(hv, pk, K, "sum") / c_all.clamp(min=1)
                    m_alive = _seg(
                        hv * alive_s.unsqueeze(1), pk, K, "sum"
                    ) / c_alive.clamp(min=1)
                    dA = (m_all - m_alive) * sk
                    if diag is not None:
                        diag["mean_degree_changes"].index_add_(0, kb, shock.long())
                else:
                    neg = torch.tensor(-math.inf, dtype=F64)
                    g_all = _seg(hv, pk, K, "amax")
                    g_alive = _seg(
                        torch.where(alive_s.unsqueeze(1), hv, neg), pk, K, "amax"
                    )
                    g_alive0 = torch.where(
                        torch.isinf(g_alive), torch.zeros_like(g_alive), g_alive
                    )
                    dA = (g_all - g_alive0) * sk
                    g_t = g_alive if membership == "retained" else g_all
                    win = alive_t.unsqueeze(1) & (hv == g_t[pk])
                    if tie == "min":
                        T = _seg(
                            torch.where(win, dv, torch.tensor(math.inf, dtype=F64)),
                            pk,
                            K,
                            "amin",
                        )
                        T = torch.where(torch.isinf(T), torch.zeros_like(T), T)
                    else:
                        pos = (
                            torch.arange(len(pk), dtype=F64).unsqueeze(1).expand(-1, d)
                        )
                        firstpos = _seg(
                            torch.where(win, pos, torch.tensor(math.inf, dtype=F64)),
                            pk,
                            K,
                            "amin",
                        )
                        has = ~torch.isinf(firstpos)
                        T = torch.zeros(K, d, dtype=F64)
                        if has.any():
                            r, c = has.nonzero(as_tuple=True)
                            T[r, c] = dv[firstpos[r, c].long(), c]
                    if diag is not None:
                        _max_diag(
                            diag,
                            kb,
                            pk,
                            pb,
                            pe,
                            pu,
                            K,
                            hv,
                            g_all,
                            g_alive,
                            win,
                            rem_m,
                            shock,
                            owner_of,
                            offsets[s],
                        )
                blocks.append(T + dA)
                shocks.append(dA)
            w = lt.rel_w[edge].to(F64)
            contrib[t].append((kb, kv, torch.cat(blocks, 1) @ w.T))
            if shock.any():
                shock_contrib[t].append(
                    (kb[shock], kv[shock], torch.cat(shocks, 1)[shock] @ w.T)
                )
                if diag is not None:
                    diag["shock_groups"].index_add_(
                        0, kb[shock], torch.ones(int(shock.sum()), dtype=torch.long)
                    )
                    if edge in trace.gather:
                        diag["gather_parent_losses"].index_add_(
                            0, kb[shock], torch.ones(int(shock.sum()), dtype=torch.long)
                        )
        new_state = {}
        for t in trace.tables:
            if not contrib[t]:
                continue
            n_t = lt.n_dst[t]
            b = torch.cat([c[0] for c in contrib[t]])
            v = torch.cat([c[1] for c in contrib[t]])
            codes, inv = torch.unique(b * n_t + v, return_inverse=True)
            dz = torch.zeros(len(codes), d, dtype=F64).index_add_(
                0, inv, torch.cat([c[2] for c in contrib[t]])
            )
            kb, kv = codes // n_t, codes % n_t
            y = lt.y[t][kv] if lt.y is not None else None
            gamma = lt.ln_w.get(t)
            dh, ratio = _ln_gelu_jvp(
                dz, lt.z[t][kv], y, gamma, lt.ln_eps.get(t), trace.post
            )
            if diag is not None:
                _amax_into(diag["ln_ratio_max"], kb, ratio)
                if shock_contrib[t]:
                    sb = torch.cat([c[0] for c in shock_contrib[t]])
                    sv = torch.cat([c[1] for c in shock_contrib[t]])
                    sc, sinv = torch.unique(sb * n_t + sv, return_inverse=True)
                    sdz = torch.zeros(len(sc), d, dtype=F64).index_add_(
                        0, sinv, torch.cat([c[2] for c in shock_contrib[t]])
                    )
                    sy = lt.y[t][sc % n_t] if lt.y is not None else None
                    _, sratio = _ln_gelu_jvp(
                        sdz, lt.z[t][sc % n_t], sy, gamma, lt.ln_eps.get(t), trace.post
                    )
                    _amax_into(diag["shock_ln_ratio_max"], sc // n_t, sratio)
                gone = removed[kb, offsets[t] + kv] & (dh != 0).any(1)
                diag["returning_rows"].index_add_(
                    0, kb[gone], torch.ones(int(gone.sum()), dtype=torch.long)
                )
                diag["active_rows"].index_add_(
                    0, kb, torch.ones(len(kb), dtype=torch.long)
                )
            nz = (dh != 0).any(1)
            if nz.any():
                new_state[t] = (kb[nz], kv[nz], dh[nz])
        state = new_state
    ht = trace.head
    seed_t, seed_r = trace.seed
    scores = torch.zeros(B, dtype=F64)
    if seed_t in state:
        b, loc, val = state[seed_t]
        sel = loc == seed_r
        b, val = b[sel], val[sel]
        du = val @ ht.w1.to(F64).T
        if trace.head_post in ("ln_gelu", "ln_elu"):
            dg, ratio = _ln_gelu_jvp(
                du,
                ht.u.unsqueeze(0).expand(len(b), -1),
                ht.y.unsqueeze(0).expand(len(b), -1),
                ht.ln_w,
                ht.ln_eps,
                trace.head_post,
            )
            if diag is not None:
                diag["head_ln_ratio"][b] = ratio
        else:
            dg = du
        scores[b] = (dg @ ht.w2.to(F64).T).squeeze(1)
    return scores


def _amax_into(target, index, values):
    target.scatter_reduce_(0, index, values, "amax", include_self=True)


def _max_diag(
    diag, kb, pk, pb, pe, pu, K, hv, g_all, g_alive, win, rem_m, shock, owner_of, off
):
    """Tie, winner-change and distinct-physical-record tie counts on touched keys."""
    win_all = hv == g_all[pk]
    n_all = _seg(win_all.to(F64), pk, K, "sum")
    n_t = _seg(win.to(F64), pk, K, "sum")
    diag["tie_channels_original"].index_add_(0, kb, (n_all > 1).sum(1))
    diag["tie_channels_transport"].index_add_(0, kb, (n_t > 1).sum(1))
    own = owner_of[off + pu].to(F64).unsqueeze(1).expand_as(hv)
    big = torch.tensor(math.inf, dtype=F64)
    lo = _seg(torch.where(win, own, big), pk, K, "amin")
    hi = _seg(torch.where(win, own, -big), pk, K, "amax")
    diag["tie_channels_distinct_records"].index_add_(
        0, kb, ((n_t > 1) & (lo != hi)).sum(1)
    )
    sk = shock.unsqueeze(1)
    dropped = sk & (g_alive < g_all)
    removed_winner = _seg((win_all & rem_m.unsqueeze(1)).to(F64), pk, K, "sum") > 0
    diag["max_value_changes"].index_add_(0, kb, dropped.sum(1))
    diag["max_tied_winner_removed_same_value"].index_add_(
        0, kb, (sk & removed_winner & (g_alive == g_all)).sum(1)
    )


DIAG_INT = (
    "shock_groups",
    "mean_degree_changes",
    "gather_parent_losses",
    "max_value_changes",
    "max_tied_winner_removed_same_value",
    "tie_channels_original",
    "tie_channels_transport",
    "tie_channels_distinct_records",
    "returning_rows",
    "active_rows",
)
DIAG_FLOAT = ("ln_ratio_max", "shock_ln_ratio_max", "head_ln_ratio")


@dataclass
class Explanation:
    owners: list
    scores: dict
    diagnostics: dict
    summary: dict = field(default_factory=dict)

    def records(self):
        out = []
        for n, owner in enumerate(self.owners):
            item = {"owner": list(owner) if isinstance(owner, tuple) else owner}
            for name, values in self.scores.items():
                item[name] = float(values[n])
            for name, values in self.diagnostics.items():
                item[name] = values[n].item()
            out.append(item)
        return out


def magnitude_preserving(relevance, result, variant="c1"):
    """``|R_i| * sign(s_i)`` with exact zeros retained (sign(0) = 0)."""
    scores = result.scores[variant]
    return {
        o: abs(float(relevance[o])) * float(np.sign(scores[n]))
        for n, o in enumerate(result.owners)
    }


def _prepare_owners(trace, owner_occurrences, protected_occurrences, complete):
    plan = _plan(trace)
    offsets, total = plan[0], plan[1]
    owners = list(owner_occurrences)
    protected = {(t, int(i)) for t, i in protected_occurrences if t in offsets}
    owner_of = torch.full((total,), -1, dtype=torch.long)
    occ = []
    for n, owner in enumerate(owners):
        items = sorted({(t, int(i)) for t, i in owner_occurrences[owner]})
        if not items:
            raise ValueError(f"owner {owner!r} has no occurrences")
        g = []
        for t, i in items:
            if t not in offsets or not 0 <= i < trace.num_nodes[t]:
                raise ValueError(f"owner {owner!r} occurrence {(t, i)} outside the cut")
            if (t, i) in protected:
                raise ValueError(
                    f"owner {owner!r} includes protected occurrence {(t, i)}"
                )
            if owner_of[offsets[t] + i] >= 0:
                raise ValueError(f"occurrence {(t, i)} assigned to two owners")
            owner_of[offsets[t] + i] = n
            g.append(offsets[t] + i)
        occ.append(torch.tensor(g, dtype=torch.long))
    unlisted = (owner_of < 0).nonzero().squeeze(1)
    unlisted_unprotected = [
        int(u) for u in unlisted if _occ_name(offsets, trace, int(u)) not in protected
    ]
    if complete and unlisted_unprotected:
        raise ValueError(
            f"{len(unlisted_unprotected)} unprotected occurrences belong to no listed owner"
        )
    return plan, owners, occ, owner_of, unlisted, unlisted_unprotected


def explain(
    trace,
    owner_occurrences,
    protected_occurrences=(),
    *,
    batch_size=64,
    variants=("c1", "c2", "c1_first_tie"),
    complete=True,
):
    """C1/C2 raw-logit presence-effect estimates for every listed owner.

    Inputs are the captured trace and occurrence bookkeeping only.
    """
    started = time.monotonic()
    known = {
        "c1": ("retained", "min"),
        "c2": ("original", "min"),
        "c1_first_tie": ("retained", "first"),
    }
    if not variants or any(v not in known for v in variants):
        raise ValueError(f"variants must be drawn from {sorted(known)}")
    plan, owners, occ, owner_of, unlisted, unlisted_unprotected = _prepare_owners(
        trace, owner_occurrences, protected_occurrences, complete
    )
    total = plan[1]
    # Each unlisted or protected occurrence counts as its own physical record in tie diagnostics.
    owner_of_tie = owner_of.clone()
    owner_of_tie[unlisted] = len(owners) + torch.arange(len(unlisted))
    n = len(owners)
    scores = {v: np.zeros(n) for v in variants}
    diagnostics = {k: torch.zeros(n, dtype=torch.long) for k in DIAG_INT}
    diagnostics.update({k: torch.zeros(n, dtype=F64) for k in DIAG_FLOAT})
    diagnostics["occurrences"] = torch.tensor([len(o) for o in occ], dtype=torch.long)
    diagnostics["removed_destination_rows"] = torch.zeros(n, dtype=torch.long)
    extra = {
        "c2_returning_rows": torch.zeros(n, dtype=torch.long),
        "c2_ln_ratio_max": torch.zeros(n, dtype=F64),
    }
    timing = {v: 0.0 for v in variants}
    for lo in range(0, n, batch_size):
        hi = min(n, lo + batch_size)
        removed = torch.zeros(hi - lo, total, dtype=torch.bool)
        for k in range(lo, hi):
            removed[k - lo, occ[k]] = True
        for variant in variants:
            membership, tie = known[variant]
            t0 = time.monotonic()
            if variant == "c1":
                diag = {
                    k: torch.zeros(hi - lo, dtype=diagnostics[k].dtype)
                    for k in (*DIAG_INT, *DIAG_FLOAT)
                }
            elif variant == "c2":
                diag = {
                    k: torch.zeros(hi - lo, dtype=diagnostics[k].dtype)
                    for k in (*DIAG_INT, *DIAG_FLOAT)
                }
            else:
                diag = None
            s = _propagate(trace, plan, removed, owner_of_tie, membership, tie, diag)
            timing[variant] += time.monotonic() - t0
            scores[variant][lo:hi] = s.numpy()
            if variant == "c1":
                for k in (*DIAG_INT, *DIAG_FLOAT):
                    diagnostics[k][lo:hi] = diag[k]
            elif variant == "c2":
                extra["c2_returning_rows"][lo:hi] = diag["returning_rows"]
                extra["c2_ln_ratio_max"][lo:hi] = diag["ln_ratio_max"]
        for k in range(lo, hi):
            diagnostics["removed_destination_rows"][k] = _removed_destinations(
                trace, plan, occ[k]
            )
    if "c2" in variants:
        diagnostics.update(extra)
    diag_np = {k: v.numpy() for k, v in diagnostics.items()}
    finite = {v: bool(np.isfinite(scores[v]).all()) for v in variants}
    summary = {
        "owners": n,
        "variants": list(variants),
        "batch_size": batch_size,
        "all_finite": finite,
        "exact_zero_counts": {v: int((scores[v] == 0).sum()) for v in variants},
        "nonfinite_counts": {v: int((~np.isfinite(scores[v])).sum()) for v in variants},
        "seconds": {"total": time.monotonic() - started, **timing},
        "process_lifetime_peak_rss_bytes": resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        * 1024,
        "unlisted_unprotected_occurrences": len(unlisted_unprotected),
        "tie_census": _tie_census(trace, plan, owner_of_tie),
        "numeric_policy": "float64 derivative arithmetic on native float32 captured primals and weights",
        "trace_checks": trace.checks,
        "trace_profile": trace.profile,
        "module_sha256": _sha(__file__),
    }
    return Explanation(
        owners=owners, scores=scores, diagnostics=diag_np, summary=summary
    )


def _occ_name(offsets, trace, g):
    for t in trace.tables:
        if offsets[t] <= g < offsets[t] + trace.num_nodes[t]:
            return (t, g - offsets[t])
    raise IndexError(g)


def _removed_destinations(trace, plan, occ):
    """Count (layer, removed occurrence) pairs that are seed-reachable destinations."""
    offsets, _, reach, _ = plan
    count = 0
    for i, lt in enumerate(trace.layers):
        for g in occ.tolist():
            t, loc = _occ_name(offsets, trace, g)
            if loc < lt.n_dst[t] and bool(reach[i][t][loc]):
                count += 1
    return count


def _tie_census(trace, plan, owner_of):
    """Global max-tie prevalence over every FK destination group and channel."""
    offsets = plan[0]
    out = {"layers": []}
    if "max" not in trace.aggr:
        return out
    for i, lt in enumerate(trace.layers):
        groups = channels = ties = distinct = 0
        for edge, e in lt.edges.items():
            if edge in trace.gather or e.size(1) == 0:
                continue
            s, _, t = edge
            src, dst = e
            hv = lt.h[s][src].to(F64)
            n_t = lt.n_dst[t]
            g = _seg(hv, dst, n_t, "amax")
            win = hv == g[dst]
            nw = _seg(win.to(F64), dst, n_t, "sum")
            present = torch.bincount(dst, minlength=n_t) > 0
            own = owner_of[offsets[s] + src].to(F64).unsqueeze(1).expand_as(hv)
            big = torch.tensor(math.inf, dtype=F64)
            lo = _seg(torch.where(win, own, big), dst, n_t, "amin")
            hi = _seg(torch.where(win, own, -big), dst, n_t, "amax")
            groups += int(present.sum())
            channels += int(present.sum()) * hv.size(1)
            ties += int(((nw > 1) & present.unsqueeze(1)).sum())
            distinct += int(((nw > 1) & (lo != hi) & present.unsqueeze(1)).sum())
        out["layers"].append(
            {
                "groups": groups,
                "channels": channels,
                "tie_channels": ties,
                "distinct_record_tie_channels": distinct,
            }
        )
    return out
