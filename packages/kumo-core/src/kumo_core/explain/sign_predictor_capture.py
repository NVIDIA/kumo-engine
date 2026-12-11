# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native fixed-sample traces and deletion-aware indexing for standalone C3."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import inspect
import math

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


def _plan(trace):
    """Owner-independent indexing: offsets, member CSR and seed reachability."""
    offsets, total = {}, 0
    for t in trace.tables:
        offsets[t] = total
        total += trace.num_nodes[t]
    L = len(trace.layers)
    reach: list[dict[str, torch.Tensor]] = [{} for _ in range(L)]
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


def _amax_into(target, index, values):
    target.scatter_reduce_(0, index, values, "amax", include_self=True)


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


def _occ_name(offsets, trace, g):
    for t in trace.tables:
        if offsets[t] <= g < offsets[t] + trace.num_nodes[t]:
            return (t, g - offsets[t])
    raise IndexError(g)


