# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native GNN capture and internal transport for record removal estimates."""

from __future__ import annotations

import hashlib
import inspect
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

HETERO_SHA256 = "423e6d99df82fc0d1b70df28514093f7389f36af9e33a087c9dd6c61de28f7a1"
REPLAY_HETERO_SHA256 = "a5635fb0f06302b7a296f6ee863c33f495281f699670cc136459aed40baecafd"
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
    post: str  # see ``parse_post``
    head_post: str  # see ``parse_post``; used by every hidden head block
    dtype: torch.dtype
    require_single_thread: bool
    hetero_sha256: str = HETERO_SHA256
    deterministic: bool = False
    head_layers: int = 2  # NodePredHead.num_layers (linears in the head MLP)


ACTIVATIONS = ("relu", "leaky_relu", "elu", "gelu")
LEAKY_SLOPE = 0.01  # torch.nn.LeakyReLU default, as resolved by the Engine schema
_NORMS = {"ln": "layer_norm", "bn": "batch_norm"}


def parse_post(post):
    """``(norm, act)`` of an Engine post block ``[norm?] -> act -> Dropout``.

    ``identity`` is Dropout only; ``<act>`` has no norm; ``ln_<act>`` is node
    LayerNorm; ``bn_<act>`` is eval BatchNorm (running statistics).
    """
    if post == "identity":
        return None, None
    prefix, _, rest = post.partition("_")
    norm = _NORMS.get(prefix)
    act = rest if norm else post
    _refuse(
        act not in ACTIVATIONS,
        f"post operator {post!r} unsupported; expected identity, <act>, ln_<act> "
        f"or bn_<act> with act in {ACTIVATIONS}",
    )
    return norm, act


def post_name(norm, act):
    """Inverse of ``parse_post`` for Engine ``norm``/``act`` settings."""
    if norm is None and act is None:
        return "identity"
    prefix = {None: "", "layer_norm": "ln_", "batch_norm": "bn_"}.get(norm)
    _refuse(prefix is None, f"normalization {norm!r} unsupported")
    parse_post(f"{prefix}{act}")
    return f"{prefix}{act}"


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
    y: dict  # table -> [n_dst, d] observed activation input when norm is active
    n_dst: dict
    edges: dict  # edge type -> [2, E] long, native layer-i trimmed order
    root_w: dict
    root_b: dict
    rel_w: dict
    rel_b: dict
    ln_w: dict  # norm weight (LayerNorm or BatchNorm)
    ln_b: dict
    ln_eps: dict
    bn_mean: dict | None = None  # BatchNorm running statistics, else None
    bn_var: dict | None = None


@dataclass
class HeadLayer:
    """One hidden ``Linear -> norm -> act`` head block at captured primals."""

    w: torch.Tensor
    b: torch.Tensor
    u: torch.Tensor  # observed linear output (norm input)
    y: torch.Tensor  # observed activation input
    norm_w: torch.Tensor | None
    norm_b: torch.Tensor | None
    eps: float | None
    mean: torch.Tensor | None  # BatchNorm running statistics
    var: torch.Tensor | None


@dataclass
class HeadTrace:
    x: torch.Tensor  # seed embedding row [d]
    w1: torch.Tensor | None  # first hidden block (legacy two-linear fields)
    b1: torch.Tensor | None
    u: torch.Tensor | None  # observed first linear output (LayerNorm input)
    ln_w: torch.Tensor | None
    ln_b: torch.Tensor | None
    ln_eps: float | None
    y: torch.Tensor | None  # observed activation input when norm is active
    w2: torch.Tensor  # final linear
    b2: torch.Tensor
    hidden: list | None = None  # every hidden HeadLayer; None = legacy w1 block
    time_enc: torch.Tensor | None = None  # constant prediction-time encoding row


def _head_layers(ht):
    """Hidden head blocks; legacy traces describe one block in ``w1``..``y``."""
    if ht.hidden is not None:
        return ht.hidden
    y = ht.u if ht.y is None else ht.y
    return [HeadLayer(ht.w1, ht.b1, ht.u, y, ht.ln_w, ht.ln_b, ht.ln_eps, None, None)]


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
    seed_batch_size: int = 0  # older traces only identify the selected seed


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


def _sha(path):
    with open(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def _refuse(condition, message):
    if condition:
        raise UnsupportedArchitecture(message)


def _check_input_boundary(module, cut):
    task = getattr(module, "task_type", "binary_classification")
    _refuse(
        task != "binary_classification", f"expected binary_classification, got {task!r}"
    )
    encoder = getattr(module, "encoder", None)
    if encoder is None:
        # Prepared cuts can supply row stability and ownership independently.
        return
    from kumo_core.encoders.tensor_frame_encoder import (
        HeteroTensorFrameEncoder,
    )

    _refuse(
        type(encoder) is not HeteroTensorFrameEncoder,
        "capture requires the native row encoder or a separately verified postencoder cut",
    )
    _refuse(
        any(m.training for m in encoder.modules()),
        "the row encoder must be in eval mode",
    )
    if encoder.use_seq_id and ("seed_time" not in cut or cut["seed_time"] is not None):
        # With an explicitly absent native seed time, the rank path is inactive.
        # A compacted temporal table can re-rank surviving records. The cut
        # contains their original embeddings, but not the inputs to re-rank them.
        tables = getattr(encoder, "enc_dict", {})
        ranked = [
            t
            for t in cut.get("x_dict", {})
            if t not in tables
            or getattr(tables[t], "rel_time_encoder", None) is not None
        ]
        _refuse(
            bool(ranked),
            f"use_seq_id may re-rank surviving rows in {ranked}; "
            "capture before temporal rank encoding or use exact re-encoding",
        )


def _check_runtime(model, head, dtype, require_single_thread):
    _refuse(torch.is_autocast_enabled("cpu"), "disable CPU autocast before capture")
    hooks = torch.nn.modules.module
    _refuse(
        bool(hooks._global_forward_pre_hooks or hooks._global_forward_hooks),
        "global hooks present",
    )
    for root in (model, head):
        _refuse(
            not isinstance(root, torch.nn.Module),
            "capture requires native torch modules",
        )
        _refuse(
            any(
                t.device.type != "cpu" or (t.is_floating_point() and t.dtype != dtype)
                for values in (root.parameters(), root.buffers())
                for t in values
            ),
            f"{type(root).__name__} floating tensors must be CPU {dtype}",
        )
        for m in root.modules():
            _refuse(m.training, "every module must be in eval mode")
            _refuse(
                bool(m._forward_hooks or m._forward_pre_hooks),
                "pre-existing module hooks present",
            )
    if require_single_thread:
        _refuse(
            torch.get_num_threads() != 1,
            "capture requires torch.get_num_threads() == 1",
        )


def _engine_profile(model, head):
    from kumo_core.modeling.gnn.hetero import HeteroGNN
    from kumo_core.modeling.heads.node_prediction import NodePredHead

    _refuse(
        type(model) is not HeteroGNN, "automatic GNN capture requires native HeteroGNN"
    )
    _refuse(
        type(head) is not NodePredHead,
        "binary GNN capture requires native NodePredHead",
    )
    _refuse(
        not model.is_fully_specified or not head.is_fully_specified,
        "resolve the model and head lazy attributes before capture",
    )
    _refuse(
        not 2 <= model.channels <= 512 or model.channels % 2,
        "model channels must be even and between 2 and 512",
    )
    _refuse(not 0 <= model.num_mp_layers <= 6, "expected 0 to 6 sampled GNN hops")
    _refuse(not 0 <= model.num_pre_mp_layers <= 4, "expected 0 to 4 pre-MP layers")
    _refuse(not 1 <= head.num_layers <= 8, "expected 1 to 8 binary head layers")
    return Profile(
        name="engine-gnn",
        channels=model.channels,
        num_mp_layers=model.num_mp_layers,
        num_pre_mp_layers=model.num_pre_mp_layers,
        aggr=tuple(model.aggr),
        post=post_name(model.norm, model.act),
        head_post=post_name(head.norm, head.act),
        dtype=torch.float32,
        require_single_thread=True,
        head_layers=head.num_layers,
    )


def _check_norm(norm, kind, what):
    """Native Engine norm module for ``kind`` with the parameters the jets use."""
    from torch_geometric.nn import BatchNorm, LayerNorm

    if kind is None:
        _refuse(type(norm) is not torch.nn.Identity, f"{what}: expected no norm")
    elif kind == "layer_norm":
        _refuse(
            type(norm) is not LayerNorm or norm.mode != "node",
            f"{what}: expected node-mode PyG LayerNorm",
        )
        _refuse(
            norm.weight is None or norm.bias is None,
            f"{what}: LayerNorm must be affine",
        )
    else:
        bn = getattr(norm, "module", None)
        _refuse(
            type(norm) is not BatchNorm or type(bn) is not torch.nn.BatchNorm1d,
            f"{what}: expected PyG BatchNorm over BatchNorm1d",
        )
        _refuse(
            not bn.track_running_stats
            or bn.running_mean is None
            or bn.running_var is None,
            f"{what}: eval BatchNorm needs running statistics",
        )
        _refuse(
            bn.weight is None or bn.bias is None, f"{what}: BatchNorm must be affine"
        )


def _check_act(act, kind, what):
    """Exact activation module resolved by the Engine schema for ``kind``."""
    expected = {
        "relu": (torch.nn.ReLU, {}),
        "leaky_relu": (torch.nn.LeakyReLU, {"negative_slope": LEAKY_SLOPE}),
        "elu": (torch.nn.ELU, {"alpha": 1.0}),
        "gelu": (torch.nn.GELU, {"approximate": "none"}),
    }[kind]
    _refuse(
        type(act) is not expected[0]
        or getattr(act, "inplace", False)
        or any(getattr(act, k, None) != v for k, v in expected[1].items()),
        f"{what}: expected {expected[0].__name__}({expected[1]}), got {act!r}",
    )


def _norm_params(norm, kind):
    """``(weight, bias, eps, running_mean, running_var)`` of a checked norm."""
    if kind is None:
        return None, None, None, None, None
    m = norm.module if kind == "batch_norm" else norm
    bn = kind == "batch_norm"
    return (
        m.weight.detach().clone(),
        m.bias.detach().clone(),
        float(m.eps),
        m.running_mean.detach().clone() if bn else None,
        m.running_var.detach().clone() if bn else None,
    )


def _apply_norm(x, kind, weight, bias, eps, mean, var):
    """Eval-mode Engine norm; used only to verify captured primals bitwise."""
    if kind is None:
        return x
    if kind == "layer_norm":
        return F.layer_norm(x, (x.size(-1),), weight, bias, eps)
    return F.batch_norm(x, mean, var, weight, bias, False, 0.0, eps)


def _apply_act(y, act):
    if act is None:
        return y
    if act == "leaky_relu":
        return F.leaky_relu(y, LEAKY_SLOPE)
    return {"relu": F.relu, "elu": F.elu, "gelu": F.gelu}[act](y)


def _check_post(layers, profile, what):
    """Engine post block ``[norm?] -> act -> Dropout`` matching ``profile.post``."""
    kinds = [type(m).__name__ for m in layers]
    norm, act = parse_post(profile.post)
    n = (norm is not None) + (act is not None)
    _refuse(
        len(layers) != n + 1 or type(layers[-1]) is not torch.nn.Dropout,
        f"{what}: post {profile.post!r} expects {n} operator(s) then Dropout; "
        f"got {kinds} (act_first=True is not supported)",
    )
    if norm is not None:
        _check_norm(layers[0], norm, what)
    if act is not None:
        _check_act(layers[n - 1], act, what)


def _check_model(model, profile):
    from kumo_core.modeling.gnn.hetero import (
        ForeignKeyToPrimaryKeyConv,
        HeteroGNN,
        HeteroLinear,
        PrimaryKeyToForeignKeyConv,
    )
    from torch_geometric.nn import MultiAggregation

    _refuse(type(model) is not HeteroGNN, "requires native HeteroGNN")
    supported_sources = {profile.hetero_sha256}
    if profile.hetero_sha256 == HETERO_SHA256:
        supported_sources.add(REPLAY_HETERO_SHA256)
    _refuse(
        _sha(inspect.getfile(HeteroGNN)) not in supported_sources,
        "HeteroGNN source hash differs",
    )
    norm, act = parse_post(profile.post)
    expect = dict(
        channels=profile.channels,
        num_mp_layers=profile.num_mp_layers,
        num_pre_mp_layers=profile.num_pre_mp_layers,
        act=act,
        act_first=False,
        norm=norm,
        bias=True,
        learn_skip=True,
        deterministic=profile.deterministic,
    )
    for key, value in expect.items():
        _refuse(
            getattr(model, key) != value,
            f"HeteroGNN.{key}={getattr(model, key)!r}, profile needs {value!r}",
        )
    _check_reducers(profile.aggr)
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
                    kinds != [REDUCERS[k] for k in profile.aggr],
                    f"{edge}: aggregators {kinds}",
                )
                _refuse(
                    aggr.fused_aggr is None,
                    f"{edge}: expected PyG's fused reducer path",
                )
                _check_fused_blocks(aggr, profile.aggr, edge)
            _refuse(conv.lin.bias is None, "relation projections must have biases")


def _check_head(head, profile):
    _check_binary_head(head, profile.head_post, profile.head_layers)
    _refuse(
        profile in (GELU_PROFILE, ELU_PROFILE) and head.prediction_time_encodings,
        "the historical profile has no prediction-time encoding; pass profile=None and seed_time",
    )


def _check_binary_head(head, post, depth):
    """Binary NodePredHead: optional time encoding, then a plain-last MLP."""
    from kumo_core.modeling.heads.node_prediction import NodePredHead
    from kumo_core.modeling.heads.prediction_time import PredictionTimeEncoder
    from torch_geometric.nn import MLP
    from torch_geometric.nn import Linear as PygLinear

    _refuse(type(head) is not NodePredHead, "requires native NodePredHead")
    _refuse(
        (head.pred_time_encoder is not None) != bool(head.prediction_time_encodings)
        or (
            head.pred_time_encoder is not None
            and type(head.pred_time_encoder) is not PredictionTimeEncoder
        ),
        "prediction-time encoder does not match prediction_time_encodings",
    )
    _refuse(
        list(head.param_keys or []) != [] or head.out_channels != 1,
        "requires one binary raw output",
    )
    mlp = head.mlp
    _refuse(
        type(mlp) is not MLP or mlp.act_first or not mlp.plain_last,
        "requires plain-last MLP with act_first=False",
    )
    k = depth
    _refuse(
        len(mlp.lins) != k or len(mlp.norms) != k - 1,
        f"head has {len(mlp.lins)} linears, profile needs {k}",
    )
    _refuse(
        any(type(lin) is not PygLinear or lin.bias is None for lin in mlp.lins),
        "head linears must be PyG Linear with biases",
    )
    norm, act = parse_post(post)
    for i, layer in enumerate(mlp.norms):
        _check_norm(layer, norm, f"head.mlp.norms.{i}")
    if k > 1:
        if act is None:
            _refuse(mlp.act is not None, "identity head expected")
        else:
            _check_act(mlp.act, act, "head.mlp.act")


@torch.no_grad()
def _capture_head(head, seed_x, seed_time, row, head_post):
    """Score the original seed batch and retain the selected row at each hidden layer."""
    mlp = head.mlp
    kind, _ = parse_post(head_post)
    timed = head.pred_time_encoder is not None
    _refuse(
        timed
        and (
            not isinstance(seed_time, torch.Tensor)
            or seed_time.ndim != 1
            or len(seed_time) != len(seed_x)
            or seed_time.device.type != "cpu"
            or seed_time.dtype != torch.long
        ),
        "cut lacks seed_time for the prediction-time encoding; pass per-seed CPU int64 times",
    )
    hr = {}
    handles = []

    def save(key, tensor):
        _refuse(key in hr, f"head invoked {key} more than once")
        hr[key] = tensor.detach().clone()

    try:
        handles.append(
            mlp.register_forward_pre_hook(lambda m, args: save("xin", args[0]))
        )
        for k in range(len(mlp.lins) - 1):
            handles.append(
                mlp.lins[k].register_forward_hook(
                    lambda m, args, out, k=k: save(f"u{k}", out)
                )
            )
            if kind is not None:
                handles.append(
                    mlp.norms[k].register_forward_hook(
                        lambda m, args, out, k=k: save(f"y{k}", out)
                    )
                )
        raw_t = head(seed_x, seed_time) if timed else head(seed_x)
    finally:
        for handle in handles:
            handle.remove()
    _refuse(
        raw_t.shape != (len(seed_x), 1) or not bool(torch.isfinite(raw_t).all()),
        "expected one finite raw binary logit per seed",
    )
    # The MLP input is [seed embedding, prediction-time encoding]; the encoding
    # depends only on the seed's time, so it is a constant of every removal.
    xin, d = hr["xin"], seed_x.size(1)
    _refuse(
        xin.dim() != 2
        or xin.size(0) != len(seed_x)
        or (xin.size(1) > d) != (head.pred_time_encoder is not None)
        or not torch.equal(xin[:, :d], seed_x),
        "head MLP input is not the seed embedding followed by the time encoding",
    )
    kind, act = parse_post(head_post)
    hidden, a, same = [], xin, True
    for k in range(len(mlp.lins) - 1):
        lin, u = mlp.lins[k], hr[f"u{k}"]
        p = _norm_params(mlp.norms[k], kind)
        y = u if kind is None else hr[f"y{k}"]
        same &= torch.equal(F.linear(a, lin.weight, lin.bias), u)
        same &= torch.equal(_apply_norm(u, kind, *p), y)
        a = _apply_act(y, act)
        w = lin.weight.detach().clone()
        hidden.append(
            HeadLayer(w, lin.bias.detach().clone(), u[row].clone(), y[row].clone(), *p)
        )
    final = mlp.lins[-1]
    same &= torch.equal(F.linear(a, final.weight, final.bias), raw_t)
    first = hidden[0] if hidden else HeadLayer(*([None] * 9))
    ht = HeadTrace(
        x=seed_x[row].detach().clone(),
        w1=first.w,
        b1=first.b,
        u=first.u,
        ln_w=first.norm_w,
        ln_b=first.norm_b,
        ln_eps=first.eps,
        y=first.y if kind is not None else None,
        w2=final.weight.detach().clone(),
        b2=final.bias.detach().clone(),
        hidden=hidden,
        time_enc=xin[row, d:].clone() if xin.size(1) > d else None,
    )
    _refuse(
        not same,
        "captured head primals do not reproduce the raw output",
    )
    return ht, raw_t[row : row + 1]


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
    for t, size in sizes.items():
        _refuse(
            t not in nodes
            or len(cut["num_sampled_nodes_dict"][t]) == 0
            or len(nodes[t]) > num_layers + 1
            or min(nodes[t]) < 0
            or sum(nodes[t]) != size,
            f"{t}: invalid per-hop node counts",
        )
    for edge, index in edges.items():
        _refuse(
            index.device.type != "cpu"
            or index.dtype != torch.long
            or index.ndim != 2
            or index.size(0) != 2,
            f"{edge}: expected CPU int64 edge index with shape [2, E]",
        )
        _refuse(
            edge not in counts
            or len(counts[edge]) > num_layers
            or any(n < 0 for n in counts[edge])
            or sum(counts[edge]) != index.size(1),
            f"{edge}: invalid per-hop edge counts",
        )
    out = []
    for i in range(num_layers):
        dst = {k: n - nodes[k][-(i + 1)] for k, n in sizes.items()}
        if i > 0:
            edges = {k: e[:, : e.size(1) - counts[k][-i]] for k, e in edges.items()}
        for (s, rel, t), index in edges.items():
            _refuse(s not in sizes or t not in dst, f"{rel}: unknown endpoint table")
            if index.numel():
                _refuse(
                    index.min() < 0
                    or index[0].max() >= sizes[s]
                    or index[1].max() >= dst[t],
                    f"layer {i} {(s, rel, t)}: edge endpoint outside sampled prefix",
                )
        out.append((dst, edges))
        sizes = dst
    return out


REDUCERS = {
    "sum": "SumAggregation",
    "mean": "MeanAggregation",
    "min": "MinAggregation",
    "max": "MaxAggregation",
    "std": "StdAggregation",
    "var": "VarAggregation",
}
STD_CLAMP = (
    1e-5  # PyG StdAggregation: sqrt(clamp(var, 1e-5)), zero at or below sqrt(1e-5)
)


def _check_reducers(aggr):
    _refuse(not aggr, "aggregation must list at least one reducer")
    aggr = [str(k) for k in aggr]
    unknown = [k for k in aggr if k not in REDUCERS]
    _refuse(bool(unknown), f"reducers {unknown} unsupported; expected {list(REDUCERS)}")
    for kind, owner in (("mean", "sum"), ("std", "var")):
        _refuse(
            aggr.count(kind) > 1 and owner in aggr,
            f"repeated {kind!r} with {owner!r}: PyG's FusedAggregation fills only the "
            f"last {kind!r} slot and its forward fails on the earlier ones; list "
            f"{kind!r} once",
        )


NORMALIZED = {"mean": "sum", "var": "pow_sum", "std": "pow_sum"}


def effective_reducers(aggr):
    """Blocks that PyG's FusedAggregation emits for the declared reducer list.

    Only the last copy of mean, var and std is normalized: an earlier mean emits
    the raw sum and an earlier var or std the raw sum of squares (``pow_sum``).
    """
    aggr = [str(k) for k in aggr]
    last = {k: i for i, k in enumerate(aggr)}
    return tuple(
        NORMALIZED[k] if k in NORMALIZED and last[k] != i else k
        for i, k in enumerate(aggr)
    )


def _check_fused_blocks(aggr, declared, edge):
    """Native reducer blocks on a small distinguishing input must match ``effective_reducers``.

    Groups of two and three members, an empty group and a singleton separate
    sum, mean, sum of squares, var, std (active and floored), min and max, and
    their order.
    """
    x = torch.tensor(
        [[1.0, -2.0], [3.0, 0.5], [-0.5, 4.0], [2.0, 2.5], [0.25, -1.0], [1.5, 0.75]],
        dtype=F64,
    )
    index = torch.tensor([0, 0, 1, 1, 1, 3])
    with torch.no_grad():
        out = aggr(x, index, dim_size=4)
    ours = torch.cat(
        [_aggregate(k, x, index, 4) for k in effective_reducers(declared)], 1
    )
    _refuse(
        out.shape != ours.shape
        or not torch.allclose(out, ours, rtol=1e-12, atol=1e-12),
        f"{edge}: the installed PyG fused reducers do not produce the blocks "
        f"{list(effective_reducers(declared))} for {list(declared)}",
    )


def reducer_diag_keys(aggr):
    """Per-owner integer diagnostics that the reducers in ``aggr`` add to C1."""
    keys = ()
    if "min" in aggr:
        keys += ("min_value_changes", "min_tied_winner_removed_same_value")
    if "std" in aggr:
        keys += ("std_threshold_near", "std_branch_native_float64_disagree")
    return keys


def _seg_var(values, index, size, weight=None):
    """PyG fused variance ``E[x^2] - mean^2`` per segment in ``values.dtype``.

    ``weight`` (bool) keeps members; dropped members add exact zeros, so the
    accumulation order matches native scatter-add over the retained edges.
    Returns ``(var, count, mean)``; empty segments give zero.
    """
    if weight is None:
        ones = torch.ones(values.size(0), dtype=values.dtype)
    else:
        ones = weight.to(values.dtype)
        values = values * ones.unsqueeze(1)
    count = torch.zeros(size, dtype=values.dtype).index_add_(0, index, ones)
    count = count.clamp(min=1).unsqueeze(1)
    mean = _seg(values, index, size, "sum") / count
    return _seg(values * values, index, size, "sum") / count - mean * mean, count, mean


def _std_keep(var):
    """Native StdAggregation support mask, evaluated in ``var.dtype``."""
    return ~(var.clamp(min=STD_CLAMP).sqrt() <= math.sqrt(STD_CLAMP))


def _std(var64, keep):
    return torch.where(keep, var64.clamp(min=0).sqrt(), torch.zeros_like(var64))


def _aggregate(kind, values, dst, n_dst):
    """Native-convention reducer in float64; empty groups are zero.

    ``std`` decides its clamp branch in the dtype of ``values`` (pass native primals).
    """
    native, values = values, values.to(F64)
    d = values.size(1)
    out = torch.zeros(n_dst, d, dtype=F64)
    if values.size(0) == 0:
        return out
    if kind in ("sum", "mean", "gather", "pow_sum"):
        out.index_add_(0, dst, values * values if kind == "pow_sum" else values)
        if kind == "mean":
            count = torch.zeros(n_dst, dtype=F64).index_add_(
                0, dst, torch.ones(len(dst), dtype=F64)
            )
            out = out / count.clamp(min=1).unsqueeze(1)
        return out
    if kind in ("var", "std"):
        var = _seg_var(values, dst, n_dst)[0]
        if kind == "var":
            return var
        return _std(var, _std_keep(_seg_var(native, dst, n_dst)[0]))
    if kind not in ("max", "min"):
        raise UnsupportedArchitecture(f"reducer {kind!r} unsupported")
    reduce, fill = ("amax", -math.inf) if kind == "max" else ("amin", math.inf)
    full = torch.full((n_dst, d), fill, dtype=F64)
    full.scatter_reduce_(
        0, dst.unsqueeze(1).expand(-1, d), values, reduce, include_self=True
    )
    return torch.where(torch.isinf(full), torch.zeros_like(full), full)







def _spread(kind, hv, hn, pk, K, alive_s, alive_t, sk, tu, tv=None, *, _cache=None):
    """Native var/std shock and transported jets with native std-floor masks."""
    cache = {} if _cache is None else _cache

    def variance(role, values, mask):
        key = (role, id(mask))
        if key not in cache:
            cache[key] = _seg_var(values, pk, K, mask)
        return cache[key]
    masks = (None, alive_s, alive_t)
    var64 = [v.view_as(v) for v in (variance('float64', hv, m)[0] for m in masks)]
    if kind == 'std':
        var_n = [variance('native', hn, m)[0] for m in masks]
    _, c_t, m_t = variance('float64', hv, alive_t)
    w = alive_t.unsqueeze(1).to(F64)
    cent = (hv - m_t[pk]) * w
    u = 2.0 * _seg(cent * tu, pk, K, 'sum') / c_t
    a = (tu - (_seg(tu * w, pk, K, 'sum') / c_t)[pk]) * w
    spread = _seg(a * a, pk, K, 'sum') / c_t
    v = None
    if tv is not None:
        v = 2.0 * _seg(cent * tv, pk, K, 'sum') / c_t - spread
    if kind == 'std':
        shocked = sk > 0
        moving = _seg((tu != 0).to(F64) * w, pk, K, 'sum') > 0
        if tv is not None:
            moving |= _seg((tv != 0).to(F64) * w, pk, K, 'sum') > 0
        keep = [_std_keep(x) for x in var_n]
        off = [(x > STD_CLAMP) != k for x, k in zip(var64, keep)]
        second = v if v is not None else -spread
    if kind == 'var':
        blk64 = var64
    else:
        blk64 = [_std(x, k) for x, k in zip(var64, keep)]
    dA = (blk64[0] - blk64[1]) * sk
    if kind == 'var':
        return (dA, u, v, None, None)
    std_t = blk64[2]
    safe = torch.where(keep[2], std_t, torch.ones_like(std_t))
    zero = torch.zeros_like(u)
    u_std = torch.where(keep[2], u / (2.0 * safe), zero)
    if v is not None:
        v = torch.where(keep[2], v / (2.0 * safe) + u * u / (8.0 * safe ** 3), zero)
    end = var64[2] - u - second
    near = [(x - STD_CLAMP).abs() <= 0.01 * STD_CLAMP for x in var64]
    near = (near[0] | near[1]) & shocked | near[2] | moving & ((end > STD_CLAMP) != keep[2])
    off = (off[0] | off[1]) & shocked | off[2]
    return (dA, u_std, v, near, off)


def capture_original(module, cut, *, table=None, row=0, profile=None):
    """Capture one native forward using an inferred or explicit GNN profile."""
    model, head = module.model, module.head
    table = module.entity_table_name if table is None else table
    if profile is None:
        profile = _engine_profile(model, head)
    _check_input_boundary(module, cut)
    _check_runtime(model, head, profile.dtype, profile.require_single_thread)
    _check_model(model, profile)
    _check_head(head, profile)
    for key in (
        "x_dict",
        "edge_index_dict",
        "num_sampled_nodes_dict",
        "num_sampled_edges_dict",
    ):
        _refuse(cut.get(key) is None, f"cut lacks {key}; trimming counts are required")
    x_dict = cut["x_dict"]
    _refuse(
        any(v.ndim != 2 or v.size(1) != profile.channels for v in x_dict.values()),
        "expected one [rows, model.channels] embedding tensor per table",
    )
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
    L = model.num_mp_layers
    expected = _trimmed(cut, L)
    seed_prefix = cut["num_sampled_nodes_dict"][table][0]
    batch_size = cut.get("batch_size", seed_prefix)
    _refuse(
        not 0 <= row < batch_size <= seed_prefix,
        "seed row outside the retained seed prefix",
    )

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
            if parse_post(profile.post)[0] is not None:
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
        with torch.no_grad():
            out = model(
                dict(x_dict),
                dict(cut["edge_index_dict"]),
                {k: list(v) for k, v in cut["num_sampled_nodes_dict"].items()},
                {k: list(v) for k, v in cut["num_sampled_edges_dict"].items()},
            )
            seed_x = out[table][:batch_size]
            ht, raw_t = _capture_head(
                head, seed_x, cut.get("seed_time"), row, profile.head_post
            )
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
        },
        f"unexpected native call counts {dict(calls)}",
    )
    _refuse(raw_t.shape != (1, 1), "head did not return one raw output")
    raw = float(raw_t.item())
    _refuse(not math.isfinite(raw), "captured binary head returned a non-finite logit")

    h_prev = (
        rec["h0"]
        if model.num_pre_mp_layers
        else {k: v.detach().clone() for k, v in x_dict.items()}
    )
    layers, checks = [], {
        "z_reconstruction_max_rel": [],
        "ln_gelu_bitwise": True,
        "dtype": str(raw_t.dtype),
        "device": str(raw_t.device),
        "eval": True,
        "threads": torch.get_num_threads(),
    }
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
            y=(
                None
                if profile.post == "identity"
                else (
                    rec.get(f"y{i}")
                    if parse_post(profile.post)[0] is not None
                    else dict(z)
                )
            ),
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
        if profile.post != "identity":
            kind, act = parse_post(profile.post)
            if kind == "batch_norm":
                lt.bn_mean, lt.bn_var = {}, {}
            for k in z:
                p = _norm_params(post.layer_dict[k][0], kind)
                if kind is not None:
                    lt.ln_w[k], lt.ln_b[k], lt.ln_eps[k] = p[:3]
                if kind == "batch_norm":
                    lt.bn_mean[k], lt.bn_var[k] = p[3:]
                same = torch.equal(
                    _apply_norm(z[k], kind, *p), lt.y[k]
                ) and torch.equal(_apply_act(lt.y[k], act), h_next[k])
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
        max(checks["z_reconstruction_max_rel"], default=0.0) > tol,
        f"reducer semantics mismatch: {checks}",
    )

    _refuse(not torch.equal(ht.x, h_prev[table][row]), "head input is not the seed row")
    checks["head_bitwise"] = True
    trace = Trace(
        profile=profile.name,
        seed_batch_size=batch_size,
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
        calls={"model": calls["model"], "head": 1},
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
            vals = lt.h[s][src]
            if e in gather:
                a = _aggregate("gather", vals, dst, lt.n_dst[t])
            else:
                a = torch.cat(
                    [
                        _aggregate(k, vals, dst, lt.n_dst[t])
                        for k in effective_reducers(aggr)
                    ],
                    1,
                )
            rec = rec + a @ lt.rel_w[e].to(F64).T + lt.rel_b[e].to(F64)
        if z.numel():
            scale = 1.0 + float(z.abs().max())
            worst = max(worst, float((rec - z.to(F64)).abs().max()) / scale)
    return worst


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def _act_derivs(y, yu, yv, act):
    """``(g'(y), g''(y))`` on the side the removal moves the activation input.

    With y(1-s) = y - s*yu - s^2*yv, a kink at y == 0 is left on its negative
    side when (yu, yv) is lexicographically positive; ``yv=None`` decides on
    yu alone (first order, where yu == 0 contributes zero on either side).
    """
    if act is None:
        return torch.ones_like(y), torch.zeros_like(y)
    toward_neg = yu > 0
    if yv is not None:
        toward_neg = toward_neg | ((yu == 0) & (yv > 0))
    neg = (y < 0) | ((y == 0) & toward_neg)
    if act == "gelu":
        phi = torch.exp(-0.5 * y * y) / math.sqrt(2.0 * math.pi)
        gprime = 0.5 * (1.0 + torch.erf(y / math.sqrt(2.0))) + y * torch.exp(
            -0.5 * y * y
        ) / math.sqrt(2.0 * math.pi)
        return gprime, phi * (2.0 - y * y)
    if act == "elu":  # alpha = 1: C1 at zero, second derivative jumps 1 -> 0
        gprime = torch.where(y > 0, torch.ones_like(y), torch.exp(y))
        return gprime, torch.where(neg, torch.exp(y), torch.zeros_like(y))
    slope = 0.0 if act == "relu" else LEAKY_SLOPE
    gprime = torch.where(neg, torch.full_like(y, slope), torch.ones_like(y))
    return gprime, torch.zeros_like(y)


def _ln_gelu_jvp(dz, z, y, gamma, eps, post, var=None):
    """J_act(y) J_norm(z) dz at observed primals for any ``parse_post`` block.

    Also returns rms(centered dz)/sigma for LayerNorm (zero otherwise).  The
    eval BatchNorm Jacobian is diag(gamma / sqrt(running_var + eps)).
    """
    if post == "identity":
        return dz, torch.zeros(dz.size(0), dtype=F64)
    kind, act = parse_post(post)
    ratio = torch.zeros(dz.size(0), dtype=F64)
    if kind == "layer_norm":
        z = z.to(F64)
        xc = z - z.mean(-1, keepdim=True)
        sigma = torch.sqrt((xc * xc).mean(-1, keepdim=True) + eps)
        xhat = xc / sigma
        dzc = dz - dz.mean(-1, keepdim=True)
        dxhat = (dzc - xhat * (xhat * dzc).mean(-1, keepdim=True)) / sigma
        ratio = torch.sqrt((dzc * dzc).mean(-1)) / sigma.squeeze(-1)
        scale, base = gamma.to(F64), dxhat
    elif kind == "batch_norm":
        scale, base = gamma.to(F64) / torch.sqrt(var.to(F64) + eps), dz
    else:
        scale, base = None, dz
    yu = base if scale is None else scale * base
    gprime, _ = _act_derivs(y.to(F64), yu, None, act)
    return (gprime * dz if scale is None else gprime * scale * base), ratio


def _plan(trace):
    """Owner-independent indexing: offsets, member CSR and seed reachability."""
    offsets, total = {}, 0
    for t in trace.tables:
        offsets[t] = total
        total += trace.num_nodes[t]
    L = len(trace.layers)
    if L == 0:
        # With no message passing, a surviving seed is independent of other rows.
        return offsets, total, [], []
    reach = [{} for _ in range(L)]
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
            kinds = (
                ("gather",) if edge in trace.gather else effective_reducers(trace.aggr)
            )
            spread_cache = {}
            for kind in kinds:
                if kind in ("sum", "gather"):
                    T = _seg(dv * alive_t.unsqueeze(1), pk, K, "sum")
                    dA = _seg(hv * rem_m.unsqueeze(1), pk, K, "sum") * sk
                elif kind == "pow_sum":
                    T = 2.0 * _seg(hv * dv * alive_t.unsqueeze(1), pk, K, "sum")
                    dA = _seg(hv * hv * rem_m.unsqueeze(1), pk, K, "sum") * sk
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
                elif kind in ("var", "std"):
                    dA, T, _, near, off = _spread(
                        kind, hv, lt.h[s][pu], pk, K, alive_s, alive_t, sk, dv,
                        _cache=spread_cache,
                    )
                    if diag is not None and near is not None:
                        for key, mask in (
                            ("std_threshold_near", near),
                            ("std_branch_native_float64_disagree", off),
                        ):
                            if key in diag:
                                diag[key].index_add_(0, kb, mask.sum(1))
                elif kind in ("max", "min"):
                    # min(h) = -max(-h): mirror the max rules exactly by negation.
                    hs, ds = (hv, dv) if kind == "max" else (-hv, -dv)
                    neg = torch.tensor(-math.inf, dtype=F64)
                    g_all = _seg(hs, pk, K, "amax")
                    g_alive = _seg(
                        torch.where(alive_s.unsqueeze(1), hs, neg), pk, K, "amax"
                    )
                    g_alive0 = torch.where(
                        torch.isinf(g_alive), torch.zeros_like(g_alive), g_alive
                    )
                    dA = (g_all - g_alive0) * sk
                    g_t = g_alive if membership == "retained" else g_all
                    win = alive_t.unsqueeze(1) & (hs == g_t[pk])
                    if tie == "min":
                        T = _seg(
                            torch.where(win, ds, torch.tensor(math.inf, dtype=F64)),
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
                            T[r, c] = ds[firstpos[r, c].long(), c]
                    if diag is not None:
                        _max_diag(
                            diag,
                            kb,
                            pk,
                            pb,
                            pe,
                            pu,
                            K,
                            hs,
                            g_all,
                            g_alive,
                            win,
                            rem_m,
                            shock,
                            owner_of,
                            offsets[s],
                            kind,
                        )
                    if kind == "min":
                        T, dA = -T, -dA
                else:
                    raise UnsupportedArchitecture(f"reducer {kind!r} unsupported")
                blocks.append(T + dA)
                shocks.append(dA)
            w = lt.rel_w[edge].to(F64)
            contrib[t].append((kb, kv, torch.cat(blocks, 1) @ w.T))
            if diag is not None and shock.any():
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
            var = (lt.bn_var or {}).get(t)
            dh, ratio = _ln_gelu_jvp(
                dz, lt.z[t][kv], y, gamma, lt.ln_eps.get(t), trace.post, var=var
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
                        sdz,
                        lt.z[t][sc % n_t],
                        sy,
                        gamma,
                        lt.ln_eps.get(t),
                        trace.post,
                        var=var,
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
        dg = val
        for hl in _head_layers(ht):
            du = dg @ _tangent_weight(hl.w, dg.size(1)).T
            if trace.head_post == "identity":
                dg = du
                continue
            dg, ratio = _ln_gelu_jvp(
                du,
                hl.u.unsqueeze(0).expand(len(b), -1),
                hl.y.unsqueeze(0).expand(len(b), -1),
                hl.norm_w,
                hl.eps,
                trace.head_post,
                var=hl.var,
            )
            if diag is not None:
                diag["head_ln_ratio"][b] = torch.maximum(
                    diag["head_ln_ratio"][b], ratio
                )
        scores[b] = (dg @ _tangent_weight(ht.w2, dg.size(1)).T).squeeze(1)
    return scores


def _tangent_weight(w, width):
    """Columns of a head linear fed by the GNN tangent.

    Prediction-time encoding columns follow the embedding and carry no tangent:
    removing a record never changes the seed's prediction time.
    """
    w = w.to(F64)
    return w if w.size(1) == width else w[:, :width]


def _amax_into(target, index, values):
    target.scatter_reduce_(0, index, values, "amax", include_self=True)


def _max_diag(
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
    off,
    kind="max",
):
    """Tie, winner-change and distinct-physical-record tie counts on touched keys.

    ``hv`` is negated for ``kind='min'``; tie counts cover both extrema reducers,
    while value-change counts use the reducer's own keys when present.
    """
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
    if f"{kind}_value_changes" in diag:
        diag[f"{kind}_value_changes"].index_add_(0, kb, dropped.sum(1))
        diag[f"{kind}_tied_winner_removed_same_value"].index_add_(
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


def _protected_occurrences(trace, supplied):
    protected = {(t, int(i)) for t, i in supplied if t in trace.num_nodes}
    # Removing any query seed changes the native scoring batch and may make
    # the packer promote another occurrence into its seed prefix.
    protected.update((trace.seed[0], i) for i in range(trace.seed_batch_size))
    protected.add(trace.seed)
    return protected





def _first_order(
    trace, owner_occurrences, protected_occurrences=(), *,
    batch_size=64, complete=True, _diagnostics=True, _prepared_plan=None,
):
    """Validate ownership and propagate the finite path's first-order transport."""
    plan = _plan(trace) if _prepared_plan is None else _prepared_plan
    offsets, total = plan[0], plan[1]
    owners = list(owner_occurrences)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    protected = _protected_occurrences(trace, protected_occurrences)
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
    # Each unlisted or protected occurrence counts as its own physical record in tie diagnostics.
    owner_of_tie = owner_of.clone()
    owner_of_tie[unlisted] = len(owners) + torch.arange(len(unlisted))
    n = len(owners)
    scores = np.zeros(n)
    integer_keys = (*DIAG_INT, *reducer_diag_keys(trace.aggr))
    diagnostics = {k: torch.zeros(n, dtype=torch.long) for k in integer_keys}
    diagnostics.update({k: torch.zeros(n, dtype=F64) for k in DIAG_FLOAT})
    if _diagnostics:
        diagnostics["occurrences"] = torch.tensor([len(o) for o in occ], dtype=torch.long)
        diagnostics["removed_destination_rows"] = torch.zeros(n, dtype=torch.long)
    for lo in range(0, n, batch_size):
        hi = min(n, lo + batch_size)
        removed = torch.zeros(hi - lo, total, dtype=torch.bool)
        for k in range(lo, hi):
            removed[k - lo, occ[k]] = True
        diag = ({k: torch.zeros(hi-lo, dtype=diagnostics[k].dtype)
                 for k in (*integer_keys, *DIAG_FLOAT)} if _diagnostics else None)
        values = _propagate(trace, plan, removed, owner_of_tie, "retained", "min", diag)
        scores[lo:hi] = values.numpy()
        if diag is not None:
            for k in (*integer_keys, *DIAG_FLOAT):
                diagnostics[k][lo:hi] = diag[k]
            for k in range(lo, hi):
                diagnostics["removed_destination_rows"][k] = _removed_destinations(trace, plan, occ[k])
    if not np.isfinite(scores).all():
        raise FloatingPointError("nonfinite first-order removal transport")
    return Explanation(
        owners=owners, scores={"first_order": scores},
        diagnostics={k: v.numpy() for k, v in diagnostics.items()} if _diagnostics else {},
        summary={"owners": n, "all_finite": True},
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
