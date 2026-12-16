# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native synthetic graph capture and first-order transport controls."""

import dataclasses
from types import SimpleNamespace

import torch
from kumo_core.explain import removal_estimator_capture as nl
from kumo_core.modeling.gnn.hetero import HeteroGNN
from kumo_core.modeling.heads.node_prediction import NodePredHead

if not __debug__:
    raise RuntimeError("tests require assertions")

F64 = torch.float64
META = (
    ["a", "b", "c"],
    [
        ("b", "a_id", "a"),
        ("a", "rev_a_id", "b"),
        ("c", "a_id", "a"),
        ("a", "rev_a_id", "c"),
        ("c", "b_id", "b"),
        ("b", "rev_b_id", "c"),
    ],
)


def profile(width, aggr, post, dtype, name="SYNTHETIC"):
    return dataclasses.replace(
        nl.GELU_PROFILE,
        name=name,
        channels=width,
        aggr=tuple(aggr),
        post=post,
        head_post=post,
        dtype=dtype,
        require_single_thread=False,
    )


def make_module(width, aggr, post, dtype, seed, meta=META):
    torch.manual_seed(seed)
    norm, act = nl.parse_post(post)
    model = HeteroGNN(
        width,
        3,
        metadata=meta,
        num_pre_mp_layers=1,
        aggr=list(aggr),
        act=act,
        norm=norm,
        dropout=0.3,
    )
    head = NodePredHead(
        in_channels=width,
        out_channels=1,
        num_layers=2,
        act=act,
        norm=norm,
        param_keys=[],
    )
    with torch.no_grad():
        for m in list(model.modules()) + list(head.modules()):
            if type(m).__name__ == "LayerNorm":
                m.weight.copy_(1 + 0.3 * torch.randn_like(m.weight))
                m.bias.copy_(0.3 * torch.randn_like(m.bias))
            if type(m).__name__ == "Linear" and m.bias is not None:
                m.bias.copy_(0.2 * torch.randn_like(m.bias))
    model, head = model.to(dtype).eval(), head.to(dtype).eval()
    return SimpleNamespace(model=model, head=head, entity_table_name="a")


def random_sample(width, dtype, seed, pools=(4, 5), unique=False):
    """A sampled-tree cut mirroring native hop/block ordering, with duplicate owners.

    Child at hop h sampled from its parent: child->parent message in block h,
    parent->child reverse message in block h+1 (dropped beyond 3).  Hop-3 b
    records are FK parents of hop-2 c records (message is a rev gather).
    """
    g = torch.Generator().manual_seed(seed)
    feats = {
        t: torch.randn(n, width, generator=g, dtype=F64)
        for t, n in (("a", 4), ("b", pools[0]), ("c", pools[1]))
    }
    nodes = {t: [] for t in "abc"}  # (pk, hop)
    edges = {e: [] for e in META[1]}

    def add(t, pk, hop):
        nodes[t].append((pk, hop))
        return len(nodes[t]) - 1

    def link(child_t, child, parent_t, parent, hop, fk_rel, rev_rel):
        edges[(child_t, fk_rel, parent_t)].append((child, parent, hop))
        if hop + 1 <= 3:
            edges[(parent_t, rev_rel, child_t)].append((parent, child, hop + 1))

    seed_i = add("a", 0, 0)
    frontier = [("a", seed_i)]
    for hop in (1, 2):
        new = []
        for pt, p in frontier:
            options = {"a": ("b", "c"), "b": ("c",), "c": ()}[pt]
            for ct in options:
                for _ in range(int(torch.randint(0, 4, (1,), generator=g))):
                    pk = int(
                        torch.randint(
                            0, pools[0] if ct == "b" else pools[1], (1,), generator=g
                        )
                    )
                    c = add(ct, pk, hop)
                    link(ct, c, pt, p, hop, f"{pt}_id", f"rev_{pt}_id")
                    new.append((ct, c))
        frontier = new
    for (
        t,
        c,
    ) in frontier:  # hop-3 FK parents (non-seed a records) of hop-2 c records: gathers
        if t == "c" and float(torch.rand(1, generator=g)) < 0.7:
            pk = int(torch.randint(1, 4, (1,), generator=g))
            a = add("a", pk, 3)
            edges[("a", "rev_a_id", "c")].append((a, c, 3))
    # nodes must be hop-ordered inside each table: reorder and remap
    order = {t: sorted(range(len(v)), key=lambda i: v[i][1]) for t, v in nodes.items()}
    rank = {t: {old: new for new, old in enumerate(o)} for t, o in order.items()}
    x, nsn, owners = {}, {}, {}
    for t, o in order.items():
        rows = []
        for new, old in enumerate(o):
            pk, hop = nodes[t][old]
            vec = feats[t][pk].clone()
            if unique:
                vec += 1e-3 * torch.randn(width, generator=g, dtype=F64)
            rows.append(vec)
            owners.setdefault((t, pk), []).append((t, new))
        x[t] = (
            torch.stack(rows).to(dtype) if rows else torch.zeros(0, width, dtype=dtype)
        )
        nsn[t] = [sum(1 for old in o if nodes[t][old][1] == h) for h in range(4)]
    ei, nse = {}, {}
    for e, items in edges.items():
        s, _, t = e
        items = sorted(items, key=lambda it: it[2])
        ei[e] = torch.tensor(
            [[rank[s][a] for a, _, _ in items], [rank[t][b] for _, b, _ in items]],
            dtype=torch.long,
        ).reshape(2, -1)
        nse[e] = [sum(1 for it in items if it[2] == k) for k in (1, 2, 3)]
    cut = dict(
        x_dict=x,
        edge_index_dict=ei,
        num_sampled_nodes_dict=nsn,
        num_sampled_edges_dict=nse,
    )
    seed_owner = ("a", 0)
    protected = owners.pop(seed_owner)
    return cut, owners, protected


def induced(cut, removed):
    """Test oracle: retained cut without ``removed`` occurrences, as induced_sample does."""
    keep = {
        t: [(t, i) not in removed for i in range(v.size(0))]
        for t, v in cut["x_dict"].items()
    }
    pos = {}
    for t, m in keep.items():
        k, out = 0, []
        for kept in m:
            out.append(k if kept else None)
            k += kept
        pos[t] = out
    x = {
        t: v[torch.tensor(keep[t], dtype=torch.bool)] for t, v in cut["x_dict"].items()
    }
    nsn = {}
    for t, counts in cut["num_sampled_nodes_dict"].items():
        out, start = [], 0
        for c in counts:
            out.append(sum(keep[t][start : start + c]))
            start += c
        nsn[t] = out
    ei, nse = {}, {}
    for e, idx in cut["edge_index_dict"].items():
        s, _, t = e
        ret = [
            pos[s][a] is not None and pos[t][b] is not None for a, b in idx.t().tolist()
        ]
        ei[e] = torch.tensor(
            [
                [pos[s][a] for (a, b), r in zip(idx.t().tolist(), ret) if r],
                [pos[t][b] for (a, b), r in zip(idx.t().tolist(), ret) if r],
            ],
            dtype=torch.long,
        ).reshape(2, -1)
        out, start = [], 0
        for c in cut["num_sampled_edges_dict"][e]:
            out.append(sum(ret[start : start + c]))
            start += c
        nse[e] = out
    return dict(
        x_dict=x,
        edge_index_dict=ei,
        num_sampled_nodes_dict=nsn,
        num_sampled_edges_dict=nse,
    )


def native_raw(module, cut):
    with torch.no_grad():
        out = module.model(
            dict(cut["x_dict"]),
            dict(cut["edge_index_dict"]),
            {k: list(v) for k, v in cut["num_sampled_nodes_dict"].items()},
            {k: list(v) for k, v in cut["num_sampled_edges_dict"].items()},
        )
        return float(module.head(out["a"][0:1]).item())


def oracle(module, cut, owners):
    base = native_raw(module, cut)
    return {
        o: base - native_raw(module, induced(cut, set(occ)))
        for o, occ in owners.items()
    }


