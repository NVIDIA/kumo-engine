# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native synthetic graph capture and first-order transport controls."""

import dataclasses
import inspect
from types import SimpleNamespace

import torch
from torch.func import jvp
from kumo_core.explain import sign_predictor_capture as nl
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
    nonlinear = post == "ln_gelu"
    model = HeteroGNN(
        width,
        3,
        metadata=meta,
        num_pre_mp_layers=1,
        aggr=list(aggr),
        act="gelu" if nonlinear else None,
        norm="layer_norm" if nonlinear else None,
        dropout=0.3,
    )
    head = NodePredHead(
        in_channels=width,
        out_channels=1,
        num_layers=2,
        act="gelu" if nonlinear else None,
        norm="layer_norm" if nonlinear else None,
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


# ---------------------------------------------------------------------------


def test_affine_sum_mean_gather_exact():
    """C1 is exact on affine sum/mean/gather networks; C2 is not (returning paths, denominators)."""
    worst, c2_errors, coverage = (
        0.0,
        0,
        dict(dup=0, empty=0, dest=0, gather=0, mean=0, returning=0),
    )
    for seed in range(12):
        prof = profile(5, ("sum", "mean"), "identity", F64)
        module = make_module(5, prof.aggr, "identity", F64, seed)
        cut, owners, protected = random_sample(5, F64, 100 + seed)
        trace, raw = nl.capture_original(module, cut, profile=prof)
        assert raw == native_raw(module, cut)
        res = nl.explain(trace, owners, protected, batch_size=3)
        truth = oracle(module, cut, owners)
        d = res.diagnostics
        for n, o in enumerate(res.owners):
            err = abs(res.scores["c1"][n] - truth[o]) / (1 + abs(truth[o]))
            worst = max(worst, err)
            c2_errors += abs(res.scores["c2"][n] - truth[o]) > 1e-8 * (
                1 + abs(truth[o])
            )
        coverage["dup"] += int((d["occurrences"] > 1).sum())
        coverage["dest"] += int((d["removed_destination_rows"] > 0).sum())
        coverage["gather"] += int((d["gather_parent_losses"] > 0).sum())
        coverage["mean"] += int((d["mean_degree_changes"] > 0).sum())
        coverage["returning"] += int((d["c2_returning_rows"] > 0).sum())
        coverage["empty"] += _empty_group_owners(cut, owners)
    assert worst < 1e-10, worst
    assert c2_errors > 0
    assert all(v > 0 for v in coverage.values()), coverage
    return dict(max_rel_error=worst, c2_inexact=c2_errors, coverage=coverage)


def _empty_group_owners(cut, owners):
    count = 0
    for occ in owners.values():
        occ = set(occ)
        for (s, _, t), e in cut["edge_index_dict"].items():
            groups = {}
            for a, b in e.t().tolist():
                groups.setdefault(b, []).append((s, a) in occ)
            if any(all(v) for b, v in groups.items() if (t, b) not in occ):
                count += 1
                break
    return count


def test_atomic_duplicates_differ_from_occurrence_sum():
    prof = profile(5, ("sum", "mean"), "identity", F64)
    found = 0
    for seed in range(6):
        module = make_module(5, prof.aggr, "identity", F64, seed)
        cut, owners, protected = random_sample(5, F64, 300 + seed, pools=(2, 2))
        trace, _ = nl.capture_original(module, cut, profile=prof)
        truth = oracle(module, cut, owners)
        atomic = nl.explain(trace, owners, protected, variants=("c1",))
        for n, (o, occ) in enumerate(owners.items()):
            if len(occ) < 2:
                continue
            single = nl.explain(
                trace,
                {k: [k] for k in occ},
                protected,
                variants=("c1",),
                complete=False,
            )
            assert abs(atomic.scores["c1"][n] - truth[o]) < 1e-10 * (1 + abs(truth[o]))
            found += abs(single.scores["c1"].sum() - truth[o]) > 1e-8
    assert found > 0
    return dict(duplicate_owners_where_occurrence_sum_is_wrong=found)


def test_two_node_returning_path():
    """Audit control: states [0,2]->[2,2]->[4,4]->[-1,-1]; exact -1, C1 -1, C2 +1."""
    meta = (["n"], [("n", "link", "n")])
    prof = profile(1, ("sum",), "identity", F64)
    module = make_module(1, ("sum",), "identity", F64, 0, meta=meta)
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
    trace, raw = nl.capture_original(module, cut, table="n", profile=prof)
    assert raw == -1.0
    owners = {"target": [("n", 1)]}
    truth = raw - native_raw_n(module, induced(cut, {("n", 1)}))
    res = nl.explain(trace, owners, [("n", 0)])
    assert truth == -1.0 and res.scores["c1"][0] == -1.0 and res.scores["c2"][0] == 1.0
    assert res.diagnostics["c2_returning_rows"][0] > 0
    return dict(truth=truth, c1=res.scores["c1"][0], c2=res.scores["c2"][0])


def native_raw_n(module, cut):
    with torch.no_grad():
        out = module.model(
            dict(cut["x_dict"]),
            dict(cut["edge_index_dict"]),
            {k: list(v) for k, v in cut["num_sampled_nodes_dict"].items()},
            {k: list(v) for k, v in cut["num_sampled_edges_dict"].items()},
        )
        return float(module.head(out["n"][0:1]).item())


def test_sibling_mean_denominator():
    """Seed <- v <- u and seed <- w, owner(u) == owner(w): C1 exact, C2 transports v's shock at 1/2."""
    meta = (["n"], [("n", "link", "n")])
    prof = profile(3, ("mean",), "identity", F64)
    module = make_module(3, ("mean",), "identity", F64, 5, meta=meta)
    module.entity_table_name = "n"
    g = torch.Generator().manual_seed(9)
    shared = torch.randn(3, generator=g, dtype=F64)
    x = torch.stack(
        [
            torch.randn(3, generator=g, dtype=F64),
            torch.randn(3, generator=g, dtype=F64),
            shared,
            shared,
        ]
    )
    cut = dict(  # 0 seed, 1 v (hop1), 2 w (hop1), 3 u (hop2, child of v)
        x_dict={"n": x},
        edge_index_dict={("n", "link", "n"): torch.tensor([[1, 2, 3], [0, 0, 1]])},
        num_sampled_nodes_dict={"n": [1, 2, 1, 0]},
        num_sampled_edges_dict={("n", "link", "n"): [2, 1, 0]},
    )
    trace, raw = nl.capture_original(module, cut, table="n", profile=prof)
    occ = [("n", 2), ("n", 3)]
    truth = raw - native_raw_n(module, induced(cut, set(occ)))
    res = nl.explain(trace, {"u=w": occ}, [("n", 0), ("n", 1)])
    assert abs(res.scores["c1"][0] - truth) < 1e-12 * (1 + abs(truth))
    assert abs(res.scores["c2"][0] - truth) > 1e-6
    return dict(truth=truth, c1=res.scores["c1"][0], c2=res.scores["c2"][0])


def test_negative_max_ties_min_rule_exact():
    """Affine sum/max; tied winners from distinct records; only the min rule is exact.

    b1/b2 and c1/c2 are distinct physical records with identical features and
    structure, so their states tie exactly.  Removing c1 empties b1's c-group
    (native zero, not the negative max) and perturbs b1 against its tie with b2.
    """
    prof = profile(4, ("sum", "max"), "identity", F64)
    module = make_module(4, ("sum", "max"), "identity", F64, 11)
    fb = torch.tensor([-0.5, 1.0, -2.0, 0.3], dtype=F64)
    fc = torch.tensor(
        [-1.0, -0.2, -3.0, -0.7], dtype=F64
    )  # all negative: empty max must be 0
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
    trace, raw = nl.capture_original(module, cut, profile=prof)
    owners = {"b1": [("b", 0)], "b2": [("b", 1)], "c1": [("c", 0)], "c2": [("c", 1)]}
    truth = oracle(module, cut, owners)
    res = nl.explain(trace, owners, [("a", 0)])
    n = res.owners.index("c1")
    assert abs(res.scores["c1"][n] - truth["c1"]) < 1e-12 * (1 + abs(truth["c1"])), (
        res.scores["c1"][n],
        truth["c1"],
    )
    assert abs(res.scores["c1_first_tie"][n] - truth["c1"]) > 1e-6
    assert res.diagnostics["tie_channels_distinct_records"][n] > 0
    census = res.summary["tie_census"]["layers"]
    assert sum(l["distinct_record_tie_channels"] for l in census) > 0
    nb = res.owners.index("b1")  # removing a tied winner b1 leaves b2 at the same value
    assert res.diagnostics["max_tied_winner_removed_same_value"][nb] > 0
    assert abs(res.scores["c1"][nb] - truth["b1"]) < 1e-12 * (1 + abs(truth["b1"]))
    assert (
        nl._aggregate(
            "max", torch.zeros(0, 2, dtype=F64), torch.zeros(0, dtype=torch.long), 1
        )
        .abs()
        .sum()
        == 0
    )
    for k, o in enumerate(
        res.owners
    ):  # tie handling also matches the independent loop reference
        for variant, mem, tie in (
            ("c1", "retained", "min"),
            ("c2", "original", "min"),
            ("c1_first_tie", "retained", "first"),
        ):
            ref = reference(trace, owners[o], mem, tie)
            assert abs(ref - res.scores[variant][k]) < 1e-12 * (1 + abs(ref)), (
                o,
                variant,
            )
    return dict(
        truth=truth["c1"],
        c1_min=res.scores["c1"][n],
        c1_first=res.scores["c1_first_tie"][n],
        census=census,
    )


def test_ln_gelu_head_derivatives_match_autograd():
    prof = profile(8, ("sum", "mean", "max"), "ln_gelu", F64)
    module = make_module(8, prof.aggr, "ln_gelu", F64, 3)
    cut, owners, protected = random_sample(8, F64, 7)
    trace, _ = nl.capture_original(module, cut, profile=prof)
    worst = 0.0
    g = torch.Generator().manual_seed(1)
    for i, lt in enumerate(trace.layers):
        for t, z in lt.z.items():
            if z.size(0) == 0:
                continue
            post = module.model.post_convs[i].layer_dict[t]
            fn = lambda v: post[1](post[0](v))  # noqa: E731  (native LayerNorm, GELU; Dropout is eval identity)
            dz = torch.randn(z.shape, generator=g, dtype=F64)
            _, ref = jvp(fn, (z,), (dz,))
            mine, _ = nl._ln_gelu_jvp(
                dz, z, lt.y[t], lt.ln_w[t], lt.ln_eps[t], "ln_gelu"
            )
            worst = max(worst, float((mine - ref).detach().abs().max()))
    ht = trace.head
    dx = torch.randn(ht.x.shape, generator=g, dtype=F64)
    _, ref = jvp(lambda v: module.head(v.unsqueeze(0))[0], (ht.x,), (dx,))
    du = dx @ ht.w1.T
    dg, _ = nl._ln_gelu_jvp(
        du.unsqueeze(0),
        ht.u.unsqueeze(0),
        ht.y.unsqueeze(0),
        ht.ln_w,
        ht.ln_eps,
        "ln_gelu",
    )
    head_err = float((dg @ ht.w2.T - ref).abs().max())
    assert worst < 1e-12 and head_err < 1e-12, (worst, head_err)
    return dict(post_max_abs=worst, head_max_abs=head_err)


def test_c2_equals_original_graph_adjoint():
    """Without ties, C2 = sum over surviving shock sites of (dF/dz)^T W_r dA_r, by autograd."""
    prof = profile(6, ("sum", "mean", "max"), "ln_gelu", F64)
    worst = 0.0
    for seed in range(3):
        module = make_module(6, prof.aggr, "ln_gelu", F64, 20 + seed)
        cut, owners, protected = random_sample(6, F64, 40 + seed, unique=True)
        trace, _ = nl.capture_original(module, cut, profile=prof)
        res = nl.explain(trace, owners, protected, variants=("c2",))
        zs = {}
        handles = [
            module.model.post_convs[i].register_forward_pre_hook(
                lambda m, a, i=i: zs.__setitem__(i, a[0])
            )
            for i in range(3)
        ]
        try:
            out = module.model(
                dict(cut["x_dict"]),
                dict(cut["edge_index_dict"]),
                {k: list(v) for k, v in cut["num_sampled_nodes_dict"].items()},
                {k: list(v) for k, v in cut["num_sampled_edges_dict"].items()},
            )
            raw = module.head(out["a"][0:1])[0, 0]
            keys = [(i, t) for i in range(3) for t in zs[i]]
            grads = torch.autograd.grad(
                raw, [zs[i][t] for i, t in keys], allow_unused=True
            )
        finally:
            for h in handles:
                h.remove()
        lam = {
            k: (g if g is not None else torch.zeros_like(zs[k[0]][k[1]]))
            for k, g in zip(keys, grads)
        }
        for n, (o, occ) in enumerate(owners.items()):
            occ = set(occ)
            total = 0.0
            for i, lt in enumerate(trace.layers):
                for e, idx in lt.edges.items():
                    s, _, t = e
                    groups = {}
                    for a, b in idx.t().tolist():
                        groups.setdefault(b, []).append(a)
                    for v, mem in groups.items():
                        if (t, v) in occ or not any((s, a) in occ for a in mem):
                            continue
                        keep = [a for a in mem if (s, a) not in occ]
                        H, Hk = (
                            lt.h[s][mem],
                            (lt.h[s][keep] if keep else torch.zeros(0, 6, dtype=F64)),
                        )
                        kinds = ("sum",) if e[1].startswith("rev_") else prof.aggr
                        da = torch.cat([_red(k, H) - _red(k, Hk) for k in kinds])
                        total += float(lam[(i, t)][v] @ (lt.rel_w[e] @ da))
            worst = max(worst, abs(total - res.scores["c2"][n]) / (1 + abs(total)))
    assert worst < 1e-10, worst
    return dict(max_rel_error=worst)


def _red(kind, H):
    if H.size(0) == 0:
        return torch.zeros(H.size(1), dtype=F64)
    return {"sum": H.sum(0), "mean": H.mean(0), "max": H.max(0).values}[kind]


def reference(trace, occ, membership, tie):
    """Independent dense loop implementation of the stated recurrence (test only).

    LayerNorm/GELU/head derivatives come from torch.func.jvp of explicitly
    written float64 operators at the observed primals.
    """
    occ = set(occ)
    d = trace.head.x.numel()
    delta = {}  # (table, local) -> vector, over layer-i sources
    for lt in trace.layers:
        dz = {}
        for t, n in lt.n_dst.items():
            for v in range(n):
                if membership == "retained" and (t, v) in occ:
                    continue
                acc = lt.root_w[t] @ delta.get((t, v), torch.zeros(d, dtype=F64))
                for e, idx in lt.edges.items():
                    s, _, tt = e
                    if tt != t:
                        continue
                    mem = [a for a, b in idx.t().tolist() if b == v]
                    keep = [a for a in mem if (s, a) not in occ]
                    trans = keep if membership == "retained" else mem
                    kinds = ("sum",) if e[1].startswith("rev_") else trace.aggr
                    parts = []
                    for k in kinds:
                        H = lt.h[s].to(F64)
                        shock = torch.zeros(d, dtype=F64)
                        if (t, v) not in occ and len(keep) < len(mem):
                            shock = _red(k, H[mem]) - (
                                _red(k, H[keep]) if keep else torch.zeros(d, dtype=F64)
                            )
                        D = (
                            torch.stack(
                                [
                                    delta.get((s, a), torch.zeros(d, dtype=F64))
                                    for a in trans
                                ]
                            )
                            if trans
                            else None
                        )
                        if D is None:
                            tv = torch.zeros(d, dtype=F64)
                        elif k == "sum":
                            tv = D.sum(0)
                        elif k == "mean":
                            tv = D.mean(0)
                        else:
                            tv = torch.zeros(d, dtype=F64)
                            Ht = H[trans]
                            for c in range(d):
                                winners = [
                                    j
                                    for j in range(len(trans))
                                    if Ht[j, c] == Ht[:, c].max()
                                ]
                                tv[c] = (
                                    min(D[j, c] for j in winners)
                                    if tie == "min"
                                    else D[winners[0], c]
                                )
                        parts.append(shock + tv)
                    acc = acc + lt.rel_w[e].to(F64) @ torch.cat(parts)
                dz[(t, v)] = acc
        new = {}
        for (t, v), vec in dz.items():
            if trace.post == "identity":
                new[(t, v)] = vec
                continue
            z = lt.z[t][v].to(F64)
            gamma, beta, eps = lt.ln_w[t].to(F64), lt.ln_b[t].to(F64), lt.ln_eps[t]

            def post(u):
                c = u - u.mean()
                return torch.nn.functional.gelu(
                    gamma * c / torch.sqrt((c * c).mean() + eps) + beta
                )

            new[(t, v)] = jvp(post, (z,), (vec,))[1]
        delta = new
    ht = trace.head
    seed_vec = delta.get(trace.seed, torch.zeros(d, dtype=F64))
    if trace.head_post == "identity":
        return float(ht.w2 @ (ht.w1 @ seed_vec))
    gamma, beta = ht.ln_w.to(F64), ht.ln_b.to(F64)

    def head(u):
        c = u - u.mean()
        return ht.w2.to(F64) @ torch.nn.functional.gelu(
            gamma * c / torch.sqrt((c * c).mean() + ht.ln_eps) + beta
        )

    return float(jvp(head, (ht.u.to(F64),), (ht.w1.to(F64) @ seed_vec,))[1])


def test_vectorized_matches_independent_reference():
    prof = profile(5, ("sum", "mean", "max"), "ln_gelu", F64)
    worst = {"c1": 0.0, "c2": 0.0, "c1_first_tie": 0.0}
    modes = {
        "c1": ("retained", "min"),
        "c2": ("original", "min"),
        "c1_first_tie": ("retained", "first"),
    }
    for seed in range(3):
        module = make_module(5, prof.aggr, "ln_gelu", F64, 50 + seed)
        cut, owners, protected = random_sample(5, F64, 60 + seed)
        trace, _ = nl.capture_original(module, cut, profile=prof)
        res = nl.explain(trace, owners, protected, batch_size=4)
        for n, (o, occ) in enumerate(owners.items()):
            for v, (mem, tie) in modes.items():
                ref = reference(trace, occ, mem, tie)
                worst[v] = max(worst[v], abs(ref - res.scores[v][n]) / (1 + abs(ref)))
    assert max(worst.values()) < 1e-10, worst
    return worst


def test_float32_t3_shaped_capture_and_coverage():
    prof = profile(
        16, ("sum", "mean", "max"), "ln_gelu", torch.float32, name="T3-SHAPE-F32"
    )
    module = make_module(16, prof.aggr, "ln_gelu", torch.float32, 70)
    cut, owners, protected = random_sample(16, torch.float32, 71, pools=(6, 8))
    trace, raw = nl.capture_original(module, cut, profile=prof)
    assert raw == native_raw(module, cut)
    assert trace.calls == {"model": 1, "head": 1}
    assert trace.checks["ln_gelu_bitwise"] and trace.checks["head_bitwise"]
    res = nl.explain(trace, owners, protected)
    assert len(res.records()) == len(owners)
    assert all(res.summary["all_finite"].values())
    truth = oracle(module, cut, owners)
    agree = sum(
        (res.scores["c1"][n] > 0) == (truth[o] > 0)
        for n, o in enumerate(res.owners)
        if truth[o] != 0
    )
    return dict(
        owners=len(owners),
        z_recon_rel=trace.checks["z_reconstruction_max_rel"],
        synthetic_sign_agreement=f"{agree}/{len(owners)} (illustrative only, synthetic random weights)",
    )


def test_no_scorer_api_and_no_model_calls():
    params = list(inspect.signature(nl.explain).parameters)
    assert params == [
        "trace",
        "owner_occurrences",
        "protected_occurrences",
        "batch_size",
        "variants",
        "complete",
    ]
    prof = profile(5, ("sum", "mean", "max"), "ln_gelu", F64)
    module = make_module(5, prof.aggr, "ln_gelu", F64, 80)
    cut, owners, protected = random_sample(5, F64, 81)
    trace, _ = nl.capture_original(module, cut, profile=prof)
    before = nl.explain(trace, owners, protected)
    original_call = torch.nn.Module.__call__

    def refuse(*a, **k):
        raise AssertionError("explain must not call any torch module")

    torch.nn.Module.__call__ = refuse
    try:
        del module
        after = nl.explain(trace, owners, protected)
    finally:
        torch.nn.Module.__call__ = original_call
    for v in before.scores:
        assert (before.scores[v] == after.scores[v]).all()
    return dict(params=params)


def test_profile_refusals():
    refusals = []
    m = make_module(8, ("sum", "mean", "max"), "ln_gelu", torch.float32, 90)
    cut, owners, protected = random_sample(8, torch.float32, 91)

    def expect(fn, label):
        try:
            fn()
        except nl.UnsupportedArchitecture as err:
            refusals.append((label, str(err)[:80]))
            return
        raise AssertionError(f"{label} was not refused")

    expect(lambda: nl.capture_original(m, cut), "T3 profile on width 8")
    prof = profile(8, ("sum", "mean", "max"), "ln_gelu", torch.float32)
    m.model.train()
    expect(lambda: nl.capture_original(m, cut, profile=prof), "training mode")
    m.model.eval()
    m.model.deterministic = True
    expect(lambda: nl.capture_original(m, cut, profile=prof), "deterministic=True")
    m.model.deterministic = False
    h = m.model.register_forward_hook(lambda *a: None)
    expect(lambda: nl.capture_original(m, cut, profile=prof), "pre-existing hook")
    h.remove()
    relu = make_module(8, ("sum", "mean", "max"), "ln_gelu", torch.float32, 90)
    relu.model.act = "relu"
    expect(lambda: nl.capture_original(relu, cut, profile=prof), "relu activation")
    expect(
        lambda: nl.capture_original(
            m, cut, profile=profile(8, ("sum", "mean"), "ln_gelu", torch.float32)
        ),
        "aggr",
    )
    expect(
        lambda: nl.capture_original(
            m, dict(cut, num_sampled_edges_dict=None), profile=prof
        ),
        "no trimming",
    )
    single = dataclasses.replace(prof, require_single_thread=True)
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        expect(lambda: nl.capture_original(m, cut, profile=single), "threads")
    finally:
        torch.set_num_threads(threads)
    expect(
        lambda: nl.capture_original(
            m,
            {**cut, "x_dict": {k: v.double() for k, v in cut["x_dict"].items()}},
            profile=prof,
        ),
        "dtype",
    )
    trace, _ = nl.capture_original(m, cut, profile=prof)
    for bad, label in (
        (dict(list(owners.items())[1:]), "incomplete owner list"),
        ({**owners, "seed": list(protected)}, "protected occurrence"),
    ):
        try:
            nl.explain(trace, bad, protected)
        except ValueError:
            refusals.append((label, "ValueError"))
        else:
            raise AssertionError(label)
    return refusals


def test_magnitude_preserving_keeps_zero():
    res = nl.Explanation(
        owners=["x", "y", "z"],
        scores={"c1": __import__("numpy").array([0.5, -2.0, 0.0])},
        diagnostics={},
    )
    out = nl.magnitude_preserving({"x": -3.0, "y": 0.25, "z": 7.0}, res)
    assert out == {"x": 3.0, "y": -0.25, "z": 0.0}
    return out


if __name__ == "__main__":
    import json
    import time

    results = {}
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.monotonic()
            out = fn()
            results[name] = {
                "passed": True,
                "seconds": round(time.monotonic() - t0, 3),
                "detail": out,
            }
            print(name, "PASS", flush=True)
    print(json.dumps(results, indent=1, default=str))
