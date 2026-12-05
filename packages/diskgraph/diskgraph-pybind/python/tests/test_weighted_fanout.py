# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native fanout samples individual indexed edges using their stored weights."""

import json
import math
from collections import Counter
from shutil import copytree

import diskgraph as dg
import pyarrow as pa
import pytest
from test_temporal_indexed_ranges import build_graph
from test_temporal_sequence_limit import parallel_edge_graph  # noqa: F401


def _fanout(relation, count, policy="reject_plan", *, mode=None):
    mode = dg.WeightedSampling() if mode is None else mode
    return dg.LayerSpec({relation: dg.FanoutSpec(count, mode, policy)})


def _sample(engine, layers, cutoffs, *, fused=False):
    """Resolve emitted destination-local edge indices to per-seed global node IDs."""
    roots = engine.lookup_node_ids("users", pa.array([1] * (len(cutoffs) if cutoffs is not None else 1)))
    events = list(
        engine.sample(
            {"users": roots},
            dg.SamplingPlan(layers),
            fused=fused,
            swap_edge_direction=False,
            seed_timestamps={"users": cutoffs} if cutoffs is not None else None,
            seed_timestamp_unit=dg.TimeUnit.Seconds,
        )
    )
    mapping = json.loads(engine.get_type_mapping())
    nodes = {
        mapping["node_types"][e["type_id"]]: e["batch"]
        for e in events
        if e["type"] == "node"
    }
    result = {}
    for event in events:
        if event["type"] == "edge":
            relation = mapping["edge_relations"][event["rel_id"]]
            owners = result.setdefault(relation["name"], [[] for _ in roots])
            dest = nodes[relation["dst_type"]]
            for local in event["batch"]["id_b"].to_pylist():
                owners[dest["id_a"][local].as_py()].append(dest["id_b"][local].as_py())
    return result


@pytest.fixture(scope="module")
def weighted_hub(tmp_path_factory):
    path = tmp_path_factory.mktemp("weighted_hub")
    times = [180] * 4096 + [240] * 4097
    times[1] = times[9] = 60
    times[-1] = 120
    weights = list(map(float, range(len(times))))
    # A dominant future edge exhausts the bounded alias proposals on a fully visible half draw.
    weights[-1] = 2.0**39
    engine, reverse, forward, _, _ = build_graph(
        path, times_override=times, weights=weights
    )
    one, nine, future = engine.lookup_node_ids(
        "events", pa.array([1, 9, len(times) - 1])
    )
    return path / "index", reverse, forward, one, nine, future


@pytest.mark.parametrize("snapshot", ["indexed", "missing-sidecar", "old-snapshot"])
def test_seeded_weighted_draws_at_two_cutoffs(weighted_hub, tmp_path, snapshot):
    path, reverse, _, one, nine, future = weighted_hub
    if snapshot != "indexed":
        path = copytree(path, tmp_path / "index")
        (sidecar,) = path.rglob("weighted.bin")
        if snapshot == "old-snapshot":
            # The old offsets format ends before the optional generation tag.
            offsets = sidecar.with_name("offsets.bin")
            raw = offsets.read_bytes()
            offsets.write_bytes(raw[:raw.rindex(b"DGWGHT01")])
        sidecar.unlink()
    early, late, pairs = Counter(), Counter(), Counter()
    # Each engine seed gives an independent, reproducible draw at the same root.
    for seed in range(512):
        engine = dg.SamplerEngine(str(path), random_seed=seed, num_threads=1)
        [at_60], [at_120] = _sample(engine, [_fanout(reverse, 1)], [60, 120])[reverse]
        early[at_60] += 1
        late[at_120] += 1
        [pair] = _sample(engine, [_fanout(reverse, 2)], [120])[reverse]
        assert len(set(pair)) == 2
        pairs.update(pair)
    assert set(early) == {one, nine}
    assert 0.85 <= early[nine] / 512 <= 0.95
    assert late[future] / 512 > 0.98  # weights 2**39, 9, 1
    # After the dominant entry is selected, the remaining draw is still 9:1.
    assert pairs[future] / 512 > 0.98
    assert 0.85 <= pairs[nine] / 512 <= 0.95


@pytest.mark.parametrize("fused", [False, True])
def test_high_degree_mixed_hops_are_repeatable(weighted_hub, fused):
    path, reverse, forward, one, nine, future = weighted_hub
    engine = dg.SamplerEngine(str(path), random_seed=29, num_threads=2)
    layers = [
        _fanout(reverse, 7, mode=dg.WeightedSampling(temporal=True)),
        _fanout(forward, 1, mode="uniform"),
    ]
    edges = _sample(engine, layers, [60, 120, 180], fused=fused)
    first, second, hub = edges[reverse]
    assert sorted(first) == sorted([one, nine])
    assert sorted(second) == sorted([one, nine, future])
    assert len(hub) == len(set(hub)) == 7
    [root] = engine.lookup_node_ids("users", pa.array([1]))
    assert edges[forward] == [[root] * n for n in [2, 3, 7]]
    assert edges == _sample(engine, layers, [60, 120, 180], fused=fused)


def test_present_all_zero_weights_are_ineligible(tmp_path):
    # This single-entry relation has a stored weight of zero.
    engine, reverse, _, _, _ = build_graph(tmp_path, weighted=True, times_override=[60])
    for policy in ["reject_plan", "uniform_fallback"]:
        assert _sample(engine, [_fanout(reverse, 1, policy)], [60]) == {}


def test_missing_weight_rejects_or_samples_uniform_visible_entries(tmp_path):
    engine, reverse, _, _, _ = build_graph(tmp_path, times_override=[60, 120, 180])
    zero, one = engine.lookup_node_ids("events", pa.array([0, 1]))
    with pytest.raises(dg.DiskgraphConfigError, match="weight"):
        _sample(engine, [_fanout(reverse, 3)], [120])

    fallback = _fanout(reverse, 3, "uniform_fallback")
    early, later = _sample(engine, [fallback], [60, 120])[reverse]
    assert early == [zero]
    assert sorted(later) == sorted([zero, one])
    draws = Counter()
    plan = [_fanout(reverse, 1, "uniform_fallback")]
    for seed in range(256):
        engine = dg.SamplerEngine(
            str(tmp_path / "index"), random_seed=seed, num_threads=1
        )
        [[hit]] = _sample(engine, plan, [120])[reverse]
        draws[hit] += 1
    assert set(draws) == {zero, one}
    assert 0.4 <= draws[one] / 256 <= 0.6


def test_parallel_positive_entries_are_preserved(parallel_edge_graph):  # noqa: F811
    engine, relations = parallel_edge_graph
    ratings = relations["ratings"]
    items = engine.lookup_node_ids("items", pa.array(range(10)))
    # Each item has two rating edges with weights (item + offset) % 4.
    expected = [
        node
        for item, node in enumerate(items)
        for offset in (0, 1)
        if (item + offset) % 4
    ]
    [picked] = _sample(engine, [_fanout(ratings, 100)], [1_700_000_010])[ratings]
    assert Counter(picked) == Counter(expected)


def test_weighted_default_validates_relations_without_overrides(weighted_hub):
    path, reverse, forward, one, nine, _ = weighted_hub
    engine = dg.SamplerEngine(str(path), random_seed=1, num_threads=1)
    default = dg.FanoutSpec(2, dg.WeightedSampling(), "reject_plan")
    with pytest.raises(dg.DiskgraphConfigError, match=forward):
        _sample(engine, [dg.LayerSpec(default_fanout=default)], [60])
    layer = dg.LayerSpec({forward: dg.FanoutSpec(1, "uniform", "reject_plan")}, default)
    [picked] = _sample(engine, [layer], [60])[reverse]
    assert sorted(picked) == sorted([one, nine])


def test_first_visit_dense_and_full_fanouts(weighted_hub):
    path, rel, *_ = weighted_hub
    assert list(path.rglob("weighted.bin")), "high-degree ingest should persist a weight index"
    engine = dg.SamplerEngine(str(path), random_seed=29, num_threads=1)
    ids = engine.lookup_node_ids("events", pa.array(range(8193)))
    # Each visible range includes a zero-weight entry. Half rounds down on this odd row.
    for cutoffs, visible in [([180], ids[:4096] + ids[-1:]), ([240], ids), (None, ids)]:
        positive = set(visible) - {ids[0]}
        for k in (0, 1, 25, 128, len(visible) // 2, len(visible), len(visible) + 7):
            [selected] = _sample(engine, [_fanout(rel, k)], cutoffs).get(rel, [[]])
            assert len(set(selected)) == len(selected) == min(k, len(positive))
            assert set(selected) <= positive


def test_sampling_index_opt_out_keeps_weighted_draws(tmp_path):
    # Degree 4,098 would be indexed by default; the relation opts out at ingest.
    weights = [9.0, 1.0] + [1.0] * 4096
    times = [60, 60] + [120] * 4096
    engine, rel, *_ = build_graph(
        tmp_path, times_override=times, weights=weights, sampling_index=False
    )
    path = tmp_path / "index"
    assert not list(path.rglob("weighted.bin"))
    assert any('"sampling_index":false' in p.read_text().replace(" ", "")
               for p in path.rglob("*.json"))
    nine, one = engine.lookup_node_ids("events", pa.array([0, 1]))
    [picked] = _sample(engine, [_fanout(rel, 25)], [120])[rel]
    assert len(set(picked)) == 25
    draws = Counter()
    for seed in range(256):
        engine = dg.SamplerEngine(str(path), random_seed=seed, num_threads=1)
        [[hit]] = _sample(engine, [_fanout(rel, 1)], [60])[rel]
        draws[hit] += 1
    assert set(draws) == {nine, one}
    assert 0.82 <= draws[nine] / 256 <= 0.97


def test_wide_weight_range_reaches_small_remaining_entries(tmp_path):
    # The common-unit integer total would require over 180 bits.
    weights = [2.0**90, 2.0**-90, 9 * 2.0**-90] + [0.0] * 8190
    engine, rel, *_ = build_graph(tmp_path, times_override=[60] * len(weights), weights=weights)
    heavy, one, nine = engine.lookup_node_ids("events", pa.array([0, 1, 2]))
    draws = Counter()
    for seed in range(256):
        engine = dg.SamplerEngine(str(tmp_path / "index"), random_seed=seed, num_threads=1)
        [pair] = _sample(engine, [_fanout(rel, 2)], [60])[rel]
        assert len(pair) == 2 and heavy in pair
        draws.update(set(pair) - {heavy})
    assert set(draws) == {one, nine}
    assert 0.8 < draws[nine] / 256 < 0.97


def _shares(path, rel, ids, mode, cutoff, draws=400):
    counts = Counter()
    for seed in range(draws):
        engine = dg.SamplerEngine(str(path), random_seed=seed, num_threads=1)
        [[hit]] = _sample(engine, [_fanout(rel, 1, mode=mode)], [cutoff])[rel]
        counts[ids.index(hit)] += 1
    return [counts[i] / draws for i in range(len(ids))]


@pytest.mark.parametrize("weights", [None, [4.0, 1.0, 1.0]])
def test_time_decay_multiplies_stored_weights_by_age(tmp_path, weights):
    # Edges one hour apart; without stored weights every edge starts at weight 1.
    times = [0, 3600, 7200]
    engine, rel, *_ = build_graph(tmp_path, times_override=times, weights=weights)
    ids = engine.lookup_node_ids("events", pa.array([0, 1, 2]))
    base = weights or [1.0, 1.0, 1.0]
    path = tmp_path / "index"

    def expect(factors):
        mass = [w * f for w, f in zip(base, factors)]
        return [m / sum(mass) for m in mass]

    hourly = dg.WeightedSampling(dg.ExponentialDecay(math.log(2) / 3600))
    got = _shares(path, rel, ids, hourly, 7200)
    assert got == pytest.approx(expect([0.25, 0.5, 1.0]), abs=0.08)
    # Linear weight reaches zero two hours before the anchor, so the oldest edge never wins.
    linear = dg.WeightedSampling(dg.LinearDecay(7200))
    got = _shares(path, rel, ids, linear, 7200)
    assert got[0] == 0
    assert got == pytest.approx(expect([0.0, 0.5, 1.0]), abs=0.08)
    # Ages count from each root's own anchor; later edges stay hidden.
    got = _shares(path, rel, ids, linear, 3600)
    assert got == pytest.approx(expect([0.5, 1.0, 0.0]), abs=0.08)
