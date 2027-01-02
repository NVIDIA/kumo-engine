# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Peer selection and reductions for historical inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kumo.pytorch.engines.history_stats import CHANNELS, divide, moments, totals


@dataclass(frozen=True)
class Bridge:
    role: str
    hops: int
    actor: np.ndarray
    peer: np.ndarray
    count: np.ndarray


@dataclass(frozen=True)
class Hub:
    role: str
    actor: np.ndarray
    hub: np.ndarray
    hops: int = 4


def peer_tie_hash(ids: np.ndarray) -> np.ndarray:
    """Reproduce the released bank's DuckDB 1.5 key order without a SQL runtime."""
    # Compatibility with the integer mixer and UTF-8 block hash used by
    # DuckDB v1.5 in src/common/types/hash.cpp and common/types/hash.hpp.
    multiplier = 0xD6E8FEB86659FD93
    if ids.dtype.kind in "iu":
        # The legacy hash receives signed values narrower than 64 bits as uint32.
        values = ids.astype(np.uint32 if ids.dtype.itemsize < 8 else np.uint64).astype(np.uint64)
    elif ids.dtype.kind == "U":
        mask = (1 << 64) - 1

        def fold(value: str) -> int:
            payload = value.encode("utf-8")
            result = 0xE17A1465 ^ ((len(payload) * 0xC6A4A7935BD1E995) & mask)
            for i in range(0, len(payload), 8):
                result ^= int.from_bytes(payload[i : i + 8], "little")
                result = result * multiplier & mask
            return result

        values = np.fromiter(map(fold, ids), dtype=np.uint64, count=len(ids))
    else:
        raise ValueError("Historical peer ordering requires integer or UTF-8 root keys")
    for _ in range(2):
        values ^= values >> np.uint64(32)
        values *= np.uint64(multiplier)
    return values ^ (values >> np.uint64(32))


def peer_index(
    ids: np.ndarray, bridges: list[Bridge], hubs: list[Hub], fanout: int
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    size = len(ids)
    roles = []
    neighbors = np.full((size, max(1, 2 * len(bridges) + len(hubs)), fanout), -1, dtype=np.int32)
    frequency = np.zeros(neighbors.shape, dtype=np.float32)
    if not bridges and not hubs:
        return neighbors, frequency, ["no peers"]
    tie = peer_tie_hash(ids)
    for link in bridges:
        for actor, peer, suffix in (
            (link.actor, link.peer, "actor receives from peer"),
            (link.peer, link.actor, "peer receives from actor"),
        ):
            order = np.lexsort((peer, tie[peer], -link.count, actor))
            ordered = actor[order]
            idx = np.arange(len(order))
            first = np.r_[True, ordered[1:] != ordered[:-1]]
            rank = idx - np.maximum.accumulate(np.where(first, idx, 0))
            valid = rank < fanout
            take = order[valid]
            neighbors[actor[take], len(roles), rank[valid]] = peer[take]
            frequency[actor[take], len(roles), rank[valid]] = np.log1p(link.count[take])
            roles.append(f"{link.role} {suffix}")
    for link in hubs:
        order = np.lexsort((link.actor, tie[link.actor], link.hub))
        actors = link.actor[order]
        group = link.hub[order]
        starts = np.r_[0, np.flatnonzero(group[1:] != group[:-1]) + 1, len(group)]
        counts = np.zeros(size, dtype=np.int32)
        for begin, end in zip(starts[:-1], starts[1:], strict=True):
            members = actors[begin:end]
            for offset in range(1, min(fanout + 1, len(members))):
                space = counts[members] < fanout
                current = members[space]
                neighbors[current, len(roles), counts[current]] = np.roll(members, -offset)[space]
                counts[current] += 1
        frequency[:, len(roles)] = np.where(neighbors[:, len(roles)] >= 0, np.log(2.0), 0.0)
        roles.append(link.role)
    return neighbors, frequency, roles


def bridge_stats(
    actor: np.ndarray, peer: np.ndarray, count: np.ndarray, values: np.ndarray
) -> np.ndarray:
    size = len(values)
    output = np.full((size, CHANNELS), np.nan, dtype=np.float32)
    selected = values[peer]
    output[:, :6] = np.column_stack(moments(actor, selected, size))
    observed = ~np.isnan(selected)
    weights = totals(actor[observed], count[observed], size)[1]
    # The checkpoint's compiler multiplies a FLOAT feature by an integer count
    # in float32, then accumulates the resulting products in double precision.
    products = count.astype(np.float32) * selected
    output[:, 6] = totals(actor, products, size)[1] / weights
    output[:, 7] = totals(actor, count, size)[1]
    output[np.isnan(output[:, 7])] = np.nan
    return output


def hub_stats(actor: np.ndarray, hub: np.ndarray, values: np.ndarray) -> np.ndarray:
    size = len(values)
    output = np.full((size, CHANNELS), np.nan, dtype=np.float32)
    hub_size = int(hub.max()) + 1
    selected = values[actor]
    count, total, _ = totals(hub, selected, hub_size)
    squares = totals(hub, selected * selected, hub_size)[1]
    leave_count = count[hub] - ~np.isnan(selected)
    leave_total = total[hub] - np.nan_to_num(selected)
    mean = divide(leave_total, leave_count)
    variance = divide(squares[hub] - np.nan_to_num(selected * selected), leave_count) - mean**2
    std = np.sqrt(np.fmax(0.0, variance))
    for channel, data in ((0, leave_count), (1, mean), (2, std), (5, leave_total), (6, mean)):
        output[:, channel] = totals(actor, data, size)[2]
    population = np.bincount(hub, minlength=hub_size)[hub] - 1
    maximum = np.full(size, np.nan)
    np.fmax.at(maximum, actor, population)
    output[:, 7] = maximum
    return output
