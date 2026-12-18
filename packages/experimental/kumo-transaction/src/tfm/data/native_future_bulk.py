# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-window target preparation using compact FK slices and reusable reductions."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as arrow_compute
import pyarrow.parquet as pq

from tfm.contracts.graph import STATIC_TIME
from tfm.contracts.relational import RelationalForeignKey, RelationalTable
from tfm.data.native_future_reductions import diskgraph_reductions
from tfm.data.prepared_future_source import PreparedFutureSource

if TYPE_CHECKING:
    from tfm.data.native_source import NativeSourceFiles

Direction = tuple[RelationalForeignKey, bool, str, str, str]
CategoryCount = tuple[str, str, int]
TargetRow = tuple[str, list[float], list[bool], int, list[CategoryCount]]
WORKERS = 8
BLOCK = 65_536
FLOAT64_EPSILON = np.finfo(np.float64).eps
FLOAT32_EPSILON = np.finfo(np.float32).eps
pc: Any = arrow_compute


def _blocks(cursor: Any) -> Iterator[np.ndarray]:
    while rows := cursor.fetchmany(BLOCK):
        yield np.asarray(rows, dtype=np.int64)


@dataclass(frozen=True)
class _Rows:
    offsets: np.ndarray
    codes: np.ndarray
    available: np.ndarray

    def selection(self, parent: int) -> slice:
        return slice(int(self.offsets[parent]), int(self.offsets[parent + 1]))

    def __getitem__(self, parent: int) -> np.ndarray:
        return self.codes[self.selection(parent)]


def _rows(size: int, parent: np.ndarray, child: np.ndarray, known: np.ndarray) -> _Rows:
    offsets = np.empty(size + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(np.bincount(parent, minlength=size), out=offsets[1:])
    return _Rows(offsets, child, known)


class _Index:
    def __init__(
        self,
        source: NativeSourceFiles | PreparedFutureSource,
        tables: Mapping[str, RelationalTable],
        directions: Sequence[Direction],
        cutoff: int,
        end: int,
    ) -> None:
        db = source.connection
        self.event, self.available, ranks = {}, {}, {}
        for table in tables:
            if isinstance(source, PreparedFutureSource):
                self.event[table], self.available[table], ranks[table] = source.table_index(table)
                continue
            size = source.counts[table]
            event, available, rank = (np.empty(size, dtype=np.int64) for _ in range(3))
            offset = 0
            cursor = db.execute(
                "SELECT code, COALESCE(event_us,?), COALESCE(available_us,?) "
                "FROM identities WHERE table_name=? ORDER BY source_key",
                (STATIC_TIME, STATIC_TIME, table),
            )
            for chunk in _blocks(cursor):
                code, event_us, available_us = chunk.T
                event[code], available[code] = event_us, available_us
                rank[code] = np.arange(offset, offset + len(code))
                offset += len(code)
            if offset != size:
                raise ValueError(f"{table}: future target registry differs from source row count")
            self.event[table], self.available[table], ranks[table] = event, available, rank

        self.membership, self.terminal = {}, {}
        self.outgoing: dict[str, list[Direction]] = {name: [] for name in tables}
        previous_role = None
        empty = np.empty(0, dtype=np.int64)
        role_rows = (empty, empty, empty)
        for direction in directions:
            role, forward, start, stop, _ = direction
            if role != previous_role:
                if isinstance(source, PreparedFutureSource):
                    role_rows = source.role_index(role, self.available[role.child], end)
                else:
                    cursor = db.execute(
                        "SELECT parent, child, COALESCE(available_us,?) FROM links "
                        "WHERE role=? AND COALESCE(available_us,?)<=?",
                        (STATIC_TIME, role.name, STATIC_TIME, end),
                    )
                    chunks = list(_blocks(cursor))
                    links = np.concatenate(chunks) if chunks else np.empty((0, 3), dtype=np.int64)
                    role_rows = (links[:, 0], links[:, 1], links[:, 2])
                    del chunks
                previous_role = role
            owners, dependants, link_available = role_rows
            parent, child = (owners, dependants) if forward else (dependants, owners)
            size = source.counts[start]
            event = self.event[stop][child]
            node_available = self.available[stop][child]
            # Complement preserves descending order even for the minimum int64.
            order = np.lexsort((ranks[stop][child], ~event, parent))
            members = order[node_available[order] <= end]
            self.membership[direction] = _rows(
                size, parent[members], child[members], np.empty(0, dtype=np.int64)
            )
            self.outgoing[start].append(direction)
            if not tables[stop].immutable:
                terminals = order[(event[order] > cutoff) & (event[order] <= end)]
                self.terminal[direction] = _rows(
                    size,
                    parent[terminals],
                    child[terminals],
                    np.maximum(link_available[terminals], node_available[terminals]),
                )

    def shells(
        self, root: str, code: int, end: int, depth: int, fanout: int
    ) -> list[dict[str, np.ndarray]]:
        if not 0 <= code < len(self.available[root]) or self.available[root][code] > end:
            raise ValueError("Future root is missing or unavailable at the window end")
        shells = [{root: np.array([code], dtype=np.int64)}]
        visited = {root: {code}}
        for _ in range(depth - 1):
            candidates: dict[str, list[np.ndarray]] = {}
            for table, parents in shells[-1].items():
                for direction in self.outgoing[table]:
                    rows = self.membership[direction]
                    candidates.setdefault(direction[3], []).extend(
                        rows[int(parent)][:fanout] for parent in parents
                    )
            layer = {}
            for table, pieces in candidates.items():
                seen = visited.setdefault(table, set())
                codes = [
                    int(code) for code in np.unique(np.concatenate(pieces)) if code not in seen
                ]
                if codes:
                    seen.update(codes)
                    layer[table] = np.asarray(codes, dtype=np.int64)
            shells.append(layer)
        return shells


def _array(path: Any, column: str) -> pa.ChunkedArray:
    return pq.ParquetFile(path).read(columns=[column])[column]


def _categories(
    column: pa.ChunkedArray,
    *,
    binary: bool = False,
) -> tuple[np.ndarray, tuple[str, ...]]:
    # Encode chunks before concatenating indices. UTF-8 data may exceed the
    # 32-bit offsets of one StringArray even when every input chunk is valid.
    dtype = column.type.value_type if pa.types.is_dictionary(column.type) else column.type
    if pa.types.is_null(dtype) and not binary:
        return np.full(len(column), -1, dtype=np.int32), ()
    values: Any = column
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        values = column.cast(pa.large_string())
    elif pa.types.is_dictionary(column.type):
        values = column.cast(dtype)
    if binary and not pa.types.is_boolean(values.type):
        if not (pa.types.is_integer(values.type) or pa.types.is_floating(values.type)):
            raise ValueError(
                "Prepared binary categorical fields require numeric or boolean storage"
            )
        values = pc.if_else(pc.is_finite(values), values, None)
        observed = pc.drop_null(values)
        known = pc.is_in(observed, value_set=pa.array([0, 1], type=values.type))
        if len(observed) and not pc.all(known).as_py():
            raise ValueError("Prepared binary categorical fields require finite values in {0, 1}")
        values = pc.cast(values, pa.bool_())
    if not len(values):
        return np.empty(0, dtype=np.int32), ()
    encoded = values.dictionary_encode().unify_dictionaries().combine_chunks()
    words = tuple(str(value) for value in encoded.dictionary.to_pylist())
    return encoded.indices.fill_null(-1).to_numpy(), words


def _histogram(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.unique(codes[codes >= 0], return_counts=True)


def _merge_histograms(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    if len(parts) == 1:
        return parts[0]
    codes, count = (np.concatenate(values) for values in zip(*parts, strict=True))
    unique, positions = np.unique(codes, return_inverse=True)
    return unique, np.bincount(positions, weights=count).astype(np.int64)


def _reduce(column: np.ndarray) -> tuple[float, ...]:
    values = column[np.isfinite(column)]
    n = len(values)
    if not n:
        return (0.0,) * 6
    total = math.fsum(values)
    mean = total / n
    spread = math.fsum((values - mean) ** 2) if n > 1 else 0.0
    return float(n), total, mean, float(values.min()), float(values.max()), spread


def _pool(parts: np.ndarray) -> tuple[float, ...]:
    parts = parts[parts[:, 0] > 0]
    if not len(parts):
        return (0.0,) * 6
    counts, totals, means, lows, highs, spreads = parts.T
    n = float(counts.sum())
    total = math.fsum(totals)
    mean = total / n
    m2 = math.fsum(spreads + counts * (means - mean) ** 2)
    return (
        n,
        total,
        mean,
        float(lows.min()),
        float(highs.max()),
        math.sqrt(m2 / (n - 1)) if n > 1 else 0.0,
    )


def _statistics(column: np.ndarray) -> tuple[float, ...]:
    n, total, mean, low, high, m2 = _reduce(column)
    return n, total, mean, low, high, math.sqrt(m2 / (n - 1)) if n > 1 else 0.0


def bulk_targets(
    source: NativeSourceFiles | PreparedFutureSource,
    *,
    root: str,
    tables: Mapping[str, RelationalTable],
    directions: Sequence[Direction],
    groups: Sequence[tuple[int, Direction]],
    targets: Mapping[str, tuple[tuple[str, str], ...]],
    anchors: Sequence[tuple[str, int]],
    cutoff: int,
    end: int,
    depth: int,
    fanout: int,
    delay: int,
    categorical: bool,
    snapshot: Any,
) -> Iterator[TargetRow]:
    """Prepare one closed window without SQL in the per-anchor loop."""
    source.assert_direct_sources()
    index = _Index(source, tables, directions, cutoff, end)
    terminal_tables = {direction[3] for _, direction in groups}
    numbers = {
        name: {
            field: _array(source.source.files[name], tables[name].numeric[field])
            .to_numpy()
            .astype(np.float64, copy=False)
            for _, field in targets[name]
        }
        for name in terminal_tables
    }
    binary = source.binary_categorical if isinstance(source, PreparedFutureSource) else frozenset()
    categories = (
        {
            name: {
                alias: _categories(
                    _array(source.source.files[name], column),
                    binary=(name, alias) in binary,
                )
                for alias, column in tables[name].categorical.items()
            }
            for name in terminal_tables
        }
        if categorical
        else {}
    )

    def membership(anchor: tuple[str, int]) -> list[dict[str, np.ndarray]]:
        return index.shells(root, anchor[1], end, depth, fanout)

    # Identify the distinct parent rows required by any anchor before reducing.
    needed = {name: np.zeros(source.counts[name], dtype=bool) for name in tables}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        shells = []
        anchor_iter = iter(anchors)
        while block := list(islice(anchor_iter, 1024)):
            for layers in pool.map(membership, block):
                shells.append(layers)
                for layer in layers:
                    for name, codes in layer.items():
                        needed[name][codes] = True
        reductions = diskgraph_reductions(
            source.source,
            {name: np.flatnonzero(mask) for name, mask in needed.items()},
            index.available,
            index.event,
            index.terminal,
            numbers,
            cutoff=cutoff,
            end=end,
            snapshot=snapshot,
            workers=WORKERS,
        )
        empty = np.empty(0, dtype=np.int64)

        @lru_cache(maxsize=16_384)
        def parent_numeric(direction: Direction, parent: int, field: str) -> tuple[float, ...]:
            return _reduce(numbers[direction[3]][field][index.terminal[direction][parent]])

        @lru_cache(maxsize=16_384)
        def parent_histogram(
            direction: Direction, parent: int, alias: str
        ) -> tuple[np.ndarray, np.ndarray]:
            codes, _ = categories[direction[3]][alias]
            return _histogram(codes[index.terminal[direction][parent]])

        def row(item: tuple[tuple[str, int], list[dict[str, np.ndarray]]]) -> TargetRow:
            (sample_id, _), layers = item
            values, valid, counts = [], [], []
            available = end + delay
            for hop, direction in groups:
                _, forward, start, stop, name = direction
                parents = layers[hop - 1].get(start, empty)
                terminal = index.terminal[direction]
                slices = [terminal.selection(int(parent)) for parent in parents]
                count = sum(part.stop - part.start for part in slices)
                unique = empty
                if count:
                    available = max(
                        available,
                        max(
                            int(terminal.available[part].max())
                            for part in slices
                            if part.stop > part.start
                        )
                        + delay,
                    )
                    if not forward:
                        unique = np.unique(
                            np.concatenate([terminal.codes[part] for part in slices])
                        )
                        count = len(unique)
                values.append(float(count))
                valid.append(True)
                for _, field in targets[stop]:
                    if count and forward:
                        reduced = reductions.get((direction, field))
                        parts = (
                            np.asarray([parent_numeric(direction, int(p), field) for p in parents])
                            if reduced is None
                            else reduced.for_codes(parents)
                        )
                        stats = _pool(parts)
                        n, total, _, low, high, std = stats
                        # Re-read the terminal values when roundoff at their
                        # scale can affect the published float32 sum or spread.
                        resolution = FLOAT64_EPSILON * max(abs(low), abs(high)) / FLOAT32_EPSILON
                        cancellation = low < 0 < high and abs(total) <= n * resolution
                        tight_spread = low != high and std <= resolution
                        if cancellation or tight_spread:
                            if not len(unique):
                                unique = np.concatenate([terminal.codes[part] for part in slices])
                            stats = _statistics(numbers[stop][field][unique])
                    elif count:
                        stats = _statistics(numbers[stop][field][unique])
                    else:
                        stats = (0.0,) * 6
                    n = stats[0]
                    values.extend(stats)
                    valid.extend((True, not count or n > 0, n > 0, n > 0, n > 0, n > 1))
                if count and categorical:
                    for alias, (codes, words) in categories[stop].items():
                        keys, frequencies = (
                            _merge_histograms(
                                [parent_histogram(direction, int(p), alias) for p in parents]
                            )
                            if forward
                            else _histogram(codes[unique])
                        )
                        label = f"{hop}/{start}/{name}/{stop}/categorical:{alias}"
                        counts.extend(
                            (label, words[k], int(n))
                            for k, n in zip(keys, frequencies, strict=True)
                        )
            return sample_id, values, valid, available, counts

        items = iter(zip(anchors, shells, strict=True))
        while block := list(islice(items, 256)):
            yield from pool.map(row, block)
    source.assert_direct_sources()
