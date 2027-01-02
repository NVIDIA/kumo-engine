# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build full-history Kumo-Transaction aggregate inputs from a DiskGraph index."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from kumo.pytorch.contract.dtypes import arrow_float64
from kumo.pytorch.contract.schema import table_clock
from kumo.pytorch.engines.history_peers import Bridge, Hub, bridge_stats, hub_stats, peer_index
from kumo.pytorch.engines.history_rows import HistoricalRows, relative_days
from kumo.pytorch.engines.history_stats import decode, encode, historical_stats

if TYPE_CHECKING:
    from kumo.pytorch.engines.diskgraph import DiskGraphSource

Metadata = list[dict[str, Any]]
Block = tuple[np.ndarray, Metadata]


@dataclass(frozen=True)
class _Edge:
    parent: str
    child: str
    foreign_key: str
    name: str


_Route = tuple[_Edge, ...]


def _routes(root: str, edges: tuple[_Edge, ...], depth: int) -> dict[str, list[_Route]]:
    paths = defaultdict(list)
    queue: deque[tuple[str, _Route]] = deque([(root, ())])
    distances = {root: 0}
    while queue:
        terminal, path = queue.popleft()
        paths[terminal].append(path)
        next_hop = len(path) + 1
        if next_hop > depth:
            continue
        for edge in edges:
            if edge.parent == terminal and distances.get(edge.child, next_hop) >= next_hop:
                distances[edge.child] = next_hop
                queue.append((edge.child, (*path, edge)))
    return paths


def _text(root: str, path: _Route) -> str:
    return " / ".join((root, *(f"{step.child} via {step.foreign_key}" for step in path)))


def _keys(values: pa.Array) -> np.ndarray:
    if values.null_count or not (
        pa.types.is_integer(values.type)
        or pa.types.is_string(values.type)
        or pa.types.is_large_string(values.type)
    ):
        raise ValueError("Historical bank keys must be nonmissing integers or UTF-8 strings")
    keys = values.to_numpy(zero_copy_only=False)
    return keys.astype(str) if keys.dtype == object else keys


class _Bank:
    def __init__(
        self, rows: HistoricalRows, schema: Mapping[str, Any], root: str, depth: int
    ) -> None:
        self.rows, self.root, self.depth = rows, root, depth
        tables = {table["name"]: table for table in schema["tables"]}
        if len(tables) != len(schema["tables"]) or root not in tables:
            raise ValueError("Historical schema must contain unique tables and a root table")
        self.edges = tuple(
            sorted(
                (
                    _Edge(r["source"], r["destination"], r["destination_key"], r["name"])
                    for r in schema["relations"]
                ),
                key=lambda e: (e.parent, e.child, e.foreign_key),
            )
        )
        self.paths = _routes(root, self.edges, depth)
        self._validate_schema(tables, schema["relations"])
        one_hop = {edge.child for edge in self.edges if edge.parent == root}
        keyed = {root}
        if depth >= 4:
            keyed.update(edge.parent for edge in self.edges if edge.child in one_hop)
        self.fields: dict[str, list[tuple[str, str]]] = {}
        self.categories: dict[str, dict[str, list[str]]] = {}
        for name, table in tables.items():
            numeric = [(column, "numeric") for column in table["numeric"]]
            categorical = [(column, "category") for column in table["categorical"]]
            dates = [(column, "date") for column in table.get("dates", ())]
            if table["clock"] is not None:
                dates.append((table["clock"], "date"))
            fields = self.fields[name] = [*numeric, *categorical, *dates]
            sample_size = 500_000
            project_all = rows.sizes[name] <= sample_size
            columns = [column for column, kind in fields if project_all or kind != "category"]
            if name in keyed and table["key"] is not None:
                columns.append(table["key"])
            data = rows.read(name, tuple(columns))
            categories = self.categories[name] = {}
            if not categorical:
                continue
            category_names = tuple(column for column, _ in categorical)
            visible = np.flatnonzero(data.visible)[:sample_size]
            sample = (
                {column: pc.take(data.columns[column], visible) for column in category_names}
                if project_all
                else rows.project(name, category_names, visible)
            )
            for column, values in sample.items():
                found = pc.unique(values).drop_null()
                if 2 <= len(found) <= 12:
                    categories[column] = sorted(found.to_pylist())
            if not project_all:
                # Wide/high-cardinality categories only participate in
                # discovery. Avoid decoding their full indexed columns.
                data.columns.update(rows.project(name, tuple(categories)))
        self.tables = tables
        root_key = tables[root]["key"]
        if root_key is None:
            raise ValueError("Historical bank root requires a primary key")
        key_values = _keys(rows.tables[root].columns[root_key])
        visible_roots = np.flatnonzero(rows.tables[root].visible)
        self.roots = visible_roots[np.argsort(key_values[visible_roots], kind="stable")]
        self.ids = key_values[self.roots]
        if len(self.ids) == 0 or len(self.ids) > np.iinfo(np.int32).max:
            raise ValueError("Historical bank requires between 1 and 2**31 - 1 visible roots")

    def _validate_schema(self, tables: dict[str, Any], relations: list[dict[str, Any]]) -> None:
        source = self.rows.source
        excluded = defaultdict(set)
        seen = set()
        for relation in relations:
            name = relation["name"]
            native = source._relations.get(name)
            expected = (
                relation["source"],
                relation["source_key"],
                relation["destination"],
                relation["destination_key"],
            )
            if (
                name in seen
                or native is None
                or (native.left_table, native.left_key, native.right_table, native.right_key)
                != expected
                or tables[expected[0]]["key"] != expected[1]
            ):
                raise ValueError(
                    f"Historical relation {name!r} must bind a parent key and child FK"
                )
            seen.add(name)
            excluded[expected[0]].add(expected[1])
            excluded[expected[2]].add(expected[3])
        for name, table in tables.items():
            native = source._tables.get(name)
            if (
                native is None
                or native.primary_key != table["key"]
                or table_clock(native) != table["clock"]
            ):
                raise ValueError(f"Historical table {name!r} has a different key or clock")
            if table["key"] is not None:
                excluded[name].add(table["key"])
            features = (*table["numeric"], *table["categorical"], *table.get("dates", ()))
            if (
                len(set(features)) != len(features)
                or set(features) & (excluded[name] | {table["clock"]})
                or set(features) - set(native.columns)
            ):
                raise ValueError(f"Historical table {name!r} has invalid feature columns")
            for column in table["categorical"]:
                if native.columns[column].name != "string":
                    raise ValueError(f"Historical category {name}.{column} must be UTF-8")

    def _walk(self, path: _Route) -> tuple[np.ndarray, ...]:
        trace = (np.arange(len(self.ids), dtype=np.int64), self.roots)
        for edge in path:
            positions, nodes = self.rows.follow(edge.name, True, trace[-1])
            trace = (*(column[positions] for column in trace), nodes)
        return trace

    def _splits(self, terminal: str, path: _Route, trace: tuple[np.ndarray, ...]):
        split = []
        levels = [(1, path[0].child, 6)] if path else []
        if len(path) > 1 and self.rows.sizes[terminal] > 5_000_000:
            levels.append((len(path), terminal, 4))
        for index, name, cap in levels:
            options = [
                (len(values), column)
                for column, values in self.categories[name].items()
                if len(values) <= cap
            ]
            if options:
                _, column = min(options)
                data = pc.take(self.rows.tables[name].columns[column], trace[index + 1])
                # Code groups using lexical order, with a final slot for nulls.
                unique = pc.unique(data).drop_null()
                ordered = pc.take(unique, pc.sort_indices(unique))
                codes = pc.index_in(data, value_set=ordered)
                split.append((column, ordered.to_pylist(), pc.fill_null(codes, len(ordered))))
        if not split:
            yield "", slice(None)
            return
        sizes = tuple(len(values) + 1 for _, values, _ in split)
        if not len(trace[0]):
            return
        codes = np.ravel_multi_index(
            tuple(code.to_numpy(zero_copy_only=False) for _, _, code in split), sizes
        )
        for group in np.unique(codes):
            suffix = ""
            for level, (name, values, _) in zip(np.unravel_index(group, sizes), split, strict=True):
                value = values[level] if level < len(values) else "nan"
                suffix += f" with {name} = {value}"
            yield suffix, codes == group

    def _quantities(self, table: str, nodes: np.ndarray, large: bool):
        for column, kind in self.fields[table]:
            if kind == "category" and (large or column not in self.categories[table]):
                continue
            values = pc.take(self.rows.tables[table].columns[column], nodes)
            if kind == "numeric":
                yield column, kind, arrow_float64(values).to_numpy(zero_copy_only=False)
            elif kind == "date":
                yield (
                    f"{column} days relative to cutoff",
                    kind,
                    relative_days(values, self.rows.cutoff),
                )
            else:
                for value in self.categories[table][column]:
                    present = pc.cast(pc.equal(values, value), pa.float64())
                    yield f"{column} = {value}", kind, present.to_numpy(zero_copy_only=False)

    def _block(
        self, table: str, group: str, hops: int, roots: np.ndarray, nodes: np.ndarray, large: bool
    ) -> Block:
        age = self.rows.tables[table].age[nodes]
        values, metadata = [], []
        quantities = self._quantities(table, nodes, large)
        for label, kind, value in quantities:
            metadata.append(dict(field=label, kind=kind, group=group, hops=hops))
            values.append(historical_stats(roots, value, age, len(self.ids)))
        if not values:
            metadata.append(dict(field="row presence", kind="count", group=group, hops=hops))
            values.append(historical_stats(roots, np.ones(len(nodes)), age, len(self.ids)))
        return encode(np.stack(values, axis=1)), metadata

    def own(self) -> Iterator[Block]:
        minimum = 10 if len(self.ids) >= 100 else 1
        for terminal, options in self.paths.items():
            large = self.rows.sizes[terminal] > 5_000_000
            for path in options:
                prefix = _text(self.root, path)
                parents = {self.root, *(edge.parent for edge in path)}
                upward = (
                    edge
                    for edge in self.edges
                    if edge.child == terminal
                    and edge.parent not in parents
                    and self.tables[edge.parent]["clock"] is None
                    and len(path) < self.depth
                )
                trace = self._walk(path)
                for parent in (None, *upward):
                    if parent is None:
                        table, text, hops = terminal, prefix, len(path)
                        active, nodes = trace, trace[-1]
                    else:
                        table, text, hops = (
                            parent.parent,
                            f"{prefix} / {parent.parent} via {parent.foreign_key}",
                            len(path) + 1,
                        )
                        take, nodes = self.rows.follow(parent.name, False, trace[-1])
                        active = tuple(column[take] for column in trace)
                    for suffix, selected in self._splits(terminal, path, active):
                        roots = active[0][selected]
                        if (
                            len(roots) >= minimum
                            and np.count_nonzero(np.bincount(roots, minlength=len(self.ids)))
                            >= minimum
                        ):
                            yield self._block(
                                table, text + suffix, hops, roots, nodes[selected], large
                            )

    def peers(self) -> tuple[list[Bridge], list[Hub]]:
        bridges, hubs = [], []
        for terminal, options in sorted(self.paths.items()):
            compact = [path for path in options if 0 < len(path) <= 2]
            hub_edges = (
                [edge for edge in self.edges if edge.child == terminal and edge.parent != self.root]
                if self.depth >= 4
                else []
            )
            for i, path in enumerate(compact):
                others = (
                    [other for other in compact[i + 1 :] if len(path) + len(other) <= self.depth]
                    if self.tables[terminal]["key"] is not None
                    else []
                )
                attached_hubs = hub_edges if len(path) == 1 else []
                if not others and not attached_hubs:
                    continue
                actor, *_, end = self._walk(path)
                text = _text(self.root, path)
                for other in others:
                    right, *_, right_end = self._walk(other)
                    # A path consists of parent-key to child-FK steps. A
                    # terminal can therefore map to only one root per path.
                    _, left_pos, right_pos = np.intersect1d(
                        end, right_end, assume_unique=True, return_indices=True
                    )
                    a, p = actor[left_pos], right[right_pos]
                    keep = a != p
                    if keep.any():
                        pairs, count = np.unique(
                            np.column_stack((a[keep], p[keep])), axis=0, return_counts=True
                        )
                        role = f"{text} to peer via {_text(self.root, other)}"
                        bridges.append(
                            Bridge(role, len(path) + len(other), pairs[:, 0], pairs[:, 1], count)
                        )
                for edge in attached_hubs:
                    take, destinations = self.rows.follow(edge.name, False, end)
                    if not len(take):
                        continue
                    members = np.unique(np.column_stack((actor[take], destinations)), axis=0)
                    used_hubs, inverse, counts = np.unique(
                        members[:, 1], return_inverse=True, return_counts=True
                    )
                    if counts.max() > 1:
                        hub = self.rows.tables[edge.parent].columns[self.tables[edge.parent]["key"]]
                        keys = _keys(pc.take(hub, used_hubs))
                        rank = np.argsort(np.argsort(keys, kind="stable"), kind="stable")
                        role = f"{text} through {edge.parent} to peer"
                        hubs.append(Hub(role, members[:, 0], rank[inverse]))
        return bridges, hubs


def _peer_blocks(context, bridges: list[Bridge], hubs: list[Hub], depth: int) -> Iterator[Block]:
    for link in (*bridges, *hubs):
        usable = [
            (token, label, values)
            for token, label, values in context
            if token["hops"] + link.hops <= depth
        ]
        if isinstance(link, Bridge):
            directions = (
                (" forward", link.actor, link.peer, link.count),
                (" reverse", link.peer, link.actor, link.count),
                (
                    " both",
                    np.r_[link.actor, link.peer],
                    np.r_[link.peer, link.actor],
                    np.tile(link.count, 2),
                ),
            )
        else:
            directions = (("", link.actor, link.hub, None),)
        for direction, actor, peer, count in directions:
            for start in range(0, len(usable), 24):
                values, metadata = [], []
                for token, label, column in usable[start : start + 24]:
                    values.append(
                        hub_stats(actor, peer, column)
                        if count is None
                        else bridge_stats(actor, peer, count, column)
                    )
                    metadata.append(
                        dict(
                            field=f"{token['field']} {label}",
                            kind="peer",
                            group=f"{link.role}{direction}: {token['group']}",
                            hops=link.hops + token["hops"],
                        )
                    )
                yield encode(np.stack(values, axis=1)), metadata


def _save_block(path: Path, values: np.ndarray, metadata: Metadata) -> None:
    np.savez_compressed(path.with_suffix(".npz"), values=values)
    path.with_suffix(".json").write_text(json.dumps(metadata))


def compile_history_bank(
    source: DiskGraphSource,
    schema: Mapping[str, Any],
    cutoff: date,
    output: str | Path,
    *,
    batch_size: int = 32768,
) -> Path:
    """Write a checkpoint-compatible aggregate bank from an already-open index.

    Pass the serialized Kumo-Transaction graph schema. The index must bind its
    tables, availability clocks and parent-key to child-FK relations. One
    timezone-aware cutoff applies to the entire roster. Ordinary date features
    may be null. Availability clocks must describe when rows and their foreign
    keys became observable. Any independently available relation needs its own
    clocked table. Aggregates retain the full history. The peer slot limit
    applies only to the model's neighbor lists. Train-only fitting is left to
    the consumer of the bank.
    """
    if isinstance(cutoff, date) and not isinstance(cutoff, datetime):
        cutoff = datetime.combine(cutoff, time.min, UTC)
    if not isinstance(cutoff, datetime) or cutoff.utcoffset() is None:
        raise ValueError("Historical cutoff must be a timezone-aware datetime or date")
    cutoff = cutoff.astimezone(UTC)
    depth, fanout = schema["depth"], schema["fanout"]
    if not 1 <= depth <= 6 or fanout < 1 or batch_size < 1:
        raise ValueError(
            "Historical depth must be in [1, 6]; fanout and batch size must be positive"
        )
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    bank = _Bank(HistoricalRows(source, cutoff, batch_size), schema, schema["root"], depth)
    bridges, hubs = bank.peers()
    neighbors, frequency, roles = peer_index(bank.ids, bridges, hubs, min(fanout, 12))
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary) / "bank"
        stage.mkdir()
        np.save(stage / "ids.npy", bank.ids, allow_pickle=False)
        np.savez_compressed(
            stage / "neighbors.npz", neighbors=neighbors, frequency=frequency, roles=roles
        )
        context = []
        for index, (values, metadata) in enumerate(bank.own()):
            _save_block(stage / f"own-{index:03}", values, metadata)
            if (bridges or hubs) and metadata[0]["hops"] <= 2:
                for ordinal, token in enumerate(metadata):
                    if token["kind"] not in {"numeric", "date"}:
                        continue
                    for channel, label in ((1, "mean"), (6, "latest")):
                        column = decode(values[:, ordinal, channel])
                        if np.isfinite(column).sum() >= 1000 and np.nanstd(column) >= 1e-9:
                            context.append((token, label, column))
        for index, (values, metadata) in enumerate(_peer_blocks(context, bridges, hubs, depth)):
            _save_block(stage / f"peer-{index:03}", values, metadata)
        (stage / "bank.json").write_text(
            json.dumps({"cutoff": cutoff.isoformat(), "schema": dict(schema)}, indent=2) + "\n"
        )
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return output
