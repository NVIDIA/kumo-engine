# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact snapshots over an open DiskGraph source."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from kumo.pytorch.contract.schema import table_clock

if TYPE_CHECKING:
    from kumo.pytorch.engines.diskgraph import DiskGraphSource


@dataclass(frozen=True)
class HistoricalTable:
    columns: dict[str, pa.Array]
    visible: np.ndarray
    age: np.ndarray


class HistoricalRows:
    """Read uncapped one-hop relations and columns directly from a bound index.

    Visibility is computed from the declared availability clock, with a strict
    upper bound. Every path step filters its destination before it can be used
    as an intermediate. A relation is a foreign key on an available row. If
    relationship availability differs from row availability, represent the
    relationship as a table with its own clock.
    """

    def __init__(self, source: DiskGraphSource, cutoff: datetime, batch_size: int) -> None:
        self.source = source
        self.cutoff = cutoff
        self.batch_size = batch_size
        metadata = json.loads(Path(source._index_path, "index_metadata.json").read_text())
        self.sizes: dict[str, int] = {}
        for table in metadata["node_types"]:
            size = 0
            for shard in table["shards"]:
                start, stop = shard["min_id"], shard["max_id"]
                if stop < start:
                    continue
                if size != start:
                    raise ValueError(f"{table['name']!r} is not a dense DiskGraph node table")
                size = stop + 1
            self.sizes[table["name"]] = size
        stats_path = Path(source._index_path, "ingest_stats.json")
        if stats_path.exists():
            counts = json.loads(stats_path.read_text())["stats"].get("source_rows_by_table", {})
            for table, rows in counts.items():
                if table in self.sizes and rows != self.sizes[table]:
                    raise ValueError(f"Historical bank requires an index with all {table!r} rows")
        self.tables: dict[str, HistoricalTable] = {}
        self._adjacency: dict[tuple[str, bool], tuple[np.ndarray, np.ndarray]] = {}

    def project(
        self, table: str, columns: tuple[str, ...], nodes: np.ndarray | None = None
    ) -> dict[str, pa.Array]:
        size = self.sizes[table] if nodes is None else len(nodes)
        chunks: dict[str, list[pa.Array]] = {column: [] for column in columns}
        if columns:
            for start in range(0, max(1, size), self.batch_size):
                stop = min(size, start + self.batch_size)
                batch = list(range(start, stop)) if nodes is None else nodes[start:stop].tolist()
                values = self.source._feature_arrays(table, batch, columns)
                for column, array in values.items():
                    if len(array) != len(batch):
                        raise ValueError(f"Incomplete DiskGraph projection for {table}.{column}")
                    chunks[column].append(array)
        return {column: pa.concat_arrays(arrays) for column, arrays in chunks.items()}

    def read(self, table: str, columns: tuple[str, ...]) -> HistoricalTable:
        clock = table_clock(self.source._tables[table])
        if clock is not None:
            columns = tuple(dict.fromkeys((*columns, clock)))
        size = self.sizes[table]
        data = self.project(table, columns)
        if clock is None:
            visible = np.ones(size, dtype=bool)
            age = np.zeros(size, dtype=np.int64)
        else:
            dtype = data[clock].type
            unit = "ns" if pa.types.is_timestamp(dtype) and dtype.unit == "ns" else "us"
            stamps = pc.cast(data[clock], pa.timestamp(unit, tz="UTC"))
            visible = pc.fill_null(pc.less(stamps, self.cutoff), False).to_numpy(
                zero_copy_only=False
            )
            age = -relative_days(stamps, self.cutoff)
        result = HistoricalTable(data, visible, age)
        self.tables[table] = result
        return result

    def follow(
        self, relation: str, forward: bool, nodes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return input positions and visible destination IDs, retaining occurrences."""
        key = relation, forward
        if key not in self._adjacency:
            self._adjacency[key] = (
                self._read_forward(relation) if forward else self._reverse(relation)
            )
        offsets, targets = self._adjacency[key]
        start = offsets[nodes]
        lengths = offsets[nodes + 1] - start
        positions = np.repeat(np.arange(len(nodes), dtype=np.int64), lengths)
        within = np.arange(len(positions), dtype=np.int64) - np.repeat(
            np.cumsum(lengths) - lengths, lengths
        )
        return positions, targets[start[positions] + within]

    def _reverse(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        # A declared foreign key gives each child at most one parent. Build
        # the reverse view from the same filtered edges in one vectorized pass.
        existing = self._adjacency.get((name, True))
        offsets, children = self._read_forward(name) if existing is None else existing
        dest = self.source._relations[name].right_table
        parents = np.full(self.sizes[dest], -1, dtype=np.int64)
        parents[children] = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        present = parents >= 0
        return np.concatenate(([0], np.cumsum(present))), parents[present]

    def _read_forward(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        relation = self.source._relations[name]
        origin, dest = relation.left_table, relation.right_table
        physical = self.source._relation_mapping[name]["forward"]
        visible = self.tables[dest].visible
        plan = json.dumps(
            {
                "frames": [
                    {
                        "name": "neighbors",
                        "root_type": origin,
                        "path": [{"relation": physical, "destination_type": dest}],
                        "time_column": None,
                        "distinct": False,
                        "columns": [],
                    }
                ],
                "sequences": [
                    {
                        "name": "neighbors",
                        "frame": "neighbors",
                        "columns": [],
                        "order": "ascending",
                        "limit": None,
                    }
                ],
            }
        )
        size = self.sizes[origin]
        degrees = np.zeros(size, dtype=np.int64)
        parts = []
        roots = np.flatnonzero(self.tables[origin].visible)
        if visible.any():
            for start in range(0, len(roots), self.batch_size):
                seeds = roots[start : start + self.batch_size]
                result = self.source._sampler.query_temporal(
                    {origin: seeds.tolist()},
                    {origin: [0] * len(seeds)},
                    plan,
                    output_format="model",
                )["sequences"][0]
                offsets = np.asarray(result["offsets"], dtype=np.int64)
                targets = np.asarray(result["node_ids"], dtype=np.int64)
                if len(offsets) != len(seeds) + 1 or offsets[-1] != len(targets):
                    raise ValueError(f"Incomplete DiskGraph adjacency for {name!r}")
                keep = visible[targets]
                prefix = np.concatenate(([0], np.cumsum(keep, dtype=np.int64)))
                degrees[seeds] = np.diff(prefix[offsets])
                parts.append(targets[keep])
        return np.concatenate(([0], np.cumsum(degrees))), (
            np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        )


def relative_days(values: pa.Array, cutoff: datetime) -> np.ndarray:
    """Compare UTC calendar days, including dates before the Unix epoch."""
    cutoff_day = (cutoff.astimezone(UTC).date() - datetime(1970, 1, 1).date()).days
    values = pc.cast(values, pa.date32(), safe=False)
    values = pc.cast(values, pa.int32()).to_numpy(zero_copy_only=False)
    return values - cutoff_day
