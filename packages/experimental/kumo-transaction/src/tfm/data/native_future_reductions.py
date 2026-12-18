# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bulk DiskGraph reductions for distinct parent rows on an existing index."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tfm.extras.kumo_pytorch import native_api

if TYPE_CHECKING:
    from tfm.contracts.table_source import TableSource
    from tfm.data.native_future_bulk import Direction, _Rows

logger = logging.getLogger(__name__)
OPS = ("sum", "mean", "min", "max", "var_sample")
SECOND = 1_000_000


@dataclass(frozen=True)
class ParentStatistics:
    codes: np.ndarray
    values: np.ndarray

    def for_codes(self, codes: np.ndarray) -> np.ndarray:
        positions = np.searchsorted(self.codes, codes)
        if np.any(positions >= len(self.codes)) or not np.array_equal(self.codes[positions], codes):
            raise ValueError("Future membership is missing a reduced parent")
        return self.values[positions]


def _deliver(
    api: Any,
    engine: Any,
    contract: Any,
    path: Path,
    parents: np.ndarray,
    end: int,
    columns: tuple[str, ...],
) -> dict[str, np.ndarray]:
    pq.write_table(
        pa.table(
            {
                "id": parents,
                "cutoff": pa.array(
                    np.full(len(parents), end + SECOND, dtype=np.int64),
                    type=pa.timestamp("us", tz="UTC"),
                ),
            }
        ),
        path,
    )
    anchors = api.AnchorTable(
        api.Parquet(str(path)), entity_id="id", as_of_time="cutoff", sample_id="id"
    )
    result = {column: np.full(len(parents), np.nan) for column in columns}
    seen = np.zeros(len(parents), dtype=bool)
    with (
        api.prepare(contract, None, engine) as plan,
        plan.materialize(anchors, fit_split=None) as task,
    ):
        for batch in task.batches(
            batch_size=1024, shuffle=False, drop_last=False, output_format="model"
        ):
            ids = np.asarray(batch.metadata["sample_ids"], dtype=np.int64)
            slots = np.searchsorted(parents, ids)
            if (
                np.any(slots >= len(parents))
                or not np.array_equal(parents[slots], ids)
                or len(np.unique(slots)) != len(slots)
                or seen[slots].any()
            ):
                raise ValueError("Malformed native future-parent reduction delivery")
            for name, column in batch.inputs["stats"].items():
                result[name][slots] = np.where(
                    column["valid"].numpy(), column["values"].numpy(), np.nan
                )
            seen[slots] = True
    if not seen.all():
        raise ValueError("Native future-parent reduction omitted anchors")
    return result


def diskgraph_reductions(
    source: TableSource,
    needed: dict[str, np.ndarray],
    available: dict[str, np.ndarray],
    event: dict[str, np.ndarray],
    terminal: dict[Direction, _Rows],
    numbers: dict[str, dict[str, np.ndarray]],
    *,
    cutoff: int,
    end: int,
    snapshot: Any,
    workers: int,
) -> dict[tuple[Direction, str], ParentStatistics]:
    """Share one native reduction per forward role, parent, and fixed window.

    Independent event and availability clocks use the indexed array reducer.
    Reverse roles also use arrays so pooling can deduplicate shared terminals.
    """
    if snapshot is None or (end - cutoff) % SECOND:
        return {}
    api = native_api()
    engine = api.DiskGraphEngine.from_snapshot(snapshot, num_threads=workers)
    schema = engine.schema
    tables = {table.name: table for table in source.tables}
    schema_tables = {table.name for table in schema.tables}
    indexed_roles = {role.name for role in schema.relations}
    result = {}
    with TemporaryDirectory(prefix="tfm-future-parent-anchors-") as directory:
        for i, (direction, rows) in enumerate(terminal.items()):
            role, forward, start, stop, _ = direction
            parents = needed[start]
            clock = tables[stop].event_time
            if (
                not forward
                or start == stop
                or not len(parents)
                or not numbers[stop]
                or not clock
                or start not in schema_tables
                or stop not in schema_tables
                or role.name not in indexed_roles
                or not np.array_equal(event[stop], available[stop])
            ):
                continue
            path = Path(directory) / f"{i}.parquet"
            window = api.TimeWindow(clock, start=-(end - cutoff) // SECOND - 1, stop=-1)
            future = api.Rows((role.name,), time=window)
            expressions = {"rows": api.Aggregate(future, "count")}
            left, right = rows.offsets[parents], rows.offsets[parents + 1]
            max_count = int((right - left).max())
            if not max_count:
                continue
            fields = tuple(
                field
                for field, values in numbers[stop].items()
                # Native integer sums have a finite accumulator. The array
                # reducer handles source values outside that bound.
                if np.abs(values[np.isfinite(values)]).max(initial=0) < 2**63 / max_count
            )
            if not fields:
                continue
            for j, field in enumerate(fields):
                column = tables[stop].numeric[field]
                for op in OPS:
                    expressions[f"c{j}_{op}"] = api.Aggregate(future, op, column)
            contract = api.DataLoaderSpec(
                schema,
                api.SampleSpec(
                    api.EntitySpec(start, available_from=tables[start].available_at),
                    entity_values=expressions,
                ),
                api.BatchSpec(
                    inputs={
                        "stats": api.Input(
                            api.EntitySource(),
                            api.Fields(tuple(api.Encode(name, api.Raw()) for name in expressions)),
                            api.Separate(),
                        )
                    },
                    batching=api.Batching(max_samples=1024),
                ),
            )
            try:
                columns = _deliver(api, engine, contract, path, parents, end, tuple(expressions))
            except api.ValidationError as exc:
                logger.debug("Using indexed future reductions for role %s: %s", role.name, exc)
                continue
            if not np.array_equal(columns["rows"], right - left):
                logger.debug(
                    "Using indexed future reductions for role %s with different eligibility",
                    role.name,
                )
                continue
            for j, field in enumerate(fields):
                finite = np.flatnonzero(np.isfinite(numbers[stop][field][rows.codes]))
                n = np.searchsorted(finite, right) - np.searchsorted(finite, left)
                numeric = np.column_stack([n, *(columns[f"c{j}_{op}"] for op in OPS)])
                populated = n > 0
                repeated = n > 1
                if (
                    not np.isfinite(numeric[populated, 1:5]).all()
                    or not np.isfinite(numeric[repeated, 5]).all()
                    or (numeric[repeated, 5] < 0).any()
                ):
                    continue
                numeric[:, 5] = np.where(repeated, numeric[:, 5] * (n - 1), 0.0)
                result[direction, field] = ParentStatistics(parents, numeric)
    return result
