# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cached native terminal identities with reference-equivalent global reductions.

Native row retrieval is batched once per relation/parent/window. Reductions
consume the deduplicated union, avoiding rounded parent moments and preserving
per-field finite counts. Future rows remain label-only, never encoder inputs.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as arrow_compute
import pyarrow.parquet as pq

from tfm.contracts.graph import STATIC_TIME
from tfm.data.native_source import NativeSourceFiles
from tfm.data.native_spec import native_schema
from tfm.data.native_targets import NativeFutureTargets
from tfm.extras.kumo_pytorch import native_api

pc: Any = arrow_compute


class DiskGraphFutureTargets(NativeFutureTargets):
    """Opt-in exact future targets reusing an existing native graph index.

    Supports arbitrary finite numeric values and per-field missingness. Native
    one-hop rows are uncapped; graph depth and intermediate fanout retain the
    reference recipe. Independent clocks and self-relations use cached SQL row
    selection. ``cache_bytes`` bounds retained terminal arrays, not the largest
    individual uncapped API response. Numeric columns are temporary disk-backed
    float64 arrays, so their full size need not remain resident in RAM.

    ``cutoffs`` optionally limits numeric loading to the union of requested
    windows; other cutoffs are then rejected. ``verify_samples`` compares the
    first samples at each cutoff with the SQLite reference implementation;
    this loads its SQLite numeric store once and is included in preparation
    timing. ``progress`` receives completed labels and elapsed seconds.
    """

    def __init__(
        self,
        source: NativeSourceFiles,
        *,
        index_path: Path,
        root: str,
        depth: int,
        fanout: int,
        horizon_us: int,
        observed_through_us: int,
        partition_end_us: int,
        label_delay_us: int = 0,
        cutoffs: tuple[int, ...] | None = None,
        cache_bytes: int = 256 * 1024**2,
        adjacency_entries: int = 200_000,
        terminal_entries: int = 100_000,
        request_batch_size: int = 16,
        verify_samples: int = 3,
        progress: Callable[[int, float], None] | None = None,
    ) -> None:
        if (
            cache_bytes < 0
            or adjacency_entries < 0
            or terminal_entries < 0
            or request_batch_size < 1
            or verify_samples < 0
        ):
            raise ValueError("Cache budgets/verification must be nonnegative; batch size positive")
        if (
            horizon_us % 1_000_000
            or cutoffs is not None
            and (not cutoffs or any(c % 1_000_000 for c in cutoffs))
        ):
            raise ValueError("Native terminal requests require whole-second cutoffs and horizons")
        self.cutoffs = None if cutoffs is None else frozenset(cutoffs)
        self._native_source = source
        self._numeric: dict[tuple[str, str], np.ndarray] = {}
        self._directory = TemporaryDirectory(prefix="future-numeric-", dir=source.directory)
        self._terminal: OrderedDict[tuple[str, bool, int, int, int], tuple[np.ndarray, int]] = (
            OrderedDict()
        )
        self._entries = terminal_entries
        self._bytes, self._budget = 0, cache_bytes
        self._requests, self._verify = request_batch_size, verify_samples
        self._checked: dict[int, int] = {}
        self.verified: list[dict[str, int]] = []
        self.completed, self.native_calls, self.sql_calls, self.cache_hits = 0, 0, 0, 0
        self._progress, self._started = progress, time.monotonic()
        self._native: Any = None
        self._specs: dict[str, Any] = {}
        self._adjacent = lru_cache(maxsize=adjacency_entries)(self._read_adjacent)
        db = source.connection
        try:
            db.execute("SAVEPOINT exact_future_setup")
        except BaseException:
            self._release()
            raise
        try:
            super().__init__(
                source,
                root=root,
                depth=depth,
                fanout=fanout,
                horizon_us=horizon_us,
                observed_through_us=observed_through_us,
                partition_end_us=partition_end_us,
                label_delay_us=label_delay_us,
                bulk=False,
            )
            self._load_numeric_fields()
            self._tables = {table.name: table for table in source.source.tables}
            self._api = native_api()
            schema = native_schema(source.source)
            engine = self._api.DiskGraphEngine.from_snapshot(
                SimpleNamespace(index_path=Path(index_path), id=None), num_threads=1
            )
            self._native = engine.open(None, schema)
        except BaseException:
            db.execute("ROLLBACK TO exact_future_setup")
            self._release()
            raise
        finally:
            db.execute("RELEASE exact_future_setup")

    def _load_numeric_fields(self) -> None:
        tables = {table.name: table for table in self.source.source.tables}
        self.source.assert_direct_sources()
        for name, aliases in self._numeric_fields.items():
            aliases = tuple(dict.fromkeys(aliases))
            if not aliases:
                continue
            table = tables[name]
            size = self.source.counts[name]
            if not size:
                for alias in aliases:
                    self._numeric[name, alias] = np.empty(0, dtype=np.float64)
                continue
            for alias in aliases:
                path = Path(self._directory.name) / f"column-{len(self._numeric)}.npy"
                values = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(size,))
                for begin in range(0, size, 262144):
                    values[begin : begin + 262144] = np.nan
                self._numeric[name, alias] = values
            columns = tuple(
                dict.fromkeys((*table.key, table.event_time, *(table.numeric[a] for a in aliases)))
            )
            for block in pq.ParquetFile(self.source.source.files[name]).iter_batches(
                columns=list(columns), batch_size=262144
            ):
                if self.cutoffs is not None:
                    clock = pc.cast(
                        pc.cast(block.column(table.event_time), pa.timestamp("us", tz="UTC")),
                        pa.int64(),
                    )
                    keep = pa.repeat(False, block.num_rows)
                    for cutoff in self.cutoffs:
                        keep = pc.or_(
                            keep,
                            pc.and_(
                                pc.greater(clock, cutoff),
                                pc.less_equal(clock, cutoff + self.horizon_us),
                            ),
                        )
                    block = block.filter(pc.fill_null(keep, False))
                codes = block.column(table.key[0]).to_numpy(zero_copy_only=False)
                if len(codes) and (codes.min() < 0 or codes.max() >= size):
                    raise ValueError("Normalized terminal identities must be dense row codes")
                for alias in aliases:
                    values = pc.cast(
                        block.column(table.numeric[alias]), pa.float64(), safe=False
                    ).to_numpy(zero_copy_only=False)
                    finite = np.where(np.isfinite(values), values, np.nan)
                    # SQLite REAL canonicalizes signed zero in the reference store.
                    finite[finite == 0] = 0.0
                    self._numeric[name, alias][codes] = finite
        self.source.assert_direct_sources()

    def _prepare_reference_numbers(self) -> None:
        # The constructor loaded the disk-backed numbers. Only the optional
        # reference verification needs SQLite's numeric store.
        self.source.assert_direct_sources()

    def _read_adjacent(self, role_name: str, forward: bool, node: int, end: int) -> tuple[int, ...]:
        role = self.roles[role_name]
        child = role.child if forward else role.parent
        source, target = ("parent", "child") if forward else ("child", "parent")
        return tuple(
            row[0]
            for row in self.db.execute(
                f"SELECT l.{target} FROM links l JOIN identities n ON n.table_name=? AND n.code=l.{target} WHERE l.role=? AND l.{source}=? AND COALESCE(l.available_us,{STATIC_TIME})<=? AND COALESCE(n.available_us,{STATIC_TIME})<=? ORDER BY COALESCE(n.event_us,{STATIC_TIME}) DESC,n.source_key ASC LIMIT ?",
                (child, role_name, node, end, end, self.fanout),
            )
        )

    def _cached_membership(self, code: int, end: int) -> dict[tuple[str, int], int]:
        row = self.db.execute(
            "SELECT available_us FROM identities WHERE table_name=? AND code=?", (self.root, code)
        ).fetchone()
        if row is None or row[0] is not None and row[0] > end:
            raise ValueError("Future root is missing or unavailable at the window end")
        distances = {(self.root, code): 0}
        queue = deque(distances)
        while queue:
            table, node = queue.popleft()
            distance = distances[table, node]
            if distance >= self.depth - 1:
                continue
            for role, forward, parent, child, _ in self.directed:
                if parent == table:
                    for other in self._adjacent(role.name, forward, node, end):
                        key = child, other
                        if key not in distances:
                            distances[key] = distance + 1
                            queue.append(key)
        return distances

    def _supports(self, role_name: str, forward: bool) -> bool:
        role = self.roles[role_name]
        table = self._tables[role.child]
        return forward and role.parent != role.child and table.event_time == table.available_at

    def _spec(self, role_name: str) -> Any:
        if role_name not in self._specs:
            a, role = self._api, self.roles[role_name]
            table = self._tables[role.child]
            self._specs[role_name] = a.SampleSpec(
                a.EntitySpec(role.parent),
                events={
                    "terminal": a.EventSpec(
                        a.Rows(
                            (role_name,),
                            a.TimeWindow(table.event_time, -self.horizon_us // 1_000_000, 0),
                        ),
                        {"code": a.Field(table.key[0])},
                    )
                },
            )
        return self._specs[role_name]

    def _remember(
        self, key: tuple[str, bool, int, int, int], value: tuple[np.ndarray, int]
    ) -> None:
        size = value[0].nbytes
        if size > self._budget or not self._entries:
            return
        while self._terminal and (
            self._bytes + size > self._budget or len(self._terminal) >= self._entries
        ):
            _, old = self._terminal.popitem(last=False)
            self._bytes -= old[0].nbytes
        self._terminal[key] = value
        self._bytes += size

    def _retrieve(
        self, role_name: str, forward: bool, parents: list[int], cutoff: int, end: int
    ) -> list[tuple[np.ndarray, int]]:
        role = self.roles[role_name]
        child = role.child if forward else role.parent
        if not self.source.counts[child]:
            return [(np.empty(0, dtype=np.int64), STATIC_TIME) for _ in parents]
        result: dict[int, tuple[np.ndarray, int]] = {}
        for node in parents:
            key = role_name, forward, node, cutoff, end
            if key in self._terminal:
                self.cache_hits += 1
                self._terminal.move_to_end(key)
                result[node] = self._terminal[key]
        missing = [node for node in parents if node not in result]
        role = self.roles[role_name]
        child = role.child if forward else role.parent
        for begin in range(0, len(missing), self._requests):
            nodes = missing[begin : begin + self._requests]
            if self._supports(role_name, forward):
                requests = tuple(
                    self._api.SampleRequest(
                        str(node), node, datetime.fromtimestamp(end // 1_000_000, UTC)
                    )
                    for node in nodes
                )
                built = self._native.build(self._spec(role_name), requests)
                if len(built) != len(nodes):
                    raise ValueError("Native terminal batch changed cardinality")
                self.native_calls += 1
                for node, sample in zip(nodes, built, strict=True):
                    if sample.sample_id != str(node):
                        raise ValueError("Native terminal batch changed sample order")
                    codes = np.fromiter(
                        (int(event.fields[0].value) for event in sample.history.events),
                        dtype=np.int64,
                    )
                    result[node] = (codes, end)
            else:
                source, target = ("parent", "child") if forward else ("child", "parent")
                for node in nodes:
                    rows = self.db.execute(
                        f"SELECT n.code,MAX(COALESCE(n.available_us,{STATIC_TIME}),COALESCE(l.available_us,{STATIC_TIME})) FROM links l JOIN identities n ON n.table_name=? AND n.code=l.{target} WHERE l.role=? AND l.{source}=? AND COALESCE(l.available_us,{STATIC_TIME})<=? AND n.event_us>? AND n.event_us<=?",
                        (child, role_name, node, end, cutoff, end),
                    ).fetchall()
                    result[node] = (
                        np.fromiter((r[0] for r in rows), dtype=np.int64),
                        max((r[1] for r in rows), default=STATIC_TIME),
                    )
                    self.sql_calls += 1
            for node in nodes:
                codes, known = result[node]
                if len(codes) and (codes.min() < 0 or codes.max() >= self.source.counts[child]):
                    raise ValueError("Native terminal row code is outside source bounds")
                self._remember((role_name, forward, node, cutoff, end), (codes, known))
        return [result[node] for node in parents]

    def _raw(
        self, code: int, cutoff: int, *, sample_id: str | None = None
    ) -> tuple[list[float], list[bool], int]:
        if self.cutoffs is not None and cutoff not in self.cutoffs:
            raise ValueError("Cutoff is outside the declared numeric windows")
        end = cutoff + self.horizon_us
        if end > self.observed_us:
            raise ValueError("Incomplete future window beyond declared source coverage")
        distances = self._cached_membership(code, end)
        values: list[float] = []
        valid: list[bool] = []
        available = end + self.delay
        for hop, (role, forward, parent, child, _) in self.groups:
            parents = [
                node
                for (table, node), distance in distances.items()
                if table == parent and distance == hop - 1
            ]
            parts = self._retrieve(role.name, forward, parents, cutoff, end)
            codes = (
                np.unique(np.concatenate([part[0] for part in parts]))
                if parts
                else np.empty(0, dtype=np.int64)
            )
            count = len(codes)
            available = max(
                available, max((part[1] + self.delay for part in parts), default=available)
            )
            values.append(float(count))
            valid.append(True)
            for _, field in self.targets[child]:
                numbers = self._numeric[child, field][codes]
                numbers = numbers[np.isfinite(numbers)]
                n = len(numbers)
                total = math.fsum(numbers)
                mean = total / n if n else 0.0
                variance = (
                    math.fsum((float(value) - mean) ** 2 for value in numbers) / (n - 1)
                    if n > 1
                    else 0.0
                )
                values.extend(
                    (
                        float(n),
                        total,
                        mean,
                        float(numbers.min()) if n else 0.0,
                        float(numbers.max()) if n else 0.0,
                        math.sqrt(variance),
                    )
                )
                valid.extend((True, not count or n > 0, n > 0, n > 0, n > 0, n > 1))
        if available > self.observed_us:
            raise ValueError("Target availability exceeds declared source coverage")
        result = values, valid, available
        checked = self._checked.get(cutoff, 0)
        if checked < self._verify:
            self._native_source.ensure_numbers(self._numeric_fields)
            expected = NativeFutureTargets._raw(self, code, cutoff, sample_id=sample_id)
            if result != expected:
                raise ValueError("Native future targets differ from the reference")
            self._checked[cutoff] = checked + 1
            self.verified.append({"root": code, "cutoff": cutoff})
        self.completed += 1
        if self._progress is not None:
            self._progress(self.completed, time.monotonic() - self._started)
        return result

    def profile(self) -> dict[str, Any]:
        """Return preparation counters without exposing source values or identities."""
        return {
            "backend": "diskgraph-exact-terminal-rows-v1",
            "completed": self.completed,
            "native_calls": self.native_calls,
            "sql_terminal_calls": self.sql_calls,
            "cache_hits": self.cache_hits,
            "cached_terminal_bytes": self._bytes,
            "cached_terminal_entries": len(self._terminal),
            "numeric_disk_bytes": sum(value.nbytes for value in self._numeric.values()),
            "adjacency_cache": self._adjacent.cache_info()._asdict(),
            "verified_samples": len(self.verified),
            "seconds": time.monotonic() - self._started,
        }

    def _release(self) -> None:
        if self._native is not None:
            self._native.close()
            self._native = None
        self._terminal.clear()
        self._bytes = 0
        self._adjacent.cache_clear()
        for array in self._numeric.values():
            if isinstance(array, np.memmap):
                mapping: Any = array
                mapping._mmap.close()
        self._numeric.clear()
        self._directory.cleanup()

    def close(self) -> None:
        self._release()
        super().close()
