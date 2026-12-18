# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Column interventions over a whole split, for global explanations.

`Task.intervene` rewrites source data for every row of a table (a seeded
permutation of columns, a fixed value, a dropped table or relation) and builds
inference batches of one split's anchors over the rewritten data, exactly as
preparing on a physically rewritten copy would: windows, aggregates and the
fitted encoders all see the new values.

A permuted value always comes from a row dated at or before the as-of time of
every anchor that can see the row receiving it, by every clock the sample reads
the table by.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from kumo.pytorch.baselines import _epoch_seconds, _read_columns
from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.contract.sample import (
    SampleRequest,
    SampleSpec,
    destination_table,
)
from kumo.pytorch.contract.schema import DataSchema, table_clock
from kumo.pytorch.data.records import cutoff_to_epoch

__all__ = ["DropRelation", "DropTable", "Intervened", "Intervention", "Override", "Permute"]


@dataclass(frozen=True)
class Permute:
    """Shuffle columns of one table among its rows, moving them together.

    Rows are grouped by their ``within`` values and, when the table is dated,
    by time bucket: windows ``bucket`` wide, aligned to the epoch. A table is
    dated by the clocks the sample reads it by (a window's column, a field's or
    graph hop's ``time_column``, else the declared clock); buckets use the
    declared clock when it is one of them. With ``rule="cut"`` each group is
    cut again at every as-of time of the split on each of those clocks and
    permuted, so values keep their marginal distribution and no anchor sees a
    value from a row dated after its as-of time. An entity row dated after one
    of its own anchors keeps its values, since that anchor reads it anyway.
    Refused: permuting a dated table the sample reads without a time filter
    (a uniform graph hop, a relation key followed through it, a candidate's own
    row), and ``rule="earlier"`` over several clocks. When as-of times are so dense
    that cut groups are tiny, ``rule="earlier"`` instead gives each row the
    values of a row drawn uniformly from its group dated at or before it;
    values can then repeat.

    :param table: the table whose rows are shuffled.
    :param columns: columns moved together from the same donor row; empty moves
        every column except the primary key, the clock and relation keys
        (table-level importance).
    :param within: columns of the same table whose values a donor must share.
    :param bucket: bucket width as a ``timedelta``, seconds or text such as
        ``"30d"`` (units ``s``, ``m``, ``h``, ``d``, ``w``); ``None`` is one bucket.
    :param rule: ``"cut"`` or ``"earlier"``.
    """

    table: str
    columns: tuple[str, ...] = ()
    within: tuple[str, ...] = ()
    bucket: dt.timedelta | int | str | None = "30d"
    rule: Literal["cut", "earlier"] = "cut"

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", _names(self.columns))
        object.__setattr__(self, "within", _names(self.within))


@dataclass(frozen=True)
class Override:
    """Set one column of every row of a table to ``value`` (PDP and ICE grids).

    :param table: the table to change.
    :param column: a declared column other than the primary key and clock.
    :param value: a value of the column's declared type, or ``None``.
    """

    table: str
    column: str
    value: Any


@dataclass(frozen=True)
class DropTable:
    """Cut a table off: clear the foreign keys of every relation that reaches it.

    No anchor reads its rows any more, as if it were empty. The anchors'
    entity table cannot be dropped.
    """

    table: str


@dataclass(frozen=True)
class DropRelation:
    """Remove every edge of a relation by clearing its foreign key column."""

    relation: str


Intervention = Permute | Override | DropTable | DropRelation
"""One intervention: `Permute`, `Override`, `DropTable` or `DropRelation`."""

_UNITS = {"s": 1, "m": 60, "h": 3_600, "d": 86_400, "w": 604_800}


def _names(value: Any) -> tuple[str, ...]:
    return (value,) if isinstance(value, str) else tuple(value)


def _seconds(value: dt.timedelta | int | str | None, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, dt.timedelta):
        seconds = value.total_seconds()
    elif type(value) is int:
        seconds = value
    else:
        match = re.fullmatch(r"\s*(\d+)\s*([smhdw])\s*", value) if isinstance(value, str) else None
        seconds = int(match[1]) * _UNITS[match[2]] if match else -1
    if seconds <= 0 or seconds != int(seconds):
        raise ValueError(
            f"{where}: bucket {value!r} must be a positive whole number of seconds, "
            "a timedelta, text such as '30d', or None"
        )
    return int(seconds)


# -- checking ------------------------------------------------------------------


def check_interventions(
    schema: DataSchema, sample: SampleSpec, interventions: Sequence[Intervention], mode: str
) -> tuple[Intervention, ...]:
    """``interventions`` with values normalized, refused before any row is read.

    Refused, naming the intervention, table and column: unknown tables,
    relations or columns; a primary key or clock; dropping the entity table;
    and, in ``"view"`` mode, relation keys and columns a time window filters on,
    which would change which rows an anchor reads.
    """

    if isinstance(interventions, (str, bytes)) or not isinstance(interventions, Sequence):
        raise TypeError("interventions must be a sequence of interventions")
    if mode not in {"view", "rewrite"}:
        raise ValueError(f"mode must be 'view' or 'rewrite', not {mode!r}")
    tables = {table.name: table for table in schema.tables}
    relations = {relation.name: relation for relation in schema.relations}
    keys = {(r.left_table, r.left_key) for r in schema.relations}
    keys |= {(r.right_table, r.right_key) for r in schema.relations}
    timed = _time_columns(schema, sample) if mode == "view" else set()

    def keyed(name: str, where: str) -> None:
        # Keyless row IDs differ between engines, so a view cannot match rows to their changes.
        if mode == "view" and tables[name].primary_key is None:
            raise ValueError(
                f"{where}: table {name!r} has no primary key; use mode='rewrite' to change it"
            )

    result = []
    for index, item in enumerate(interventions):
        where = f"interventions[{index}]"
        if not isinstance(item, (Permute, Override, DropTable, DropRelation)):
            raise TypeError(f"{where} is {type(item).__name__}, not an intervention")
        if isinstance(item, DropRelation):
            relation = relations.get(item.relation)
            if relation is None:
                raise ValueError(f"{where}: unknown relation {item.relation!r}")
            for name, _ in _foreign_keys(schema, [relation]):
                keyed(name, where)
            result.append(item)
            continue
        table = tables.get(item.table)
        if table is None:
            raise ValueError(f"{where}: unknown table {item.table!r}")
        clock = table_clock(table)
        if isinstance(item, DropTable):
            if item.table == sample.entity.table:
                raise ValueError(f"{where}: cannot drop {item.table!r}, the anchors' entity table")
            for name, _ in _foreign_keys(schema, _reaching(schema, item.table)):
                keyed(name, where)
            result.append(item)
            continue
        keyed(item.table, where)
        if isinstance(item, Permute):
            if item.rule not in {"cut", "earlier"}:
                raise ValueError(f"{where}: rule must be 'cut' or 'earlier', not {item.rule!r}")
            _seconds(item.bucket, where)
            columns = item.columns or tuple(
                name
                for name in table.columns
                if name not in {table.primary_key, clock} and (table.name, name) not in keys
            )
            if not columns:
                raise ValueError(f"{where}: table {table.name!r} has no column to permute")
            for name in item.within:
                if name not in table.columns:
                    raise ValueError(f"{where}: table {table.name!r} has no column {name!r}")
            item = replace(item, columns=columns)
        else:
            columns = (item.column,)
        for name in columns:
            if name not in table.columns:
                raise ValueError(f"{where}: table {table.name!r} has no column {name!r}")
            if name in {table.primary_key, clock}:
                role = "primary key" if name == table.primary_key else "clock"
                raise ValueError(f"{where}: {table.name}.{name} is the {role}; it cannot change")
            if mode == "view" and (table.name, name) in keys | timed:
                raise ValueError(
                    f"{where}: {table.name}.{name} decides which rows an anchor reads; "
                    "use mode='rewrite' to intervene on it"
                )
        if isinstance(item, Permute):
            try:
                permute_clocks(schema, sample, item)
            except ValueError as error:
                raise ValueError(f"{where}: {error}") from None
        if isinstance(item, Override):
            dtype = table.columns[item.column]
            try:
                value = dtype.normalize(item.value, path=f"{where} {table.name}.{item.column}")
            except (TypeError, ValueError) as error:
                raise ValueError(str(error)) from None
            item = replace(item, value=value)
        result.append(item)
    if mode == "view" and (sample.neighborhoods or sample.candidate_sets):
        raise ValueError(
            "mode='view' does not support graph neighborhoods or candidate sets; use mode='rewrite'"
        )
    return tuple(result)


def _reaching(schema: DataSchema, table: str) -> list[Any]:
    return [r for r in schema.relations if table in {r.left_table, r.right_table}]


def _foreign_keys(schema: DataSchema, relations: Sequence[Any]) -> list[tuple[str, str]]:
    """The (table, column) sides of ``relations`` that are not a primary key."""

    keys = {table.name: table.primary_key for table in schema.tables}
    return [
        (table, column)
        for relation in relations
        for table, column in (
            (relation.left_table, relation.left_key),
            (relation.right_table, relation.right_key),
        )
        if column != keys[table]
    ]


@dataclass(frozen=True)
class _Clocks:
    """How the sample dates the rows of a permuted table.

    ``columns``: every clock a read of the table filters on, the one the
    permutation buckets and records first. ``own``: the table is the anchors'
    entity table, whose own row an anchor reads whatever its date.
    """

    columns: tuple[str, ...]
    own: bool


def permute_clocks(schema: DataSchema, sample: SampleSpec, item: Permute) -> _Clocks:
    """The clocks a donor of ``item`` must match, refusing reads no clock dates.

    A cut on every clock an input reads the table by keeps donors on the
    anchor's side of each one. Refused: a dated table whose permuted columns
    are read without a time filter (a uniform graph hop, a relation key
    followed through it, a candidate's own row), and ``rule="earlier"`` over
    several clocks, which do not order rows.
    """

    from kumo.pytorch.edits import _read_paths

    tables = {table.name: table for table in schema.tables}
    relations = {relation.name: relation for relation in schema.relations}
    columns = set(item.columns)
    clocks: set[str] = set()
    unfiltered: list[str] = []

    def walk(entity: str, spec: SampleSpec) -> None:
        for path, times in _read_paths(spec).items():
            table = entity
            for depth, name in enumerate(path, 1):
                relation = relations[name]
                forward = table == relation.left_table
                arrive = relation.right_key if forward else relation.left_key
                table = relation.right_table if forward else relation.left_table
                if table != item.table:
                    continue
                if depth == len(path):
                    for time in times:
                        time = time or table_clock(tables[table])
                        if time is None:
                            unfiltered.append(f"relation path {list(path)}")
                        else:
                            clocks.add(time)
                    continue
                after = relations[path[depth]]
                leave = after.left_key if table == after.left_table else after.right_key
                if columns & {arrive, leave}:
                    unfiltered.append(f"relation path {list(path)}, which follows its key")

    walk(sample.entity.table, sample)
    for name, candidates in sample.candidate_sets.items():
        if candidates.entity.table == item.table:
            unfiltered.append(f"candidate set {name!r}")
        walk(candidates.entity.table, candidates.sample_spec())
    for name, neighborhood in sample.neighborhoods.items():
        for layer in neighborhood.layers:
            for hop in layer.samples:
                relation = relations[hop.relation]
                forward = hop.direction == "forward"
                table = relation.right_table if forward else relation.left_table
                if table != item.table:
                    continue
                clock = hop.time_column or table_clock(tables[table])
                strategy = hop.strategy or ("recent" if table_clock(tables[table]) else "uniform")
                if strategy == "recent" and clock is not None:
                    clocks.add(clock)
                else:
                    unfiltered.append(f"neighborhood {name!r} ({strategy} hop {hop.relation!r})")
    declared = table_clock(tables[item.table])
    if unfiltered and (clocks or declared):
        raise ValueError(
            f"Permute of {item.table!r}: {unfiltered[0]} reads its rows without a time filter, "
            "so a donor could be dated after an anchor that sees the row; permute another "
            "table or columns"
        )
    if not clocks and declared is not None:
        clocks.add(declared)
    if item.rule == "earlier" and len(clocks) > 1:
        raise ValueError(
            f"Permute of {item.table!r}: the sample reads it by clocks {sorted(clocks)}, which "
            "do not order its rows; use rule='cut'"
        )
    ordered = sorted(clocks, key=lambda name: (name != declared, name))
    return _Clocks(tuple(ordered), item.table == sample.entity.table and bool(ordered))


def _time_columns(schema: DataSchema, sample: SampleSpec) -> set[tuple[str, str]]:
    from kumo.pytorch.edits import _read_paths

    entity = sample.entity.table
    return {
        (destination_table(schema, entity, path), column)
        for path, columns in _read_paths(sample).items()
        for column in columns
        if column is not None
    }


# -- rewriting -----------------------------------------------------------------


class Rewrite:
    """The tables ``interventions`` change, rewritten, and what was done to them."""

    def __init__(
        self,
        schema: DataSchema,
        dataset: Any,
        interventions: Sequence[Intervention],
        *,
        cuts: Sequence[int],
        seed: int,
        sample: SampleSpec | None = None,
        anchors: Mapping[Any, int] | None = None,
    ) -> None:
        """``sample`` names the clocks a permuted table is read by (its declared
        clock without it); ``anchors`` maps each entity to its earliest as-of time."""

        import pyarrow as pa

        self._schema = schema
        self._sample = sample
        self._anchors = dict(anchors or {})
        self._definitions = {table.name: table for table in schema.tables}
        self.cuts = np.unique(np.asarray(cuts, dtype=np.int64))
        self.tables: dict[str, Any] = {}
        self.changed: dict[str, set[str]] = {}
        self.permutations: list[Any] = []
        summary = []
        relations = {relation.name: relation for relation in schema.relations}
        for index, item in enumerate(interventions):
            if isinstance(item, (DropRelation, DropTable)):
                dropped = (
                    [relations[item.relation]]
                    if isinstance(item, DropRelation)
                    else _reaching(schema, item.table)
                )
                changed = 0
                for table, key in _foreign_keys(schema, dropped):
                    data = self._table(dataset, table)
                    dtype = self._definitions[table].columns[key].to_arrow()
                    changed += len(data) - data[key].null_count
                    self._set(table, data, {key: pa.nulls(len(data), dtype)})
                target = item.relation if isinstance(item, DropRelation) else item.table
                summary.append((index, type(item).__name__, target, None, None, changed, None))
                self.permutations.append(None)
                continue
            data = self._table(dataset, item.table)
            if isinstance(item, Override):
                dtype = self._definitions[item.table].columns[item.column].to_arrow()
                value = pa.array([item.value] * len(data), dtype)
                self._set(item.table, data, {item.column: value})
                text = json.dumps(item.value, default=str)
                summary.append(
                    (index, "Override", item.table, [item.column], text, len(data), None)
                )
                self.permutations.append(None)
            else:
                rng = np.random.default_rng([seed, index])
                record, donors = self._permute(item, data, rng)
                indices = pa.array(donors)
                self._set(
                    item.table, data, {name: data[name].take(indices) for name in item.columns}
                )
                moved = int(np.count_nonzero(donors != np.arange(len(donors))))
                groups = len(np.unique(record["group"].to_numpy())) if len(record) else 0
                summary.append(
                    (index, "Permute", item.table, list(item.columns), None, moved, groups)
                )
                self.permutations.append(record)
        self.record = pa.table(
            {
                "intervention": pa.array([row[0] for row in summary], pa.int64()),
                "kind": pa.array([row[1] for row in summary], pa.string()),
                "target": pa.array([row[2] for row in summary], pa.string()),
                "columns": pa.array([row[3] for row in summary], pa.list_(pa.string())),
                "value": pa.array([row[4] for row in summary], pa.string()),
                "rows_changed": pa.array([row[5] for row in summary], pa.int64()),
                "groups": pa.array([row[6] for row in summary], pa.int64()),
                "seed": pa.array([seed] * len(summary), pa.int64()),
            }
        )

    def _table(self, dataset: Any, name: str) -> Any:
        data = self.tables.get(name)
        if data is None:
            definition = self._definitions[name]
            data = _read_columns(dataset, definition, list(definition.columns), typed=False)
        return data

    def _set(self, name: str, data: Any, columns: Mapping[str, Any]) -> None:
        for column, values in columns.items():
            data = data.set_column(data.schema.get_field_index(column), column, values)
            self.changed.setdefault(name, set()).add(column)
        self.tables[name] = data

    def _permute(self, item: Permute, data: Any, rng: np.random.Generator) -> tuple[Any, Any]:
        """Each row's donor row, and the record of the permutation."""

        import pyarrow as pa

        definition = self._definitions[item.table]
        size = len(data)
        if self._sample is None:
            declared = table_clock(definition)
            clocks = _Clocks(() if declared is None else (declared,), own=False)
        else:
            clocks = permute_clocks(self._schema, self._sample, item)
        clock = clocks.columns[0] if clocks.columns else None
        codes = [_codes(data[name]) for name in item.within]
        seconds = np.zeros(size, np.int64)
        valid, shown = np.ones(size, bool), np.ones(size, bool)
        latest = np.full(size, np.iinfo(np.int64).min)
        for position, name in enumerate(clocks.columns):
            times, dated = _epoch_seconds(data[name].combine_chunks())
            valid &= dated
            latest = np.maximum(latest, times)
            if position == 0:
                seconds, shown = times, dated
                width = _seconds(item.bucket, "bucket")
                codes.append(times // width if width else np.zeros(size, np.int64))
            if item.rule == "cut":  # a donor is on each row's side of every as-of time
                codes.append(np.searchsorted(self.cuts, times, "left"))
        if clocks.own:
            # An anchor reads its own entity row whatever its date; a row dated after
            # one of its anchors keeps its values.
            keys = data[definition.primary_key].to_pylist()
            first = np.array([self._anchors.get(key, np.iinfo(np.int64).max) for key in keys])
            valid &= latest <= first
        codes.append(np.where(valid, 0, np.arange(1, size + 1)))  # an undated row stays put
        _, group = np.unique(np.stack(codes, axis=1), axis=0, return_inverse=True)
        group = group.reshape(-1).astype(np.int64)
        rows = np.arange(size, dtype=np.int64)
        identity = data[definition.primary_key] if definition.primary_key else pa.array(rows)
        order = (
            pa.table({"group": group, "time": seconds, "key": identity, "row": rows})
            .sort_by([("group", "ascending"), ("time", "ascending"), ("key", "ascending")])["row"]
            .to_numpy()
        )
        donors = rows.copy()
        sorted_group = group[order]
        starts = np.flatnonzero(np.r_[True, sorted_group[1:] != sorted_group[:-1]])
        for start, stop in zip(starts, np.r_[starts[1:], size], strict=True):
            members = order[start:stop]
            if item.rule == "cut" or clock is None:
                donors[members] = members[rng.permutation(len(members))]
            else:
                limit = np.searchsorted(seconds[members], seconds[members], "right")
                donors[members] = members[(rng.random(len(members)) * limit).astype(np.int64)]
        record = pa.table(
            {
                "row": rows,
                "key": identity,
                "donor_row": donors,
                "donor_key": identity.take(pa.array(donors)),
                "group": group,
                "time": pa.array(seconds, mask=~shown) if clock else pa.nulls(size, pa.int64()),
                "donor_time": (
                    pa.array(seconds[donors], mask=~shown[donors])
                    if clock
                    else pa.nulls(size, pa.int64())
                ),
            }
        )
        return record, donors


def _codes(values: Any) -> np.ndarray:
    """Integer codes of a column's values, NULL as its own value."""

    import pyarrow.compute as pc

    encoded = pc.dictionary_encode(values.combine_chunks(), null_encoding="encode")
    return encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64)


# -- re-materializing ----------------------------------------------------------


class _ViewSource:
    """Builds samples from the rows the anchors read, with rewritten tables swapped in.

    Rows are read through the task's own source, a chunk of anchors at a time,
    and built by the in-memory builder, so nothing is rewritten on disk. Each
    read keeps its window, since a view changes no key or time column.
    """

    def __init__(self, source: Any, schema: DataSchema, server: Any, rewrite: Rewrite):
        self.schema = schema
        self._source = source
        self._server = server
        self._changes = {}
        for name, columns in rewrite.changed.items():
            definition = next(table for table in schema.tables if table.name == name)
            data = rewrite.tables[name]
            # mode="view" refuses keyless tables, so every changed table has a key.
            key = definition.primary_key
            self._changes[name] = (
                key,
                data[key].cast(definition.columns[key].to_arrow()),
                {c: data[c].cast(definition.columns[c].to_arrow()) for c in sorted(columns)},
            )

    def build(self, spec: SampleSpec, requests: Sequence[SampleRequest]) -> list[Any]:
        import pyarrow.compute as pc

        from kumo.pytorch.edits import reachable_keys, read_keys
        from kumo.pytorch.engines.in_memory.samples import InMemorySampleBuilder, _Row

        # A view changes no key or time column, so each read keeps its window.
        found = reachable_keys(self._source, self.schema, spec, requests, windows=True)
        fetched = read_keys(self._source, self.schema, found)
        rows: dict[str, Any] = {table.name: [] for table in self.schema.tables}
        ordinals = {}
        for name, (data, ids) in fetched.items():
            if ids is not None:
                ordinals[name] = ids
            change = self._changes.get(name)
            if change is not None:
                key, keys, columns = change
                positions = pc.index_in(data[key], value_set=keys)
                for column, values in columns.items():
                    index = data.schema.get_field_index(column)
                    data = data.set_column(index, column, values.take(positions))
            rows[name] = data
        builder = InMemorySampleBuilder(self.schema, self._server._tables(rows))
        for name, ids in ordinals.items():
            builder._tables[name] = tuple(
                _Row(name, row.values, ids[row.ordinal]) for row in builder._tables[name]
            )
        return builder.build(spec, requests)

    def close(self) -> None:
        """The task's source stays open."""


class Intervened:
    """Inference batches of one split over source data with interventions applied.

    Returned by `Task.intervene`. Each batch names its samples in
    ``metadata["sample_ids"]``; join predictions to the unchanged task's labels
    on those IDs, since length bucketing over changed data can order samples
    differently from ``task.batches(split=..., shuffle=False)``.

    Attributes: ``record``, an Arrow table with one row per intervention
    (``kind``, ``target`` table or relation, ``columns``, the ``value`` of an
    `Override` as JSON, ``rows_changed``, permutation ``groups`` and ``seed``);
    ``permutations``, per intervention an Arrow table naming each row's donor
    for a `Permute` (``row``, ``key``, ``donor_row``, ``donor_key``, ``group``,
    and epoch-second ``time`` and ``donor_time``) or ``None``; ``tables``, each
    changed table as an Arrow table in stored order; ``requests``, the split's
    anchors in stored order, not necessarily batch order; and ``mode``.
    """

    def __init__(
        self,
        *,
        rewrite: Rewrite,
        requests: Sequence[SampleRequest],
        mode: str,
        produce: Any,
        cleanup: Any = None,
    ) -> None:
        self.record = rewrite.record
        self.permutations = tuple(rewrite.permutations)
        self.tables = dict(rewrite.tables)
        self.requests = tuple(requests)
        self.mode = mode
        self._produce = produce
        self._cleanup = cleanup

    def batches(
        self,
        *,
        batch_size: int | None = None,
        output_format: Literal["inspectable", "model"] = "inspectable",
        provenance: bool = False,
    ) -> Iterator[Batch]:
        """Inference batches of the split over the rewritten data, without targets.

        ``mode="view"`` batches are always inspectable; their tensors equal those
        of ``output_format="model"``.
        """

        return self._produce(
            batch_size=batch_size, output_format=output_format, provenance=provenance
        )

    def close(self) -> None:
        """Release what ``mode="rewrite"`` built: its plan, index and files."""

        if self._cleanup is not None:
            self._cleanup()
            self._cleanup = None

    def __enter__(self) -> Intervened:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()


def split_requests(task: Any, split: Any) -> list[SampleRequest]:
    """The anchors of ``split`` in the order of ``task.batches(split=split, shuffle=False)``."""

    from kumo.pytorch.task import _selection

    selection = _selection(split)
    anchors = task._anchors
    order = anchors.order(selection, seed=0, epoch=0, shuffle=False, rank=0, world_size=1)
    return list(anchors.fetch(selection, list(order)))


def intervene(
    task: Any,
    interventions: Sequence[Intervention],
    *,
    split: Any,
    seed: int,
    mode: str,
    dataset: Any,
) -> Intervened:
    """See `Task.intervene`."""

    from kumo.pytorch.task import request_batches

    contract = task.contract
    checked = check_interventions(contract.schema, contract.sample, interventions, mode)
    binding = getattr(task, "_binding", None)
    if dataset is None and binding is not None:
        dataset = binding[0]
    if dataset is None:
        raise ValueError(
            "intervene reads the changed tables from the Dataset; pass dataset= for a task "
            "prepared on an existing index"
        )
    requests = split_requests(task, split)
    cuts = [cutoff_to_epoch(r.as_of_time) for r in requests if r.as_of_time is not None]
    first: dict[Any, int] = {}
    for request in requests:
        if request.as_of_time is not None:
            cut = cutoff_to_epoch(request.as_of_time)
            first[request.entity_id] = min(cut, first.get(request.entity_id, cut))
    rewrite = Rewrite(
        contract.schema,
        dataset,
        checked,
        cuts=cuts,
        seed=seed,
        sample=contract.sample,
        anchors=first,
    )
    default_size = contract.batch.batching.max_samples

    if mode == "view":
        server = task._server()
        view = _ViewSource(task._assembler._source, contract.schema, server, rewrite)
        plan = server._plan.with_source(view)

        policy = contract.batch.batching

        def produce(*, batch_size, output_format, provenance):
            size = batch_size or default_size
            # Each batch builds only its own anchors, unless lengths order the whole split.
            whole = size is None or policy.bucket_by_length or policy.max_tokens is not None
            step = len(requests) if whole else size
            for start in range(0, len(requests), step):
                yield from request_batches(
                    plan,
                    requests[start : start + step],
                    batch_size=size or len(requests),
                    epoch=0,
                    seed=0,
                    shuffle=False,
                    rank=0,
                    world_size=1,
                    drop_last=False,
                    output_format="inspectable",  # the same tensors as "model"
                    provenance=provenance,
                )

        return Intervened(rewrite=rewrite, requests=requests, mode=mode, produce=produce)

    if binding is None or binding[2] is None:
        raise ValueError("mode='rewrite' needs a task materialized from an AnchorTable")
    _, engine, anchor_table = binding
    copy = _rewritten_plan(contract, dataset, engine, rewrite.tables)
    try:
        rewritten = copy.plan.materialize(anchor_table, fitted=task.fitted_state, inference=True)
    except BaseException:
        copy.close()
        raise

    def produce(*, batch_size, output_format, provenance):
        return iter(
            rewritten.batches(
                split=split,
                batch_size=batch_size or default_size,
                shuffle=False,
                drop_last=False,
                output_format=output_format,
                provenance=provenance,
            )
        )

    def cleanup() -> None:
        rewritten.close()
        copy.close()

    return Intervened(
        rewrite=rewrite, requests=requests, mode=mode, produce=produce, cleanup=cleanup
    )


@dataclass
class _RewrittenPlan:
    plan: Any
    engine: Any
    directory: str

    def close(self) -> None:
        self.plan.close()
        index = getattr(self.engine, "index", None)
        if index is not None:
            shutil.rmtree(index, ignore_errors=True)
        shutil.rmtree(self.directory, ignore_errors=True)


def _rewritten_plan(contract: Any, dataset: Any, engine: Any, tables: Mapping[str, Any]):
    """An inference plan over ``dataset`` with ``tables`` replaced, on a fresh engine."""

    import pyarrow.parquet as pq

    from kumo.pytorch.dataset import Dataset, InMemoryRows, Parquet
    from kumo.pytorch.engines.diskgraph import DiskGraphEngine
    from kumo.pytorch.engines.in_memory import InMemoryEngine
    from kumo.pytorch.preparation import prepare

    directory = tempfile.mkdtemp(prefix="kumo-intervene-")
    try:
        sources = dict(dataset.tables)
        for name, data in tables.items():
            if isinstance(sources[name], InMemoryRows):
                sources[name] = InMemoryRows(data.to_pylist())
            else:
                path = f"{directory}/{len(sources)}-{abs(hash(name))}.parquet"
                pq.write_table(data, path)
                sources[name] = Parquet(path)
        if isinstance(engine, DiskGraphEngine):
            fresh = DiskGraphEngine(
                num_threads=engine.num_threads,
                random_seed=engine.random_seed,
                num_shards=engine.num_shards,
            )
        elif isinstance(engine, InMemoryEngine):
            fresh = InMemoryEngine()
        else:
            raise ValueError(f"mode='rewrite' does not know how to reopen engine {engine.name!r}")
        plan = prepare(contract, Dataset(sources), fresh, inference=True)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return _RewrittenPlan(plan, fresh, directory)
