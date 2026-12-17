# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Edits to one anchor's source rows, for building what-if variants of its sample.

`Task.perturb` and `ServingAssembler.perturb` take one request and a list of
edit sets. Each edit set is applied to the rows the anchor reads, and the
result is built into a sample exactly as training and serving build one:
point-in-time filters, windows and limits, aggregates and the fitted encoders.
Rows are addressed by primary key or, for a keyless table, by the row ID that
provenance reports.
"""

from __future__ import annotations

import copy
import datetime as dt
import functools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from kumo.pytorch.contract.dtypes import DType
from kumo.pytorch.contract.sample import (
    Aggregate,
    BuiltSample,
    Compare,
    Constant,
    DatedEntityValue,
    EventSpec,
    Field,
    GroupBy,
    Rows,
    SampleRequest,
    SampleSpec,
    TimeWindow,
    destination_table,
)
from kumo.pytorch.contract.schema import DataSchema, table_clock
from kumo.pytorch.data.records import cutoff_to_epoch, timestamp_to_epoch
from kumo.pytorch.serving_rows import dtype_text

__all__ = ["DeleteRows", "Edit", "InsertRow", "RemoveUnit", "SetCell", "ShiftTime"]


@dataclass(frozen=True)
class DeleteRows:
    """Remove rows from the anchor's data.

    :param table: the table holding the rows.
    :param keys: primary keys, or row IDs for a keyless table.
    """

    table: str
    keys: tuple[Any, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "keys", _keys(self.keys))


@dataclass(frozen=True)
class SetCell:
    """Replace one value of one row.

    :param table: the table holding the row.
    :param key: its primary key, or row ID for a keyless table.
    :param column: a declared column other than the primary key.
    :param value: a value of the column's declared type, or ``None``.
    """

    table: str
    key: Any
    column: str
    value: Any


@dataclass(frozen=True)
class ShiftTime:
    """Move rows in time by changing their table's clock column.

    A row moved past the anchor's as-of time is dropped.

    :param table: a table with a clock.
    :param keys: primary keys, or row IDs for a keyless table.
    :param delta: a ``datetime.timedelta``, whole seconds, or text such as
        ``"-7d"`` (units ``s``, ``m``, ``h``, ``d``, ``w``). A ``date32``
        clock moves by whole days.
    """

    table: str
    keys: tuple[Any, ...]
    delta: dt.timedelta | int | str

    def __post_init__(self) -> None:
        object.__setattr__(self, "keys", _keys(self.keys))

    @property
    def seconds(self) -> int:
        """``delta`` in seconds."""

        delta = self.delta
        if isinstance(delta, dt.timedelta):
            seconds = delta.total_seconds()
            if seconds != int(seconds):
                raise ValueError(f"ShiftTime delta {delta!r} is not whole seconds")
            return int(seconds)
        if type(delta) is int:
            return delta
        if isinstance(delta, str):
            match = re.fullmatch(r"\s*([+-]?\d+)\s*([smhdw])\s*", delta)
            if match is not None:
                return int(match[1]) * _UNITS[match[2]]
        raise ValueError(
            f"ShiftTime delta {delta!r} must be a timedelta, whole seconds or text such as '-7d'"
        )


@dataclass(frozen=True)
class InsertRow:
    """Add a row. Columns left out are ``None``; the primary key is required.

    A row dated after the anchor's as-of time is not added.

    :param table: the table to add to.
    :param row: column name to a value of its declared type.
    """

    table: str
    row: Mapping[str, Any]


@dataclass(frozen=True)
class RemoveUnit:
    """Remove every row of an explanation unit (`Unit`), or clear its column.

    Expands, for the request being perturbed, to the edits of each
    `UnitInstance` with this label: one `DeleteRows`, or for a column unit a
    `SetCell` to ``None`` per row.

    :param unit: a unit name from the contract's units or `default_units`.
    :param label: the instance's label, or its text as `Units.to_arrow` shows it.
    """

    unit: str
    label: Any


@dataclass(frozen=True)
class UnitEdits:
    """A `RemoveUnit` expanded to row edits for one request."""

    edit: RemoveUnit
    table: str
    edits: tuple[Any, ...]
    kind = "RemoveUnit"


Edit = DeleteRows | SetCell | ShiftTime | InsertRow | RemoveUnit
"""One edit: `DeleteRows`, `SetCell`, `ShiftTime`, `InsertRow` or `RemoveUnit`."""

_UNITS = {"s": 1, "m": 60, "h": 3_600, "d": 86_400, "w": 604_800}


def _keys(keys: Any) -> tuple[Any, ...]:
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Sequence):
        keys = (keys,)
    keys = tuple(keys)
    if not keys:
        raise ValueError("an edit needs at least one key")
    return keys


# -- validation ----------------------------------------------------------------


def check_edits(
    schema: DataSchema,
    sample: SampleSpec,
    variants: Sequence[Sequence[Edit]],
    units: Mapping[str, Any] | None = None,
) -> tuple[tuple[Edit, ...], ...]:
    """``variants`` with keys and values normalized to their declared types.

    Refused, naming the variant, edit, table and column: an unknown table or
    column, a value or key not of its declared type, a ``SetCell`` on a primary
    key or that clears a clock, a ``ShiftTime`` on a table without a clock, an
    ``InsertRow`` without a primary key, and a ``RemoveUnit`` of a unit not in
    ``units``.
    """

    if isinstance(variants, (str, bytes)) or not isinstance(variants, Sequence):
        raise TypeError("variants must be a sequence of edit sequences")
    tables = {table.name: table for table in schema.tables}
    result = []
    for v, edits in enumerate(variants):
        if isinstance(edits, (str, bytes)) or not isinstance(edits, Sequence):
            raise TypeError(f"variants[{v}] must be a sequence of edits")
        checked = []
        for e, edit in enumerate(edits):
            where = f"variants[{v}][{e}]"
            if isinstance(edit, RemoveUnit):
                if edit.unit not in (units or {}):
                    raise ValueError(
                        f"{where}: unknown unit {edit.unit!r}; units are {sorted(units or {})}"
                    )
                checked.append(edit)
                continue
            if not isinstance(edit, (DeleteRows, SetCell, ShiftTime, InsertRow)):
                raise TypeError(f"{where} is {type(edit).__name__}, not an edit")
            table = tables.get(edit.table)
            if table is None:
                raise ValueError(f"{where}: unknown table {edit.table!r}")
            key_type = (
                DType("int64") if table.primary_key is None else table.columns[table.primary_key]
            )
            key_name = table.primary_key or "row ID"

            def key(value: Any, where: str = where, table=table, key_type=key_type) -> Any:
                try:
                    return _key(key_type, value)
                except (ValueError, TypeError, OverflowError):
                    raise ValueError(
                        f"{where}: key {value!r} is not a valid {dtype_text(key_type)} "
                        f"{table.name}.{key_name}"
                    ) from None

            clock = table_clock(table)
            if isinstance(edit, (DeleteRows, ShiftTime)):
                keys = tuple(key(item) for item in edit.keys)
                if isinstance(edit, ShiftTime):
                    if clock is None:
                        raise ValueError(f"{where}: table {table.name!r} has no clock to shift")
                    try:
                        seconds = edit.seconds
                    except ValueError as error:
                        raise ValueError(f"{where}: {error}") from None
                    if table.columns[clock].name == "date32" and seconds % 86_400:
                        raise ValueError(
                            f"{where}: {table.name}.{clock} is a date32; shift by whole days"
                        )
                    edit = replace(edit, keys=keys, delta=seconds)
                else:
                    edit = replace(edit, keys=keys)
            elif isinstance(edit, SetCell):
                dtype = table.columns.get(edit.column)
                if dtype is None:
                    raise ValueError(f"{where}: table {table.name!r} has no column {edit.column!r}")
                if edit.column == table.primary_key:
                    raise ValueError(
                        f"{where}: {table.name}.{edit.column} is the primary key; "
                        "delete the row and insert another instead"
                    )
                if edit.column == clock and edit.value is None:
                    raise ValueError(f"{where}: {table.name}.{clock} is the clock; it needs a time")
                value = _value(dtype, edit.value, f"{where} {table.name}.{edit.column}")
                edit = replace(edit, key=key(edit.key), value=value)
            else:
                if not isinstance(edit.row, Mapping):
                    raise TypeError(f"{where}: InsertRow.row must be a mapping")
                unknown = sorted(set(edit.row) - set(table.columns))
                if unknown:
                    raise ValueError(f"{where}: table {table.name!r} has no column {unknown[0]!r}")
                row = {
                    column: _value(dtype, edit.row.get(column), f"{where} {table.name}.{column}")
                    for column, dtype in table.columns.items()
                }
                if table.primary_key is not None and row[table.primary_key] is None:
                    raise ValueError(
                        f"{where}: InsertRow needs primary key {table.name}.{table.primary_key}"
                    )
                if clock is not None and row[clock] is None:
                    raise ValueError(f"{where}: InsertRow needs clock {table.name}.{clock}")
                edit = replace(edit, row=row)
            checked.append(edit)
        result.append(tuple(checked))
    if sample.candidate_sets:
        raise ValueError("perturb does not support candidate sets yet; see the limitations page")
    return tuple(result)


def _value(dtype: DType, value: Any, where: str) -> Any:
    try:
        return dtype.normalize(value, path=where)
    except ValueError:
        raise ValueError(f"{where}: {value!r} is not a valid {dtype_text(dtype)} value") from None


def _key(dtype: DType, value: Any) -> Any:
    """A key of ``dtype``; text keys as provenance reports them (hex for bytes) are decoded."""

    import pyarrow as pa

    try:
        return dtype.normalize(value)
    except ValueError:
        if not isinstance(value, str) or dtype.name == "string":
            raise
    if dtype.name == "bytes":
        return dtype.normalize(bytes.fromhex(value))
    return dtype.normalize(pa.array([value]).cast(dtype.to_arrow()).to_pylist()[0])


# -- reading the anchor's rows once -----------------------------------------------


def fetch_rows(
    source: Any,
    schema: DataSchema,
    sample: SampleSpec,
    request: SampleRequest,
    variants: Sequence[Sequence[Edit]] = (),
):
    """Every row the anchor's variants may read, as Arrow tables, plus keyless row IDs.

    Each relation path the sample reads is fetched without its window start,
    row limit, filters or active interval, so an edit can bring older rows into
    a window or let the next row fill a limit. Rows stop at the as-of time.
    Rows the ``variants`` name by primary key are fetched too, and so are the
    rows an edited relation column of the anchor's row points at, so an
    edited foreign key reads what the new key reaches. Graph neighborhoods
    are walked without fanout limits, from the anchor and from rows an edit
    links to (see `edit_graphs.reach`); a uniform hop reads at any time.

    Refused: a path of more than one relation, and an edit to the anchor's
    row that links it to rows found by a column other than their primary key.

    Also returns the graph rows' DiskGraph layout (`edit_graphs.NativeLayout`), or ``None``.
    """

    tables = {table.name: table for table in schema.tables}
    entity = sample.entity.table
    paths = _read_paths(sample)
    for path in paths:
        if len(path) > 1:
            raise ValueError(
                f"Task.perturb reads relation paths of one relation, not {list(path)}; "
                "use ServingAssembler.perturb with the rows instead"
            )
    named = _edited_rows(schema, entity, paths, request, variants)
    found = reachable_keys(source, schema, sample, request)
    cutoff = cutoff_to_epoch(request.as_of_time)
    kept: dict[str, list[Any]] = {}
    for name, keys in named.items():
        definition = tables[name]
        rows = source.source_rows(name, _key_array(definition, sorted(keys, key=repr)))
        stored = rows[definition.primary_key].to_pylist()
        clock = table_clock(definition)
        if clock is not None and name != entity:
            # As for the rows a path reaches, rows after the as-of time are dropped.
            times = rows[clock].to_pylist()
            stored = [
                key
                for key, time in zip(stored, times, strict=True)
                if time is None or timestamp_to_epoch(time) <= cutoff
            ]
        found.setdefault(name, []).extend(stored)
        kept[name] = stored
    layout = None
    if sample.neighborhoods:
        from kumo.pytorch.edit_graphs import graph_tables, linked_rows, reach

        linked = linked_rows(schema, sample, (edit for edits in variants for edit in edits))
        # A named stored row an edit may link in needs its place in the index.
        walked = graph_tables(schema, sample)
        linked |= {(name, key) for name, keys in kept.items() if name in walked for key in keys}
        reached, layout = reach(source, schema, sample, request, linked)
        for name, keys in reached.items():
            found.setdefault(name, []).extend(keys)
    return read_keys(source, schema, found), layout


def read_keys(
    source: Any, schema: DataSchema, found: Mapping[str, Sequence[Any]]
) -> dict[str, tuple[Any, list[Any] | None]]:
    """The rows of ``found`` keys per table, each read once, plus keyless row IDs."""

    tables = {table.name: table for table in schema.tables}
    result = {}
    for name, keys in found.items():
        definition = tables[name]
        unique = list(dict.fromkeys(keys))
        rows = source.source_rows(name, _key_array(definition, unique))
        result[name] = (rows, unique if definition.primary_key is None else None)
    return result


def _key_array(definition: Any, keys: Sequence[Any]) -> Any:
    import pyarrow as pa

    if definition.primary_key is None:
        return pa.array(keys, type=pa.int64())
    return pa.array(keys, type=definition.columns[definition.primary_key].to_arrow())


def _edited_rows(
    schema: DataSchema,
    entity: str,
    paths: Mapping[tuple[str, ...], Any],
    request: SampleRequest,
    variants: Sequence[Sequence[Edit]],
) -> dict[str, set[Any]]:
    """Primary keys of the rows edits name, and of the rows an edit to the anchor's row
    points a read relation at. Refuses a link to rows not found by their primary key."""

    tables = {table.name: table for table in schema.tables}
    relations = {relation.name: relation for relation in schema.relations}
    keys: dict[str, set[Any]] = {}
    for edit in (edit for edits in variants for edit in edits):
        if isinstance(edit, RemoveUnit):
            continue  # it names rows the anchor already reads
        key = tables[edit.table].primary_key
        if key is not None:
            if isinstance(edit, InsertRow):
                keys.setdefault(edit.table, set()).add(edit.row[key])
            else:
                named = edit.keys if isinstance(edit, (DeleteRows, ShiftTime)) else (edit.key,)
                keys.setdefault(edit.table, set()).update(named)
        # Only the anchor's row starts a path: an inserted row is never the anchor.
        if not isinstance(edit, SetCell) or (edit.table, edit.key) != (entity, request.entity_id):
            continue
        for (name,) in paths:
            relation = relations[name]
            if relation.left_table == entity:
                column, there, other = relation.left_key, relation.right_table, relation.right_key
            else:
                column, there, other = relation.right_key, relation.left_table, relation.left_key
            if edit.column != column or edit.value is None:
                continue
            if other != tables[there].primary_key:
                raise ValueError(
                    f"Task.perturb cannot find the {there} rows whose {other} is "
                    f"{edit.value!r}, which SetCell on {entity}.{column} links to; "
                    "use ServingAssembler.perturb with the rows instead"
                )
            keys.setdefault(there, set()).add(edit.value)
    return keys


def reachable_keys(
    source: Any,
    schema: DataSchema,
    sample: SampleSpec,
    request: SampleRequest | Sequence[SampleRequest],
    *,
    windows: bool = False,
) -> dict[str, list[Any]]:
    """Keys (row IDs for a keyless table) of the rows `fetch_rows` reads, per table.

    Given several requests, the keys any of them reaches. A read with no window
    start reaches, for each entity, a subset of what its latest request does,
    so it is built once per entity. ``windows`` keeps each read's window
    bounds, for callers that change no time column.
    """

    requests = [request] if isinstance(request, SampleRequest) else list(request)

    tables = {table.name: table for table in schema.tables}
    entity = sample.entity.table
    fetches: dict[str, EventSpec] = {}
    for path, bounds in _read_paths(sample, windows=True).items():
        for depth in range(1, len(path) + 1):
            prefix = path[:depth]
            table = tables[destination_table(schema, entity, prefix)]
            clock = table_clock(table)
            final = depth == len(path)
            for column, start, stop in sorted(bounds, key=str) if final else ((None, None, None),):
                column = column or clock
                if column is None:
                    raise ValueError(
                        f"a clock is needed on table {table.name!r} to find the rows "
                        f"relation path {list(prefix)} reaches"
                    )
                if not windows:
                    start, stop = None, 0 if final else None
                window = TimeWindow(column, start, stop)
                if window in {
                    item.rows.time for item in fetches.values() if item.rows.path == prefix
                }:
                    continue
                fetches[f"{len(fetches)}"] = EventSpec(
                    Rows(prefix, time=window, distinct=True),
                    {"_": Constant(None, DType("int64"))},
                )
    found: dict[str, list[Any]] = {entity: [request.entity_id for request in requests]}
    bare = [replace(request, targets=(), candidates={}) for request in requests]
    latest: dict[Any, SampleRequest] = {}
    for item in bare:
        kept = latest.get(item.entity_id)
        if kept is None or _later(item, kept):
            latest[item.entity_id] = item
    distinct = list({(item.entity_id, item.as_of_time): item for item in bare}.values())
    for bounded in (False, True):
        chosen = {
            name: item
            for name, item in fetches.items()
            if (item.rows.time.start is not None) == bounded
        }
        if not chosen:
            continue
        spec = SampleSpec(sample.entity, events=chosen)
        names = {
            name: destination_table(schema, entity, item.rows.path) for name, item in chosen.items()
        }
        for built in source.build(spec, distinct if bounded else [*latest.values()]):
            for event in built.history.events:
                if event.key is not None:
                    found.setdefault(names[event.source], []).append(event.key)
    return found


def _later(left: SampleRequest, right: SampleRequest) -> bool:
    """Whether ``left`` is as of a later time than ``right``."""

    if left.as_of_time is None or right.as_of_time is None:
        return False
    return cutoff_to_epoch(left.as_of_time) > cutoff_to_epoch(right.as_of_time)


def _read_paths(sample: SampleSpec, *, windows: bool = False) -> dict[tuple[str, ...], set[Any]]:
    """Each relation path the sample reads, with the time columns it filters on.

    With ``windows``, each column comes as ``(column, start, stop)``.
    """

    reads: dict[tuple[str, ...], set[Any]] = {}

    def rows(base: tuple[str, ...], spec: Rows) -> None:
        path = base + spec.path
        if path:
            time = spec.time
            reads.setdefault(path, set()).add(
                (time.column, time.start, time.stop) if time else (None, None, 0)
            )

    def value(base: tuple[str, ...], item: Any) -> None:
        if isinstance(item, Field):
            if item.path:
                reads.setdefault(base + item.path, set()).add((item.time_column, None, 0))
        elif isinstance(item, Aggregate):
            source = item.source
            while isinstance(source, GroupBy):
                source = source.source
            rows(base, source)
        elif isinstance(item, Compare):
            value(base, item.left)

    for item in sample.entity_values.values():
        value((), item)
    for spec in (*sample.events.values(), *sample.current_events.values()):
        rows((), spec.rows)
        for item in spec.fields.values():
            value(spec.rows.path, item)
    for dated in sample.dated_entity_values.values():
        assert isinstance(dated, DatedEntityValue)
        rows((), dated.rows)
        for item in (dated.field, *dated.fields.values()):
            value(dated.rows.path, item)
    if windows:
        return reads
    return {path: {column for column, _, _ in bounds} for path, bounds in reads.items()}


# -- applying edits ------------------------------------------------------------


class Variants:
    """Variant samples over one anchor's rows, read and normalized once.

    Tables an edit set leaves alone, and their indexes, are shared with the
    unedited rows.
    """

    def __init__(self, base: Any, schema: DataSchema, sample: SampleSpec, request: SampleRequest):
        self._base = base
        self._tables = {table.name: table for table in schema.tables}
        entity = self._tables[sample.entity.table]
        self._entity = (
            entity.name,
            entity.columns[entity.primary_key].normalize(request.entity_id),
        )
        self._cutoff = cutoff_to_epoch(request.as_of_time)
        self._positions = {
            name: {self._identity(name, row): index for index, row in enumerate(rows)}
            for name, rows in base._tables.items()
        }
        self._next_ordinal = {
            name: max((row.ordinal for row in rows), default=-1) + 1
            for name, rows in base._tables.items()
        }

    def _identity(self, table: str, row: Any) -> Any:
        key = self._tables[table].primary_key
        return row.ordinal if key is None else row.values[key]

    def _late(self, table: str, values: Mapping[str, Any]) -> bool:
        # The in-memory engine keeps a row without a time where a uniform hop reaches it.
        clock = table_clock(self._tables[table])
        if clock is None or values[clock] is None:
            return False
        return timestamp_to_epoch(values[clock]) > self._cutoff

    def builder(self, edits: Sequence[Edit]) -> tuple[Any, list[tuple[bool, str | None]]]:
        """The sample builder for ``edits`` and, per edit, (applied, reason)."""

        base = self._base._tables
        changed, added, report = self.changes(edits)
        delta = {}
        for table in {*changed, *added}:
            edited = changed.get(table, {})
            old = [base[table][self._positions[table][key]] for key in edited]
            new = [row for row in edited.values() if row is not None]
            delta[table] = _Delta(set(edited), old, [*new, *added.get(table, ())])
        return _variant_builder(self._base, delta, self._identity), report

    def changes(self, edits: Sequence[Edit]) -> tuple[dict, dict, list[tuple[bool, str | None]]]:
        """What ``edits`` do to the unedited rows.

        Per table: unedited rows replaced, by key, with their edited row or
        ``None`` when removed; rows added; and per edit, (applied, reason).
        """

        from kumo.pytorch.engines.in_memory.samples import _Row

        # A unit's edits apply in place of it and report as one.
        grouped = edits
        origin = [i for i, edit in enumerate(edits) for _ in _flat(edit)]
        edits = [inner for edit in edits for inner in _flat(edit)]
        base = self._base._tables
        # Per table, the base rows an edit replaced or deleted (``None``) and the
        # inserted rows by identity, in insertion order. A deleted base key that is
        # inserted again is an inserted row.
        changed: dict[str, dict[Any, Any]] = {}
        added: dict[str, dict[Any, Any]] = {}
        inserts: dict[str, int] = {}
        report = []

        def current(table: str, key: Any) -> Any:
            if key in added.get(table, {}):
                return added[table][key]
            if key in changed.get(table, {}):
                return changed[table][key]
            position = self._positions[table].get(key)
            return None if position is None else base[table][position]

        def put(table: str, key: Any, row: Any) -> None:
            if key in added.get(table, {}):
                if row is None:
                    del added[table][key]
                else:
                    added[table][key] = row
            else:
                changed.setdefault(table, {})[key] = row

        for edit in edits:
            table = edit.table
            definition = self._tables[table]
            if isinstance(edit, InsertRow):
                # Ordinals are never reused, even after deleting an inserted row.
                ordinal = self._next_ordinal[table] + inserts.get(table, 0)
                inserts[table] = inserts.get(table, 0) + 1
                row = _Row(table, dict(edit.row), ordinal)
                key = self._identity(table, row)
                if current(table, key) is not None:
                    raise ValueError(f"InsertRow repeats {table} key {key!r} of an existing row")
                if self._late(table, row.values):
                    report.append((False, "dated after the as-of time; not added"))
                    continue
                added.setdefault(table, {})[key] = row
                report.append((True, None))
                continue
            keys = edit.keys if isinstance(edit, (DeleteRows, ShiftTime)) else (edit.key,)
            missing, dropped = [], []
            for key in keys:
                row = current(table, key)
                if row is None:
                    missing.append(key)
                    continue
                if isinstance(edit, DeleteRows):
                    if (table, key) == self._entity:
                        raise ValueError(f"DeleteRows cannot delete the anchor's own {table} row")
                    put(table, key, None)
                    continue
                values = dict(row.values)
                if isinstance(edit, SetCell):
                    values[edit.column] = edit.value
                else:
                    clock = table_clock(definition)
                    values[clock] = _shift(values[clock], edit.delta)
                # A row a uniform graph hop read after the as-of time stays.
                if self._late(table, values) and not self._late(table, row.values):
                    dropped.append(key)
                    put(table, key, None)
                else:
                    put(table, key, _Row(table, values, row.ordinal))
            applied = len(missing) < len(keys)
            reasons = []
            if missing:
                reasons.append(f"no row the anchor reads has key {_listed(missing)}")
            if dropped:
                reasons.append(f"moved after the as-of time, so dropped: {_listed(dropped)}")
            report.append((applied, "; ".join(reasons) or None))
        added_rows = {table: list(rows.values()) for table, rows in added.items()}
        return changed, added_rows, _regroup(grouped, origin, report)


@dataclass(frozen=True)
class _Delta:
    """One table's edits: the base rows replaced or removed (``old``, their identities in
    ``removed``) and the rows that replace them or are added (``new``)."""

    removed: set[Any]
    old: list[Any]
    new: list[Any]


def _variant_builder(base: Any, delta: Mapping[str, _Delta], identity: Any) -> Any:
    """``base`` with ``delta`` applied: tables and indexes no edit touches are shared."""

    builder = copy.copy(base)
    builder.__class__ = _variant_class(type(base))
    builder._indices = {}
    builder._tables = _Tables(base._tables, delta, identity)
    builder._origin = base
    builder._delta = delta
    builder._identify = identity
    return builder


@functools.cache
def _variant_class(base: type) -> type:
    class VariantSampleBuilder(base):
        # An edited table's indexes are the base ones patched at the values its
        # edits touch, so a variant costs about its edits, not its tables.

        def _index(self, table: str, column: str) -> Any:
            delta = self._delta.get(table)
            if delta is None:
                return self._origin._index(table, column)
            index = self._indices.get((table, column))
            if index is None:
                index = self._indices[(table, column)] = _patched(
                    self._origin._index(table, column),
                    delta,
                    column,
                    lambda row: self._identify(table, row),
                    self._row_sort_key,
                )
            return index

    return VariantSampleBuilder


class _Tables(Mapping[str, Any]):
    """A variant's tables; an edited one is built only if something reads it whole."""

    def __init__(self, base: Mapping[str, Any], delta: Mapping[str, _Delta], identity: Any):
        self._base = base
        self._delta = delta
        self._identity = identity
        self._built: dict[str, tuple] = {}

    def __getitem__(self, table: str) -> Any:
        delta = self._delta.get(table)
        if delta is None:
            return self._base[table]
        if table not in self._built:
            kept = (
                row for row in self._base[table] if self._identity(table, row) not in delta.removed
            )
            self._built[table] = (*kept, *delta.new)
        return self._built[table]

    def __iter__(self) -> Any:
        return iter(self._base)

    def __len__(self) -> int:
        return len(self._base)


class _Patched(Mapping[Any, tuple]):
    """A base index with the entries at some values replaced; an empty entry is absent."""

    def __init__(self, base: Mapping[Any, tuple], patch: Mapping[Any, tuple]):
        self._base = base
        self._patch = patch

    def __getitem__(self, value: Any) -> tuple:
        rows = self._patch[value] if value in self._patch else self._base[value]
        if not rows:
            raise KeyError(value)
        return rows

    def __iter__(self) -> Any:
        yield from (value for value in self._base if value not in self._patch)
        yield from (value for value, rows in self._patch.items() if rows)

    def __len__(self) -> int:
        return sum(1 for _value in self)


def _patched(base: Mapping[Any, Any], delta: _Delta, column: str, identity: Any, order: Any):
    touched = {row.values[column] for row in (*delta.old, *delta.new)} - {None}
    patch = {}
    for value in touched:
        rows = [row for row in base.get(value, ()) if identity(row) not in delta.removed]
        rows.extend(row for row in delta.new if row.values[column] == value)
        patch[value] = tuple(sorted(rows, key=order))
    return _Patched(base, patch)


def _flat(edit: Any) -> tuple[Any, ...]:
    return edit.edits if isinstance(edit, UnitEdits) else (edit,)


def _regroup(
    edits: Sequence[Any], origin: list[int], report: list[tuple[bool, str | None]]
) -> list[tuple[bool, str | None]]:
    """``report`` of flattened edits, one entry per edit in ``edits``."""

    parts: list[list[tuple[bool, str | None]]] = [[] for _ in edits]
    for index, item in zip(origin, report, strict=True):
        parts[index].append(item)
    result = []
    for edit, items in zip(edits, parts, strict=True):
        if isinstance(edit, UnitEdits) and not items:
            label = edit.edit.label
            result.append((False, f"no {edit.edit.unit!r} unit has label {label!r}"))
            continue
        reasons = [reason for _, reason in items if reason]
        result.append((any(applied for applied, _ in items), "; ".join(reasons) or None))
    return result


def _shift(value: Any, seconds: int) -> Any:
    if isinstance(value, dt.datetime):
        return value + dt.timedelta(seconds=seconds)
    return value + dt.timedelta(days=seconds // 86_400)


def _listed(keys: list[Any]) -> str:
    return ", ".join(repr(key) for key in keys)


def same_sample(left: BuiltSample, right: BuiltSample) -> bool:
    """Whether two built samples hold the same data, ignoring their IDs."""

    return (
        left.history == right.history
        and left.targets == right.targets
        and left.current_events == right.current_events
    )
