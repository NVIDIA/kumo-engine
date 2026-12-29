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

A row is dated by the clock each read of its table uses: the read's
``TimeWindow`` or ``Field`` time column, else the table's clock. A row no read
can see at the as-of time is never read, and no edit brings it in.
"""

from __future__ import annotations

import copy
import datetime as dt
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

__all__ = ["DeleteRows", "Edit", "InsertRow", "SetCell", "ShiftTime"]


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

    A row moved past the anchor's as-of time is dropped. It is dated by the
    clocks the sample reads its table by, so shifting a table clock no read
    uses changes nothing.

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

    A row dated after the anchor's as-of time, by the clocks the sample reads
    its table by, is not added.

    :param table: the table to add to.
    :param row: column name to a value of its declared type.
    """

    table: str
    row: Mapping[str, Any]


Edit = DeleteRows | SetCell | ShiftTime | InsertRow
"""One edit: `DeleteRows`, `SetCell`, `ShiftTime` or `InsertRow`."""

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
    schema: DataSchema, sample: SampleSpec, variants: Sequence[Sequence[Edit]]
) -> tuple[tuple[Edit, ...], ...]:
    """``variants`` with keys and values normalized to their declared types.

    Refused, naming the variant, edit, table and column: an unknown table or
    column, a value or key not of its declared type, a ``SetCell`` on a primary
    key or that clears a clock (the table's, or one the sample reads it by), a
    ``ShiftTime`` on a table without a clock, and an ``InsertRow`` without a
    primary key or one of those clocks.
    """

    if isinstance(variants, (str, bytes)) or not isinstance(variants, Sequence):
        raise TypeError("variants must be a sequence of edit sequences")
    tables = {table.name: table for table in schema.tables}
    reads = read_clocks(schema, sample)
    result = []
    for v, edits in enumerate(variants):
        if isinstance(edits, (str, bytes)) or not isinstance(edits, Sequence):
            raise TypeError(f"variants[{v}] must be a sequence of edits")
        checked = []
        for e, edit in enumerate(edits):
            where = f"variants[{v}][{e}]"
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
            # The read clocks too: a read cannot place a row without a time.
            clocks = [c for c in dict.fromkeys((clock, *sorted(reads.get(table.name) or ()))) if c]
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
                if edit.column in clocks and edit.value is None:
                    what = "the clock" if edit.column == clock else "a clock the sample reads"
                    raise ValueError(
                        f"{where}: {table.name}.{edit.column} is {what}; it needs a time"
                    )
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
                for name in clocks:
                    if row[name] is None:
                        raise ValueError(f"{where}: InsertRow needs clock {table.name}.{name}")
                edit = replace(edit, row=row)
            checked.append(edit)
        result.append(tuple(checked))
    if sample.neighborhoods or sample.candidate_sets:
        raise ValueError(
            "perturb does not support graph neighborhoods or candidate sets yet; "
            "see the limitations page"
        )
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
    """Every row the anchor's variants may read, and where inserted keyless rows' IDs start.

    Returns, per table fetched, its rows as an Arrow table and, for a keyless
    table, their row IDs; and, per keyless table an `InsertRow` names, one past
    its largest stored row ID, so an inserted row never takes a stored row's ID
    whichever rows were fetched.

    Each relation path the sample reads is fetched without its window start,
    row limit, filters or active interval, so an edit can bring older rows into
    a window or let the next row fill a limit. Rows stop at the as-of time.
    Rows the ``variants`` name, by primary key or keyless row ID, are fetched
    too, and so are the rows an edited relation column of the anchor's row
    points at, so an edited foreign key reads what the new key reaches. These
    are fetched whatever their time, as serving holds them: `Variants` never
    reads one dated after the as-of time, and its key stays taken.

    Refused: a path of more than one relation, and an edit to the anchor's
    row that links it to rows found by a column other than their primary key.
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
    # The anchor's key as its declared type normalizes it, as native lookup does, so
    # it matches edit keys and an equal key fetched again.
    anchor = tables[entity].columns[tables[entity].primary_key].normalize(request.entity_id)
    named = _edited_rows(schema, entity, paths, anchor, variants)
    fetches: dict[str, EventSpec] = {}
    names: dict[str, str] = {}
    for (relation,), columns in paths.items():
        table = tables[destination_table(schema, entity, (relation,))]
        for column in sorted(columns, key=str):
            column = column or table_clock(table)
            if column is None:
                raise ValueError(
                    f"perturb needs a clock on table {table.name!r} to find the rows "
                    f"relation path {[relation]} reaches"
                )
            name = f"{len(fetches)}"
            names[name] = table.name
            fetches[name] = EventSpec(
                Rows((relation,), time=TimeWindow(column, None, 0), distinct=True),
                {"_": Constant(None, DType("int64"))},
            )
    found: dict[str, list[Any]] = {entity: [anchor]}
    if fetches:
        spec = SampleSpec(sample.entity, events=fetches)
        (built,) = source.build(spec, [replace(request, targets=(), candidates={})])
        for event in built.history.events:
            if event.key is not None:
                found.setdefault(names[event.source], []).append(event.key)
    for name, keys in named.items():
        definition = tables[name]
        keys = sorted(keys, key=repr)
        if definition.primary_key is None:
            # Rows carry no ID, so look each up alone; an ID the table lacks finds none.
            stored = [
                key
                for key in keys
                if source.source_rows(name, _key_array(definition, [key])).num_rows
            ]
        else:
            rows = source.source_rows(name, _key_array(definition, keys))
            stored = rows[definition.primary_key].to_pylist()
        found.setdefault(name, []).extend(stored)
    result = {}
    for name, keys in found.items():
        definition = tables[name]
        unique = list(dict.fromkeys(keys))
        rows = source.source_rows(name, _key_array(definition, unique))
        result[name] = (rows, unique if definition.primary_key is None else None)
    ends = {
        edit.table: source.row_id_end(edit.table)
        for edits in variants
        for edit in edits
        if isinstance(edit, InsertRow) and tables[edit.table].primary_key is None
    }
    return result, ends


def _key_array(definition: Any, keys: Sequence[Any]) -> Any:
    import pyarrow as pa

    if definition.primary_key is None:
        return pa.array(keys, type=pa.int64())
    return pa.array(keys, type=definition.columns[definition.primary_key].to_arrow())


def _edited_rows(
    schema: DataSchema,
    entity: str,
    paths: Mapping[tuple[str, ...], Any],
    anchor: Any,
    variants: Sequence[Sequence[Edit]],
) -> dict[str, set[Any]]:
    """Primary keys (keyless row IDs) of the rows edits name, and of the rows an edit to
    the anchor's row, normalized key ``anchor``, points a read relation at. Refuses a
    link to rows not found by their primary key."""

    tables = {table.name: table for table in schema.tables}
    relations = {relation.name: relation for relation in schema.relations}
    keys: dict[str, set[Any]] = {}
    for edit in (edit for edits in variants for edit in edits):
        key = tables[edit.table].primary_key
        if isinstance(edit, InsertRow):
            if key is not None:  # an inserted keyless row gets a new row ID
                keys.setdefault(edit.table, set()).add(edit.row[key])
        else:
            named = edit.keys if isinstance(edit, (DeleteRows, ShiftTime)) else (edit.key,)
            keys.setdefault(edit.table, set()).update(named)
        # Only the anchor's row starts a path: an inserted row is never the anchor.
        if not isinstance(edit, SetCell) or (edit.table, edit.key) != (entity, anchor):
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


def _read_paths(sample: SampleSpec) -> dict[tuple[str, ...], set[str | None]]:
    """Each relation path the sample reads, with the time columns it filters on."""

    reads: dict[tuple[str, ...], set[str | None]] = {}

    def rows(base: tuple[str, ...], spec: Rows) -> None:
        path = base + spec.path
        if path:
            reads.setdefault(path, set()).add(spec.time.column if spec.time else None)

    def value(base: tuple[str, ...], item: Any) -> None:
        if isinstance(item, Field):
            if item.path:
                reads.setdefault(base + item.path, set()).add(item.time_column)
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
    return reads


def read_clocks(schema: DataSchema, sample: SampleSpec) -> dict[str, frozenset[str] | None]:
    """Per table a relation path of the sample reaches, the clocks its reads stop at.

    Each read stops at the as-of time by its own clock: its ``TimeWindow`` or
    ``Field`` time column, else the table's clock. A table some read does not
    filter by time, such as the middle of a longer path, maps to ``None``.
    """

    tables = {table.name: table for table in schema.tables}
    clocks: dict[str, set[str] | None] = {}

    def read(start: str, path: tuple[str, ...], column: str | None) -> str:
        table = start
        for index, relation in enumerate(path):
            table = destination_table(schema, table, (relation,))
            last = index == len(path) - 1
            clock = (column or table_clock(tables[table])) if last else None
            if clock is None:
                clocks[table] = None
            elif clocks.get(table, set()) is not None:
                clocks.setdefault(table, set()).add(clock)
        return table

    def rows(start: str, spec: Rows) -> str:
        return read(start, spec.path, spec.time.column if spec.time else None)

    def value(start: str, item: Any) -> None:
        if isinstance(item, Field):
            read(start, item.path, item.time_column)
        elif isinstance(item, Aggregate):
            source = item.source
            while isinstance(source, GroupBy):
                source = source.source
            rows(start, source)
        elif isinstance(item, Compare):
            value(start, item.left)

    entity = sample.entity.table
    for item in sample.entity_values.values():
        value(entity, item)
    for spec in (*sample.events.values(), *sample.current_events.values()):
        table = rows(entity, spec.rows)
        for item in spec.fields.values():
            value(table, item)
    for dated in sample.dated_entity_values.values():
        assert isinstance(dated, DatedEntityValue)
        table = rows(entity, dated.rows)
        for item in (dated.field, *dated.fields.values()):
            value(table, item)
    return {table: None if found is None else frozenset(found) for table, found in clocks.items()}


# -- applying edits ------------------------------------------------------------


class Variants:
    """Variant samples over one anchor's rows, read and normalized once.

    Tables an edit set leaves alone, and their indexes, are shared with the
    unedited rows.
    """

    def __init__(
        self,
        base: Any,
        schema: DataSchema,
        sample: SampleSpec,
        request: SampleRequest,
        row_id_ends: Mapping[str, int] | None = None,
    ):
        """``row_id_ends``: per keyless table, one past its largest stored row ID,
        when ``base`` holds only some of its rows."""

        self._base = base
        self._tables = {table.name: table for table in schema.tables}
        entity = self._tables[sample.entity.table]
        self._entity = (
            entity.name,
            entity.columns[entity.primary_key].normalize(request.entity_id),
        )
        self._cutoff = cutoff_to_epoch(request.as_of_time)
        self._clocks = read_clocks(schema, sample)
        self._positions = {
            name: {self._identity(name, row): index for index, row in enumerate(rows)}
            for name, rows in base._tables.items()
        }
        # Inserted rows' IDs start past every stored row's, fetched or not.
        ends = row_id_ends or {}
        self._row_id_ends = {
            name: max(ends.get(name, 0), max((row.ordinal for row in rows), default=-1) + 1)
            for name, rows in base._tables.items()
        }

    def _identity(self, table: str, row: Any) -> Any:
        key = self._tables[table].primary_key
        return row.ordinal if key is None else row.values[key]

    def _seen(self, table: str, key: Any, values: Mapping[str, Any]) -> bool:
        """Whether the anchor can read a row with ``values`` at the as-of time.

        It can read its own row, and a row some read of ``table`` sees by that
        read's clock.
        """

        clocks = self._clocks.get(table)
        return (
            not clocks
            or (table, key) == self._entity
            or any(
                values[clock] is not None and timestamp_to_epoch(values[clock]) <= self._cutoff
                for clock in clocks
            )
        )

    def builder(self, edits: Sequence[Edit]) -> tuple[Any, list[tuple[bool, str | None]]]:
        """The sample builder for ``edits`` and, per edit, (applied, reason)."""

        from kumo.pytorch.engines.in_memory.samples import _Row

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
                ordinal = self._row_id_ends[table] + inserts.get(table, 0)
                inserts[table] = inserts.get(table, 0) + 1
                row = _Row(table, dict(edit.row), ordinal)
                key = self._identity(table, row)
                if current(table, key) is not None:
                    raise ValueError(f"InsertRow repeats {table} key {key!r} of an existing row")
                if not self._seen(table, key, row.values):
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
                if isinstance(edit, DeleteRows) and (table, key) == self._entity:
                    raise ValueError(f"DeleteRows cannot delete the anchor's own {table} row")
                if not self._seen(table, key, row.values):
                    # Dated after the as-of time: no edit brings it in, but deleting
                    # it frees its key for an InsertRow.
                    missing.append(key)
                    if isinstance(edit, DeleteRows):
                        put(table, key, None)
                    continue
                if isinstance(edit, DeleteRows):
                    put(table, key, None)
                    continue
                values = dict(row.values)
                if isinstance(edit, SetCell):
                    values[edit.column] = edit.value
                else:
                    clock = table_clock(definition)
                    values[clock] = _shift(values[clock], edit.delta)
                if not self._seen(table, key, values):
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
        builder = copy.copy(self._base)
        tables = dict(base)
        for table in {*changed, *added}:
            edited = changed.get(table, {})
            rows = []
            for row in base[table]:
                key = self._identity(table, row)
                row = edited.get(key, row)
                if row is not None:
                    rows.append(row)
            tables[table] = (*rows, *added.get(table, {}).values())
        builder._tables = tables
        builder._indices = {
            key: value
            for key, value in self._base._indices.items()
            if tables[key[0]] is base[key[0]]
        }
        return builder, report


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
