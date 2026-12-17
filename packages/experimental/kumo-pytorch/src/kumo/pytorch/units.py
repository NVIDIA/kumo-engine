# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explanation units resolved for one request: which source rows each unit holds.

`Task.units` and `ServingAssembler.units` group the rows one request may read
by the contract's `Unit` declarations, or by `default_units`. Each resulting
`UnitInstance` lists its source keys, which of them reach the model, and the
edits that remove it, so a unit is one player for a perturbation explainer.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from kumo.pytorch.contract.sample import Field, SampleRequest, SampleSpec, destination_table
from kumo.pytorch.contract.schema import DataSchema, table_clock
from kumo.pytorch.contract.units import Unit
from kumo.pytorch.edits import DeleteRows, Edit, RemoveUnit, SetCell, UnitEdits, _key

if TYPE_CHECKING:
    from kumo.pytorch.spec import DataLoaderSpec

__all__ = ["UnitInstance", "Units", "default_units"]


@dataclass(frozen=True)
class UnitInstance:
    """One unit of one request: the source rows it groups.

    ``keys`` holds every row of the unit the request may read: up to its as-of
    time on the relation paths the sample follows, without window starts, row
    limits or filters, as `Task.perturb` reads them. Of those, ``in_input``
    reached an event input, and ``truncated`` were read for one but left out
    by its ``max_events``/``keep`` limit, ``missing="skip_event"`` or a
    `Flatten` cap. The rest are outside every event window or limit; entity
    values such as counts may still read them.

    :param unit: the unit's name.
    :param label: the group value, bucket start (a UTC ``datetime``, or a
        ``date`` for a ``date32`` clock), row key, table name or column name.
    :param path: labels from the outermost unit it is ``within`` down to this one.
    :param table: the table its rows are in.
    :param keys: primary keys, or row IDs for a keyless table, oldest first.
    :param in_input: the keys in an event input.
    :param truncated: the keys an event input read but left out.
    :param column: for a column unit, the column; otherwise ``None``.
    :param parent: the index in `Units` of the unit it is within, or ``None``.
    :param start: the earliest clock value of its rows, or ``None``.
    :param end: the latest clock value of its rows, or ``None``.
    """

    unit: str
    label: Any
    path: tuple[Any, ...]
    table: str
    keys: tuple[Any, ...]
    in_input: tuple[Any, ...]
    truncated: tuple[Any, ...]
    column: str | None = None
    parent: int | None = None
    start: Any = None
    end: Any = None

    def edits(self) -> tuple[Edit, ...]:
        """The edits that remove this unit: one `DeleteRows`, or for a column
        unit a `SetCell` to ``None`` per row."""

        if self.column is None:
            return (DeleteRows(self.table, self.keys),)
        return tuple(SetCell(self.table, key, self.column, None) for key in self.keys)


@dataclass(frozen=True)
class Units(Sequence[UnitInstance]):
    """The units of one request, parents before the units within them.

    Units are ordered by name, a parent unit before those within it, and
    within a unit by their parent, then by their earliest row.

    :param instances: every unit with at least one row.
    :param definitions: the `Unit` declarations used.
    :param fingerprint: their identity, as `DataLoaderSpec.units_fingerprint`.
    """

    instances: tuple[UnitInstance, ...]
    definitions: Mapping[str, Unit]
    fingerprint: str

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, index):  # type: ignore[override]
        return self.instances[index]

    def __iter__(self) -> Iterator[UnitInstance]:
        return iter(self.instances)

    def of(self, unit: str) -> list[UnitInstance]:
        """The instances of one unit, in order."""

        if unit not in self.definitions:
            raise KeyError(f"no unit {unit!r}; units are {sorted(self.definitions)}")
        return [item for item in self.instances if item.unit == unit]

    def find(self, unit: str, label: Any) -> list[UnitInstance]:
        """The instances of ``unit`` whose label equals ``label`` or its text.

        Several match when a unit ``within`` another was split by its parent.
        """

        return [item for item in self.of(unit) if _matches(item.label, label)]

    def to_arrow(self):
        """One row per instance: ``index``, ``unit``, ``label`` (as text),
        ``parent``, ``table``, ``column``, ``rows``, ``in_input``, ``truncated``,
        ``start`` and ``end`` (as text)."""

        import pyarrow as pa

        items = self.instances
        return pa.table(
            {
                "index": pa.array(range(len(items)), pa.int64()),
                "unit": pa.array([item.unit for item in items], pa.string()),
                "label": pa.array([label_text(item.label) for item in items], pa.string()),
                "parent": pa.array([item.parent for item in items], pa.int64()),
                "table": pa.array([item.table for item in items], pa.string()),
                "column": pa.array([item.column for item in items], pa.string()),
                "rows": pa.array([len(item.keys) for item in items], pa.int64()),
                "in_input": pa.array([len(item.in_input) for item in items], pa.int64()),
                "truncated": pa.array([len(item.truncated) for item in items], pa.int64()),
                "start": pa.array([_text(item.start) for item in items], pa.string()),
                "end": pa.array([_text(item.end) for item in items], pa.string()),
            }
        )


def label_text(value: Any) -> str | None:
    """A unit label as text: ISO for times, hex for bytes."""

    return _text(value)


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.hex()
    return str(value)


def _matches(label: Any, wanted: Any) -> bool:
    if label is None or wanted is None:
        return label is None and wanted is None
    try:
        if label == wanted:
            return True
    except TypeError:
        pass
    return isinstance(wanted, str) and _text(label) == wanted


# -- declarations ---------------------------------------------------------------


def units_fingerprint(units: Mapping[str, Unit]) -> str:
    """SHA-256 identity of unit declarations; their order does not change it."""

    from kumo.pytorch.spec import _encode

    payload = json.dumps(_encode(dict(units)), sort_keys=True, allow_nan=False).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _tables_read(schema: DataSchema, sample: SampleSpec) -> tuple[set[str], set[str], set[str]]:
    """Other than the entity table: the tables the sample reads along relation
    paths, those it reads as event rows, and those its graph neighborhoods reach."""

    from kumo.pytorch.edit_graphs import _traversals
    from kumo.pytorch.edits import _read_paths

    entity = sample.entity.table
    tables = set()
    for path in _read_paths(sample):
        for depth in range(1, len(path) + 1):
            tables.add(destination_table(schema, entity, path[:depth]))
    events = {
        destination_table(schema, entity, spec.rows.path)
        for spec in (*sample.events.values(), *sample.current_events.values())
    }
    relations = {relation.name: relation for relation in schema.relations}
    graph = set()
    for traversal in _traversals(sample):
        relation = relations[traversal.relation]
        graph |= {relation.left_table, relation.right_table}
    return tables - {entity}, events - {entity}, graph - {entity}


def default_units(contract: DataLoaderSpec) -> dict[str, Unit]:
    """The units used when a contract declares none.

    - ``"{table}"``: every row of each table the sample reads, other than the
      entity table, along relation paths or through a graph neighborhood.
    - ``"{table}.row"``: each row of each table read as events, within ``"{table}"``.
    - ``"{entity}.{column}"``: each column of the entity table an entity
      value reads directly.
    """

    schema, sample = contract.schema, contract.sample
    entity = sample.entity.table
    definition = next(table for table in schema.tables if table.name == entity)
    related, events, graph = _tables_read(schema, sample)
    result: dict[str, Unit] = {}
    for table in sorted(related | graph):
        result[table] = Unit(table)
        if table in events:
            result[f"{table}.row"] = Unit(table, each_row=True, within=table)
    for value in sample.entity_values.values():
        if (
            isinstance(value, Field)
            and not value.path
            and value.column not in (definition.primary_key, table_clock(definition))
        ):
            result.setdefault(f"{entity}.{value.column}", Unit(entity, column=value.column))
    return result


def unit_issues(
    contract: DataLoaderSpec, units: Mapping[str, Unit]
) -> list[tuple[str, str, str | None]]:
    """Problems with ``units`` for ``contract``, as (path, message, suggestion)."""

    schema, sample = contract.schema, contract.sample
    tables = {table.name: table for table in schema.tables}
    entity = sample.entity.table
    try:
        related, _events, graph = _tables_read(schema, sample)
        related |= graph
    except (KeyError, ValueError):
        related = set(tables) - {entity}
    issues = []
    for name, unit in units.items():
        path = f"units.{name}"
        if not isinstance(unit, Unit):
            issues.append((path, f"is {type(unit).__name__}, not a Unit", None))
            continue
        table = tables.get(unit.table)
        if table is None:
            issues.append((f"{path}.table", f"unknown table {unit.table!r}", None))
            continue
        if unit.table not in related and unit.table != entity:
            issues.append(
                (
                    f"{path}.table",
                    f"the sample reads no rows of {unit.table!r}",
                    "group a table the sample reads",
                )
            )
        clock = table_clock(table)
        for attribute in ("group_by", "column"):
            column = getattr(unit, attribute)
            if column is not None and column not in table.columns:
                issues.append(
                    (f"{path}.{attribute}", f"{unit.table!r} has no column {column!r}", None)
                )
        if unit.column is not None and unit.column in (table.primary_key, clock):
            issues.append(
                (
                    f"{path}.column",
                    f"{unit.table}.{unit.column} is the table's key or clock",
                    "remove rows with a row unit instead",
                )
            )
        if unit.table == entity and unit.column is None:
            issues.append(
                (
                    f"{path}.table",
                    f"{entity!r} is the sample's entity table; its row cannot be removed",
                    "declare a column unit on it",
                )
            )
        if unit.bucket is not None:
            if clock is None:
                issues.append((f"{path}.bucket", f"{unit.table!r} has no clock to bucket", None))
            elif unit.bucket == "hour" and table.columns[clock].name == "date32":
                issues.append(
                    (f"{path}.bucket", f"{unit.table}.{clock} is a date32; it has no hours", None)
                )
        if unit.within is not None:
            parent = units.get(unit.within)
            if parent is None:
                issues.append((f"{path}.within", f"no unit {unit.within!r}", None))
            elif not isinstance(parent, Unit) or parent.table != unit.table:
                issues.append(
                    (f"{path}.within", f"unit {unit.within!r} is not on table {unit.table!r}", None)
                )
            elif parent.column is not None:
                issues.append((f"{path}.within", f"unit {unit.within!r} is a column unit", None))
            else:
                seen = {name}
                current = unit.within
                while current is not None and isinstance(units.get(current), Unit):
                    if current in seen:
                        issues.append(
                            (f"{path}.within", "units are within each other in a cycle", None)
                        )
                        break
                    seen.add(current)
                    current = units[current].within
    return issues


def checked_units(contract: DataLoaderSpec, units: Mapping[str, Unit] | None) -> dict[str, Unit]:
    """``units``, or the contract's, or the defaults, checked against ``contract``."""

    if units is None:
        units = contract.units or default_units(contract)
    if not isinstance(units, Mapping):
        raise TypeError("units must be a mapping of names to Unit")
    issues = unit_issues(contract, units)
    if issues:
        from kumo.pytorch.spec import ValidationError, ValidationIssue

        raise ValidationError([ValidationIssue(*issue) for issue in issues])
    return dict(units)


# -- resolution -------------------------------------------------------------------


def resolve(
    units: Mapping[str, Unit],
    schema: DataSchema,
    sample: SampleSpec,
    request: SampleRequest,
    builder: Any,
    provenance: Any = None,
) -> Units:
    """Group the rows ``request`` may read in ``builder`` into ``units``.

    ``builder`` is an in-memory sample builder over the request's rows; the
    rows grouped are those the widened relation paths of `fetch_rows` reach,
    and, other than the entity's, those its graph neighborhoods reach from the
    anchor without fanout limits (`edit_graphs.reach`). ``provenance``, from
    the unedited sample, marks keys in or truncated from event inputs, and
    graph rows in the sampled neighborhood as in an input.
    """

    from kumo.pytorch.edits import reachable_keys

    definitions = {table.name: table for table in schema.tables}
    reachable = reachable_keys(builder, schema, sample, request)
    if sample.neighborhoods:
        from kumo.pytorch.edit_graphs import MemoryGraphs, _memory_reach, _RowsGraph

        graph = _RowsGraph(MemoryGraphs(schema), builder)
        for table, keys in _memory_reach(graph, sample, request, set()).items():
            if table != sample.entity.table:
                reachable.setdefault(table, []).extend(keys)
    rows: dict[str, list[Any]] = {}
    for table, keys in reachable.items():
        definition = definitions[table]
        index = {
            (
                row.ordinal
                if definition.primary_key is None
                else row.values[definition.primary_key]
            ): row
            for row in builder._tables[table]
        }
        rows[table] = [index[key] for key in dict.fromkeys(keys) if key in index]
    status = _status(definitions, provenance)

    order = _order(units)
    paths: dict[str, dict[Any, tuple[Any, ...]]] = {}
    found: dict[tuple[str, tuple[Any, ...]], int] = {}
    instances: list[UnitInstance] = []
    for name in order:
        unit = units[name]
        definition = definitions[unit.table]
        key_column = definition.primary_key
        clock = table_clock(definition)
        table_rows = rows.get(unit.table, [])
        if not table_rows:
            continue
        own: dict[Any, tuple[Any, ...]] = {}
        groups: dict[tuple[Any, ...], list[Any]] = {}
        for position, row in enumerate(table_rows):
            key = row.ordinal if key_column is None else row.values[key_column]
            kind = unit.kind
            if kind == "group":
                label = row.values[unit.group_by]
            elif kind == "bucket":
                label = _bucket(row.values[clock], unit.bucket)
            elif kind == "row":
                label = key
            elif kind == "column":
                label = unit.column
            else:
                label = unit.table
            path = (label,) if unit.within is None else (*paths[unit.within][key], label)
            own[key] = path
            groups.setdefault(path, []).append((position, row, key))
        paths[name] = own

        def sort_key(item: tuple[tuple[Any, ...], list[Any]], clock=clock) -> tuple:
            path, members = item
            parent = found.get((unit.within, path[:-1])) if unit.within else None
            first = min(
                (_epoch(row.values[clock]) for _, row, _ in members if clock is not None),
                default=None,
            )
            return (
                -1 if parent is None else parent,
                first is None,
                first if first is not None else 0,
                members[0][0],
            )

        for path, members in sorted(groups.items(), key=sort_key):
            members.sort(
                key=lambda item, clock=clock: (
                    _epoch(item[1].values[clock]) if clock is not None else 0,
                    item[0],
                )
            )
            keys = tuple(key for _, _, key in members)
            times = [row.values[clock] for _, row, _ in members if clock is not None]
            times = [value for value in times if value is not None]
            seen = status.get(unit.table, {})
            instances.append(
                UnitInstance(
                    unit=name,
                    label=path[-1],
                    path=path,
                    table=unit.table,
                    keys=keys,
                    in_input=tuple(key for key in keys if seen.get(key) == "input"),
                    truncated=tuple(key for key in keys if seen.get(key) == "truncated"),
                    column=unit.column,
                    parent=found.get((unit.within, path[:-1])) if unit.within else None,
                    start=min(times, key=_epoch) if times else None,
                    end=max(times, key=_epoch) if times else None,
                )
            )
            found[(name, path)] = len(instances) - 1
    return Units(tuple(instances), dict(units), units_fingerprint(units))


def _order(units: Mapping[str, Unit]) -> list[str]:
    """Unit names sorted, each after the unit it is within."""

    result: list[str] = []

    def visit(name: str) -> None:
        if name in result:
            return
        parent = units[name].within
        if parent is not None:
            visit(parent)
        result.append(name)

    for name in sorted(units):
        visit(name)
    return result


def _status(definitions: Mapping[str, Any], provenance: Any) -> dict[str, dict[Any, str]]:
    """Per table and key, ``"input"`` or ``"truncated"`` from event provenance,
    and ``"input"`` for graph nodes."""

    result: dict[str, dict[Any, str]] = {}
    if provenance is None:
        return result
    found = [
        (table, key, excluded)
        for events in provenance.events.values()
        for table, key, excluded in zip(
            events["table"].to_pylist(),
            events["key"].to_pylist(),
            events["excluded"].to_pylist(),
            strict=True,
        )
    ]
    found += [
        (table, key, False)
        for tables in provenance.nodes.values()
        for table, nodes in tables.items()
        for key in nodes["key"].to_pylist()
    ]
    for table, key, excluded in found:
        if key is None:
            continue
        definition = definitions[table]
        if definition.primary_key is None:
            key = int(key)
        elif isinstance(key, str):
            key = _key(definition.columns[definition.primary_key], key)
        seen = result.setdefault(table, {})
        if not excluded:
            seen[key] = "input"
        else:
            seen.setdefault(key, "truncated")
    return result


def _epoch(value: Any) -> int:
    from kumo.pytorch.data.records import timestamp_to_epoch

    return timestamp_to_epoch(value)


def _bucket(value: Any, bucket: str) -> Any:
    """The start of ``value``'s calendar bucket, in UTC."""

    if value is None:
        return None
    if isinstance(value, dt.datetime):
        value = value.astimezone(dt.UTC) if value.tzinfo else value.replace(tzinfo=dt.UTC)
        if bucket == "hour":
            return value.replace(minute=0, second=0, microsecond=0)
        value = value.replace(hour=0, minute=0, second=0, microsecond=0)
    elif not isinstance(value, dt.date):
        raise TypeError(f"cannot bucket clock value {value!r}")
    if bucket == "week":
        return value - dt.timedelta(days=value.weekday())
    if bucket == "month":
        return value.replace(day=1)
    return value


def expand(variants: Sequence[Sequence[Edit]], units: Units) -> tuple[tuple[Edit, ...], ...]:
    """``variants`` with each `RemoveUnit` replaced by the row edits it stands for."""

    result = []
    for edits in variants:
        expanded = []
        for edit in edits:
            if isinstance(edit, RemoveUnit):
                matched = units.find(edit.unit, edit.label)
                unit = units.definitions[edit.unit]
                if unit.column is None:
                    keys = tuple(dict.fromkeys(key for item in matched for key in item.keys))
                    inner = (DeleteRows(unit.table, keys),) if keys else ()
                else:
                    inner = tuple(edit for item in matched for edit in item.edits())
                edit = UnitEdits(edit, unit.table, inner)
            expanded.append(edit)
        result.append(tuple(expanded))
    return tuple(result)
