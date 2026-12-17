# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Edit variants of a few anchors, built together.

`VariantSource` serves `ServingAssembler.perturb_many`. Inspectable samples are
built one variant at a time from that variant's edited rows. Model batches are
built for all of an anchor's variants at once: each table's rows and every row
version an edit set creates form one universe, and a variant is a row mask over
it. Values that depend on one row (event fields, times, order, filters and
windows) are computed once per row, an event's window and limit become a masked
top-k over every variant, and an aggregate is evaluated once per distinct set of
rows it reads. A part of the sample the masks can't express, such as a relation
path of two hops through an edited table, is built from the variant's edited
rows instead. Every value comes from `InMemorySampleBuilder`, so both outputs
hold what it builds. Graph neighborhoods are sampled from each variant's rows
by `kumo.pytorch.edit_graphs`, the same way for both outputs.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from kumo.pytorch.contract.sample import (
    Aggregate,
    BuiltSample,
    Compare,
    Derived,
    Field,
    GroupBy,
    Rows,
    SampleRequest,
    SampleSpec,
    _value_evaluation_order,
    destination_table,
    event_value_types,
    sample_value_types,
)
from kumo.pytorch.data.model import ModelSequence, ModelSourceBatch
from kumo.pytorch.data.records import FieldValue, cutoff_to_epoch
from kumo.pytorch.edits import Edit, Variants, same_sample
from kumo.pytorch.engines.in_memory.samples import (
    InMemorySampleBuilder,
    _compare_values,
    _reduction_key,
)

__all__ = ["PerturbedAnchor", "VariantSource"]


@dataclass
class PerturbedAnchor:
    """One anchor, the builder over its rows, its edit sets (``()`` first, unedited), and
    its graph sampler (`edit_graphs.MemoryGraphs` or `edit_graphs.NativeGraphs`), if any."""

    request: SampleRequest
    base: InMemorySampleBuilder
    variants: Variants
    edits: tuple[tuple[Edit, ...], ...]
    graphs: Any = None
    changes: list[tuple[dict, dict, list]] = field(init=False)
    _builders: dict[int, InMemorySampleBuilder] = field(init=False)

    def __post_init__(self) -> None:
        self.changes = [({}, {}, [])] + [self.variants.changes(item) for item in self.edits[1:]]
        self._builders = {0: self.base}

    def builder(self, variant: int) -> InMemorySampleBuilder:
        """The sample builder over variant ``variant``'s rows, built once."""

        if variant not in self._builders:
            self._builders[variant] = self.variants.builder(self.edits[variant])[0]
        return self._builders[variant]


class VariantSource:
    """Samples ``<sample_id>:<k>`` of each anchor: ``k = 0`` unedited, then one per edit set."""

    def __init__(self, schema: Any, sample: SampleSpec, anchors: Sequence[PerturbedAnchor]) -> None:
        self.schema = schema
        self._sample = sample
        self._anchors = list(anchors)
        self.requests: list[SampleRequest] = []
        self._where: dict[Any, tuple[int, int]] = {}
        for index, anchor in enumerate(self._anchors):
            for variant in range(len(anchor.edits)):
                request = dataclasses.replace(
                    anchor.request, sample_id=f"{anchor.request.sample_id}:{variant}"
                )
                if request.sample_id in self._where:
                    raise ValueError(f"perturbed sample ID {request.sample_id!r} is repeated")
                self._where[request.sample_id] = (index, variant)
                self.requests.append(request)
        self._built: dict[Any, BuiltSample] = {}
        self._unchanged: dict[Any, bool] = {}
        self._assembled: dict[int, tuple[SampleSpec, _Assembled]] = {}
        self._graphs: dict[Any, dict[str, Any]] = {}

    def locate(self, sample_id: Any) -> tuple[int, int]:
        """(anchor, variant) of a sample."""

        return self._where[sample_id]

    def report(self, sample_id: Any) -> list[tuple[bool, str | None]]:
        """Per edit of the sample's edit set: (applied, reason)."""

        anchor, variant = self._where[sample_id]
        report = self._anchors[anchor].changes[variant][2]
        if variant and self._same_as_reference(sample_id, anchor):
            return [
                (False, "the sample is the same as sample 0") if applied else (applied, reason)
                for applied, reason in report
            ]
        return report

    def _same_as_reference(self, sample_id: Any, anchor: int) -> bool:
        """Whether the whole sample, graphs included, equals the anchor's sample 0.

        Model output reads its batch's events, which input limits may cut
        short of the contract's; a variant that differs there differs, and one
        that doesn't is built whole to compare, so both outputs report alike.
        """

        reference = f"{self._anchors[anchor].request.sample_id}:0"
        if self._graphs.get(sample_id) != self._graphs.get(reference):
            return False
        if self._unchanged.get(sample_id) is False:
            return False
        return same_sample(self._whole(sample_id), self._whole(reference))

    def _whole(self, sample_id: Any) -> BuiltSample:
        if sample_id not in self._built:
            anchor, variant = self._where[sample_id]
            item = self._anchors[anchor]
            request = dataclasses.replace(item.request, sample_id=sample_id)
            (self._built[sample_id],) = item.builder(variant).build(self._sample, [request])
        return self._built[sample_id]

    # -- inspectable ---------------------------------------------------------------

    def build(self, spec: SampleSpec, requests: Sequence[SampleRequest]) -> list[BuiltSample]:
        result = []
        whole = spec is self._sample or spec == self._sample
        for request in requests:
            anchor, variant = self._where[request.sample_id]
            (sample,) = self._anchors[anchor].builder(variant).build(spec, [request])
            if whole:
                self._built[request.sample_id] = sample
            result.append(sample)
        return result

    # -- graphs --------------------------------------------------------------------

    def sample_graph(
        self, sample: Any, spec: Any, state: Any, roots: Sequence[Any], seed: int, epoch: int
    ) -> Any:
        """Each variant's neighborhood from its own rows, drawn as its unedited anchor's."""

        from kumo.pytorch.edit_graphs import MemoryGraphs

        anchored, walkers = [], []
        for root in roots:
            anchor, variant = self._where[root.sample_id]
            item = self._anchors[anchor]
            # Every variant samples as its anchor: uniform draws differ only by the edits.
            anchored.append(
                (dataclasses.replace(root, sample_id=item.request.sample_id), item.builder(variant))
            )
            walkers.append(item.graphs)
        graphs = walkers[0]
        if isinstance(graphs, MemoryGraphs):
            output, signatures = graphs.sample(sample, spec, state, anchored, seed, epoch)
        else:
            output, signatures = graphs.sample(sample, spec, state, anchored, seed, walkers)
        for root, signature in zip(roots, signatures, strict=True):
            self._graphs.setdefault(root.sample_id, {})[spec.source] = signature
        return output

    # -- model ---------------------------------------------------------------------

    def build_model(self, spec: SampleSpec, requests: Sequence[SampleRequest]) -> ModelSourceBatch:
        return self.build_model_ordered(spec, requests)

    def build_model_ordered(
        self,
        spec: SampleSpec,
        requests: Sequence[SampleRequest],
        *,
        event_orders: Mapping[str, Sequence[str]] | None = None,
    ) -> ModelSourceBatch:
        cached = self._assembled.get(id(spec))
        if cached is None or cached[0] is not spec:
            cached = self._assembled[id(spec)] = (spec, self._assemble(spec))
        assembled = cached[1]
        index = np.fromiter(
            (assembled.position[request.sample_id] for request in requests),
            dtype=np.int64,
            count=len(requests),
        )
        events: dict[str, ModelSequence] = {}
        ordered: dict[tuple[str, str], ModelSequence] = {}
        for name, component in assembled.events.items():
            for order in (event_orders or {}).get(name, ("ascending",)):
                sequence = component.take(index, order)
                events.setdefault(name, sequence)
                ordered[name, order] = sequence
        return ModelSourceBatch(
            sample_ids=tuple(request.sample_id for request in requests),
            entity_ids=tuple(request.entity_id for request in requests),
            evaluation_times=tuple(int(assembled.cutoffs[i]) for i in index),
            entity_type=spec.entity.entity_type,
            entity_values={
                name: values.take(index) for name, values in assembled.entity_values.items()
            },
            events=events,
            ordered_events=ordered,
            targets={},
            row_targets={},
            splits=tuple(request.split for request in requests),
            request_metadata=tuple(
                {"split": request.split, **request.metadata} for request in requests
            ),
        )

    def _assemble(self, spec: SampleSpec) -> _Assembled:
        import pyarrow as pa

        if spec.targets or spec.current_events or spec.dated_entity_values:
            raise ValueError(
                "perturb's model output supports entity values, events and graphs; "
                "use output_format='inspectable'"
            )
        frames = [_frame(anchor, spec) for anchor in self._anchors]
        position, start = {}, 0
        for anchor, frame in zip(self._anchors, frames, strict=True):
            for variant in range(len(anchor.edits)):
                sample_id = f"{anchor.request.sample_id}:{variant}"
                position[sample_id] = start + variant
                if variant:
                    self._unchanged[sample_id] = bool(frame.unchanged[variant])
            start += len(anchor.edits)
        value_types = sample_value_types(self.schema, spec)
        entity_values = {
            name: pa.array(
                [value for frame in frames for value in frame.entity_values[name]],
                type=value_types[name].to_arrow(),
            )
            for name in spec.entity_values
        }
        field_types = event_value_types(self.schema, spec)
        tables = {table.name: table for table in self.schema.tables}
        events = {}
        for name, event in spec.events.items():
            table = tables[destination_table(self.schema, spec.entity.table, event.rows.path)]
            key_type = (
                pa.int64()
                if table.primary_key is None
                else table.columns[table.primary_key].to_arrow()
            )
            parts = [frame.events[name] for frame in frames]
            shift = np.cumsum([0, *(len(part.records.times) for part in parts)])
            counts = np.concatenate([part.counts for part in parts])
            events[name] = _Component(
                offsets=np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
                selected=np.concatenate(
                    [part.selected + offset for part, offset in zip(parts, shift[:-1], strict=True)]
                ).astype(np.int64),
                times=pa.array(
                    [time for part in parts for time in part.records.times], type=pa.int64()
                ),
                keys=pa.array([key for part in parts for key in part.records.keys], type=key_type),
                fields={
                    item: pa.array(
                        [value for part in parts for value in part.records.fields[item]],
                        type=dtype.to_arrow(),
                    )
                    for item, dtype in field_types[name].items()
                },
            )
        cutoffs = np.concatenate(
            [np.full(len(a.edits), f.cutoff, dtype=np.int64) for a, f in zip(self._anchors, frames)]
        )
        return _Assembled(position, cutoffs, entity_values, events)

    def close(self) -> None:
        """Nothing is held open."""


@dataclass
class _Component:
    """One event component over every sample: rows in ascending order, by offsets."""

    offsets: np.ndarray
    selected: np.ndarray
    times: Any
    keys: Any
    fields: Mapping[str, Any]

    def take(self, samples: np.ndarray, order: str) -> ModelSequence:
        import pyarrow as pa

        starts = self.offsets[samples]
        counts = self.offsets[samples + 1] - starts
        bounds = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        within = np.arange(int(bounds[-1]), dtype=np.int64) - np.repeat(bounds[:-1], counts)
        if order == "descending":
            within = np.repeat(counts, counts) - 1 - within
        rows = pa.array(self.selected[np.repeat(starts, counts) + within])
        return ModelSequence(
            offsets=pa.array(bounds),
            timestamps=self.times.take(rows),
            fields={name: values.take(rows) for name, values in self.fields.items()},
            order=order,
            keys=self.keys.take(rows),
        )


@dataclass
class _Assembled:
    position: dict[Any, int]
    cutoffs: np.ndarray
    entity_values: dict[str, Any]
    events: dict[str, _Component]


@dataclass
class _Records:
    """Event rows: their time, key and field values."""

    names: tuple[str, ...]
    times: list[int] = field(default_factory=list)
    keys: list[Any] = field(default_factory=list)
    fields: dict[str, list[Any]] = field(default_factory=dict)
    content: dict[Any, int] = field(default_factory=dict)
    ids: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.fields = {name: [] for name in self.names}

    def add(self, time: int, key: Any, values: Sequence[FieldValue], where: str) -> int:
        found = {}
        for value in values:
            if value.key in found:
                raise ValueError(
                    f"{where}.{value.key} has several values in one row; "
                    "perturb's model output needs one, use output_format='inspectable'"
                )
            found[value.key] = value.value
        for name in self.names:
            self.fields[name].append(found.get(name))
        self.times.append(time)
        self.keys.append(key)
        signature = (time, key, tuple(sorted(found.items())))
        self.ids.append(self.content.setdefault(signature, len(self.content)))
        return len(self.times) - 1


@dataclass
class _Event:
    records: _Records
    selected: np.ndarray  # record per selected row, samples in order, rows ascending
    counts: np.ndarray  # rows per variant


@dataclass
class _Frame:
    cutoff: int
    entity_values: dict[str, list[Any]]
    events: dict[str, _Event]
    unchanged: np.ndarray


def _frame(anchor: PerturbedAnchor, spec: SampleSpec) -> _Frame:
    """Entity values and event rows of each of one anchor's variants."""

    base = anchor.base
    schema = base.schema
    tables = base._table_specs
    request = dataclasses.replace(anchor.request, targets=(), candidates={})
    cutoff = cutoff_to_epoch(request.as_of_time)
    entity = base._entity(spec.entity, request.entity_id, cutoff)
    entity_table = spec.entity.table
    entity_key = base._identity(entity)
    count = len(anchor.edits)
    edited = [frozenset({*changed, *added}) for changed, added, _ in anchor.changes]
    edited_anywhere = frozenset().union(*edited)
    entity_edited = [
        entity_key in changed.get(entity_table, {}) for changed, _, _ in anchor.changes
    ]
    universes: dict[str, tuple[list[Any], np.ndarray]] = {}
    builder = anchor.builder

    def entity_row(variant: int) -> Any:
        return (
            anchor.changes[variant][0][entity_table][entity_key]
            if entity_edited[variant]
            else entity
        )

    if spec.entity.filters or spec.entity.available_from is not None:
        for variant in np.flatnonzero(entity_edited):
            # Refused as the variant's own build refuses it.
            builder(int(variant))._entity(spec.entity, request.entity_id, cutoff)

    def universe(table: str) -> tuple[list[Any], np.ndarray]:
        """Every version of the table's rows, and per variant which it holds."""

        if table not in universes:
            rows = list(base._tables[table])
            first = len(rows)
            positions = anchor.variants._positions[table]
            removed_variant, removed_row, owners = [], [], []
            for variant, (changed, added, _) in enumerate(anchor.changes):
                for key, row in changed.get(table, {}).items():
                    removed_variant.append(variant)
                    removed_row.append(positions[key])
                    if row is not None:
                        rows.append(row)
                        owners.append(variant)
                for row in added.get(table, ()):
                    rows.append(row)
                    owners.append(variant)
            mask = np.zeros((count, len(rows)), dtype=bool)
            mask[:, :first] = True
            mask[removed_variant, removed_row] = False
            mask[owners, np.arange(first, len(rows))] = True
            universes[table] = (rows, mask)
        return universes[table]

    def path_tables(start: str, path: Sequence[str]) -> set[str]:
        return {destination_table(schema, start, tuple(path[: i + 1])) for i in range(len(path))}

    def reached(rows: Rows) -> tuple[str, list[Any], np.ndarray, np.ndarray] | None:
        """Rows one relation from the entity that ``rows`` admits, if a mask can select them."""

        if len(rows.path) != 1:
            return None
        relation = base._relations[rows.path[0]]
        if relation.left_table == relation.right_table:
            return None
        if entity_table == relation.left_table:
            own, table, other = relation.left_key, relation.right_table, relation.right_key
        elif entity_table == relation.right_table:
            own, table, other = relation.right_key, relation.left_table, relation.left_key
        else:
            return None
        if own != tables[entity_table].primary_key and any(entity_edited):
            return None
        value = entity.values[own]
        universe_rows, mask = universe(table)
        admits = base._admits(entity, rows, cutoff)
        index = np.fromiter(
            (
                position
                for position, row in enumerate(universe_rows)
                if value is not None and row.values[other] == value and admits(row)
            ),
            dtype=np.int64,
        )
        return table, universe_rows, mask, index

    # -- entity values ---------------------------------------------------------------

    values_only = SampleSpec(spec.entity, entity_values=spec.entity_values)
    fallback: dict[int, dict[str, Any]] = {}

    def built_values(variant: int) -> dict[str, Any]:
        if variant not in fallback:
            (sample,) = [builder(variant)._build_one(values_only, request)]
            found: dict[str, Any] = {}
            for value in sample.history.entity.values:
                if value.key in found:
                    raise ValueError(
                        f"entity value {value.key!r} has several values; "
                        "perturb's model output needs one, use output_format='inspectable'"
                    )
                found[value.key] = value.value
            fallback[variant] = found
        return fallback[variant]

    reads: dict[str, set[str]] = {}

    def value_reads(name: str) -> set[str]:
        if name not in reads:
            expression = spec.entity_values[name]
            if isinstance(expression, Field):
                found = {entity_table} | path_tables(entity_table, expression.path)
            elif isinstance(expression, (Aggregate, Compare)):
                source = (expression.left if isinstance(expression, Compare) else expression).source
                while isinstance(source, GroupBy):
                    source = source.source
                found = {entity_table} | path_tables(entity_table, source.path)
            elif isinstance(expression, Derived):
                found = set().union(*(value_reads(item) for item in expression.inputs))
            else:
                found = set()
            reads[name] = found
        return reads[name]

    reference = built_values(0)
    value_types = sample_value_types(schema, spec)
    columns: dict[str, list[Any]] = {}
    for name in _value_evaluation_order(spec.entity_values):
        expression = spec.entity_values[name]
        column = columns[name] = [reference.get(name)] * count
        touched = [v for v in range(1, count) if edited[v] & value_reads(name)]
        if not touched:
            continue
        if isinstance(expression, (Aggregate, Compare)):
            results = _aggregates(base, entity_row, name, expression, cutoff, reached, touched)
            if results is not None:
                for variant, value in zip(touched, results, strict=True):
                    column[variant] = value
                continue
        elif isinstance(expression, Field) and not expression.path:
            for variant in touched:
                found = base._field_values(entity_row(variant), name, expression, cutoff, None)
                column[variant] = found[0].value if found else None
            continue
        elif isinstance(expression, Derived):
            for variant in touched:
                inputs = [
                    FieldValue(item, columns[item][variant], value_types[item])
                    for item in expression.inputs
                    if columns[item][variant] is not None
                ]
                result = base._derived(inputs, name, expression)
                column[variant] = None if result is None else result.value
            continue
        for variant in touched:
            column[variant] = built_values(variant).get(name)

    # -- events ----------------------------------------------------------------------

    unchanged = np.ones(count, dtype=bool)
    for name in spec.entity_values:
        first = columns[name][0]
        unchanged &= np.fromiter(
            (value == first and type(value) is type(first) for value in columns[name]),
            dtype=bool,
            count=count,
        )
    field_types = event_value_types(schema, spec)
    events = {}
    for name, event in spec.events.items():
        destination = destination_table(schema, entity_table, event.rows.path)
        time_column = base._rows_clock(entity_table, event.rows)
        records = _Records(tuple(field_types[name]))
        where = f"events.{name}"
        field_reads = set().union(
            *(
                path_tables(destination, item.path)
                for item in event.fields.values()
                if isinstance(item, Field)
            )
        )
        found = None if field_reads & edited_anywhere else reached(event.rows)
        if found is not None:
            _, rows, mask, index = found
            times = [base._timestamp(rows[i], time_column) for i in index]
            order = sorted(
                range(len(index)), key=lambda i: (times[i], base._row_sort_key(rows[index[i]]))
            )
            for i in order:
                row = rows[index[i]]
                records.add(
                    times[i],
                    base._identity(row),
                    base._event_fields(row, event.fields, cutoff, times[i]),
                    where,
                )
            chosen = mask[:, index[order]] if len(index) else np.zeros((count, 0), dtype=bool)
            if event.limit is not None:
                if event.order == "descending":
                    chosen = chosen[:, ::-1]
                chosen = chosen & (np.cumsum(chosen, axis=1) <= event.limit)
                if event.order == "descending":
                    chosen = chosen[:, ::-1]
            _, selected = np.nonzero(chosen)
            counts = chosen.sum(axis=1)
        else:
            path = {entity_table} | path_tables(entity_table, event.rows.path) | field_reads
            per_variant: list[list[int] | None] = [None] * count
            per_variant[0] = [
                records.add(item.timestamp, item.key, item.fields, where)
                for item in base._events(entity, {name: event}, cutoff)
            ]
            for variant in range(1, count):
                if edited[variant] & path:
                    per_variant[variant] = [
                        records.add(item.timestamp, item.key, item.fields, where)
                        for item in builder(variant)._events(
                            entity_row(variant), {name: event}, cutoff
                        )
                    ]
                else:
                    per_variant[variant] = per_variant[0]
            counts = np.fromiter((len(item) for item in per_variant), dtype=np.int64, count=count)
            selected = np.fromiter(
                (record for item in per_variant for record in item),
                dtype=np.int64,
                count=int(counts.sum()),
            )
        selected = selected.astype(np.int64)
        counts = counts.astype(np.int64)
        events[name] = _Event(records, selected, counts)
        unchanged &= _same_rows(np.asarray(records.ids, dtype=np.int64), selected, counts)
    return _Frame(cutoff, columns, events, unchanged)


def _same_rows(ids: np.ndarray, selected: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Per variant, whether its rows hold the same content as variant 0's."""

    length = int(counts[0])
    same = counts == length
    if length:
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        candidates = np.flatnonzero(same)
        content = ids[selected]
        positions = starts[candidates][:, None] + np.arange(length)
        same[candidates] = (content[positions] == content[:length]).all(axis=1)
    return same


def _aggregates(
    base: InMemorySampleBuilder,
    entity_row: Any,
    name: str,
    expression: Aggregate | Compare,
    cutoff: int,
    reached: Any,
    variants: Sequence[int],
) -> list[Any] | None:
    """An aggregate's value per variant, or ``None`` when a mask can't select its rows."""

    aggregate = expression.left if isinstance(expression, Compare) else expression
    leaf = aggregate.source
    while isinstance(leaf, GroupBy):
        leaf = leaf.source
    found = reached(leaf)
    if found is None:
        return None
    table, rows, mask, index = found
    chosen = mask[np.asarray(variants)][:, index]

    def finish(value: Any) -> Any:
        if value is None or not isinstance(expression, Compare):
            return value
        return _compare_values(value, expression.operation, expression.right)

    if isinstance(aggregate.source, Rows) and aggregate.operation in {"count", "count_distinct"}:
        if aggregate.operation == "count":
            sizes = chosen.sum(axis=1)
        else:
            keys: dict[Any, int] = {}
            codes = []
            for position in index:
                value = rows[position].values[aggregate.column]
                codes.append(
                    -1 if value is None else keys.setdefault(_reduction_key(value), len(keys))
                )
            codes = np.asarray(codes, dtype=np.int64)
            present = np.zeros((len(variants), len(keys)), dtype=bool)
            for code in range(len(keys)):
                present[:, code] = chosen[:, codes == code].any(axis=1)
            sizes = present.sum(axis=1)
        known: dict[int, Any] = {}
        result = []
        for size in sizes.tolist():
            if size not in known:
                known[size] = finish(aggregate.dtype.normalize(size, path=f"aggregate.{name}"))
            result.append(known[size])
        return result
    if len(index):
        packed = np.packbits(chosen, axis=1)
        _, first, inverse = np.unique(packed, axis=0, return_index=True, return_inverse=True)
    else:
        first, inverse = np.zeros(1, dtype=np.int64), np.zeros(len(variants), dtype=np.int64)
    values = []
    for position in first:
        variant = variants[position]
        subset = copy.copy(base)
        subset._tables = {**base._tables, table: tuple(rows[i] for i in index[chosen[position]])}
        subset._indices = {key: value for key, value in base._indices.items() if key[0] != table}
        evaluate = (
            subset._compare_aggregate if isinstance(expression, Compare) else subset._aggregate
        )
        value = evaluate(entity_row(variant), name, expression, cutoff)
        values.append(None if value is None else value.value)
    return [values[i] for i in np.asarray(inverse).reshape(-1)]
