# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Field bindings and model-value transport for fitted temporal task indexes."""

from collections import defaultdict

import pyarrow as pa
import pyarrow.compute as pc

from kumo.pytorch.assembly import _fingerprint
from kumo.pytorch.contract.batch import (
    AlignedEventTarget,
    Buckets,
    EntitySource,
    EventsOf,
    EventSource,
    Fields,
    Text,
    Tokens,
    Vocabulary,
)
from kumo.pytorch.contract.sample import Aggregate, Compare, Derived, ExternalTarget, Field
from kumo.pytorch.contract.schema import table_clock


def store(binding, raw):
    encoded = binding.encode_arrow(raw, model=True)
    values = pc.cast(pa.array(encoded["values"].numpy()), pa.int32(), safe=True)
    if "piece_offsets" in encoded:
        values = pa.ListArray.from_arrays(
            pa.array(encoded["piece_offsets"].numpy(), type=pa.int32()), values
        )
    # Use native nulls for validity. Recover the configured missing ID on read.
    if raw.null_count:
        values = pc.if_else(pc.is_valid(raw), values, pa.scalar(None, values.type))
    return values


def _column(binding, source):
    from diskgraph.task_index import FittedColumn

    encoder = binding.encoder
    mapping = binding.destination.members[encoder.identity] if binding.destination else {}
    identity = _fingerprint(
        (encoder.state_dict(), getattr(encoder.config, "empty", None), sorted(mapping.items()))
    )

    def encode(raw):
        return store(binding, source._typed_array(raw, encoder.dtype))

    return FittedColumn(identity, encode, isinstance(encoder.config, Text))


def _shared_column(consumers):
    """Replace a value only if every consumer agrees on the final IDs."""
    first = consumers[0]
    if first is None or any(c is None or c.identity != first.identity for c in consumers):
        return None
    return first


def fitted_columns(source, contract, assembler):
    """Resolve the contract into direct row encodings and per-anchor scalar encodings."""
    from diskgraph.task_index import TaskIndexSpec

    sample = contract.sample
    policy = contract.batch.batching
    root = source._tables[sample.entity.table]
    if (
        not sample.events
        or sample.candidate_sets
        or sample.entity.filters
        or sample.neighborhoods
        or sample.current_events
        or sample.dated_entity_values
        or sample.entity.available_from
        or table_clock(root)
        or not root.primary_key
        or policy.length_input
        or policy.bucket_by_length
        or policy.max_tokens
        or any(
            not isinstance(t, (Aggregate, Compare, ExternalTarget)) for t in sample.targets.values()
        )
    ):
        raise ValueError(
            "task_index requires fixed-size temporal histories of static entities "
            "with scalar targets"
        )
    columns = {root.name: {root.primary_key: None}}
    histories = {}
    relations = set()
    consumers = defaultdict(list)
    for name, event in sample.events.items():
        rows = event.rows
        if (
            len(rows.path) != 1
            or not rows.time
            or rows.filters
            or rows.active
            or rows.time.stop != 0
        ):
            raise ValueError("task_index requires a direct history through the anchor time")
        rel = source._relations[rows.path[0]]
        if rel.left_table == root.name:
            dest, fk, key = rel.right_table, rel.right_key, rel.left_key
        else:
            dest, fk, key = rel.left_table, rel.left_key, rel.right_key
        table = source._tables[dest]
        if (
            dest == root.name
            or key != root.primary_key
            or not table.primary_key
            or table.time_column != rows.time.column
        ):
            raise ValueError(
                "task_index requires named event keys, a clock and a foreign key to the entity"
            )
        histories[name] = dest
        mapping = source._relation_mapping[rel.name]
        relations.update((mapping["forward"], mapping["reverse"]))
        fields = columns.setdefault(dest, {table.primary_key: None, table.time_column: None})
        for k in (table.primary_key, table.time_column, fk):
            consumers[dest, k].append(None)
        for f in event.fields.values():
            if isinstance(f, Field):
                if f.path or f.selection != "one":
                    raise ValueError("task_index requires direct scalar event fields")
                fields[f.column] = None
            elif isinstance(f, Derived):
                for key in f.inputs:
                    dependency = event.fields[key]
                    if isinstance(dependency, Field):
                        consumers[dest, dependency.column].append(None)

    profiles = defaultdict(list)
    merged = []
    # Aligned labels read raw event fields, even when a threshold uses an input field.
    labels = {
        (target.input, use.field)
        for target in contract.batch.targets.values()
        if isinstance(target, AlignedEventTarget)
        for use in (*target.fields, *target.derived)
    }
    for name, inp in assembler._prepared_inputs.items():
        if not isinstance(inp.spec.representation, Fields) or not isinstance(
            inp.spec.source, (EntitySource, EventSource, EventsOf)
        ):
            raise ValueError("task_index requires field inputs from entities and histories")
        for key, resolved in inp.declarations.items():
            binding = inp.state.get(key)
            fitted = None
            if (
                binding is not None
                and (name, key) not in labels
                and isinstance(inp.spec.representation.row, Tokens)
                and isinstance(binding.encoder.config, (Vocabulary, Buckets, Text))
            ):
                fitted = _column(binding, source)
            if isinstance(inp.spec.source, EntitySource):
                ((path, _, _),) = resolved
                # Anchor columns can carry scalar IDs only.
                profiles[path[-1]].append(None if fitted and fitted.pieces else fitted)
                continue
            physical = []
            for path, *_ in resolved:
                field = sample.events[path[-2]].fields[path[-1]]
                if isinstance(field, Field):
                    physical.append((histories[path[-2]], field.column))
            if len(physical) > 1:
                merged.append(physical)
            # Component-specific fields need raw NULL padding in other streams.
            if not isinstance(inp.spec.source, EventSource) or len(physical) != len(
                inp.spec.source.events
            ):
                fitted = None
            for pair in physical:
                consumers[pair].append(fitted)

    static, scalars = {}, {}
    for key, uses in profiles.items():
        fitted = _shared_column(uses)
        if fitted is None:
            continue
        field = sample.entity_values[key]
        if isinstance(field, Field) and not field.path and field.column != root.primary_key:
            static[key] = field.column
            consumers[root.name, field.column].append(fitted)
        else:
            scalars[key] = fitted
    for (table, col), uses in consumers.items():
        choice = _shared_column(uses)
        if choice or col in columns[table]:
            columns[table][col] = choice
    static = {k: col for k, col in static.items() if columns[root.name].get(col)}
    for group in merged:
        if len({columns[t][c] is None for t, c in group}) > 1:
            raise ValueError("task_index cannot mix raw and fitted components of one field")
    if not any(any(fields.values()) for fields in columns.values()):
        raise ValueError("task_index needs at least one directly encodable token column")
    return TaskIndexSpec(columns, relations, root.name, static, scalars)
