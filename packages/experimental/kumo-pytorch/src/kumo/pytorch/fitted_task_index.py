# SPDX-License-Identifier: Apache-2.0
"""Field bindings and model-value transport for fitted temporal task indexes."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch

from kumo.pytorch.contract.batch import (
    EntitySource,
    EventsOf,
    EventSource,
    Fields,
    Raw,
    Text,
    Tokens,
)
from kumo.pytorch.contract.sample import EventTimeDelta, Field
from kumo.pytorch.contract.schema import table_clock
from kumo.pytorch.engines.native_anchors import NativeAnchors

MARKER = "__diskgraph_fitted_value"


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


def tag(values):
    return pa.StructArray.from_arrays([values], names=[MARKER])


def load(binding, tagged):
    values = tagged.field(MARKER)
    valid = torch.from_numpy(pc.is_valid(values).to_numpy(zero_copy_only=False, writable=True))
    if values.null_count:
        missing = binding.encode(None)
        values = pc.fill_null(
            values,
            pa.scalar(list(missing) if isinstance(missing, tuple) else missing, type=values.type),
        )
    result = {"valid": valid}
    if pa.types.is_list(values.type) or pa.types.is_large_list(values.type):
        offsets = values.offsets.to_numpy().astype(np.int64)
        result["piece_offsets"] = torch.from_numpy(offsets - offsets[0])
        values = values.flatten()
    result["values"] = torch.from_numpy(values.to_numpy(zero_copy_only=False).astype(np.int64))
    return result


def written_size(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def recipe(task):
    spec = task.contract.sample
    source = task._assembler._source
    if (
        not isinstance(task._anchors, NativeAnchors)
        or len(spec.events) != 1
        or spec.neighborhoods
        or spec.current_events
        or spec.dated_entity_values
        or spec.targets
    ):
        raise ValueError(
            "fitted task index prototype requires native anchors and one history without targets"
        )
    name, event = next(iter(spec.events.items()))
    rows = event.rows
    if (
        len(rows.path) != 1
        or rows.filters
        or rows.active
        or rows.time is None
        or rows.time.stop != 0
        or rows.time.start is not None
    ):
        raise ValueError("expected a direct history through the anchor time")
    rel = source._relations[rows.path[0]]
    root = source._tables[spec.entity.table]
    if rel.right_table == root.name:
        table = source._tables[rel.left_table]
        fk, root_column = rel.left_key, rel.right_key
    else:
        table = source._tables[rel.right_table]
        fk, root_column = rel.right_key, rel.left_key
    if (
        table.name == root.name
        or root_column != root.primary_key
        or not table.primary_key
        or table.time_column != rows.time.column
    ):
        raise ValueError(
            "expected a history table with a primary key, clock and foreign key to the root"
        )
    if table_clock(root) or spec.entity.available_from or spec.entity.filters:
        raise ValueError("task index requires an unfiltered static entity table")
    if source._clock != "seconds" or task._anchors._ipc or task._anchors._table.candidates:
        raise ValueError("unsupported clock or complex anchor columns")
    if not getattr(source, "_materialized_values", None) or not spec.entity_values:
        raise ValueError("expected a materialized scalar profile")
    policy = task.contract.batch.batching
    if policy.length_input or policy.bucket_by_length or policy.max_tokens:
        raise ValueError("fitted index prototype requires fixed-size batches")
    if any(
        not (
            isinstance(f, EventTimeDelta)
            or isinstance(f, Field)
            and f.column
            and not f.path
            and f.selection == "one"
        )
        for f in event.fields.values()
    ):
        raise ValueError("expected direct scalar event fields or an elapsed time")
    history, profile = {}, {}
    raw_history = set()
    raw_profile = set()
    for inp in task._assembler._prepared_inputs.values():
        if not isinstance(inp.spec.representation, Fields):
            raise ValueError("task index currently serves field and token inputs")
        if isinstance(inp.spec.source, EventsOf):
            if any(not isinstance(b.encoder.config, Raw) for b in inp.state.values()):
                raise ValueError("event timing inputs must be raw")
            for k in inp.state:
                f = event.fields[k]
                if isinstance(f, Field):
                    raw_history.add(f.column)
            continue
        is_profile = isinstance(inp.spec.source, EntitySource)
        if not is_profile and (
            not isinstance(inp.spec.source, EventSource) or inp.spec.source.events != (name,)
        ):
            raise ValueError("unsupported fitted input source")
        for key, binding in inp.state.items():
            if isinstance(binding.encoder.config, Raw):
                if is_profile:
                    raw_profile.add(key)
                elif isinstance(event.fields[key], Field):
                    raw_history.add(event.fields[key].column)
                continue
            if not is_profile and not isinstance(event.fields[key], Field):
                raise ValueError("anchor-relative values must remain raw")
            if is_profile and isinstance(binding.encoder.config, Text):
                raise ValueError("task profile prototype requires scalar IDs")
            if not isinstance(inp.spec.representation.row, Tokens):
                raise ValueError("expected integer-valued token binding")
            target = profile if is_profile else history
            field = key if is_profile else event.fields[key].column
            if field in target and target[field] != binding:
                raise ValueError("one physical field has multiple fitted representations")
            target[field] = binding
    if raw_history.intersection(history) or raw_profile.intersection(profile):
        raise ValueError(
            "a single physical field cannot have two representations in this prototype"
        )
    reserved = {table.primary_key, fk, rows.time.column}
    if reserved.intersection(history):
        raise ValueError("cannot replace a physical key or clock with tokens")
    return root, table, fk, event, history, profile
