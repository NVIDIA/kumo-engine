# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FM orchestration over an already indexed public PyTorch engine."""
from __future__ import annotations

import heapq
import math
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from datetime import date, datetime, timedelta
from itertools import islice
from numbers import Complex
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from ._assembly import assemble_graph
from ._contract import _Budgets, _PayloadSpec, _SchemaView, _TargetSpec
from ._types import (
    EPOCH,
    TYPES,
    coerce_anchor_timestamp,
    coerce_anchor_timestamps_arrow,
    timestamp,
    validate_scalar,
)
from .batch import PayloadBatch, _SplitPayload


@dataclass(frozen=True)
class Context:
    """Historical examples: entities × times, or ordered explicit pairs.

    A pair may include a third, explicit int64 occurrence ID. Repeated pairs
    remain distinct; omitted IDs are their zero-based positions in the split.

    For ``ExternalTarget`` tasks, supply per-occurrence ``labels`` (in
    occurrence order) and optionally ``label_known_at`` timestamps (or ``None``
    entries to check ``anchor_time <= min(query.anchor_time)``).
    """

    entities: Iterable[int | str] = ()
    times: Iterable[date | datetime | str] = ()
    pairs: Iterable[tuple[int | str, date | datetime | str] | tuple[int | str, date | datetime | str, int]] = ()
    labels: Iterable[object] | None = None
    label_known_at: Iterable[date | datetime | str | None] | None = None


@dataclass(frozen=True)
class Query:
    """Prediction examples: entities at one time, or ordered explicit pairs."""

    entities: Iterable[int | str] = ()
    at: date | datetime | str | None = None
    pairs: Iterable[tuple[int | str, date | datetime | str] | tuple[int | str, date | datetime | str, int]] = ()


def _rows(population, split, key_dtype, max_instances=10000):
    if split == "context" and not isinstance(population, Context):
        raise TypeError("context requires fm.Context")
    if split == "predict" and not isinstance(population, Query):
        raise TypeError("query requires fm.Query")

    def bounded(values):
        if max_instances is None:
            return list(values)
        result = list(islice(values, max_instances + 1))
        if len(result) > max_instances:
            raise ValueError("FM instance budget exceeded")
        return result

    pairs = bounded(population.pairs)
    entities = bounded(population.entities)
    times = bounded(population.times) if split == "context" else [population.at]
    if pairs and (entities or (split == "context" and times) or
                  (split == "predict" and population.at is not None)):
        raise ValueError("Choose explicit pairs or entities with times")
    if not pairs:
        if max_instances is not None and len(entities) * len(times) > max_instances:
            raise ValueError("FM instance budget exceeded")
        if not entities or not times:
            raise ValueError(f"{split} needs at least one occurrence")
        pairs = ((entity, at) for at in times for entity in entities)
    result = []
    seen = set()
    for position, item in enumerate(pairs):
        if len(item) not in (2, 3):
            raise ValueError("Occurrences require (entity, time[, instance_id])")
        entity, at = item[:2]
        validate_scalar(entity, key_dtype)
        instant = timestamp(at)
        identifier = item[2] if len(item) == 3 else position
        validate_scalar(identifier, "int64")
        if identifier in seen:
            raise ValueError("Duplicate occurrence ID within a split")
        seen.add(identifier)
        result.append({"instance_id": identifier, "entity_key": entity,
                       "anchor_time": instant})
    if split == "context":
        if population.labels is not None:
            if isinstance(population.labels, (str, bytes)):
                raise TypeError("Context labels must be an iterable of per-occurrence values")
            labels = bounded(population.labels)
            if len(labels) != len(result):
                raise ValueError("Context labels length must match occurrences")
            for row, label in zip(result, labels, strict=True):
                row["label"] = label.as_py() if isinstance(label, pa.Scalar) else label
        if population.label_known_at is not None:
            if isinstance(population.label_known_at, (str, bytes)):
                raise TypeError("Context label_known_at must be an iterable of per-occurrence timestamps")
            known_at = bounded(population.label_known_at)
            if len(known_at) != len(result):
                raise ValueError("Context label_known_at length must match occurrences")
            for row, known in zip(result, known_at, strict=True):
                known = known.as_py() if isinstance(known, pa.Scalar) else known
                row["label_known_at"] = None if known is None else timestamp(known)
    return result


def _schema_view(schema, sample, features):
    """Derive FM scalar types only for graph inputs retained by the request."""
    from kumo.pytorch.contract.schema import table_clock

    selected_relations = {step.relation for neighborhood in sample.neighborhoods.values()
                          for layer in neighborhood.layers for step in layer.samples}
    selected_tables = {sample.entity.table}
    required = {name: set(columns) for name, columns in features.items()}
    for relation in schema.relations:
        if relation.name in selected_relations:
            selected_tables.update((relation.left_table, relation.right_table))
            required.setdefault(relation.left_table, set()).add(relation.left_key)
            required.setdefault(relation.right_table, set()).add(relation.right_key)
    tables = {}
    for table in schema.tables:
        if table.name not in selected_tables:
            continue
        if table.primary_key is None:
            raise ValueError(f"FM requires a primary key: {table.name}")
        if table.primary_key == "instance_id":
            raise ValueError(f"FM reserves instance_id for occurrence IDs: {table.name}")
        clock = table_clock(table)
        retained = required.get(table.name, set()) | {table.primary_key, clock}
        columns = {}
        for name, dtype in table.columns.items():
            if name not in retained:
                continue
            arrow = dtype.to_arrow()
            if pa.types.is_timestamp(arrow) and arrow.unit != "ns":
                physical = "timestamp[us]"
            elif pa.types.is_date32(arrow):
                physical = "date"
            elif pa.types.is_float64(arrow) or pa.types.is_float32(arrow):
                physical = "float64"
            elif pa.types.is_boolean(arrow):
                physical = "bool"
            elif pa.types.is_int64(arrow) or pa.types.is_int32(arrow):
                physical = "int64"
            elif pa.types.is_string(arrow):
                physical = "string"
            else:
                physical = str(arrow)
            if physical not in TYPES:
                raise ValueError(f"FM cannot encode {table.name}.{name}: {arrow}")
            columns[name] = {"dtype": physical,
                             "nullable": name != table.primary_key}
        if columns[table.primary_key]["dtype"] not in ("int64", "string"):
            raise ValueError(f"FM needs an int64/string key: {table.name}")
        tables[table.name] = {"primary_key": table.primary_key,
                              "time_column": clock, "columns": columns}
    relations = {}
    for relation in schema.relations:
        if relation.name not in selected_relations:
            continue
        left, right = tables[relation.left_table], tables[relation.right_table]
        if relation.right_key == right["primary_key"]:
            child, parent, fk = relation.left_table, relation.right_table, relation.left_key
            parent_is_source = False
        elif relation.left_key == left["primary_key"]:
            child, parent, fk = relation.right_table, relation.left_table, relation.right_key
            parent_is_source = True
        else:
            raise ValueError(f"FM requires one primary-key side: {relation.name}")
        relations[relation.name] = {"child": child, "parent": parent, "foreign_key": fk,
                                    "parent_is_source": parent_is_source}
    return _SchemaView(tables=tables, relations=relations)


def _target_horizon(value):
    from kumo.pytorch import api

    aggregate = value.left if isinstance(value, api.Compare) else value
    if not isinstance(aggregate, api.Aggregate) or not isinstance(aggregate.source, api.Rows):
        raise ValueError("FM targets require a bounded Rows aggregate or comparison")
    window = aggregate.source.time
    if window is None or window.start != 0 or window.stop is None or window.stop <= 0:
        raise ValueError("FM target needs a future window (0, positive stop]")
    return window.stop


def _selected_graph(schema, sample, features, schema_view, engine=None):
    from kumo.pytorch import api
    from kumo.pytorch.contract.sample import resolve_sample_types

    sample = resolve_sample_types(schema, api.SampleSpec(
        entity=sample.entity, neighborhoods=sample.neighborhoods))
    if len(sample.neighborhoods) != 1:
        raise ValueError("FM requires exactly one declared NeighborhoodSpec")
    graph_name, neighborhood = next(iter(sample.neighborhoods.items()))
    frontier = {sample.entity.table}
    tables, relations = set(frontier), set()
    versioned_tables = engine.versioned_tables if engine is not None else frozenset()
    if not neighborhood.layers:
        raise ValueError("FM requires at least one graph layer")
    for layer in neighborhood.layers:
        if not layer.samples:
            raise ValueError("FM cannot sample an empty graph layer")
        following = set()
        for step in layer.samples:
            if step.relation not in schema_view.relations:
                raise ValueError(f"Unknown relation: {step.relation}")
            rel = schema_view.relations[step.relation]
            left, right = ((rel["parent"], rel["child"]) if rel["parent_is_source"]
                           else (rel["child"], rel["parent"]))
            source, dest = (left, right) if step.direction == "forward" else (right, left)
            if source not in frontier:
                raise ValueError(f"Unreachable graph layer: {source}")
            if type(step.fanout) is not int or step.fanout <= 0:
                raise ValueError("FM supports bounded recent graph sampling only")
            if schema_view.tables[dest]["time_column"] is not None:
                if step.strategy != "recent":
                    raise ValueError("FM supports bounded recent graph sampling only")
            else:
                is_parent_lookup = (step.direction == "forward") != rel["parent_is_source"]
                is_versioned = (
                    dest in versioned_tables
                    or (
                        engine is not None
                        and (
                            engine.has_versioned_relation(step.relation, step.direction)
                            if schema is None
                            else engine.has_versioned_relation(step.relation, step.direction, schema=schema)
                        )
                    )
                )
                if not (is_parent_lookup or is_versioned):
                    raise ValueError(f"FM cannot sample uniformly into timeless table {dest}")
                if step.strategy != "uniform":
                    raise ValueError(f"FM cannot use strategy {step.strategy!r} into timeless table {dest}")
            following.add(dest)
            tables.update((source, dest))
            relations.add(step.relation)
        frontier = following
    if set(features) != tables:
        raise ValueError(f"features must name reachable tables: {sorted(tables)}")
    projections = {}
    fields = {}
    for name in sorted(tables):
        declared = schema_view.tables[name]["columns"]
        requested = list(features[name])
        if len(requested) != len(set(requested)) or not set(requested) <= set(declared):
            raise ValueError(f"Invalid FM feature projection: {name}")
        if "instance_id" in requested:
            raise ValueError(f"FM reserves instance_id for occurrence IDs: {name}.instance_id")
        pk = schema_view.tables[name]["primary_key"]
        projections[name] = list(dict.fromkeys((pk, *requested)))
        generated = {"__fm_edge_" + relation for relation in relations
                     if schema_view.relations[relation]["child"] == name}
        collisions = generated.intersection(projections[name])
        if collisions:
            raise ValueError(f"FM source columns collide with generated relationship columns: "
                             f"{[name + '.' + column for column in sorted(collisions)]}")
        internal = list(projections[name])
        clock = schema_view.tables[name]["time_column"]
        if clock:
            internal.append(clock)
        internal.extend(schema_view.relations[r]["foreign_key"] for r in relations
                        if schema_view.relations[r]["child"] == name)
        fields[name] = api.Fields(tuple(api.Encode(column, api.Raw())
                                        for column in dict.fromkeys(internal)))
    return graph_name, fields, tables, relations, projections


def _label_array(values):
    return values if isinstance(values, (pa.Array, pa.ChunkedArray)) else pa.array(np.asarray(values))


def _class_keys(dtype, classes):
    keys, names = [], []
    for key in classes:
        if pa.types.is_string(dtype):
            if not isinstance(key, str):
                continue
            normalized = key
        else:
            raw = key.item() if isinstance(key, np.generic) else key
            if isinstance(raw, (str, bytes)):
                continue
            try:
                numeric = raw.real if isinstance(raw, Complex) and raw.imag == 0 else raw
                if pa.types.is_boolean(dtype):
                    if not isinstance(numeric, (bool, int, float)) or numeric not in (0, 1):
                        continue
                    normalized = bool(numeric)
                elif pa.types.is_integer(dtype):
                    if not isinstance(numeric, (bool, int, float)):
                        continue
                    if isinstance(numeric, float) and not math.isfinite(numeric):
                        continue
                    normalized = int(numeric)
                elif pa.types.is_floating(dtype):
                    if not isinstance(numeric, (bool, int, float)):
                        continue
                    normalized = float(numeric)
                    if not math.isfinite(normalized):
                        continue
                else:
                    continue
                normalized = pa.scalar(normalized, type=dtype).as_py()
            except (ValueError, TypeError, OverflowError):
                continue
            if pa.types.is_floating(dtype) and not math.isfinite(normalized):
                continue
            if normalized != raw:
                continue
        if normalized in classes:
            keys.append(normalized)
            names.append(str(classes[normalized]))
    return keys, names


def _class_labels(values, classes):
    # Only the two declared class keys/names cross Python; labels stay columnar.
    dtype = values.type
    keys, names = _class_keys(dtype, classes)
    indices = pc.index_in(values, value_set=pa.array(keys, type=dtype))
    if indices.null_count:
        raise ValueError("Context label is outside declared classes")
    return pc.take(pa.array(names, type=pa.string()), indices)


def _validate_external_target(target_spec, task, classes):
    arrow = target_spec.dtype.to_arrow()
    if task == "regression":
        if not (pa.types.is_floating(arrow) or pa.types.is_integer(arrow)):
            raise ValueError(f"Regression ExternalTarget requires a numeric dtype, got {arrow}")
        return arrow
    if not (pa.types.is_boolean(arrow) or pa.types.is_integer(arrow)
            or pa.types.is_floating(arrow) or pa.types.is_string(arrow)):
        raise ValueError(
            f"Binary classification ExternalTarget requires a bool, numeric, or string dtype, got {arrow}"
        )
    keys, _ = _class_keys(arrow, classes)
    if len(keys) != len(classes) or len(set(keys)) != len(classes):
        raise ValueError(
            f"Binary classification classes {sorted(classes, key=repr)} are incompatible "
            f"with ExternalTarget dtype {arrow}"
        )
    return arrow


def _external_labels_array(seeds, *, target, dtype, task, classes):
    null_ids = [seed["instance_id"] for seed in seeds if seed.get("label") is None]
    if null_ids:
        raise ValueError(
            f"FM context target {target!r} is null for occurrence IDs {null_ids}; "
            "context targets must be non-null for every occurrence"
        )
    raw = [seed["label"] for seed in seeds]
    try:
        if task == "regression":
            for value in raw:
                if isinstance(value, (bool, np.bool_)):
                    raise ValueError(f"FM regression target {target!r} does not accept booleans: {value!r}")
                if pa.types.is_integer(dtype):
                    if not isinstance(value, (int, np.integer)):
                        raise ValueError(f"FM context target {target!r} does not match {dtype}: {value!r}")
                elif not isinstance(value, (int, float, np.integer, np.floating)):
                    raise ValueError(f"FM context target {target!r} does not match {dtype}: {value!r}")
            values = (pa.array([int(v) for v in raw], type=dtype) if pa.types.is_integer(dtype)
                      else pa.array([float(v) for v in raw], type=dtype))
            floats = pc.cast(values, pa.float64())
            if not pc.all(pc.is_finite(floats)).as_py():
                raise ValueError(f"FM context target {target!r} must contain finite numbers")
            return floats
        if pa.types.is_string(dtype):
            if any(not isinstance(v, str) for v in raw):
                raise ValueError(f"FM context target {target!r} expects string labels")
            arr = pa.array(raw, type=pa.string())
        elif pa.types.is_boolean(dtype):
            normalized = []
            for value in raw:
                if isinstance(value, (bool, np.bool_)):
                    normalized.append(bool(value))
                elif isinstance(value, (int, np.integer)) and value in (0, 1):
                    normalized.append(bool(value))
                else:
                    raise ValueError(f"FM context target {target!r} expects boolean labels: {value!r}")
            arr = pa.array(normalized, type=pa.bool_())
        elif pa.types.is_integer(dtype):
            if any(not isinstance(v, (int, np.integer, bool, np.bool_)) for v in raw):
                raise ValueError(f"FM context target {target!r} expects integer labels")
            arr = pa.array([int(v) for v in raw], type=dtype)
        else:
            if any(not isinstance(v, (int, float, np.integer, np.floating, bool, np.bool_)) for v in raw):
                raise ValueError(f"FM context target {target!r} expects numeric labels")
            arr = pa.array([float(v) for v in raw], type=dtype)
            if not pc.all(pc.is_finite(arr)).as_py():
                raise ValueError(f"FM context target {target!r} must contain finite numbers")
    except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError, TypeError) as error:
        raise ValueError(f"Invalid external context labels for {target!r}: {error}") from error
    return _class_labels(arr, classes)


def _align_context_labels(parts, expected, *, target, classes):
    """Validate Arrow label batches and return values in caller occurrence order."""
    if not parts:
        raise ValueError(f"Missing FM context labels for occurrence IDs {expected.to_pylist()}")
    labels = pa.concat_tables(parts)
    identifiers = labels["id"]
    unexpected = pc.is_null(pc.index_in(identifiers, value_set=expected))
    if pc.any(unexpected).as_py():
        raise ValueError(f"Unexpected FM context label for occurrence IDs {identifiers.filter(unexpected).to_pylist()}")
    counts = pc.value_counts(identifiers)
    duplicated = pc.greater(counts.field("counts"), 1)
    if pc.any(duplicated).as_py():
        repeated = counts.field("values").filter(duplicated).to_pylist()
        raise ValueError(f"FM context label duplicated for occurrence IDs {repeated}")
    positions = pc.index_in(expected, value_set=identifiers)
    if positions.null_count:
        missing = expected.filter(pc.is_null(positions)).to_pylist()
        raise ValueError(f"Missing FM context labels for occurrence IDs {missing}")
    valid = pc.take(labels["valid"], positions)
    nulls = pc.invert(pc.fill_null(valid, False))
    if pc.any(nulls).as_py():
        missing = expected.filter(nulls).to_pylist()
        raise ValueError(f"FM context target {target!r} is null for occurrence IDs {missing}; "
                         "context targets must be non-null for every occurrence")
    values = pc.take(labels["value"], positions)
    return pc.cast(values, pa.float64()) if classes is None else _class_labels(values, classes)


def default_neighborhood(schema, entity, *, hops=2, fanout=8, engine=None):
    """Auto-derive a valid FM NeighborhoodSpec starting from ``entity`` over ``schema``."""
    from kumo.pytorch import api
    from kumo.pytorch.contract.schema import table_clock

    if not isinstance(schema, api.DataSchema):
        raise TypeError("schema must be a kumo.pytorch.api.DataSchema")
    entity_name = entity.table if isinstance(entity, api.EntitySpec) else entity
    if not isinstance(entity_name, str) or not entity_name:
        raise TypeError("entity must be a table name or EntitySpec")
    if type(hops) is not int or hops < 1:
        raise ValueError("hops must be a positive integer")
    if type(fanout) is not int or fanout < 1:
        raise ValueError("fanout must be a positive integer")
    tables_by_name = {table.name: table for table in schema.tables}
    if entity_name not in tables_by_name:
        raise ValueError(f"Unknown entity table: {entity_name!r}")
    clocks = {table.name: table_clock(table) for table in schema.tables}
    versioned_tables = engine.versioned_tables if engine is not None else frozenset()

    rel_info = []
    for rel in schema.relations:
        left_table = tables_by_name.get(rel.left_table)
        right_table = tables_by_name.get(rel.right_table)
        if (
            left_table is None
            or right_table is None
            or left_table.primary_key is None
            or right_table.primary_key is None
        ):
            continue
        if rel.right_key == right_table.primary_key:
            parent_is_source = False
        elif rel.left_key == left_table.primary_key:
            parent_is_source = True
        else:
            continue
        rel_info.append((rel, parent_is_source))

    layers = []
    frontier = {entity_name}
    for _ in range(hops):
        samples = []
        seen_in_layer = set()
        following = set()
        for rel, parent_is_source in rel_info:
            for direction in ("forward", "reverse"):
                source, dest = (
                    (rel.left_table, rel.right_table)
                    if direction == "forward"
                    else (rel.right_table, rel.left_table)
                )
                if source not in frontier or (rel.name, direction) in seen_in_layer:
                    continue
                is_parent_lookup = (direction == "forward") != parent_is_source
                if clocks[dest] is not None:
                    step_fanout = 1 if is_parent_lookup else fanout
                    samples.append(api.GraphSample(
                        rel.name, fanout=step_fanout, direction=direction, strategy="recent"
                    ))
                    seen_in_layer.add((rel.name, direction))
                    following.add(dest)
                elif is_parent_lookup:
                    samples.append(api.GraphSample(
                        rel.name, fanout=1, direction=direction, strategy="uniform"
                    ))
                    seen_in_layer.add((rel.name, direction))
                    following.add(dest)
                else:
                    is_versioned = (
                        dest in versioned_tables
                        or (
                            engine is not None
                            and engine.has_versioned_relation(rel.name, direction, schema=schema)
                        )
                    )
                    if is_versioned:
                        samples.append(api.GraphSample(
                            rel.name, fanout=fanout, direction=direction, strategy="uniform"
                        ))
                        seen_in_layer.add((rel.name, direction))
                        following.add(dest)
        if not samples:
            break
        layers.append(api.GraphLayer(tuple(samples)))
        frontier = following
    if not layers:
        raise ValueError(f"No valid FM neighborhood hops from entity table {entity_name!r}")
    return api.NeighborhoodSpec(tuple(layers))


def _is_training_table(obj) -> bool:
    try:
        from kumo.engine.pquery.training_table import TrainingTable
        if isinstance(obj, TrainingTable):
            return True
    except ImportError:
        pass
    return (
        hasattr(obj, "staging_dir")
        and hasattr(obj, "train_table_path")
        and hasattr(obj, "required_stages")
        and hasattr(obj, "generation_plan")
    )


def _is_prediction_table(obj) -> bool:
    try:
        from kumo.engine.pquery.prediction_table import PredictionTable
        if isinstance(obj, PredictionTable):
            return True
    except ImportError:
        pass
    return (
        hasattr(obj, "table_path")
        and hasattr(obj, "staging_dir")
        and hasattr(obj, "row_count")
        and hasattr(obj, "tt_id")
        and not hasattr(obj, "train_table_path")
    )


def _parquet_source_for_paths(paths: list[Path], stack: ExitStack):
    from kumo.pytorch import api

    if not paths:
        raise ValueError("No Parquet part files found")
    resolved = [p.resolve() for p in paths]
    if len(resolved) == 1:
        return api.Parquet(str(resolved[0]))
    parents = {p.parent for p in resolved}
    if len(parents) == 1:
        parent = next(iter(parents))
        existing = sorted(p.resolve() for p in parent.rglob("*.parquet") if p.is_file())
        if existing == sorted(resolved):
            return api.Parquet(str(parent))
    staged = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="kumo-fm-parts-")))
    for index, src in enumerate(resolved):
        dst = staged / f"part-{index:05d}.parquet"
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    return api.Parquet(str(staged))


def _training_table_to_anchor(tt, *, split: str, target_name: str, include_target: bool, stack: ExitStack):
    import pyarrow.parquet as pq
    from kumo_core.training.export import read_spec
    from kumo.pytorch import api

    if not isinstance(split, str) or not split:
        raise ValueError("TrainingTable split must be a non-empty stage name (e.g. 'train', 'val', 'test')")
    spec = read_spec(str(tt.staging_dir))
    stages = {stage["key"]: list(stage["parts"]) for stage in spec.get("split_stages") or []}
    if split not in stages or not stages[split]:
        raise ValueError(
            f"TrainingTable has no staged rows for split {split!r}; available splits: {sorted(stages)}"
        )
    root = Path(tt.staging_dir)
    part_paths = [root / part for part in stages[split]]
    schema = pq.read_schema(part_paths[0])
    if "ENTITY1" not in schema.names:
        raise ValueError(f"TrainingTable staged Parquet {part_paths[0]!r} lacks 'ENTITY1' column")
    as_of_time = "TIMESTAMP" if "TIMESTAMP" in schema.names else None
    targets: dict[str, str] = {}
    if include_target:
        if "TARGET1" not in schema.names:
            raise ValueError(f"TrainingTable staged Parquet {part_paths[0]!r} lacks 'TARGET1' column")
        targets = {target_name: "TARGET1"}
    source = _parquet_source_for_paths(part_paths, stack)
    return api.AnchorTable(source, entity_id="ENTITY1", as_of_time=as_of_time, targets=targets)


def _prediction_table_to_anchor(pt):
    import pyarrow.parquet as pq
    from kumo.pytorch import api
    from kumo.pytorch.dataset import _local_parquet_files

    table_path = str(pt.table_path)
    files = _local_parquet_files(table_path)
    schema = pq.read_schema(files[0])
    if "ENTITY1" not in schema.names:
        raise ValueError(f"PredictionTable Parquet {files[0]!r} lacks 'ENTITY1' column")
    as_of_time = "TIMESTAMP" if "TIMESTAMP" in schema.names else None
    return api.AnchorTable(api.Parquet(table_path), entity_id="ENTITY1", as_of_time=as_of_time)


def _strip_graph_anchor(anchor, *, include_time: bool, carry_time_metadata: bool):
    from kumo.pytorch import api

    time_col = anchor.as_of_time
    if include_time and time_col is None:
        raise ValueError("This FM loader requires an as_of_time column on AnchorTable")
    source = anchor.source
    graph_time_col = time_col if include_time else None
    time_meta_key = None
    metadata: tuple[str, ...] = ()
    if carry_time_metadata and time_col is not None:
        if time_col != "split":
            metadata = (time_col,)
            time_meta_key = time_col
        elif isinstance(source, api.Parquet):
            renames = dict(source.columns)
            physical_time = next((k for k, v in renames.items() if v == "split"), "split")
            renames[physical_time] = "__fm_anchor_time"
            source = api.Parquet(source.path, columns=renames)
            graph_time_col = "__fm_anchor_time" if include_time else None
            metadata = ("__fm_anchor_time",)
            time_meta_key = "__fm_anchor_time"
    stripped = api.AnchorTable(
        source=source,
        entity_id=anchor.entity_id,
        as_of_time=graph_time_col,
        sample_id=anchor.sample_id,
        split=anchor.split,
        targets={},
        metadata=metadata,
        candidates=anchor.candidates,
    )
    return stripped, time_meta_key


def _external_labels_from_arrow(values, instance_ids, *, target, dtype, task, classes):
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks() if values.num_chunks else pa.array([], type=values.type)
    if values.null_count:
        null_mask = pc.is_null(values)
        null_ids = instance_ids.filter(null_mask).to_pylist()
        raise ValueError(
            f"FM context target {target!r} is null for occurrence IDs {null_ids}; "
            "context targets must be non-null for every occurrence"
        )
    vtype = values.type
    try:
        if task == "regression":
            if pa.types.is_boolean(vtype):
                raise ValueError(f"FM regression target {target!r} does not accept booleans")
            if pa.types.is_integer(dtype):
                if not pa.types.is_integer(vtype):
                    raise ValueError(f"FM context target {target!r} does not match {dtype}: {vtype}")
                typed = pc.cast(values, dtype, safe=True)
            else:
                if not (pa.types.is_integer(vtype) or pa.types.is_floating(vtype)):
                    raise ValueError(f"FM context target {target!r} does not match {dtype}: {vtype}")
                typed = pc.cast(values, dtype, safe=False) if pa.types.is_floating(vtype) else pc.cast(values, dtype, safe=True)
            floats = pc.cast(typed, pa.float64())
            if not pc.all(pc.is_finite(floats)).as_py():
                raise ValueError(f"FM context target {target!r} must contain finite numbers")
            return floats
        if pa.types.is_string(dtype):
            if not (pa.types.is_string(vtype) or pa.types.is_large_string(vtype)):
                raise ValueError(f"FM context target {target!r} expects string labels")
            arr = pc.cast(values, pa.string())
        elif pa.types.is_boolean(dtype):
            if pa.types.is_boolean(vtype):
                arr = values
            elif pa.types.is_integer(vtype):
                invalid = pc.invert(pc.is_in(values, value_set=pa.array([0, 1], type=vtype)))
                if pc.any(invalid).as_py():
                    raise ValueError(f"FM context target {target!r} expects boolean labels")
                arr = pc.cast(values, pa.bool_())
            else:
                raise ValueError(f"FM context target {target!r} expects boolean labels")
        elif pa.types.is_integer(dtype):
            if not (pa.types.is_integer(vtype) or pa.types.is_boolean(vtype)):
                raise ValueError(f"FM context target {target!r} expects integer labels")
            arr = pc.cast(values, dtype, safe=True)
        else:
            if not (pa.types.is_integer(vtype) or pa.types.is_floating(vtype) or pa.types.is_boolean(vtype)):
                raise ValueError(f"FM context target {target!r} expects numeric labels")
            arr = pc.cast(values, dtype, safe=False) if pa.types.is_floating(vtype) else pc.cast(values, dtype, safe=True)
            if not pc.all(pc.is_finite(arr)).as_py():
                raise ValueError(f"FM context target {target!r} must contain finite numbers")
    except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError, TypeError) as error:
        raise ValueError(f"Invalid external context labels for {target!r}: {error}") from error
    return _class_labels(arr, classes)


def _read_anchor_context(
    anchor,
    *,
    key_type: str,
    external_target: bool,
    target_name: str,
    external_dtype,
    task: str,
    classes,
    horizon: int | None,
    cutoff: datetime,
    max_instances: int,
    selected_split: str | None,
    graph_needs_time: bool,
):
    import pyarrow.parquet as pq
    from kumo.pytorch import api
    from kumo.pytorch.dataset import _local_parquet_files

    has_known_at = "label_known_at" in anchor.metadata
    if external_target:
        if target_name in anchor.targets:
            target_col = anchor.targets[target_name]
        elif len(anchor.targets) == 1:
            target_col = next(iter(anchor.targets.values()))
        else:
            raise ValueError(
                f"ExternalTarget {target_name!r} requires a matching entry in AnchorTable.targets"
            )
    else:
        if target_name in anchor.targets:
            raise ValueError(
                f"Computed target {target_name!r} cannot be mixed with caller-supplied AnchorTable.targets"
            )
        if has_known_at:
            raise ValueError(
                f"Computed target {target_name!r} cannot be mixed with caller-supplied "
                "context labels or label_known_at"
            )
        target_col = None

    if anchor.as_of_time is None and (graph_needs_time or not external_target):
        raise ValueError("This FM loader requires an as_of_time column on context AnchorTable")

    needed = [anchor.entity_id]
    if anchor.as_of_time is not None:
        needed.append(anchor.as_of_time)
    if anchor.sample_id is not None:
        needed.append(anchor.sample_id)
    if selected_split is not None and anchor.split is not None:
        needed.append(anchor.split)
    if target_col is not None:
        needed.append(target_col)
    if has_known_at:
        needed.append("label_known_at")
    needed = list(dict.fromkeys(needed))

    if isinstance(anchor.source, api.Parquet):
        physical = anchor.source._bind_columns(tuple(needed))
        projected = sorted(set(physical.values()))
        files = _local_parquet_files(anchor.source.path)

        def iter_batches():
            for file_path in files:
                with pq.ParquetFile(file_path) as pf:
                    for rb in pf.iter_batches(columns=projected, batch_size=32768):
                        yield {col: rb.column(physical[col]) for col in needed}, rb.num_rows
    elif isinstance(anchor.source, api.InMemoryRows):
        if not anchor.source.rows:
            raise ValueError("context needs at least one occurrence")
        table = pa.Table.from_pylist([{col: row[col] for col in needed} for row in anchor.source.rows])

        def iter_batches():
            for rb in table.to_batches(max_chunksize=32768):
                yield {col: rb.column(col) for col in needed}, rb.num_rows
    else:
        raise TypeError(f"Unsupported AnchorTable source: {anchor.source!r}")

    pos_chunks = []
    id_chunks = []
    key_chunks = []
    time_chunks = []
    known_chunks = []
    target_chunks = []
    global_pos = 0
    total_rows = 0
    for cols, num_rows in iter_batches():
        positions = pa.array(range(global_pos, global_pos + num_rows), type=pa.int64())
        global_pos += num_rows
        if selected_split is not None and anchor.split is not None:
            split_arr = cols[anchor.split]
            if split_arr.type != pa.string():
                split_arr = pc.cast(split_arr, pa.string(), safe=True)
            mask = pc.equal(split_arr, selected_split)
            positions = positions.filter(mask)
            cols = {name: arr.filter(mask) for name, arr in cols.items()}
            selected_n = len(positions)
        else:
            selected_n = num_rows
        if selected_n == 0:
            continue
        total_rows += selected_n
        if total_rows > max_instances:
            raise ValueError("FM instance budget exceeded")
        pos_chunks.append(positions)
        if anchor.sample_id is not None:
            id_chunks.append(cols[anchor.sample_id])
        key_chunks.append(cols[anchor.entity_id])
        if anchor.as_of_time is not None:
            time_chunks.append(cols[anchor.as_of_time])
        if has_known_at:
            known_chunks.append(cols["label_known_at"])
        if target_col is not None:
            target_chunks.append(cols[target_col])

    if total_rows == 0:
        raise ValueError("context needs at least one occurrence")

    if anchor.sample_id is not None:
        raw_ids = pa.concat_arrays(id_chunks)
        if raw_ids.null_count:
            raise ValueError("Unexpected null value in sample_id")
        if pa.types.is_boolean(raw_ids.type) or not pa.types.is_integer(raw_ids.type):
            raise ValueError(f"FM requires int64 sample_id values, got {raw_ids.type}")
        ids_arr = pc.cast(raw_ids, pa.int64(), safe=True)
        if len(pc.unique(ids_arr)) != len(ids_arr):
            raise ValueError("Duplicate occurrence ID within a split")
    else:
        ids_arr = pa.concat_arrays(pos_chunks)

    raw_keys = pa.concat_arrays(key_chunks)
    if raw_keys.null_count:
        raise ValueError("Unexpected null value in entity_id")
    if key_type == "int64":
        if pa.types.is_boolean(raw_keys.type) or not (
            pa.types.is_integer(raw_keys.type) or pa.types.is_decimal(raw_keys.type)
        ):
            raise ValueError(f"Value does not match int64: {raw_keys.type}")
        keys_arr = pc.cast(raw_keys, pa.int64(), safe=True)
    else:
        if not (pa.types.is_string(raw_keys.type) or pa.types.is_large_string(raw_keys.type)):
            raise ValueError(f"Value does not match string: {raw_keys.type}")
        keys_arr = pc.cast(raw_keys, pa.string())

    if anchor.as_of_time is not None:
        times_arr = coerce_anchor_timestamps_arrow(pa.concat_arrays(time_chunks))
        anchor_times = times_arr.to_pylist()
    else:
        anchor_times = [EPOCH] * total_rows

    if external_target:
        if has_known_at:
            known_arr = pa.concat_arrays(known_chunks)
            for anchor_dt, known_scalar in zip(anchor_times, known_arr, strict=True):
                if known_scalar.is_valid:
                    known_dt = coerce_anchor_timestamp(known_scalar)
                    if known_dt < anchor_dt:
                        raise ValueError("Context label_known_at cannot precede anchor_time")
                    if known_dt > cutoff:
                        raise ValueError(
                            "Context label_known_at is not observable before the earliest query"
                        )
                elif anchor_dt > cutoff:
                    raise ValueError(
                        "Context anchor_time is not observable before the earliest query"
                    )
        elif any(anchor_dt > cutoff for anchor_dt in anchor_times):
            raise ValueError("Context anchor_time is not observable before the earliest query")
        external_labels = _external_labels_from_arrow(
            pa.concat_arrays(target_chunks),
            ids_arr,
            target=target_name,
            dtype=external_dtype,
            task=task,
            classes=classes,
        )
    else:
        if any(anchor_dt + timedelta(seconds=horizon) > cutoff for anchor_dt in anchor_times):
            raise ValueError("Context label window is not observable before the earliest query")
        external_labels = None

    seeds = [
        {"instance_id": int(identifier), "entity_key": key, "anchor_time": anchor_dt}
        for identifier, key, anchor_dt in zip(
            ids_arr.to_pylist(), keys_arr.to_pylist(), anchor_times, strict=True
        )
    ]
    return seeds, external_labels


def _spill_parent_dir() -> str | None:
    try:
        from kumo import settings

        scratch = settings.scratch_dir()
        scratch.mkdir(parents=True, exist_ok=True)
        return str(scratch)
    except Exception:
        return None


def _sample_ids_to_int64(col: pa.Array) -> np.ndarray:
    if col.null_count:
        raise ValueError("Unexpected null value in sample_id")
    if pa.types.is_boolean(col.type) or not pa.types.is_integer(col.type):
        raise ValueError(f"FM requires int64 sample_id values, got {col.type}")
    try:
        casted = col if col.type == pa.int64() else pc.cast(col, pa.int64(), safe=True)
    except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError) as error:
        raise ValueError(f"FM requires int64 sample_id values: {error}") from error
    return np.asarray(casted.to_numpy(zero_copy_only=False), dtype=np.int64)


def _merge_sorted_int64_runs_to_file(
    run_paths: list[Path], out_path: Path, *, block_size: int = 4096
) -> None:
    """Merge sorted, internally-unique int64 run files into one sorted run, rejecting duplicates."""
    with ExitStack() as stack:
        files = [stack.enter_context(open(path, "rb")) for path in run_paths]
        out_file = stack.enter_context(open(out_path, "wb"))
        buffers: list[list[int]] = []
        positions: list[int] = []
        heap: list[tuple[int, int]] = []
        for idx, fh in enumerate(files):
            block = np.fromfile(fh, dtype=np.int64, count=block_size).tolist()
            buffers.append(block)
            positions.append(1)
            if block:
                heapq.heappush(heap, (block[0], idx))

        prev: int | None = None
        out_buf = np.empty(block_size, dtype=np.int64)
        out_len = 0
        while heap:
            val, idx = heap[0]
            if prev is not None and val == prev:
                raise ValueError("Duplicate occurrence ID within a split")
            prev = val
            out_buf[out_len] = val
            out_len += 1
            if out_len == block_size:
                out_buf.tofile(out_file)
                out_len = 0

            pos = positions[idx]
            buf = buffers[idx]
            if pos >= len(buf):
                buf = np.fromfile(files[idx], dtype=np.int64, count=block_size).tolist()
                buffers[idx] = buf
                pos = 0
            if buf:
                positions[idx] = pos + 1
                heapq.heapreplace(heap, (buf[pos], idx))
            else:
                heapq.heappop(heap)

        if out_len:
            out_buf[:out_len].tofile(out_file)


def _check_sorted_int64_runs_unique(
    run_paths: list[Path], *, block_size: int = 4096
) -> None:
    """Verify sorted, internally-unique int64 run files contain no cross-run duplicates."""
    with ExitStack() as stack:
        files = [stack.enter_context(open(path, "rb")) for path in run_paths]
        buffers: list[np.ndarray] = []
        positions: list[int] = []
        heap: list[tuple[int, int]] = []
        for idx, fh in enumerate(files):
            block = np.fromfile(fh, dtype=np.int64, count=block_size)
            buffers.append(block)
            positions.append(1)
            if block.size:
                heapq.heappush(heap, (int(block[0]), idx))

        prev: int | None = None
        while heap:
            val, idx = heapq.heappop(heap)
            if prev is not None and val == prev:
                raise ValueError("Duplicate occurrence ID within a split")
            prev = val
            if not heap:
                break

            other_min = heap[0][0]
            buf = buffers[idx]
            pos = positions[idx]
            while True:
                if pos >= buf.size:
                    buf = np.fromfile(files[idx], dtype=np.int64, count=block_size)
                    buffers[idx] = buf
                    pos = 0
                    if buf.size == 0:
                        break
                if int(buf[pos]) >= other_min:
                    positions[idx] = pos + 1
                    heapq.heappush(heap, (int(buf[pos]), idx))
                    break
                if int(buf[-1]) < other_min:
                    prev = int(buf[-1])
                    pos = buf.size
                    continue
                rel = int(np.searchsorted(buf[pos:], np.int64(other_min), side="left"))
                new_pos = pos + rel
                prev = int(buf[new_pos - 1])
                positions[idx] = new_pos + 1
                heapq.heappush(heap, (int(buf[new_pos]), idx))
                break


def _validate_unique_sample_ids(
    anchor,
    *,
    selected_split: str | None = None,
    chunk_size: int = 262_144,
    _max_open_runs: int = 64,
    _merge_block_size: int = 4096,
) -> None:
    """Validate sample_id values are non-null unique int64s using O(chunk_size) RAM."""
    import pyarrow.parquet as pq
    from kumo.pytorch import api
    from kumo.pytorch.dataset import _local_parquet_files

    if anchor.sample_id is None:
        return
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")

    if isinstance(anchor.source, api.InMemoryRows):
        ids: list[int] = []
        split_col = anchor.split if selected_split is not None else None
        for row in anchor.source.rows:
            if split_col is not None:
                split_val = row[split_col]
                if split_val is None or str(split_val) != selected_split:
                    continue
            raw = row[anchor.sample_id]
            if isinstance(raw, pa.Scalar):
                if not raw.is_valid:
                    raise ValueError("Unexpected null value in sample_id")
                raw = raw.as_py()
            if raw is None:
                raise ValueError("Unexpected null value in sample_id")
            if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
                raise ValueError(f"FM requires int64 sample_id values, got {type(raw).__name__}")
            ival = int(raw)
            if ival < -(2**63) or ival >= 2**63:
                raise ValueError(f"FM requires int64 sample_id values, out of range: {ival!r}")
            ids.append(ival)
        if len(ids) > 1:
            arr = np.asarray(ids, dtype=np.int64)
            arr.sort()
            if bool(np.any(arr[1:] == arr[:-1])):
                raise ValueError("Duplicate occurrence ID within a split")
        return

    if not isinstance(anchor.source, api.Parquet):
        raise TypeError(f"Unsupported AnchorTable source: {anchor.source!r}")

    needed = [anchor.sample_id]
    if selected_split is not None and anchor.split is not None and anchor.split != anchor.sample_id:
        needed.append(anchor.split)
    physical = anchor.source._bind_columns(tuple(needed))
    projected = sorted(set(physical.values()))
    files = _local_parquet_files(anchor.source.path)

    with ExitStack() as stack:
        spill_dir: Path | None = None
        run_paths: list[Path] = []
        next_run_id = 0
        first_run: np.ndarray | None = None
        pending: list[np.ndarray] = []
        pending_len = 0

        def _spill(arr: np.ndarray) -> None:
            nonlocal spill_dir, next_run_id
            if spill_dir is None:
                spill_dir = Path(
                    stack.enter_context(
                        tempfile.TemporaryDirectory(
                            prefix="kumo-fm-sid-", dir=_spill_parent_dir()
                        )
                    )
                )
            run_path = spill_dir / f"run-{next_run_id:06d}.bin"
            next_run_id += 1
            with open(run_path, "wb") as fh:
                arr.tofile(fh)
            run_paths.append(run_path)

        def _flush() -> None:
            nonlocal first_run, pending_len
            if pending_len == 0:
                return
            chunk = pending[0].copy() if len(pending) == 1 else np.concatenate(pending)
            pending.clear()
            pending_len = 0
            chunk.sort()
            if chunk.size > 1 and bool(np.any(chunk[1:] == chunk[:-1])):
                raise ValueError("Duplicate occurrence ID within a split")
            if first_run is None and not run_paths:
                first_run = chunk
            else:
                if first_run is not None:
                    _spill(first_run)
                    first_run = None
                _spill(chunk)

        for file_path in files:
            with pq.ParquetFile(file_path) as pf:
                for rb in pf.iter_batches(columns=projected, batch_size=chunk_size):
                    id_col = rb.column(physical[anchor.sample_id])
                    if selected_split is not None and anchor.split is not None:
                        split_col = rb.column(physical[anchor.split])
                        if split_col.type != pa.string():
                            split_col = pc.cast(split_col, pa.string(), safe=True)
                        id_col = id_col.filter(pc.equal(split_col, selected_split))
                    if len(id_col) == 0:
                        continue
                    arr = _sample_ids_to_int64(id_col)
                    offset = 0
                    total = arr.size
                    while offset < total:
                        take = min(chunk_size - pending_len, total - offset)
                        pending.append(arr[offset : offset + take])
                        pending_len += take
                        offset += take
                        if pending_len == chunk_size:
                            _flush()

        _flush()
        first_run = None

        if len(run_paths) <= 1:
            return

        assert spill_dir is not None
        while len(run_paths) > _max_open_runs:
            group = run_paths[:_max_open_runs]
            merged_path = spill_dir / f"run-{next_run_id:06d}.bin"
            next_run_id += 1
            _merge_sorted_int64_runs_to_file(group, merged_path, block_size=_merge_block_size)
            for old_path in group:
                old_path.unlink(missing_ok=True)
            run_paths = run_paths[_max_open_runs:] + [merged_path]

        _check_sorted_int64_runs_unique(run_paths, block_size=_merge_block_size)


def _tick_to_datetime(tick: int, unit: str) -> datetime:
    if unit == "seconds":
        return EPOCH + timedelta(seconds=int(tick))
    if unit == "milliseconds":
        return EPOCH + timedelta(milliseconds=int(tick))
    if unit == "microseconds":
        return EPOCH + timedelta(microseconds=int(tick))
    if unit == "nanoseconds":
        return EPOCH + timedelta(microseconds=int(tick) // 1000)
    raise ValueError(f"Unsupported DiskGraph timestamp_unit: {unit!r}")


def _seeds_from_columnar_batch(batch, *, key_type: str, time_meta_key: str | None, include_time: bool):
    raw_ids = batch.metadata["sample_ids"]
    raw_entities = batch.metadata["entity_ids"]
    entity_list = raw_entities.tolist() if hasattr(raw_entities, "tolist") else list(raw_entities)
    request_meta = batch.metadata.get("request_metadata", ())
    raw_times = batch.metadata.get("as_of_time")
    time_list = raw_times.tolist() if raw_times is not None and hasattr(raw_times, "tolist") else None
    unit = batch.metadata.get("timestamp_unit", "seconds")

    chunk_seeds = []
    for i, (sample_id, entity_key) in enumerate(zip(raw_ids, entity_list, strict=True)):
        identifier = int(sample_id) if isinstance(sample_id, np.integer) else sample_id
        validate_scalar(identifier, "int64")
        validate_scalar(entity_key, key_type)
        if time_meta_key is not None and i < len(request_meta) and time_meta_key in request_meta[i]:
            anchor_dt = coerce_anchor_timestamp(request_meta[i][time_meta_key])
        elif include_time and time_list is not None:
            anchor_dt = _tick_to_datetime(time_list[i], unit)
        else:
            anchor_dt = EPOCH
        chunk_seeds.append({
            "instance_id": identifier,
            "entity_key": entity_key,
            "anchor_time": anchor_dt,
        })
    return chunk_seeds


def _materialize_kwargs(anchor, split):
    from kumo.pytorch import api

    if anchor is None or getattr(anchor, "split", None) is None:
        return {}
    return {"fit_split": api.ALL_ANCHORS if split is None else split}


def _sort_related_tables(tables_by_name, order, schema_view):
    result = {}
    for name, table in tables_by_name.items():
        if len(table):
            rank = pc.index_in(table["instance_id"], value_set=order)
            index = pc.sort_indices(
                pa.table({"rank": rank, "key": table[schema_view.tables[name]["primary_key"]]}),
                sort_keys=[("rank", "ascending"), ("key", "ascending")],
            )
            table = table.take(index)
        result[name] = table
    return result


class PreparedRequest:
    """Resolved anchors; every load call samples exactly once per included split."""

    def __init__(self, loader, splits, *, external_labels=None):
        self._loader = loader
        self._splits = splits
        self._external_labels = external_labels
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._closed = True

    def load(self):
        if self._closed or self._loader._closed:
            raise RuntimeError("Prepared request or loader is closed")
        return self._loader._load(self._splits, external_labels=self._external_labels)


class _FMLoader:
    """Prepare FM labels and columnar graph plans over one adopted snapshot."""

    def __init__(self, *, engine, sample, target, task, features, classes=None,
                 batch_size=1024, budgets=None, schema=None):
        from kumo.pytorch import api

        if not isinstance(engine, api.DiskGraphEngine) or not isinstance(sample, api.SampleSpec):
            raise TypeError("Provide an adopted DiskGraphEngine and SampleSpec")
        schema = engine.schema if schema is None else schema
        if not isinstance(schema, api.DataSchema):
            raise TypeError("schema must be a public DataSchema projection or alias")
        if target not in sample.targets:
            raise ValueError(f"Unknown FM target: {target}")
        if task not in ("regression", "binary_classification"):
            raise ValueError("task must be 'regression' or 'binary_classification'")
        self._closed = False
        self._engine, self._target = engine, target
        features = {name: tuple(columns) for name, columns in features.items()}
        self._schema_view = _schema_view(schema, sample, features)
        self._entity = sample.entity.table
        self._key_type = self._schema_view.tables[self._entity]["columns"][
            self._schema_view.tables[self._entity]["primary_key"]]["dtype"]
        self._kind = task
        if self._kind == "regression":
            if classes is not None:
                raise ValueError("Regression has no classes")
            self._classes = None
            target_spec = _TargetSpec("float64")
        else:
            if (
                not isinstance(classes, dict)
                or len(classes) != 2
                or len({str(value) for value in classes.values()}) != 2
            ):
                raise ValueError("Binary classification requires a two-entry raw-value to class-name map")
            self._classes = dict(classes)
            target_spec = _TargetSpec("string", tuple(str(value) for value in classes.values()))
        declared_target = sample.targets[target]
        self._external_target = isinstance(declared_target, api.ExternalTarget)
        if self._external_target:
            self._external_dtype = _validate_external_target(declared_target, self._kind, self._classes)
            self._horizon = None
        else:
            self._external_dtype = None
            self._horizon = _target_horizon(declared_target)
        graph_name, fields, tables, relations, projections = _selected_graph(
            schema, sample, features, self._schema_view, engine=engine)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if budgets is not None and not isinstance(budgets, Mapping):
            raise TypeError("budgets must be a mapping of documented FM limits")
        unknown = set(budgets or ()) - {field.name for field in dataclass_fields(_Budgets)}
        if unknown:
            raise ValueError(f"Unknown FM budget keys: {sorted(unknown, key=str)}")
        limits = _Budgets(**(budgets or {}))
        self._batch_size = min(batch_size, limits.max_instances)
        self._payload = _PayloadSpec(schema_view=self._schema_view, entity=self._entity,
                                     kind=self._kind, target=target_spec, table_names=frozenset(tables),
                                     relation_names=frozenset(relations), projections=projections, budgets=limits)
        self._stack = ExitStack()
        pk = self._schema_view.tables[self._entity]["primary_key"]
        graph_sample = api.SampleSpec(entity=sample.entity,
                                      neighborhoods={graph_name: sample.neighborhoods[graph_name]})
        graph_batch = api.BatchSpec(inputs={"graph": api.Input(
            api.NeighborhoodSource(graph_name), api.Graph(node_fields=fields), None)},
            batching=api.Batching(max_samples=self._batch_size))
        graph_contract = api.DataLoaderSpec(schema, graph_sample, graph_batch)
        self._graph_needs_time = (
            graph_contract.requires_anchor_time or bool(getattr(engine, "has_history", False))
        )
        try:
            if self._external_target:
                self._labels = None
            else:
                label_sample = api.SampleSpec(entity=sample.entity,
                                              entity_values={pk: api.Field(pk)},
                                              targets={target: declared_target})
                label_batch = api.BatchSpec(inputs={"entity": api.Input(
                    api.EntitySource(), api.Fields((api.Encode(pk, api.Raw()),)), api.Separate())},
                    targets={"label": api.LabelTarget(target, api.Raw())},
                    batching=api.Batching(max_samples=self._batch_size))
                self._labels = self._stack.enter_context(api.prepare(
                    contract=api.DataLoaderSpec(schema, label_sample, label_batch), engine=engine))
            self._graphs = self._stack.enter_context(api.prepare(
                contract=graph_contract, engine=engine))
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if not self._closed:
            self._closed = True
            self._stack.close()

    def materialize(self, *, context=None, query=None, cutoff=None):
        if self._closed:
            raise RuntimeError("Loader is closed")
        if context is None and query is None:
            raise ValueError("Provide context or query occurrences")
        parsed_cutoff = None if cutoff is None else timestamp(cutoff)
        if context is not None:
            if not isinstance(context, Context):
                raise TypeError("context requires fm.Context")
            if self._external_target:
                if context.labels is None:
                    raise ValueError(f"ExternalTarget {self._target!r} requires context labels")
            elif context.labels is not None or context.label_known_at is not None:
                raise ValueError(
                    f"Computed target {self._target!r} cannot be mixed with caller-supplied "
                    "context labels or label_known_at"
                )
        splits = {}
        for split, population in (("context", context), ("predict", query)):
            if population is not None:
                seeds = _rows(population, split, self._key_type,
                              self._payload.budgets.max_instances)
                splits[split] = seeds
        if "predict" in splits and parsed_cutoff is not None:
            earliest_query = min(row["anchor_time"] for row in splits["predict"])
            if parsed_cutoff > earliest_query:
                raise ValueError("Cutoff cannot exceed the earliest query anchor_time")
        external_labels = None
        if "context" in splits:
            if "predict" in splits:
                effective_cutoff = (
                    parsed_cutoff
                    if parsed_cutoff is not None
                    else min(row["anchor_time"] for row in splits["predict"])
                )
            elif parsed_cutoff is not None:
                effective_cutoff = parsed_cutoff
            else:
                raise ValueError("Context labels require a query cutoff")
            if self._external_target:
                for row in splits["context"]:
                    known = row.get("label_known_at")
                    if known is not None:
                        if known < row["anchor_time"]:
                            raise ValueError("Context label_known_at cannot precede anchor_time")
                        if known > effective_cutoff:
                            raise ValueError(
                                "Context label_known_at is not observable before the earliest query"
                            )
                    elif row["anchor_time"] > effective_cutoff:
                        raise ValueError("Context anchor_time is not observable before the earliest query")
                external_labels = _external_labels_array(
                    splits["context"], target=self._target, dtype=self._external_dtype,
                    task=self._kind, classes=self._classes)
            elif any(row["anchor_time"] + timedelta(seconds=self._horizon) > effective_cutoff
                     for row in splits["context"]):
                raise ValueError("Context label window is not observable before the earliest query")
        return PreparedRequest(self, splits, external_labels=external_labels)

    def load(self, *, context=None, query=None, cutoff=None):
        with self.materialize(context=context, query=query, cutoff=cutoff) as request:
            return request.load()

    def load_context(self, context, *, cutoff, split="train") -> PayloadBatch:
        """Load a context-only PayloadBatch from Context, AnchorTable, or TrainingTable."""
        from kumo.pytorch import api

        if self._closed:
            raise RuntimeError("Loader is closed")
        if cutoff is None:
            raise ValueError("Context labels require a query cutoff")
        parsed_cutoff = timestamp(cutoff)

        if isinstance(context, Context):
            return self.load(context=context, cutoff=parsed_cutoff)

        with ExitStack() as stack:
            if _is_training_table(context):
                stage_split = "train" if split is None else split
                anchor = _training_table_to_anchor(
                    context,
                    split=stage_split,
                    target_name=self._target,
                    include_target=self._external_target,
                    stack=stack,
                )
                selected_split = None
            elif isinstance(context, api.AnchorTable):
                anchor = context
                if anchor.split is None:
                    if split not in (None, "train"):
                        raise ValueError(
                            f"AnchorTable has no split column; cannot select split {split!r}"
                        )
                    selected_split = None
                else:
                    if split is not None and (not isinstance(split, str) or not split):
                        raise ValueError("split must be a non-empty string or None")
                    selected_split = split
            else:
                raise TypeError(
                    "load_context requires fm.Context, kumo.pytorch.api.AnchorTable, "
                    "or kumo.engine.TrainingTable"
                )

            seeds, external_labels = _read_anchor_context(
                anchor,
                key_type=self._key_type,
                external_target=self._external_target,
                target_name=self._target,
                external_dtype=self._external_dtype,
                task=self._kind,
                classes=self._classes,
                horizon=self._horizon,
                cutoff=parsed_cutoff,
                max_instances=self._payload.budgets.max_instances,
                selected_split=selected_split,
                graph_needs_time=self._graph_needs_time,
            )
            graph_anchor, _ = _strip_graph_anchor(
                anchor, include_time=self._graph_needs_time, carry_time_metadata=False
            )
            if self._external_target:
                labels = external_labels
            else:
                label_anchor = api.AnchorTable(
                    source=anchor.source,
                    entity_id=anchor.entity_id,
                    as_of_time=anchor.as_of_time,
                    sample_id=anchor.sample_id,
                    split=anchor.split,
                    targets={},
                    metadata=(),
                    candidates=anchor.candidates,
                )
                labels = self._labels_for(label_anchor, seeds, split=selected_split)
            related, _ = self._graphs_for(
                graph_anchor, seeds, self._payload.budgets.max_candidate_rows, split=selected_split
            )
            return PayloadBatch(self._payload, {"context": _SplitPayload(seeds, related, labels)})

    def iter_query(self, query, *, batch_size=None, split=None) -> Iterator[PayloadBatch]:
        """Materialize query anchors ONCE into DiskGraph and stream predict-only PayloadBatches."""
        from kumo.pytorch import api

        if self._closed:
            raise RuntimeError("Loader is closed")
        if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
            raise ValueError("batch_size must be a positive integer")
        chunk_size = self._batch_size if batch_size is None else batch_size

        query_kind: str
        seeds_by_id: dict[int, dict] | None = None
        if isinstance(query, Query):
            if split is not None:
                raise ValueError("fm.Query does not have splits; omit split or pass split=None")
            query_kind = "query"
            seeds = _rows(query, "predict", self._key_type, max_instances=None)
            seeds_by_id = {seed["instance_id"]: seed for seed in seeds}
        elif _is_prediction_table(query):
            if split is not None:
                raise ValueError(
                    "PredictionTable does not have splits; omit split or pass split=None"
                )
            query_kind = "prediction_table"
            seeds = None
        elif _is_training_table(query):
            target_split = "test" if split is None else split
            if not isinstance(target_split, str) or not target_split:
                raise ValueError(
                    "TrainingTable split must be a non-empty stage name (e.g. 'train', 'val', 'test')"
                )
            query_kind = "training_table"
            seeds = None
        elif isinstance(query, api.AnchorTable):
            if query.split is None and split is not None:
                raise ValueError(
                    f"AnchorTable has no split column; cannot select split {split!r}"
                )
            if split is not None and (not isinstance(split, str) or not split):
                raise ValueError("split must be a non-empty string or None")
            if self._graph_needs_time and query.as_of_time is None:
                raise ValueError("This FM loader requires an as_of_time column on query AnchorTable")
            query_kind = "anchor_table"
            seeds = None
        else:
            raise TypeError(
                "iter_query requires fm.Query, kumo.pytorch.api.AnchorTable, "
                "kumo.engine.PredictionTable, or kumo.engine.TrainingTable"
            )

        def _stream() -> Iterator[PayloadBatch]:
            if self._closed:
                raise RuntimeError("Loader is closed")
            with ExitStack() as stack:
                selected_split = None
                time_meta_key = None
                if query_kind == "query":
                    graph_anchor = self._anchor(seeds, include_time=self._graph_needs_time)
                elif query_kind == "prediction_table":
                    anchor = _prediction_table_to_anchor(query)
                    graph_anchor, time_meta_key = _strip_graph_anchor(
                        anchor, include_time=self._graph_needs_time, carry_time_metadata=True
                    )
                elif query_kind == "training_table":
                    stage_split = "test" if split is None else split
                    anchor = _training_table_to_anchor(
                        query,
                        split=stage_split,
                        target_name=self._target,
                        include_target=False,
                        stack=stack,
                    )
                    graph_anchor, time_meta_key = _strip_graph_anchor(
                        anchor, include_time=self._graph_needs_time, carry_time_metadata=True
                    )
                else:
                    graph_anchor, time_meta_key = _strip_graph_anchor(
                        query, include_time=self._graph_needs_time, carry_time_metadata=True
                    )
                    selected_split = split
                    if query.sample_id is not None:
                        _validate_unique_sample_ids(query, selected_split=selected_split)

                seen_ids: set[int] | None = set() if seeds_by_id is not None else None
                emitted_any = False
                batch_kwargs = {"split": selected_split} if selected_split is not None else {}
                mat_kwargs = _materialize_kwargs(graph_anchor, selected_split)
                with self._graphs.materialize(graph_anchor, **mat_kwargs) as task:
                    if task.count(**batch_kwargs) == 0:
                        raise ValueError("predict needs at least one occurrence")
                    for batch in task.batches(
                        output_format="columnar",
                        shuffle=False,
                        batch_size=chunk_size,
                        **batch_kwargs,
                    ):
                        if self._closed:
                            raise RuntimeError("Loader is closed")
                        graph = batch.inputs["graph"]
                        count = sum(len(node.ids) for node in graph.nodes.values()) + sum(
                            len(edge.index) for edge in graph.edges.values()
                        )
                        if count > self._payload.budgets.max_candidate_rows:
                            raise ValueError(
                                "FM sampled node-plus-edge budget exceeded for the load request"
                            )
                        if seeds_by_id is not None:
                            assert seen_ids is not None
                            identifiers = [int(value) for value in batch.metadata["sample_ids"]]
                            if (
                                len(identifiers) != len(set(identifiers))
                                or any(
                                    value not in seeds_by_id or value in seen_ids
                                    for value in identifiers
                                )
                            ):
                                raise ValueError("Duplicate or unexpected FM graph occurrence")
                            seen_ids.update(identifiers)
                            chunk_seeds = [seeds_by_id[value] for value in identifiers]
                        else:
                            chunk_seeds = _seeds_from_columnar_batch(
                                batch,
                                key_type=self._key_type,
                                time_meta_key=time_meta_key,
                                include_time=self._graph_needs_time,
                            )
                        if len(chunk_seeds) > self._payload.budgets.max_instances:
                            raise ValueError("FM instance budget exceeded")
                        related = assemble_graph(self._payload, chunk_seeds, graph)
                        order = pa.array([seed["instance_id"] for seed in chunk_seeds], pa.int64())
                        related = _sort_related_tables(related, order, self._schema_view)
                        emitted_any = True
                        yield PayloadBatch(
                            self._payload, {"predict": _SplitPayload(chunk_seeds, related, None)}
                        )
                if not emitted_any:
                    raise ValueError("predict needs at least one occurrence")
                if seeds_by_id is not None and seen_ids != set(seeds_by_id):
                    raise ValueError("Missing FM graph occurrences")

        return _stream()

    def _anchor(self, seeds, *, include_time=True):
        from kumo.pytorch import api

        if include_time:
            return api.AnchorTable(api.InMemoryRows([
                {"entity": seed["entity_key"], "sample": seed["instance_id"], "at": seed["anchor_time"]}
                for seed in seeds
            ]), entity_id="entity", sample_id="sample", as_of_time="at")
        return api.AnchorTable(api.InMemoryRows([
            {"entity": seed["entity_key"], "sample": seed["instance_id"]}
            for seed in seeds
        ]), entity_id="entity", sample_id="sample")

    def _labels_for(self, anchor, seeds, *, split=None):
        expected = pa.array([seed["instance_id"] for seed in seeds], pa.int64())
        parts = []
        batch_kwargs = {"split": split} if split is not None else {}
        mat_kwargs = _materialize_kwargs(anchor, split)
        with self._labels.materialize(anchor, **mat_kwargs) as task:
            for batch in task.batches(output_format="inspectable", shuffle=False,
                                      batch_size=self._batch_size, **batch_kwargs):
                label = batch.targets["label"]
                identifiers = pa.array(batch.metadata["sample_ids"], pa.int64())
                values, valid = _label_array(label["values"]), _label_array(label["valid"])
                if len(identifiers) != len(values) or len(values) != len(valid):
                    raise ValueError("FM label batch is misaligned")
                parts.append(pa.table({"id": identifiers, "value": values, "valid": valid}))
        return _align_context_labels(parts, expected, target=self._target, classes=self._classes)

    def _graphs_for(self, anchor, seeds, remaining_candidates, *, split=None):
        expected = {s["instance_id"]: s for s in seeds}
        seen = set()
        parts = {name: [] for name in self._payload._metadata["schema"]["related_tables"]}
        batch_kwargs = {"split": split} if split is not None else {}
        mat_kwargs = _materialize_kwargs(anchor, split)
        with self._graphs.materialize(anchor, **mat_kwargs) as task:
            for batch in task.batches(output_format="columnar", shuffle=False,
                                      batch_size=self._batch_size, **batch_kwargs):
                graph = batch.inputs["graph"]
                count = sum(len(node.ids) for node in graph.nodes.values()) + sum(
                    len(edge.index) for edge in graph.edges.values())
                if count > remaining_candidates:
                    raise ValueError("FM sampled node-plus-edge budget exceeded for the load request")
                remaining_candidates -= count
                identifiers = [int(value) for value in batch.metadata["sample_ids"]]
                if (len(identifiers) != len(set(identifiers)) or
                        any(value not in expected or value in seen for value in identifiers)):
                    raise ValueError("Duplicate or unexpected FM graph occurrence")
                seen.update(identifiers)
                chunk = [expected[value] for value in identifiers]
                related = assemble_graph(self._payload, chunk, graph)
                for name, table in related.items():
                    parts[name].append(table)
        if seen != set(expected):
            raise ValueError("Missing FM graph occurrences")
        order = pa.array([seed["instance_id"] for seed in seeds], pa.int64())
        concatenated = {
            name: (pa.concat_tables(chunks) if chunks else pa.table({}))
            for name, chunks in parts.items()
        }
        return _sort_related_tables(concatenated, order, self._schema_view), remaining_candidates

    def _load(self, splits, *, external_labels=None):
        if self._closed:
            raise RuntimeError("Loader is closed")
        ready = {}
        remaining_candidates = self._payload.budgets.max_candidate_rows
        for split, seeds in splits.items():
            graph_anchor = self._anchor(seeds, include_time=self._graph_needs_time)
            if split == "context":
                if self._external_target:
                    labels = external_labels
                else:
                    label_anchor = graph_anchor if self._graph_needs_time else self._anchor(seeds, include_time=True)
                    labels = self._labels_for(label_anchor, seeds)
            else:
                labels = None
            related, remaining_candidates = self._graphs_for(graph_anchor, seeds, remaining_candidates)
            ready[split] = _SplitPayload(seeds, related, labels)
        return PayloadBatch(self._payload, ready)
