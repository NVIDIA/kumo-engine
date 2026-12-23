# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DiskGraph-backed graph and temporal-row execution."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
import uuid
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace as dataclass_replace
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diskgraph import RuntimeHistory, SamplingPlan
from kumo._managed_paths import _ManagedIndexPaths

from kumo.pytorch._storage import (
    ColumnCache,
    TaskDirectory,
    managed_paths,
    managed_root,
    verify_managed_roots,
)
from kumo.pytorch.anchors import PADDING_KEY, AnchorTable
from kumo.pytorch.column_stats import (
    ColumnStats,
    LengthColumn,
    StatRequest,
    TableColumnEncoder,
    cutoff_nanos,
    read_column_stats,
    token_lengths_file,
)
from kumo.pytorch.contract.batch import EntitySource, EventSource, Fields, Input, Raw, Tokens
from kumo.pytorch.contract.dtypes import (
    DType,
    _arrow_scalar_value,
    _arrow_values,
    _strip_utc_timezone,
    arrow_float64,
)
from kumo.pytorch.contract.sample import (
    Aggregate,
    BuiltSample,
    CalendarPart,
    Compare,
    Constant,
    Derived,
    DrawRows,
    EventSpec,
    EventTimeDelta,
    ExternalTarget,
    Field,
    GroupBy,
    MapValues,
    NeighborhoodSpec,
    Rows,
    RowTarget,
    SampleRequest,
    SampleSpec,
    TargetValue,
    WalkSample,
    _normalize_supplied_targets,
    _typed_map_groups,
    _value_evaluation_order,
    destination_table,
    evaluate_derived,
    sample_value_types,
    source_column_types,
    value_dtype,
    walk_paths,
    walk_start,
)
from kumo.pytorch.contract.schema import DataSchema, table_clock
from kumo.pytorch.data.model import ModelRowTarget, ModelSequence, ModelSourceBatch
from kumo.pytorch.data.records import (
    EntityHistory,
    EntityState,
    Event,
    FieldValue,
)
from kumo.pytorch.dataset import Dataset, Parquet, TableSource
from kumo.pytorch.encoding import TEXT_SPECIAL_TOKENS, TEXT_UNKNOWN
from kumo.pytorch.engine import (
    AnchorTask,
    CandidateGraphRoots,
    GraphRoot,
    SampleSource,
    register_engine,
)
from kumo.pytorch.engines.parquet_anchors import ParquetAnchors, check_parquet_anchors
from kumo.pytorch.engines.unsupported import DISKGRAPH_UNSUPPORTED, Unsupported
from kumo.pytorch.index_binding import IndexBinding, open_index
from kumo.pytorch.materialization import (
    _DiskGraphIndex,
    ensure_diskgraph_index,
    structural_edge_tables,
)
from kumo.pytorch.spec import DataLoaderSpec, ValidationIssue

__all__ = ["DiskGraphEngine"]

# Shared by the selection and graph output of one direct-request batch.
_draw_graphs: ContextVar[dict | None] = ContextVar("diskgraph_draw_graphs", default=None)


def _refusal(code: str, path: str, message: str) -> ValidationIssue:
    entry = DISKGRAPH_UNSUPPORTED[code]
    return ValidationIssue(path, message, entry.next_step, code)


def _token_budget_aliases(contract: DataLoaderSpec) -> list[ValidationIssue]:
    policy = contract.batch.batching
    if policy.max_tokens is None and not policy.bucket_by_length:
        return []
    spec = contract.batch.inputs.get(policy.length_input)
    if (
        spec is None
        or not isinstance(spec.source, EventSource)
        or spec.source.collection != "history"
        or not isinstance(spec.representation, Fields)
        or not isinstance(spec.representation.row, Tokens)
    ):
        return []
    issues = []
    for name in spec.source.events:
        event = contract.sample.events.get(name)
        if event is None:
            continue  # General contract validation reports unknown components.
        seen = {}
        for use in spec.representation.fields:
            field = use.field.removeprefix(f"events/{name}/")
            value = event.fields.get(field)
            if isinstance(value, Field) and not value.path:
                first = seen.setdefault(value.column, field)
                if first != field:
                    issues.append(
                        _refusal(
                            "DG-TOKEN-LENGTH-ALIAS",
                            f"batch.inputs.{policy.length_input}",
                            f"Event {name!r} fields {first!r} and {field!r} alias column "
                            f"{value.column!r}, which token length planning counts only once",
                        )
                    )
    return issues


def _value_scopes(sample, path):
    yield sample.entity.table, sample.entity_values, f"{path}.entity_values"
    for name, neighborhood in sample.neighborhoods.items():
        for table, values in neighborhood.node_values.items():
            yield table, values, f"{path}.neighborhoods.{name}.node_values.{table}"


def _sample_refusals(spec: SampleSpec, path: str = "sample") -> list[ValidationIssue]:
    """Refusals that need only the sample declaration, in contract order."""

    issues: list[ValidationIssue] = []
    for name, code in (
        ("dated_entity_values", "DG-DATED-ENTITY-VALUES"),
        ("current_events", "DG-CURRENT-EVENTS"),
    ):
        if getattr(spec, name):
            issues.append(_refusal(code, path, f"DiskGraph does not support SampleSpec.{name}"))
    if spec.entity.filters:
        issues.append(
            _refusal(
                "DG-ROW-FILTER",
                f"{path}.entity.filters",
                "DiskGraph does not support entity row filters",
            )
        )

    def rows(value: Rows, location: str) -> None:
        if value.filters:
            issues.append(
                _refusal(
                    "DG-ROW-FILTER", f"{location}.filters", "DiskGraph does not support row filters"
                )
            )
        if value.active is not None:
            issues.append(
                _refusal(
                    "DG-ACTIVE-INTERVAL",
                    f"{location}.active",
                    "DiskGraph does not support active intervals",
                )
            )

    def source(value: Rows | GroupBy, location: str) -> None:
        if isinstance(value, Rows):
            rows(value, location)
        else:
            source(value.source, f"{location}.source")

    def fields(values: Mapping[str, Any], location: str, context: str) -> None:
        for name, field in values.items():
            if isinstance(field, Field) and (field.path or field.time_column is not None):
                issues.append(
                    _refusal(
                        "DG-JOINED-FIELD",
                        f"{location}.{name}",
                        f"DiskGraph {context} field {name!r} must be a direct event-row "
                        "column or constant",
                    )
                )

    for _, values, scope in _value_scopes(spec, path):
        for name, value in values.items():
            location = f"{scope}.{name}"
            if isinstance(value, Aggregate):
                source(value.source, f"{location}.source")
            elif isinstance(value, Compare):
                source(value.left.source, f"{location}.source")
            elif (
                isinstance(value, Field) and (value.path or value.time_column is not None)
            ) or not isinstance(value, (Field, Constant, Derived)):
                issues.append(
                    _refusal(
                        "DG-ENTITY-VALUE-KIND",
                        location,
                        f"DiskGraph entity value {name!r} must be an aggregate "
                        "or a direct root field",
                    )
                )
    for name, event in spec.events.items():
        location = f"{path}.events.{name}"
        rows(event.rows, f"{location}.rows")
        fields(event.fields, f"{location}.fields", f"event {name!r}")
    for name, candidates in spec.candidate_sets.items():
        if isinstance(candidates.draw, DrawRows):
            rows(candidates.draw.rows, f"{path}.candidate_sets.{name}.draw.rows")
    for name, target in spec.targets.items():
        location = f"{path}.targets.{name}"
        if isinstance(target, ExternalTarget):
            continue
        if isinstance(target, (Aggregate, Compare)):
            aggregate = target.left if isinstance(target, Compare) else target
            source(aggregate.source, f"{location}.source")
        else:
            rows(target.rows, f"{location}.rows")
            fields(target.fields, f"{location}.fields", f"row target {name!r}")
    return issues


def _walked_edge_tables(contract: DataLoaderSpec) -> frozenset[str]:
    """Structural link tables traversed across distinct FK columns by a WalkSample."""
    structural = structural_edge_tables(contract.schema)
    if not structural:
        return frozenset()
    relations = {relation.name: relation for relation in contract.schema.relations}
    walked: set[str] = set()
    samples = [
        contract.sample,
        *(cand.sample_spec() for cand in contract.sample.candidate_sets.values()),
    ]
    for sample in samples:
        for neighborhood in sample.neighborhoods.values():
            for layer in neighborhood.layers:
                for traversal in layer.samples:
                    if not isinstance(traversal, WalkSample):
                        continue
                    try:
                        paths = walk_paths(traversal, contract.schema)
                    except (KeyError, ValueError):
                        continue
                    for _, path, _ in paths:
                        if len(path) != 2:
                            continue
                        (r0_name, dir0), (r1_name, _) = path
                        if r0_name == r1_name or r0_name not in relations or r1_name not in relations:
                            continue
                        r0 = relations[r0_name]
                        mid_table = r0.right_table if dir0 == "forward" else r0.left_table
                        pair = structural.get(mid_table)
                        if pair is not None and {r0_name, r1_name} == {
                            pair[0][0].name,
                            pair[1][0].name,
                        }:
                            walked.add(mid_table)
    return frozenset(walked)


def _incompatible_edge_tables(contract: DataLoaderSpec) -> frozenset[str]:
    """Tables required as physical node/row tables by any part of ``contract``."""
    tables = {table.name: table for table in contract.schema.tables}
    relations = {relation.name: relation for relation in contract.schema.relations}
    structural = structural_edge_tables(contract.schema)
    incompatible: set[str] = set()

    def mark_path(path_names: Sequence[str], root: str) -> None:
        current = root
        incompatible.add(current)
        for relation_name in path_names:
            relation = relations.get(relation_name)
            if relation is None:
                break
            if current == relation.left_table:
                current = relation.right_table
            elif current == relation.right_table:
                current = relation.left_table
            else:
                break
            incompatible.add(current)

    def mark_source(source: Rows | GroupBy, root: str) -> None:
        while isinstance(source, GroupBy):
            source = source.source
        mark_path(source.path, root)

    def is_compatible_edge_degree(value: Any, root: str) -> bool:
        agg = value.left if isinstance(value, Compare) else value
        if (
            not isinstance(agg, Aggregate)
            or agg.operation != "count"
            or agg.column is not None
            or not isinstance(agg.source, Rows)
            or len(agg.source.path) != 1
            or agg.source.filters
            or agg.source.active is not None
        ):
            return False
        relation = relations.get(agg.source.path[0])
        if relation is None:
            return False
        if root == relation.left_table:
            dest = relation.right_table
        elif root == relation.right_table:
            dest = relation.left_table
        else:
            return False
        if dest not in structural or dest == root or dest not in tables:
            return False
        edge_clock = table_clock(tables[dest])
        if agg.source.time is not None and agg.source.time.column != edge_clock:
            return False
        return True

    def mark_value(value: Any, root: str) -> None:
        incompatible.add(root)
        if isinstance(value, Field):
            if value.path:
                mark_path(value.path, root)
        elif isinstance(value, (Aggregate, Compare)):
            if not is_compatible_edge_degree(value, root):
                agg = value.left if isinstance(value, Compare) else value
                mark_source(agg.source, root)

    samples = [
        contract.sample,
        *(cand.sample_spec() for cand in contract.sample.candidate_sets.values()),
    ]
    for sample in samples:
        root = sample.entity.table
        incompatible.add(root)
        for value in sample.entity_values.values():
            mark_value(value, root)
        for dated in sample.dated_entity_values:
            for value in dated.values.values():
                mark_value(value, root)
        for event in (*sample.events.values(), *sample.current_events.values()):
            mark_path(event.rows.path, root)
            event_table = root
            for rel_name in event.rows.path:
                rel = relations.get(rel_name)
                if rel is None:
                    break
                event_table = rel.right_table if event_table == rel.left_table else rel.left_table
            for field in event.fields.values():
                if isinstance(field, Field) and field.path:
                    mark_path(field.path, event_table)
        for cand in sample.candidate_sets.values():
            incompatible.add(cand.entity.table)
            if isinstance(cand.draw, DrawRows):
                mark_path(cand.draw.rows.path, root)
        for target in sample.targets.values():
            if isinstance(target, ExternalTarget):
                continue
            if isinstance(target, (Aggregate, Compare)):
                mark_value(target, root)
            elif isinstance(target, RowTarget):
                mark_path(target.rows.path, root)
        for neighborhood in sample.neighborhoods.values():
            for node_table, values in neighborhood.node_values.items():
                incompatible.add(node_table)
                for value in values.values():
                    mark_value(value, node_table)
            for layer in neighborhood.layers:
                for traversal in layer.samples:
                    if isinstance(traversal, WalkSample):
                        incompatible.update(traversal.keep)
                        try:
                            paths = walk_paths(traversal, contract.schema)
                        except (KeyError, ValueError):
                            continue
                        for start_t, path, end_t in paths:
                            incompatible.add(start_t)
                            incompatible.add(end_t)
                            if len(path) == 2:
                                (r0_name, dir0), (r1_name, _) = path
                                r0 = relations.get(r0_name)
                                if r0 is not None and r0_name == r1_name:
                                    mid = r0.right_table if dir0 == "forward" else r0.left_table
                                    incompatible.add(mid)
                            else:
                                cur = start_t
                                for rel_name, direction in path:
                                    rel = relations.get(rel_name)
                                    if rel is None:
                                        break
                                    cur = rel.right_table if direction == "forward" else rel.left_table
                                    incompatible.add(cur)
                    else:
                        rel = relations.get(traversal.relation)
                        if rel is not None:
                            incompatible.add(rel.left_table)
                            incompatible.add(rel.right_table)
    for inp in contract.batch.inputs.values():
        incompatible.update(getattr(inp.representation, "node_fields", ()))
    return frozenset(incompatible)


@dataclass(frozen=True)
class _RemoteSnapshot:
    """Deferred snapshot reference resolved on the owner feeder during ``prepare()`` (F6)."""

    index_path: str
    snapshot_id: str | None = None


class DiskGraphEngine:
    """Ensure a local base index during ``prepare()``, then sample it.

    The DiskGraph engine is the one to use for real data. It indexes data on
    local SSDs and retrieves time-correct context for training and batch
    prediction, such as event histories and graph neighborhoods, without keeping
    the full index in RAM.

    The base index reads local or S3 Parquet files and is independent of
    anchors, fitted encoders and output layout. Several contracts can reuse it
    through the same engine instance or a snapshot binding. Its manifest binds
    the schema, physical file metadata and resolved types. For S3 sources it
    records the object paths, sizes, ETags and available version IDs. Every
    file's declared columns and physical types are checked before ingestion.
    Native ingestion drops and counts rows with NULL clocks and other rejected rows.

    Supported: direct entity fields, historical event fields, typed scalar
    calculations, aggregates and comparisons, nested grouping, generated scalar
    and row labels, recent or uniform graph neighborhoods with node fields, and columnar
    ``output_format="model"`` batches. What it doesn't support yet is listed in
    `DiskGraphEngine.unsupported`; each entry is refused with its code and a next
    step, before any data is read.

    Configure storage once with ``kumo.settings.configure(scratch_dir=...)``.
    Each engine keeps the root configured at its construction. Kumo allocates
    build IDs and paths internally. Reuse this engine with its dataset, or
    consume a completed snapshot with ``from_snapshot(snapshot)``.
    Fresh dataset engines ingest independently, even for identical data. Base
    indexes and derived caches persist after task cleanup; no automatic garbage
    collection removes unused builds.

    Kumo populates ``index`` with the resolved ``Path`` of the base; for a fresh
    dataset engine, that directory may not exist until ``prepare()`` builds it.
    ``index_build_id`` is the physical build identity as a ``str``, allocated
    internally for a dataset engine or read from its snapshot. These attributes
    describe the engine's storage; they are not constructor selectors.

    :param num_threads: native sampling threads.
    :param random_seed: seed for native uniform-neighbor sampling and candidate draws.
        Defaults to zero.
        ``None`` uses fresh randomness. A fixed seed repeats selections for the
        same index and sampling plan across epochs. This is independent of the
        seed used by ``Task.batches`` for anchor shuffling. Rebuilding an index
        can change selections because native sampling uses physical node IDs.
    :param num_shards: index shards.
    :param encoder_cutoffs: ``encoder_cutoff`` values whose column statistics an ingest computes.
    """

    name = "diskgraph"
    #: What this engine doesn't support yet, keyed by issue code (read-only).
    unsupported: Mapping[str, Unsupported] = DISKGRAPH_UNSUPPORTED

    def __init__(
        self,
        *,
        num_threads: int | None = None,
        random_seed: int | None = 0,
        num_shards: int = 1,
        encoder_cutoffs: Sequence[str | int | dt.datetime | dt.date | None] = (),
        lower_edge_tables: bool = True,
    ):
        self._initialize(
            managed_paths(),
            num_threads=num_threads,
            random_seed=random_seed,
            num_shards=num_shards,
            encoder_cutoffs=encoder_cutoffs,
            lower_edge_tables=lower_edge_tables,
        )

    def _initialize(
        self,
        paths: _ManagedIndexPaths | None,
        *,
        num_threads: int | None = None,
        random_seed: int | None = 0,
        num_shards: int = 1,
        encoder_cutoffs: Sequence[str | int | dt.datetime | dt.date | None] = (),
        lower_edge_tables: bool = True,
        binding: IndexBinding | None = None,
        remote_snapshot: _RemoteSnapshot | None = None,
    ) -> None:
        if isinstance(encoder_cutoffs, str):
            raise TypeError("encoder_cutoffs is a list of cutoffs; wrap a single one in a list")
        self._paths = paths
        self._remote_snapshot = remote_snapshot
        if remote_snapshot is not None:
            self.index = Path(remote_snapshot.index_path)
            self.index_build_id = self.index.name
        else:
            assert paths is not None
            self.index = paths.index_dir if binding is None else Path(binding.artifact.path)
            self.index_build_id = paths.index_build_id
        self._binding = binding
        self.num_threads = num_threads
        if random_seed is not None and (
            type(random_seed) is not int or not 0 <= random_seed < 2**64
        ):
            raise ValueError("random_seed must be None or an unsigned 64-bit integer")
        self.random_seed = random_seed
        self.num_shards = num_shards
        self.encoder_cutoffs = tuple(
            dict.fromkeys(cutoff_nanos(value) for value in encoder_cutoffs)
        )
        self.lower_edge_tables = bool(lower_edge_tables)

    def eligible_edge_tables(self, contract: DataLoaderSpec) -> frozenset[str]:
        """Pure link tables in ``contract`` eligible for 1-step native edge-table lowering."""
        if not self.lower_edge_tables:
            return frozenset()
        return _walked_edge_tables(contract) - _incompatible_edge_tables(contract)

    def edge_table_options(self, contract: DataLoaderSpec) -> dict[str, Any]:
        return {
            "edge_tables": self.eligible_edge_tables(contract),
            "forbidden_edge_tables": _incompatible_edge_tables(contract),
        }

    @property
    def has_existing_index(self) -> bool:
        """Whether this engine binds an existing snapshot (locally or on remote feeders)."""
        return self._binding is not None or self._remote_snapshot is not None

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Any,
        *,
        num_threads: int | None = None,
        random_seed: int | None = 0,
        remote: bool | None = None,
    ) -> DiskGraphEngine:
        """Attach to an existing same-root Kumo snapshot by physical build identity.

        The original base stays in place. Tasks and caches use sibling managed paths
        under kumo.settings.scratch_dir(); no public work/output directories are needed.
        Cross-root imports and snapshots without a build ID are refused.
        Under a disaggregated ``Runtime`` (or ``remote=True``), snapshot metadata is
        resolved on the owner feeder at ``prepare()`` so trainer ranks need no local
        DiskGraph index files.
        ``random_seed`` controls native uniform-neighbor sampling and candidate draws, as on the
        dataset constructor: zero by default, or ``None`` for fresh randomness.
        """
        from kumo.pytorch.runtime.runtime import current_runtime

        use_remote = (not current_runtime().is_local) if remote is None else remote
        if use_remote:
            result = cls.__new__(cls)
            result._initialize(
                None,
                num_threads=num_threads,
                random_seed=random_seed,
                remote_snapshot=_RemoteSnapshot(
                    str(Path(snapshot.index_path)),
                    getattr(snapshot, "id", None),
                ),
            )
            return result
        base = Path(snapshot.index_path).resolve()
        root = managed_root()
        if not base.is_relative_to(root):
            raise ValueError(
                "snapshot must belong to the configured Kumo root; cross-root import is unsupported"
            )
        binding = open_index(base, snapshot_id=snapshot.id)
        result = cls.__new__(cls)
        result._initialize(
            managed_paths(binding.identity, root=root),
            num_threads=num_threads,
            random_seed=random_seed,
            binding=binding,
        )
        verify_managed_roots(result._paths, base)
        return result

    @property
    def schema(self) -> DataSchema:
        """Resolved stored schema for a from_snapshot engine."""
        if self._binding is None:
            raise AttributeError("schema is available on from_snapshot engines")
        return self._binding.schema

    def _resolve_index_schema(self, schema: DataSchema) -> DataSchema:
        if self._binding is None:
            raise ValueError("dataset is required unless the engine binds an existing index")
        return self._binding.resolve(schema)[0]

    def _check_binding(self, dataset: Dataset | None, schema: DataSchema):
        if self.has_existing_index and dataset is not None:
            return (
                ValidationIssue(
                    "dataset",
                    "an existing-index engine does not accept Dataset",
                    "omit dataset; the index supplies the table binding",
                ),
            )
        if dataset is None:
            if self._remote_snapshot is not None and self._binding is None:
                return (
                    ValidationIssue(
                        "schema",
                        "remote snapshot metadata is resolved by prepare() on the owner feeder",
                    ),
                )
            try:
                self._resolve_index_schema(schema)
            except ValueError as error:
                return (ValidationIssue("schema", str(error)),)
        return ()

    def check_contract(self, contract: DataLoaderSpec) -> tuple[ValidationIssue, ...]:
        """Refuse the entries of `unsupported` the contract uses, before any data is read."""
        issues = _sample_refusals(contract.sample)
        issues.extend(_token_budget_aliases(contract))
        tables = {table.name: table for table in contract.schema.tables}
        relations = {relation.name: relation for relation in contract.schema.relations}
        for index, relation in enumerate(contract.schema.relations):
            if (relation.left_key == tables[relation.left_table].primary_key) == (
                relation.right_key == tables[relation.right_table].primary_key
            ):
                issues.append(
                    _refusal(
                        "DG-RELATION-KEYS",
                        f"schema.relations[{index}]",
                        f"DiskGraph relation {relation.name!r} needs exactly one primary-key side",
                    )
                )

        samples = [(contract.sample, "sample")]
        for name, candidates in contract.sample.candidate_sets.items():
            sample_path = f"sample.candidate_sets.{name}"
            sample = candidates.sample_spec()
            issues.extend(_sample_refusals(sample, sample_path))
            samples.append((sample, sample_path))
        for sample, sample_path in samples:
            issues.extend(
                self._check_sample_paths(sample, sample_path, contract.schema, tables, relations)
            )
        if self._binding is not None and (
            conflict := sorted(self._binding.edge_tables & _incompatible_edge_tables(contract))
        ):
            issues.append(
                ValidationIssue(
                    "schema",
                    f"snapshot lowered edge table(s) {conflict} required as node table(s) "
                    "by this contract",
                )
            )
        return tuple(issues)

    @staticmethod
    def _check_sample_paths(sample, sample_path, schema, tables, relations):
        issues = []

        def check_rows(rows: Rows, path: str, root: str = sample.entity.table) -> None:
            current = root
            for index, relation_name in enumerate(rows.path):
                relation = relations.get(relation_name)
                if relation is None:
                    break  # General contract validation reports unknown relations.
                if current == relation.left_table:
                    destination = relation.right_table
                elif current == relation.right_table:
                    destination = relation.left_table
                else:
                    break  # General contract validation reports disconnected paths.
                if index < len(rows.path) - 1 and table_clock(tables[destination]) is not None:
                    issues.append(
                        _refusal(
                            "DG-TIMED-INTERMEDIATE",
                            f"{path}.path[{index}]",
                            f"DiskGraph cannot time-filter intermediate table {destination!r}",
                        )
                    )
                current = destination

        def check_source(source: Rows | GroupBy, path: str, root: str) -> None:
            if isinstance(source, Rows):
                check_rows(source, path, root)
            else:
                check_source(source.source, f"{path}.source", root)

        def check_reduction(reduction: Any, path: str, columns: Mapping[str, DType]) -> None:
            source = columns.get(reduction.column) if reduction.column is not None else None
            if source is not None and source.name in {"decimal128", "decimal256", "bytes"}:
                message = (
                    f"DiskGraph does not support {source.name} operands "
                    f"in {reduction.operation} reductions"
                )
                issues.append(_refusal("DG-REDUCTION-OPERAND", path, message))

        def check_aggregate(value: Aggregate, path: str, root: str = sample.entity.table) -> None:
            check_source(value.source, f"{path}.source", root)
            try:
                columns = source_column_types(schema, root, value.source)
            except (KeyError, ValueError, StopIteration):
                return
            check_reduction(value, path, columns)
            source = value.source
            location = f"{path}.source"
            while isinstance(source, GroupBy):
                columns = source_column_types(schema, root, source.source)
                for name, reduction in source.values.items():
                    check_reduction(reduction, f"{location}.values.{name}", columns)
                source = source.source
                location += ".source"

        for table, values, scope in _value_scopes(sample, sample_path):
            for name, value in values.items():
                if isinstance(value, (Aggregate, Compare)):
                    check_aggregate(
                        value.left if isinstance(value, Compare) else value,
                        f"{scope}.{name}",
                        table,
                    )
        for name, event in sample.events.items():
            check_rows(event.rows, f"{sample_path}.events.{name}.rows")
        for name, candidates in sample.candidate_sets.items():
            if isinstance(candidates.draw, DrawRows):
                check_rows(candidates.draw.rows, f"{sample_path}.candidate_sets.{name}.draw.rows")
        for name, target in sample.targets.items():
            if isinstance(target, (Aggregate, Compare)):
                check_aggregate(
                    target.left if isinstance(target, Compare) else target,
                    f"{sample_path}.targets.{name}",
                )
            elif isinstance(target, RowTarget):
                check_rows(target.rows, f"{sample_path}.targets.{name}.rows")

        for name, neighborhood in sample.neighborhoods.items():
            for layer_index, layer in enumerate(neighborhood.layers):
                for sample_index, traversal in enumerate(layer.samples):
                    if isinstance(traversal, WalkSample):
                        continue
                    relation = relations.get(traversal.relation)
                    if relation is None:
                        continue
                    destination = (
                        relation.right_table
                        if traversal.direction == "forward"
                        else relation.left_table
                    )
                    clock = table_clock(tables[destination])
                    path = (
                        f"{sample_path}.neighborhoods.{name}.layers[{layer_index}]"
                        f".samples[{sample_index}]"
                    )
                    if traversal.time_column is not None and traversal.time_column != clock:
                        issues.append(
                            _refusal(
                                "DG-GRAPH-CLOCK-OVERRIDE",
                                path + ".time_column",
                                "DiskGraph cannot override the destination table clock",
                            )
                        )
        return tuple(issues)

    @staticmethod
    def check_sources(sources: Mapping[str, TableSource], path: str) -> tuple[ValidationIssue, ...]:
        """Refuse unsupported Parquet locations and source kinds before reading data.

        ``sources`` maps table names to their sources; an empty name means the
        source at ``path`` itself, such as an anchor table's.
        """
        unreadable = sorted({source.kind for source in sources.values()} - {"parquet"})
        issues = []
        if unreadable:
            message = f"engine 'diskgraph' does not read {unreadable} sources"
            issues.append(_refusal("DG-SOURCE-KIND", path, message))
        for name, source in sources.items():
            if (
                isinstance(source, Parquet)
                and "://" in source.path
                and not source.path.startswith("s3://")
            ):
                issues.append(
                    _refusal(
                        "DG-REMOTE-PARQUET",
                        f"{path}.{name}.path" if name else f"{path}.path",
                        "Parquet sources require a local path or s3:// URI",
                    )
                )
        return tuple(issues)

    @staticmethod
    def check_anchors(table: AnchorTable) -> tuple[ValidationIssue, ...]:
        """Issues with a Parquet anchor table's binding, without reading its rows."""
        return check_parquet_anchors(table)

    def open(
        self,
        dataset: Dataset | None,
        schema: DataSchema,
        *,
        column_stats: Sequence[StatRequest] = (),
        edge_tables: Collection[str] = (),
        forbidden_edge_tables: Collection[str] = (),
    ) -> SampleSource:
        if self._remote_snapshot is not None and self._binding is None:
            raise ValueError(
                "a remote snapshot engine has no local index; prepare it under a feeder Runtime"
            )
        assert self._paths is not None
        verify_managed_roots(self._paths, self.index)
        if self._binding is not None:
            if dataset is not None:
                raise ValueError("an existing-index engine does not accept Dataset")
            self._binding.validate_files()
            schema, artifact = self._binding.resolve(
                schema,
                forbidden_edge_tables=forbidden_edge_tables,
            )
            return DiskGraphSource(
                artifact,
                schema,
                num_threads=self.num_threads,
                paths=self._paths,
                identity=self._binding.identity,
                random_seed=self.random_seed,
            )
        if dataset is None:
            raise ValueError("dataset is required for source ingestion")
        ingests = bool(column_stats and self.encoder_cutoffs) and not self.index.exists()
        artifact = ensure_diskgraph_index(
            schema,
            dataset,
            self.index,
            num_shards=self.num_shards,
            num_threads=self.num_threads,
            column_stats=(column_stats, self.encoder_cutoffs) if ingests else None,
            index_build_id=self.index_build_id,
            edge_tables=edge_tables,
            forbidden_edge_tables=forbidden_edge_tables,
        )
        return DiskGraphSource(
            artifact,
            schema,
            num_threads=self.num_threads,
            paths=self._paths,
            identity=self.index_build_id,
            random_seed=self.random_seed,
        )

    def materialize_anchors(self, table: AnchorTable) -> AnchorTask:
        # anchors are read from Parquet independently of the graph index: an anchor
        # table is per task, the index is per dataset
        return ParquetAnchors(table)


class DiskGraphSource:
    """Adapt direct DiskGraph graph/temporal results to kumo-pytorch's source contract."""

    def __init__(
        self,
        artifact: _DiskGraphIndex,
        schema: DataSchema,
        *,
        num_threads: int | None,
        paths: _ManagedIndexPaths,
        identity: str | None = None,
        random_seed: int | None = 0,
    ) -> None:
        try:
            import diskgraph
        except ImportError as error:  # pragma: no cover - optional installation
            raise ImportError(
                "DiskGraphEngine requires the optional 'diskgraph' package"
            ) from error
        try:
            import pyarrow as pa
            import pyarrow.compute as pc
        except ImportError as error:  # pragma: no cover - installed with DiskGraph
            raise ImportError("DiskGraphEngine requires pyarrow") from error

        self.schema = schema
        self._index_path = artifact.path
        self.artifact_identity = identity
        self._paths = paths
        self._column_cache = ColumnCache(artifact.path, paths.cache_dir)
        self._cache_root = self._column_cache.root
        metadata = json.loads(Path(artifact.path, "index_metadata.json").read_text())
        from kumo.pytorch.engines.graph_projection import contiguous_node_counts

        self._contiguous_node_counts = contiguous_node_counts(metadata)
        self._node_tables = frozenset(node["name"] for node in metadata.get("node_types", ()))
        self._clock = metadata.get("timestamp_unit", "seconds")
        self._num_threads = num_threads
        self._random_seed = random_seed
        self._tables = {table.name: table for table in schema.tables}
        self._relations = {relation.name: relation for relation in schema.relations}
        self._relation_mapping = artifact.manifest["relation_mapping"]
        self._ingested_foreign_keys = (
            artifact.manifest.get("artifact_kind") == "diskgraph_base_index"
        )
        self._diskgraph = diskgraph
        self.pack_token_stream = diskgraph.pack_token_stream
        self.merge_event_streams = getattr(diskgraph, "merge_event_streams", None)
        self._pa = pa
        self._pc = pc
        self._bind_sampler(
            diskgraph.SamplerEngine(
                artifact.path,
                random_seed=random_seed,
                num_threads=num_threads,
            )
        )
        self._last_temporal_profile: Mapping[str, Any] | None = None
        self._last_length_profile: Mapping[str, Any] | None = None
        self._last_candidate_draw_profile: Mapping[str, int] | None = None
        self._last_graph_profile: Mapping[str, Any] | None = None

    def new_task_directory(self, task_id: str | None = None):
        verify_managed_roots(self._paths, self._index_path)
        return TaskDirectory(self._paths, task_id)

    @property
    def _sampler(self):
        # A closed task releases its extension before Windows removes its files.
        # Reopen the base context only if a later preparation call needs it.
        if self._sampler_context is None:
            self._bind_sampler(
                self._diskgraph.SamplerEngine(
                    self._index_path,
                    random_seed=self._random_seed,
                    num_threads=self._num_threads,
                )
            )
        return self._sampler_context

    @_sampler.setter
    def _sampler(self, sampler):
        self._sampler_context = sampler

    def _release_sampler(self, sampler):
        if self._sampler_context is sampler:
            self._sampler_context = None
        reference = getattr(self, "_materialized_reference", None)
        if reference is not None:
            reference.source._release_sampler(sampler)

    def _bind_sampler(self, sampler):
        """Keep source decoding aligned with the reader used by native batches."""
        self._sampler = sampler
        mapping = json.loads(sampler.get_type_mapping())
        self._node_types = tuple(mapping["node_types"])
        self._relations_by_id = tuple(mapping["edge_relations"])
        # Materialized-value sources are task views of the plan's source.
        # Their reference fallback must share this context too.
        reference = getattr(self, "_materialized_reference", None)
        if reference is not None:
            reference.source._bind_sampler(sampler)

    @property
    def _tick_nanos(self):
        from diskgraph import convert_ticks

        return convert_ticks(1, self._clock, "nanoseconds")

    def _cutoff(self, value):
        import datetime as dt

        from diskgraph import convert_ticks

        if value is None:
            return 0  # Clockless contracts have no anchor timestamp.
        if isinstance(value, dt.date) and not isinstance(value, dt.datetime):
            value = dt.datetime.combine(value, dt.time(), tzinfo=dt.UTC)
        if isinstance(value, dt.datetime) or isinstance(value, self._pa.TimestampScalar):
            # An explicit ns type retains pandas Timestamp's sub-microsecond part.
            scalar = (
                self._pa.scalar(
                    value,
                    type=self._pa.timestamp(
                        "ns" if getattr(value, "nanosecond", 0) else "us", tz="UTC"
                    ),
                )
                if isinstance(value, dt.datetime)
                else value
            )
            raw, unit = scalar.value, scalar.type.unit
        else:
            # Untyped anchor integers retain the original epoch-seconds contract.
            raw, unit = int(value), "seconds"
        ticks = convert_ticks(raw, unit, self._clock, rounding="floor")
        if ticks in (-(2**63), 2**63 - 1):
            # The native converter saturates; use the checked array path at its
            # limits to distinguish a valid endpoint from conversion overflow.
            arrow_unit = "s" if unit == "seconds" else unit
            return self._cutoff_array(
                self._pa.array([raw], type=self._pa.timestamp(arrow_unit, tz="UTC"))
            )[0].as_py()
        return ticks

    def _cutoff_array(self, values):
        """Convert an Arrow anchor batch without reconstructing scalar requests."""
        unit = {
            "seconds": "s",
            "milliseconds": "ms",
            "microseconds": "us",
            "nanoseconds": "ns",
        }.get(self._clock)
        if self._pa.types.is_integer(values.type):
            values = self._pc.cast(self._pc.cast(values, self._pa.int64()), self._pa.timestamp("s"))
        values = self._pc.floor_temporal(_strip_utc_timezone(values), unit=self._clock[:-1])
        if unit is not None:
            aligned = self._pc.cast(values, self._pa.timestamp(unit, tz="UTC"), safe=True)
            return self._pc.cast(aligned, self._pa.int64())
        seconds = self._pc.cast(
            self._pc.cast(values, self._pa.timestamp("s", tz="UTC"), safe=False), self._pa.int64()
        )
        return self._pc.divide_checked(seconds, self._tick_nanos // 1000000000)

    def _clock_array(self, values):
        unit = {
            "seconds": "s",
            "milliseconds": "ms",
            "microseconds": "us",
            "nanoseconds": "ns",
        }.get(self._clock)
        if unit is not None:
            return self._pc.cast(values, self._pa.timestamp(unit, tz="UTC"))
        return self._pc.cast(
            self._pc.multiply_checked(values, self._tick_nanos // 1000000000),
            self._pa.timestamp("s", tz="UTC"),
        )

    def _aggregate_plan(self, spec, program):
        plan = {
            "entity": {
                "table": spec.entity.table,
                "column": self._tables[spec.entity.table].primary_key,
            },
            "temporal": None,
            "prediction_type": "node",
            "stages": [
                {
                    "ops": [
                        {
                            "row_aggregate": {
                                "rows": next(
                                    f for f in program["frames"] if f["name"] == aggregate["frame"]
                                ),
                                "reduction": aggregate,
                            }
                        }
                        for aggregate in program["aggregates"]
                    ],
                    "filter": None,
                }
            ],
        }
        return plan

    def _query_values(
        self,
        spec,
        roots,
        cutoffs,
        program,
        *,
        output_format="inspectable",
        processing_chunk_size=None,
    ):
        aggregate_query = self._sampler.query_aggregate_plan
        if not program["sequences"]:
            # Both frontends lower to DiskGraphTTPlan. The explicit-anchor
            # fragment leaves entity enumeration, TT split assignment and
            # prediction-output policy to their existing PQL callers.
            plan = self._aggregate_plan(spec, program)
            return aggregate_query(
                {spec.entity.table: roots},
                {spec.entity.table: cutoffs},
                json.dumps(plan),
                output_format=output_format,
                **(
                    {}
                    if processing_chunk_size is None
                    else {"anchor_batch_size": processing_chunk_size}
                ),
            )
        # Mixed explicit-request inspection/fitting retains frame reuse. This
        # calls the same TT row/reduction kernel, not a second scalar backend.
        # Cached production batches omit these scalar consumers entirely.
        return self._sampler.query_temporal(
            {spec.entity.table: roots},
            {spec.entity.table: cutoffs},
            json.dumps(program),
            output_format=output_format,
        )

    def materialize_anchors(
        self, table: AnchorTable, sample: SampleSpec, *, directory=None
    ) -> AnchorTask:
        """Bind GNN and sequence anchors to the same native seed-table runtime."""
        from kumo.pytorch.engines.native_anchors import NativeAnchors

        return NativeAnchors(self, sample, table, directory=directory)

    def materialize_scalar_batches(self, sample, anchors, batch_size, *, objects):
        """Scan native TT batches and evaluate scalar arrays without SampleRequests."""
        from kumo.pytorch.engines.parquet_anchors import (
            _anchor_key_array,
            _entity_ids,
            _physical,
            _read_anchor_batches,
        )

        physical = _physical(anchors, objects=objects)
        compiled = _TemporalPlanCompiler(self).compile(sample)
        prepared = self._sampler.prepare_aggregate_plan(
            sample.entity.table, json.dumps(self._aggregate_plan(sample, compiled.plan))
        )
        entity = self._tables[sample.entity.table]
        key_dtype = entity.columns[entity.primary_key]
        for item in objects:
            for batch in _read_anchor_batches(
                anchors,
                item,
                columns=sorted(set(physical.values())),
                batch_size=batch_size,
                local_reader=self._diskgraph.read_custom_tt_parquet_batches,
            ):
                started = time.perf_counter_ns()
                columns = {name: batch.column(column) for name, column in physical.items()}
                columns[anchors.entity_id] = _entity_ids(
                    columns[anchors.entity_id], key_dtype, item["path"]
                )
                keys = _anchor_key_array(columns[anchors.entity_id], key_dtype)
                roots = self._sampler.lookup_node_ids(sample.entity.table, keys)
                if any(root is None for root in roots):
                    raise ValueError("anchor table contains an unknown graph entity")
                if anchors.as_of_time is None:
                    cutoffs = self._pa.repeat(self._pa.scalar(0, self._pa.int64()), batch.num_rows)
                else:
                    raw = columns[anchors.as_of_time]
                    if raw.null_count:
                        raise ValueError("anchor prediction times cannot be NULL")
                    cutoffs = self._cutoff_array(raw)
                direct = self._direct_entity_arrays(sample, roots)
                result = prepared.execute(
                    roots,
                    cutoffs.to_pylist(),
                    anchor_batch_size=batch_size,
                    output_format="model",
                )
                aggregates = {v["name"]: v["values"] for v in result["aggregates"]}
                features = self._entity_arrays(sample, direct, aggregates)
                targets = {
                    name: self._comparison_array(target, aggregates[f"target:{name}"])
                    if isinstance(target, Compare)
                    else self._typed_array(aggregates[f"target:{name}"], target.dtype)
                    for name, target in sample.targets.items()
                }
                self._last_temporal_profile = {
                    "samples": batch.num_rows,
                    "output_format": "materialize",
                    "total_ns": time.perf_counter_ns() - started,
                    "native_stats": result["stats"],
                    "native_timings_ns": result["timings_ns"],
                }
                yield columns, features, targets, self._clock_array(cutoffs)

    def bind_materialized_values(self, values, contract):
        """Bind enriched seed columns on this task's source, retaining native batching."""
        import copy

        from kumo.pytorch.aggregate_materialization import _ModelValuesSource

        bound = copy.copy(self)
        bound._materialized_values = values
        # Explicit-request/reference assembly retains its established adapter;
        # native batches consume the typed seed columns directly.
        bound._materialized_reference = _ModelValuesSource(self, values, contract)
        return bound

    def _materialized_request_source(self, spec, requests):
        reference = self._materialized_reference
        # Explicit requests may use a task fitted on enriched anchors without
        # carrying any of those anchors' cached root values or generated labels.
        columns = {reference.values.features[name] for name in spec.entity_values}
        columns.update(
            reference.values.targets[name]
            for name in spec.targets
            if name in reference.values.targets
        )
        if columns and any(not columns.issubset(r.metadata) for r in requests):
            return reference.source
        return reference

    def string_lookup(self, keys):
        return self._diskgraph.StringLookup(keys).lookup

    def build(
        self,
        spec: SampleSpec,
        requests: Sequence[SampleRequest],
    ) -> list[BuiltSample]:
        if getattr(self, "_materialized_values", None) is not None:
            result = self._materialized_request_source(spec, requests).build(spec, requests)
            self._last_candidate_draw_profile = (
                self._materialized_reference.source.last_candidate_draw_profile
            )
            return result
        groups = self._request_candidates(spec, requests)
        roots = self._build_roots(spec, requests)
        if groups:
            return [
                dataclass_replace(root, candidates={name: rows[i] for name, rows in groups.items()})
                for i, root in enumerate(roots)
            ]
        return roots

    def _request_candidates(self, spec, requests):
        if not spec.candidate_sets and not any(r.candidates for r in requests):
            self._last_candidate_draw_profile = None
            return {}
        return self.build_candidates(
            spec,
            [r.candidates for r in requests],
            [r.as_of_time for r in requests],
            [r.metadata.get(PADDING_KEY, r.sample_id) for r in requests],
            [r.entity_id for r in requests],
        )

    def draw_candidate_ids(self, sample, roots, *, runtime=None):
        from kumo.pytorch.engines.candidate_draws import draw_candidate_ids

        return draw_candidate_ids(self, sample, roots, runtime=runtime)

    def build_candidates(
        self,
        spec,
        candidate_requests,
        as_of_times,
        sample_ids,
        entity_ids,
        *,
        cutoffs=None,
        graph_only=(),
        graph_ids=None,
        draw_runtime=None,
    ):
        """Resolve candidate IDs and build each occurrence at its parent's prediction time."""

        self._last_candidate_draw_profile = None
        drawn = {name for name, candidate in spec.candidate_sets.items() if candidate.draw}
        for requested in candidate_requests or ():
            unknown = requested.keys() - spec.candidate_sets.keys()
            if unknown:
                raise ValueError(f"unknown candidate set(s): {sorted(unknown)}")
            if overridden := requested.keys() & drawn:
                raise ValueError(
                    f"cannot supply IDs for engine-drawn candidate sets: {sorted(overridden)}"
                )
        if graph_ids and (overridden := graph_ids.keys() & drawn):
            raise ValueError(
                f"cannot supply IDs for engine-drawn candidate sets: {sorted(overridden)}"
            )
        selected = {}
        if drawn:
            ticks = map(self._cutoff, as_of_times) if cutoffs is None else cutoffs
            roots = [
                GraphRoot(owner, entity, tick)
                for owner, entity, tick in zip(sample_ids, entity_ids, ticks, strict=True)
            ]
            selected = self.draw_candidate_ids(spec, roots, runtime=draw_runtime)
        groups = {}
        for name, declaration in spec.candidate_sets.items():
            if name in graph_only and graph_ids is not None:
                if name in selected:
                    by_owner = tuple(selected[name])
                else:
                    by_owner = graph_ids.get(name, ((),) * len(sample_ids))
                    if any(len(set(group)) != len(group) for group in by_owner):
                        raise ValueError(f"candidate IDs must be unique within set {name!r}")
                groups[name] = CandidateGraphRoots(
                    name,
                    by_owner,
                    sample_ids,
                    cutoffs,
                )
                continue
            offsets = [0]
            requests = []
            for i, (sets, at, owner) in enumerate(
                zip(
                    candidate_requests or ({},) * len(sample_ids),
                    as_of_times,
                    sample_ids,
                    strict=True,
                )
            ):
                if name in selected:
                    entries = ((key, ()) for key in selected[name][i])
                else:
                    supplied = sets.get(name, ())
                    if len({entry.entity_id for entry in supplied}) != len(supplied):
                        raise ValueError(f"candidate IDs must be unique within set {name!r}")
                    entries = ((entry.entity_id, entry.targets) for entry in supplied)
                for pos, (key, targets) in enumerate(entries):
                    identity = f"{owner}:{name}:{pos}"
                    if name in graph_only:
                        if targets:
                            raise ValueError(f"unknown supplied target: {targets[0].name!r}")
                        requests.append(GraphRoot(identity, key, cutoffs[i]))
                    else:
                        requests.append(SampleRequest(identity, key, at, targets))
                offsets.append(len(requests))
            built = requests
            if requests and name not in graph_only:
                # Materialized columns belong to the parent, not its candidates.
                source = (
                    self._materialized_reference.source
                    if getattr(self, "_materialized_values", None) is not None
                    else self
                )
                built = source._build_roots(declaration.sample_spec(), requests)
            groups[name] = tuple(tuple(built[a:b]) for a, b in zip(offsets, offsets[1:]))
        return groups

    def _build_roots(self, spec, requests):
        self._validate_sample(spec)
        requests = tuple(
            dataclass_replace(request, targets=_normalize_supplied_targets(spec, request.targets))
            for request in requests
        )
        self._validate_root_availability(spec, requests)
        if not spec.entity_values and not spec.events and not spec.targets:
            self._last_temporal_profile = None
            return [self._empty_sample(spec, request) for request in requests]

        total_started = time.perf_counter_ns()
        lookup_started = time.perf_counter_ns()
        root_ids = self._root_ids(spec.entity.table, requests)
        lookup_ns = time.perf_counter_ns() - lookup_started
        cutoffs = [self._cutoff(request.as_of_time) for request in requests]

        feature_started = time.perf_counter_ns()
        direct_values = self._direct_entity_arrays(spec, root_ids)
        feature_ns = time.perf_counter_ns() - feature_started

        if not self._needs_temporal_query(spec):
            built = self._direct_samples(spec, requests, cutoffs, direct_values)
            self._last_temporal_profile = {
                "samples": len(requests),
                "output_format": "inspectable",
                "root_lookup_ns": lookup_ns,
                "root_feature_fetch_ns": feature_ns,
                "plan_compile_ns": 0,
                "native_call_ns": 0,
                "python_adaptation_ns": 0,
                "total_ns": time.perf_counter_ns() - total_started,
                "native_timings_ns": {},
                "native_stats": {},
            }
            return built

        compile_started = time.perf_counter_ns()
        compiled = _TemporalPlanCompiler(self).compile(spec)
        compile_ns = time.perf_counter_ns() - compile_started
        native_started = time.perf_counter_ns()
        result = self._query_values(
            spec,
            root_ids,
            cutoffs,
            compiled.plan,
        )
        native_call_ns = time.perf_counter_ns() - native_started

        adapt_started = time.perf_counter_ns()
        built = self._adapt_temporal_result(
            spec,
            requests,
            cutoffs,
            compiled,
            result,
            direct_values,
        )
        adaptation_ns = time.perf_counter_ns() - adapt_started
        self._last_temporal_profile = {
            "samples": len(requests),
            "output_format": "inspectable",
            "root_lookup_ns": lookup_ns,
            "root_feature_fetch_ns": feature_ns,
            "plan_compile_ns": compile_ns,
            "native_call_ns": native_call_ns,
            "python_adaptation_ns": adaptation_ns,
            "total_ns": time.perf_counter_ns() - total_started,
            "native_timings_ns": dict(result["timings_ns"]),
            "native_stats": dict(result["stats"]),
        }
        return built

    def build_model(
        self,
        spec: SampleSpec,
        requests: Sequence[SampleRequest],
    ) -> ModelSourceBatch:
        return self.build_model_ordered(spec, requests)

    def build_model_ordered(
        self,
        spec: SampleSpec,
        requests: Sequence[SampleRequest],
        *,
        event_orders: Mapping[str, Sequence[str]] | None = None,
    ) -> ModelSourceBatch:
        """Keep temporal values in Arrow buffers for direct model assembly."""

        if getattr(self, "_materialized_values", None) is not None:
            result = self._materialized_request_source(spec, requests).build_model_ordered(
                spec, requests, event_orders=event_orders
            )
            self._last_candidate_draw_profile = (
                self._materialized_reference.source.last_candidate_draw_profile
            )
            return result
        groups = self._request_candidates(spec, requests)
        roots = self._build_model_roots(spec, requests, event_orders)
        return dataclass_replace(roots, candidates=groups) if groups else roots

    def _build_model_roots(self, spec, requests, event_orders):
        self._validate_sample(spec)
        requests = tuple(
            dataclass_replace(request, targets=_normalize_supplied_targets(spec, request.targets))
            for request in requests
        )
        self._validate_root_availability(spec, requests)
        if not spec.entity_values and not spec.events and not spec.targets:
            self._last_temporal_profile = None
            request_targets: dict[str, list[Any]] = {}
            for anchor, request in enumerate(requests):
                for target in request.targets:
                    request_targets.setdefault(target.name, [None] * len(requests))[anchor] = (
                        target.value
                    )
            return ModelSourceBatch(
                sample_ids=tuple(request.sample_id for request in requests),
                entity_ids=tuple(request.entity_id for request in requests),
                evaluation_times=tuple(self._cutoff(request.as_of_time) for request in requests),
                timestamp_unit=self._clock,
                entity_type=spec.entity.entity_type,
                entity_values={},
                events={},
                targets=request_targets,
                row_targets={},
                splits=tuple(request.split for request in requests),
                request_metadata=tuple(
                    {"split": request.split, **request.metadata} for request in requests
                ),
            )
        total_started = time.perf_counter_ns()
        lookup_started = time.perf_counter_ns()
        root_ids = self._root_ids(spec.entity.table, requests)
        lookup_ns = time.perf_counter_ns() - lookup_started
        cutoffs = [self._cutoff(request.as_of_time) for request in requests]

        feature_started = time.perf_counter_ns()
        direct_values = self._direct_entity_arrays(spec, root_ids)
        feature_ns = time.perf_counter_ns() - feature_started

        if not self._needs_temporal_query(spec):
            built = self._direct_model_batch(spec, requests, cutoffs, direct_values)
            self._last_temporal_profile = {
                "samples": len(requests),
                "output_format": "model",
                "root_lookup_ns": lookup_ns,
                "root_feature_fetch_ns": feature_ns,
                "plan_compile_ns": 0,
                "native_call_ns": 0,
                "model_adaptation_ns": 0,
                "total_ns": time.perf_counter_ns() - total_started,
                "native_timings_ns": {},
                "native_stats": {},
            }
            return built

        compile_started = time.perf_counter_ns()
        compiled = _TemporalPlanCompiler(self).compile(
            spec, event_orders=event_orders or {name: ("ascending",) for name in spec.events}
        )
        compile_ns = time.perf_counter_ns() - compile_started
        native_started = time.perf_counter_ns()
        result = self._query_values(
            spec,
            root_ids,
            cutoffs,
            compiled.plan,
            output_format="model",
        )
        native_call_ns = time.perf_counter_ns() - native_started

        adapt_started = time.perf_counter_ns()
        built = self._adapt_model_result(
            spec,
            requests,
            cutoffs,
            compiled,
            result,
            direct_values,
        )
        adaptation_ns = time.perf_counter_ns() - adapt_started
        self._last_temporal_profile = {
            "samples": len(requests),
            "output_format": "model",
            "root_lookup_ns": lookup_ns,
            "root_feature_fetch_ns": feature_ns,
            "plan_compile_ns": compile_ns,
            "native_call_ns": native_call_ns,
            "model_adaptation_ns": adaptation_ns,
            "total_ns": time.perf_counter_ns() - total_started,
            "native_timings_ns": dict(result["timings_ns"]),
            "native_stats": dict(result["stats"]),
        }
        return built

    def model_lengths(
        self,
        spec: SampleSpec,
        input_spec: Any,
        requests: Sequence[SampleRequest],
    ) -> list[int]:
        """Measure exact model lengths without decoding event row values."""

        if not isinstance(input_spec, Input):
            raise ValueError("typed length planning requires a modern Input")
        if isinstance(input_spec.source, EntitySource):
            width = len(input_spec.representation.fields)
            return [width] * len(requests)
        if not isinstance(input_spec.source, EventSource):
            raise ValueError("typed length planning currently supports entity/event inputs")
        if input_spec.source.collection != "history":
            raise ValueError("typed length planning requires historical events")
        self._validate_sample(spec)
        selected_events = {
            name: dataclass_replace(
                spec.events[name],
                fields={"__length__": Constant(value=0.0, dtype=DType("float64"))},
            )
            for name in input_spec.source.events
        }
        length_spec = dataclass_replace(
            spec,
            entity_values={},
            events=selected_events,
            targets={},
        )
        started = time.perf_counter_ns()
        lookup_ns = 0
        native_ns = 0
        native_timings = defaultdict(int)
        native_stats = defaultdict(int)
        measured: list[int] = []
        chunk_size = 4096
        for start in range(0, len(requests), chunk_size):
            chunk = requests[start : start + chunk_size]
            lookup_started = time.perf_counter_ns()
            root_ids = self._root_ids(spec.entity.table, chunk)
            lookup_ns += time.perf_counter_ns() - lookup_started
            cutoffs = [self._cutoff(request.as_of_time) for request in chunk]
            compiled = _TemporalPlanCompiler(self).compile(length_spec)
            native_started = time.perf_counter_ns()
            result = self._sampler.query_temporal_lengths(
                {spec.entity.table: root_ids},
                {spec.entity.table: cutoffs},
                json.dumps(compiled.plan),
            )
            native_ns += time.perf_counter_ns() - native_started
            for name, value in result["timings_ns"].items():
                native_timings[name] += int(value)
            for name, value in result["stats"].items():
                native_stats[name] += int(value)
            counts = [0] * len(chunk)
            for sequence in result["sequences"]:
                lengths = sequence["lengths"].to_numpy(zero_copy_only=False)
                counts = [
                    total + int(length)
                    for total, length in zip(
                        counts,
                        lengths,
                        strict=True,
                    )
                ]
            if input_spec.source.max_events is not None:
                counts = [min(value, input_spec.source.max_events) for value in counts]
            measured.extend(counts)
        self._last_length_profile = {
            "samples": len(requests),
            "root_lookup_ns": lookup_ns,
            "native_call_ns": native_ns,
            "total_ns": time.perf_counter_ns() - started,
            "native_timings_ns": dict(native_timings),
            "native_stats": dict(native_stats),
        }
        return measured

    @property
    def last_temporal_profile(self) -> Mapping[str, Any] | None:
        """Timing and row counters for the most recent temporal build call."""

        return self._last_temporal_profile

    @property
    def last_length_profile(self) -> Mapping[str, Any] | None:
        """Timing for the most recent typed batch-length planning pass."""

        return self._last_length_profile

    @property
    def last_candidate_draw_profile(self) -> Mapping[str, int] | None:
        """Selection time for the most recently built batch with engine-drawn candidates."""
        return self._last_candidate_draw_profile

    @property
    def last_graph_profile(self) -> Mapping[str, Any] | None:
        """Timing for the most recent graph sampling and feature assembly call."""

        return self._last_graph_profile

    def _needs_temporal_query(self, spec: SampleSpec) -> bool:
        bound = getattr(self, "_materialized_values", None)
        return bool(
            spec.events
            or any(
                not isinstance(value, ExternalTarget) and name not in getattr(bound, "targets", {})
                for name, value in spec.targets.items()
            )
            or any(
                isinstance(value, (Aggregate, Compare))
                and name not in getattr(bound, "features", {})
                for name, value in spec.entity_values.items()
            )
        )

    def _direct_entity_arrays(
        self,
        spec: SampleSpec,
        root_ids: Sequence[int],
    ) -> dict[str, Any]:
        direct = {
            name: value
            for name, value in spec.entity_values.items()
            if isinstance(value, (Field, Constant))
            and name not in getattr(getattr(self, "_materialized_values", None), "features", {})
        }
        columns = tuple(
            dict.fromkeys(value.column for value in direct.values() if isinstance(value, Field))
        )
        fetched = self._feature_arrays(spec.entity.table, root_ids, columns)
        result = {}
        for name, field in direct.items():
            if isinstance(field, Constant):
                values = self._pa.repeat(
                    self._pa.scalar(field.value, type=field.dtype.to_arrow()),
                    len(root_ids),
                )
            else:
                values = fetched[field.column]
            result[name] = self._typed_array(
                values, value_dtype(self.schema, spec.entity.table, field)
            )
            if isinstance(field, Field) and field.selection == "all":
                result[name] = self._occurrence_array(result[name])
        for name in _value_evaluation_order(spec.entity_values):
            field = spec.entity_values[name]
            if isinstance(field, Derived) and all(source in result for source in field.inputs):
                result[name] = self._derived_array(field, result, path=f"entity_values.{name}")
        return result

    def _direct_samples(
        self,
        spec: SampleSpec,
        requests: Sequence[SampleRequest],
        cutoffs: Sequence[int],
        direct_values: Mapping[str, Any],
    ) -> list[BuiltSample]:
        built = []
        for anchor, request in enumerate(requests):
            entity_values = self._entity_records(spec, direct_values, anchor)
            built.append(
                BuiltSample(
                    request.sample_id,
                    EntityHistory(
                        request.entity_id,
                        cutoffs[anchor],
                        EntityState(entity_values, ()),
                        (),
                        spec.entity.entity_type,
                    ),
                    request.targets,
                    metadata={"split": request.split, **request.metadata},
                )
            )
        return built

    def _direct_model_batch(
        self,
        spec: SampleSpec,
        requests: Sequence[SampleRequest],
        cutoffs: Sequence[int],
        direct_values: Mapping[str, Any],
    ) -> ModelSourceBatch:
        request_targets: dict[str, list[Any]] = {}
        for anchor, request in enumerate(requests):
            for target in request.targets:
                request_targets.setdefault(target.name, [None] * len(requests))[anchor] = (
                    target.value
                )
        return ModelSourceBatch(
            sample_ids=tuple(request.sample_id for request in requests),
            entity_ids=tuple(request.entity_id for request in requests),
            evaluation_times=tuple(cutoffs),
            timestamp_unit=self._clock,
            entity_type=spec.entity.entity_type,
            entity_values=dict(direct_values),
            events={},
            targets=request_targets,
            row_targets={},
            splits=tuple(request.split for request in requests),
            request_metadata=tuple(
                {"split": request.split, **request.metadata} for request in requests
            ),
        )

    def column_stats(self, requests: Sequence[StatRequest], cutoff: int | None) -> ColumnStats:
        if getattr(self, "_materialized_values", None) is not None:
            return self._materialized_reference.column_stats(requests, cutoff)
        ticks = (
            None
            if cutoff is None
            else self._diskgraph.convert_ticks(cutoff, "nanoseconds", self._clock, rounding="floor")
        )
        return read_column_stats(
            self._index_path,
            requests,
            ticks,
            self._clock,
            self._num_threads,
            cache_root=self._cache_root,
        )

    def column_text(self, encoder: TableColumnEncoder, cutoff: int | None) -> tuple[str, str]:
        ticks = (
            None
            if cutoff is None
            else self._diskgraph.convert_ticks(cutoff, "nanoseconds", self._clock, rounding="floor")
        )
        name = encoder.tokenizer_file(ticks, self._clock)
        path = self._column_cache.resolve(name)
        if path.is_file():
            try:
                document = json.loads(path.read_text())
                tokenizer = document["tokenizer"]
                intact = hashlib.sha256(tokenizer.encode()).hexdigest() == document["sha256"]
            except (AttributeError, KeyError, TypeError, ValueError):
                intact = False
            if not intact:
                raise ValueError(f"{path} is not a valid tokenizer file; delete it to retrain")
            return tokenizer, name
        tokenizer = self._diskgraph.train_tokenizer(
            self._index_path,
            encoder.columns,
            ticks,
            vocab_size=encoder.config.vocabulary_size,
            min_frequency=encoder.config.min_frequency,
            special_tokens=TEXT_SPECIAL_TOKENS,
            unk_token=TEXT_UNKNOWN,
            num_threads=self._num_threads,
        )
        document = {
            "columns": [list(item) for item in encoder.columns],
            "cutoff": {"value": ticks, "unit": self._clock},
            "tokenizer": tokenizer,
            "sha256": hashlib.sha256(tokenizer.encode()).hexdigest(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
        with open(temporary, "x") as file:
            file.write(json.dumps(document) + "\n")
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
        return tokenizer, name

    def token_lengths(
        self,
        table: str,
        columns: Sequence[LengthColumn],
        required: Sequence[str],
        cutoff: int | None,
    ) -> str:
        ticks = (
            None
            if cutoff is None
            else self._diskgraph.convert_ticks(cutoff, "nanoseconds", self._clock, rounding="floor")
        )
        name = token_lengths_file(table, columns, required, ticks, self._clock)
        path = self._column_cache.resolve(name)
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
            self._diskgraph.token_lengths(
                self._index_path,
                table,
                list(columns),
                str(temporary),
                required=list(required),
                num_threads=self._num_threads,
            )
            temporary.replace(path)
        return name

    def fit_graph_fields(
        self,
        sample: SampleSpec,
        spec: Any,
        roots: Sequence[Any],
    ) -> Mapping[tuple[str, str], tuple[Any, ...]]:
        if not spec.node_fields:
            return {}
        neighborhood, events, _physical_relations = self._sample_graph_events(
            sample,
            spec.source,
            roots,
        )
        global_ids: dict[str, list[int]] = defaultdict(list)
        owners: dict[str, list[int]] = defaultdict(list)
        ticks = [root.cutoff for root in roots] if neighborhood.node_values else None
        for event in events:
            if event["type"] == "node":
                table = self._node_types[event["type_id"]]
                global_ids[table].extend(self._column(event["batch"], "id_b"))
                if table in neighborhood.node_values:
                    owners[table].extend(self._column(event["batch"], "id_a"))
        values = {}
        for table, fields in spec.node_fields.items():
            fetched = self._graph_node_arrays(
                neighborhood,
                table,
                tuple(use.field for use in fields.fields),
                global_ids[table],
                owners[table],
                ticks,
            )
            for use in fields.fields:
                field = use.field
                values[(table, field)] = tuple(fetched[field].to_pylist())
        return values

    def sample_graph(
        self,
        sample: SampleSpec,
        spec: Any,
        state: Any,
        roots: Sequence[GraphRoot],
        seed: int,
        epoch: int,
    ) -> dict[str, Any]:
        if getattr(spec, "topology", "relations") == "sampled":
            if getattr(spec, "candidates", None) is not None:
                return self._candidate_graph(sample, spec, roots, tensor_state=state)
            raise ValueError(
                "sampled graph topology requires fixed-size native AnchorTable batches"
            )
        del seed, epoch
        if self._sampler is None:
            raise RuntimeError("DiskGraph source is closed")
        total_started = time.perf_counter_ns()
        sampling_started = time.perf_counter_ns()
        neighborhood, events, physical_relations = self._sample_graph_events(
            sample,
            spec.source,
            roots,
        )
        sampling_ns = time.perf_counter_ns() - sampling_started
        stages: dict[str, int] = {}
        output = self._graph_output(
            sample.entity.table,
            neighborhood,
            events,
            physical_relations,
            spec.node_fields,
            state,
            stages,
            root_ticks=[root.cutoff for root in roots] if neighborhood.node_values else None,
            deferred_projections=getattr(spec, "deferred_projections", None),
        )
        self._last_graph_profile = {
            "samples": len(roots),
            "sampling_ns": sampling_ns,
            **stages,
            "total_ns": time.perf_counter_ns() - total_started,
        }
        return output

    @staticmethod
    def _graph_runtime(source, runtime):
        if source == runtime.metadata.get("_anchor_neighborhood") or source not in runtime.graphs:
            return runtime
        graph = runtime.graphs[source]
        return dataclass_replace(
            runtime,
            graphs={"main": graph},
            raw_features={
                table: runtime.raw_features[f"{source}/{table}"]
                for table in graph.node_ids
                if f"{source}/{table}" in runtime.raw_features
            },
        )

    def sample_graph_batch(self, sample, spec, state, runtime):
        """Consume already sampled topology/features without rebuilding requests."""
        if spec.topology == "sampled":
            graph = self.columnar_graph_batch(sample, spec, runtime)
            return self._sampled_graph_output(graph, state)
        selected = self._graph_runtime(spec.source, runtime)
        previous = getattr(self, "_runtime_batch", None)
        self._runtime_batch = selected
        try:
            neighborhood, events, relations = self._runtime_graph_events(
                sample, spec.source, selected
            )
            return self._graph_output(
                sample.entity.table,
                neighborhood,
                events,
                relations,
                spec.node_fields,
                state,
                root_ticks=selected.task.seed_timestamps,
                deferred_projections=getattr(spec, "deferred_projections", None),
            )
        finally:
            self._runtime_batch = previous

    def _sampled_graph_output(self, graph, state):
        return {
            "nodes": {
                table: {
                    "ids": _graph_node_ids(
                        node.ids.combine_chunks()
                        if isinstance(node.ids, self._pa.ChunkedArray)
                        else node.ids
                    ),
                    "batch": torch.from_numpy(node.owners.to_numpy(zero_copy_only=False)).long(),
                    "features": {
                        name: encoder.encode_arrow(node.features[name])
                        for name, encoder in state.get(table, {}).items()
                    },
                }
                for table, node in graph.nodes.items()
            },
            "edges": {
                key: {
                    "index": torch.stack(
                        tuple(
                            torch.from_numpy(column.to_numpy(zero_copy_only=False)).long()
                            for column in edge.index.columns
                        )
                    ),
                    "source_type": edge.source_type,
                    "destination_type": edge.destination_type,
                    "relation": edge.relation,
                    "direction": edge.direction,
                }
                for key, edge in graph.edges.items()
            },
            "num_sampled_nodes": {
                key: list(counts) for key, counts in graph.num_sampled_nodes.items()
            },
            "num_sampled_edges": {
                key: list(counts) for key, counts in graph.num_sampled_edges.items()
            },
        }

    def columnar_candidate_graph(self, sample, spec, roots, *, deduplicate_edges=False):
        return self._candidate_graph(sample, spec, roots, deduplicate_edges=deduplicate_edges)

    def _candidate_graph(self, sample, spec, roots, *, deduplicate_edges=False, tensor_state=None):
        """Gather candidate roots in one native sample at their individual cutoffs."""
        started = time.perf_counter_ns()
        neighborhood, events, physical_relations = self._sample_graph_events(
            sample, spec.source, roots
        )
        sampling_ns = time.perf_counter_ns() - started
        pa = self._pa
        node_ids = {}
        owners = {}
        edge_batches = defaultdict(list)
        walks = []
        stats = {}
        for event in events:
            if event["type"] == "node":
                name = self._node_types[event["type_id"]]
                batch = event["batch"]
                owners[name] = batch.column("id_a")
                node_ids[name] = batch.column("id_b")
            elif event["type"] == "edge":
                edge_batches[event["rel_id"]].append(event["batch"])
            elif event["type"] == "walk_edges":
                walks.append(event)
            elif event["type"] == "stats" and spec.topology == "sampled":
                stats = json.loads(event["stats"])
        edges = []
        edge_counts = []
        hops = len(neighborhood.layers)
        relation_ids = (
            range(len(self._relations_by_id)) if spec.topology == "sampled" else edge_batches
        )
        for i in relation_ids:
            relation = self._relations_by_id[i]
            name = relation["name"]
            if name not in physical_relations:
                continue
            kind = self._diskgraph.RuntimeEdgeType(
                src=relation["src_type"], rel=name, dst=relation["dst_type"]
            )
            if batches := edge_batches.get(i):
                table = pa.Table.from_batches(batches)
                edges.append(
                    self._diskgraph.RuntimeEdge(
                        edge_type=kind, src=table["id_a"], dst=table["id_b"]
                    )
                )
            if spec.topology == "sampled":
                counts = stats["edges_per_type"][i] if roots else [0] * hops
                edge_counts.append(
                    self._diskgraph.RuntimeEdgeCounts(edge_type=kind, counts=pa.array(counts))
                )
        graph = self._diskgraph.RuntimeGraph(
            node_ids=node_ids,
            batch_dict=owners,
            edge_index_dict=edges,
            walk_edges=walks,
            num_sampled_edges_dict=edge_counts if spec.topology == "sampled" else [],
            num_sampled_nodes_dict=(
                {
                    name: pa.array(stats["nodes_per_type"][i] if roots else [0] * (hops + 1))
                    for i, name in enumerate(self._node_types)
                }
                if spec.topology == "sampled"
                else {}
            ),
        )
        output = self._columnar_graph(
            sample,
            spec,
            graph,
            None,
            deduplicate_edges,
            [root.cutoff for root in roots] if neighborhood.node_values else None,
        )
        if tensor_state is not None:
            output = self._sampled_graph_output(output, tensor_state)
        self._last_graph_profile = {
            "samples": len(roots),
            "sampling_ns": sampling_ns,
            "total_ns": time.perf_counter_ns() - started,
        }
        return output

    def columnar_graph_batch(self, sample, spec, runtime, *, deduplicate_edges=False):
        runtime = self._graph_runtime(spec.source, runtime)
        return self._columnar_graph(
            sample,
            spec,
            runtime.graphs["main"],
            runtime.raw_features,
            deduplicate_edges,
            runtime.task.seed_timestamps,
        )

    def _graph_node_arrays(
        self, neighborhood, table, names, ids, owners, root_ticks, projections=None
    ):
        """Gather stored columns and evaluate requested virtual columns in occurrence order."""
        declarations = getattr(neighborhood, "node_values", {}).get(table, {})
        computed = tuple(name for name in names if name in declarations) if declarations else ()
        physical = tuple(name for name in names if name not in declarations) if computed else names
        if not physical:
            columns = {}
        elif projections is None:
            # The native feature reader accepts Python dense IDs.
            stored_ids = (
                ids.to_pylist() if isinstance(ids, (self._pa.Array, self._pa.ChunkedArray)) else ids
            )
            columns = self._feature_arrays(table, stored_ids, physical)
        elif len(ids):
            raw = projections.get(table)
            if raw is None:
                raise RuntimeError(f"missing native columnar features for {table!r}")
            data = self._pa.Table.from_batches(raw.record_batches)
            if len(data) != len(ids):
                raise RuntimeError(f"native columnar node/feature alignment mismatch: {table}")
            columns = {name: data[name] for name in physical}
        else:
            columns = {
                name: self._pa.array([], type=self._tables[table].columns[name].to_arrow())
                for name in physical
            }
        if computed:
            from kumo.pytorch.engines.node_values import computed_node_arrays

            columns.update(
                computed_node_arrays(self, neighborhood, table, computed, ids, owners, root_ticks)
            )
        return columns

    def _columnar_graph(self, sample, spec, graph, projections, deduplicate_edges, root_ticks):
        """Expose sampled Arrow buffers without per-node Python or tensor assembly."""
        from kumo.pytorch.contract.batch import ColumnarEdges, ColumnarGraph, ColumnarNodes

        pa = self._pa
        neighborhood = sample.neighborhoods[spec.source]
        _, physical_relations = self._sampling_plan(neighborhood)
        relations, walk_groups = self._graph_edge_types(sample.entity.table, neighborhood)
        tables = {sample.entity.table, *spec.node_fields}
        for endpoints in walk_groups.values():
            tables.update(endpoints)
        for name in relations:
            relation = self._relations[name]
            tables.update((relation.left_table, relation.right_table))
        nodes = {}
        for table in sorted(tables):
            ids = graph.node_ids.get(table, pa.array([], type=pa.uint64()))
            owners = graph.batch_dict.get(table, pa.array([], type=pa.uint64()))
            fields = spec.node_fields.get(table)
            names = () if fields is None else tuple(use.field for use in fields.fields)
            definition = self._tables[table]
            requested = tuple(
                dict.fromkeys(
                    (*(() if definition.primary_key is None else (definition.primary_key,)), *names)
                )
            )
            if len(owners) != len(ids):
                raise RuntimeError(f"native columnar node/owner alignment mismatch: {table}")
            columns = self._graph_node_arrays(
                neighborhood, table, requested, ids, owners, root_ticks, projections
            )
            for name in requested:
                if name in definition.columns:
                    columns[name] = self._typed_array(columns[name], definition.columns[name])
            nodes[table] = ColumnarNodes(
                ids=columns[definition.primary_key] if definition.primary_key else ids,
                owners=owners,
                features=pa.table({name: columns[name] for name in names}),
            )
        if spec.topology == "sampled":
            if deduplicate_edges:
                raise ValueError("sampled graph topology preserves edge occurrences")

            counts = {
                entry.edge_type.rel: tuple(entry.counts.to_pylist())
                for entry in graph.num_sampled_edges_dict
                if entry.edge_type.rel in physical_relations
            }
            edge_types = {
                entry.edge_type.rel: entry.edge_type
                for entry in (*graph.edge_index_dict, *graph.num_sampled_edges_dict)
                if entry.edge_type.rel in physical_relations
            }
            buffers = {
                entry.edge_type.rel: pa.table({"source": entry.src, "destination": entry.dst})
                for entry in graph.edge_index_dict
                if entry.edge_type.rel in physical_relations
            }
            edges = {}
            for physical, kind in edge_types.items():
                logical = physical_relations[physical]
                index = buffers.get(physical)
                if index is None:
                    index = pa.table(
                        {
                            "source": pa.array([], type=pa.uint64()),
                            "destination": pa.array([], type=pa.uint64()),
                        }
                    )
                edges[physical] = ColumnarEdges(
                    kind.src,
                    kind.dst,
                    index,
                    logical,
                    "forward"
                    if physical == self._relation_mapping[logical]["forward"]
                    else "reverse",
                )
            return ColumnarGraph(
                sample.entity.table,
                nodes,
                edges,
                {
                    table: tuple(graph.num_sampled_nodes_dict[table].to_pylist())
                    if table in graph.num_sampled_nodes_dict
                    else (0,)
                    for table in nodes
                },
                counts,
            )
        parts = defaultdict(list)
        for edge in graph.edge_index_dict:
            physical = edge.edge_type.rel
            if physical not in physical_relations:
                continue
            name = physical_relations[physical]
            left, right = edge.src, edge.dst
            if physical != self._relation_mapping[name]["forward"]:
                left, right = right, left
            parts[name].append(pa.table([left, right], names=["source", "destination"]))
        empty = pa.schema([("source", pa.uint64()), ("destination", pa.uint64())])
        edges = {}
        for name in sorted(relations):
            index = (
                pa.concat_tables(parts[name])
                if parts[name]
                else pa.Table.from_batches([], schema=empty)
            )
            if deduplicate_edges and len(index) > 1:
                # Opt-in materialization; the default retains native edge chunks.
                pairs = _first_occurrences(
                    np.stack([column.to_numpy() for column in index.columns])
                )
                index = pa.table(
                    {
                        field.name: pa.array(values, type=field.type)
                        for field, values in zip(index.schema, pairs, strict=True)
                    }
                )
            edges[name] = ColumnarEdges(
                self._relations[name].left_table,
                self._relations[name].right_table,
                index,
            )
        walks = self._walk_edge_batches(walk_groups, graph.walk_edges)
        for name, data in walks.items():
            source, destination = walk_groups[name]
            edges[name] = ColumnarEdges(
                source,
                destination,
                pa.Table.from_batches([data.select(["source", "destination"])]),
                score=data.column("score"),
                rank=data.column("rank"),
            )
        return ColumnarGraph(sample.entity.table, nodes, edges)

    def build_model_batch(self, spec, runtime, anchors, compiled):
        """Adapt iterator buffers; history work has finished before Python resumes."""
        if self._sampler is None:
            raise RuntimeError("DiskGraph source is closed")
        roots = runtime.task.seed_node_ids.to_pylist()
        direct = self._direct_entity_arrays(spec, roots)
        if compiled is None:
            return dataclass_replace(
                anchors, entity_values={**anchors.entity_values, **direct}, runtime_batch=runtime
            )
        result = self._adapt_model_result(
            spec,
            (),
            anchors.evaluation_times,
            compiled,
            runtime.history,
            direct,
            anchor_values=anchors,
        )
        return dataclass_replace(result, runtime_batch=runtime)

    def _runtime_graph_events(self, sample, source, runtime):
        neighborhood = sample.neighborhoods[source]
        graph = runtime.graphs.get(source, runtime.graphs["main"])
        events = []
        for table, ids in graph.node_ids.items():
            if table in self._node_types:
                events.append(
                    {
                        "type": "node",
                        "type_id": self._node_types.index(table),
                        "batch": self._pa.record_batch(
                            [graph.batch_dict[table], ids], names=["id_a", "id_b"]
                        ),
                    }
                )
        for edge in graph.edge_index_dict:
            relation = edge.edge_type.rel
            events.append(
                {
                    "type": "edge",
                    "rel_id": next(
                        i
                        for i, value in enumerate(self._relations_by_id)
                        if value["name"] == relation
                    ),
                    "batch": self._pa.record_batch([edge.src, edge.dst], names=["id_a", "id_b"]),
                }
            )
        events.extend(graph.walk_edges)
        _, physical_relations = self._sampling_plan(neighborhood)
        return neighborhood, events, physical_relations

    @staticmethod
    @contextmanager
    def reuse_draw_graphs():
        token = _draw_graphs.set({})
        try:
            yield
        finally:
            _draw_graphs.reset(token)

    def _sample_graph_events(
        self,
        sample: SampleSpec,
        source: str,
        roots: Sequence[GraphRoot],
    ) -> tuple[Any, list[Mapping[str, Any]], Mapping[str, str]]:
        neighborhood = sample.neighborhoods.get(source)
        if neighborhood is None:
            raise ValueError(f"unknown neighborhood {source!r}")
        if not roots:
            return neighborhood, [], self._sampling_plan(neighborhood)[1]
        runtime = getattr(self, "_runtime_batch", None)
        if (
            runtime is not None
            and (anchor_sample := runtime.metadata.get("_anchor_sample")) is not None
            and anchor_sample.entity.table == sample.entity.table
            and anchor_sample.neighborhoods.get(source) == neighborhood
            and (source in runtime.graphs or runtime.metadata.get("_anchor_neighborhood") == source)
            and runtime.metadata.get("_anchor_roots")
            == tuple((root.sample_id, root.entity_id, root.cutoff) for root in roots)
        ):
            return self._runtime_graph_events(sample, source, runtime)
        cache = _draw_graphs.get()
        cache_key = None
        if cache is not None and sample.candidate_sets:
            # The direct sampler uses physical roots and cutoffs. Padded sample IDs
            # can differ between selection and delivery while referring to the same roots.
            cache_key = (
                id(self._sampler),
                sample.entity.table,
                id(neighborhood),
                tuple((root.entity_id, root.cutoff) for root in roots),
            )
            if cache_key in cache:
                return cache[cache_key]
        root_ids = self._root_ids(sample.entity.table, roots)

        plan, physical_relations = self._sampling_plan(neighborhood)
        events = list(
            self._sampler.sample(
                {sample.entity.table: root_ids},
                plan,
                fused=False,
                seed_timestamps={sample.entity.table: [root.cutoff for root in roots]},
                swap_edge_direction=False,
                seed_timestamp_unit=getattr(self._diskgraph.TimeUnit, self._clock.capitalize()),
            )
        )
        # The native anchor iterator reports parent graph work. Candidate
        # neighborhoods use the direct sampler, which returns its counters in
        # the final stats event instead.
        if (
            runtime is not None
            and (totals := runtime.metadata.get("_candidate_walk_stats")) is not None
        ):
            if events and events[-1]["type"] == "stats":
                stats = json.loads(events[-1]["stats"])
                for key in totals:
                    totals[key] += stats.get(key, 0)
        result = neighborhood, events, physical_relations
        if cache_key is not None:
            cache[cache_key] = result
        return result

    def close(self) -> None:
        self._sampler = None

    @staticmethod
    def _validate_sample(spec: SampleSpec) -> None:
        if issues := _sample_refusals(spec):
            raise DISKGRAPH_UNSUPPORTED[issues[0].code].error(issues[0].message)

    def _empty_sample(self, spec: SampleSpec, request: SampleRequest) -> BuiltSample:
        return BuiltSample(
            request.sample_id,
            EntityHistory(
                entity_id=request.entity_id,
                evaluation_time=self._cutoff(request.as_of_time),
                entity=EntityState((), ()),
                events=(),
                entity_type=spec.entity.entity_type,
            ),
            request.targets,
            metadata={"split": request.split, **request.metadata},
        )

    def _validate_root_availability(
        self, spec: SampleSpec, requests: Sequence[SampleRequest]
    ) -> None:
        if not requests or spec.entity.available_from is None:
            return
        self._validate_root_ids_availability(
            spec,
            self._root_ids(spec.entity.table, requests),
            [self._cutoff(request.as_of_time) for request in requests],
        )

    def _validate_root_ids_availability(self, spec, node_ids, cutoffs) -> None:
        """Use the same availability rule with already resolved native seeds."""
        if not node_ids or spec.entity.available_from is None:
            return
        table = spec.entity.table
        column = spec.entity.available_from
        times = self._feature_values(table, node_ids, column)
        for cutoff, value in zip(cutoffs, times, strict=True):
            if value is None:
                raise ValueError(f"{table!r} row has no timestamp in {column!r}")
            if self._cutoff(value) >= cutoff:
                raise ValueError("entity did not exist before the requested sample time")

    def _root_ids(
        self,
        table: str,
        requests: Sequence[SampleRequest | GraphRoot],
    ) -> list[int]:
        runtime = getattr(self, "_runtime_batch", None)
        if (
            runtime is not None
            and (anchor_sample := runtime.metadata.get("_anchor_sample")) is not None
            and anchor_sample.entity.table == table
            and runtime.metadata.get("_anchor_roots")
            == tuple(
                (
                    request.sample_id,
                    request.entity_id,
                    self._cutoff(request.as_of_time)
                    if isinstance(request, SampleRequest)
                    else request.cutoff,
                )
                for request in requests
            )
        ):
            return runtime.task.seed_node_ids.to_pylist()
        definition = next(item for item in self.schema.tables if item.name == table)
        dtype = definition.columns[definition.primary_key]
        root_ids = self._sampler.lookup_node_ids(
            table,
            self._pa.array(
                [
                    dtype.normalize(request.entity_id, path="requests.entity_id")
                    for request in requests
                ],
                type=dtype.to_arrow(),
            ),
        )
        missing = [
            request.entity_id
            for request, node_id in zip(requests, root_ids, strict=True)
            if node_id is None
        ]
        if missing:
            raise ValueError(f"DiskGraph index has no {table!r} primary key(s) {missing!r}")
        return [int(node_id) for node_id in root_ids if node_id is not None]

    def _adapt_temporal_result(
        self,
        spec: SampleSpec,
        requests: Sequence[SampleRequest],
        cutoffs: Sequence[int],
        compiled: _CompiledTemporalPlan,
        result: Mapping[str, Any],
        direct_values: Mapping[str, Any],
    ) -> list[BuiltSample]:
        sequences = {item["name"]: item for item in result["sequences"]}
        aggregates = {item["name"]: item["values"] for item in result["aggregates"]}
        events: list[list[tuple[tuple[Any, ...], Event]]] = [[] for _ in requests]
        row_targets: list[dict[str, Event]] = [{} for _ in requests]

        for native_name, output in compiled.sequences.items():
            sequence = sequences[native_name]
            batch = sequence["batch"]
            offsets = sequence["offsets"]
            timestamps = sequence["timestamps"]
            table = destination_table(self.schema, spec.entity.table, output.spec.rows.path)
            columns = {
                name: _arrow_values(self._restore_feature_array(table, name, batch.column(index)))
                for index, name in enumerate(batch.schema.names)
            }
            primary_keys = (
                self._result_column(columns, output.primary_key)
                if output.primary_key is not None
                else sequence["node_ids"]
            )
            for anchor, cutoff in enumerate(cutoffs):
                start, stop = offsets[anchor : anchor + 2]
                if output.kind == "row_target":
                    if stop - start > 1:
                        raise RuntimeError(
                            f"DiskGraph returned multiple rows for target {output.logical_name!r}"
                        )
                    if start != stop:
                        timestamp = timestamps[start]
                        if timestamp is None:
                            raise RuntimeError("row target has no timestamp")
                        row_targets[anchor][output.logical_name] = Event(
                            output.logical_name,
                            int(timestamp),
                            self._project_fields(
                                output.spec.fields,
                                columns,
                                start,
                                cutoff,
                                int(timestamp),
                                destination_table(
                                    self.schema, spec.entity.table, output.spec.rows.path
                                ),
                            ),
                        )
                    continue

                for row in range(start, stop):
                    timestamp = timestamps[row]
                    if timestamp is None:
                        raise RuntimeError("event sequence row has no timestamp")
                    event = Event(
                        output.logical_name,
                        int(timestamp),
                        self._project_fields(
                            output.spec.fields,
                            columns,
                            row,
                            cutoff,
                            int(timestamp),
                            destination_table(
                                self.schema, spec.entity.table, output.spec.rows.path
                            ),
                        ),
                    )
                    events[anchor].append(
                        (
                            (
                                int(timestamp),
                                output.logical_name,
                                _sort_value(primary_keys[row]),
                            ),
                            event,
                        )
                    )

        typed_entity_values = self._entity_arrays(spec, direct_values, aggregates)
        built = []
        for anchor, request in enumerate(requests):
            entity_values = self._entity_records(spec, typed_entity_values, anchor)

            targets = {target.name: target for target in request.targets}
            for name, target in spec.targets.items():
                if isinstance(target, ExternalTarget):
                    continue
                if isinstance(target, Aggregate):
                    value = _arrow_scalar_value(
                        self._typed_array(aggregates[f"target:{name}"], target.dtype)[anchor]
                    )
                    if value is not None:
                        targets[name] = TargetValue(
                            name, target.dtype.normalize(value, path=f"targets.{name}")
                        )
                elif isinstance(target, Compare):
                    values = self._comparison_array(target, aggregates[f"target:{name}"])
                    if values[anchor].is_valid:
                        targets[name] = TargetValue(name, values[anchor].as_py())
                elif name in row_targets[anchor]:
                    targets[name] = TargetValue(name, row_targets[anchor][name])

            ordered_events = tuple(event for _key, event in sorted(events[anchor]))
            built.append(
                BuiltSample(
                    request.sample_id,
                    EntityHistory(
                        entity_id=request.entity_id,
                        evaluation_time=cutoffs[anchor],
                        entity=EntityState(tuple(entity_values), ()),
                        events=ordered_events,
                        entity_type=spec.entity.entity_type,
                    ),
                    tuple(targets.values()),
                    metadata={"split": request.split, **request.metadata},
                )
            )
        return built

    def _adapt_model_result(
        self,
        spec: SampleSpec,
        requests: Sequence[SampleRequest],
        cutoffs: Sequence[int],
        compiled: _CompiledTemporalPlan,
        result: RuntimeHistory | Mapping[str, Any],
        direct_values: Mapping[str, Any],
        *,
        anchor_values: ModelSourceBatch | None = None,
    ) -> ModelSourceBatch:
        if isinstance(result, RuntimeHistory):
            sequences = {
                item.name: (item.batch, item.offsets, item.timestamps) for item in result.sequences
            }
            aggregates = {item.name: item.values for item in result.aggregates}
        else:
            sequences = {
                item["name"]: (item["batch"], item["offsets"], item["timestamps"])
                for item in result["sequences"]
            }
            aggregates = {item["name"]: item["values"] for item in result["aggregates"]}
        events: dict[str, ModelSequence] = {}
        ordered_events: dict[tuple[str, str], ModelSequence] = {}
        row_targets: dict[str, ModelRowTarget] = {}

        for native_name, output in compiled.sequences.items():
            batch, offsets, timestamps = sequences[native_name]
            table = destination_table(self.schema, spec.entity.table, output.spec.rows.path)
            fields = {}
            for name in _value_evaluation_order(output.spec.fields):
                field = output.spec.fields[name]
                fields[name] = (
                    self._derived_array(field, fields, path=f"events.{output.logical_name}.{name}")
                    if isinstance(field, Derived)
                    else self._model_field(field, batch, offsets, timestamps, cutoffs, table)
                )
            if output.kind == "event":
                sequence = ModelSequence(offsets, timestamps, fields, output.order)
                events.setdefault(output.logical_name, sequence)
                ordered_events[output.logical_name, output.order] = sequence
            else:
                row_targets[output.logical_name] = ModelRowTarget(
                    self._align_optional_rows(timestamps, offsets, len(cutoffs)),
                    {
                        name: self._align_optional_rows(values, offsets, len(cutoffs))
                        for name, values in fields.items()
                    },
                )

        entity_values = self._entity_arrays(
            spec,
            {**({} if anchor_values is None else anchor_values.entity_values), **direct_values},
            aggregates,
        )
        bound_targets = getattr(getattr(self, "_materialized_values", None), "targets", {})
        targets: dict[str, Any] = {} if anchor_values is None else dict(anchor_values.targets)
        for anchor, request in enumerate(requests):
            for target in request.targets:
                if target.name in spec.targets and not isinstance(
                    spec.targets[target.name], ExternalTarget
                ):
                    raise ValueError(f"target {target.name!r} was both supplied and generated")
                targets.setdefault(target.name, [None] * len(requests))[anchor] = target.value
        targets.update(
            {
                name: self._typed_array(aggregates[f"target:{name}"], target.dtype)
                for name, target in spec.targets.items()
                if isinstance(target, Aggregate) and name not in bound_targets
            }
        )
        targets.update(
            {
                name: self._comparison_array(target, aggregates[f"target:{name}"])
                for name, target in spec.targets.items()
                if isinstance(target, Compare) and name not in bound_targets
            }
        )
        if anchor_values is not None:
            return dataclass_replace(
                anchor_values,
                entity_values=entity_values,
                events=events,
                ordered_events=ordered_events,
                targets=targets,
                row_targets=row_targets,
            )
        return ModelSourceBatch(
            sample_ids=tuple(request.sample_id for request in requests),
            entity_ids=tuple(request.entity_id for request in requests),
            evaluation_times=tuple(cutoffs),
            timestamp_unit=self._clock,
            entity_type=spec.entity.entity_type,
            entity_values=entity_values,
            events=events,
            ordered_events=ordered_events,
            merge_event_streams=getattr(self, "merge_event_streams", None),
            targets=targets,
            row_targets=row_targets,
            splits=tuple(request.split for request in requests),
            request_metadata=tuple(
                {"split": request.split, **request.metadata} for request in requests
            ),
        )

    def _model_field(
        self,
        field: Field | Constant | EventTimeDelta,
        batch: Any,
        offsets: Any,
        timestamps: Any,
        cutoffs: Sequence[int],
        table: str,
    ) -> Any:
        if isinstance(field, EventTimeDelta):
            boundaries = offsets.to_numpy(zero_copy_only=False)
            owners = self._pa.array(
                np.repeat(np.arange(len(boundaries) - 1), np.diff(boundaries).astype(np.int64)),
                type=self._pa.int64(),
            )
            event_cutoffs = self._pc.take(self._pa.array(cutoffs), owners)
            elapsed = self._pc.subtract_checked(event_cutoffs, timestamps)
            return self._pc.divide(
                arrow_float64(elapsed),
                self._pa.scalar(
                    field.seconds_per_unit * 1000000000 / self._tick_nanos, type=self._pa.float64()
                ),
            )
        if isinstance(field, Constant):
            return self._pa.repeat(
                self._pa.scalar(field.value, type=field.dtype.to_arrow()), len(timestamps)
            )
        index = batch.schema.get_field_index(field.column)
        if index < 0:
            raise RuntimeError(f"DiskGraph result has no projected column {field.column!r}")
        values = self._typed_array(batch.column(index), value_dtype(self.schema, table, field))
        return self._occurrence_array(values) if field.selection == "all" else values

    def _occurrence_array(self, values: Any) -> Any:
        """A direct repeated selection has one occurrence per present scalar."""
        if isinstance(values, self._pa.ChunkedArray):
            values = values.combine_chunks()
        lengths = self._pc.cast(self._pc.is_valid(values), self._pa.int64())
        boundaries = self._pa.concat_arrays(
            [
                self._pa.array([0], type=self._pa.int64()),
                self._pc.cumulative_sum(lengths),
            ]
        )
        return self._pa.LargeListArray.from_arrays(boundaries, self._pc.drop_null(values))

    def _entity_records(
        self, spec: SampleSpec, arrays: Mapping[str, Any], row: int
    ) -> tuple[FieldValue, ...]:
        types = sample_value_types(self.schema, spec)
        result = []
        for name, column in arrays.items():
            value = _arrow_scalar_value(column[row])
            repeated = self._pa.types.is_list(column.type) or self._pa.types.is_large_list(
                column.type
            )
            for item in value if repeated else (value,):
                if item is not None:
                    result.append(FieldValue(name, item, types[name]))
        return tuple(result)

    def _typed_array(self, values: Any, dtype: DType) -> Any:
        if isinstance(values, (list, tuple)):
            integer_values = all(value is None or type(value) is int for value in values)
            values = self._pa.array(
                values, type=dtype.to_arrow() if dtype.integer and integer_values else None
            )
        if dtype.shape:
            target = dtype.to_arrow()
            if self._pa.types.is_unsigned_integer(
                target.value_type
            ) and self._pa.types.is_signed_integer(values.type.value_type):
                # Rowpack transports unsigned arrays in the same-width signed codec.
                viewed = self._pa.list_(target.value_type)
                values = (
                    self._pa.chunked_array(
                        [chunk.view(viewed) for chunk in values.chunks], type=viewed
                    )
                    if isinstance(values, self._pa.ChunkedArray)
                    else values.view(viewed)
                )
            if (
                (
                    isinstance(values, (self._pa.ListArray, self._pa.LargeListArray))
                    or isinstance(values, self._pa.FixedSizeListArray)
                    and values.type == target
                )
                and values.type.value_type == target.value_type
                and values.values.null_count == 0
            ):
                if values.type == target:
                    return values
                # Arrow's fixed-size cast checks every visible row width. Use the
                # contract validator below to explain a malformed row on failure.
                try:
                    return self._pc.cast(values, target)
                except self._pa.ArrowInvalid:
                    pass
            dtype.validate_array(values)
            return values if values.type == target else self._pc.cast(values, target)
        if dtype.name in {"timestamp", "date32"} and self._pa.types.is_integer(values.type):
            values = self._clock_array(values)
        if dtype.name == "timestamp" and self._pa.types.is_timestamp(values.type):
            # Field values round upward to their declared tick; anchor cutoffs
            # keep their separate causal floor conversion.
            unit = {"s": "second", "ms": "millisecond", "us": "microsecond", "ns": "nanosecond"}[
                dtype.unit
            ]
            values = self._pc.ceil_temporal(_strip_utc_timezone(values), unit=unit)
        return self._pc.cast(values, dtype.to_arrow(), safe=True)

    def _entity_arrays(
        self, spec: SampleSpec, direct: Mapping[str, Any], aggregates: Mapping[str, Any]
    ) -> dict[str, Any]:
        result = dict(direct)
        for name in _value_evaluation_order(spec.entity_values):
            expression = spec.entity_values[name]
            if name in result:
                continue
            if isinstance(expression, Aggregate):
                result[name] = self._typed_array(aggregates[f"entity:{name}"], expression.dtype)
            elif isinstance(expression, Compare):
                result[name] = self._comparison_array(expression, aggregates[f"entity:{name}"])
            elif isinstance(expression, Derived):
                result[name] = self._derived_array(expression, result, path=f"entity_values.{name}")
        return result

    def _comparison_array(self, spec: Compare, values: Any) -> Any:
        values = self._typed_array(values, spec.left.dtype)
        operation = {
            "greater_than": "greater",
            "less_than": "less",
            "greater_or_equal": "greater_equal",
            "less_or_equal": "less_equal",
        }.get(spec.operation, spec.operation)
        return getattr(self._pc, operation)(
            values, self._pa.scalar(spec.right, type=spec.left.dtype.to_arrow())
        )

    def _derived_array(self, spec: Derived, values: Mapping[str, Any], *, path: str) -> Any:
        try:
            return self._calculate_array(spec, values, path=path)
        except (self._pa.ArrowException, ValueError, OverflowError) as error:
            raise ValueError(f"{path}: {error}") from error

    def _calculate_array(self, spec: Derived, values: Mapping[str, Any], *, path: str) -> Any:
        operands = [values[name] for name in spec.inputs]
        operation = spec.operation
        if (
            spec.dtype.name.startswith("decimal")
            and isinstance(operation, str)
            and operation in {"add", "subtract", "multiply", "abs"}
        ):
            # Arrow's static precision expansion can exceed decimal256 even when
            # actual results fit. Use the shared exact scalar kernel for decimals.
            types = {name: DType.from_arrow(values[name].type) for name in spec.inputs}
            rows = zip(*(value.to_pylist() for value in operands), strict=True)
            return self._pa.array(
                [
                    evaluate_derived(
                        spec, dict(zip(spec.inputs, row, strict=True)), path=path, input_types=types
                    )
                    for row in rows
                ],
                type=spec.dtype.to_arrow(),
            )
        if isinstance(operation, CalendarPart):
            function = {"weekday": "day_of_week"}.get(operation.part, operation.part)
            result = getattr(self._pc, function)(_strip_utc_timezone(operands[0]))
        elif isinstance(operation, MapValues):
            fallback = operation.fallback if operation.unknown == "fallback" else None
            result = self._pa.repeat(
                self._pa.scalar(fallback, type=spec.dtype.to_arrow()), len(operands[0])
            )
            known = self._pc.is_null(operands[0])
            operand_dtype = DType.from_arrow(operands[0].type)
            for output, members in _typed_map_groups(operation, operand_dtype):
                selected = self._pa.repeat(self._pa.scalar(False), len(operands[0]))
                for member in members:
                    selected = self._pc.or_kleene(
                        selected,
                        self._pc.equal(operands[0], self._pa.scalar(member, type=operands[0].type)),
                    )
                selected = self._pc.fill_null(selected, False)
                known = self._pc.or_(known, selected)
                result = self._pc.if_else(
                    selected, self._pa.scalar(output, type=spec.dtype.to_arrow()), result
                )
            if operation.unknown == "error" and not self._pc.all(known).as_py():
                raise ValueError(f"{path}: unmapped value in MapValues")
            result = self._pc.if_else(self._pc.is_valid(operands[0]), result, None)
        elif operation in {"add", "subtract", "multiply"}:
            # Float arithmetic follows Arrow's numeric promotion, including
            # integer-to-float rounding; integer kernels retain checked widths.
            operands = [
                self._pc.cast(
                    arrow_float64(value)
                    if spec.dtype.name.startswith("float") and self._pa.types.is_decimal(value.type)
                    else value,
                    spec.dtype.to_arrow(),
                    safe=spec.dtype.integer,
                )
                for value in operands
            ]
            result = getattr(self._pc, operation + "_checked")(*operands)
        elif operation == "abs":
            result = self._pc.abs_checked(self._typed_array(operands[0], spec.dtype))
        elif operation == "sign":
            result = self._pc.sign(operands[0])
        elif operation == "divide":
            left, right = [arrow_float64(value) for value in operands]
            right = self._pc.if_else(self._pc.equal(right, 0), None, right)
            result = self._pc.divide(left, right)
        else:
            operand = arrow_float64(operands[0])
            operand = self._pc.if_else(self._pc.less_equal(operand, -1), None, operand)
            result = self._pc.log1p(operand)
        try:
            result = self._typed_array(result, spec.dtype)
            return result
        except (ValueError, OverflowError) as error:
            raise ValueError(f"{path}: result cannot be represented as {spec.dtype}") from error

    def _align_optional_rows(self, values: Any, offsets: Any, size: int) -> Any:
        boundaries = offsets.to_numpy(zero_copy_only=False)
        indices = []
        for anchor in range(size):
            start = int(boundaries[anchor])
            stop = int(boundaries[anchor + 1])
            if stop - start > 1:
                raise RuntimeError("DiskGraph returned multiple rows for a scalar row target")
            indices.append(start if start != stop else None)
        return self._pc.take(values, self._pa.array(indices, type=self._pa.int64()))

    def _project_fields(
        self,
        fields: Mapping[str, Any],
        columns: Mapping[str, Sequence[Any]],
        row: int,
        cutoff: int,
        event_time: int,
        table: str,
    ) -> tuple[FieldValue, ...]:
        output = []
        available = {}
        for name in _value_evaluation_order(fields):
            field = fields[name]
            if isinstance(field, EventTimeDelta):
                output.append(
                    FieldValue(
                        name,
                        float(cutoff - event_time)
                        * self._tick_nanos
                        / 1000000000
                        / field.seconds_per_unit,
                        field.dtype,
                    )
                )
            elif isinstance(field, Constant):
                output.append(FieldValue(name, field.value, field.dtype))
            elif isinstance(field, Derived):
                result = evaluate_derived(
                    field,
                    available,
                    path=f"event.{name}",
                    input_types={value.key: value.dtype for value in output},
                )
                if result is not None:
                    output.append(FieldValue(name, result, field.dtype))
            else:
                values = self._result_column(columns, field.column)
                if values[row] is not None:
                    dtype = value_dtype(self.schema, table, field)
                    output.append(
                        FieldValue(name, dtype.normalize(values[row], path=f"event.{name}"), dtype)
                    )
            if output and output[-1].key == name:
                available[name] = output[-1].value
        return tuple(output)

    @staticmethod
    def _result_column(columns: Mapping[str, Sequence[Any]], name: str | None) -> Sequence[Any]:
        if name is None:
            raise RuntimeError("a projected field has no source column")
        if name not in columns:
            raise RuntimeError(f"DiskGraph result has no projected column {name!r}")
        return columns[name]

    @cached_property
    def _sampling_plans(self):
        # Contracts are immutable but can contain unhashable mappings. Keep the
        # object with its identity key for the lifetime of this source.
        return {}

    @cached_property
    def _node_value_programs(self):
        return {}

    @cached_property
    def _graph_layouts(self):
        return {}

    def _sampling_plan(
        self,
        neighborhood: NeighborhoodSpec,
    ) -> tuple[SamplingPlan, dict[str, str]]:
        key = id(neighborhood)
        if key in self._sampling_plans:
            return self._sampling_plans[key][1]
        layers = []
        physical_relations = {}
        for layer in neighborhood.layers:
            fanouts = {}
            walks = []
            for traversal in layer.samples:
                if isinstance(traversal, WalkSample):
                    native_walk = getattr(self._diskgraph, "WalkSpec", None)
                    if native_walk is None:
                        raise RuntimeError(
                            "WalkSample requires a DiskGraph build with WalkSpec support; "
                            "install the diskgraph wheel built from this kumo-engine revision"
                        )
                    paths = []
                    clocks = {}
                    for _, path, _ in walk_paths(traversal, self.schema):
                        if len(path) == 2:
                            (r0, d0), (r1, _) = path
                            m0, m1 = self._relation_mapping[r0], self._relation_mapping[r1]
                            if (
                                r0 != r1
                                and m0.get("edge_table") is not None
                                and m0.get("edge_table") == m1.get("edge_table")
                            ):
                                paths.append([m0[d0]])
                            else:
                                paths.append(
                                    [
                                        self._relation_mapping[name][direction]
                                        for name, direction in path
                                    ]
                                )
                        else:
                            paths.append(
                                [
                                    self._relation_mapping[name][direction]
                                    for name, direction in path
                                ]
                            )
                        for name, _ in path:
                            rel = self._relations[name]
                            for table in (rel.left_table, rel.right_table):
                                if (clock := table_clock(self._tables[table])) is not None:
                                    clocks[table] = clock
                    walks.append(
                        native_walk(
                            traversal.name,
                            paths,
                            dict(traversal.keep),
                            traversal.restart,
                            traversal.budget,
                            clocks,
                        )
                    )
                    continue
                strategy = traversal.strategy
                if strategy is None:
                    raise ValueError("resolve GraphSample.strategy before compiling the plan")
                relation = self._relations[traversal.relation]
                target_table = (
                    relation.right_table
                    if traversal.direction == "forward"
                    else relation.left_table
                )
                clock = table_clock(self._tables[target_table])
                if traversal.time_column is not None and traversal.time_column != clock:
                    raise ValueError(
                        "the DiskGraph backend cannot override a destination "
                        f"table clock; {target_table!r} is indexed by {clock!r}, but the "
                        f"traversal requests {traversal.time_column!r}"
                    )
                mapping = self._relation_mapping[traversal.relation]
                physical = mapping[traversal.direction]
                if physical in fanouts:
                    raise DISKGRAPH_UNSUPPORTED["DG-DUPLICATE-LAYER-RELATION"].error(
                        f"physical relation {physical!r} is sampled more than once in one layer"
                    )
                if (
                    physical in physical_relations
                    and physical_relations[physical] != traversal.relation
                ):
                    raise ValueError(
                        f"logical relations {physical_relations[physical]!r} and "
                        f"{traversal.relation!r} resolve to the same physical relation {physical!r}"
                    )
                physical_relations[physical] = traversal.relation
                fanouts[physical] = self._diskgraph.FanoutSpec(
                    traversal.fanout,
                    "temporal_most_recent" if strategy == "recent" else "uniform",
                    "reject_plan",
                )
            kwargs = {"walks": walks} if walks else {}
            layers.append(self._diskgraph.LayerSpec(fanouts=fanouts, **kwargs))
        result = self._diskgraph.SamplingPlan(layers), physical_relations
        self._sampling_plans[key] = (neighborhood, result)
        return result

    def _graph_edge_types(self, root_table, neighborhood):
        key = (root_table, id(neighborhood))
        if key in self._graph_layouts:
            return self._graph_layouts[key][1]
        relations = set()
        frontier = {root_table}
        groups = {}
        for layer in neighborhood.layers:
            next_frontier = set()
            for sample in layer.samples:
                if isinstance(sample, WalkSample):
                    source = walk_start(walk_paths(sample, self.schema), frontier)
                    for destination in sample.keep:
                        groups[f"{sample.name}.{destination}"] = (source, destination)
                    next_frontier.update(sample.keep)
                else:
                    relations.add(sample.relation)
                    relation = self._relations[sample.relation]
                    next_frontier.add(
                        relation.right_table
                        if sample.direction == "forward"
                        else relation.left_table
                    )
            frontier = next_frontier
        result = relations, groups
        self._graph_layouts[key] = (neighborhood, result)
        return result

    def _walk_edge_batches(self, groups, events):
        """Keep endpoint and attribute buffers in exactly the same occurrence order."""
        pa = self._pa
        if not groups:
            return {}
        schema = pa.schema(
            [
                pa.field("source", pa.uint32(), nullable=False),
                pa.field("destination", pa.uint32(), nullable=False),
                pa.field("score", pa.float32(), nullable=False),
                pa.field("rank", pa.int64(), nullable=False),
            ]
        )
        batches = {}
        for event in events:
            if event["type"] == "walk_edges":
                key = f"{event['walk']}.{event['destination_type']}"
                if groups.get(key) != (event["source_type"], event["destination_type"]):
                    raise RuntimeError(f"unexpected DiskGraph walk edge set {key!r}")
                batches[key] = event["batch"]
        if missing := groups.keys() - batches.keys():
            empty = pa.RecordBatch.from_arrays(
                [pa.array([], type=field.type) for field in schema],
                schema=schema,
            )
            batches.update(dict.fromkeys(missing, empty))
        # Nonempty native banks arrive independently. Keep the specification's order
        # even when combining walk requests changes which banks have hits.
        return {name: batches[name] for name in groups}

    def _graph_output(
        self,
        root_table: str,
        neighborhood: Any,
        events: Sequence[Mapping[str, Any]],
        physical_relations: Mapping[str, str],
        node_fields: Mapping[str, Mapping[str, Any]],
        encoders: Mapping[str, Mapping[str, Any]],
        profile: dict[str, int] | None = None,
        *,
        root_ticks=None,
        deferred_projections=None,
    ) -> dict[str, Any]:
        decode_started = time.perf_counter_ns()
        global_ids: dict[str, list[np.ndarray]] = defaultdict(list)
        owners: dict[str, list[np.ndarray]] = defaultdict(list)
        physical_edges: dict[str, list[np.ndarray]] = defaultdict(list)

        def indices(batch: Any, name: str) -> np.ndarray:
            values = batch.column(batch.schema.get_field_index(name))
            if values.null_count:
                raise RuntimeError(f"DiskGraph graph column {name!r} contains NULL indices")
            return values.cast(self._pa.int64()).to_numpy(zero_copy_only=False)

        for event in events:
            if event["type"] == "node":
                node_type = self._node_types[event["type_id"]]
                batch = event["batch"]
                owners[node_type].append(indices(batch, "id_a"))
                global_ids[node_type].append(batch.column("id_b").to_numpy(zero_copy_only=False))
            elif event["type"] == "edge":
                relation = self._relations_by_id[event["rel_id"]]["name"]
                if relation in physical_relations:
                    batch = event["batch"]
                    physical_edges[relation].append(
                        np.stack((indices(batch, "id_a"), indices(batch, "id_b")))
                    )
        if profile is not None:
            profile["event_decode_ns"] = time.perf_counter_ns() - decode_started

        relation_names, walk_groups = self._graph_edge_types(root_table, neighborhood)
        tables = {root_table, *node_fields}
        for endpoints in walk_groups.values():
            tables.update(endpoints)
        for name in relation_names:
            relation = self._relations[name]
            tables.update((relation.left_table, relation.right_table))

        nodes = {}
        identity_fetch_ns = 0
        feature_fetch_ns = 0
        feature_encode_ns = 0
        for table in sorted(tables):
            ids = np.concatenate(global_ids[table]) if global_ids[table] else []
            primary_key = self._tables[table].primary_key
            started = time.perf_counter_ns()
            batch = np.concatenate(owners[table]) if owners[table] else np.empty(0, dtype=np.int64)
            names = (use.field for use in node_fields[table].fields) if table in node_fields else ()
            requested = tuple(
                dict.fromkeys((*(() if primary_key is None else (primary_key,)), *names))
            )
            deferred = ()
            if deferred_projections is not None:
                computed = neighborhood.node_values.get(table, {})
                physical = tuple(name for name in requested if name not in computed)
                project = self._deferred_graph_fields(table, physical, encoders.get(table, {}))
                if project is not None:
                    deferred_projections[table] = np.asarray(ids, dtype=np.uint64), project
                    deferred = physical
                    requested = tuple(name for name in requested if name in computed)
            feature_arrays = self._graph_node_arrays(
                neighborhood,
                table,
                requested,
                ids,
                batch,
                root_ticks,
            )
            feature_fetch_ns += time.perf_counter_ns() - started
            started = time.perf_counter_ns()
            node_ids = (
                None
                if deferred
                else _graph_node_ids(
                    feature_arrays[primary_key]
                    if primary_key is not None
                    else self._pa.array(ids, type=self._pa.uint64())
                )
            )
            identity_fetch_ns += time.perf_counter_ns() - started
            started = time.perf_counter_ns()
            features = {}
            vectors = getattr(feature_arrays, "vectors", {})
            for field, binding in encoders.get(table, {}).items():
                if field in deferred:
                    features[field] = None
                    continue
                dtype = self._tables[table].columns.get(field)
                if (
                    field in vectors
                    and binding.destination is None
                    and isinstance(binding.encoder.config, Raw)
                    and binding.encoder.dtype == dtype
                ):
                    values, valid = vectors[field]
                    features[field] = {
                        "values": torch.from_numpy(values.reshape(-1, *dtype.shape)),
                        "valid": torch.from_numpy(valid),
                    }
                else:
                    values = feature_arrays[field]
                    if dtype is not None and dtype.name == "timestamp":
                        values = self._typed_array(values, dtype)
                    features[field] = binding.encode_arrow(values)
            nodes[table] = {
                "ids": node_ids,
                "batch": torch.from_numpy(batch),
                "features": features,
            }
            feature_encode_ns += time.perf_counter_ns() - started
        if profile is not None:
            profile.update(
                {
                    "identity_fetch_ns": identity_fetch_ns,
                    "feature_fetch_ns": feature_fetch_ns,
                    "feature_encode_ns": feature_encode_ns,
                }
            )

        topology_started = time.perf_counter_ns()
        logical_edges: dict[str, list[np.ndarray]] = defaultdict(list)
        for physical, logical in physical_relations.items():
            # Table names cannot distinguish the two ends of a self-relation.
            # The ingest mapping records direction relative to the declaration.
            aligned = physical == self._relation_mapping[logical]["forward"]
            pairs = physical_edges.get(physical, [])
            logical_edges[logical].extend(pairs if aligned else (part[::-1] for part in pairs))

        edges = {}
        for name in sorted(relation_names):
            relation = self._relations[name]
            pairs = logical_edges.get(name, [])
            edges[name] = {
                "index": (
                    torch.from_numpy(_first_occurrences(np.concatenate(pairs, axis=1)))
                    if pairs
                    else torch.empty((2, 0), dtype=torch.long)
                ),
                "source_type": relation.left_table,
                "destination_type": relation.right_table,
            }
        for name, data in self._walk_edge_batches(walk_groups, events).items():
            source, destination = walk_groups[name]
            # Tensor consumers can mutate their output. Keep Arrow-backed
            # buffers shared only for the explicit columnar representation.
            endpoints = np.stack([data.column(key).to_numpy() for key in ("source", "destination")])
            edges[name] = {
                "index": torch.from_numpy(endpoints).long(),
                "source_type": source,
                "destination_type": destination,
                "score": torch.from_numpy(
                    data.column("score").to_numpy(zero_copy_only=False, writable=True)
                ),
                "rank": torch.from_numpy(
                    data.column("rank").to_numpy(zero_copy_only=False, writable=True)
                ),
            }
        if profile is not None:
            profile["topology_assembly_ns"] = time.perf_counter_ns() - topology_started
        return {"nodes": nodes, "edges": edges}

    def _deferred_graph_fields(self, table, names, bindings):
        """Project stored raw vectors directly in the final order of shared candidate graphs."""
        runtime = getattr(self, "_runtime_batch", None)
        cache = None if runtime is None else runtime.metadata.get("_graph_feature_cache")
        definition = self._tables[table]
        pk, columns = definition.primary_key, definition.columns
        if (
            cache is None
            or pk is None
            or pk not in names
            or not columns[pk].integer
            or pk in bindings
            or len(names) < 2
        ):
            return None
        shapes = {}
        for name in names:
            if name == pk:
                continue
            binding = bindings.get(name)
            dtype = columns.get(name)
            if (
                dtype is None
                or not dtype.shape
                or binding is None
                or binding.destination is not None
                or not isinstance(binding.encoder.config, Raw)
                or binding.encoder.dtype != dtype
            ):
                return None
            shapes[name] = dtype.shape

        def project(dense_ids):
            if not len(dense_ids):
                empty = self._feature_arrays(table, (), names)
                return _graph_node_ids(empty[pk]), {
                    name: bindings[name].encode_arrow(empty[name]) for name in shapes
                }
            arrays = cache.read(
                (table, names),
                dense_ids,
                lambda selected: self._read_feature_arrays(table, selected, names),
                dense_count=self._contiguous_node_counts.get(table, 0),
                as_numpy=True,
            )
            keys, valid = arrays[pk]
            if keys.dtype == np.int64 and valid.all():
                public_ids = torch.from_numpy(keys)
            else:
                public_ids = _graph_node_ids(self._pa.array(keys, mask=~valid))
            return public_ids, {
                name: {
                    "values": torch.from_numpy(arrays[name][0].reshape(-1, *shape)),
                    "valid": torch.from_numpy(arrays[name][1]),
                }
                for name, shape in shapes.items()
            }

        return project

    def _feature_values(self, table: str, node_ids: Sequence[int], column: str) -> list[Any]:
        if not node_ids:
            return []
        return _arrow_values(self._feature_arrays(table, node_ids, (column,))[column])

    def _restore_feature_array(self, table: str, name: str, values: Any) -> Any:
        # DiskGraph transports decimals as strings; decode once per column,
        # before either scalar validation or Arrow encoding sees the values.
        dtype = self._tables[table].columns.get(name)
        if dtype is not None and dtype.shape:
            return self._typed_array(values, dtype)
        if (
            dtype is not None
            and dtype.name in {"decimal128", "decimal256"}
            and (
                self._pa.types.is_string(values.type) or self._pa.types.is_large_string(values.type)
            )
        ):
            return self._typed_array(values, dtype)
        return values

    def _feature_arrays(
        self,
        table: str,
        node_ids: Sequence[int],
        names: Sequence[str],
    ) -> dict[str, Any]:
        runtime = getattr(self, "_runtime_batch", None)
        if runtime is not None and table in runtime.raw_features:
            ids = runtime.graphs["main"].node_ids.get(table)
            if ids is not None and np.array_equal(ids.to_numpy(), np.asarray(node_ids)):
                data = self._pa.Table.from_batches(runtime.raw_features[table].record_batches)
                if all(name in data.column_names for name in names):
                    result = {}
                    for name in names:
                        column = data[name]
                        values = (
                            column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
                        )
                        result[name] = self._restore_feature_array(table, name, values)
                    return result
        if not names:
            return {}
        if not len(node_ids):
            columns = self._tables[table].columns or {}
            return {
                name: self._pa.nulls(0)
                if columns.get(name) is None
                else self._pa.array([], type=columns[name].to_arrow())
                for name in names
            }
        cache = None if runtime is None else runtime.metadata.get("_graph_feature_cache")
        if cache is not None:
            from kumo.pytorch.engines.graph_projection import cacheable_projection

            if cacheable_projection(self._tables[table].columns or {}, names):
                return cache.read(
                    (table, tuple(names)),
                    node_ids,
                    lambda selected: self._read_feature_arrays(table, selected, names),
                    dense_count=self._contiguous_node_counts.get(table, 0),
                )
        return self._read_feature_arrays(table, node_ids, names)

    def _read_feature_arrays(self, table, node_ids, names):
        if isinstance(node_ids, np.ndarray):
            node_ids = node_ids.tolist()
        read_batches = getattr(self._sampler, "_read_feature_batches", None)
        if read_batches is None:  # Older DiskGraph wheels expose the streaming interface.
            events = self._sampler.fetch_features(
                [{"node_type": table, "node_ids": list(node_ids), "feature_names": list(names)}]
            )
            batches = (event["batch"] for event in events if event["type"] == "feature")
        else:
            batches = read_batches(table, node_ids, names)
        chunks: dict[str, list[Any]] = {name: [] for name in names}
        for batch in batches:
            for name in names:
                index = batch.schema.get_field_index(name)
                if index < 0:
                    raise RuntimeError(f"DiskGraph returned no {name!r} feature for {table!r}")
                chunks[name].append(batch.column(index))
        result = {
            name: (
                parts[0]
                if len(parts) == 1
                else self._pa.concat_arrays(parts)
                if parts
                else self._pa.nulls(0)
            )
            for name, parts in chunks.items()
        }
        for name, values in result.items():
            if len(values) != len(node_ids):
                raise RuntimeError(
                    f"DiskGraph returned {len(values)} {name!r} values for "
                    f"{len(node_ids)} {table!r} nodes"
                )
            result[name] = self._restore_feature_array(table, name, values)
        return result

    @staticmethod
    def _column(batch: Any, name: str) -> list[int]:
        index = batch.schema.get_field_index(name)
        return [int(value) for value in batch.column(index).to_pylist()]


class _SequenceOutput:
    def __init__(
        self,
        kind: str,
        logical_name: str,
        spec: EventSpec | RowTarget,
        primary_key: str | None,
        order: str = "ascending",
    ) -> None:
        self.kind = kind
        self.logical_name = logical_name
        self.spec = spec
        self.primary_key = primary_key
        self.order = order


class _CompiledTemporalPlan:
    def __init__(
        self,
        plan: Mapping[str, Any],
        sequences: Mapping[str, _SequenceOutput],
    ) -> None:
        self.plan = plan
        self.sequences = sequences


class _TemporalPlanCompiler:
    """Translate kumo-pytorch's row contract into DiskGraph's small physical query plan."""

    def __init__(self, source: DiskGraphSource) -> None:
        self.source = source
        self.root_table = ""
        self.frames: list[dict[str, Any]] = []
        self.frames_by_rows: dict[Rows, dict[str, Any]] = {}
        self.sequences: list[dict[str, Any]] = []
        self.sequence_outputs: dict[str, _SequenceOutput] = {}
        self.aggregates: list[dict[str, Any]] = []

    def compile(
        self,
        spec: SampleSpec,
        *,
        event_orders: Mapping[str, Sequence[str]] | None = None,
        candidate_windows=None,
    ) -> _CompiledTemporalPlan:
        self.root_table = spec.entity.table
        bound = getattr(self.source, "_materialized_values", None)
        for name, expression in spec.entity_values.items():
            if name in getattr(bound, "features", {}):
                continue
            if isinstance(expression, (Aggregate, Compare)):
                self._aggregate(
                    f"entity:{name}",
                    expression.left if isinstance(expression, Compare) else expression,
                )
        for name, event in spec.events.items():
            orders = (None,) if event_orders is None else event_orders.get(name, ("ascending",))
            for index, order in enumerate(orders):
                native_name = (
                    f"event:{name}" if index == 0 else f"event-order:{len(self.sequences)}"
                )
                self._sequence(native_name, "event", name, event, output_order=order)
        for name, target in spec.targets.items():
            if name in getattr(bound, "targets", {}):
                continue
            if isinstance(target, (Aggregate, Compare)):
                self._aggregate(
                    f"target:{name}", target.left if isinstance(target, Compare) else target
                )
            elif isinstance(target, RowTarget):
                self._sequence(f"target:{name}", "row_target", name, target)
        if candidate_windows:
            # Share unbounded model sequences. Separate capped or aggregate-only
            # frames retain native late projection and numeric aggregation kernels.
            unbounded = {seq["frame"] for seq in self.sequences if seq["limit"] is None}
            for name, (event, _) in candidate_windows.items():
                existing = self.frames_by_rows.get(event.rows)
                if existing is not None and existing["name"] not in unbounded:
                    del self.frames_by_rows[event.rows]
                self._sequence(name, "draw", name, event)
        frames = [
            {
                key: (sorted(value) if key == "columns" else value)
                for key, value in frame.items()
                if key != "destination_type"
            }
            for frame in self.frames
        ]
        return _CompiledTemporalPlan(
            {
                "frames": frames,
                "sequences": self.sequences,
                "aggregates": self.aggregates,
            },
            self.sequence_outputs,
        )

    def _sequence(
        self,
        native_name: str,
        kind: str,
        logical_name: str,
        spec: EventSpec | RowTarget,
        *,
        output_order: str | None = None,
    ) -> None:
        frame, destination = self._frame(spec.rows)
        primary_key = self.source._tables[destination].primary_key
        columns = [primary_key] if primary_key is not None and kind != "draw" else []
        for field in spec.fields.values():
            if isinstance(field, Field) and field.column is not None:
                self._physical_column(frame, destination, field.column)
                if field.column not in columns:
                    columns.append(field.column)
        if isinstance(spec, EventSpec):
            order = spec.order
            limit = spec.limit
        else:
            order = "ascending" if spec.selection == "first" else "descending"
            limit = 1
        self.sequences.append(
            {
                "name": native_name,
                "frame": frame["name"],
                "columns": columns,
                "order": order,
                "limit": limit,
            }
        )
        if output_order is not None:
            self.sequences[-1]["output_order"] = output_order
        if kind != "draw":
            self.sequence_outputs[native_name] = _SequenceOutput(
                kind,
                logical_name,
                spec,
                primary_key,
                output_order or "ascending",
            )

    def _aggregate(self, native_name: str, spec: Aggregate) -> None:
        frame, groups, available, destination = self._source(spec.source)
        if spec.column is not None:
            if spec.column not in available:
                raise ValueError(
                    f"aggregate {native_name!r} references unavailable column {spec.column!r}"
                )
            if not groups:
                self._physical_column(frame, destination, spec.column)
        self.aggregates.append(
            {
                "name": native_name,
                "frame": frame["name"],
                "groups": groups,
                "operation": spec.operation,
                "column": spec.column,
                "sum_type": spec.dtype.name
                if spec.operation == "sum" and spec.dtype.integer
                else None,
            }
        )

    def _source(
        self,
        source: Rows | GroupBy,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], set[str], str]:
        if isinstance(source, Rows):
            frame, destination = self._frame(source)
            return frame, [], set(self.source._tables[destination].columns), destination

        frame, groups, available, destination = self._source(source.source)
        missing_keys = set(source.keys) - available
        if missing_keys:
            raise ValueError(f"group-by references unavailable keys {sorted(missing_keys)}")
        values = []
        for name, reduction in source.values.items():
            if reduction.column is not None and reduction.column not in available:
                raise ValueError(
                    f"group-by reduction {name!r} references unavailable column "
                    f"{reduction.column!r}"
                )
            values.append(
                {
                    "name": name,
                    "operation": reduction.operation,
                    "column": reduction.column,
                    "sum_type": reduction.dtype.name
                    if reduction.operation == "sum" and reduction.dtype.integer
                    else None,
                }
            )
        if not groups:
            for column in source.keys:
                self._physical_column(frame, destination, column)
            for reduction in source.values.values():
                if reduction.column is not None:
                    self._physical_column(frame, destination, reduction.column)
        groups.append({"keys": list(source.keys), "values": values})
        return frame, groups, set(source.keys) | set(source.values), destination

    def _frame(self, rows: Rows) -> tuple[dict[str, Any], str]:
        existing = self.frames_by_rows.get(rows)
        if existing is not None:
            return existing, str(existing["destination_type"])

        current = self.root_table
        path = []
        for relation_name in rows.path:
            relation = self.source._relations[relation_name]
            if current == relation.left_table:
                direction = "forward"
                destination = relation.right_table
            elif current == relation.right_table:
                direction = "reverse"
                destination = relation.left_table
            else:
                raise ValueError(f"relation {relation_name!r} cannot be followed from {current!r}")
            path.append(
                {
                    "relation": self.source._relation_mapping[relation_name][direction],
                    "destination_type": destination,
                }
            )
            current = destination

        clock = (
            rows.time.column if rows.time is not None else table_clock(self.source._tables[current])
        )
        if clock is not None and clock not in self.source._tables[current].columns:
            raise ValueError(f"table {current!r} has no temporal column {clock!r}")
        is_edge_table = (
            len(rows.path) == 1
            and self.source._relation_mapping[rows.path[0]].get("edge_table") == current
        )
        frame = {
            "name": f"frame:{len(self.frames)}",
            "root_type": self.root_table,
            "path": path,
            "time_column": clock,
            "cutoff_unit": getattr(self.source, "_clock", "seconds"),
            "start_seconds": rows.time.start
            if clock is not None and rows.time is not None
            else None,
            "stop_seconds": rows.time.stop
            if clock is not None and rows.time is not None
            else 0
            if clock is not None
            else None,
            "distinct": False if is_edge_table else rows.distinct,
            "columns": set(),
            # Kept only while compiling; stripped below.
            "destination_type": current,
        }
        self.frames.append(frame)
        self.frames_by_rows[rows] = frame
        return frame, current

    def _physical_column(
        self,
        frame: dict[str, Any],
        destination: str,
        column: str,
    ) -> None:
        if column not in self.source._tables[destination].columns:
            raise ValueError(f"table {destination!r} has no column {column!r}")
        frame["columns"].add(column)


def _sort_value(value: Any) -> tuple[str, str]:
    return type(value).__name__, repr(value)


def _graph_node_ids(values):
    import pyarrow as pa
    import pyarrow.compute as pc

    if not len(values):
        return torch.empty(0, dtype=torch.long)
    if not values.null_count and (
        pa.types.is_integer(values.type) or pa.types.is_boolean(values.type)
    ):
        if pa.types.is_uint64(values.type) and (largest := pc.max(values).as_py()) >= 2**63:
            raise ValueError(f"Overflow: uint64 node ID {largest} does not fit in int64")
        return torch.from_numpy(
            values.cast(pa.int64()).to_numpy(zero_copy_only=False, writable=True)
        )
    raw = values.to_pylist()
    return (
        torch.tensor(raw, dtype=torch.long)
        if all(isinstance(value, int) for value in raw)
        else tuple(raw)
    )


def _first_occurrences(pairs: np.ndarray) -> np.ndarray:
    """Drop repeated ``(source, destination)`` columns, keeping each first one in order.

    Node indices are disjoint per sample, so this deduplicates per sample.
    """

    if pairs.shape[1] < 2:
        return pairs
    lowest, source_max, width = int(pairs.min()), int(pairs[0].max()), int(pairs[1].max()) + 1
    if lowest >= 0 and (source_max + 1) * width < 2**63:
        source, destination = pairs.astype(np.int64, copy=False)
        _, first = np.unique(source * width + destination, return_index=True)
    else:
        _, first = np.unique(pairs, axis=1, return_index=True)
    if first.size == pairs.shape[1]:
        return pairs
    return np.ascontiguousarray(pairs[:, np.sort(first)])


register_engine(DiskGraphEngine.name, DiskGraphEngine)
