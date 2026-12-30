# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal, anchor-independent DiskGraph index creation for ``prepare()``."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from kumo.pytorch.column_stats import StatRequest, stats_request
from kumo.pytorch.contract._frozen import FrozenMapping
from kumo.pytorch.contract.dtypes import DType
from kumo.pytorch.contract.schema import DataSchema, RelationSpec, table_clock
from kumo.pytorch.dataset import (
    Dataset,
    Parquet,
    _can_coerce_to_int64,
    _float_integer_hint,
    _MissingParquetColumns,
)
from kumo.pytorch.engines.unsupported import DISKGRAPH_UNSUPPORTED
from kumo.pytorch.parquet_sources import open_parquet_file, parquet_objects

_MANIFEST = "index_manifest.json"
_MANIFEST_VERSION = 3


@dataclass(frozen=True)
class _DiskGraphIndex:
    """Internal handle to a persistent DiskGraph index."""

    path: str
    manifest: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", str(Path(self.path).resolve()))
        object.__setattr__(self, "manifest", FrozenMapping(dict(self.manifest)))

    @classmethod
    def open(cls, path: str | Path) -> _DiskGraphIndex:
        root = Path(path).resolve()
        manifest_path = root / _MANIFEST
        if not manifest_path.is_file():
            raise ValueError(
                f"{root} is missing the DiskGraph index manifest {_MANIFEST!r}; "
                "remove the directory to rebuild the index"
            )
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("manifest_version") != _MANIFEST_VERSION:
            raise ValueError(
                f"unsupported DiskGraph index manifest version {manifest.get('manifest_version')!r}"
            )
        if not (root / "index_metadata.json").is_file():
            raise ValueError(f"{root} is missing DiskGraph index_metadata.json")
        return cls(str(root), manifest)

    def validate_binding(
        self,
        schema: DataSchema,
        dataset: Dataset,
        *,
        forbidden_edge_tables: Collection[str] = (),
    ) -> None:
        expected_schema = _fingerprint(_schema_payload(schema))
        expected_dataset = _fingerprint(_dataset_payload(dataset))
        if self.manifest.get("schema_fingerprint") != expected_schema:
            raise ValueError("DiskGraph index was materialized from a different schema")
        if self.manifest.get("dataset_fingerprint") != expected_dataset:
            raise ValueError("DiskGraph index was materialized from a different dataset")
        stored_edge_tables = set(self.manifest.get("edge_tables", ()))
        if conflict := sorted(stored_edge_tables & set(forbidden_edge_tables)):
            raise ValueError(
                f"DiskGraph index lowered edge table(s) {conflict} required as node table(s) "
                "by this contract"
            )


def ensure_diskgraph_index(
    schema: DataSchema,
    dataset: Dataset,
    destination: str | Path,
    *,
    num_shards: int = 1,
    num_threads: int | None = None,
    dataset_name: str = "default",
    column_stats: tuple[Sequence[StatRequest], Sequence[int | None]] | None = None,
    index_build_id: str | None = None,
    edge_tables: Collection[str] = (),
    forbidden_edge_tables: Collection[str] = (),
) -> _DiskGraphIndex:
    """Reuse or build the base index while opening a DiskGraph engine.

    Accepts local and S3 Parquet with optional column renames and PK/FK relations
    with exactly one primary-key side.
    A matching index is reused. An incompatible or incomplete index is never
    overwritten.
    An ingest also computes ``column_stats``: requests at cutoffs in epoch nanoseconds.
    """

    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if num_threads is not None and num_threads <= 0:
        raise ValueError("num_threads must be positive when supplied")
    if not dataset_name:
        raise ValueError("dataset_name must be non-empty")

    output = Path(destination).resolve()
    if output.exists():
        artifact = _DiskGraphIndex.open(output)
        if index_build_id is not None:
            metadata = json.loads((output / "index_metadata.json").read_text())
            if metadata.get("index_build_id") != index_build_id:
                raise ValueError("index build ID mismatch")
        artifact.validate_binding(
            schema,
            dataset,
            forbidden_edge_tables=forbidden_edge_tables,
        )
        _warn_dropped_rows(output)
        return artifact
    output.parent.mkdir(parents=True, exist_ok=True)

    diskgraph = _import_diskgraph()
    physical_snapshot = _dataset_payload(dataset)
    lowered = tuple(sorted(set(edge_tables)))
    config, relation_mapping, source_types = _compile_diskgraph_config(
        schema,
        dataset,
        num_shards=num_shards,
        dataset_name=dataset_name,
        physical_snapshot=physical_snapshot,
        edge_tables=lowered,
    )
    config_json = json.dumps(config, sort_keys=True, separators=(",", ":"))
    stats_options = {}
    if column_stats is not None:
        requests, cutoffs = column_stats
        clock = config.get("timestamp_unit", "seconds")
        ticks = list(
            dict.fromkeys(
                None
                if cutoff is None
                else diskgraph.convert_ticks(cutoff, "nanoseconds", clock, rounding="floor")
                for cutoff in cutoffs
            )
        )
        request = stats_request(requests, ticks, clock)
        stats_options = {"cutoff_col_stats": json.dumps(request)}
    started = time.perf_counter()
    thread_options = (
        {}
        if num_threads is None
        else {
            "context_threads": num_threads,
            "encode_threads": num_threads,
            "pk_map_threads": num_threads,
            "edges_map_threads": num_threads,
            "index_threads": num_threads,
        }
    )
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        build = Path(temporary) / "index"
        diskgraph.ingest(
            config_json,
            str(build),
            col_stats=False,
            cat_count_strategy="none",
            **stats_options,
            **thread_options,
            **({"index_build_id": index_build_id} if index_build_id is not None else {}),
        )
        elapsed = time.perf_counter() - started
        if _dataset_payload(dataset) != physical_snapshot:
            raise ValueError("Parquet files changed while DiskGraph was ingesting them")

        manifest = {
            "manifest_version": _MANIFEST_VERSION,
            "artifact_kind": "diskgraph_base_index",
            "schema_fingerprint": _fingerprint(_schema_payload(schema)),
            "dataset_fingerprint": _fingerprint(physical_snapshot),
            "config_fingerprint": hashlib.sha256(config_json.encode()).hexdigest(),
            "relation_mapping": relation_mapping,
            "column_types": {
                table.name: {name: dtype.to_dict() for name, dtype in table.columns.items()}
                for table in sorted(schema.tables, key=lambda value: value.name)
            },
            "source_types": source_types,
            "num_shards": num_shards,
            "ingest_seconds": elapsed,
        }
        if lowered:
            manifest["edge_tables"] = list(lowered)
        s3_objects = {
            name: snapshot["files"]
            for name, snapshot in physical_snapshot.items()
            if snapshot["path"].startswith("s3://")
        }
        if s3_objects:
            manifest["s3_objects"] = s3_objects
        (build / _MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        if output.exists():
            raise FileExistsError(f"DiskGraph index appeared during ingest: {output}")
        build.rename(output)
    _warn_dropped_rows(output)
    return _DiskGraphIndex(str(output), manifest)


def structural_edge_tables(
    schema: DataSchema,
) -> dict[str, tuple[tuple[RelationSpec, str, str], tuple[RelationSpec, str, str]]]:
    """Keyless tables participating in exactly two distinct-column FK relations to keyed tables."""
    tables = {table.name: table for table in schema.tables}
    incident: dict[str, list[RelationSpec]] = {table.name: [] for table in schema.tables}
    for relation in schema.relations:
        if relation.left_table in incident:
            incident[relation.left_table].append(relation)
        if relation.right_table in incident and relation.right_table != relation.left_table:
            incident[relation.right_table].append(relation)
        elif relation.right_table == relation.left_table and relation.left_table in incident:
            incident[relation.left_table].append(relation)

    candidates: dict[
        str, tuple[tuple[RelationSpec, str, str], tuple[RelationSpec, str, str]]
    ] = {}
    for table in schema.tables:
        if table.primary_key is not None:
            continue
        rels = incident[table.name]
        if len(rels) != 2:
            continue
        parsed: list[tuple[str, str, RelationSpec, str]] = []
        valid = True
        for relation in rels:
            if relation.left_table not in tables or relation.right_table not in tables:
                valid = False
                break
            try:
                fkey_table, fkey_column, pk_table, _ = _foreign_key(relation, tables)
            except ValueError:
                valid = False
                break
            if (
                fkey_table != table.name
                or pk_table == table.name
                or tables[pk_table].primary_key is None
            ):
                valid = False
                break
            parsed.append((fkey_column, relation.name, relation, pk_table))
        if not valid:
            continue
        parsed.sort(key=lambda item: (item[0], item[1]))
        (src_col, _, src_rel, src_ref), (dst_col, _, dst_rel, dst_ref) = parsed
        if src_col == dst_col:
            continue
        candidates[table.name] = ((src_rel, src_col, src_ref), (dst_rel, dst_col, dst_ref))
    return candidates


def _warn_dropped_rows(root: Path) -> None:
    stats_file = root / "ingest_stats.json"
    if not stats_file.is_file():
        return
    stats = json.loads(stats_file.read_text()).get("stats", {})
    dropped = {
        table: count for table, count in stats.get("dropped_rows_counts", {}).items() if count
    }
    if dropped:
        warnings.warn(
            f"DiskGraph index {root} dropped source rows {dropped}; rows with NULL "
            "table clocks are excluded. Counts may include other ingest rejections; "
            "see ingest_stats.json.",
            UserWarning,
            stacklevel=3,
        )
    oversized = {
        table: count for table, count in stats.get("oversized_rows_counts", {}).items() if count
    }
    if oversized:
        warnings.warn(
            f"DiskGraph index {root} has rows over the 64 MiB node-data limit {oversized}; "
            "their features are stored as null.",
            UserWarning,
            stacklevel=3,
        )


def _import_diskgraph():
    try:
        import diskgraph
    except ImportError as error:  # pragma: no cover - depends on optional installation
        raise ImportError(
            "DiskGraph materialization requires the optional 'diskgraph' Python package"
        ) from error
    return diskgraph


def _compile_diskgraph_config(
    schema: DataSchema,
    dataset: Dataset,
    *,
    num_shards: int,
    dataset_name: str,
    physical_snapshot: Mapping[str, Any] | None = None,
    edge_tables: Collection[str] = (),
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    try:
        import pyarrow as pa
    except ImportError as error:  # pragma: no cover - installed with DiskGraph
        raise ImportError("DiskGraph materialization requires pyarrow") from error

    tables = {table.name: table for table in schema.tables}
    lowered_set = set(edge_tables)
    structural = structural_edge_tables(schema) if lowered_set else {}
    if invalid := sorted(lowered_set - set(structural)):
        raise ValueError(f"table(s) {invalid} do not qualify for DiskGraph edge_table lowering")
    configs: dict[str, dict[str, Any]] = {}
    source_types: dict[str, Any] = {}
    for table in sorted(schema.tables, key=lambda value: value.name):
        source = dataset.tables.get(table.name)
        if not isinstance(source, Parquet):
            kind = None if source is None else source.kind
            raise TypeError(
                f"DiskGraph materialization requires Parquet for table {table.name!r}, got {kind!r}"
            )
        files = (
            physical_snapshot[table.name]["files"]
            if physical_snapshot is not None
            else _source_files(source)
        )
        schemas = {}
        for item in files:
            path = item["path"]
            try:
                with open_parquet_file(item) as parquet:
                    schemas[path] = parquet.schema_arrow
            except Exception as error:
                raise ValueError(
                    f"table {table.name!r}: cannot read Parquet schema from {path}: {error}"
                ) from error
        try:
            binding = source._bind_columns(
                tuple(table.columns),
                file_columns={path: schema.names for path, schema in schemas.items()},
            )
        except _MissingParquetColumns as error:
            raise ValueError(f"Parquet table {table.name!r} in {error.path!r} {error}") from error
        except (ValueError, OSError) as error:
            raise ValueError(f"bind {table.name} {error}") from error
        source_types[table.name] = {}
        for path, physical in schemas.items():
            source_types[table.name][path] = {}
            for name, declared in table.columns.items():
                actual = physical.field(binding[name]).type
                try:
                    resolved = DType.from_arrow(actual, shape=declared.shape)
                except (ValueError, TypeError) as error:
                    raise DISKGRAPH_UNSUPPORTED["DG-NESTED-COLUMN"].error(
                        f"bind {table.name}.{name} in {path!r}: "
                        f"unsupported physical type {actual} ({error}); "
                        f"provide a column matching {declared!r}"
                    ) from error
                if declared.temporal and pa.types.is_integer(actual):
                    raise DISKGRAPH_UNSUPPORTED["DG-INT64-CLOCK"].error(
                        f"bind {table.name}.{name} in {path!r}: declared {declared!r}, "
                        f"physical {actual} resolves to {resolved!r}"
                    )
                if (
                    resolved != declared
                    and not (resolved.name == declared.name == "timestamp")
                    and not _can_coerce_to_int64(resolved, declared)
                ):
                    raise ValueError(
                        f"bind {table.name}.{name} in {path!r}: declared {declared!r}, "
                        f"physical {actual} resolves to {resolved!r}; supply matching typed data"
                        + _float_integer_hint(resolved, declared)
                    )
                source_types[table.name][path][name] = str(actual)
        configs[table.name] = {
            "name": table.name,
            "columns": [
                {
                    "name": name,
                    **({"source_name": binding[name]} if binding[name] != name else {}),
                    **_feature_dtype(pa, dtype),
                }
                for name, dtype in sorted(table.columns.items())
            ],
            "source": (
                {"type": "object_store_parquet", "objects": files, "auth_profile": "ambient"}
                if source.path.startswith("s3://")
                else {"type": "parquet", "paths": [item["path"] for item in files]}
            ),
            "fkeys": [],
        }
        if table.primary_key is not None:
            configs[table.name]["primary_key"] = table.primary_key
        clock = table_clock(table)
        if clock is not None:
            configs[table.name]["create_time"] = clock

    relation_mapping: dict[str, dict[str, Any]] = {}
    lowered_relations: set[str] = set()
    for table_name in sorted(lowered_set):
        (src_rel, src_col, src_ref), (dst_rel, dst_col, dst_ref) = structural[table_name]
        edge_spec: dict[str, Any] = {
            "src_fk": {"edge_column": src_col, "ref_table": src_ref},
            "dst_fk": {"edge_column": dst_col, "ref_table": dst_ref},
        }
        edge_dir = _time_direction(tables[table_name])
        if edge_dir is not None:
            edge_spec["forward"] = edge_dir
            edge_spec["reverse"] = edge_dir
        else:
            if (fwd_dir := _time_direction(tables[dst_ref])) is not None:
                edge_spec["forward"] = fwd_dir
            if (rev_dir := _time_direction(tables[src_ref])) is not None:
                edge_spec["reverse"] = rev_dir
        configs[table_name]["edge_table"] = edge_spec

        fwd_phys = f"edge_{table_name}_src_to_dst"
        rev_phys = f"edge_{table_name}_dst_to_src"
        for rel, col, role, peer_ref, enter_phys, exit_phys in (
            (src_rel, src_col, "src", dst_ref, fwd_phys, rev_phys),
            (dst_rel, dst_col, "dst", src_ref, rev_phys, fwd_phys),
        ):
            lowered_relations.add(rel.name)
            left_is_edge = rel.left_table == table_name
            relation_mapping[rel.name] = {
                "left_table": rel.left_table,
                "right_table": rel.right_table,
                "forward": exit_phys if left_is_edge else enter_phys,
                "reverse": enter_phys if left_is_edge else exit_phys,
                "edge_table": table_name,
                "edge_role": role,
                "edge_column": col,
                "peer_table": peer_ref,
            }

    for relation in sorted(schema.relations, key=lambda value: value.name):
        if relation.name in lowered_relations:
            continue
        fkey_table, fkey_column, pk_table, logical_forward_is_physical = _foreign_key(
            relation, tables
        )
        pk_column = tables[pk_table].primary_key
        base = f"{fkey_table}_{fkey_column}_to_{pk_table}_{pk_column}"
        forward_time = _time_direction(tables[pk_table])
        reverse_time = _time_direction(tables[fkey_table])
        fkey: dict[str, Any] = {
            "src_column": fkey_column,
            "dst_table": pk_table,
            "bidirectional": True,
        }
        if forward_time is not None:
            fkey["forward"] = forward_time
        if reverse_time is not None:
            fkey["reverse"] = reverse_time
        configs[fkey_table]["fkeys"].append(fkey)

        physical_forward = base if logical_forward_is_physical else f"{base}_reverse"
        physical_reverse = f"{base}_reverse" if logical_forward_is_physical else base
        relation_mapping[relation.name] = {
            "left_table": relation.left_table,
            "right_table": relation.right_table,
            "forward": physical_forward,
            "reverse": physical_reverse,
        }

    return (
        {
            "dataset_name": dataset_name,
            "tables": [configs[name] for name in sorted(configs)],
            "num_shards": num_shards,
            "edge_format": "binary",
            # Keep declared event precision in the shared graph clock. Whole-
            # second schemas retain the historical seconds default.
            "timestamp_unit": {
                "s": "seconds",
                "ms": "milliseconds",
                "us": "microseconds",
                "ns": "nanoseconds",
            }[
                max(
                    (
                        dtype.unit
                        for table in schema.tables
                        for dtype in table.columns.values()
                        if dtype.name == "timestamp"
                    ),
                    key={"s": 0, "ms": 1, "us": 2, "ns": 3}.get,
                    default="s",
                )
            ],
        },
        relation_mapping,
        source_types,
    )


def _foreign_key(
    relation: RelationSpec,
    tables: Mapping[str, Any],
) -> tuple[str, str, str, bool]:
    left_is_pk = relation.left_key == tables[relation.left_table].primary_key
    right_is_pk = relation.right_key == tables[relation.right_table].primary_key
    if left_is_pk == right_is_pk:
        raise ValueError(
            f"relation {relation.name!r} must have exactly one primary-key side for "
            "DiskGraph materialization"
        )
    if right_is_pk:
        return relation.left_table, relation.left_key, relation.right_table, True
    return relation.right_table, relation.right_key, relation.left_table, False


def _time_direction(table: Any) -> dict[str, Any] | None:
    clock = table_clock(table)
    if clock is None:
        return None
    return {
        "time": {
            "table": table.name,
            "column": clock,
            "unit": "s",
        }
    }


def _feature_dtype(pa: Any, declared: DType) -> dict[str, Any]:
    dtype = declared.to_arrow()
    if declared.shape:
        # The equal-width signed rowpack codec preserves the bits of unsigned elements.
        native = declared.name.removeprefix("u")
        return {
            "ingested_dtype": f"{native}_array",
            "fixed_len": dtype.list_size,
            "semantic_type": "tensor",
        }
    return _diskgraph_dtype(pa, dtype)


def _diskgraph_dtype(pa: Any, dtype: Any) -> dict[str, Any]:
    simple = (
        (pa.int8(), "int8"),
        (pa.int16(), "int16"),
        (pa.int32(), "int32"),
        (pa.int64(), "int64"),
        (pa.uint8(), "u_int8"),
        (pa.uint16(), "u_int16"),
        (pa.uint32(), "u_int32"),
        (pa.uint64(), "u_int64"),
        (pa.float32(), "float32"),
        (pa.float64(), "float64"),
        (pa.bool_(), "bool"),
        (pa.string(), "string"),
        (pa.binary(), "bytes"),
        (pa.date32(), "date"),
    )
    for arrow_type, name in simple:
        if dtype == arrow_type:
            return {"ingested_dtype": name}
    if pa.types.is_timestamp(dtype):
        return {"ingested_dtype": "timestamp"}
    if pa.types.is_decimal128(dtype):
        return {
            "ingested_dtype": "decimal128",
            "precision": dtype.precision,
            "scale": dtype.scale,
        }
    if pa.types.is_decimal256(dtype):
        return {
            "ingested_dtype": "decimal256",
            "precision": dtype.precision,
            "scale": dtype.scale,
        }
    raise TypeError(f"unsupported Parquet type for DiskGraph materialization: {dtype}")


def _schema_payload(schema: DataSchema) -> dict[str, Any]:
    return {
        "tables": [
            {
                "name": table.name,
                "primary_key": table.primary_key,
                "columns": {name: dtype.to_dict() for name, dtype in sorted(table.columns.items())},
                "time_column": table_clock(table),
            }
            for table in sorted(schema.tables, key=lambda value: value.name)
        ],
        "relations": [
            asdict(relation) for relation in sorted(schema.relations, key=lambda value: value.name)
        ],
    }


def _source_files(source: Parquet) -> list[dict[str, Any]]:
    if "://" in source.path and not source.path.startswith("s3://"):
        raise DISKGRAPH_UNSUPPORTED["DG-REMOTE-PARQUET"].error(
            "DiskGraph Parquet sources require a local path or s3:// URI"
        )
    return parquet_objects(source.path)


def _dataset_payload(dataset: Dataset) -> dict[str, Any]:
    payload = {}
    for name, source in sorted(dataset.tables.items()):
        if not isinstance(source, Parquet):
            raise TypeError("DiskGraph index provenance only supports Parquet datasets")
        payload[name] = {**source.to_dict(), "files": _source_files(source)}
    return payload


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()
