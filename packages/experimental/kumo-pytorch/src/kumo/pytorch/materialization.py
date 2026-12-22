# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal, anchor-independent DiskGraph index creation for ``prepare()``."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import tempfile
import time
import warnings
from collections.abc import Mapping, Sequence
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
    _local_parquet_files,
    _MissingParquetColumns,
)
from kumo.pytorch.engines.unsupported import DISKGRAPH_UNSUPPORTED

_MANIFEST = "index_manifest.json"
_MANIFEST_VERSION = 3
_INDEX_METADATA = "index_metadata.json"
_INDEX_METADATA_V2 = "index_metadata.v2.json"
_VERSIONS_MANIFEST = Path("versions") / "manifest.json"
_EDGE_VERSIONS_MANIFEST = Path("versions") / "_edges" / "manifest.json"
_DEFAULT_MAX_VERSIONS_PER_NODE = 50
_SUPPORTED_REQUIRED_FEATURES = frozenset({"versions/v2", "edge_versions/v1"})
_HISTORY_TABLE_KINDS = ("audit_log", "snapshots", "scd2")


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot open DiskGraph metadata {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"DiskGraph metadata {path} must be an object")
    return value


def read_index_metadata(root: str | Path) -> dict[str, Any]:
    """Read DiskGraph index metadata, following v2 stubs fail-closed."""
    directory = Path(root).resolve()
    metadata_path = directory / _INDEX_METADATA
    if not metadata_path.is_file():
        raise ValueError(f"{directory} is missing DiskGraph {_INDEX_METADATA}")
    metadata = _read_json_object(metadata_path)
    if "metadata_file" not in metadata:
        if (directory / _INDEX_METADATA_V2).is_file():
            raise ValueError(
                f"{directory} contains {_INDEX_METADATA_V2} but {_INDEX_METADATA} "
                "does not declare 'metadata_file'"
            )
        return metadata
    metadata_file = metadata["metadata_file"]
    if metadata_file != _INDEX_METADATA_V2:
        raise ValueError(
            f"unsupported DiskGraph metadata redirect {metadata_file!r} in {metadata_path}"
        )
    v2_path = directory / _INDEX_METADATA_V2
    if not v2_path.is_file():
        raise ValueError(f"{directory} is missing DiskGraph {_INDEX_METADATA_V2}")
    v2 = _read_json_object(v2_path)
    for field in ("index_build_id", "timestamp_unit", "required_features"):
        if field in metadata and v2.get(field) != metadata[field]:
            raise ValueError(
                f"inconsistent DiskGraph metadata field {field!r} between "
                f"{_INDEX_METADATA} and {_INDEX_METADATA_V2}"
            )
    return v2


def read_versioned_info(root: str | Path) -> tuple[frozenset[str], frozenset[str]]:
    """Verify temporal-history sidecars fail-closed and return versioned tables/relations."""
    directory = Path(root).resolve()
    metadata = read_index_metadata(directory)
    raw = metadata.get("required_features")
    if raw is None:
        required_features: set[str] = set()
    elif isinstance(raw, list) and all(isinstance(feature, str) for feature in raw):
        required_features = set(raw)
    else:
        raise ValueError(
            f"DiskGraph metadata 'required_features' must be a list of strings, got {raw!r}"
        )
    unknown_features = sorted(required_features - _SUPPORTED_REQUIRED_FEATURES)
    if unknown_features:
        raise ValueError(
            f"DiskGraph index requires unsupported feature(s) {unknown_features!r} "
            f"(supported: {sorted(_SUPPORTED_REQUIRED_FEATURES)!r})"
        )
    diskgraph = _import_diskgraph()
    diskgraph.versioned_tables_info(str(directory))

    expected_build_id = metadata.get("index_build_id")
    expected_unit = metadata.get("timestamp_unit", "seconds")

    def _verify_sidecar_header(payload: Mapping[str, Any], manifest_path: Path) -> None:
        sidecar_build_id = payload.get("base_index_build_id")
        if expected_build_id is not None and sidecar_build_id != expected_build_id:
            raise ValueError(
                f"{manifest_path} base_index_build_id {sidecar_build_id!r} does not match "
                f"index metadata index_build_id {expected_build_id!r}"
            )
        sidecar_unit = payload.get("timestamp_unit")
        if sidecar_unit != expected_unit:
            raise ValueError(
                f"{manifest_path} timestamp_unit {sidecar_unit!r} does not match "
                f"index metadata timestamp_unit {expected_unit!r}"
            )

    versioned_tables: set[str] = set()
    versions_manifest = directory / _VERSIONS_MANIFEST
    if versions_manifest.is_file():
        payload = _read_json_object(versions_manifest)
        _verify_sidecar_header(payload, versions_manifest)
        tables = payload.get("tables")
        if not isinstance(tables, Mapping):
            raise ValueError(f"{versions_manifest} must contain a 'tables' object")
        if "versions/v2" in required_features and not tables:
            raise ValueError(
                f"index requires feature 'versions/v2' but {versions_manifest} declares no tables"
            )
        versioned_tables.update(str(name) for name in tables)
    elif "versions/v2" in required_features:
        raise ValueError(
            f"index requires feature 'versions/v2' but {versions_manifest} is missing"
        )

    versioned_relations: set[str] = set()
    edge_manifest = directory / _EDGE_VERSIONS_MANIFEST
    if edge_manifest.is_file():
        payload = _read_json_object(edge_manifest)
        _verify_sidecar_header(payload, edge_manifest)
        relations = payload.get("relations")
        if not isinstance(relations, Mapping):
            raise ValueError(f"{edge_manifest} must contain a 'relations' object")
        if "edge_versions/v1" in required_features and not relations:
            raise ValueError(
                f"index requires feature 'edge_versions/v1' but {edge_manifest} "
                "declares no relations"
            )
        versioned_relations.update(str(name) for name in relations)
    elif "edge_versions/v1" in required_features:
        raise ValueError(
            f"index requires feature 'edge_versions/v1' but {edge_manifest} is missing"
        )

    return frozenset(versioned_tables), frozenset(versioned_relations)


def _validate_history_options(
    *,
    history_mode: str,
    allow_mutable_fkeys: bool,
    max_versions_per_node: int | None,
    mem_budget_mb: int | None,
) -> None:
    if history_mode != "versions":
        raise ValueError(f"history_mode must be 'versions', got {history_mode!r}")
    if not isinstance(allow_mutable_fkeys, bool):
        raise TypeError("allow_mutable_fkeys must be a bool")
    if max_versions_per_node is not None and (
        isinstance(max_versions_per_node, bool)
        or not isinstance(max_versions_per_node, int)
        or max_versions_per_node <= 0
    ):
        raise ValueError("max_versions_per_node must be None or a positive integer")
    if mem_budget_mb is not None and (
        isinstance(mem_budget_mb, bool)
        or not isinstance(mem_budget_mb, int)
        or mem_budget_mb <= 0
    ):
        raise ValueError("mem_budget_mb must be None or a positive integer")


def _resolve_history_paths(
    raw_paths: Any,
    *,
    base_dir: Path | None,
    location: str,
    require_single_file_per_entry: bool = False,
) -> tuple[list[str], list[dict[str, Any]]]:
    if isinstance(raw_paths, (str, bytes)) or not isinstance(raw_paths, Sequence) or not raw_paths:
        raise ValueError(f"{location} must be a non-empty sequence of local Parquet paths")
    resolved_paths: list[str] = []
    file_records: list[dict[str, Any]] = []
    for entry in raw_paths:
        if not isinstance(entry, (str, os.PathLike)):
            raise TypeError(
                f"{location} entries must be str or PathLike, got {type(entry).__name__}"
            )
        text = os.fspath(entry)
        if not isinstance(text, str):
            raise TypeError(
                f"{location} entries must resolve to str paths, got {type(text).__name__}"
            )
        if "://" in text:
            raise DISKGRAPH_UNSUPPORTED["DG-REMOTE-PARQUET"].error(
                f"local Parquet paths are required; got {text!r}"
            )
        candidate = Path(text).expanduser()
        if base_dir is not None and not candidate.is_absolute():
            candidate = base_dir / candidate
        matched = _local_parquet_files(str(candidate))
        if require_single_file_per_entry and len(matched) != 1:
            raise ValueError(
                f"{location} entry {text!r} expanded to {len(matched)} files; "
                "snapshots with 'times' require exactly one Parquet file per path"
            )
        for path in matched:
            resolved_paths.append(path)
            stat = Path(path).stat()
            file_records.append(
                {
                    "path": path,
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            )
    return resolved_paths, file_records


def _history_payload(
    history: Mapping[str, Any] | str | os.PathLike[str],
    *,
    history_mode: str,
    allow_mutable_fkeys: bool,
    max_versions_per_node: int | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if isinstance(history, (str, os.PathLike)):
        raw_history_path = os.fspath(history)
        if not isinstance(raw_history_path, str):
            raise TypeError("history must be a mapping or a path to a JSON file")
        if "://" in raw_history_path:
            raise DISKGRAPH_UNSUPPORTED["DG-REMOTE-PARQUET"].error(
                f"local history JSON path is required; got {raw_history_path!r}"
            )
        history_path = Path(raw_history_path).expanduser().resolve()
        raw_spec = _read_json_object(history_path)
        base_dir: Path | None = history_path.parent
    elif isinstance(history, Mapping):
        raw_spec = dict(history)
        base_dir = None
    else:
        raise TypeError("history must be a mapping or a path to a JSON file")

    normalized: dict[str, Any] = dict(raw_spec)
    files: dict[str, list[dict[str, Any]]] = {}

    has_top_audit = normalized.get("audit_log") is not None
    raw_tables = normalized.get("tables")
    has_tables = raw_tables is not None and (
        not isinstance(raw_tables, Mapping) or len(raw_tables) > 0
    )
    if not has_top_audit and not has_tables:
        raise ValueError("history spec needs either top-level 'audit_log' or non-empty 'tables'")
    if has_top_audit and has_tables:
        raise ValueError("history spec uses either top-level 'audit_log' or 'tables', not both")

    if has_top_audit:
        if not isinstance(normalized["audit_log"], Mapping):
            raise ValueError("history.audit_log must be an object")
        audit_log = dict(normalized["audit_log"])
        expanded, records = _resolve_history_paths(
            audit_log.get("paths"),
            base_dir=base_dir,
            location="history.audit_log.paths",
        )
        audit_log["paths"] = expanded
        normalized["audit_log"] = audit_log
        files["audit_log"] = records

    if raw_tables is not None:
        if not isinstance(raw_tables, Mapping):
            raise ValueError("history.tables must be an object")
        normalized_tables: dict[str, Any] = {}
        for table_name, table_history in sorted(raw_tables.items(), key=lambda item: str(item[0])):
            if not isinstance(table_history, Mapping):
                raise ValueError(f"history.tables.{table_name} must be an object")
            entry = dict(table_history)
            present_kinds = [kind for kind in _HISTORY_TABLE_KINDS if entry.get(kind) is not None]
            if len(present_kinds) != 1:
                raise ValueError(
                    f"history.tables.{table_name} needs exactly one of "
                    "'audit_log', 'snapshots', or 'scd2'"
                )
            kind = present_kinds[0]
            if not isinstance(entry[kind], Mapping):
                raise ValueError(f"history.tables.{table_name}.{kind} must be an object")
            sub = dict(entry[kind])
            expanded, records = _resolve_history_paths(
                sub.get("paths"),
                base_dir=base_dir,
                location=f"history.tables.{table_name}.{kind}.paths",
                require_single_file_per_entry=(
                    kind == "snapshots" and sub.get("times") is not None
                ),
            )
            sub["paths"] = expanded
            entry[kind] = sub
            normalized_tables[str(table_name)] = entry
            files[f"tables.{table_name}.{kind}"] = records
        normalized["tables"] = normalized_tables

    fingerprint_payload = {
        "history_mode": history_mode,
        "allow_mutable_fkeys": allow_mutable_fkeys,
        "max_versions_per_node": max_versions_per_node,
        "spec": normalized,
        "files": files,
    }
    return normalized, fingerprint_payload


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
        read_index_metadata(root)
        return cls(str(root), manifest)

    def validate_binding(
        self,
        schema: DataSchema,
        dataset: Dataset,
        *,
        history_fingerprint: str | None = None,
    ) -> None:
        expected_schema = _fingerprint(_schema_payload(schema))
        expected_dataset = _fingerprint(_dataset_payload(dataset))
        if self.manifest.get("schema_fingerprint") != expected_schema:
            raise ValueError("DiskGraph index was materialized from a different schema")
        if self.manifest.get("dataset_fingerprint") != expected_dataset:
            raise ValueError("DiskGraph index was materialized from a different dataset")
        if self.manifest.get("history_fingerprint") != history_fingerprint:
            raise ValueError("DiskGraph index was materialized from a different history")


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
    history: Mapping[str, Any] | str | os.PathLike[str] | None = None,
    history_mode: str = "versions",
    allow_mutable_fkeys: bool = False,
    max_versions_per_node: int | None = _DEFAULT_MAX_VERSIONS_PER_NODE,
    mem_budget_mb: int | None = None,
) -> _DiskGraphIndex:
    """Reuse or build the base index while opening a DiskGraph engine.

    Accepts local Parquet with optional column renames and PK/FK relations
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
    _validate_history_options(
        history_mode=history_mode,
        allow_mutable_fkeys=allow_mutable_fkeys,
        max_versions_per_node=max_versions_per_node,
        mem_budget_mb=mem_budget_mb,
    )

    normalized_history: dict[str, Any] | None = None
    history_snapshot: dict[str, Any] | None = None
    history_fingerprint: str | None = None
    if history is not None:
        normalized_history, history_snapshot = _history_payload(
            history,
            history_mode=history_mode,
            allow_mutable_fkeys=allow_mutable_fkeys,
            max_versions_per_node=max_versions_per_node,
        )
        history_fingerprint = _fingerprint(history_snapshot)

    output = Path(destination).resolve()
    if output.exists():
        artifact = _DiskGraphIndex.open(output)
        if index_build_id is not None:
            metadata = read_index_metadata(output)
            if metadata.get("index_build_id") != index_build_id:
                raise ValueError("index build ID mismatch")
        artifact.validate_binding(schema, dataset, history_fingerprint=history_fingerprint)
        if history_fingerprint is not None:
            read_versioned_info(output)
        _warn_dropped_rows(output)
        return artifact
    output.parent.mkdir(parents=True, exist_ok=True)

    diskgraph = _import_diskgraph()
    physical_snapshot = _dataset_payload(dataset)
    config, relation_mapping, source_types = _compile_diskgraph_config(
        schema,
        dataset,
        num_shards=num_shards,
        dataset_name=dataset_name,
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
    common_options = {
        "col_stats": False,
        "cat_count_strategy": "none",
        **stats_options,
        **thread_options,
        **({"index_build_id": index_build_id} if index_build_id is not None else {}),
    }
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        build = Path(temporary) / "index"
        if normalized_history is None:
            diskgraph.ingest(
                config_json,
                str(build),
                **common_options,
            )
        else:
            history_json = json.dumps(normalized_history, sort_keys=True, separators=(",", ":"))
            history_options: dict[str, Any] = {}
            if mem_budget_mb is not None:
                history_options["mem_budget_mb"] = mem_budget_mb
            try:
                params = inspect.signature(diskgraph.ingest_with_history).parameters
            except (TypeError, ValueError):
                params = {}
            if "max_versions_per_node" in params:
                history_options["max_versions_per_node"] = max_versions_per_node
            elif max_versions_per_node != _DEFAULT_MAX_VERSIONS_PER_NODE:
                raise ValueError(
                    "installed diskgraph does not support max_versions_per_node; "
                    f"omit it or keep the default ({_DEFAULT_MAX_VERSIONS_PER_NODE})"
                )
            diskgraph.ingest_with_history(
                config_json,
                history_json,
                str(build),
                mode=history_mode,
                allow_mutable_fkeys=allow_mutable_fkeys,
                **history_options,
                **common_options,
            )
        elapsed = time.perf_counter() - started
        if _dataset_payload(dataset) != physical_snapshot:
            raise ValueError("Parquet files changed while DiskGraph was ingesting them")
        if history is not None:
            _, after_history_snapshot = _history_payload(
                history,
                history_mode=history_mode,
                allow_mutable_fkeys=allow_mutable_fkeys,
                max_versions_per_node=max_versions_per_node,
            )
            if after_history_snapshot != history_snapshot:
                raise ValueError("History Parquet files changed while DiskGraph was ingesting them")

        manifest: dict[str, Any] = {
            "manifest_version": _MANIFEST_VERSION,
            "artifact_kind": "diskgraph_base_index",
            "schema_fingerprint": _fingerprint(_schema_payload(schema)),
            "dataset_fingerprint": _fingerprint(physical_snapshot),
            "config_fingerprint": hashlib.sha256(config_json.encode()).hexdigest(),
            "relation_mapping": relation_mapping,
            "column_types": {
                table.name: {name: asdict(dtype) for name, dtype in table.columns.items()}
                for table in sorted(schema.tables, key=lambda value: value.name)
            },
            "source_types": source_types,
            "num_shards": num_shards,
            "ingest_seconds": elapsed,
        }
        if history_fingerprint is not None:
            manifest["history_fingerprint"] = history_fingerprint
        (build / _MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        if output.exists():
            raise FileExistsError(f"DiskGraph index appeared during ingest: {output}")
        build.rename(output)
    _warn_dropped_rows(output)
    return _DiskGraphIndex(str(output), manifest)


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
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:  # pragma: no cover - installed with DiskGraph
        raise ImportError("DiskGraph materialization requires pyarrow") from error

    tables = {table.name: table for table in schema.tables}
    configs: dict[str, dict[str, Any]] = {}
    source_types: dict[str, Any] = {}
    for table in sorted(schema.tables, key=lambda value: value.name):
        source = dataset.tables.get(table.name)
        if not isinstance(source, Parquet):
            kind = None if source is None else source.kind
            raise TypeError(
                f"DiskGraph materialization requires Parquet for table {table.name!r}, got {kind!r}"
            )
        if "://" in source.path:
            raise DISKGRAPH_UNSUPPORTED["DG-REMOTE-PARQUET"].error(
                f"local Parquet paths are required; got {source.path!r}"
            )
        paths = _local_parquet_files(source.path)
        schemas = {}
        for path in paths:
            try:
                schemas[path] = pq.read_schema(path)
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
                    resolved = DType.from_arrow(actual)
                except (ValueError, TypeError) as error:
                    raise DISKGRAPH_UNSUPPORTED["DG-NESTED-COLUMN"].error(
                        f"bind {table.name}.{name} in {path!r}: "
                        f"unsupported physical type {actual}; "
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
                    **_diskgraph_dtype(pa, dtype.to_arrow()),
                }
                for name, dtype in sorted(table.columns.items())
            ],
            "source": {"type": "parquet", "paths": paths},
            "fkeys": [],
        }
        if table.primary_key is not None:
            configs[table.name]["primary_key"] = table.primary_key
        clock = table_clock(table)
        if clock is not None:
            configs[table.name]["create_time"] = clock

    relation_mapping = {}
    for relation in sorted(schema.relations, key=lambda value: value.name):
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
                "columns": {name: asdict(dtype) for name, dtype in sorted(table.columns.items())},
                "time_column": table_clock(table),
            }
            for table in sorted(schema.tables, key=lambda value: value.name)
        ],
        "relations": [
            asdict(relation) for relation in sorted(schema.relations, key=lambda value: value.name)
        ],
    }


def _dataset_payload(dataset: Dataset) -> dict[str, Any]:
    payload = {}
    for name, source in sorted(dataset.tables.items()):
        if not isinstance(source, Parquet):
            raise TypeError("DiskGraph index provenance only supports Parquet datasets")
        payload[name] = {
            **source.to_dict(),
            "files": [
                {
                    "path": path,
                    "size": Path(path).stat().st_size,
                    "mtime_ns": Path(path).stat().st_mtime_ns,
                }
                for path in _local_parquet_files(source.path)
            ],
        }
    return payload


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()
