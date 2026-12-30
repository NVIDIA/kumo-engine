# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read existing DiskGraph artifacts without their original table sources."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path

from kumo.pytorch.contract.dtypes import DType
from kumo.pytorch.contract.schema import NON_TEMPORAL, DataSchema, RelationSpec, TableSpec
from kumo.pytorch.materialization import _DiskGraphIndex, _fingerprint, _foreign_key

_CLOCKS = {"seconds": "s", "milliseconds": "ms", "microseconds": "us", "nanoseconds": "ns"}


def _read(root: Path, name: str) -> dict:
    try:
        value = json.loads((root / name).read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot open DiskGraph metadata {root / name}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"DiskGraph metadata {root / name} must be an object")
    return value


def _dtype(column: dict, clock: str, table: str) -> DType:
    name = column["ingested_dtype"]
    name = {"date": "date32", "utf8": "string"}.get(name, name.replace("u_int", "uint"))
    try:
        if name == "timestamp":
            return DType(name, unit=_CLOCKS[clock], timezone="UTC")
        if name.startswith("decimal"):
            return DType(name, precision=column["precision"], scale=column["scale"])
        if column.get("semantic_type") == "multicategorical":
            raise ValueError("multicategorical storage is unsupported")
        if name.endswith("_array"):
            return DType(name.removesuffix("_array"), shape=(column.get("fixed_len"),))
        return DType(name)
    except (KeyError, ValueError) as error:
        raise ValueError(
            f"unsupported stored type for {table}.{column['name']}: {column}"
        ) from error


@dataclass(frozen=True)
class IndexBinding:
    artifact: _DiskGraphIndex
    schema: DataSchema
    identity: str
    metadata_fingerprint: str
    physical_relations: tuple[tuple[RelationSpec, dict], ...]
    edge_tables: frozenset[str] = frozenset()

    def resolve(
        self,
        schema: DataSchema,
        *,
        forbidden_edge_tables: Collection[str] = (),
    ) -> tuple[DataSchema, _DiskGraphIndex]:
        """Validate a projection and map consumer relation aliases to physical edges."""
        if conflict := sorted(self.edge_tables & set(forbidden_edge_tables)):
            raise ValueError(
                f"index lowered edge table(s) {conflict} required as node table(s) by this contract"
            )
        stored = {table.name: table for table in self.schema.tables}
        tables = []
        for table in schema.tables:
            actual = stored.get(table.name)
            if actual is None:
                raise ValueError(f"index has no node table {table.name!r}")
            if (table.primary_key, table.time_column) != (actual.primary_key, actual.time_column):
                raise ValueError(f"index keys/clock differ for table {table.name!r}")
            columns = actual.columns if table.columns is None else table.columns
            resolved = {}
            for name, dtype in columns.items():
                if name not in actual.columns:
                    raise ValueError(f"index has no column {table.name}.{name}")
                expected = actual.columns[name]
                if dtype is not None and dtype != expected:
                    raise ValueError(
                        f"index stored type differs for {table.name}.{name}: {expected}"
                    )
                resolved[name] = expected
            tables.append(replace(table, columns=resolved))
        mapping = {}
        definitions = {table.name: table for table in tables}
        for relation in schema.relations:
            try:
                child, fk, parent, forward = _foreign_key(relation, definitions)
            except KeyError as error:
                raise ValueError(
                    f"relation {relation.name!r} refers to an undeclared table"
                ) from error
            matches = [
                native
                for physical, native in self.physical_relations
                if (physical.left_table, physical.left_key, physical.right_table)
                == (child, fk, parent)
            ]
            if len(matches) != 1:
                raise ValueError(f"index has no unambiguous stored relation for {relation.name!r}")
            native = matches[0]
            entry = {
                "left_table": relation.left_table,
                "right_table": relation.right_table,
                "forward": native["forward" if forward else "reverse"],
                "reverse": native["reverse" if forward else "forward"],
            }
            if "edge_table" in native:
                entry["edge_table"] = native["edge_table"]
                entry["edge_role"] = native["edge_role"]
                entry["edge_column"] = native["edge_column"]
                entry["peer_table"] = native["peer_table"]
            mapping[relation.name] = entry
        manifest_data: dict[str, object] = {"relation_mapping": mapping}
        if self.edge_tables:
            manifest_data["edge_tables"] = sorted(self.edge_tables)
        return DataSchema(tuple(tables), schema.relations), _DiskGraphIndex(
            self.artifact.path, manifest_data
        )

    def validate_files(self) -> None:
        root = Path(self.artifact.path)
        if _metadata_fingerprint(root) != self.metadata_fingerprint:
            raise ValueError("DiskGraph index metadata changed after binding; open it again")
        _check_complete(root)


def _check_complete(root: Path) -> None:
    import diskgraph

    if (root / "_MANIFEST.json").is_file():
        diskgraph.verify_snapshot_integrity(str(root))
    elif (root / "index_manifest.json").is_file():
        # PyTorch publishes this manifest by atomic rename after native ingest;
        # that producer does not request engine _MANIFEST/_SUCCESS markers.
        _DiskGraphIndex.open(root)
    else:
        raise ValueError(f"incomplete DiskGraph index: {root} has no completion manifest")


def _metadata_fingerprint(root: Path) -> str:
    return _fingerprint(
        {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in (
                "diskgraph_config.json",
                "index_metadata.json",
                "_MANIFEST.json",
                "index_manifest.json",
                "_provenance.json",
            )
            if (root / name).is_file()
        }
    )


def open_index(path: str | Path, *, snapshot_id: str | None = None) -> IndexBinding:
    """Build an in-memory binding; write nothing and never follow stored source paths."""
    root = Path(path).resolve()
    if not (root / "diskgraph_config.json").is_file():
        raise ValueError(
            f"{root} has no diskgraph_config.json; automatic opening of this legacy "
            "index is unsupported (no schema is inferred from unavailable sources)"
        )
    _check_complete(root)
    config, metadata = _read(root, "diskgraph_config.json"), _read(root, "index_metadata.json")
    clock = metadata.get("timestamp_unit", "seconds")
    if clock not in _CLOCKS or config.get("timestamp_unit", "seconds") != clock:
        raise ValueError(f"unsupported or inconsistent DiskGraph clock: {clock!r}")
    manifest = (
        _DiskGraphIndex.open(root).manifest if (root / "index_manifest.json").is_file() else None
    )
    if manifest is not None:
        column_types = manifest.get("column_types")
        if not isinstance(column_types, Mapping) or set(column_types) != {
            table["name"] for table in config["tables"]
        }:
            raise ValueError("manifest column_types must match the stored tables")
    nodes = {node["name"]: node for node in metadata["node_types"]}
    tables = []
    lowered_names: set[str] = set()
    for table in config["tables"]:
        name = table["name"]
        key, time = table.get("primary_key"), table.get("create_time")
        edge_cfg = table.get("edge_table")
        if edge_cfg is not None:
            if (
                not isinstance(edge_cfg, Mapping)
                or not isinstance(edge_cfg.get("src_fk"), Mapping)
                or not isinstance(edge_cfg.get("dst_fk"), Mapping)
                or key is not None
                or table.get("end_time")
                or table.get("fkeys")
                or name in nodes
            ):
                raise ValueError(f"invalid or inconsistent native edge table {name!r}")
            lowered_names.add(name)
        else:
            node = nodes.get(name)
            if node is None:
                raise ValueError(f"config table {name!r} is absent from native node metadata")
            if key != (node.get("primary_key_map") or {}).get("column"):
                raise ValueError(f"inconsistent native primary key for {name!r}")
            if time != node.get("create_time_col") or table.get("end_time"):
                raise ValueError(f"inconsistent or unsupported native clock/end_time for {name!r}")
        columns = {col["name"]: _dtype(col, clock, name) for col in table["columns"]}
        if manifest is not None:
            try:
                recorded = {key: DType(**value) for key, value in column_types[name].items()}
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(f"invalid manifest column_types for {name!r}") from error
            if set(recorded) != set(columns):
                raise ValueError(
                    f"manifest column_types must match the stored columns for {name!r}"
                )
            for column, dtype in recorded.items():
                native = columns[column]
                # The graph clock does not preserve individual timestamp field units.
                # DiskGraph stores one flat array width. Its integer arrays use
                # signed physical elements, including for unsigned logical columns.
                if dtype.shape:
                    stored = DType(dtype.name.removeprefix("u"), shape=(prod(dtype.shape),))
                else:
                    stored = dtype
                if stored != native and not (dtype.name == native.name == "timestamp"):
                    raise ValueError(
                        f"manifest column_types differs from native type for {name}.{column}"
                    )
            columns = recorded
        tables.append(
            TableSpec(
                name,
                key,
                columns,
                time_column=time or NON_TEMPORAL,
            )
        )
    if set(nodes) != {table.name for table in tables if table.name not in lowered_names}:
        raise ValueError("native node types differ from the resolved config")
    if manifest is not None and set(manifest.get("edge_tables", ())) != lowered_names:
        raise ValueError("manifest edge_tables differs from native edge table config")
    by_name = {table.name: table for table in tables}
    edges = {edge["name"]: edge for edge in metadata["edge_relations"]}
    physical = []
    for table in config["tables"]:
        edge_cfg = table.get("edge_table")
        if edge_cfg is not None:
            name = table["name"]
            src_fk, dst_fk = edge_cfg["src_fk"], edge_cfg["dst_fk"]
            src_col, src_ref = src_fk.get("edge_column"), src_fk.get("ref_table")
            dst_col, dst_ref = dst_fk.get("edge_column"), dst_fk.get("ref_table")
            if (
                src_ref not in by_name
                or dst_ref not in by_name
                or src_ref in lowered_names
                or dst_ref in lowered_names
                or by_name[src_ref].primary_key is None
                or by_name[dst_ref].primary_key is None
                or src_col not in by_name[name].columns
                or dst_col not in by_name[name].columns
                or src_col == dst_col
            ):
                raise ValueError(f"invalid native edge table {name!r}")
            fwd_name = f"edge_{name}_src_to_dst"
            rev_name = f"edge_{name}_dst_to_src"
            fwd_edge = edges.get(fwd_name)
            rev_edge = edges.get(rev_name)
            if (
                fwd_edge is None
                or rev_edge is None
                or (fwd_edge["src_type"], fwd_edge["dst_type"]) != (src_ref, dst_ref)
                or (rev_edge["src_type"], rev_edge["dst_type"]) != (dst_ref, src_ref)
                or fwd_edge.get("reverse_of") != rev_name
                or rev_edge.get("reverse_of") != fwd_name
            ):
                raise ValueError(f"missing or inconsistent native edge pair for edge table {name!r}")
            edge_clock = by_name[name].time_column
            for direction, target_name in ((fwd_edge, dst_ref), (rev_edge, src_ref)):
                target = by_name[target_name]
                expected = (
                    (name, edge_clock)
                    if edge_clock != NON_TEMPORAL
                    else (
                        None
                        if target.time_column == NON_TEMPORAL
                        else (target.name, target.time_column)
                    )
                )
                timestamp = (direction.get("dest_sort_key") or {}).get("timestamp")
                actual = None if timestamp is None else (timestamp["table"], timestamp["column"])
                if actual != expected:
                    raise ValueError(f"unsupported stored edge clock for {direction['name']!r}")
            for col, ref_table, role, peer_table, exit_phys, enter_phys in (
                (src_col, src_ref, "src", dst_ref, rev_name, fwd_name),
                (dst_col, dst_ref, "dst", src_ref, fwd_name, rev_name),
            ):
                pk = by_name[ref_table].primary_key
                rel_name = f"{name}_{col}_to_{ref_table}_{pk}"
                physical.append(
                    (
                        RelationSpec(rel_name, name, col, ref_table, pk),
                        {
                            "left_table": name,
                            "right_table": ref_table,
                            "forward": exit_phys,
                            "reverse": enter_phys,
                            "edge_table": name,
                            "edge_role": role,
                            "edge_column": col,
                            "peer_table": peer_table,
                        },
                    )
                )
            continue
        for fk in table.get("fkeys", []):
            child, column, parent = table["name"], fk["src_column"], fk["dst_table"]
            if parent not in by_name or column not in by_name[child].columns:
                raise ValueError(f"invalid native foreign key {child}.{column} -> {parent}")
            pk = by_name[parent].primary_key
            # Native FK naming is defined by ingest; verify the name AND endpoints/pair.
            name = f"{child}_{column}_to_{parent}_{pk}"
            edge = edges.get(name)
            reverse = edges.get((edge or {}).get("reverse_of"))
            if (
                edge is None
                or reverse is None
                or (edge["src_type"], edge["dst_type"]) != (child, parent)
                or (reverse["src_type"], reverse["dst_type"]) != (parent, child)
                or reverse.get("reverse_of") != name
            ):
                raise ValueError(f"missing or inconsistent native FK edge pair for {name!r}")
            for direction in (edge, reverse):
                target = by_name[direction["dst_type"]]
                expected = (
                    None
                    if target.time_column == NON_TEMPORAL
                    else (target.name, target.time_column)
                )
                timestamp = (direction.get("dest_sort_key") or {}).get("timestamp")
                actual = None if timestamp is None else (timestamp["table"], timestamp["column"])
                if actual != expected:
                    raise ValueError(f"unsupported stored edge clock for {direction['name']!r}")
            physical.append(
                (
                    RelationSpec(name, child, column, parent, pk),
                    {
                        "left_table": child,
                        "right_table": parent,
                        "forward": name,
                        "reverse": reverse["name"],
                    },
                )
            )
    relations = []
    for physical_relation, mapping in physical:
        if "edge_table" in mapping:
            aliases = [
                (alias, entry)
                for alias, entry in (manifest or {}).get("relation_mapping", {}).items()
                if (entry.get("edge_table"), entry.get("edge_column"))
                == (mapping["edge_table"], mapping["edge_column"])
            ]
        else:
            aliases = [
                (alias, entry)
                for alias, entry in (manifest or {}).get("relation_mapping", {}).items()
                if entry.get("edge_table") is None
                and entry["forward"] in (mapping["forward"], mapping["reverse"])
            ]
        if not aliases:
            relations.append(physical_relation)
        for alias, entry in aliases:
            same_orientation = (
                entry["left_table"] == physical_relation.left_table
                if "edge_table" in mapping
                else entry["forward"] == mapping["forward"]
            )
            if same_orientation:
                relations.append(replace(physical_relation, name=alias))
            else:
                relations.append(
                    RelationSpec(
                        alias,
                        physical_relation.right_table,
                        physical_relation.right_key,
                        physical_relation.left_table,
                        physical_relation.left_key,
                    )
                )
    schema = DataSchema(tuple(tables), tuple(relations))
    provenance = _read(root, "_provenance.json") if (root / "_provenance.json").is_file() else {}
    recorded_id = provenance.get("id")
    if snapshot_id and recorded_id and snapshot_id != recorded_id:
        raise ValueError("snapshot identity differs from persisted provenance")
    identity = metadata.get("index_build_id")
    if not isinstance(identity, str) or not identity.strip():
        raise ValueError(
            "snapshot has no physical index_build_id; legacy indexes cannot be adopted"
        )
    binding = IndexBinding(
        _DiskGraphIndex(str(root), {}),
        schema,
        str(identity),
        _metadata_fingerprint(root),
        tuple(physical),
        frozenset(lowered_names),
    )
    _, artifact = binding.resolve(schema)
    return replace(binding, artifact=artifact)
