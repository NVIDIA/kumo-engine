# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FM schema and task metadata shared by direct and wire output."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from dataclasses import fields
from typing import Any, Literal


@dataclass(frozen=True)
class _Budgets:
    max_instances: int = 10000
    max_rows_per_table: int = 1000000
    max_payload_bytes: int = 30 * 1024**2
    max_decoded_arrow_bytes: int = 30 * 1024**2
    max_columns: int = 500
    max_candidate_rows: int = 1000000

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 1:
                raise ValueError(f"FM budget {field.name} must be a positive integer")


@dataclass(frozen=True)
class _SchemaView:
    tables: Mapping[str, Mapping[str, Any]]
    relations: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class _TargetSpec:
    dtype: Literal["float64", "string"]
    classes: tuple[str, ...] = ()


@dataclass(frozen=True)
class _PayloadSpec:
    schema_view: _SchemaView
    entity: str
    kind: Literal["regression", "binary_classification"]
    target: _TargetSpec
    table_names: frozenset[str]
    relation_names: frozenset[str]
    projections: Mapping[str, Sequence[str]]
    budgets: _Budgets
    _metadata: dict[str, Any] = dataclass_field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "_metadata", metadata_for(self))


def schema_for(payload: _PayloadSpec):
    schema_view = payload.schema_view
    id_spec = {"dtype": "int64", "stype": "ID", "nullable": False}
    entity = schema_view.tables[payload.entity]
    key_spec = {"dtype": entity["columns"][entity["primary_key"]]["dtype"], "stype": "ID", "nullable": False}
    instance = {"primary_key": "instance_id", "columns": {
        "instance_id": id_spec, "__fm_entity_key": key_spec,
        "__fm_anchor": {"dtype": "timestamp[us]", "stype": "timestamp", "nullable": False},
        "__fm_target": {"dtype": payload.target.dtype if payload.kind == "regression" else "string", "nullable": False}}}
    related = {}
    for name in sorted(payload.table_names):
        table = schema_view.tables[name]
        pk = table["primary_key"]
        key_col = "__fm_row_id" if pk is None else pk
        key_dtype = "int64" if pk is None else table["columns"][pk]["dtype"]
        columns = {"instance_id": id_spec,
                   key_col: {"dtype": key_dtype, "stype": "ID", "nullable": False}}
        fks = {r["foreign_key"] for r in schema_view.relations.values() if r["child"] == name}
        for col in payload.projections[name]:
            spec = dict(table["columns"][col])
            if spec["dtype"] == "date":
                spec["dtype"] = "timestamp[us]"
            if col == pk or col in fks:
                spec["stype"] = "ID"
            columns[col] = spec
        related[name] = {"primary_key": ["instance_id", key_col], "columns": columns}
    relationships = [{"source_columns": ["instance_id", "__fm_entity_key"],
                      "target_table": payload.entity,
                      "target_columns": ["instance_id", entity["primary_key"]]}]
    for name in sorted(payload.relation_names):
        rel = schema_view.relations[name]
        parent = schema_view.tables[rel["parent"]]
        dtype = parent["columns"][parent["primary_key"]]["dtype"]
        col = "__fm_edge_" + name
        related[rel["child"]]["columns"][col] = {"dtype": dtype, "stype": "ID", "nullable": True}
        relationships.append({"source_table": rel["child"], "source_columns": ["instance_id", col],
                              "target_table": rel["parent"], "target_columns": ["instance_id", parent["primary_key"]]})
    return {"instance_table": instance, "related_tables": related, "relationships": relationships}


def metadata_for(payload: _PayloadSpec):
    target = {"dtype": payload.target.dtype}
    if payload.kind != "regression":
        target.update(dtype="string", classes=list(payload.target.classes))
    fields = ["prediction"] if payload.kind == "regression" else ["prediction", "probabilities"]
    return {
        "model": "kumo-relational",
        "task": {
            "kind": payload.kind,
            "entity_table_names": [payload.entity],
            "anchor_time_column": "__fm_anchor",
            "target": {"table_name": "instance_table", "column_name": "__fm_target", **target},
        },
        "schema": schema_for(payload),
        "output": {"fields": fields, "score_format": "object"},
    }
