# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build fitted rows for a single materialized task."""

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import _c


@dataclass(frozen=True)
class FittedColumn:
    """The identity lets consumers agree on a single encoding for a shared column."""

    identity: str
    encode: Callable[[pa.Array], pa.Array]
    pieces: bool = False


@dataclass(frozen=True)
class TaskIndexSpec:
    """Requested projection. None keeps an original column in the fitted graph."""

    columns: dict[str, dict[str, FittedColumn | None]]
    relations: set[str]
    root: str
    static: dict[str, str]
    scalars: dict[str, FittedColumn]

    @property
    def fitted_fields(self):
        return {
            (table, name)
            for table, fields in self.columns.items()
            for name, column in fields.items()
            if column is not None
        }

    @property
    def anchor_fields(self):
        return self.static.keys() | self.scalars.keys()

    def materialize(self, base, destination, sampler):
        """Write a private graph to a fresh location owned by the task."""
        return _materialize(base, destination, sampler, self.columns, self.relations)

    def fit_stage(self, path, sampler, fields):
        """Encode one task's anchor columns using their staged names and payload types."""
        return _fit_stage(
            path,
            sampler,
            self.root,
            {fields[k][0]: v for k, v in self.static.items()},
            {fields[k][0]: (v, fields[k][1]) for k, v in self.scalars.items()},
        )


def _features(sampler, table, ids, names):
    request = {"node_type": table, "node_ids": list(ids), "feature_names": list(names)}
    batches = [
        r["batch"] for r in sampler.fetch_features([request]) if r["type"] == "feature"
    ]
    result = pa.Table.from_batches(batches)
    if len(result) != len(ids):
        raise ValueError(f"incomplete feature read for {table}")
    return {name: result[name].combine_chunks() for name in names}


def _write_table(base, dest, sampler, table, columns, relations):
    name = table["name"]
    src, dst = (p / "nodes" / name.lower() for p in (base, dest))
    dst.mkdir(parents=True)
    # Node numbers are unchanged. The immutable key lookup can share storage.
    for file in src.iterdir():
        if file.is_file() and file.name.startswith(("pk_hash-", "pk_data-")):
            os.link(file, dst / file.name)
    fitted = {k: v for k, v in columns.items() if v is not None}
    raw = sorted(columns.keys() - fitted.keys())
    schema = {c["name"]: c for c in table["columns"]}
    table["columns"] = [schema[k] for k in raw] + [
        {"name": k, "ingested_dtype": "int32_array" if v.pieces else "int32"}
        for k, v in fitted.items()
    ]

    def encode(start, count):
        values = _features(sampler, name, range(start, start + count), fitted)
        return pa.record_batch({k: v.encode(values[k]) for k, v in fitted.items()})

    _c._write_task_table(
        base,
        dest,
        name,
        raw,
        [(k, v.pieces) for k, v in fitted.items()],
        relations,
        encode,
    )
    return raw


def _materialize(base, destination, sampler, columns, relations):
    base = Path(base)
    path = Path(destination)
    meta = json.loads((base / "index_metadata.json").read_text())
    if (
        not meta["index_build_id"]
        or path.resolve() != path
        or path.is_relative_to(base.resolve())
    ):
        raise ValueError(
            "a fitted graph needs a separate task directory and identified base"
        )
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        dest = Path(tmp)
        cfg = json.loads((base / "diskgraph_config.json").read_text())
        cfg["tables"] = [t for t in cfg["tables"] if t["name"] in columns]
        meta["node_types"] = [t for t in meta["node_types"] if t["name"] in columns]
        meta["edge_relations"] = [
            r for r in meta["edge_relations"] if r["name"] in relations
        ]
        nodes = {t["name"]: t for t in meta["node_types"]}
        if nodes.keys() != columns.keys() or len(meta["edge_relations"]) != len(
            relations
        ):
            raise ValueError("task projection does not match the base graph")
        for table in cfg["tables"]:
            name = table["name"]
            # This private view uses packed edges. Source FK columns may be absent.
            table["fkeys"] = []
            raw = _write_table(
                base, dest, sampler, table, columns[name], sorted(relations)
            )
            pk = nodes[name]["primary_key_map"]
            pk["pk_column_index"] = raw.index(pk["column"])
        meta["index_build_id"] = _c.new_index_build_id()
        (dest / "diskgraph_config.json").write_text(json.dumps(cfg))
        (dest / "index_metadata.json").write_text(json.dumps(meta))
        # Check the staged shards and key maps with the normal reader before publication.
        _c.SamplerEngine(str(dest), num_threads=1)
        dest.rename(path)
    return {
        "index_path": str(path),
        "build_id": meta["index_build_id"],
        "reused": False,
    }


def _fit_stage(path, sampler, root, static, scalars):
    """Preserve split, seed order, cutoff and original position while streaming fitted features."""
    output = path / "fitted"
    with _c.TaskParquetWriter(str(output)) as writer:
        for file in sorted(path.glob("part-*.parquet")):
            for batch in pq.ParquetFile(file).iter_batches(batch_size=8192):
                values = {}
                if static:
                    ids = batch.column("entity_node_id").to_pylist()
                    values = _features(sampler, root, ids, set(static.values()))
                for key, field in static.items():
                    batch = batch.set_column(
                        batch.schema.get_field_index(key), key, values[field]
                    )
                for key, (col, dtype) in scalars.items():
                    # Staged timestamps can have a different tick unit from the graph clock.
                    raw = batch.column(key).cast(dtype)
                    batch = batch.set_column(
                        batch.schema.get_field_index(key),
                        key,
                        col.encode(raw),
                    )
                writer.write_batch(batch)
    return output
