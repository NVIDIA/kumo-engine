# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reusable fitted rows for an immutable parent graph and a frozen column recipe."""

import hashlib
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
    """The identity covers the encoder and its final ID mapping, independent of anchors."""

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
        """Build or reuse rows by their stored encodings, including final ID mappings."""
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
    """Reuse a compatible graph. Concurrent builders publish complete directories only."""
    base = Path(base)
    meta = json.loads((base / "index_metadata.json").read_text())
    recipe = {
        "version": 4,  # Earlier builds could omit empty shards.
        "base": meta["index_build_id"],
        "relations": sorted(relations),
        "columns": {
            table: {k: (v.identity, v.pieces) if v else None for k, v in fields.items()}
            for table, fields in columns.items()
        },
    }
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    parent = Path(destination)
    if (
        not recipe["base"]
        or parent.resolve() != parent
        or parent.is_relative_to(base.resolve())
    ):
        raise ValueError(
            "a fitted index requires an identified base and a separate task directory"
        )
    parent.mkdir(parents=True, exist_ok=True)
    path = parent / digest

    def reopen(reused):
        if path.resolve() != path or not path.is_dir():
            raise ValueError("fitted task index must not redirect to another location")
        receipt = json.loads((path / "fitted.json").read_text())
        stored = json.loads((path / "index_metadata.json").read_text())
        if (
            receipt["fingerprint"] != digest
            or receipt["build_id"] != stored["index_build_id"]
        ):
            raise ValueError("incompatible fitted task index")
        return {
            "index_path": str(path),
            "build_id": receipt["build_id"],
            "reused": reused,
        }

    if path.exists() or path.is_symlink():
        return reopen(True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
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
            # The projected graph uses packed edges. Source FK columns may be absent.
            table["fkeys"] = []
            raw = _write_table(
                base, dest, sampler, table, columns[name], sorted(relations)
            )
            pk = nodes[name]["primary_key_map"]
            pk["pk_column_index"] = raw.index(pk["column"])
        meta["index_build_id"] = _c.new_index_build_id()
        receipt = {"fingerprint": digest, "build_id": meta["index_build_id"]}
        for filename, data in (
            ("diskgraph_config", cfg),
            ("index_metadata", meta),
            ("fitted", receipt),
        ):
            (dest / f"{filename}.json").write_text(json.dumps(data))
        # Check the staged shards and key maps with the normal reader before publication.
        _c.SamplerEngine(str(dest), num_threads=1)
        try:
            dest.rename(path)
        except OSError:
            if not path.is_dir():
                raise
            return reopen(True)
    return reopen(False)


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
