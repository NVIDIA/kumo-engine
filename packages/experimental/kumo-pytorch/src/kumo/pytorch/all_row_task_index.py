"""Experimental all-row DiskGraph sidecar. Build once with a frozen fit; bind many histories."""

import copy
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import weakref
from dataclasses import dataclass, replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from kumo.pytorch._storage import managed_paths
from kumo.pytorch.contract.sample import Field
from kumo.pytorch.dataset import Parquet
from kumo.pytorch.engines.native_anchors import NativeAnchors
from kumo.pytorch.fitted_task_index import recipe, store


@dataclass(frozen=True)
class AllRowIndex:
    """Provide the native writer for a new build or the path to an existing sidecar."""

    writer: Path | None = None
    path: Path | None = None

    def attach(self, task):
        if (self.writer is None) == (self.path is None):
            raise ValueError("provide exactly one of writer and path")
        path, seconds = build(task, self.writer) if self.writer is not None else (self.path, None)
        bind(task, path)
        if seconds is not None:
            task.task_index_info["build_s"] = seconds


def _spec(task):
    root, table, fk, event, history, profile = recipe(task)
    tables = {table.name: history, root.name: {}}
    for name, binding in profile.items():
        field = task.contract.sample.entity_values[name]
        if isinstance(field, Field) and not field.path:
            tables[root.name][field.column] = binding

    raw = {
        root.name: {root.primary_key},
        table.name: {table.primary_key, table.time_column},
    }
    for field in event.fields.values():
        if isinstance(field, Field) and field.column not in history:
            raw[table.name].add(field.column)
    for name, field in task.contract.sample.entity_values.items():
        if isinstance(field, Field) and name not in profile:
            raw[root.name].add(field.column)
    source = task._anchors._source
    relation = source._relation_mapping[event.rows.path[0]]

    def spec(b):
        remap = b.destination.members[b.encoder.identity] if b.destination else {}
        return {
            "encoder": b.encoder.state_dict(),
            "empty": getattr(b.encoder.config, "empty", None),
            "ids": [remap.get(i, i) for i in range(b.encoder.size)],
        }

    return {
        "version": 2,
        "raw": {t: sorted(cols) for t, cols in raw.items()},
        "relations": sorted([relation["forward"], relation["reverse"]]),
        "foreign_key": fk,
        "base": task._anchors._source._paths.index_build_id,
        "tables": {t: {c: spec(b) for c, b in fields.items()} for t, fields in tables.items()},
    }


def _serialized(task):
    return json.dumps(_spec(task), sort_keys=True, separators=(",", ":")).encode()


def build(task, writer, *, keep_topology=False):
    """Rewrite affected tables in native node order. Never request a history or an anchor."""
    start = time.perf_counter()
    source = task._anchors._source
    base = Path(source._index_path)
    spec = _serialized(task)
    layout = json.loads(spec)
    tables = layout["tables"]
    build_id = source._diskgraph.new_index_build_id()
    view = managed_paths(build_id, root=source._paths.root).index_dir
    with tempfile.TemporaryDirectory(dir=view.parent, prefix=".all-rows-") as tmp:
        tmp = Path(tmp)
        cfg = json.loads((base / "diskgraph_config.json").read_text())
        meta = json.loads((base / "index_metadata.json").read_text())
        if not keep_topology:
            cfg["tables"] = [t for t in cfg["tables"] if t["name"] in tables]
            meta["node_types"] = [t for t in meta["node_types"] if t["name"] in tables]
            meta["edge_relations"] = [
                e for e in meta["edge_relations"] if e["name"] in layout["relations"]
            ]
        for node in meta["node_types"]:
            if node["name"] not in tables:
                continue
            pk = node["primary_key_map"]
            pk["pk_column_index"] = layout["raw"][node["name"]].index(pk["column"])
        for table in cfg["tables"]:
            if table["name"] not in tables:
                continue
            columns = {c["name"]: c for c in table["columns"]}
            table["columns"] = [columns[c] for c in layout["raw"][table["name"]]]
            if not keep_topology:
                table["fkeys"] = [
                    f
                    for f in table.get("fkeys", [])
                    if f["src_column"] == layout["foreign_key"] and f["dst_table"] in tables
                ]
            for name, field in tables.get(table["name"], {}).items():
                is_text = field["encoder"]["kind"] == "text"
                table["columns"].append(
                    {
                        "name": "task_encoded_" + name,
                        "ingested_dtype": "int32_array" if is_text else "int32",
                    }
                )
        meta["index_build_id"] = build_id
        (tmp / "diskgraph_config.json").write_text(json.dumps(cfg))
        (tmp / "index_metadata.json").write_text(json.dumps(meta))
        for src in (base / "nodes").iterdir():
            dst = tmp / "nodes" / src.name
            if src.name not in tables:
                if keep_topology:
                    shutil.copytree(src, dst, copy_function=os.link)
                continue
            dst.mkdir(exist_ok=False, parents=True)
            for f in src.iterdir():
                if f.is_file() and f.name.startswith(("pk_hash-", "pk_data-")):
                    os.link(f, dst / f.name)
        (tmp / "fitted.json").write_bytes(spec)
        args = [writer, base, tmp, tmp / "fitted.json"]
        if keep_topology:
            args.append("--keep-topology")
        subprocess.run(args, check=True)
        receipt = {
            "build_id": build_id,
            "fingerprint": hashlib.sha256(spec).hexdigest(),
            "base": str(base),
            "row_counts": {
                n["name"]: sum(s["max_id"] - s["min_id"] + 1 for s in n["shards"])
                for n in meta["node_types"]
            },
        }
        (tmp / "all_rows.json").write_text(json.dumps(receipt))
        tmp.rename(view)
    return view, time.perf_counter() - start


def bind(task, view):
    """Rebind only the small anchor extension. Verify graph and fitted ID-space identity."""
    view = Path(view)
    receipt = json.loads((view / "all_rows.json").read_text())
    if hashlib.sha256(_serialized(task)).hexdigest() != receipt["fingerprint"]:
        raise ValueError("incompatible base graph or fitted node encodings")
    root, table, _, _, history, profile = recipe(task)
    old = task._anchors
    original = old._source
    source = copy.copy(original)
    source.__dict__.pop("_materialized_reference", None)
    source._tables = {root.name: root, table.name: table}
    source._paths = managed_paths(receipt["build_id"], root=original._paths.root)
    source._index_path = str(view)
    source._bind_sampler(
        source._diskgraph.SamplerEngine(str(view), num_threads=source._num_threads)
    )
    source._fitted_aliases = {(table.name, k): "task_encoded_" + k for k in history}
    source._fitted_history_fields = set(source._fitted_aliases)
    source._fitted_profile_fields = frozenset(profile)
    cols = []
    for stage in old._stages:
        for f in sorted(stage["path"].glob("*.parquet")):
            arr = pq.read_table(f)
            logical = {k: arr[v].cast(old._types[k]) for k, v in old._aliases.items()}
            logical["anchor_position"] = arr["anchor_position"]
            cols.append(pa.table(logical))
    data = pa.concat_tables(cols).sort_by("anchor_position").drop(["anchor_position"])
    static = {
        k: task.contract.sample.entity_values[k].column
        for k in profile
        if isinstance(task.contract.sample.entity_values[k], Field)
    }
    keys = data[old._table.entity_id].combine_chunks()
    ids = source._sampler.lookup_node_ids(root.name, keys) if static else []
    if any(v is None for v in ids):
        raise ValueError("anchor table contains an unknown graph entity")
    aliases = ["task_encoded_" + c for c in dict.fromkeys(static.values())]
    static_values = source._feature_arrays(root.name, ids, aliases) if aliases else {}
    for name, binding in profile.items():
        target = original._materialized_values.features[name]
        if name in static:
            alias = "task_encoded_" + static[name]
            values = static_values[alias]
        else:
            values = store(binding, data[target].combine_chunks())
        data = data.set_column(data.schema.get_field_index(target), target, values)
    with tempfile.TemporaryDirectory(dir=view.parent) as scratch:
        pq.write_table(data, Path(scratch) / "anchors.parquet")
        new = NativeAnchors(
            source, task.contract.sample, replace(old._table, source=Parquet(scratch))
        )
    try:
        new.bind_token_lengths(task._assembler, task.contract, {})
    except BaseException:
        new.close()
        raise
    task._finalizer.detach()
    old.close()
    task._assembler._source = source
    task._anchors = new
    task._finalizer = weakref.finalize(task, new.close)
    task.task_index_info = {"index_path": str(view), "build_id": receipt["build_id"]}
