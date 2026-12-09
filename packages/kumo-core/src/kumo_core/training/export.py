# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exported rows of a generated training table."""

from __future__ import annotations

import json
import os
import posixpath
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from kumo_core.train.autoregression import (
    AUTOREGRESSION_COL,
    FUTURE_LABELS_COL,
    YOY_COL,
)
from kumo_core.training import custom_table
from pyarrow.fs import FileSystem

SPLIT_COLUMN = "SPLIT"
STAGE_SPLITS = {"train": 0, "val": 1, "test": 2}
INGEST_SPEC = "tt_ingest_spec.json"
# Bump when the exported columns change.
FORMAT = "tt-export-v1"
_KEPT = (AUTOREGRESSION_COL, FUTURE_LABELS_COL, YOY_COL,
         "__kumo_internal_frequency_column__")


def stage_parts(spec: Mapping[str, Any]) -> dict[int, list[str]]:
    """Seed parts relative to the bundle, keyed by split value."""
    stages = {s["key"]: list(s["parts"]) for s in spec.get("split_stages") or []}
    if not any(stages.values()) or set(stages) - set(STAGE_SPLITS):
        raise ValueError(f"Unexpected training table stages: {sorted(stages)}")
    return {
        split: stages[key]
        for key, split in STAGE_SPLITS.items() if key in stages
    }


def identity(spec: Mapping[str, Any]) -> str:
    return f"{spec['tt_id']}:{FORMAT}"


def _exported(name: str) -> bool:
    weight = custom_table.contract()["weight_output_column"]
    return name in _KEPT or custom_table.column_role(
        name, weight_col=weight) != "other"


def export_schema(seed_schema: pa.Schema) -> pa.Schema:
    return pa.schema(
        [f.with_nullable(True) for f in seed_schema if _exported(f.name)] +
        [pa.field(SPLIT_COLUMN, pa.int64(), nullable=False)])


def read_spec(bundle_dir: str,
              filesystem: Optional[FileSystem] = None) -> dict[str, Any]:
    path = posixpath.join(bundle_dir, INGEST_SPEC)
    if filesystem is not None:
        with filesystem.open_input_stream(path) as handle:
            return json.loads(handle.read())
    if not os.path.exists(path):
        raise ValueError(f"{bundle_dir!r} is not a generated training table")
    with open(path) as handle:
        return json.load(handle)


def iter_export_parts(
    bundle_dir: str,
    output_dir: str,
    filesystem: Optional[FileSystem] = None,
) -> Iterator[str]:
    """Write every staged row with its ``SPLIT``, yielding each local part."""
    spec = read_spec(bundle_dir, filesystem)
    parts = [(split, posixpath.join(bundle_dir, part))
             for split, paths in stage_parts(spec).items() for part in paths]
    schema = export_schema(
        pq.read_schema(parts[0][1], filesystem=filesystem))
    columns = schema.names[:-1]
    os.makedirs(output_dir, exist_ok=True)
    written = 0
    for split, part in parts:
        source = pq.ParquetFile(part, filesystem=filesystem)
        try:
            if export_schema(source.schema_arrow) != schema:
                raise ValueError(
                    f"Training table part {part!r} does not match the "
                    f"schema of {parts[0][1]!r}")
            if source.metadata.num_rows == 0:
                continue
            path = os.path.join(output_dir, f"part-{written:05d}.parquet")
            with pq.ParquetWriter(path, schema) as writer:
                for batch in source.iter_batches(columns=columns):
                    values = [batch.column(name) for name in columns]
                    values.append(
                        pa.repeat(pa.scalar(split, pa.int64()),
                                  batch.num_rows))
                    writer.write_table(
                        pa.Table.from_arrays(values, schema=schema))
        finally:
            source.close()
        written += 1
        yield path
    if not written:
        path = os.path.join(output_dir, "part-00000.parquet")
        pq.write_table(schema.empty_table(), path)
        yield path


def export_train_table(bundle_dir: str, output_dir: str) -> list[str]:
    return list(iter_export_parts(bundle_dir, output_dir))


def bundle_metadata(bundle_dir: str) -> dict[str, str]:
    """Capture native preparation metadata without copying row payloads.

    Args:
        bundle_dir: Prepared native training-table directory.

    Returns:
        Original JSON sidecar text, preserving its recorded checksums.

    Raises:
        OSError: Required ingest metadata or the native manifest cannot be read.
    """
    root = Path(bundle_dir)
    names = (
        INGEST_SPEC,
        "manifest.json",
        "stats.json",
        "split_stats.json",
        "train_table_col_stats.json",
    )
    return {
        name: (root / name).read_text()
        for name in names
        if name in (INGEST_SPEC, "manifest.json") or (root / name).is_file()
    }


def restore_train_table(
    parts: list[str],
    filesystem: FileSystem,
    output_dir: str,
    metadata: Mapping[str, str],
) -> None:
    """Restore prepared rows and splits without graph-dependent processing.

    Args:
        parts: Exported split-labeled Parquet paths in stable order.
        filesystem: Filesystem containing those paths.
        output_dir: New local directory for the reconstructed native bundle.
        metadata: Original native JSON sidecars from :func:`bundle_metadata`.

    Raises:
        ValueError: The export has inconsistent schemas, splits or row counts.
        OSError: A required file cannot be read or written.
    """
    if INGEST_SPEC not in metadata or "manifest.json" not in metadata:
        raise ValueError("Export lacks native preparation metadata.")
    spec = json.loads(metadata[INGEST_SPEC])
    manifest = json.loads(metadata["manifest.json"])
    stages = spec.get("split_stages") or []
    if not parts or not stages or any(s["key"] not in STAGE_SPLITS for s in stages):
        raise ValueError("Export lacks prepared training-table stages.")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    schema = pq.read_schema(parts[0], filesystem=filesystem)
    if SPLIT_COLUMN not in schema.names:
        raise ValueError("Export lacks its SPLIT column.")
    seed_schema = schema.remove(schema.get_field_index(SPLIT_COLUMN))
    counts = {s["key"]: 0 for s in stages}
    stage_paths = {key: f"{key}_seeds/part-00000.parquet" for key in counts}
    with ExitStack() as stack:
        writers = {}
        for key, relative in stage_paths.items():
            path = root / relative
            path.parent.mkdir()
            writers[key] = stack.enter_context(pq.ParquetWriter(path, seed_schema))
        for part in parts:
            with pq.ParquetFile(part, filesystem=filesystem) as source:
                if source.schema_arrow != schema:
                    raise ValueError("Exported training-table schemas do not match.")
                for batch in source.iter_batches():
                    split = batch.column(SPLIT_COLUMN)
                    matched_rows = 0
                    for key, writer in writers.items():
                        selected = batch.filter(
                            pc.call_function(
                                "equal", [split, pa.scalar(STAGE_SPLITS[key])]
                            )
                        )
                        if selected.num_rows:
                            writer.write_batch(selected.select(seed_schema.names))
                            counts[key] += selected.num_rows
                            matched_rows += selected.num_rows
                    if matched_rows != batch.num_rows:
                        raise ValueError("Export contains invalid SPLIT values.")
    dataset = root / "tt.parquet"
    dataset.mkdir()
    dataset_parts = []
    dataset_bytes = 0
    for index, stage in enumerate(stages):
        key = stage["key"]
        if counts[key] != stage["row_count"]:
            raise ValueError(
                f"Exported {key} row count does not match preparation metadata."
            )
        relative = stage_paths[key]
        size = (root / relative).stat().st_size
        dataset_bytes += size
        entry = {"path": relative, "size_bytes": size, "row_count": counts[key]}
        stage["parts"] = [relative]
        stage["artifact_inventory"]["parts"] = [entry]
        dataset_relative = f"tt.parquet/part-{index:05d}.parquet"
        os.link(root / relative, root / dataset_relative)
        dataset_parts.append({**entry, "path": dataset_relative})
    manifest["row_count"] = sum(counts.values())
    manifest["train_table"].update(
        row_count=manifest["row_count"],
        size_bytes=dataset_bytes,
        parts=dataset_parts,
    )
    for name, content in metadata.items():
        if name not in (INGEST_SPEC, "manifest.json"):
            (root / name).write_text(content)
    (root / INGEST_SPEC).write_text(json.dumps(spec))
    (root / "manifest.json").write_text(json.dumps(manifest))
