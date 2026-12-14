# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepared row restoration validates exports without native generation."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from kumo_core.training.export import INGEST_SPEC, restore_train_table
from pyarrow.fs import LocalFileSystem


@pytest.mark.parametrize("damage", ["split", "null_split", "count", "schema"])
def test_restore_rejects_inconsistent_export(tmp_path: Path, damage: str) -> None:
    """Invalid split membership, counts and schemas cannot produce a usable bundle."""
    table = pa.table({"ENTITY1": [1], "TARGET1": [[11, 12]], "SPLIT": [0]})
    if damage == "split":
        table = table.set_column(2, "SPLIT", pa.array([4]))
    elif damage == "null_split":
        table = table.set_column(2, "SPLIT", pa.array([None], type=pa.int64()))
    first = tmp_path / "part-00000.parquet"
    pq.write_table(table, first)
    parts = [str(first)]
    if damage == "schema":
        second = tmp_path / "part-00001.parquet"
        pq.write_table(table.drop(["TARGET1"]), second)
        parts.append(str(second))
    metadata = {
        INGEST_SPEC: json.dumps(
            {
                "split_stages": [
                    {
                        "key": "train",
                        "row_count": 2 if damage == "count" else 1,
                        "artifact_inventory": {"parts": []},
                    }
                ]
            }
        ),
        "manifest.json": json.dumps({"train_table": {}}),
    }

    with pytest.raises(ValueError, match="SPLIT|row count|schemas"):
        restore_train_table(
            parts, LocalFileSystem(), str(tmp_path / "restored"), metadata
        )


def test_restore_preserves_empty_stages_and_original_sidecars(tmp_path: Path) -> None:
    """Empty stage files remain ingestible and original statistics retain their bytes."""
    part = tmp_path / "part-00000.parquet"
    pq.write_table(
        pa.table({"ENTITY1": [1], "TARGET1": [[11, 12]], "SPLIT": [0]}), part
    )
    metadata = {
        INGEST_SPEC: json.dumps(
            {
                "split_stages": [
                    {
                        "key": key,
                        "row_count": int(key == "train"),
                        "artifact_inventory": {"parts": []},
                    }
                    for key in ("train", "val", "test")
                ]
            }
        ),
        "manifest.json": json.dumps({"train_table": {}}),
        "stats.json": '{ "original": true }\n',
    }
    root = tmp_path / "restored"

    restore_train_table([str(part)], LocalFileSystem(), str(root), metadata)

    assert (root / "stats.json").read_text() == metadata["stats.json"]
    assert pq.read_metadata(root / "train_seeds/part-00000.parquet").num_rows == 1
    assert pq.read_metadata(root / "val_seeds/part-00000.parquet").num_rows == 0
    assert pq.read_metadata(root / "test_seeds/part-00000.parquet").num_rows == 0
    assert (root / "tt.parquet/part-00000.parquet").stat().st_ino == (
        root / "train_seeds/part-00000.parquet"
    ).stat().st_ino
