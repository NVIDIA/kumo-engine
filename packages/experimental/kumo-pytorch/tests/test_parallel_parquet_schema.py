# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parallel local Parquet footer schema loading for multi-file tables."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kumo.pytorch import api
from kumo.pytorch.dataset import _read_parquet_schemas
from kumo.pytorch.materialization import _compile_diskgraph_config


def _write_part_dir(
    root: Path, count: int, *, overrides: dict[int, pa.Table] | None = None
) -> Path:
    parts = root / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    overrides = overrides or {}
    for index in range(count):
        table = overrides.get(
            index,
            pa.table(
                {
                    "id": pa.array([index], type=pa.int64()),
                    "value": pa.array([float(index)], type=pa.float64()),
                }
            ),
        )
        pq.write_table(table, parts / f"part-{index:05d}.parquet")
    return parts


def _schema(columns: dict[str, api.DType | None] | None = None) -> api.DataSchema:
    return api.DataSchema(
        tables=(
            api.TableSpec(
                name="events",
                primary_key="id",
                columns=columns,
                time_column=api.NON_TEMPORAL,
            ),
        )
    )


def test_hundred_file_directory_reads_all_files_once_in_parallel(tmp_path: Path):
    parts = _write_part_dir(tmp_path, 100)
    expected_paths = sorted(str(p) for p in parts.glob("*.parquet"))
    dataset = api.Dataset(tables={"events": api.Parquet(path=str(parts))})

    real_read_schema = pq.read_schema
    seen_resolve: list[str] = []
    lock = threading.Lock()

    def record_resolve(path, *args, **kwargs):
        with lock:
            seen_resolve.append(path)
        return real_read_schema(path, *args, **kwargs)

    with patch("pyarrow.parquet.read_schema", side_effect=record_resolve):
        resolved = dataset.resolve_schema(_schema())

    assert resolved.tables[0].columns == {
        "id": api.DType("int64"),
        "value": api.DType("float64"),
    }
    # Reads every file exactly once in a single pass (no double-read in resolve_schema).
    assert len(seen_resolve) == 100
    assert sorted(seen_resolve) == expected_paths

    seen_compile: list[str] = []

    def record_compile(path, *args, **kwargs):
        with lock:
            seen_compile.append(path)
        return real_read_schema(path, *args, **kwargs)

    with patch("pyarrow.parquet.read_schema", side_effect=record_compile):
        config, _, source_types = _compile_diskgraph_config(
            resolved, dataset, num_shards=4, dataset_name="hundred"
        )

    assert len(seen_compile) == 100
    assert sorted(seen_compile) == expected_paths
    assert config["tables"][0]["source"]["paths"] == expected_paths
    assert list(source_types["events"]) == expected_paths


@pytest.mark.parametrize(
    "bad_index", [0, 1, 17, 50, 99], ids=["first", "second", "interior", "middle", "last"]
)
def test_hundred_file_directory_checks_every_file_for_type_mismatch(
    tmp_path: Path, bad_index: int, monkeypatch: pytest.MonkeyPatch
):
    bad_name = f"part-{bad_index:05d}.parquet"
    parts = _write_part_dir(
        tmp_path,
        100,
        overrides={
            bad_index: pa.table(
                {
                    "id": pa.array([bad_index], type=pa.int64()),
                    "value": pa.array(["wrong-type"], type=pa.string()),
                }
            )
        },
    )
    monkeypatch.setenv("KUMO_PARQUET_SCHEMA_THREADS", "8")
    dataset = api.Dataset(tables={"events": api.Parquet(path=str(parts))})
    declared = _schema({"id": api.DType("int64"), "value": api.DType("float64")})

    with pytest.raises(ValueError, match=rf"{bad_name}.*declared.*physical"):
        _compile_diskgraph_config(declared, dataset, num_shards=1, dataset_name="mismatch")

    partial = _schema({"id": api.DType("int64"), "value": None})
    if bad_index == 0:
        # First file infers string; part-00001 disagrees with float64.
        with pytest.raises(ValueError, match=r"events.*part-00001\.parquet.*declared.*physical"):
            dataset.resolve_schema(partial)
    else:
        with pytest.raises(ValueError, match=rf"events.*{bad_name}.*declared.*physical"):
            dataset.resolve_schema(partial)


def test_parallel_schema_loading_has_deterministic_error_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Both part-00017 and part-00083 have type mismatches; delay part-00017 so
    # part-00083 finishes first on another worker thread and verify the reported
    # error still deterministically points to the earliest sorted path.
    parts = _write_part_dir(
        tmp_path,
        100,
        overrides={
            17: pa.table(
                {
                    "id": pa.array([17], type=pa.int64()),
                    "value": pa.array(["bad-17"], type=pa.string()),
                }
            ),
            83: pa.table(
                {
                    "id": pa.array([83], type=pa.int64()),
                    "value": pa.array(["bad-83"], type=pa.string()),
                }
            ),
        },
    )
    monkeypatch.setenv("KUMO_PARQUET_SCHEMA_THREADS", "16")
    dataset = api.Dataset(tables={"events": api.Parquet(path=str(parts))})
    declared = _schema({"id": api.DType("int64"), "value": api.DType("float64")})

    real_read_schema = pq.read_schema

    def delayed_read(path, *args, **kwargs):
        if str(path).endswith("part-00017.parquet"):
            time.sleep(0.05)
        return real_read_schema(path, *args, **kwargs)

    with (
        patch("pyarrow.parquet.read_schema", side_effect=delayed_read),
        pytest.raises(ValueError, match=r"part-00017\.parquet.*declared.*physical"),
    ):
        _compile_diskgraph_config(declared, dataset, num_shards=1, dataset_name="ordered")

    with (
        patch("pyarrow.parquet.read_schema", side_effect=delayed_read),
        pytest.raises(ValueError, match=r"events.*part-00017\.parquet.*declared.*physical"),
    ):
        dataset.resolve_schema(_schema())

    # Same deterministic ordering when multiple files have corrupt footers.
    (parts / "part-00017.parquet").write_bytes(b"corrupt 17")
    (parts / "part-00083.parquet").write_bytes(b"corrupt 83")
    with (
        patch("pyarrow.parquet.read_schema", side_effect=delayed_read),
        pytest.raises(
            ValueError,
            match=r"table 'events': cannot read Parquet schema from .*part-00017\.parquet",
        ),
    ):
        _compile_diskgraph_config(declared, dataset, num_shards=1, dataset_name="corrupt-ordered")

    with (
        patch("pyarrow.parquet.read_schema", side_effect=delayed_read),
        pytest.raises(ValueError, match=r"bind events in '.*part-00017\.parquet'"),
    ):
        dataset.resolve_schema(_schema())


def test_hundred_file_directory_reports_missing_column_and_corrupt_footer(tmp_path: Path):
    parts = _write_part_dir(
        tmp_path,
        100,
        overrides={
            99: pa.table(
                {
                    "id": pa.array([99], type=pa.int64()),
                    "VALUE": pa.array([99.0], type=pa.float64()),
                }
            )
        },
    )
    dataset = api.Dataset(tables={"events": api.Parquet(path=str(parts))})
    declared = _schema({"id": api.DType("int64"), "value": api.DType("float64")})

    with pytest.raises(
        ValueError, match=r"part-00099\.parquet.*missing columns \['value'\].*'VALUE'"
    ):
        _compile_diskgraph_config(declared, dataset, num_shards=1, dataset_name="missing")

    # Corrupt an interior file footer and verify exact error reporting.
    (parts / "part-00050.parquet").write_bytes(b"corrupt parquet bytes")
    with pytest.raises(
        ValueError, match=r"table 'events': cannot read Parquet schema from .*part-00050\.parquet"
    ):
        _compile_diskgraph_config(declared, dataset, num_shards=1, dataset_name="corrupt")

    with pytest.raises(ValueError, match=r"bind events in '.*part-00050\.parquet'"):
        dataset.resolve_schema(_schema())


def test_invalid_schema_threads_env_var_raises_clear_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    parts = _write_part_dir(tmp_path, 4)
    paths = sorted(str(p) for p in parts.glob("*.parquet"))

    for bad_value in ("0", "-4", "not-a-number"):
        monkeypatch.setenv("KUMO_PARQUET_SCHEMA_THREADS", bad_value)
        with pytest.raises(ValueError, match="KUMO_PARQUET_SCHEMA_THREADS"):
            _read_parquet_schemas(paths)
