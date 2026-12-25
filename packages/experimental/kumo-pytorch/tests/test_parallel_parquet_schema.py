# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parallel and sampled Parquet footer schema loading for multi-file tables."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kumo.pytorch import api
from kumo.pytorch.dataset import (
    _DEFAULT_SCHEMA_SAMPLE_LIMIT,
    _read_parquet_schemas,
    _sample_parquet_paths,
)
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


def test_sample_parquet_paths_is_deterministic_and_includes_anchors():
    paths = [f"/data/part-{i:06d}.parquet" for i in range(106_401)]
    sampled = _sample_parquet_paths(paths)
    assert len(sampled) == _DEFAULT_SCHEMA_SAMPLE_LIMIT
    assert sampled == _sample_parquet_paths(paths)
    assert sampled == sorted(sampled)
    assert sampled[0] == paths[0]
    assert paths[len(paths) // 2] in sampled
    assert sampled[-1] == paths[-1]

    # Small directories (<= 32 files) check every file.
    small = paths[:32]
    assert _sample_parquet_paths(small) == small

    # Explicit max_files=0 disables sampling.
    assert _sample_parquet_paths(paths[:100], max_files=0) == paths[:100]


def test_hundred_file_directory_resolves_and_compiles_with_bounded_sampling(tmp_path: Path):
    parts = _write_part_dir(tmp_path, 100)
    dataset = api.Dataset(tables={"events": api.Parquet(path=str(parts))})

    real_read_schema = pq.read_schema
    seen_resolve: list[str] = []
    with patch(
        "pyarrow.parquet.read_schema",
        side_effect=lambda path, *args, **kwargs: (
            seen_resolve.append(path),
            real_read_schema(path, *args, **kwargs),
        )[1],
    ):
        resolved = dataset.resolve_schema(_schema())

    assert resolved.tables[0].columns == {
        "id": api.DType("int64"),
        "value": api.DType("float64"),
    }
    # Reads only the deterministic 32-file sample once (no double-read in resolve_schema).
    assert len(seen_resolve) == _DEFAULT_SCHEMA_SAMPLE_LIMIT
    assert any(path.endswith("part-00000.parquet") for path in seen_resolve)
    assert any(path.endswith("part-00050.parquet") for path in seen_resolve)
    assert any(path.endswith("part-00099.parquet") for path in seen_resolve)

    seen_compile: list[str] = []
    with patch(
        "pyarrow.parquet.read_schema",
        side_effect=lambda path, *args, **kwargs: (
            seen_compile.append(path),
            real_read_schema(path, *args, **kwargs),
        )[1],
    ):
        config, _, source_types = _compile_diskgraph_config(
            resolved, dataset, num_shards=4, dataset_name="hundred"
        )

    assert len(seen_compile) == _DEFAULT_SCHEMA_SAMPLE_LIMIT
    # All 100 files are still handed to native DiskGraph ingest for full parallel validation.
    assert len(config["tables"][0]["source"]["paths"]) == 100
    assert len(source_types["events"]) == _DEFAULT_SCHEMA_SAMPLE_LIMIT


@pytest.mark.parametrize("bad_index", [0, 50, 99], ids=["first", "middle", "last"])
def test_hundred_file_directory_reports_exact_mismatch_on_sampled_anchors(
    tmp_path: Path, bad_index: int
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
    dataset = api.Dataset(tables={"events": api.Parquet(path=str(parts))})
    declared = _schema({"id": api.DType("int64"), "value": api.DType("float64")})

    with pytest.raises(ValueError, match=rf"{bad_name}.*declared.*physical"):
        _compile_diskgraph_config(declared, dataset, num_shards=1, dataset_name="mismatch")

    partial = _schema({"id": api.DType("int64"), "value": None})
    if bad_index == 0:
        # First file infers string; the next sampled file disagrees with float64.
        with pytest.raises(ValueError, match=r"events.*part-.*\.parquet.*declared.*physical"):
            dataset.resolve_schema(partial)
    else:
        with pytest.raises(ValueError, match=rf"events.*{bad_name}.*declared.*physical"):
            dataset.resolve_schema(partial)


def test_hundred_file_directory_full_python_mode_catches_unsampled_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Index 1 is skipped by the 32-file stride sample on 100 files, but checked
    # when strict full-Python validation is enabled.
    parts = _write_part_dir(
        tmp_path,
        100,
        overrides={
            1: pa.table(
                {
                    "id": pa.array([1], type=pa.int64()),
                    "value": pa.array(["not-a-float"], type=pa.string()),
                }
            )
        },
    )
    dataset = api.Dataset(tables={"events": api.Parquet(path=str(parts))})
    declared = _schema({"id": api.DType("int64"), "value": api.DType("float64")})

    monkeypatch.setenv("KUMO_PARQUET_SCHEMA_SAMPLE_LIMIT", "0")
    monkeypatch.setenv("KUMO_PARQUET_SCHEMA_THREADS", "8")

    with pytest.raises(ValueError, match=r"part-00001\.parquet.*declared.*physical"):
        _compile_diskgraph_config(declared, dataset, num_shards=1, dataset_name="strict")

    with pytest.raises(ValueError, match=r"events.*part-00001\.parquet.*declared.*physical"):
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

    # Corrupt the middle file footer and verify exact error reporting.
    (parts / "part-00050.parquet").write_bytes(b"corrupt parquet bytes")
    with pytest.raises(
        ValueError, match=r"table 'events': cannot read Parquet schema from .*part-00050\.parquet"
    ):
        _compile_diskgraph_config(declared, dataset, num_shards=1, dataset_name="corrupt")

    with pytest.raises(ValueError, match=r"bind events in '.*part-00050\.parquet'"):
        dataset.resolve_schema(_schema())


def test_invalid_schema_env_vars_raise_clear_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    parts = _write_part_dir(tmp_path, 4)
    paths = sorted(str(p) for p in parts.glob("*.parquet"))

    monkeypatch.setenv("KUMO_PARQUET_SCHEMA_SAMPLE_LIMIT", "-5")
    with pytest.raises(ValueError, match="KUMO_PARQUET_SCHEMA_SAMPLE_LIMIT"):
        _read_parquet_schemas(paths)

    monkeypatch.delenv("KUMO_PARQUET_SCHEMA_SAMPLE_LIMIT")
    monkeypatch.setenv("KUMO_PARQUET_SCHEMA_THREADS", "0")
    with pytest.raises(ValueError, match="KUMO_PARQUET_SCHEMA_THREADS"):
        _read_parquet_schemas(paths)
