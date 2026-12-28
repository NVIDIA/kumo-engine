# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the parallel Rust Parquet footer/schema binding."""

from decimal import Decimal

import diskgraph
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def test_read_parquet_schema_parallel_empty():
    assert diskgraph.read_parquet_schema_parallel([]) == []
    assert diskgraph.read_parquet_schema_parallel([], num_threads=2) == []


def test_read_parquet_schema_parallel_rejects_zero_threads():
    with pytest.raises(ValueError, match="positive"):
        diskgraph.read_parquet_schema_parallel([], num_threads=0)


@pytest.mark.parametrize("num_threads", [None, 1, 4])
def test_read_parquet_schema_parallel_preserves_order_and_deduplicates(tmp_path, num_threads):
    p0 = tmp_path / "part-000.parquet"
    p1 = tmp_path / "part-001.parquet"
    p2 = tmp_path / "part-002.parquet"

    base_table = pa.table(
        {
            "id": pa.array([1], type=pa.int64()),
            "amount": pa.array([Decimal("12.34")], type=pa.decimal128(10, 2)),
            "at": pa.array([1_000_000], type=pa.timestamp("us", tz="UTC")),
        }
    )
    pq.write_table(base_table, p0)
    pq.write_table(base_table, p1)
    pq.write_table(
        pa.table(
            {
                "id": pa.array([2], type=pa.int64()),
                "label": pa.array(["x"], type=pa.large_string()),
            }
        ),
        p2,
    )

    paths = [str(p0), str(p1), str(p2)]
    schemas = diskgraph.read_parquet_schema_parallel(paths, num_threads=num_threads)
    assert len(schemas) == 3
    for path, schema in zip(paths, schemas, strict=True):
        expected = pq.read_schema(path)
        assert schema.names == expected.names
        assert [f.type for f in schema] == [f.type for f in expected]
    # Identical Arrow schemas share one C Data Interface export.
    assert schemas[0] is schemas[1]
    assert schemas[0] is not schemas[2]


def test_read_parquet_schema_parallel_reports_corrupt_and_missing(tmp_path):
    broken = tmp_path / "broken.parquet"
    broken.write_bytes(b"not parquet")
    with pytest.raises(ValueError, match="broken.parquet"):
        diskgraph.read_parquet_schema_parallel([str(broken)], num_threads=2)

    missing = tmp_path / "absent.parquet"
    with pytest.raises(OSError, match="absent.parquet"):
        diskgraph.read_parquet_schema_parallel([str(missing)], num_threads=2)
