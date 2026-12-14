# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reused integer ranks retain nested identity order and projected histories."""

from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tfm.contracts.relational import RelationalForeignKey, RelationalTable
from tfm.contracts.table_source import TableSource
from tfm.data.native_projection import history_projection
from tfm.data.native_source import NativeSourceFiles
from tfm.data.relational import key_token


@pytest.mark.parametrize(
    "keys",
    [
        pa.array([-(2**63), 10, 2, 0, 1, -1, -10, 2**63 - 1], type=pa.int64()),
        pa.array([2**64 - 1, 2, 10, 2**63], type=pa.uint64()),
        pa.array(range(17), type=pa.int64()),  # Dense keys have no canonical_ranks rows.
        pa.array([], type=pa.int64()),
        pa.array(["a", "a-1", "a\\", 'a"', "é", "\n"]),
        pa.array([True, False]),
        pa.array([-0.0, 0.0, 1.5, 10.0, 2.0]),
    ],
)
@pytest.mark.parametrize("composite", [False, True])
def test_history_ranks_equal_original_nested_identity_order(tmp_path, keys, composite):
    now = datetime(2024, 1, 1, tzinfo=UTC)
    pq.write_table(pa.table({"id": [11, 22]}), tmp_path / "roots.parquet")
    pq.write_table(
        pa.table(
            {
                "id": keys,
                "kind": ["a" if i % 2 else "a-1" for i in range(len(keys))],
                "owner": pa.array([11 + 11 * (i % 2) for i in range(len(keys))], type=pa.int64()),
                "at": pa.array([now] * len(keys), type=pa.timestamp("us", tz="UTC")),
                "value": pa.array([float(i) if i % 2 else None for i in range(len(keys))]),
            }
        ),
        tmp_path / "events.parquet",
    )
    source = TableSource(
        (
            RelationalTable("roots", ("id",), immutable=True),
            RelationalTable(
                "events",
                ("id", "kind") if composite else ("id",),
                event_time="at",
                available_at="at",
            ),
        ),
        (RelationalForeignKey("owns", "roots", "events", ("owner",)),),
        {name: tmp_path / f"{name}.parquet" for name in ("roots", "events")},
    )
    with NativeSourceFiles(source, tmp_path / "normalized", block_size=3) as normalized:
        expected = {
            code: rank
            for rank, code in enumerate(
                sorted(
                    range(len(keys)),
                    key=lambda i: key_token(
                        (
                            "events",
                            key_token(
                                (keys[i].as_py(), "a" if i % 2 else "a-1")
                                if composite
                                else (keys[i].as_py(),)
                            ),
                        )
                    ),
                )
            )
        }
        projected, paths = history_projection(
            normalized,
            root="roots",
            paths={"history": ("owns",)},
            directory=tmp_path / "projection",
        )
        actual = dict(
            normalized.connection.execute(
                "SELECT code,rank FROM history_ranks WHERE table_name='events'"
            )
        )
        assert actual == expected
        assert pq.ParquetFile(
            projected.files["__tfm_history_0"] if len(keys) else projected.files["events"]
        ).metadata.num_rows == len(keys)
        assert bool(paths["history"])
