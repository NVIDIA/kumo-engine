# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json

import diskgraph
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SPECS = json.dumps([
    {"name": "SCORE", "stype": "numerical", "dtype": "float64"},
    {"name": "CLASS", "stype": "categorical", "dtype": "string"},
])


def test_prediction_options_through_python(tmp_path):
    path = tmp_path / "part-00000.parquet"
    pq.write_table(
        pa.table({
            "ENTITY": [1, 1, 2, 2, 3, 3],
            "SCORE": [0.2, 0.9, 0.7, 0.6, 0.1, 0.4],
            "CLASS": ["a", "b", "a", "c", "b", "a"],
        }), path, row_group_size=3)

    full, _ = diskgraph.compute_col_stats_for_parquet(
        [str(path)], SPECS, "v1", summary_stats_by_class=False,
        histograms=False)
    assert not any("HISTOGRAM" in key or "BY_CLASS" in key
                   for key in json.loads(full))

    full, _ = diskgraph.compute_col_stats_for_parquet(
        [str(path)], json.dumps(json.loads(SPECS)[:1]), "v1",
        summary_stats_by_class=False, histograms=False, max_per=["ENTITY"])
    stats = json.loads(full)
    assert stats["SCORE__kumo.numerical__COUNT__False"]["value"] == 3
    assert stats["SCORE__kumo.numerical__MIN__False"]["value"] == 0.4


def test_default_output_is_unchanged(tmp_path):
    path = tmp_path / "part-00000.parquet"
    pq.write_table(
        pa.table({
            "SCORE": [0.9, 0.2, 0.7, 0.6, 0.4, 0.1, 0.35, 0.8],
            "CLASS": ["a", "b", "a", "c", "b", "a", "d", "a"],
            "AT": pa.array([1_600_000_000 + 86_400 * i for i in range(8)],
                           pa.timestamp("s")),
        }), path)
    specs = json.dumps(json.loads(SPECS) + [
        {"name": "AT", "stype": "timestamp", "dtype": "date"}])

    full, min_ = diskgraph.compute_col_stats_for_parquet([str(path)], specs,
                                                         "v1")

    expected = ("7e7c026d875b5eb33be64227ee539fa4"
                "fa558d0618f794a7ae3ddb25c6764d9a")
    assert hashlib.sha256(full.encode()).hexdigest() == expected
    assert hashlib.sha256(min_.encode()).hexdigest() == expected


def test_text_samples_are_opt_in_bounded_and_skip_nulls(tmp_path):
    first, second = tmp_path / "first.parquet", tmp_path / "second.parquet"
    values = [None, ""] + ["the cat is here"] * 9998
    pq.write_table(pa.table({
        "text": values, "empty": pa.array([None] * len(values), pa.string())
    }), first, row_group_size=777)
    # Reordered columns and another string representation in the next file.
    pq.write_table(pa.table({
        "empty": pa.array([None, None], pa.string()),
        "text": pa.array(["the cat is here", "123456 " * 100], pa.large_string()),
    }), second)
    specs = json.dumps([{"name": name, "stype": "text", "dtype": "string"}
                        for name in ("text", "empty")])
    paths = [str(first), str(second)]
    default = diskgraph.compute_col_stats_for_parquet(paths, specs, "v1")
    assert default == diskgraph.compute_col_stats_for_parquet(
        paths, specs, "v1", text_sample_stats=False)
    assert not any("STRING_AVG_TOKENS" in key for key in json.loads(default[0]))
    with pytest.raises(diskgraph.DiskgraphSystemError,
                       match="text_sample_stats cannot be combined with max_per"):
        diskgraph.compute_col_stats_for_parquet(
            paths, specs, "v1", text_sample_stats=True, max_per=["text"])

    full, minimal = diskgraph.compute_col_stats_for_parquet(
        paths, specs, "v1", text_sample_stats=True)
    for payload in (full, minimal):
        stats = json.loads(payload)
        value = lambda column, stat: stats[f"{column}__kumo.text__{stat}__True"]["value"]
        assert value("text", "STRING_AVG_TOKENS") == pytest.approx(3.9996)
        assert value("text", "STRING_MAX_TOKENS") == 4
        assert value("text", "STRING_AVG_NON_CHAR") == 0.
        assert value("text", "STRING_GLOVE_OVERLAP") == pytest.approx(1.)
        for stat in ("STRING_AVG_TOKENS", "STRING_MAX_TOKENS",
                     "STRING_AVG_NON_CHAR", "STRING_GLOVE_OVERLAP"):
            assert value("empty", stat) == 0
    reordered, _ = diskgraph.compute_col_stats_for_parquet(
        paths[::-1], specs, "v1", text_sample_stats=True)
    assert json.loads(reordered)["text__kumo.text__STRING_MAX_TOKENS__True"]["value"] == 100
