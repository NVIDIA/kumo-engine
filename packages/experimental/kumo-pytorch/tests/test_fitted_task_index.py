# SPDX-License-Identifier: Apache-2.0
"""Exercise the all-row public build and reopen with empty histories, ties and nulls."""

import json
import os
from pathlib import Path

import pytest
import pyarrow as pa
import pyarrow.parquet as pq
from kumo.pytorch import api
from kumo.pytorch.all_row_task_index import AllRowIndex
from tests.test_model_history_limits import history_data as history_data
from tests.test_preview import _equal


def test_build_then_reopen(history_data, tmp_path):
    schema, dataset, _, _ = history_data
    rows = api.Rows(("orders",), api.TimeWindow("at", stop=0))
    sample = api.SampleSpec(
        api.EntitySpec("users"),
        entity_values={"count": api.Aggregate(rows, "count", "id")},
        events={
            "history": api.EventSpec(
                rows,
                {"kind": api.Field("kind"), "amount": api.Field("amount")},
                order="descending",
                limit=3,
            )
        },
    )

    def fields(*uses):
        return api.Fields(
            tuple(api.Encode(k, c, id_space="ids") for k, c in uses),
            row=api.Tokens(missing="emit"),
        )

    batch = api.BatchSpec(
        {
            "profile": api.Input(
                api.EntitySource(), fields(("count", api.Vocabulary())), api.Padded()
            ),
            "history": api.Input(
                api.EventSource(("history",)),
                fields(
                    ("kind", api.Text(vocabulary_size=64)),
                    ("amount", api.Buckets(bins=2)),
                ),
                api.Nested(fields=api.Packed(), events=api.Padded()),
            ),
        },
        id_spaces={
            "ids": api.IdSpace(specials={"pad": "pad", "unknown": "unknown", "missing": "missing"})
        },
    )
    path = tmp_path / "anchors.parquet"
    pq.write_table(pa.table({"id": [1, 2, 1, 3], "cutoff": [2, 5, 5, 2]}), path)
    anchors = api.AnchorTable(api.Parquet(str(path)), "id", "cutoff")
    writer_path = os.environ.get("KUMO_TEST_TASK_INDEX_WRITER")
    if not writer_path:
        pytest.skip("set KUMO_TEST_TASK_INDEX_WRITER to the built prototype binary")
    writer = Path(writer_path).resolve(strict=True)
    with api.prepare(
        api.DataLoaderSpec(schema, sample, batch),
        dataset,
        api.DiskGraphEngine(num_threads=2),
    ) as plan:
        with plan.materialize(anchors) as baseline:
            expected = list(baseline.batches(batch_size=2, output_format="model"))
        with plan.materialize(anchors, task_index=AllRowIndex(writer=writer)) as fitted:
            view = Path(fitted.task_index_info["index_path"])
            assert json.loads((view / "all_rows.json").read_text())["row_counts"] == {
                "orders": 8,
                "users": 3,
            }
        with plan.materialize(anchors, task_index=AllRowIndex(path=view)) as reopened:
            for a, b in zip(
                expected,
                reopened.batches(batch_size=2, output_format="model"),
                strict=True,
            ):
                _equal(a.inputs, b.inputs)
                _equal(a.metadata, b.metadata)


def test_fitted_text_slice_preserves_empty_missing_and_piece_offsets():
    from kumo.pytorch.encoding import OutputBinding, fit_encoder
    from kumo.pytorch.fitted_task_index import load, store, tag

    binding = OutputBinding(
        fit_encoder(
            "description", api.Text(vocabulary_size=64), api.DType("string"), ["red shirt", "shirt"]
        )
    )
    raw = pa.array(["outside slice", "", None, "red shirt"])
    stored = store(binding, raw).slice(1)
    _equal(load(binding, tag(stored)), binding.encode_arrow(raw.slice(1)))
