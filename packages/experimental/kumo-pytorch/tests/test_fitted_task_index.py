# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the all-row public build and reopen with empty histories, ties and nulls."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kumo.pytorch import api
from tests.test_model_history_limits import history_data as history_data
from tests.test_preview import _equal


@pytest.mark.parametrize("missing", ["emit", "skip_event"])
def test_build_then_reopen(history_data, tmp_path, missing):
    schema, dataset, _, _ = history_data
    rows = api.Rows(("orders",), api.TimeWindow("at", stop=0))
    sample = api.SampleSpec(
        api.EntitySpec("users"),
        entity_values={
            "count": api.Aggregate(rows, "count", "id"),
            # Both use the same column but have distinct final token IDs.
            "first": api.Field("id"),
            "second": api.Field("id"),
        },
        events={
            "history": api.EventSpec(
                rows,
                {"kind": api.Field("kind"), "amount": api.Field("amount")},
                order="descending",
                limit=3,
            )
        },
    )

    def fields(*uses, policy="emit"):
        return api.Fields(
            tuple(api.Encode(k, c, id_space="ids") for k, c in uses),
            row=api.Tokens(missing=policy),
        )

    batch = api.BatchSpec(
        {
            "profile": api.Input(
                api.EntitySource(),
                fields(
                    ("first", api.Vocabulary()),
                    ("second", api.Vocabulary()),
                    ("count", api.Vocabulary()),
                ),
                api.Padded(),
            ),
            "history": api.Input(
                api.EventSource(("history",)),
                fields(
                    ("kind", api.Text(vocabulary_size=64)),
                    ("amount", api.Buckets(bins=2)),
                    policy=missing,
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
    with api.prepare(
        api.DataLoaderSpec(schema, sample, batch),
        dataset,
        api.DiskGraphEngine(num_threads=2, num_shards=2),
    ) as plan:
        with pytest.raises(TypeError, match="bool"):
            plan.materialize(anchors, task_index="yes")
        with pytest.raises(ValueError, match="AnchorTable"):
            plan.materialize([], task_index=True)
        with plan.materialize(anchors) as baseline:
            assert baseline.task_index_info is None
            with plan.materialize(anchors, task_index=True) as fitted:
                view = Path(fitted.task_index_info["index_path"])
                assert not fitted.task_index_info["reused"]
                nodes = json.loads((view / "index_metadata.json").read_text())["node_types"]
                assert {n["name"]: n["max_id"] + 1 for n in nodes} == {"orders": 8, "users": 3}
                _compare(baseline, fitted)
                with pytest.raises(ValueError, match="model-format"):
                    list(fitted.batches(output_format="inspectable"))
                with pytest.raises(ValueError, match="AnchorTable"):
                    list(fitted.request_batches([]))
            # Same graph, new anchors and cutoff. Row 70 was outside all original histories.
            other = tmp_path / "new.parquet"
            pq.write_table(pa.table({"id": [1, 2], "cutoff": [7, 2]}), other)
            changed = api.AnchorTable(api.Parquet(str(other)), "id", "cutoff")
            state = baseline.fitted_state
            with (
                plan.materialize(changed, fitted=state) as expected,
                plan.materialize(changed, fitted=state, task_index=True) as reopened,
            ):
                assert reopened.task_index_info["reused"]
                assert reopened.task_index_info["index_path"] == str(view)
                _compare(expected, reopened)


def _compare(baseline, fitted):
    assert (
        baseline.manifest["fitted_state_fingerprint"] == fitted.manifest["fitted_state_fingerprint"]
    )
    options = dict(batch_size=2, output_format="model", shuffle=True, seed=42)
    for a, b in zip(baseline.batches(**options), fitted.batches(**options), strict=True):
        _equal(a.inputs, b.inputs)
        _equal(a.targets, b.targets)
        _equal(a.metadata, b.metadata)


def test_fitted_text_slice_preserves_empty_missing_and_piece_offsets():
    from kumo.pytorch.assembly import _encoded_column, _tag_fitted
    from kumo.pytorch.encoding import OutputBinding, fit_encoder
    from kumo.pytorch.engines.fitted_columns import store

    binding = OutputBinding(
        fit_encoder(
            "description", api.Text(vocabulary_size=64), api.DType("string"), ["red shirt", "shirt"]
        )
    )
    raw = pa.array(["outside slice", "", None, "red shirt"])
    stored = store(binding, raw).slice(1)
    _equal(
        _encoded_column(binding, _tag_fitted(stored), model=True),
        binding.encode_arrow(raw.slice(1)),
    )


def test_masked_history_reuses_rows_across_limits_but_not_vocabulary_changes(
    history_data, tmp_path
):
    schema, dataset, _, _ = history_data
    engine = api.DiskGraphEngine(num_threads=2)
    path = tmp_path / "anchors.parquet"
    pq.write_table(pa.table({"id": [1, 2, 1, 3], "cutoff": [2, 5, 5, 2]}), path)
    anchors = api.AnchorTable(api.Parquet(str(path)), "id", "cutoff")
    sample = api.SampleSpec(
        api.EntitySpec("users"),
        events={
            "orders": api.EventSpec(
                api.Rows(("orders",), api.TimeWindow("at", stop=0)),
                {"kind": api.Field("kind")},
            )
        },
    )
    roles = {name: name for name in ("pad", "mask", "unknown", "missing", "event")}
    for limit, known, reuse in ((1, "old", False), (4, "old", True), (4, "middle", False)):
        vocab = api.Vocabulary(values=((known, 2),))
        batch = api.BatchSpec(
            inputs={
                "history": api.Input(
                    api.EventSource(("orders",), max_events=limit, keep="last"),
                    api.Fields((api.Encode("kind", vocab, id_space="ids"),), row=api.Tokens()),
                    api.Nested(fields=api.Packed(), events=api.Padded()),
                ),
            },
            id_spaces={"ids": api.IdSpace(specials=roles)},
            targets={
                "masked": api.MaskedValuesTarget(
                    input="history",
                    token_probability=0.5,
                    event_probability=0.1,
                    key_probability=0.0,
                )
            },
        )
        with (
            api.prepare(api.DataLoaderSpec(schema, sample, batch), dataset, engine) as plan,
            plan.materialize(anchors) as ordinary,
            plan.materialize(anchors, task_index=True) as fitted,
        ):
            assert fitted.task_index_info["reused"] is reuse
            _compare(ordinary, fitted)
