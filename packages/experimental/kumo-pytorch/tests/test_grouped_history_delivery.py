# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grouped execution preserves the existing native planner and model payloads."""

from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from kumo.pytorch import api
from tests.test_model_history_limits import history_data as history_data
from tests.test_preview import _equal


@pytest.mark.parametrize(
    "layout",
    [
        "columns_padded",
        "columns_packed",
        "columns_text_padded",
        "columns_text_packed",
        "flat_padded",
        "flat_packed",
        "nested_padded",
        "nested_packed",
        "nested_fields_packed",
        "nested_events_packed",
    ],
)
@pytest.mark.parametrize("planned", [False, True])
def test_grouped_history_matches_ordinary(history_data, tmp_path, layout, planned, monkeypatch):
    schema, dataset, _, _ = history_data
    tokens = not layout.startswith("columns")
    nested = layout.startswith("nested")
    packed = layout.endswith("packed")
    sample = api.SampleSpec(
        api.EntitySpec("users"),
        events={
            "history": api.EventSpec(
                api.Rows(("orders",), api.TimeWindow("at", stop=0)),
                {"kind": api.Field("kind"), "amount": api.Field("amount")},
            )
        },
    )
    from tests.test_target_layouts import _text

    encoding = _text() if "text" in layout else api.Vocabulary()
    fields = (api.Encode("kind", encoding, id_space="words" if tokens else None),)
    representation = api.Fields(
        fields,
        row=api.Tokens() if tokens else api.Columns(),
        history=api.Grouped() if nested or not tokens else api.Flatten(32),
    )
    storage = api.Packed() if packed else api.Padded()
    if nested:
        storage = api.Nested(
            fields=api.Packed()
            if layout == "nested_fields_packed"
            else api.Padded()
            if layout == "nested_events_packed"
            else storage,
            events=api.Padded()
            if layout == "nested_fields_packed"
            else api.Packed()
            if layout == "nested_events_packed"
            else storage,
        )
    contract = api.DataLoaderSpec(
        schema,
        sample,
        api.BatchSpec(
            {
                "history": api.Input(
                    api.EventSource(("history",), max_events=4), representation, storage
                )
            },
            id_spaces={"words": api.IdSpace({"pad": "pad"})} if tokens else {},
            batching=api.Batching(
                max_samples=3,
                max_tokens=(12 if "text" in layout else 5) if planned else None,
                length_input="history" if planned else None,
                bucket_by_length=planned,
            ),
        ),
    )
    owners = [1, 2, 3, 1, 2] * 3 + [3, 2]
    path = tmp_path / "anchors.parquet"
    pq.write_table(pa.table({"entity": owners, "cutoff": [5] * len(owners)}), path)
    anchors = api.AnchorTable(api.Parquet(str(path)), "entity", "cutoff")
    with api.prepare(contract, dataset, api.DiskGraphEngine(num_threads=2)) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:

            def forbidden(*args, **kwargs):
                pytest.fail("grouped native delivery reconstructed Python requests")

            monkeypatch.setattr(task._anchors, "_requests", forbidden)
            for shuffle in (False, True):
                for epoch in (0, 1):
                    kwargs = dict(output_format="model", seed=53, epoch=epoch, shuffle=shuffle)
                    ordinary = list(task.batches(**kwargs))
                    grouped = list(task.batches(**kwargs, retrieval_group_size=3))
                    assert len(grouped) == len(ordinary)
                    if planned and "text" not in layout:
                        assert any(batch.batch_size < 3 for batch in ordinary[:-1])
                    for a, b in zip(ordinary, grouped, strict=True):
                        _equal(a.inputs, b.inputs)
                        _equal(a.targets, b.targets)
                        _equal(a.metadata, b.metadata)
            # The group bound is an execution option, not new fitted state.
            assert task.contract == contract


@pytest.mark.parametrize("strategy", ["recent", "uniform"])
def test_grouped_hybrid_keeps_graphs_separate(history_data, tmp_path, strategy):
    schema, dataset, _, _ = history_data
    sample = api.SampleSpec(
        api.EntitySpec("users"),
        events={
            "history": api.EventSpec(
                api.Rows(("orders",), api.TimeWindow("at", stop=0)), {"amount": api.Field("amount")}
            )
        },
        neighborhoods={
            "graph": api.NeighborhoodSpec(
                (api.GraphLayer((api.GraphSample("orders", 2, strategy=strategy),)),)
            )
        },
    )
    contract = api.DataLoaderSpec(
        schema,
        sample,
        api.BatchSpec(
            {
                "history": api.Input(
                    api.EventSource(("history",), max_events=4),
                    api.Fields((api.Encode("amount", api.Raw()),)),
                    api.Padded(),
                ),
                "graph": api.Input(
                    api.NeighborhoodSource("graph"),
                    api.Graph(
                        node_fields={"orders": api.Fields((api.Encode("amount", api.Raw()),))}
                    ),
                    None,
                ),
            },
            batching=api.Batching(max_samples=2),
        ),
    )
    path = tmp_path / "anchors.parquet"
    pq.write_table(pa.table({"entity": [1, 2, 3, 1, 3, 2, 1], "cutoff": [5] * 7}), path)
    anchors = api.AnchorTable(api.Parquet(str(path)), "entity", "cutoff")
    with api.prepare(contract, dataset, api.DiskGraphEngine(num_threads=2)) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            for epoch in (0, 1):
                kwargs = dict(output_format="model", shuffle=True, seed=53, epoch=epoch)
                ordinary = list(task.batches(**kwargs))
                grouped = list(task.batches(**kwargs, retrieval_group_size=3))
                for a, b in zip(ordinary, grouped, strict=True):
                    _equal(a.inputs, b.inputs)
                    _equal(a.targets, b.targets)
                    _equal(a.metadata, b.metadata)


@pytest.mark.parametrize("target_kind", ["masked", "next", "next_prefix", "label"])
@pytest.mark.parametrize("packed", [False, True])
def test_grouped_supervision_and_drop_last(history_data, tmp_path, target_kind, packed):
    schema, dataset, _, _ = history_data
    from tests.test_native_length_planning import _review_anchors, _text_history_contract

    if target_kind == "label":
        sample = api.SampleSpec(
            api.EntitySpec("users"),
            events={
                "history": api.EventSpec(
                    api.Rows(("orders",), api.TimeWindow("at")), {"kind": api.Field("kind")}
                )
            },
            targets={"label": api.ExternalTarget(dtype=api.DType("int64"))},
        )
        contract = api.DataLoaderSpec(
            schema,
            sample,
            api.BatchSpec(
                {
                    "history": api.Input(
                        api.EventSource(("history",), max_events=4),
                        api.Fields((api.Encode("kind", api.Vocabulary()),)),
                        api.Packed() if packed else api.Padded(),
                    )
                },
                targets={"label": api.LabelTarget("label", api.Raw())},
                batching=api.Batching(max_samples=2),
            ),
        )
        path = tmp_path / "labeled.parquet"
        pq.write_table(
            pa.table({"entity": [1, 2, 3, 1, 2], "at": [5] * 5, "label": [0, 1, 0, 1, 0]}), path
        )
        anchors = api.AnchorTable(
            api.Parquet(str(path)), "entity", "at", targets={"label": "label"}
        )
    else:
        target = (
            api.NextTokenTarget("history")
            if target_kind in {"next", "next_prefix"}
            else api.MaskedValuesTarget(
                "history", token_probability=0.5, event_probability=0.1, key_probability=0.1
            )
        )
        contract = _text_history_contract(
            schema, api.Field("kind"), api.Packed() if packed else api.Padded(), target, 24
        )
        contract = replace(
            contract, batch=replace(contract.batch, batching=api.Batching(max_samples=2))
        )
        if target_kind == "next_prefix":
            contract = replace(
                contract,
                sample=replace(
                    contract.sample, entity_values={"prefix": api.Constant(0, api.DType("int64"))}
                ),
                batch=replace(
                    contract.batch,
                    inputs={
                        **contract.batch.inputs,
                        "prefix": api.Input(
                            api.EntitySource(),
                            api.Fields((api.Encode("prefix", api.Raw()),)),
                            api.Separate(),
                        ),
                    },
                    targets={"answer": api.NextTokenTarget("history", prefix_input="prefix")},
                ),
            )
        anchors = _review_anchors(tmp_path, entities=(1, 2, 3, 1, 2))
    with api.prepare(contract, dataset, api.DiskGraphEngine(num_threads=2)) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            for drop in (False, True):
                kwargs = dict(output_format="model", drop_last=drop, shuffle=True, seed=29, epoch=1)
                ordinary = list(task.batches(**kwargs))
                grouped = list(task.batches(**kwargs, retrieval_group_size=3))
                assert len(ordinary) == len(grouped)
                for a, b in zip(ordinary, grouped, strict=True):
                    _equal(a.inputs, b.inputs)
                    _equal(a.targets, b.targets)
                    _equal(a.metadata, b.metadata)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("text", [False, True])
def test_grouped_aligned_event_targets_match_ordinary(tmp_path, packed, text):
    from conformance.assertions import bound_tables
    from tests.test_field_outputs import _contract, _tables
    from tests.test_target_layouts import _text

    contract = _contract()
    history = replace(
        contract.batch.inputs["history"],
        representation=api.Fields((api.Encode("amount", api.Raw()),)),
        layout=api.Packed() if packed else api.Padded(),
    )
    target = api.AlignedEventTarget(
        input="history",
        fields=(api.Encode("currency", _text() if text else api.Vocabulary()),),
    )
    contract = replace(
        contract,
        batch=api.BatchSpec(
            {"history": history},
            targets={"heldout": target},
            batching=api.Batching(max_samples=1),
        ),
    )
    tables = _tables()
    if text:
        for row, value in zip(tables["events"], ("a b", None, ""), strict=True):
            row["currency"] = value
    path = tmp_path / "anchors.parquet"
    # Three events, an empty history, then three events across minibatch boundaries.
    pq.write_table(pa.table({"entity": [1, 2, 1], "cutoff": [40] * 3}), path)
    anchors = api.AnchorTable(api.Parquet(str(path)), "entity", "cutoff")
    with bound_tables(contract, tables, "diskgraph") as (dataset, engine):
        with api.prepare(contract, dataset, engine) as plan:
            with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
                kwargs = {"output_format": "model", "shuffle": False}
                ordinary = list(task.batches(**kwargs))
                grouped = list(task.batches(**kwargs, retrieval_group_size=3))
                assert len(ordinary) == len(grouped) == 3
                for expected, actual in zip(ordinary, grouped, strict=True):
                    _equal(expected.inputs, actual.inputs)
                    _equal(expected.targets, actual.targets)
                    _equal(expected.metadata, actual.metadata)


@pytest.mark.parametrize("packed", [False, True])
def test_grouped_views_share_value_storage_and_rebase_offsets(packed):
    import numpy as np

    from kumo.pytorch.output import batch_views, sequence_layout

    layout = api.Packed() if packed else api.Padded()
    bounds = np.array([0, 2, 3, 6, 6])
    tokens = sequence_layout(
        bounds,
        layout,
        value_ids=torch.arange(6),
        source_event_indices=torch.tensor([0, 0, 1, 2, 2, 2]),
    )
    wide = api.Batch({"history": tokens}, {}, {"sample_ids": ("a", "b", "c", "d")})
    spec = api.BatchSpec(
        {
            "history": api.Input(
                api.EventSource(("history",)),
                api.Fields(
                    (api.Encode("kind", api.Vocabulary(), id_space="words"),),
                    row=api.Tokens(),
                    history=api.Flatten(32),
                ),
                layout,
            )
        },
        id_spaces={"words": api.IdSpace({"pad": "pad"})},
    )
    a, b = batch_views(wide, [2, 2], {"history": np.array([0, 1, 2, 3, 3])}, spec)
    for batch in (a, b):
        values = batch.inputs["history"]["value_ids"]
        assert (
            values.untyped_storage().data_ptr() == tokens["value_ids"].untyped_storage().data_ptr()
        )
    if packed:
        assert b.inputs["history"]["offsets"].tolist() == [0, 3, 3]
        assert b.inputs["history"]["cu_seqlens"].tolist() == [0, 3, 3]
        assert b.inputs["history"]["max_seqlen"] == 3
    else:
        assert a.inputs["history"]["value_ids"].shape == (2, 2)
    assert b.inputs["history"]["source_event_indices"].flatten()[:3].tolist() == [0, 0, 0]
