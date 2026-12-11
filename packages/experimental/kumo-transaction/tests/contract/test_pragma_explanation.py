# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Target selection, signed accounting, and isolation on a small packed PRAGMA model."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from tfm.adaptation.batching import select_rows
from tfm.compositions.profile_history import ProfileHistory
from tfm.contracts.schema import EntityProfile, TransactionEvent
from tfm.data.sequence_builders.entity_sequences import build_entity_sequences
from tfm.diagnose.attnlrp import UsrCoordinate, explain
from tfm.diagnose.pragma_explanation import explain_scalar, prepare_masked
from tfm.features.tokenizers.key_value_time import MASK, KeyValueTimeConfig, KeyValueTimeTokenizer
from tfm.layers.profile_history import ProfileHistoryModel


@pytest.fixture
def example():
    cutoff = datetime(2025, 1, 1, tzinfo=UTC)
    events = [
        TransactionEvent(
            user,
            f"{user}-{i}",
            cutoff - timedelta(days=3 - i),
            categorical={"shop": name, "channel": "tap"},
        )
        for user, names in [("a", ["abc", "def", "abc"]), ("b", ["xy"])]
        for i, name in enumerate(names)
    ]
    profiles = {"a": EntityProfile("a", cutoff, {"tier": "gold"})}

    def histories(rows):
        return build_entity_sequences(rows, cutoff, max_events=8)

    tokenizer = KeyValueTimeTokenizer(KeyValueTimeConfig(categorical_threshold=1), profiles)
    tokenizer.fit(histories(events))
    torch.manual_seed(42)
    model = ProfileHistoryModel(
        ProfileHistory(hidden_size=16, num_heads=2, vocab_size=tokenizer.vocab_size, varlen=True)
    ).eval()
    scorer = SimpleNamespace(
        run=SimpleNamespace(
            tokenizer=tokenizer, model=model, device=torch.device("cpu"), precision="fp32"
        )
    )

    def encode(rows):
        return tokenizer.collate(histories(rows), max_length=24)

    return scorer, events, encode


def test_mask_every_byte_and_explain_a_specified_output_byte(example):
    scorer, events, encode = example
    batch = encode(events)
    masked, target = prepare_masked(
        scorer, batch, event=1, field="shop", target_value="abc", token_offset=1
    )
    selected = batch.key_ids[0, 1].eq(scorer.run.tokenizer.pairs.key_vocab["shop"])
    assert int(selected.sum()) == 3
    assert masked.value_ids[0, 1, selected].eq(MASK).all()
    assert int((masked.value_ids != batch.value_ids).sum()) == 3
    assert torch.equal(masked.key_ids, batch.key_ids)
    assert torch.equal(masked.positions, batch.positions)
    assert target.token_id == scorer.run.tokenizer.vocabulary.byte_offset + ord("b")
    assert target.position == int(torch.where(selected)[0][1])
    with pytest.raises(ValueError, match="no token at offset"):
        prepare_masked(scorer, batch, 1, "shop", "x", 1)
    with pytest.raises(ValueError, match="outside the visible field"):
        prepare_masked(scorer, batch, 1, "shop", token_offset=3)
    table, checks = explain_scalar(scorer, masked, target)
    with torch.no_grad():
        reference = scorer.run.model(masked, compute_loss=False).logits[
            0, target.event, target.position
        ]
    assert checks["value"] == pytest.approx(reference[target.token_id].item(), abs=1e-5)
    assert checks["probability"] == pytest.approx(
        reference.softmax(-1)[target.token_id].item(), abs=1e-6
    )
    assert checks["input_sum"] == pytest.approx(table.relevance.sum())
    assert checks["input_sum"] + checks["residual"] == pytest.approx(checks["value"])
    shop = table.query("scope == 'event' and field == 'shop' and input == 'value'")
    assert set(shop.query("event == 1").component) == {"special"}
    assert shop.groupby("event").relevance.sum().abs().gt(0).all()
    assert set(table.component) == {"value", "key", "calendar", "position", "special"}


@pytest.mark.parametrize("kind", ["masked", "coordinate"])
def test_customer_cutoff_reordering_and_visible_field_control(example, kind):
    scorer, events, encode = example

    def attribution(batch, row):
        if kind == "masked":
            batch, target = prepare_masked(scorer, batch, 1, "shop", row=row)
        else:
            target = UsrCoordinate(3)
        return explain_scalar(scorer, batch, target, row=row)

    original = encode(events)
    table, checks = attribution(original, 0)
    changed_other = replace(events[-1], categorical={"shop": "def", "channel": "tap"})
    after_cutoff = replace(
        events[0], event_id="future", event_timestamp=events[0].event_timestamp + timedelta(days=9)
    )
    changed = encode([*events[:-1], changed_other, after_cutoff])
    for batch, row in [(changed, 0), (select_rows(original, [1, 0]), 1)]:
        same_table, same_checks = attribution(batch, row)
        pd.testing.assert_frame_equal(table, same_table, atol=1e-5, rtol=0)
        assert checks["value"] == pytest.approx(same_checks["value"], abs=1e-5)
    changed_visible = replace(events[0], categorical={"shop": "def", "channel": "tap"})
    different, _ = attribution(encode([changed_visible, *events[1:]]), 0)
    assert not np.allclose(table.relevance.to_numpy(), different.relevance.to_numpy(), atol=1e-6)


def test_padding_and_other_customer_receive_zero_relevance(example):
    scorer, events, encode = example
    batch = encode(events)
    amounts = explain(scorer.run.model, batch, UsrCoordinate(0), row=1).relevance
    for tensor in amounts.values():
        assert torch.count_nonzero(tensor[0]) == 0
    for name in ("event_key", "event_value", "event_position"):
        assert torch.count_nonzero(amounts[name][~batch.token_mask.bool()]) == 0
    for name in ("profile_key", "profile_value", "profile_position"):
        assert torch.count_nonzero(amounts[name][~batch.prof_mask.bool()]) == 0
    for name in ("calendar", "evt"):
        assert torch.count_nonzero(amounts[name][~batch.event_mask.bool()]) == 0


def test_coordinate_plot_separates_profile_and_event_fields() -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    from tfm.diagnose.pragma_plots import plot_event_fields

    table = pd.DataFrame(
        [
            ("event", 0, "country", "key", 0.1),
            ("event", 0, "country", "value", 0.2),
            ("profile", -1, "country", "value", -0.5),
            ("profile", -1, "age_band", "value", 0.4),
        ],
        columns=["scope", "event", "field", "component", "relevance"],
    )
    figure = plot_event_fields(
        table, "Customer coordinate", "coordinate units", include_profile=True
    )
    try:
        axis = figure.axes[0]
        assert [tick.get_text() for tick in axis.get_yticklabels()] == ["0", "Profile"]
        fields = [tick.get_text() for tick in axis.get_xticklabels()]
        values = axis.images[0].get_array()
        np.testing.assert_allclose(values[:, fields.index("country")], [0.3, -0.5])
        assert np.ma.is_masked(values[0, fields.index("age_band")])
    finally:
        plt.close(figure)
