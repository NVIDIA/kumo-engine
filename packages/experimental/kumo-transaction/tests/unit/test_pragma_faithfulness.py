# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
import torch

from tfm.contracts.kvt import KeyValueTimeBatch
from tfm.contracts.schema import EntityProfile, LifelongItem, TransactionEvent
from tfm.diagnose.pragma_faithfulness import (
    _bootstrap,
    _curves,
    _Field,
    _fields,
    _masked,
    _perturb_source,
    _rankings,
)
from tfm.features.tokenizers.key_value_time import MASK


def test_value_mask_keeps_key_time_padding_and_other_occurrences():
    batch = KeyValueTimeBatch(
        key_ids=torch.tensor([[[12, 12, 13], [12, 0, 0]]]),
        value_ids=torch.tensor([[[20, 21, 40], [22, 0, 0]]]),
        positions=torch.tensor([[[0, 1, 0], [0, 0, 0]]]),
        token_mask=torch.tensor([[[1, 1, 1], [1, 0, 0]]]),
        event_mask=torch.ones((1, 2), dtype=torch.long),
        time_log=torch.tensor([[6.0, 0.0]]),
        events={"hour": torch.tensor([[0, 12]])},
        prof_key_ids=torch.tensor([[14, 14, 14]]),
        prof_value_ids=torch.tensor([[50, 51, 52]]),
        prof_positions=torch.tensor([[0, 1, 0]]),
        prof_mask=torch.ones((1, 3), dtype=torch.long),
        prof_time_log=torch.tensor([[7.0, 7.0, 4.0]]),
    )
    fields = _fields(batch, {12: "merchant", 13: "amount", 14: "milestone"})
    assert fields == [
        _Field(0, 0, 2, "merchant"),
        _Field(0, 2, 3, "amount"),
        _Field(1, 0, 1, "merchant"),
        _Field(-1, 0, 2, "milestone"),
        _Field(-1, 2, 3, "milestone"),
    ]
    changed = _masked(batch, [fields[0], fields[-1]])
    assert changed.value_ids.tolist() == [[[MASK, MASK, 40], [22, 0, 0]]]
    assert changed.prof_value_ids.tolist() == [[50, 51, MASK]]
    assert changed.key_ids is batch.key_ids and changed.time_log is batch.time_log
    assert changed.events is batch.events and changed.token_mask is batch.token_mask
    assert batch.value_ids[0, 0, 0] == 20


def test_rankings_order_signed_occurrence_sums_with_same_random_budget():
    fields = [_Field(0, 0, 2, "merchant"), _Field(0, 2, 3, "amount"), _Field(-1, 0, 1, "age")]
    lrp = {
        "event_value": torch.tensor([[[8.0, -7.9, -4.0]]]),
        "profile_value": torch.tensor([[3.0]]),
    }
    grad = {
        "event_value": torch.tensor([[[6.0, 4.0, 1.0]]]),
        "profile_value": torch.tensor([[2.0]]),
    }
    ranks = _rankings(fields, lrp, grad, np.random.default_rng(42))
    assert ranks["most_relevant"] == [fields[1], fields[2], fields[0]]
    assert ranks["least_relevant"] == [fields[0], fields[2], fields[1]]
    assert ranks["input_x_gradient"] == [fields[0], fields[2], fields[1]]
    assert ranks == _rankings(fields, lrp, grad, np.random.default_rng(42))
    seen = []

    def intervened(selected):
        seen.append(frozenset(selected))
        return 20 - sum(f.start + 1 for f in selected)

    curves = pd.DataFrame(_curves("user", "masked_logit", ranks, [0, 0.25, 1], 20, intervened))
    assert len(set(seen)) == len(seen)
    assert curves.loc[curves.fraction == 0.25, "n_perturbed"].unique().tolist() == [1]
    assert curves.loc[curves.fraction == 1, "perturbed"].unique().tolist() == [15]


def test_bootstrap_pairs_customers_even_if_rank_orders_differ():
    data = pd.DataFrame(
        [
            (u, rank, 10 * i + delta, "churn_margin", 0.5)
            for rank, delta in [("random", 0), ("most_relevant", -1), ("least_relevant", 2)]
            for i, u in [(1, "a"), (2, "b"), (3, "c")]
        ],
        columns=["entity_id", "ranking", "abs_change", "target", "fraction"],
    ).sample(frac=1, random_state=9)
    result = _bootstrap(data, 42)
    most = result[result.ranking == "most_relevant"].iloc[0]
    # Most-first is worse than random for every customer. Keep the adverse result.
    assert most.paired_vs_random == most.paired_ci_low == most.paired_ci_high == -1
    assert most.ci_low < most.mean_abs_change < most.ci_high
    with pytest.raises(ValueError, match="missing observations"):
        _bootstrap(data.iloc[1:], 42)


def test_source_edit_changes_values_at_fixed_event_and_milestone_times():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    event = TransactionEvent(
        "u", "e", now, numeric={"amount": 5.0}, categorical={"merchant": "café"}
    )
    profile = EntityProfile("u", now, {"region": "west"}, (LifelongItem("joined", now),))
    fields = [_Field(0, 0, 1, "amount"), _Field(0, 1, 2, "merchant"), _Field(-1, 0, 1, "region")]
    changed, replacement = _perturb_source([event, event], profile, fields, {"amount": "numeric"})
    assert changed[0].numeric == {"amount": 0.0}
    assert len(changed[0].categorical["merchant"].encode()) == len("café".encode())
    assert changed[0].event_id == "e" and changed[0].event_timestamp == now
    assert changed[1] == event and event.numeric["amount"] == 5.0
    assert replacement.attributes == {"region": "~~~~"} and profile.attributes == {"region": "west"}
    assert replacement.lifelong == profile.lifelong
