# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Example models score batches whose histories are empty, as after ``DropTable``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "pragma-fraud" / "transaction_model.py"


def _module():
    spec = importlib.util.spec_from_file_location("pragma_transaction_model", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _batch(users: int, events: list[int], tokens: int = 3) -> SimpleNamespace:
    """A model batch of the PRAGMA contract's shape: ``events[i]`` transactions for user i."""
    width = max(events, default=0)
    total = sum(events)
    generator = torch.Generator().manual_seed(0)
    indices = torch.full((users, width), -1)
    valid = torch.zeros(users, width, dtype=torch.bool)
    start = 0
    for user, count in enumerate(events):
        indices[user, :count] = torch.arange(start, start + count)
        valid[user, :count] = True
        start += count
    ids = torch.arange(users * 5).reshape(users, 5) % 49 + 1  # user i's profile is fixed
    profile = {"value_ids": ids, "field_ids": ids.flip(1), "valid": ids > 0}
    history = {
        "value_ids": torch.randint(1, 50, (total * tokens,), generator=generator),
        "field_ids": torch.randint(1, 50, (total * tokens,), generator=generator),
        "valid": torch.ones(total * tokens, dtype=torch.bool),
        "field_offsets": torch.arange(0, total * tokens + 1, tokens),
        "sequence": {"event_indices": indices, "valid": valid},
    }
    timing = {"age_days": {"values": torch.rand(users, width, generator=generator)}}
    return SimpleNamespace(
        inputs={"profile": profile, "history": history, "history_timing": timing}
    )


def test_fraud_model_scores_users_without_transactions():
    module = _module()
    torch.manual_seed(0)
    model = module.FraudModel(module.TransactionEncoder(50)).eval()
    with torch.no_grad():
        empty = model(_batch(2, [0, 0]))
        mixed = model(_batch(3, [0, 0, 2]))
    assert empty.shape == (2,) and torch.isfinite(empty).all()
    # A user's score does not depend on the other users in its batch.
    torch.testing.assert_close(empty, mixed[:2])
