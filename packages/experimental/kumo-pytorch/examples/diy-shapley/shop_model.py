# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shop data with its planted rule, its contract, the model, and helpers for this example."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

import kumo.pytorch as kp

DAY = 86_400
CATEGORIES = ("books", "games", "music")
SEGMENTS = ("gold", "silver", "bronze")  # a decoy: assigned at random, no effect
Tables = dict[str, list[dict[str, Any]]]


def daily_rate(recent_games: int) -> float:
    """The planted rule: the chance of buying today, from games bought in the last 14 days."""

    return min(0.05 + 0.12 * recent_games, 0.7)


def make_tables(n_users: int = 300, days: int = 63, seed: int = 0) -> Tables:
    """Users and their purchases. Only recent ``games`` purchases make a user buy again."""

    rng = random.Random(seed)
    users, purchases = [], []
    for user_id in range(1, n_users + 1):
        users.append({"user_id": user_id, "segment": rng.choice(SEGMENTS)})
        games_days: list[int] = []
        for day in range(days):
            recent_games = sum(1 for d in games_days if day - 14 <= d < day)
            if rng.random() < daily_rate(recent_games):
                category = rng.choice(CATEGORIES)
                purchases.append(
                    {
                        "purchase_id": len(purchases) + 1,
                        "user_id": user_id,
                        "at": day * DAY + rng.randrange(DAY),
                        "amount": round(rng.uniform(2, 60), 2),
                        "category": category,
                    }
                )
                if category == "games":
                    games_days.append(day)
    return {"users": users, "purchases": purchases}


def contract() -> kp.DataLoaderSpec:
    """Segment, an all-time purchase count, and the last 14 days of purchases as events.

    ``recent_count`` (purchases in the last 14 days) is in the batch for the notebook's
    exactness check; the model does not read it. The label counts next week's purchases.
    """

    users = {"user_id": kp.DType("int64"), "segment": kp.DType("string")}
    purchases = {
        "purchase_id": kp.DType("int64"),
        "user_id": kp.DType("int64"),
        "at": kp.DType("timestamp", unit="s", timezone="UTC"),
        "amount": kp.DType("float64"),
        "category": kp.DType("string"),
    }
    schema = kp.DataSchema(
        tables=(
            kp.TableSpec("users", "user_id", users, time_column=kp.NON_TEMPORAL),
            kp.TableSpec("purchases", "purchase_id", purchases, time_column="at"),
        ),
        relations=(kp.RelationSpec("user_purchases", "users", "user_id", "purchases", "user_id"),),
    )
    history = kp.Rows(("user_purchases",), kp.TimeWindow("at", stop=0))
    two_weeks = kp.Rows(("user_purchases",), kp.TimeWindow("at", -14 * DAY, 0))
    next_week = kp.Rows(("user_purchases",), kp.TimeWindow("at", start=0, stop=7 * DAY))
    sample = kp.SampleSpec(
        entity=kp.EntitySpec("users", entity_type="user"),
        entity_values={
            "segment": kp.Field(column="segment"),
            "purchases_so_far": kp.Aggregate(history, "count", dtype=kp.DType("int64")),
            "recent_count": kp.Aggregate(two_weeks, "count", dtype=kp.DType("int64")),
        },
        events={
            "recent": kp.EventSpec(
                two_weeks,
                fields={
                    "amount": kp.Field(column="amount"),
                    "category": kp.Field(column="category"),
                },
                limit=16,
                order="descending",
            )
        },
        targets={"next_week": kp.Aggregate(next_week, "count", dtype=kp.DType("int64"))},
    )
    user = kp.Fields(
        (
            kp.Encode("segment", kp.Vocabulary()),
            kp.Encode("purchases_so_far", kp.ZScore()),
            kp.Encode("recent_count", kp.Raw()),
        ),
        row=kp.Columns(),
    )
    recent = kp.Fields(
        (kp.Encode("amount", kp.ZScore()), kp.Encode("category", kp.Vocabulary())),
        row=kp.Columns(),
    )
    batch = kp.BatchSpec(
        inputs={
            "user": kp.Input(kp.EntitySource(), user, kp.Separate()),
            "recent": kp.Input(kp.EventSource(("recent",)), recent, kp.Padded()),
        },
        targets={"active": kp.LabelTarget("next_week", kp.Raw())},
        batching=kp.Batching(max_samples=64),
    )
    return kp.DataLoaderSpec(schema, sample, batch)


class ShopModel(nn.Module):
    """Segment, the all-time count and a sum over recent purchases, into one log-odds."""

    def __init__(self, output_schema: Mapping[str, Any]) -> None:
        super().__init__()
        user, recent = output_schema["inputs"]["user"], output_schema["inputs"]["recent"]
        self.segment = nn.Embedding(user["segment"]["vocabulary_size"], 4)
        self.category = nn.Embedding(recent["category"]["vocabulary_size"], 8)
        self.head = nn.Sequential(nn.Linear(4 + 1 + 8 + 1, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, batch: kp.Batch) -> torch.Tensor:
        user, recent = batch.inputs["user"], batch.inputs["recent"]
        valid = recent["valid"].unsqueeze(-1).float()
        events = torch.cat(
            (
                self.category(recent["category"]["values"]),
                recent["amount"]["values"].unsqueeze(-1),
            ),
            dim=-1,
        )
        pooled = (events * valid).sum(1)  # a sum, so the model can count
        features = torch.cat(
            (
                self.segment(user["segment"]["values"]),
                user["purchases_so_far"]["values"].unsqueeze(-1),
                pooled,
            ),
            dim=-1,
        )
        return self.head(features).squeeze(-1)


def anchors(days: Sequence[int], split: str | None, n_users: int = 300) -> list[kp.SampleRequest]:
    return [
        kp.SampleRequest(f"u{user}-d{day}", user, day * DAY, split=split)
        for day in days
        for user in range(1, n_users + 1)
    ]


def auroc(labels: Sequence[float], scores: Sequence[float]) -> float:
    """Area under the ROC curve: the chance a positive outscores a negative (ties count half)."""

    positives = [s for s, y in zip(scores, labels, strict=True) if y]
    negatives = [s for s, y in zip(scores, labels, strict=True) if not y]
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def rounded(value: Any, digits: int = 2) -> Any:
    """``value`` with every float rounded to ``digits`` decimals."""

    if isinstance(value, float):
        return 0.0 if math.isclose(value, 0.0, abs_tol=10**-digits / 2) else round(value, digits)
    if isinstance(value, Mapping):
        return {str(key): rounded(item, digits) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [rounded(item, digits) for item in value]
    return value


def write_json(path: str, value: Any) -> None:
    """Sorted, indented JSON."""

    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
