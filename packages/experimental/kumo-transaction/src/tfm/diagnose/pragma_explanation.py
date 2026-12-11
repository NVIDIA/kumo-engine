# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Occurrence-level targets and relevance tables for a bound PRAGMA-like scorer."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any, Literal

import pandas as pd
import torch

from tfm.contracts.kvt import KeyValueTimeBatch
from tfm.diagnose.attnlrp import MaskedLogit, UsrCoordinate, explain
from tfm.diagnose.scalar_cost import measure_scalar_cost
from tfm.features.tokenizers.key_value_time import (
    EVT,
    MASK,
    SPECIAL_TOKENS,
    USR,
    KeyValueTimeTokenizer,
)
from tfm.inference.churn_bundle import ChurnScorer
from tfm.layers.profile_history import ProfileHistoryModel


def prepare_masked(
    scorer: ChurnScorer,
    batch: KeyValueTimeBatch,
    event: int,
    field: str,
    target_value: str | None = None,
    token_offset: int = 0,
    *,
    row: int = 0,
) -> tuple[KeyValueTimeBatch, MaskedLogit]:
    """Mask every encoded value token of one field, selecting one prediction position.

    Event and token offset count from zero within the retained history and field.
    By default the target is the original value token. For a supplied value, the
    fitted tokenizer selects its token at the same offset, including bins or hashes.
    """
    tokenizer = scorer.run.tokenizer
    if not 0 <= row < batch.batch_size or not 0 <= event < batch.key_ids.shape[1]:
        raise ValueError("The requested customer or event is outside the encoded batch.")
    key_id = tokenizer.pairs.key_vocab.get(field)
    if key_id is None:
        raise ValueError(f"Unknown fitted field {field!r}.")
    visible = batch.token_mask[row, event].bool() & batch.event_mask[row, event].bool()
    positions = torch.where(visible & batch.key_ids[row, event].eq(key_id))[0]
    if not positions.numel():
        raise ValueError(f"Event {event} contains no visible tokens for {field!r}.")
    if not 0 <= token_offset < len(positions):
        raise ValueError(f"Token offset {token_offset} is outside the visible field.")
    position = int(positions[token_offset])
    target_id = int(batch.value_ids[row, event, position])
    if target_value is not None:
        target_tokens, _ = tokenizer.vocabulary.value_tokens(field, target_value)
        if token_offset >= len(target_tokens):
            raise ValueError(f"Target value for {field!r} has no token at offset {token_offset}.")
        target_id = target_tokens[token_offset]
    values = batch.value_ids.clone()
    values[row, event, positions] = MASK
    return replace(batch, value_ids=values), MaskedLogit(event, position, target_id)


def _occurrences(
    tokenizer: KeyValueTimeTokenizer,
    batch: KeyValueTimeBatch,
    relevance: dict[str, torch.Tensor],
    calendar_names: tuple[str, ...],
    row: int,
) -> pd.DataFrame:
    fields = tokenizer.field_names()
    tokens = tokenizer.vocabulary.id_to_token
    rows: list[tuple[Any, ...]] = []

    def append_tokens(
        scope: str,
        event: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        mask: torch.Tensor,
        attributions: dict[str, torch.Tensor],
    ) -> None:
        for position in torch.where(mask.bool())[0].tolist():
            key, value = int(keys[position]), int(values[position])
            field = fields.get(key, tokens[key])
            for part, token_id in (("key", key), ("value", value), ("position", None)):
                special = token_id is not None and token_id < len(SPECIAL_TOKENS)
                rows.append(
                    (
                        scope,
                        event,
                        field,
                        position,
                        "special" if special else part,
                        part,
                        token_id,
                        tokens[token_id] if token_id is not None else None,
                        float(attributions[part][position]),
                    )
                )

    for event in torch.where(batch.event_mask[row].bool())[0].tolist():
        append_tokens(
            "event",
            event,
            batch.key_ids[row, event],
            batch.value_ids[row, event],
            batch.token_mask[row, event],
            {part: relevance[f"event_{part}"][row, event] for part in ("key", "value", "position")},
        )
        rows.append(
            (
                "event",
                event,
                "[EVT]",
                -1,
                "special",
                "summary",
                EVT,
                "[EVT]",
                float(relevance["evt"][row, event]),
            )
        )
        for name, amount in zip(calendar_names, relevance["calendar"][row, event], strict=True):
            rows.append(
                ("event", event, name, -1, "calendar", "calendar", None, None, float(amount))
            )
    append_tokens(
        "profile",
        -1,
        batch.prof_key_ids[row],
        batch.prof_value_ids[row],
        batch.prof_mask[row],
        {part: relevance[f"profile_{part}"][row] for part in ("key", "value", "position")},
    )
    rows.append(
        (
            "profile",
            -1,
            "[USR]",
            -1,
            "special",
            "summary",
            USR,
            "[USR]",
            float(relevance["usr"][row]),
        )
    )
    columns = pd.Index(
        [
            "scope",
            "event",
            "field",
            "position",
            "component",
            "input",
            "token_id",
            "token",
            "relevance",
        ]
    )
    table = pd.DataFrame(rows, columns=columns)
    table["token_id"] = table["token_id"].astype("Int64")
    return table


def explain_scalar(
    scorer: ChurnScorer,
    batch: KeyValueTimeBatch,
    target: MaskedLogit | UsrCoordinate,
    *,
    method: Literal["attnlrp", "input_x_gradient"] = "attnlrp",
    row: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Explain one scalar at the loaded run's precision and label each input occurrence."""
    run = scorer.run
    if not isinstance(run.model, ProfileHistoryModel):
        raise ValueError("A profile_history model with a customer readout is required.")
    model = run.model.to(run.device)
    with measure_scalar_cost() as costs:
        result = explain(
            model, batch.to(run.device), target, method=method, row=row, precision=run.precision
        )
    table = _occurrences(
        run.tokenizer, batch.to(torch.device("cpu")), result.relevance, model.event_arrays, row
    )
    input_sum = float(table["relevance"].sum())
    checks = {
        "target": {"kind": type(target).__name__, **asdict(target)},
        "value": result.value,
        "probability": result.probability,
        "embedding": result.embedding.tolist(),
        "precision": run.precision,
        "method": method,
        "input_sum": input_sum,
        "residual": result.value - input_sum,
        "accounting": result.accounting,
        "embedding_max_abs_diff": result.embedding_max_abs_diff,
        "target_abs_diff": result.target_abs_diff,
        **costs,
        "attribution_runtime_seconds": result.runtime_seconds,
        "peak_cuda_bytes": result.peak_cuda_bytes,
    }
    return table, checks
