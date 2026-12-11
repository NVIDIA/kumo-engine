# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Customer-paired perturbation study for a frozen PRAGMA-like model and churn arm."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch

from tfm.contracts.kvt import KeyValueTimeBatch
from tfm.contracts.schema import EntityProfile, TransactionEvent
from tfm.data.adapters.pragmatiq import load_pragmatiq_dataset
from tfm.diagnose.attnlrp import MaskedLogit, UsrCoordinate, explain
from tfm.diagnose.churn_margin import churn_margin
from tfm.diagnose.pragma_explanation import prepare_masked
from tfm.features.tokenizers.key_value_time import MASK
from tfm.features.tokenizers.vocabulary import event_fields
from tfm.inference.churn_bundle import EMBEDDING_ATOL, ChurnScorer
from tfm.inference.kvt_run import AsOf
from tfm.layers.profile_history import ProfileHistoryModel


@dataclass(frozen=True)
class _Field:
    """Contiguous value tokens of one field occurrence. Event -1 denotes the profile."""

    event: int
    start: int
    stop: int
    name: str


def _fields(batch: KeyValueTimeBatch, names: Mapping[int, str]) -> list[_Field]:
    if batch.batch_size != 1:
        raise ValueError("The study explains one customer at a time")
    fields = []
    keys = batch.key_ids[0].cpu().numpy()
    widths = batch.token_mask[0].sum(-1).tolist()
    profile = batch.prof_key_ids[0].cpu().numpy()
    profile_width = int(batch.prof_mask[0].sum())
    positions = batch.positions[0].cpu().numpy()
    profile_pos = batch.prof_positions[0].cpu().numpy()
    # A repeated profile key at position zero opens a new occurrence, even when
    # the immediately preceding milestone happened to have the same name.
    for event, row, pos in [
        *((n, keys[n, :w], positions[n, :w]) for n, w in enumerate(widths)),
        (-1, profile[:profile_width], profile_pos[:profile_width]),
    ]:
        starts = np.flatnonzero(pos == 0).tolist()
        for i, start in enumerate(starts):
            stop = starts[i + 1] if i + 1 < len(starts) else len(row)
            name = names.get(int(row[start]))
            if name is not None:
                fields.append(_Field(event, start, stop, name))
    return fields


def _masked(batch: KeyValueTimeBatch, fields: Sequence[_Field]) -> KeyValueTimeBatch:
    """Replace every visible value token in a selected occurrence. Keys and lengths survive."""
    event_mask = np.zeros(tuple(batch.value_ids.shape[1:]), dtype=bool)
    profile_mask = np.zeros(tuple(batch.prof_value_ids.shape[1:]), dtype=bool)
    for field in fields:
        if field.event == -1:
            profile_mask[field.start : field.stop] = True
        else:
            event_mask[field.event, field.start : field.stop] = True
    return replace(
        batch,
        value_ids=batch.value_ids.masked_fill(batch.value_ids.new_tensor(event_mask).bool(), MASK),
        prof_value_ids=batch.prof_value_ids.masked_fill(
            batch.prof_value_ids.new_tensor(profile_mask).bool(), MASK
        ),
    )


def _rankings(
    fields: Sequence[_Field],
    lrp: Mapping[str, torch.Tensor],
    grad: Mapping[str, torch.Tensor],
    rng: np.random.Generator,
) -> dict[str, list[_Field]]:
    def magnitude(relevance: Mapping[str, torch.Tensor]) -> list[float]:
        events = relevance["event_value"][0].numpy()
        profile = relevance["profile_value"][0].numpy()
        return [
            abs(float((profile if f.event == -1 else events[f.event])[f.start : f.stop].sum()))
            for f in fields
        ]

    scores = magnitude(lrp)
    gradients = magnitude(grad)
    indices = range(len(fields))
    return {
        "most_relevant": [fields[i] for i in sorted(indices, key=scores.__getitem__, reverse=True)],
        "least_relevant": [fields[i] for i in sorted(indices, key=scores.__getitem__)],
        "random": [fields[i] for i in rng.permutation(len(fields))],
        "input_x_gradient": [
            fields[i] for i in sorted(indices, key=gradients.__getitem__, reverse=True)
        ],
    }


def _curves(
    user: str,
    target: str,
    rankings: dict[str, list[_Field]],
    fractions: Sequence[float],
    baseline: float,
    measure: Callable[[Sequence[_Field]], float],
) -> list[dict[str, Any]]:
    # Different rankings coincide at 0%, 100%, and sometimes at intermediate
    # budgets on a short history. Each distinct intervention needs one forward.
    cache = {frozenset(): baseline}
    rows = []
    for ranking, ordered in rankings.items():
        for fraction in fractions:
            n = math.ceil(fraction * len(ordered))
            selected = ordered[:n]
            key = frozenset(selected)
            if key not in cache:
                cache[key] = measure(selected)
            value = cache[key]
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite {target} for {user} at {ranking} fraction {fraction}")
            rows.append(
                dict(
                    entity_id=user,
                    target=target,
                    ranking=ranking,
                    fraction=fraction,
                    n_fields=len(ordered),
                    n_perturbed=n,
                    baseline=baseline,
                    perturbed=value,
                    change=value - baseline,
                    abs_change=abs(value - baseline),
                )
            )
    return rows


def _source_replacement(value: str) -> str:
    # The byte tokenizer reads up to 32 bytes per field. Equal byte lengths
    # preserve both token positions and any truncation at the end of an event.
    width = max(1, len(value.encode("utf-8")))
    return ("#" if value.startswith("~") else "~") * width


def _perturb_source(
    events: Sequence[TransactionEvent],
    profile: EntityProfile,
    fields: Sequence[_Field],
    field_kinds: Mapping[str, str],
) -> tuple[list[TransactionEvent], EntityProfile]:
    changed = list(events)
    attrs = dict(profile.attributes)
    event_fields_to_change: dict[int, list[str]] = {}
    for f in fields:
        if f.event == -1:
            value = str(attrs[f.name])
            attrs[f.name] = (
                "0" if field_kinds.get(f.name) == "numeric" else _source_replacement(value)
            )
        else:
            event_fields_to_change.setdefault(f.event, []).append(f.name)
    for index, names in event_fields_to_change.items():
        event = events[index]
        cats, nums, texts = dict(event.categorical), dict(event.numeric), dict(event.text)
        for name in names:
            if name in nums and field_kinds.get(name) == "text":
                # A number represented as byte text needs its original byte count.
                texts[name] = _source_replacement(str(nums.pop(name)))
            elif name in nums:
                nums[name] = 0.0
            elif name in texts:
                texts[name] = _source_replacement(texts[name])
            elif name in cats:
                cats[name] = _source_replacement(cats[name])
            else:
                raise ValueError(f"{name!r} is absent from source event {event.event_id}")
        changed[index] = replace(event, categorical=cats, numeric=nums, text=texts)
    return changed, replace(profile, attributes=attrs)


def _bootstrap(curves: pd.DataFrame, seed: int, draws: int = 2000) -> pd.DataFrame:
    """Resample customers with replacement, sharing draws across curves and contrasts."""
    users = sorted(curves.entity_id.unique())
    draws_by_user = np.random.default_rng(seed).integers(0, len(users), size=(draws, len(users)))
    rows = []
    for key, group in curves.groupby(["target", "fraction"], sort=True):
        target, fraction = cast(tuple[str, float], key)
        pivot = group.pivot(index="entity_id", columns="ranking", values="abs_change").reindex(
            users
        )
        if pivot.isna().to_numpy().any():
            raise ValueError("The paired study has missing observations")
        for rank in pivot:
            values = pivot[rank].to_numpy(dtype=np.float64)
            row: dict[str, Any] = dict(
                target=target, fraction=fraction, ranking=rank, n_customers=len(users)
            )
            for data, columns in (
                (values, ("mean_abs_change", "ci_low", "ci_high")),
                (
                    values - pivot["random"].to_numpy(),
                    ("paired_vs_random", "paired_ci_low", "paired_ci_high"),
                ),
                (
                    values - pivot["most_relevant"].to_numpy(),
                    ("paired_vs_most", "vs_most_ci_low", "vs_most_ci_high"),
                ),
            ):
                interval = np.quantile(data[draws_by_user].mean(axis=1), [0.025, 0.975])
                row.update(zip(columns, (data.mean(), *interval), strict=True))
            rows.append(row)
    return pd.DataFrame(rows)


def _original(
    model: ProfileHistoryModel,
    work: KeyValueTimeBatch,
    target: MaskedLogit | UsrCoordinate,
    changes: Sequence[_Field],
) -> float:
    with torch.inference_mode():
        output = model(_masked(work, changes), compute_loss=False)
        if isinstance(target, MaskedLogit):
            if output.logits is None:
                raise ValueError("Missing masked logits")
            return float(output.logits[0, target.event, target.position, target.token_id])
        if output.embeddings is None:
            raise ValueError("Missing [USR] embedding")
        return float(output.embeddings[0, target.index])


def _case(
    scorer: ChurnScorer,
    model: ProfileHistoryModel,
    history: Sequence[TransactionEvent],
    profile: EntityProfile,
    request: AsOf,
    fractions: Sequence[float],
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    user = request.entity_id
    seq = scorer.histories(history, [request])[0]
    batch = scorer.run.encode([seq], {user: profile}).to(scorer.run.device)
    fields = _fields(batch, scorer.run.tokenizer.field_names())
    n_events = int(batch.event_mask.sum())
    visible_events = seq.events[-n_events:]
    last_source = next((f for f in fields if f.event == n_events - 1 and f.name == "source"), None)
    if last_source is None or len(fields) < 2:
        raise ValueError(f"Held-out history {user} lacks its expected source or context")
    masked, logit = prepare_masked(scorer, batch, last_source.event, last_source.name)
    scored = scorer.score(history, [profile], [request])
    tree = churn_margin(scorer, scored)
    coord = UsrCoordinate(tree.top_coordinates(1)[0])
    records: list[dict[str, Any]] = []
    evidence: dict[str, Any] = dict(
        entity_id=user,
        as_of=request.timestamp.isoformat(),
        masked_logit=asdict(logit),
        usr_coordinate=asdict(coord),
        n_visible_events=n_events,
        checks={},
    )
    for target, name in ((logit, "masked_logit"), (coord, "usr_coordinate")):
        work = masked if isinstance(target, MaskedLogit) else batch
        candidates = [f for f in fields if f != last_source or isinstance(target, UsrCoordinate)]
        # The neural study fixes FP32 and uses the ordinary model for every measurement.
        lrp = explain(model, work, target)
        grad = explain(model, work, target, method="input_x_gradient")
        ranks = _rankings(candidates, lrp.relevance, grad.relevance, rng)

        original = partial(_original, model, work, target)
        base = original([])
        if abs(base - lrp.value) > EMBEDDING_ATOL or abs(base - grad.value) > EMBEDDING_ATOL:
            raise ValueError(f"{name} changed between ranking and original-model measurement")
        evidence["checks"][name] = {
            "value": base,
            "input_accounting": lrp.accounting,
            "runtime_seconds": lrp.runtime_seconds,
            "peak_cuda_bytes": lrp.peak_cuda_bytes,
        }
        records.extend(_curves(user, name, ranks, fractions, base, original))
        if isinstance(target, UsrCoordinate):
            # Milestones encode their own key as their value and have no source value to edit.
            # Attribute fields precede milestones in the profile prefix.
            attribute_tokens = sum(
                len(scorer.run.tokenizer.vocabulary.value_tokens(key, str(value))[0])
                for key, value in profile.attributes.items()
            )
            static = {
                f
                for f in fields
                if f.event == -1 and f.start < attribute_tokens and f.name in profile.attributes
            }
            source_names = [event_fields(e).keys() for e in visible_events]
            editable = static | {
                f for f in candidates if f.event >= 0 and f.name in source_names[f.event]
            }
            if not editable:
                raise ValueError(f"No editable source fields for held-out customer {user}")
            source_ranks = {
                name: [f for f in ranked if f in editable] for name, ranked in ranks.items()
            }

            def margin(changes: Sequence[_Field]) -> float:
                changed_events, changed_profile = _perturb_source(
                    visible_events, profile, changes, scorer.run.tokenizer.vocabulary.field_kind
                )
                # Preserve the entire input window for the tree's raw features, even if
                # the tokenizer cropped its event prefix more aggressively.
                events = [*seq.events[: len(seq.events) - n_events], *changed_events]
                result = scorer.score(events, [changed_profile], [request])
                features = np.concatenate([result.raw_features, result.embeddings], axis=1)
                return float(scorer.classifier.predict(features, output_margin=True)[0])

            records.extend(
                _curves(user, "churn_margin", source_ranks, fractions, tree.margin, margin)
            )
    return records, evidence


def run_faithfulness(
    scorer: ChurnScorer,
    book_path: str | Path,
    output_dir: str | Path,
    *,
    n_customers: int = 128,
    seed: int = 42,
    fractions: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 1.0),
) -> pd.DataFrame:
    """Export original-model perturbation curves and paired customer-bootstrap intervals.

    Explain the observed source token at the last visible event and the embedding
    coordinate with the largest absolute tree contribution for that customer.
    All rankings use the absolute signed sum over a field's *value* occurrences,
    matching the neural intervention. The churn experiment uses the coordinate's
    rankings to propose edits to editable source fields, then calls the full scorer.
    """
    fractions = tuple(fractions)
    if (
        not fractions
        or fractions != tuple(sorted(set(fractions)))
        or any(not 0 <= f <= 1 for f in fractions)
    ):
        raise ValueError("Supply unique increasing fractions from zero to one")
    model = scorer.run.model
    if not isinstance(model, ProfileHistoryModel):
        raise TypeError("The faithfulness study requires the profile-history model")
    model.to(scorer.run.device).eval()
    heldout = scorer.heldout()
    times = dict(zip(heldout["entity_ids"].tolist(), heldout["as_of_us"].tolist(), strict=True))
    if len(times) != len(heldout["entity_ids"]):
        raise ValueError("Expected one churn cutoff per held-out customer")
    if not 1 <= n_customers <= len(times):
        raise ValueError(f"Requested {n_customers} customers from {len(times)} held-out rows")
    rng = np.random.default_rng(seed)
    users = rng.choice(sorted(times), size=n_customers, replace=False).tolist()
    book = load_pragmatiq_dataset(
        book_path, users=users, load_labels=False, attach_fraud_labels=False
    )
    events: dict[str, list[TransactionEvent]] = {u: [] for u in users}
    for event in book.events:
        events[event.entity_id].append(event)
    profiles = {p.entity_id: p for p in book.profiles}
    rows = []
    cases = []
    for user in users:
        timestamp = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=int(times[user]))
        curves, case = _case(
            scorer, model, events[user], profiles[user], AsOf(user, timestamp), fractions, rng
        )
        rows.extend(curves)
        cases.append(case)
    measurements = pd.DataFrame(rows)
    summary = _bootstrap(measurements, seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    measurements.to_csv(output / "customer_curves.csv", index=False)
    summary.to_csv(output / "paired_curves.csv", index=False)
    experiment = {
        "checkpoint_sha256": scorer.run.checkpoint_sha256,
        "tokenizer_sha256": scorer.run.tokenizer_state.sha256,
        "seed": seed,
        "book": str(book_path),
        "n_customers": n_customers,
        "fractions": fractions,
        "sampling": "Uniform without replacement from sorted held-out customers, at each recorded cutoff.",
        "masked_target": "Observed first source value token in the most recent event, with all source value tokens masked.",
        "coordinate_target": "Largest absolute embedding TreeSHAP contribution on each customer's original churn margin.",
        "rankings": "Absolute sum of signed value-token relevance per occurrence. Ties follow event/token order; profile follows events.",
        "intervention": "Replace all selected value tokens with [MASK]. Fixed keys, positions, event times, token counts and scalar targets. Neural measurements use the original model in FP32.",
        "churn_intervention": "Coordinate rankings restricted to editable source fields. Replace numeric entries with zero and strings with equal-byte-length tildes (hashes for original tildes). Preserve keys, events and times; run the complete fitted scorer at deployment precision. Milestones have no separate editable source value.",
        "inference_precision": scorer.run.precision,
        "estimand": "Signed changes are perturbed minus original. Summaries average absolute within-customer change. Paired contrasts subtract the indicated comparator within each customer.",
        "bootstrap": "Pointwise 95% percentile intervals from 2,000 shared customer resamples with replacement.",
        "cases": cases,
    }
    (output / "study.json").write_text(json.dumps(experiment, indent=2, allow_nan=False) + "\n")
    return summary
