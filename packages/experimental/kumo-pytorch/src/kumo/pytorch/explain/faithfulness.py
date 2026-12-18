# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks that an attribution is faithful to the model: deletion and insertion curves,
deletions to flip, comparison orderings, a noise column, planted canaries, seed agreement
and timing.

Every edited score is computed by rebuilding the anchor's sample from edited source rows
(`Task.perturb` or `ServingAssembler.perturb`) and scoring it through a `ModelAdapter`, so
windows, aggregates and encoders all see each edit.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.contract.sample import Field, SampleRequest, destination_table
from kumo.pytorch.data.records import cutoff_to_epoch
from kumo.pytorch.edits import DeleteRows, Edit, ShiftTime

__all__ = [
    "REPORT_SCHEMA",
    "Curve",
    "EditGroup",
    "Faithfulness",
    "add_noise_column",
    "by_attribution",
    "edit_groups",
    "elapsed_since",
    "event_units",
    "newest_first",
    "noise_report",
    "oldest_first",
    "plant_canaries",
    "random_order",
    "rank_agreement",
    "score_by_elapsed",
    "seed_report",
    "unit_attributions",
]


# -- units -----------------------------------------------------------------------


@dataclass(frozen=True)
class EditGroup:
    """A unit a faithfulness check removes: a label and the edits that remove it.

    Not a contract `kumo.pytorch.Unit` declaration: turn the `UnitInstance`
    objects `Task.units` resolves into edit groups with `EditGroup.of` or
    `edit_groups`.

    :param label: a name, unique among the units of one anchor.
    :param edits: the edits that remove the unit, for example one `DeleteRows`.
    :param time: when the unit happened, for the newest-first and oldest-first
        orderings; any consistent unit, such as provenance event times.
    """

    label: str
    edits: tuple[Edit, ...]
    time: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "edits", tuple(self.edits))
        if not self.edits:
            raise ValueError(f"unit {self.label!r} needs at least one edit")

    @classmethod
    def of(cls, instance: Any) -> EditGroup:
        """The edit group of a `UnitInstance`: its edits, a label of the unit's name
        and its path (``"week:2024-01-01T00:00:00+00:00"``), and its newest row's
        time in epoch seconds."""

        from kumo.pytorch.data.records import timestamp_to_epoch
        from kumo.pytorch.units import UnitInstance, label_text

        if not isinstance(instance, UnitInstance):
            raise TypeError(f"EditGroup.of takes a UnitInstance, not {type(instance).__name__}")
        path = "/".join(str(label_text(label)) for label in instance.path)
        end = instance.end
        return cls(
            f"{instance.unit}:{path}",
            instance.edits(),
            None if end is None else timestamp_to_epoch(end),
        )


def edit_groups(units: Sequence[Any]) -> tuple[EditGroup, ...]:
    """`EditGroup.of` each `UnitInstance` of ``units``, such as `Task.units(request)`."""

    return tuple(EditGroup.of(instance) for instance in units)


def _groups(units: Sequence[Any]) -> tuple[EditGroup, ...]:
    units = tuple(units)
    for unit in units:
        if not isinstance(unit, EditGroup):
            hint = (
                "; convert resolved units with edit_groups(units)"
                if type(unit).__name__ == "UnitInstance"
                else ""
            )
            raise TypeError(f"units must be EditGroup, not {type(unit).__name__}{hint}")
    return units


def event_units(batch: Batch, input: str, *, sample: int = 0) -> tuple[EditGroup, ...]:
    """One unit per source row behind an event input of one sample, in input order.

    Each unit deletes its row (`DeleteRows`) and is labeled ``"table:key"``;
    its time is the event time from provenance. Rows the input left out under
    its limit are not units.

    :param batch: a batch built with ``provenance=True``, for example sample 0
        of ``task.perturb(request, [], provenance=True)``.
    :param input: the event input, such as ``"history"``.
    :param sample: the sample in ``batch``.
    """

    provenance = batch.metadata.get("provenance")
    if provenance is None:
        raise ValueError("event_units needs a batch built with provenance=True")
    if input not in provenance.events:
        raise KeyError(
            f"no event provenance for input {input!r}; inputs: {sorted(provenance.events)}"
        )
    units: dict[tuple[str, Any], EditGroup] = {}
    records = provenance.events[input].to_pylist()
    for record in sorted(
        (r for r in records if r["sample"] == sample and not r["excluded"]),
        key=lambda r: r["position"],
    ):
        identity = (record["table"], record["key"])
        if identity not in units:
            units[identity] = EditGroup(
                f"{record['table']}:{record['key']}",
                (DeleteRows(record["table"], [record["key"]]),),
                record["time"],
            )
    return tuple(units.values())


def unit_attributions(
    decoded: Any, units: Sequence[EditGroup], *, sample: int = 0
) -> dict[str, float]:
    """Per unit, the sum of a `decode` table's attributions over the rows it deletes.

    Elements of ``decoded`` (from `decode`, `captum_attribute` or
    `shap_attribute`) are matched to units by source table and key; elements
    no unit deletes, such as entity values, are left out. A row in several
    units, such as a day within a week, counts toward each.

    :param decoded: an Arrow table with ``sample``, ``table``, ``key`` and
        ``attribution`` columns.
    :param units: the units, each deleting rows with `DeleteRows`.
    :param sample: the sample in the decoded batch.
    """

    owners: dict[tuple[str, str], dict[str, None]] = {}
    for unit in _groups(units):
        for edit in unit.edits:
            if isinstance(edit, DeleteRows):
                for key in edit.keys:
                    owners.setdefault((edit.table, str(key)), {})[unit.label] = None
    totals = dict.fromkeys((unit.label for unit in units), 0.0)
    columns = decoded.select(["sample", "table", "key", "attribution"]).to_pydict()
    for at, table, key, value in zip(*columns.values(), strict=True):
        if at != sample or value is None or math.isnan(value):
            continue
        for label in owners.get((table, str(key)), ()):
            totals[label] += float(value)
    return totals


def _labels(units: Sequence[EditGroup]) -> list[str]:
    labels = [unit.label for unit in _groups(units)]
    if len(set(labels)) != len(labels):
        raise ValueError("unit labels must be unique")
    return labels


def by_attribution(
    attributions: Mapping[str, float], units: Sequence[EditGroup]
) -> tuple[str, ...]:
    """Unit labels, highest attribution first; units without one go last, in unit order."""

    labels = _labels(units)
    position = {label: index for index, label in enumerate(labels)}
    unknown = sorted(set(attributions) - set(labels))
    if unknown:
        raise ValueError(f"attributions name units that do not exist: {unknown[:3]}")
    return tuple(
        sorted(
            labels,
            key=lambda label: (
                label not in attributions,
                -attributions.get(label, 0.0),
                position[label],
            ),
        )
    )


def _timed(units: Sequence[EditGroup], newest: bool) -> tuple[str, ...]:
    _labels(units)
    untimed = [unit.label for unit in units if unit.time is None]
    if untimed:
        raise ValueError(f"units without a time cannot be ordered by time: {untimed[:3]}")
    order = sorted(range(len(units)), key=lambda i: (units[i].time, i))
    return tuple(units[i].label for i in (reversed(order) if newest else order))


def newest_first(units: Sequence[EditGroup]) -> tuple[str, ...]:
    """Unit labels, most recent first; ties keep unit order reversed."""

    return _timed(units, newest=True)


def oldest_first(units: Sequence[EditGroup]) -> tuple[str, ...]:
    """Unit labels, oldest first; ties keep unit order."""

    return _timed(units, newest=False)


def random_order(units: Sequence[EditGroup], seed: int) -> tuple[str, ...]:
    """Unit labels in a random order, the same for the same seed."""

    labels = _labels(units)
    return tuple(labels[i] for i in np.random.default_rng(seed).permutation(len(labels)))


# -- curves ----------------------------------------------------------------------


@dataclass(frozen=True)
class Curve:
    """Scores as units are removed, kept or aged, in one order.

    :param check: ``"deletion"`` (``steps`` units removed), ``"insertion"``
        (only ``steps`` units kept) or ``"aging"`` (``steps`` seconds of age added).
    :param ordering: the name of the order, such as ``"attribution"`` or ``"random"``.
    :param steps: the x values.
    :param scores: the score at each step.
    :param units: the number of units, which scales ``steps`` for `area`.
    :param seed: the seed of a random order.
    :param order: the unit labels in order.
    """

    check: str
    ordering: str
    steps: tuple[int, ...]
    scores: tuple[float, ...]
    units: int
    seed: int | None = None
    order: tuple[str, ...] = ()

    @property
    def area(self) -> float:
        """Area under the curve with steps scaled to ``[0, 1]`` (by ``units``; aging by the
        last step): the mean score over a full curve. Lower is better for deletion,
        higher for insertion."""

        x = np.asarray(self.steps, dtype=float)
        scale = x[-1] if self.check == "aging" else self.units
        if len(x) < 2 or not scale:
            return float(self.scores[0]) if self.scores else math.nan
        y = np.asarray(self.scores, dtype=float)
        return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2) / scale)


def _steps(steps: int | Sequence[int] | None, count: int) -> tuple[int, ...]:
    if steps is None:
        return tuple(range(count + 1))
    if isinstance(steps, int):
        return tuple(range(min(steps, count) + 1))
    values = tuple(int(step) for step in steps)
    if any(not 0 <= step <= count for step in values):
        raise ValueError(f"steps must be between 0 and the number of units, {count}")
    return values


class Faithfulness:
    """Deletion tests for one anchor's units, scored through the model adapter.

    Each score removes a set of units by applying their edits through
    ``source.perturb`` and scoring the rebuilt sample with ``adapter``. Scores
    are cached by the set of units removed, so curves in different orders share
    their common points, and one ``perturb`` call builds all the variants a
    method needs.

    :param adapter: the model, as a `ModelAdapter`.
    :param source: a `Task` (rows read from its engine) or a `ServingAssembler`
        (rows given in ``rows``).
    :param request: the anchor.
    :param units: the units, for example from `event_units`.
    :param rows: the anchor's rows, for a `ServingAssembler`.
    :param output: the output to score, by index or name.
    :param batch_size: samples per perturb batch.
    """

    def __init__(
        self,
        adapter: Any,
        source: Any,
        request: SampleRequest,
        units: Sequence[EditGroup],
        *,
        rows: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        output: int | str = 0,
        batch_size: int = 256,
    ) -> None:
        self.adapter, self.source, self.request, self.rows = adapter, source, request, rows
        self.units = _groups(units)
        self._index = {label: i for i, label in enumerate(_labels(self.units))}
        names = tuple(adapter.output_names)
        if isinstance(output, str):
            if output not in names:
                raise ValueError(f"unknown output {output!r}; outputs are {names}")
            output = names.index(output)
        if not 0 <= output < len(names):
            raise ValueError(f"output {output} is out of range for {len(names)} outputs")
        self.output, self.output_name = output, names[output]
        self.batch_size = batch_size
        self._cache: dict[frozenset[int], float] = {}
        self.variants_built = 0

    # scoring

    def score(self, variants: Sequence[Sequence[Edit]]) -> list[float]:
        """The score of the unedited anchor, then of each edit set, in one perturb call."""

        if self.rows is None:
            batches = self.source.perturb(self.request, variants, batch_size=self.batch_size)
        else:
            batches = self.source.perturb(
                self.rows, self.request, variants, batch_size=self.batch_size
            )
        scores = [math.nan] * (len(variants) + 1)
        for batch in batches:
            values = self.adapter.score(batch)[:, self.output].double().tolist()
            for variant, value in zip(batch.metadata["variants"], values, strict=True):
                scores[variant] = value
        self.variants_built += len(variants)
        return scores

    def _edits(self, removed: frozenset[int]) -> list[Edit]:
        edits = [edit for i in sorted(removed) for edit in self.units[i].edits]
        if all(isinstance(edit, DeleteRows) for edit in edits):
            keys: dict[str, list[Any]] = {}
            for edit in edits:
                keys.setdefault(edit.table, []).extend(edit.keys)
            return [DeleteRows(table, tuple(dict.fromkeys(items))) for table, items in keys.items()]
        return edits

    def _fill(self, sets: Sequence[frozenset[int]]) -> None:
        wanted = list(dict.fromkeys(s for s in sets if s and s not in self._cache))
        if not wanted and frozenset() in self._cache:
            return
        scores = self.score([self._edits(s) for s in wanted])
        self._cache.setdefault(frozenset(), scores[0])
        for removed, value in zip(wanted, scores[1:], strict=True):
            self._cache[removed] = value

    def removed(self, sets: Sequence[Sequence[str]]) -> list[float]:
        """The score with each set of units (by label) removed; cached."""

        indexed = [frozenset(self._lookup(labels)) for labels in sets]
        self._fill(indexed)
        return [self._cache[s] for s in indexed]

    def _lookup(self, labels: Sequence[str]) -> list[int]:
        missing = [label for label in labels if label not in self._index]
        if missing:
            raise ValueError(f"unknown units {missing[:3]}")
        return [self._index[label] for label in labels]

    @property
    def reference(self) -> float:
        """The unedited anchor's score."""

        self._fill([])
        return self._cache[frozenset()]

    # checks

    def _order(self, order: Sequence[str]) -> list[int]:
        indices = self._lookup(order)
        if sorted(indices) != list(range(len(self.units))):
            raise ValueError("an order must name every unit exactly once")
        return indices

    def _plan(self, check: str, order: Sequence[str], steps: Any) -> list[frozenset[int]]:
        indices = self._order(order)
        counts = _steps(steps, len(indices))
        if check == "deletion":
            return [frozenset(indices[:k]) for k in counts]
        return [frozenset(indices[k:]) for k in counts]

    def deletion(
        self,
        order: Sequence[str],
        *,
        steps: int | Sequence[int] | None = None,
        ordering: str = "attribution",
        seed: int | None = None,
    ) -> Curve:
        """Scores as units are removed in ``order``: step ``k`` removes the first ``k``.

        :param order: every unit label, most important first.
        :param steps: numbers of units to remove; all by default, or the first
            ``steps + 1`` points when an int.
        :param ordering: the order's name, for the report.
        :param seed: the seed of a random order, for the report.
        """

        return self._curve("deletion", order, steps, ordering, seed)

    def insertion(
        self,
        order: Sequence[str],
        *,
        steps: int | Sequence[int] | None = None,
        ordering: str = "attribution",
        seed: int | None = None,
    ) -> Curve:
        """Scores as units are added back in ``order`` to an anchor without any:
        step ``k`` keeps only the first ``k`` units. Parameters as for `deletion`."""

        return self._curve("insertion", order, steps, ordering, seed)

    def _curve(self, check: str, order: Any, steps: Any, ordering: str, seed: Any) -> Curve:
        sets = self._plan(check, order, steps)
        self._fill(sets)
        return Curve(
            check,
            ordering,
            _steps(steps, len(self.units)),
            tuple(self._cache[s] for s in sets),
            len(self.units),
            seed,
            tuple(order),
        )

    def deletions_to_flip(
        self, order: Sequence[str], threshold: float, *, curve: Curve | None = None
    ) -> int | None:
        """The fewest units removed in ``order`` for the score to cross ``threshold``.

        Crossing means going from the unedited anchor's side of the threshold
        (at or above it, or below it) to the other. ``None`` when removing
        every unit does not cross it.

        :param threshold: in the adapter's score units (a logit for a logit model).
        :param curve: a full deletion curve in ``order``, to reuse its scores.
        """

        full = tuple(range(len(self.units) + 1))
        if curve is None or (curve.check, curve.order, curve.steps) != (
            "deletion",
            tuple(order),
            full,
        ):
            curve = self.deletion(order)
        above = curve.scores[0] >= threshold
        for step, value in zip(curve.steps, curve.scores, strict=True):
            if (value >= threshold) != above:
                return step
        return None

    def single_deletions(self) -> dict[str, float]:
        """Per unit, the score drop when only that unit is removed (leave-one-out).

        Ordering units by this drop gives the "best single deletion" reference order.
        """

        sets = [frozenset([i]) for i in range(len(self.units))]
        self._fill(sets)
        reference = self._cache[frozenset()]
        return {unit.label: reference - self._cache[s] for unit, s in zip(self.units, sets)}

    def aging(self, deltas: Sequence[Any], *, units: Sequence[str] | None = None) -> Curve:
        """Scores with the rows of ``units`` (all by default) moved ``delta`` earlier.

        Each delta (seconds, a timedelta or text such as ``"7d"``) shifts the
        rows every chosen unit deletes back in time with `ShiftTime`, so they
        age by ``delta``: windows and aggregates see them as older. A delta of
        zero is the unedited anchor.
        """

        chosen = self._lookup(units) if units is not None else range(len(self.units))
        rows: dict[str, list[Any]] = {}
        for i in chosen:
            for edit in self.units[i].edits:
                if not isinstance(edit, DeleteRows):
                    raise ValueError(
                        f"unit {self.units[i].label!r} is not removed by DeleteRows, so "
                        "its rows to age are unknown"
                    )
                rows.setdefault(edit.table, []).extend(edit.keys)
        seconds = [ShiftTime("_", (0,), delta).seconds for delta in deltas]
        variants = [
            [ShiftTime(table, tuple(keys), -s) for table, keys in rows.items()] if s else []
            for s in seconds
        ]
        scores = self.score(variants)
        self._cache.setdefault(frozenset(), scores[0])
        return Curve(
            "aging",
            "all" if units is None else "chosen",
            tuple(seconds),
            tuple(scores[1:]),
            len(self.units),
        )

    def report(
        self,
        method: str,
        attributions: Mapping[str, float],
        *,
        seeds: Sequence[int] = (0, 1, 2),
        threshold: float | None = None,
        steps: int | Sequence[int] | None = None,
        baselines: Sequence[str] = ("newest_first", "oldest_first", "random"),
        insertion: bool = True,
    ) -> pa.Table:
        """Deletion (and insertion) curves for an attribution and comparison orderings,
        as one `REPORT_SCHEMA` table.

        Orders: ``"attribution"`` (``attributions``, highest first) and each
        baseline: ``"newest_first"``, ``"oldest_first"``, ``"random"`` (once per
        seed) and ``"single_deletion"`` (leave-one-out drops, largest first).
        With ``threshold``, adds ``deletions_to_flip`` per order (full curves).
        All variants are built in one perturb call. Columns, shared by
        `seed_report` and `noise_report`:

        - ``method``: the attribution method checked.
        - ``sample_id``, ``entity_id``, ``as_of_time``: the anchor; seed and
          noise reports set only ``sample_id``.
        - ``output``: the score's output name.
        - ``check``: ``deletion`` or ``insertion`` (``value`` is the curve's
          `Curve.area`), ``deletions_to_flip`` (units removed; null when it
          never flips), ``rank_correlation`` and ``top_k_agreement``, or
          ``noise_share``.
        - ``subject``: the order (``attribution``, ``newest_first``,
          ``oldest_first``, ``random``, ``single_deletion``), the seed pair,
          or the noise field.
        - ``seed``: the seed of a random order.
        - ``value``: the check's result.
        - ``reference``: the unedited score; for ``noise_share``, the share
          each field would get if all shared equally.
        - ``units``: the number of units (fields, for ``noise_share``).
        - ``steps``, ``scores``: the curve, for ``deletion`` and ``insertion``.
        """

        orders: list[tuple[str, int | None, tuple[str, ...]]] = [
            ("attribution", None, by_attribution(attributions, self.units))
        ]
        for name in baselines:
            if name == "random":
                orders += [("random", seed, random_order(self.units, seed)) for seed in seeds]
            elif name == "newest_first":
                orders.append((name, None, newest_first(self.units)))
            elif name == "oldest_first":
                orders.append((name, None, oldest_first(self.units)))
            elif name == "single_deletion":
                drops = self.single_deletions()
                orders.append((name, None, by_attribution(drops, self.units)))
            else:
                raise ValueError(f"unknown baseline {name!r}")
        checks = ["deletion", "insertion"] if insertion else ["deletion"]
        curve_steps = None if threshold is not None else steps
        sets = [
            s
            for check in checks
            for _, _, order in orders
            for s in self._plan(check, order, curve_steps if check == "deletion" else steps)
        ]
        self._fill(sets)
        rows = []
        for check in checks:
            for name, seed, order in orders:
                curve = self._curve(
                    check, order, curve_steps if check == "deletion" else steps, name, seed
                )
                rows.append(self._row(method, check, name, seed, curve.area, curve))
                if check == "deletion" and threshold is not None:
                    flips = self.deletions_to_flip(order, threshold, curve=curve)
                    rows.append(self._row(method, "deletions_to_flip", name, seed, flips, None))
        return _table(rows)

    def _row(
        self, method: str, check: str, subject: str, seed: Any, value: Any, curve: Curve | None
    ) -> dict[str, Any]:
        return {
            "method": method,
            "sample_id": str(self.request.sample_id),
            "entity_id": str(self.request.entity_id),
            "as_of_time": cutoff_to_epoch(self.request.as_of_time),
            "output": self.output_name,
            "check": check,
            "subject": subject,
            "seed": seed,
            "value": None if value is None else float(value),
            "reference": self.reference,
            "units": len(self.units),
            "steps": None if curve is None else list(curve.steps),
            "scores": None if curve is None else list(curve.scores),
        }


# -- report schema ---------------------------------------------------------------

# The schema of every report; `Faithfulness.report` documents the columns.
REPORT_SCHEMA = pa.schema(
    [
        ("method", pa.string()),
        ("sample_id", pa.string()),
        ("entity_id", pa.string()),
        ("as_of_time", pa.timestamp("s", tz="UTC")),
        ("output", pa.string()),
        ("check", pa.string()),
        ("subject", pa.string()),
        ("seed", pa.int64()),
        ("value", pa.float64()),
        ("reference", pa.float64()),
        ("units", pa.int64()),
        ("steps", pa.list_(pa.int64())),
        ("scores", pa.list_(pa.float64())),
    ]
)


def _table(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    return pa.table(
        {f.name: pa.array([row.get(f.name) for row in rows], f.type) for f in REPORT_SCHEMA},
        schema=REPORT_SCHEMA,
    )


# -- seed comparison ---------------------------------------------------------------


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values), dtype=float)
    for value in np.unique(values):
        tied = values == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return ranks


def rank_agreement(
    left: Mapping[str, float], right: Mapping[str, float], *, k: int = 5
) -> dict[str, float]:
    """How much two attributions of one anchor agree, over the units both score.

    Returns ``rank_correlation`` (Spearman, ties averaged; NaN when either is
    constant) and ``top_k_agreement`` (the share of the top ``k`` units by
    attribution that both put in their top ``k``). A unit with a NaN or
    infinite value in either is left out; with fewer than two units left the
    correlation is NaN, and with none left both are.
    """

    units = [unit for unit in left if unit in right]
    if not units:
        raise ValueError("the attributions share no units")
    a = np.array([left[u] for u in units], dtype=float)
    b = np.array([right[u] for u in units], dtype=float)
    finite = np.isfinite(a) & np.isfinite(b)
    units = [unit for unit, keep in zip(units, finite, strict=True) if keep]
    a, b = a[finite], b[finite]
    if not units:
        return {"rank_correlation": math.nan, "top_k_agreement": math.nan}
    ra, rb = _ranks(a), _ranks(b)
    if len(units) < 2 or ra.std() == 0 or rb.std() == 0:
        correlation = math.nan
    else:
        correlation = float(np.corrcoef(ra, rb)[0, 1])
    k = min(k, len(units))
    top = [set(np.array(units)[np.argsort(-x, kind="stable")[:k]]) for x in (a, b)]
    return {"rank_correlation": correlation, "top_k_agreement": len(top[0] & top[1]) / k}


def seed_report(
    method: str,
    explanations: Mapping[str, Sequence[Mapping[str, float]]],
    *,
    k: int = 5,
    output: str | None = None,
) -> pa.Table:
    """`rank_agreement` for every pair of seeds, per anchor, as a `REPORT_SCHEMA` table.

    :param explanations: per sample ID, one attribution per seed (unit label
        to value), from models trained with different seeds.
    :param k: for ``top_k_agreement``.
    """

    rows = []
    for sample_id, per_seed in explanations.items():
        for i in range(len(per_seed)):
            for j in range(i + 1, len(per_seed)):
                agreement = rank_agreement(per_seed[i], per_seed[j], k=k)
                for check, value in agreement.items():
                    rows.append(
                        {
                            "method": method,
                            "sample_id": str(sample_id),
                            "output": output,
                            "check": check,
                            "subject": f"seed {i} vs seed {j}",
                            "value": value,
                            "units": len(per_seed[i]),
                        }
                    )
    return _table(rows)


# -- noise column ----------------------------------------------------------------


def noise_report(method: str, decoded: Any, field: str, *, output: str | None = None) -> pa.Table:
    """The noise field's share of absolute attribution, per sample, as a `REPORT_SCHEMA` table.

    ``reference`` is ``1 / fields``, the share each field named in
    ``decoded`` would get if all shared equally; a faithful method on a model
    that ignores the noise gives a ``value`` near zero.

    :param decoded: a `decode` table with ``sample``, ``field`` and ``attribution``.
    :param field: the noise field, as `add_noise_column` named it.
    """

    columns = decoded.select(["sample", "field", "attribution"]).to_pydict()
    totals: dict[int, list[float]] = {}
    fields: set[str] = set()
    for sample, name, value in zip(*columns.values(), strict=True):
        if value is None or math.isnan(value) or name is None:
            continue
        fields.add(name)
        total = totals.setdefault(sample, [0.0, 0.0])
        total[0] += abs(value)
        if name == field:
            total[1] += abs(value)
    if field not in fields:
        raise ValueError(f"no attribution names field {field!r}")
    rows = [
        {
            "method": method,
            "sample_id": str(sample),
            "output": output,
            "check": "noise_share",
            "subject": field,
            "value": noise / total if total else math.nan,
            "reference": 1 / len(fields),
            "units": len(fields),
        }
        for sample, (total, noise) in sorted(totals.items())
    ]
    return _table(rows)


def _read(dataset: Any, spec: Any) -> tuple[pa.Table, Any]:
    """A table's rows as Arrow, with its source; in-memory rows take their declared types."""

    import pyarrow.parquet as pq

    from kumo.pytorch.dataset import InMemoryRows, Parquet

    table = spec.name
    source = dataset.tables.get(table)
    if source is None:
        raise ValueError(f"the dataset has no table {table!r}")
    if isinstance(source, InMemoryRows):
        schema = pa.schema([(name, dtype.to_arrow()) for name, dtype in spec.columns.items()])
        return pa.Table.from_pylist(list(source.rows), schema), source
    if not isinstance(source, Parquet):
        raise TypeError(f"table {table!r} is not Parquet or in-memory rows")
    data = pq.read_table(source.path)
    if source.columns:
        data = data.rename_columns([source.columns.get(n, n) for n in data.column_names])
    return data, source


def _rebind(dataset: Any, table: str, data: Any, source: Any, directory: Path) -> Any:
    import pyarrow.parquet as pq

    from kumo.pytorch.dataset import Dataset, InMemoryRows, Parquet

    if isinstance(source, InMemoryRows):
        bound: Any = InMemoryRows(data.to_pylist())
    else:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{table}.parquet"
        pq.write_table(data, path)
        bound = Parquet(str(path))
    return Dataset({**dataset.tables, table: bound})


def add_noise_column(
    contract: Any,
    dataset: Any,
    table: str,
    directory: str | Path,
    *,
    column: str = "noise",
    inputs: Sequence[str] = (),
    encoding: Any = None,
    values: int = 10,
    seed: int = 0,
) -> tuple[Any, Any]:
    """A copy of ``contract`` and ``dataset`` with a random column the label cannot depend on.

    The copy of ``table`` gains ``column``: uniform random integers in
    ``[0, values)`` (a digit by default), drawn with ``seed``. Parquet tables
    are written to ``directory``; in-memory rows are copied. The contract
    declares the column, reads it as a field named ``column`` in every
    `EventSpec` over ``table`` (or as an entity value when ``table`` is the
    entity table), and encodes it in each input in ``inputs``. Train a model on
    the copy; a faithful attribution gives the field about zero (`noise_report`).

    :param encoding: the field's encoding in ``inputs``; `Vocabulary` by default.
    :param inputs: `BatchSpec.inputs` names whose `Fields` gain the column.
    """

    from kumo.pytorch.contract.batch import Encode, Fields, Vocabulary
    from kumo.pytorch.contract.dtypes import DType

    schema, sample, batch = contract.schema, contract.sample, contract.batch
    specs = {spec.name: spec for spec in schema.tables}
    if table not in specs:
        raise ValueError(f"the schema has no table {table!r}")
    if column in (specs[table].columns or {}):
        raise ValueError(f"table {table!r} already has a column {column!r}")
    data, source = _read(dataset, specs[table])
    noise = np.random.default_rng(seed).integers(0, values, data.num_rows)
    data = data.append_column(column, pa.array(noise, pa.int64()))
    spec = specs[table]
    tables = tuple(
        replace(t, columns={**(t.columns or {}), column: DType("int64")}) if t is spec else t
        for t in schema.tables
    )
    schema = replace(schema, tables=tables)
    if sample.entity.table == table:
        sample = replace(
            sample, entity_values={**sample.entity_values, column: Field(column=column)}
        )
    events = {}
    for name, event in sample.events.items():
        if destination_table(schema, sample.entity.table, event.rows.path) == table:
            event = replace(event, fields={**event.fields, column: Field(column=column)})
        events[name] = event
    sample = replace(sample, events=events)
    updated = dict(batch.inputs)
    for name in inputs:
        item = batch.inputs.get(name)
        if item is None or not isinstance(item.representation, Fields):
            raise ValueError(f"input {name!r} is not a Fields input of the contract")
        fields = item.representation.fields
        space = fields[0].id_space if fields else None
        added = Encode(column, encoding if encoding is not None else Vocabulary(), id_space=space)
        representation = replace(item.representation, fields=(*fields, added))
        updated[name] = replace(item, representation=representation)
    contract = replace(contract, schema=schema, sample=sample, batch=replace(batch, inputs=updated))
    return contract, _rebind(dataset, table, data, source, Path(directory))


# -- canaries --------------------------------------------------------------------


def _seconds(values: Any) -> np.ndarray:
    import pyarrow.compute as pc

    kind = values.type
    if pa.types.is_timestamp(kind):
        return pc.cast(pc.cast(values, pa.timestamp("s", tz=kind.tz)), pa.int64()).to_numpy(
            zero_copy_only=False
        )
    if pa.types.is_date32(kind):
        return pc.cast(values, pa.int32()).to_numpy(zero_copy_only=False).astype(np.int64) * 86_400
    raise TypeError(f"canaries need a timestamp or date32 clock, not {kind}")


def _times(seconds: np.ndarray, kind: Any) -> Any:
    if pa.types.is_date32(kind):
        return pa.array(seconds // 86_400, pa.int32()).cast(kind)
    scale = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}[kind.unit]
    return pa.array(seconds * scale, pa.int64()).cast(kind)


def _key_allocator(table: str, column: str, keys: Any) -> Any:
    """A function giving primary keys none of ``keys`` has, of their type."""

    import pyarrow.compute as pc

    kind = keys.type
    if pa.types.is_integer(kind):
        start = pc.max(keys).as_py()
        counter = iter(range(0 if start is None else int(start) + 1, 1 << 62))
        return lambda: next(counter)
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        taken = set(keys.to_pylist())
        counter = iter(range(1 << 62))

        def text() -> str:
            while (value := f"canary-{next(counter)}") in taken:
                pass
            return value

        return text
    raise ValueError(
        f"canaries need an integer or string primary key to allocate new {table}.{column} "
        f"values; it is {kind}"
    )


def plant_canaries(
    contract: Any,
    dataset: Any,
    table: str,
    directory: str | Path,
    *,
    entity_column: str,
    trigger: Mapping[str, Any],
    outcome: Mapping[str, Any] | None = None,
    entities: float | Sequence[Any] = 0.3,
    episodes: int = 3,
    delay: tuple[Any, Any] = ("1d", "7d"),
    outcome_probability: float = 0.9,
    start: Any = None,
    stop: Any = None,
    seed: int = 0,
) -> tuple[Any, Any]:
    """A copy of ``dataset`` with planted episodes in ``table``, and their answer key.

    Each episode inserts a trigger row for one entity at a random time in
    ``[start, stop]`` (the table's time range by default), then, with
    ``outcome_probability``, an outcome row ``delay`` later (uniform between the
    two bounds). Planted rows copy a random existing row of the same entity,
    with a new primary key, the episode's time, and the values in ``trigger``
    or ``outcome``; an outcome that sets a label column (for example
    ``is_fraud=1``) makes anchors that see the trigger positive. Retrain on the
    copy, then check that attributions rank the trigger first.

    Parquet tables are written to ``directory``, with the answer key as
    ``canaries.parquet``: ``episode``, ``entity``, ``role`` (``trigger`` or
    ``outcome``), ``key`` and ``time`` (seconds). New keys follow the largest
    integer key, or for a string key are ``"canary-<n>"`` values the table
    doesn't hold; ``key`` has the key's type (``int64`` for any integer).
    ``trigger`` and ``outcome`` must name declared columns, with values of
    their types.

    :param contract: the contract whose schema declares ``table``.
    :param entity_column: the column of ``table`` naming the entity.
    :param entities: a share of the entities with rows in ``table``, or their IDs.
    :param episodes: episodes per entity.
    :param delay: the outcome's delay bounds: seconds, timedeltas or text such as ``"7d"``.
    :returns: the dataset copy and the answer key, as an Arrow table.
    """

    import pyarrow.parquet as pq

    from kumo.pytorch.contract.schema import table_clock

    specs = {spec.name: spec for spec in contract.schema.tables}
    spec = specs.get(table)
    if spec is None:
        raise ValueError(f"the schema has no table {table!r}")
    clock, key = table_clock(spec), spec.primary_key
    if clock is None or key is None:
        raise ValueError(
            f"canaries need a table with a clock and a primary key; {table!r} lacks one"
        )
    planned = {"trigger": dict(trigger), "outcome": dict(outcome or {})}
    for name, values in planned.items():
        reserved = {key, clock, entity_column} & set(values)
        if reserved:
            raise ValueError(f"{name} may not set {sorted(reserved)}; they are chosen per episode")
        unknown = sorted(set(values) - set(spec.columns))
        if unknown:
            raise ValueError(f"{name} sets {unknown}, which {table!r} does not declare")
        for column, value in values.items():
            values[column] = spec.columns[column].normalize(value, path=f"{name}[{column!r}]")
    trigger = planned["trigger"]
    outcome = planned["outcome"] if outcome is not None else None
    data, source = _read(dataset, spec)
    new_key = _key_allocator(table, key, data[key])
    rng = np.random.default_rng(seed)
    times = _seconds(data[clock])
    owners = data[entity_column].to_pylist()
    rows_of: dict[Any, list[int]] = {}
    for index, owner in enumerate(owners):
        rows_of.setdefault(owner, []).append(index)
    pool = sorted(rows_of, key=str)
    if isinstance(entities, float):
        chosen = [
            pool[i] for i in sorted(rng.choice(len(pool), round(entities * len(pool)), False))
        ]
    else:
        chosen = list(entities)
        unknown = [e for e in chosen if e not in rows_of]
        if unknown:
            raise ValueError(f"entities without rows in {table!r}: {unknown[:3]}")
    low = cutoff_to_epoch(start) if start is not None else int(times.min())
    high = cutoff_to_epoch(stop) if stop is not None else int(times.max())
    lo, hi = (ShiftTime("_", (0,), bound).seconds for bound in delay)
    templates, planted, answer = [], [], []
    episode = 0
    for entity in chosen:
        for _ in range(episodes):
            at = int(rng.integers(low, high + 1))
            roles = [("trigger", at, trigger)]
            if outcome is not None and rng.random() < outcome_probability:
                roles.append(("outcome", at + int(rng.integers(lo, hi + 1)), outcome))
            for role, when, values in roles:
                planted_key = new_key()
                templates.append(int(rng.choice(rows_of[entity])))
                planted.append((planted_key, when, values))
                answer.append((episode, str(entity), role, planted_key, when))
            episode += 1
    copies = data.take(pa.array(templates, pa.int64()))
    columns = {}
    for name in copies.column_names:
        kind = copies.schema.field(name).type
        if name == key:
            columns[name] = pa.array([p[0] for p in planted]).cast(kind)
        elif name == clock:
            columns[name] = _times(np.array([p[1] for p in planted], np.int64), kind)
        else:
            original = copies[name].to_pylist()
            columns[name] = pa.array(
                [values.get(name, value) for (_, _, values), value in zip(planted, original)],
                kind,
            )
    data = pa.concat_tables([data, pa.table(columns, schema=data.schema)])
    key_table = pa.table(
        {
            "episode": pa.array([a[0] for a in answer], pa.int64()),
            "entity": pa.array([a[1] for a in answer], pa.string()),
            "role": pa.array([a[2] for a in answer], pa.string()),
            "key": pa.array(
                [a[3] for a in answer],
                pa.string() if pa.types.is_string(data.schema.field(key).type) else pa.int64(),
            ),
            "time": pa.array([a[4] for a in answer], pa.int64()),
        }
    )
    directory = Path(directory)
    copy = _rebind(dataset, table, data, source, directory)
    if copy.tables[table] is not source and hasattr(copy.tables[table], "path"):
        pq.write_table(key_table, directory / "canaries.parquet")
    return copy, key_table


# -- timing ----------------------------------------------------------------------


def elapsed_since(batch: Batch, input: str, keys: Sequence[Any]) -> list[float | None]:
    """Per sample, seconds from the newest included event among ``keys`` to the as-of time.

    ``None`` for a sample whose ``input`` holds none of them. Keys match the
    provenance keys of ``input`` as text.

    :param batch: built with ``provenance=True``.
    """

    provenance = batch.metadata.get("provenance")
    if provenance is None:
        raise ValueError("elapsed_since needs a batch built with provenance=True")
    unit = {"s": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}[batch.metadata.get("timestamp_unit", "s")]
    wanted = {str(key) for key in keys}
    newest: dict[int, float] = {}
    for record in provenance.events[input].to_pylist():
        if record["excluded"] or str(record["key"]) not in wanted:
            continue
        sample = record["sample"]
        newest[sample] = max(newest.get(sample, -math.inf), record["time"] * unit)
    as_of = [float(t) * unit for t in batch.metadata["as_of_time"]]
    return [as_of[s] - newest[s] if s in newest else None for s in range(batch.batch_size)]


def score_by_elapsed(
    elapsed: Sequence[float | None],
    scores: Sequence[float],
    labels: Sequence[float],
    edges: Sequence[float],
) -> pa.Table:
    """Mean score and observed label rate by time since an event, one row per bin.

    A model whose score follows the label rate across bins times the event's
    effect correctly; one whose score stays high after the rate falls does not.
    Anchors with no event (``None``) form the last row, ``stop`` null.

    :param elapsed: per anchor, seconds since the event (`elapsed_since`).
    :param edges: bin edges in seconds; bins are ``[edges[i], edges[i + 1])``.
    :returns: an Arrow table: ``start``, ``stop``, ``anchors``, ``mean_score``,
        ``label_rate``.
    """

    if not len(elapsed) == len(scores) == len(labels):
        raise ValueError("elapsed, scores and labels must have one value per anchor")
    rows = []
    bins = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)] + [(None, None)]
    for low, high in bins:
        picked = [
            i
            for i, e in enumerate(elapsed)
            if (e is None if low is None else e is not None and low <= e < high)
        ]
        rows.append(
            {
                "start": low,
                "stop": high,
                "anchors": len(picked),
                "mean_score": float(np.mean([scores[i] for i in picked])) if picked else None,
                "label_rate": float(np.mean([labels[i] for i in picked])) if picked else None,
            }
        )
    return pa.Table.from_pylist(
        rows,
        pa.schema(
            [
                ("start", pa.float64()),
                ("stop", pa.float64()),
                ("anchors", pa.int64()),
                ("mean_score", pa.float64()),
                ("label_rate", pa.float64()),
            ]
        ),
    )
