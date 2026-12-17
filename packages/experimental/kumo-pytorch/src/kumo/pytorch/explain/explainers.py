# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference explainers: KernelSHAP and leave-one-out over explanation units, field Shapley
and integrated gradients.

Players are `UnitInstance`s of one anchor. A player is absent when its rows are deleted
(row units) or its cells are at their baseline (column units, through `Baselines`, or
null). Every coalition is a `perturb_many` variant in model format, rebuilt from edited
source rows, and scored through a `ModelAdapter`. Results are `Explanation` records, each
with a deletion check against newest-first and random orders in ``parameters``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from kumo.pytorch.contract.sample import SampleRequest
from kumo.pytorch.edits import DeleteRows, Edit, SetCell
from kumo.pytorch.explain.adapter import leaf, replace_leaves
from kumo.pytorch.explain.records import Attribution, Explanation, Explanations, ModelIdentity

__all__ = [
    "deletion_check",
    "effect_curves",
    "field_shapley",
    "integrated_gradients",
    "kernel_shap",
    "leave_one_out",
    "permutation_importance",
]

RANDOM_SEEDS = (0, 1, 2)


# -- sources and players -----------------------------------------------------------


@dataclass(frozen=True)
class _Source:
    """A `Task` (rows read from its engine) or a `ServingAssembler` with the anchors' rows."""

    source: Any
    rows: Any

    def units(self, request: SampleRequest, units: Mapping[str, Any] | None) -> Any:
        if self.rows is None:
            return self.source.units(request, units=units)
        return self.source.units(self.rows, request, units=units)

    def perturb_many(self, anchors: Sequence[tuple[SampleRequest, Any]], **options: Any) -> list:
        if self.rows is None:
            return self.source.perturb_many(anchors, **options)
        return self.source.perturb_many(self.rows, anchors, **options)

    @property
    def contract(self) -> Any:
        return self.source.contract

    def identity(self, adapter: Any) -> ModelIdentity:
        artifact = self.source._artifact if self.rows is not None else self.source
        model = getattr(adapter, "model", None)
        weights = model.state_dict() if hasattr(model, "state_dict") else None
        return ModelIdentity.of(artifact, weights)


def _source(source: Any, rows: Any) -> _Source:
    serving = hasattr(source, "rows_spec")
    if serving and rows is None:
        raise ValueError("a ServingAssembler needs rows=, the anchors' rows")
    if not serving and rows is not None:
        raise ValueError("rows= is for a ServingAssembler; a Task reads rows from its engine")
    return _Source(source, rows)


def _requests(requests: SampleRequest | Sequence[SampleRequest]) -> list[SampleRequest]:
    if isinstance(requests, SampleRequest):
        return [requests]
    requests = list(requests)
    if not requests or not all(isinstance(r, SampleRequest) for r in requests):
        raise TypeError("requests must be a SampleRequest or a non-empty sequence of them")
    if len({r.sample_id for r in requests}) != len(requests):
        raise ValueError("requests must have distinct sample IDs")
    return requests


def _output(adapter: Any, output: int | str) -> tuple[int, str]:
    names = tuple(adapter.output_names)
    if isinstance(output, str):
        if output not in names:
            raise ValueError(f"unknown output {output!r}; outputs are {names}")
        output = names.index(output)
    if not 0 <= output < len(names):
        raise ValueError(f"output {output} is out of range for {len(names)} outputs")
    return output, names[output]


def _player_names(resolved: Any, players: str | Sequence[str] | None) -> list[str]:
    definitions = resolved.definitions
    if players is None:
        # Leaves: units no other unit is within.
        parents = {unit.within for unit in definitions.values() if unit.within is not None}
        return [name for name in definitions if name not in parents]
    names = [players] if isinstance(players, str) else list(players)
    unknown = [name for name in names if name not in definitions]
    if unknown:
        raise ValueError(f"unknown player units {unknown}; units are {sorted(definitions)}")
    return names


@dataclass(frozen=True)
class _Players:
    """One anchor's players and how each is made absent."""

    request: SampleRequest
    instances: tuple[Any, ...]
    definitions: Mapping[str, Any]

    def __len__(self) -> int:
        return len(self.instances)

    def absent(self, removed: Sequence[int], baselines: Any, draw: int) -> list[Edit]:
        """Edits that make the players at ``removed`` absent."""

        deleted: dict[str, list[Any]] = {}
        cells: list[Edit] = []
        for index in removed:
            item = self.instances[index]
            if item.column is None:
                deleted.setdefault(item.table, []).extend(item.keys)
                continue
            for key in item.keys:
                value = None
                if baselines is not None and (item.table, item.column) in baselines._columns:
                    value = baselines.value(self.request, item.table, key, item.column, draw=draw)
                cells.append(SetCell(item.table, key, item.column, value))
        rows = [DeleteRows(table, tuple(dict.fromkeys(keys))) for table, keys in deleted.items()]
        return [*rows, *cells]

    def times(self) -> list[int | None]:
        from kumo.pytorch.units import _epoch

        return [None if item.end is None else _epoch(item.end) for item in self.instances]


def _players(
    source: _Source,
    request: SampleRequest,
    units: Mapping[str, Any] | None,
    players: str | Sequence[str] | None,
) -> _Players:
    resolved = source.units(request, units)
    names = _player_names(resolved, players)
    chosen = tuple(item for item in resolved if item.unit in names)
    owner: dict[tuple[str, Any], str] = {}
    for item in chosen:
        if item.column is not None:
            continue
        for key in item.keys:
            if (item.table, key) in owner:
                raise ValueError(
                    f"players overlap: {item.table} row {key!r} is in {owner[(item.table, key)]!r} "
                    f"and {item.unit!r} units; choose players= that do not share rows"
                )
            owner[(item.table, key)] = item.unit
    definitions = {name: resolved.definitions[name] for name in names}
    return _Players(request, chosen, definitions)


def _needs_draws(players: Sequence[_Players], baselines: Any) -> bool:
    from kumo.pytorch.baselines import Marginal

    if baselines is None:
        return False
    return any(
        item.column is not None
        and isinstance(baselines._columns.get((item.table, item.column)), Marginal)
        for anchor in players
        for item in anchor.instances
    )


# -- scoring -------------------------------------------------------------------------


def _score_sets(
    source: _Source,
    adapter: Any,
    output: int,
    players: Sequence[_Players],
    sets: Sequence[Sequence[frozenset[int]]],
    baselines: Any,
    draws: int,
    batch_size: int | None,
) -> tuple[list[float], list[dict[frozenset[int], float]]]:
    """Per anchor, the unedited score and the mean score with each set of players removed."""

    anchors, layout = [], []
    for anchor, wanted in zip(players, sets, strict=True):
        unique = list(dict.fromkeys(s for s in wanted if s))
        variants = [
            anchor.absent(sorted(removed), baselines, draw)
            for removed in unique
            for draw in range(draws)
        ]
        anchors.append((anchor.request, variants))
        layout.append(unique)
    scores = [np.zeros(len(variants) + 1) for _, variants in anchors]
    batches = source.perturb_many(anchors, batch_size=batch_size, output_format="model")
    for batch in batches:
        values = adapter.score(batch)[:, output].double().cpu().numpy()
        for anchor, variant, value in zip(
            batch.metadata["anchors"], batch.metadata["variants"], values, strict=True
        ):
            scores[anchor][variant] = value
    full, removed = [], []
    for values, unique in zip(scores, layout, strict=True):
        full.append(float(values[0]))
        means = values[1:].reshape(len(unique), draws).mean(1) if unique else []
        out = {frozenset(): float(values[0])}
        out.update({s: float(m) for s, m in zip(unique, means, strict=True)})
        removed.append(out)
    return full, removed


# -- coalitions ----------------------------------------------------------------------


def _coalitions(n: int, budget: int, exact: int, seed: int) -> tuple[np.ndarray, bool]:
    """Coalitions (True = present) and whether they enumerate every subset.

    Sampled coalitions follow TimeSHAP/KernelSHAP: sizes drawn in proportion to the
    Shapley kernel, each with its complement, plus the empty and full coalitions.
    """

    if n == 0:  # a cold-start anchor: one coalition, empty and full at once
        return np.zeros((1, 0), bool), True
    if n <= max(exact, 1):
        return np.array(list(itertools.product([False, True], repeat=n)), bool).reshape(-1, n), True
    if budget < 4:
        raise ValueError(
            f"budget {budget} cannot sample coalitions of {n} players: sampling needs at least 4 "
            "(the empty and full coalitions and one complementary pair); raise budget, or set "
            "exact= to enumerate every coalition"
        )
    rng = np.random.default_rng(seed)
    sizes = np.arange(1, n)
    weights = (n - 1) / (sizes * (n - sizes))
    half = max((budget - 2) // 2, 1)
    picks = rng.choice(sizes, size=half, p=weights / weights.sum())
    z = np.zeros((half, n), bool)
    for row, k in enumerate(picks):
        z[row, rng.choice(n, k, replace=False)] = True
    z = np.concatenate([z, ~z, np.zeros((1, n), bool), np.ones((1, n), bool)])
    return z, False


def _solve(z: np.ndarray, y: np.ndarray, exact: bool) -> tuple[np.ndarray, float, float]:
    """KernelSHAP values with ``sum(phi) = v(full) - v(empty)``, by constrained least squares."""

    n = z.shape[1]
    size = z.sum(1)
    empty = float(y[size == 0].mean())
    full = float(y[size == n].mean())
    if n == 0:
        return np.zeros(0), empty, full
    if n == 1:
        return np.array([full - empty]), empty, full
    middle = (size > 0) & (size < n)
    zm = z[middle].astype(float)
    k = size[middle].astype(float)
    if exact:
        weights = (n - 1) / (np.array([math.comb(n, int(s)) for s in k]) * k * (n - k))
    else:
        weights = np.ones_like(k)  # sizes were drawn in proportion to the kernel
    target = full - empty
    a = zm[:, :-1] - zm[:, -1:]
    b = (y[middle] - empty) - zm[:, -1] * target
    root = np.sqrt(weights)[:, None]
    solution = np.linalg.lstsq(a * root, b * root[:, 0], rcond=None)[0]
    return np.append(solution, target - solution.sum()), empty, full


# -- deletion check (R6) -------------------------------------------------------------


def _orders(values: Sequence[float], times: Sequence[int | None], seeds: Sequence[int]):
    n = len(values)
    orders = [("attribution", None, sorted(range(n), key=lambda i: (-values[i], i)))]
    timed = sorted((i for i in range(n) if times[i] is not None), key=lambda i: (-times[i], -i))
    orders.append(("newest_first", None, [*timed, *(i for i in range(n) if times[i] is None)]))
    for seed in seeds:
        orders.append(
            ("random", seed, [int(i) for i in np.random.default_rng(seed).permutation(n)])
        )
    return orders


def deletion_check(
    adapter: Any,
    source: Any,
    explanations: Sequence[Explanation],
    requests: SampleRequest | Sequence[SampleRequest],
    *,
    units: Mapping[str, Any] | None = None,
    players: str | Sequence[str] | None = None,
    baselines: Any = None,
    rows: Any = None,
    seeds: Sequence[int] = RANDOM_SEEDS,
    batch_size: int | None = 4096,
) -> Explanations:
    """``explanations`` with a deletion check in each record's ``parameters["faithfulness"]``.

    ``requests`` are the requests the records explain, matched by sample ID, so
    the check scores the same inputs: a record keeps only the sample ID, entity
    and time, not a request's ``metadata``, ``split`` or targets.

    Each record's players are removed in order of its attributions, newest first
    (by their latest row; players without a time last) and in random orders, one
    player more per step, through `perturb_many`; all curves of all anchors are built
    in one call. ``faithfulness`` holds the ``output``, each order's ``area`` under
    the deletion curve (the mean score as players are removed, `Curve.area`;
    ``random`` averages the seeds; lower is better), the ``curves`` and the
    ``seeds``. Records must have one attribution per player, as the explainers here
    return.
    """

    from kumo.pytorch.explain.faithfulness import Curve

    where = _source(source, rows)
    requests = _matched(explanations, _requests(requests))
    anchors = [_players(where, request, units, players) for request in requests]
    plans = []
    for record, anchor in zip(explanations, anchors, strict=True):
        values = _values_by_player(record, anchor)
        orders = _orders(values, anchor.times(), seeds)
        plans.append(orders)
    output, _ = _output(adapter, explanations[0].output or 0)
    sets = [
        [frozenset(order[:k]) for _, _, order in orders for k in range(len(order) + 1)]
        for orders in plans
    ]
    _, scored = _score_sets(where, adapter, output, anchors, sets, baselines, 1, batch_size)
    result = []
    for record, orders, by_set in zip(explanations, plans, scored, strict=True):
        n = len(orders[0][2])
        curves: dict[str, Any] = {}
        areas: dict[str, list[float]] = {}
        for name, seed, order in orders:
            scores = [by_set[frozenset(order[:k])] for k in range(n + 1)]
            curve = Curve("deletion", name, tuple(range(n + 1)), tuple(scores), n, seed)
            areas.setdefault(name, []).append(curve.area)
            curves[name if seed is None else f"{name}_{seed}"] = [round(s, 6) for s in scores]
        check = {
            "check": "deletion",
            "output": record.output,
            "area": {name: float(np.mean(values)) for name, values in areas.items()},
            "seeds": list(seeds),
            "curves": curves,
        }
        parameters = {**record.parameters, "faithfulness": check}
        result.append(_replace(record, parameters=parameters))
    return Explanations(result)


def _replace(record: Explanation, **changes: Any) -> Explanation:
    from dataclasses import fields

    values = {item.name: getattr(record, item.name) for item in fields(record)}
    values.update(changes)
    return Explanation(**values)


def _matched(
    records: Sequence[Explanation], requests: Sequence[SampleRequest]
) -> list[SampleRequest]:
    """Each record's request, by sample ID; its entity and time must agree."""

    by_id = {request.sample_id: request for request in requests}
    result = []
    for record in records:
        if record.scope != "local":
            raise ValueError("a deletion check needs local explanations")
        request = by_id.get(record.sample_id)
        if request is None:
            raise ValueError(f"no request has the sample ID {record.sample_id!r} of a record")
        if (request.entity_id, request.as_of_time) != (record.entity_id, record.as_of_time):
            raise ValueError(
                f"request {record.sample_id!r} is for entity {request.entity_id!r} at "
                f"{request.as_of_time!r}, its record for {record.entity_id!r} at "
                f"{record.as_of_time!r}"
            )
        result.append(request)
    return result


def _values_by_player(record: Explanation, anchor: _Players) -> list[float]:
    by_label = {(a.unit, a.label, a.path): a.value for a in record.attributions if a.unit}
    values = []
    for item in anchor.instances:
        named = Attribution.of_unit(item, 0.0)
        key = (named.unit, named.label, named.path)
        if key not in by_label:
            raise ValueError(
                f"record {record.sample_id!r} has no attribution for unit {item.unit!r} "
                f"label {item.label!r}; pass the units and players it was computed with"
            )
        values.append(by_label[key])
    return values


# -- explainers ----------------------------------------------------------------------


def _record(
    method: str,
    identity: ModelIdentity,
    anchor: _Players,
    values: Sequence[float],
    output: str,
    parameters: Mapping[str, Any],
    baselines: Any,
    **fields: Any,
) -> Explanation:
    request = anchor.request
    used = sorted({(i.table, i.column) for i in anchor.instances if i.column is not None})
    record = fields.pop("baseline_rows", [])
    if baselines is not None:
        used = [key for key in used if key in baselines._columns]
        record = baselines.record(used).to_pylist() if used else []
    return Explanation(
        method=method,
        identity=identity,
        attributions=[
            Attribution.of_unit(item, float(value))
            for item, value in zip(anchor.instances, values, strict=True)
        ],
        parameters=dict(parameters),
        sample_id=request.sample_id,
        entity_id=request.entity_id,
        as_of_time=request.as_of_time,
        output=output,
        baselines=record,
        units=dict(anchor.definitions),
        **fields,
    )


def kernel_shap(
    adapter: Any,
    source: Any,
    requests: SampleRequest | Sequence[SampleRequest],
    *,
    units: Mapping[str, Any] | None = None,
    players: str | Sequence[str] | None = None,
    baselines: Any = None,
    budget: int = 2048,
    exact: int | None = None,
    seed: int = 0,
    draws: int = 1,
    output: int | str = 0,
    rows: Any = None,
    identity: ModelIdentity | None = None,
    faithfulness: bool = True,
    batch_size: int | None = 4096,
    method: str = "kernel_shap",
) -> Explanations:
    """KernelSHAP over explanation units, one `Explanation` per request.

    Players are the instances of the ``players`` units (by default every unit no
    other unit is ``within``) among ``units`` (the contract's, or `default_units`).
    A coalition keeps its players and makes the others absent: a row unit's rows
    are deleted, a column unit's cells set to their ``baselines`` value (`Marginal`,
    `Reference` or `Missing`; null without one). With ``exact`` players or fewer
    (default: as many as ``budget`` coalitions enumerate) every coalition is
    evaluated and the values are exact Shapley values; otherwise ``budget``
    coalitions are sampled, sizes in proportion to the Shapley kernel, each with
    its complement. The values solve the KernelSHAP weighted least squares with
    their sum fixed to the full minus the empty coalition's score, so the record's
    ``residual`` is zero up to rounding. Sampling needs a ``budget`` of at least 4;
    an anchor with no players gets no attributions. ``draws`` averages that many `Marginal`
    draws per coalition. Every coalition of every request is built in one
    `perturb_many` call in model format and scored with ``adapter``.

    :param adapter: the model, as a `ModelAdapter`.
    :param source: a `Task`, or a `ServingAssembler` with ``rows``.
    :param requests: one request or several, each explained on its own.
    :param budget: coalitions per request, including the empty and full ones.
    :param seed: seeds the coalition sample.
    :param output: the explained output, by index or name.
    :param identity: the `ModelIdentity` to record; by default the source's
        artifact and the weights of ``adapter.model`` when it has one.
    :param faithfulness: add a `deletion_check` to each record.
    :param batch_size: variants per perturb batch.
    """

    if budget < 2:
        raise ValueError("budget must be at least 2 coalitions")
    if draws < 1:
        raise ValueError("draws must be at least 1")
    where = _source(source, rows)
    requests = _requests(requests)
    index, name = _output(adapter, output)
    anchors = [_players(where, request, units, players) for request in requests]
    draws = draws if _needs_draws(anchors, baselines) else 1
    limit = int(math.log2(budget)) if exact is None else exact
    designs = [_coalitions(len(anchor), budget, limit, seed) for anchor in anchors]
    sets = [[frozenset(np.flatnonzero(~row).tolist()) for row in z] for z, _ in designs]
    full, scored = _score_sets(where, adapter, index, anchors, sets, baselines, draws, batch_size)
    identity = identity or where.identity(adapter)
    records = []
    for anchor, (z, enumerated), wanted, by_set in zip(anchors, designs, sets, scored, strict=True):
        y = np.array([by_set[s] for s in wanted])
        phi, empty, whole = _solve(z, y, enumerated)
        parameters = {
            "budget": budget,
            "coalitions": len(set(wanted)),
            "exact": enumerated,
            "seed": seed,
            "draws": draws,
            "players": sorted(anchor.definitions),
        }
        records.append(
            _record(
                method,
                identity,
                anchor,
                phi,
                name,
                parameters,
                baselines,
                prediction=whole,
                baseline_score=empty,
                additive=True,
            )
        )
    result = Explanations(records)
    if faithfulness:
        result = deletion_check(
            adapter,
            source,
            result,
            requests,
            units=units,
            players=players,
            baselines=baselines,
            rows=rows,
            batch_size=batch_size,
        )
    return result


def leave_one_out(
    adapter: Any,
    source: Any,
    requests: SampleRequest | Sequence[SampleRequest],
    *,
    units: Mapping[str, Any] | None = None,
    players: str | Sequence[str] | None = None,
    baselines: Any = None,
    draws: int = 1,
    output: int | str = 0,
    rows: Any = None,
    identity: ModelIdentity | None = None,
    faithfulness: bool = True,
    batch_size: int | None = 4096,
) -> Explanations:
    """Leave-one-out over explanation units: each player's attribution is the score
    minus the score with only that player absent. Players, absence, ``draws`` and
    the other parameters are as for `kernel_shap`; the records are not additive."""

    where = _source(source, rows)
    requests = _requests(requests)
    index, name = _output(adapter, output)
    anchors = [_players(where, request, units, players) for request in requests]
    draws = draws if _needs_draws(anchors, baselines) else 1
    sets = [[frozenset([i]) for i in range(len(anchor))] for anchor in anchors]
    full, scored = _score_sets(where, adapter, index, anchors, sets, baselines, draws, batch_size)
    identity = identity or where.identity(adapter)
    records = []
    for anchor, score, wanted, by_set in zip(anchors, full, sets, scored, strict=True):
        values = [score - by_set[s] for s in wanted]
        parameters = {"draws": draws, "players": sorted(anchor.definitions)}
        records.append(
            _record(
                "leave_one_out",
                identity,
                anchor,
                values,
                name,
                parameters,
                baselines,
                prediction=score,
            )
        )
    result = Explanations(records)
    if faithfulness:
        result = deletion_check(
            adapter,
            source,
            result,
            requests,
            units=units,
            players=players,
            baselines=baselines,
            rows=rows,
            batch_size=batch_size,
        )
    return result


def field_shapley(
    adapter: Any,
    source: Any,
    requests: SampleRequest | Sequence[SampleRequest],
    baselines: Any,
    *,
    columns: Sequence[str] | None = None,
    draws: int = 32,
    budget: int = 2048,
    output: int | str = 0,
    rows: Any = None,
    identity: ModelIdentity | None = None,
    faithfulness: bool = True,
    batch_size: int | None = 4096,
) -> Explanations:
    """Shapley values of the anchor entity's columns, with absent columns at their baseline.

    Players are one column unit per entity column (by default each one an entity
    value reads, as in `default_units`); an absent column takes its ``baselines``
    value, typically `Marginal`, averaged over ``draws`` draws. Exact for up to
    ``log2(budget)`` columns. Other parameters are as for `kernel_shap`.
    """

    from kumo.pytorch.contract.units import Unit
    from kumo.pytorch.units import default_units

    where = _source(source, rows)
    contract = where.contract
    entity = contract.sample.entity.table
    if columns is None:
        columns = [
            unit.column
            for unit in default_units(contract).values()
            if unit.table == entity and unit.column is not None
        ]
    if not columns:
        raise ValueError(f"no columns of the entity table {entity!r} to explain")
    units = {f"{entity}.{column}": Unit(entity, column=column) for column in columns}
    missing = [c for c in columns if (entity, c) not in baselines._columns]
    if missing:
        raise ValueError(f"baselines has no baseline for {entity} columns {missing}")
    return kernel_shap(
        adapter,
        source,
        requests,
        units=units,
        baselines=baselines,
        budget=budget,
        draws=draws,
        output=output,
        rows=rows,
        identity=identity,
        faithfulness=faithfulness,
        batch_size=batch_size,
        method="field_shapley",
    )


def integrated_gradients(
    adapter: Any,
    source: Any,
    requests: SampleRequest | Sequence[SampleRequest],
    baselines: Any,
    *,
    embeddings: Sequence[str] | None = None,
    steps: int = 64,
    units: Mapping[str, Any] | None = None,
    players: str | Sequence[str] | None = None,
    output: int | str = 0,
    rows: Any = None,
    identity: ModelIdentity | None = None,
    faithfulness: bool = True,
    batch_size: int | None = 4096,
) -> Explanations:
    """Integrated gradients on input embeddings, from the `Mask` baseline to the input.

    ``adapter`` is a `GradientAdapter`. The baseline of an embedding is the
    embedding of the same batch with each element of a field that ``baselines``
    gives `Mask` (``fields={(input, field): Mask()}``) replaced by its mask ID. The
    path is straight in embedding space, integrated with ``steps`` midpoints. A
    null field of a real row is an element like any other, moving from the mask
    to the missing ID; padding keeps its ID, so it is attributed nothing. The
    attributions of each element are summed into the player that owns its source
    row (as `kernel_shap` chooses players); other elements, such as an entity
    token, are kept as one attribution each. ``baseline_score`` is the score at the
    baseline embeddings, so the ``residual`` is the integration error. Requests
    are built in batches of ``batch_size`` under the contract's batching, and each
    sample is matched to its request through the batch's ``anchors`` metadata.

    :param embeddings: embedding names (`Embeddings` keys) to attribute; by default
        every one computed from an input that has a `Mask` field.
    """

    where = _source(source, rows)
    requests = _requests(requests)
    index, name = _output(adapter, output)
    anchors = [_players(where, request, units, players) for request in requests]
    batches = where.perturb_many(
        [(request, []) for request in requests],
        batch_size=batch_size,
        output_format="model",
        provenance=True,
    )
    masks = {key: baselines.mask_id(*key) for key in baselines._fields}
    found: list[tuple[float, float, list[dict]] | None] = [None] * len(requests)
    names: list[str] = []
    for batch in batches:
        used, table, predicted, baseline = _integrate(
            adapter, batch, masks, embeddings, steps, index
        )
        names.extend(n for n in used if n not in names)
        by_sample: dict[int, list[dict]] = {}
        for row in table:
            by_sample.setdefault(row["sample"], []).append(row)
        # Batches may hold several anchors in any order (length bucketing, token budgets).
        for sample, anchor in enumerate(batch.metadata["anchors"]):
            found[anchor] = (predicted[sample], baseline[sample], by_sample.get(sample, []))
    identity = identity or where.identity(adapter)
    records = []
    for anchor, (prediction, baseline_score, decoded) in zip(anchors, found, strict=True):
        owner: dict[tuple[str, Any], int] = {}
        for i, item in enumerate(anchor.instances):
            for key in item.keys:
                owner.setdefault((item.table, key, item.column), i)
        values = [0.0] * len(anchor)
        extra = []
        for row in decoded:
            column = row["column"]
            if column and row["table"] and column.startswith(f"{row['table']}."):
                column = column[len(row["table"]) + 1 :]
            hit = owner.get((row["table"], row["key"], None))
            if hit is None:
                hit = owner.get((row["table"], row["key"], column))
            if hit is not None:
                values[hit] += row["attribution"]
            else:
                extra.append(row)
        record = _record(
            "integrated_gradients",
            identity,
            anchor,
            values,
            name,
            {"steps": steps, "embeddings": names, "players": sorted(anchor.definitions)},
            None,
            prediction=prediction,
            baseline_score=baseline_score,
            additive=True,
            baseline_rows=baselines.record([]).to_pylist(),
        )
        if extra:
            import pyarrow as pa

            others = Attribution.from_decoded(pa.Table.from_pylist(extra))
            record = _replace(record, attributions=(*record.attributions, *others))
        records.append(record)
    result = Explanations(records)
    if faithfulness:
        result = deletion_check(
            adapter,
            source,
            result,
            requests,
            units=units,
            players=players,
            rows=rows,
            batch_size=batch_size,
        )
    return result


def _integrate(
    adapter: Any,
    batch: Any,
    masks: Mapping[tuple[str, str], int | None],
    embeddings: Sequence[str] | None,
    steps: int,
    index: int,
) -> tuple[list[str], list[dict], list[float], list[float]]:
    """Integrated gradients of one batch: the embeddings, their decoded attributions
    without padding, and each sample's score at the input and at the baseline."""

    from kumo.pytorch.explain.decode import decode, positions

    found = adapter.embed(batch)
    names = list(embeddings) if embeddings is not None else []
    replaced = {}
    for embedding, path in found.paths.items():
        if path is None or (embeddings is not None and embedding not in embeddings):
            continue
        located = positions(batch, {embedding: path}).to_pydict()
        # Padding (invalid, from no source row) keeps its ID; a null field of a real
        # row is an element like any other and moves to the mask.
        ids = [
            None if valid is False and table is None else masks.get((i, f))
            for i, f, valid, table in zip(
                located["input"], located["field"], located["valid"], located["table"], strict=True
            )
        ]
        if all(i is None for i in ids):
            if embeddings is not None and not any(
                masks.get((i, f)) is not None
                for i, f in zip(located["input"], located["field"], strict=True)
            ):
                raise ValueError(f"no Mask baseline for any field of embedding {embedding!r}")
            continue
        tensor = leaf(batch, path)
        flat = tensor.reshape(-1).clone()
        for position, value in enumerate(ids):
            if value is not None:
                flat[position] = value
        replaced[path] = flat.reshape(tensor.shape)
        if embeddings is None:
            names.append(embedding)
    if not names:
        raise ValueError("no embedding has an input with a Mask baseline")
    unknown = [n for n in names if n not in found]
    if unknown:
        raise ValueError(f"unknown embeddings {unknown}; the adapter has {sorted(found)}")
    base = adapter.embed(replace_leaves(batch, replaced))
    x = {n: found[n] for n in names}
    b = {n: base[n] for n in names}
    totals = {n: torch.zeros_like(x[n]) for n in names}
    for step in range(steps):
        alpha = (step + 0.5) / steps
        point = {n: (b[n] + alpha * (x[n] - b[n])).requires_grad_(True) for n in names}
        score = adapter.score_from_embeddings(batch, point)[:, index].sum()
        grads = torch.autograd.grad(score, [point[n] for n in names])
        for n, grad in zip(names, grads, strict=True):
            totals[n] += grad
    attributions = {n: (x[n] - b[n]) * totals[n] / steps for n in names}
    with torch.no_grad():
        predicted = adapter.score(batch)[:, index].double().tolist()
        baseline = adapter.score_from_embeddings(batch, b)[:, index].double().tolist()
    table = [
        row
        for row in decode(batch, attributions, found.paths).to_pylist()
        if not (row["valid"] is False and row["table"] is None)
    ]
    return names, table, predicted, baseline


# -- global: permutation importance and effect curves ---------------------------------


def _sample_key(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _split_scores(adapter: Any, batches: Any, output: int, labels: Any = None):
    """Scores of every sample of ``batches`` by sample ID, and ``labels(batch)`` likewise."""

    scores: dict[Any, float] = {}
    found: dict[Any, Any] = {}
    with torch.no_grad():
        for batch in batches:
            ids = [_sample_key(i) for i in batch.metadata["sample_ids"]]
            padding = batch.metadata.get("is_padding")
            real = [True] * len(ids) if padding is None else (~padding.bool()).tolist()
            values = adapter.score(batch)[:, output].double().cpu().tolist()
            wanted = [None] * len(ids)
            if labels is not None:
                wanted = labels(batch)
                if isinstance(wanted, torch.Tensor):
                    wanted = wanted.detach().cpu().numpy()
                wanted = np.asarray(wanted).tolist()
            for key, keep, value, label in zip(ids, real, values, wanted, strict=True):
                if keep:
                    scores[key] = value
                    found[key] = label
    return scores, found


def _split_batches(task: Any, split: Any) -> Any:
    """Batches of ``split`` with targets, in the order `Task.intervene` returns them."""

    from kumo.pytorch.anchors import RequestAnchors
    from kumo.pytorch.interventions import split_requests

    if isinstance(task._anchors, RequestAnchors):
        return task.request_batches(split_requests(task, split), drop_last=False)
    return task.batches(split=split, shuffle=False, drop_last=False)


def _aligned(scores: Mapping[Any, float], order: Sequence[Any]) -> np.ndarray:
    missing = [i for i in order if i not in scores]
    if missing:
        raise ValueError(f"intervened batches lack samples {missing[:5]} of the split")
    return np.array([scores[i] for i in order])


def _intervened(
    adapter: Any,
    task: Any,
    interventions: Sequence[Any],
    *,
    split: Any,
    seed: int,
    mode: str,
    output: int,
    batch_size: int | None,
    dataset: Any,
) -> tuple[dict[Any, float], Any, tuple[Any, ...]]:
    """Scores of ``split`` with ``interventions`` applied, the run's record and permutations."""

    with task.intervene(
        list(interventions), split=split, seed=seed, mode=mode, dataset=dataset
    ) as run:
        # The in-memory engine has no model format; both formats hold the same tensors.
        native = getattr(task, "_binding", None) and task._binding[1].name == "diskgraph"
        output_format = "model" if mode == "rewrite" and native else "inspectable"
        batches = run.batches(batch_size=batch_size, output_format=output_format)
        scores, _ = _split_scores(adapter, batches, output)
        return scores, run.record, run.permutations


def _donors(permutations: Sequence[Any]) -> list[str | None]:
    """A SHA-256 of each `Permute`'s donor rows, so a record names the permutation used."""

    import hashlib

    result = []
    for table in permutations:
        if table is None:
            result.append(None)
            continue
        donors = np.ascontiguousarray(table["donor_row"].to_numpy(), dtype=np.int64)
        result.append("sha256:" + hashlib.sha256(donors.tobytes()).hexdigest())
    return result


def _intervention_dict(item: Any) -> dict[str, Any]:
    import dataclasses

    values = {"kind": type(item).__name__}
    for name, value in dataclasses.asdict(item).items():
        if name == "bucket" and value is not None and not isinstance(value, (int, str)):
            value = int(value.total_seconds())
        values[name] = value
    return values


def _importance_groups(
    task: Any, by: Sequence[str], units: Mapping[str, Any] | None, mode: str, bucket: Any, rule: str
) -> tuple[dict[str, tuple[Attribution, tuple[Any, ...]]], dict[str, str]]:
    """The default groups: named attribution keys and their interventions, and those skipped."""

    from kumo.pytorch.interventions import Permute, check_interventions
    from kumo.pytorch.units import _tables_read, checked_units

    contract = task.contract
    schema, sample = contract.schema, contract.sample
    unknown = sorted(set(by) - {"column", "table", "unit"})
    if unknown:
        raise ValueError(f"by must name 'column', 'table' or 'unit', not {unknown}")
    entity = sample.entity.table
    related, _events, _graph = _tables_read(schema, sample)
    tables = [t for t in schema.tables if t.name == entity or t.name in related]
    candidates: list[tuple[str, Attribution, Any]] = []
    if "column" in by:
        for table in tables:
            for column in table.columns:
                candidates.append(
                    (
                        f"column:{table.name}.{column}",
                        Attribution(0.0, table=table.name, column=column),
                        Permute(table.name, (column,), bucket=bucket, rule=rule),
                    )
                )
    if "table" in by:
        for table in tables:
            candidates.append(
                (
                    f"table:{table.name}",
                    Attribution(0.0, table=table.name),
                    Permute(table.name, bucket=bucket, rule=rule),
                )
            )
    if "unit" in by:
        for name, unit in checked_units(contract, units).items():
            columns = () if unit.column is None else (unit.column,)
            candidates.append(
                (
                    f"unit:{name}",
                    Attribution(0.0, table=unit.table, column=unit.column, unit=name),
                    Permute(unit.table, columns, bucket=bucket, rule=rule),
                )
            )
    groups, skipped = {}, {}
    for name, key, item in candidates:
        try:
            (checked,) = check_interventions(schema, sample, [item], mode)
        except ValueError as error:
            skipped[name] = str(error).split(": ", 1)[-1]
            continue
        groups[name] = (key, (checked,))
    return groups, skipped


def permutation_importance(
    adapter: Any,
    task: Any,
    *,
    metric: Any,
    labels: Any,
    split: Any = "test",
    by: Sequence[str] = ("column", "table", "unit"),
    groups: Mapping[str, Any] | None = None,
    units: Mapping[str, Any] | None = None,
    seeds: Sequence[int] = RANDOM_SEEDS,
    rule: str = "cut",
    bucket: Any = "30d",
    mode: str = "view",
    output: int | str = 0,
    batch_size: int | None = None,
    identity: ModelIdentity | None = None,
    dataset: Any = None,
) -> Explanations:
    """Permutation importance over a split, as one global `Explanation`.

    Each group is permuted with `Task.intervene` once per seed, the split is
    rebuilt and scored with ``adapter``, and its attribution is the mean drop
    ``metric(labels, unchanged scores) - metric(labels, permuted scores)``.
    The groups are, per ``by``: every column of the entity table and of each
    table the sample reads (``"column"``, keyed by ``table`` and ``column``);
    each such table, all its columns moved together (``"table"``); and each
    explanation unit (``"unit"``, `units` or the contract's or `default_units`),
    its column, or its table's columns for a row unit. Columns ``mode`` cannot
    permute (keys and clocks; in ``"view"`` also relation keys and window time
    columns) are listed under ``parameters["skipped"]``. ``groups`` replaces
    them with named lists of interventions (`Permute`, `Override`, `DropTable`,
    `DropRelation`), each keyed by ``label``; one without a `Permute` runs once.

    ``parameters["groups"]`` holds, per group, the interventions, the drop per
    seed, its mean and standard deviation, and each run's `Intervened.record`
    rows with a SHA-256 of the donor rows of each `Permute`.

    :param metric: ``metric(labels, scores) -> float``, higher is better, such
        as `datasets.auroc`.
    :param labels: ``labels(batch)``: one label per sample of a batch of
        ``task.batches(split=split, shuffle=False)`` (`Task.request_batches` for a
        task materialized from requests).
    :param seeds: permutation seeds.
    :param rule: `Permute` ``rule`` of the default groups.
    :param bucket: `Permute` ``bucket`` of the default groups.
    :param mode: `Task.intervene` ``mode``.
    """

    from kumo.pytorch.interventions import Permute

    if not seeds:
        raise ValueError("seeds must name at least one seed")
    index, name = _output(adapter, output)
    if groups is None:
        chosen, skipped = _importance_groups(task, by, units, mode, bucket, rule)
    else:
        chosen, skipped = {}, {}
        for label, items in groups.items():
            items = (items,) if not isinstance(items, Sequence) else tuple(items)
            chosen[label] = (Attribution(0.0, label=label), items)
    if not chosen:
        raise ValueError("no group to permute")
    from kumo.pytorch.interventions import split_requests

    base_scores, found = _split_scores(adapter, _split_batches(task, split), index, labels)
    order = [_sample_key(r.sample_id) for r in split_requests(task, split)]
    truth = np.array([found[i] for i in order])
    baseline = float(metric(truth, _aligned(base_scores, order)))
    runs: dict[tuple[Any, ...], dict[str, Any]] = {}
    attributions, details = [], {}
    for label, (key, items) in chosen.items():
        random = any(isinstance(item, Permute) for item in items)
        drops, records = [], []
        for seed in seeds if random else seeds[:1]:
            run = runs.get((items, seed))
            if run is None:
                scores, record, permutations = _intervened(
                    adapter,
                    task,
                    items,
                    split=split,
                    seed=seed,
                    mode=mode,
                    output=index,
                    batch_size=batch_size,
                    dataset=dataset,
                )
                value = float(metric(truth, _aligned(scores, order)))
                rows = record.to_pylist()
                for row, digest in zip(rows, _donors(permutations), strict=True):
                    row["donors"] = digest
                run = runs[(items, seed)] = {"drop": baseline - value, "record": rows}
            drops.append(run["drop"])
            records.append({"seed": seed, "record": run["record"]})
        mean = float(np.mean(drops))
        attributions.append(_replace_value(key, mean))
        details[label] = {
            "interventions": [_intervention_dict(item) for item in items],
            "drops": drops,
            "mean": mean,
            "std": float(np.std(drops)),
            "runs": records,
        }
    parameters = {
        "metric": getattr(metric, "__name__", type(metric).__name__),
        "metric_value": baseline,
        "split": split if isinstance(split, (str, type(None))) else repr(split),
        "anchors": len(order),
        "seeds": list(seeds),
        "mode": mode,
        "groups": details,
        "skipped": skipped,
    }
    if groups is None:
        parameters.update(
            rule=rule, bucket=_intervention_dict(Permute("_", bucket=bucket))["bucket"]
        )
    identity = identity or _Source(task, None).identity(adapter)
    record = Explanation(
        method="permutation_importance",
        identity=identity,
        attributions=attributions,
        parameters=parameters,
        scope="global",
        output=name,
        prediction=baseline,
        units=_unit_definitions(task, units) if groups is None and "unit" in by else {},
    )
    return Explanations([record])


def _replace_value(attribution: Attribution, value: float) -> Attribution:
    import dataclasses

    return dataclasses.replace(attribution, value=value)


def _unit_definitions(task: Any, units: Mapping[str, Any] | None) -> dict[str, Any]:
    from kumo.pytorch.units import checked_units

    return dict(checked_units(task.contract, units))


def _grid(task: Any, table: Any, column: str, size: int, dataset: Any) -> list[Any]:
    """``size`` quantiles of a numeric column, or its ``size`` most frequent values."""

    from kumo.pytorch.baselines import _read_columns

    values = _read_columns(_dataset(task, dataset), table, [column])[column]
    values = values.drop_null()
    if len(values) == 0:
        raise ValueError(f"{table.name}.{column} has no values to make a grid from; pass grid=")
    dtype = table.columns[column]
    if dtype.name in {"int8", "int16", "int32", "int64", "float32", "float64"}:
        numbers = values.to_numpy(zero_copy_only=False)
        grid = np.unique(np.quantile(numbers, np.linspace(0, 1, size), method="inverted_cdf"))
        return [v.item() for v in grid]
    import pyarrow.compute as pc

    counts = pc.value_counts(values).to_pylist()
    counts.sort(key=lambda item: (-item["counts"], str(item["values"])))
    return [item["values"] for item in counts[:size]]


def _dataset(task: Any, dataset: Any) -> Any:
    binding = getattr(task, "_binding", None)
    if dataset is None and binding is not None:
        dataset = binding[0]
    if dataset is None:
        raise ValueError("this task was prepared on an existing index; pass dataset=")
    return dataset


def effect_curves(
    adapter: Any,
    task: Any,
    table: str,
    column: str,
    *,
    split: Any = "test",
    grid: Sequence[Any] | None = None,
    grid_size: int = 10,
    kinds: Sequence[str] | None = None,
    bins: int = 10,
    mode: str = "view",
    output: int | str = 0,
    batch_size: int | None = None,
    identity: ModelIdentity | None = None,
    dataset: Any = None,
) -> Explanations:
    """Partial dependence (PDP), individual conditional expectation (ICE) and
    accumulated local effects (ALE) of one source column over a split.

    For each value ``v`` of ``grid`` the split is rebuilt with
    ``Override(table, column, v)``, every row of the table at ``v``, and scored
    with ``adapter``. ICE is one local `Explanation` per anchor (``method="ice"``)
    whose attributions are its scores, keyed by ``label=v``; PDP is one global
    record (``method="pdp"``) of their means. ``prediction`` is the unchanged
    score, or its mean.

    ALE (``method="ale"``) is for a numeric column of the entity table, where an
    anchor has one value. Anchors are binned at ``bins`` quantiles of their
    values (each edge a value some anchor has); an anchor in bin ``(a, b]``
    contributes its score with the column overridden to ``b`` minus that at
    ``a``. The per-bin means are summed up to each edge, giving a curve linear
    between edges, and centered so its mean at the anchors' own values is zero
    (Apley and Zhu); attributions are keyed by the edge, ``parameters`` holds the
    edges, bin counts, mean differences and the ``center`` subtracted.
    Overriding the column for every row also moves other entities' values, so
    on a contract whose anchors read other entities' rows (graph neighborhoods,
    relations back to the entity table) ALE and ICE move those too.

    :param grid: the values; by default ``grid_size`` quantiles of a numeric
        column, or its ``grid_size`` most frequent values.
    :param kinds: any of ``"pdp"``, ``"ice"`` and ``"ale"``; by default PDP and
        ICE, and ALE when the column allows it.
    :param mode: `Task.intervene` ``mode``.
    """

    from kumo.pytorch.interventions import Override, split_requests

    contract = task.contract
    definitions = {t.name: t for t in contract.schema.tables}
    if table not in definitions:
        raise ValueError(f"unknown table {table!r}")
    definition = definitions[table]
    if column not in definition.columns:
        raise ValueError(f"table {table!r} has no column {column!r}")
    numeric = definition.columns[column].name in {
        "int8", "int16", "int32", "int64", "float32", "float64"
    }  # fmt: skip
    ale_ok = numeric and table == contract.sample.entity.table
    if kinds is None:
        kinds = ("pdp", "ice", "ale") if ale_ok else ("pdp", "ice")
    unknown = sorted(set(kinds) - {"pdp", "ice", "ale"})
    if unknown:
        raise ValueError(f"kinds must be 'pdp', 'ice' or 'ale', not {unknown}")
    if "ale" in kinds and not ale_ok:
        raise ValueError(
            f"ALE needs a numeric column of the entity table {contract.sample.entity.table!r}, "
            f"where each anchor has one value; {table}.{column} is not"
        )
    index, name = _output(adapter, output)
    grid = list(grid) if grid is not None else _grid(task, definition, column, grid_size, dataset)
    base, _ = _split_scores(adapter, _split_batches(task, split), index)
    requests = {_sample_key(r.sample_id): r for r in split_requests(task, split)}
    order = list(requests)
    curves: dict[Any, np.ndarray] = {}

    def curve(value: Any) -> np.ndarray:
        key = (type(value).__name__, value)
        if key not in curves:
            scores, _, _ = _intervened(
                adapter,
                task,
                [Override(table, column, value)],
                split=split,
                seed=0,
                mode=mode,
                output=index,
                batch_size=batch_size,
                dataset=dataset,
            )
            curves[key] = _aligned(scores, order)
        return curves[key]

    identity = identity or _Source(task, None).identity(adapter)
    common = {"table": table, "column": column, "mode": mode, "anchors": len(order)}
    records = []
    if "pdp" in kinds or "ice" in kinds:
        values = [curve(v) for v in grid]
    if "pdp" in kinds:
        records.append(
            Explanation(
                method="pdp",
                identity=identity,
                attributions=[
                    Attribution(float(np.mean(y)), table=table, column=column, label=v)
                    for v, y in zip(grid, values, strict=True)
                ],
                parameters={**common, "grid": grid},
                scope="global",
                output=name,
                prediction=float(np.mean(_aligned(base, order))),
            )
        )
    if "ale" in kinds:
        records.append(
            _ale(task, definition, column, bins, order, requests, curve, dataset, identity, name)
        )
        records[-1] = _replace(records[-1], parameters={**common, **records[-1].parameters})
    if "ice" in kinds:
        for position, sample_id in enumerate(order):
            request = requests[sample_id]
            records.append(
                Explanation(
                    method="ice",
                    identity=identity,
                    attributions=[
                        Attribution(float(y[position]), table=table, column=column, label=v)
                        for v, y in zip(grid, values, strict=True)
                    ],
                    parameters={"table": table, "column": column, "mode": mode, "grid": grid},
                    sample_id=request.sample_id,
                    entity_id=request.entity_id,
                    as_of_time=request.as_of_time,
                    output=name,
                    prediction=base[sample_id],
                )
            )
    return Explanations(records)


def _ale(
    task: Any,
    definition: Any,
    column: str,
    bins: int,
    order: Sequence[Any],
    requests: Mapping[Any, SampleRequest],
    curve: Any,
    dataset: Any,
    identity: ModelIdentity,
    output: str,
) -> Explanation:
    from kumo.pytorch.baselines import _read_columns

    if bins < 1:
        raise ValueError("bins must be at least 1")
    key = definition.primary_key
    data = _read_columns(_dataset(task, dataset), definition, [key, column])
    value_of = dict(zip(data[key].to_pylist(), data[column].to_pylist(), strict=True))
    entities = [requests[i].entity_id for i in order]
    x = np.array([np.nan if value_of.get(e) is None else value_of[e] for e in entities], float)
    known = ~np.isnan(x)
    if not known.any():
        raise ValueError(f"no anchor has a {definition.name}.{column} value")
    raw = np.quantile(x[known], np.linspace(0, 1, bins + 1), method="inverted_cdf")
    edges = [v.item() for v in np.unique(raw)]
    if definition.columns[column].name.startswith("int"):
        edges = [int(v) for v in edges]
    if len(edges) < 2:
        raise ValueError(f"every anchor has {definition.name}.{column} = {edges[0]!r}; no ALE")
    at = [curve(v) for v in edges]
    which = np.clip(np.searchsorted(np.array(edges, float), x, "left"), 1, len(edges) - 1)
    counts, means = [], []
    for k in range(1, len(edges)):
        members = known & (which == k)
        counts.append(int(members.sum()))
        diff = at[k][members] - at[k - 1][members]
        means.append(float(diff.mean()) if members.any() else 0.0)
    effect = np.concatenate([[0.0], np.cumsum(means)])
    # The mean of the curve over the anchors' observed values, not over bin midpoints.
    center = float(np.interp(x[known], np.array(edges, float), effect).mean())
    return Explanation(
        method="ale",
        identity=identity,
        attributions=[
            Attribution(float(e - center), table=definition.name, column=column, label=v)
            for v, e in zip(edges, effect, strict=True)
        ],
        parameters={
            "edges": edges,
            "counts": counts,
            "mean_differences": means,
            "center": center,
            "without_value": int((~known).sum()),
        },
        scope="global",
        output=output,
    )
