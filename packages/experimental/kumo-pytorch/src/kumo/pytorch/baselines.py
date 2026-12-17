# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Baselines for explanations, and a fixed background sample saved with the artifact.

A baseline is the value an explainer puts in place of an input it calls absent.
Source-level baselines (`Marginal`, `Reference`, `Missing`) replace a cell of a
source row and become `SetCell` edits for `Task.perturb`, so aggregates, windows
and encoders see the change exactly as they would on real data. `Mask` is an
encoded-level baseline: the mask or unknown ID of an input field, for methods
that work on encoded inputs or embeddings.

`Task.background` draws a seeded set of fit-split anchors; `Artifact.with_background`
stores it so it survives `Artifact.save` and `Artifact.load`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from kumo.pytorch.contract.batch.targets import MaskedValuesTarget
from kumo.pytorch.contract.sample import SampleRequest
from kumo.pytorch.contract.schema import table_clock
from kumo.pytorch.data.records import cutoff_to_epoch
from kumo.pytorch.edits import SetCell

__all__ = [
    "Background",
    "BaselineEdits",
    "Baselines",
    "MaskBaselineWarning",
    "Marginal",
    "Mask",
    "Missing",
    "Reference",
]

_BACKGROUND_VERSION = 1


@dataclass(frozen=True)
class Marginal:
    """A value drawn from the column over the fit split, never after the anchor's as-of time.

    Draws come from the rows the fit split's anchors may read, each up to its
    own as-of time (see `Baselines`), whose clock is also at or before both
    the explained anchor's as-of time and the fit cutoff (or the background's,
    when earlier). Nulls are drawn like any value.

    :param within: a column of the same table; draws come only from rows with
        the edited row's value in it (for example the same segment). Needs a
        primary key.
    """

    within: str | None = None


@dataclass(frozen=True)
class Reference:
    """A value the caller gives, of the column's declared type.

    :param value: the value, or ``None``.
    """

    value: Any


@dataclass(frozen=True)
class Missing:
    """``None``: the encoder's missing ID or an invalid value, as for a stored null."""


@dataclass(frozen=True)
class Mask:
    """The field's mask ID, or its unknown ID when it has no mask ID (encoded level)."""


Baseline = Marginal | Reference | Missing | Mask


class MaskBaselineWarning(UserWarning):
    """`Mask` is used on a field the contract never masked in training."""


# -- background sample -----------------------------------------------------------


@dataclass(frozen=True)
class Background:
    """A fixed, seeded sample of fit-split anchors.

    :param requests: the anchors, in the task's anchor order.
    :param seed: the seed they were drawn with.
    :param split: the split selection drawn from, as the fit record names it.
    :param population: anchors in that selection.
    :param cutoff: the latest as-of time in that selection, in epoch seconds;
        `Marginal` draws stop there. ``None`` for a non-temporal contract.
    :param input_fingerprint: the inputs of the contract the anchors belong to.
    """

    requests: tuple[SampleRequest, ...]
    seed: int
    split: Any
    population: int
    cutoff: int | None
    input_fingerprint: str

    @property
    def fingerprint(self) -> str:
        """Identity of this sample as written."""

        return hashlib.sha256(_json(self.to_dict()).encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """JSON form, as ``background.json`` stores it."""

        return {
            "version": _BACKGROUND_VERSION,
            "seed": self.seed,
            "split": self.split,
            "population": self.population,
            "cutoff": self.cutoff,
            "input_fingerprint": self.input_fingerprint,
            "requests": [
                {
                    "sample_id": _scalar(request.sample_id),
                    "entity_id": _scalar(request.entity_id),
                    "as_of_time": _scalar(request.as_of_time),
                    "split": request.split,
                }
                for request in self.requests
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Background:
        """Read the form `to_dict` writes."""

        if data.get("version") != _BACKGROUND_VERSION:
            raise ValueError(f"unsupported background version {data.get('version')!r}")
        return cls(
            requests=tuple(
                SampleRequest(
                    sample_id=_unscalar(item["sample_id"]),
                    entity_id=_unscalar(item["entity_id"]),
                    as_of_time=_unscalar(item["as_of_time"]),
                    split=item["split"],
                )
                for item in data["requests"]
            ),
            seed=int(data["seed"]),
            split=data["split"],
            population=int(data["population"]),
            cutoff=None if data["cutoff"] is None else int(data["cutoff"]),
            input_fingerprint=str(data["input_fingerprint"]),
        )


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _value_text(value: Any) -> str:
    """A baseline value as JSON; values JSON has no type for are tagged."""

    from kumo.pytorch.encoding import json_value

    try:
        return json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return _json(json_value(value))


def _scalar(value: Any) -> Any:
    """A JSON form that reads back to the same Python value and type."""

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return {"int": str(value)}
    if isinstance(value, float):
        return {"float": value.hex()}
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, dt.datetime):
        return {"datetime": value.isoformat()}
    if isinstance(value, dt.date):
        return {"date": value.isoformat()}
    raise TypeError(f"cannot store {type(value).__name__} value {value!r} in a background")


def _hashed(value: Any) -> Any:
    try:
        return _scalar(value)
    except TypeError:
        return {"repr": repr(value)}


def _unscalar(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    ((kind, text),) = value.items()
    return {
        "int": int,
        "float": float.fromhex,
        "bytes": bytes.fromhex,
        "datetime": dt.datetime.fromisoformat,
        "date": dt.date.fromisoformat,
    }[kind](text)


def draw_background(task: Any, size: int, seed: int, split: Any) -> Background:
    """``size`` anchors of ``split`` (default: the inputs' fit split), drawn with ``seed``."""

    from kumo.pytorch.anchors import describe_selection, split_selection

    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("background size must be a positive integer")
    if split is None:
        split = _fit_split(task.fitted_state)
        if split is None:
            raise ValueError(
                "this task's inputs were not fitted here, so it does not know their fit "
                "split; pass split="
            )
    selection = split_selection(split)
    anchors = task._anchors
    population = anchors.count(selection)
    if population == 0:
        raise ValueError(f"split {describe_selection(selection)} has no anchors")
    positions = np.sort(
        np.random.default_rng(seed).choice(population, size=min(size, population), replace=False)
    )
    requests = tuple(
        SampleRequest(
            sample_id=request.sample_id,
            entity_id=request.entity_id,
            as_of_time=request.as_of_time,
            split=request.split,
        )
        for request in anchors.fetch(selection, [int(position) for position in positions])
    )
    return Background(
        requests=requests,
        seed=seed,
        split=describe_selection(selection),
        population=population,
        cutoff=_latest(task, selection, population),
        input_fingerprint=task.contract.input_fingerprint,
    )


def _fit_split(fitted_state: Any) -> Any:
    """The split selection the inputs were fitted on, or ``None`` when not recorded."""

    from kumo.pytorch.anchors import ALL_ANCHORS

    record = fitted_state.fit.get("inputs")
    if record is None:
        return None
    named = record["fit_split"]
    return ALL_ANCHORS if named == "ALL_ANCHORS" else set(named)


def _latest(task: Any, selection: Any, population: int) -> int | None:
    """The latest as-of time in ``selection``, in epoch seconds; ``None`` when not temporal."""

    if not task.contract.requires_anchor_time:
        return None
    anchors = task._anchors
    latest = getattr(anchors, "latest_time", None)
    if latest is not None:
        return cutoff_to_epoch(latest(selection))
    return max(
        cutoff_to_epoch(request.as_of_time)
        for start in range(0, population, 4096)
        for request in anchors.fetch(selection, range(start, min(start + 4096, population)))
    )


@dataclass(frozen=True)
class _Population:
    """Keys of the rows the fit split's anchors may read, per table, and its cutoff."""

    keys: Mapping[str, frozenset]
    cutoff: int | None


def fit_population(task: Any, split: Any, tables: Iterable[str]) -> _Population:
    """The rows of ``tables`` that ``split``'s anchors in ``task`` may read.

    A row counts when one of the split's anchors reads it along the sample's
    relation paths up to the anchor's as-of time, without window starts, row
    limits or filters, as `Task.perturb` fetches rows. Reads only grow with
    the as-of time, so each entity is read once, at its latest anchor.
    """

    from kumo.pytorch.anchors import describe_selection, split_selection
    from kumo.pytorch.contract.dtypes import DType
    from kumo.pytorch.contract.sample import (
        Constant,
        EventSpec,
        Rows,
        SampleSpec,
        TimeWindow,
        destination_table,
    )
    from kumo.pytorch.edits import _read_paths

    selection = split_selection(split)
    anchors = task._anchors
    count = anchors.count(selection)
    if count == 0:
        raise ValueError(
            f"the population task holds no anchors of the fit split {describe_selection(selection)}"
        )
    latest: dict[Any, tuple[int, SampleRequest]] = {}
    for start in range(0, count, 4096):
        for request in anchors.fetch(selection, range(start, min(start + 4096, count))):
            epoch = -1 if request.as_of_time is None else cutoff_to_epoch(request.as_of_time)
            known = latest.get(request.entity_id)
            if known is None or epoch > known[0]:
                latest[request.entity_id] = (epoch, request)
    contract = task.contract
    schema, sample = contract.schema, contract.sample
    definitions = {table.name: table for table in schema.tables}
    entity = sample.entity.table
    wanted = set(tables)
    keys: dict[str, set] = {table: set() for table in wanted}
    if entity in keys:
        keys[entity].update(latest)
    fetches: dict[str, EventSpec] = {}
    names: dict[str, str] = {}
    for path, columns in _read_paths(sample).items():
        for depth in range(1, len(path) + 1):
            prefix = path[:depth]
            table = definitions[destination_table(schema, entity, prefix)]
            if table.name not in wanted:
                continue
            final = depth == len(path)
            for column in sorted(columns, key=str) if final else (None,):
                column = column or table_clock(table)
                if column is None:
                    raise ValueError(
                        f"Marginal needs a clock on table {table.name!r} to find the rows "
                        f"relation path {list(prefix)} reaches"
                    )
                name = f"{len(fetches)}"
                names[name] = table.name
                fetches[name] = EventSpec(
                    Rows(
                        prefix, time=TimeWindow(column, None, 0 if final else None), distinct=True
                    ),
                    {"_": Constant(None, DType("int64"))},
                )
    if fetches:
        source = task._assembler._source
        spec = SampleSpec(sample.entity, events=fetches)
        requests = [
            replace(request, targets=(), candidates={}) for _epoch, request in latest.values()
        ]
        for start in range(0, len(requests), 1024):
            for built in source.build(spec, requests[start : start + 1024]):
                for event in built.history.events:
                    if event.key is not None:
                        keys[names[event.source]].add(event.key)
    return _Population(
        {table: frozenset(found) for table, found in keys.items()},
        _latest(task, selection, count),
    )


# -- baselines ------------------------------------------------------------------


@dataclass(frozen=True)
class BaselineEdits:
    """Edits for one request, and the record of the baselines they used.

    :param edits: one `SetCell` per cell, in the order given; pass them as an
        edit set to `Task.perturb`.
    :param record: `Baselines.record` for the columns these edits touch.
    """

    edits: tuple[SetCell, ...]
    record: Any


class Baselines:
    """Named baselines per source column and per input field, for one task or artifact.

    Source columns, keyed ``(table, column)``, take `Marginal`, `Reference` or
    `Missing`; `edits` turns them into `SetCell` edits. Input fields, keyed
    ``(input, field)``, take `Mask`; `mask_id` gives the ID. Choosing `Mask`
    for a field that no `MaskedValuesTarget` of the contract masks warns with
    `MaskBaselineWarning`: the model may never have seen that ID.

    `Marginal` draws come only from the fit split: the rows that the anchors
    of the split the inputs were fitted on may read, each up to its own as-of
    time, along the sample's relation paths (without window starts, row limits
    or filters, as `Task.perturb` reads rows), and no later than the split's
    latest as-of time. ``population``, a `Task` over those anchors, finds the
    rows through its engine once, when `Baselines` is made; values are read
    from ``dataset``.

    Draws are a function of the seed, the request's entity and as-of time,
    the cell and ``draw``, so they do not depend on call order and repeat
    across processes for the same data and anchors. Each draw is a binary
    search for the as-of time plus one hashed index.

    :param source: a `Task` or `Artifact`.
    :param columns: ``(table, column)`` to a source-level baseline.
    :param fields: ``(input, field)`` to `Mask`.
    :param dataset: the `Dataset` `Marginal` draws from; required when one is used.
    :param seed: seeds `Marginal` draws.
    :param background: a `Background`; its cutoff, when earlier than the fit
        split's, bounds `Marginal` draws, and its fingerprint is recorded.
    :param population: the `Task` whose fit-split anchors `Marginal` draws
        from; defaults to ``source`` when it is a `Task`, and is required for
        an `Artifact`. Its inputs must be the source's.
    """

    def __init__(
        self,
        source: Any,
        columns: Mapping[tuple[str, str], Baseline] | None = None,
        *,
        fields: Mapping[tuple[str, str], Baseline] | None = None,
        dataset: Any = None,
        seed: int = 0,
        background: Background | None = None,
        population: Any = None,
    ) -> None:
        from kumo.pytorch.task import Task

        self._contract = source.contract
        self._state = source.fitted_state._input_state
        if background is not None and background.input_fingerprint != (
            self._contract.input_fingerprint
        ):
            raise ValueError("background was drawn for a contract with other inputs")
        self._tables = {table.name: table for table in self._contract.schema.tables}
        self._columns: dict[tuple[str, str], Baseline] = {}
        for key, baseline in dict(columns or {}).items():
            table, column = key
            self._columns[(table, column)] = self._check_column(table, column, baseline)
        self._fields: dict[tuple[str, str], tuple[int, str, bool]] = {}
        for key, baseline in dict(fields or {}).items():
            name, field_name = key
            if not isinstance(baseline, Mask):
                raise ValueError(
                    f"fields[{key!r}]: input fields take Mask; give source columns "
                    "Marginal, Reference or Missing under columns="
                )
            self._fields[(name, field_name)] = self._mask(name, field_name)
        marginal = {table for (table, _), b in self._columns.items() if isinstance(b, Marginal)}
        if dataset is None and marginal:
            raise ValueError("Marginal baselines draw from data: pass dataset=")
        self._dataset = dataset
        self.seed = int(seed)
        self.background = background
        self._pools: dict[tuple[str, str, str | None], tuple[dict, dict | None]] = {}
        self._population: _Population | None = None
        if population is None and isinstance(source, Task):
            population = source
        if marginal:
            self._population = self._fit_population(source, population, marginal)
        cutoffs = [
            item.cutoff
            for item in (self._population, background)
            if item is not None and item.cutoff is not None
        ]
        self._cutoff = min(cutoffs) if cutoffs else None

    def _fit_population(self, source: Any, population: Any, tables: set[str]) -> _Population:
        from kumo.pytorch.task import Task

        if not isinstance(population, Task):
            raise ValueError(
                "Marginal draws come from the rows the fit split reads: pass population=, "
                "a Task over the anchors the inputs were fitted on"
            )
        if population.contract.input_fingerprint != self._contract.input_fingerprint:
            raise ValueError("population is a task for a contract with other inputs")
        split = _fit_split(source.fitted_state)
        if split is None:
            split = _fit_split(population.fitted_state)
        if split is None:
            raise ValueError("the fitted state does not record the split its inputs were fit on")
        return fit_population(population, split, tables)

    def _check_column(self, table: str, column: str, baseline: Any) -> Baseline:
        definition = self._tables.get(table)
        if definition is None:
            raise ValueError(f"columns: unknown table {table!r}")
        dtype = (definition.columns or {}).get(column)
        if dtype is None:
            raise ValueError(f"columns: table {table!r} has no column {column!r}")
        where = f"columns[{(table, column)!r}]"
        if isinstance(baseline, Mask):
            raise ValueError(
                f"{where}: Mask is an encoded ID, not a source value; key it by "
                "(input, field) under fields="
            )
        if not isinstance(baseline, (Marginal, Reference, Missing)):
            raise TypeError(f"{where} is {type(baseline).__name__}, not a baseline")
        if column == definition.primary_key:
            raise ValueError(f"{where}: {table}.{column} is the primary key")
        value = baseline.value if isinstance(baseline, Reference) else None
        if isinstance(baseline, Marginal):
            from kumo.pytorch.contract.sample import destination_table
            from kumo.pytorch.edits import _read_paths

            if definition.primary_key is None:
                raise ValueError(
                    f"{where}: Marginal needs {table!r} to have a primary key, to tell which "
                    "rows the fit split reads"
                )
            entity = self._contract.sample.entity.table
            related = {
                destination_table(self._contract.schema, entity, path[:depth])
                for path in _read_paths(self._contract.sample)
                for depth in range(1, len(path) + 1)
            }
            if table != entity and table not in related:
                raise ValueError(
                    f"{where}: Marginal draws from rows the sample reads along its relation "
                    f"paths, and it reads no rows of {table!r} that way"
                )
        if isinstance(baseline, Marginal) and baseline.within is not None:
            if baseline.within not in definition.columns or baseline.within == column:
                raise ValueError(f"{where}: within must name another column of {table!r}")
            if definition.primary_key is None:
                raise ValueError(f"{where}: within needs {table!r} to have a primary key")
        if column == table_clock(definition) and not isinstance(baseline, Marginal):
            if value is None:
                raise ValueError(f"{where}: {table}.{column} is the clock; it needs a time")
        if isinstance(baseline, Reference):
            try:
                return Reference(dtype.normalize(value, path=f"{where} value"))
            except ValueError as error:
                raise ValueError(f"{where}: {error}") from None
        return baseline

    def _mask(self, name: str, field_name: str) -> tuple[int, str, bool]:
        prepared = self._state.prepared_inputs.get(name)
        if prepared is None:
            raise ValueError(f"fields: unknown input {name!r}")
        binding = prepared.state.get(field_name)
        if binding is None:
            raise ValueError(f"fields: input {name!r} has no field {field_name!r}")
        space, encoder = binding.destination, binding.encoder
        found = None
        for role in ("mask", "unknown"):
            if space is not None and role in space.roles:
                found = space.roles[role], role
                break
            if role in encoder.roles:
                local = encoder.roles[role]
                ids = local if space is None else space.members[encoder.identity][local]
                found = ids, role
                break
        if found is None:
            raise ValueError(
                f"fields[{(name, field_name)!r}]: its {type(encoder.config).__name__} encoder "
                "has no mask or unknown ID; give its source column a source-level baseline"
            )
        trained = any(
            isinstance(target, MaskedValuesTarget)
            and target.input == name
            and (not target.fields or field_name in target.fields)
            and (found[1] == "mask" or target.unknown_probability > 0)
            for target in self._contract.batch.targets.values()
        )
        if not trained:
            warnings.warn(
                f"Mask on {name}.{field_name} uses its {found[1]} ID {found[0]}, but no "
                "MaskedValuesTarget of this contract masks that field, so the model may "
                "never have seen it in training",
                MaskBaselineWarning,
                stacklevel=3,
            )
        return found[0], found[1], trained

    def mask_id(self, input: str, field: str) -> int:
        """The ID `Mask` puts in place of ``input``'s ``field``."""

        try:
            return self._fields[(input, field)][0]
        except KeyError:
            raise ValueError(f"no Mask baseline for field {(input, field)!r}") from None

    def value(self, request: SampleRequest, table: str, key: Any, column: str, *, draw: int = 0):
        """The baseline value of one cell of ``request``'s data."""

        baseline = self._columns.get((table, column))
        if baseline is None:
            raise ValueError(f"no baseline for column {(table, column)!r}")
        if isinstance(baseline, Reference):
            return baseline.value
        if isinstance(baseline, Missing):
            return None
        return self._draw(request, table, key, column, baseline.within, draw)

    def edits(
        self,
        request: SampleRequest,
        cells: Iterable[tuple[str, Any, str]],
        *,
        draw: int = 0,
    ) -> BaselineEdits:
        """`SetCell` edits putting each ``(table, key, column)`` cell at its baseline.

        A cell's key is its row's primary key, or the row ID for a keyless table.
        ``draw`` selects another independent `Marginal` draw, for averaging.
        """

        edits = tuple(
            SetCell(table, key, column, self.value(request, table, key, column, draw=draw))
            for table, key, column in cells
        )
        used = list(dict.fromkeys((edit.table, edit.column) for edit in edits))
        return BaselineEdits(edits, self.record(used))

    def _draw(
        self, request: SampleRequest, table: str, key: Any, column: str, within, draw: int
    ) -> Any:
        groups, of = self._pool(table, column, within)
        if of is not None and key not in of:
            raise ValueError(f"{table} has no row with key {key!r} to find its {within} group")
        clocks, values = groups.get(None if of is None else of[key], (np.zeros(0), None))
        limit = len(clocks)
        if request.as_of_time is not None and table_clock(self._tables[table]) is not None:
            limit = int(np.searchsorted(clocks, cutoff_to_epoch(request.as_of_time), "right"))
        if limit == 0:
            raise ValueError(
                f"no {table}.{column} value"
                + ("" if of is None else f" with {within} {of[key]!r}")
                + f" is dated at or before request {request.sample_id!r}'s as-of time "
                "to draw a Marginal baseline from"
            )
        coordinates = [
            self.seed,
            table,
            column,
            _hashed(key),
            _hashed(request.entity_id),
            None if request.as_of_time is None else cutoff_to_epoch(request.as_of_time),
            draw,
        ]
        digest = hashlib.blake2b(_json(coordinates).encode(), digest_size=8).digest()
        return values[int.from_bytes(digest, "little") % limit].as_py()

    def _pool(self, table: str, column: str, within: str | None) -> tuple[dict, dict | None]:
        """Eligible values ordered by (clock, key) with their clocks, per ``within`` group,
        and each row's group by key."""

        pool = self._pools.get((table, column, within))
        if pool is None:
            import pyarrow as pa
            import pyarrow.compute as pc

            definition = self._tables[table]
            clock = table_clock(definition)
            key = definition.primary_key
            names = list(dict.fromkeys(item for item in (key, column, within) if item))
            data = _read_columns(self._dataset, definition, names)
            of = (
                None
                if within is None
                else dict(zip(data[key].to_pylist(), data[within].to_pylist()))
            )
            order = [(key, "ascending")] if key else []
            data = data.append_column("_row", pa.array(np.arange(len(data))))
            assert self._population is not None
            fit = list(self._population.keys[table])
            keep = pc.is_in(data[key], value_set=pa.array(fit, data[key].type))
            keep = keep.to_numpy(zero_copy_only=False).astype(bool)
            if clock is not None:
                stored = _read_columns(self._dataset, definition, [clock], typed=False)[clock]
                seconds, valid = _epoch_seconds(stored.combine_chunks())
                keep &= valid
                if self._cutoff is not None:
                    keep &= seconds <= self._cutoff
                data = data.append_column("_clock", pa.array(seconds))
                order = [("_clock", "ascending"), *order]
            data = data.filter(pa.array(keep))
            data = data.sort_by([*order, ("_row", "ascending")])
            clocks = (
                data["_clock"].to_numpy() if clock is not None else np.zeros(len(data), np.int64)
            )
            values = data[column].combine_chunks()
            if within is None:
                groups = {None: (clocks, values)}
            else:
                members: dict[Any, list[int]] = {}
                for index, group in enumerate(data[within].to_pylist()):
                    members.setdefault(group, []).append(index)
                groups = {
                    group: (clocks[rows], values.take(pa.array(rows, pa.int64())))
                    for group, rows in members.items()
                }
            pool = self._pools[(table, column, within)] = (groups, of)
        return pool

    def record(self, columns: Sequence[tuple[str, str]] | None = None) -> Any:
        """Which baseline each column and field uses, as an Arrow table.

        One row per source column (``level="source"``, with ``table`` and
        ``column``) and per input field (``level="encoded"``, with ``input``,
        ``field``, the ``id`` and its ``role``, and ``trained_with_mask``).
        ``value`` is a `Reference` value as JSON text (a time, date, bytes,
        decimal or non-finite float as `encoding.json_value` tags it),
        ``within`` a `Marginal` group column. Every row carries the ``seed``,
        the Marginal ``cutoff`` (epoch seconds) and the ``background``
        fingerprint. ``columns`` limits the source rows; fields are always listed.
        """

        import pyarrow as pa

        rows = []
        chosen = self._columns if columns is None else {key: self._columns[key] for key in columns}
        cutoff = self._cutoff
        background = None if self.background is None else self.background.fingerprint
        for (table, column), baseline in chosen.items():
            rows.append(
                {
                    "level": "source",
                    "table": table,
                    "column": column,
                    "baseline": type(baseline).__name__,
                    "value": _value_text(baseline.value)
                    if isinstance(baseline, Reference)
                    else None,
                    "within": baseline.within if isinstance(baseline, Marginal) else None,
                }
            )
        for (name, field_name), (ids, role, trained) in self._fields.items():
            rows.append(
                {
                    "level": "encoded",
                    "input": name,
                    "field": field_name,
                    "baseline": "Mask",
                    "id": ids,
                    "role": role,
                    "trained_with_mask": trained,
                }
            )
        schema = pa.schema(
            [
                ("level", pa.string()),
                ("table", pa.string()),
                ("column", pa.string()),
                ("input", pa.string()),
                ("field", pa.string()),
                ("baseline", pa.string()),
                ("value", pa.string()),
                ("within", pa.string()),
                ("id", pa.int64()),
                ("role", pa.string()),
                ("trained_with_mask", pa.bool_()),
                ("seed", pa.int64()),
                ("cutoff", pa.int64()),
                ("background", pa.string()),
            ]
        )
        for row in rows:
            row.update(seed=self.seed, cutoff=cutoff, background=background)
        return pa.Table.from_pylist(rows, schema=schema)


def _read_columns(dataset: Any, definition: Any, names: Sequence[str], typed: bool = True) -> Any:
    """``names`` of one table, read from ``dataset`` with their declared types or as stored."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    from kumo.pytorch.dataset import InMemoryRows, Parquet, _local_parquet_files

    source = dataset.tables.get(definition.name)
    if source is None:
        raise ValueError(f"dataset does not bind table {definition.name!r}")
    types = {name: definition.columns[name].to_arrow() if typed else None for name in names}
    if isinstance(source, InMemoryRows):
        return pa.table(
            {
                name: pa.array([row.get(name) for row in source.rows], type=types[name])
                for name in names
            }
        )
    assert isinstance(source, Parquet)
    files = _local_parquet_files(source.path)
    binding = source._bind_columns(names)
    parts = [
        pq.read_table(path, columns=[binding[name] for name in names]).rename_columns(names)
        for path in files
    ]
    data = pa.concat_tables(parts) if len(parts) > 1 else parts[0]
    return data if not typed else pa.table({name: data[name].cast(types[name]) for name in names})


def _epoch_seconds(values: Any) -> tuple[np.ndarray, np.ndarray]:
    """Row clocks in epoch seconds, rounded up as stored clocks are, and which are not null."""

    import pyarrow as pa

    dtype = values.type
    valid = values.is_valid().to_numpy(zero_copy_only=False)
    if pa.types.is_timestamp(dtype):
        ticks = values.cast(pa.timestamp(dtype.unit)).cast(pa.int64())
        per = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}[dtype.unit]
    elif pa.types.is_date32(dtype):
        ticks, per = values.cast(pa.int32()).cast(pa.int64()), -86_400
    elif pa.types.is_date64(dtype):
        ticks, per = values.cast(pa.int64()), 1_000
    else:
        ticks, per = values.cast(pa.int64()), 1
    ticks = ticks.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
    seconds = ticks * -per if per < 0 else -(-ticks // per)
    return seconds, valid
