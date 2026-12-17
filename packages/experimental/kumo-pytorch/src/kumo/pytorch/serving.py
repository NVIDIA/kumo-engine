# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assemble serving batches from rows the caller supplies.

Serving here means: load the artifact once, then on each call take the rows the
caller fetched for one or more requests and assemble them, with the requests,
into the batch format the model was trained on. Fetching, looking up or sampling
the rows is the caller's job: serving queries no engine or data store. Whatever
the caller supplies is the whole dataset for that call, read with the in-memory
engine's semantics under the artifact's fitted state, in inference mode. A
standard forward pass over the batch answers the requests.

`ServingAssembler` does everything that depends only on the artifact when it is
built: it checks the contract, rebuilds the fitted plan, and derives
`ServingAssembler.rows_spec`, which says which rows to fetch. Each call to
`ServingAssembler.assemble` only checks the supplied rows, binds them and the
requests, and assembles.

The batches equal what batch inference produces for the same requests over the
same rows. Rows the samples would not read can be left out, and so can tables
and columns inference never reads. A row they would read and the caller leaves
out is absent, as from any dataset: the batch differs and nothing is refused,
because serving cannot tell it from a row that does not exist. Fetching what
``rows_spec`` lists avoids that.

`ServingRowsSpec` and the types it is made of (`TableRows`, `TableRoute`,
`RowsJoin`, `RowLimit`, `ColumnRows`) are public here, for serving code that
drives and checks its own row lookup from the spec.
"""

from __future__ import annotations

import dataclasses
import difflib
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import pyarrow as pa

from kumo.pytorch.artifact import Artifact
from kumo.pytorch.assembly import _fingerprint, fit_plan
from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.contract.dtypes import DType
from kumo.pytorch.contract.sample import SampleRequest
from kumo.pytorch.data.records import Scalar
from kumo.pytorch.dataset import Dataset, InMemoryRows
from kumo.pytorch.edit_graphs import MemoryGraphs
from kumo.pytorch.edits import Edit, RemoveUnit, Variants, check_edits
from kumo.pytorch.engines.in_memory import InMemoryEngine
from kumo.pytorch.engines.in_memory.samples import InMemorySampleBuilder
from kumo.pytorch.engines.in_memory.source import InMemorySource
from kumo.pytorch.engines.in_memory.variants import PerturbedAnchor, VariantSource
from kumo.pytorch.preparation import _check, reused_state
from kumo.pytorch.serving_rows import (
    ColumnRole,
    ColumnRows,
    RowLimit,
    RowsJoin,
    ServingRowsSpec,
    TableRoute,
    TableRows,
    dtype_text,
)
from kumo.pytorch.spec import DataLoaderSpec, ValidationError
from kumo.pytorch.task import request_batches

if TYPE_CHECKING:
    from kumo.pytorch.units import Units

__all__ = [
    "ColumnRole",
    "ColumnRows",
    "RowLimit",
    "RowsJoin",
    "ServingAssembler",
    "ServingRows",
    "ServingRowsSpec",
    "ServingValue",
    "TableRoute",
    "TableRows",
]

ServingValue = Scalar | None
"""One supplied cell: a value of the column's declared type, or ``None``."""

ServingRows = Mapping[str, Sequence[Mapping[str, ServingValue]] | pa.Table]
"""Supplied rows by table name: row mappings or a ``pyarrow.Table`` per table."""

_SEE_SPEC = "ServingAssembler.rows_spec lists what to supply"


class ServingAssembler:
    """Inference batches for one artifact, from rows the caller fetches and passes in.

    Build one at service startup and reuse it for every request::

        server = ServingAssembler(artifact)
        print(server.rows_spec)  # which rows to fetch per request
        batches = server.assemble(rows, requests)  # rows the caller fetched; 1+ requests

    Construction checks the contract against the in-memory engine, checks that
    the fitted state is complete and belongs to this contract, rebuilds the
    fitted plan in inference mode, and derives `rows_spec`. Nothing there
    depends on rows, so nothing is repeated per call.

    :param artifact: an artifact written by `Artifact.save` and read by
        `Artifact.load`, or built by `Task.to_artifact`.
    """

    def __init__(self, artifact: Artifact) -> None:
        engine = InMemoryEngine()
        empty = Dataset({table.name: InMemoryRows(()) for table in artifact.contract.schema.tables})
        contract, issues = _check(artifact.contract, empty, engine)
        if issues:
            raise ValidationError(issues)
        fitted = artifact.fitted_state
        if not fitted.has_targets:
            raise ValueError(
                "serving needs the artifact's complete fitted state, not fitted_state.inputs; "
                "load the training task's artifact with Artifact.load(directory)"
            )
        input_state, target_encoders = reused_state(contract, fitted, None)
        self._artifact = artifact  # for explanation records' ModelIdentity
        self.contract: DataLoaderSpec = contract
        self.rows_spec: ServingRowsSpec = ServingRowsSpec.from_contract(contract)
        self._plan = fit_plan(
            contract.sample,
            contract.batch,
            (),
            None,
            schema_fingerprint=_fingerprint(contract.schema),
            contract_fingerprint=contract.fingerprint,
            contract=contract,
            input_state=input_state,
            target_encoders=target_encoders,
            inference=True,
        )
        self._declared: dict[str, dict[str, DType]] = {
            table.name: dict(table.columns or {}) for table in contract.schema.tables
        }
        self._keys = {table.name: table.primary_key for table in contract.schema.tables}
        self._budget: tuple[SampleRequest, int | None] | None = None  # set while explaining

    def assemble(
        self,
        rows: ServingRows,
        requests: Sequence[SampleRequest],
        *,
        batch_size: int | None = None,
        seed: int = 0,
        provenance: bool = False,
        explain: Callable[..., Any] | None = None,
        explain_budget: int | None = None,
    ) -> list[Batch]:
        """Inference batches for ``requests``, built only from the supplied ``rows``.

        Rows are refused, naming the table, row and column, for: a table the
        schema does not declare, a required table left out, a column the table
        does not declare, a required column left out, a value that is not of
        its column's declared type, a NULL or repeated primary key, and a
        request whose entity (or candidate) has no row. A table or column
        ``rows_spec`` marks optional may be left out; it reads as empty or
        ``None``, which inference never reads.

        :param rows: table name to its rows for these requests, as row mappings
            or an Arrow table.
        :param batch_size: samples per batch; defaults to all requests in one, which
            a token budget in the contract can still split.
        :param seed: the seed batch inference used, for seeded graph sampling.
        :param provenance: add `Provenance` naming the supplied row behind each
            event, by primary key or, for a keyless table, its index in ``rows``.
        :param explain: called as ``explain(self, rows, request, budget)`` once
            per request, after the batches are built; it returns an
            `kumo.pytorch.explain.Explanation` (or ``None``), added to each
            batch's metadata as ``explanations``, one per sample. It may call
            `perturb` on ``rows``.
        :param explain_budget: variants each request's ``explain`` may build
            through `perturb`; ``None`` for no limit. A call past it is refused.
        """

        if not requests:
            raise ValueError("serving needs at least one request")
        tables = self._tables(rows)
        self._require_entities(tables, requests)
        batches = self._assemble(tables, requests, batch_size, seed, provenance)
        if explain is None:
            return batches
        if explain_budget is not None and explain_budget < 0:
            raise ValueError("explain_budget must be at least 0")
        explanations = []
        for request in requests:
            self._budget = (request, explain_budget)
            try:
                explanations.append(explain(self, rows, request, explain_budget))
            finally:
                self._budget = None
        out, start = [], 0
        for batch in batches:
            end = start + batch.batch_size
            metadata = {**batch.metadata, "explanations": explanations[start:end]}
            out.append(dataclasses.replace(batch, metadata=metadata))
            start = end
        return out

    def _assemble(
        self,
        tables: dict[str, list[dict[str, ServingValue]]],
        requests: Sequence[SampleRequest],
        batch_size: int | None,
        seed: int,
        provenance: bool,
    ) -> list[Batch]:
        source = InMemorySource(self.contract.schema, tables)
        try:
            return list(
                request_batches(
                    self._plan.with_source(source),
                    tuple(requests),
                    batch_size=len(requests) if batch_size is None else batch_size,
                    epoch=0,
                    seed=seed,
                    shuffle=False,
                    rank=0,
                    world_size=1,
                    drop_last=False,
                    provenance=provenance,
                )
            )
        finally:
            source.close()

    def perturb(
        self,
        rows: ServingRows,
        request: SampleRequest,
        variants: Sequence[Sequence[Edit]],
        *,
        batch_size: int | None = None,
        output_format: Literal["inspectable", "model"] = "inspectable",
        provenance: bool = False,
        seed: int = 0,
        units: Mapping[str, Any] | None = None,
    ) -> list[Batch]:
        """Batches of ``request`` built from ``rows`` once unedited, then once per edit set.

        Sample 0 is the unedited request, equal to what `assemble` builds;
        sample ``k`` applies ``variants[k - 1]`` in order to the supplied rows.
        Each variant is rebuilt as serving builds any request: windows,
        limits, aggregates and fitted encoders all see the edited rows. Rows
        are checked and indexed once; a variant shares every row its edits
        leave alone. Edits are checked before any row is read. Graph
        neighborhoods are sampled from each variant's rows as `assemble`
        samples them: a deleted row takes its node and edges with it, and the
        next neighbor takes its place. Every variant draws uniform hops with
        the request's own sample ID and ``seed``, so variants differ only by
        their edits.

        ``output_format="model"`` builds every variant at once from row masks
        over the anchor's rows and is the fast path for many variants; its
        tensors equal the inspectable ones. It supports entity values,
        events and graph neighborhoods, not targets or dated entity values.

        Each batch's metadata adds ``anchors`` and ``variants``, the anchor
        (here 0) and variant index per sample, and ``edits``, an Arrow table
        with one row per edit: ``sample``, ``anchor``, ``variant``, ``edit``
        (its index in the edit set), ``kind``, ``table``, ``applied`` and
        ``reason``. An edit is not applied when no supplied row has its key,
        when an inserted row is dated after the as-of time, or when its whole
        variant builds the same sample as sample 0: every value, event and
        graph, including events an input's limit leaves out of the batch.
        Both formats report alike. A row moved after the as-of time is
        dropped and its edit says so.

        :param rows: as for `assemble`. A keyless table's rows are addressed
            by their index in ``rows``.
        :param variants: edit sets: `DeleteRows`, `SetCell`, `ShiftTime`,
            `InsertRow` and `RemoveUnit` edits. A `RemoveUnit` reports as one edit.
        :param batch_size: samples per batch; defaults to all in one.
        :param output_format: ``"inspectable"`` or ``"model"``, as for `Task.batches`.
        :param provenance: as for `assemble`, per variant.
        :param seed: as for `assemble`.
        :param units: the `Unit` declarations `RemoveUnit` names; defaults to
            the contract's, or `default_units`.
        """

        return self.perturb_many(
            rows,
            [(request, variants)],
            batch_size=batch_size,
            output_format=output_format,
            provenance=provenance,
            seed=seed,
            units=units,
        )

    def perturb_many(
        self,
        rows: ServingRows,
        anchors: Sequence[tuple[SampleRequest, Sequence[Sequence[Edit]]]],
        *,
        batch_size: int | None = None,
        output_format: Literal["inspectable", "model"] = "inspectable",
        provenance: bool = False,
        seed: int = 0,
        units: Mapping[str, Any] | None = None,
    ) -> list[Batch]:
        """`perturb` for several anchors, each ``(request, variants)``, in one call.

        Samples run anchor by anchor: the unedited request, then one per edit
        set. Sample IDs are ``<request sample ID>:<k>``, so request sample IDs
        must differ. ``metadata["anchors"]`` gives each sample's index in
        ``anchors``. ``rows`` must hold every anchor's rows.
        """

        from kumo.pytorch.units import checked_units

        units = checked_units(self.contract, units)
        checked = _checked(self.contract, anchors, units)
        self._spend(sum(len(edits) for edits in checked))
        tables = self._tables(rows)
        self._require_entities(tables, [request for request, _ in anchors])
        base = self._base(tables)
        return self._perturb(
            [
                (base, request, edits, None)
                for (request, _), edits in zip(anchors, checked, strict=True)
            ],
            batch_size=batch_size,
            output_format=output_format,
            provenance=provenance,
            seed=seed,
            units=units,
        )

    def _spend(self, variants: int) -> None:
        """Count ``variants`` against the budget of the request being explained, if any."""

        budget = self._budget
        if budget is None or budget[1] is None:
            return
        explained, left = budget
        if variants > left:
            raise ValueError(
                f"explaining request {explained.sample_id!r} would build {variants} more "
                f"variants, past its explain_budget ({left} left)"
            )
        self._budget = (explained, left - variants)

    def units(
        self,
        rows: ServingRows,
        request: SampleRequest,
        *,
        units: Mapping[str, Any] | None = None,
    ) -> Units:
        """The explanation units of ``request`` over ``rows``, as `Units`.

        Groups the rows the request may read, as `perturb` reads them, by
        ``units``: the contract's `Unit` declarations unless given, or
        `default_units` when it declares none. Each `UnitInstance` lists its
        keys, which of them reach an event input, and which an input read but
        truncated.

        :param rows: as for `perturb`.
        :param units: unit declarations to use instead of the contract's.
        """

        from kumo.pytorch.units import checked_units

        units = checked_units(self.contract, units)
        tables = self._tables(rows)
        self._require_entities(tables, [request])
        return self._units(self._base(tables), request, units)

    def _units(
        self,
        base: InMemorySampleBuilder,
        request: SampleRequest,
        units: Mapping[str, Any],
        graphs: Any = None,
    ) -> Units:
        from kumo.pytorch.units import resolve

        (batch,) = self._perturb(
            [(base, request, (), graphs)],
            batch_size=None,
            output_format="inspectable",
            provenance=True,
            seed=0,
        )
        contract = self.contract
        return resolve(
            units,
            contract.schema,
            contract.sample,
            request,
            base,
            batch.metadata["provenance"],
        )

    def _base(self, tables: Mapping[str, Sequence[Mapping[str, ServingValue]]]) -> Any:
        base = InMemorySampleBuilder(self.contract.schema, tables)
        base._event_cache = {}
        return base

    def _perturb(
        self,
        anchors: Sequence[
            tuple[InMemorySampleBuilder, SampleRequest, Sequence[Sequence[Edit]], Any]
        ],
        *,
        batch_size: int | None,
        output_format: str,
        provenance: bool,
        seed: int,
        units: Mapping[str, Any] | None = None,
    ) -> list[Batch]:
        if output_format not in {"inspectable", "model"}:
            raise ValueError("output_format must be 'inspectable' or 'model'")
        schema, sample = self.contract.schema, self.contract.sample
        if any(_has_units(edits) for _, _, edits, _ in anchors):
            from kumo.pytorch.units import expand, resolve

            assert units is not None
            # A unit stands for its row edits, per anchor, before any variant is built.
            anchors = [
                (
                    base,
                    request,
                    expand(edits, resolve(units, schema, sample, request, base)),
                    graphs,
                )
                if _has_units(edits)
                else (base, request, edits, graphs)
                for base, request, edits, graphs in anchors
            ]
        # Each anchor's graph sampler, or one shared in-memory one.
        memory = MemoryGraphs(schema) if sample.neighborhoods else None
        source = VariantSource(
            schema,
            sample,
            [
                PerturbedAnchor(
                    request,
                    base,
                    Variants(base, schema, sample, request),
                    ((), *edits),
                    memory if graphs is None else graphs,
                )
                for base, request, edits, graphs in anchors
            ],
        )
        requests = source.requests
        # Every sample is built and sampled before any edit report compares them.
        batches = list(
            request_batches(
                self._plan.with_source(source),
                requests,
                batch_size=len(requests) if batch_size is None else batch_size,
                epoch=0,
                seed=seed,
                shuffle=False,
                rank=0,
                world_size=1,
                drop_last=False,
                output_format=output_format,
                provenance=provenance,
            )
        )
        result = []
        for batch in batches:
            columns: dict[str, list[Any]] = {name: [] for name in _EDIT_COLUMNS}
            where = [source.locate(sample_id) for sample_id in batch.metadata["sample_ids"]]
            for sample, (sample_id, (anchor, variant)) in enumerate(
                zip(batch.metadata["sample_ids"], where, strict=True)
            ):
                for position, (applied, reason) in enumerate(source.report(sample_id)):
                    edit = anchors[anchor][2][variant - 1][position]
                    for name, value in (
                        ("sample", sample),
                        ("anchor", anchor),
                        ("variant", variant),
                        ("edit", position),
                        ("kind", getattr(edit, "kind", type(edit).__name__)),
                        ("table", edit.table),
                        ("applied", applied),
                        ("reason", reason),
                    ):
                        columns[name].append(value)
            report = pa.table(
                {name: pa.array(columns[name], dtype) for name, dtype in _EDIT_COLUMNS.items()}
            )
            metadata = {
                **batch.metadata,
                "anchors": [anchor for anchor, _ in where],
                "variants": [variant for _, variant in where],
                "edits": report,
            }
            result.append(dataclasses.replace(batch, metadata=metadata))
        return result

    def _tables(self, rows: ServingRows) -> dict[str, list[dict[str, ServingValue]]]:
        unknown = sorted(set(rows) - set(self._declared))
        if unknown:
            raise ValueError(
                f"rows supplied for {unknown}, which the artifact's schema does not declare"
                f"{_suggest(unknown[0], self._declared)}; {_SEE_SPEC}"
            )
        missing = [name for name in self.rows_spec.required_tables if name not in rows]
        if missing:
            raise ValueError(
                f"no rows supplied for required tables {missing}; pass an empty list when a "
                f"request has none; {_SEE_SPEC}"
            )
        return {
            name: self._table(name, rows[name]) if name in rows else [] for name in self._declared
        }

    def _table(
        self, name: str, supplied: Sequence[Mapping[str, ServingValue]] | pa.Table
    ) -> list[dict[str, ServingValue]]:
        declared = self._declared[name]
        if isinstance(supplied, pa.Table):
            self._check_columns(name, None, supplied.column_names)
            records = self._arrow_rows(name, supplied)
        elif isinstance(supplied, Sequence) and not isinstance(supplied, (str, bytes)):
            records = supplied
        else:
            raise TypeError(
                f"rows[{name!r}] must be a sequence of row mappings or a pyarrow.Table, "
                f"not {type(supplied).__name__}"
            )
        key = self._keys[name]
        seen: dict[ServingValue, int] = {}
        result: list[dict[str, ServingValue]] = []
        for index, row in enumerate(records):
            if not isinstance(row, Mapping):
                raise TypeError(f"rows[{name!r}][{index}] must be a mapping of column to value")
            if not isinstance(supplied, pa.Table):
                self._check_columns(name, index, row.keys())
            values: dict[str, ServingValue] = {}
            for column, dtype in declared.items():
                value = row.get(column)
                try:
                    values[column] = dtype.normalize(value)
                except ValueError:
                    raise ValueError(
                        f"rows[{name!r}][{index}][{column!r}]: {value!r} is not a valid "
                        f"{dtype_text(dtype)} value, the column's declared type; {_SEE_SPEC}"
                    ) from None
            if key is not None:
                identity = values[key]
                if identity is None:
                    raise ValueError(
                        f"rows[{name!r}][{index}] has a NULL primary key {key!r}; {_SEE_SPEC}"
                    )
                if identity in seen:
                    raise ValueError(
                        f"rows[{name!r}][{index}] repeats primary key {key}={identity!r} of "
                        f"rows[{name!r}][{seen[identity]}]; supply each row once; {_SEE_SPEC}"
                    )
                seen[identity] = index
            result.append(values)
        return result

    def _check_columns(self, name: str, index: int | None, columns: Iterable[str]) -> None:
        declared = self._declared[name]
        present = list(columns)
        where = f"rows[{name!r}]" if index is None else f"rows[{name!r}][{index}]"
        unknown = [column for column in present if column not in declared]
        if unknown:
            raise ValueError(
                f"{where} has column {unknown[0]!r}, which table {name!r} does not declare"
                f"{_suggest(unknown[0], declared)}; {_SEE_SPEC}"
            )
        table = self.rows_spec.tables[name]
        absent = [
            column
            for column, spec in table.columns.items()
            if spec.required and column not in present
        ]
        if absent:
            raise ValueError(
                f"{where} lacks required columns {absent}; pass None for a missing value; "
                f"{_SEE_SPEC}"
            )

    def _arrow_rows(self, name: str, table: pa.Table) -> list[dict[str, ServingValue]]:
        declared = self._declared[name]
        columns = {}
        for field in table.schema:
            dtype = declared[field.name]
            column = table.column(field.name)
            if pa.types.is_null(field.type):
                column = pa.nulls(len(column), dtype.to_arrow())
            elif not _same_type(_stored(field.type), dtype) and not _widens(
                _stored(field.type), dtype
            ):
                raise ValueError(
                    f"rows[{name!r}] column {field.name!r} is Arrow {field.type}, not "
                    f"the declared {dtype_text(dtype)}; {_SEE_SPEC}"
                )
            columns[field.name] = column
        return pa.table(columns).to_pylist() if columns else [{} for _ in range(len(table))]

    def _require_entities(
        self,
        tables: Mapping[str, list[dict[str, ServingValue]]],
        requests: Sequence[SampleRequest],
    ) -> None:
        sample = self.contract.sample
        present = {
            name: {row[self._keys[name]] for row in rows}
            for name, rows in tables.items()
            if self._keys[name] is not None
        }

        def require(table: str, entity_id: object, what: str) -> None:
            key = self._keys[table]
            dtype = self._declared[table][key]
            try:
                identity = dtype.normalize(entity_id)
            except ValueError:
                raise ValueError(
                    f"{what} {entity_id!r} is not a valid {dtype_text(dtype)} {table}.{key}"
                ) from None
            if identity not in present[table]:
                raise ValueError(
                    f"{what} {entity_id!r} has no row in rows[{table!r}] ({key} = "
                    f"{entity_id!r}); {_SEE_SPEC}"
                )

        for request in requests:
            require(
                sample.entity.table,
                request.entity_id,
                f"request {request.sample_id!r}: entity_id",
            )
            for group, candidates in request.candidates.items():
                spec = sample.candidate_sets.get(group)
                if spec is None:
                    continue
                for candidate in candidates:
                    require(
                        spec.entity.table,
                        candidate.entity_id,
                        f"request {request.sample_id!r}: candidate set {group!r} entity_id",
                    )


_EDIT_COLUMNS = {
    "sample": pa.int64(),
    "anchor": pa.int64(),
    "variant": pa.int64(),
    "edit": pa.int64(),
    "kind": pa.string(),
    "table": pa.string(),
    "applied": pa.bool_(),
    "reason": pa.string(),
}


def _checked(
    contract: DataLoaderSpec,
    anchors: Sequence[tuple[SampleRequest, Sequence[Sequence[Edit]]]],
    units: Mapping[str, Any] | None = None,
) -> list[tuple[tuple[Edit, ...], ...]]:
    """Each anchor's edit sets, checked; an error names the anchor when there are several."""

    if isinstance(anchors, (str, bytes)) or not isinstance(anchors, Sequence) or not anchors:
        raise ValueError("perturb needs at least one (request, variants) pair")
    result = []
    for index, item in enumerate(anchors):
        if (
            not isinstance(item, Sequence)
            or len(item) != 2
            or not isinstance(item[0], SampleRequest)
        ):
            raise TypeError(f"anchors[{index}] must be a (SampleRequest, variants) pair")
        try:
            result.append(check_edits(contract.schema, contract.sample, item[1], units))
        except (TypeError, ValueError) as error:
            if len(anchors) == 1:
                raise
            raise type(error)(f"anchors[{index}]: {error}") from None
    return result


def _has_units(variants: Sequence[Sequence[Edit]]) -> bool:
    return any(isinstance(edit, RemoveUnit) for edits in variants for edit in edits)


def _suggest(name: str, options: Iterable[str]) -> str:
    close = difflib.get_close_matches(name, list(options), n=1)
    return f" (did you mean {close[0]!r}?)" if close else ""


def _same_type(arrow_type: pa.DataType, dtype: DType) -> bool:
    try:
        return DType.from_arrow(arrow_type) == dtype
    except ValueError:
        return False


def _stored(arrow_type: pa.DataType) -> pa.DataType:
    return arrow_type.value_type if pa.types.is_dictionary(arrow_type) else arrow_type


def _widens(arrow_type: pa.DataType, dtype: DType) -> bool:
    """Values the row path accepts too: integers for integers and seconds, numbers for floats."""

    if dtype.integer or dtype.name == "timestamp":
        return pa.types.is_integer(arrow_type)
    if dtype.name in {"float32", "float64"}:
        return pa.types.is_integer(arrow_type) or pa.types.is_floating(arrow_type)
    return False
