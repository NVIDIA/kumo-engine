# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A materialized task: a prepared plan bound to its anchors and fitted state.

`prepare` produces a `Plan`: the contract, bound to a dataset through an engine,
with nothing that depends on which examples will be drawn. `Plan.materialize`
binds anchors and produces a `Task` — the unit that is iterated, served from,
and written as an artifact. It owns everything that depends on the anchors:
their canonical order, the state fitted on them, and, in an engine that
materializes eagerly, labels and anchor-to-graph edges.

A task carries its identity. Its fingerprints — contract, inputs, dataset,
anchors, fitted state, output schema — are what a later scheduler composing
several tasks, or a resume, checks against.
"""

from __future__ import annotations

import json
import weakref
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import replace as dataclass_replace
from typing import TYPE_CHECKING, Any, Literal

import torch

from kumo.pytorch.anchors import (
    ALL_ANCHORS,
    PADDING_KEY,
    AllAnchors,
    RequestAnchors,
    SplitSelection,
    describe_selection,
    padded_positions,
    split_selection,
)
from kumo.pytorch.artifact import Artifact, FitRecord, FittedState
from kumo.pytorch.assembly import PreparedBatchPlan, PreviewResult, _fingerprint, preview_plan
from kumo.pytorch.baselines import Background, draw_background
from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.contract.sample import SampleRequest
from kumo.pytorch.engine import AnchorTask
from kumo.pytorch.spec import DataLoaderSpec

if TYPE_CHECKING:
    from kumo.pytorch.interventions import Intervened
    from kumo.pytorch.units import Units

__all__ = ["Task", "TaskBatches"]


def _declared_keys(keys: Any, definition: Any) -> Any:
    """Provenance keys in the table's key type, undoing the string form mixed inputs use."""
    import pyarrow as pa

    keys = keys.combine_chunks() if isinstance(keys, pa.ChunkedArray) else keys
    if definition.primary_key is None:
        dtype = pa.int64()
    elif definition.columns.get(definition.primary_key) is None:
        return keys
    else:
        dtype = definition.columns[definition.primary_key].to_arrow()
    if keys.type == dtype:
        return keys
    if pa.types.is_string(keys.type) and (
        pa.types.is_binary(dtype) or pa.types.is_large_binary(dtype)
    ):
        return pa.array([bytes.fromhex(key) for key in keys.to_pylist()], type=dtype)
    return keys.cast(dtype)


class TaskBatches(Iterator[Batch]):
    """Batches from one pass over a task, resumable from a saved position.

    ``state_dict`` records how many batches have been consumed under this exact
    configuration; ``load_state_dict`` on a fresh iterator with the same
    configuration continues after them. Resuming replays the skipped batches
    rather than seeking, which is correct but slow for a long pass.
    """

    def __init__(
        self,
        produce: Callable[[], Iterator[Batch]],
        *,
        task_fingerprint: str,
        config: Mapping[str, Any],
    ) -> None:
        self._produce = produce
        self._task_fingerprint = task_fingerprint
        self._config = dict(config)
        self._iterator: Iterator[Batch] | None = None
        self._consumed = 0
        self._skip = 0

    def __iter__(self) -> TaskBatches:
        return self

    def __next__(self) -> Batch:
        if self._iterator is None:
            self._iterator = self._produce()
            for _ in range(self._skip):
                next(self._iterator)
        batch = next(self._iterator)
        self._consumed += 1
        return batch

    def state_dict(self) -> dict[str, Any]:
        """The resume position: the task fingerprint, batch configuration and batches consumed."""
        return {
            "version": 1,
            "task": self._task_fingerprint,
            "config": dict(self._config),
            "batches": self._consumed,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Continue after the batches ``state`` records, before iteration starts.

        :raises ValueError: when iteration has started, or the state belongs to
            another task, split, seed, epoch, rank or batch configuration.
        """
        if self._iterator is not None:
            raise ValueError("load_state_dict must be called before iteration starts")
        if state.get("version") != 1:
            raise ValueError(f"unsupported batch state version {state.get('version')!r}")
        if state.get("task") != self._task_fingerprint:
            raise ValueError("this state was saved for a different task")
        config = dict(state.get("config", {}))
        if self._config.get("requests") is not None:
            # The old explicit-request path accepted chunk_batches but never used it.
            config.pop("chunk_batches", None)
        if config != self._config:
            raise ValueError(
                "this state was saved under a different batch configuration "
                "(split, seed, epoch, shuffle, rank, world size or batch size)"
            )
        self._skip = self._consumed = int(state["batches"])


class Task:
    """Anchors bound to a plan: what is iterated, served from, and written out.

    Produced by `Plan.materialize`. Reads through the plan's open binding, so it
    is usable while that plan is open.
    Close the task explicitly or use it as a context manager to release resources
    promptly. Unclosed tasks are also cleaned up on collection or normal Python
    exit, and when their plan closes.

    Attributes: ``fitted_state`` (a `FittedState`), ``output_schema``, and
    ``fingerprints``, covering the contract, inputs, dataset, anchors, input
    state, target state, output schema and the task as a whole.
    """

    def __init__(
        self,
        *,
        contract: DataLoaderSpec,
        assembler: PreparedBatchPlan,
        anchors: AnchorTask,
        dataset_fingerprint: str,
        anchors_fingerprint: str,
        fit: Mapping[str, FitRecord | None],
        has_targets: bool = True,
    ) -> None:
        self.contract = contract
        self._assembler = assembler
        self._anchors = anchors
        serialized = assembler.fitted_state
        manifest = assembler.manifest
        self.fitted_state = FittedState(
            input_fingerprint=contract.input_fingerprint,
            contract_fingerprint=contract.fingerprint,
            _input_state=assembler._fitted_input_state(),
            _target_encoders=dict(assembler._target_encoders) if has_targets else None,
            _serialized=serialized,
            _fit=dict(fit),
        )
        self.output_schema: Mapping[str, Any] = {
            "inputs": {name: value["summary"] for name, value in manifest["inputs"].items()},
            "targets": {} if assembler.inference else dict(manifest["targets"]),
        }
        fingerprints = {
            "contract": contract.fingerprint,
            "inputs": contract.input_fingerprint,
            "dataset": dataset_fingerprint,
            "anchors": anchors_fingerprint,
            "input_state": _fingerprint(
                {key: value for key, value in serialized.items() if key != "targets"}
            ),
            "target_state": _fingerprint(serialized.get("targets", {})),
            "output_schema": _fingerprint(self.output_schema),
        }
        fingerprints["task"] = _fingerprint(fingerprints)
        self.fingerprints: Mapping[str, str] = fingerprints
        # Keep readers alive until cleanup, without retaining the Task itself.
        self._finalizer = weakref.finalize(self, anchors.close)

    @property
    def manifest(self) -> Mapping[str, Any]:
        """Summaries and fingerprints of the fitted state, as ``manifest.json`` records them."""
        return self._assembler.manifest

    @property
    def encoders(self) -> Mapping[str, Any]:
        """Named fitted transformations, before any final ID-space translation."""
        return self._assembler.encoders

    @property
    def spaces(self) -> Mapping[str, Any]:
        """Sealed final ID dictionaries, including their declared special roles."""
        return self._assembler.spaces

    def output(self, name: str) -> Any:
        """Inspect an input's field encoders and complete output conversions."""
        return self._assembler.output(name=name)

    def target(self, name: str) -> Any:
        """Inspect the fitted encodings of an independently encoded target."""
        return self._assembler.target(name=name)

    @property
    def inference(self) -> bool:
        """Whether batches are inference batches: no targets, inputs unmasked."""

        return self._assembler.inference

    def count(self, split: str | Collection[str | None] | AllAnchors | None = None) -> int:
        """Anchors in ``split``: a name, a set of names, or every anchor when omitted."""

        return self._anchors.count(_selection(split))

    def batches(
        self,
        *,
        split: str | Collection[str | None] | AllAnchors | None = None,
        batch_size: int | None = None,
        epoch: int = 0,
        seed: int = 0,
        shuffle: bool = False,
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool | None = None,
        chunk_batches: int = 8,
        retrieval_group_size: int = 1,
        model_adapter: Any = None,
        output_format: Literal["inspectable", "model", "columnar"] = "inspectable",
        deduplicate_edges: bool = False,
        provenance: bool = False,
    ) -> TaskBatches:
        """Emit batches over this task's materialized `AnchorTable`.

        ``split`` is a name, a set of names (``None`` in the set selects anchors
        with no split), or every anchor when omitted. Rows are read in chunks.
        For production loading and benchmarks, use DiskGraph with a Parquet
        `AnchorTable` and ``output_format="model"`` to select native model iteration
        for eligible contracts. Use `Task.request_batches` for Python requests,
        including requests originally supplied for fitting.

        ``retrieval_group_size`` optionally shares native sequence retrieval and
        encoding across that many existing minibatches; it never changes their
        composition or optimizer steps. Default one uses ordinary iteration.
        Graph sampling remains separate; rank padding and non-model outputs keep
        ordinary iteration. It is independent of fitted-state identity.

        Every rank gets the same number of anchors: a short rank is topped up by
        repeating one of its own anchors, and ``Batch.metadata["is_padding"]``
        marks those rows so a loss can exclude them. ``drop_last`` applies to
        the final batch of each rank's pass, not to every chunk.

        Native DiskGraph graph batches keep complete
        split-stage batches for refit: shuffle, rank partitioning, padding and
        ``drop_last`` apply separately to each selected split, without mixing
        partial tails. A split smaller than one batch may be dropped completely
        with ``drop_last=True``, independently of graph topology.
        An empty stage shard pads from
        an anchor the rank owns in another selected split; only a rank owning
        no selected anchors borrows marked padding from another rank.
        Relations-inspectable contracts using Python fallback (for example,
        those with targets) retain their existing scheduling instead.

        Order is a pure function of ``seed``, ``epoch``, ``shuffle``, ``rank``
        and ``world_size``; ranks are disjoint before padding. A token budget
        (`Batching.max_tokens`) with ``world_size > 1`` is refused.
        ``output_format="model"`` refuses raw types without a tensor
        representation before fetching a batch; ``"inspectable"`` keeps them
        as Arrow arrays. Both emit the same `Batch` structure.

        ``"columnar"`` emits `ColumnarGraph` inputs with Arrow feature tables
        and selected edge indexes, without tensor encoding. It requires
        materialized DiskGraph anchors, one graph input with explicit Raw
        fields and fixed sample counts. Both topologies support refit stages.
        Other sample values, targets, entity filters and availability checks
        are refused before iteration. Shuffle, sharding, padding, drop-last
        and resume retain their normal semantics. By default, selected edge pairs
        may repeat across native chunks. ``deduplicate_edges=True`` is available
        only for columnar output: it allocates edge arrays to retain the first
        occurrence of each pair per relation, preserving example isolation.

        ``provenance=True`` adds `Provenance` to ``Batch.metadata["provenance"]``:
        the source table, key and time of every event behind each event input.
        It leaves inputs and targets unchanged, and costs nothing when off. It
        is refused with columnar output and with ``retrieval_group_size > 1``.
        """

        if isinstance(self._anchors, RequestAnchors):
            raise ValueError(
                "batches() requires a materialized AnchorTable; "
                "pass Python requests to request_batches(requests)"
            )
        self._validate_batch_rank(rank, world_size)
        selection = _selection(split)
        if drop_last is None and self.inference:
            drop_last = False  # inference scores every anchor, whatever the training policy
        if not isinstance(retrieval_group_size, int) or retrieval_group_size < 1:
            raise ValueError("retrieval_group_size must be a positive integer")
        if retrieval_group_size > 1 and not callable(getattr(self._anchors, "batches", None)):
            raise ValueError("grouped retrieval requires native DiskGraph anchors")
        if model_adapter is not None and (
            output_format != "model"
            or not callable(getattr(model_adapter, "encode_input", None))
            or not callable(getattr(self._anchors, "batches", None))
        ):
            raise ValueError("model_adapter requires native model iteration and encode_input")
        if chunk_batches <= 0:
            raise ValueError("chunk_batches must be positive")
        config = {
            "split": describe_selection(selection),
            "requests": None,
            "batch_size": batch_size,
            "epoch": epoch,
            "seed": seed,
            "shuffle": shuffle,
            "rank": rank,
            "world_size": world_size,
            "drop_last": drop_last,
            "chunk_batches": chunk_batches,
            "output_format": output_format,
        }
        if retrieval_group_size > 1:
            config["retrieval_group_size"] = retrieval_group_size
        if model_adapter is not None:
            config["model_adapter"] = type(model_adapter).__qualname__
        if output_format not in {"inspectable", "model", "columnar"}:
            raise ValueError("output_format must be 'inspectable', 'model', or 'columnar'")
        if not isinstance(deduplicate_edges, bool):
            raise ValueError("deduplicate_edges must be a bool")
        if deduplicate_edges and output_format != "columnar":
            raise ValueError("deduplicate_edges requires columnar output")
        if not isinstance(provenance, bool):
            raise ValueError("provenance must be a bool")
        if provenance and output_format == "columnar":
            raise ValueError("provenance is not available for columnar output")
        if provenance and retrieval_group_size > 1:
            raise ValueError("provenance is not available with retrieval_group_size > 1")
        if provenance:
            config["provenance"] = True
        if output_format == "columnar":
            config["deduplicate_edges"] = deduplicate_edges
            validate = getattr(self._anchors, "validate_columnar", None)
            if not callable(validate):
                raise ValueError("columnar output requires materialized DiskGraph anchors")
            validate(self._assembler, selection)
        self._anchors.count(selection)  # an unknown split is refused now, not mid-iteration
        max_samples = (
            batch_size if batch_size is not None else self.contract.batch.batching.max_samples
        )
        if max_samples is None:
            raise ValueError(
                "reading materialized anchors requires a batch size: pass batch_size "
                "or set Batching.max_samples"
            )

        def produce() -> Iterator[Batch]:
            return self._anchor_batches(
                selection,
                chunk=max_samples * chunk_batches,
                retrieval_group_size=retrieval_group_size,
                model_adapter=model_adapter,
                batch_size=batch_size,
                epoch=epoch,
                seed=seed,
                shuffle=shuffle,
                rank=rank,
                world_size=world_size,
                drop_last=drop_last,
                output_format=output_format,
                deduplicate_edges=deduplicate_edges,
                provenance=provenance,
            )

        return TaskBatches(produce, task_fingerprint=self.fingerprints["task"], config=config)

    def request_batches(
        self,
        requests: Sequence[SampleRequest],
        *,
        batch_size: int | None = None,
        epoch: int = 0,
        seed: int = 0,
        shuffle: bool = False,
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool | None = None,
        output_format: Literal["inspectable", "model"] = "inspectable",
        provenance: bool = False,
    ) -> TaskBatches:
        """Batch explicitly supplied Python requests using this task's fitted state.

        Use this for debugging, tests, or small sets of requests supplied at
        runtime. Requests must be supplied on every call, including when they
        were used for fitting. Filter the sequence yourself to select a split.
        This path bypasses native AnchorTable iteration. For population loading
        and benchmarks, materialize a Parquet `AnchorTable` with DiskGraph and
        use `Task.batches` with ``output_format="model"``.

        Without shuffling or length bucketing, requests are visited in the order
        supplied (within each rank), subject to padding and ``drop_last``.
        ``provenance`` is as for `Task.batches`.
        """

        self._validate_batch_rank(rank, world_size)
        if output_format not in {"inspectable", "model"}:
            raise ValueError("output_format must be 'inspectable' or 'model' for request batches")
        if drop_last is None and self.inference:
            drop_last = False
        request_list = tuple(requests)
        config = {
            "split": None,
            "requests": _fingerprint(request_list),
            "batch_size": batch_size,
            "epoch": epoch,
            "seed": seed,
            "shuffle": shuffle,
            "rank": rank,
            "world_size": world_size,
            "drop_last": drop_last,
            "output_format": output_format,
        }
        if not isinstance(provenance, bool):
            raise ValueError("provenance must be a bool")
        if provenance:
            config["provenance"] = True

        def produce() -> Iterator[Batch]:
            return request_batches(
                self._assembler,
                request_list,
                batch_size=batch_size,
                epoch=epoch,
                seed=seed,
                shuffle=shuffle,
                rank=rank,
                world_size=world_size,
                drop_last=drop_last,
                output_format=output_format,
                provenance=provenance,
            )

        return TaskBatches(produce, task_fingerprint=self.fingerprints["task"], config=config)

    def _validate_batch_rank(self, rank: int, world_size: int) -> None:
        if world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError("rank must identify one member of a positive world size")
        if world_size > 1 and self.contract.batch.batching.max_tokens is not None:
            raise ValueError(
                "Batching.max_tokens with world_size > 1 is not supported yet: padding "
                "equalizes anchors per rank, but a token budget makes the number of "
                "batches depend on lengths, so ranks can take different numbers of steps "
                "and hang synchronous data-parallel training. Use max_samples only for "
                "distributed runs until batches are planned globally and assigned whole "
                "to ranks."
            )

    def _anchor_batches(
        self,
        selection: SplitSelection,
        *,
        chunk: int,
        batch_size: int | None,
        epoch: int,
        seed: int,
        shuffle: bool,
        rank: int,
        world_size: int,
        drop_last: bool | None,
        output_format: Literal["inspectable", "model", "columnar"] = "inspectable",
        deduplicate_edges: bool = False,
        retrieval_group_size: int = 1,
        model_adapter: Any = None,
        provenance: bool = False,
    ) -> Iterator[Batch]:
        anchors = self._anchors
        view = getattr(anchors, "iteration_anchors", None)
        if callable(view):
            anchors = view(selection, shuffle=shuffle)
        native = getattr(anchors, "batches", None)
        if callable(native):
            yield from native(
                self._assembler,
                selection,
                chunk=chunk,
                **(
                    {"retrieval_group_size": retrieval_group_size}
                    if retrieval_group_size > 1
                    else {}
                ),
                **({"model_adapter": model_adapter} if model_adapter is not None else {}),
                **({"provenance": True} if provenance else {}),
                batch_size=batch_size,
                epoch=epoch,
                seed=seed,
                shuffle=shuffle,
                rank=rank,
                world_size=world_size,
                drop_last=drop_last,
                output_format=output_format,
                **({"deduplicate_edges": deduplicate_edges} if output_format == "columnar" else {}),
            )
            return
        positions = padded_positions(
            anchors.order(
                selection,
                seed=seed,
                epoch=epoch,
                shuffle=shuffle,
                rank=rank,
                world_size=world_size,
            ),
            count=anchors.count(selection),
            world_size=world_size,
        )
        pending = _chunks(positions, chunk)
        current = next(pending, None)
        while current is not None:
            following = next(pending, None)
            requests = _mark_padding(
                anchors.fetch(selection, [position for position, _ in current]),
                [padding for _, padding in current],
            )
            for batch in self._assembler.batches(
                requests,
                batch_size=batch_size,
                epoch=epoch,
                seed=seed,
                drop_last=drop_last if following is None else False,
                output_format=output_format,
                provenance=provenance,
            ):
                yield _surface_padding(batch)
            current = following

    def source_rows(self, batch: Batch, *, sample: int) -> dict[str, Any]:
        """The stored source rows behind one sample of a ``provenance=True`` batch.

        Returns an Arrow table per source table with every declared column, one
        row for each event (excluded events too) and graph node that
        ``batch.metadata["provenance"]`` names for ``sample``, the index of the
        sample in the batch. Rows appear once each, in the order provenance
        first names them; tables follow the same order. Values are read as
        stored, not as of the sample's time, so a row the engine no longer
        holds is left out. Columns have the bound contract's types, so a
        timestamp whose type was inferred comes back in UTC. The task must
        still be open.
        """

        import pyarrow as pa
        import pyarrow.compute as pc

        provenance = batch.metadata.get("provenance")
        if provenance is None:
            raise ValueError("batch has no provenance; build it with provenance=True")
        if not 0 <= sample < batch.batch_size:
            raise ValueError(f"sample {sample} is outside a batch of {batch.batch_size}")
        source = self._assembler._source
        lookup = getattr(source, "source_rows", None)
        if not callable(lookup):
            raise ValueError(f"{type(source).__name__} cannot look up source rows")
        definitions = {table.name: table for table in self.contract.schema.tables}
        named: dict[str, list[Any]] = {}
        sources = [*provenance.events.values()]
        sources += [
            rows.append_column("table", pa.repeat(pa.scalar(table, pa.string()), len(rows)))
            for tables in provenance.nodes.values()
            for table, rows in tables.items()
        ]
        for rows in sources:
            rows = rows.filter(pc.equal(rows["sample"], sample))
            for table in pc.unique(rows["table"].drop_null()).to_pylist():
                keys = rows.filter(pc.equal(rows["table"], table))["key"].drop_null()
                named.setdefault(table, []).append(_declared_keys(keys, definitions[table]))
        result = {}
        for table, parts in named.items():
            keys = pa.concat_arrays(parts)
            result[table] = lookup(table, pc.unique(keys))
        return result

    def perturb(
        self,
        request: SampleRequest,
        variants: Sequence[Sequence[Any]],
        *,
        batch_size: int | None = None,
        output_format: Literal["inspectable", "model"] = "inspectable",
        provenance: bool = False,
        seed: int = 0,
        units: Mapping[str, Any] | None = None,
    ) -> list[Batch]:
        """Inference batches of ``request`` unedited, then once per edit set in ``variants``.

        Reads the rows the request's anchor may read once, through this
        task's engine, and builds every variant from them as
        `ServingAssembler.perturb` does: sample 0 is unedited and sample ``k``
        applies ``variants[k - 1]``. The rows fetched are those the sample's
        relation paths reach, up to the as-of time and without the contract's
        window starts, row limits or filters, so an edit can let the next row
        fill a limit or move an older row into a window. Rows the edits name,
        and the row an edited relation column of the request's row points
        at, are read too. Rows after the as-of time are read only where a
        uniform graph hop reaches them. A keyless table's rows are addressed
        by the row ID provenance reports. Relation paths of more than one
        relation are not supported yet.

        Graph neighborhoods are walked once without fanout limits, from the
        anchor and from rows an edit's relation column points at, and each
        variant is sampled as this task's engine samples it: recent hops keep
        the newest neighbors left after the edit, and uniform hops draw with
        the request's own sample ID and ``seed``, so variants differ only by
        their edits. On DiskGraph, whose uniform draws and order among equal
        times depend on its index, two cases are refused (see the limitations
        page): a uniform hop with more neighbors than its fanout after an edit
        that inserts, deletes or relinks a graph row or changes its time, and
        keeping a neighbor whose equally timed neighbors include a row an edit
        inserted, relinked or moved. Candidate sets are not supported yet.
        ``output_format="model"`` is the fast path for many variants. See
        `ServingAssembler.perturb` for ``output_format``, ``units`` and the
        ``anchors``, ``variants`` and ``edits`` metadata.
        """

        return self.perturb_many(
            [(request, variants)],
            batch_size=batch_size,
            output_format=output_format,
            provenance=provenance,
            seed=seed,
            units=units,
        )

    def perturb_many(
        self,
        anchors: Sequence[tuple[SampleRequest, Sequence[Sequence[Any]]]],
        *,
        batch_size: int | None = None,
        output_format: Literal["inspectable", "model"] = "inspectable",
        provenance: bool = False,
        seed: int = 0,
        units: Mapping[str, Any] | None = None,
    ) -> list[Batch]:
        """`perturb` for several anchors, each ``(request, variants)``, in one call.

        Every edit set is checked first; then each anchor's rows are read once.
        Samples run anchor by anchor, as `ServingAssembler.perturb_many` lays
        them out.
        """

        from kumo.pytorch.serving import _checked
        from kumo.pytorch.units import checked_units

        server = self._server()
        units = checked_units(server.contract, units)
        checked = _checked(server.contract, anchors, units)
        built = []
        for (request, _), edits in zip(anchors, checked, strict=True):
            base, graphs = self._anchor_rows(server, request, edits)
            built.append((base, request, edits, graphs))
        return server._perturb(
            built,
            batch_size=batch_size,
            output_format=output_format,
            provenance=provenance,
            seed=seed,
            units=units,
        )

    def background(
        self,
        size: int = 100,
        *,
        seed: int = 0,
        split: str | Collection[str | None] | AllAnchors | None = None,
    ) -> Background:
        """A `Background`: ``size`` anchors of ``split`` drawn without replacement with ``seed``.

        ``split`` defaults to the split the inputs were fitted on. The same task
        and seed give the same anchors in any process; store them with
        `Artifact.with_background`. The background's ``cutoff`` is the latest
        as-of time in ``split``.
        """

        return draw_background(self, size, seed, split)

    def units(self, request: SampleRequest, *, units: Mapping[str, Any] | None = None) -> Units:
        """The explanation units of ``request``, as `Units`.

        Reads the request's rows as `perturb` does, and groups them by
        ``units``: the contract's `Unit` declarations unless given, or
        `default_units` when it declares none. Each `UnitInstance` lists its
        source keys, which reach an event input and which an input truncated,
        and the edits that remove it.
        """

        from kumo.pytorch.units import checked_units

        server = self._server()
        units = checked_units(server.contract, units)
        base, graphs = self._anchor_rows(server, request, ())
        return server._units(base, request, units, graphs)

    def _server(self) -> Any:
        from kumo.pytorch.serving import ServingAssembler

        server = self.__dict__.get("_serving")
        if server is None:
            server = self.__dict__["_serving"] = ServingAssembler(self.to_artifact())
        return server

    def _anchor_rows(self, server: Any, request: SampleRequest, edits: Any) -> tuple[Any, Any]:
        """A sample builder over the rows ``request``'s variants may read, and its graphs."""

        from kumo.pytorch.edit_graphs import NativeGraphs, is_native
        from kumo.pytorch.edits import fetch_rows
        from kumo.pytorch.engines.in_memory.samples import _Row

        contract = server.contract
        source = self._assembler._source
        fetched, layout = fetch_rows(source, contract.schema, contract.sample, request, edits)
        graphs = None
        if layout is not None:
            graphs = NativeGraphs.for_anchor(
                source, contract.schema, contract.sample, request, layout
            )
        rows = {table.name: [] for table in contract.schema.tables}
        rows.update({name: table for name, (table, _ids) in fetched.items()})
        tables = server._tables(rows)
        server._require_entities(tables, [request])
        base = server._base(tables)
        base._native_reductions = is_native(source)
        for name, (_table, ids) in fetched.items():
            # Keyless rows are addressed by their provenance row ID.
            if ids is not None:
                base._tables[name] = tuple(
                    _Row(name, row.values, ids[row.ordinal]) for row in base._tables[name]
                )
        if graphs is not None:
            graphs.bind(base)
        return base, graphs

    def intervene(
        self,
        interventions: Sequence[Any],
        *,
        split: str | Collection[str | None] | AllAnchors | None = None,
        seed: int = 0,
        mode: Literal["view", "rewrite"] = "view",
        dataset: Any = None,
    ) -> Intervened:
        """Inference batches of ``split`` over source data changed by ``interventions``.

        Applies `Permute`, `Override`, `DropTable` and `DropRelation`, in order,
        to every row of the tables they name, and returns an `Intervened` whose
        ``batches`` equal those of an inference task prepared on a physically
        rewritten copy of the data, with this task's fitted state. Permutations
        are seeded by ``seed`` and recorded; a permuted value comes from a row
        dated at or before the as-of time of every anchor of ``split`` that can
        see the row receiving it, on every clock the sample reads the table by.

        ``mode="view"`` rewrites nothing on disk: each chunk of anchors reads
        its rows through this task's engine and is rebuilt with the changed
        tables swapped in, as `perturb` does. It refuses graph neighborhoods,
        candidate sets, relation keys and window time columns.
        ``mode="rewrite"`` writes the changed tables and prepares a fresh plan
        on the same kind of engine, which handles everything at the cost of an
        ingest; `Intervened.close` removes it. The changed tables are read from
        the plan's dataset, or ``dataset`` for a task prepared on an existing
        index.
        """

        from kumo.pytorch.interventions import intervene

        return intervene(self, interventions, split=split, seed=seed, mode=mode, dataset=dataset)

    def preview(self, requests: Sequence[SampleRequest], *, seed: int = 0) -> PreviewResult:
        """Raw samples and one encoded batch for up to eight requests."""

        if not requests:
            raise ValueError("preview requires at least one explicit request")
        if len(requests) > 8:
            raise ValueError("preview is limited to 8 requests; provide a smaller selection")
        return preview_plan(self._assembler, requests, seed=seed)

    def bound_contract(self) -> DataLoaderSpec:
        """This contract with every fitted value pinned into the declarations."""

        return self._assembler.bound_contract()

    def to_artifact(self) -> Artifact:
        """This task's contract, fitted state and identity, reading and writing nothing.

        Equal to what `Artifact.load` reads back after `Artifact.save` writes it.
        Refused for an inference task given only ``state.inputs``: an artifact holds
        complete fitted state.
        """

        if not self.fitted_state.has_targets:
            raise ValueError(
                "this inference task holds only the input half of its fitted state, and an "
                "artifact holds the complete state; save the training task's artifact, or "
                "reuse Artifact.load(directory) of the one it was trained with"
            )
        return Artifact(
            contract=self.contract,
            bound_contract=self.bound_contract(),
            fitted_state=self.fitted_state,
            fingerprints=dict(self.fingerprints),
            output_schema=json.loads(json.dumps(self.output_schema)),
            manifest=json.loads(json.dumps(self.manifest)),
        )

    def close(self) -> None:
        """Release the materialized anchors. The plan's binding stays open."""

        self._finalizer()

    def __enter__(self) -> Task:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()


def request_batches(
    assembler: PreparedBatchPlan,
    requests: Sequence[SampleRequest],
    *,
    batch_size: int | None,
    epoch: int,
    seed: int,
    shuffle: bool,
    rank: int,
    world_size: int,
    drop_last: bool | None,
    output_format: Literal["inspectable", "model"] = "inspectable",
    provenance: bool = False,
) -> Iterator[Batch]:
    """Batches over requests built in code, through ``assembler``'s fitted state."""

    if not requests:
        return
    anchors = RequestAnchors(requests)
    chosen = list(
        padded_positions(
            anchors.order(
                ALL_ANCHORS,
                seed=seed,
                epoch=epoch,
                shuffle=shuffle,
                rank=rank,
                world_size=world_size,
            ),
            count=anchors.count(ALL_ANCHORS),
            world_size=world_size,
        )
    )
    ordered = _mark_padding(
        anchors.fetch(ALL_ANCHORS, [position for position, _ in chosen]),
        [padding for _, padding in chosen],
    )
    for batch in assembler.batches(
        ordered,
        batch_size=batch_size,
        epoch=epoch,
        seed=seed,
        drop_last=drop_last,
        output_format=output_format,
        provenance=provenance,
    ):
        yield _surface_padding(batch)


def _selection(split: str | Collection[str | None] | AllAnchors | None) -> SplitSelection:
    selection = split_selection(split)
    return ALL_ANCHORS if selection is None else selection


def _chunks(positions: Iterator[tuple[int, bool]], size: int) -> Iterator[list[tuple[int, bool]]]:
    pending: list[tuple[int, bool]] = []
    for item in positions:
        pending.append(item)
        if len(pending) == size:
            yield pending
            pending = []
    if pending:
        yield pending


def _mark_padding(
    requests: Sequence[SampleRequest], padding: Sequence[bool]
) -> list[SampleRequest]:
    """Mark padding rows, giving each its own sample ID.

    A padding row repeats an anchor its rank already has, and sample IDs must be
    unique within an assembler call. Start with ``<id>#padding<k>`` and advance
    the suffix past caller IDs and earlier padding IDs in this request chunk.
    """

    ids = _padding_sample_ids([request.sample_id for request in requests], padding)
    return [
        dataclass_replace(
            request, sample_id=sample_id, metadata={**request.metadata, PADDING_KEY: True}
        )
        if is_padding
        else request
        for request, is_padding, sample_id in zip(requests, padding, ids, strict=True)
    ]


def _padding_sample_ids(sample_ids, padding):
    """Share collision-safe padding identities between row and columnar batches."""
    used_ids = set(sample_ids)
    result = []
    for index, (original, is_padding) in enumerate(zip(sample_ids, padding, strict=True)):
        sample_id = original
        if is_padding:
            suffix = index
            sample_id = f"{original}#padding{suffix}"
            while sample_id in used_ids:
                suffix += 1
                sample_id = f"{original}#padding{suffix}"
            used_ids.add(sample_id)
        result.append(sample_id)
    return tuple(result)


def _surface_padding(batch: Batch) -> Batch:
    """Move the internal marker to ``metadata["is_padding"]``, one flag per row."""

    request_metadata = batch.metadata.get("request_metadata", ())
    flags = [bool(entry.get(PADDING_KEY, False)) for entry in request_metadata]
    metadata = dict(batch.metadata)
    metadata["request_metadata"] = tuple(
        {key: value for key, value in entry.items() if key != PADDING_KEY}
        for entry in request_metadata
    )
    metadata["is_padding"] = torch.tensor(flags, dtype=torch.bool)
    return dataclass_replace(batch, metadata=metadata)
