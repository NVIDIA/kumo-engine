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

import itertools
import json
import weakref
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import replace as dataclass_replace
from typing import Any, Literal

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
from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.contract.sample import SampleRequest
from kumo.pytorch.dealing import ChunkBuilder, DealIterator, DealState, deal, local_share
from kumo.pytorch.engine import AnchorTask, HostedBatches
from kumo.pytorch.spec import DataLoaderSpec

__all__ = ["Task", "TaskBatches"]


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
        seek: Callable[[int], Iterator[Batch]] | None = None,
        stride: Callable[[int, int], Iterator[Batch]] | None = None,
        deal: Callable[[DealState | None], DealIterator] | None = None,
    ) -> None:
        self._produce = produce
        self._seek = seek
        self._stride = stride
        self._deal = deal
        self._deal_state: DealState | None = None
        self._task_fingerprint = task_fingerprint
        self._config = dict(config)
        self._iterator: Iterator[Batch] | None = None
        self._consumed = 0
        self._skip = 0

    def __iter__(self) -> TaskBatches:
        return self

    def __next__(self) -> Batch:
        if self._iterator is None and self._deal is not None:
            self._iterator = self._deal(self._deal_state)
            if self._deal_state is None:
                # a count-only state (saved by a replaying pass): replay the dealt pass
                for _ in range(self._skip):
                    next(self._iterator)
            self._skip = 0
        if self._iterator is None and self._seek is not None:
            self._iterator = self._seek(self._skip)
        if self._iterator is None:
            self._iterator = self._produce()
            for _ in range(self._skip):
                next(self._iterator)
        batch = next(self._iterator)
        self._consumed += 1
        return batch

    def _strided(self, first: int, step: int) -> Iterator[Batch]:
        """Batches ``first``, ``first + step``, ... of this pass, building only those if it can."""
        if first < 0 or step <= 0:
            raise ValueError("first must be non-negative and step positive")
        if self._stride is not None and step > 1:
            return self._stride(first, step)
        # one stripe is the whole pass: keep the engine's own (native) path
        return itertools.islice(self._produce(), first, None, step)

    def state_dict(self) -> dict[str, Any]:
        """The resume position: the task fingerprint, batch configuration and batches consumed.

        A length-capped pass (global dealing) also records ``dealing``: the chunk the
        rank is in, that chunk's first global batch, and the rank's batches taken from it.
        """
        state: dict[str, Any] = {
            "version": 1,
            "task": self._task_fingerprint,
            "config": dict(self._config),
            "batches": self._consumed,
        }
        if self._deal is not None:
            position = (
                self._iterator.state()  # type: ignore[union-attr]
                if self._iterator is not None
                else self._deal_state or DealState()
            )
            state["dealing"] = position.to_dict()
        return state

    def close(self) -> None:
        """Stop this pass now: streams and prefetch behind it are released."""
        close = getattr(self._iterator, "close", None)
        if close is not None:
            close()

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
        if "dealing" in state:
            self._deal_state = DealState(**state["dealing"])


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
        hosted: HostedBatches | None = None,
    ) -> None:
        self.contract = contract
        self._hosted = hosted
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
        and ``world_size``; ranks are disjoint before padding. Length-capped batching
        (`Batching.max_tokens` or ``bucket_by_length``) is dealt globally instead: the
        epoch's order is cut into chunks of ``batch_size * chunk_batches`` anchors that
        pack on their own, global batch ``g`` goes to rank ``g mod world_size``, and a
        rank one batch short takes one padding batch (`kumo.pytorch.dealing`).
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
        """

        if isinstance(self._anchors, RequestAnchors):
            raise ValueError(
                "batches() requires a materialized AnchorTable; "
                "pass Python requests to request_batches(requests)"
            )
        policy = self.contract.batch.batching
        # Length-capped passes are dealt globally across ranks, and on remote producers at
        # any world size; one local rank keeps DiskGraph's native single-pass planning,
        # which yields the same sequence.
        dealt = (
            (policy.max_tokens is not None or policy.bucket_by_length)
            and output_format != "columnar"
            and (world_size > 1 or self._hosted is not None)
        )
        self._validate_batch_rank(rank, world_size, dealt=dealt)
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

        if self._hosted is not None:
            if output_format == "columnar":
                raise ValueError("columnar output is not available on a hosted task")
            hosted = self._hosted
            arguments: dict[str, object] = {
                "split": split,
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
            if dealt:
                return TaskBatches(
                    _never,
                    task_fingerprint=self.fingerprints["task"],
                    config=config,
                    deal=lambda state: hosted.host_deal(
                        arguments, chunk_anchors=max_samples * chunk_batches, start=state
                    ),
                )
            return TaskBatches(
                lambda: hosted.host_batches(arguments, 0),
                task_fingerprint=self.fingerprints["task"],
                config=config,
                seek=lambda start: hosted.host_batches(arguments, start),
            )
        if dealt:

            def dealt_pass(state: DealState | None) -> DealIterator:
                builder = self._chunk_builder(
                    selection,
                    chunk_anchors=max_samples * chunk_batches,
                    batch_size=batch_size,
                    epoch=epoch,
                    seed=seed,
                    shuffle=shuffle,
                    drop_last=drop_last,
                    output_format=output_format,  # type: ignore[arg-type]
                )
                return deal(
                    builder.chunks,
                    rank=rank,
                    world_size=world_size,
                    share=local_share(builder, rank=rank, world_size=world_size),
                    padding=builder.padding,
                    start=state,
                )

            return TaskBatches(
                _never, task_fingerprint=self.fingerprints["task"], config=config, deal=dealt_pass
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
            )

        policy = self.contract.batch.batching
        strided: Callable[[int, int], Iterator[Batch]] | None = None
        if (
            policy.max_tokens is None
            and not policy.bucket_by_length
            and output_format != "columnar"
        ):

            def stride(first: int, step: int) -> Iterator[Batch]:
                return self._strided_anchor_batches(
                    selection,
                    max_samples=max_samples,
                    chunk_batches=chunk_batches,
                    first=first,
                    step=step,
                    batch_size=batch_size,
                    epoch=epoch,
                    seed=seed,
                    shuffle=shuffle,
                    rank=rank,
                    world_size=world_size,
                    drop_last=drop_last,
                    output_format=output_format,  # type: ignore[arg-type]
                )

            strided = stride
        return TaskBatches(
            produce, task_fingerprint=self.fingerprints["task"], config=config, stride=strided
        )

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
            )

        return TaskBatches(produce, task_fingerprint=self.fingerprints["task"], config=config)

    def _validate_batch_rank(self, rank: int, world_size: int, *, dealt: bool = False) -> None:
        if world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError("rank must identify one member of a positive world size")
        if world_size > 1 and self.contract.batch.batching.max_tokens is not None and not dealt:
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
            ):
                yield _surface_padding(batch)
            current = following

    def _chunk_builder(
        self,
        selection: SplitSelection,
        *,
        chunk_anchors: int,
        batch_size: int | None,
        epoch: int,
        seed: int,
        shuffle: bool,
        drop_last: bool | None,
        output_format: Literal["inspectable", "model"],
    ) -> ChunkBuilder:
        """The chunks of one length-capped pass, in the order every rank shares."""
        return ChunkBuilder(
            self,
            selection,
            chunk_anchors=chunk_anchors,
            batch_size=batch_size,
            epoch=epoch,
            seed=seed,
            shuffle=shuffle,
            drop_last=drop_last,
            output_format=output_format,
        )

    def _strided_anchor_batches(
        self,
        selection: SplitSelection,
        *,
        max_samples: int,
        chunk_batches: int,
        first: int,
        step: int,
        batch_size: int | None,
        epoch: int,
        seed: int,
        shuffle: bool,
        rank: int,
        world_size: int,
        drop_last: bool | None,
        output_format: Literal["inspectable", "model"],
    ) -> Iterator[Batch]:
        """Batches ``first``, ``first + step``, ... of `_anchor_batches`, building only those.

        Valid when every batch but a rank's last holds exactly ``max_samples`` anchors, so
        batch ``i`` is positions ``[i * max_samples, (i + 1) * max_samples)`` of the rank's pass.
        """
        # Read the whole order now: no native iterator stays open between yields, while
        # other passes over this task run (a producer serves several streams).
        positions = iter(
            list(
                padded_positions(
                    self._anchors.order(
                        selection,
                        seed=seed,
                        epoch=epoch,
                        shuffle=shuffle,
                        rank=rank,
                        world_size=world_size,
                    ),
                    count=self._anchors.count(selection),
                    world_size=world_size,
                )
            )
        )
        drop = self.contract.batch.batching.drop_last if drop_last is None else drop_last
        base = 0
        for chunk in _chunks(positions, max_samples * chunk_batches):
            count = -(-len(chunk) // max_samples)
            wanted = [
                local
                for local in range(count)
                if base + local >= first and (base + local - first) % step == 0
            ]
            base += count
            spans = [
                (local * max_samples, min((local + 1) * max_samples, len(chunk)))
                for local in wanted
            ]
            spans = [
                (start, stop) for start, stop in spans if not (drop and stop - start < max_samples)
            ]
            if not spans:
                continue
            if any(padding for _, padding in chunk) and callable(
                getattr(self._anchors, "batches", None)
            ):
                # native anchor batches number padding IDs within the final batch
                groups = [
                    list(
                        _mark_padding(
                            self._anchors.fetch(
                                selection, [position for position, _ in chunk[start:stop]]
                            ),
                            [padding for _, padding in chunk[start:stop]],
                        )
                    )
                    for start, stop in spans
                ]
            elif any(padding for _, padding in chunk):
                # padding IDs are numbered within the whole chunk, as _anchor_batches marks them
                marked = _mark_padding(
                    self._anchors.fetch(selection, [position for position, _ in chunk]),
                    [padding for _, padding in chunk],
                )
                groups = [list(marked[start:stop]) for start, stop in spans]
            else:
                fetched = list(
                    self._anchors.fetch(
                        selection,
                        [position for start, stop in spans for position, _ in chunk[start:stop]],
                    )
                )
                offsets = list(
                    itertools.accumulate((stop - start for start, stop in spans), initial=0)
                )
                groups = [fetched[start:stop] for start, stop in itertools.pairwise(offsets)]
            for group in groups:
                for batch in self._assembler.batches(
                    group,
                    batch_size=batch_size,
                    epoch=epoch,
                    seed=seed,
                    drop_last=False,
                    output_format=output_format,
                ):
                    yield _surface_padding(batch)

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


def _never() -> Iterator[Batch]:
    raise AssertionError("a dealt pass is produced by its deal iterator")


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
            request,
            sample_id=sample_id,
            metadata={**request.metadata, PADDING_KEY: request.sample_id},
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
    flags = [PADDING_KEY in entry for entry in request_metadata]
    metadata = dict(batch.metadata)
    metadata["request_metadata"] = tuple(
        {key: value for key, value in entry.items() if key != PADDING_KEY}
        for entry in request_metadata
    )
    metadata["is_padding"] = torch.tensor(flags, dtype=torch.bool)
    return dataclass_replace(batch, metadata=metadata)
