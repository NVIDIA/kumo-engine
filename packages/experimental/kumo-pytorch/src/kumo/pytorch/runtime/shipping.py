# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a runtime ships to feeders, all of it data: engine, contract, anchors, fitted state.

Also the shippability checks that refuse code before anything launches, and the pure
open path producers and replicas use: a `Task` from (task recipe, index) with no ingest,
no fitting and no aggregate computation.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from kumo.pytorch.anchors import AnchorTable
from kumo.pytorch.artifact import FittedState
from kumo.pytorch.assembly import restore_fitted_state
from kumo.pytorch.contract.sample import SampleRequest
from kumo.pytorch.dataset import Dataset, InMemoryRows, Parquet, TableSource
from kumo.pytorch.engine import Engine, engine_from_name
from kumo.pytorch.spec import DataLoaderSpec, ValidationIssue, _known_types

JSONValue = str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]


def index_key(path: str) -> str:
    """A base index's store key: its build ID, the last component of its path (F5)."""
    return f"index-{path.rstrip('/').rsplit('/', 1)[-1]}"


@dataclass(frozen=True)
class EngineSpec:
    """An engine as data: its registry name and constructor keywords, or an index to open."""

    name: str
    config: Mapping[str, JSONValue]
    snapshot: str | None = None
    snapshot_id: str | None = None

    def at(self, index: str) -> EngineSpec:
        """The same engine, opening the index at ``index`` (a replica's or a producer's)."""
        config = {key: self.config[key] for key in ("num_threads", "random_seed") if key in self.config}
        return EngineSpec(self.name, config, snapshot=index, snapshot_id=self.snapshot_id)


@dataclass(frozen=True)
class ShippedState:
    """Fitted state as data: the written values, the fit record and identity."""

    values: Mapping[str, object]
    fit: Mapping[str, object]
    has_targets: bool
    input_fingerprint: str
    contract_fingerprint: str


@dataclass(frozen=True)
class TaskRecipe:
    """Everything a producer or replica needs to open the owner's task without refitting."""

    contract: DataLoaderSpec
    engine: EngineSpec
    anchors: AnchorTable | tuple[SampleRequest, ...]
    state: ShippedState
    inference: bool
    plan_inference: bool

    def relocated(self, paths: Mapping[str, str]) -> TaskRecipe:
        """This recipe with owner paths replaced by a replica's local copies."""
        engine = self.engine
        if engine.snapshot is not None and engine.snapshot in paths:
            engine = engine.at(paths[engine.snapshot])
        anchors = self.anchors
        if isinstance(anchors, AnchorTable):
            source = anchors.source
            if isinstance(source, Parquet) and source.path in paths:
                from dataclasses import replace

                anchors = replace(anchors, source=replace(source, path=paths[source.path]))
        from dataclasses import replace as _replace

        return _replace(self, engine=engine, anchors=anchors)


def engine_spec(engine: Engine) -> EngineSpec:
    """The engine as its registry name and constructor keywords, read back from the instance.

    An engine bound to an existing index ships as a reference to that index, so feeders
    open it instead of ingesting their own.
    """

    binding = getattr(engine, "_binding", None)
    if binding is not None:
        return EngineSpec(
            engine.name,
            {"num_threads": engine.num_threads, "random_seed": engine.random_seed},  # type: ignore[attr-defined]
            snapshot=str(Path(binding.artifact.path)),
        )
    remote_snapshot = getattr(engine, "_remote_snapshot", None)
    if remote_snapshot is not None:
        return EngineSpec(
            engine.name,
            {"num_threads": engine.num_threads, "random_seed": engine.random_seed},  # type: ignore[attr-defined]
            snapshot=remote_snapshot.index_path,
            snapshot_id=remote_snapshot.snapshot_id,
        )
    config: dict[str, JSONValue] = {}
    for name, parameter in inspect.signature(type(engine).__init__).parameters.items():
        if name == "self" or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if not hasattr(engine, name):
            raise TypeError(
                f"engine {engine.name!r} does not expose {name!r}, so it cannot be "
                "configured on a feeder"
            )
        value = getattr(engine, name)
        if isinstance(value, Path):
            value = str(value)
        if isinstance(value, tuple):
            value = list(value)
        if not isinstance(value, str | int | float | bool | list | type(None)):
            raise TypeError(f"engine option {name!r} is not plain data: {value!r}")
        config[name] = value
    return EngineSpec(engine.name, config)


def open_engine(spec: EngineSpec) -> Engine:
    if spec.snapshot is not None:
        from kumo.pytorch.engines.diskgraph import DiskGraphEngine

        return DiskGraphEngine.from_snapshot(
            SimpleNamespace(index_path=spec.snapshot, id=spec.snapshot_id),
            remote=False,
            **spec.config,  # type: ignore[arg-type]
        )
    return engine_from_name(spec.name, **spec.config)


def ship_dataset(dataset: Dataset | None) -> Mapping[str, Any] | None:
    return None if dataset is None else dataset.to_dict()


def open_dataset(tables: Mapping[str, Mapping[str, object]] | None) -> Dataset | None:
    if tables is None:
        return None
    return Dataset(
        {
            name: Parquet(path=str(source["path"]), columns=dict(source["columns"]))  # type: ignore[arg-type]
            for name, source in tables.items()
        }
    )


def _portable_col_stat_ref(entry: Any) -> Any:
    if not isinstance(entry, str):
        return entry
    marker = "/col_stats/"
    if marker in entry:
        return entry.rsplit(marker, 1)[1]
    return entry


def _portable_fit(fit: Mapping[str, Any]) -> dict[str, Any]:
    """Strip feeder-local absolute cache roots from informational FitRecord col_stats entries."""
    result: dict[str, Any] = {}
    for half, record in fit.items():
        if not isinstance(record, Mapping):
            result[half] = record
            continue
        copied = dict(record)
        stats = copied.get("statistics")
        if isinstance(stats, Mapping) and "col_stats" in stats:
            copied_stats = dict(stats)
            files = copied_stats["col_stats"]
            if isinstance(files, (list, tuple)):
                copied_stats["col_stats"] = [_portable_col_stat_ref(item) for item in files]
            copied["statistics"] = copied_stats
        result[half] = copied
    return result


def ship_state(state: FittedState) -> ShippedState:
    return ShippedState(
        values=state.to_dict(),
        fit=_portable_fit(state._fit),
        has_targets=state.has_targets,
        input_fingerprint=state.input_fingerprint,
        contract_fingerprint=state.contract_fingerprint,
    )


def restore_state(contract: DataLoaderSpec, shipped: ShippedState) -> FittedState:
    input_state, target_encoders, _, _ = restore_fitted_state(contract, shipped.values)
    return FittedState(
        input_fingerprint=shipped.input_fingerprint,
        contract_fingerprint=shipped.contract_fingerprint,
        _input_state=input_state,
        _target_encoders=target_encoders if shipped.has_targets else None,
        _serialized=shipped.values,
        _fit=shipped.fit,  # type: ignore[arg-type]
    )


def open_recipe(recipe: TaskRecipe) -> tuple[Any, Callable[[], None]]:
    """The pure open path: prepare on the index, materialize with the owner's state."""
    from kumo.pytorch.preparation import prepare
    from kumo.pytorch.runtime.runtime import Runtime

    engine = open_engine(recipe.engine)
    with Runtime.local():  # a producer is prepare under Runtime.local(), wherever it runs
        plan = prepare(recipe.contract, None, engine, inference=recipe.plan_inference)
    try:
        task = plan.materialize(
            recipe.anchors,
            fitted=restore_state(plan.contract, recipe.state),
            inference=recipe.inference,
        )
    except BaseException:
        plan.close()
        raise

    def close() -> None:
        task.close()
        plan.close()

    return task, close


# -- shippability: data, never code ------------------------------------------------------


def foreign_values(contract: DataLoaderSpec) -> list[ValidationIssue]:
    """Contract values that are code, not built-in declarations; a feeder cannot receive them."""

    known = set(_known_types().values())
    found: list[ValidationIssue] = []

    def visit(item: object, where: str) -> None:
        if isinstance(item, str | int | float | bool | type(None)):
            return
        if isinstance(item, Mapping):
            for key, child in item.items():
                visit(child, f"{where}.{key}")
        elif isinstance(item, tuple | list | frozenset | set):
            for index, child in enumerate(item):
                visit(child, f"{where}[{index}]")
        elif is_dataclass(item) and type(item) in known:
            for item_field in fields(item):
                visit(getattr(item, item_field.name), f"{where}.{item_field.name}")
        elif is_dataclass(item) or callable(item):
            found.append(
                ValidationIssue(
                    where.lstrip("."),
                    f"{type(item).__module__}.{type(item).__qualname__} is not a built-in "
                    "declaration, so it cannot be shipped to a feeder as data",
                    "use a built-in encoding, or run under Runtime.local()",
                    code="RUNTIME-CUSTOM-CODE",
                )
            )

    visit(contract, "")
    return found


def in_memory_sources(sources: Mapping[str, TableSource], path: str) -> list[ValidationIssue]:
    return [
        ValidationIssue(
            f"{path}.{name}" if name else path,
            "in-memory rows cannot be shipped to a feeder: they are the data, not a reference",
            "write the table as Parquet at a path the feeders can read",
            code="RUNTIME-IN-MEMORY",
        )
        for name, source in sources.items()
        if isinstance(source, InMemoryRows)
    ]
