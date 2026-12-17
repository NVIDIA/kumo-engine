# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map per-element attributions on batch inputs back to source rows through provenance."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.explain.adapter import Path, leaf

_COLUMNS = (
    "name",
    "index",
    "sample",
    "kind",
    "input",
    "field",
    "component",
    "table",
    "key",
    "column",
    "operation",
    "time",
    "valid",
)


def _sample_of(node: Mapping[str, Any], index: np.ndarray) -> np.ndarray:
    """Each element's sample from its input's layout, for elements no event names."""

    first = index[:, 0] if index.shape[1] else np.zeros(len(index), np.int64)
    if "owner" in node:  # nested: elements belong to events, events to samples
        if "field_offsets" in node:
            first = np.searchsorted(node["field_offsets"].numpy(), first, side="right") - 1
        return node["owner"].numpy()[first]
    if "offsets" in node and index.shape[1] == 1:
        return np.searchsorted(node["offsets"].numpy(), first, side="right") - 1
    return first.astype(np.int64)


def _path(path: Path | str) -> Path:
    return tuple(path.split(".")) if isinstance(path, str) else tuple(path)


def _events(provenance: Any, name: str) -> tuple[dict[int, dict], dict[tuple[int, int], dict]]:
    table = provenance.events.get(name)
    if table is None:
        return {}, {}
    records = [r for r in table.to_pylist() if not r["excluded"]]
    return {r["row"]: r for r in records}, {(r["sample"], r["position"]): r for r in records}


def _locate(batch: Batch, provenance: Any, name: str, path: Path) -> dict[str, list[Any]]:
    """One record per element of the input at ``path``, in row-major order."""

    tensor = leaf(batch, path)
    shape = tuple(tensor.shape)
    count = int(np.prod(shape, dtype=np.int64))
    index = np.indices(shape).reshape(len(shape), -1).T if shape else np.zeros((1, 0), np.int64)
    node = batch.inputs[path[0]]
    batch_size = batch.batch_size
    out: dict[str, list[Any]] = {column: [None] * count for column in _COLUMNS}
    out["name"] = [name] * count
    out["index"] = index.tolist()
    out["input"] = [path[0]] * count
    by_row, by_position = _events(provenance, path[0])
    entity_ids = list(batch.metadata.get("entity_ids", ()))

    def event(i: int, record: dict | None) -> None:
        if record is not None:
            out["sample"][i] = record["sample"]
            out["component"][i] = record["component"]
            out["table"][i] = record["table"]
            out["key"][i] = record["key"]
            out["time"][i] = record["time"]

    def valid(mask: Any) -> None:
        if isinstance(mask, torch.Tensor) and tuple(mask.shape) == shape:
            out["valid"] = mask.reshape(-1).bool().tolist()

    if not isinstance(node, Mapping):
        return out
    rows = node.get("source_event_indices")
    if len(path) == 2 and "value_ids" in node and rows is not None:
        # A token input over events: each token names its event row and field.
        rows = rows.reshape(-1).tolist()
        tokens = provenance.tokens.get(path[0])
        slots = tokens.field_slots.reshape(-1).tolist() if tokens is not None else None
        layout = _sample_of(node, index)
        for i in range(count):
            out["kind"][i] = "event"
            out["sample"][i] = int(layout[i])
            event(i, by_row.get(rows[i]) if rows[i] >= 0 else None)
            if slots is not None and slots[i] >= 0 and tuple(tokens.field_slots.shape) == shape:
                out["field"][i] = tokens.fields[slots[i]]
                if out["component"][i] is not None:
                    out["column"][i] = tokens.columns[slots[i]].get(out["component"][i])
        valid(node.get("valid"))
    elif len(path) == 2 and "value_ids" in node:
        # A token input over the sample's entity: per-token fields are not recorded.
        layout = _sample_of(node, index)
        for i in range(count):
            sample = int(layout[i])
            out["kind"][i], out["sample"][i] = "entity", sample
            out["key"][i] = entity_ids[sample] if sample < len(entity_ids) else None
        valid(node.get("valid"))
    elif len(path) == 3 and path[2] == "values" and path[0] in provenance.events:
        # One column of an event input, padded [samples, events] or packed with offsets.
        if len(shape) == 2 and shape[0] == batch_size:
            samples, positions = index[:, 0], index[:, 1]
        else:
            samples = _sample_of(node, index)
            starts = node["offsets"].numpy()[samples] if "offsets" in node else 0
            positions = index[:, 0] - starts
        for i in range(count):
            out["kind"][i], out["field"][i] = "event", path[1]
            out["sample"][i] = int(samples[i])
            event(i, by_position.get((int(samples[i]), int(positions[i]))))
        valid(node[path[1]].get("valid"))
    elif (
        len(path) == 3
        and path[2] == "values"
        and path[1] in provenance.values
        and shape[:1] == (batch_size,)
    ):
        # One entity value: provenance describes the query that defines it.
        records = {r["sample"]: r for r in provenance.values[path[1]].to_pylist()}
        for i in range(count):
            sample = int(index[i, 0])
            record = records.get(sample, {})
            out["kind"][i], out["field"][i], out["sample"][i] = "entity", path[1], sample
            out["table"][i] = record.get("table")
            out["key"][i] = record.get("key")
            out["column"][i] = record.get("column")
            out["operation"][i] = record.get("operation") or record.get("kind")
        valid(node[path[1]].get("valid"))
    elif shape[:1] == (batch_size,):
        out["sample"] = index[:, 0].tolist()
    return out


def _keys(values: list[Any]) -> Any:
    import pyarrow as pa

    try:
        return pa.array(values)
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        return pa.array(
            [None if v is None else v.hex() if isinstance(v, bytes) else str(v) for v in values],
            pa.string(),
        )


def positions(batch: Batch, paths: Mapping[str, Path | str | None]) -> Any:
    """An Arrow table with one row per element of each named batch input.

    Rows follow each input in row-major order. Columns:

    - ``name``: the embedding or input name; ``index``: the element's index in
      that input (without an embedding's trailing dimensions).
    - ``sample``: the sample in the batch; ``kind``: ``event`` or ``entity``.
    - ``input``, ``field``: the batch input and its declared field.
    - ``component``, ``table``, ``key``, ``time``: the source event row, from
      `Provenance.events`; for an entity value, the table and the entity key
      its query starts from.
    - ``column``: the source column (``table.column``) for a token; the column
      an entity value reads. ``operation``: an entity value's reduction or kind.
    - ``valid``: the input's validity mask; false for padding.

    Event columns of `Columns` inputs name the field, not the source column;
    tokens of an entity token input name only the sample and entity, since
    provenance does not record their fields.

    :param batch: a batch built with ``provenance=True``.
    :param paths: per name, the input path in ``batch.inputs``, as a tuple or
        dotted string, for example `Embeddings.paths`.
    """

    import pyarrow as pa

    provenance = batch.metadata.get("provenance")
    if provenance is None:
        raise ValueError("decoding needs a batch built with provenance=True")
    columns: dict[str, list[Any]] = {column: [] for column in _COLUMNS}
    for name, path in paths.items():
        if path is None:
            raise ValueError(
                f"{name!r} was not computed from a batch input, so it cannot be decoded; "
                "attribute to an embedding whose path is known"
            )
        located = _locate(batch, provenance, name, _path(path))
        for column in _COLUMNS:
            columns[column].extend(located[column])
    arrays = {
        column: _keys(values)
        if column == "key"
        else pa.array(values, pa.list_(pa.int64()) if column == "index" else None)
        for column, values in columns.items()
    }
    for column, kind in (("sample", pa.int64()), ("time", pa.int64()), ("valid", pa.bool_())):
        arrays[column] = arrays[column].cast(kind)
    for column in ("name", "kind", "input", "field", "component", "table", "column", "operation"):
        arrays[column] = arrays[column].cast(pa.string())
    return pa.table(arrays)


def decode(
    batch: Batch,
    attributions: Mapping[str, torch.Tensor],
    paths: Mapping[str, Path | str | None] | None = None,
) -> Any:
    """Attributions per input element, joined to the source rows they came from.

    Each attribution has the shape of its input, optionally followed by
    embedding dimensions, which are summed. Returns `positions` with an
    ``attribution`` column.

    :param batch: the batch the attributions were computed on, built with
        ``provenance=True``.
    :param attributions: per name, a tensor; names are embedding names or
        dotted input paths.
    :param paths: per embedding name, its input path, such as
        `Embeddings.paths`; names not listed are read as dotted input paths.
    """

    import pyarrow as pa

    resolved: dict[str, Path | str | None] = {}
    values: list[np.ndarray] = []
    for name, tensor in attributions.items():
        path = paths[name] if paths is not None and name in paths else name
        resolved[name] = path
        if path is None:
            continue
        shape = tuple(leaf(batch, _path(path)).shape)
        tensor = torch.as_tensor(tensor).detach()
        if tuple(tensor.shape[: len(shape)]) != shape:
            raise ValueError(
                f"attribution {name!r} has shape {tuple(tensor.shape)}; it must start with "
                f"the input's shape {shape}"
            )
        summed = tensor.reshape(*shape, -1).sum(-1) if tensor.ndim > len(shape) else tensor
        values.append(summed.reshape(-1).double().cpu().numpy())
    table = positions(batch, resolved)
    return table.append_column("attribution", pa.array(np.concatenate(values) if values else []))
