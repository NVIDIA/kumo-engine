# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare fixed typed sidecars, gathered only for rows delivered by the native sampler."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as arrow_compute
import pyarrow.parquet as pq
import torch
from torch import Tensor
from torch.nn import functional as F

from tfm.contracts.errors import SchemaError
from tfm.contracts.table_source import TableSource
from tfm.data.native_source import validate_feature_bindings
from tfm.extras.capability import require_extra
from tfm.features.schema_agnostic import (
    DATE,
    NUMBER,
    TEXT,
    TEXT_MODEL,
    TEXT_REVISION,
    TEXT_WIDTH,
    TypedGraphSchema,
)

pc: Any = arrow_compute
MISSING = np.iinfo(np.int32).min
BLOCK_ROWS = 131_072
MAX_TEXT_ID = 2**24


@dataclass(frozen=True)
class TypedGraphRows:
    """Native row IDs address bounded, memory-mapped text and date sidecars."""

    schema: TypedGraphSchema
    arrays: dict[str, np.ndarray]

    def features(self, table: str, ids: Tensor) -> dict[str, dict[str, Tensor]]:
        values = self.arrays.get(table)
        if values is None:
            return {}
        if len(ids) and (int(ids.min()) < 0 or int(ids.max()) >= len(values)):
            raise SchemaError(f"{table}: native row ID is outside the typed sidecar")
        result = {}
        for i, column in enumerate(torch.from_numpy(values[ids.numpy()]).unbind(1)):
            present = column != MISSING
            valid = torch.ones_like(present)
            result[f"typed-value:{i}"] = {
                "values": column.masked_fill(~present, 0).float(),
                "valid": valid,
            }
            result[f"typed-present:{i}"] = {"values": present.float(), "valid": valid}
        return result


@torch.no_grad()
def embed_schema_text(texts: list[str]) -> Tensor:
    """Apply a fixed text model to each string independently without fitting."""
    require_extra("huggingface", "transformers")
    from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]

    with torch.random.fork_rng(devices=[]):
        model = AutoModel.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION).eval()
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION)
    vectors = []
    for start in range(0, len(texts), 128):
        batch = tokenizer(
            [f"passage: {word}" for word in texts[start : start + 128]],
            padding=True,
            truncation=True,
            max_length=48,
            return_tensors="pt",
        )
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"][:, :, None]
        vectors.append(F.normalize((hidden * mask).sum(1) / mask.sum(1).clamp_min(1), dim=-1))
    return torch.cat(vectors)


def _kind(dtype: pa.DataType) -> int:
    if pa.types.is_dictionary(dtype):
        dtype = dtype.value_type
    if pa.types.is_date(dtype) or pa.types.is_timestamp(dtype):
        return DATE
    if (
        pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or pa.types.is_integer(dtype)
        or pa.types.is_boolean(dtype)
    ):
        return TEXT
    raise SchemaError(
        f"Typed categorical and text inputs require string, integer, bool or date, got {dtype}"
    )


def _codes(values: pa.Array, token: Callable[[str], int]) -> np.ndarray:
    encoded = values if pa.types.is_dictionary(values.type) else pc.dictionary_encode(values)
    dictionary = np.array(
        [
            MISSING if value is None else token(str(value))
            for value in encoded.dictionary.to_pylist()
        ],
        dtype=np.int32,
    )
    indices = pc.fill_null(encoded.indices, -1).to_numpy()
    result = np.full(len(indices), MISSING, dtype=np.int32)
    valid = indices >= 0
    result[valid] = dictionary[indices[valid]]
    return result


def prepare_typed_graph(
    source: TableSource,
    directory: Path,
    *,
    embed_text: Callable[[list[str]], Tensor] | None = None,
    use_table_features: bool = False,
) -> TypedGraphRows:
    """Prepare raw input features from a normalized, allowlisted source.

    The text index is an indirection into independently encoded strings. It
    does not learn a vocabulary or expose corpus statistics to the model.
    Graph row selection and temporal checks remain in the native adapter.
    """
    validate_feature_bindings(source)
    directory.mkdir(parents=True, exist_ok=True)
    vocabulary = {"": 0}

    def token(word: str) -> int:
        index = vocabulary.setdefault(word, len(vocabulary))
        if index > MAX_TEXT_ID:
            raise SchemaError("Typed text IDs exceed the graph's exact float32 range")
        return index

    fields: dict[str, tuple[tuple[int, int], ...]] = {}
    arrays = {}
    tables = sorted(
        (
            table
            for table in source.tables
            if table.role == "input"
            and (source.graph_numeric is None or table.name in source.graph_numeric)
        ),
        key=lambda table: table.name,
    )
    for i, table in enumerate(tables):
        parquet = pq.ParquetFile(source.files[table.name])
        if source.graph_numeric is not None and not use_table_features:
            fields[table.name] = tuple(
                (token(f"{table.name}: {alias.replace('_', ' ')}"), NUMBER)
                for alias in source.graph_numeric[table.name]
            )
            continue
        extra = [
            (alias, column, _kind(parquet.schema_arrow.field(column).type))
            for mapping in (table.categorical, table.text)
            for alias, column in mapping.items()
        ]
        numeric = [(alias, column, NUMBER) for alias, column in table.numeric.items()]
        fields[table.name] = tuple(
            (token(f"{table.name}: {alias.replace('_', ' ')}"), kind)
            for alias, _, kind in numeric + extra
        )
        if not extra:
            continue
        values = np.lib.format.open_memmap(
            directory / f"table-{i}.npy",
            mode="w+",
            dtype=np.int32,
            shape=(parquet.metadata.num_rows, len(extra)),
        )
        offset = 0
        columns = list(dict.fromkeys([table.key[0], *(column for _, column, _ in extra)]))
        for block in parquet.iter_batches(batch_size=BLOCK_ROWS, columns=columns):
            end = offset + block.num_rows
            ids = block.column(table.key[0]).to_numpy()
            if not np.array_equal(ids, np.arange(offset, end)):
                raise SchemaError(f"{table.name}: typed rows require normalized dense source IDs")
            for j, (_, column, kind) in enumerate(extra):
                raw = block.column(column)
                if kind == DATE:
                    if pa.types.is_dictionary(raw.type):
                        raw = raw.dictionary_decode()
                    day = pc.cast(pc.cast(raw, pa.date32()), pa.int32())
                    values[offset:end, j] = pc.fill_null(day, MISSING).to_numpy()
                else:
                    values[offset:end, j] = _codes(raw, token)
            offset = end
        values.flush()
        arrays[table.name] = values
    roles = {}
    for role in source.relationships:
        parent, child, name = role.parent, role.child, role.name
        if parent not in fields or child not in fields:
            continue
        description = name.replace("__", " ").replace("_", " ")
        roles[parent, name, child] = token(f"parent to child: {description}; {parent} to {child}")
        roles[child, f"rev_{name}", parent] = token(
            f"child to parent: {description}; {child} to {parent}"
        )
    empty = token("empty record")
    semantic = (embed_text or embed_schema_text)(list(vocabulary)).detach().float().cpu().clone()
    if semantic.shape != (len(vocabulary), TEXT_WIDTH) or not bool(semantic.isfinite().all()):
        raise ValueError("Typed text encoder returned invalid descriptor vectors")
    semantic[0].zero_()
    return TypedGraphRows(TypedGraphSchema(fields, roles, semantic, empty), arrays)
