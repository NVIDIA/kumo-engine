# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded Arrow serialization for native scalar identity registries."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as arrow_compute

from tfm.contracts.errors import SchemaError
from tfm.data.relational import key_token

pc: Any = arrow_compute


def dense_integer_order(start: int, stop: int, count: int) -> pa.Array:
    """Inverse typed-key ranks for a bounded slice of dense int64 row keys.

    Decimal prefixes precede their closing JSON delimiter: 10 sorts before 1.
    Count smaller prefixes and descendants by digit length, without enumerating
    the table or sorting. All intermediates fit int64 for the uint32 row limit.
    """
    if not 0 <= start <= stop <= count <= 2**32:
        raise ValueError("Dense key ranks require a bounded slice of at most 2**32 rows")
    result = np.empty(stop - start, dtype=np.uint32)
    digits = len(str(max(count - 1, 0)))
    for width in range(1, digits + 1):
        begin = max(start, 0 if width == 1 else 10 ** (width - 1))
        end = min(stop, 10**width)
        if begin >= end:
            continue
        keys = np.arange(begin, end, dtype=np.int64)
        ranks = np.zeros(end - begin, dtype=np.int64)
        for length in range(1, digits + 1):
            lower = 0 if length == 1 else 10 ** (length - 1)
            bound = (
                keys // 10 ** (width - length)
                if length <= width
                else (keys + 1) * 10 ** (length - width)
            )
            ranks += np.clip(bound - lower, 0, min(count, 10**length) - lower)
        result[begin - start : end - start] = (2**32 - 1 - ranks).astype(np.uint32)
    return pa.array(result, type=pa.uint32())


def _surround(values: pa.Array, left: str, right: str) -> pa.Array:
    return pc.binary_join_element_wise(
        pa.scalar(left, type=values.type),
        values,
        pa.scalar(right, type=values.type),
        pa.scalar("", type=values.type),
    )


def key_columns(
    block: pa.RecordBatch,
    columns: tuple[str, ...],
    path: str,
    fallback: Callable[[tuple[Any, ...], str], str],
    *,
    nullable: bool = False,
    canonical: bool = False,
) -> tuple[pa.Array, pa.Array | None]:
    """Match JSON identity bytes; keep composite/unusual scalar rules explicit."""
    for column in columns:
        values = block.column(column)
        if pa.types.is_timestamp(values.type) and values.type.unit == "ns":
            ticks = pc.cast(values, pa.int64())
            exact = pc.equal(ticks, pc.multiply(pc.divide(ticks, 1000), 1000))
            if not pc.all(pc.fill_null(exact, True)).as_py():
                raise SchemaError(f"{path}: sub-microsecond timestamp keys are unsupported")
    if len(columns) == 1:
        values = block.column(columns[0])
        if not nullable and values.null_count:
            raise SchemaError(f"{path}: primary/foreign key contains a null component")
        kind = (
            "str"
            if pa.types.is_string(values.type) or pa.types.is_large_string(values.type)
            else "int"
            if pa.types.is_integer(values.type)
            else "bool"
            if pa.types.is_boolean(values.type)
            else None
        )
        if kind is not None:
            text = values if kind == "str" else pc.cast(values, pa.string())
            if kind == "str":
                if pc.any(pc.match_substring_regex(text, r'["\\\x00-\x1f]')).as_py():
                    text = pc.replace_substring(text, "\\", "\\\\")
                    text = pc.replace_substring(text, '"', '\\"')
                    short = {8: r"\b", 9: r"\t", 10: r"\n", 12: r"\f", 13: r"\r"}
                    for code in range(32):
                        text = pc.replace_substring(
                            text, chr(code), short.get(code, f"\\u{code:04x}")
                        )
                text = _surround(text, '"', '"')
            encoded = _surround(text, "[", "]")
            ordered = _surround(text, f'[["{kind}",', "]]") if canonical else None
            return encoded, ordered
    encoded, ordered = [], []
    for key in zip(*(block.column(c).to_pylist() for c in columns), strict=True):
        absent = nullable and all(value is None for value in key)
        encoded.append(None if absent else fallback(key, path))
        if canonical:
            ordered.append(None if absent else key_token(key))
    return pa.array(encoded, type=pa.string()), pa.array(
        ordered, type=pa.string()
    ) if canonical else None
