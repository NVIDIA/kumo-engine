# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded Arrow serialization for native scalar identity registries."""

from collections.abc import Callable
from typing import Any

import pyarrow as pa
import pyarrow.compute as arrow_compute

from tfm.contracts.errors import SchemaError
from tfm.data.relational import key_token

pc: Any = arrow_compute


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
