# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Concatenate Arrow primary keys without copying their value buffers."""

from collections.abc import Sequence
from typing import TypeAlias

import pyarrow as pa

ArrowKeys: TypeAlias = pa.Array | pa.ChunkedArray


def concatenate_keys(values: Sequence[ArrowKeys]) -> pa.ChunkedArray:
    """Join key batches without copying their Arrow value buffers.

    Args:
        values: Nonempty sequence of arrays with compatible Arrow types.

    Returns:
        Chunked array retaining the input buffers and row order.

    Raises:
        ValueError: If no key batches are supplied.
        pa.ArrowInvalid: If input types are incompatible.
    """
    if not values:
        raise ValueError("At least one primary-key batch is required")
    data_type = next(
        (value.type for value in values if not pa.types.is_null(value.type)),
        values[0].type,
    )
    chunks = [
        pa.nulls(len(chunk), type=data_type) if pa.types.is_null(chunk.type) else chunk
        for value in values
        for chunk in (value.chunks if isinstance(value, pa.ChunkedArray) else [value])
    ]
    return pa.chunked_array(chunks, type=data_type)
