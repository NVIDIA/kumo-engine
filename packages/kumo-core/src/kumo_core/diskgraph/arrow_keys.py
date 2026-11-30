# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep primary keys in Arrow until a consumer requires Python scalars."""

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa

ArrowKeys: TypeAlias = pa.Array | pa.ChunkedArray
KeyArray: TypeAlias = ArrowKeys | npt.NDArray[np.generic]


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


def take_keys(values: KeyArray, indices: npt.NDArray[np.int64]) -> KeyArray:
    """Select keys using local node indices for explanation output.

    Args:
        values: Arrow keys or legacy NumPy keys.
        indices: One-dimensional nonnegative local node indices.

    Returns:
        Selected keys in the same representation as the input.

    Raises:
        IndexError: If an index is outside the key array.
    """
    if isinstance(values, (pa.Array, pa.ChunkedArray)):
        return values.take(indices)
    return values[indices]


def keys_to_list(values: KeyArray) -> list[object]:
    """Materialize keys only where explanation output needs Python scalars.

    Args:
        values: Selected Arrow or legacy NumPy keys.

    Returns:
        Python values in input order, preserving nulls.
    """
    if isinstance(values, (pa.Array, pa.ChunkedArray)):
        return values.to_pylist()
    return values.tolist()


def keys_to_numpy(values: KeyArray) -> npt.NDArray[np.generic]:
    """Convert keys at a legacy NumPy boundary without losing nullable integers.

    Args:
        values: Arrow keys or an existing NumPy key array.

    Returns:
        Legacy object keys preserving large integers, strings and nulls;
        existing NumPy arrays are returned unchanged.
    """
    if isinstance(values, (pa.Array, pa.ChunkedArray)):
        return (
            pa.table({"pkey": values})
            .to_pandas(types_mapper=pd.ArrowDtype)["pkey"]
            .to_numpy(dtype=object, na_value=None)
        )
    return values
