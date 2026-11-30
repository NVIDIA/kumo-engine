# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check Arrow key operations and packed IPC without object-array conversion."""

import numpy as np
import pyarrow as pa
import pytest
from kumo_core.diskgraph.arrow_keys import (
    concatenate_keys,
    keys_to_list,
    keys_to_numpy,
    take_keys,
)


@pytest.mark.parametrize(
    "values",
    [
        pa.array([2**63 + 11, None, 7], type=pa.uint64()),
        pa.array([2**53 + 3, None, -8], type=pa.int64()),
        pa.array(["account-a", None, "account-c"], type=pa.string()),
        pa.chunked_array([["a"], [None, "c"]], type=pa.large_string()),
    ],
)
def test_key_operations(values: pa.Array | pa.ChunkedArray) -> None:
    """Preserve exact values, nulls, types, and buffer sharing across operations."""
    expected = values.to_pylist()

    selected = take_keys(values, np.array([2, 0, 2], dtype=np.int64))
    joined = concatenate_keys([values.slice(0, 1), values.slice(1)])

    assert keys_to_list(selected) == [expected[2], expected[0], expected[2]]
    assert joined.to_pylist() == expected
    assert joined.type == values.type
    assert selected.type == values.type
    source = values.chunk(0) if isinstance(values, pa.ChunkedArray) else values
    assert joined.chunk(0).buffers()[-1].address == source.buffers()[-1].address


@pytest.mark.parametrize("dtype", [pa.int64(), pa.string(), pa.large_string()])
def test_empty_keys(dtype: pa.DataType) -> None:
    """Keep empty array types and support explanation collection of empty nodes."""
    values = pa.array([], type=dtype)

    result = concatenate_keys([values])

    assert result.type == dtype
    assert keys_to_list(take_keys(result, np.array([], dtype=np.int64))) == []


def test_legacy_numpy_keys() -> None:
    """Retain in-memory loader compatibility for existing NumPy key arrays."""
    values = np.array(["a", "b", "c"], dtype=object)

    selected = take_keys(values, np.array([2, 0], dtype=np.int64))

    assert keys_to_list(selected) == ["c", "a"]


def test_no_key_batches() -> None:
    """Reject missing evaluation batches with an explicit error."""
    with pytest.raises(ValueError, match="At least one"):
        concatenate_keys([])


@pytest.mark.parametrize(
    "values",
    [
        pa.array([2**63 + 11, None, 7], type=pa.uint64()),
        pa.array([2**53 + 3, None, -8], type=pa.int64()),
        pa.chunked_array([["a"], [None, "c"]]),
    ],
)
def test_legacy_numpy_conversion(values: pa.Array | pa.ChunkedArray) -> None:
    """Keep nullable keys exact at a legacy consumer boundary."""
    result = keys_to_numpy(values)
    assert result.dtype == object
    assert result.tolist() == values.to_pylist()


def test_numpy_conversion_keeps_existing_array() -> None:
    """Avoid copying keys already represented as NumPy arrays."""
    values = np.array(["a", None], dtype=object)
    assert keys_to_numpy(values) is values


def test_concatenate_empty_placeholder() -> None:
    """Combine untyped empty graph placeholders with typed key arrays."""
    result = concatenate_keys([pa.nulls(0), pa.array(["a", None])])
    assert result.to_pylist() == ["a", None]
    assert result.type == pa.string()


@pytest.fixture
def auto_setup_kumo_backend() -> bool:
    """Keep these pure unit tests independent of external services."""
    return False
