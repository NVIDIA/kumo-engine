# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Categorical banks consolidate encoded indices rather than raw UTF-8 buffers."""

from datetime import date

import numpy as np
import pyarrow as pa
import pytest

from tfm.data.native_future_bulk import _categories


class ChunkedStrings:
    """Expose the large-column failure path without allocating a 2 GiB fixture."""

    type = pa.string()

    def __init__(self, column):
        self.column = column

    def combine_chunks(self):
        raise AssertionError("Raw string chunks must not be concatenated")

    def cast(self, dtype):
        assert dtype == pa.large_string()
        return self.column.cast(dtype)


def test_strings_are_encoded_before_concatenation():
    column = pa.chunked_array([["b", None, "a"], ["c", "b"]])
    codes, words = _categories(ChunkedStrings(column))
    np.testing.assert_array_equal(codes, [0, -1, 1, 2, 0])
    assert words == ("b", "a", "c")


@pytest.mark.parametrize(
    "dtype,values",
    [
        (pa.string(), ["b", None, "a", "b"]),
        (pa.large_string(), ["b", None, "a", "b"]),
        (pa.bool_(), [False, None, True, False]),
        (pa.int64(), [5, None, 2, 5]),
        (pa.float64(), [1.5, None, 2.25, 1.5]),
        (pa.date32(), [date(2026, 1, 2), None, date(2026, 1, 1), date(2026, 1, 2)]),
    ],
)
def test_chunked_codes_match_the_flat_reference(dtype, values):
    flat = pa.array(values, type=dtype)
    reference = flat.dictionary_encode()
    codes, words = _categories(pa.chunked_array([flat[:2], flat[2:]]))
    np.testing.assert_array_equal(codes, reference.indices.fill_null(-1).to_numpy())
    assert words == tuple(str(value) for value in reference.dictionary.to_pylist())


def test_different_chunk_dictionaries_preserve_first_occurrence_order():
    a = pa.array(["b", None, "a"]).dictionary_encode()
    b = pa.array(["c", "b"]).dictionary_encode()
    codes, words = _categories(pa.chunked_array([a, b]))
    np.testing.assert_array_equal(codes, [0, -1, 1, 2, 0])
    assert words == ("b", "a", "c")


def test_binary_numeric_categories_preserve_nulls_and_reject_other_values():
    codes, words = _categories(pa.chunked_array([[1.0, float("nan")], [0.0, 1.0]]), binary=True)
    np.testing.assert_array_equal(codes, [0, -1, 1, 0])
    assert words == ("True", "False")
    with pytest.raises(ValueError, match="finite values"):
        _categories(pa.chunked_array([[1.0], [2.0]]), binary=True)


def test_empty_string_chunks_have_an_empty_vocabulary():
    codes, words = _categories(pa.chunked_array([], type=pa.string()))
    assert codes.size == 0
    assert words == ()


def test_untyped_null_chunks_keep_the_empty_vocabulary():
    codes, words = _categories(pa.chunked_array([pa.nulls(2), pa.nulls(1)]))
    np.testing.assert_array_equal(codes, [-1, -1, -1])
    assert words == ()
