# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reductions for the 16-channel historical aggregate bank."""

from __future__ import annotations

import numpy as np

CHANNELS = 16


def divide(total: np.ndarray, count: np.ndarray) -> np.ndarray:
    return np.divide(total, count, out=np.full(count.shape, np.nan), where=count != 0)


def totals(
    groups: np.ndarray, values: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observed = ~np.isnan(values)
    groups, values = groups[observed], values[observed]
    count = np.bincount(groups, minlength=size)
    total = np.bincount(groups, weights=values, minlength=size).astype(np.float64)
    total[count == 0] = np.nan
    return count, total, divide(total, count)


def extrema(groups: np.ndarray, values: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    minimum, maximum = np.full(size, np.inf), np.full(size, -np.inf)
    np.minimum.at(minimum, groups, values)
    np.maximum.at(maximum, groups, values)
    return minimum, maximum


def moments(
    groups: np.ndarray, values: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count, total, mean = totals(groups, values, size)
    present = ~np.isnan(values)
    groups, values = groups[present], values[present]
    if not np.isfinite(values).all():
        raise ValueError("Historical moments require finite observed values")
    minimum, maximum = extrema(groups, values, size)
    minimum[count == 0] = maximum[count == 0] = np.nan
    centered = values - mean[groups]
    ss = np.bincount(groups, weights=centered * centered, minlength=size)
    return count, mean, np.sqrt(divide(ss, count)), minimum, maximum, total


def historical_stats(
    groups: np.ndarray, values: np.ndarray, age: np.ndarray, size: int
) -> np.ndarray:
    output = np.full((size, CHANNELS), np.nan, dtype=np.float32)
    output[:, :6] = np.column_stack(moments(groups, values, size))
    valid = ~np.isnan(values)
    observed_groups = groups[valid]
    youngest = np.full(size, np.inf)
    np.minimum.at(youngest, observed_groups, age[valid])
    latest = valid & (age == youngest[groups])
    _, last = extrema(groups[latest], values[latest], size)
    last[output[:, 0] == 0] = np.nan
    output[:, 6] = last
    for i, days in enumerate((7, 30, 90)):
        window = age < days
        count, total, mean = totals(groups[window], values[window], size)
        output[:, 7 + 3 * i : 10 + 3 * i] = np.column_stack((count, mean, total))
    output[np.bincount(groups, minlength=size) == 0] = np.nan
    return output


def encode(values: np.ndarray) -> np.ndarray:
    return (np.sign(values) * np.log1p(np.abs(values))).astype(np.float16)


def decode(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    return np.sign(values) * np.expm1(np.abs(values))
