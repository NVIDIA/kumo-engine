# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scalar Arrow types and occurrence validation for FM payloads."""
import math
from datetime import date, datetime, time, timedelta, timezone

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

TYPES = {"int64": pa.int64(), "float64": pa.float64(), "bool": pa.bool_(),
         "string": pa.string(), "date": pa.date32(), "timestamp[us]": pa.timestamp("us", tz="UTC")}

UTC = timezone.utc
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def timestamp(value) -> datetime:
    if isinstance(value, date) and not isinstance(value, datetime):
        value = datetime.combine(value, time(), tzinfo=UTC)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("Timestamps must include a UTC offset")
    return value.astimezone(UTC)


def coerce_anchor_timestamp(value) -> datetime:
    """Convert a Parquet/Arrow/Python anchor timestamp (aware or naive UTC) to UTC datetime."""
    if value is None:
        raise ValueError("anchor prediction times cannot be NULL")
    if isinstance(value, pa.TimestampScalar):
        if not value.is_valid:
            raise ValueError("anchor prediction times cannot be NULL")
        if value.type.tz is not None:
            return value.cast(pa.timestamp("us", tz="UTC"), safe=False).as_py()
        return value.cast(pa.timestamp("us"), safe=False).as_py().replace(tzinfo=UTC)
    if isinstance(value, pa.Scalar):
        if not value.is_valid:
            raise ValueError("anchor prediction times cannot be NULL")
        value = value.as_py()
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if isinstance(value, date):
        return datetime.combine(value, time(), tzinfo=UTC)
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return EPOCH + timedelta(seconds=int(value))
    if isinstance(value, str):
        return timestamp(value)
    raise ValueError(f"Unsupported anchor timestamp value: {value!r}")


def coerce_anchor_timestamps_arrow(values: pa.Array | pa.ChunkedArray) -> pa.Array:
    """Convert an Arrow timestamp/date/epoch-seconds column to timestamp[us, tz=UTC]."""
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks() if values.num_chunks else pa.array([], type=values.type)
    if values.null_count:
        raise ValueError("anchor prediction times cannot be NULL")
    dtype = values.type
    target = TYPES["timestamp[us]"]
    if len(values) == 0:
        return pa.array([], type=target)
    if pa.types.is_timestamp(dtype):
        if dtype.tz is None:
            if dtype.unit == "ns":
                values = pc.floor_temporal(values, unit="microsecond")
                values = pc.cast(values, pa.timestamp("us"), safe=False)
            elif dtype.unit != "us":
                values = pc.cast(values, pa.timestamp("us"), safe=True)
            return pc.assume_timezone(values, "UTC")
        if dtype.unit == "ns":
            values = pc.cast(values, pa.timestamp("ns", tz="UTC"))
            values = pc.floor_temporal(values, unit="microsecond")
            return pc.cast(values, target, safe=False)
        return pc.cast(values, target, safe=True)
    if pa.types.is_date(dtype):
        return pc.assume_timezone(pc.cast(values, pa.timestamp("us"), safe=True), "UTC")
    if pa.types.is_integer(dtype):
        seconds = pc.cast(pc.cast(values, pa.int64(), safe=True), pa.timestamp("s"))
        return pc.assume_timezone(pc.cast(seconds, pa.timestamp("us"), safe=True), "UTC")
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        return pa.array([timestamp(item) for item in values.to_pylist()], type=target)
    raise ValueError(f"Unsupported anchor timestamp column type: {dtype}")


def validate_scalar(value, dtype: str, *, nullable: bool = False):
    if value is None:
        if nullable:
            return
        raise ValueError("Unexpected null value")
    valid = ((dtype == "int64" and type(value) is int and -(2**63) <= value < 2**63) or
             (dtype == "string" and isinstance(value, str)) or
             (dtype == "bool" and type(value) is bool) or
             (dtype == "float64" and type(value) in (int, float) and math.isfinite(value)))
    if dtype == "timestamp[us]":
        timestamp(value)
        return
    if not valid:
        raise ValueError(f"Value does not match {dtype}: {value!r}")
