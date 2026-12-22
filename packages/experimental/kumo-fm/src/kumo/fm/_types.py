# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scalar Arrow types and occurrence validation for FM payloads."""
import math
import re
from datetime import date, datetime, time, timedelta, timezone

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

TYPES = {"int64": pa.int64(), "float64": pa.float64(), "bool": pa.bool_(),
         "string": pa.string(), "date": pa.date32(), "timestamp[us]": pa.timestamp("us", tz="UTC")}

UTC = timezone.utc
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

_NS_PER_UNIT = {
    "s": 1_000_000_000,
    "ms": 1_000_000,
    "us": 1_000,
    "ns": 1,
}
_FRAC_SECONDS_RE = re.compile(r"[.,](\d+)")


def _is_naive_datetime(value: datetime) -> bool:
    return value.tzinfo is None or value.utcoffset() is None


def _datetime_to_ns(value: datetime) -> int:
    delta = value - EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def timestamp(value) -> datetime:
    if isinstance(value, date) and not isinstance(value, datetime):
        value = datetime.combine(value, time(), tzinfo=UTC)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime) or _is_naive_datetime(value):
        raise ValueError("Timestamps must include a UTC offset")
    return value.astimezone(UTC)


def coerce_anchor_timestamp(value) -> datetime:
    """Convert a Parquet/Arrow/Python anchor timestamp (aware or naive UTC) to UTC datetime."""
    if value is None:
        raise ValueError("anchor prediction times cannot be NULL")
    if isinstance(value, pa.TimestampScalar):
        if not value.is_valid:
            raise ValueError("anchor prediction times cannot be NULL")
        if value.type.unit == "ns":
            return EPOCH + timedelta(microseconds=int(value.value) // 1000)
        try:
            if value.type.tz is not None:
                return value.cast(pa.timestamp("us", tz="UTC"), safe=True).as_py()
            return value.cast(pa.timestamp("us"), safe=True).as_py().replace(tzinfo=UTC)
        except (pa.ArrowInvalid, OverflowError) as error:
            raise ValueError(f"Invalid anchor timestamp value: {value!r}") from error
    if isinstance(value, pa.Scalar):
        if not value.is_valid:
            raise ValueError("anchor prediction times cannot be NULL")
        value = value.as_py()
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if _is_naive_datetime(value) else value.astimezone(UTC)
    if isinstance(value, date):
        return datetime.combine(value, time(), tzinfo=UTC)
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        try:
            return EPOCH + timedelta(seconds=int(value))
        except OverflowError as error:
            raise ValueError(f"Anchor timestamp out of range: {value!r}") from error
    if isinstance(value, str):
        return timestamp(value)
    raise ValueError(f"Unsupported anchor timestamp value: {value!r}")


def coerce_anchor_timestamp_ns(value) -> int:
    """Convert a Parquet/Arrow/Python anchor timestamp to exact UTC nanoseconds since EPOCH."""
    if value is None:
        raise ValueError("anchor prediction times cannot be NULL")
    if isinstance(value, pa.TimestampScalar):
        if not value.is_valid:
            raise ValueError("anchor prediction times cannot be NULL")
        return int(value.value) * _NS_PER_UNIT[value.type.unit]
    if isinstance(value, pa.Scalar):
        if not value.is_valid:
            raise ValueError("anchor prediction times cannot be NULL")
        value = value.as_py()
    if isinstance(value, datetime):
        utc_dt = value.replace(tzinfo=UTC) if _is_naive_datetime(value) else value.astimezone(UTC)
        return _datetime_to_ns(utc_dt)
    if isinstance(value, date):
        return _datetime_to_ns(datetime.combine(value, time(), tzinfo=UTC))
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value) * 1_000_000_000
    if isinstance(value, str):
        utc_dt = timestamp(value)
        ns = _datetime_to_ns(utc_dt)
        match = _FRAC_SECONDS_RE.search(value)
        if match and len(match.group(1)) > 6:
            ns += int(match.group(1)[6:9].ljust(3, "0"))
        return ns
    raise ValueError(f"Unsupported anchor timestamp value: {value!r}")


def coerce_anchor_timestamps_ns_arrow(values: pa.Array | pa.ChunkedArray) -> list[int]:
    """Convert an Arrow timestamp/date/epoch-seconds/ISO-string column to exact UTC nanoseconds."""
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks() if values.num_chunks else pa.array([], type=values.type)
    if values.null_count:
        raise ValueError("anchor prediction times cannot be NULL")
    dtype = values.type
    if len(values) == 0:
        return []
    if pa.types.is_timestamp(dtype):
        scale = _NS_PER_UNIT[dtype.unit]
        raw = pc.cast(values, pa.int64()).to_pylist()
        return raw if scale == 1 else [item * scale for item in raw]
    if pa.types.is_date32(dtype):
        return [item * 86_400_000_000_000 for item in pc.cast(values, pa.int32()).to_pylist()]
    if pa.types.is_date64(dtype):
        return [item * 1_000_000 for item in pc.cast(values, pa.int64()).to_pylist()]
    if pa.types.is_integer(dtype):
        return [int(item) * 1_000_000_000 for item in values.to_pylist()]
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        return [coerce_anchor_timestamp_ns(item) for item in values.to_pylist()]
    raise ValueError(f"Unsupported anchor timestamp column type: {dtype}")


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
    try:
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
    except (pa.ArrowInvalid, OverflowError) as error:
        raise ValueError(f"Invalid anchor timestamp values: {error}") from error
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
