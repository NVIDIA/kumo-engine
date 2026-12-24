# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serializable scalar and fixed-shape numeric types."""

from __future__ import annotations

import datetime as dt
import struct
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, localcontext
from math import prod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pyarrow as pa

_INTEGER_WIDTHS = {
    **{f"int{width}": (width, True) for width in (8, 16, 32, 64)},
    **{f"uint{width}": (width, False) for width in (8, 16, 32, 64)},
}
_SCALARS = frozenset(
    (
        *_INTEGER_WIDTHS,
        "bool",
        "float16",
        "float32",
        "float64",
        "string",
        "bytes",
        "date32",
        "timestamp",
        "decimal128",
        "decimal256",
    )
)


def _since_epoch(value: dt.date | dt.datetime) -> dt.timedelta:
    if not isinstance(value, dt.datetime):
        value = dt.datetime.combine(value, dt.time(), tzinfo=dt.UTC)
    elif value.tzinfo is None:
        value = value.replace(tzinfo=dt.UTC)
    else:
        value = value.astimezone(dt.UTC)
    return value - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)


def _timestamp_seconds(value: dt.date | dt.datetime) -> int:
    """Native stored clocks round fractional instants toward positive infinity."""
    delta = _since_epoch(value)
    return (
        delta.days * 86_400
        + delta.seconds
        + int(delta.microseconds != 0 or getattr(value, "nanosecond", 0) != 0)
    )


def _cutoff_seconds(value: dt.date | dt.datetime) -> int:
    """Request cutoffs round toward negative infinity, so no later event can share their second."""
    delta = _since_epoch(value)
    return delta.days * 86_400 + delta.seconds


def _strip_utc_timezone(value: Any) -> Any:
    """Give Arrow temporal kernels the same UTC ticks without a timezone lookup."""
    import pyarrow as pa

    dtype = value.type
    if pa.types.is_timestamp(dtype) and dtype.tz == "UTC":
        return value.cast(pa.timestamp(dtype.unit))
    return value


@dataclass(frozen=True)
class DType:
    """The stored type, independent of its eventual model encoding.

    Supported names: ``bool``; ``int8``, ``int16``, ``int32``, ``int64``;
    ``uint8``, ``uint16``, ``uint32``, ``uint64``; ``float32``, ``float64``;
    ``string``, ``bytes``; ``date32``; ``timestamp`` (``unit="s"|"ms"|"us"|"ns"``,
    ``timezone="UTC"``); ``decimal128`` (precision up to 38) and ``decimal256``
    (precision up to 76), which require ``precision`` and ``scale``.

    :param shape: Positive dimensions of an integer or floating-point array.
        The default empty tuple describes a scalar. Each non-null array is a
        flat row-major list of exactly the product of the dimensions, with
        a value at every position. A null row represents a missing array.

    The type describes stored values, not an encoding: values are validated,
    never converted. Numeric strings are not parsed, numbers are not
    stringified, integers are not booleans, and decimals are not rounded to fit;
    integer bounds and decimal precision/scale are checked.

    Timestamp precision is declared explicitly. Stored datetimes round upward
    to the declared tick, matching typed DG ingestion. Values requiring sub-
    microsecond precision normalize to an Arrow TimestampScalar, so pandas is
    not required. Other timestamps normalize to UTC datetimes.

    Anchor times instead round downward to the graph clock, preserving the
    no-future-event boundary before 1970 too. Plain integer anchors are epoch seconds on every
    clock; integer timestamp *field values* use that field's declared ticks.
    Thus an epoch-ms integer is not an epoch-ms anchor: supply a datetime or a
    typed Arrow timestamp. Physical Parquet timestamp units may differ from
    the declared storage unit; native ingestion converts them to the graph
    clock. The finest declared timestamp unit across all tables selects that
    clock, including columns not used by a particular task.

    :raises ValueError: for an unknown name, missing or out-of-range decimal
        parameters, or parameters on a family that takes none.
    """

    name: str
    unit: str | None = None
    timezone: str | None = None
    precision: int | None = None
    scale: int | None = None
    shape: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.name not in _SCALARS:
            raise ValueError(f"unsupported scalar dtype {self.name!r}")
        if not isinstance(self.shape, (list, tuple)) or any(
            type(dim) is not int or dim <= 0 for dim in self.shape
        ):
            raise ValueError("array shape must contain positive integer dimensions")
        if (
            self.shape
            and self.name not in _INTEGER_WIDTHS
            and self.name not in {"float16", "float32", "float64"}
        ):
            raise ValueError("array elements must have an integer or floating-point dtype")
        if isinstance(self.shape, list):
            object.__setattr__(self, "shape", tuple(self.shape))
        if self.name == "timestamp":
            if self.unit not in {"s", "ms", "us", "ns"} or self.timezone != "UTC":
                raise ValueError("timestamp dtype requires unit in s/ms/us/ns and timezone='UTC'")
        elif self.unit is not None or self.timezone is not None:
            raise ValueError(f"{self.name} does not accept time parameters")
        if self.name.startswith("decimal"):
            limit = 38 if self.name == "decimal128" else 76
            if (
                type(self.precision) is not int
                or not 1 <= self.precision <= limit
                or type(self.scale) is not int
                or not -self.precision <= self.scale <= self.precision
            ):
                raise ValueError(
                    f"{self.name} requires precision in [1, {limit}] and a valid scale"
                )
        elif self.precision is not None or self.scale is not None:
            raise ValueError(f"{self.name} does not accept decimal parameters")

    @property
    def integer(self) -> bool:
        """Whether this is a signed or unsigned integer type."""
        return not self.shape and self.name in _INTEGER_WIDTHS

    @property
    def numeric(self) -> bool:
        """Whether ``ZScore`` and ``Buckets`` accept it: integers, floats and decimals."""
        return not self.shape and (
            self.integer
            or self.name in {"float16", "float32", "float64", "decimal128", "decimal256"}
        )

    @property
    def temporal(self) -> bool:
        """Whether it can be compared with an anchor time: ``timestamp`` or ``date32``."""
        return self.name in {"timestamp", "date32"}

    @property
    def element_dtype(self) -> DType:
        """The scalar type of one array element."""
        return replace(self, shape=()) if self.shape else self

    def to_dict(self) -> dict[str, Any]:
        """Storage metadata for this dtype, preserving existing scalar declarations."""
        values = asdict(self)
        if self.shape:
            values["shape"] = list(self.shape)
        else:
            del values["shape"]
        return values

    def _invalid_value(self, value: Any, path: str) -> ValueError:
        return ValueError(f"{path}: {value!r} is not a valid {self} value")

    def normalize(self, value: Any, *, path: str = "value") -> Any:
        """Validate one nullable stored value and apply its storage normalization."""

        if value is None:
            return None
        if self.shape:
            if not isinstance(value, (tuple, list)) or len(value) != prod(self.shape):
                raise ValueError(
                    f"{path}: expected {prod(self.shape)} elements for array shape {self.shape}"
                )
            if any(item is None for item in value):
                raise ValueError(f"{path}: array elements cannot be null")
            element = self.element_dtype
            return tuple(element.normalize(item, path=path) for item in value)
        if self.integer:
            width, signed = _INTEGER_WIDTHS[self.name]
            minimum = -(1 << (width - 1)) if signed else 0
            maximum = (1 << (width - int(signed))) - 1
            if type(value) is not int or not minimum <= value <= maximum:
                raise self._invalid_value(value, path)
            return value
        if self.name == "bool":
            if type(value) is not bool:
                raise self._invalid_value(value, path)
            return value
        if self.name.startswith("float"):
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise self._invalid_value(value, path)
            try:
                result = float(value)
                if self.name == "float16":
                    result = struct.unpack("!e", struct.pack("!e", result))[0]
                elif self.name == "float32":
                    result = struct.unpack("!f", struct.pack("!f", result))[0]
            except (OverflowError, struct.error) as exc:
                raise self._invalid_value(value, path) from exc
            return result
        if self.name == "string":
            if not isinstance(value, str):
                raise self._invalid_value(value, path)
            return value
        if self.name == "bytes":
            if not isinstance(value, bytes):
                raise self._invalid_value(value, path)
            return value
        if self.name == "date32":
            if not isinstance(value, dt.date) or isinstance(value, dt.datetime):
                raise self._invalid_value(value, path)
            return value
        if self.name == "timestamp":
            if self.unit == "s" and (type(value) is int or isinstance(value, dt.datetime)):
                # Keep ordinary whole-second normalization on its existing path.
                try:
                    seconds = value if type(value) is int else _timestamp_seconds(value)
                    return dt.datetime(1970, 1, 1, tzinfo=dt.UTC) + dt.timedelta(seconds=seconds)
                except (OverflowError, ValueError) as exc:
                    raise self._invalid_value(value, path) from exc
            import pyarrow as pa
            import pyarrow.compute as pc

            if type(value) is not int and not isinstance(value, (dt.datetime, pa.TimestampScalar)):
                raise self._invalid_value(value, path)
            try:
                if type(value) is int:
                    scalar = pa.scalar(value, type=self.to_arrow())
                else:
                    scalar = (
                        value
                        if isinstance(value, pa.TimestampScalar)
                        else pa.scalar(
                            value,
                            type=pa.timestamp(
                                "ns" if getattr(value, "nanosecond", 0) else "us", tz="UTC"
                            ),
                        )
                    )
                    scalar = pc.cast(
                        pc.ceil_temporal(
                            _strip_utc_timezone(scalar),
                            unit={
                                "s": "second",
                                "ms": "millisecond",
                                "us": "microsecond",
                                "ns": "nanosecond",
                            }[self.unit],
                        ),
                        self.to_arrow(),
                    )
                return _arrow_scalar_value(scalar)
            except (OverflowError, ValueError) as exc:
                # Arrow's timestamp repr resolves the timezone. Report the ticks directly.
                if isinstance(value, pa.TimestampScalar):
                    value = f"{value.value} ticks ({value.type})"
                raise self._invalid_value(value, path) from exc
        if not isinstance(value, Decimal) or not value.is_finite():
            raise self._invalid_value(value, path)
        with localcontext() as context:
            context.prec = max(100, self.precision + abs(self.scale) + 1)
            scaled = value.scaleb(self.scale)
            if scaled != scaled.to_integral_value() or abs(scaled) >= 10**self.precision:
                raise self._invalid_value(value, path)
        return value

    def to_arrow(self) -> Any:
        """Return the corresponding Arrow type without importing Arrow at startup."""

        import pyarrow as pa

        if self.shape:
            return pa.list_(self.element_dtype.to_arrow(), prod(self.shape))
        if self.name == "timestamp":
            return pa.timestamp(self.unit, tz=self.timezone)
        if self.name.startswith("decimal"):
            return getattr(pa, self.name)(self.precision, self.scale)
        return {"bytes": pa.binary, "string": pa.string, "bool": pa.bool_}.get(
            self.name, getattr(pa, self.name, None)
        )()

    @classmethod
    def from_arrow(cls, value: Any, *, shape: tuple[int, ...] = ()) -> DType:
        """Resolve Arrow metadata, using an explicit shape for variable-size lists."""

        import pyarrow as pa

        if (
            pa.types.is_list(value)
            or pa.types.is_large_list(value)
            or pa.types.is_fixed_size_list(value)
        ):
            if not (
                pa.types.is_integer(value.value_type) or pa.types.is_floating(value.value_type)
            ):
                raise ValueError(f"unsupported array element type {value.value_type}")
            if pa.types.is_fixed_size_list(value):
                if shape and prod(shape) != value.list_size:
                    raise ValueError(
                        f"array shape {shape} does not match physical list width {value.list_size}"
                    )
                shape = shape or (value.list_size,)
            elif not shape:
                raise ValueError(f"variable-size {value} requires an explicit array shape")
            return replace(cls.from_arrow(value.value_type), shape=shape)
        if shape:
            raise ValueError(f"array shape {shape} requires a physical numeric list, got {value}")
        if pa.types.is_timestamp(value):
            return cls("timestamp", unit="s", timezone="UTC")
        if pa.types.is_decimal(value):
            return cls(f"decimal{value.bit_width}", precision=value.precision, scale=value.scale)
        if pa.types.is_string(value) or pa.types.is_large_string(value):
            return cls("string")
        if pa.types.is_binary(value) or pa.types.is_large_binary(value):
            return cls("bytes")
        if pa.types.is_boolean(value):
            return cls("bool")
        if pa.types.is_date32(value):
            return cls("date32")
        name = str(value)
        if name in _SCALARS:
            return cls(name)
        if pa.types.is_float16(value):
            return cls("float16")
        if pa.types.is_float32(value):
            return cls("float32")
        if pa.types.is_float64(value):
            return cls("float64")
        raise ValueError(f"unsupported physical scalar dtype {value}")

    def validate_array(self, values: pa.Array | pa.ChunkedArray, *, path: str = "value") -> None:
        """Check the storage type, row widths and child validity of a numeric array column."""
        import pyarrow as pa
        import pyarrow.compute as pc

        physical = self.from_arrow(values.type, shape=self.shape)
        if not self.shape or physical != self:
            raise ValueError(f"{path}: declared {self}, physical array type {values.type}")
        chunks = values.chunks if isinstance(values, pa.ChunkedArray) else (values,)
        width = prod(self.shape)
        for chunk in chunks:
            if not pa.types.is_fixed_size_list(chunk.type):
                matches = pc.equal(pc.list_value_length(chunk), width)
                if pc.all(matches).as_py() is False:
                    raise ValueError(
                        f"{path}: expected {width} elements per row for array shape {self.shape}"
                    )
            # A sliced list can reference a larger child array. Flattening
            # restricts validation to the visible elements in non-null rows.
            if chunk.values.null_count and pc.list_flatten(chunk).null_count:
                raise ValueError(f"{path}: array elements cannot be null")


def arrow_float64(values: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    """Cast to float64, rounding decimals exactly as ``float(Decimal)`` does.

    Arrow's direct decimal cast is not correctly rounded; its decimal text parse is.
    """

    import pyarrow as pa
    import pyarrow.compute as pc

    if pa.types.is_decimal(values.type):
        values = pc.cast(values, pa.string())
    return pc.cast(values, pa.float64(), safe=False)


def _arrow_scalar_value(value: Any) -> Any:
    """Keep nanoseconds that Python datetime cannot represent, without pandas."""
    import pyarrow as pa

    if not value.is_valid:
        return None
    if isinstance(value, pa.TimestampScalar) and value.type.unit == "ns":
        if value.value % 1000:
            return value
        return value.cast(pa.timestamp("us", tz=value.type.tz)).as_py()
    if isinstance(value, (pa.ListScalar, pa.LargeListScalar, pa.FixedSizeListScalar)):
        return [_arrow_scalar_value(item) for item in value.values]
    return value.as_py()


def _arrow_values(values: Any) -> list[Any]:
    """Use ordinary Arrow conversion except for lossless nanosecond values."""
    import pyarrow as pa

    dtype = values.type
    while (
        pa.types.is_list(dtype)
        or pa.types.is_large_list(dtype)
        or pa.types.is_fixed_size_list(dtype)
    ):
        dtype = dtype.value_type
    if pa.types.is_timestamp(dtype) and dtype.unit == "ns":
        return [_arrow_scalar_value(value) for value in values]
    return values.to_pylist()
