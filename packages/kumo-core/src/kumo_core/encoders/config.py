# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Iterable
from dataclasses import field
from typing import Literal

import pyarrow as pa
from kumoapi.encoder import EncoderType
from pydantic import model_validator
from pydantic.dataclasses import dataclass


@dataclass
class TargetEncoderConfig:
    """Fitted target configuration with an optional persisted physical Arrow type.

    Args:
        col_name: Logical target column name.
        encoder: Fitted target encoder configuration and statistics.
        target_dtype: Arrow scalar alias or tagged JSON array for a container type.
    """

    col_name: str
    encoder: EncoderType
    target_dtype: str | list[str | int | bool] | None = None

    @property
    def arrow_dtype(self) -> pa.DataType | None:
        """Return the saved Arrow target type, or None for legacy configurations.

        Raises:
            ValueError: If the saved type is not a valid alias or tagged container.
        """
        if self.target_dtype is None:
            return None
        encoded = self.target_dtype
        try:
            if isinstance(encoded, str):
                return pa.type_for_alias(encoded)
            if len(encoded) == 2 and isinstance(encoded[1], str):
                item = pa.type_for_alias(encoded[1])
                if encoded[0] == "list":
                    return pa.list_(item)
                if encoded[0] == "large_list":
                    return pa.large_list(item)
            if (
                len(encoded) == 3
                and encoded[0] == "fixed_size_list"
                and isinstance(encoded[1], str)
                and type(encoded[2]) is int
                and encoded[2] >= 0
            ):
                return pa.list_(pa.type_for_alias(encoded[1]), encoded[2])
            if (
                len(encoded) == 4
                and encoded[0] == "dictionary"
                and isinstance(encoded[1], str)
                and isinstance(encoded[2], str)
                and type(encoded[3]) is bool
            ):
                return pa.dictionary(
                    pa.type_for_alias(encoded[1]),
                    pa.type_for_alias(encoded[2]),
                    ordered=encoded[3],
                )
        except (ValueError, TypeError) as error:
            raise ValueError("Invalid saved target dtype metadata") from error
        raise ValueError("Invalid saved target dtype metadata")

    def record_dtype(self, dtype: pa.DataType) -> None:
        """Persist a target type as a scalar alias or compact tagged JSON array.

        Args:
            dtype: Physical target type, including list element types.

        Raises:
            ValueError: If a component type has no round-trippable Arrow alias.
        """
        if pa.types.is_dictionary(dtype):
            self.target_dtype = [
                "dictionary",
                _dtype_alias(dtype.index_type),
                _dtype_alias(dtype.value_type),
                dtype.ordered,
            ]
        elif pa.types.is_fixed_size_list(dtype):
            self.target_dtype = [
                "fixed_size_list",
                _dtype_alias(dtype.value_type),
                dtype.list_size,
            ]
        elif pa.types.is_large_list(dtype):
            self.target_dtype = ["large_list", _dtype_alias(dtype.value_type)]
        elif pa.types.is_list(dtype):
            self.target_dtype = ["list", _dtype_alias(dtype.value_type)]
        else:
            self.target_dtype = _dtype_alias(dtype)


def _dtype_alias(dtype: pa.DataType) -> str:
    """Require a readable Arrow alias that reconstructs the exact component type."""
    alias = str(dtype)
    try:
        restored = pa.type_for_alias(alias)
    except ValueError as error:
        raise ValueError(f"Unsupported target dtype metadata: {dtype}") from error
    if restored != dtype:
        raise ValueError(f"Unsupported target dtype metadata: {dtype}")
    return alias


@dataclass(repr=False)
class EncodersConfig:
    # Mapping from table and column name to the encoder:
    encoders: dict[str, dict[str, EncoderType]] = field(default_factory=dict)

    # The target encoder of the training table (optional):
    target: TargetEncoderConfig | None = None
    schema_version: Literal[1, 2] = 2

    @model_validator(mode="before")
    @classmethod
    def _legacy_schema_version(cls, value: object) -> object:
        """Treat unversioned saved encoder metadata as version 1."""
        if isinstance(value, dict) and "schema_version" not in value:
            return {**value, "schema_version": 1}
        return value

    def __getitem__(self, table_name: str) -> dict[str, EncoderType]:
        if table_name not in self.encoders:
            self.encoders[table_name] = {}
        return self.encoders[table_name]

    def __setitem__(
        self,
        table_name: str,
        encoders: dict[str, EncoderType],
    ) -> None:
        self.encoders[table_name] = encoders

    def __contains__(
        self,
        table_name: str,
    ) -> bool:
        return table_name in self.encoders

    def keys(self) -> Iterable[str]:
        return self.encoders.keys()

    def values(self) -> Iterable[dict[str, EncoderType]]:
        return self.encoders.values()

    def items(self) -> Iterable[tuple[str, dict[str, EncoderType]]]:
        return self.encoders.items()

    def __repr__(self) -> str:
        col_encoders_repr = {
            table_name: "\n".join(
                [
                    f"      {col_name}: {encoder},"
                    for col_name, encoder in encoders.items()
                ]
            )
            for table_name, encoders in self.items()
        }
        encoders_repr = "\n".join(
            [
                f"    {table_name}: {{\n{encoders}\n    }},\n"
                for table_name, encoders in col_encoders_repr.items()
            ]
        )
        target_repr = None
        if self.target is not None:
            target_repr = f"({self.target.col_name}, {self.target.encoder})"

        return (
            f"{self.__class__.__name__}(\n"
            f"  encoders={{\n"
            f"{encoders_repr}"
            f"  }},\n"
            f"  target={target_repr},\n"
            f")"
        )
