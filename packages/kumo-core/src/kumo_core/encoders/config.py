# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import base64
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
        target_dtype: Base64-encoded Arrow IPC schema containing the target field.
    """

    col_name: str
    encoder: EncoderType
    target_dtype: str | None = None

    @property
    def arrow_dtype(self) -> pa.DataType | None:
        """Return the saved Arrow target type, or None for legacy configurations.

        Raises:
            ValueError: If the saved type is not a valid target-field schema.
        """
        if self.target_dtype is None:
            return None
        try:
            encoded = base64.b64decode(self.target_dtype, validate=True)
            schema = pa.ipc.read_schema(pa.BufferReader(encoded))
        except (ValueError, pa.ArrowInvalid, OSError) as error:
            raise ValueError("Invalid saved target dtype metadata") from error
        if len(schema) != 1 or schema.names != ["target"]:
            raise ValueError("Invalid saved target dtype metadata")
        return schema.field(0).type

    def record_dtype(self, dtype: pa.DataType) -> None:
        """Persist a target type using Arrow's lossless schema representation.

        Args:
            dtype: Physical target type, including list element types.
        """
        schema = pa.schema([pa.field("target", dtype)])
        self.target_dtype = base64.b64encode(schema.serialize()).decode("ascii")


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
