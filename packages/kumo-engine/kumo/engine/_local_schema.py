# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local graph schemas, without exposing filesystem sources to hosted APIs."""

from dataclasses import dataclass as plain_dataclass
from typing import Dict, Literal, Optional, Union

from kumoapi.graph import GraphDefinition as HostedGraphDefinition
from kumoapi.source_table import (
    FileType,
    LocalFileSourceTable,
    SourceTableType,
)
from kumoapi.table import TableDefinition as HostedTableDefinition
from kumoapi.typing import _FORBID_EXTRA_CONFIG
from pydantic import Field
from pydantic.dataclasses import dataclass


@dataclass(frozen=True, config=_FORBID_EXTRA_CONFIG)
class HFSourceTable:
    uri: str
    file_type: FileType = FileType.PARQUET
    data_source_type: Literal['HF'] = 'HF'


LocalSourceTableType = Union[SourceTableType, LocalFileSourceTable,
                             HFSourceTable]


@dataclass(config=_FORBID_EXTRA_CONFIG)
class TableDefinition(HostedTableDefinition):
    source_table: LocalSourceTableType = Field(discriminator='data_source_type')


@dataclass(config=_FORBID_EXTRA_CONFIG)
class GraphDefinition(HostedGraphDefinition):
    tables: Dict[str, Union[TableDefinition, HostedTableDefinition]]


@plain_dataclass(frozen=True)
class FileConnectorConfig:
    root_dir: str


@plain_dataclass(frozen=True)
class HFConnectorConfig:
    root_dir: Optional[str]
