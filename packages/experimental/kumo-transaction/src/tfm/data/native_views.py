# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded physical source prefixes for exclusive and precomputed train splits."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as arrow_compute
import pyarrow.parquet as pq

from tfm.contracts.errors import SchemaError
from tfm.contracts.table_source import TableSource
from tfm.data.native_source import EVENT_US, KEY_ORDER

pc: Any = arrow_compute


@dataclass(frozen=True)
class SourceRows:
    """Select source rows once, independently of prediction-anchor multiplicity."""

    before_us: int | None = None
    partition_column: str | None = None
    partitions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.partition_column is None) != (not self.partitions):
            raise ValueError("Source partition selection requires a column and allowed values")


def source_view(
    source: TableSource, rules: Mapping[str, SourceRows], directory: Path
) -> TableSource:
    """Keep original normalized row IDs; never copy rows per prediction window."""
    if set(rules) - set(source.files):
        raise SchemaError("Native source view references an undeclared table")
    files = dict(source.files)
    directory.mkdir(parents=True, exist_ok=True)
    for ordinal, (name, rule) in enumerate(rules.items()):
        original = pq.ParquetFile(source.files[name])
        path = directory / f"table-{ordinal}.parquet"
        with pq.ParquetWriter(path, original.schema_arrow) as writer:
            for block in original.iter_batches(batch_size=4096):
                metadata = source.graph_metadata.get(name)
                event_column = EVENT_US if metadata is None else metadata.available_us
                writer.write_table(
                    pa.Table.from_batches(
                        [select_source_rows(block, rule, event_column=event_column)]
                    )
                )
        if pq.ParquetFile(path).metadata.num_rows == 0 and original.metadata.num_rows:
            # DiskGraph cannot index zero rows. Keep one unreachable physical
            # sentinel: its ID is outside the original registry and every
            # incoming ownership/FK is NULL. It cannot match an anchor or be
            # traversed from any real row. Anchor-only fitting never sees it.
            declaration = next(table for table in source.tables if table.name == name)
            clocks = {declaration.event_time, declaration.available_at}
            first = next(original.iter_batches(batch_size=1))
            sentinel = pa.Table.from_arrays(
                [
                    pa.array(
                        [
                            "__tfm_unreachable"
                            if pa.types.is_string(field.type)
                            else original.metadata.num_rows
                        ],
                        type=field.type,
                    )
                    if field.name == declaration.key[0]
                    else pa.array([0], type=field.type)
                    if field.name
                    == (
                        source.graph_metadata[name].canonical_order
                        if name in source.graph_metadata
                        else KEY_ORDER
                    )
                    else first.column(field.name)
                    if field.name in clocks
                    else pa.nulls(1, type=field.type)
                    for field in original.schema_arrow
                ],
                names=original.schema_arrow.names,
            )
            pq.write_table(sentinel, path)
        files[name] = path
    return replace(source, files=files)


def select_source_rows(
    block: pa.RecordBatch, rule: SourceRows, *, event_column: str = EVENT_US
) -> pa.RecordBatch:
    """Apply a physical row selector before constructing history associations."""
    selected = pa.array([True] * block.num_rows)
    if rule.before_us is not None:
        selected = pc.and_(selected, pc.less(block.column(event_column), rule.before_us))
    if rule.partition_column is not None:
        selected = pc.and_(
            selected,
            pc.is_in(block.column(rule.partition_column), value_set=pa.array(rule.partitions)),
        )
    return block.filter(selected)
