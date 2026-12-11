# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Counts and train-only vocabularies for native future categorical terminals."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import groupby

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import Tensor

from tfm.contracts.relational import RelationalTable
from tfm.data.native_source import NativeSourceFiles


@dataclass(frozen=True)
class CategoryVocabulary:
    group: str
    categories: tuple[str, ...]

    @property
    def columns(self) -> tuple[str, ...]:
        return (
            *(f"{self.group}/category-{index}" for index in range(len(self.categories))),
            f"{self.group}/unseen",
        )


class NativeFutureCategories:
    def __init__(self, source: NativeSourceFiles, tables: Iterable[RelationalTable]) -> None:
        self.db = source.connection
        self.fields: dict[str, tuple[str, ...]] = {}
        self.vocabularies: tuple[CategoryVocabulary, ...] = ()
        self.db.execute(
            "CREATE TABLE future_category_values (table_name TEXT, code INTEGER, "
            "field TEXT, value TEXT, PRIMARY KEY(table_name,code,field))"
        )
        self.db.execute(
            "CREATE TABLE future_category_counts (sample_id TEXT, output_group TEXT, "
            "value TEXT, n INTEGER, PRIMARY KEY(sample_id,output_group,value))"
        )
        self.db.execute(
            "CREATE TABLE future_category_vectors (sample_id TEXT PRIMARY KEY, "
            "values_blob BLOB, valid_blob BLOB)"
        )
        source.assert_direct_sources()
        for table in tables:
            parquet = pq.ParquetFile(source.source.files[table.name])
            columns = {
                alias: column
                for alias, column in table.categorical.items()
                if self._category_type(parquet.schema_arrow.field(column).type)
            }
            self.fields[table.name] = tuple(columns)
            if not columns:
                continue
            position = 0
            for block in parquet.iter_batches(
                batch_size=source.block_size, columns=list(dict.fromkeys(columns.values()))
            ):
                for alias, column in columns.items():
                    self.db.executemany(
                        "INSERT INTO future_category_values VALUES (?,?,?,?)",
                        (
                            (table.name, code, alias, str(value))
                            for code, value in enumerate(block.column(column).to_pylist(), position)
                            if value is not None
                        ),
                    )
                position += block.num_rows
            source.assert_direct_sources()
        self.db.commit()

    @staticmethod
    def _category_type(dtype: pa.DataType) -> bool:
        if pa.types.is_dictionary(dtype):
            dtype = dtype.value_type
        return (
            pa.types.is_string(dtype)
            or pa.types.is_large_string(dtype)
            or pa.types.is_boolean(dtype)
        )

    def collect(self, sample_id: str, prefix: str, table: str) -> None:
        for alias in self.fields[table]:
            group = f"{prefix}/categorical:{alias}"
            self.db.execute(
                "INSERT INTO future_category_counts SELECT ?,?,v.value,COUNT(*) "
                "FROM future_terminal t JOIN future_category_values v "
                "ON v.table_name=? AND v.code=t.code AND v.field=? GROUP BY v.value",
                (sample_id, group, table, alias),
            )

    def fit(self, splits: tuple[str, ...]) -> None:
        groups: dict[str, list[str]] = {}
        placeholders = ",".join("?" for _ in splits)
        for group, value in self.db.execute(
            "SELECT DISTINCT c.output_group,c.value FROM future_category_counts c "
            f"JOIN anchors a USING(sample_id) WHERE a.split IN ({placeholders}) "
            "ORDER BY c.output_group,c.value",
            splits,
        ):
            groups.setdefault(group, []).append(value)
        self.vocabularies = tuple(
            CategoryVocabulary(group, tuple(values))
            for group, values in groups.items()
            if len(values) > 1
        )
        if not self.vocabularies:
            raise ValueError(
                "Categorical KL needs a future terminal group with multiple training categories"
            )
        self._materialize_vectors()

    def _materialize_vectors(self) -> None:
        offset = 0
        layout: dict[str, tuple[int, int, Mapping[str, int]]] = {}
        for vocabulary in self.vocabularies:
            stop = offset + len(vocabulary.categories) + 1
            layout[vocabulary.group] = (
                offset,
                stop,
                {value: i for i, value in enumerate(vocabulary.categories, offset)},
            )
            offset = stop
        with self.db:
            self.db.execute("DELETE FROM future_category_vectors")
            rows = self.db.execute(
                "SELECT v.sample_id,c.output_group,c.value,c.n FROM future_cache v "
                "LEFT JOIN future_category_counts c USING(sample_id) "
                "ORDER BY v.sample_id,c.output_group,c.value"
            )
            for sample_id, entries in groupby(rows, key=lambda row: row[0]):
                values = np.zeros(offset, dtype=np.float64)
                valid = np.zeros(offset, dtype=np.bool_)
                for _, group, value, count in entries:
                    if group in layout:
                        start, stop, slots = layout[group]
                        values[slots.get(value, stop - 1)] += count
                        valid[start:stop] = True
                for start, stop, _ in layout.values():
                    if valid[start]:
                        values[start:stop] /= values[start:stop].sum()
                self.db.execute(
                    "INSERT INTO future_category_vectors VALUES (?,?,?)",
                    (sample_id, values.astype(np.float32).tobytes(), valid.tobytes()),
                )

    def read(
        self, reader: sqlite3.Connection, sample_ids: tuple[str, ...]
    ) -> tuple[Tensor, Tensor]:
        values, valid = [], []
        for sample_id in sample_ids:
            row = reader.execute(
                "SELECT values_blob,valid_blob FROM future_category_vectors WHERE sample_id=?",
                (sample_id,),
            ).fetchone()
            if row is None:
                raise ValueError("Categorical future vector is missing for the requested anchor")
            values.append(torch.frombuffer(bytearray(row[0]), dtype=torch.float32))
            valid.append(torch.frombuffer(bytearray(row[1]), dtype=torch.bool))
        return torch.stack(values), torch.stack(valid)

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(len(group.categories) + 1 for group in self.vocabularies)

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(column for group in self.vocabularies for column in group.columns)
