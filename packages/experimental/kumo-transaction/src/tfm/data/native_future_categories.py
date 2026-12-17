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
from tfm.data.prepared_future_source import PreparedFutureSource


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
    def __init__(
        self, source: NativeSourceFiles | PreparedFutureSource, tables: Iterable[RelationalTable]
    ) -> None:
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
            "indices_blob BLOB, values_blob BLOB)"
        )
        self.source = source
        self.tables = tuple(tables)
        self._registered = False
        binary = (
            source.binary_categorical if isinstance(source, PreparedFutureSource) else frozenset()
        )
        for table in self.tables:
            schema = pq.ParquetFile(source.source.files[table.name]).schema_arrow
            for alias, column in table.categorical.items():
                dtype = schema.field(column).type
                if not self._category_type(dtype) and not (
                    (table.name, alias) in binary and pa.types.is_floating(dtype)
                ):
                    raise ValueError(
                        f"{table.name}.{alias}: categorical targets require string, boolean, "
                        f"or integer columns, got {dtype}"
                    )
            self.fields[table.name] = tuple(table.categorical)

    def _register_values(self) -> None:
        """Populate the row-value SQL table only for the reference traversal."""
        if self._registered:
            return
        source = self.source
        source.assert_direct_sources()
        for table in self.tables:
            columns = table.categorical
            if not columns:
                continue
            parquet = pq.ParquetFile(source.source.files[table.name])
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
        self._registered = True

    def insert(self, sample_id: str, counts: Iterable[tuple[str, str, int]]) -> None:
        self.db.executemany(
            "INSERT INTO future_category_counts VALUES (?,?,?,?)",
            ((sample_id, group, value, count) for group, value, count in counts),
        )

    @staticmethod
    def _category_type(dtype: pa.DataType) -> bool:
        if pa.types.is_dictionary(dtype):
            dtype = dtype.value_type
        return (
            pa.types.is_string(dtype)
            or pa.types.is_large_string(dtype)
            or pa.types.is_boolean(dtype)
            or pa.types.is_integer(dtype)
        )

    def collect(self, sample_id: str, prefix: str, table: str) -> None:
        self._register_values()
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
        self._stops = np.cumsum(self.widths, dtype=np.int64)
        self._materialize_vectors()

    def _materialize_vectors(self) -> None:
        offset = 0
        layout: dict[str, tuple[int, Mapping[str, int]]] = {}
        for vocabulary in self.vocabularies:
            stop = offset + len(vocabulary.categories) + 1
            layout[vocabulary.group] = (
                stop - 1,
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
                indices: list[int] = []
                values: list[float] = []
                for group, members in groupby(entries, key=lambda row: row[1]):
                    if group not in layout:
                        continue
                    unseen, slots = layout[group]
                    counts: dict[int, int] = {}
                    for _, _, value, count in members:
                        slot = slots.get(value, unseen)
                        counts[slot] = counts.get(slot, 0) + count
                    total = sum(counts.values())
                    indices.extend(counts)
                    values.extend(count / total for count in counts.values())
                self.db.execute(
                    "INSERT INTO future_category_vectors VALUES (?,?,?)",
                    (
                        sample_id,
                        np.asarray(indices, dtype=np.int64).tobytes(),
                        np.asarray(values, dtype=np.float32).tobytes(),
                    ),
                )

    def read(
        self, reader: sqlite3.Connection, sample_ids: tuple[str, ...]
    ) -> tuple[Tensor, Tensor]:
        """Expand only the requested minibatch; disk rows contain nonzero entries."""
        values = np.zeros((len(sample_ids), int(self._stops[-1])), dtype=np.float32)
        valid = np.zeros_like(values, dtype=np.bool_)
        for i, sample_id in enumerate(sample_ids):
            row = reader.execute(
                "SELECT indices_blob,values_blob FROM future_category_vectors WHERE sample_id=?",
                (sample_id,),
            ).fetchone()
            if row is None:
                raise ValueError("Categorical future vector is missing for the requested anchor")
            indices = np.frombuffer(row[0], dtype=np.int64)
            values[i, indices] = np.frombuffer(row[1], dtype=np.float32)
            groups = np.unique(np.searchsorted(self._stops, indices, side="right"))
            for group in groups:
                start = 0 if group == 0 else self._stops[group - 1]
                valid[i, start : self._stops[group]] = True
        return torch.from_numpy(values), torch.from_numpy(valid)

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(len(group.categories) + 1 for group in self.vocabularies)

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(column for group in self.vocabularies for column in group.columns)
