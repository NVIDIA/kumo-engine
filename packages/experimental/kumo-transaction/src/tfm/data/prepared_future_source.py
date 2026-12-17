# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read existing normalized graph files for fixed-window future targets."""

from __future__ import annotations

import importlib
import sqlite3
from collections.abc import Mapping
from contextlib import AbstractContextManager
from glob import escape
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as arrow_compute
import pyarrow.parquet as pq

from tfm.contracts.errors import SchemaError
from tfm.contracts.graph import STATIC_TIME
from tfm.contracts.relational import RelationalForeignKey
from tfm.contracts.table_source import TableSource
from tfm.data._native_keys import key_columns
from tfm.data.native_source import (
    NativeSourceFiles,
    _clocks,
    _key,
    file_sha256,
    source_entity_id,
    source_key_values,
    validate_feature_bindings,
)
from tfm.data.native_spec import native_schema
from tfm.extras.kumo_pytorch import native_api

pc: Any = arrow_compute
SECOND = 1_000_000


class PreparedFutureSource(AbstractContextManager["PreparedFutureSource"]):
    """Bind a staged native graph and SSL anchors without renormalizing its tables.

    `source` describes the normalized Parquet files. The original key columns
    remain in those files and are required for label tie order and anchor checks.
    SQLite stores the selected anchors, their root identities, and target outputs.
    """

    def __init__(
        self,
        source: TableSource,
        directory: Path,
        *,
        root: str,
        anchors: Path,
        splits: tuple[str, ...],
        original_keys: Mapping[str, tuple[str, ...]],
        snapshot: Any = None,
        binary_categorical: frozenset[tuple[str, str]] = frozenset(),
        block_size: int = 65_536,
    ) -> None:
        validate_feature_bindings(source)
        table_names = {
            t.name
            for t in source.tables
            if t.role == "input"
            and (source.graph_numeric is None or t.name in source.graph_numeric)
        }
        if root not in table_names or not table_names <= original_keys.keys():
            raise ValueError("Prepared labels require original key columns for every graph table")
        if block_size < 1 or not splits or len(set(splits)) != len(splits):
            raise ValueError(
                "Prepared labels require a positive block size and distinct SSL splits"
            )
        if source.ownership_versions is not None or any(
            role.available_at is not None for role in source.relationships
        ):
            raise ValueError("Prepared labels require fixed-FK bindings to normalized rows")
        self.original = self.source = source
        self.tables = {table.name: table for table in source.tables if table.name in table_names}
        if any(
            name not in self.tables or alias not in self.tables[name].categorical
            for name, alias in binary_categorical
        ):
            raise ValueError("Binary coercion requires a declared categorical field")
        self.original_keys = {name: tuple(original_keys[name]) for name in self.tables}
        if any(not keys for keys in self.original_keys.values()):
            raise ValueError("Prepared labels require nonempty original keys")
        self.root = root
        self.snapshot = snapshot
        self.binary_categorical = binary_categorical
        self.block_size = block_size
        self.directory = directory
        self.counts = {
            name: pq.ParquetFile(source.files[name]).metadata.num_rows for name in self.tables
        }
        self._stats = {
            path: NativeSourceFiles._snapshot_stat(path)
            for path in {anchors, *(source.files[name] for name in self.tables)}
        }
        self.source_identity = {name: file_sha256(source.files[name]) for name in self.tables}
        if snapshot is not None:
            self._validate_snapshot(snapshot)
        self.assert_direct_sources()

        directory.mkdir(parents=True, exist_ok=True)
        database = directory / "keys.sqlite"
        try:
            database.touch(exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(
                f"Prepared label directory already has a registry: {directory}"
            ) from exc
        try:
            self.connection = sqlite3.connect(database)
        except BaseException:
            database.unlink()
            raise
        try:
            self.connection.execute(
                "CREATE TABLE anchors (sample_id TEXT PRIMARY KEY,root INTEGER,cutoff INTEGER,split TEXT)"
            )
            self.connection.execute(
                "CREATE TABLE identities (table_name TEXT,source_key TEXT,code INTEGER,"
                "PRIMARY KEY(table_name,code))"
            )
            self._root_keys = self._encoded_keys(root)
            self._register_anchors(anchors, splits)
            self.assert_direct_sources()
            self.connection.commit()
        except BaseException:
            self.close()
            database.unlink()
            raise

    def _validate_snapshot(self, snapshot: Any) -> None:
        # Match the same schema, Parquet paths and file stats that native
        # ingest bound. Feature roles can change if storage stays identical.
        api = native_api()
        schema = native_schema(self.source)
        dataset = api.Dataset(
            {t.name: api.Parquet(escape(str(self.source.files[t.name]))) for t in schema.tables}
        )
        materialization = importlib.import_module("kumo.pytorch.materialization")
        index = materialization._DiskGraphIndex.open(snapshot.index_path)
        index.validate_binding(schema, dataset)

    def _encoded_keys(self, name: str) -> pa.ChunkedArray:
        path = self.source.files[name]
        keys = self.original_keys[name]
        return pa.chunked_array(
            [
                pc.cast(key_columns(block, keys, f"{name}.key", _key)[0], pa.large_string())
                for block in pq.ParquetFile(path).iter_batches(
                    columns=list(keys), batch_size=self.block_size
                )
            ],
            type=pa.large_string(),
        )

    def _register_anchors(self, path: Path, splits: tuple[str, ...]) -> None:
        parquet = pq.ParquetFile(path)
        fields = ["sample_id", "root", "cutoff", "split", "entity_id"]
        if "view" in parquet.schema_arrow.names:
            fields.append("view")
        for block in parquet.iter_batches(columns=fields, batch_size=self.block_size):
            block = block.filter(pc.is_in(block.column("split"), value_set=pa.array(splits)))
            if not block.num_rows:
                continue
            cutoffs = _clocks(block, "cutoff", "prepared future anchor").to_pylist()
            identities, anchors = [], []
            for row, cutoff in zip(block.to_pylist(), cutoffs, strict=True):
                if row.get("view", "full") != "full":
                    raise SchemaError("Prepared future anchors must use the full source view")
                code = row["root"]
                if type(code) is not int or not 0 <= code < len(self._root_keys):
                    raise SchemaError("Prepared future anchor has an invalid root row ID")
                key = self._root_keys[code].as_py()
                if (
                    not isinstance(row["sample_id"], str)
                    or not row["sample_id"]
                    or source_entity_id(source_key_values(key)) != row["entity_id"]
                ):
                    raise SchemaError("Prepared future anchor identity differs from its source")
                identities.append((self.root, key, code))
                anchors.append((row["sample_id"], code, cutoff // SECOND, row["split"]))
            self.connection.executemany(
                "INSERT OR IGNORE INTO identities VALUES (?,?,?)", identities
            )
            self.connection.executemany("INSERT INTO anchors VALUES (?,?,?,?)", anchors)
        windows = self.connection.execute("SELECT DISTINCT cutoff FROM anchors").fetchall()
        present_splits = {
            row[0] for row in self.connection.execute("SELECT DISTINCT split FROM anchors")
        }
        if len(windows) != 1 or present_splits != set(splits):
            raise ValueError(
                "Prepared future labels require one fixed cutoff and nonempty SSL splits"
            )
        if self.connection.execute(
            "SELECT 1 FROM anchors GROUP BY root,cutoff HAVING count(DISTINCT split)>1 LIMIT 1"
        ).fetchone():
            raise SchemaError("Prepared future root/cutoff cannot cross SSL splits")

    def table_index(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read and validate physical row positions, clocks and lexical key ranks."""
        table, size = self.tables[name], self.counts[name]
        key = table.key[0]
        if len(table.key) != 1:
            raise SchemaError(f"{name}: prepared graph requires one physical row ID")
        columns = list(dict.fromkeys(c for c in (key, table.event_time, table.available_at) if c))
        event = np.full(size, STATIC_TIME, dtype=np.int64)
        available = event.copy()
        start = 0
        for block in pq.ParquetFile(self.source.files[name]).iter_batches(
            columns=columns, batch_size=self.block_size
        ):
            end = start + block.num_rows
            ids = block.column(key)
            if (
                ids.type != pa.int64()
                or ids.null_count
                or not np.array_equal(ids.to_numpy(), np.arange(start, end))
            ):
                raise SchemaError(f"{name}: prepared row IDs must match physical row order")
            if not table.immutable:
                assert table.event_time is not None and table.available_at is not None
                event[start:end] = _clocks(block, table.event_time, f"{name}.event_time").to_numpy()
                available[start:end] = _clocks(
                    block, table.available_at, f"{name}.available_at"
                ).to_numpy()
            start = end
        if start != size or np.any(available < event):
            raise SchemaError(f"{name}: prepared row count or clock ordering changed")

        keys = self._root_keys if name == self.root else self._encoded_keys(name)
        order = pc.sort_indices(keys).to_numpy()
        sorted_keys = pc.take(keys, order)
        if len(keys) != size or pc.any(pc.equal(sorted_keys[:-1], sorted_keys[1:])).as_py():
            raise SchemaError(f"{name}: prepared original row keys must be unique")
        ranks = np.empty(size, dtype=np.int64)
        ranks[order] = np.arange(size)
        return event, available, ranks

    def role_index(
        self, role: RelationalForeignKey, child_available: np.ndarray, end: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(role.columns) != 1:
            raise SchemaError(f"{role.name}: prepared FK must bind normalized row IDs")
        column = role.columns[0]
        source = pq.ParquetFile(self.source.files[role.child])
        foreign = source.read(columns=[column])[column]
        if foreign.type != pa.int64() or len(foreign) != len(child_available):
            raise SchemaError(f"{role.name}: prepared FK row count or storage differs")
        codes = pc.fill_null(foreign, -1).to_numpy()
        observed = foreign.is_valid().to_numpy(zero_copy_only=False)
        if np.any(observed & ((codes < 0) | (codes >= self.counts[role.parent]))):
            raise SchemaError(f"{role.name}: prepared FK is outside the parent row range")
        children = np.flatnonzero(observed & (child_available <= end))
        return codes[children], children, child_available[children]

    def assert_direct_sources(self) -> None:
        for path, expected in self._stats.items():
            if NativeSourceFiles._snapshot_stat(path) != expected:
                raise SchemaError(f"{path.name}: prepared source snapshot changed")

    def close(self) -> None:
        self.connection.close()

    def __exit__(self, *args: Any) -> None:
        self.close()
