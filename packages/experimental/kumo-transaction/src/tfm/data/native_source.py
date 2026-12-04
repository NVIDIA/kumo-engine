# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded source-table normalization, without histories or model minibatches.

Native graph tensors expose integer row identities. A disk-backed key registry
binds those identities to source primary/foreign keys once at ingestion. Clocks
remain separate from model features. Files contain one row per source row,
independently of the number of prediction anchors.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import AbstractContextManager
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as arrow_compute
import pyarrow.parquet as pq

from tfm.contracts.errors import SchemaError, UnsupportedCombinationError
from tfm.contracts.relational import RelationalTable
from tfm.contracts.schema import ensure_utc
from tfm.contracts.table_source import TableSource
from tfm.data._native_keys import dense_integer_order, key_columns
from tfm.data.validation.schema import PROHIBITED_INPUT_KEYS

ROW_ID = "__tfm_row_id"
AVAILABLE_US = "__tfm_available_us"
EVENT_US = "__tfm_event_us"
KEY_ORDER = "__tfm_key_order"
MAX_KEY_ORDER = 2**32 - 1

# Arrow populates compute functions dynamically.
pc: Any = arrow_compute


def _key(values: tuple[Any, ...], path: str) -> str:
    if not values or any(value is None for value in values):
        raise SchemaError(f"{path}: primary/foreign key contains a null component")
    encoded = []
    for value in values:
        if isinstance(value, datetime):
            if getattr(value, "nanosecond", 0):
                raise SchemaError(f"{path}: sub-microsecond timestamp keys are unsupported")
            value = {"__tfm_datetime__": ensure_utc(value).isoformat()}
        elif isinstance(value, date):
            value = {"__tfm_date__": value.isoformat()}
        elif not isinstance(value, (str, bool, int, float)):
            raise UnsupportedCombinationError(f"{path}: unsupported source key scalar")
        encoded.append(value)
    try:
        return json.dumps(encoded, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except ValueError as error:
        raise UnsupportedCombinationError(f"{path}: source keys require finite scalars") from error


def source_key_values(encoded: str) -> tuple[Any, ...]:
    """Decode persisted identity metadata, preserving date and timestamp types."""
    values = []
    for value in json.loads(encoded):
        if isinstance(value, dict):
            if set(value) == {"__tfm_date__"}:
                value = date.fromisoformat(value["__tfm_date__"])
            elif set(value) == {"__tfm_datetime__"}:
                raw = value["__tfm_datetime__"]
                if re.search(r"\.\d{6}\d*[1-9]", raw):
                    raise SchemaError("Sub-microsecond timestamp keys are unsupported")
                value = ensure_utc(datetime.fromisoformat(raw))
            else:
                raise SchemaError("Invalid persisted source identity scalar")
        values.append(value)
    return tuple(values)


def file_sha256(path: Path) -> str:
    """Fingerprint source/anchor files in bounded blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def source_entity_id(values: tuple[Any, ...]) -> str:
    """Display raw root keys consistently in native anchor and target metadata."""
    return str(values[0]) if len(values) == 1 else _key(values, "root.key")


def _clocks(batch: pa.RecordBatch, column: str, path: str) -> pa.Array:
    values = batch.column(column)
    if pa.types.is_date(values.type):
        values = pc.cast(values, pa.timestamp("us", tz="UTC"))
    if values.null_count or not pa.types.is_timestamp(values.type):
        raise SchemaError(f"{path}: clocks must be non-null UTC timestamps")
    if values.type.tz not in {"UTC", "+00:00"}:
        raise SchemaError(f"{path}: clock timezone must be UTC")
    units = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}
    raw = pc.cast(values, pa.int64())
    scale = units[values.type.unit]
    # Integer quotient/multiply avoids float rounding for nanosecond epochs.
    aligned = pc.equal(raw, pc.multiply(pc.divide(raw, scale), scale))
    if not pc.all(aligned).as_py():
        raise UnsupportedCombinationError(
            f"{path}: native retrieval requires whole-second clocks; select data.loader: python"
        )
    micros = pc.cast(pc.cast(values, pa.timestamp("us", tz="UTC")), pa.int64())
    # The pinned native temporal API uses integer-second windows. Reject rather
    # than round away ordering/availability at subsecond boundaries.
    seconds = pc.multiply(pc.floor(pc.divide(micros, 1_000_000)), 1_000_000)
    if not pc.all(pc.equal(micros, seconds)).as_py():
        raise UnsupportedCombinationError(
            f"{path}: native retrieval requires whole-second clocks; select data.loader: python"
        )
    return micros


def validate_feature_bindings(
    source: TableSource, *, extra_forbidden: frozenset[str] = frozenset()
) -> None:
    """Validate original metadata columns before key/FK normalization hides their names."""
    forbidden = PROHIBITED_INPUT_KEYS | {name.strip().casefold() for name in extra_forbidden}
    for table in source.tables:
        if table.role == "labels":
            continue
        metadata = {
            *table.key,
            table.event_time,
            table.available_at,
            *source.event_labels.get(table.name, ()),
        }
        if table.name in source.graph_metadata:
            declaration = source.graph_metadata[table.name]
            metadata.update((declaration.available_us, declaration.canonical_order))
        for role in source.relationships:
            if role.child == table.name:
                metadata.update(role.columns)
                metadata.add(role.available_at)
        structural = {name.strip().casefold() for name in metadata if name is not None}
        graph = {} if source.graph_numeric is None else source.graph_numeric.get(table.name, {})
        for mapping in (table.numeric, table.categorical, table.text, graph):
            for alias, column in mapping.items():
                if (
                    alias.strip().casefold() in forbidden
                    or column.strip().casefold() in forbidden | structural
                ):
                    raise SchemaError(
                        f"{table.name}.{column}: keys, clocks and label-derived fields cannot be model inputs"
                    )


class NativeSourceFiles(AbstractContextManager["NativeSourceFiles"]):
    """Normalize source files in bounded Arrow blocks and retain key state on disk.

    The caller owns ``directory`` and may persist it with a run. This object
    closes only its SQLite connection; it never removes caller-owned files.
    """

    def __init__(
        self,
        source: TableSource,
        directory: Path,
        *,
        block_size: int = 65_536,
        graph_only: bool = False,
    ) -> None:
        validate_feature_bindings(source)
        if block_size < 1:
            raise ValueError("Native source block_size must be positive")
        if source.ownership_versions is not None:
            raise UnsupportedCombinationError(
                "relationships.ownership_versions: native source traversal cannot preserve event-time versioned ownership; select data.loader: python"
            )
        source = replace(
            source, files={name: path.resolve(strict=True) for name, path in source.files.items()}
        )
        self.original, self.directory, self.block_size = source, directory, block_size
        self.graph_only = graph_only
        directory.mkdir(parents=True, exist_ok=True)
        database = directory / "keys.sqlite"
        if database.exists():
            raise ValueError(f"Native source directory already has a key registry: {directory}")
        self.connection = sqlite3.connect(database)
        try:
            # Keep registry/index pages hot without a cache proportional to source size.
            self.connection.execute("PRAGMA cache_size = -65536")
            self.connection.execute(
                "CREATE TABLE identities (table_name TEXT, source_key TEXT, code INTEGER, "
                "available_us INTEGER, event_us INTEGER, canonical_key TEXT, PRIMARY KEY(table_name,source_key), UNIQUE(table_name,code))"
            )
            self.connection.execute(
                "CREATE TABLE fanouts (role TEXT, parent INTEGER, degree INTEGER, PRIMARY KEY(role,parent))"
            )
            self.connection.execute(
                "CREATE TABLE links (role TEXT,parent INTEGER,child INTEGER,available_us INTEGER,PRIMARY KEY(role,child))"
            )
            self.connection.execute(
                "CREATE TABLE numbers (table_name TEXT,code INTEGER,field TEXT,value REAL,PRIMARY KEY(table_name,code,field))"
            )
            self.connection.execute(
                "CREATE TABLE event_labels(table_name TEXT,code INTEGER,value REAL,available_us INTEGER,PRIMARY KEY(table_name,code))"
            )
            self.connection.execute(
                "CREATE TEMP TABLE source_fk_batch(position INTEGER PRIMARY KEY,source_key TEXT)"
            )
            self.preparation_seconds: dict[str, float] = {}
            self._number_fields: set[tuple[str, str]] = set()
            self._number_offsets: dict[tuple[str, str], int] = {}
            self._row_identity_tables: set[str] = set()
            self._direct_clocks: set[str] = set()
            self._metadata_registry: set[str] = set()
            self.direct_tables: set[str] = set()
            self.canonical_graph_order = False
            self.same_clocks: dict[str, bool] = {}
            self.counts: dict[str, int] = {}
            self.source_identity: dict[str, str] = {}
            self._source_stats: dict[str, tuple[int, ...]] = {}
            started = time.perf_counter()
            self._index_keys()
            indexed = time.perf_counter()
            self.preparation_seconds["keys_and_ranks"] = indexed - started
            self.source = self._write_sources()
            written = time.perf_counter()
            self.preparation_seconds["tables_and_relations"] = written - indexed
            self._verify_snapshot()
            verified = time.perf_counter()
            self.preparation_seconds["snapshot_verification"] = verified - written
            self.connection.execute("CREATE INDEX links_forward ON links(role,parent)")
            self.connection.commit()
            self.forward_degrees = dict(
                self.connection.execute("SELECT role,MAX(degree) FROM fanouts GROUP BY role")
            )
            self.preparation_seconds["relation_indexes"] = time.perf_counter() - verified
        except BaseException:
            self.close()
            raise

    def _blocks(self, name: str, columns: list[str] | None = None) -> Iterator[pa.RecordBatch]:
        with self.original.files[name].open("rb") as stream:
            info = os.fstat(stream.fileno())
            actual = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            if actual != self._source_stats[name]:
                raise SchemaError(f"{name}: source snapshot changed during normalization")
            yield from pq.ParquetFile(stream).iter_batches(
                batch_size=self.block_size, columns=columns
            )
            info = os.fstat(stream.fileno())
            if (
                info.st_dev,
                info.st_ino,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            ) != actual:
                raise SchemaError(f"{name}: source snapshot changed during normalization")

    @staticmethod
    def _snapshot_stat(path: Path) -> tuple[int, ...]:
        info = path.stat()
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def _verify_snapshot(self) -> None:
        for name, path in self.original.files.items():
            expected = self._source_stats[name]
            if (
                self._snapshot_stat(path) != expected
                or file_sha256(path) != self.source_identity[name]
                or self._snapshot_stat(path) != expected
            ):
                raise SchemaError(f"{name}: source snapshot changed during normalization")

    def _index_keys(self) -> None:
        for table in self.original.tables:
            path = self.original.files[table.name]
            self._source_stats[table.name] = self._snapshot_stat(path)
            self.source_identity[table.name] = file_sha256(path)
            if self._snapshot_stat(path) != self._source_stats[table.name]:
                raise SchemaError(f"{table.name}: source snapshot changed during normalization")
            if table.role == "labels":
                self.counts[table.name] = pq.ParquetFile(
                    self.original.files[table.name]
                ).metadata.num_rows
                continue
            count = 0
            row_identity = len(table.key) == 1
            columns = list(
                dict.fromkeys(
                    (
                        *table.key,
                        *(c for c in (table.available_at, table.event_time) if c is not None),
                    )
                )
            )
            for block in self._blocks(table.name, columns):
                values = block.column(table.key[0])
                if row_identity:
                    row_identity = (
                        pa.types.is_int64(values.type)
                        and not values.null_count
                        and (
                            not len(values)
                            or bool(
                                pc.all(
                                    pc.equal(
                                        values,
                                        pa.array(
                                            range(count, count + len(values)), type=pa.int64()
                                        ),
                                    )
                                ).as_py()
                            )
                        )
                    )
                encoded, ordered = key_columns(
                    block, table.key, f"{table.name}.key", _key, canonical=True
                )
                assert ordered is not None
                if table.immutable:
                    available = event = [None] * block.num_rows
                else:
                    assert table.available_at is not None and table.event_time is not None
                    known = _clocks(block, table.available_at, f"{table.name}.{table.available_at}")
                    at = (
                        known
                        if table.event_time == table.available_at
                        else _clocks(block, table.event_time, f"{table.name}.{table.event_time}")
                    )
                    if not pc.all(pc.greater_equal(known, at)).as_py():
                        raise SchemaError(f"{table.name}: observation predates event time")
                    available = known.to_pylist()
                    event = available if at is known else at.to_pylist()
                rows = (
                    (table.name, value, count + i, canonical, known, at)
                    for i, (value, canonical, known, at) in enumerate(
                        zip(encoded.to_pylist(), ordered.to_pylist(), available, event, strict=True)
                    )
                )
                try:
                    self.connection.executemany(
                        "INSERT INTO identities(table_name,source_key,code,canonical_key,available_us,event_us) VALUES (?,?,?,?,?,?)",
                        rows,
                    )
                except sqlite3.IntegrityError as error:
                    raise SchemaError(f"{table.name}.key: duplicate source primary key") from error
                count += block.num_rows
            if count > MAX_KEY_ORDER + 1:
                raise UnsupportedCombinationError(
                    f"{table.name}.key: native canonical order requires at most 2**32 source rows"
                )
            self.counts[table.name] = count
            if row_identity and count:
                self._row_identity_tables.add(table.name)
        self.connection.execute(
            "CREATE TABLE canonical_ranks (table_name TEXT,code INTEGER,rank INTEGER,PRIMARY KEY(table_name,code))"
        )
        rank_tables = tuple(
            table.name
            for table in self.original.tables
            if table.role != "labels" and table.name not in self._row_identity_tables
        )
        if rank_tables:
            # Keep the original grouped sort for non-dense inputs. Filter whole
            # table partitions only when some verified dense tables can skip it.
            predicate = (
                " WHERE table_name IN (" + ",".join("?" for _ in rank_tables) + ")"
                if self._row_identity_tables
                else ""
            )
            self.connection.execute(
                "INSERT INTO canonical_ranks SELECT table_name,code,ROW_NUMBER() OVER (PARTITION BY table_name ORDER BY canonical_key)-1 FROM identities"
                + predicate,
                rank_tables if predicate else (),
            )
        self.connection.commit()

    def _key_order(self, name: str, start: int, stop: int) -> pa.Array:
        if name in self._row_identity_tables:
            return dense_integer_order(start, stop, self.counts[name])
        ranks = self.connection.execute(
            "SELECT rank FROM canonical_ranks WHERE table_name=? AND code>=? AND code<? ORDER BY code",
            (name, start, stop),
        )
        return pa.array((MAX_KEY_ORDER - row[0] for row in ranks), type=pa.uint32())

    def code(self, table: str, key: tuple[Any, ...]) -> int:
        """Resolve an anchor/FK through the persisted source identity registry."""
        row = self.connection.execute(
            "SELECT code FROM identities WHERE table_name=? AND source_key=?",
            (table, _key(key, f"{table}.key")),
        ).fetchone()
        if row is None:
            raise SchemaError(f"{table}.key: reference to a missing source row")
        return int(row[0])

    def assert_direct_sources(self) -> None:
        """Raw Parquet remains read-only until its native index has been opened."""
        for name in self.direct_tables:
            if self._snapshot_stat(self.original.files[name]) != self._source_stats[name]:
                raise SchemaError(f"{name}: direct source snapshot changed before ingestion")

    def _has_direct_keys(self, table: RelationalTable) -> bool:
        if table.name not in self._row_identity_tables or table.name in self.original.event_labels:
            return False
        if table.immutable:
            if any(role.child == table.name for role in self.original.relationships):
                return False
        schema = pq.read_schema(self.original.files[table.name])
        for role in self.original.relationships:
            if role.child != table.name:
                continue
            if (
                role.parent not in self._row_identity_tables
                or len(role.columns) != 1
                or role.columns[0] == table.key[0]
                or schema.field(role.columns[0]).type != pa.int64()
            ):
                return False
        return True

    def _can_bind_directly(self, table: RelationalTable) -> bool:
        if not self._has_direct_keys(table):
            return False
        if not table.immutable and (not self.graph_only or table.name not in self._direct_clocks):
            return False
        for block in self._blocks(table.name, list(set(table.numeric.values()))):
            for column in set(table.numeric.values()):
                values = block.column(column)
                if bool(
                    pc.any(pc.and_(pc.is_valid(values), pc.invert(pc.is_finite(values)))).as_py()
                ):
                    return False
        return True

    def _plan_direct_bindings(self) -> set[str]:
        tables = {table.name: table for table in self.original.tables if table.role != "labels"}
        for table in tables.values():
            if any(
                name.startswith("__tfm_")
                for name in pq.read_schema(self.original.files[table.name]).names
            ):
                raise SchemaError(f"{table.name}: __tfm_ columns are reserved for ingestion")
            self._validate_graph_metadata(table)
        direct = {table.name for table in tables.values() if self._can_bind_directly(table)}
        while True:
            names: dict[str, list[str]] = {}
            for i, role in enumerate(self.original.relationships):
                if role.child not in tables or role.parent not in tables:
                    continue
                fk = role.columns[0] if role.child in direct else f"__tfm_fk_{i}"
                pk = tables[role.parent].key[0] if role.parent in direct else ROW_ID
                # Match the pinned native compiler's globally concatenated names,
                # including collisions between a forward name and another reverse.
                base = f"{role.child}_{fk}_to_{role.parent}_{pk}"
                for name in (base, f"{base}_reverse"):
                    names.setdefault(name, []).append(role.child)
            collisions = {name: children for name, children in names.items() if len(children) > 1}
            if not collisions:
                return direct
            affected = {child for children in collisions.values() for child in children} & direct
            if not affected:
                raise UnsupportedCombinationError(
                    "relationships: native physical names still collide after normalization: "
                    + ", ".join(sorted(collisions))
                )
            direct -= affected
            # Normalizing a parent also changes its PK column in every FK name.
            # Recheck the complete plan until no additional fallbacks are needed.

    def _validate_graph_metadata(self, table: RelationalTable) -> None:
        metadata = self.original.graph_metadata.get(table.name)
        if metadata is None:
            return
        schema = pq.read_schema(self.original.files[table.name])
        expected = {metadata.available_us: pa.int64(), metadata.canonical_order: pa.uint32()}
        for column, dtype in expected.items():
            if column not in schema.names or schema.field(column).type != dtype:
                raise SchemaError(f"{table.name}.{column}: graph metadata requires {dtype}")
        assert table.event_time is not None and table.available_at is not None
        compatible = all(
            pa.types.is_timestamp(schema.field(column).type)
            for column in (table.event_time, table.available_at)
        )
        record = self.graph_only and self._has_direct_keys(table)
        columns = {table.event_time, table.available_at, *expected}
        if record:
            for role in self.original.relationships:
                if role.child == table.name:
                    columns.update(role.columns)
                    if role.available_at is not None:
                        columns.add(role.available_at)
        count = 0
        for block in self._blocks(table.name, sorted(columns)):
            if not block.num_rows:
                continue
            available = _clocks(block, table.available_at, f"{table.name}.{table.available_at}")
            event = _clocks(block, table.event_time, f"{table.name}.{table.event_time}")
            known = block.column(metadata.available_us)
            if known.null_count or not bool(pc.all(pc.equal(known, available)).as_py()):
                raise SchemaError(
                    f"{table.name}.{metadata.available_us}: graph availability differs from declared clock"
                )
            wanted = self._key_order(table.name, count, count + block.num_rows)
            order = block.column(metadata.canonical_order)
            if order.null_count or not bool(pc.all(pc.equal(order, wanted)).as_py()):
                raise SchemaError(
                    f"{table.name}.{metadata.canonical_order}: graph order differs from inverse typed-key rank"
                )
            compatible &= bool(pc.all(pc.equal(available, event)).as_py())
            if record:
                self._register_direct_metadata(table, block, count, available, event)
            count += block.num_rows
        if record:
            self._metadata_registry.add(table.name)
        if compatible:
            self._direct_clocks.add(table.name)

    def _record_links(
        self, role: str, codes: list[int | None], start: int, observed: list[int | None]
    ) -> None:
        self.connection.executemany(
            "INSERT INTO links VALUES (?,?,?,?)",
            (
                (role, parent, start + i, known)
                for i, (parent, known) in enumerate(zip(codes, observed, strict=True))
                if parent is not None
            ),
        )
        counts = Counter(code for code in codes if code is not None)
        self.connection.executemany(
            "INSERT INTO fanouts VALUES (?,?,?) ON CONFLICT(role,parent) DO UPDATE SET degree=degree+excluded.degree",
            ((role, parent, degree) for parent, degree in counts.items()),
        )

    def _register_direct_metadata(
        self,
        table: RelationalTable,
        block: pa.RecordBatch,
        start: int,
        available: pa.Array,
        event: pa.Array,
    ) -> None:
        if not pc.all(pc.greater_equal(available, event)).as_py():
            raise SchemaError(f"{table.name}: observation predates event time")
        observed = available.to_pylist()
        for role in self.original.relationships:
            if role.child != table.name:
                continue
            if role.available_at is not None:
                known = (
                    available
                    if role.available_at == table.available_at
                    else _clocks(block, role.available_at, f"{table.name}.{role.name}")
                )
                if not pc.all(pc.equal(known, available)).as_py():
                    raise UnsupportedCombinationError(
                        f"{table.name}.{role.name}: native fixed-FK availability must equal row availability"
                    )
            self._record_links(
                role.name,
                self._dense_foreign_codes(block.column(role.columns[0]), role.parent),
                start,
                observed,
            )

    def _dense_foreign_codes(self, values: pa.Array, parent: str) -> list[int | None]:
        try:
            values = pc.cast(values, pa.int64())
        except pa.ArrowInvalid as error:
            raise SchemaError(f"{parent}.key: reference to a missing source row") from error
        invalid = pc.fill_null(
            pc.or_(pc.less(values, 0), pc.greater_equal(values, self.counts[parent])), False
        )
        if bool(pc.any(invalid).as_py()):
            raise SchemaError(f"{parent}.key: reference to a missing source row")
        return values.to_pylist()

    def _foreign_codes(
        self, block: pa.RecordBatch, parent: str, columns: tuple[str, ...]
    ) -> list[int | None]:
        if parent in self._row_identity_tables and len(columns) == 1:
            values = block.column(columns[0])
            if pa.types.is_integer(values.type):
                return self._dense_foreign_codes(values, parent)
        encoded, _ordered = key_columns(block, columns, f"{parent}.key", _key, nullable=True)
        codes: list[int | None] = [None] * block.num_rows
        if encoded.null_count == len(encoded):
            return codes
        self.connection.execute("DELETE FROM source_fk_batch")
        self.connection.executemany(
            "INSERT INTO source_fk_batch VALUES (?,?)",
            (
                (position, key)
                for position, key in enumerate(encoded.to_pylist())
                if key is not None
            ),
        )
        rows = self.connection.execute(
            "SELECT b.position,i.code FROM source_fk_batch b LEFT JOIN identities i "
            "ON i.table_name=? AND i.source_key=b.source_key ORDER BY b.position",
            (parent,),
        )
        for position, code in rows:
            if code is None:
                raise SchemaError(f"{parent}.key: reference to a missing source row")
            codes[position] = code
        return codes

    def number_blocks(self, name: str, alias: str) -> Iterator[tuple[int, int]]:
        """Cache finite observations and yield their new half-open source-code range.

        Normalized and directly bound keys both equal zero-based source rows.
        Empty finite blocks advance the cache but need no eligibility query.
        """
        identity = name, alias
        if identity in self._number_fields:
            return
        table = next((table for table in self.source.tables if table.name == name), None)
        if table is None or alias not in table.numeric:
            raise SchemaError(f"{name}.{alias}: undeclared numeric target field")
        self.assert_direct_sources()
        position = 0
        started = time.perf_counter()
        for block in pq.ParquetFile(self.source.files[name]).iter_batches(
            batch_size=self.block_size, columns=[table.key[0], table.numeric[alias]]
        ):
            start = position
            position += block.num_rows
            if position <= self._number_offsets.get(identity, 0):
                continue
            values = block.column(table.numeric[alias])
            selected = block.filter(pc.fill_null(pc.is_finite(values), False))
            with self.connection:
                self.connection.executemany(
                    "INSERT INTO numbers VALUES (?,?,?,?)",
                    (
                        (name, code, alias, value)
                        for code, value in zip(
                            selected.column(table.key[0]).to_pylist(),
                            selected.column(table.numeric[alias]).to_pylist(),
                            strict=True,
                        )
                    ),
                )
                self.assert_direct_sources()
            self._number_offsets[identity] = position
            self.preparation_seconds["numeric_cache"] = (
                self.preparation_seconds.get("numeric_cache", 0.0) + time.perf_counter() - started
            )
            if selected.num_rows:
                yield start, position
            started = time.perf_counter()
        self._number_fields.add(identity)

    def ensure_numbers(self, fields: dict[str, tuple[str, ...]]) -> None:
        """Complete only numeric fields actually consumed by future statistics."""
        for name, aliases in fields.items():
            for alias in dict.fromkeys(aliases):
                for _block in self.number_blocks(name, alias):
                    pass

    def _write_sources(self) -> TableSource:
        direct_tables = self._plan_direct_bindings()
        tables, files = [], {}
        for table in self.original.tables:
            if table.role == "labels":
                tables.append(table)
                path = self.directory / f"labels-{len(tables)}.parquet"
                shutil.copyfile(self.original.files[table.name], path)
                files[table.name] = path
                continue
            direct = table.name in direct_tables
            if direct:
                assert table.immutable or table.name in self._metadata_registry
                tables.append(
                    table if table.immutable else replace(table, event_time=table.available_at)
                )
                files[table.name] = self.original.files[table.name]
                self.same_clocks[table.name] = True
                self.direct_tables.add(table.name)
                continue
            path = self.directory / f"table-{len(tables)}.parquet"
            writer = None
            count = 0
            self.same_clocks[table.name] = True
            recorded = table.name in self._metadata_registry
            try:
                for block in self._blocks(table.name):
                    if any(name.startswith("__tfm_") for name in block.schema.names):
                        raise SchemaError(
                            f"{table.name}: __tfm_ columns are reserved for ingestion"
                        )
                    projected = pa.Table.from_batches([block])
                    projected = projected.append_column(
                        ROW_ID, pa.array(range(count, count + block.num_rows), type=pa.int64())
                    ).append_column(
                        KEY_ORDER, self._key_order(table.name, count, count + block.num_rows)
                    )
                    # Native numeric encoders distinguish NULL (missing) from
                    # non-finite observations. Normalize only declared numeric
                    # inputs; their presence masks remain explicit at delivery.
                    for column in set(table.numeric.values()):
                        values = projected.column(column)
                        projected = projected.set_column(
                            projected.schema.get_field_index(column),
                            column,
                            pc.if_else(pc.is_finite(values), values, None),
                        )
                    if table.name in self.original.event_labels:
                        value_column, known_column = self.original.event_labels[table.name]
                        for i, (value, known) in enumerate(
                            zip(
                                block.column(value_column).to_pylist(),
                                block.column(known_column).to_pylist(),
                                strict=True,
                            )
                        ):
                            if (value is None) != (known is None) or (
                                value is not None and value not in (0, 1)
                            ):
                                raise SchemaError(
                                    f"{table.name}: event labels require binary values with availability clocks"
                                )
                            if value is not None:
                                self.connection.execute(
                                    "INSERT INTO event_labels VALUES (?,?,?,?)",
                                    (table.name, count + i, value, known),
                                )
                    for column, output in (
                        (table.available_at, AVAILABLE_US),
                        (table.event_time, EVENT_US),
                    ):
                        if column is not None:
                            micros = _clocks(block, column, f"{table.name}.{column}")
                            projected = projected.append_column(output, micros)
                            # Date clocks mean UTC midnight in the shared contract.
                            # Native indexes require timestamp storage explicitly.
                            projected = projected.set_column(
                                projected.schema.get_field_index(column),
                                column,
                                pc.cast(micros, pa.timestamp("us", tz="UTC")),
                            )
                    if (
                        not table.immutable
                        and not pc.all(
                            pc.greater_equal(
                                projected.column(AVAILABLE_US), projected.column(EVENT_US)
                            )
                        ).as_py()
                    ):
                        raise SchemaError(f"{table.name}: observation predates event time")
                    if not table.immutable:
                        self.same_clocks[table.name] &= bool(
                            pc.all(
                                pc.equal(projected.column(AVAILABLE_US), projected.column(EVENT_US))
                            ).as_py()
                        )
                    for i, role in enumerate(self.original.relationships):
                        if role.child != table.name:
                            continue
                        if role.available_at is not None and not recorded:
                            known = _clocks(block, role.available_at, f"{table.name}.{role.name}")
                            if (
                                table.available_at is None
                                or not pc.all(
                                    pc.equal(known, projected.column(AVAILABLE_US))
                                ).as_py()
                            ):
                                raise UnsupportedCombinationError(
                                    f"{table.name}.{role.name}: native fixed-FK availability must equal row availability"
                                )
                        # Validated logical metadata survives physical-name or
                        # feature normalization. Reuse it without double recording.
                        codes = (
                            block.column(role.columns[0]).to_pylist()
                            if recorded
                            else self._foreign_codes(block, role.parent, role.columns)
                        )
                        projected = projected.append_column(
                            f"__tfm_fk_{i}", pa.array(codes, type=pa.int64())
                        )
                        if not recorded:
                            observed = (
                                [None] * block.num_rows
                                if table.immutable
                                else projected.column(AVAILABLE_US).to_pylist()
                            )
                            self._record_links(role.name, codes, count, observed)
                    if writer is None:
                        writer = pq.ParquetWriter(path, projected.schema)
                    writer.write_table(projected)
                    count += block.num_rows
            finally:
                if writer is not None:
                    writer.close()
            if writer is None:
                empty = pa.Table.from_batches(
                    [], schema=pq.read_schema(self.original.files[table.name])
                )
                empty = empty.append_column(ROW_ID, pa.array([], type=pa.int64()))
                empty = empty.append_column(KEY_ORDER, pa.array([], type=pa.uint32()))
                if not table.immutable:
                    empty = empty.append_column(
                        AVAILABLE_US, pa.array([], type=pa.int64())
                    ).append_column(EVENT_US, pa.array([], type=pa.int64()))
                for i, role in enumerate(self.original.relationships):
                    if role.child == table.name:
                        empty = empty.append_column(f"__tfm_fk_{i}", pa.array([], type=pa.int64()))
                pq.write_table(empty, path)
            tables.append(
                replace(
                    table,
                    key=(ROW_ID,),
                    event_time=table.available_at
                    if table.name in self._direct_clocks
                    else table.event_time,
                )
            )
            files[table.name] = path
        self.connection.commit()
        relationships = tuple(
            replace(
                role,
                columns=role.columns if role.child in self.direct_tables else (f"__tfm_fk_{i}",),
                available_at=None,
            )
            for i, role in enumerate(self.original.relationships)
        )
        return replace(
            self.original,
            tables=tuple(tables),
            relationships=relationships,
            files=files,
            graph_metadata={
                name: value
                for name, value in self.original.graph_metadata.items()
                if name in self.direct_tables
            },
        )

    def close(self) -> None:
        """Release the disk registry after producers/tasks have been closed."""
        self.connection.close()

    def __exit__(self, *args: Any) -> None:
        self.close()
