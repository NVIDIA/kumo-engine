# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable, content-addressed future-label banks shared by native runs."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

logger = logging.getLogger(__name__)


def bank_key(settings: dict[str, Any], anchors: Iterator[tuple[Any, ...]]) -> str:
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for anchor in anchors:
        digest.update(b"\n")
        digest.update(json.dumps(anchor).encode())
    return digest.hexdigest()


class FutureTargetBank:
    def __init__(self, directory: Path, key: str, *, categorical: bool) -> None:
        self.key = key
        self.path = directory / f"future-targets-v1-{key}.sqlite"
        self.tables = (
            ("future_cache", "future_category_counts") if categorical else ("future_cache",)
        )

    @staticmethod
    @contextmanager
    def _attached(db: sqlite3.Connection, location: str) -> Iterator[None]:
        db.execute("ATTACH DATABASE ? AS future_archive", (location,))
        try:
            with db:
                yield
        finally:
            db.execute("DETACH DATABASE future_archive")

    def load(self, db: sqlite3.Connection, expected: int, width: int) -> bool:
        if not self.path.is_file():
            return False
        try:
            self._load(db, expected, width)
        except (OSError, sqlite3.DatabaseError, ValueError) as exc:
            logger.warning(
                "Rebuilding invalid FutureSubgraph target bank at %s: %s", self.path, exc
            )
            return False
        return True

    def _load(self, db: sqlite3.Connection, expected: int, width: int) -> None:
        location = self.path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(location, uri=True)) as archive, db:
            identity = archive.execute("SELECT identity FROM bank_identity").fetchall()
            if identity != [(self.key,)]:
                raise ValueError("Future target bank identity does not match the requested labels")
            rows, wrong_width = archive.execute(
                "SELECT count(*), count(*) FILTER (WHERE length(values_blob)!=? "
                "OR length(valid_blob)!=?) FROM future_cache",
                (4 * width, width),
            ).fetchone()
            if rows != expected or wrong_width:
                raise ValueError("Future target bank is incomplete or has the wrong target width")
            for table in self.tables:
                db.executemany(
                    f"INSERT INTO main.{table} VALUES (?,?,?,?)",
                    archive.execute(f"SELECT * FROM {table}"),
                )

    def save(self, db: sqlite3.Connection) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Readers see either the old complete artifact or the new complete artifact.
        with TemporaryDirectory(prefix=".future-targets-", dir=self.path.parent) as directory:
            staging = Path(directory) / "targets.sqlite"
            # An existing cache directory may be public; protect the artifact
            # itself before SQLite writes any source-derived labels into it.
            staging.touch(mode=0o600, exist_ok=False)
            with self._attached(db, str(staging)):
                db.execute("CREATE TABLE future_archive.bank_identity (identity TEXT PRIMARY KEY)")
                db.execute("INSERT INTO future_archive.bank_identity VALUES (?)", (self.key,))
                for table in self.tables:
                    db.execute(f"CREATE TABLE future_archive.{table} AS SELECT * FROM main.{table}")
            staging.replace(self.path)
