# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The artifact store: the durable home of indexes and task artifacts; feeder disks cache it.

Publish uploads every file, then creates the manifest (per-file digests) with a
conditional create: the manifest is the commit, and the first commit for a key wins.
Fetch waits for the manifest, downloads into a temporary directory, verifies every
digest and renames into place; a local copy with the same manifest digest is reused.

Backed by a POSIX path (a shared filesystem used only as a store) or S3 (`s3store`).
Feeders also leave their ready reports in the store, under ``jobs/<job_id>/ready/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

MANIFEST = "MANIFEST.json"
LOCAL_MANIFEST = ".kumo-manifest.json"
_HASH_BUFFER_BYTES = 1 << 20
_HASH_WORKERS_ENV = "KUMO_ARTIFACT_HASH_WORKERS"
_MAX_HASH_WORKERS = 64
_HASH_TLS = threading.local()


@dataclass(frozen=True)
class Manifest:
    """The commit record of one key; a key without one is ignored."""

    key: str
    files: Mapping[str, str]
    digest: str
    upload: str

    def to_json(self) -> str:
        return json.dumps(
            {"key": self.key, "files": dict(self.files), "digest": self.digest, "upload": self.upload},
            sort_keys=True,
        )

    @staticmethod
    def from_json(text: str) -> Manifest:
        value = json.loads(text)
        return Manifest(value["key"], value["files"], value["digest"], value["upload"])


class ArtifactStore(Protocol):
    def committed(self, key: str) -> Manifest | None: ...

    def publish(self, local_dir: str, key: str) -> Manifest: ...

    def fetch(self, key: str, local_dir: str, *, timeout: float = 600.0) -> str: ...

    def put_text(self, path: str, text: str) -> None: ...

    def create_text(self, path: str, text: str) -> bool: ...

    def get_text(self, path: str) -> str | None: ...


def default_hash_workers() -> int:
    """Default thread pool size for parallel SHA-256 hashing.

    Python's OpenSSL ``hashlib.sha256`` releases the GIL, so hashing files
    across a thread pool scales across cores with zero fork overhead.
    """
    raw = os.environ.get(_HASH_WORKERS_ENV, "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError as error:
            raise ValueError(
                f"{_HASH_WORKERS_ENV} must be a positive integer, got {raw!r}"
            ) from error
        if value < 1:
            raise ValueError(f"{_HASH_WORKERS_ENV} must be >= 1, got {value}")
        return value
    return min(os.cpu_count() or 16, _MAX_HASH_WORKERS)


def digest_file(path: Path) -> str:
    buffer = getattr(_HASH_TLS, "buffer", None)
    if buffer is None:
        buffer = bytearray(_HASH_BUFFER_BYTES)
        _HASH_TLS.buffer = buffer
    view = memoryview(buffer)
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while read := handle.readinto(buffer):
            hasher.update(view[:read])
    return hasher.hexdigest()


def local_files(root: Path, *, max_workers: int | None = None) -> dict[str, str]:
    paths = [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != LOCAL_MANIFEST
    ]
    if not paths:
        return {}
    workers = default_hash_workers() if max_workers is None else max(1, max_workers)
    if len(paths) == 1 or workers <= 1:
        return {str(path.relative_to(root)): digest_file(path) for path in paths}
    # Schedule largest files first so a single large shard never stalls the tail.
    ordered = sorted(paths, key=lambda path: path.stat().st_size, reverse=True)
    with ThreadPoolExecutor(max_workers=min(workers, len(ordered))) as pool:
        digests = dict(zip(ordered, pool.map(digest_file, ordered)))
    return {str(path.relative_to(root)): digests[path] for path in paths}


def manifest_digest(files: Mapping[str, str]) -> str:
    return hashlib.sha256(json.dumps(dict(files), sort_keys=True).encode()).hexdigest()


def safe_key(key: str) -> str:
    if not key or "/" in key or key in {".", ".."}:
        raise ValueError(f"artifact key {key!r} must be one path component")
    return key


class FileArtifactStore:
    """``file:///shared/path``: one directory per key, uploads beside it, manifest last."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(str(root).removeprefix("file://"))
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def from_uri(uri: str) -> FileArtifactStore:
        if uri.startswith("file://") or uri.startswith("/"):
            return FileArtifactStore(uri)
        raise ValueError(f"unsupported artifact store {uri!r}; this prototype has file:// only")

    def put_text(self, path: str, text: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.tmp")
        temporary.write_text(text)
        os.replace(temporary, target)

    def create_text(self, path: str, text: str) -> bool:
        """Create ``path`` only if it does not exist (a hard link is atomic); False if it did."""
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
        temporary.write_text(text)
        try:
            os.link(temporary, target)
        except FileExistsError:
            return False
        finally:
            temporary.unlink(missing_ok=True)
        return True

    def get_text(self, path: str) -> str | None:
        target = self.root / path
        return target.read_text() if target.exists() else None

    def committed(self, key: str) -> Manifest | None:
        path = self.root / safe_key(key) / MANIFEST
        if not path.exists():
            return None
        return Manifest.from_json(path.read_text())

    def publish(self, local_dir: str, key: str) -> Manifest:
        """Upload ``local_dir`` under ``key``; returns the committed manifest (maybe another's)."""
        existing = self.committed(key)
        if existing is not None:
            return existing
        source = Path(local_dir)
        files = local_files(source)
        upload = uuid.uuid4().hex
        target = self.root / safe_key(key) / "uploads" / upload
        for relative in files:
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, destination)
        manifest = Manifest(key, files, manifest_digest(files), upload)
        temporary = self.root / key / f".manifest-{upload}"
        temporary.write_text(manifest.to_json())
        try:
            os.link(temporary, self.root / key / MANIFEST)  # conditional create
        except FileExistsError:
            shutil.rmtree(target, ignore_errors=True)  # the first commit won; adopt it
            winner = self.committed(key)
            assert winner is not None
            return winner
        finally:
            temporary.unlink(missing_ok=True)
        return manifest

    def fetch(self, key: str, local_dir: str, *, timeout: float = 600.0) -> str:
        """``key``'s files at ``local_dir``, verified; reuses a matching local copy."""
        deadline = time.monotonic() + timeout
        manifest = self.committed(key)
        while manifest is None:
            if time.monotonic() > deadline:
                raise TimeoutError(f"artifact {key!r} was never committed")
            time.sleep(0.2)
            manifest = self.committed(key)
        destination = Path(local_dir)
        marker = destination / LOCAL_MANIFEST
        if marker.exists() and Manifest.from_json(marker.read_text()).digest == manifest.digest:
            return str(destination)
        staging = destination.parent / f".fetch-{destination.name}-{uuid.uuid4().hex[:8]}"
        source = self.root / key / "uploads" / manifest.upload
        for relative, expected in manifest.files.items():
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, path)
            if digest_file(path) != expected:
                shutil.rmtree(staging, ignore_errors=True)
                raise ValueError(f"artifact {key!r}: {relative} does not match its digest")
        (staging / LOCAL_MANIFEST).write_text(manifest.to_json())
        if destination.exists():
            shutil.rmtree(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.rename(staging, destination)
        return str(destination)


def open_store(uri: str | None) -> ArtifactStore | None:
    if uri is None:
        return None
    if uri.startswith("s3://"):
        from kumo.pytorch.runtime.s3store import S3ArtifactStore  # optional dependency: boto3

        return S3ArtifactStore.from_uri(uri)
    return FileArtifactStore.from_uri(uri)
