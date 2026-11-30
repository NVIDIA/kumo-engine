# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The artifact store: the durable home of indexes and task artifacts; feeder disks cache it.

Publish uploads every file, then creates the manifest (per-file digests) with a
conditional create: the manifest is the commit, and the first commit for a key wins.
Fetch waits for the manifest, downloads into a temporary directory, verifies every
digest and renames into place; a local copy with the same manifest digest is reused.

This prototype backs it with a POSIX path (a shared filesystem used only as a store).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

_MANIFEST = "MANIFEST.json"
_LOCAL = ".kumo-manifest.json"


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


def digest_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): digest_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != _LOCAL
    }


def _manifest_digest(files: Mapping[str, str]) -> str:
    return hashlib.sha256(json.dumps(dict(files), sort_keys=True).encode()).hexdigest()


def _safe_key(key: str) -> str:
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

    def committed(self, key: str) -> Manifest | None:
        path = self.root / _safe_key(key) / _MANIFEST
        if not path.exists():
            return None
        return Manifest.from_json(path.read_text())

    def publish(self, local_dir: str, key: str) -> Manifest:
        """Upload ``local_dir`` under ``key``; returns the committed manifest (maybe another's)."""
        existing = self.committed(key)
        if existing is not None:
            return existing
        source = Path(local_dir)
        files = _files(source)
        upload = uuid.uuid4().hex
        target = self.root / _safe_key(key) / "uploads" / upload
        for relative in files:
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, destination)
        manifest = Manifest(key, files, _manifest_digest(files), upload)
        temporary = self.root / key / f".manifest-{upload}"
        temporary.write_text(manifest.to_json())
        try:
            os.link(temporary, self.root / key / _MANIFEST)  # conditional create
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
        marker = destination / _LOCAL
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
        (staging / _LOCAL).write_text(manifest.to_json())
        if destination.exists():
            shutil.rmtree(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.rename(staging, destination)
        return str(destination)


def open_store(uri: str | None) -> FileArtifactStore | None:
    return None if uri is None else FileArtifactStore.from_uri(uri)
