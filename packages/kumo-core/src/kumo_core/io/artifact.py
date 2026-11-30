# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Streaming file identities and verified artifact downloads."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from uuid import uuid4

from pyarrow.fs import FileSystem

_CHUNK = 8 << 20


@dataclass(frozen=True)
class ArtifactFile:
    """Expected bytes of a relative artifact file.

    Args:
        name: Normalized relative POSIX path within the artifact.
        size: Number of bytes in the published object.
        sha256: SHA-256 of its published bytes.
    """

    name: str
    size: int
    sha256: str


def relative_path(name: str) -> Path:
    """Validate an artifact-relative path.

    Args:
        name: Nonempty normalized POSIX relative path.
    Returns:
        Relative filesystem path.
    Raises:
        ValueError: If the path is absolute, malformed, or contains traversal.
    """
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or path.as_posix() != name
        or ".." in path.parts
        or "\\" in name
    ):
        raise ValueError("Artifact paths must be normalized and relative")
    return Path(name)


def upload_file(
    filesystem: FileSystem, source: Path, destination: str, *, checksum: bool = True
) -> ArtifactFile:
    """Upload once, optionally hashing the bytes in the same pass.

    Args:
        filesystem: Authenticated destination filesystem.
        source: Local file to upload.
        destination: Resolved remote object path.
        checksum: Compute SHA-256; false preserves the inexpensive legacy copy path.
    Returns:
        Basename, byte size, and digest (empty when checksum is false).
    Raises:
        ValueError: If the source changes during upload.
        OSError: If reading or publishing fails.
    """
    from kumo_core.object_store_sink import open_sized

    before = source.stat()
    digest = hashlib.sha256() if checksum else None
    copied = 0
    with (
        source.open("rb") as reader,
        open_sized(filesystem, destination, before.st_size) as writer,
    ):
        while chunk := reader.read(_CHUNK):
            copied += len(chunk)
            if copied > before.st_size:
                raise ValueError("Artifact changed during upload")
            writer.write(chunk)
            if digest is not None:
                digest.update(chunk)
    after = source.stat()
    if copied != before.st_size or (before.st_size, before.st_mtime_ns) != (
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError("Artifact changed during upload")
    return ArtifactFile(source.name, copied, digest.hexdigest() if digest else "")


def download_file(
    filesystem: FileSystem, directory: str, entry: ArtifactFile, root: Path
) -> None:
    """Verify an object before atomically installing its local file.

    Args:
        filesystem: Authenticated source filesystem.
        directory: Resolved source directory.
        entry: Expected relative path, size, and checksum.
        root: Local artifact staging directory.
    Raises:
        ValueError: If the destination escapes root or bytes fail verification.
        OSError: If transfer or atomic installation fails.
    """
    target = root / relative_path(entry.name)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("Artifact destination escapes its root")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.partial")
    digest, copied = hashlib.sha256(), 0
    with (
        filesystem.open_input_stream(f"{directory}/{entry.name}") as reader,
        temporary.open("xb") as writer,
    ):
        while chunk := reader.read(_CHUNK):
            copied += len(chunk)
            if copied > entry.size:
                raise ValueError("Artifact exceeds its advertised size")
            writer.write(chunk)
            digest.update(chunk)
    if copied != entry.size or digest.hexdigest() != entry.sha256:
        raise ValueError("Artifact size or checksum mismatch")
    os.replace(temporary, target)
