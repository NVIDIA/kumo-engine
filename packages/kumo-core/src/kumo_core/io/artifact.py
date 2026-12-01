# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Streaming file identities and verified artifact downloads."""

from __future__ import annotations

import hashlib
import os
import threading
from collections.abc import Callable, Mapping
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
    filesystem: FileSystem,
    source: Path,
    destination: str,
    *,
    checksum: bool = True,
    stop: threading.Event | None = None,
) -> ArtifactFile:
    """Upload once, optionally hashing the bytes in the same pass.

    Args:
        filesystem: Authenticated destination filesystem.
        source: Local file to upload.
        destination: Resolved remote object path.
        checksum: Compute SHA-256; false preserves the inexpensive legacy copy path.
        stop: Cooperative cancellation signal checked between stream chunks.
    Returns:
        Basename, byte size, and digest (empty when checksum is false).
    Raises:
        ValueError: If the source changes during upload.
        OSError: If reading or publishing fails.
    """
    from kumo_core.io.transfer import check_cancelled
    from kumo_core.object_store_sink import open_sized

    before = source.stat()
    digest = hashlib.sha256() if checksum else None
    copied = 0
    with (
        source.open("rb") as reader,
        open_sized(filesystem, destination, before.st_size) as writer,
    ):
        while chunk := reader.read(_CHUNK):
            if stop is not None:
                check_cancelled(stop)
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


def upload_files(
    filesystem: FileSystem | Callable[[], FileSystem],
    source: Path,
    destination: str,
    files: Mapping[str, int],
    *,
    on_uploaded: Callable[[ArtifactFile], None] | None = None,
) -> tuple[ArtifactFile, ...]:
    """Upload an inventory with shared retry, cancellation, and progress handling.

    Args:
        filesystem: Destination filesystem, or factory renewing authentication.
        source: Immutable local root containing the relative inventory.
        destination: Resolved remote directory containing the uploaded files.
        files: Normalized relative file names and expected byte sizes.
        on_uploaded: Optional notification after successful upload close, outside
            retries. Omitting it avoids checksum work and per-file results.
    Returns:
        Uploaded identities in inventory scheduling order when a callback is set;
        otherwise an empty tuple.
    Raises:
        ValueError: If a path escapes the root or the inventory changes.
        OSError: If transfer fails after retries.
        Exception: Propagates notification errors without retrying the upload.
    """
    from kumo_core.io.transfer import TransferWork, transfer_files
    from kumo_core.object_store_sink import _ArrowExportFiles

    if not files:
        return ()
    source = source.resolve(strict=True)
    for name, size in files.items():
        relative_path(name)
        if size < 0:
            raise ValueError("Artifact sizes must be nonnegative")

    def upload(
        client: FileSystem, name: str, stop: threading.Event
    ) -> ArtifactFile | None:
        local = source / relative_path(name)
        if local.is_symlink() or not local.resolve(strict=True).is_relative_to(source):
            raise ValueError("Artifact source escapes its root")
        if local.stat().st_size != files[name]:
            raise ValueError("Artifact size differs from its inventory")
        target = f"{destination.rstrip('/')}/{name}"
        _ArrowExportFiles(client, None).makedirs(target.rsplit("/", 1)[0])
        entry = upload_file(
            client, local, target, checksum=on_uploaded is not None, stop=stop
        )
        if entry.size != files[name]:
            raise ValueError("Artifact size differs from its inventory")
        return (
            ArtifactFile(name, entry.size, entry.sha256)
            if on_uploaded is not None
            else None
        )

    def notify(entry: ArtifactFile | None) -> None:
        if entry is not None and on_uploaded is not None:
            on_uploaded(entry)

    names = sorted(files, key=lambda name: -files[name])
    resolve = filesystem if callable(filesystem) else lambda: filesystem
    work = TransferWork(upload, notify) if on_uploaded is not None else upload
    results = transfer_files(
        resolve, names, [files[name] for name in names], work, "export"
    )
    return tuple(entry for entry in results if entry is not None)
