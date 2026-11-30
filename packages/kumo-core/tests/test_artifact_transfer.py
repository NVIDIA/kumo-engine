# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Integrity, cancellation, and authentication refresh at the transfer boundary."""

import hashlib
import threading
from contextlib import nullcontext
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import Mock

import pytest
from kumo_core.io import transfer
from kumo_core.io.artifact import (
    ArtifactFile,
    download_file,
    relative_path,
    upload_file,
)
from kumo_core.sources.parallel import WorkCancelled
from pyarrow.fs import FileSystem, LocalFileSystem


@pytest.mark.parametrize("name", ["", ".", "../x", "/x", "a//b", "a/../b", "a\\b"])
def test_artifact_names_cannot_escape(name: str) -> None:
    """Malformed paths are rejected before filesystem access."""
    with pytest.raises(ValueError, match="relative"):
        relative_path(name)


def test_verified_file_roundtrip(tmp_path: Path) -> None:
    """Upload identities describe the exact bytes atomically installed on download."""
    source = tmp_path / "data.bin"
    source.write_bytes(b"artifact\x00" * 1024)
    remote = tmp_path / "remote"
    remote.mkdir()
    filesystem = LocalFileSystem()

    entry = upload_file(filesystem, source, str(remote / source.name))
    download_file(filesystem, str(remote), entry, tmp_path / "cache")

    assert entry == ArtifactFile(
        source.name,
        source.stat().st_size,
        hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    assert (tmp_path / "cache" / source.name).read_bytes() == source.read_bytes()
    assert relative_path("dir/data.bin") == Path("dir/data.bin")


@pytest.mark.parametrize("contents", [b"bad", b"larger than expected", b""])
def test_corruption_never_replaces_a_ready_file(
    tmp_path: Path, contents: bytes
) -> None:
    """A bad transfer leaves the previous complete file and diagnostic partial bytes."""
    remote, cache = tmp_path / "remote", tmp_path / "cache"
    remote.mkdir()
    cache.mkdir()
    (remote / "data.bin").write_bytes(contents)
    (cache / "data.bin").write_bytes(b"previous")
    entry = ArtifactFile("data.bin", 3, hashlib.sha256(b"yes").hexdigest())

    with pytest.raises(ValueError, match="size|checksum"):
        download_file(LocalFileSystem(), str(remote), entry, cache)

    assert (cache / "data.bin").read_bytes() == b"previous"
    assert list(cache.glob("*.partial"))


def test_transfer_refreshes_authentication_and_preserves_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry obtains a fresh filesystem while every thread inherits caller context."""
    monkeypatch.setattr(transfer, "copies", lambda items: nullcontext(2))
    state = ContextVar("artifact-transfer-test", default="missing")
    token = state.set("caller")
    filesystems = [Mock(spec=FileSystem), Mock(spec=FileSystem)]
    resolve = Mock(side_effect=filesystems)
    calls = []

    def work(filesystem: FileSystem, item: int, stop: threading.Event) -> int:
        calls.append((filesystem, state.get()))
        if filesystem is filesystems[0]:
            raise OSError("expired credentials")
        return item * 2

    try:
        result = transfer.transfer_files(resolve, [1], [10], work, "test")
    finally:
        state.reset(token)

    assert result == [2]
    assert calls == [(filesystem, "caller") for filesystem in filesystems]
    assert resolve.call_count == 2


@pytest.mark.parametrize("error", [PermissionError("denied"), ValueError("invalid")])
def test_transfer_does_not_retry_permanent_errors(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    """Validation and authorization errors propagate without credential retry."""
    monkeypatch.setattr(transfer, "copies", lambda items: nullcontext(1))
    filesystem = Mock(spec=FileSystem)
    work = Mock(side_effect=error)

    with pytest.raises(type(error)):
        transfer.transfer_files(lambda: filesystem, [1], [1], work, "test")

    work.assert_called_once()


def test_transfer_cancellation_and_invalid_inventory() -> None:
    """Invalid batches fail early and cancellation uses the shared exception."""
    with pytest.raises(ValueError, match="inventory"):
        transfer.transfer_files(Mock(), [1], [], Mock(), "test")
    stop = threading.Event()
    stop.set()
    with pytest.raises(WorkCancelled):
        transfer.check_cancelled(stop)
    assert transfer.transfer_files(Mock(), [], [], Mock(), "test") == []
