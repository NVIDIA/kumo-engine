# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared inventory uploads with optional replication notifications."""

import hashlib
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest
from kumo_core.io import artifact
from kumo_core.sources.parallel import WorkCancelled
from pyarrow.fs import LocalFileSystem


@pytest.mark.parametrize("notify", [False, True])
def test_inventory_upload_with_optional_notifications(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, notify: bool
) -> None:
    """Normal MLOps copies avoid hashing; replication receives exact file identities."""
    source, remote = tmp_path / "source", tmp_path / "remote"
    (source / "nested").mkdir(parents=True)
    (source / "nested/data.bin").write_bytes(b"payload")
    (source / "empty").write_bytes(b"")
    callback = Mock() if notify else None
    checksum = Mock(wraps=hashlib.sha256)
    monkeypatch.setattr(artifact.hashlib, "sha256", checksum)

    result = artifact.upload_files(
        LocalFileSystem(),
        source,
        str(remote),
        {"nested/data.bin": 7, "empty": 0},
        on_uploaded=callback,
    )

    assert (remote / "nested/data.bin").read_bytes() == b"payload"
    assert (remote / "empty").read_bytes() == b""
    assert checksum.call_count == (2 if notify else 0)
    if callback is not None:
        assert callback.call_count == 2
        assert {call.args[0] for call in callback.call_args_list} == set(result)
        assert result[0].name == "nested/data.bin"
        assert result[0].size == 7 and len(result[0].sha256) == 64
    else:
        assert result == ()


def test_notification_failure_never_retries_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A receiver callback failure propagates after one successful object upload."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "data").write_bytes(b"data")
    copy = Mock(wraps=artifact.upload_file)
    monkeypatch.setattr(artifact, "upload_file", copy)
    callback = Mock(side_effect=OSError("replication failed"))

    with pytest.raises(OSError, match="replication failed"):
        artifact.upload_files(
            LocalFileSystem(),
            source,
            str(tmp_path / "remote"),
            {"data": 4},
            on_uploaded=callback,
        )

    copy.assert_called_once()
    callback.assert_called_once()
    assert (tmp_path / "remote/data").read_bytes() == b"data"


@pytest.mark.parametrize("inventory", [{"../escape": 1}, {"data": -1}, {"data": 9}])
def test_invalid_inventory_is_rejected(
    tmp_path: Path, inventory: dict[str, int]
) -> None:
    """Unsafe paths and incorrect sizes never publish an object."""
    (tmp_path / "data").write_bytes(b"data")
    destination = tmp_path / "remote"
    with pytest.raises(ValueError):
        artifact.upload_files(LocalFileSystem(), tmp_path, str(destination), inventory)
    assert not (destination / "data").exists()


def test_upload_observes_cancellation(tmp_path: Path) -> None:
    """The shared stream copy stops between chunks when its transfer is cancelled."""
    source = tmp_path / "data"
    source.write_bytes(b"data")
    stop = threading.Event()
    stop.set()
    with pytest.raises(WorkCancelled):
        artifact.upload_file(
            LocalFileSystem(), source, str(tmp_path / "remote"), stop=stop
        )
