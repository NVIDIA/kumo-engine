# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Streaming upload notifications and bounded receiver publication barriers."""

import hashlib
from collections.abc import Callable
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kumo_core.distributed.replication import ReplicationWorker, Replicator
from kumo_core.io.artifact import ArtifactFile
from pyarrow.fs import FileSystem, LocalFileSystem


def _filesystem(name: str) -> FileSystem:
    return LocalFileSystem()


def _receiver(root: Path, monkeypatch: pytest.MonkeyPatch) -> ReplicationWorker:
    ray = pytest.importorskip("ray")
    monkeypatch.setattr(
        ray,
        "get_runtime_context",
        lambda: SimpleNamespace(
            get_node_id=lambda: "receiver", get_assigned_resources=lambda: {"CPU": 1}
        ),
    )
    return ReplicationWorker(str(root))


def test_notifications_download_while_later_files_are_still_uploading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first receiver starts before producer completion and never blocks notify."""
    ray = pytest.importorskip("ray")
    receiver = _receiver(tmp_path / "receiver", monkeypatch)
    started, release = Event(), Event()
    original = receiver._download

    def download(
        filesystem: Callable[[str], FileSystem],
        directory: str,
        entry: ArtifactFile,
        target: Path,
    ) -> None:
        if entry.name == "first.bin":
            started.set()
            if not release.wait(timeout=10):
                raise TimeoutError("Producer did not release the receiver")
        original(filesystem, directory, entry, target)

    monkeypatch.setattr(receiver, "_download", download)
    remote = tmp_path / "shared"
    remote.mkdir()
    files = []
    for name in ("first.bin", "second.bin"):
        payload = name.encode()
        (remote / name).write_bytes(payload)
        files.append(
            ArtifactFile(name, len(payload), hashlib.sha256(payload).hexdigest())
        )
    committed = False

    def complete(
        publication: str, inventory: tuple[ArtifactFile, ...], metadata: object
    ) -> Path:
        assert committed and metadata == "committed"
        return receiver.seal(publication, inventory)

    peer = SimpleNamespace(
        begin=SimpleNamespace(remote=receiver.begin),
        receive=SimpleNamespace(remote=receiver.receive),
        complete=SimpleNamespace(remote=complete),
        abort=SimpleNamespace(remote=receiver.abort),
    )
    monkeypatch.setattr(ray, "get", lambda value: value)
    try:
        with Replicator([peer], _filesystem) as transfer:
            transfer.uploaded(str(remote), files[0])
            assert started.wait(timeout=10)
            transfer.uploaded(str(remote), files[1])
            assert not release.is_set()
            committed = True
            release.set()
            transfer.finish("committed")
    finally:
        release.set()
    assert not receiver._downloads
    assert sorted(
        path.name for path in (receiver.root / "downloads").rglob("*.bin")
    ) == ["first.bin", "second.bin"]


def test_receiver_checks_inventory_and_drains_failed_downloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No readiness is exposed after an incomplete inventory or checksum failure."""
    receiver = _receiver(tmp_path / "receiver", monkeypatch)
    receiver.begin("missing", _filesystem)
    entry = ArtifactFile("file.bin", 3, hashlib.sha256(b"yes").hexdigest())
    with pytest.raises(ValueError, match="inventory"):
        receiver.seal("missing", (entry,))
    remote = tmp_path / "shared"
    remote.mkdir()
    (remote / entry.name).write_bytes(b"bad")
    receiver.begin("corrupt", _filesystem)
    receiver.receive("corrupt", str(remote), entry)
    with pytest.raises(ValueError, match="checksum"):
        receiver.seal("corrupt", (entry,))
    assert not receiver._downloads
    assert list((receiver.root / "downloads").rglob("*.partial"))


def test_unfinished_producer_aborts_receiver_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Producer failure releases the receiver without masking the original error."""
    ray = pytest.importorskip("ray")
    receiver = _receiver(tmp_path / "receiver", monkeypatch)
    peer = SimpleNamespace(
        begin=SimpleNamespace(remote=receiver.begin),
        abort=SimpleNamespace(remote=receiver.abort),
    )
    monkeypatch.setattr(ray, "get", lambda value: value)
    with pytest.raises(ValueError, match="producer"), Replicator([peer], _filesystem):
        raise ValueError("producer failed")
    assert not receiver._downloads


def test_upload_notification_failure_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed notification cannot upload the same immutable file twice."""
    from contextlib import nullcontext

    from kumo_core.io import transfer

    monkeypatch.setattr(transfer, "copies", lambda files: nullcontext(1))
    operation = Mock(return_value="uploaded")
    notification = Mock(side_effect=OSError("notification failed"))
    with pytest.raises(OSError, match="notification failed"):
        transfer.transfer_files(
            lambda: _filesystem("file"),
            ["file"],
            [1],
            transfer.TransferWork(operation, notification),
            "test",
        )
    operation.assert_called_once()


def test_receiver_pool_respects_its_assigned_ray_cpu_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """I/O oversubscription uses the actor reservation rather than the full host."""
    receiver = _receiver(tmp_path / "receiver", monkeypatch)
    pool = Mock()
    monkeypatch.setattr("kumo_core.distributed.replication.ThreadPoolExecutor", pool)
    receiver.begin("budget", _filesystem)
    assert pool.call_args.kwargs["max_workers"] <= 4
    receiver.abort("budget")
    pool.return_value.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
