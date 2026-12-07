# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parallel replica transfers preserve deduplication and atomic finalization."""

import os
import threading
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from pathlib import Path
from unittest.mock import Mock

import pytest
from pyarrow import NativeFile

import kumo.engine as kumo
from kumo.engine import _artifact_repository as artifacts
from kumo.engine import _compute_cluster as clusters
from kumo.engine._artifact_repository import (
    _DOWNLOAD_WORKERS,
    ArtifactEvent,
    ArtifactHandle,
    ArtifactRepository,
)
from kumo.engine._scratch import scoped_scratch_dir
from kumo.engine.connector import file as file_connector
from kumo.engine.connector.base import Connector


@pytest.fixture
def published(tmp_path: Path) -> tuple[ArtifactRepository, ArtifactHandle, Path]:
    """Publish enough files to exercise two complete downloader batches."""
    storage = tmp_path / "storage"
    storage.mkdir()
    source = tmp_path / "source"
    source.mkdir()
    for index in range(_DOWNLOAD_WORKERS * 2):
        (source / f"file-{index}.bin").write_bytes(f"payload-{index}".encode() * 128)
    repo = ArtifactRepository(
        kumo.MLOps((kumo.FileConnector(root_dir=str(storage)), ""))
    )
    with scoped_scratch_dir(tmp_path / "producer"):
        handle = repo._publish_native("ingested_training_table", "first", source, {})
    return repo, handle, source


def test_file_lock_count_is_bounded(tmp_path: Path) -> None:
    """Large inventories consume a bounded number of open file locks."""
    cache = tmp_path / "replica"
    with artifacts._file_locks(cache, (f"part-{index}" for index in range(10_000))):
        assert (
            len(list(cache.with_suffix(".file-locks").iterdir()))
            == artifacts._DOWNLOAD_LOCKS
        )


@pytest.mark.parametrize("kind", ["snapshot", "ingested_training_table"])
def test_fetch_validates_only_the_payload_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: artifacts.ArtifactKind
) -> None:
    """Fetching a file must not recursively inspect its sibling payloads."""
    storage = tmp_path / "storage"
    storage.mkdir()
    repo = ArtifactRepository(kumo.MLOps(str(storage), store=False))
    handle = ArtifactHandle(kind, "example", "a" * 32, "artifacts/example")
    folder = "index" if kind == "snapshot" else "files"
    payload = storage / handle.path / handle.generation / folder / "part.bin"
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"verified payload")
    (payload.parent / "unrelated").mkdir()
    original_check = file_connector._check_tree
    checks: list[Path] = []

    def check_tree(root: Path, path: Path) -> None:
        checks.append(path)
        assert path == payload
        original_check(root, path)

    monkeypatch.setattr(file_connector, "_check_tree", check_tree)
    staging = tmp_path / "staging"
    repo._fetch(handle, "part.bin", payload.stat().st_size, staging)

    assert (staging / "part.bin").read_bytes() == payload.read_bytes()
    assert checks == [payload]


def test_parallel_materialization_shares_node_download_limit(
    published: tuple[ArtifactRepository, ArtifactHandle, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two concurrent loads open four real streams together, never exceeding the cap."""
    repo, first, source = published
    second = repo._publish_native("ingested_training_table", "second", source, {})
    original_location = artifacts._location
    barrier = threading.Barrier(_DOWNLOAD_WORKERS)
    lock = threading.Lock()
    active = 0
    maximum = 0

    def location(connector: Connector, path: str) -> tuple[Mock, str]:
        filesystem, root = original_location(connector, path)
        wrapped = Mock(wraps=filesystem)

        @contextmanager
        def open_stream(path: str) -> Iterator[NativeFile]:
            nonlocal active, maximum
            with filesystem.open_input_stream(path) as reader:
                if "/files/" not in path:
                    yield reader
                    return
                with lock:
                    active += 1
                    maximum = max(maximum, active)
                try:
                    barrier.wait(timeout=10)
                    yield reader
                finally:
                    with lock:
                        active -= 1

        wrapped.open_input_stream.side_effect = open_stream
        return wrapped, root

    monkeypatch.setattr(artifacts, "_location", location)
    with scoped_scratch_dir(tmp_path / "replica"), ThreadPoolExecutor(2) as pool:
        futures = [
            pool.submit(copy_context().run, repo.materialize, handle)
            for handle in (first, second)
        ]
        directories = [future.result(timeout=30) for future in futures]
    assert maximum == _DOWNLOAD_WORKERS
    assert active == 0
    for directory in directories:
        assert {file.name: file.read_bytes() for file in directory.rglob("*.bin")} == {
            file.name: file.read_bytes() for file in source.iterdir()
        }


def test_parallel_failure_joins_writers_before_returning(
    published: tuple[ArtifactRepository, ArtifactHandle, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed batch cannot expose a cache or leave writers running after retry."""
    repo, handle, _ = published
    original_fetch = repo._fetch
    writing = threading.Event()
    failed = threading.Event()
    release = threading.Event()

    def fetch(
        handle: ArtifactHandle,
        name: str,
        expected: int | dict[str, int | str],
        staging: Path,
    ) -> None:
        if name == "file-0.bin":
            writing.set()
            assert release.wait(10)
        elif name == "file-1.bin":
            assert writing.wait(10)
            failed.set()
            raise OSError("download interrupted")
        original_fetch(handle, name, expected, staging)

    with scoped_scratch_dir(tmp_path / "replica"):
        cache = repo._cache(handle)
        with monkeypatch.context() as patch, ThreadPoolExecutor(1) as pool:
            patch.setattr(repo, "_fetch", fetch)
            future = pool.submit(copy_context().run, repo.materialize, handle)
            try:
                assert failed.wait(10)
                with pytest.raises(TimeoutError):
                    future.result(timeout=0.1)
                assert not cache.exists()
            finally:
                release.set()
            with pytest.raises(OSError, match="download interrupted"):
                future.result(timeout=10)
        assert not cache.exists()
        assert repo.materialize(handle) == cache


def test_streaming_and_finalization_share_file_locks(
    published: tuple[ArtifactRepository, ArtifactHandle, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finalization waits for an in-flight stream and late duplicate events are safe."""
    repo, handle, source = published
    original_fetch = repo._fetch
    writing = threading.Event()
    release = threading.Event()
    finalizing = threading.Event()
    original_locks = artifacts._file_locks

    def fetch(
        handle: ArtifactHandle,
        name: str,
        expected: int | dict[str, int | str],
        staging: Path,
    ) -> None:
        if name == "file-0.bin" and isinstance(expected, int):
            writing.set()
            assert release.wait(10)
        original_fetch(handle, name, expected, staging)

    @contextmanager
    def file_locks(
        cache: Path, names: Iterable[str], *, all_stripes: bool = False
    ) -> Iterator[None]:
        names = tuple(names)
        if len(names) > 1:
            finalizing.set()
        with original_locks(cache, names, all_stripes=all_stripes):
            yield

    monkeypatch.setattr(artifacts, "_file_locks", file_locks)
    monkeypatch.setattr(repo, "_fetch", fetch)
    event = ArtifactEvent(
        "file", handle, "file-0.bin", (source / "file-0.bin").stat().st_size
    )
    with scoped_scratch_dir(tmp_path / "replica"), ThreadPoolExecutor(2) as pool:
        receiving = pool.submit(copy_context().run, repo.receive, event)
        try:
            assert writing.wait(10)
            materializing = pool.submit(copy_context().run, repo.materialize, handle)
            assert finalizing.wait(10)
            with pytest.raises(TimeoutError):
                materializing.result(timeout=0.1)
            assert not repo._cache(handle).exists()
        finally:
            release.set()
        receiving.result(timeout=10)
        cache = materializing.result(timeout=10)
        repo.receive(event)
        assert (cache / "file-0.bin").read_bytes() == (
            source / "file-0.bin"
        ).read_bytes()


@pytest.mark.skipif(
    os.environ.get("KUMO_RAY_INTEGRATION") != "1",
    reason="opt-in Ray receiver concurrency test",
)
def test_ray_replica_receives_files_in_parallel(
    published: tuple[ArtifactRepository, ArtifactHandle, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The production replica factory starts a threaded actor with parallel receives."""
    import ray

    repo, handle, source = published

    class ObservedReplica(clusters._Replica):
        """Record simultaneous fetches while keeping real replica transport."""

        def __init__(
            self, connector: Connector, path: str, uri: str, scratch: str
        ) -> None:
            super().__init__(connector, path, uri, scratch)
            self.active = 0
            self.maximum = 0
            self.meter_lock = threading.Lock()
            overlapping = threading.Event()
            original_fetch = self.repo._fetch

            def fetch(
                handle: ArtifactHandle,
                name: str,
                expected: int | dict[str, int | str],
                staging: Path,
            ) -> None:
                with self.meter_lock:
                    self.active += 1
                    self.maximum = max(self.maximum, self.active)
                    if self.active >= 2:
                        overlapping.set()
                try:
                    assert overlapping.wait(15)
                    original_fetch(handle, name, expected, staging)
                finally:
                    with self.meter_lock:
                        self.active -= 1

            object.__setattr__(self.repo, "_fetch", fetch)

        def concurrency(self) -> tuple[int, int]:
            """Return peak and current file-transfer counts."""
            return self.maximum, self.active

    ray.init(num_cpus=1, include_dashboard=False, log_to_driver=False)
    producer = object.__new__(clusters._Producer)
    producer.settings = repo.settings
    producer.scratch = str(tmp_path / "ray-replica")
    producer.replicas = {}
    try:
        monkeypatch.setattr(clusters, "_Replica", ObservedReplica)
        actor = producer.replica_for(ray.get_runtime_context().get_node_id())
        ray.get(
            [
                actor.receive.remote(
                    ArtifactEvent("file", handle, file.name, file.stat().st_size)
                )
                for file in source.iterdir()
            ],
            timeout=45,
        )
        maximum, active = ray.get(actor.concurrency.remote())
        assert 2 <= maximum <= _DOWNLOAD_WORKERS
        assert active == 0
    finally:
        producer.shutdown()
        ray.shutdown()


def test_abort_waits_for_writers_then_discards_staging(
    published: tuple[ArtifactRepository, ArtifactHandle, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Aborts reclaim staged bytes after active writers stop, fencing late events."""
    repo, handle, source = published
    original_fetch = repo._fetch
    original_locks = artifacts._file_locks
    writing = threading.Event()
    aborting = threading.Event()
    release = threading.Event()

    def fetch(
        handle: ArtifactHandle,
        name: str,
        expected: int | dict[str, int | str],
        staging: Path,
    ) -> None:
        if name == "file-1.bin":
            writing.set()
            assert release.wait(10)
        original_fetch(handle, name, expected, staging)

    @contextmanager
    def locks(
        cache: Path, names: Iterable[str], *, all_stripes: bool = False
    ) -> Iterator[None]:
        if all_stripes:
            aborting.set()
        with original_locks(cache, names, all_stripes=all_stripes):
            yield

    with scoped_scratch_dir(tmp_path / "replica"), ThreadPoolExecutor(2) as pool:
        file = source / "file-0.bin"
        repo.receive(ArtifactEvent("file", handle, file.name, file.stat().st_size))
        monkeypatch.setattr(repo, "_fetch", fetch)
        monkeypatch.setattr(artifacts, "_file_locks", locks)
        event = ArtifactEvent(
            "file", handle, "file-1.bin", (source / "file-1.bin").stat().st_size
        )
        receiving = pool.submit(copy_context().run, repo.receive, event)
        try:
            assert writing.wait(10)
            stopped = pool.submit(
                copy_context().run, repo.receive, ArtifactEvent("abort", handle)
            )
            assert aborting.wait(10)
            assert repo._cache(handle).with_suffix(".aborted").exists()
            with pytest.raises(TimeoutError):
                stopped.result(timeout=0.1)
        finally:
            release.set()
        receiving.result(timeout=10)
        stopped.result(timeout=10)
        assert not repo._cache(handle).with_suffix(".staging").exists()
        repo.receive(event)
        assert not repo._cache(handle).with_suffix(".staging").exists()
