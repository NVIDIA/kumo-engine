# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publication, streaming replication, immutable reuse, and failure recovery."""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest

from kumo.engine._artifact_repository import ArtifactEvent, ArtifactRepository
from kumo.engine._mlops import MLOps
from kumo.engine._scratch import scoped_scratch_dir
from kumo.engine.connector import FileConnector


@pytest.fixture
def repository_pair(tmp_path: Path) -> tuple[ArtifactRepository, Path, Path]:
    """Provide real file transport between isolated producer and replica roots."""
    storage = tmp_path / "storage"
    storage.mkdir()
    connector = FileConnector(root_dir=str(storage))
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.bin").write_bytes(b"first completed file")
    (source / "nested").mkdir()
    (source / "nested/b.bin").write_bytes(b"last completed file")
    return ArtifactRepository(MLOps((connector, ""))), source, storage


def test_replication_starts_before_publication_finishes(
    repository_pair: tuple[ArtifactRepository, Path, Path], tmp_path: Path
) -> None:
    """An earlier file reaches staging before the later upload or commit."""
    repo, source, storage = repository_pair
    replica = ArtifactRepository(repo.settings)
    events = []

    def observe(event: ArtifactEvent) -> None:
        events.append(event)
        replica.receive(event)
        if event.action == "file" and event.relative_path == "a.bin":
            cache = replica._cache(event.handle)
            assert (cache.with_suffix(".staging") / "a.bin").read_bytes() == (
                source / "a.bin"
            ).read_bytes()
            assert not cache.exists()
            assert not (storage / event.handle.path / "kumo_artifact.json").exists()
        if event.action == "commit":
            replica.materialize(event.handle)

    repo.observer = observe
    with scoped_scratch_dir(tmp_path / "replica"):
        handle = repo._publish_native(
            "ingested_training_table", "tt-example", source, {"rows": "native"}
        )
        local = replica.materialize(handle)
        assert (local / "nested/b.bin").read_bytes() == (
            source / "nested/b.bin"
        ).read_bytes()
        assert [event.action for event in events] == ["start", "file", "file", "commit"]
        assert repo.lookup("ingested_training_table", handle.key) == handle


def test_reuse_has_no_uploads_or_notifications(
    repository_pair: tuple[ArtifactRepository, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid hit keeps the generation and provenance untouched."""
    repo, source, _ = repository_pair
    first = repo._publish_native(
        "ingested_training_table", "tt-example", source, {"value": "original"}
    )
    monkeypatch.setattr(
        "kumo.engine._artifact_repository._open_output",
        Mock(side_effect=AssertionError("cache hit uploaded a payload")),
    )
    repo.observer = Mock(side_effect=AssertionError("cache hit emitted an event"))
    second = repo._publish_native(
        "ingested_training_table", "tt-example", source, {"value": "replacement"}
    )
    assert first == second
    assert repo.manifest(first)["metadata"] == {"value": "original"}


def test_duplicate_and_missing_events_reconcile(
    repository_pair: tuple[ArtifactRepository, Path, Path], tmp_path: Path
) -> None:
    """Final inventory recovers missed notifications and ignores duplicates."""
    repo, source, _ = repository_pair
    handle = repo._publish_native("ingested_training_table", "tt-example", source, {})
    with scoped_scratch_dir(tmp_path / "replica"):
        event = ArtifactEvent(
            "file", handle, "a.bin", (source / "a.bin").stat().st_size
        )
        repo.receive(event)
        repo.receive(event)
        local = repo.materialize(handle)
        assert (local / "nested/b.bin").read_bytes() == b"last completed file"
        assert repo.materialize(handle) == local


def test_abort_fences_late_events_and_retry_recovers(
    repository_pair: tuple[ArtifactRepository, Path, Path], tmp_path: Path
) -> None:
    """Failed notification leaves a miss; retries use a fresh immutable generation."""
    repo, source, _ = repository_pair
    events = []

    def fail(event: ArtifactEvent) -> None:
        events.append(event)
        repo.receive(event)
        if event.action == "file":
            raise OSError("replica unavailable")

    repo.observer = fail
    with scoped_scratch_dir(tmp_path / "replica"):
        with pytest.raises(OSError, match="unavailable"):
            repo._publish_native("ingested_training_table", "tt-example", source, {})
        assert repo.lookup("ingested_training_table", "tt-example") is None
        aborted = events[-1].handle
        repo.receive(ArtifactEvent("file", aborted, "late.bin", 1))
        assert not (repo._cache(aborted).with_suffix(".staging") / "late.bin").exists()
        repo.observer = None
        retried = repo._publish_native(
            "ingested_training_table", "tt-example", source, {}
        )
        assert retried.generation != aborted.generation
        assert repo.materialize(retried).is_dir()


def test_corrupt_committed_payload_is_reported(
    repository_pair: tuple[ArtifactRepository, Path, Path], tmp_path: Path
) -> None:
    """A corrupt publication is never silently overwritten."""
    repo, source, storage = repository_pair
    handle = repo._publish_native("ingested_training_table", "tt-example", source, {})
    (storage / handle.path / handle.generation / "files/a.bin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt committed"):
        repo._publish_native("ingested_training_table", "tt-example", source, {})
    with scoped_scratch_dir(tmp_path / "replica"):
        with pytest.raises(ValueError, match="Truncated|Corrupt"):
            repo.materialize(handle)
        assert not repo._cache(handle).exists()


def test_incompatible_commit_is_reported(
    repository_pair: tuple[ArtifactRepository, Path, Path],
) -> None:
    """Build incompatibility fails reuse before reading payloads."""
    repo, source, storage = repository_pair
    handle = repo._publish_native("ingested_training_table", "tt-example", source, {})
    inventory = storage / handle.path / handle.generation / "inventory.json"
    manifest = json.loads(inventory.read_text())
    manifest["compatibility"]["diskgraph"] = "incompatible"
    inventory.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="incompatible"):
        repo.lookup("ingested_training_table", "tt-example")


@pytest.mark.parametrize("name", ["../escape", "/absolute", "nested/../escape", "a\\b"])
def test_event_paths_are_confined(
    repository_pair: tuple[ArtifactRepository, Path, Path], name: str, tmp_path: Path
) -> None:
    """Untrusted event paths cannot escape the node-local generation cache."""
    repo, source, _ = repository_pair
    handle = repo._publish_native("ingested_training_table", "tt-example", source, {})
    with (
        scoped_scratch_dir(tmp_path / "replica"),
        pytest.raises(ValueError, match="relative path"),
    ):
        repo.receive(ArtifactEvent("file", handle, name, 1))


def test_later_upload_blocks_while_earlier_file_replicates(
    repository_pair: tuple[ArtifactRepository, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replica consumes file one while file two's upload remains open."""
    import threading
    from contextlib import contextmanager

    from kumo.engine import _artifact_repository as storage

    repo, source, _ = repository_pair
    original = storage._open_output
    downloaded = threading.Event()
    later_closed = threading.Event()
    later_opened = threading.Event()

    @contextmanager
    def two_workers(_items: object) -> Iterator[int]:
        yield 2

    @contextmanager
    def blocked(filesystem, path: str, size: int):
        with original(filesystem, path, size) as stream:
            if path.endswith("nested/b.bin"):
                later_opened.set()
            yield stream
            if path.endswith("nested/b.bin"):
                assert downloaded.wait(5)
        if path.endswith("nested/b.bin"):
            later_closed.set()

    def observe(event: ArtifactEvent) -> None:
        repo.receive(event)
        if event.action == "file" and event.relative_path == "a.bin":
            assert later_opened.wait(5)
            assert not later_closed.is_set()
            assert (
                repo._cache(event.handle).with_suffix(".staging") / "a.bin"
            ).read_bytes() == (source / "a.bin").read_bytes()
            downloaded.set()

    monkeypatch.setattr("kumo_core.sources.object_store.copies", two_workers)
    monkeypatch.setattr(storage, "_open_output", blocked)
    repo.observer = observe
    with scoped_scratch_dir(tmp_path / "replica"):
        handle = repo._publish_native(
            "ingested_training_table", "tt-example", source, {}
        )
        assert repo.materialize(handle).is_dir()
    assert downloaded.is_set() and later_closed.is_set()


def test_interrupted_staging_is_repaired(
    repository_pair: tuple[ArtifactRepository, Path, Path], tmp_path: Path
) -> None:
    """Same-size partial staging is fetched again before exposure."""
    repo, source, _ = repository_pair
    handle = repo._publish_native("ingested_training_table", "tt-example", source, {})
    with scoped_scratch_dir(tmp_path / "replica"):
        staging = repo._cache(handle).with_suffix(".staging")
        staging.mkdir(parents=True)
        original = (source / "a.bin").read_bytes()
        (staging / "a.bin").write_bytes(b"x" * len(original))
        assert (repo.materialize(handle) / "a.bin").read_bytes() == original


@pytest.mark.parametrize("reference", [None, [], {}, {"generation": "../escape"}])
def test_malformed_committed_reference_is_reported(
    repository_pair: tuple[ArtifactRepository, Path, Path], reference: object
) -> None:
    """Present but malformed references cannot be treated as cache misses."""
    repo, source, storage = repository_pair
    handle = repo._publish_native("ingested_training_table", "tt-example", source, {})
    marker = storage / handle.path / "kumo_artifact.json"
    marker.write_text(json.dumps(reference))
    with pytest.raises(ValueError, match="Corrupt native artifact reference"):
        repo.lookup("ingested_training_table", "tt-example")


def test_legacy_warehouse_reader_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    """Warehouse row sources bypass native bundle detection."""
    from unittest.mock import MagicMock

    from kumo.engine.pquery.training_table import TrainingTable

    connector = MagicMock()
    monkeypatch.setattr("kumo.engine.connector.file_store", lambda *args: None)
    expected = object()
    legacy = Mock(return_value=expected)
    monkeypatch.setattr(TrainingTable, "from_source_table", legacy)
    result = TrainingTable.load_from_connector(
        connector, path="DB.SCHEMA.ROWS", pquery=Mock(), snapshot=Mock()
    )
    assert result is expected
    legacy.assert_called_once()
