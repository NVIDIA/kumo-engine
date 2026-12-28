# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for parallel SHA-256 hashing and S3ArtifactStore."""

from __future__ import annotations

import hashlib
import io
import os
import sys
import threading
from pathlib import Path
from typing import Any

import boto3
import pytest
from botocore.exceptions import ClientError

from kumo.pytorch.runtime import s3store
from kumo.pytorch.runtime.s3store import (
    DEFAULT_MULTIPART_CHUNKSIZE,
    DEFAULT_MULTIPART_THRESHOLD,
    DEFAULT_TRANSFER_CONCURRENCY,
    S3ArtifactStore,
)
from kumo.pytorch.runtime.store import LOCAL_MANIFEST, local_files, manifest_digest


class _FakeS3Client:
    """Thread-safe in-memory S3 client enforcing ``If-None-Match: *``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.objects: dict[tuple[str, str], bytes] = {}
        self.upload_configs: list[Any] = []
        self.download_configs: list[Any] = []

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        IfNoneMatch: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        with self._lock:
            if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
                raise ClientError(
                    {
                        "Error": {
                            "Code": "PreconditionFailed",
                            "Message": "Precondition failed",
                        },
                        "ResponseMetadata": {"HTTPStatusCode": 412},
                    },
                    "PutObject",
                )
            self.objects[(Bucket, Key)] = bytes(Body)
        return {"ETag": '"etag"'}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        with self._lock:
            payload = self.objects.get((Bucket, Key))
        if payload is None:
            raise ClientError(
                {
                    "Error": {"Code": "NoSuchKey", "Message": "Not found"},
                    "ResponseMetadata": {"HTTPStatusCode": 404},
                },
                "GetObject",
            )
        return {"Body": io.BytesIO(payload)}

    def upload_file(
        self, Filename: str, Bucket: str, Key: str, *, Config: Any = None
    ) -> None:
        data = Path(Filename).read_bytes()
        with self._lock:
            self.upload_configs.append(Config)
            self.objects[(Bucket, Key)] = data

    def download_file(
        self, Bucket: str, Key: str, Filename: str, *, Config: Any = None
    ) -> None:
        with self._lock:
            self.download_configs.append(Config)
            data = self.objects[(Bucket, Key)]
        Path(Filename).write_bytes(data)


def _sequential_local_files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != LOCAL_MANIFEST
    }


def test_parallel_local_files_matches_sequential_reference(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact"
    (artifact / "nested" / "deep").mkdir(parents=True)
    for index in range(24):
        target = (
            artifact / "nested" / "deep" / f"shard-{index:02d}.bin"
            if index % 3 == 0
            else artifact / f"part-{index:02d}.bin"
        )
        # Mix empty, small, and multi-megabyte files.
        size = 0 if index == 0 else ((index % 5) + 1) * 256 * 1024
        target.write_bytes(os.urandom(size))
    # Local manifest marker must be excluded, matching sequential behavior.
    (artifact / LOCAL_MANIFEST).write_text('{"ignored": true}')

    expected = _sequential_local_files(artifact)
    actual = local_files(artifact, max_workers=8)

    assert list(actual.items()) == list(expected.items())
    assert manifest_digest(actual) == manifest_digest(expected)


def test_s3_store_uses_kumo_s3_session_when_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    kumo_s3_os = pytest.importorskip("kumo_s3.object_store")
    fake = _FakeS3Client()
    captured: dict[str, Any] = {}

    def fake_s3_client(**kwargs: Any) -> _FakeS3Client:
        captured.update(kwargs)
        return fake

    monkeypatch.setattr(kumo_s3_os, "s3_client", fake_s3_client)

    store = S3ArtifactStore(
        "test-bucket",
        "artifacts/v1",
        max_workers=12,
        endpoint_url="https://s3.local:9000",
        region_name="us-west-2",
    )

    assert store._s3 is fake
    assert captured["bucket"] == "test-bucket"
    assert captured["endpoint_url"] == "https://s3.local:9000"
    assert captured["region_name"] == "us-west-2"
    assert captured["max_pool_connections"] >= 24
    assert store.max_workers == 12
    assert store.transfer_config.multipart_threshold == DEFAULT_MULTIPART_THRESHOLD
    assert store.transfer_config.multipart_chunksize == DEFAULT_MULTIPART_CHUNKSIZE
    assert store.transfer_config.max_concurrency == DEFAULT_TRANSFER_CONCURRENCY


def test_s3_store_falls_back_cleanly_without_kumo_s3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "kumo_s3", None)
    monkeypatch.setitem(sys.modules, "kumo_s3.object_store", None)

    fake = _FakeS3Client()
    boto_calls: list[dict[str, Any]] = []

    class _FakeBotoSession:
        def client(self, service: str, **kwargs: Any) -> _FakeS3Client:
            boto_calls.append({"service": service, **kwargs})
            return fake

    monkeypatch.setattr(boto3, "Session", _FakeBotoSession)

    store = S3ArtifactStore.from_uri("s3://standalone-bucket/prefix", max_workers=4)

    assert len(boto_calls) == 1
    assert boto_calls[0]["service"] == "s3"
    assert boto_calls[0]["config"].max_pool_connections >= 8

    # First-writer-wins text creation works without kumo_s3.
    assert store.create_text("jobs/1/ready.json", '{"ok": true}') is True
    assert store.create_text("jobs/1/ready.json", '{"ok": false}') is False
    assert store.get_text("jobs/1/ready.json") == '{"ok": true}'

    # Publish + fetch + tamper check work end to end without kumo_s3.
    source_a = tmp_path / "a"
    source_b = tmp_path / "b"
    for directory, content in ((source_a, b"first-writer"), (source_b, b"second-writer")):
        (directory / "sub").mkdir(parents=True)
        (directory / "sub" / "weights.bin").write_bytes(content)

    winner = store.publish(str(source_a), "index-1")
    assert store.publish(str(source_b), "index-1") == winner

    dest = Path(store.fetch("index-1", str(tmp_path / "cache" / "index-1")))
    assert (dest / "sub" / "weights.bin").read_bytes() == b"first-writer"
    assert fake.upload_configs and all(
        cfg.multipart_chunksize == DEFAULT_MULTIPART_CHUNKSIZE for cfg in fake.upload_configs
    )
    assert fake.download_configs and all(
        cfg.max_concurrency == DEFAULT_TRANSFER_CONCURRENCY for cfg in fake.download_configs
    )


def test_s3_store_parallel_publish_fetch_and_integrity(tmp_path: Path) -> None:
    fake = _FakeS3Client()
    store = S3ArtifactStore("test-bucket", "runs", max_workers=8, client=fake)

    source = tmp_path / "src"
    (source / "tables").mkdir(parents=True)
    for idx in range(12):
        (source / "tables" / f"part-{idx:03d}.bin").write_bytes(
            f"payload-{idx}-".encode() * 1024
        )

    manifest = store.publish(str(source), "snap-42")
    assert manifest.files == _sequential_local_files(source)

    fetched = Path(store.fetch("snap-42", str(tmp_path / "fetched" / "snap-42")))
    for idx in range(12):
        assert (fetched / "tables" / f"part-{idx:03d}.bin").read_bytes() == (
            source / "tables" / f"part-{idx:03d}.bin"
        ).read_bytes()

    # Corrupt one remote object and verify fetch rejects it.
    bad_key = f"runs/snap-42/uploads/{manifest.upload}/tables/part-000.bin"
    fake.objects[("test-bucket", bad_key)] = b"corrupted"
    with pytest.raises(ValueError, match="does not match its digest"):
        store.fetch("snap-42", str(tmp_path / "fresh" / "snap-42"))


def test_s3_store_worker_env_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KUMO_S3_STORE_WORKERS", raising=False)
    monkeypatch.delenv("KUMO_ARTIFACT_TRANSFER_WORKERS", raising=False)
    assert s3store.default_transfer_workers() == min(os.cpu_count() or 16, 64)

    monkeypatch.setenv("KUMO_ARTIFACT_TRANSFER_WORKERS", "24")
    assert s3store.default_transfer_workers() == 24

    monkeypatch.setenv("KUMO_S3_STORE_WORKERS", "48")
    assert s3store.default_transfer_workers() == 48

    monkeypatch.setenv("KUMO_S3_STORE_WORKERS", "0")
    with pytest.raises(ValueError, match="must be >= 1"):
        s3store.default_transfer_workers()
