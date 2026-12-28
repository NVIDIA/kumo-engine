# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest
from botocore.config import Config
from botocore.exceptions import ClientError

import kumo_s3
from fakes import FakeSession
from kumo_s3 import object_store
from kumo_s3.object_store import (
    AlreadyExistsError,
    put_object_if_absent,
    s3_client,
)
from kumo_s3.session import S3_MAX_RETRIES

BUCKET = "example-test-bucket"


class _RecordingSession(FakeSession):
    def __init__(self, *, region_name: str | None = None) -> None:
        super().__init__(region_name=region_name)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def client(self, service: str, **kwargs: Any) -> Any:
        self.calls.append((service, kwargs))
        return SimpleNamespace(service=service, kwargs=kwargs)


class _AtomicFakeS3:
    """In-memory S3 mock enforcing atomic ``If-None-Match: *`` semantics."""

    def __init__(self, conflict_code: str = "PreconditionFailed") -> None:
        self._lock = threading.Lock()
        self._conflict_code = conflict_code
        self.objects: dict[tuple[str, str], bytes] = {}
        self.put_calls: list[dict[str, Any]] = []

    def put_object(self, **kwargs: Any) -> dict[str, Any]:
        bucket = kwargs["Bucket"]
        key = kwargs["Key"]
        body = kwargs["Body"]
        if_none_match = kwargs.get("IfNoneMatch")
        with self._lock:
            self.put_calls.append(kwargs)
            if if_none_match == "*" and (bucket, key) in self.objects:
                status = 409 if self._conflict_code == "ConditionalRequestConflict" else 412
                raise ClientError(
                    {
                        "Error": {
                            "Code": self._conflict_code,
                            "Message": "At least one of the pre-conditions you specified did not hold",
                        },
                        "ResponseMetadata": {"HTTPStatusCode": status},
                    },
                    "PutObject",
                )
            self.objects[(bucket, key)] = bytes(body)
            return {"ETag": '"fake-etag"'}


def test_top_level_lazy_exports():
    assert kumo_s3.AlreadyExistsError is AlreadyExistsError
    assert kumo_s3.s3_client is s3_client
    assert kumo_s3.put_object_if_absent is put_object_if_absent


def test_s3_client_uses_buckets_region_and_retries(monkeypatch):
    session = _RecordingSession(region_name="us-west-2")
    monkeypatch.setattr(object_store, "bucket_region", lambda bucket: "eu-west-1")

    client = s3_client(session=session, bucket=BUCKET, max_pool_connections=64)

    assert client.service == "s3"
    _, kwargs = session.calls[0]
    assert kwargs["region_name"] == "eu-west-1"
    assert "endpoint_url" not in kwargs
    assert kwargs["config"].max_pool_connections == 64
    assert kwargs["config"].retries == {
        "max_attempts": S3_MAX_RETRIES,
        "mode": "standard",
    }


def test_s3_client_skips_aws_region_resolver_for_custom_endpoint(monkeypatch):
    session = _RecordingSession(region_name="us-west-2")
    probed: list[str] = []
    monkeypatch.setattr(
        object_store,
        "bucket_region",
        lambda bucket: probed.append(bucket) or "us-east-1",
    )
    connection = SimpleNamespace(
        endpoint_url="https://minio.internal:9000",
        region="us-east-2",
        addressing_style="path",
    )

    s3_client(session=session, bucket=BUCKET, connection=connection)

    assert probed == []
    _, kwargs = session.calls[0]
    assert kwargs["endpoint_url"] == "https://minio.internal:9000"
    assert kwargs["region_name"] == "us-east-2"
    assert kwargs["config"].s3 == {"addressing_style": "path"}


def test_s3_client_merges_caller_config(monkeypatch):
    session = _RecordingSession(region_name="us-east-1")
    monkeypatch.setattr(object_store, "bucket_region", lambda bucket: "us-east-1")

    s3_client(
        session=session,
        bucket=BUCKET,
        max_pool_connections=32,
        config=Config(read_timeout=120),
    )

    _, kwargs = session.calls[0]
    assert kwargs["config"].max_pool_connections == 32
    assert kwargs["config"].read_timeout == 120


def test_put_object_if_absent_first_writer_wins():
    fake = _AtomicFakeS3()

    response = put_object_if_absent(BUCKET, "artifacts/k/MANIFEST.json", "winner", client=fake)
    assert response["ETag"] == '"fake-etag"'
    assert fake.objects[(BUCKET, "artifacts/k/MANIFEST.json")] == b"winner"
    assert fake.put_calls[0]["IfNoneMatch"] == "*"

    with pytest.raises(AlreadyExistsError) as exc_info:
        put_object_if_absent(BUCKET, "artifacts/k/MANIFEST.json", b"loser", client=fake)

    assert isinstance(exc_info.value, FileExistsError)
    assert exc_info.value.bucket == BUCKET
    assert exc_info.value.key == "artifacts/k/MANIFEST.json"
    assert fake.objects[(BUCKET, "artifacts/k/MANIFEST.json")] == b"winner"


def test_put_object_if_absent_handles_conditional_request_conflict():
    fake = _AtomicFakeS3(conflict_code="ConditionalRequestConflict")
    put_object_if_absent(BUCKET, "k/MANIFEST.json", b"first", client=fake)

    with pytest.raises(AlreadyExistsError):
        put_object_if_absent(BUCKET, "k/MANIFEST.json", b"second", client=fake)


def test_put_object_if_absent_concurrent_race_single_winner():
    fake = _AtomicFakeS3()
    writers = 16
    barrier = threading.Barrier(writers)

    def race(writer_id: int) -> tuple[str, int]:
        barrier.wait()
        try:
            put_object_if_absent(
                BUCKET,
                "shared/MANIFEST.json",
                f"writer-{writer_id}".encode(),
                client=fake,
            )
            return ("won", writer_id)
        except AlreadyExistsError:
            return ("lost", writer_id)

    with ThreadPoolExecutor(max_workers=writers) as pool:
        results = list(pool.map(race, range(writers)))

    winners = [writer_id for status, writer_id in results if status == "won"]
    losers = [writer_id for status, writer_id in results if status == "lost"]
    assert len(winners) == 1
    assert len(losers) == writers - 1
    assert fake.objects[(BUCKET, "shared/MANIFEST.json")] == f"writer-{winners[0]}".encode()


def test_put_object_if_absent_propagates_non_precondition_errors():
    def fail_access_denied(**kwargs: Any) -> None:
        raise ClientError(
            {
                "Error": {"Code": "AccessDenied", "Message": "Access Denied"},
                "ResponseMetadata": {"HTTPStatusCode": 403},
            },
            "PutObject",
        )

    fake = SimpleNamespace(put_object=fail_access_denied)
    with pytest.raises(ClientError) as exc_info:
        put_object_if_absent(BUCKET, "restricted/key", b"data", client=fake)
    assert exc_info.value.response["Error"]["Code"] == "AccessDenied"
