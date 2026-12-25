# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``s3://bucket/prefix``: the artifact store on S3; credentials from the host environment.

Same layout and commit rule as the file store: uploads under ``<key>/uploads/<id>/``,
then ``<key>/MANIFEST.json`` created with ``If-None-Match: *``, so the first commit wins.
"""

from __future__ import annotations

import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import ClientError

from kumo.pytorch.runtime.store import (
    LOCAL_MANIFEST,
    MANIFEST,
    Manifest,
    digest_file,
    local_files,
    manifest_digest,
    safe_key,
)

DEFAULT_MULTIPART_THRESHOLD = 64 << 20  # 64 MiB
DEFAULT_MULTIPART_CHUNKSIZE = 64 << 20  # 64 MiB
DEFAULT_TRANSFER_CONCURRENCY = 8
_MAX_TRANSFER_WORKERS = 64
_TRANSFER_WORKERS_ENV_VARS = ("KUMO_S3_STORE_WORKERS", "KUMO_ARTIFACT_TRANSFER_WORKERS")
_S3_MAX_RETRIES = 10


def default_transfer_workers() -> int:
    """High-throughput worker count for concurrent S3 artifact transfers."""
    for env_var in _TRANSFER_WORKERS_ENV_VARS:
        raw = os.environ.get(env_var, "").strip()
        if raw:
            try:
                value = int(raw)
            except ValueError as error:
                raise ValueError(f"{env_var} must be a positive integer, got {raw!r}") from error
            if value < 1:
                raise ValueError(f"{env_var} must be >= 1, got {value}")
            return value
    return min(os.cpu_count() or 16, _MAX_TRANSFER_WORKERS)


def default_transfer_config() -> TransferConfig:
    """Multipart S3 transfer configuration tuned for high-bandwidth links."""
    return TransferConfig(
        multipart_threshold=DEFAULT_MULTIPART_THRESHOLD,
        multipart_chunksize=DEFAULT_MULTIPART_CHUNKSIZE,
        max_concurrency=DEFAULT_TRANSFER_CONCURRENCY,
    )


def _load_kumo_s3() -> Any | None:
    """Load ``kumo_s3.object_store`` when ``kumo-s3`` is installed, else ``None``."""
    try:
        from kumo_s3 import object_store
    except ImportError:
        return None
    return object_store


def _build_s3_client(
    bucket: str,
    *,
    max_pool_connections: int,
    session: Any = None,
    endpoint_url: str | None = None,
    region_name: str | None = None,
) -> Any:
    kumo_s3_os = _load_kumo_s3()
    if kumo_s3_os is not None:
        return kumo_s3_os.s3_client(
            session=session,
            bucket=bucket,
            region_name=region_name,
            endpoint_url=endpoint_url,
            max_pool_connections=max_pool_connections,
        )
    active_session = session if session is not None else boto3.Session()
    client_kwargs: dict[str, Any] = {
        "config": Config(
            max_pool_connections=max_pool_connections,
            retries={"max_attempts": _S3_MAX_RETRIES, "mode": "standard"},
        ),
    }
    if region_name is not None:
        client_kwargs["region_name"] = region_name
    if endpoint_url is not None:
        client_kwargs["endpoint_url"] = endpoint_url
    return active_session.client("s3", **client_kwargs)


def _put_if_absent(client: Any, bucket: str, key: str, body: bytes) -> bool:
    kumo_s3_os = _load_kumo_s3()
    if kumo_s3_os is not None:
        try:
            kumo_s3_os.put_object_if_absent(bucket, key, body, client=client)
        except kumo_s3_os.AlreadyExistsError:
            return False
        return True
    try:
        client.put_object(Bucket=bucket, Key=key, Body=body, IfNoneMatch="*")
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in ("PreconditionFailed", "ConditionalRequestConflict") or status == 412:
            return False
        raise
    return True


class S3ArtifactStore:
    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        *,
        max_workers: int | None = None,
        transfer_config: TransferConfig | None = None,
        client: Any = None,
        session: Any = None,
        endpoint_url: str | None = None,
        region_name: str | None = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self._workers = (
            default_transfer_workers() if max_workers is None else max(1, max_workers)
        )
        self._transfer_config = (
            transfer_config if transfer_config is not None else default_transfer_config()
        )
        pool_connections = max(
            2 * self._workers,
            min(self._workers * max(1, self._transfer_config.max_concurrency), 512),
        )
        self._s3 = (
            client
            if client is not None
            else _build_s3_client(
                bucket,
                max_pool_connections=pool_connections,
                session=session,
                endpoint_url=endpoint_url,
                region_name=region_name,
            )
        )

    @property
    def max_workers(self) -> int:
        return self._workers

    @property
    def transfer_config(self) -> TransferConfig:
        return self._transfer_config

    @staticmethod
    def from_uri(uri: str, **kwargs: Any) -> S3ArtifactStore:
        bucket, _, prefix = uri.removeprefix("s3://").partition("/")
        return S3ArtifactStore(bucket, prefix, **kwargs)

    def _key(self, path: str) -> str:
        return f"{self.prefix}/{path}" if self.prefix else path

    def put_text(self, path: str, text: str) -> None:
        self._s3.put_object(Bucket=self.bucket, Key=self._key(path), Body=text.encode())

    def create_text(self, path: str, text: str) -> bool:
        """Create ``path`` only if it does not exist; False when another writer got there first."""
        return _put_if_absent(self._s3, self.bucket, self._key(path), text.encode())

    def get_text(self, path: str) -> str | None:
        try:
            reply = self._s3.get_object(Bucket=self.bucket, Key=self._key(path))
        except ClientError as error:
            if error.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return None
            raise
        return reply["Body"].read().decode()

    def committed(self, key: str) -> Manifest | None:
        text = self.get_text(f"{safe_key(key)}/{MANIFEST}")
        return None if text is None else Manifest.from_json(text)

    def publish(self, local_dir: str, key: str) -> Manifest:
        key = safe_key(key)
        existing = self.committed(key)
        if existing is not None:
            return existing
        source = Path(local_dir)
        files = local_files(source, max_workers=self._workers)
        upload = uuid.uuid4().hex
        base = self._key(f"{key}/uploads/{upload}")

        def put(relative: str) -> None:
            self._s3.upload_file(
                str(source / relative),
                self.bucket,
                f"{base}/{relative}",
                Config=self._transfer_config,
            )

        if files:
            ordered = sorted(
                files,
                key=lambda relative: (source / relative).stat().st_size,
                reverse=True,
            )
            with ThreadPoolExecutor(max_workers=min(self._workers, len(ordered))) as pool:
                list(pool.map(put, ordered))
        manifest = Manifest(key, files, manifest_digest(files), upload)
        committed = _put_if_absent(
            self._s3,
            self.bucket,
            self._key(f"{key}/{MANIFEST}"),
            manifest.to_json().encode(),
        )
        if not committed:
            winner = self.committed(key)
            assert winner is not None
            return winner
        return manifest

    def fetch(self, key: str, local_dir: str, *, timeout: float = 600.0) -> str:
        key = safe_key(key)
        deadline = time.monotonic() + timeout
        manifest = self.committed(key)
        while manifest is None:
            if time.monotonic() > deadline:
                raise TimeoutError(f"artifact {key!r} was never committed")
            time.sleep(1.0)
            manifest = self.committed(key)
        destination = Path(local_dir)
        marker = destination / LOCAL_MANIFEST
        if marker.exists() and Manifest.from_json(marker.read_text()).digest == manifest.digest:
            return str(destination)
        staging = destination.parent / f".fetch-{destination.name}-{uuid.uuid4().hex[:8]}"
        staging.mkdir(parents=True, exist_ok=True)
        base = self._key(f"{key}/uploads/{manifest.upload}")

        def get(item: tuple[str, str]) -> str | None:
            relative, expected = item
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            self._s3.download_file(
                self.bucket,
                f"{base}/{relative}",
                str(path),
                Config=self._transfer_config,
            )
            return None if digest_file(path) == expected else relative

        bad: list[str] = []
        if manifest.files:
            with ThreadPoolExecutor(max_workers=min(self._workers, len(manifest.files))) as pool:
                bad = [relative for relative in pool.map(get, manifest.files.items()) if relative]
        if bad:
            shutil.rmtree(staging, ignore_errors=True)
            raise ValueError(f"artifact {key!r}: {bad[0]} does not match its digest")
        (staging / LOCAL_MANIFEST).write_text(manifest.to_json())
        if destination.exists():
            shutil.rmtree(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.rename(staging, destination)
        return str(destination)
