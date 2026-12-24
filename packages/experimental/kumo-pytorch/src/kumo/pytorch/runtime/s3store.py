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

import boto3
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

_PARALLEL = 16


class S3ArtifactStore:
    def __init__(self, bucket: str, prefix: str = "") -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self._s3 = boto3.client("s3", config=Config(max_pool_connections=2 * _PARALLEL))

    @staticmethod
    def from_uri(uri: str) -> S3ArtifactStore:
        bucket, _, prefix = uri.removeprefix("s3://").partition("/")
        return S3ArtifactStore(bucket, prefix)

    def _key(self, path: str) -> str:
        return f"{self.prefix}/{path}" if self.prefix else path

    def put_text(self, path: str, text: str) -> None:
        self._s3.put_object(Bucket=self.bucket, Key=self._key(path), Body=text.encode())

    def create_text(self, path: str, text: str) -> bool:
        """Create ``path`` only if it does not exist; False when another writer got there first."""
        try:
            self._s3.put_object(
                Bucket=self.bucket, Key=self._key(path), Body=text.encode(), IfNoneMatch="*"
            )
        except ClientError as error:
            if error.response["Error"]["Code"] in ("PreconditionFailed", "ConditionalRequestConflict"):
                return False
            raise
        return True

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
        existing = self.committed(key)
        if existing is not None:
            return existing
        source = Path(local_dir)
        files = local_files(source)
        upload = uuid.uuid4().hex
        base = self._key(f"{safe_key(key)}/uploads/{upload}")

        def put(relative: str) -> None:
            self._s3.upload_file(str(source / relative), self.bucket, f"{base}/{relative}")

        with ThreadPoolExecutor(_PARALLEL) as pool:
            list(pool.map(put, files))
        manifest = Manifest(key, files, manifest_digest(files), upload)
        try:
            self._s3.put_object(
                Bucket=self.bucket,
                Key=self._key(f"{key}/{MANIFEST}"),
                Body=manifest.to_json().encode(),
                IfNoneMatch="*",
            )
        except ClientError as error:
            if error.response["Error"]["Code"] not in ("PreconditionFailed", "ConditionalRequestConflict"):
                raise
            winner = self.committed(key)
            assert winner is not None
            return winner
        return manifest

    def fetch(self, key: str, local_dir: str, *, timeout: float = 600.0) -> str:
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
        base = self._key(f"{key}/uploads/{manifest.upload}")

        def get(item: tuple[str, str]) -> str | None:
            relative, expected = item
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            self._s3.download_file(self.bucket, f"{base}/{relative}", str(path))
            return None if digest_file(path) == expected else relative

        with ThreadPoolExecutor(_PARALLEL) as pool:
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
