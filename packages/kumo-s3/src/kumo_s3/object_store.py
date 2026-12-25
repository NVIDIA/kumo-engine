# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared boto3 S3 client creation and atomic object-store primitives."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from botocore.config import Config
from botocore.exceptions import ClientError

from kumo_s3.session import S3_MAX_RETRIES, ambient_session, bucket_region

logger = logging.getLogger(__name__)

_ALREADY_EXISTS_CODES = frozenset({
    "PreconditionFailed",
    "ConditionalRequestConflict",
})


class AlreadyExistsError(FileExistsError):
    """Raised when an atomic ``If-None-Match: *`` S3 write loses a race."""

    def __init__(self,
                 bucket: str,
                 key: str,
                 message: str | None = None) -> None:
        self.bucket = bucket
        self.key = key
        super().__init__(message or f"s3://{bucket}/{key} already exists")


def s3_client(
    *,
    session: Any = None,
    bucket: str | None = None,
    region_name: str | None = None,
    endpoint_url: str | None = None,
    addressing_style: str | None = None,
    connection: Any = None,
    max_pool_connections: int | None = None,
    max_attempts: int = S3_MAX_RETRIES,
    verify: bool | str | None = None,
    config: Config | None = None,
) -> Any:
    """Create a boto3 S3 client respecting ``kumo-s3``'s session, region,
    endpoint, and retry configuration.

    Region resolution mirrors :func:`kumo_s3.session.filesystem`: an explicit
    ``region_name`` wins; otherwise, for standard AWS endpoints with ``bucket``
    set, the bucket's own region is resolved via :func:`kumo_s3.bucket_region`
    before falling back to ``session.region_name``. Custom endpoints never
    query AWS's unsigned bucket-region resolver.
    """
    active_session = session if session is not None else ambient_session()

    if connection is not None:
        if endpoint_url is None:
            endpoint_url = getattr(connection, "endpoint_url", None)
        if region_name is None:
            region_name = getattr(connection, "region", None)
        if addressing_style is None:
            addressing_style = getattr(connection, "addressing_style", None)

    region = region_name
    if region is None:
        session_region = getattr(active_session, "region_name", None)
        if bucket and not endpoint_url:
            try:
                region = bucket_region(bucket) or session_region
            except Exception as error:  # noqa: BLE001 - best effort
                logger.debug("Could not resolve region for bucket %s: %s",
                             bucket, error)
                region = session_region
        else:
            region = session_region

    config_kwargs: dict[str, Any] = {
        "retries": {
            "max_attempts": max_attempts,
            "mode": "standard",
        },
    }
    if max_pool_connections is not None:
        config_kwargs["max_pool_connections"] = max_pool_connections
    if addressing_style is not None:
        config_kwargs["s3"] = {"addressing_style": addressing_style}

    effective_config = Config(**config_kwargs)
    if config is not None:
        effective_config = effective_config.merge(config)

    client_kwargs: dict[str, Any] = {"config": effective_config}
    if region is not None:
        client_kwargs["region_name"] = region
    if endpoint_url is not None:
        client_kwargs["endpoint_url"] = endpoint_url
    if verify is not None:
        client_kwargs["verify"] = verify

    return active_session.client("s3", **client_kwargs)


def put_object_if_absent(
    bucket: str,
    key: str,
    body: bytes | bytearray | memoryview | str,
    *,
    client: Any = None,
    session: Any = None,
    region_name: str | None = None,
    endpoint_url: str | None = None,
    extra_args: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write ``s3://{bucket}/{key}`` only if it does not exist.

    Uses S3 conditional writes (``If-None-Match: *``). Raises
    :class:`AlreadyExistsError` on ``412 PreconditionFailed`` or
    ``ConditionalRequestConflict`` so callers get clean first-writer-wins
    semantics.
    """
    payload = body.encode("utf-8") if isinstance(body, str) else body
    s3 = (client if client is not None else s3_client(
        session=session,
        bucket=bucket,
        region_name=region_name,
        endpoint_url=endpoint_url,
    ))
    params: dict[str, Any] = dict(extra_args) if extra_args else {}
    params.update({
        "Bucket": bucket,
        "Key": key,
        "Body": payload,
        "IfNoneMatch": "*",
    })
    try:
        return s3.put_object(**params)
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        status = error.response.get("ResponseMetadata", {}).get(
            "HTTPStatusCode")
        if code in _ALREADY_EXISTS_CODES or status == 412:
            raise AlreadyExistsError(bucket, key) from error
        raise
