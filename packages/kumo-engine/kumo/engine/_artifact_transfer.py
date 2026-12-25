# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""Configurable parallel transfer and SHA-256 hashing helpers for artifacts."""

from __future__ import annotations

import hashlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Mapping, Optional

ARTIFACT_TRANSFER_WORKERS_ENV = 'KUMO_ARTIFACT_TRANSFER_WORKERS'
DEFAULT_MAX_ARTIFACT_WORKERS = 32
_HASH_BUFFER_BYTES = 1 << 20
_HASH_TLS = threading.local()


def artifact_transfer_workers(max_workers: Optional[int] = None) -> int:
    r"""Worker count for concurrent artifact uploads, downloads, and hashing.

    Honors ``KUMO_ARTIFACT_TRANSFER_WORKERS`` when set; otherwise defaults to
    ``min(os.cpu_count() or 4, 32)``.
    """
    if max_workers is not None:
        if max_workers < 1:
            raise ValueError(f'max_workers must be >= 1, got {max_workers}')
        return max_workers
    raw = os.environ.get(ARTIFACT_TRANSFER_WORKERS_ENV, '').strip()
    if raw:
        try:
            value = int(raw)
        except ValueError as error:
            raise ValueError(
                f'{ARTIFACT_TRANSFER_WORKERS_ENV} must be a positive integer, '
                f'got {raw!r}') from error
        if value < 1:
            raise ValueError(
                f'{ARTIFACT_TRANSFER_WORKERS_ENV} must be >= 1, got {value}')
        return value
    return min(os.cpu_count() or 4, DEFAULT_MAX_ARTIFACT_WORKERS)


def sha256_file(path: Path) -> str:
    r"""Compute a file's SHA-256 hex digest using a thread-local 1 MiB buffer."""
    buffer = getattr(_HASH_TLS, 'buffer', None)
    if buffer is None:
        buffer = bytearray(_HASH_BUFFER_BYTES)
        _HASH_TLS.buffer = buffer
    view = memoryview(buffer)
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while read := handle.readinto(buffer):
            digest.update(view[:read])
    return digest.hexdigest()


def sha256_directory(
    files: Mapping[str, Path],
    *,
    max_workers: Optional[int] = None,
) -> Dict[str, str]:
    r"""Compute SHA-256 hex digests for ``files`` in parallel.

    Python's OpenSSL ``hashlib.sha256`` releases the GIL, so hashing multiple
    artifact files across threads scales across cores while producing output
    byte-identical to sequential hashing in sorted key order.
    """
    if not files:
        return {}
    names = sorted(files)
    workers = artifact_transfer_workers(max_workers)
    if len(names) == 1 or workers <= 1:
        return {name: sha256_file(files[name]) for name in names}
    ordered = sorted(names,
                     key=lambda name: files[name].stat().st_size,
                     reverse=True)
    with ThreadPoolExecutor(max_workers=min(workers, len(ordered))) as pool:
        digests = dict(
            zip(ordered,
                pool.map(lambda name: sha256_file(files[name]), ordered)))
    return {name: digests[name] for name in names}
