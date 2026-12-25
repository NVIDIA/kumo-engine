# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import os
from types import SimpleNamespace

import pytest
from pyarrow.fs import LocalFileSystem

from kumo.engine._artifact_transfer import (
    ARTIFACT_TRANSFER_WORKERS_ENV,
    DEFAULT_MAX_ARTIFACT_WORKERS,
    artifact_transfer_workers,
    sha256_directory,
)
from kumo.engine._deps import FileAsset, _fetch, _store


def test_artifact_transfer_workers_default_and_env(monkeypatch):
    monkeypatch.delenv(ARTIFACT_TRANSFER_WORKERS_ENV, raising=False)
    expected = min(os.cpu_count() or 4, DEFAULT_MAX_ARTIFACT_WORKERS)
    assert artifact_transfer_workers() == expected

    monkeypatch.setenv(ARTIFACT_TRANSFER_WORKERS_ENV, '24')
    assert artifact_transfer_workers() == 24

    assert artifact_transfer_workers(12) == 12

    monkeypatch.setenv(ARTIFACT_TRANSFER_WORKERS_ENV, '0')
    with pytest.raises(ValueError, match='>= 1'):
        artifact_transfer_workers()

    monkeypatch.setenv(ARTIFACT_TRANSFER_WORKERS_ENV, 'not-an-int')
    with pytest.raises(ValueError, match='positive integer'):
        artifact_transfer_workers()


def test_sha256_directory_matches_sequential_reference(tmp_path):
    files = {}
    for idx in range(16):
        path = tmp_path / f'file-{idx:02d}.bin'
        path.write_bytes(os.urandom((idx + 1) * 32 * 1024))
        files[f'dir/file-{idx:02d}.bin'] = path

    expected = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in sorted(files.items())
    }
    actual = sha256_directory(files, max_workers=8)
    assert list(actual.items()) == list(expected.items())


def test_deps_parallel_store_and_fetch_round_trip(tmp_path, monkeypatch):
    source = tmp_path / 'asset_src'
    source.mkdir()
    for idx in range(8):
        (source / f'shard-{idx:02d}.bin').write_bytes(
            f'asset-data-{idx}-'.encode() * 256)

    asset = FileAsset('toy', 'multi-shard', source)
    sha256 = asset.fingerprint()
    remote_root = tmp_path / 'remote_store'
    remote_root.mkdir()
    fs = LocalFileSystem()

    def fake_file_store(connector, path):
        del connector
        return fs, str(remote_root / path.lstrip('/'))

    monkeypatch.setattr('kumo.engine.connector.file_store', fake_file_store)

    settings = SimpleNamespace(
        root=SimpleNamespace(
            connector=object(),
            location=lambda rel: rel,
            uri=lambda rel: f's3://test-bucket/{rel}',
        ))

    location = _store(asset, sha256, settings)
    assert location == f's3://test-bucket/assets/toy/{sha256}'

    # Exercise the non-LocalFileSystem parallel download path in _fetch by
    # wrapping LocalFileSystem so isinstance(..., LocalFileSystem) is False.
    class _RemoteLikeFS:
        def __init__(self, inner: LocalFileSystem) -> None:
            self._inner = inner

        def get_file_info(self, target):
            return self._inner.get_file_info(target)

        def open_input_stream(self, path):
            return self._inner.open_input_stream(path)

    remote_fs = _RemoteLikeFS(fs)
    monkeypatch.setattr(
        'kumo.engine.connector.file_store',
        lambda connector, path: (remote_fs, str(remote_root / path.lstrip('/'))),
    )
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'xdg_cache'))

    fetched = _fetch(object(), f'assets/toy/{sha256}', sha256)
    assert fetched is not None
    for idx in range(8):
        assert (fetched / f'shard-{idx:02d}.bin').read_bytes() == (
            source / f'shard-{idx:02d}.bin').read_bytes()
