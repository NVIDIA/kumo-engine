# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import HubFileSystem, install, response
from huggingface_hub.errors import HfHubHTTPError
from kumo_core.sources.errors import (
    SourceAccessDeniedError,
    SourceNotFoundError,
    TransientSourceError,
)
from kumo_hf.backend import HFSourceBackend
from kumo_hf.errors import translated
from kumoapi.typing import Dtype

ROOT = 'hf://datasets/org/shop'
REPO = 'datasets/org/shop'


def parquet(**columns) -> bytes:
    sink = io.BytesIO()
    pq.write_table(pa.table(columns), sink)
    return sink.getvalue()


@pytest.fixture
def hub(monkeypatch, tmp_path):
    hub = install(monkeypatch, tmp_path / 'hub')
    hub.repo(
        REPO, {
            'users.parquet': parquet(id=[1, 2, 3]),
            'orders/part-0.parquet': parquet(id=[1, 2]),
        })
    return hub


def test_a_read_sees_only_the_commit_it_resolved(hub, tmp_path):
    reader, name = HFSourceBackend(ROOT, token=False)._reader(None, 'orders')
    hub.repo(REPO, {'orders/part-1.parquet': parquet(id=[3])})

    staged = reader.prepare(name, str(tmp_path / 'out'), columns=None,
                            mode=reader.read_modes(name)[0])

    assert pq.read_table(list(staged.paths)).num_rows == 2


def test_only_a_tables_own_files_change_its_version(hub, tmp_path):
    backend = HFSourceBackend(ROOT, token=False)
    version = backend.get_data_version(None, 'orders')
    hub.repo(
        REPO, {
            'README.md': b'# shop',
            'users.parquet': parquet(id=[9]),
            'orders/_tmp.parquet': parquet(id=[8]),
        })

    uri = backend.get_table_config(None, 'users').uri
    assert backend.get_data_version(None, 'orders') == version
    assert uri == f'{ROOT}/users.parquet'
    assert backend.prepare_ingest(None, 'orders',
                                  str(tmp_path / 'out')).version == version
    hub.repo(REPO, {'orders/part-0.parquet': parquet(id=[7])})
    assert backend.get_data_version(None, 'orders') != version


def test_a_bucket_is_stamped_and_read_by_content_hash(monkeypatch, tmp_path):
    install(monkeypatch, tmp_path / 'hub')
    users = tmp_path / 'hub' / 'buckets' / 'org' / 'lake' / 'users'
    users.mkdir(parents=True)
    (users / 'part-0.parquet').write_bytes(parquet(id=[1], name=['a']))
    backend = HFSourceBackend('hf://buckets/org/lake', token=False)
    version = backend.get_data_version(None, 'users')
    (users / 'part-0.parquet').write_bytes(parquet(id=[2], name=['b']))
    reader, name = backend._reader(None, 'users')

    def by_path(*args, **kwargs):
        raise AssertionError('a bucket object was read by path')

    monkeypatch.setattr(HubFileSystem, 'open', by_path)
    staged = reader.prepare(name, str(tmp_path / 'out'),
                            columns={'id': Dtype.int64},
                            mode=reader.read_modes(name)[0])

    assert staged.version != version
    assert pq.read_table(list(staged.paths)).to_pydict() == {'id': [2]}


def test_private_missing_and_gated_repositories_say_why(hub):
    with pytest.raises(SourceNotFoundError, match='needs a token'):
        HFSourceBackend('hf://datasets/org/absent').get_data_version(
            None, 'users')
    hub.gated.add(REPO)
    with pytest.raises(SourceAccessDeniedError, match='gated'):
        HFSourceBackend(ROOT).list_tables(None)


def test_a_rate_limited_request_is_retryable():
    with pytest.raises(TransientSourceError), translated(ROOT):
        raise HfHubHTTPError('slow down', response=response(429))
