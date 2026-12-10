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
    PermanentSourceError,
    ReconnectRequiredError,
    SourceAccessDeniedError,
    SourceNotFoundError,
    TransientSourceError,
)
from kumo_core.sources.identity import version_kind
from kumo_hf.backend import HFSourceBackend, HFTable
from kumo_hf.errors import translated
from kumoapi.source_table import FileType
from kumoapi.typing import Dtype

ROOT = 'hf://datasets/org/shop'


def parquet(**columns) -> bytes:
    sink = io.BytesIO()
    pq.write_table(pa.table(columns), sink)
    return sink.getvalue()


@pytest.fixture
def hub(monkeypatch, tmp_path):
    hub = install(monkeypatch, tmp_path / 'hub')
    hub.repo(
        'datasets/org/shop', {
            'README.md': b'# shop',
            'users.parquet': parquet(id=[1, 2, 3]),
            'orders/part-0.parquet': parquet(id=[1, 2], user=[1, 1]),
            'orders/part-1.parquet': parquet(id=[3], user=[2]),
        })
    return hub


def test_a_read_is_stamped_and_pinned_by_one_commit(hub, tmp_path):
    backend = HFSourceBackend(ROOT, token=False)
    first = hub.branches[('datasets/org/shop', 'main')]
    reader, name = backend._reader(None, 'orders')
    hub.repo('datasets/org/shop',
             {'orders/part-2.parquet': parquet(id=[4], user=[3])})

    staged = reader.prepare(name, str(tmp_path / 'out'), columns=None,
                            mode=reader.read_modes(name)[0])

    assert staged.version == first
    assert version_kind(staged.version) == 'exact'
    assert pq.read_table(list(staged.paths)).num_rows == 3


def test_prepare_ingest_stamps_the_commit_it_resolved(hub, tmp_path):
    backend = HFSourceBackend(ROOT, token=False)

    result = backend.prepare_ingest(None, 'orders', str(tmp_path / 'out'),
                                    dtypes={'user': 'int64'})

    assert hub.resolved == 1
    assert result.version == hub.branches[('datasets/org/shop', 'main')]
    assert pq.read_table(result.source['paths']).column_names == ['user']


def test_tables_are_addressed_by_their_unpinned_uri(hub):
    rooted = HFSourceBackend(ROOT, token=False)
    rootless = HFSourceBackend(token=False)

    assert rooted.list_tables(None).table_names == ['orders', 'users']
    assert rooted.get_table_config(None,
                                   'users') == HFTable(f'{ROOT}/users.parquet',
                                                       FileType.PARQUET)
    assert rootless.get_table_config(None, f'{ROOT}/orders') == HFTable(
        f'{ROOT}/orders', FileType.PARQUET)
    assert rooted.table_location(None, 'users') == f'{ROOT}/users'
    sha = hub.branches[('datasets/org/shop', 'main')]
    assert rooted.get_download_urls(
        None, 'users') == [f'hf://datasets/org/shop@{sha}/users.parquet']


def test_a_named_revision_is_read_at_its_own_commit(hub, tmp_path):
    hub.repo('datasets/org/shop', {'users.parquet': parquet(id=[9])}, 'v1')
    backend = HFSourceBackend(f'{ROOT}@v1', token=False)

    result = backend.prepare_ingest(None, 'users', str(tmp_path / 'out'))

    assert result.version == hub.branches[('datasets/org/shop', 'v1')]
    assert pq.read_table(result.source['paths'])['id'].to_pylist() == [9]
    assert backend.get_table_config(None,
                                    'users').uri == (f'{ROOT}@v1/users.parquet')


def test_a_model_repository_is_read_where_the_hub_lists_it(hub, tmp_path):
    hub.repo('models/org/churn', {'scores/part-0.parquet': parquet(id=[1])})
    backend = HFSourceBackend('hf://org/churn', token=False)

    result = backend.prepare_ingest(None, 'scores', str(tmp_path / 'out'))

    assert pq.read_table(result.source['paths'])['id'].to_pylist() == [1]
    assert backend.get_table_config(None, 'scores') == HFTable(
        'hf://models/org/churn/scores', FileType.PARQUET)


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

    assert version_kind(version) == 'exact'
    assert staged.version != version
    assert pq.read_table(list(staged.paths)).to_pydict() == {'id': [2]}


def test_a_missing_repository_names_the_token(hub):
    backend = HFSourceBackend('hf://datasets/org/absent', token=False)

    with pytest.raises(SourceNotFoundError, match='needs a token'):
        backend.get_data_version(None, 'users')


def test_rootless_backends_cannot_list(hub):
    with pytest.raises(NotImplementedError, match='root_dir'):
        HFSourceBackend(token=False).list_tables(None)


def test_a_gated_repository_is_refused_before_it_is_listed(hub):
    hub.gated.add('datasets/org/shop')

    with pytest.raises(SourceAccessDeniedError, match='gated'):
        HFSourceBackend(ROOT, token=False).list_tables(None)


@pytest.mark.parametrize('status, expected', [
    (401, ReconnectRequiredError),
    (403, SourceAccessDeniedError),
    (429, TransientSourceError),
    (503, TransientSourceError),
    (400, PermanentSourceError),
])
def test_hub_errors_are_classified(status, expected):
    with pytest.raises(expected), translated(ROOT):
        raise HfHubHTTPError('failed', response=response(status))
