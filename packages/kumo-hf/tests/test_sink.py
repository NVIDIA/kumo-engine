# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import install, response
from huggingface_hub.errors import HfHubHTTPError
from kumo_core.artifacts import PROVENANCE_FILE
from kumo_core.sources.errors import TransientSourceError
from kumo_hf.sink import HFSinkBackend
from kumoapi.jobs import WriteMode

REPO = 'datasets/org/scores'


@pytest.fixture
def hub(monkeypatch, tmp_path):
    hub = install(monkeypatch, tmp_path / 'hub')
    hub.repo(REPO, {'README.md': b'# scores'})
    return hub


@pytest.fixture
def parts(tmp_path):
    paths = []
    for index in range(2):
        path = tmp_path / f'part-{index}.parquet'
        pq.write_table(pa.table({'id': [index]}), path)
        paths.append(str(path))
    return paths


def tree(hub, sha, repo=REPO):
    root = hub.tree(repo, sha)
    return sorted(
        path.relative_to(root).as_posix() for path in root.rglob('*')
        if path.is_file())


def test_an_export_lands_as_one_commit_replacing_the_old_one(hub, parts):
    sink = HFSinkBackend(f'hf://{REPO}', token='test-token')
    hub.repo(REPO, {'predictions/stale.parquet': b'old'})
    before = len(hub.commits)

    uri = sink.write_files(None, 'predictions/', parts, export_id='run-1')

    assert len(hub.commits) == before + 1
    sha = hub.commits[-1]
    assert uri == f'hf://{REPO}@{sha}/predictions/'
    files = tree(hub, sha)
    assert 'predictions/stale.parquet' not in files
    assert 'README.md' in files and 'predictions/_SUCCESS' in files
    assert len([name for name in files if name.endswith('.parquet')]) == 2


def test_a_retried_export_reuses_the_commit_that_holds_it(hub, parts):
    sink = HFSinkBackend(f'hf://{REPO}', token='test-token')
    first = sink.write_files(None, 'predictions', parts, export_id='run-1')
    commits = len(hub.commits)

    again = sink.write_files(None, 'predictions', parts, export_id='run-1')

    assert len(hub.commits) == commits
    assert again == first == f'hf://{REPO}@{hub.commits[-1]}/predictions/'


def test_append_is_refused_before_any_commit(hub, parts):
    sink = HFSinkBackend(token='test-token')
    sink.write_files(None, f'hf://{REPO}/predictions/', parts, export_id='run')
    commits = len(hub.commits)

    with pytest.raises(NotImplementedError):
        sink.write_files(None, f'hf://{REPO}/predictions/', parts,
                         WriteMode.APPEND, export_id='run')
    assert len(hub.commits) == commits


def test_a_model_repository_takes_a_bundle_as_one_commit(hub, tmp_path):
    hub.repo('models/org/churn', {'README.md': b'# churn'})
    bundle = tmp_path / 'bundle'
    (bundle / 'weights').mkdir(parents=True)
    (bundle / 'weights' / 'model.pt').write_bytes(b'weights')
    (bundle / PROVENANCE_FILE).write_text('{}')
    sink = HFSinkBackend(token='test-token')

    published = sink.publish_model(None, str(bundle), path='hf://org/churn')
    sink.fetch_model(None, str(tmp_path / 'local'), path='hf://org/churn')

    assert published.uri == f'hf://models/org/churn@{hub.commits[-1]}'
    assert 'README.md' in tree(hub, hub.commits[-1], 'models/org/churn')
    assert (tmp_path / 'local' / 'weights' /
            'model.pt').read_bytes() == (b'weights')


def test_bucket_files_are_written_through_the_filesystem(
        monkeypatch, tmp_path, parts):
    hub = install(monkeypatch, tmp_path / 'hub')
    (tmp_path / 'hub' / 'buckets' / 'org' / 'lake').mkdir(parents=True)
    sink = HFSinkBackend('hf://buckets/org/lake', token='test-token')

    uri = sink.write_files(None, 'predictions/', parts)

    assert uri == 'hf://buckets/org/lake/predictions/'
    assert (tmp_path / 'hub' / 'buckets' / 'org' / 'lake' / 'predictions' /
            '_SUCCESS').is_file()
    assert hub.commits == []


@pytest.mark.parametrize('status, expected', [(403, PermissionError),
                                              (412, TransientSourceError)])
def test_write_refusals_are_explained_without_the_token(hub, parts, monkeypatch,
                                                        status, expected):
    def refuse(*args, **kwargs):
        raise HfHubHTTPError('refused test-token', response=response(status))

    monkeypatch.setattr(hub, 'create_commit', refuse)
    sink = HFSinkBackend(f'hf://{REPO}', token='test-token')

    with pytest.raises(expected) as raised:
        sink.write_files(None, 'predictions/', parts)
    assert 'test-token' not in str(raised.value)
