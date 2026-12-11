# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle
from types import SimpleNamespace

import pytest
from fsspec.implementations.dirfs import DirFileSystem
from fsspec.implementations.local import LocalFileSystem
from kumoapi.graph import Edge
from kumoapi.source_table import FileType

from kumo.engine import Graph, HFConnector, MLOps, Table
from kumo.engine._local_schema import HFSourceTable

ROOT = 'hf://datasets/org/data'
SHA = 'a' * 40


class _Hub(DirFileSystem):
    def info(self, path, **kwargs):
        return {**super().info(path, **kwargs), 'blob_id': path}


@pytest.fixture
def hub(monkeypatch, tmp_path):
    files = tmp_path / 'hub' / f'datasets/org/data@{SHA}'
    files.mkdir(parents=True)
    (files / 'users.csv').write_text('id,name\n1,Alice\n2,Bob\n')
    (files / 'events.csv').write_text('user_id,amount\n1,2.0\n2,4.0\n')
    api = SimpleNamespace(
        repo_info=lambda *args, **kwargs: SimpleNamespace(sha=SHA, gated=False))
    filesystem = _Hub(path=str(tmp_path / 'hub'), fs=LocalFileSystem())
    monkeypatch.setattr('kumo_hf.session.connect', lambda token:
                        (api, filesystem))
    monkeypatch.setattr('kumo.engine._scratch._root', tmp_path / 'scratch')
    return files


def test_the_token_reaches_workers_but_not_the_identity():
    connector = HFConnector(root_dir=ROOT, token='test-token')
    assert 'test-token' not in repr(connector)
    assert 'test-token' not in repr(connector.config)
    assert connector.id == HFConnector(root_dir=ROOT, token=False).id
    restored = pickle.loads(pickle.dumps(connector))
    assert restored.config == connector.config
    assert restored.source_backend._token == 'test-token'


def test_tables_snapshot_through_the_hub(hub):
    connector = HFConnector(root_dir=ROOT)
    assert connector.table_names() == ['events', 'users']
    assert connector.source_table_for('users') == HFSourceTable(
        uri=f'{ROOT}/users.csv', file_type=FileType.CSV)

    users = Table.from_source_table(connector['users'], primary_key='id')
    events = Table.from_source_table(connector['events'])
    graph = Graph(
        tables=[users, events],
        edges=[Edge(src_table='events', fkey='user_id', dst_table='users')])
    assert graph.snapshot().id == graph.snapshot().id


def test_only_a_bucket_can_be_an_artifact_root(hub):
    (hub.parents[2] / 'buckets' / 'org' / 'lake').mkdir(parents=True)

    MLOps(artifact_root='hf://buckets/org/lake/kumo')
    with pytest.raises(ValueError, match='cannot hold files'):
        MLOps(artifact_root=ROOT)


def test_mlflow_names_the_hf_extra_and_skips_hub_datasets():
    from kumo.engine.integrations.mlflow import _dataset_source, _requirement

    assert _requirement(
        None, serving_snapshot='hf://buckets/org/b/snapshot').startswith(
            'kumo-engine[s3,gcs,hf]==')
    assert _dataset_source({
        'connector': 'HF',
        'location': f'{ROOT}/users.csv'
    }) is None
