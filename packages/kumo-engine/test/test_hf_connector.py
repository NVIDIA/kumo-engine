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
from kumo.engine._manifest import _connector
from kumo.engine._portable import _source_table_name
from kumo.engine.connector import connector_for_root

ROOT = 'hf://datasets/org/data'
SHA = 'a' * 40


@pytest.fixture
def hub(monkeypatch, tmp_path):
    files = tmp_path / 'hub' / f'datasets/org/data@{SHA}'
    files.mkdir(parents=True)
    (files / 'users.csv').write_text('id,name\n1,Alice\n2,Bob\n')
    (files / 'events.csv').write_text('user_id,amount\n1,2.0\n2,4.0\n')
    api = SimpleNamespace(
        repo_info=lambda *args, **kwargs: SimpleNamespace(sha=SHA, gated=False))
    filesystem = DirFileSystem(path=str(tmp_path / 'hub'), fs=LocalFileSystem())
    monkeypatch.setattr('kumo_hf.session.connect', lambda token:
                        (api, filesystem))
    monkeypatch.setattr('kumo.engine._scratch._root', tmp_path / 'scratch')
    return files


@pytest.mark.parametrize('root, canonical', [
    ('hf://datasets/org/data/', ROOT),
    ('hf://org/model/weights', 'hf://models/org/model/weights'),
    ('hf://datasets/org/data@v1/train', 'hf://datasets/org/data@v1/train'),
    ('hf://buckets/org/bucket/kumo', 'hf://buckets/org/bucket/kumo'),
])
def test_roots_are_canonical(root, canonical):
    connector = HFConnector(root_dir=root)
    assert connector.config.root_dir == canonical
    assert connector_for_root(root).config == connector.config


@pytest.mark.parametrize(
    'root',
    ['s3://bucket/data', 'hf://datasets/org', 'hf://datasets/org/data/../x'])
def test_invalid_roots_fail_locally(root):
    with pytest.raises(ValueError):
        HFConnector(root_dir=root)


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
    source = connector.source_table_for('users')
    assert source == HFSourceTable(uri=f'{ROOT}/users.csv',
                                   file_type=FileType.CSV)
    name = _source_table_name(source)
    assert name.startswith('hf.hub.') and len(name.split('.')) == 3
    assert _connector(source.uri) == 'HF'
    assert connector.source_backend.get_data_version(connector, 'users') == SHA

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
