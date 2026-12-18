# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timezone

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import kumo.engine as kumo
from kumo.engine._scratch import get_scratch_dir

diskgraph = pytest.importorskip('diskgraph')

T1, T2, T3 = (datetime(2026, month, 1, tzinfo=timezone.utc)
              for month in (1, 2, 3))
VERSIONS = [
    (T1, {
        'id': [1, 2],
        'name': ['ann', 'bob'],
        'score': [0.2, 2.0]
    }),
    (T2, {
        'id': [1, 2],
        'name': ['anna', 'bob'],
        'score': [0.2, 1e300]
    }),
    (T3, {
        'id': [1, 2],
        'name': ['annie', 'bob'],
        'score': [1e-50, 1e300]
    }),
]


@pytest.fixture
def data(tmp_path):
    root = tmp_path / 'sources'
    root.mkdir()
    for n, (_, columns) in enumerate(VERSIONS):
        pq.write_table(pa.table(columns), root / f's{n}.parquet')
    pq.write_table(pa.table(VERSIONS[-1][1]), root / 'users.parquet')
    previous = get_scratch_dir()
    kumo.configure(scratch_dir=tmp_path / 'scratch')
    yield root
    kumo.configure(scratch_dir=previous)


def snapshot(root, history):
    connector = kumo.FileConnector(root_dir=str(root))
    users = kumo.Table.from_source_table(connector['users.parquet'],
                                         primary_key='id')
    graph = kumo.Graph(tables={'users': users}, edges=[])
    return graph.snapshot(history={'tables': {'users': history}})


def assert_reads_each_version(snapshot):
    engine = diskgraph.SamplerEngine(str(snapshot.index_path))
    for moment, columns in VERSIONS:
        nids = engine.lookup_node_ids('users',
                                      pa.array(columns['id'], pa.int64()))
        events = engine.fetch_features([{
            'node_type': 'users',
            'node_ids': list(nids),
            'feature_names': ['name', 'score'],
            'anchor_time': int(moment.timestamp()),
        }])
        batches = [
            event['batch'] for event in events if event['type'] == 'feature'
        ]
        got = pa.Table.from_batches(batches)
        assert got.column('name').to_pylist() == columns['name']
        assert got.column('score').to_pylist() == columns['score']


def test_snapshot_builds_history_from_dated_snapshots(data):
    history = {
        'snapshots': {
            'paths': [str(data / f's{n}.parquet') for n in range(3)],
            'times': [moment.isoformat() for moment, _ in VERSIONS],
        }
    }

    assert_reads_each_version(snapshot(data, history))


def test_snapshot_builds_history_from_an_scd2_table(data):
    versions = pa.concat_tables([
        pa.table(columns).append_column(
            'valid_from', pa.array([moment] * 2, pa.timestamp('us', tz='UTC')))
        for moment, columns in VERSIONS
    ])
    ends = [T2, T2, T3, T3, None, None]
    versions = versions.append_column(
        'valid_to', pa.array(ends, pa.timestamp('us', tz='UTC')))
    pq.write_table(versions, data / 'scd2.parquet')
    history = {
        'scd2': {
            'paths': [str(data / 'scd2.parquet')],
            'valid_from': 'valid_from',
            'valid_to': 'valid_to',
        }
    }

    assert_reads_each_version(snapshot(data, history))


def test_snapshot_refuses_snapshot_times_that_do_not_match_the_paths(data):
    history = {'snapshots': {'paths': [str(data / 's0.parquet')], 'times': []}}

    with pytest.raises(ValueError, match='one time per path'):
        snapshot(data, history)


def test_event_table_mode_builds_from_dated_snapshots(data):
    connector = kumo.FileConnector(root_dir=str(data))
    users = kumo.Table.from_source_table(connector['users.parquet'],
                                         primary_key='id')
    history = {
        'tables': {
            'users': {
                'snapshots': {
                    'paths': [str(data / f's{n}.parquet') for n in range(3)],
                    'times': [moment.isoformat() for moment, _ in VERSIONS],
                }
            }
        }
    }

    built = kumo.Graph(tables={
        'users': users
    }, edges=[]).snapshot(history=history, history_mode='event_table')

    names = [table['table_name'] for table in built.graph_config['tables']]
    assert names == ['users', 'users__events']
