# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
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


def snapshot(root, history, **kwargs):
    connector = kumo.FileConnector(root_dir=str(root))
    users = kumo.Table.from_source_table(connector['users.parquet'],
                                         primary_key='id')
    graph = kumo.Graph(tables={'users': users}, edges=[])
    return graph.snapshot(history={'tables': {'users': history}}, **kwargs)


def _find_rel(engine, src, dst):
    for rel in json.loads(engine.get_type_mapping())['edge_relations']:
        if rel['src_type'] == src and rel['dst_type'] == dst:
            return rel['name']
    raise AssertionError(f'no relation {src} -> {dst}')


def _sample_feats(engine, seeds, plan, seed_ts):
    ntypes = json.loads(engine.get_type_mapping())['node_types']
    batches = {}
    for ev in engine.sample(
            seeds,
            json.dumps(plan),
            fused=True,
            seed_timestamps=seed_ts,
            swap_edge_direction=False,
            seed_timestamp_unit=diskgraph.TimeUnit.Seconds,
    ):
        if ev['type'] == 'feature':
            batches.setdefault(ntypes[ev['type_id']], []).append(ev['batch'])
    return {k: pa.Table.from_batches(v) for k, v in batches.items()}


def _pit_plan(*layers):
    return {
        'layers': [{
            'fanouts': {
                rel: {
                    'fanout': 1,
                    'mode': 'temporal_most_recent',
                    'absent_key_policy': policy,
                }
            },
            'default_fanout': None,
        } for rel, policy in layers]
    }


def assert_reads_each_version(built, *, mode='versions'):
    engine = diskgraph.SamplerEngine(str(built.index_path))
    for moment, columns in VERSIONS:
        nids = engine.lookup_node_ids('users',
                                      pa.array(columns['id'], pa.int64()))
        if mode == 'versions':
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
        else:
            rel = _find_rel(engine, 'users', 'users__events')
            plan = _pit_plan((rel, 'reject_plan'))
            names, scores = [], []
            for nid in nids:
                feats = _sample_feats(engine, {'users': [nid]}, plan,
                                      {'users': [int(moment.timestamp())]})
                ev_tbl = feats['users__events']
                names.append(ev_tbl.column('name')[0].as_py())
                scores.append(ev_tbl.column('score')[0].as_py())
            assert names == columns['name']
            assert scores == columns['score']


def _write_scd2(root):
    versions = pa.concat_tables([
        pa.table(columns).append_column(
            'valid_from', pa.array([moment] * 2, pa.timestamp('us', tz='UTC')))
        for moment, columns in VERSIONS
    ])
    ends = [T2, T2, T3, T3, None, None]
    versions = versions.append_column(
        'valid_to', pa.array(ends, pa.timestamp('us', tz='UTC')))
    versions = versions.append_column(
        'is_current', pa.array([end is None for end in ends]))
    path = root / 'scd2.parquet'
    pq.write_table(versions, path)
    return {
        'scd2': {
            'paths': [str(path)],
            'valid_from': 'valid_from',
            'valid_to': 'valid_to',
            'ignore_columns': ['is_current'],
        }
    }


def _write_stacked_snapshots(root):
    stacked = pa.concat_tables([
        pa.table(columns).append_column(
            'snapshot_ts', pa.array([moment] * 2, pa.timestamp('us', tz='UTC')))
        for moment, columns in VERSIONS
    ])
    path = root / 'stacked.parquet'
    pq.write_table(stacked, path)
    return {
        'snapshots': {
            'paths': [str(path)],
            'snapshot_time': 'snapshot_ts',
        }
    }


@pytest.mark.parametrize('mode', ['versions', 'event_table'])
def test_snapshot_builds_history_from_dated_snapshots(data, mode):
    history = {
        'snapshots': {
            'paths': [str(data / f's{n}.parquet') for n in range(3)],
            'times': [moment.isoformat() for moment, _ in VERSIONS],
        }
    }

    built = snapshot(data, history, history_mode=mode)
    if mode == 'event_table':
        assert [t['table_name'] for t in built.graph_config['tables']] == [
            'users', 'users__events'
        ]
    assert_reads_each_version(built, mode=mode)


@pytest.mark.parametrize('mode', ['versions', 'event_table'])
def test_snapshot_builds_history_from_snapshot_time_column(data, mode):
    history = _write_stacked_snapshots(data)

    built = snapshot(data, history, history_mode=mode)
    if mode == 'event_table':
        assert [t['table_name'] for t in built.graph_config['tables']] == [
            'users', 'users__events'
        ]
    assert_reads_each_version(built, mode=mode)


@pytest.mark.parametrize('mode', ['versions', 'event_table'])
def test_snapshot_builds_history_from_an_scd2_table(data, mode):
    history = _write_scd2(data)

    built = snapshot(data, history, history_mode=mode)
    if mode == 'event_table':
        tables = {t['table_name']: t for t in built.graph_config['tables']}
        assert list(tables) == ['users', 'users__events']
        assert tables['users__events']['time_col']['name'] == 'valid_from'
    assert_reads_each_version(built, mode=mode)


@pytest.mark.parametrize('mode', ['versions', 'event_table'])
def test_snapshot_with_pkless_companion_table(data, mode):
    pq.write_table(
        pa.table({
            'user_id': pa.array([1, 2], pa.int64()),
            'at': pa.array([T2, T3], pa.timestamp('us', tz='UTC')),
            'amount': [10.0, 20.0],
        }),
        data / 'events.parquet',
    )
    connector = kumo.FileConnector(root_dir=str(data))
    users = kumo.Table.from_source_table(connector['users.parquet'],
                                         primary_key='id')
    events = kumo.Table.from_source_table(
        connector['events.parquet'], time_column='at').with_column(
            'user_id', stype='ID')
    graph = kumo.Graph(
        tables={'users': users, 'events': events},
        edges=[kumo.Edge(src_table='events', fkey='user_id', dst_table='users')],
    )
    history = {'tables': {'users': _write_scd2(data)}}

    built = graph.snapshot(history=history, history_mode=mode)
    assert_reads_each_version(built, mode=mode)


@pytest.mark.parametrize('kind', ['snapshots', 'scd2'])
@pytest.mark.parametrize('mode', ['versions', 'event_table'])
def test_snapshot_mutable_foreign_keys(data, kind, mode):
    t_create = datetime(2025, 12, 1, tzinfo=timezone.utc)
    pq.write_table(
        pa.table({'id': pa.array([10, 20], pa.int64()), 'label': ['A', 'B']}),
        data / 'groups.parquet',
    )
    v1 = pa.table({
        'id': pa.array([1, 2], pa.int64()),
        'created_at': pa.array([t_create, t_create], pa.timestamp('us', tz='UTC')),
        'group_id': pa.array([10, 10], pa.int64()),
        'title': ['t1', 't2'],
    })
    v2 = pa.table({
        'id': pa.array([1, 2], pa.int64()),
        'created_at': pa.array([t_create, t_create], pa.timestamp('us', tz='UTC')),
        'group_id': pa.array([20, 10], pa.int64()),
        'title': ['t1', 't2'],
    })
    pq.write_table(v2, data / 'tickets.parquet')

    if kind == 'snapshots':
        p1 = data / 'tickets_s1.parquet'
        p2 = data / 'tickets_s2.parquet'
        pq.write_table(v1, p1)
        pq.write_table(v2, p2)
        table_history = {
            'snapshots': {
                'paths': [str(p1), str(p2)],
                'times': [T1.isoformat(), T2.isoformat()],
            }
        }
    else:
        scd2_tbl = pa.concat_tables([
            v1.append_column('vf', pa.array([T1, T1], pa.timestamp('us', tz='UTC')))
              .append_column('vt', pa.array([T2, None], pa.timestamp('us', tz='UTC'))),
            v2.slice(0, 1)
              .append_column('vf', pa.array([T2], pa.timestamp('us', tz='UTC')))
              .append_column('vt', pa.array([None], pa.timestamp('us', tz='UTC'))),
        ])
        scd2_path = data / 'tickets_scd2.parquet'
        pq.write_table(scd2_tbl, scd2_path)
        table_history = {
            'scd2': {
                'paths': [str(scd2_path)],
                'valid_from': 'vf',
                'valid_to': 'vt',
            }
        }

    connector = kumo.FileConnector(root_dir=str(data))
    groups = kumo.Table.from_source_table(connector['groups.parquet'],
                                          primary_key='id')
    tickets = kumo.Table.from_source_table(
        connector['tickets.parquet'],
        primary_key='id',
        time_column='created_at',
    ).with_column('group_id', stype='ID')
    graph = kumo.Graph(
        tables={'groups': groups, 'tickets': tickets},
        edges=[kumo.Edge(src_table='tickets', fkey='group_id', dst_table='groups')],
    )
    history = {'tables': {'tickets': table_history}}

    with pytest.raises(ValueError, match='foreign-key change'):
        graph.snapshot(history=history, history_mode=mode, allow_mutable_fkeys=False)

    built = graph.snapshot(history=history,
                           history_mode=mode,
                           allow_mutable_fkeys=True)
    engine = diskgraph.SamplerEngine(str(built.index_path))
    t1_nid, t2_nid = engine.lookup_node_ids('tickets', pa.array([1, 2], pa.int64()))
    if mode == 'versions':
        plan = _pit_plan((_find_rel(engine, 'tickets', 'groups'), 'uniform_fallback'))
    else:
        plan = _pit_plan(
            (_find_rel(engine, 'tickets', 'tickets__events'), 'reject_plan'),
            (_find_rel(engine, 'tickets__events', 'groups'), 'uniform_fallback'),
        )

    def group_at(nid, moment):
        g = _sample_feats(engine, {'tickets': [nid]}, plan,
                          {'tickets': [int(moment.timestamp())]})['groups']
        return (g['id'][0].as_py(), g['label'][0].as_py())

    assert group_at(t1_nid, T1) == (10, 'A')
    assert group_at(t1_nid, T2) == (20, 'B')
    assert group_at(t2_nid, T1) == (10, 'A')
    assert group_at(t2_nid, T2) == (10, 'A')


@pytest.mark.parametrize('mode', ['versions', 'event_table'])
def test_snapshot_refuses_deleted_key_with_new_row(data, mode):
    # Base table omits deleted key 2; snapshots still contain key 2 -> NEW_ROW.
    pq.write_table(
        pa.table({'id': [1], 'name': ['annie'], 'score': [1e-50]}),
        data / 'users_only_1.parquet',
    )
    connector = kumo.FileConnector(root_dir=str(data))
    users = kumo.Table.from_source_table(connector['users_only_1.parquet'],
                                         primary_key='id')
    graph = kumo.Graph(tables={'users': users}, edges=[])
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

    with pytest.raises(ValueError, match='a key with no base row'):
        graph.snapshot(history=history, history_mode=mode)


def test_snapshot_refuses_snapshot_times_that_do_not_match_the_paths(data):
    history = {'snapshots': {'paths': [str(data / 's0.parquet')], 'times': []}}

    with pytest.raises(diskgraph.DiskgraphConfigError, match='one time per path'):
        snapshot(data, history)


@pytest.mark.parametrize('kind', ['snapshots', 'scd2'])
def test_snapshot_accepts_pathlib_paths_in_history(data, kind):
    if kind == 'snapshots':
        history_paths = {
            'snapshots': {
                'paths': [data / f's{n}.parquet' for n in range(3)],
                'times': [moment.isoformat() for moment, _ in VERSIONS],
            }
        }
        history_strs = {
            'snapshots': {
                'paths': [str(data / f's{n}.parquet') for n in range(3)],
                'times': [moment.isoformat() for moment, _ in VERSIONS],
            }
        }
    else:
        scd2_str = _write_scd2(data)
        history_paths = {
            'scd2': {
                **scd2_str['scd2'],
                'paths': [data / 'scd2.parquet'],
            }
        }
        history_strs = scd2_str

    built_from_paths = snapshot(data, history_paths)
    assert_reads_each_version(built_from_paths)

    built_from_strs = snapshot(data, history_strs)
    assert built_from_paths.id == built_from_strs.id
