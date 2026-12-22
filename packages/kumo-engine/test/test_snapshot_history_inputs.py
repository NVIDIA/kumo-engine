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

TS_US = pa.timestamp('us', tz='UTC')
T1, T2, T3 = (
    datetime(2026, month, 1, tzinfo=timezone.utc) for month in (1, 2, 3)
)
VERSIONS = [
    (T1, {'id': [1, 2], 'name': ['ann', 'bob'], 'score': [0.2, 2.0]}),
    (T2, {'id': [1, 2], 'name': ['anna', 'bob'], 'score': [0.2, 1e300]}),
    (T3, {'id': [1, 2], 'name': ['annie', 'bob'], 'score': [1e-50, 1e300]}),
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


def snapshot(root, history, *, table_file='users.parquet', **kwargs):
    connector = kumo.FileConnector(root_dir=str(root))
    users = kumo.Table.from_source_table(
        connector[table_file], primary_key='id'
    )
    graph = kumo.Graph(tables={'users': users}, edges=[])
    return graph.snapshot(history={'tables': {'users': history}}, **kwargs)


def _dated_snapshots(root, *, as_path=False):
    paths = [root / f's{n}.parquet' for n in range(len(VERSIONS))]
    return {
        'snapshots': {
            'paths': paths if as_path else [str(p) for p in paths],
            'times': [moment.isoformat() for moment, _ in VERSIONS],
        }
    }


def _write_scd2(root, *, as_path=False):
    ends = [T2, T2, T3, T3, None, None]
    versions = pa.concat_tables([
        pa.table(columns).append_column(
            'valid_from', pa.array([moment] * 2, TS_US)
        )
        for moment, columns in VERSIONS
    ])
    versions = versions.append_column('valid_to', pa.array(ends, TS_US))
    versions = versions.append_column(
        'is_current', pa.array([end is None for end in ends])
    )
    path = root / 'scd2.parquet'
    pq.write_table(versions, path)
    return {
        'scd2': {
            'paths': [path if as_path else str(path)],
            'valid_from': 'valid_from',
            'valid_to': 'valid_to',
            'ignore_columns': ['is_current'],
        }
    }


def _write_stacked_snapshots(root):
    stacked = pa.concat_tables([
        pa.table(columns).append_column(
            'snapshot_ts', pa.array([moment] * 2, TS_US)
        )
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
        nids = engine.lookup_node_ids(
            'users', pa.array(columns['id'], pa.int64())
        )
        anchor = int(moment.timestamp())
        if mode == 'versions':
            events = engine.fetch_features([{
                'node_type': 'users',
                'node_ids': list(nids),
                'feature_names': ['name', 'score'],
                'anchor_time': anchor,
            }])
            got = pa.Table.from_batches(
                [ev['batch'] for ev in events if ev['type'] == 'feature']
            )
            assert got.column('name').to_pylist() == columns['name']
            assert got.column('score').to_pylist() == columns['score']
        else:
            plan = _pit_plan(
                (_find_rel(engine, 'users', 'users__events'), 'reject_plan')
            )
            rows = [
                _sample_feats(
                    engine, {'users': [nid]}, plan, {'users': [anchor]}
                )['users__events']
                for nid in nids
            ]
            assert [r.column('name')[0].as_py() for r in rows] == (
                columns['name']
            )
            assert [r.column('score')[0].as_py() for r in rows] == (
                columns['score']
            )


@pytest.mark.parametrize('mode', ['versions', 'event_table'])
def test_snapshot_builds_history_from_dated_snapshots(data, mode):
    built = snapshot(data, _dated_snapshots(data), history_mode=mode)
    if mode == 'event_table':
        assert [t['table_name'] for t in built.graph_config['tables']] == [
            'users', 'users__events',
        ]
    assert_reads_each_version(built, mode=mode)


@pytest.mark.parametrize('mode', ['versions', 'event_table'])
def test_snapshot_builds_history_from_snapshot_time_column(data, mode):
    built = snapshot(data, _write_stacked_snapshots(data), history_mode=mode)
    if mode == 'event_table':
        assert [t['table_name'] for t in built.graph_config['tables']] == [
            'users', 'users__events',
        ]
    assert_reads_each_version(built, mode=mode)


@pytest.mark.parametrize('mode', ['versions', 'event_table'])
def test_snapshot_builds_history_from_an_scd2_table(data, mode):
    built = snapshot(data, _write_scd2(data), history_mode=mode)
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
            'at': pa.array([T2, T3], TS_US),
            'amount': [10.0, 20.0],
        }),
        data / 'events.parquet',
    )
    connector = kumo.FileConnector(root_dir=str(data))
    users = kumo.Table.from_source_table(
        connector['users.parquet'], primary_key='id'
    )
    events = kumo.Table.from_source_table(
        connector['events.parquet'], time_column='at'
    ).with_column('user_id', stype='ID')
    graph = kumo.Graph(
        tables={'users': users, 'events': events},
        edges=[kumo.Edge(src_table='events', fkey='user_id', dst_table='users')],
    )
    built = graph.snapshot(
        history={'tables': {'users': _write_scd2(data)}}, history_mode=mode
    )
    assert_reads_each_version(built, mode=mode)


@pytest.mark.parametrize('kind', ['snapshots', 'scd2'])
@pytest.mark.parametrize('mode', ['versions', 'event_table'])
def test_snapshot_mutable_foreign_keys(data, kind, mode):
    t_create = datetime(2025, 12, 1, tzinfo=timezone.utc)
    pq.write_table(
        pa.table({'id': pa.array([10, 20], pa.int64()), 'label': ['A', 'B']}),
        data / 'groups.parquet',
    )

    def _tickets(group_ids):
        return pa.table({
            'id': pa.array([1, 2], pa.int64()),
            'created_at': pa.array([t_create, t_create], TS_US),
            'group_id': pa.array(group_ids, pa.int64()),
            'title': ['t1', 't2'],
        })

    v1, v2 = _tickets([10, 10]), _tickets([20, 10])
    pq.write_table(v2, data / 'tickets.parquet')

    if kind == 'snapshots':
        p1, p2 = data / 'tickets_s1.parquet', data / 'tickets_s2.parquet'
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
            v1.append_column('vf', pa.array([T1, T1], TS_US))
              .append_column('vt', pa.array([T2, None], TS_US)),
            v2.slice(0, 1)
              .append_column('vf', pa.array([T2], TS_US))
              .append_column('vt', pa.array([None], TS_US)),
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
    groups = kumo.Table.from_source_table(
        connector['groups.parquet'], primary_key='id'
    )
    tickets = kumo.Table.from_source_table(
        connector['tickets.parquet'], primary_key='id', time_column='created_at'
    ).with_column('group_id', stype='ID')
    graph = kumo.Graph(
        tables={'groups': groups, 'tickets': tickets},
        edges=[
            kumo.Edge(src_table='tickets', fkey='group_id', dst_table='groups')
        ],
    )
    history = {'tables': {'tickets': table_history}}

    with pytest.raises(ValueError, match='foreign-key change'):
        graph.snapshot(
            history=history, history_mode=mode, allow_mutable_fkeys=False
        )

    built = graph.snapshot(
        history=history, history_mode=mode, allow_mutable_fkeys=True
    )
    engine = diskgraph.SamplerEngine(str(built.index_path))
    t1_nid, t2_nid = engine.lookup_node_ids(
        'tickets', pa.array([1, 2], pa.int64())
    )
    if mode == 'versions':
        plan = _pit_plan(
            (_find_rel(engine, 'tickets', 'groups'), 'uniform_fallback')
        )
    else:
        plan = _pit_plan(
            (_find_rel(engine, 'tickets', 'tickets__events'), 'reject_plan'),
            (_find_rel(engine, 'tickets__events', 'groups'), 'uniform_fallback'),
        )

    def group_at(nid, moment):
        g = _sample_feats(
            engine,
            {'tickets': [nid]},
            plan,
            {'tickets': [int(moment.timestamp())]},
        )['groups']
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
    with pytest.raises(ValueError, match='a key with no base row'):
        snapshot(
            data,
            _dated_snapshots(data),
            table_file='users_only_1.parquet',
            history_mode=mode,
        )


def test_snapshot_refuses_snapshot_times_that_do_not_match_the_paths(data):
    history = {'snapshots': {'paths': [str(data / 's0.parquet')], 'times': []}}
    with pytest.raises(diskgraph.DiskgraphConfigError, match='one time per path'):
        snapshot(data, history)


@pytest.mark.parametrize('kind', ['snapshots', 'scd2'])
def test_snapshot_accepts_pathlib_paths_in_history(data, kind):
    if kind == 'snapshots':
        history_paths = _dated_snapshots(data, as_path=True)
        history_strs = _dated_snapshots(data, as_path=False)
    else:
        history_paths = _write_scd2(data, as_path=True)
        history_strs = _write_scd2(data, as_path=False)

    built_from_paths = snapshot(data, history_paths)
    assert_reads_each_version(built_from_paths)

    built_from_strs = snapshot(data, history_strs)
    assert built_from_paths.id == built_from_strs.id
