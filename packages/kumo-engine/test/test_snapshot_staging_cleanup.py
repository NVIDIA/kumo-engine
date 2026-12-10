# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source staging is discarded after success, acquisition failure, or ingest failure."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from kumo.engine.graph import Graph


def _fake_table(dest_writes: bool = True, credentials=None):
    def prepare_ingest(connector, table_name, dest_dir, *, dtypes, sql=None):
        if dest_writes:
            Path(dest_dir, 'part.parquet').write_bytes(b'data')
        return SimpleNamespace(credentials=credentials, version='v1',
                               source={'path': dest_dir})

    return SimpleNamespace(
        definition=SimpleNamespace(cols=[], source_table=None),
        connector=SimpleNamespace(source_backend=SimpleNamespace(
            prepare_ingest=prepare_ingest)),
        table_name='t',
    )


def _patch_diskgraph_success(monkeypatch, tmp_path):
    monkeypatch.setattr(Graph, '_graph_config', {'name': 'g'})
    monkeypatch.setattr(
        'kumo_core.diskgraph.snapshot.LocalSnapshotStore', lambda config:
        SimpleNamespace(path=lambda handle: str(tmp_path / 'output'),
                        staging_path=lambda handle: str(tmp_path / 'output'),
                        publish=lambda handle, result: result))
    monkeypatch.setattr('kumo_core.diskgraph.snapshot.DiskgraphSnapshotHandle',
                        lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr('kumo_core.diskgraph.snapshot.check_diskgraph_output',
                        lambda output_dir: None)
    monkeypatch.setattr(
        'kumo_core.diskgraph.snapshot.DiskgraphIngestResult.for_index',
        staticmethod(lambda output_dir: SimpleNamespace(to_json=lambda: '{}')))
    monkeypatch.setattr(
        'kumo_core.diskgraph.ingest.execute_diskgraph_ingest',
        lambda graph_config, spec: SimpleNamespace(index_path='idx'))


def test_snapshot_discards_staging_dir_on_success(tmp_path, monkeypatch):
    _patch_diskgraph_success(monkeypatch, tmp_path)
    persist_dir = tmp_path / 'staging'
    graph = Graph(tables=[_fake_table()])

    result = graph._snapshot_no_lock('graph-key', persist_dir)

    assert result.index_path == Path('idx')
    assert not persist_dir.exists()


def test_snapshot_discards_staging_dir_on_partial_stage_failure(
        tmp_path, monkeypatch):
    _patch_diskgraph_success(monkeypatch, tmp_path)
    persist_dir = tmp_path / 'staging'
    # Two tables: the first stages successfully, the second's
    # `prepare_ingest` reports scoped credentials, which `_snapshot_no_lock`
    # doesn't support and raises for -- after the first table has already
    # written into `persist_dir`.
    tables = [
        _fake_table(),
        SimpleNamespace(
            **{
                **vars(_fake_table(credentials=object())),
                'table_name': 't2',
            }),
    ]
    graph = Graph(tables=tables)

    with pytest.raises(NotImplementedError, match='credentials'):
        graph._snapshot_no_lock('graph-key', persist_dir)

    assert not persist_dir.exists()


def test_snapshot_discards_staging_dir_on_ingest_failure(tmp_path, monkeypatch):
    _patch_diskgraph_success(monkeypatch, tmp_path)
    monkeypatch.setattr(
        'kumo_core.diskgraph.ingest.execute_diskgraph_ingest',
        lambda graph_config, spec:
        (_ for _ in ()).throw(RuntimeError('ingest failed')))
    persist_dir = tmp_path / 'staging'
    graph = Graph(tables=[_fake_table()])

    with pytest.raises(RuntimeError, match='ingest failed'):
        graph._snapshot_no_lock('graph-key', persist_dir)

    assert not persist_dir.exists()


def _patch_history_diskgraph(monkeypatch, tmp_path, *, build_versions_fn=None,
                             materialize_fn=None, ingest_fn=None):
    import json
    import sys

    from kumo_core.diskgraph.runner import persisted_ingest_config_path

    staging_root = tmp_path / 'store' / 'snapshots' / 'graph-key'
    staging_root.mkdir(parents=True, exist_ok=True)
    published_dir = tmp_path / 'store' / 'indexes' / 'published'

    def publish(handle, result):
        src = Path(result.index_path)
        published_dir.parent.mkdir(parents=True, exist_ok=True)
        src.rename(published_dir)
        return SimpleNamespace(index_path=str(published_dir))

    monkeypatch.setattr(Graph, '_graph_config', {'name': 'g', 'tables': []})
    monkeypatch.setattr(
        'kumo_core.diskgraph.snapshot.LocalSnapshotStore',
        lambda config: SimpleNamespace(
            path=lambda handle: str(staging_root / 'final'),
            staging_path=lambda handle: str(staging_root / 'staging'),
            has_resumable_staging=lambda handle: False,
            publish=publish,
            verify=lambda handle: None,
        ),
    )
    monkeypatch.setattr('kumo_core.diskgraph.snapshot.DiskgraphSnapshotHandle',
                        lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr('kumo_core.diskgraph.snapshot.check_diskgraph_output',
                        lambda output_dir: None)
    monkeypatch.setattr(
        'kumo_core.diskgraph.snapshot.DiskgraphIngestResult.for_index',
        staticmethod(lambda output_dir: SimpleNamespace(
            index_path=str(output_dir),
            to_json=lambda: '{}',
            missing_paths=lambda: [],
        )),
    )

    def default_ingest(graph_config, spec):
        cfg_path = persisted_ingest_config_path(Path(spec.output_dir))
        cfg_path.write_text('{"tables": []}', encoding='utf-8')
        return SimpleNamespace(index_path=spec.output_dir)

    monkeypatch.setattr(
        'kumo_core.diskgraph.ingest.execute_diskgraph_ingest',
        ingest_fn or default_ingest,
    )

    class _FakeDiskgraphDataError(Exception):
        pass

    class _FakeDiskgraphCorruptionError(Exception):
        pass

    class _FakeConverter:
        def __init__(self, *args, **kwargs):
            pass

        def convert(self):
            return {'tables': []}

    fake_diskgraph = SimpleNamespace(
        DiskgraphDataError=_FakeDiskgraphDataError,
        DiskgraphCorruptionError=_FakeDiskgraphCorruptionError,
        read_success_marker=lambda path: None,
        DiskgraphConfigConverter=_FakeConverter,
        build_versions=build_versions_fn or (
            lambda *args, **kwargs: json.dumps({'status': 'ok', 'skipped_rows': 0})
        ),
        materialize_event_tables=materialize_fn or (
            lambda *args, **kwargs: json.dumps({
                'config': {'tables': []},
                'report': {'status': 'ok', 'tables': {}},
            })
        ),
    )
    monkeypatch.setitem(sys.modules, 'diskgraph', fake_diskgraph)
    return staging_root, published_dir


def test_history_versions_forwards_options_warns_skipped_and_cleans_ingest_config(
        tmp_path, monkeypatch, caplog):
    import json
    import logging

    calls = []

    def fake_build_versions(output_dir, history_json, **kwargs):
        calls.append({'output_dir': output_dir, 'kwargs': kwargs})
        return json.dumps({'status': 'ok', 'skipped_rows': 3})

    staging_root, published_dir = _patch_history_diskgraph(
        monkeypatch, tmp_path, build_versions_fn=fake_build_versions)
    audit = tmp_path / 'audit.parquet'
    audit.write_bytes(b'audit')
    history_json = json.dumps({'tables': {'t': {'audit_log': {'paths': [str(audit)]}}}})
    persist_dir = tmp_path / 'staging'
    graph = Graph(tables=[_fake_table()])

    with caplog.at_level(logging.WARNING, logger='kumo.engine.graph'):
        snapshot = graph._snapshot_no_lock(
            'graph-key',
            persist_dir,
            history_json=history_json,
            history_mode='versions',
            allow_mutable_fkeys=True,
            max_versions_per_node=100,
            mem_budget_mb=256,
        )

    assert snapshot.index_path == published_dir
    assert len(calls) == 1
    assert calls[0]['kwargs'] == {
        'allow_mutable_fkeys': True,
        'mem_budget_mb': 256,
        'max_versions_per_node': 100,
    }
    assert any(
        'skipped 3 audit row(s)' in rec.getMessage()
        and 'ignore_unknown_tables=True' in rec.getMessage()
        for rec in caplog.records
    )
    assert list(staging_root.glob('*ingest_config.json')) == []
    assert list(staging_root.glob('*.history-staging-*')) == []


def test_history_versions_cleans_ingest_config_on_failure_and_forwards_none_cap(
        tmp_path, monkeypatch):
    import json

    calls = []

    def failing_build_versions(output_dir, history_json, **kwargs):
        calls.append(kwargs)
        raise RuntimeError('build_versions boom')

    staging_root, _ = _patch_history_diskgraph(
        monkeypatch, tmp_path, build_versions_fn=failing_build_versions)
    audit = tmp_path / 'audit.parquet'
    audit.write_bytes(b'audit')
    history_json = json.dumps({'tables': {'t': {'audit_log': {'paths': [str(audit)]}}}})
    persist_dir = tmp_path / 'staging'
    graph = Graph(tables=[_fake_table()])

    with pytest.raises(RuntimeError, match='build_versions boom'):
        graph._snapshot_no_lock(
            'graph-key',
            persist_dir,
            history_json=history_json,
            history_mode='versions',
            max_versions_per_node=None,
            mem_budget_mb=128,
        )

    assert calls == [{
        'allow_mutable_fkeys': False,
        'mem_budget_mb': 128,
        'max_versions_per_node': None,
    }]
    assert list(staging_root.glob('*ingest_config.json')) == []
    assert list(staging_root.glob('*.history-staging-*')) == []
    assert not persist_dir.exists()


def test_history_versions_no_warning_when_skipped_rows_zero(
        tmp_path, monkeypatch, caplog):
    import json
    import logging

    _patch_history_diskgraph(monkeypatch, tmp_path)
    audit = tmp_path / 'audit.parquet'
    audit.write_bytes(b'audit')
    history_json = json.dumps({'tables': {'t': {'audit_log': {'paths': [str(audit)]}}}})
    persist_dir = tmp_path / 'staging'
    graph = Graph(tables=[_fake_table()])

    with caplog.at_level(logging.WARNING, logger='kumo.engine.graph'):
        graph._snapshot_no_lock(
            'graph-key',
            persist_dir,
            history_json=history_json,
            history_mode='versions',
        )

    assert not any('skipped' in rec.getMessage() for rec in caplog.records)


def test_history_event_table_forwards_mem_budget_and_cleans_ingest_config(
        tmp_path, monkeypatch):
    import json

    from kumo_core.diskgraph.runner import persisted_ingest_config_path

    mat_calls = []

    def fake_materialize(config_json, history_json, event_tables_dir, **kwargs):
        mat_calls.append(kwargs)
        return json.dumps({
            'config': {'tables': []},
            'report': {'status': 'ok', 'tables': {}},
        })

    staging_root, published_dir = _patch_history_diskgraph(
        monkeypatch, tmp_path, materialize_fn=fake_materialize)

    monkeypatch.setattr(
        'kumo_core.diskgraph.ingest.validate_resolved_diskgraph_inputs',
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        'kumo_core.diskgraph.ingest.prepare_diskgraph_converter_config',
        lambda cfg: cfg,
    )
    monkeypatch.setattr(
        'kumo_core.diskgraph.ingest.set_timestamp_precision',
        lambda cfg, prec: None,
    )
    monkeypatch.setattr(
        'kumo_core.diskgraph.ingest.validate_diskgraph_ingest_config',
        lambda cfg: None,
    )
    monkeypatch.setattr('kumo.engine.graph.normalize_graph', lambda cfg: None)

    def fake_run_ingest_configured(cfg, output_dir, exec_cfg):
        cfg_path = persisted_ingest_config_path(Path(output_dir))
        cfg_path.write_text('{"tables": []}', encoding='utf-8')

    monkeypatch.setattr(
        'kumo_core.diskgraph.runner.run_ingest_configured',
        fake_run_ingest_configured,
    )

    audit = tmp_path / 'audit.parquet'
    audit.write_bytes(b'audit')
    history_json = json.dumps({'tables': {'t': {'audit_log': {'paths': [str(audit)]}}}})
    persist_dir = tmp_path / 'staging'
    graph = Graph(tables=[_fake_table()])

    snapshot = graph._snapshot_no_lock(
        'graph-key',
        persist_dir,
        history_json=history_json,
        history_mode='event_table',
        allow_mutable_fkeys=True,
        mem_budget_mb=256,
    )

    assert snapshot.index_path == published_dir
    assert mat_calls == [{
        'mem_budget_mb': 256,
        'allow_mutable_fkeys': True,
    }]
    assert list(staging_root.glob('*ingest_config.json')) == []
    assert list(staging_root.glob('*.history-staging-*')) == []

    # Also verify cleanup when run_ingest_configured fails after writing the config.
    def failing_run_ingest(cfg, output_dir, exec_cfg):
        cfg_path = persisted_ingest_config_path(Path(output_dir))
        cfg_path.write_text('{"tables": []}', encoding='utf-8')
        raise RuntimeError('event_table ingest boom')

    monkeypatch.setattr(
        'kumo_core.diskgraph.runner.run_ingest_configured',
        failing_run_ingest,
    )
    # Remove published_dir so publish would not collide if reached, and use fresh persist_dir.
    import shutil
    shutil.rmtree(published_dir)
    with pytest.raises(RuntimeError, match='event_table ingest boom'):
        graph._snapshot_no_lock(
            'graph-key',
            tmp_path / 'staging2',
            history_json=history_json,
            history_mode='event_table',
            mem_budget_mb=512,
        )

    assert list(staging_root.glob('*ingest_config.json')) == []
    assert list(staging_root.glob('*.history-staging-*')) == []
