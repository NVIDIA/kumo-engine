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
            _verify_path=lambda path: None,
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


def test_history_verifies_before_publish_and_stages_inputs_with_sha256(
        tmp_path, monkeypatch):
    import json
    import os

    events = []
    seen_history_paths = []
    seen_versions = []

    def fake_build_versions(output_dir, history_json, **kwargs):
        parsed = json.loads(history_json)
        seen_history_paths.append(
            parsed['tables']['t']['audit_log']['paths'][0]
        )
        return json.dumps({'status': 'ok', 'skipped_rows': 0})

    staging_root, published_dir = _patch_history_diskgraph(
        monkeypatch, tmp_path, build_versions_fn=fake_build_versions
    )

    def _recording_store(config):
        def _publish(handle, result):
            events.append(('publish', str(result.index_path)))
            seen_versions.append(handle.graph_data_version)
            src = Path(result.index_path)
            target = published_dir / handle.graph_data_version[:12]
            target.parent.mkdir(parents=True, exist_ok=True)
            src.rename(target)
            return SimpleNamespace(index_path=str(target))

        def _verify_path(path):
            events.append(('verify_path', path))

        return SimpleNamespace(
            path=lambda handle: str(staging_root / 'final'),
            staging_path=lambda handle: str(staging_root / 'staging'),
            has_resumable_staging=lambda handle: False,
            publish=_publish,
            verify=lambda handle: events.append(('verify_handle', handle)),
            _verify_path=_verify_path,
        )

    monkeypatch.setattr(
        'kumo_core.diskgraph.snapshot.LocalSnapshotStore',
        _recording_store,
    )

    audit = tmp_path / 'audit.parquet'
    audit.write_bytes(b'content-aaaa')
    history_json = json.dumps(
        {'tables': {'t': {'audit_log': {'paths': [str(audit)]}}}}
    )
    graph = Graph(tables=[_fake_table()])

    graph._snapshot_no_lock(
        'graph-key', tmp_path / 'p1', history_json=history_json
    )
    assert [name for name, _ in events] == ['verify_path', 'publish']
    # build_versions received a staged path, not the raw mutable input path.
    assert seen_history_paths[0] != str(audit)
    assert not Path(seen_history_paths[0]).exists()

    # Same byte size + identical mtime must still invalidate via SHA-256.
    st = audit.stat()
    audit.write_bytes(b'content-bbbb')
    os.utime(audit, ns=(st.st_atime_ns, st.st_mtime_ns))
    graph._snapshot_no_lock(
        'graph-key', tmp_path / 'p2', history_json=history_json
    )
    assert len(seen_versions) == 2 and seen_versions[0] != seen_versions[1]

    # When _verify_path fails, publish must NEVER be called and staging is cleaned.
    publish_called = False

    def _failing_store(config):
        def _publish(handle, result):
            nonlocal publish_called
            publish_called = True
            return result

        def _verify_path(path):
            raise RuntimeError('integrity check failed')

        return SimpleNamespace(
            path=lambda handle: str(staging_root / 'final'),
            staging_path=lambda handle: str(staging_root / 'staging'),
            has_resumable_staging=lambda handle: False,
            publish=_publish,
            verify=lambda handle: None,
            _verify_path=_verify_path,
        )

    monkeypatch.setattr(
        'kumo_core.diskgraph.snapshot.LocalSnapshotStore',
        _failing_store,
    )
    with pytest.raises(RuntimeError, match='integrity check failed'):
        graph._snapshot_no_lock(
            'graph-key', tmp_path / 'p3', history_json=history_json
        )
    assert not publish_called
    assert list(staging_root.glob('*.history-staging-*')) == []


def test_corrupt_event_table_graph_config_rebuilds_cached_snapshot(
        tmp_path, monkeypatch):
    import json

    from kumo.engine.graph import _EVENT_TABLE_GRAPH_CONFIG_FILE

    cached_dir = tmp_path / 'cached_idx'
    cached_dir.mkdir()
    (cached_dir / _EVENT_TABLE_GRAPH_CONFIG_FILE).write_text(
        '{not-valid-json', encoding='utf-8'
    )

    rebuilt = []

    def fake_materialize(config_json, history_json, event_tables_dir, **kwargs):
        rebuilt.append(True)
        return json.dumps({
            'config': {'tables': []},
            'report': {'status': 'ok', 'tables': {}},
        })

    _patch_history_diskgraph(
        monkeypatch, tmp_path, materialize_fn=fake_materialize
    )
    monkeypatch.setattr(
        'kumo.engine.graph._loaded',
        lambda store, handle: SimpleNamespace(index_path=str(cached_dir)),
    )
    monkeypatch.setattr(
        'kumo_core.diskgraph.ingest.validate_resolved_diskgraph_inputs',
        lambda *a, **kw: None,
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
    monkeypatch.setattr(
        'kumo_core.diskgraph.runner.run_ingest_configured',
        lambda cfg, out, exec_cfg: None,
    )

    audit = tmp_path / 'audit.parquet'
    audit.write_bytes(b'audit')
    history_json = json.dumps(
        {'tables': {'t': {'audit_log': {'paths': [str(audit)]}}}}
    )
    graph = Graph(tables=[_fake_table()])
    graph._snapshot_no_lock(
        'graph-key',
        tmp_path / 'staging',
        history_json=history_json,
        history_mode='event_table',
    )
    assert rebuilt == [True]


def test_training_table_and_trainer_preserve_and_validate_history_semantics(
        tmp_path, monkeypatch):
    import json

    from kumo.engine._manifest import (
        PreparedTrainingTableBundle,
        TrainingTableManifest,
    )
    from kumo.engine.pquery.prediction_table import PredictionTable
    from kumo.engine.pquery.training_table import (
        TrainingTable,
        _read_exported_history_semantics,
    )
    from kumo.engine.trainer.trainer import Trainer

    # 1. TrainingTableManifest omits unset history_semantics on legacy/stub
    #    manifests and validates explicit values.
    legacy = TrainingTableManifest.from_dict({'id': 'tt-legacy', 'query': 'q'})
    assert legacy.history_semantics is None
    assert 'history_semantics' not in legacy.to_dict()
    fact = TrainingTableManifest(
        id='tt-fact',
        query='q',
        generation_plan={},
        history_semantics='fact_time',
        prepared_bundle=PreparedTrainingTableBundle(
            files={}, required_stages=['train']
        ),
    )
    assert TrainingTableManifest.from_dict(fact.to_dict()).history_semantics == 'fact_time'
    with pytest.raises(ValueError, match='history_semantics'):
        TrainingTableManifest(id='tt-bad', history_semantics='bogus')

    # 2. _from_export restores history_semantics from manifest.
    monkeypatch.setattr(
        'kumo_core.training.export.restore_train_table',
        lambda parts, fs, dst, files: Path(dst).mkdir(parents=True, exist_ok=True),
    )
    monkeypatch.setattr(
        'kumo.engine.pquery.training_table._listed', lambda fs, root: []
    )
    monkeypatch.setattr(
        'kumo.engine._scratch.train_table_scratch_dir',
        lambda run_id: tmp_path / run_id,
    )
    restored = TrainingTable._from_export(None, 'root', fact)
    assert restored.history_semantics == 'fact_time'

    # 3. _read_exported_history_semantics reads provenance manifest from exports.
    from kumo_core.artifacts import PROVENANCE_FILE

    from kumo.engine.connector import FileConnector

    exp_dir = tmp_path / 'exported_tt'
    exp_dir.mkdir()
    (exp_dir / PROVENANCE_FILE).write_text(
        json.dumps({'id': 'tt-1', 'history_semantics': 'anytime_in_window'}),
        encoding='utf-8',
    )
    assert (
        _read_exported_history_semantics(
            FileConnector(root_dir=str(tmp_path)), 'exported_tt'
        )
        == 'anytime_in_window'
    )

    # 4. Trainer.predict rejects mismatched PredictionTable.history_semantics,
    #    and _prediction_table forwards self._history_semantics to from_source_table.
    trainer = object.__new__(Trainer)
    trainer._history_semantics = 'fact_time'
    trainer._timestamp_precision = 'seconds'
    trainer._training_query = 'PREDICT COUNT(t.*, 0, 7, days) FOR EACH t.id'
    trainer._snapshot_id = 'g@v'
    trainer._graph_config = {'tables': []}
    trainer._training_table_generation_plan = None
    trainer._fitted = lambda op: None

    snap_dir = tmp_path / 'snap'
    snap_dir.mkdir()
    fake_snap = SimpleNamespace(
        id='g@v',
        index_path=snap_dir,
        _graph_key='g',
        graph_config={'tables': []},
    )
    bad_pt = PredictionTable(
        query='q',
        table_path=tmp_path / 'pt.parquet',
        staging_dir=tmp_path,
        row_count=1,
        tt_id='pred_1',
        timestamps=(),
        required_stages=('predict',),
        history_semantics='window_end',
    )
    with pytest.raises(ValueError, match="history_semantics='window_end'"):
        trainer.predict(bad_pt, snapshot=fake_snap)

    captured_from_source = {}
    monkeypatch.setattr(
        'kumo.engine.pquery.predictive_query.PredictiveQuery._from_snapshot',
        classmethod(lambda cls, snap, q: SimpleNamespace(query=q)),
    )
    monkeypatch.setattr(
        PredictionTable,
        'from_source_table',
        classmethod(
            lambda cls, entities, **kwargs: captured_from_source.update(kwargs)
        ),
    )
    trainer._prediction_table(fake_snap, entities=object(), prediction_time=None)
    assert captured_from_source['history_semantics'] == 'fact_time'


def test_snapshot_io_verifies_event_table_graph_config_digest(tmp_path):
    import hashlib
    import json

    from kumo.engine import _snapshot_io as snapshot_io
    from kumo.engine.connector import FileConnector

    exp_dir = tmp_path / 'snap_export'
    gen = '0' * 32
    idx_dir = exp_dir / gen / 'index'
    idx_dir.mkdir(parents=True)
    index_manifest = json.dumps({'files': []}).encode('utf-8')
    (idx_dir / '_MANIFEST.json').write_bytes(index_manifest)
    cfg_bytes = b'{"tables": []}'
    cfg_path = exp_dir / gen / '_event_table_graph_config.json'
    cfg_path.write_bytes(cfg_bytes)

    manifest = {
        'index_manifest': hashlib.sha256(index_manifest).hexdigest(),
        'event_table_graph_config_sha256': hashlib.sha256(cfg_bytes).hexdigest(),
        'event_table_graph_config_size': len(cfg_bytes),
    }
    connector = FileConnector(root_dir=str(tmp_path))
    _, _, _, loaded_cfg = snapshot_io._index_files(
        'snap_export', str(exp_dir / gen), manifest, connector
    )
    assert loaded_cfg == cfg_bytes

    # Tampered sidecar fails digest check.
    cfg_path.write_bytes(b'{"tables":[1]}')
    with pytest.raises(ValueError, match='failed its checksum'):
        snapshot_io._index_files(
            'snap_export', str(exp_dir / gen), manifest, connector
        )

    # Missing sidecar when manifest records digest fails closed.
    cfg_path.unlink()
    with pytest.raises(ValueError, match='missing _event_table_graph_config.json'):
        snapshot_io._index_files(
            'snap_export', str(exp_dir / gen), manifest, connector
        )


def test_stage_history_preserves_snapshots_times_arity_and_v2_readers(tmp_path):
    import json

    from kumo.engine._artifact_repository import _build_id
    from kumo.engine.graph import (
        _stage_and_fingerprint_history,
        index_timestamp_precision,
    )

    # 1. snapshots.times 1:1 correspondence is preserved for file, dir, and glob.
    snap_dir = tmp_path / 'snap_day1'
    snap_dir.mkdir()
    (snap_dir / 'part0.parquet').write_bytes(b'p0')
    (snap_dir / 'part1.parquet').write_bytes(b'p1')
    glob_dir = tmp_path / 'snap_day2'
    glob_dir.mkdir()
    (glob_dir / 'a.parquet').write_bytes(b'a')
    (glob_dir / 'b.parquet').write_bytes(b'b')
    spec = {
        'tables': {
            't': {
                'snapshots': {
                    'paths': [str(snap_dir), str(glob_dir / '*.parquet')],
                    'times': ['2026-01-01', '2026-02-01'],
                }
            }
        }
    }
    stage_root = tmp_path / 'staged'
    stage_root.mkdir()
    rewritten, entries, has_unknown = _stage_and_fingerprint_history(
        spec, stage_root
    )
    assert not has_unknown
    staged_paths = rewritten['tables']['t']['snapshots']['paths']
    assert len(staged_paths) == 2
    assert len(entries) == 4
    assert Path(staged_paths[0]).is_dir() and Path(staged_paths[1]).is_dir()

    # 2. index_timestamp_precision and _build_id use validated v2 metadata.
    v2_idx = tmp_path / 'v2_idx'
    v2_idx.mkdir()
    stub = {
        'format_version': 2,
        'metadata_file': 'index_metadata.v2.json',
        'index_build_id': 'build-xyz',
        'timestamp_unit': 'milliseconds',
        'required_features': ['versions/v2'],
    }
    full = {
        'index_build_id': 'build-xyz',
        'timestamp_unit': 'milliseconds',
        'required_features': ['versions/v2'],
        'node_types': [],
        'edge_relations': [],
    }
    (v2_idx / 'index_metadata.json').write_text(json.dumps(stub))
    (v2_idx / 'index_metadata.v2.json').write_text(json.dumps(full))
    assert index_timestamp_precision(v2_idx) == 'milliseconds'
    assert _build_id(v2_idx) == 'build-xyz'

    # Tampered v2 stub fails closed.
    stub['index_build_id'] = 'different'
    (v2_idx / 'index_metadata.json').write_text(json.dumps(stub))
    with pytest.raises(ValueError, match='index_build_id'):
        _build_id(v2_idx)
    with pytest.raises(ValueError, match='index_build_id'):
        index_timestamp_precision(v2_idx)
