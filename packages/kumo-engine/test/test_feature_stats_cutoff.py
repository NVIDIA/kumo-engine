# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Feature statistics must use the selected historical population, not latest rows."""

import json
from pathlib import Path

import diskgraph
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from kumo_core.automl.runtime import _materialize_encoder
from kumo_core.encoders.config import EncodersConfig
from kumo_core.io.json import load_json, save_json
from kumo_core.pquery import (
    NativeGraph,
    NativeGraphColumn,
    NativeGraphTable,
    build_generated_training_task_dataset,
    parse_and_validate_query,
)
from kumo_core.resolved_task import ResolvedEncoderInput
from kumoapi.typing import ColStatType

CUTOFF = '1970-01-01T00:01:40Z'


def _index(root: Path, future: int, clock: str = 'seconds',
           history: bool = True, timed: bool = True, null_time: bool = False):
    root.mkdir()
    path, audit, index = root / 'rows.parquet', root / 'audit.parquet', root / 'index'
    pq.write_table(
        pa.table({
            'id': [1, 2, 3, 4, 5, 6],
            'created':
            pa.array([None if null_time else 1, 2, 3, 4, 100, 101],
                     pa.timestamp('s')),
            'score': [float(future), 2., 3., 4., 10. * future, 20. * future],
            'category': [
                f'future{future}', 'b', 'a', 'b', f'validation{future}',
                f'test{future}'
            ],
            'label': [True, False, True, False, True, False],
        }), path)
    pq.write_table(
        pa.table({
            'key': [1, 1, 5],
            'column': ['score', 'category', 'category'],
            'old': ['1', 'a', f'future_history{future}'],
            'new': [str(future), f'future{future}', f'validation{future}'],
            'at': pa.array([100, 100, 110], pa.timestamp('s')),
        }), audit)
    cols = [('id', 'int64', 'ID'), ('created', 'timestamp', 'timestamp'),
            ('score', 'float64', 'numerical'),
            ('category', 'string', 'categorical'),
            ('label', 'bool', 'categorical')]
    diskgraph.ingest(
        json.dumps({
            'dataset_name':
            'cutoff',
            'timestamp_unit':
            clock,
            'num_shards':
            2,
            'tables': [{
                'name':
                'items',
                'data_version':
                'fixture-v1',
                'primary_key':
                'id',
                **({
                    'create_time': 'created'
                } if timed else {}),
                'columns': [{
                    'name': name,
                    'ingested_dtype': dtype,
                    'semantic_type': stype.lower()
                } for name, dtype, stype in cols],
                'source': {
                    'type': 'parquet',
                    'paths': [str(path)]
                },
            }],
        }), str(index), col_stats=True)
    if history:
        diskgraph.build_versions(
            str(index),
            json.dumps({
                'tables': {
                    'items': {
                        'audit_log': {
                            'paths': [str(audit)],
                            'key': 'key',
                            'column': 'column',
                            'old_value': 'old',
                            'new_value': 'new',
                            'changed_at': 'at',
                        }
                    }
                }
            }))
    graph = NativeGraph((NativeGraphTable(
        name='items',
        source_table_name='items',
        primary_key='id',
        time_column='created' if timed else None,
        end_time_column=None,
        foreign_keys=(),
        columns=tuple(
            NativeGraphColumn(name, 'time' if dtype == 'timestamp' else dtype,
                              stype) for name, dtype, stype in cols),
    ), ))
    return index, graph


def _schema(index, graph, cutoff):
    query = parse_and_validate_query(
        'PREDICT items.label = True FOR EACH items.id', graph)
    return build_generated_training_task_dataset(
        query=query,
        graph=graph,
        graph_index_path=str(index),
        run_id='fit',
        artifact_dir=str(index.parent / 'run'),
        tt_id='tt-fit',
        required_stages=('train', 'val', 'test'),
        lag_timesteps=None,
        year_over_year=False,
        feature_stats_cutoff=cutoff,
    ).feature_schema


@pytest.mark.parametrize('clock', ['seconds', 'milliseconds', 'microseconds'])
def test_future_changes_do_not_change_fitted_encoders(tmp_path, clock):
    schemas = []
    for future in [100, 1000000]:
        index, graph = _index(tmp_path / str(future), future, clock)
        before = (index / 'col_stats.json').read_bytes()
        schema = _schema(index, graph, CUTOFF)
        specs = {
            col['column_name']: col
            for col in schema['node_types']['items']['column_specs']
        }
        assert specs['score']['stats']['MEAN'] == pytest.approx(2.5)
        assert specs['score']['stats']['MAX'] == 4.
        assert dict(specs['category']['stats']['CATEGORY_COUNTS']) == {
            'a': 2,
            'b': 2
        }
        encoders = EncodersConfig(
            encoders={
                'items': {
                    name: _materialize_encoder(ResolvedEncoderInput(**spec))
                    for name, spec in specs.items()
                }
            })
        assert encoders['items']['score']._stats[
            ColStatType.MEAN] == pytest.approx(2.5)
        saved = tmp_path / f'encoders-{future}.json'
        save_json(encoders, str(saved))
        restored = load_json(str(saved), EncodersConfig)
        assert restored == encoders
        schemas.append(schema['node_types'])
        assert (index / 'col_stats.json').read_bytes() == before
    assert schemas[0] == schemas[1]


def test_subtick_cutoff_includes_the_last_tick_strictly_before_it(tmp_path):
    index, graph = _index(tmp_path / 'subtick', 100)
    schema = _schema(index, graph, '1970-01-01T00:01:40.001Z')
    specs = {
        col['column_name']: col
        for col in schema['node_types']['items']['column_specs']
    }
    # Tick 100 is before 100.001: its edit and the row created at 100 both count.
    assert specs['score']['stats']['MEAN'] == pytest.approx(221.8)
    assert set(dict(specs['category']['stats']['CATEGORY_COUNTS'])) == {
        'future100', 'a', 'b', 'future_history100'
    }


def test_cutoff_excludes_future_created_rows_without_history(tmp_path):
    index, graph = _index(tmp_path / 'unversioned', 100, history=False)
    schema = _schema(index, graph, CUTOFF)
    specs = {
        col['column_name']: col
        for col in schema['node_types']['items']['column_specs']
    }
    assert specs['score']['stats']['MEAN'] == pytest.approx(27.25)
    assert set(dict(specs['category']['stats']['CATEGORY_COUNTS'])) == {
        'future100', 'a', 'b'
    }


def test_omitted_cutoff_keeps_full_snapshot_statistics(tmp_path):
    index, graph = _index(tmp_path / 'default', 100)
    query = parse_and_validate_query(
        'PREDICT items.label = True FOR EACH items.id', graph)
    kwargs = dict(query=query, graph=graph, graph_index_path=str(index),
                  run_id='fit', artifact_dir=str(tmp_path / 'run'),
                  tt_id='tt-fit', required_stages=('train', 'val', 'test'),
                  lag_timesteps=None, year_over_year=False)
    default = build_generated_training_task_dataset(**kwargs).feature_schema
    assert default == _schema(index, graph, None)
    assert 'feature_stats' not in default
    specs = {
        col['column_name']: col
        for col in default['node_types']['items']['column_specs']
    }
    assert specs['score']['stats']['MEAN'] == pytest.approx(3109 / 6)
    # The default path retains the snapshot's history-enriched vocabulary.
    assert dict(specs['category']['stats']['CATEGORY_COUNTS']) == {
        'future100': 1,
        'a': 1,
        'b': 2,
        'validation100': 1,
        'test100': 1,
        'future_history100': 1,
    }


def test_native_v2_metadata_is_used_for_historical_population(tmp_path):
    index, graph = _index(tmp_path / 'v2', 100)
    stub = json.loads((index / 'index_metadata.json').read_text())
    assert stub['format_version'] == 2
    assert 'node_types' not in stub
    assert (index / 'index_metadata.v2.json').is_file()
    schema = _schema(index, graph, CUTOFF)
    assert schema['feature_stats']['row_counts'] == {'items': 4}
    assert schema['feature_stats']['index_build_id'] == stub['index_build_id']


def test_unsupported_history_metadata_fails_closed(tmp_path):
    index, graph = _index(tmp_path / 'unsupported', 100)
    path = index / 'index_metadata.v2.json'
    metadata = json.loads(path.read_text())
    metadata['required_features'].append('unsupported-history/v999')
    path.write_text(json.dumps(metadata))
    with pytest.raises(diskgraph.DiskgraphSystemError,
                       match='unsupported|required feature'):
        _schema(index, graph, CUTOFF)


@pytest.mark.parametrize(
    'cutoff', ['', 'NaT', 'not a timestamp', 'now', 'today', 100, True])
def test_invalid_cutoff_is_rejected(tmp_path, cutoff):
    index, graph = _index(tmp_path / 'invalid', 100, history=False)
    with pytest.raises(ValueError, match='feature_stats_cutoff'):
        _schema(index, graph, cutoff)


def test_empty_historical_population_does_not_fall_back_to_latest(tmp_path):
    index, graph = _index(tmp_path / 'empty', 100, history=False)
    with pytest.raises(ValueError, match='no rows.*cutoff'):
        _schema(index, graph, '1970-01-01T00:00:00Z')


def test_undated_static_table_retains_all_members(tmp_path):
    index, graph = _index(tmp_path / 'static', 100, history=False, timed=False)
    schema = _schema(index, graph, CUTOFF)
    specs = {
        col['column_name']: col
        for col in schema['node_types']['items']['column_specs']
    }
    assert specs['score']['stats']['COUNT'] == 6
    assert schema['feature_stats']['row_counts'] == {'items': 6}


def test_unknown_creation_time_is_not_admitted_to_fitting_population(tmp_path):
    index, graph = _index(tmp_path / 'unknown', 100, history=False,
                          null_time=True)
    # Native ingestion rejects null creation-time rows before they reach the index.
    schema = _schema(index, graph, CUTOFF)
    specs = {
        col['column_name']: col
        for col in schema['node_types']['items']['column_specs']
    }
    assert specs['score']['stats']['MEAN'] == pytest.approx(3.)
    assert schema['feature_stats']['row_counts'] == {'items': 3}


def test_multicategorical_delimiter_and_native_tokens_are_preserved(tmp_path):
    path, index = tmp_path / 'multi.parquet', tmp_path / 'index'
    pq.write_table(
        pa.table({
            'id': [1, 2, 3],
            'created': pa.array([1, 2, 100], pa.timestamp('s')),
            'tags': ['a|b', 'b|c', 'future'],
            'label': [True, False, True],
        }), path)
    diskgraph.ingest(
        json.dumps({
            'dataset_name':
            'multi',
            'timestamp_unit':
            'seconds',
            'num_shards':
            1,
            'tables': [{
                'name':
                'items',
                'primary_key':
                'id',
                'create_time':
                'created',
                'columns': [
                    {
                        'name': 'id',
                        'ingested_dtype': 'int64'
                    },
                    {
                        'name': 'created',
                        'ingested_dtype': 'timestamp'
                    },
                    {
                        'name': 'tags',
                        'ingested_dtype': 'string',
                        'semantic_type': 'multicategorical',
                        'multicategorical_delimiter': '|'
                    },
                    {
                        'name': 'label',
                        'ingested_dtype': 'bool',
                        'semantic_type': 'categorical'
                    },
                ],
                'source': {
                    'type': 'parquet',
                    'paths': [str(path)]
                }
            }],
        }), str(index), col_stats=True)
    graph = NativeGraph((NativeGraphTable(
        'items',
        'items',
        (
            NativeGraphColumn('id', 'int64', 'ID'),
            NativeGraphColumn('created', 'time', 'timestamp'),
            NativeGraphColumn('tags', 'string', 'multicategorical',
                              multicategorical_delimiter='|'),
            NativeGraphColumn('label', 'bool', 'categorical'),
        ),
        'id',
        'created',
        None,
        (),
    ), ))
    schema = _schema(index, graph, CUTOFF)
    specs = {
        col['column_name']: col
        for col in schema['node_types']['items']['column_specs']
    }
    assert dict(specs['tags']['stats']['MULTI_CATEGORY_COUNTS']) == {
        'a': 1,
        'b': 2,
        'c': 1
    }
    assert specs['tags']['stats']['MULTI_CATEGORIES_SEPARATOR'] == '|'
    encoder = _materialize_encoder(ResolvedEncoderInput(**specs['tags']))
    assert encoder.name == 'MultiCategorical'


def test_canonical_rows_are_counted_once_across_native_batches(tmp_path):
    count = 16385
    path, index = tmp_path / 'duplicates.parquet', tmp_path / 'index'
    # A duplicate key and a future row cross the bounded native read size.
    ids = [*range(count), 0, count]
    pq.write_table(
        pa.table({
            'id':
            ids,
            'created':
            pa.array([1] * (count + 1) + [100], pa.timestamp('s')),
            'score': [2.] * (count + 1) + [1000000.],
            'label': [True] * len(ids),
        }), path)
    columns = [
        NativeGraphColumn('id', 'int64', 'ID'),
        NativeGraphColumn('created', 'time', 'timestamp'),
        NativeGraphColumn('score', 'float64', 'numerical'),
        NativeGraphColumn('label', 'bool', 'categorical')
    ]
    diskgraph.ingest(
        json.dumps({
            'dataset_name':
            'duplicates',
            'timestamp_unit':
            'seconds',
            'num_shards':
            2,
            'tables': [{
                'name':
                'items',
                'primary_key':
                'id',
                'create_time':
                'created',
                'columns': [{
                    'name':
                    col.name,
                    'ingested_dtype':
                    'timestamp' if col.dtype == 'time' else col.dtype,
                    'semantic_type':
                    col.stype.lower()
                } for col in columns],
                'source': {
                    'type': 'parquet',
                    'paths': [str(path)]
                }
            }],
        }), str(index), col_stats=True)
    graph = NativeGraph((NativeGraphTable(
        'items',
        'items',
        tuple(columns),
        'id',
        'created',
        None,
        (),
    ), ))
    schema = _schema(index, graph, CUTOFF)
    specs = {
        col['column_name']: col
        for col in schema['node_types']['items']['column_specs']
    }
    assert specs['score']['stats']['COUNT'] == count
    assert specs['score']['stats']['MEAN'] == pytest.approx(2.)
    assert schema['feature_stats']['row_counts'] == {'items': count}


def test_date_creation_column_uses_exclusive_cutoff(tmp_path):
    path, index = tmp_path / 'dates.parquet', tmp_path / 'index'
    pq.write_table(
        pa.table({
            'id': [1, 2, 3],
            'created': pa.array([1, 2, 100], pa.date32()),
            'score': [1., 3., 1000000.],
            'label': [True, False, True],
        }), path)
    columns = [
        NativeGraphColumn('id', 'int64', 'ID'),
        NativeGraphColumn('created', 'date', 'timestamp'),
        NativeGraphColumn('score', 'float64', 'numerical'),
        NativeGraphColumn('label', 'bool', 'categorical')
    ]
    diskgraph.ingest(
        json.dumps({
            'dataset_name':
            'dates',
            'timestamp_unit':
            'seconds',
            'num_shards':
            1,
            'tables': [{
                'name':
                'items',
                'primary_key':
                'id',
                'create_time':
                'created',
                'columns': [{
                    'name': col.name,
                    'ingested_dtype': col.dtype,
                    'semantic_type': col.stype.lower()
                } for col in columns],
                'source': {
                    'type': 'parquet',
                    'paths': [str(path)]
                }
            }],
        }), str(index), col_stats=True)
    graph = NativeGraph((NativeGraphTable(
        'items',
        'items',
        tuple(columns),
        'id',
        'created',
        None,
        (),
    ), ))
    schema = _schema(index, graph, '1970-04-11T00:00:00Z')
    specs = {
        col['column_name']: col
        for col in schema['node_types']['items']['column_specs']
    }
    assert specs['score']['stats']['MEAN'] == pytest.approx(2.)
    assert schema['feature_stats']['row_counts'] == {'items': 2}


def test_public_fit_saves_and_reloads_historical_encoders(tmp_path):
    from kumoapi.model_plan import ModelPlan
    from kumoapi.train import TrainingTableSpec
    from kumoapi.typing import Stype

    import kumo.engine as kumo
    from kumo.engine._scratch import scoped_scratch_dir
    from kumo.engine.trainer.trainer import _encoders

    data = tmp_path / 'data'
    data.mkdir()
    created = list(range(1, 25)) + list(range(100, 116))
    labels = [bool(i % 2) for i in range(40)]
    pq.write_table(
        pa.table({
            'id':
            list(range(40)),
            'created':
            pa.array(created, pa.timestamp('s')),
            'score': [1000000.] + [float(i + 1)
                                   for i in range(1, 24)] + [9000000.] * 16,
            'category': ['future_only'] +
            ['a' if i % 2 == 0 else 'b' for i in range(1, 24)] +
            ['validation_only'] * 8 + ['holdout_only'] * 8,
            'label':
            labels,
        }), data / 'items.parquet')
    audit = data / 'audit.parquet'
    pq.write_table(
        pa.table({
            'key': [0, 0],
            'column': ['score', 'category'],
            'old': ['1', 'a'],
            'new': ['1000000', 'future_only'],
            'at': pa.array([100, 100], pa.timestamp('s')),
        }), audit)
    pq.write_table(
        pa.table({
            'ENTITY1':
            list(range(40)),
            'TARGET1':
            labels,
            'TIMESTAMP':
            pa.array([x + 1 for x in created], pa.timestamp('s')),
            'SPLIT': [0] * 24 + [1] * 8 + [2] * 8,
        }), data / 'training.parquet')
    with scoped_scratch_dir(tmp_path / 'scratch'):
        connector = kumo.FileConnector(root_dir=str(data))
        table = kumo.Table.from_source_table(connector['items.parquet'],
                                             primary_key='id',
                                             time_column='created')
        table = table.with_column('score', stype=Stype.numerical).with_column(
            'category', stype=Stype.categorical)
        graph = kumo.Graph(tables={'items': table}, edges=[])
        snapshot = graph.snapshot(
            history={
                'tables': {
                    'items': {
                        'audit_log': {
                            'paths': [str(audit)],
                            'key': 'key',
                            'column': 'column',
                            'old_value': 'old',
                            'new_value': 'new',
                            'changed_at': 'at',
                        }
                    }
                }
            }, history_mode='versions')
        query = kumo.PredictiveQuery(
            graph=snapshot,
            query='PREDICT items.label = True FOR EACH items.id')
        training = kumo.TrainingTable.from_source_table(
            connector['training.parquet'], TrainingTableSpec(split_col='SPLIT'),
            pq=query, snapshot=snapshot)
        plan = ModelPlan()
        plan.training_job.disable_explain = True
        plan.training_job.num_experiments = 1
        plan.training_job.refit_trainval = False
        plan.optimization.max_epochs = 1
        plan.optimization.max_steps_per_epoch = 1
        plan.optimization.batch_size = [16]
        plan.model_architecture.channels = [16]
        trainer = kumo.Trainer(plan, accelerator='cpu')
        result = trainer.fit(training, snapshot=snapshot,
                             feature_stats_cutoff=CUTOFF)
        encoders = _encoders(result.bundle_dir)
        assert encoders['items']['score']._stats[
            ColStatType.MEAN] == pytest.approx(12.5)
        assert dict(encoders['items']['category']._stats[
            ColStatType.CATEGORY_COUNTS]) == {
                'a': 12,
                'b': 12
            }
        loaded = kumo.Trainer.load(result.bundle_dir, accelerator='cpu')
        assert loaded.feature_stats_cutoff == CUTOFF
        assert _encoders(loaded.result.bundle_dir) == encoders
        warm = kumo.Trainer(plan, accelerator='cpu')
        warmed = warm.fit(training, snapshot=snapshot, warm_start=loaded)
        assert warm.feature_stats_cutoff == CUTOFF
        assert kumo.Trainer.load(
            warmed.bundle_dir).feature_stats_cutoff == CUTOFF
        assert _encoders(warmed.bundle_dir) == encoders


def test_explicit_cutoff_cannot_refit_warm_start_encoders():
    from kumoapi.model_plan import ModelPlan

    from kumo.engine import Trainer

    with pytest.raises(ValueError, match='cannot refit warm-start encoders'):
        Trainer(ModelPlan()).fit(None, snapshot=None,
                                 warm_start=Trainer(ModelPlan()),
                                 feature_stats_cutoff=CUTOFF)


def test_text_encoder_uses_historical_text_statistics(tmp_path):
    schemas = []
    long_text = ' '.join(['the cat is here'] * 10)
    for number, future_text in enumerate(['123456', long_text * 100]):
        root = tmp_path / str(number)
        root.mkdir()
        path, audit, index = (root / 'rows.parquet', root / 'audit.parquet',
                              root / 'index')
        pq.write_table(
            pa.table({
                'id':
                list(range(11)),
                'created':
                pa.array([1] * 10 + [100], pa.timestamp('s')),
                'text': [future_text] + ['the cat is here'] * 9 + [future_text],
                'label': [bool(i % 2) for i in range(11)],
            }), path)
        pq.write_table(
            pa.table({
                'key': [0],
                'column': ['text'],
                'old': [long_text],
                'new': [future_text],
                'at': pa.array([100], pa.timestamp('s')),
            }), audit)
        columns = [
            NativeGraphColumn('id', 'int64', 'ID'),
            NativeGraphColumn('created', 'time', 'timestamp'),
            NativeGraphColumn('text', 'string', 'text'),
            NativeGraphColumn('label', 'bool', 'categorical')
        ]
        diskgraph.ingest(
            json.dumps({
                'dataset_name':
                'text',
                'timestamp_unit':
                'seconds',
                'num_shards':
                2,
                'tables': [{
                    'name':
                    'items',
                    'primary_key':
                    'id',
                    'create_time':
                    'created',
                    'data_version':
                    'text-v1',
                    'columns': [{
                        'name':
                        col.name,
                        'semantic_type':
                        col.stype.lower(),
                        'ingested_dtype':
                        'timestamp' if col.dtype == 'time' else col.dtype
                    } for col in columns],
                    'source': {
                        'type': 'parquet',
                        'paths': [str(path)]
                    },
                }],
            }), str(index), col_stats=True)
        diskgraph.build_versions(
            str(index),
            json.dumps({
                'tables': {
                    'items': {
                        'audit_log': {
                            'paths': [str(audit)],
                            'key': 'key',
                            'column': 'column',
                            'old_value': 'old',
                            'new_value': 'new',
                            'changed_at': 'at'
                        },
                    }
                }
            }))
        graph = NativeGraph((NativeGraphTable('items', 'items', tuple(columns),
                                              'id', 'created', None, ()), ))
        schema = _schema(index, graph, CUTOFF)
        spec = next(col for col in schema['node_types']['items']['column_specs']
                    if col['column_name'] == 'text')
        assert spec['encoder']['name'] == 'TextEmbedding'
        assert spec['stats']['STRING_AVG_TOKENS'] == pytest.approx(7.6)
        assert spec['stats']['STRING_MAX_TOKENS'] == 40
        assert spec['stats']['STRING_GLOVE_OVERLAP'] == pytest.approx(1.)
        assert spec['stats']['STRING_AVG_NON_CHAR'] == 0.
        encoders = EncodersConfig(encoders={
            'items': {
                'text': _materialize_encoder(ResolvedEncoderInput(**spec))
            }
        })
        saved = root / 'encoders.json'
        save_json(encoders, str(saved))
        assert load_json(str(saved), EncodersConfig) == encoders
        schemas.append(spec)
    assert schemas[0] == schemas[1]
