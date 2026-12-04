# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from kumoapi.model_plan import ModelPlan
from kumoapi.plugin import PrepareIngestResult
from kumoapi.train import TrainingTableSpec

import kumo.engine as kumo
from kumo.engine._scratch import get_scratch_dir
from kumo.engine.pquery.prediction_table import PredictionTable


@pytest.fixture(scope='module')
def fitted(tmp_path_factory):
    root = tmp_path_factory.mktemp('static')
    previous = get_scratch_dir()
    kumo.configure(scratch_dir=root / 'scratch')
    rng = np.random.default_rng(0)
    data = root / 'data'
    data.mkdir()
    times = pd.Timestamp('2024-01-01') + pd.to_timedelta(
        rng.integers(0, 300, 400), unit='D')
    label = pd.array(rng.random(400) < 0.5, dtype='boolean')
    label[:40] = pd.NA
    pd.DataFrame({
        'ID': np.arange(400),
        'TS': times,
        'LABEL': label,
        'F1': rng.normal(size=400),
    }).to_parquet(data / 'ents.parquet')
    connector = kumo.FileConnector(root_dir=str(data))
    ents = kumo.Table.from_source_table(connector['ents.parquet'],
                                        primary_key='ID',
                                        time_column='TS').infer_metadata()
    graph = kumo.Graph(tables={'ents': ents}, edges=[])
    snapshot = graph.snapshot()
    pquery = kumo.PredictiveQuery(
        graph=graph, query='PREDICT ents.LABEL = True FOR EACH ents.ID')
    plan = ModelPlan()
    plan.training_job.disable_explain = True
    plan.optimization.max_epochs = 1
    plan.optimization.max_steps_per_epoch = 2
    trainer = kumo.Trainer(model_plan=plan)
    trainer.fit(pquery.generate_training_table(snapshot), snapshot=snapshot)
    [run] = trainer.scratch_dir.glob('runs/*-fit-*')
    yield run, pquery, snapshot, connector, data, times
    kumo.configure(scratch_dir=previous)


def test_static_query_on_timestamped_entity_is_temporal(fitted):
    run = fitted[0]
    metadata = json.loads((run / 'task_dataset' / 'metadata.json').read_text())
    model = json.loads(
        (run / 'published-model' / 'model' / 'config.json').read_text())

    assert metadata['is_temporal'] is True
    assert model['encoder']['exclude_cols_dict'] == {'ents': ['LABEL']}


def test_custom_prediction_rows_need_timestamp(fitted):
    _, pquery, snapshot, connector, data, times = fitted
    pd.DataFrame({'ENTITY1': [0, 1]}).to_parquet(data / 'bare.parquet')
    pd.DataFrame({
        'ENTITY1': [0, 1],
        'TIMESTAMP': times[:2],
    }).to_parquet(data / 'anchored.parquet')

    with pytest.raises(ValueError, match='TIMESTAMP'):
        PredictionTable.from_source_table(connector['bare.parquet'],
                                          pq=pquery, snapshot=snapshot)
    table = PredictionTable.from_source_table(connector['anchored.parquet'],
                                              pq=pquery, snapshot=snapshot)
    assert table.row_count == 2


class _SnowflakeUnload:
    r"""Stages a table as Snowflake's unload does: a ``NUMBER(p,0)`` column
    arrives as ``decimal128(38,0)``, not as the ``int64`` it is declared as.
    """

    def __init__(self, tables):
        self.tables = tables

    def prepare_ingest(self, connector, table_name, dest_dir, dtypes=None,
                       project_id=None, data_version=None, sql=None):
        Path(dest_dir).mkdir(parents=True, exist_ok=True)
        path = Path(dest_dir) / 'part-0.parquet'
        pq.write_table(self.tables[table_name], path)
        return PrepareIngestResult(
            source={'type': 'parquet', 'paths': [str(path)]},
            source_size=path.stat().st_size, version='v1')


def test_custom_tables_read_snowflake_integer_keys(fitted):
    _, pquery, snapshot, _, _, times = fitted
    keys = pa.array([Decimal(i) for i in range(3)], pa.decimal128(38, 0))
    anchors = pa.array(times[:3])
    warehouse = kumo.SnowflakeConnector(warehouse='WH', database='DB',
                                        schema_name='PUBLIC')
    vars(warehouse)['source_backend'] = _SnowflakeUnload({
        'POPULATION':
        pa.table({
            'ENTITY1': keys,
            'TIMESTAMP': anchors
        }),
        'LABELS':
        pa.table({
            'ENTITY1': keys,
            'TIMESTAMP': anchors,
            'TARGET1': [True, False, True]
        }),
        'OVERSIZED':
        pa.table({
            'ENTITY1': pa.array([Decimal(2**63)], pa.decimal128(38, 0)),
            'TIMESTAMP': anchors[:1]
        }),
    })

    table = PredictionTable.from_source_table(warehouse['POPULATION'],
                                              pq=pquery, snapshot=snapshot)

    assert (table.row_count, table.skipped_rows) == (3, 0)
    kumo.TrainingTable.from_source_table(warehouse['LABELS'],
                                         TrainingTableSpec(), pq=pquery,
                                         snapshot=snapshot)
    with pytest.raises(ValueError, match='outside the int64 range'):
        PredictionTable.from_source_table(warehouse['OVERSIZED'],
                                          pq=pquery, snapshot=snapshot)


def test_predict_refuses_static_rows_that_none_can_be_scored(fitted):
    _, pquery, snapshot, connector, data, times = fitted
    pd.DataFrame({
        'ENTITY1': range(1000, 1004),
        'TIMESTAMP': times[:4],
    }).to_parquet(data / 'unknown.parquet')

    with pytest.raises(ValueError) as raised:
        PredictionTable.from_source_table(connector['unknown.parquet'],
                                          pq=pquery, snapshot=snapshot)
    assert str(raised.value) == (
        'None of the 4 requested entities can be scored, found while building '
        'the prediction table: not in snapshot '
        '(sample: 1000, 1001, 1002, …)')
