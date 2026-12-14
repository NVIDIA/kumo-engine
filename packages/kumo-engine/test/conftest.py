# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from kumoapi.graph import Edge
from kumoapi.model_plan import ModelPlan
from kumoapi.typing import Stype

import kumo.engine as kumo
from kumo.engine._scratch import get_scratch_dir
from kumo.engine.graph import GraphSnapshot


@pytest.fixture
def completed_diskgraph_ingest():
    """Complete a synthetic ingest while retaining real snapshot publication."""
    from pathlib import Path

    from diskgraph import new_index_build_id
    from kumo_core.diskgraph.snapshot import DiskgraphIngestResult

    def complete(graph_config, spec):
        index = Path(spec.output_dir)
        index.mkdir(parents=True, exist_ok=True)
        (index / 'index_metadata.json').write_text(json.dumps({
            'index_build_id': new_index_build_id(),
            'timestamp_unit': spec.timestamp_precision,
            'node_types': [],
        }))
        (index / 'diskgraph_config.json').write_text(json.dumps(graph_config))
        (index / 'col_stats.json').write_text('{}')
        (index / 'ingest_stats.json').write_text('{}')
        (index / 'kumo_col_stats').mkdir()
        (index / 'node-data.bin').write_bytes(b'completed index bytes')
        (index / '_MANIFEST.json').write_text(json.dumps({
            'schema_version': 1,
            'files': [{'rel_path': path.name, 'size_bytes': path.stat().st_size}
                      for path in index.iterdir() if path.is_file()],
        }))
        result = DiskgraphIngestResult.for_index(index)
        (index / '_SUCCESS').write_text(result.to_json())
        return result

    return complete


@pytest.fixture
def staged_seed_dir(tmp_path):
    """Supply seed metadata for adapter tests that mock materialization."""
    from kumo_core.training.export import INGEST_SPEC

    staging_dir = tmp_path / 'staging'
    staging_dir.mkdir()
    seed_part = 'seed.parquet'
    # Preflight needs the normalized schema; these tests mock row ingestion.
    schema = pa.schema([('ENTITY', pa.int64()), ('TARGET', pa.float64())])
    pq.write_table(schema.empty_table(), staging_dir / seed_part)
    (staging_dir / INGEST_SPEC).write_text(
        json.dumps({
            'split_stages': [{
                'key': 'train',
                'parts': [seed_part]
            }],
        }))
    return staging_dir


@pytest.fixture
def local_s3_object_identity(monkeypatch):
    """Give local-filesystem S3 doubles content-sensitive provider tokens.

    Local NativeFiles have no S3 metadata. Real Arrow metadata is covered by
    kumo-s3's HTTP endpoint tests; these engine tests exercise the callers.
    """
    probes = []

    def identity(filesystem, path):
        with filesystem.open_input_file(path) as stream:
            contents = stream.read()
        probes.append(path)
        return (hashlib.sha256(contents).hexdigest(), '', str(len(contents)))

    monkeypatch.setattr('kumo_s3.access._object_identity', identity)
    return probes


@pytest.fixture
def graph(tmp_path):
    rng = np.random.default_rng(0)
    data = tmp_path / 'data'
    data.mkdir()
    pd.DataFrame({'ID': np.arange(50)}).to_parquet(data / 'users.parquet')
    pd.DataFrame({
        'EID':
        np.arange(500),
        'USER_ID':
        rng.integers(0, 50, 500),
        'TS':
        pd.Timestamp('2024-01-01') +
        pd.to_timedelta(rng.integers(0, 120, 500), unit='D'),
    }).to_parquet(data / 'events.parquet')
    connector = kumo.FileConnector(root_dir=str(data))
    return kumo.Graph(
        tables={
            'users':
            kumo.Table.from_source_table(connector['users.parquet'],
                                         primary_key='ID'),
            'events':
            kumo.Table.from_source_table(
                connector['events.parquet'], primary_key='EID',
                time_column='TS').with_column('USER_ID', stype=Stype.ID),
        }, edges=[Edge(src_table='events', fkey='USER_ID', dst_table='users')])


@pytest.fixture
def unpublished_rows_and_feature_graph(
    graph: kumo.Graph, tmp_path: Path
) -> tuple[kumo.GraphSnapshot, kumo.TrainingTable, kumo.Graph]:
    """Generate local rows and a separate graph with an additional user feature."""
    from kumo.engine._scratch import scoped_scratch_dir

    with scoped_scratch_dir(tmp_path / "original"):
        original = graph.snapshot()
        rows = kumo.PredictiveQuery(
            graph=graph,
            query="PREDICT COUNT(events.*, 0, 7, days) > 0 FOR EACH users.ID",
        ).generate_training_table(original)
    source = tmp_path / "data"
    users = pq.read_table(source / "users.parquet")
    pq.write_table(
        users.append_column("FEATURE", users.column("ID")),
        source / "featured_users.parquet",
    )
    selected_graph = kumo.Graph(
        tables={
            **graph._named_tables,
            "users": kumo.Table.from_source_table(
                kumo.FileConnector(root_dir=str(source))["featured_users.parquet"],
                primary_key="ID",
            ),
        },
        edges=graph.edges,
    )
    return original, rows, selected_graph


@pytest.fixture
def snapshot(tmp_path):
    config = {
        'tables': [{
            'table_name':
            'users',
            'source_table_name':
            'db.schema.users',
            'pkey': {
                'name': 'id',
                'dtype': 'int64',
                'stype': 'ID'
            },
            'cols': [
                {
                    'name': 'label',
                    'dtype': 'bool',
                    'stype': 'categorical'
                },
                {
                    'name': 'age',
                    'dtype': 'int64',
                    'stype': 'numerical'
                },
            ],
            'fkeys': [],
        }]
    }
    return GraphSnapshot('snapshot', tmp_path / 'index', config)


@contextmanager
def _fit_tiny_graph(root):
    previous = get_scratch_dir()
    kumo.configure(scratch_dir=root / 'scratch')
    try:
        rng = np.random.default_rng(0)
        data = root / 'data'
        data.mkdir()
        pd.DataFrame({'ID': np.arange(50)}).to_parquet(data / 'ents.parquet')
        pd.DataFrame({
            'EID':
            np.arange(3000),
            'ENT_ID':
            rng.integers(0, 50, 3000),
            'TS':
            pd.Timestamp('2024-01-01') +
            pd.to_timedelta(rng.integers(0, 120, 3000), unit='D'),
        }).to_parquet(data / 'events.parquet')
        connector = kumo.FileConnector(root_dir=str(data))
        events = kumo.Table.from_source_table(
            connector['events.parquet'], primary_key='EID',
            time_column='TS').infer_metadata().with_column(
                'ENT_ID', stype=Stype.ID)
        graph = kumo.Graph(
            tables={
                'ents':
                kumo.Table.from_source_table(connector['ents.parquet'],
                                             primary_key='ID').infer_metadata(),
                'events':
                events,
            },
            edges=[Edge(src_table='events', fkey='ENT_ID', dst_table='ents')])
        snapshot = graph.snapshot()
        pquery = kumo.PredictiveQuery(
            graph=graph, query='PREDICT COUNT(events.*, 0, 7, days) > 0 '
            'FOR EACH ents.ID')
        plan = ModelPlan()
        plan.training_job.disable_explain = True
        plan.optimization.max_epochs = 1
        plan.optimization.max_steps_per_epoch = 2
        trainer = kumo.Trainer(model_plan=plan)
        trainer.fit(pquery.generate_training_table(snapshot), snapshot=snapshot)
        yield trainer, pquery.generate_prediction_table(snapshot), snapshot
    finally:
        kumo.configure(scratch_dir=previous)


@pytest.fixture(scope='module')
def fit_tiny_graph():
    return _fit_tiny_graph


@pytest.fixture(scope='module')
def fitted(tmp_path_factory, fit_tiny_graph):
    with fit_tiny_graph(tmp_path_factory.mktemp('preflight')) as result:
        yield result


@pytest.fixture
def tracking_uri(tmp_path, monkeypatch):
    mlflow = pytest.importorskip('mlflow')
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    uri = f'sqlite:///{tmp_path / "mlflow.db"}'
    mlflow.set_tracking_uri(uri)
    try:
        yield uri
    finally:
        while mlflow.active_run() is not None:
            mlflow.end_run()
        mlflow.set_tracking_uri(previous)


@pytest.fixture
def table_and_snapshot(tmp_path):
    previous_scratch = get_scratch_dir()
    kumo.configure(scratch_dir=tmp_path / 'scratch')
    try:
        rng = np.random.default_rng(0)
        (tmp_path / 'data').mkdir()
        pd.DataFrame({
            'ID': np.arange(400),
            'Y': rng.random(400),
            'F1': rng.normal(size=400),
            'amount ($)': rng.normal(size=400),
        }).to_parquet(tmp_path / 'data' / 'ents.parquet')
        connector = kumo.FileConnector(root_dir=str(tmp_path / 'data'))
        ents = kumo.Table.from_source_table(connector['ents.parquet'],
                                            primary_key='ID').infer_metadata()
        graph = kumo.Graph(tables={'ents': ents}, edges=[])
        snapshot = graph.snapshot()
        query = kumo.PredictiveQuery(graph=graph,
                                     query='PREDICT ents.Y FOR EACH ents.ID')
        yield query.generate_training_table(snapshot), snapshot
    finally:
        kumo.configure(scratch_dir=previous_scratch)


@pytest.fixture
def quick_plan():
    plan = ModelPlan()
    plan.training_job.num_experiments = 1
    plan.training_job.disable_explain = True
    plan.optimization.max_epochs = 2
    plan.optimization.max_steps_per_epoch = 2
    return plan
