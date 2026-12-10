# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explanations preserve full graph schemas and source inheritance identities."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from kumo_core.training.export import export_train_table
from kumoapi.graph import Edge
from kumoapi.model_plan import ModelPlan
from kumoapi.train import TrainingTableSpec

import kumo.engine as kumo
from kumo.engine._scratch import scoped_scratch_dir


@pytest.mark.parametrize('inheritance_hops', [1, 2])
@pytest.mark.parametrize('disconnected', [False, True])
def test_imported_training_explains_source_keys_after_reload(
        tmp_path, inheritance_hops, disconnected):
    data = tmp_path / 'data'
    data.mkdir()
    created = pd.Timestamp('2026-01-01T09:00:00Z')
    ids = [f'item-{i}' for i in range(40)]
    labels = [bool(i % 2) for i in range(40)]
    pd.DataFrame({
        'id': ids,
        'created': [created] * 40,
        'value': [float(i) for i in range(40)],
        'ci': ['ci-a', 'ci-b'] * 20,
        'label': labels,
    }).to_parquet(data / 'items.parquet', index=False)
    pd.DataFrame({
        'id': ['ci-a', 'ci-b'],
        'value': [10., 20.]
    }).to_parquet(data / 'cis.parquet', index=False)
    pd.DataFrame({
        'id': ['ci-a', 'ci-b']
    }).to_parquet(data / 'parents.parquet', index=False)
    pd.DataFrame({
        'id': ['unrelated'],
        'created': [created],
        'value': [7.]
    }).to_parquet(data / 'unrelated.parquet', index=False)
    rows = pd.DataFrame({
        'ENTITY1': ids,
        'TIMESTAMP': [pd.Timestamp('2026-01-01T10:00:00Z')] * 40,
        'TARGET1': labels,
        'SPLIT': [0] * 24 + [1] * 8 + [2] * 8,
    })
    rows.to_parquet(data / 'training.parquet', index=False)
    rows.iloc[:2][['ENTITY1',
                   'TIMESTAMP']].to_parquet(data / 'population.parquet',
                                            index=False)

    with scoped_scratch_dir(tmp_path / 'scratch'):
        files = kumo.FileConnector(root_dir=str(data))
        names = ['items', 'cis', 'parents']
        if disconnected:
            names.append('unrelated')
        tables = {
            name: kumo.Table.from_source_table(
                files[f'{name}.parquet'], primary_key='id',
                time_column='created'
                if name in {'items', 'unrelated'} else None)
            for name in names
        }
        graph = kumo.Graph(
            tables, edges=[
                Edge(src_table='items', fkey='ci', dst_table='cis'),
                Edge(src_table='cis', fkey='id', dst_table='parents'),
            ])
        snapshot = graph.snapshot(timestamp_precision='microseconds')
        query = kumo.PredictiveQuery(
            snapshot, 'PREDICT items.label = True FOR EACH items.id')
        training = kumo.TrainingTable.from_source_table(
            files['training.parquet'], TrainingTableSpec(split_col='SPLIT'),
            pq=query, snapshot=snapshot)
        exported = tmp_path / 'exported'
        export_train_table(str(training.staging_dir), str(exported))
        actual = pq.read_table(exported).to_pandas().set_index('ENTITY1')
        expected = rows.set_index('ENTITY1')
        pd.testing.assert_frame_equal(actual.sort_index(),
                                      expected.sort_index(), check_dtype=False,
                                      check_freq=False)
        plan = ModelPlan()
        plan.training_job.num_experiments = 1
        plan.training_job.refit_trainval = False
        plan.training_job.disable_explain = False
        plan.neighbor_sampling.num_neighbors = [[8] * inheritance_hops]
        plan.optimization.max_epochs = 1
        plan.optimization.max_steps_per_epoch = 2
        plan.optimization.batch_size = [16]
        plan.model_architecture.channels = [16]
        trainer = kumo.Trainer(plan, accelerator='cpu')
        trained = trainer.fit(training, snapshot=snapshot)
        before = trainer.predict(snapshot=snapshot,
                                 entities=files['population.parquet'])
        loaded = kumo.Trainer.load(trained.bundle_dir, accelerator='cpu')
        predicted = loaded.predict(snapshot=snapshot,
                                   entities=files['population.parquet'],
                                   explanations=True)
        assert len(predicted.frame) == 2
        numeric = predicted.frame.select_dtypes(include='number').columns
        assert len(numeric) > 0
        assert np.isfinite(predicted.frame[numeric].to_numpy()).all()
        pd.testing.assert_frame_equal(before.frame, predicted.frame,
                                      check_exact=False, atol=0.005, rtol=0)
        availability = {
            'training': trained.explanations.availability['samples'],
            'prediction': predicted.explanations.availability['samples'],
        }
        assert all(state.available
                   for state in availability.values()), availability
        for explanations in (trained.explanations, predicted.explanations):
            samples = explanations.samples()
            assert samples
            for sample in samples:
                subgraph = explanations.sample(
                    sample.artifact_id).subgraph_store
                assert subgraph.nodes[subgraph.root_id].pkey in ids
                assert not subgraph.tables.get('unrelated')
                ci_nodes = subgraph.tables.get('cis', [])
                assert ci_nodes
                assert {subgraph.nodes[node].pkey
                        for node in ci_nodes} <= {'ci-a', 'ci-b'}
                parent_nodes = subgraph.tables.get('parents', [])
                assert bool(parent_nodes) is (inheritance_hops == 2)
                assert {subgraph.nodes[node].pkey
                        for node in parent_nodes} <= {'ci-a', 'ci-b'}


def test_forecasting_with_disconnected_table_after_reload(tmp_path):
    """Explanation collection must not alter forecast batches or horizons."""
    data = tmp_path / 'data'
    data.mkdir()
    rng = np.random.default_rng(0)
    pd.DataFrame({'id': np.arange(12)}).to_parquet(data / 'users.parquet')
    pd.DataFrame({
        'id':
        np.arange(1200),
        'user_id':
        rng.integers(0, 12, 1200),
        'at':
        pd.Timestamp('2026-01-01') +
        pd.to_timedelta(rng.integers(0, 120, 1200), unit='D'),
        'value':
        rng.normal(size=1200),
    }).to_parquet(data / 'events.parquet')
    pd.DataFrame({
        'id': ['unrelated'],
        'value': [7.],
    }).to_parquet(data / 'unrelated.parquet')

    with scoped_scratch_dir(tmp_path / 'scratch'):
        files = kumo.FileConnector(root_dir=str(data))
        graph = kumo.Graph(
            tables={
                name: kumo.Table.from_source_table(
                    files[f'{name}.parquet'], primary_key='id',
                    time_column='at' if name == 'events' else None)
                for name in ('users', 'events', 'unrelated')
            },
            edges=[Edge(src_table='events', fkey='user_id', dst_table='users')],
        )
        snapshot = graph.snapshot()
        query = kumo.PredictiveQuery(
            snapshot, 'PREDICT COUNT(events.*, 0, 7, days) '
            'FORECAST 3 TIMEFRAMES FOR EACH users.id')
        plan = ModelPlan()
        plan.training_job.num_experiments = 1
        plan.training_job.refit_trainval = False
        plan.training_job.disable_explain = False
        plan.optimization.max_epochs = 1
        plan.optimization.max_steps_per_epoch = 2
        plan.optimization.batch_size = [16]
        plan.model_architecture.channels = [16]
        trainer = kumo.Trainer(plan, accelerator='cpu')
        trained = trainer.fit(query.generate_training_table(snapshot),
                              snapshot=snapshot)
        population = query.generate_prediction_table(snapshot)
        before = trainer.predict(population, snapshot=snapshot)
        loaded = kumo.Trainer.load(trained.bundle_dir, accelerator='cpu')
        after = loaded.predict(population, snapshot=snapshot, explanations=True)
        assert set(after.frame.ENTITY) == set(range(12))
        assert len(after.frame) == 36
        assert np.isfinite(after.frame.TARGET_PRED).all()
        expected_times = (pd.Timestamp(population.timestamps[0], unit='ns') +
                          pd.to_timedelta([0, 7, 14], unit='D'))
        for _, rows in after.frame.groupby('ENTITY'):
            assert rows.TIMESTAMP.sort_values().tolist() == list(expected_times)
        pd.testing.assert_frame_equal(before.frame, after.frame,
                                      check_exact=False, atol=0.005, rtol=0)
        # Forecasting does not support sample subgraphs. Its normal prediction
        # and explanation-support contract must remain unchanged.
        samples = after.explanations.availability['samples']
        assert not samples.available
        assert samples.reason == 'unsupported'
        assert samples.generation_failure is None


def test_collector_raises_when_connected_table_missing_from_batch(tmp_path):
    """Only isolated tables may be absent from a sampled batch."""
    from types import SimpleNamespace

    import pyarrow as pa
    import torch
    from kumo_core.diskgraph.metadata import DiskgraphSchema
    from kumo_core.explain import SubgraphCollector
    from kumo_core.types import TaskType
    from kumoapi.train import TrainingStage
    from torch_frame import TensorFrame
    from torch_geometric.data import HeteroData

    feature_store = SimpleNamespace(
        table_names=['users', 'orders', 'unrelated'],
        get_pkey_name=lambda _: 'id',
        get_time_col_name=lambda _: None,
        get_tensor_mapper=lambda *_: None,
    )
    schema = DiskgraphSchema(
        table_names=['users', 'orders', 'unrelated'],
        pkey_dict={'users': 'id', 'orders': 'id', 'unrelated': 'id'},
        fk_specs=[('orders.user_id', 'users.id')],
        raw_edge_types=[('orders', 'orders_user_id_to_users_id', 'users')],
        edge_types=[
            ('orders', 'user_id', 'users'),
            ('users', 'rev_user_id', 'orders'),
        ],
        edge_type_remap={},
        node_types=['users', 'orders', 'unrelated'],
    )
    batch = HeteroData()
    batch['users'].num_nodes = 1
    batch['users'].batch_size = 1
    batch['users'].pkey = pa.array([1])
    batch['users'].tf = TensorFrame({}, {}, num_rows=1)
    batch['users'].batch = torch.tensor([0])
    batch['users'].input_id = torch.tensor([0])
    collector = SubgraphCollector(
        TaskType.REGRESSION, str(tmp_path), formats=['csv'])
    datamodule = SimpleNamespace(data=(feature_store, schema))
    with pytest.raises(KeyError, match="Connected table 'orders'"):
        collector._collect_batch(
            batch, torch.nn.Identity(), datamodule, {}, TrainingStage.TEST, 0)
