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
            name:
            kumo.Table.from_source_table(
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
