# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Retain, reopen and rescore real Engine inputs without source mutation."""
import json
import math
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch
from kumo_core.explain.record_removal import (
    RemovalError,
    owner_index,
    remove_occurrences,
)

import shutil
from types import SimpleNamespace
from kumoapi.model_plan import ModelPlan
from kumoapi.typing import Stype
import kumo.engine as kumo
from kumo.engine._scratch import get_scratch_dir
from kumo.engine.removals import (
    RemovalEvidence,
    RecordRemovalError,
    RecordRemovalResult,
)


@pytest.fixture(scope='module')
def scratch(tmp_path_factory):
    root = tmp_path_factory.mktemp('record-removals')
    previous = get_scratch_dir()
    kumo.configure(scratch_dir=root / 'scratch')
    try:
        yield root
    finally:
        kumo.configure(scratch_dir=previous)


def _reloaded(root, name, entities, events, query, numerical, loss, epochs,
              bias_options=None, architecture=None, neighbors=None):
    """Fit and reload a tiny CPU model for the removal workflow."""
    data = root / name
    data.mkdir()
    entities.to_parquet(data / 'entities.parquet')
    events.to_parquet(data / 'events.parquet')
    pd.DataFrame({'ENTITY1': [0, 1]}).to_parquet(data / 'score.parquet')
    connector = kumo.FileConnector(root_dir=str(data))
    entity = kumo.Table.from_source_table(connector['entities.parquet'],
                                          primary_key='id').infer_metadata()
    for column in numerical:
        entity = entity.with_column(column, stype=Stype.numerical)
    event = kumo.Table.from_source_table(connector['events.parquet'],
                                         primary_key='id').infer_metadata()
    event = event.with_column('entity_id', stype=Stype.ID).with_column(
        'units', stype=Stype.numerical)
    graph = kumo.Graph(
        tables={'entities': entity, 'events': event}, edges=[
            kumo.Edge(src_table='events', fkey='entity_id',
                      dst_table='entities')
        ])
    snapshot = graph.snapshot()
    plan = ModelPlan()
    plan.training_job.num_experiments = 1
    plan.training_job.disable_explain = True
    plan.training_job.refit_trainval = False
    plan.training_job.refit_full = False
    plan.training_job.manual_seed = 72
    if loss is not None:
        plan.optimization.loss = [loss]
    plan.optimization.max_epochs = epochs
    plan.optimization.max_steps_per_epoch = 2
    plan.optimization.batch_size = [16]
    plan.neighbor_sampling.num_neighbors = [neighbors or [8]]
    plan.model_architecture.channels = [16]
    plan.model_architecture.activation = ['relu']
    plan.model_architecture.normalization = [None]
    plan.model_architecture.aggregation = [['sum']]
    if architecture is not None:
        for key, value in architecture.items():
            setattr(plan.model_architecture, key, value)
    table = kumo.PredictiveQuery(
        graph=graph, query=query).generate_training_table(snapshot)
    trainer = kumo.Trainer(plan, accelerator='cpu', bias_options=bias_options)
    fitted = trainer.fit(table, snapshot=snapshot)
    saved = root / f'{name}-model'
    shutil.copytree(fitted.bundle_dir, saved)
    trainer = kumo.Trainer.load(saved, accelerator='cpu')

    def predict(**kwargs):
        return trainer.predict(snapshot=snapshot,
                               entities=connector['score.parquet'], **kwargs)

    return SimpleNamespace(trainer=trainer, predict=predict)


def _sample():
    def node(keys, counts, kind='source_primary_key'):
        return dict(
            pkeys=keys, num_nodes=len(keys), identity_kind=kind,
            num_sampled_nodes=counts, batch=[0] * len(keys), feature_tensors={
                'numerical':
                dict(values=[[float(i)] for i in range(len(keys))],
                     dtype='torch.float32', shape=[len(keys), 1], columns=['x'])
            })

    return dict(
        origin='original_forward', seed_table='root', train_table_name='task',
        entity_table_name='root', nodes={
            'task': node([0], [1, 0], 'task_row'),
            'root': node([7, 8, 7], [1, 2]),
            'event': node([1, 1, 2], [0, 3])
        }, edges=[
            dict(type=['event', 'root_id', 'root'], edge_index=[[0, 1, 2],
                                                                [0, 1, 2]],
                 num_sampled_edges=[1, 2])
        ])


def test_owner_removal_preserves_aliases_hops_and_input():
    sample = _sample()
    original = deepcopy(sample)
    owners, occurrences, protected = owner_index(sample, 'snapshot')
    alias = next(k for k, v in owners.items()
                 if v['table'] == 'root' and v['key'] == 7)
    assert alias in protected and occurrences[alias] == [('root', 0),
                                                         ('root', 2)]
    event = next(k for k, v in owners.items()
                 if v['table'] == 'event' and v['key'] == 1)
    assert occurrences[event] == [('event', 0), ('event', 1)]
    changed = remove_occurrences(sample, occurrences[event])
    assert changed['nodes']['event']['pkeys'] == [2]
    assert changed['nodes']['event']['num_sampled_nodes'] == [0, 1]
    assert changed['edges'][0]['edge_index'] == [[0], [2]]
    assert changed['edges'][0]['num_sampled_edges'] == [0, 1]
    changed['nodes']['root']['pkeys'][0] = 999
    assert sample == original
    empty = remove_occurrences(sample, [('event', i) for i in range(3)])
    assert empty['nodes']['event']['num_nodes'] == 0
    assert empty['edges'][0]['edge_index'] == [[], []]
    with pytest.raises(RemovalError, match='context'):
        remove_occurrences(sample, [('root', 0)])
    bad = deepcopy(sample)
    bad['edges'][0]['num_sampled_edges'] = [20]
    with pytest.raises(RemovalError, match='layer counts'):
        remove_occurrences(bad, ())
    keys = deepcopy(sample)
    keys['nodes']['event']['pkeys'] = [1, True, '1']
    o, _, _ = owner_index(keys, 'snapshot')
    assert len([v for v in o.values() if v['table'] == 'event']) == 3


@pytest.mark.parametrize('activation,channels,depth,pre', [('gelu', 256, 3, 1),
                                                           ('elu', 128, 2, 2)])
def test_native_record_removal_roundtrip(scratch, tmp_path, activation,
                                         channels, depth, pre):
    previous_threads = torch.get_num_threads()
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    try:
        rng = np.random.default_rng(73)
        age = rng.uniform(18, 70, 64)
        entities = pd.DataFrame({
            'id': np.arange(64),
            'age': age,
            'churn': age > 40
        })
        events = pd.DataFrame({
            'id': np.arange(128),
            'entity_id': np.tile(np.arange(64), 2),
            'units': rng.uniform(1, 20, 128)
        })
        fitted = _reloaded(
            scratch, 'removals-' + activation, entities, events,
            'PREDICT entities.churn FOR EACH entities.id', ('age', ),
            'binary_cross_entropy', 1, neighbors=[8] * depth, architecture={
                'channels': [channels],
                'activation': [activation],
                'normalization': ['layer_norm'],
                'aggregation': [['sum', 'mean', 'max']],
                'num_pre_message_passing_layers': [pre],
                'num_post_message_passing_layers': [2]
            })
        ordinary = fitted.predict()
        result = fitted.predict(
            retain_removal_inputs=True)
        assert ordinary.removal_evidence is None
        assert len(ordinary.frame) == len(result.frame) == 2
        bundle = result.removal_evidence.export(tmp_path / 'retained')
        reopened = RemovalEvidence.load(bundle.root)
        records = list(reopened.iter_records())
        assert len(records) == 2 and records[0]['status'] == 'retained'
        assert records[0]['prediction'] in result.frame['True_PROB'].tolist()
        identifier = records[0]['prediction_id']
        before = reopened.sample(identifier)
        kwargs = dict(model=fitted.trainer, prediction_id=identifier,
                      max_records=64)
        # Parent precision differs deliberately; the worker restores retained settings.
        torch.set_float32_matmul_precision('medium')
        estimate = reopened.record_removals(**kwargs)
        assert torch.get_float32_matmul_precision() == 'medium'
        assert estimate.data['coverage']['estimated'] > 0
        second = reopened.record_removals(
            model=fitted.trainer, prediction_id=records[1]['prediction_id'],
            max_records=64)
        assert second.data['prediction_id'] != estimate.data['prediction_id']
        assert estimate.data['selected_encoded_class'] == 1
        assert next(
            row['raw_label'] for row in estimate.data['label_mapping']
            if row['encoded_class'] == 1) == estimate.data['selected_label']
        ids = estimate.frame.owner_id.tolist()[:2]
        calibration = estimate.data['calibration']
        for row in estimate.data['rows']:
            z = row['estimated_raw_without']
            if calibration['fitted']:
                z = z * calibration['weight_effective'] + calibration['bias']
            expected_probability = 1 / (1 + math.exp(-z))
            assert row['estimated_probability_without'] == pytest.approx(
                expected_probability, abs=1e-7)
        truncated = reopened.record_removals(model=fitted.trainer,
                                             prediction_id=identifier,
                                             max_records=1)
        assert truncated.data['coverage']['selected'] == 1
        assert truncated.data['coverage']['truncated']

        checked = reopened.record_removals(**kwargs, verify=ids)
        assert checked.data['coverage']['verified'] == len(ids)
        rows = checked.frame.set_index('owner_id')
        for key in ids:
            row = rows.loc[key]
            assert row.status == 'verified'
            assert row.verified_raw_change == row.verified_raw_without - checked.data[
                'raw']
            assert row.verified_probability_change == row.verified_probability_without - checked.data[
                'probability']
        # Independent tensor-level native oracle for this two-event star.
        # It does not call the production sample-removal adapter.
        from kumo_core.artifacts import stage_model_bundle
        from kumo_core.explain.removal_capture import load_scoring_module
        from kumo_core.explain.removal_capture import reconstruct_batch
        from kumo_core.explain.removal_capture import emitted_probabilities
        native_dir = stage_model_bundle(
            fitted.trainer._fitted('oracle').artifact_paths,
            tmp_path / 'oracle-model')
        native = load_scoring_module(str(native_dir),
                                     reopened.manifest['provenance'])
        from kumo_core.explain.record_removal import _numerics
        _numerics(reopened.manifest['provenance'])
        try:
            for key in ids:
                remove_key = rows.loc[key]['key']
                keep = [
                    i for i, value in enumerate(before['nodes']['events']
                                                ['pkeys'])
                    if value != remove_key
                ]
                direct = reconstruct_batch(before)
                direct['events'].tf = direct['events'].tf[torch.tensor(keep)]
                direct['events'].batch = direct['events'].batch[keep]
                direct['events'].num_nodes = len(keep)
                direct['events'].num_sampled_nodes = [0, len(keep)
                                                      ] + [0] * (depth - 1)
                edge = ('events', 'entity_id', 'entities')
                rev = ('entities', 'rev_entity_id', 'events')
                direct[edge].edge_index = torch.tensor(
                    [list(range(len(keep))), [0] * len(keep)])
                direct[edge].num_sampled_edges = [len(keep)] + [0] * (depth - 1)
                direct[rev].edge_index = direct[edge].edge_index.flip(0)
                direct[rev].num_sampled_edges = [0, len(keep)
                                                 ] + [0] * (depth - 2)
                with torch.no_grad():
                    raw = native.common_step(direct)
                    prob = emitted_probabilities(native, raw)
                assert float(raw.item()) == rows.loc[key].verified_raw_without
                assert float(
                    prob[0, 1]) == rows.loc[key].verified_probability_without
            # Removing the final neighbor must produce the native empty-edge result.
            empty = remove_occurrences(before, [('events', 0), ('events', 1)])
            direct['events'].tf = direct['events'].tf[torch.tensor(
                [], dtype=torch.long)]
            direct['events'].batch = torch.empty(0, dtype=torch.long)
            direct['events'].num_nodes = 0
            direct['events'].num_sampled_nodes = [0] * (depth + 1)
            for edge_type in direct.edge_types:
                direct[edge_type].edge_index = torch.empty((2, 0),
                                                           dtype=torch.long)
                direct[edge_type].num_sampled_edges = [0] * depth
            with torch.no_grad():
                assert torch.equal(native.common_step(direct),
                                   native.common_step(reconstruct_batch(empty)))
            # Refusals use actual retained inputs and restored model weights.
            from kumo_core.explain.record_removal import evaluate
            request = {
                'sample': before,
                'record': records[0],
                'provenance': reopened.manifest['provenance'],
                'prediction_id': identifier,
                'model_dir': str(native_dir),
                'verify': [],
                'estimate': False,
                'max_records': 64,
                'parent_manifest_sha256':
                checked.data['parent_manifest_sha256'],
            }
            for field, value, code in (
                (('record', 'sample_sha256'), '0' * 64, 'sample_mismatch'),
                (('record', 'prediction'), -1, 'replay_mismatch'),
                (('provenance', 'bundle_sha256'), '0' * 64, 'model_mismatch'),
                (('provenance', 'graph_snapshot_id'), '', 'invalid_identity'),
                (('provenance', 'binary_output', 'calibration'), {},
                 'model_mismatch'),
                (('provenance', 'numerics', 'num_threads'), 2,
                 'unsupported_runtime'),
            ):
                invalid = deepcopy(request)
                target = invalid
                for component in field[:-1]:
                    target = target[component]
                target[field[-1]] = value
                with pytest.raises(RemovalError) as error:
                    evaluate(invalid)
                assert error.value.code == code
        finally:
            torch.set_float32_matmul_precision('medium')
        assert before == reopened.sample(identifier)
        with pytest.raises(RecordRemovalError, match='outside retained'):
            checked.export(bundle.root / 'removals.json')
        alias = tmp_path / 'alias'
        alias.symlink_to(bundle.root, target_is_directory=True)
        with pytest.raises(RecordRemovalError, match='outside retained'):
            checked.export(alias / 'removals.json')
        reopened.validate()
        path = checked.export(tmp_path / 'removals.json')
        restored = RecordRemovalResult.load(path)
        assert restored.data == checked.data
        for destination in (bundle.root / 'loaded.json', alias / 'loaded.json',
                            bundle.root / 'nested' / 'loaded.json'):
            with pytest.raises(RecordRemovalError) as error:
                restored.export(destination)
            assert error.value.code == 'protected_destination'
        reopened.validate()
        corrupt = json.loads(path.read_text())
        corrupt['result']['raw'] += 1
        bad_export = tmp_path / 'corrupt.json'
        bad_export.write_text(json.dumps(corrupt))
        with pytest.raises(RecordRemovalError, match='Corrupt'):
            RecordRemovalResult.load(bad_export)
        _, _, protected = owner_index(before,
                                      estimate.data['graph_snapshot_id'])
        with pytest.raises(RecordRemovalError) as error:
            reopened.record_removals(**kwargs, estimate=False,
                                     verify=[next(iter(protected))])
        assert error.value.code == 'protected_owner'
        with pytest.raises(RecordRemovalError) as error:
            reopened.record_removals(model=tmp_path / 'wrong-model',
                                     prediction_id=identifier)
        assert error.value.code == 'model_mismatch'

        with pytest.raises(FileExistsError):
            checked.export(path)
        with pytest.raises(RecordRemovalError) as error:
            reopened.record_removals(**kwargs, estimate=False,
                                     verify=['f' * 64])
        assert error.value.code == 'unknown_owner'
        with pytest.raises(RecordRemovalError) as error:
            reopened.record_removals(**kwargs, max_sample_bytes=1)
        assert error.value.code == 'budget_exceeded'
        with pytest.raises(RecordRemovalError) as error:
            reopened.record_removals(**kwargs, timeout_seconds=0.001)
        assert error.value.code == 'budget_exceeded'
        assert torch.get_float32_matmul_precision() == 'medium'
    finally:
        torch.set_num_threads(previous_threads)
        torch.set_float32_matmul_precision(previous_precision)


def test_empty_result_retains_frame_schema():
    frame = RecordRemovalResult({'rows': []}).frame
    assert frame.empty
    assert frame['owner_id'].tolist() == []
    assert 'verified_probability_change' in frame.columns


def test_result_missing_identity_is_typed_refusal(tmp_path):
    path = RecordRemovalResult({
        'schema': 'record_removal/v1'
    }).export(tmp_path / 'missing.json')
    with pytest.raises(RecordRemovalError) as error:
        RecordRemovalResult.load(path)
    assert error.value.code == 'invalid_result'


@pytest.mark.parametrize('payload', [[], None, 1, 'invalid'])
def test_result_nonobject_envelope_is_typed_refusal(tmp_path, payload):
    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps(payload))
    with pytest.raises(RecordRemovalError) as error:
        RecordRemovalResult.load(path)
    assert error.value.code == 'invalid_result'


def test_windows_refuses_before_scoring(monkeypatch):
    from kumo.engine import removals
    monkeypatch.setattr(removals.sys, 'platform', 'win32')
    with pytest.raises(RecordRemovalError) as error:
        removals.record_removals(None, model=None, prediction_id='0' * 64,
                                 estimate=True, verify=(), max_records=1,
                                 timeout_seconds=1, max_sample_bytes=1)
    assert error.value.code == 'unsupported_runtime'
    assert 'Linux' in str(error.value)
