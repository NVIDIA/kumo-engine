# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Retain, reopen and rescore real Engine inputs without source mutation."""
import json
import os
import shutil
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import torch
from kumo_core.explain.record_removal import (
    RemovalError,
    owner_index,
    remove_occurrences,
)
from kumoapi.model_plan import ModelPlan
from kumoapi.task import TaskType as ApiTaskType
from kumoapi.typing import Stype

import kumo.engine as kumo
from kumo.engine._scratch import get_scratch_dir
from kumo.engine.removals import (
    RecordRemovalError,
    RecordRemovalResult,
    RemovalEvidence,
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
              architecture=None, neighbors=None):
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
        tables={
            'entities': entity,
            'events': event
        }, edges=[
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
    table = kumo.PredictiveQuery(graph=graph,
                                 query=query).generate_training_table(snapshot)
    trainer = kumo.Trainer(plan, accelerator='cpu')
    fitted = trainer.fit(table, snapshot=snapshot)
    saved = root / f'{name}-model'
    shutil.copytree(fitted.bundle_dir, saved)
    trainer = kumo.Trainer.load(saved, accelerator='cpu')

    def predict(**kwargs):
        return trainer.predict(snapshot=snapshot,
                               entities=connector['score.parquet'], **kwargs)

    return SimpleNamespace(trainer=trainer, predict=predict)


def _sample() -> dict[str, Any]:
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


def test_exact_native_model_contract(monkeypatch, request):
    from kumo_core.encoders.target.categorical import CategoricalTargetEncoder
    from kumo_core.encoders.tensor_mapper import CategoricalTensorMapper
    from kumo_core.explain import removal_capture
    from kumo_core.explain.record_removal import evaluate
    from kumo_core.train.loss import BinaryCrossEntropyLoss
    from kumo_core.types import TaskType

    def common_step(batch):
        return batch['event'].tf.feat_dict['numerical'].sum().reshape(1, 1)

    original_threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(original_threads))
    torch.set_num_threads(1)
    sample = _sample()
    task = TaskType.BINARY_CLASSIFICATION
    module = SimpleNamespace(
        entity_table_name='root', train_table_name='task', encoder=None,
        head=SimpleNamespace(out_channels=1), loss=BinaryCrossEntropyLoss(task),
        target_encoder=CategoricalTargetEncoder(
            ApiTaskType(task.value),
            CategoricalTensorMapper([('negative', 2), ('positive', 1)])),
        calibrator=SimpleNamespace(is_fitted=False), common_step=common_step)
    monkeypatch.setattr(removal_capture, 'load_scoring_module',
                        lambda *_: module)
    mapping = list(removal_capture.verify_binary_module(module).label_mapping)
    owners, _, _ = owner_index(sample, 'snapshot')
    identifier = next(k for k, v in owners.items()
                      if v['table'] == 'event' and v['key'] == 1)
    record = dict(
        prediction_id='test', origin='original_forward', entity=7,
        task_row_id=None, time_ns=None,
        sample_sha256=removal_capture._digest(sample),
        output=dict(task_type='binary_classification', head_output=3.0),
        prediction=torch.tensor(3.0).sigmoid().item())
    provenance = dict(
        device='cpu', numerics=removal_capture.capture_numerics(),
        graph_snapshot_id='snapshot', bundle_sha256='test', binary_output=dict(
            label_mapping=mapping,
            calibration=removal_capture.calibration_record(module)))
    payload = dict(prediction_id='test', sample=sample, record=record,
                   provenance=provenance, model_dir='',
                   parent_manifest_sha256='test', method='exact',
                   records=[identifier], max_records=1)
    result = evaluate(payload)
    assert result['method'] == 'exact'
    assert result['selected_label'] == 'positive'
    assert result['coverage']['completed'] == 1
    row, = result['rows']
    assert row['occurrences'] == 2
    assert row['raw_without'] == 2.0
    assert row['probability_without'] == torch.tensor(2.).sigmoid().item()
    assert row['raw_change'] == -1.0
    event_ids = [k for k, v in owners.items() if v['table'] == 'event']

    # Each model call may mutate its inputs. Both owner sweeps must still
    # match isolated singleton verification, including their endpoint bits.
    def mutating_step(batch):
        score = common_step(batch)
        batch['event'].tf.feat_dict['numerical'].fill_(99)
        batch['root'].batch.fill_(17)
        return score

    module.common_step = mutating_step
    grouped = evaluate(dict(payload, records=event_ids, max_records=2))
    singleton_rows = [
        evaluate(dict(payload, records=[k]))['rows'][0]
        for k in sorted(event_ids)
    ]
    assert grouped['rows'] == singleton_rows

    def unsupported_indexing(original, occurrences):
        raise NotImplementedError('Unsupported row indexing')

    monkeypatch.setattr('kumo_core.explain.record_removal._induce_batch',
                        unsupported_indexing)
    fallback = evaluate(dict(payload, records=event_ids, max_records=2))
    assert fallback == grouped
    with monkeypatch.context() as optional:
        optional.setitem(sys.modules,
                         'kumo_core.explain.record_removal_estimator', None)
        for verify in ([], [identifier]):
            with pytest.raises(RemovalError) as error:
                evaluate(dict(payload, method='estimator', records=verify))
            assert error.value.code == 'unsupported_method'
    module.head.out_channels = 2
    with pytest.raises(removal_capture.UnsupportedRemoval,
                       match='one head output'):
        evaluate(payload)


def _native_removal_payload(module, sample) -> tuple[dict[str, Any], dict]:
    from kumo_core.explain import removal_capture

    with torch.inference_mode():
        original = module.common_step(removal_capture.reconstruct_batch(sample))
        probability = removal_capture.emitted_probabilities(module, original)[0,
                                                                              1]
    spec = removal_capture.verify_binary_module(module)
    record = dict(
        prediction_id='test', origin='original_forward', entity=7,
        task_row_id=None, time_ns=None,
        sample_sha256=removal_capture._digest(sample),
        output=dict(task_type='binary_classification',
                    head_output=original.item()), prediction=probability.item())
    provenance = dict(
        device='cpu', numerics=removal_capture.capture_numerics(),
        graph_snapshot_id='snapshot', bundle_sha256='test', binary_output=dict(
            label_mapping=list(spec.label_mapping),
            calibration=removal_capture.calibration_record(module)))
    owners, _, protected = owner_index(sample, 'snapshot')
    ids = sorted(owners.keys() - protected)
    payload = dict(prediction_id='test', sample=sample, record=record,
                   provenance=provenance, model_dir='',
                   parent_manifest_sha256='test', method='exact', records=ids,
                   max_records=len(ids))
    return payload, owners


@pytest.mark.parametrize('dispatch', [
    'native',
    'encoder_hook',
    'scorer_pre_hook',
    'head_hook',
    'global_hook',
    'global_pre_hook',
    'training_child',
    'custom_step',
    'custom_forward',
])
def test_native_table_reuse_dispatch(monkeypatch, request, dispatch):
    from kumo_core.encoders.target.categorical import CategoricalTargetEncoder
    # yapf: disable
    from kumo_core.encoders.tensor_frame_encoder import (
        HeteroTensorFrameEncoder,
    )
    # yapf: enable
    from kumo_core.encoders.tensor_mapper import CategoricalTensorMapper
    from kumo_core.explain import record_removal, removal_capture
    from kumo_core.train.node_gnn_module import NodeGNNLightningModule
    from kumo_core.types import TaskType

    class MutatingModel(torch.nn.Module):
        channels = 1

        def forward(self, encoded, *args):
            result = torch.stack([value.sum()
                                  for value in encoded.values()]).sum()
            for value in encoded.values():
                value.fill_(float('nan'))
            return {'root': result.reshape(1, 1)}

    class Head(torch.nn.Module):
        out_channels = 1

        def forward(self, values, time):
            return values

    sample = _sample()
    task = TaskType.BINARY_CLASSIFICATION
    encoder = HeteroTensorFrameEncoder(
        table_encoder_dict={name: {}
                            for name in sample['nodes']}, time_col_dict={},
        out_channels=1, exclude_cols_dict={})
    target = CategoricalTargetEncoder(
        ApiTaskType(task.value),
        CategoricalTensorMapper([('negative', 2), ('positive', 1)]))
    module = NodeGNNLightningModule(encoder=encoder, model=MutatingModel(),
                                    head=Head(), task_type=task,
                                    target_encoder=target,
                                    train_table_name='task',
                                    entity_table_name='root').eval()
    monkeypatch.setattr(removal_capture, 'load_scoring_module',
                        lambda *_: module)
    original_threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(original_threads))
    torch.set_num_threads(1)
    payload, owners = _native_removal_payload(module, sample)
    ids = payload['records']

    # A hooked encoder can distinguish a partial dictionary and change its
    # outputs even when replay on the complete original sample passes.
    def adjust_partial(called, args, outputs):
        if called is encoder and len(args[0]) < len(sample['nodes']):
            for value in outputs.values():
                value.add_(1)

    def reject_preencoded(called, args, kwargs):
        if called is module:
            assert 'encoded' not in kwargs

    if dispatch == 'encoder_hook':
        request.addfinalizer(
            encoder.register_forward_hook(adjust_partial).remove)
    elif dispatch == 'scorer_pre_hook':
        handle = module.register_forward_pre_hook(reject_preencoded,
                                                  with_kwargs=True)
        request.addfinalizer(handle.remove)
    elif dispatch == 'head_hook':
        request.addfinalizer(
            module.head.register_forward_hook(lambda *_: None).remove)
    elif dispatch == 'global_hook':
        handle = torch.nn.modules.module.register_module_forward_hook(
            adjust_partial)
        request.addfinalizer(handle.remove)
    elif dispatch == 'global_pre_hook':
        handle = torch.nn.modules.module.register_module_forward_pre_hook(
            lambda *_: None)
        request.addfinalizer(handle.remove)
    elif dispatch == 'training_child':
        module.head.train()
    elif dispatch == 'custom_step':
        common_step = module.common_step
        monkeypatch.setattr(module, 'common_step',
                            lambda batch: common_step(batch))
    elif dispatch == 'custom_forward':
        forward = encoder.forward

        def complete_forward(frames, *args):
            assert len(frames) == len(sample['nodes'])
            return forward(frames, *args)

        monkeypatch.setattr(encoder, 'forward', complete_forward)

    calls = []
    encode_tables = record_removal._encode_tables

    def observe(*args):
        calls.append(args[2] if len(args) > 2 else None)
        return encode_tables(*args)

    monkeypatch.setattr(record_removal, '_encode_tables', observe)
    grouped = record_removal.evaluate(payload)
    assert calls == ([None] + [owners[i]['table']
                               for i in ids] if dispatch == 'native' else [])
    calls.clear()
    singletons = [
        record_removal.evaluate(dict(payload, records=[i]))['rows'][0]
        for i in ids
    ]
    assert not calls
    assert grouped['rows'] == singletons


@pytest.mark.parametrize('dispatch',
                         ['native', 'aggregation_hook', 'custom_convolution'])
def test_two_layer_relation_reuse(monkeypatch, request, dispatch):
    from collections import Counter

    from kumo_core.encoders.target.categorical import CategoricalTargetEncoder
    # yapf: disable
    from kumo_core.encoders.tensor_frame_encoder import (
        HeteroTensorFrameEncoder,
    )
    # yapf: enable
    from kumo_core.encoders.tensor_mapper import CategoricalTensorMapper
    from kumo_core.explain import record_removal, removal_capture
    from kumo_core.modeling.gnn.hetero import (
        ForeignKeyToPrimaryKeyConv,
        HeteroGNN,
        PrimaryKeyToForeignKeyConv,
    )
    from kumo_core.modeling.heads.node_prediction import NodePredHead
    from kumo_core.train.node_gnn_module import NodeGNNLightningModule
    from kumo_core.types import TaskType

    sample = _sample()
    sample['nodes']['other'] = deepcopy(sample['nodes']['event'])
    sample['nodes']['root']['num_sampled_nodes'] = [1, 0, 2]
    event, = sample['edges']
    event.update(edge_index=[[0, 1, 2], [0, 0, 0]], num_sampled_edges=[3, 0])
    other = deepcopy(event)
    other['type'][0] = 'other'
    reverse = dict(type=['root', 'rev_other_id', 'other'], edge_index=[[0, 0],
                                                                       [0, 2]],
                   num_sampled_edges=[0, 2])
    sample['edges'].extend([other, reverse])
    relations = [tuple(edge['type']) for edge in sample['edges']]
    graph = HeteroGNN(channels=1, num_mp_layers=2, aggr='sum', norm=None,
                      act=None, metadata=(['root', 'event',
                                           'other'], relations))
    task = TaskType.BINARY_CLASSIFICATION
    module = NodeGNNLightningModule(
        encoder=HeteroTensorFrameEncoder(
            table_encoder_dict={name: {}
                                for name in sample['nodes']}, time_col_dict={},
            out_channels=1, exclude_cols_dict={}), model=graph,
        head=NodePredHead(1, 1, param_keys=[]), task_type=task,
        target_encoder=CategoricalTargetEncoder(
            ApiTaskType(task.value),
            CategoricalTensorMapper([('negative', 2), ('positive', 1)])),
        train_table_name='task', entity_table_name='root').eval()
    if dispatch == 'custom_convolution':

        class OffsetConv(ForeignKeyToPrimaryKeyConv):
            def forward(self, *args):
                return super().forward(*args) + 0.125

        cast(Any,
             graph.hetero_convs[0])[relations[0]] = OffsetConv(1, 1,
                                                               'sum').eval()
    if dispatch == 'aggregation_hook':
        aggregation = cast(Any, graph.hetero_convs[0])[relations[0]].aggr
        hook = aggregation.register_forward_hook(
            lambda _, args, out: out + 0.25)
        request.addfinalizer(hook.remove)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.fill_(0.5)
    monkeypatch.setattr(removal_capture, 'load_scoring_module',
                        lambda *_: module)
    original_threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(original_threads))
    torch.set_num_threads(1)

    # Counting the stock method leaves per-instance dispatch and hooks intact.
    calls = Counter()

    def counted(forward):
        def count(conv, *args):
            calls[conv] += 1
            return forward(conv, *args)

        return count

    for cls in (ForeignKeyToPrimaryKeyConv, PrimaryKeyToForeignKeyConv):
        monkeypatch.setattr(cls, 'forward', counted(cls.forward))

    # Reuse the same model and owner IDs across distinct retained graphs.
    original_scores = []
    for source_rows in ([0, 1, 2], [2]):
        if len(source_rows) == 1:
            reverse.update(edge_index=[[], []], num_sampled_edges=[0, 0])
        other.update(edge_index=[source_rows, [0] * len(source_rows)],
                     num_sampled_edges=[len(source_rows), 0])
        payload, owners = _native_removal_payload(module, sample)
        ids = payload['records']
        calls.clear()
        grouped = record_removal.evaluate(payload)
        for layer, convs in enumerate(cast(Any, graph.hetero_convs)):
            for relation, conv in convs.items():
                expected = 1 + len(ids)
                if dispatch == 'native':
                    dependencies = {relation[0], relation[2]}
                    if layer == 1:
                        dependencies.update(src for src, _, dst in relations
                                            if dst == relation[0])
                    expected -= sum(owners[i]['table'] not in dependencies
                                    for i in ids)
                assert calls[conv] == expected
        original_scores.append(grouped['raw'])
        calls.clear()
        singletons = [
            record_removal.evaluate(dict(payload, records=[i])) for i in ids
        ]
        assert all(calls[conv] == 2 * len(ids)
                   for convs in cast(Any, graph.hetero_convs)
                   for conv in convs.values())
        # JSON preserves -0.0 and gives a round-trip representation of each float.
        for row, singleton in zip(grouped['rows'], singletons, strict=True):
            expected_row, = singleton['rows']
            assert json.dumps(row, sort_keys=True) == json.dumps(
                expected_row, sort_keys=True)
            for key in ('raw', 'probability'):
                assert grouped[key].hex() == singleton[key].hex()
        assert grouped['coverage']['completed'] == len(ids)
    assert original_scores[0] != original_scores[1]


@pytest.mark.parametrize('activation,channels,depth,pre', [('gelu', 256, 3, 1),
                                                           ('elu', 128, 2, 2)])
def test_native_record_removal_roundtrip(scratch, tmp_path, activation,
                                         channels, depth, pre, monkeypatch):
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
            'focal' if activation == 'elu' else 'binary_cross_entropy', 1,
            neighbors=[8] * depth, architecture={
                'channels': [channels],
                'activation': [activation],
                'normalization': ['layer_norm'],
                'aggregation': [['sum', 'mean', 'max']],
                'num_pre_message_passing_layers': [pre],
                'num_post_message_passing_layers': [2]
            })
        ordinary = fitted.predict()
        result = fitted.predict(retain_removal_inputs=True)
        assert ordinary.removal_evidence is None
        assert 'prediction_id' not in ordinary.frame
        assert result.frame['prediction_id'].is_unique
        assert len(ordinary.frame) == len(result.frame) == 2
        bundle = result.removal_evidence.export(tmp_path / 'retained')
        reopened = RemovalEvidence.load(bundle.root)
        records = list(reopened.iter_records())
        assert len(records) == 2 and records[0]['status'] == 'retained'
        assert set(result.frame['prediction_id']) == {
            row['prediction_id']
            for row in records
        }
        assert records[0]['prediction'] in result.frame['True_PROB'].tolist()
        identifier = records[0]['prediction_id']
        before = reopened.sample(identifier)
        kwargs = dict(model=fitted.trainer, prediction_id=identifier,
                      max_records=64)
        # Parent precision differs deliberately; the worker restores retained settings.
        torch.set_float32_matmul_precision('medium')
        estimate = reopened.record_removals(**kwargs)
        assert torch.get_float32_matmul_precision() == 'medium'
        assert estimate.data['coverage']['completed'] > 0
        from_saved = reopened.record_removals(
            model=scratch / f'removals-{activation}-model',
            prediction_id=identifier, max_records=64)
        assert from_saved.data['rows'] == estimate.data['rows']
        second = reopened.record_removals(
            model=fitted.trainer, prediction_id=records[1]['prediction_id'],
            max_records=64)
        assert second.data['prediction_id'] != estimate.data['prediction_id']
        assert estimate.data['selected_encoded_class'] == 1
        assert next(
            row['raw_label'] for row in estimate.data['label_mapping']
            if row['encoded_class'] == 1) == estimate.data['selected_label']
        ids = estimate.frame.owner_id.tolist()[:2]
        truncated = reopened.record_removals(model=fitted.trainer,
                                             prediction_id=identifier,
                                             max_records=1)
        assert truncated.data['coverage']['selected'] == 1
        assert truncated.data['coverage']['truncated']

        checked = reopened.record_removals(**kwargs, records=ids)
        assert checked.data['coverage']['completed'] == len(ids)
        assert set(checked.frame.owner_id) == set(ids)
        expected = estimate.frame.set_index('owner_id').loc[sorted(ids)]
        actual = checked.frame.set_index('owner_id').loc[sorted(ids)]
        pd.testing.assert_frame_equal(actual, expected)
        rows = checked.frame.set_index('owner_id')
        for key in ids:
            row = rows.loc[key]
            assert row.status == 'exact'
            assert row.raw_change == row.raw_without - checked.data['raw']
            assert row.probability_change == row.probability_without - checked.data[
                'probability']
        # Independent tensor-level native oracle for this two-event star.
        # It does not call the production sample-removal adapter.
        from kumo_core.artifacts import stage_model_bundle
        from kumo_core.explain.removal_capture import (
            emitted_probabilities,
            load_scoring_module,
            reconstruct_batch,
        )
        native_dir = stage_model_bundle(
            fitted.trainer._fitted('oracle').artifact_paths,
            tmp_path / 'oracle-model')
        from kumo_core.train.node_gnn_module import NodeGNNLightningModule
        native = load_scoring_module(str(native_dir),
                                     reopened.manifest['provenance'])
        assert isinstance(native, NodeGNNLightningModule)
        from kumo_core.explain.record_removal import _numerics
        _numerics(reopened.manifest['provenance'])
        try:
            direct = reconstruct_batch(before)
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
                assert float(raw.item()) == rows.loc[key].raw_without
                assert float(prob[0, 1]) == rows.loc[key].probability_without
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
                'records': [],
                'method': 'exact',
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
            reopened.record_removals(**kwargs, method='exact',
                                     records=[next(iter(protected))])
        assert error.value.code == 'protected_owner'
        with pytest.raises(RecordRemovalError) as error:
            reopened.record_removals(model=tmp_path / 'wrong-model',
                                     prediction_id=identifier)
        assert error.value.code == 'model_mismatch'

        with pytest.raises(FileExistsError):
            checked.export(path)
        with pytest.raises(RecordRemovalError) as error:
            reopened.record_removals(**kwargs, method='exact',
                                     records=['f' * 64])
        assert error.value.code == 'unknown_owner'
        with pytest.raises(RecordRemovalError) as error:
            reopened.record_removals(**kwargs, max_sample_bytes=1)
        assert error.value.code == 'budget_exceeded'
        with pytest.raises(RecordRemovalError) as error:
            reopened.record_removals(**kwargs, timeout_seconds=0.001)
        assert error.value.code == 'budget_exceeded'
        adapter_dir = tmp_path / 'refusing-adapter'
        adapter_dir.mkdir()
        (adapter_dir / 'sitecustomize.py').write_text("""
import os
import sys
import types
adapter = types.ModuleType('kumo_core.explain.record_removal_estimator')
def estimate_removals(*args, **kwargs):
    from kumo_core.explain.record_removal import RemovalError
    raise RemovalError(os.environ['REMOVAL_REFUSAL_CODE'], 'adapter refusal')
adapter.estimate_removals = estimate_removals
sys.modules[adapter.__name__] = adapter
""")
        with monkeypatch.context() as worker:
            worker.setenv(
                'PYTHONPATH',
                str(adapter_dir) + os.pathsep +
                os.environ.get('PYTHONPATH', ''))
            for code in ('unsupported_profile', 'nonfinite_output',
                         'replay_mismatch'):
                worker.setenv('REMOVAL_REFUSAL_CODE', code)
                with pytest.raises(RecordRemovalError) as refusal:
                    reopened.record_removals(**kwargs, method='estimator')
                assert refusal.value.code == code
        assert torch.get_float32_matmul_precision() == 'medium'
    finally:
        torch.set_num_threads(previous_threads)
        torch.set_float32_matmul_precision(previous_precision)


def test_empty_result_retains_frame_schema():
    frame = RecordRemovalResult({'rows': []}).frame
    assert frame.empty
    assert frame['owner_id'].tolist() == []
    assert 'probability_change' in frame.columns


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


@pytest.mark.parametrize('runtime', ['win32', 'darwin'])
def test_unqualified_runtime_refuses_retention_and_scoring(
        monkeypatch, runtime):
    from kumo.engine import removals
    monkeypatch.setattr(removals.sys, 'platform', runtime)
    with pytest.raises(RecordRemovalError) as error:
        removals.record_removals(None, model=None, prediction_id='0' * 64,
                                 method='exact', records=(), diagnostics=False,
                                 max_records=1, timeout_seconds=1,
                                 max_sample_bytes=1)
    assert error.value.code == 'unsupported_runtime'
    assert 'Linux' in str(error.value)
    trainer = object.__new__(kumo.Trainer)
    trainer._accelerator = 'cpu'
    with pytest.raises(RecordRemovalError) as error:
        trainer.predict(retain_removal_inputs=True)
    assert error.value.code == 'unsupported_runtime'
    from kumo_core.explain.removal_capture import (
        RemovalCapture,
        UnsupportedRemoval,
    )
    with pytest.raises(UnsupportedRemoval, match='Linux'):
        RemovalCapture('unused', {}).on_predict_start(cast(Any, None),
                                                      cast(Any, None))


@pytest.fixture
def evidence(tmp_path):
    import hashlib

    from kumo.engine.removals import _digest, _json
    root = tmp_path / 'evidence'
    (root / 'rows').mkdir(parents=True)
    (root / 'samples').mkdir()
    sample = _sample()
    inventory = []
    for identifier in ('a' * 64, 'b' * 64):
        record = dict(prediction_id=identifier, origin='original_forward',
                      sample_sha256=hashlib.sha256(_json(sample)).hexdigest())
        for directory, payload in [('rows', record), ('samples', sample)]:
            relative = f'{directory}/{identifier}.json'
            path = root / relative
            path.write_bytes(_json(payload))
            inventory.append(dict(path=relative, sha256=_digest(path)))
    (root / 'inventory.jsonl').write_bytes(b''.join(
        _json(row) + b'\n' for row in inventory))
    (root / 'manifest.json').write_bytes(
        _json(
            dict(schema='removal_evidence/v1', complete=True, records=2,
                 provenance={},
                 inventory_sha256=_digest(root / 'inventory.jsonl'))))
    (root / '_SUCCESS').write_text(_digest(root / 'manifest.json'))
    return root


@pytest.mark.parametrize('damage', [
    'success', 'inventory_missing', 'inventory_malformed', 'sample_missing',
    'sample_corrupt', 'partial_copy'
])
def test_incomplete_evidence_has_typed_failure(evidence, tmp_path, damage):
    from kumo.engine.removals import _digest, _json
    identifier = 'a' * 64
    if damage == 'success':
        (evidence / '_SUCCESS').unlink()
    elif damage == 'inventory_missing':
        (evidence / 'inventory.jsonl').unlink()
    elif damage == 'inventory_malformed':
        (evidence / 'inventory.jsonl').write_text('not-json\n')
        manifest = json.loads((evidence / 'manifest.json').read_bytes())
        manifest['inventory_sha256'] = _digest(evidence / 'inventory.jsonl')
        (evidence / 'manifest.json').write_bytes(_json(manifest))
        (evidence / '_SUCCESS').write_text(_digest(evidence / 'manifest.json'))
    elif damage == 'sample_missing':
        (evidence / 'samples' / f'{identifier}.json').unlink()
    elif damage == 'sample_corrupt':
        (evidence / 'samples' / f'{identifier}.json').write_text('{}')
    else:
        partial = tmp_path / 'partial'
        partial.mkdir()
        for name in ('manifest.json', '_SUCCESS', 'inventory.jsonl'):
            shutil.copy(evidence / name, partial / name)
        evidence = partial
    with pytest.raises(RecordRemovalError) as error:
        RemovalEvidence.load(evidence).validate(identifier)
    assert error.value.code == 'invalid_evidence'


def test_requested_prediction_validation_is_local(evidence, monkeypatch):
    from kumo.engine import removals
    requested, unrelated = 'a' * 64, 'b' * 64
    (evidence / 'samples' / f'{unrelated}.json').unlink()
    reads = []
    read = removals._bytes

    def observe(path):
        reads.append(str(path))
        return read(path)

    monkeypatch.setattr(removals, '_bytes', observe)
    retained = RemovalEvidence.load(evidence)
    assert not any('/samples/' in name for name in reads)
    reads.clear()
    for _ in range(2):
        assert retained.validate(requested) == dict(valid=True, records=1)
    assert not any(unrelated in name or name.endswith('inventory.jsonl')
                   for name in reads)

    def worker(argv, **kwargs):
        Path(argv[-1]).write_text(json.dumps({'result': {'rows': []}}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(removals.subprocess, 'run', worker)
    reads.clear()
    retained.record_removals(model=evidence, prediction_id=requested,
                             records=[])
    assert sum('/samples/' in name for name in reads) == 1
    assert sum('/rows/' in name for name in reads) == 1
    assert sum(name.endswith('/manifest.json') for name in reads) == 1
    assert sum(name.endswith('/_SUCCESS') for name in reads) == 1
    (evidence / 'samples' / f'{requested}.json').write_text('{}')
    with pytest.raises(RecordRemovalError, match='payload changed'):
        retained.validate(requested)


@pytest.mark.parametrize('number', ['1e999', 'NaN', '-Infinity'])
def test_result_nonfinite_number_is_typed_refusal(tmp_path, number):
    path = tmp_path / 'invalid-number.json'
    path.write_text('{"result":{"raw":' + number + '},"sha256":"bad"}')
    with pytest.raises(RecordRemovalError) as error:
        RecordRemovalResult.load(path)
    assert error.value.code == 'invalid_result'


def test_prediction_result_type_hints_resolve():
    from typing import get_type_hints

    from kumo.engine.trainer.trainer import PredictionResult
    assert get_type_hints(
        PredictionResult)['removal_evidence'] == RemovalEvidence | None


def test_missing_trainer_checkpoint_is_typed_refusal(evidence):
    training = SimpleNamespace(
        artifact_paths={'selected_checkpoint': str(evidence / 'deleted.ckpt')})
    trainer = SimpleNamespace(_fitted=lambda operation: training)
    with pytest.raises(RecordRemovalError) as error:
        RemovalEvidence.load(evidence).record_removals(model=trainer,
                                                       prediction_id='a' * 64)
    assert error.value.code == 'model_mismatch'


def test_truncated_result_is_typed_refusal(tmp_path):
    path = tmp_path / 'truncated.json'
    path.write_text('{"result":')
    with pytest.raises(RecordRemovalError) as error:
        RecordRemovalResult.load(path)
    assert error.value.code == 'invalid_result'


@pytest.mark.parametrize('accelerator,workers,threads', [('auto', 1, 1),
                                                         ('cpu', 2, 1),
                                                         ('cpu', 1, 2),
                                                         ('cluster', 1, 1)])
def test_retention_runtime_config_is_typed(monkeypatch, accelerator, workers,
                                           threads):
    trainer = object.__new__(kumo.Trainer)
    trainer._accelerator = accelerator
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with pytest.raises(RecordRemovalError) as error:
            if accelerator == 'cluster':
                from kumo.engine import _compute_cluster
                monkeypatch.setattr(_compute_cluster, 'compute_cluster',
                                    lambda: object())
                trainer._predict(cast(Any, None), snapshot=cast(Any, None),
                                 retain_removal_inputs=True)
            else:
                trainer.predict(retain_removal_inputs=True, num_workers=workers)
        assert error.value.code == 'unsupported_runtime'
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize('artifact', ['evidence', 'result'])
def test_export_preserves_other_retained_bundle(evidence, tmp_path, artifact):
    retained = RemovalEvidence.load(evidence)
    other = retained.export(tmp_path / 'other-evidence')
    exporting = retained if artifact == 'evidence' else RecordRemovalResult(
        {'rows': []})
    with pytest.raises(RecordRemovalError) as error:
        exporting.export(other.root / 'nested-export')
    assert error.value.code == 'protected_destination'
    assert other.validate() == {'valid': True, 'records': 2}
    assert retained.validate() == {'valid': True, 'records': 2}
