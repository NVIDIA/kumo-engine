# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Original-pass capture artifacts and their retained-bundle validation."""

import json
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pytest
import torch
from kumo_core.encoders.target.numerical import NumericalTargetEncoder
from kumo_core.explain.local_sensitivity import LocalSensitivity, _plain
from kumo_core.train.loss import MSELoss
from kumo_core.types import TaskType
from torch_geometric.data import HeteroData

from kumo.engine.evidence.bundle import (
    EvidenceValidationError,
    PredictionEvidenceBundle,
    PredictionEvidenceSource,
)

PREDICTION_ID = 'b' * 64


def _regression_module():
    encoder = torch.nn.Module()
    encoder.enc_dict = torch.nn.ModuleDict()
    return SimpleNamespace(
        encoder=encoder, train_table_name='task', device=torch.device('cpu'),
        task_type=TaskType.REGRESSION, loss=MSELoss(TaskType.REGRESSION),
        target_encoder=NumericalTargetEncoder(0, 1))


def _batch():
    batch = HeteroData()
    batch.input_type = 'customers'
    batch['customers'].n_id = torch.tensor([0])
    batch['customers'].input_id = torch.tensor([0])
    batch['customers'].pkey = ['customer']
    batch['events'].n_id = torch.tensor([5])
    batch['events'].pkey = ['event-5']
    batch['customers', 'events'].edge_index = torch.tensor([[0], [0]])
    return batch


@pytest.mark.parametrize('scoring_graph', [True, False])
@pytest.mark.parametrize('arrow_keys', [False, True, 'binary'])
def test_graph_retention(tmp_path, scoring_graph, arrow_keys):
    module, datamodule = _regression_module(), SimpleNamespace()
    capture = LocalSensitivity(str(tmp_path), {'run_id': 'test'},
                               scoring_graph=scoring_graph)
    capture.explain_start(module, datamodule, None)
    output = {'logits': torch.tensor([[1.]]), 'pkey': ['customer'],
              'time': None}
    batch = _batch()
    if arrow_keys == 'binary':
        output['pkey'] = [b'\x00\xff']
        batch['customers'].pkey = output['pkey']
        batch['events'].pkey = [b'\xfe\x00']
    if arrow_keys:
        output['pkey'] = pa.array(output['pkey'])
        for table in batch.node_types:
            batch[table].pkey = pa.chunked_array([batch[table].pkey])
    capture.explain_post_step(batch, module, datamodule, output, None, 0)
    capture.explain_end(module, datamodule, {}, None)

    row = json.loads((tmp_path / 'index.jsonl').read_text())
    manifest = json.loads((tmp_path / 'manifest.json').read_text())
    graphs = list(tmp_path.rglob('samples/*'))
    assert manifest['scoring_graph'] is scoring_graph
    assert manifest['numerical_sensitivity_requested'] is True
    # Gradients are still attempted; this module has no numerical inputs.
    assert row['status'] == 'not_sampled'
    assert row['temporal_validation']['status'] == 'not_applicable'
    if arrow_keys == 'binary':
        assert row['entity'] == {'__bytes_hex__': '00ff'}
        assert row['entity'] != _plain('00ff')
    if scoring_graph:
        assert row['graph_status'] == 'available'
        assert row['sample_sha256'] and len(graphs) == 1
        return
    assert (tmp_path / 'samples').exists() is False
    assert graphs == []
    assert row['graph_status'] == 'disabled'
    assert row['graph_reason'] == 'scoring_graph_disabled'
    assert row['sample_sha256'] is None
    assert manifest['graph_failures'] == 0


def test_gradient_policy_raises_before_any_artifact(tmp_path):
    root = tmp_path / 'local'
    capture = LocalSensitivity(str(root), {'run_id': 'test'})
    binary = SimpleNamespace(task_type=TaskType.BINARY_CLASSIFICATION)
    with pytest.raises(ValueError, match="gradients require scalar MSE.*"
                       "on_unsupported='record'"):
        capture.explain_start(binary, SimpleNamespace(), None)
    assert not root.exists()


def test_walks_require_a_retained_graph(tmp_path):
    with pytest.raises(ValueError, match='requires retained scoring graphs'):
        LocalSensitivity(str(tmp_path), {}, scoring_graph=False,
                         walk_attribution={'gamma': 0.0})
    assert not list(tmp_path.iterdir())


def _retained_run(tmp_path, *, retention, graph_status='disabled',
                  sample_sha256=None, entity=7):
    """A completed one-row capture, as the scorer and writer leave it."""
    predictions = tmp_path / 'predictions.parquet'
    pd.DataFrame({'PREDICTION_ID': [PREDICTION_ID], 'TARGET_PRED': [2.5],
                  'ENTITY': [entity], 'TASK_ROW_ID': [3]}).to_parquet(predictions)
    local = tmp_path / 'run' / 'xai' / 'local'
    (local / 'rows').mkdir(parents=True)
    record = {
        'entity': _plain(entity), 'time_ns': None, 'task_row_id': [3],
        'output_coordinate': 'scalar', 'prediction_id': PREDICTION_ID,
        'prediction': 2.5, 'origin': 'original_forward',
        'sample_sha256': sample_sha256, 'cells': [], 'status': 'available',
        'reason': None, 'graph_status': graph_status,
        'graph_reason': 'scoring_graph_disabled',
        'temporal_validation': {'status': 'not_applicable'},
        'expected_cells': 0, 'available_cells': 0,
    }
    (local / 'rows' / f'{PREDICTION_ID}.json').write_text(json.dumps(record))
    index = {k: v for k, v in record.items() if k != 'cells'}
    (local / 'index.jsonl').write_text(json.dumps(index) + '\n')
    (local / 'manifest.json').write_text(json.dumps({
        'origin': 'original_forward', 'complete': True,
        'generation_closed': True, 'scoring_graph': retention, 'rows': 1,
        'graph_failures': 0, 'temporal_status_counts': {'not_applicable': 1},
    }))
    return PredictionEvidenceSource((str(predictions), ), tmp_path / 'run')


@pytest.mark.parametrize('entity', [7, b'\x00\xff', '__bytes_hex__:00ff'])
def test_complete_bundle_without_retained_graphs(tmp_path, entity):
    bundle = _retained_run(tmp_path, retention=False, entity=entity).export(
        tmp_path / 'evidence')

    assert bundle.manifest['evidence_complete'] is True
    assert bundle.validate()['evidence_complete'] is True
    assert bundle.availability(PREDICTION_ID)['scoring_graph'] == 'disabled'
    assert not list(bundle.root.rglob('samples'))
    with pytest.raises(EvidenceValidationError, match='not retained'):
        bundle.scoring_graph(PREDICTION_ID)
    assert PredictionEvidenceBundle.load(bundle.root).root == bundle.root
    before = set(bundle.root.rglob('*'))
    assert bundle.export(tmp_path / 'copy').validate()['valid']
    escaped = bundle.root / 'new' / '..' / '..' / 'normalized'
    assert bundle.export(escaped).validate()['valid']
    assert set(bundle.root.rglob('*')) == before
    assert bundle.export_legacy(tmp_path / 'legacy').is_dir()
    assert bundle.validate()['valid']


@pytest.mark.parametrize('operation', [
    'source', 'copy', 'legacy', 'walks',
])
@pytest.mark.parametrize('location', ['same', 'nested', 'alias'])
def test_nested_publication_preserves_source(tmp_path, operation, location):
    from kumo_core.explain.walk_attribution import WalkAttributionConfig

    source = _retained_run(tmp_path, retention=False)
    bundle = source.export(tmp_path / 'evidence')
    root = source.run_root / 'xai' if operation == 'source' else bundle.root
    if location == 'alias':
        alias = tmp_path / 'alias'
        alias.symlink_to(root, target_is_directory=True)
        destination = alias / 'new' / 'child'
    else:
        destination = root if location == 'same' else root / 'new' / 'child'
    before = {str(path.relative_to(root)): path.read_bytes() if path.is_file()
              else None for path in root.rglob('*')}
    with pytest.raises(EvidenceValidationError, match='outside source evidence'):
        if operation == 'source':
            source.export(destination)
        elif operation == 'copy':
            bundle.export(destination)
        elif operation == 'legacy':
            bundle.export_legacy(destination)
        else:
            bundle.attribute_walks(model=None, config=WalkAttributionConfig(),
                                   output=destination)
    assert {str(path.relative_to(root)): path.read_bytes() if path.is_file()
            else None for path in root.rglob('*')} == before
    assert bundle.validate()['valid']


@pytest.mark.parametrize('retention,sample_sha256,error', [
    (True, None, 'Complete evidence has unavailable graph'),
    (False, 'c' * 64, 'Disabled scoring graph has a fingerprint'),
])
def test_disabled_graph_requires_disabled_retention(tmp_path, retention,
                                                    sample_sha256, error):
    source = _retained_run(tmp_path, retention=retention,
                           sample_sha256=sample_sha256)
    with pytest.raises(EvidenceValidationError, match=error):
        source.export(tmp_path / 'evidence')
    assert not (tmp_path / 'evidence').exists()


def test_sampling_plan_preserves_weighted_relation(tmp_path):
    from diskgraph.sampling_plan import (
        ExponentialDecay,
        FanoutSpec,
        LayerSpec,
        SamplingPlan,
        WeightedSampling,
    )

    fanout = FanoutSpec(4, WeightedSampling(ExponentialDecay(0.25),
                                            temporal=True), 'reject_plan')
    plan = SamplingPlan([LayerSpec(fanouts={'buys': fanout})])
    capture = LocalSensitivity(str(tmp_path), {'run_id': 'test'})
    capture.explain_start(_regression_module(),
                          SimpleNamespace(sampling_plan=plan), None)
    record = json.loads((tmp_path / 'manifest.json').read_text())
    layer, = record['sampling_plan']['layers']
    assert layer['default_fanout'] is None
    assert layer['fanouts']['buys'] == {
        'fanout': 4, 'absent_key_policy': 'reject_plan',
        'mode': {'temporal_weighted': {
            'weighting': {'exponential_decay': {'lambda': 0.25}}}},
    }


def test_parent_destination_does_not_lock_inside_source(tmp_path, monkeypatch):
    """Resolve a terminal parent reference before creating publication locks."""
    from pathlib import Path

    bundle = _retained_run(tmp_path, retention=False).export(tmp_path / 'evidence')
    import os
    original_open = os.open

    def check_open(path, *args, **kwargs):
        path = Path(path)
        if path.name.endswith('.lock'):
            assert not path.resolve().is_relative_to(bundle.root.resolve())
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(os, 'open', check_open)
    with pytest.raises((EvidenceValidationError, FileExistsError)):
        bundle.export(bundle.root / '..')
    assert bundle.validate()['valid']
