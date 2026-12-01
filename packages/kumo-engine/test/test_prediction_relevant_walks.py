# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How ``Trainer.predict`` routes explanations and relevant-walk evidence.

Scoring and replay are recorded rather than run. Native capture and offline
walk replay are covered by ``test_relevant_walks_native.py``.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from kumo_core.explain.local_sensitivity import OriginalCapture
from kumo_core.io.json import save_json
from kumo_core.prediction_explanation_result import (
    PredictionExplanationCoverage,
    PredictionExplanationOptions,
    PredictionExplanationResult,
    PredictionExplanationSupport,
    ProducerOutcome,
)
from kumoapi.explain.common import EntityMappings
from kumoapi.explain.subgraph import Subgraph, SubgraphNode, SubgraphStore
from kumoapi.model_plan import ModelPlan
from kumoapi.task import TaskType

from kumo.engine import (
    EvidenceConfig,
    PredictionExplanations,
    WalkAttributionConfig,
)
from kumo.engine.explain import _prediction as lifecycle
from kumo.engine.trainer._scoring import ScoringDefaults
from kumo.engine.trainer.trainer import PredictionResult, Trainer

PREDICTION_ID = 'a' * 64
SELECTION = object()
OPTIONS = PredictionExplanationOptions(cohort_rows=12, sample_rows=5)
WALKS = WalkAttributionConfig()


def _replayed(output_dir):
    """Write the replay producers' outputs, as the collector would."""
    collector = f'{output_dir}/subgraph_collector/pred'
    save_json(EntityMappings(mappings={'first': ['7']},
                             orig_mappings={'first': ['current-user']}),
              f'{collector}/strategy_mappings.json')
    save_json(Subgraph(subgraph_store=SubgraphStore(
        root_id=7, task_type=TaskType.REGRESSION,
        nodes={7: SubgraphNode(7, 'users', 'current-user')}, edges={},
        tables={'users': [7]})), f'{collector}/subgraph_json/7.json')
    return PredictionExplanationResult(
        ProducerOutcome('unsupported'), ProducerOutcome('complete'),
        PredictionExplanationCoverage(None, 1, 'checkpoint/step=0.ckpt'))


def _captured(**kwargs):
    """Write the original-pass outputs that a capture would leave."""
    capture = kwargs.get('original_capture')
    if capture is not None:
        root = Path(capture.root)
        (root / 'rows').mkdir(parents=True)
        (root / 'manifest.json').write_text(json.dumps(
            {'origin': 'original_forward',
             'scoring_graph': capture.scoring_graph}))
        (root / 'index.jsonl').write_text(
            json.dumps({'prediction_id': PREDICTION_ID}) + '\n')
        if capture.scoring_graph:
            (root / 'samples').mkdir()
            (root / 'samples' / f'{PREDICTION_ID}.json').write_text(
                json.dumps({'origin': 'original_forward'}))
    return SELECTION


@pytest.fixture
def scoring(tmp_path, monkeypatch):
    """A fitted CPU trainer whose scorer and replay producers are recorded."""
    trainer = Trainer(ModelPlan(), accelerator='cpu')
    trainer._training_result = SimpleNamespace(
        artifact_paths={}, manifest=None, scoring_defaults=ScoringDefaults())
    trainer._training_query = 'trained query'
    task = SimpleNamespace(type=TaskType.REGRESSION)
    model_dir = tmp_path / 'model'
    model_dir.mkdir()
    (model_dir / 'config.json').write_text('{}')
    monkeypatch.setattr(Trainer, 'scratch_dir', property(lambda self: tmp_path))
    monkeypatch.setattr('kumo_core.prediction_options.prediction_task_type',
                        lambda *args: task.type.value)
    monkeypatch.setattr('kumo_core.pquery.normalize_graph', lambda *args: None)
    monkeypatch.setattr(
        'kumo_core.pquery.parse_and_validate_query', lambda *args:
        SimpleNamespace(task_type=task.type.value,
                        query=SimpleNamespace(top_k=None)))
    monkeypatch.setattr(
        'kumo.engine.trainer.trainer._reject_pairwise_candidates',
        lambda *args: None)
    monkeypatch.setattr(
        'kumo.engine.trainer.trainer.build_generated_training_task_dataset',
        lambda **kwargs: object())
    materialize = Mock(return_value=object())
    monkeypatch.setattr('kumo_core.prediction.materialize_prediction_task',
                        materialize)
    monkeypatch.setattr('kumo.engine.trainer.trainer._stage_model_bundle',
                        lambda *args: model_dir)
    monkeypatch.setattr('kumo.engine.trainer.trainer.bundle_task_options',
                        lambda *args: {'lag_timesteps': 0})
    score = Mock(side_effect=_captured)
    monkeypatch.setattr('kumo_core.prediction.score_prediction', score)
    # The recorded scorer publishes no prediction files for evidence to copy.
    monkeypatch.setattr(PredictionResult, 'files', property(lambda self: ()))
    replay = Mock(side_effect=lambda **kwargs: _replayed(kwargs['output_dir']))
    monkeypatch.setattr(lifecycle, 'explain_prediction', replay)
    monkeypatch.setattr(
        lifecycle, 'prediction_model_support',
        lambda task_type, model: PredictionExplanationSupport(True, True))
    table = SimpleNamespace(query='prediction query', tt_id='table',
                            compiler_options=None, timestamps=(),
                            staging_dir=tmp_path, table_path=tmp_path,
                            row_count=1, required_stages=())
    snapshot = SimpleNamespace(graph_config={}, index_path=tmp_path, id='snap')

    def predict(trainer=trainer, **kwargs):
        return trainer.predict(table, snapshot=snapshot, **kwargs)

    return SimpleNamespace(trainer=trainer, predict=predict, score=score,
                           replay=replay, task=task, materialize=materialize)


def _capture(scoring):
    """The original-pass request handed to the scorer, if any."""
    scoring.score.assert_called_once()
    return scoring.score.call_args.kwargs.get('original_capture')


def _record(result):
    return json.loads(
        (Path(result.explanations.run_root) / 'xai' / 'manifest.json').read_text())


@pytest.mark.parametrize('explanations', [False, True, OPTIONS])
@pytest.mark.parametrize('config', [None, EvidenceConfig(walk_attribution=WALKS)])
def test_explanations_and_relevant_walks_table(scoring, explanations, config):
    kwargs = {} if config is None else {'relevant_walks': config,
                                        'batch_size': 1}
    result = scoring.predict(explanations=explanations, **kwargs)

    capture = _capture(scoring)
    if config is None:
        assert capture is None
        assert 'batch_size' not in scoring.score.call_args.kwargs
    else:
        assert capture == OriginalCapture(
            root=str(Path(result.explanations.run_root) / 'xai' / 'local'),
            scoring_graph=True, walk_attribution=WALKS.to_dict(),
            on_unsupported='raise')
        assert scoring.score.call_args.kwargs['batch_size'] == 1
    # The existing explanations run at most once, preserving explicit limits.
    if not explanations and config is None:
        scoring.replay.assert_not_called()
    else:
        scoring.replay.assert_called_once()
        options = scoring.replay.call_args.kwargs['options']
        assert options is (explanations if explanations is OPTIONS else None)
    record = _record(result)
    assert record['enabled'] is bool(explanations or config)
    assert record['original_capture'] == ('disabled' if config is None else
                                          'requested')
    assert result.explanations.local_availability.available is (
        config is not None)


def test_ordinary_prediction_does_no_capture_work(scoring):
    result = scoring.predict()

    assert 'original_capture' not in scoring.score.call_args.kwargs
    scoring.replay.assert_not_called()
    root = Path(result.explanations.run_root)
    assert not (root / 'xai' / 'local').exists()
    assert result.explanations.local_availability.reason == 'disabled'
    assert result.evidence.provenance == {
        'original_evidence_unavailable_reason': None}
    reopened = PredictionExplanations.load(root)
    assert reopened.local_availability == result.explanations.local_availability


@pytest.mark.parametrize('inputs,graph,replayed', [
    ({'local_sensitivity': True}, False, False),
    ({'relevant_walks': EvidenceConfig()}, True, True),
    ({'local_sensitivity': True, 'relevant_walks': EvidenceConfig()}, True,
     True),
    ({'relevant_walks': EvidenceConfig(scoring_graph=False)}, False, True),
])
def test_gradient_requests(scoring, inputs, graph, replayed):
    result = scoring.predict(batch_size=1, **inputs)

    # One capture computes the gradients, whichever inputs request them.
    capture = _capture(scoring)
    assert capture.scoring_graph is graph
    assert capture.walk_attribution is None
    assert scoring.replay.call_count == int(replayed)
    assert result.explanations.local_availability.available
    assert result.evidence.provenance['scoring_sha256']
    assert _record(result)['enabled'] is replayed


def test_standalone_gradients_default_to_one_seed_per_batch(scoring):
    scoring.predict(local_sensitivity=True)

    assert _capture(scoring).on_unsupported == 'raise'
    assert 'batch_size' not in scoring.score.call_args.kwargs


def test_original_and_replayed_graphs_keep_their_origins(scoring):
    result = scoring.predict(relevant_walks=EvidenceConfig(), batch_size=1)

    # The original scoring graph and the replay's resampled graphs are read
    # through separate accessors over separate directories.
    xai = result.explanations
    assert xai.scoring_sample(PREDICTION_ID) == {'origin': 'original_forward'}
    assert [item.artifact_id for item in xai.samples()] == ['7']
    assert xai.sample('7').subgraph_store.root_id == 7
    with pytest.raises(Exception):
        xai.scoring_sample('7')


def test_replay_failure_preserves_predictions_and_capture(scoring):
    scoring.replay.side_effect = RuntimeError('collector callback failed')
    result = scoring.predict(relevant_walks=EvidenceConfig(), batch_size=1)

    scoring.replay.assert_called_once()
    assert result.selection is SELECTION
    assert result.explanations.availability['samples'].reason == 'failed'
    assert result.explanations.local_availability.available
    reopened = PredictionExplanations.load(result.explanations.run_root)
    assert reopened.local_availability.available


@pytest.mark.parametrize('accelerator,inputs', [
    ('auto', {'batch_size': 1}),
    ('cpu', {'batch_size': 1, 'num_workers': 2}),
    ('cpu', {}),
    ('cpu', {'batch_size': 2}),
])
def test_unsupported_runtime_raises_before_work(scoring, accelerator, inputs):
    trainer = Trainer(ModelPlan(), accelerator=accelerator)
    trainer._training_result = scoring.trainer._training_result
    trainer._training_query = scoring.trainer._training_query
    with pytest.raises(ValueError, match='requires CPU, one scorer and an '
                       'explicit batch_size=1'):
        scoring.predict(trainer=trainer, relevant_walks=EvidenceConfig(),
                        **inputs)
    scoring.materialize.assert_not_called()
    scoring.score.assert_not_called()


def test_unsupported_runtime_is_recorded(scoring):
    config = EvidenceConfig(walk_attribution=WALKS, on_unsupported='record')
    result = scoring.predict(relevant_walks=config)

    assert _capture(scoring) is None
    scoring.replay.assert_called_once()
    assert result.evidence.provenance[
        'original_evidence_unavailable_reason'] == 'unsupported_runtime'
    assert result.explanations.local_availability.reason == 'unsupported'
    assert _record(result)['original_capture'] == 'unsupported'
    reopened = PredictionExplanations.load(result.explanations.run_root)
    assert reopened.local_availability.reason == 'unsupported'


@pytest.mark.parametrize('inputs', [
    {'batch_size': 2},
    {'batch_size': 1, 'num_workers': 2},
])
def test_standalone_gradients_require_supported_runtime(scoring, inputs):
    with pytest.raises(ValueError, match='one seed per batch'):
        scoring.predict(local_sensitivity=True, **inputs)
    scoring.score.assert_not_called()


@pytest.mark.parametrize('policy', ['raise', 'record'])
def test_unsupported_task(scoring, policy):
    scoring.task.type = TaskType.MULTICLASS_CLASSIFICATION
    config = EvidenceConfig(on_unsupported=policy)
    if policy == 'raise':
        with pytest.raises(ValueError, match='scalar regression or binary'):
            scoring.predict(relevant_walks=config, batch_size=1)
        scoring.materialize.assert_not_called()
        scoring.score.assert_not_called()
        return
    result = scoring.predict(relevant_walks=config, batch_size=1)
    assert _capture(scoring) is None
    assert result.evidence.provenance[
        'original_evidence_unavailable_reason'] == 'unsupported_task'
    assert result.explanations.local_availability.reason == 'unsupported'


@pytest.mark.parametrize('policy', ['raise', 'record'])
def test_binary_walks_without_gradient_support(scoring, policy):
    scoring.task.type = TaskType.BINARY_CLASSIFICATION
    config = EvidenceConfig(walk_attribution=WALKS, on_unsupported=policy)
    if policy == 'raise':
        with pytest.raises(ValueError, match="gradients require scalar MSE.*"
                           "on_unsupported='record'"):
            scoring.predict(relevant_walks=config, batch_size=1)
        scoring.materialize.assert_not_called()
        scoring.score.assert_not_called()
        return
    scoring.predict(relevant_walks=config, batch_size=1)
    capture = _capture(scoring)
    assert capture.on_unsupported == 'record'
    assert capture.walk_attribution == WALKS.to_dict()


def test_binary_standalone_gradients_are_unsupported(scoring):
    scoring.task.type = TaskType.BINARY_CLASSIFICATION
    with pytest.raises(ValueError, match='gradients require scalar MSE'):
        scoring.predict(local_sensitivity=True)
    scoring.score.assert_not_called()


def test_walks_without_retained_graph_rejected_before_scoring():
    with pytest.raises(ValueError, match='requires retained scoring graphs'):
        EvidenceConfig(scoring_graph=False, walk_attribution=WALKS)
    with pytest.raises(ValueError, match='requires retained scoring graphs'):
        OriginalCapture(root='local', scoring_graph=False,
                        walk_attribution=WALKS.to_dict())


@pytest.mark.parametrize('inputs,error,match', [
    ({'relevant_walks': object()}, TypeError, 'relevant_walks must be'),
    ({'relevant_walks': {'scoring_graph': True}}, TypeError,
     'relevant_walks must be'),
    ({'local_sensitivity': 1}, ValueError, 'local_sensitivity must be'),
    ({'batch_size': 0}, ValueError, 'batch_size must be a positive integer'),
    ({'batch_size': True}, ValueError, 'batch_size must be a positive integer'),
    ({'explanations': None}, ValueError, 'explanations must be a boolean'),
])
def test_inputs_validated_before_work(inputs, error, match):
    with pytest.raises(error, match=match):
        Trainer(ModelPlan(), accelerator='cpu').predict(**inputs)


def test_draft_interfaces_are_not_public():
    # Untyped calls: the draft arguments no longer exist on the signatures.
    with pytest.raises(TypeError, match='evidence'):
        cast(Any, Trainer(ModelPlan())).predict(evidence=EvidenceConfig())
    config = cast(Any, EvidenceConfig)
    with pytest.raises(TypeError):
        config(True)
    for field in ('replay', 'numerical_sensitivity'):
        with pytest.raises(TypeError, match=field):
            config(**{field: None})


def test_records_without_capture_state_reopen_as_unknown(tmp_path):
    # Status written before original capture existed has no capture state.
    (tmp_path / 'xai').mkdir()
    (tmp_path / 'xai' / 'manifest.json').write_text(json.dumps({
        'schema_version': 1, 'kind': 'prediction_explanations',
        'run_id': 'older-run', 'enabled': False, 'state': 'complete'}))

    reopened = PredictionExplanations.load(tmp_path)
    assert reopened.local_availability.reason == 'unknown'
    assert reopened.availability['cohorts'].reason == 'disabled'
