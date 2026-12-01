# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import torch
from kumo_core.encoders.target import MultiCategoricalTargetEncoder
from kumo_core.encoders.tensor_mapper import MultiCategoricalTensorMapper
from kumo_core.io import filesystem as fsutil
from kumo_core.train.base_module import BaseLightningModule
from kumo_core.train.base_node_module import BaseNodeLightningModule
from kumo_core.train.loss import loss_resolver
from kumo_core.train.trainer import (
    create_multilabel_classification_prediction_output,
)
from kumo_core.types import TaskType
from kumoapi.train import TrainingStage
from pytorch_lightning.trainer.states import TrainerFn


@pytest.mark.parametrize('task_type', [
    TaskType.BINARY_CLASSIFICATION,
])
def test_binary_logits_to_predictions(task_type):
    loss = loss_resolver(task_type)
    logits = torch.tensor([[-1.0], [0.0], [1.0]])

    assert loss.to_prediction(logits).tolist() == [False, False, True]
    prob = loss.to_probability(logits)
    assert prob is not None
    assert torch.allclose(
        prob,
        torch.tensor([[0.7311, 0.2689], [0.5, 0.5], [0.2689, 0.7311]]),
        atol=1e-4,
    )


def test_multiclass_classification_logits_to_predictions():
    loss = loss_resolver(TaskType.MULTICLASS_CLASSIFICATION)
    logits = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])

    assert loss.to_prediction(logits).tolist() == [1, 0]
    prob = loss.to_probability(logits)
    assert prob is not None
    assert torch.allclose(
        prob,
        torch.tensor([[0.1192, 0.8808], [0.8808, 0.1192]]),
        atol=1e-4,
    )


def test_multilabel_classification_logits_to_predictions():
    loss = loss_resolver(TaskType.MULTILABEL_CLASSIFICATION)
    logits = torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, -1.0]])

    assert loss.to_prediction(logits).tolist() == [[1, 0, 1], [1, 0, 0]]
    prob = loss.to_probability(logits)
    assert prob is not None
    assert torch.allclose(
        prob,
        torch.tensor([[0.7311, 0.5, 0.7311], [0.7311, 0.5, 0.2689]]),
        atol=1e-4,
    )


@pytest.mark.parametrize('task_type', [TaskType.REGRESSION])
def test_logits_to_predictions_passthrough(task_type):
    loss = loss_resolver(TaskType.REGRESSION)
    inputs = torch.randn(5, 1)

    assert torch.allclose(loss.to_prediction(inputs), inputs)
    assert loss.to_probability(inputs) is None


def test_calibration_uses_registered_filesystem_for_adls_checkpoint(
        monkeypatch):
    monkeypatch.setattr(BaseNodeLightningModule, '__abstractmethods__', set())
    module = BaseNodeLightningModule(TaskType.BINARY_CLASSIFICATION)
    module.setup(TrainerFn.TESTING)
    calibrator = torch.nn.Identity()
    calibrator.is_supported = True
    calibrator.is_fitted = False
    calibrator.fit = Mock()
    calibrator.reliability_diagram = Mock()
    module.calibrator = calibrator
    checkpoint_path = ('fsutil://abfss://data@account.dfs.core.windows.net/'
                       'jobs/version_0/checkpoints/best.ckpt')
    module._trainer = SimpleNamespace(
        ckpt_path=checkpoint_path,
        state=SimpleNamespace(fn=None),
    )
    source = BytesIO()
    torch.save({'state_dict': {}, 'optimizer_states': ['preserved']}, source)
    target = BytesIO()

    def open_file(path, mode):
        assert path == checkpoint_path
        return nullcontext(
            BytesIO(source.getvalue()) if mode == 'rb' else target)

    outputs = {
        'logits': torch.tensor([[-1.0], [1.0]]),
        'target': torch.tensor([[0.0], [1.0]]),
    }
    with (
            patch.object(BaseLightningModule, 'evaluation_epoch_end',
                         return_value=outputs),
            patch.object(fsutil, 'open_file', side_effect=open_file) as
            open_mock,
            patch.object(fsutil, 'makedirs') as makedirs_mock,
    ):
        module.evaluation_epoch_end(TrainingStage.TEST, [outputs])

    assert [call.args[1] for call in open_mock.call_args_list] == ['rb', 'wb']
    target.seek(0)
    assert torch.load(target,
                      weights_only=False)['optimizer_states'] == ['preserved']
    makedirs_mock.assert_called_once_with(
        'abfss://data@account.dfs.core.windows.net/jobs/version_0/calibration',
        exist_ok=True,
    )
    assert calibrator.reliability_diagram.call_args.args[-1] == (
        'abfss://data@account.dfs.core.windows.net/jobs/version_0/'
        'calibration/reliability_diagram_test.png')


def test_calibrated_metrics_update_in_evaluated_batch_sizes(monkeypatch):
    monkeypatch.setattr(BaseNodeLightningModule, '__abstractmethods__', set())
    module = BaseNodeLightningModule(TaskType.BINARY_CLASSIFICATION)
    module.setup(TrainerFn.TESTING)
    calibrator = torch.nn.Identity()
    calibrator.is_supported = True
    calibrator.is_fitted = True
    calibrator.reliability_diagram = Mock()
    module.calibrator = calibrator
    module._trainer = SimpleNamespace(
        ckpt_path='/jobs/version_0/checkpoints/best.ckpt',
        state=SimpleNamespace(fn=None),
    )
    monkeypatch.setattr(module, 'log_epoch', Mock())
    # Evaluation batches of size 3, as after a `handle_gpu_oom` retry halved
    # the batch size; the final batch is partial.
    logits = torch.linspace(-2.0, 2.0, 10).view(-1, 1)
    target = torch.tensor([0., 1.]).repeat(5).view(-1, 1)
    step_outputs = [{
        'logits': batch_logits,
        'target': batch_target,
    } for batch_logits, batch_target in zip(logits.split(3), target.split(3))]

    with (
            patch.object(fsutil, 'makedirs'),
            patch.object(module, 'update_metrics',
                         wraps=module.update_metrics) as update_mock,
    ):
        module.evaluation_epoch_end(TrainingStage.TEST, step_outputs)

    assert [call.args[1].size(0)
            for call in update_mock.call_args_list] == [3, 3, 3, 1]
    assert torch.equal(
        torch.cat([call.args[1] for call in update_mock.call_args_list]),
        logits)


_THRESHOLDED_METRICS = ['acc', 'precision', 'recall', 'f1']
# Every macro metric differs between a 0.5 and a 0.7 cutoff, and each label
# has a predicted and an actual positive at both.
_MULTILABEL_PROB = torch.tensor([[0.90, 0.80], [0.60, 0.55], [0.65, 0.30],
                                 [0.20, 0.75]])
_MULTILABEL_TARGET = torch.tensor([[1, 1], [0, 1], [1, 0], [0, 0]])


@pytest.mark.parametrize('threshold, expected', [
    (0.5, dict(acc=0.75, precision=2 / 3, recall=1.0, f1=0.8)),
    (0.7, dict(acc=0.625, precision=0.75, recall=0.5, f1=7 / 12)),
])
def test_multilabel_metrics_match_published_predictions(monkeypatch, threshold,
                                                        expected):
    monkeypatch.setattr(BaseNodeLightningModule, '__abstractmethods__', set())
    target_encoder = MultiCategoricalTargetEncoder(
        MultiCategoricalTensorMapper(category_counts=[['A', 1], ['B', 1]],
                                     sep='|'))
    # Multilabel `compute_metrics` requires `ap_macro`.
    module = BaseNodeLightningModule(
        TaskType.MULTILABEL_CLASSIFICATION, target_encoder=target_encoder,
        metrics=_THRESHOLDED_METRICS + ['ap_macro'],
        loss_kwargs=dict(threshold=threshold))
    module._trainer = SimpleNamespace(state=SimpleNamespace(fn=None))
    monkeypatch.setattr(module, 'log_epoch', Mock())
    module.setup(TrainerFn.TESTING)
    logits = torch.logit(_MULTILABEL_PROB)

    holdout = create_multilabel_classification_prediction_output(
        df=pd.DataFrame({'ID': range(len(logits))}),
        target_encoder=target_encoder, prob=module.loss.to_probability(logits),
        pred=module.loss.to_prediction(logits), target=_MULTILABEL_TARGET,
        top_k=logits.size(1))
    assert (holdout['PREDICTED'] == (holdout['SCORE'] > threshold)).all()
    per_label = []
    for _, rows in holdout.groupby('CLASS'):
        pred, label = rows['PREDICTED'], rows['LABEL']
        tp = (pred & label).sum()
        precision, recall = tp / pred.sum(), tp / label.sum()
        per_label.append(
            dict(acc=(pred == label).mean(), precision=precision, recall=recall,
                 f1=2 * precision * recall / (precision + recall)))
    from_holdout = {
        name: sum(m[name] for m in per_label) / len(per_label)
        for name in _THRESHOLDED_METRICS
    }
    assert from_holdout == pytest.approx(expected)

    module.update_metrics(TrainingStage.TEST, logits, _MULTILABEL_TARGET)
    published = module.compute_metrics(TrainingStage.TEST)
    assert {
        name: published[f'test_{name}'].item()
        for name in _THRESHOLDED_METRICS
    } == pytest.approx(from_holdout)


class _StubExplainer:
    requires_grad = False

    def explain_pre_step(self, **kwargs):
        pass

    def explain_post_step(self, **kwargs):
        pass

    def explain_end(self, **kwargs):
        pass


@pytest.mark.parametrize('fn, explainers, kept', [
    (TrainerFn.FITTING, [], 0),
    (TrainerFn.FITTING, [_StubExplainer()], 1),
    (TrainerFn.VALIDATING, [], 1),
])
def test_validation_keeps_step_outputs_unless_fitting_unexplained(
        monkeypatch, fn, explainers, kept):
    monkeypatch.setattr(BaseNodeLightningModule, '__abstractmethods__', set())
    module = BaseNodeLightningModule(TaskType.BINARY_CLASSIFICATION)
    module._trainer = SimpleNamespace(
        ckpt_path=None,
        sanity_checking=False,
        state=SimpleNamespace(fn=fn),
        datamodule=None,
    )
    module.explainers = explainers
    module.is_explaining = Mock(return_value=False)
    module.evaluation_step = Mock(return_value={
        'logits': torch.tensor([[1.0]]),
        'target': torch.tensor([[1.0]]),
    })

    module.validation_step(SimpleNamespace(), 0)
    assert len(module._validation_step_outputs) == kept

    with patch.object(BaseLightningModule, 'compute_metrics'):
        module.on_validation_epoch_end()
    assert bool(module.outputs) == bool(kept)
    assert ('pred' in module.outputs) == bool(kept)


@pytest.mark.parametrize('name, fn', [
    ('validation', TrainerFn.VALIDATING),
    ('test', TrainerFn.TESTING),
])
def test_evaluation_retry_discards_outputs_from_failed_attempt(
        monkeypatch, name, fn):
    monkeypatch.setattr(BaseNodeLightningModule, '__abstractmethods__', set())
    module = BaseNodeLightningModule(TaskType.BINARY_CLASSIFICATION)
    module.metric_store.init_metrics([], module)
    module._trainer = SimpleNamespace(
        ckpt_path=None, sanity_checking=False, num_val_batches=[2],
        num_test_batches=[2], state=SimpleNamespace(fn=fn))
    first = dict(pkey=torch.tensor([10]), logits=torch.tensor([[-1.0]]),
                 target=torch.tensor([[0.0]]))
    second = dict(pkey=torch.tensor([11]), logits=torch.tensor([[1.0]]),
                  target=torch.tensor([[1.0]]))
    module.evaluation_step = Mock(side_effect=[
        first, torch.cuda.OutOfMemoryError('simulated'), first, second,
    ])
    start = getattr(module, f'on_{name}_start')
    step = getattr(module, f'{name}_step')
    end = getattr(module, f'on_{name}_epoch_end')

    start()
    step(SimpleNamespace(), 0)
    with pytest.raises(torch.cuda.OutOfMemoryError, match='simulated'):
        step(SimpleNamespace(), 1)

    start()
    step(SimpleNamespace(), 0)
    step(SimpleNamespace(), 1)
    end()

    assert module.outputs['pkey'].tolist() == [10, 11]
    assert module.outputs['target'].flatten().tolist() == [0.0, 1.0]
    assert module.outputs['pred'].tolist() == [False, True]
