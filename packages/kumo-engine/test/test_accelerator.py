# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from kumoapi.model_plan import ModelPlan

from kumo.engine import FileConnector, Graph, PredictiveQuery, Table, Trainer
from kumo.engine._scratch import get_scratch_dir
from kumo.engine.trainer.trainer import UnsupportedAcceleratorError


@pytest.mark.parametrize('cpu_threads', [True, False, 0, -1, 1.5, '4'])
@pytest.mark.parametrize('entry', ['init', 'load', 'connector'])
def test_invalid_cpu_threads(cpu_threads, entry):
    with pytest.raises(ValueError, match='cpu_threads must be a positive'):
        if entry == 'init':
            Trainer(ModelPlan(), cpu_threads=cpu_threads)
        elif entry == 'load':
            Trainer.load('/missing-bundle', cpu_threads=cpu_threads)
        else:
            Trainer.load_from_connector(
                None, path='missing', cpu_threads=cpu_threads)


def test_cpu_threads_default_preserves_process():
    import torch

    before = torch.get_num_threads()
    trainer = Trainer(ModelPlan())
    assert trainer._cpu_threads is None
    assert torch.get_num_threads() == before


def test_mlflow_load_forwards_cpu_threads(tmp_path, monkeypatch):
    from kumo.engine import _deps
    from kumo.engine.integrations import mlflow
    from kumo.engine.trainer import trainer

    model = SimpleNamespace(
        flavors={'python_function': {'artifacts': {'bundle': {'path': 'bundle'}}}},
        metadata={})
    provider = SimpleNamespace(models=SimpleNamespace(
        Model=SimpleNamespace(load=lambda _: model)))
    monkeypatch.setattr(mlflow, 'import_provider', lambda *_: provider)
    monkeypatch.setattr(mlflow, 'resolve_target', lambda _: SimpleNamespace(
        scope=nullcontext, assets=None))
    monkeypatch.setattr(mlflow, '_download', lambda *_: str(tmp_path))
    monkeypatch.setattr(_deps, 'assets_through', lambda *_: nullcontext())
    monkeypatch.setattr(trainer, 'warn_if_other_bundle', lambda *_: None)
    monkeypatch.setattr('kumo.engine._scratch._root', tmp_path / 'scratch')
    load = Mock()
    monkeypatch.setattr(Trainer, 'load', load)

    assert mlflow.load_model('models:/example/1', cpu_threads=4) is load.return_value
    assert load.call_args.kwargs['cpu_threads'] == 4


@pytest.mark.parametrize('accelerator', ['cuda', 'tpu', '', None, 1])
def test_invalid_accelerator_fails_at_construction(accelerator):
    with pytest.raises(ValueError, match='accelerator must be one of'):
        Trainer(ModelPlan(), accelerator=accelerator)


@pytest.mark.parametrize('release, accelerator, fails',
                         [('14.7.1', 'mps', True), ('14.7.1', 'gpu', True),
                          ('14.7.1', 'auto', False), ('14.7.1', 'cpu', False),
                          ('15.0', 'mps', False), ('', 'gpu', False)])
def test_mps_needs_macos_15(monkeypatch, release, accelerator, fails):
    monkeypatch.setattr('platform.mac_ver', lambda: (release, ('', ) * 3, ''))
    if fails:
        with pytest.raises(UnsupportedAcceleratorError, match='macOS 15'):
            Trainer(ModelPlan(), accelerator=accelerator)
    else:
        trainer = Trainer(ModelPlan(), accelerator=accelerator)
        assert trainer._accelerator == accelerator


def test_accelerator_defaults_to_auto_and_is_instance_local(monkeypatch):
    monkeypatch.setenv('KUMO_ACCELERATOR', 'mps')
    automatic = Trainer(ModelPlan())
    cpu = Trainer(ModelPlan(), accelerator='cpu')
    assert automatic._accelerator == 'auto'
    assert cpu._accelerator == 'cpu'
    assert os.environ['KUMO_ACCELERATOR'] == 'mps'


@pytest.mark.parametrize('num_workers', [1, 2])
def test_cpu_fit_refit_reload_and_predict_override_environment(
        tmp_path, monkeypatch, num_workers):
    import torch
    from kumo_core.io.json import load_json
    from kumo_core.train.trainer import Trainer as CoreTrainer

    import kumo.engine as kumo

    devices = []
    original = CoreTrainer.create_pl_trainer
    previous_threads = torch.get_num_threads()

    def create_pl_trainer(self):
        original(self)
        devices.append(self.pl_trainer.strategy.root_device.type)
        assert self.cpu_threads == 2
        assert torch.get_num_threads() == 2

    monkeypatch.setattr(CoreTrainer, 'create_pl_trainer', create_pl_trainer)
    monkeypatch.setenv('KUMO_ACCELERATOR', 'mps')
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    previous = get_scratch_dir()
    kumo.configure(scratch_dir=tmp_path / 'scratch')
    try:
        data = tmp_path / 'data'
        data.mkdir()
        pd.DataFrame({
            'id': range(100),
            'label': [bool(i % 2) if i < 80 else None for i in range(100)],
            'value': [i / 100 for i in range(100)],
        }).to_parquet(data / 'users.parquet')
        users = Table.from_source_table(
            FileConnector(root_dir=str(data))['users'], primary_key='id')
        graph = Graph({'users': users})
        snapshot = graph.snapshot()
        query = PredictiveQuery(graph, 'PREDICT users.label FOR EACH users.id')
        plan = ModelPlan()
        plan.training_job.num_experiments = 1
        plan.training_job.refit_trainval = True
        plan.training_job.disable_explain = True
        plan.training_job.disable_compilation = True
        plan.optimization.max_epochs = 1
        plan.optimization.min_steps_per_epoch = 2
        plan.optimization.max_steps_per_epoch = 2
        plan.model_architecture.channels = [8]
        trainer = Trainer(plan, accelerator='cpu', cpu_threads=2)
        result = trainer.fit(query.generate_training_table(snapshot),
                             snapshot=snapshot)
        assert 'cpu_threads' not in load_json(
            result.artifact_paths['trainer_config'], dict)
        assert len(devices) >= 2
        fit_count = len(devices)
        assert Trainer.load(result.bundle_dir)._cpu_threads is None
        restored = Trainer.load(
            result.bundle_dir, accelerator='cpu', cpu_threads=2)
        prediction = restored.predict(
            query.generate_prediction_table(snapshot), snapshot=snapshot,
            binary_classification_threshold=0.5, num_workers=num_workers)
        assert len(prediction.frame) == 20
        assert len(prediction.files) >= num_workers
        if num_workers == 1:
            assert len(devices) > fit_count
        assert set(devices) == {'cpu'}
    finally:
        kumo.configure(scratch_dir=previous)
        torch.set_num_threads(previous_threads)
