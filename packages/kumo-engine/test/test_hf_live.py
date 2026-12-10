# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reads a public Hugging Face dataset anonymously, then trains and scores on
it. The write test also needs ``HF_TOKEN`` and ``KUMO_HF_LIVE_WRITE_REPO``,
a dataset repository (``org/name``) the token can write."""

import os
import re
import uuid

import pytest
from kumoapi.model_plan import ModelPlan

import kumo.engine as kumo
from kumo.engine._scratch import get_scratch_dir

if os.environ.get('KUMO_HF_LIVE') != '1':
    pytest.skip(
        'LIVE TIER NOT RUN: set KUMO_HF_LIVE=1 with network access to '
        'huggingface.co.', allow_module_level=True)

IRIS = 'hf://datasets/scikit-learn/iris'
PARQUET = f'{IRIS}@refs/convert/parquet/default'
WRITE_REPO = os.environ.get('KUMO_HF_LIVE_WRITE_REPO')


@pytest.fixture(scope='module')
def fitted(tmp_path_factory):
    root = tmp_path_factory.mktemp('hf-live')
    previous = get_scratch_dir()
    kumo.configure(scratch_dir=root / 'scratch')
    try:
        connector = kumo.HFConnector(root_dir=PARQUET, token=False)
        version = connector.source_backend.get_data_version(connector, 'train')
        assert re.fullmatch('[0-9a-f]{40}', version)
        iris = kumo.Table.from_source_table(connector['train'],
                                            primary_key='Id')
        graph = kumo.Graph(tables={'iris': iris}, edges=[])
        snapshot = graph.snapshot()
        assert graph.snapshot().id == snapshot.id
        query = kumo.PredictiveQuery(graph,
                                     'PREDICT iris.Species FOR EACH iris.Id')
        plan = ModelPlan()
        plan.training_job.num_experiments = 1
        plan.training_job.disable_explain = True
        plan.optimization.max_epochs = 1
        plan.optimization.max_steps_per_epoch = 2
        trainer = kumo.Trainer(plan, accelerator='cpu')
        trainer.fit(query.generate_training_table(snapshot), snapshot=snapshot)
        (root / 'entities').mkdir()
        (root / 'entities' / 'ids.csv').write_text('ENTITY1\n1\n51\n101\n')
        entities = kumo.FileConnector(root_dir=str(root / 'entities'))['ids']
        yield trainer, snapshot, entities
    finally:
        kumo.configure(scratch_dir=previous)


def test_a_public_dataset_trains_and_scores(fitted):
    trainer, snapshot, entities = fitted
    prediction = trainer.predict(snapshot=snapshot, entities=entities)
    assert set(prediction.frame['ENTITY']) == {1, 51, 101}


def test_a_csv_file_reads_at_its_commit():
    connector = kumo.HFConnector(root_dir=IRIS, token=False)
    assert re.fullmatch(
        '[0-9a-f]{40}',
        connector.source_backend.get_data_version(connector, 'Iris.csv'))
    table = kumo.Table.from_source_table(connector['Iris.csv'],
                                         primary_key='Id')
    assert 'Species' in {column.name for column in table.definition.cols}


@pytest.mark.skipif(not (os.environ.get('HF_TOKEN') and WRITE_REPO),
                    reason='set HF_TOKEN and KUMO_HF_LIVE_WRITE_REPO')
def test_predictions_land_as_one_commit(fitted):
    from huggingface_hub import HfApi

    trainer, snapshot, entities = fitted
    api = HfApi()
    prefix = f'kumo-live-{uuid.uuid4().hex[:12]}'
    commits = len(api.list_repo_commits(WRITE_REPO, repo_type='dataset'))
    try:
        trainer.predict(
            snapshot=snapshot, entities=entities,
            output_config=kumo.PredictionOutputConfig(
                kumo.HFConnector(root_dir=f'hf://datasets/{WRITE_REPO}'),
                path=f'{prefix}/predictions'))
        assert len(api.list_repo_commits(WRITE_REPO,
                                         repo_type='dataset')) == commits + 1
        assert any(
            path.startswith(f'{prefix}/')
            for path in api.list_repo_files(WRITE_REPO, repo_type='dataset'))
    finally:
        if any(
                path.startswith(f'{prefix}/') for path in api.list_repo_files(
                    WRITE_REPO, repo_type='dataset')):
            api.delete_folder(prefix, repo_id=WRITE_REPO, repo_type='dataset')
