# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reads a public Hugging Face dataset anonymously, then trains and scores on
it. The write test also needs ``HF_TOKEN`` and ``KUMO_HF_LIVE_WRITE_REPO``,
a dataset repository (``org/name``) the token can write."""

import os
import re
import uuid

import pandas as pd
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
EXPECTED_ENTITIES = {1, 51, 101}


@pytest.fixture(scope='module')
def fitted(tmp_path_factory):
    root = tmp_path_factory.mktemp('hf-live')
    previous = get_scratch_dir()
    kumo.configure(scratch_dir=root / 'scratch')
    try:
        connector = kumo.HFConnector(root_dir=PARQUET, token=False)
        version = connector.source_backend.get_data_version(connector, 'train')
        assert re.fullmatch('[0-9a-f]{64}', version)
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
    frame = trainer.predict(snapshot=snapshot, entities=entities).frame
    winners = frame.loc[frame['PREDICTED'], 'ENTITY']
    assert len(winners) == len(EXPECTED_ENTITIES)
    assert set(winners) == EXPECTED_ENTITIES


@pytest.mark.skipif(not (os.environ.get('HF_TOKEN') and WRITE_REPO),
                    reason='set HF_TOKEN and KUMO_HF_LIVE_WRITE_REPO')
def test_predictions_land_as_one_commit(fitted):
    from huggingface_hub import HfApi

    trainer, snapshot, entities = fitted
    api = HfApi()
    branch = f'kumo-live-{uuid.uuid4().hex[:12]}'
    base = api.repo_info(WRITE_REPO, repo_type='dataset').sha
    assert base is not None
    # Separate branches keep simultaneous writes from racing on one head.
    api.create_branch(WRITE_REPO, branch=branch, revision=base,
                      repo_type='dataset')
    try:
        prediction = trainer.predict(
            snapshot=snapshot, entities=entities,
            output_config=kumo.PredictionOutputConfig(
                kumo.HFConnector(
                    root_dir=f'hf://datasets/{WRITE_REPO}@{branch}'),
                path='predictions/'))
        commits = api.list_repo_commits(WRITE_REPO, repo_type='dataset',
                                        revision=branch)
        assert commits[0].commit_id != base
        assert commits[1].commit_id == base
        revision = commits[0].commit_id
        parquet = [
            path for path in api.list_repo_files(
                WRITE_REPO, repo_type='dataset', revision=revision)
            if path.startswith('predictions/') and path.endswith('.parquet')
        ]
        assert parquet
        actual = pd.concat([
            pd.read_parquet(
                api.hf_hub_download(WRITE_REPO, path, repo_type='dataset',
                                    revision=revision)) for path in parquet
        ], ignore_index=True)
        expected = prediction.frame
        assert set(actual['ENTITY']) == EXPECTED_ENTITIES
        keys = ['ENTITY', 'CLASS']
        pd.testing.assert_frame_equal(
            actual.sort_values(keys).reset_index(drop=True),
            expected.sort_values(keys).reset_index(drop=True))
    finally:
        api.delete_branch(WRITE_REPO, branch=branch, repo_type='dataset')
