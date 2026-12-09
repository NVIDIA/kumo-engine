# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math


def test_fit_and_predict_without_tensorboard(tmp_path, monkeypatch,
                                             fit_tiny_graph):
    monkeypatch.setattr('kumo_core.train.trainer._tensorboard_usable',
                        lambda: False)

    with fit_tiny_graph(tmp_path) as (trainer, prediction_table, snapshot):
        result = trainer.result
        assert result.metrics
        assert all(math.isfinite(value) for value in result.metrics.values())
        history = result.metric_history
        assert history is not None
        trials = history['trial_progress']
        assert trials
        for trial in trials.values():
            assert set(trial['metrics']) == {'0'}

        prediction = trainer.predict(prediction_table, snapshot=snapshot)
        assert not prediction.frame.empty
        scratch = tmp_path / 'scratch'
        assert not any(path.is_dir()
                       for name in ('tensorboard', 'lightning_logs')
                       for path in scratch.rglob(name))
        assert not any(path.is_file()
                       for name in ('events.out.tfevents.*', 'metrics.csv')
                       for path in scratch.rglob(name))
