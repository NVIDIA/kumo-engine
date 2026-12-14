# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A failed attempt's run folder must not break best-trial selection."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from kumo_core.automl.auto_trainer import AutoTrainer
from kumo_core.io.json import save_json
from kumoapi.model_plan import ModelPlan


def _run(root: Path, name: str, val_result: str | None) -> None:
    run = root / name
    (run / 'checkpoint').mkdir(parents=True)
    (run / 'checkpoint' / 'last.ckpt').write_bytes(b'')
    save_json(ModelPlan(), str(run / 'model_plan.json'))
    if val_result is not None:
        (run / 'val_result.csv').write_text(val_result)


@pytest.mark.parametrize('as_uri', [True, False])
def test_get_best_trials_skips_attempt_without_val_result(tmp_path, as_uri):
    # The OOM attempt checkpointed in `fit` but died in `validate`.
    _run(tmp_path, 'version_0', None)
    _run(tmp_path, 'version_1', 'val_loss\n0.5\n')
    trainer = SimpleNamespace(
        log_dir=tmp_path.as_uri() if as_uri else str(tmp_path),
        val_tune_metric='val_loss',
        tune_metric='loss',
    )

    best = AutoTrainer.get_best_trials(trainer, k=1)

    assert [trial.name for trial in best] == ['version_1']
