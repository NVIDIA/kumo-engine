# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import math
from pathlib import Path

import pytest
from paired import Pair, analyze, paired_interval, validate_pair
from receipts import save

from io_utils import fsutil


def receipt(seconds: float) -> dict:
    return dict(status='completed', full_work=True, exact_checkpoint_reload=True,
                identities=dict(physical_sha256='input', initial_model_sha256='initial'),
                completed_work=dict(epochs=1, batches=10, optimizer_steps=20),
                timing_contract='initialization + fit + first prediction',
                primary_seconds=seconds, quality={'ndcg@2': .5})


def test_paired_interval() -> None:
    pairs = (Pair(1, 100, 80), Pair(2, 200, 180), Pair(3, 50, 40))
    result = paired_interval(pairs)
    assert result['geometric_candidate_baseline'] == pytest.approx((.8 * .9 * .8)**(1 / 3))
    # Independently calculated Student-t log-ratio interval (df=2).
    assert result['ratio_95_ci'] == pytest.approx([.7027113708, .9851552466])
    assert len(result['pairs']) == 3


@pytest.mark.parametrize('pairs', [
    (), (Pair(1, 1, 1),), (Pair(1, 1, 1), Pair(1, 1, 1)),
    (Pair(1, 1, 0), Pair(2, 1, 1)), (Pair(1, math.nan, 1), Pair(2, 1, 1)),
])
def test_invalid_timing(pairs: tuple[Pair, ...]) -> None:
    with pytest.raises(ValueError):
        paired_interval(pairs)


@pytest.mark.parametrize('field,value', [
    ('status', 'failed'), ('full_work', False), ('full_work', 'false'), ('exact_checkpoint_reload', False),
    ('quality', {}), ('primary_seconds', math.inf),
    ('identities', {'physical_sha256': 'other'}), ('completed_work', {'epochs': 1, 'batches': 9}),
])
def test_pair_evidence(field: str, value) -> None:
    before, after = receipt(100), receipt(80)
    after[field] = value
    with pytest.raises(ValueError):
        validate_pair(before, after)


def test_retains_failed_and_missing(tmp_path: Path) -> None:
    for name, elapsed in [('b1', 100), ('c1', 80), ('b2', 110), ('c2', 90), ('b3', 100)]:
        fs_path = tmp_path / name
        fsutil.makedirs(str(fs_path))
        save(fs_path / 'results.json', receipt(elapsed))
        save(fs_path / 'exit.json', dict(status='completed', returncode=0))
    failed = copy.deepcopy(receipt(80))
    failed['status'] = 'failed'
    fsutil.makedirs(str(tmp_path / 'c3'))
    save(tmp_path / 'c3/results.json', failed)
    save(tmp_path / 'c3/exit.json', dict(status='completed', returncode=1))
    plan = dict(pairs=[dict(pair=i, baseline=f'b{i}/results.json', candidate=f'c{i}/results.json')
                       for i in range(1, 5)])
    save(tmp_path / 'plan.json', plan)
    result = analyze(tmp_path / 'plan.json')
    assert result['planned_pairs'] == 4
    assert result['complete_pairs'] == 2
    assert result['complete_cohort'] is False
    assert len(result['attempts']) == 4
    assert result['attempts'][2]['receipts']['candidate']['status'] == 'failed'
    assert result['attempts'][2]['problems']
    assert len(result['attempts'][3]['problems']) == 2
    assert result['statistics']['geometric_candidate_baseline'] == pytest.approx(math.sqrt(.8 * 90 / 110))


def test_late_process_failure(tmp_path: Path) -> None:
    for variant in ('baseline', 'candidate'):
        fsutil.makedirs(str(tmp_path / variant))
        save(tmp_path / variant / 'results.json', receipt(100))
    save(tmp_path / 'baseline/exit.json', dict(status='completed', returncode=0))
    save(tmp_path / 'plan.json', dict(pairs=[dict(
        pair=1, baseline='baseline/results.json', candidate='candidate/results.json')]))
    missing = analyze(tmp_path / 'plan.json')
    assert missing['complete_pairs'] == 0
    assert 'missing process exit' in missing['attempts'][0]['problems'][0]
    save(tmp_path / 'candidate/exit.json', dict(status='timeout', returncode=-9))
    failed = analyze(tmp_path / 'plan.json')
    assert failed['complete_pairs'] == 0
    assert 'unsuccessful process exit' in failed['attempts'][0]['problems'][0]
