# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from pathlib import Path

import pandas as pd
import pytest
import torch
from receipts import (
    check_reload,
    digest,
    full_frame,
    parameter_hash,
    ranking_quality,
    read,
    save,
)

from io_utils import fsutil


def predictions() -> pd.DataFrame:
    return pd.DataFrame(dict(ENTITY=['a', 'a', 'b', 'b'], CLASS=[1, 2, 2, 1],
                             SCORE=[.9, .8, .7, .6]))


def write_parquet(path: Path, frame: pd.DataFrame) -> None:
    with fsutil.get_binary_handle(str(path), 'wb') as stream:
        frame.to_parquet(stream, index=False)


def test_immutable_receipt(tmp_path: Path) -> None:
    path = tmp_path / 'receipt.json'
    save(path, {'status': 'failed'})
    before = digest(path)
    with pytest.raises(FileExistsError):
        save(path, {'status': 'completed'})
    assert read(path) == {'status': 'failed'}
    assert digest(path) == before


def test_reload_order_and_scores() -> None:
    frame = predictions()
    check_reload(frame, frame.iloc[::-1].reset_index(drop=True))
    changed = frame.copy()
    changed.loc[0, 'SCORE'] += 1e-12
    with pytest.raises(AssertionError, match='SCORE'):
        check_reload(frame, changed)
    with pytest.raises(AssertionError, match='dtypes'):
        check_reload(frame, frame.astype({'CLASS': 'float64'}))
    with pytest.raises(AssertionError, match='duplicate'):
        check_reload(pd.concat([frame, frame]), pd.concat([frame, frame]))


def test_complete_prediction_chunks(tmp_path: Path) -> None:
    directory = tmp_path / 'predictions.parquet'
    fsutil.makedirs(str(directory))
    frame = predictions()
    write_parquet(directory / '1.parquet', frame.iloc[:2])
    write_parquet(directory / '2.parquet', frame.iloc[2:])
    loaded, paths = full_frame(tmp_path, 'ENTITY', population=2, top_k=2)
    check_reload(frame, loaded)
    assert len(paths) == 2
    with pytest.raises(ValueError, match='Incomplete'):
        full_frame(tmp_path, 'ENTITY', population=3, top_k=2)
    write_parquet(directory / '2.parquet', frame.iloc[:2])
    with pytest.raises(ValueError, match='Incomplete'):
        full_frame(tmp_path, 'ENTITY', population=2, top_k=2)


def test_quality_population_and_ties(tmp_path: Path) -> None:
    truth = pd.DataFrame(dict(ENTITY=['a', 'b'], ITEMS=[[2], []]))
    path = tmp_path / 'truth.parquet'
    write_parquet(path, truth)
    frame = predictions()
    frame.loc[:1, 'SCORE'] = .5
    quality = ranking_quality(frame, str(path), top_k=2)
    assert quality['population_rows'] == 2
    assert quality['positive_truth_rows'] == 1
    assert quality['values']['recall@2'] == 1
    assert quality['values']['ndcg@2'] == pytest.approx(1 / math.log2(3))
    with pytest.raises(ValueError, match='population'):
        ranking_quality(frame.iloc[:2], str(path), top_k=2)
    invalid = frame.copy()
    invalid.loc[0, 'CLASS'] = None
    with pytest.raises(ValueError, match='Null'):
        ranking_quality(invalid, str(path), top_k=2)


def test_initial_parameter_identity() -> None:
    model = torch.nn.Linear(3, 2)
    before = parameter_hash(model)
    assert parameter_hash(model) == before
    with torch.no_grad():
        model.weight[0, 0] += 1
    assert parameter_hash(model) != before
    with pytest.raises(ValueError, match='uninitialized'):
        parameter_hash(torch.nn.LazyLinear(2))
