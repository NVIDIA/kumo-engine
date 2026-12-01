# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import json
import os.path as osp
import pathlib
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from kumo_core.train import output
from kumo_core.train.output import EvalFrames, EvalOutput
from kumo_core.types import TaskType
from kumoapi.train import TrainingStage


def test_save_eval_output(tmp_path: pathlib.Path):
    temp_path = tmp_path.resolve().as_posix()
    original = EvalOutput(
        metrics={'a': 1, 'b': 2},
        df=pd.DataFrame(
            {
                'ID': [1, 2],
                'TIMESTAMP': [
                    pd.Timestamp('2026-07-21'),
                    pd.Timestamp('2026-07-22'),
                ],
                'CLASS': [1, 'two'],
            }
        ),
        embedding=pd.DataFrame({'ID': [1], 'EMB': [2]}),
    )

    original.save(temp_path, TrainingStage.VAL)
    loaded = EvalOutput.load(osp.join(temp_path, 'val_output.pt'))

    assert original.metrics == loaded.metrics
    assert isinstance(loaded.df, pa.Table)
    assert loaded.df['CLASS'].to_pylist() == ['1', 'two']
    assert original.df.equals(loaded.df)
    assert original.embedding.equals(loaded.embedding)


def _spooled(frame: pd.DataFrame, chunk_rows: int) -> EvalFrames:
    frames = EvalFrames()
    for start in range(0, len(frame), chunk_rows):
        frames.append(output._as_arrow(frame.iloc[start : start + chunk_rows]))
    return frames


def test_numeric_and_string_class_chunks_save_as_strings(tmp_path: pathlib.Path):
    frame = pd.DataFrame({'CLASS': [1, 2, 'three', 'four']})
    frames = _spooled(frame.iloc[:2].astype({'CLASS': int}), 2)
    frames.append(output._as_arrow(frame.iloc[2:]))
    EvalOutput({}, frames=frames).save_df(str(tmp_path), TrainingStage.TEST)

    saved = pd.read_parquet(tmp_path / 'test_df.parquet')
    assert saved['CLASS'].tolist() == ['1', '2', 'three', 'four']


def test_iterator_keeps_spool_alive():
    frames = _spooled(pd.DataFrame({'SCORE': [1.0, 2.0]}), 1)
    it = iter(frames)
    del frames
    gc.collect()

    assert pa.concat_tables(list(it))['SCORE'].to_pylist() == [1.0, 2.0]


def test_materialized_table_does_not_mutate_stored_frames(
    tmp_path: pathlib.Path,
) -> None:
    """Arrow transformations leave the stored evaluation rows unchanged."""
    out = EvalOutput({}, frames=_spooled(pd.DataFrame({'SCORE': [1.0, 2.0]}), 1))
    changed = out.df.set_column(0, 'SCORE', pa.array([3.0, 4.0]))
    out.save_df(str(tmp_path), TrainingStage.TEST)

    assert changed['SCORE'].to_pylist() == [3.0, 4.0]
    assert pq.read_table(tmp_path / 'test_df.parquet')['SCORE'].to_pylist() == [
        1.0,
        2.0,
    ]
    meta = json.loads((tmp_path / 'test_df_meta.json').read_text())
    assert meta == {'total_rows': 2, 'saved_rows': 2, 'truncated': False}


def test_holdout_keeps_leading_rows_that_fit(tmp_path: pathlib.Path):
    sizes = np.repeat([200, 100, 1], 1000)
    frame = pd.DataFrame({'ENTITY': ['x' * int(k) for k in sizes]})
    cap = pa.Table.from_pandas(frame, preserve_index=True).nbytes // 4

    EvalOutput({}, frames=_spooled(frame, 256)).save_df(
        str(tmp_path), TrainingStage.TEST, max_size=cap
    )

    saved = pd.read_parquet(tmp_path / 'test_df.parquet')
    pd.testing.assert_frame_equal(saved, frame.head(len(saved)))
    assert pa.Table.from_pandas(saved, preserve_index=True).nbytes <= cap
    meta = json.loads((tmp_path / 'test_df_meta.json').read_text())
    assert meta == {'total_rows': 3000, 'saved_rows': len(saved), 'truncated': True}


def _save_peak(tmp_path: pathlib.Path, num_chunks: int) -> int:
    chunk = pd.DataFrame(
        {
            'ENTITY': [f'cust_{i}' for i in range(20_000)],
            'SCORE': np.random.rand(20_000),
        }
    )
    frames = EvalFrames()
    for _ in range(num_chunks):
        frames.append(output._as_arrow(chunk))
    default_pool = pa.default_memory_pool()
    pool = pa.proxy_memory_pool(default_pool)
    pa.set_memory_pool(pool)
    tracemalloc.start()
    try:
        out = EvalOutput({}, frames=frames)
        out.save(str(tmp_path), TrainingStage.TEST)
        out.save_df(str(tmp_path), TrainingStage.TEST)
        return tracemalloc.get_traced_memory()[1] + pool.max_memory()
    finally:
        tracemalloc.stop()
        pa.set_memory_pool(default_pool)


def test_save_memory_does_not_grow_with_rows(tmp_path: pathlib.Path, monkeypatch):
    monkeypatch.setattr(output, '_ROW_GROUP_ROWS', 50_000)
    small = _save_peak(tmp_path / 'small', num_chunks=4)
    large = _save_peak(tmp_path / 'large', num_chunks=40)

    assert large < 1.5 * small


def test_regression_stats_match_whole_frame(tmp_path: pathlib.Path):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            'ENTITY': np.arange(30_000),
            'TARGET': rng.normal(size=30_000),
            'TARGET_PRED': rng.normal(size=30_000),
        }
    )
    distribution = {
        'target_mean': 0.0,
        'histogram': {
            'bins': [-1.0, 0.0, 1.0],
            'counts': [10, 10],
            'bin_width': 1.0,
            'num_bins': 2,
        },
    }
    stage_stats = SimpleNamespace(target_distribution=distribution)
    task = SimpleNamespace(
        task_type=TaskType.REGRESSION,
        get_train_table_stats=lambda after_split: SimpleNamespace(
            get_stage_table_stats=lambda stage: stage_stats
        ),
    )
    saved = {}
    for name, out in [
        ('whole', EvalOutput({}, df=frame)),
        ('chunked', EvalOutput({}, frames=_spooled(frame, 4_096))),
    ]:
        root = tmp_path / name
        np.random.seed(0)
        out.save_all(str(root), TrainingStage.TEST, task)
        saved[name] = root

    whole_stats = json.loads(
        (saved['whole'] / 'test_prediction_histogram_and_stats.json').read_text()
    )
    chunked_stats = json.loads(
        (saved['chunked'] / 'test_prediction_histogram_and_stats.json').read_text()
    )
    assert whole_stats['label'] == chunked_stats['label']
    assert whole_stats['prediction'].pop('histogram') == (
        chunked_stats['prediction'].pop('histogram')
    )
    assert whole_stats['prediction'] == pytest.approx(chunked_stats['prediction'])
    for path in [
        'test_target_prediction_heatmap/sampled_df.parquet',
        'test_df.parquet',
    ]:
        assert (saved['whole'] / path).read_bytes() == (
            saved['chunked'] / path
        ).read_bytes()


def test_zero_row_holdout_keeps_readable_schema(tmp_path: pathlib.Path):
    frame = pd.DataFrame({'ENTITY': ['large row'], 'SCORE': [1.0]})
    EvalOutput({}, frame).save_df(str(tmp_path), TrainingStage.TEST, max_size=1)

    saved = pd.read_parquet(tmp_path / 'test_df.parquet')
    assert saved.empty
    assert list(saved.dtypes) == [object, np.float64]
    meta = json.loads((tmp_path / 'test_df_meta.json').read_text())
    assert meta['saved_rows'] == 0
    assert meta['truncated']


def test_empty_frames_sample_and_heatmap_keep_schema(tmp_path: pathlib.Path):
    frame = pd.DataFrame(
        {
            'TARGET': pd.Series([], dtype=float),
            'TARGET_PRED': pd.Series([], dtype=float),
        }
    )
    assert EvalFrames.of(output._as_arrow(frame)).sample(0).schema == (
        pa.Table.from_pandas(frame, preserve_index=True).schema
    )

    stage_stats = SimpleNamespace(
        target_distribution={
            'target_mean': 0.0,
            'histogram': {
                'bins': [0.0, 1.0],
                'counts': [1],
                'bin_width': 1.0,
                'num_bins': 1,
            },
        }
    )
    task = SimpleNamespace(
        task_type=TaskType.REGRESSION,
        get_train_table_stats=lambda after_split: SimpleNamespace(
            get_stage_table_stats=lambda stage: stage_stats
        ),
    )
    EvalOutput({}, frame).save_prediction_heatmap(
        str(tmp_path), TrainingStage.TEST, task
    )

    sampled = pd.read_parquet(
        tmp_path / 'test_target_prediction_heatmap' / 'sampled_df.parquet'
    )
    assert sampled.empty
    assert list(sampled.columns) == ['TARGET', 'TARGET_PRED']


@pytest.mark.parametrize('spool', [False, True])
def test_arrow_rows_stay_arrow_through_save_load(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    spool: bool,
) -> None:
    """Nested and nullable Arrow types survive all evaluation operations."""
    table = pa.table(
        {
            'ENTITY': pa.array([2**63 + 1, None, 2**63 + 3], type=pa.uint64()),
            'TARGET': [1.0, 2.0, 3.0],
            'TARGET_PRED': [1.5, 2.5, 3.5],
            'LABELS': pa.array([[1, 2], None, []], type=pa.list_(pa.int64())),
        }
    )
    frames = EvalFrames(spool=spool)
    frames.append(table.slice(0, 1))
    frames.append(table.slice(1))
    out = EvalOutput({'test_loss': 0.25}, frames=frames, embedding=table)

    def reject_pandas(*args: object, **kwargs: object) -> None:
        raise AssertionError('Evaluation must not convert to pandas')

    monkeypatch.setattr(pd, 'read_pickle', reject_pandas)
    monkeypatch.setattr(pd, 'read_parquet', reject_pandas)
    monkeypatch.setattr(pd.DataFrame, 'to_parquet', reject_pandas)
    assert all(isinstance(chunk, pa.Table) for chunk in frames)
    assert frames.column('ENTITY').equals(table['ENTITY'])
    assert out.df.equals(table)
    np.random.seed(0)
    sampled = frames.sample(2)
    np.random.seed(0)
    assert sampled.equals(table.take(np.random.choice(3, size=2, replace=False)))
    out.save(str(tmp_path), TrainingStage.TEST)
    out.save_df(str(tmp_path), TrainingStage.TEST)
    loaded = EvalOutput.load(str(tmp_path / 'test_output.pt'))

    assert loaded.metrics == out.metrics
    assert loaded.df.equals(table)
    assert loaded.embedding.equals(table)
    assert pq.read_table(tmp_path / 'test_df.parquet').equals(table)


def test_arrow_byte_cap_handles_variable_width_rows(tmp_path: pathlib.Path) -> None:
    """A large first string must not pass a cap based on average row size."""
    table = pa.table({'ENTITY': ['x' * 1000, 'a', 'b']})
    out = EvalOutput({}, table)
    out.save_df(str(tmp_path), TrainingStage.TEST, max_size=100)

    assert pq.read_table(tmp_path / 'test_df.parquet').num_rows == 0


def test_spooled_arrow_buffers_outlive_frames() -> None:
    """Mapped Arrow buffers remain valid after the spool owner is released."""
    frames = EvalFrames()
    frames.append(pa.table({'SCORE': [1.0, 2.0]}))
    table = frames.to_table()
    column = frames.column('SCORE')
    del frames
    gc.collect()

    assert table['SCORE'].to_pylist() == [1.0, 2.0]
    assert column.to_pylist() == [1.0, 2.0]


def test_arrow_heatmap_counts_cells_without_mutation() -> None:
    """Heatmap cells count paired bins and leave source predictions intact."""
    table = pa.table(
        {
            'TARGET': [-0.2, -0.1, 1.2, 2.0],
            'TARGET_PRED': [0.1, 0.2, 1.8, 2.0],
        }
    )

    heatmap = EvalOutput._generate_prediction_heatmap(
        table, 'TARGET', 'TARGET_PRED', 1.0, ''
    )

    assert dict(zip(heatmap.cells, heatmap.counts)) == {
        (-1.0, 0.0): 2,
        (1.0, 1.0): 1,
        (2.0, 2.0): 1,
    }
    assert heatmap.label_bin_start == -1.0
    assert heatmap.label_bin_end == 3.0
    assert table['TARGET'].to_pylist() == [-0.2, -0.1, 1.2, 2.0]


def test_arrow_histogram_statistics_ignore_nulls() -> None:
    """Arrow aggregates preserve numerical statistics for nullable scores."""
    label = output.TargetHistogramAndStats(
        histogram=output.TargetHistogram(
            bins=[0.0, 1.0, 2.0, 3.0, 4.0],
            counts=[1, 1, 1, 1],
            bin_width=1.0,
            num_bins=4,
        )
    )
    predictions = pa.chunked_array([[0.0, None, 1.0], [2.0, 3.0, 4.0]])

    stats = EvalOutput._generate_prediction_histogram_and_stats(
        label, predictions
    ).prediction

    assert stats.target_mean == 2.0
    assert stats.target_min == 0.0
    assert stats.target_max == 4.0
    assert stats.target_percentile_25 == 1.0
    assert stats.target_median == 2.0
    assert stats.target_percentile_75 == 3.0
    assert stats.histogram.counts == [1, 1, 1, 2]
