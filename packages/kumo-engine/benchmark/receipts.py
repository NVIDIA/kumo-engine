# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Artifact identity and full-output checks for isolated benchmark trials."""

import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

from io_utils import fsutil

if TYPE_CHECKING:
    import pandas as pd
    import torch


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with fsutil.get_binary_handle(str(path), 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            result.update(chunk)
    return result.hexdigest()


def read(path: Path) -> dict:
    value = json.loads(fsutil.read_text(str(path)))
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


def save(path: Path, value: dict) -> None:
    """Create an immutable receipt, preserving an earlier attempt on collision."""
    payload = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if not fsutil.write_text_if_absent(str(path), payload):
        raise FileExistsError(path)


def parquet_files(path: Path) -> list[str]:
    paths = []
    for child in fsutil.listdir(str(path)):
        if fsutil.isdir(child):
            paths.extend(parquet_files(Path(child)))
        elif child.endswith('.parquet'):
            paths.append(child)
    return sorted(paths)


def full_frame(path: Path, entity_column: str, population: int,
               top_k: int) -> tuple['pd.DataFrame', list[str]]:
    """Load every prediction chunk and validate the complete top-K population."""
    import numpy as np
    import pandas as pd

    if population <= 0 or top_k <= 0:
        raise ValueError('Population and top-K must be positive')
    chunks = parquet_files(path / 'predictions.parquet')
    if not chunks:
        raise ValueError('No prediction chunks')
    parts = []
    for chunk in chunks:
        with fsutil.get_binary_handle(chunk, 'rb') as stream:
            parts.append(pd.read_parquet(stream))
    frame = pd.concat(parts, ignore_index=True, copy=False)
    if entity_column != 'ENTITY':
        if 'ENTITY' in frame:
            raise ValueError('Ambiguous entity columns')
        frame = frame.rename(columns={entity_column: 'ENTITY'})
    if not {'ENTITY', 'CLASS', 'SCORE'}.issubset(frame.columns):
        raise ValueError('Missing prediction columns')
    if (len(frame) != population * top_k or frame['ENTITY'].nunique() != population
            or frame[['ENTITY', 'CLASS']].isna().any().any()
            or frame.duplicated(['ENTITY', 'CLASS']).any()
            or not (frame.groupby('ENTITY').size() == top_k).all()
            or not np.isfinite(frame['SCORE'].to_numpy(dtype=float)).all()):
        raise ValueError('Incomplete or invalid full-population prediction')
    return frame, chunks


def check_reload(predictions: 'pd.DataFrame', restored: 'pd.DataFrame') -> None:
    """Compare all columns exactly, allowing only a change in row order."""
    if not predictions.columns.identical(restored.columns):
        raise AssertionError('Exact reload column metadata differs')
    if predictions.shape != restored.shape:
        raise AssertionError('Exact reload frame shape differs')
    if not predictions.dtypes.equals(restored.dtypes):
        raise AssertionError('Exact reload column dtypes differ')
    keys = ['ENTITY', 'CLASS']
    if not set(keys).issubset(predictions.columns):
        raise AssertionError('Exact reload requires ENTITY/CLASS keys')
    if predictions.duplicated(keys).any() or restored.duplicated(keys).any():
        raise AssertionError('Exact reload cannot align duplicate ENTITY/CLASS keys')
    left = predictions.sort_values(keys).reset_index(drop=True)
    right = restored.sort_values(keys).reset_index(drop=True)
    for name in left.columns:
        if not left[name].equals(right[name]):
            raise AssertionError(f'Exact reload values differ in column {name}')


def parameter_hash(model: 'torch.nn.Module') -> str:
    """Hash initialized state, including tensor shape/dtype and encoder tables."""
    import pandas as pd
    import torch

    def encode(value) -> bytes:
        if isinstance(value, torch.nn.parameter.UninitializedParameter):
            raise ValueError('Model contains uninitialized parameters')
        if isinstance(value, torch.Tensor):
            header = str((value.dtype, tuple(value.shape))).encode()
            payload = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            return b'tensor:' + header + b':' + payload
        if isinstance(value, dict):
            return b'dict:' + b''.join(encode(key) + encode(value[key])
                                       for key in sorted(value, key=str))
        if isinstance(value, pd.DataFrame):
            header = str((value.shape, list(value.columns), list(value.dtypes),
                          value.index.names)).encode()
            return b'dataframe:' + header + pd.util.hash_pandas_object(value, index=True).values.tobytes()
        if isinstance(value, (tuple, list)):
            return b'sequence:' + b''.join(encode(item) for item in value)
        if value is None or isinstance(value, (str, int, float, bool)):
            return json.dumps(value, allow_nan=False).encode() + b'\0'
        raise TypeError(f'Unsupported model extra state: {type(value)}')

    return hashlib.sha256(encode(model.state_dict())).hexdigest()


def ranking_quality(frame: 'pd.DataFrame', truth_path: str,
                    top_k: int = 100) -> dict:
    """Macro Recall/NDCG over nonempty truth; ties use string item order."""
    import numpy as np
    import pandas as pd

    if top_k <= 0:
        raise ValueError('Top-K must be positive')
    with fsutil.get_binary_handle(truth_path, 'rb') as stream:
        truth = pd.read_parquet(stream, columns=['ENTITY', 'ITEMS'])
    if not {'ENTITY', 'CLASS', 'SCORE'}.issubset(frame.columns) or frame.empty:
        raise ValueError('Missing ranked predictions')
    truth_entities = truth['ENTITY'].astype(str)
    if truth_entities.duplicated().any() or truth['ENTITY'].isna().any():
        raise ValueError('Invalid truth entity population')
    columns = {}
    for name in ('ENTITY', 'CLASS'):
        if frame[name].isna().any():
            raise ValueError('Null prediction entity or class')
        kind = pd.api.types.infer_dtype(frame[name], skipna=False)
        reuse = kind == 'string' or (name == 'CLASS' and kind == 'integer')
        columns[name] = frame[name] if reuse else frame[name].astype(str)
    columns['SCORE'] = frame['SCORE']
    ranked = pd.DataFrame(columns, copy=False)
    if (ranked.duplicated(['ENTITY', 'CLASS']).any()
            or not np.isfinite(ranked['SCORE'].to_numpy(dtype=float)).all()
            or set(ranked['ENTITY']) != set(truth_entities)
            or not (ranked.groupby('ENTITY').size() == top_k).all()):
        raise ValueError('Invalid ranking or prediction population')
    positive = truth_entities.loc[truth['ITEMS'].map(len) > 0]
    ranked = ranked.loc[ranked['ENTITY'].isin(positive)].copy()
    # Allocate string item IDs only for the nonempty-truth metric population.
    ranked['CLASS'] = ranked['CLASS'].astype(str)
    ranked = ranked.sort_values(
        ['ENTITY', 'SCORE', 'CLASS'], ascending=[True, False, True])
    groups = ranked.groupby('ENTITY')['CLASS'].apply(list)
    recalls, ndcgs = [], []
    for entity, items in zip(truth_entities, truth['ITEMS']):
        relevant = {str(item) for item in items}
        if not relevant:
            continue
        hits = [int(item in relevant) for item in groups[entity]]
        recalls.append(sum(hits) / len(relevant))
        ideal = sum(1 / math.log2(rank + 2)
                    for rank in range(min(top_k, len(relevant))))
        ndcgs.append(sum(hit / math.log2(rank + 2)
                         for rank, hit in enumerate(hits)) / ideal)
    if not recalls:
        raise ValueError('No positive-truth population')
    return dict(values={f'recall@{top_k}': sum(recalls) / len(recalls),
                        f'ndcg@{top_k}': sum(ndcgs) / len(ndcgs)},
                population_rows=len(truth), positive_truth_rows=len(recalls),
                tie_break='SCORE descending, CLASS string ascending',
                macro_denominator='all nonempty-truth entities')
