# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check retained multicategorical features against native row indexing."""
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from kumo_core.encoders.tensor_frame_encoder import HeteroTensorFrameEncoder
from kumo_core.explain.record_removal import (
    RemovalError,
    _encode_tables,
    _induce_batch,
    owner_index,
    remove_occurrences,
)
from kumo_core.explain.removal_capture import RemovalCapture, reconstruct_batch
from torch_frame import TensorFrame, stype
from torch_frame.data import MultiNestedTensor
from torch_geometric.data import HeteroData


def _batch(nested_key):
    batch = HeteroData()
    cast(Any, batch).input_type = 'seed'
    for name, ids, hops in [
        ('task', [9], [1, 0, 0]),
        ('seed', [41, 41], [1, 0, 1]),
        ('visits', [23, 17, 23, 11], [0, 2, 2]),
        ('empty', [], [0, 0, 0]),
    ]:
        block = batch[name]
        block.num_nodes = len(ids)
        block.num_sampled_nodes = hops
        block.n_id = torch.tensor(ids, dtype=torch.long)
        block.tf = TensorFrame(
            cast(Any, {'numerical': block.n_id[:, None].float()}),
            cast(Any, {'numerical': ['time']}), num_rows=len(ids))
    batch['seed'].batch_size = 1
    batch['seed'].input_id = torch.tensor([9])
    # Row 2 has only empty cells. Physical owner 23 appears in both hops.
    native = MultiNestedTensor(num_rows=3, num_cols=2,
                               values=torch.tensor([0, 2**55 + 1, -1, 4, 4]),
                               offset=torch.tensor([0, 2, 2, 3, 5, 5, 5]))
    original = TensorFrame(
        cast(
            Any, {
                nested_key: native,
                'numerical': torch.tensor([[-0.], [float('inf')],
                                           [float('nan')]])
            }),
        cast(Any, {
            nested_key: ['tags', 'products'],
            'numerical': ['price']
        }))
    batch['visits'].tf = original[torch.tensor([2, 0, 2, 1])]
    batch['empty'].tf = original[torch.empty(0, dtype=torch.long)]
    relation = batch['visits', 'belongs_to', 'seed']
    relation.edge_index = torch.tensor([[1, 3, 3], [0, 1, 1]])
    relation.num_sampled_edges = [1, 2]
    repeated = batch['visits', 'next', 'visits']
    repeated.edge_index = torch.tensor([[0, 0, 1, 3, 3], [0, 1, 2, 1, 1]])
    repeated.num_sampled_edges = [2, 3]
    return batch


def _capture(batch, directory, train='task'):
    callback = RemovalCapture(directory, {'source_pk_columns': {}})
    module = SimpleNamespace(train_table_name=train,
                             entity_table_name=batch.input_type)
    return json.loads(
        json.dumps(callback._sample(batch, module), sort_keys=True,
                   allow_nan=False))


def _same_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual.contiguous().view(torch.uint8),
                       expected.contiguous().view(torch.uint8))


def _same_frame(actual, expected):
    assert actual.col_names_dict == expected.col_names_dict
    assert actual.num_rows == expected.num_rows
    for key, value in expected.feat_dict.items():
        result = actual.feat_dict[key]
        if isinstance(value, MultiNestedTensor):
            assert type(result) is type(value)
            assert (result.num_rows, result.num_cols) == (value.num_rows,
                                                          value.num_cols)
            _same_bits(result.values, value.values)
            _same_bits(result.offset, value.offset)
        else:
            _same_bits(result, value)


@pytest.mark.parametrize('nested_key',
                         ['multicategorical', stype.multicategorical])
def test_capture_restore_and_remove_nested_owners(tmp_path, nested_key):
    batch = _batch(nested_key)
    sample = _capture(batch, tmp_path)
    assert sample['origin'] == 'original_forward'
    original = reconstruct_batch(sample)
    for table in batch.node_types:
        _same_frame(original[table].tf, batch[table].tf)

    owners, occurrences, protected = owner_index(sample, 'graph')
    eligible = {
        owner['key']: identifier
        for identifier, owner in owners.items() if identifier not in protected
    }
    assert set(eligible) == {11, 17, 23}
    assert occurrences[eligible[23]] == [('visits', 0), ('visits', 2)]
    seed = next(i for i in protected if owners[i]['table'] == 'seed')
    assert occurrences[seed] == [('seed', 0), ('seed', 1)]

    # The final case empties a formerly populated table.
    for removed, survivors, hops, edges, edge_hops in [
        ([23], [1, 3], [0, 1, 1], [[0, 1, 1], [0, 1, 1]], [1, 2]),
        ([17], [0, 2, 3], [0, 1, 2], [[2, 2], [1, 1]], [0, 2]),
        ([11], [0, 1, 2], [0, 2, 1], [[1], [0]], [1, 0]),
        ([11, 17, 23], [], [0, 0, 0], [[], []], [0, 0]),
    ]:
        drop = [pair for key in removed for pair in occurrences[eligible[key]]]
        restored = reconstruct_batch(remove_occurrences(sample, drop))
        induced = _induce_batch(original, drop)
        assert induced.input_type == restored.input_type
        for table in restored.node_types:
            _same_frame(induced[table].tf, restored[table].tf)
            _same_bits(induced[table].n_id, restored[table].n_id)
            assert induced[table].num_sampled_nodes == restored[
                table].num_sampled_nodes
        for relation in restored.edge_types:
            _same_bits(induced[relation].edge_index,
                       restored[relation].edge_index)
            assert induced[relation].num_sampled_edges == restored[
                relation].num_sampled_edges
        indices = torch.tensor(survivors, dtype=torch.long)
        _same_frame(restored['visits'].tf, batch['visits'].tf[indices])
        for table in ('task', 'seed', 'empty'):
            _same_frame(restored[table].tf, batch[table].tf)
        _same_bits(restored['visits'].n_id, batch['visits'].n_id[indices])
        assert restored['visits'].num_sampled_nodes == hops
        relation = restored['visits', 'belongs_to', 'seed']
        _same_bits(relation.edge_index, torch.tensor(edges, dtype=torch.long))
        assert relation.num_sampled_edges == edge_hops


@pytest.mark.parametrize('corruption', [
    'start',
    'terminal',
    'decrease',
    'length',
    'boolean',
    'fraction',
])
def test_malformed_nested_offsets_are_refused(tmp_path, corruption):
    sample = _capture(_batch('multicategorical'), tmp_path)
    feature = sample['nodes']['visits']['feature_tensors']['multicategorical']
    offset = feature['offset']
    if corruption == 'start':
        offset[0] = 1
    elif corruption == 'terminal':
        offset[-1] += 1
    elif corruption == 'decrease':
        offset[1] = 1  # next cell starts at zero
    elif corruption == 'length':
        offset.pop()
    elif corruption == 'boolean':
        offset[1] = False
    else:
        offset[1] = 0.5
    with pytest.raises((RemovalError, ValueError)):
        reconstruct_batch(sample)
    with pytest.raises((RemovalError, ValueError)):
        remove_occurrences(sample, [('visits', 0)])


def test_seed_input_type_survives_canonical_json_and_induction(tmp_path):
    batch = _batch('multicategorical')
    batch.rename('seed', 'users')
    batch.rename('task', 'predict_seeds')
    batch['predict_seeds'].input_id = torch.tensor([37])
    assert batch.input_type == 'users'
    sample = _capture(batch, tmp_path, train='predict_seeds')
    assert sample['seed_table'] == 'users'
    assert list(sample['nodes']).index('predict_seeds') < list(
        sample['nodes']).index('users')
    for payload in (sample, remove_occurrences(sample, [('visits', 1)])):
        restored = reconstruct_batch(payload)
        assert restored.input_type == 'users'
        for table in ('users', 'predict_seeds'):
            _same_bits(restored[table].input_id, batch[table].input_id)


def test_unknown_feature_representation_refused(tmp_path):
    batch = _batch('multicategorical')
    frame = batch['visits'].tf
    # TensorFrame accepts dictionary-valued feature representations.
    tokens = frame.feat_dict['multicategorical']
    frame.feat_dict['multicategorical'] = {'token': tokens}
    frame.validate()
    with pytest.raises(ValueError):
        _capture(batch, tmp_path)


@torch.no_grad()
def test_removed_temporal_table_recomputes_survivor_ranks():
    batch = _batch('multicategorical')
    for _, node in batch.node_items():
        assert node.num_nodes is not None
        node.batch = torch.zeros(node.num_nodes, dtype=torch.long)
    batch['task'].time = torch.tensor([60_000_000_000])
    batch['visits'].time = torch.tensor([40, 30, 40, 20]) * 1_000_000_000
    encoder = HeteroTensorFrameEncoder(
        table_encoder_dict={
            name: {}
            for name in batch.node_types
        }, time_col_dict={
            'visits': 'ts'
        }, out_channels=4, use_seq_id=True, exclude_cols_dict={},
        act=None).eval()
    relative = cast(Any, encoder.enc_dict['visits']).rel_time_encoder
    relative.time_lin.weight.zero_()
    relative.time_lin.bias.zero_()
    relative.seq_lin.weight.copy_(torch.eye(4))
    relative.seq_lin.bias.zero_()
    module = SimpleNamespace(encoder=encoder, train_table_name='task')
    original = _encode_tables(module, batch)
    changed = _induce_batch(batch, [('visits', 0), ('visits', 2)])
    fresh = _encode_tables(module, changed)
    updated = _encode_tables(module, changed, 'visits')
    assert list(updated) == ['visits']
    _same_bits(updated['visits'], fresh['visits'])
    assert not torch.equal(fresh['visits'], original['visits'][[1, 3]])
    for table in ('seed', 'task', 'empty'):
        _same_bits(original[table], fresh[table])
