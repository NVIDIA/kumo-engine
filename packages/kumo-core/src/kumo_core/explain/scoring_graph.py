# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reconstruct retained scoring graphs for bounded walk attribution."""

import torch
from torch_frame import TensorFrame, stype
from torch_frame.data import MultiEmbeddingTensor, MultiNestedTensor
from torch_geometric.data import HeteroData


def reconstruct_batch(sample: dict) -> HeteroData:
    """Restore only supported, non-executable tensor payloads."""
    batch = HeteroData()
    setattr(batch, 'input_type', sample['seed_table'])
    for table, node in sample['nodes'].items():
        frame, columns = {}, {}
        for name, feature in node['feature_tensors'].items():
            # Native TensorFrames use string Stype values. Preserve that key
            # coordinate; torch_frame.stype enums are not equal to strings.
            kind = stype(name.removeprefix('stype.')) if name.startswith(
                'stype.') else name
            dtype = getattr(torch, feature['dtype'].removeprefix('torch.'),
                            None)
            if not isinstance(dtype, torch.dtype):
                raise ValueError('Unsupported captured tensor dtype')
            values = feature['values']

            # JSON null represents a captured nonfinite numerical coordinate.

            def restore(value):
                if isinstance(value, list):
                    return [restore(v) for v in value]
                return float('nan') if value is None else value

            tensor = torch.tensor(restore(values),
                                  dtype=dtype).reshape(feature['shape'])
            if feature.get('nonfinite_kind') is not None:
                kinds = torch.tensor(feature['nonfinite_kind']).reshape(
                    feature['shape'])
                tensor[kinds == 1] = float('nan')
                tensor[kinds == 2] = float('inf')
                tensor[kinds == 3] = float('-inf')
            if 'offset' in feature:
                offset = torch.tensor(feature['offset'], dtype=torch.long)
                rows, cols = node['num_nodes'], len(feature['columns'])
                embedding = feature.get('layout') == 'embedding'
                if embedding and (tensor.ndim != 2 or tensor.size(0) != rows):
                    raise ValueError('Invalid embedding feature dimensions')
                expected_offsets = cols + 1 if embedding else rows * cols + 1
                extent = tensor.size(1) if embedding else tensor.size(0)
                if (offset.ndim != 1 or offset.numel() != expected_offsets
                        or offset[0] != 0 or offset[-1] != extent
                        or (offset[1:] < offset[:-1]).any()):
                    raise ValueError('Invalid ragged feature offsets')
                layout = MultiEmbeddingTensor if embedding else MultiNestedTensor
                tensor = layout(num_rows=rows, num_cols=cols, values=tensor, offset=offset)
            frame[kind], columns[kind] = tensor, feature['columns']
        batch[table].tf = TensorFrame(frame, columns,
                                      num_rows=node['num_nodes'])
        batch[table].num_nodes = node['num_nodes']
        for source, target in (('batch', 'batch'), ('times_ns', 'time'),
                               ('seed_time', 'seed_time'), ('node_ids', 'n_id'),
                               ('input_id', 'input_id')):
            if node.get(source) is not None:
                batch[table][target] = torch.tensor(node[source],
                                                    dtype=torch.long)
        if node.get('identity_kind') != 'snapshot_row':
            batch[table].pkey = node['pkeys']
        if node.get('batch_size') is not None:
            batch[table].batch_size = node['batch_size']
        batch[table].num_sampled_nodes = node['num_sampled_nodes']
    for edge in sample['edges']:
        relation = tuple(edge['type'])
        batch[relation].edge_index = torch.tensor(edge['edge_index'],
                                                  dtype=torch.long).reshape(
                                                      2, -1)
        batch[relation].num_sampled_edges = edge['num_sampled_edges']
    batch.validate(raise_on_error=True)
    return batch
