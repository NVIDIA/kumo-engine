# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-sample physical-record omission for admitted binary CPU models."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys


class RemovalError(ValueError):
    """An input-removal request cannot satisfy its declared contract."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _require(condition, code, message):
    if not condition:
        raise RemovalError(code, message)


def _counts(counts, mask):
    _require(isinstance(counts, list) and all(type(n) is int and n >= 0 for n in counts)
             and sum(counts) == len(mask), 'invalid_graph', 'Invalid layer counts')
    out, start = [], 0
    for count in counts:
        out.append(sum(mask[start:start + count]))
        start += count
    return out


def owner_index(sample, snapshot):
    """Stable owner IDs, all occurrences, and complete protected owners."""
    from kumo_core.explain.removal_capture import _digest
    nodes = sample['nodes']
    entity, train = sample['entity_table_name'], sample['train_table_name']
    _require(isinstance(snapshot, str) and bool(snapshot.strip()), 'invalid_identity',
             'A graph snapshot is required')
    _require(entity in nodes and train in nodes and nodes[entity]['num_nodes'] > 0
             and nodes[train]['num_nodes'] == 1 and sample['seed_table'] == entity,
             'invalid_graph', 'Missing target or training context')
    owners, occurrences, protected = {}, defaultdict(list), set()
    for table, block in nodes.items():
        count = block['num_nodes']
        _require(type(count) is int and count >= 0 and len(block['pkeys']) == count,
                 'invalid_identity', 'Incomplete owner identities')
        kind = block.get('identity_kind')
        _require(kind in ('source_primary_key', 'snapshot_row', 'task_row'),
                 'invalid_identity', 'Unknown identity kind')
        _require((kind == 'task_row') == (table == train), 'invalid_identity',
                 'Training context identity mismatch')
        for i, key in enumerate(block['pkeys']):
            _require(key is not None and type(key) in (str, int, bool, float, dict),
                     'invalid_identity', 'Missing or unsupported source key')
            _require(type(key) is not float or math.isfinite(key), 'invalid_identity', 'Nonfinite source key')
            if isinstance(key, dict):
                _require(set(key) == {'__bytes_hex__'} and isinstance(key['__bytes_hex__'], str),
                         'invalid_identity', 'Invalid binary source key')
                try:
                    decoded = bytes.fromhex(key['__bytes_hex__'])
                    _require(decoded.hex() == key['__bytes_hex__'], 'invalid_identity', 'Noncanonical binary source key')
                except ValueError as error:
                    raise RemovalError('invalid_identity', 'Invalid binary source key') from error
            if kind == 'snapshot_row':
                _require(type(key) is int and key >= 0 and isinstance(block.get('node_ids'), list)
                         and len(block['node_ids']) == count and block['node_ids'][i] == key,
                         'invalid_identity', 'Invalid snapshot row identity')
            owner = {'snapshot': snapshot, 'table': table, 'kind': kind,
                     'key_type': type(key).__name__, 'key': key}
            identifier = _digest(owner)
            owners[identifier] = owner
            occurrences[identifier].append((table, i))
            if table == train or (table == entity and i == 0):
                protected.add(identifier)
    return owners, dict(occurrences), protected


def remove_occurrences(sample, removed):
    """Copy the sample, remove occurrences, and preserve surviving hop order."""
    nodes = sample['nodes']
    removed = set(removed)
    _require(all(t in nodes and type(i) is int and 0 <= i < nodes[t]['num_nodes']
                 for t, i in removed), 'invalid_graph', 'Removal is outside the sample')
    _require((sample['entity_table_name'], 0) not in removed
             and not any(t == sample['train_table_name'] for t, _ in removed),
             'protected_owner', 'Target and training context must remain')
    # All retained payloads are declarative; unknown fields need an adapter.
    allowed = {'pkeys', 'times_ns', 'node_ids', 'num_nodes', 'identity_kind',
               'num_sampled_nodes', 'batch', 'batch_size', 'input_id', 'seed_time',
               'feature_tensors', 'numerical_features'}
    _require(set(sample) <= {'origin', 'seed_table', 'train_table_name',
                             'entity_table_name', 'nodes', 'edges'},
             'invalid_graph', 'Unknown sample fields')
    out = deepcopy(sample)
    positions = {}
    for table, block in out['nodes'].items():
        _require(set(block) <= allowed and block.get('batch_size') in (None, 1),
                 'invalid_graph', 'Unsupported retained node block')
        count = block['num_nodes']
        mask = [(table, i) not in removed for i in range(count)]
        positions[table] = {i: j for j, i in enumerate(i for i, keep in enumerate(mask) if keep)}
        if block.get('num_sampled_nodes') is not None:
            block['num_sampled_nodes'] = _counts(block['num_sampled_nodes'], mask)
        else:
            _require(table == sample['train_table_name'], 'invalid_graph', 'Missing node layer counts')
        for field in ('pkeys', 'times_ns', 'node_ids', 'batch'):
            values = block.get(field)
            if values is not None:
                _require(isinstance(values, list) and len(values) == count,
                         'invalid_graph', f'Misaligned {field}')
                block[field] = [value for value, keep in zip(values, mask) if keep]
        for field in ('input_id', 'seed_time'):
            values = block.get(field)
            if values is not None:
                _require(isinstance(values, list) and len(values) in (count, 1),
                         'invalid_graph', f'Misaligned {field}')
                if len(values) == count:
                    block[field] = [v for v, keep in zip(values, mask) if keep]
                else:
                    _require(table in (sample['entity_table_name'], sample['train_table_name']),
                             'invalid_graph', f'Unsupported seed metadata on {table}')
        for name, feature in block.get('feature_tensors', {}).items():
            if 'layout' in feature:
                from kumo_core.explain.removal_capture import validate_nested_feature

                try:
                    validate_nested_feature(name, feature, count)
                except ValueError as error:
                    raise RemovalError('invalid_graph', str(error)) from error
                cols = feature['shape'][1]
                offset, values = feature['offset'], feature['values']
                new_offset, new_values = [0], []
                for row, keep in enumerate(mask):
                    if keep:
                        start = row * cols
                        base = offset[start]
                        end = start + cols
                        length = len(new_values)
                        new_values.extend(values[base:offset[end]])
                        new_offset.extend(length + n - base for n in offset[start + 1:end + 1])
                feature.update(shape=[sum(mask), cols], offset=new_offset, values=new_values)
                continue
            _require(set(feature) <= {'values', 'dtype', 'shape', 'nonfinite',
                                      'nonfinite_kind', 'columns'}
                     and feature['shape'][0] == count,
                     'invalid_graph', 'Unsupported feature payload')
            for field in ('values', 'nonfinite', 'nonfinite_kind'):
                values = feature.get(field)
                if values is not None:
                    _require(len(values) == count, 'invalid_graph', 'Misaligned features')
                    feature[field] = [v for v, keep in zip(values, mask) if keep]
            feature['shape'][0] = sum(mask)
        for name, values in block.get('numerical_features', {}).items():
            _require(len(values) == count, 'invalid_graph', 'Misaligned numerical values')
            block['numerical_features'][name] = [v for v, keep in zip(values, mask) if keep]
        block['num_nodes'] = sum(mask)
    for edge in out['edges']:
        _require(set(edge) <= {'type', 'edge_index', 'num_sampled_edges', 'original_edge_index'},
                 'invalid_graph', 'Unknown edge fields')
        src, _, dst = edge['type']
        _require(src in positions and dst in positions and len(edge['edge_index']) == 2,
                 'invalid_graph', 'Unknown edge endpoint table')
        sources, targets = edge['edge_index']
        _require(len(sources) == len(targets) and all(
            type(i) is int and 0 <= i < nodes[t]['num_nodes']
            for t, values in ((src, sources), (dst, targets)) for i in values),
            'invalid_graph', 'Invalid edge endpoints')
        keep = [s in positions[src] and t in positions[dst] for s, t in zip(sources, targets)]
        edge['num_sampled_edges'] = _counts(edge['num_sampled_edges'], keep)
        edge['edge_index'] = [[positions[src][s] for s, k in zip(sources, keep) if k],
                              [positions[dst][t] for t, k in zip(targets, keep) if k]]
        edge['original_edge_index'] = None
    out['origin'] = 'fixed_sample_record_removal'
    return out


def _induce_batch(original, occurrences):
    """Induce one validated physical owner's omission on an isolated native batch."""
    import torch

    table = occurrences[0][0]
    batch = deepcopy(original)
    node = batch[table]
    count = node.num_nodes
    keep = torch.ones(count, dtype=torch.bool)
    keep[[row for _, row in occurrences]] = False
    survivors, = keep.nonzero(as_tuple=True)
    node.tf = node.tf[survivors]
    node.num_nodes = len(survivors)
    node.num_sampled_nodes = _counts(node.num_sampled_nodes, keep.tolist())
    for field in ('batch', 'time', 'n_id', 'input_id', 'seed_time'):
        if field in node and len(node[field]) == count:
            node[field] = node[field][survivors]
    if 'pkey' in node:
        node.pkey = [node.pkey[i] for i in survivors.tolist()]

    position = torch.full((count,), -1, dtype=torch.long)
    position[survivors] = torch.arange(len(survivors))
    for (src, _, dst), edge in batch.edge_items():
        if table != src and table != dst:
            continue
        index = edge.edge_index
        if table == src:
            index[0] = position[index[0]]
        if table == dst:
            index[1] = position[index[1]]
        retained = (index >= 0).all(dim=0)
        edge.edge_index = index[:, retained].contiguous()
        edge.num_sampled_edges = _counts(edge.num_sampled_edges, retained.tolist())
    return batch


def _encode_tables(module, batch, table=None):
    frames = batch.tf_dict if table is None else {table: batch[table].tf}
    return module.encoder(frames, batch.batch_dict, batch.collect('time', True),
                          batch[module.train_table_name].get('time'))


def _can_reuse_encodings(module):
    from torch.nn.modules import module as torch_module
    from kumo_core.encoders.tensor_frame_encoder import HeteroTensorFrameEncoder
    from kumo_core.train.node_gnn_module import NodeGNNLightningModule

    if (type(module) is not NodeGNNLightningModule
            or type(module.encoder) is not HeteroTensorFrameEncoder):
        return False
    # Reuse moves encoding outside scorer dispatch and skips untouched tables.
    # Hooks and customized dispatch must see the native calls and arguments.
    if (torch_module._global_forward_hooks or torch_module._global_forward_pre_hooks
            or 'common_step' in vars(module)):
        return False
    return not any(child.training or child._forward_hooks or child._forward_pre_hooks
                   or 'forward' in vars(child) or '_call_impl' in vars(child)
                   or getattr(child, '_compiled_call_impl', None) is not None
                   for child in module.modules())


def _can_reuse_relations(model):
    """Admit native table-local preprocessing and deterministic CPU relations."""
    from torch import nn
    from torch_geometric.nn import LayerNorm
    from torch_geometric.nn.aggr import (
        MaxAggregation, MeanAggregation, MinAggregation,
        MultiAggregation, StdAggregation, SumAggregation, VarAggregation,
    )
    from torch_geometric.nn.aggr.fused import FusedAggregation
    from torch_geometric.nn.module_dict import ModuleDict
    from kumo_core.modeling.gnn.hetero import (
        ForeignKeyToPrimaryKeyConv, HeteroGNN, HeteroIdentity, HeteroLinear, HeteroPostLayer,
        PrimaryKeyToForeignKeyConv,
    )

    if type(model) is not HeteroGNN or not model.hetero_convs:
        return False
    native = {HeteroGNN, HeteroIdentity, nn.ModuleList, ModuleDict, HeteroLinear, HeteroPostLayer, nn.Linear,
              nn.Dropout, nn.GELU, nn.ELU, nn.ReLU, LayerNorm, ForeignKeyToPrimaryKeyConv,
              PrimaryKeyToForeignKeyConv, FusedAggregation, MultiAggregation, SumAggregation,
              MeanAggregation, MinAggregation, MaxAggregation, VarAggregation, StdAggregation}
    return all(type(child) in native
               and (type(child) is not MultiAggregation or child.mode == 'cat')
               for child in model.modules())


def _numerics(provenance):
    """Apply recorded numerical settings inside the isolated worker only."""
    import torch
    from kumo_core.explain.removal_capture import capture_numerics, normalized_mkldnn
    n = provenance.get('numerics') or {}
    _require(provenance.get('device') == 'cpu' and n.get('precision_mode') in ('highest', 'high', 'medium')
             and n.get('num_threads') == 1, 'unsupported_runtime',
             'Requires retained CPU numerics with one Torch thread')
    _require(n.get('torch_version') == str(torch.__version__), 'unsupported_runtime',
             'Torch version differs from original scoring')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(n['precision_mode'])
    current = capture_numerics()
    _require(n.get('cpu_capability') == current['cpu_capability']
             and normalized_mkldnn(n.get('mkldnn_matmul_fp32_precision')) ==
             normalized_mkldnn(current['mkldnn_matmul_fp32_precision']),
             'unsupported_runtime', 'Recorded CPU numerical policy is unavailable')
    return current


def evaluate(request):
    """Execute one validated request in a dedicated scoring process."""
    import torch
    from kumo_core.explain.removal_capture import _digest, load_scoring_module
    from kumo_core.explain.removal_capture import reconstruct_batch
    from kumo_core.explain.removal_capture import (
        calibration_record, emitted_probabilities, verify_binary_module,
    )
    sample, record, provenance = (request[k] for k in ('sample', 'record', 'provenance'))
    _require(sample.get('origin') == 'original_forward' and record.get('origin') == 'original_forward'
             and _digest(sample) == record.get('sample_sha256'),
             'sample_mismatch', 'Retained sample does not match the prediction')
    _require(record['prediction_id'] == request['prediction_id'], 'sample_mismatch', 'Prediction ID differs')
    _require(record.get('output', {}).get('task_type') == 'binary_classification',
             'unsupported_profile', 'Removal requires retained binary output metadata')
    numerics = _numerics(provenance)
    try:
        module = load_scoring_module(request['model_dir'], provenance)
    except ValueError as error:
        raise RemovalError('model_mismatch', str(error)) from error
    method = request['method']
    _require(method in ('exact', 'estimator'), 'unsupported_method', 'Choose exact or estimator')
    estimator = None
    if method == 'estimator':
        import importlib
        name = 'kumo_core.explain.record_removal_estimator'
        try:
            estimator = importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name != name:
                raise
            raise RemovalError('unsupported_method', 'Record Removal Estimator is not installed') from error
    spec = verify_binary_module(module, None)
    binary = provenance.get('binary_output') or {}
    _require(binary.get('calibration') == calibration_record(module)
             and binary.get('label_mapping') == list(spec.label_mapping),
             'model_mismatch', 'Calibration or class mapping differs from retained scoring')
    _require(sample['entity_table_name'] == module.entity_table_name
             and sample['train_table_name'] == module.train_table_name,
             'sample_mismatch', 'Model and sample tables differ')
    entity = sample['nodes'][module.entity_table_name]
    train = sample['nodes'][module.train_table_name]
    _require(_digest(entity['pkeys'][0]) == _digest(record['entity'])
             and entity.get('input_id') == record['task_row_id']
             and train.get('times_ns') == record['time_ns'],
             'sample_mismatch', 'Target, task identity or prediction time differs')
    owners, occurrences, protected = owner_index(sample, provenance['graph_snapshot_id'])
    remove_occurrences(sample, ())  # Validate every field, including untouched blocks.
    eligible = sorted(set(owners) - protected)
    requested = request['records']
    selected = eligible[:request['max_records']] if requested is None else sorted(requested)
    _require(all(k in owners for k in selected), 'unknown_owner', 'Unknown physical owner ID')
    _require(not set(selected) & protected, 'protected_owner', 'A requested owner contains protected context')
    _require(len(selected) <= request['max_records'], 'budget_exceeded', 'Selection exceeds max_records')
    with torch.no_grad():
        # A single verification has no cross-owner reconstruction work to reuse.
        batch = reconstruct_batch(sample)
        original = batch if len(selected) > 1 else None
        replay = deepcopy(batch) if original is not None else batch
        encodings = None
        relation_outputs = None
        if method == 'exact' and original is not None and _can_reuse_encodings(module):
            encoded = _encode_tables(module, replay)
            # The model owns its input dict and may mutate its tensors.
            encodings = {table: value.clone() for table, value in encoded.items()}
            if _can_reuse_relations(module.model):
                relation_outputs = {}
            logits = module.common_step(
                replay, encoded=encoded,
                relation_replay=(relation_outputs, None) if relation_outputs is not None else None)
        else:
            logits = module.common_step(replay)
        _require(logits.numel() == 1 and bool(torch.isfinite(logits).all()),
                 'nonfinite_output', 'Expected one finite binary logit')
        raw = float(logits.item())
        probability = float(emitted_probabilities(module, logits)[0, 1])
        _require(raw == record['output']['head_output'] and probability == record['prediction'],
                 'replay_mismatch', 'Original raw score or probability does not replay exactly')
        estimates, diagnostics = {}, {}
        if estimator is not None and selected:
            estimates, diagnostics = estimator.estimate_removals(
                module, reconstruct_batch(sample),
                {k: occurrences[k] for k in selected},
                [o for k in protected for o in occurrences[k]], raw=raw,
                diagnostics=request.get('diagnostics', False),
                complete=len(selected) == len(eligible))
            _require(set(estimates) == set(selected), 'invalid_estimate', 'Estimator owner coverage differs')
        rows = []
        for identifier in selected:
            row = {'owner_id': identifier, **owners[identifier],
                   'occurrences': len(occurrences[identifier])}
            if estimator is not None:
                after = logits.new_tensor([[raw + estimates[identifier]]])
            else:
                removed = occurrences[identifier]
                changed = None
                if original is not None:
                    try:
                        changed = _induce_batch(original, removed)
                    except (NotImplementedError, RuntimeError, IndexError):
                        # Some CPU tensor dtypes have no row-indexing kernel.
                        pass
                if changed is not None and encodings is not None:
                    # The owner belongs to one table. Its entire compacted frame
                    # is encoded afresh, including any relative temporal ranks.
                    table = removed[0][0]
                    updated = _encode_tables(module, changed, table)
                    encoded = {name: updated[name] if name == table else value.clone()
                               for name, value in encodings.items()}
                    after = module.common_step(
                        changed, encoded=encoded,
                        relation_replay=(relation_outputs, table) if relation_outputs is not None else None)
                else:
                    if changed is None:
                        changed = reconstruct_batch(remove_occurrences(sample, removed))
                    after = module.common_step(changed)
            _require(after.numel() == 1 and bool(torch.isfinite(after).all()),
                     'nonfinite_output', 'Removal returned nonfinite or nonscalar output')
            p = float(emitted_probabilities(module, after)[0, 1])
            row.update(status='estimated' if estimator is not None else 'exact', raw_without=float(after.item()),
                       probability_without=p, raw_change=float(after.item()) - raw,
                       probability_change=p - probability)
            rows.append(row)
    return {'schema': 'record_removal/v1', 'prediction_id': request['prediction_id'],
            'sample_sha256': record['sample_sha256'], 'model_bundle_sha256': provenance['bundle_sha256'],
            'parent_manifest_sha256': request['parent_manifest_sha256'],
            'graph_snapshot_id': provenance['graph_snapshot_id'],
            'target': record['entity'], 'prediction_time_ns': record['time_ns'],
            'temporal_validation': record.get('temporal_validation'),
            'implementation_sha256': {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                      for p in ([__file__] + ([estimator.__file__, str(Path(estimator.__file__).with_name('removal_estimator_capture.py'))] if estimator is not None else []))},
            'intervention': 'fixed_sample_physical_record_omission',
            'coordinate': 'encoded_positive_class', 'change': 'without_minus_original',
            'selected_encoded_class': 1, 'selected_label': spec.encoded_positive_label,
            'label_mapping': list(spec.label_mapping),
            'raw': raw, 'probability': probability, 'calibration': calibration_record(module),
            'numerics': numerics, 'method': method, 'diagnostics': diagnostics,
            'coverage': {'eligible': len(eligible), 'protected': len(protected),
                         'selected': len(rows), 'completed': len(rows),
                         'truncated': requested is None and len(selected) < len(eligible)},
            'rows': rows}


def main():
    from kumo_core.explain.removal_capture import UnsupportedRemoval
    request = json.loads(Path(sys.argv[1]).read_text())
    try:
        result = {'result': evaluate(request)}
    except RemovalError as error:
        result = {'error': {'code': error.code, 'message': str(error)}}
    except UnsupportedRemoval as error:
        result = {'error': {'code': 'unsupported_profile', 'message': str(error)}}
    except Exception as error:
        result = {'error': {'code': 'scoring_failed', 'message': f'{type(error).__name__}: {error}'}}
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    # Adapters import this canonical name; preserve the worker's exception identity.
    sys.modules['kumo_core.explain.record_removal'] = sys.modules[__name__]
    main()
