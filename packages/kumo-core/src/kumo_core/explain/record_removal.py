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
        for feature in block.get('feature_tensors', {}).values():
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


def _profile(module):
    from kumo_core.encoders.tensor_frame_encoder import HeteroTensorFrameEncoder
    from kumo_core.explain import sign_predictor_capture as capture
    _require(type(module.encoder) is HeteroTensorFrameEncoder
             and not module.encoder.use_seq_id,
             'unsupported_profile', 'Requires native per-row encoding without sequence IDs')
    profile = {'gelu': capture.GELU_PROFILE, 'elu': capture.ELU_PROFILE}.get(getattr(module.model, 'act', None))
    _require(profile is not None, 'unsupported_profile', 'Only admitted GELU/ELU profiles are supported')
    capture._check_model(module.model, profile)
    capture._check_head(module.head, profile)
    return profile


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
    from kumo_core.explain import sign_predictor, sign_predictor_capture as capture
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
    profile = _profile(module)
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
    requested = request['verify']
    _require(all(k in owners for k in requested), 'unknown_owner', 'Unknown physical owner ID')
    _require(not set(requested) & protected, 'protected_owner', 'A requested owner contains protected context')
    _require(len(requested) <= request['max_records'], 'budget_exceeded', 'Verification exceeds max_records')
    selected = eligible[:request['max_records']] if request['estimate'] else []
    # Explicit verification is independent of the estimation shortlist.
    selected = sorted(set(selected) | set(requested))
    _require(len(selected) <= request['max_records'], 'budget_exceeded', 'Combined candidate scope exceeds max_records')
    with torch.no_grad():
        logits = module.common_step(reconstruct_batch(sample))
        _require(logits.numel() == 1 and bool(torch.isfinite(logits).all()),
                 'nonfinite_output', 'Expected one finite binary logit')
        raw = float(logits.item())
        probability = float(emitted_probabilities(module, logits)[0, 1])
        _require(raw == record['output']['head_output'] and probability == record['prediction'],
                 'replay_mismatch', 'Original raw score or probability does not replay exactly')
        estimates, diagnostics = {}, {}
        if request['estimate'] and selected:
            batch = reconstruct_batch(sample)
            encoded = module.encoder(batch.tf_dict, batch.batch_dict,
                                     batch.collect('time', allow_empty=True),
                                     batch[module.train_table_name].get('time'))
            del encoded[module.train_table_name]
            cut = {'x_dict': encoded, 'edge_index_dict': batch.collect('edge_index', True),
                   'num_sampled_nodes_dict': batch.collect('num_sampled_nodes', True),
                   'num_sampled_edges_dict': batch.collect('num_sampled_edges', True)}
            trace, captured = capture.capture_original(module, cut, profile=profile)
            _require(float(captured) == raw, 'replay_mismatch', 'C3 capture differs from native scoring')
            # Unselected owners remain present; they are not protected inputs.
            result = sign_predictor.estimate(
                trace, {k: occurrences[k] for k in selected},
                [o for k in protected for o in occurrences[k]], complete=len(selected) == len(eligible))
            estimates = dict(zip(result.owners, result.scores['sign_predictor']))
            diagnostics = result.summary
        rows = []
        for identifier in selected:
            row = {'owner_id': identifier, **owners[identifier],
                   'occurrences': len(occurrences[identifier]),
                   'estimated_raw_without': None, 'estimated_probability_without': None,
                   'estimated_raw_change': None, 'estimated_probability_change': None,
                   'verified_raw_without': None, 'verified_probability_without': None,
                   'verified_raw_change': None, 'verified_probability_change': None,
                   'status': 'estimated' if identifier in estimates else 'not_estimated'}
            if identifier in estimates:
                after = logits.new_tensor([[raw - float(estimates[identifier])]])
                _require(bool(torch.isfinite(after).all()), 'nonfinite_output', 'Estimated endpoint is nonfinite')
                p = float(emitted_probabilities(module, after)[0, 1])
                row.update(estimated_raw_without=float(after.item()), estimated_probability_without=p,
                           estimated_raw_change=float(after.item()) - raw, estimated_probability_change=p - probability)
            if identifier in requested:
                changed = remove_occurrences(sample, occurrences[identifier])
                after = module.common_step(reconstruct_batch(changed))
                _require(after.numel() == 1 and bool(torch.isfinite(after).all()),
                         'nonfinite_output', 'Removal returned nonfinite or nonscalar output')
                p = float(emitted_probabilities(module, after)[0, 1])
                row.update(status='verified', verified_raw_without=float(after.item()),
                           verified_probability_without=p, verified_raw_change=float(after.item()) - raw,
                           verified_probability_change=p - probability)
            rows.append(row)
    return {'schema': 'record_removal/v1', 'prediction_id': request['prediction_id'],
            'sample_sha256': record['sample_sha256'], 'model_bundle_sha256': provenance['bundle_sha256'],
            'parent_manifest_sha256': request['parent_manifest_sha256'],
            'graph_snapshot_id': provenance['graph_snapshot_id'], 'profile': profile.name,
            'target': record['entity'], 'prediction_time_ns': record['time_ns'],
            'temporal_validation': record.get('temporal_validation'),
            'implementation_sha256': {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                      for p in (__file__, sign_predictor.__file__, capture.__file__)},
            'intervention': 'fixed_sample_physical_record_omission',
            'coordinate': 'encoded_positive_class', 'change': 'without_minus_original',
            'selected_encoded_class': 1, 'selected_label': spec.encoded_positive_label,
            'label_mapping': list(spec.label_mapping),
            'raw': raw, 'probability': probability, 'calibration': calibration_record(module),
            'numerics': numerics, 'method': 'c3_degree_two_v1' if request['estimate'] else 'native_singleton_v1',
            'diagnostics': diagnostics,
            'coverage': {'eligible': len(eligible), 'protected': len(protected),
                         'selected': len(rows), 'estimated': len(estimates), 'verified': len(requested),
                         'truncated': request['estimate'] and len(selected) < len(eligible)},
            'rows': rows}


def main():
    from kumo_core.explain.sign_predictor_capture import UnsupportedArchitecture
    from kumo_core.explain.removal_capture import UnsupportedRemoval
    request = json.loads(Path(sys.argv[1]).read_text())
    try:
        result = {'result': evaluate(request)}
    except RemovalError as error:
        result = {'error': {'code': error.code, 'message': str(error)}}
    except (UnsupportedArchitecture, UnsupportedRemoval) as error:
        result = {'error': {'code': 'unsupported_profile', 'message': str(error)}}
    except Exception as error:
        result = {'error': {'code': 'scoring_failed', 'message': f'{type(error).__name__}: {error}'}}
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
