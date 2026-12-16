# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Original prediction samples, binary score metadata and frozen scorer replay."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import torch
from pytorch_lightning import Callback
from kumoapi.task import TaskType


class UnsupportedRemoval(ValueError):
    """The retained scorer does not support this model or runtime."""


def _plain(value: Any) -> Any:
    if isinstance(value, bytes):
        # Preserve arbitrary binary keys without colliding with string keys.
        return {'__bytes_hex__': value.hex()}
    if isinstance(value, pa.Scalar):
        return _plain(value.as_py())
    if isinstance(value, (pa.Array, pa.ChunkedArray)):
        return _plain(value.to_pylist())
    if isinstance(value, torch.Tensor):
        return _plain(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _encoded(value: Any) -> str:
    return json.dumps(_plain(value), sort_keys=True, separators=(',', ':'),
                      allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_encoded(value).encode()).hexdigest()


def bundle_fingerprints(model_dir: str) -> dict[str, Any]:
    """Hash the exact staged checkpoint, encoders and configuration once."""
    files = {}
    for path in sorted(Path(model_dir).rglob('*')):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            files[str(path.relative_to(model_dir))] = digest.hexdigest()
    return {'bundle_sha256': _digest(files), 'bundle_files_sha256': files}


def mkldnn_matmul_fp32_precision():
    """The derived oneDNN fp32 matmul setting, or None if torch lacks it."""
    matmul = getattr(getattr(torch.backends, 'mkldnn', None), 'matmul', None)
    value = getattr(matmul, 'fp32_precision', None)
    return None if value is None else str(value)


def normalized_mkldnn(value):
    """Normalize the unset oneDNN fp32 policy to its IEEE default."""
    return 'ieee' if value == 'none' else value


def capture_numerics():
    """Numerical settings of the current scoring process."""
    capability = getattr(torch.backends.cpu, 'get_cpu_capability', None)
    return {
        'precision_mode': torch.get_float32_matmul_precision(),
        'mkldnn_matmul_fp32_precision': mkldnn_matmul_fp32_precision(),
        'num_threads': torch.get_num_threads(),
        'cpu_capability': None if capability is None else str(capability()),
        'torch_version': str(torch.__version__),
    }


PLATT_WEIGHT_FLOOR = 1e-3

@dataclass(frozen=True)
class BinarySpec:
    """Per-model class orientation, verified once per run."""
    loss: str
    label_mapping: tuple
    target_encoder_reverse: bool
    encoded_positive_label: object
    selected_class_label: object
    selected_class_source: str
    logit_sign: int


def same_label(a, b):
    """Type-strict equality, so `1` never matches `True`."""
    return type(a) is type(b) and a == b


def verify_binary_module(module, selected_class):
    """Verify native binary loss and fitted target-label orientation."""
    import pyarrow as pa

    from kumo_core.encoders.target.categorical import CategoricalTargetEncoder
    from kumo_core.train.loss import BinaryCrossEntropyLoss
    loss = getattr(module, 'loss', None)
    if not isinstance(loss, BinaryCrossEntropyLoss):
        raise UnsupportedRemoval(
            'Record removal requires BinaryCrossEntropyLoss')
    encoder = getattr(module, 'target_encoder', None)
    if not isinstance(encoder, CategoricalTargetEncoder):
        raise UnsupportedRemoval(
            'Record removal requires a categorical target encoder')
    head = module.head
    if getattr(head, 'out_channels', None) != 1 or getattr(head, 'param_keys', None):
        raise UnsupportedRemoval('Record removal requires one head output')
    labels = [_plain(value) for value in encoder.tensor_mapper.mapping]
    if len(labels) != 2:
        raise UnsupportedRemoval(
            f'Record removal requires exactly two labels (got {len(labels)})')
    mapping = []
    for label in labels:
        index = int(encoder.tensor_mapper.forward(pa.array([label])).reshape(-1)[0])
        encoded = int(encoder.encode_tensor(torch.tensor([[index]])).reshape(-1)[0])
        decoded = _plain(encoder.decode(torch.tensor([[encoded]])).iloc[0])
        if not same_label(decoded, label):
            raise UnsupportedRemoval('Target mapping does not round-trip')
        mapping.append({'raw_label': label, 'mapper_index': index,
                        'encoded_class': encoded})
    if sorted(entry['encoded_class'] for entry in mapping) != [0, 1]:
        raise UnsupportedRemoval('Target mapping is not a binary encoding')
    grid = torch.tensor([[-2.0], [0.0], [2.0]])
    if not torch.equal(loss.to_probability(grid)[..., 1], grid.sigmoid()[..., 0]):
        raise UnsupportedRemoval('Loss probability is not sigmoid(z) for class 1')
    positive = next(entry['raw_label'] for entry in mapping if entry['encoded_class'] == 1)
    if selected_class is None:
        selected, source = positive, 'encoded_positive_default'
    else:
        matches = [entry['raw_label'] for entry in mapping
                   if same_label(entry['raw_label'], selected_class)]
        if not matches:
            raise UnsupportedRemoval(
                f'selected_class {selected_class!r} is not a label of this model')
        selected, source = matches[0], 'config'
    return BinarySpec(loss=type(loss).__name__, label_mapping=tuple(mapping),
                      target_encoder_reverse=bool(encoder.reverse),
                      encoded_positive_label=positive, selected_class_label=selected,
                      selected_class_source=source,
                      logit_sign=1 if same_label(selected, positive) else -1)


def calibration_record(module):
    """The calibrator applied to emitted probabilities."""
    from kumo_core.modeling.calibration import PlatScaling
    calibrator = getattr(module, 'calibrator', None)
    if calibrator is None or not calibrator.is_fitted:
        return {'kind': 'none', 'fitted': False, 'weight_raw': None,
                'weight_effective': None, 'bias': None,
                'weight_floor': PLATT_WEIGHT_FLOOR}
    if not isinstance(calibrator, PlatScaling):
        raise UnsupportedRemoval('Only fitted Platt scaling is recorded')
    weight, bias = calibrator.weight_and_bias.detach().cpu().reshape(2, -1)
    return {'kind': 'platt', 'fitted': True, 'weight_raw': float(weight[0]),
            'weight_effective': float(weight.clamp(min=PLATT_WEIGHT_FLOOR)[0]),
            'bias': float(bias[0]), 'weight_floor': PLATT_WEIGHT_FLOOR}


def emitted_probabilities(module, logits):
    """Exactly the calls of `BaseNodeLightningModule.on_predict_batch_end`."""
    with torch.no_grad():
        if module.calibrator.is_fitted:
            logits = module.calibrator(logits)
        return module.loss.to_probability(logits).cpu()


def load_scoring_module(model_dir: str, provenance: dict[str, Any]):
    """Reconstruct the frozen scorer without reopening its source data.

    Returns a binary module with its restored calibrator. The bundle hash is verified
    before loading. The caller supplies a trusted model bundle. Evidence is
    declarative JSON; only the existing trusted checkpoint loading path loads
    model weights.
    """
    from types import SimpleNamespace

    from kumo_core.resolved_task import ResolvedNumericalTask
    from kumo_core.train.diskgraph_nested_trainer import (
        DiskgraphNestedTrainer,
        _has_train_table_time_col,
        _time_col_dict_from_schema,
    )
    from kumo_core.train.trainer import load_encoders
    from kumo_core.training.runtime import LocalDiskgraphTrainingRuntime

    actual = bundle_fingerprints(model_dir)
    if actual['bundle_sha256'] != provenance.get('bundle_sha256'):
        raise ValueError('Scoring model does not match retained evidence')
    spec = provenance['model_reconstruction']
    task = ResolvedNumericalTask.from_dict(spec['task'])
    if task.task_type != TaskType.BINARY_CLASSIFICATION:
        raise ValueError('Retained scorer requires binary classification')
    trainer = DiskgraphNestedTrainer.load(
        task, model_dir, diskgraph_task_dataset_bundle_dir='',
        infer_config_path=False, encoders=load_encoders(model_dir),
        diskgraph_runtime=LocalDiskgraphTrainingRuntime(), accelerator='cpu')
    trainer._prediction_mode = True
    manifest = SimpleNamespace(
        **{
            key: spec[key]
            for key in ('metadata', 'feature_schema', 'graph_runtime_metadata')
        })
    columns = spec['metadata'].get('train_table_columns') or {}
    trainer._configure_model_triple_from_manifest(
        manifest, time_col_dict_fn=_time_col_dict_from_schema,
        has_train_table_time_col=_has_train_table_time_col(columns))
    trainer.majority_sampling_weights = None
    trainer.create_pl_model(
        entity_table_names=[spec['metadata']['entity_table_name']],
        train_table_name=spec['metadata']['train_table_name'],
        ckpt_path=trainer.best_ckpt)
    module = trainer.pl_model
    verify_binary_module(module, None)
    return module.cpu().eval()


def validate_nested_feature(name, feature, num_rows):
    """Check the row-major cell boundaries before indexing or reconstruction."""
    if (set(feature) != {'layout', 'dtype', 'shape', 'columns', 'values', 'offset'}
            or feature['layout'] != 'multi_nested'
            or name not in ('multicategorical', 'stype.multicategorical')
            or feature['dtype'] != 'torch.int64'):
        raise ValueError('Unsupported nested multicategorical feature')
    shape, columns = feature['shape'], feature['columns']
    if (not isinstance(shape, list) or len(shape) != 2
            or any(type(n) is not int or n < 0 for n in shape)
            or shape[0] != num_rows or not isinstance(columns, list)
            or len(columns) != shape[1]
            or any(not isinstance(column, str) for column in columns)):
        raise ValueError('Invalid nested feature dimensions')
    values, offset = feature['values'], feature['offset']
    if (not isinstance(values, list)
            or any(type(v) is not int or not -(1 << 63) <= v < (1 << 63)
                   for v in values)):
        raise ValueError('Invalid nested int64 values')
    if (not isinstance(offset, list) or len(offset) != num_rows * shape[1] + 1
            or any(type(i) is not int for i in offset) or offset[0] != 0
            or offset[-1] != len(values)
            or any(a > b for a, b in zip(offset, offset[1:]))):
        raise ValueError('Invalid nested feature offsets')


def _capture_feature(name, value, columns, num_rows):
    from torch_frame.data import MultiNestedTensor

    if isinstance(value, MultiNestedTensor):
        if value.offset.dtype != torch.int64 or value.offset.ndim != 1:
            raise ValueError('Invalid native nested feature offsets')
        if value.values.ndim != 1:
            raise ValueError('Invalid native nested feature values')
        feature = {
            'layout': 'multi_nested', 'dtype': str(value.dtype),
            'shape': [value.num_rows, value.num_cols], 'columns': columns,
            'values': _plain(value.values), 'offset': _plain(value.offset),
        }
        validate_nested_feature(name, feature, num_rows)
        return feature
    if not isinstance(value, torch.Tensor):
        raise ValueError('Unsupported non-tensor feature capture')
    floating = value.is_floating_point()
    return {
        'values': _plain(value), 'dtype': str(value.dtype),
        'shape': list(value.shape), 'columns': columns,
        'nonfinite': _plain(~torch.isfinite(value)) if floating else None,
        'nonfinite_kind': _plain(
            torch.isnan(value).to(torch.int8) +
            2 * torch.isposinf(value).to(torch.int8) +
            3 * torch.isneginf(value).to(torch.int8)) if floating else None,
    }


def reconstruct_batch(sample: dict):
    """Restore only supported, non-executable tensor payloads."""
    from torch_frame import TensorFrame, stype
    from torch_frame.data import MultiNestedTensor
    from torch_geometric.data import HeteroData
    batch = HeteroData()
    seed, nodes = sample['seed_table'], sample['nodes']
    setattr(batch, 'input_type', seed)
    seed_has_input_id = nodes.get(seed, {}).get('input_id') is not None
    for table, node in nodes.items():
        # PyG resolves input_type from the first store with an input_id.
        if seed_has_input_id and node.get('input_id') is not None:
            batch.get_node_store(seed)
        frame, columns = {}, {}
        for name, feature in node['feature_tensors'].items():
            # Native TensorFrames use string Stype values. Preserve that key
            # coordinate; torch_frame.stype enums are not equal to strings.
            kind = stype(name.removeprefix('stype.')) if name.startswith(
                'stype.') else name
            if 'layout' in feature:
                validate_nested_feature(name, feature, node['num_nodes'])
                frame[kind] = MultiNestedTensor(
                    *feature['shape'],
                    values=torch.tensor(feature['values'], dtype=torch.long),
                    offset=torch.tensor(feature['offset'], dtype=torch.long))
                columns[kind] = feature['columns']
                continue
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



class RemovalCapture(Callback):
    """Retain one seed's actual input batch before each original forward."""

    def __init__(self, root, provenance):
        self.root = Path(root)
        self.provenance = dict(provenance)
        self.pending = None
        self.count = 0

    def on_predict_start(self, trainer, pl_module):
        if pl_module.device.type != 'cpu' or torch.get_num_threads() != 1:
            raise UnsupportedRemoval('Input retention requires CPU execution and one Torch thread')
        if pl_module.task_type != TaskType.BINARY_CLASSIFICATION:
            raise UnsupportedRemoval('Input retention requires binary node classification')
        spec = verify_binary_module(pl_module, None)
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / 'rows').mkdir()
        (self.root / 'samples').mkdir()
        pk_columns, time_columns = trainer.datamodule._load_index_pk_and_time_cols()
        self.provenance.update(
            schema='removal_evidence/v1', origin='original_forward', device='cpu',
            numerics=capture_numerics(), source_pk_columns=pk_columns,
            temporal_boundary={'source_time_columns': time_columns},
            binary_output={'label_mapping': list(spec.label_mapping),
                           'calibration': calibration_record(pl_module)},
        )
        (self.root / 'manifest.json').write_text(_encoded({
            'schema': 'removal_evidence/v1', 'complete': False,
            'provenance': self.provenance,
        }))

    def on_predict_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        if batch[batch.input_type].batch_size != 1:
            raise UnsupportedRemoval('Input retention requires exactly one seed per batch')
        if self.pending is not None:
            raise RuntimeError('A retained prediction batch did not finish')
        self.pending = self._sample(batch, pl_module)

    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        sample, self.pending = self.pending, None
        if sample is None or not isinstance(outputs, dict):
            raise RuntimeError('Missing original prediction sample or outputs')
        logits = outputs['logits']
        if logits.numel() != 1 or not torch.isfinite(logits).all():
            raise UnsupportedRemoval('Retention requires one finite binary logit')
        identity = {
            'entity': _plain(outputs['pkey'][0]),
            'time_ns': _plain(outputs.get('time')),
            'task_row_id': _plain(batch[batch.input_type].get('input_id')),
        }
        if not isinstance(identity['task_row_id'], list) or len(identity['task_row_id']) != 1:
            raise RuntimeError('Missing unique materialized prediction-row identity')
        identifier = _digest([self.provenance['run_id'], identity])
        record = {
            **identity, 'prediction_id': identifier, 'origin': 'original_forward',
            'prediction': float(emitted_probabilities(pl_module, logits)[0, 1]),
            'output': {'task_type': 'binary_classification', 'head_output': float(logits.item())},
            'sample_sha256': _digest(sample), 'status': 'retained',
            'temporal_validation': self._temporal_validation(sample, identity),
        }
        with (self.root / 'rows' / f'{identifier}.json').open('x') as stream:
            stream.write(_encoded(record))
        with (self.root / 'samples' / f'{identifier}.json').open('x') as stream:
            stream.write(_encoded(sample))
        outputs['prediction_id'] = [identifier]
        self.count += 1

    def on_predict_end(self, trainer, pl_module):
        if self.pending is not None or self.count == 0:
            raise RuntimeError('Original input retention did not finish')
        inventory = []
        for directory in ('rows', 'samples'):
            for path in sorted((self.root / directory).iterdir()):
                inventory.append({'path': path.relative_to(self.root).as_posix(),
                                  'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        inventory_path = self.root / 'inventory.jsonl'
        inventory_path.write_text(''.join(_encoded(row) + '\n' for row in inventory))
        manifest = {'schema': 'removal_evidence/v1', 'complete': True,
                    'provenance': self.provenance, 'records': self.count,
                    'inventory_sha256': hashlib.sha256(inventory_path.read_bytes()).hexdigest()}
        manifest_path = self.root / 'manifest.json'
        manifest_path.write_text(_encoded(manifest))
        (self.root / '_SUCCESS').write_text(hashlib.sha256(manifest_path.read_bytes()).hexdigest())

    def _sample(self, batch, module) -> dict[str, Any]:
        from torch_frame import stype
        from torch_frame.data import MultiNestedTensor

        nodes = {}
        for table in batch.node_types:
            block = batch[table]
            pkeys = block.get('pkey')
            count = int(block.num_nodes or 0)
            kind = ('source_primary_key' if table in self.provenance['source_pk_columns'] else 'snapshot_row')
            if table == module.train_table_name:
                kind = 'task_row'
                if pkeys is None and count:
                    pkeys = batch[batch.input_type].get('input_id')
            elif kind == 'snapshot_row':
                if pkeys is not None:
                    raise UnsupportedRemoval(f'Unexpected source primary keys for {table}')
                pkeys = block.get('n_id')
            identities = [] if pkeys is None else _plain(pkeys)
            if (not isinstance(identities, list) or len(identities) != count
                    or (kind == 'snapshot_row' and any(
                        type(i) is not int or i < 0 for i in identities))):
                raise UnsupportedRemoval(f'Invalid {kind} identities for {table}')
            nodes[table] = {
                'pkeys':
                identities,
                'times_ns':
                _plain(block.get('time')),
                'node_ids':
                identities if kind == 'snapshot_row' else _plain(block.get('n_id')),
                'num_nodes':
                count,
                'identity_kind': kind,
                'num_sampled_nodes':
                _plain(block.get('num_sampled_nodes')),
                'batch':
                _plain(block.get('batch')),
                'batch_size':
                block.get('batch_size'),
                'input_id':
                _plain(block.get('input_id')),
                'seed_time':
                _plain(block.get('seed_time')),
            }
            frame = block.get('tf')
            if frame is not None:
                features = nodes[table]['feature_tensors'] = {}
                for key, value in frame.feat_dict.items():
                    name = str(key)
                    if isinstance(value, MultiNestedTensor) and isinstance(key, stype):
                        name = f'stype.{key.value}'
                    features[name] = _capture_feature(
                        name, value, frame.col_names_dict[key], count)
                nodes[table]['numerical_features'] = {
                    column: _plain(frame.feat_dict[key][:, j])
                    for key, columns in frame.col_names_dict.items()
                    if str(key) in ('numerical', 'stype.numerical')
                    for j, column in enumerate(columns)
                }
        edges = []
        for kind in batch.edge_types:
            block = batch[kind]
            edges.append({
                'type':
                list(kind),
                'edge_index':
                _plain(block.edge_index),
                'num_sampled_edges':
                _plain(block.get('num_sampled_edges')),
                'original_edge_index':
                _plain(getattr(block, '_orig_edge_index', None))
            })
        return {
            'origin':
            'original_forward',
            'seed_table':
            batch.input_type,
            'train_table_name':
            module.train_table_name,
            'entity_table_name':
            getattr(module, 'entity_table_name', batch.input_type),
            'nodes':
            nodes,
            'edges':
            edges
        }


    def _temporal_validation(self, sample, identity):
        spec = self.provenance.get('model_reconstruction', {})
        if not spec.get('metadata', {}).get('is_temporal', False):
            return {'status': 'not_applicable', 'reason': 'static_task'}
        cutoff = identity['time_ns']
        if not isinstance(cutoff, list) or len(cutoff) != 1:
            return {
                'status': 'unavailable',
                'reason': 'prediction_cutoff_unavailable'
            }
        columns = self.provenance['temporal_boundary']['source_time_columns']
        checked, violations, missing = 0, [], []
        for table, node in sample['nodes'].items():
            if not columns.get(table) or not node['num_nodes']:
                continue
            times = node.get('times_ns')
            if times is None or len(times) != node['num_nodes']:
                missing.append(table)
                continue
            for local_id, timestamp in enumerate(times):
                if timestamp is None:
                    missing.append(table)
                else:
                    checked += 1
                    if timestamp >= cutoff[0]:
                        violations.append({
                            'table': table,
                            'local_id': local_id,
                            'pkey': node['pkeys'][local_id],
                            'source_time_column': columns[table],
                            'time_ns': timestamp
                        })
        status = 'violated' if violations else (
            'unavailable' if missing else 'valid')
        return {
            'status':
            status,
            'checked_records':
            checked,
            'reason': ('strict_temporal_boundary_violation' if violations else
                       'source_timestamps_unavailable' if missing else None),
            'unavailable_tables':
            sorted(set(missing)),
            'violations':
            violations,
            'cutoff_ns':
            cutoff[0],
            'coordinate':
            'unix_nanoseconds'
        }

