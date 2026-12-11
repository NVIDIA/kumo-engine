# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated native removal scoring and portable declarative results."""
from __future__ import annotations

import hashlib
import math
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .bundle import (
    _digest,
    _export_destination,
    _identifier,
    _json,
    _path,
    _read,
)


class RecordRemovalError(ValueError):
    """A refused removal request, with a stable machine-readable ``code``."""
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _identifier(value):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        raise RecordRemovalError('invalid_identity', 'Expected a SHA-256 identifier')
    return value


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (ValueError, OSError) as error:
        raise RecordRemovalError('invalid_evidence', f'Cannot read {Path(path).name}') from error


def _path(root, relative):
    path = Path(root) / relative
    if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()):
        raise RecordRemovalError('invalid_evidence', 'Evidence path escapes its source')
    return path


def _export_destination(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise RecordRemovalError('protected_destination', 'Export outside the source evidence tree')
    return destination


@dataclass(frozen=True)
class RemovalEvidence:
    """Original prediction inputs and score metadata for fixed-sample removal."""

    root: Path

    @classmethod
    def load(cls, path):
        result = cls(Path(path).resolve())
        result.validate()
        return result

    @property
    def manifest(self):
        return _read(self.root / 'manifest.json')

    def validate(self):
        manifest = self.manifest
        if (not isinstance(manifest, dict) or manifest.get('schema') != 'removal_evidence/v1'
                or manifest.get('complete') is not True):
            raise RecordRemovalError('invalid_evidence', 'Original input retention is incomplete')
        if (self.root / '_SUCCESS').read_text() != _digest(self.root / 'manifest.json'):
            raise RecordRemovalError('invalid_evidence', 'Retained manifest changed')
        inventory = self.root / 'inventory.jsonl'
        if _digest(inventory) != manifest.get('inventory_sha256'):
            raise RecordRemovalError('invalid_evidence', 'Retained inventory changed')
        expected = {'manifest.json', 'inventory.jsonl', '_SUCCESS'}
        for line in inventory.read_text().splitlines():
            item = json.loads(line)
            relative = item['path']
            if relative in expected:
                raise RecordRemovalError('invalid_evidence', 'Duplicate inventory entry')
            path = _path(self.root, relative)
            if _digest(path) != item['sha256']:
                raise RecordRemovalError('invalid_evidence', 'Retained payload changed')
            expected.add(relative)
        actual = set()
        for path in self.root.rglob('*'):
            if path.is_symlink():
                raise RecordRemovalError('invalid_evidence', 'Symlink in retained inputs')
            if path.is_file():
                actual.add(path.relative_to(self.root).as_posix())
        if actual != expected:
            raise RecordRemovalError('invalid_evidence', 'Unlisted or missing retained payload')
        count = 0
        for record in self.iter_records():
            identifier = _identifier(record['prediction_id'])
            sample = self.sample(identifier)
            if (record.get('origin') != 'original_forward'
                    or sample.get('origin') != 'original_forward'
                    or hashlib.sha256(_json(sample)).hexdigest() != record['sample_sha256']):
                raise RecordRemovalError('sample_mismatch', 'Retained sample differs from prediction')
            count += 1
        if count != manifest.get('records'):
            raise RecordRemovalError('invalid_evidence', 'Prediction count differs')
        return {'valid': True, 'records': count}

    def iter_records(self):
        for path in sorted((self.root / 'rows').glob('*.json')):
            record = _read(path)
            if record.get('prediction_id') != path.stem:
                raise RecordRemovalError('invalid_identity', 'Retained prediction identity differs')
            yield record

    def record(self, prediction_id):
        return _read(_path(self.root, f'rows/{_identifier(prediction_id)}.json'))

    def sample(self, prediction_id):
        return _read(_path(self.root, f'samples/{_identifier(prediction_id)}.json'))

    def export(self, destination):
        self.validate()
        destination = _export_destination(self.root, destination)
        shutil.copytree(self.root, destination)
        return self.load(destination)

    def record_removals(self, *, model, prediction_id, estimate=True, verify=(),
                        max_records=1024, timeout_seconds=120, max_sample_bytes=64 * 1024 * 1024):
        """Estimate or verify singleton owners with the same frozen scorer."""
        return record_removals(self, model=model, prediction_id=prediction_id,
                               estimate=estimate, verify=verify, max_records=max_records,
                               timeout_seconds=timeout_seconds, max_sample_bytes=max_sample_bytes)


@dataclass(frozen=True)
class RecordRemovalResult:
    """Singleton sensitivity of one retained prediction, not additive attribution."""

    data: dict
    _source_root: Path | None = field(default=None, repr=False, compare=False)

    @property
    def frame(self):
        """One row per selected owner; probability changes are fractions."""
        import pandas as pd
        return pd.DataFrame(
            self.data['rows'], columns=[
                'owner_id',
                'snapshot',
                'table',
                'kind',
                'key_type',
                'key',
                'occurrences',
                'estimated_raw_without',
                'estimated_probability_without',
                'estimated_raw_change',
                'estimated_probability_change',
                'verified_raw_without',
                'verified_probability_without',
                'verified_raw_change',
                'verified_probability_change',
                'status',
            ])

    def export(self, path):
        """Write a new JSON file containing results and provenance, never weights."""
        path = Path(path).absolute()
        # Identify protected bundles from the destination, never from a loaded
        # result's untrusted path metadata. This also covers resolved aliases.
        for parent in path.resolve().parents:
            if (parent / 'manifest.json').is_file() and (
                    parent / 'inventory.jsonl').is_file():
                raise RecordRemovalError(
                    'protected_destination',
                    'Removal exports must stay outside retained evidence directories'
                )
        if self._source_root is not None:
            path = _export_destination(self._source_root, path)
        payload = _json({
            'result': self.data,
            'sha256': hashlib.sha256(_json(self.data)).hexdigest()
        })
        with path.open('xb') as stream:
            stream.write(payload)
        return path

    @classmethod
    def load(cls, path):
        envelope = _read(Path(path))
        if not isinstance(envelope, dict):
            raise RecordRemovalError('invalid_result',
                                     'Expected a result object')
        data = envelope.get('result')
        if not isinstance(data,
                          dict) or envelope.get('sha256') != hashlib.sha256(
                              _json(data)).hexdigest():
            raise RecordRemovalError('invalid_result', 'Corrupt removal result')
        if data.get('schema') != 'record_removal/v1':
            raise RecordRemovalError('invalid_result',
                                     'Unsupported removal result schema')
        for name in ('prediction_id', 'sample_sha256', 'model_bundle_sha256',
                     'parent_manifest_sha256'):
            try:
                _identifier(data.get(name))
            except (ValueError, TypeError) as error:
                raise RecordRemovalError('invalid_result',
                                         f'Invalid {name}') from error
        if data.get('change') != 'without_minus_original' or not isinstance(
                data.get('rows'), list):
            raise RecordRemovalError('invalid_result',
                                     'Invalid removal result contract')
        return cls(data)


def record_removals(bundle, *, model, prediction_id, estimate, verify,
                    max_records, timeout_seconds, max_sample_bytes):
    """Run bounded CPU scoring without changing the caller's Torch settings."""
    if sys.platform == 'win32':
        raise RecordRemovalError(
            'unsupported_runtime',
            'Record removal requires a qualified Linux CPU runtime; native Windows is not supported'
        )
    _identifier(prediction_id)
    if type(estimate) is not bool:
        raise TypeError('estimate must be a boolean')
    for name, value in (('max_records', max_records), ('max_sample_bytes',
                                                       max_sample_bytes)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if (type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise ValueError('timeout_seconds must be finite and positive')
    if isinstance(verify, (str, bytes)):
        raise TypeError('verify must be an iterable of owner IDs')
    verify = list(dict.fromkeys(_identifier(value) for value in verify))
    if not estimate and not verify:
        raise ValueError('Request estimates or explicit verification owners')
    sample_path = _path(bundle.root, f'samples/{prediction_id}.json')
    if not sample_path.is_file():
        raise RecordRemovalError(
            'sample_unavailable',
            'Original prediction inputs were not retained')
    if sample_path.stat().st_size > max_sample_bytes:
        raise RecordRemovalError('budget_exceeded',
                                 'Retained sample exceeds max_sample_bytes')
    bundle.validate()
    request = {
        'sample': bundle.sample(prediction_id),
        'record': bundle.record(prediction_id),
        'provenance': bundle.manifest['provenance'],
        'prediction_id': prediction_id,
        'estimate': estimate,
        'verify': verify,
        'max_records': max_records,
        'parent_manifest_sha256': _digest(bundle.root / 'manifest.json')
    }
    with tempfile.TemporaryDirectory(prefix='record-removals-') as temporary:
        root = Path(temporary)
        if hasattr(model, '_fitted'):
            from kumo_core.artifacts import stage_model_bundle
            training = model._fitted('record_removals')
            model_dir = stage_model_bundle(training.artifact_paths,
                                           root / 'model')
        else:
            model_dir = Path(model).absolute()
        request['model_dir'] = str(model_dir)
        (root / 'request.json').write_bytes(_json(request))
        # A fresh interpreter avoids fork-after-threads hazards and isolates
        # process-global Torch precision from concurrent prediction requests.
        with (root / 'worker.log').open('wb') as log:
            try:
                completed = subprocess.run([
                    sys.executable, '-m', 'kumo_core.explain.record_removal',
                    str(root / 'request.json'),
                    str(root / 'result.json')
                ], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                           timeout=timeout_seconds, check=False)
            except subprocess.TimeoutExpired as error:
                raise RecordRemovalError(
                    'budget_exceeded',
                    'Removal scoring exceeded timeout_seconds') from error
        if completed.returncode != 0 or not (root / 'result.json').is_file():
            raise RecordRemovalError(
                'worker_failed',
                'The isolated removal worker failed to produce a result')
        response = _read(root / 'result.json')
        if 'error' in response:
            raise RecordRemovalError(**response['error'])
        return RecordRemovalResult(response['result'], bundle.root)
