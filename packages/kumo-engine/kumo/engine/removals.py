# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated native removal scoring and portable declarative results."""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path


class RecordRemovalError(ValueError):
    """A refused removal request, with a stable machine-readable ``code``."""
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode()


def _bytes(path):
    try:
        return Path(path).read_bytes()
    except OSError as error:
        raise RecordRemovalError('invalid_evidence',
                                 f'Cannot read {Path(path).name}') from error


def _digest(path):
    return hashlib.sha256(_bytes(path)).hexdigest()


def _identifier(value):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}',
                                                  value) is None:
        raise RecordRemovalError('invalid_identity',
                                 'Expected a SHA-256 identifier')
    return value


def _read(path, code='invalid_evidence'):
    try:
        return json.loads(Path(path).read_text())
    except (ValueError, OSError) as error:
        raise RecordRemovalError(code,
                                 f'Cannot read {Path(path).name}') from error


def _path(root, relative):
    path = Path(root) / relative
    if (any(parent.is_symlink()
            for parent in (path, *path.parents) if parent != Path(root))
            or not path.resolve().is_relative_to(Path(root).resolve())):
        raise RecordRemovalError('invalid_evidence',
                                 'Evidence path escapes its source')
    return path


def _export_destination(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise RecordRemovalError('protected_destination',
                                 'Export outside the source evidence tree')
    return destination


@dataclass(frozen=True)
class RemovalEvidence:
    """Original prediction inputs and score metadata for fixed-sample removal."""

    root: Path

    @classmethod
    def load(cls, path):
        result = cls(Path(path).resolve())
        result.manifest
        return result

    @cached_property
    def _metadata(self):
        manifest = _read(_path(self.root, 'manifest.json'))
        if (not isinstance(manifest, dict)
                or manifest.get('schema') != 'removal_evidence/v1'
                or manifest.get('complete') is not True):
            raise RecordRemovalError('invalid_evidence',
                                     'Original input retention is incomplete')
        manifest_sha = _digest(_path(self.root, 'manifest.json'))
        if _bytes(_path(self.root, '_SUCCESS')) != manifest_sha.encode():
            raise RecordRemovalError('invalid_evidence',
                                     'Retained manifest changed')
        inventory = _bytes(_path(self.root, 'inventory.jsonl'))
        if hashlib.sha256(inventory).hexdigest() != manifest.get(
                'inventory_sha256'):
            raise RecordRemovalError('invalid_evidence',
                                     'Retained inventory changed')
        entries = {}
        try:
            for line in inventory.splitlines():
                item = json.loads(line)
                relative = item['path']
                if (not isinstance(relative, str) or re.fullmatch(
                        r'(rows|samples)/[0-9a-f]{64}\.json', relative) is None
                        or relative in entries):
                    raise ValueError('Invalid or duplicate inventory path')
                entries[relative] = _identifier(item['sha256'])
        except (ValueError, TypeError, KeyError) as error:
            raise RecordRemovalError('invalid_evidence',
                                     'Malformed retained inventory') from error
        rows = {name[5:] for name in entries if name.startswith('rows/')}
        samples = {name[8:] for name in entries if name.startswith('samples/')}
        if rows != samples or len(rows) != manifest.get('records'):
            raise RecordRemovalError('invalid_evidence',
                                     'Incomplete retained inventory')
        return manifest_sha, entries

    @property
    def manifest(self):
        expected, _ = self._metadata
        content = _bytes(_path(self.root, 'manifest.json'))
        if (hashlib.sha256(content).hexdigest() != expected
                or _bytes(_path(self.root, '_SUCCESS')) != expected.encode()):
            raise RecordRemovalError(
                'invalid_evidence',
                'Retained manifest changed; reopen evidence')
        return json.loads(content)

    def validate(self, prediction_id=None):
        """Validate one prediction, or explicitly audit every retained payload."""
        manifest = self.manifest
        identifiers = ([_identifier(prediction_id)]
                       if prediction_id is not None else [
                           name[5:-5] for name in self._metadata[1]
                           if name.startswith('rows/')
                       ])
        for identifier in identifiers:
            self._prediction(identifier)
        if prediction_id is None:
            expected = set(self._metadata[1]) | {
                'manifest.json', 'inventory.jsonl', '_SUCCESS'
            }
            actual = set()
            for path in self.root.rglob('*'):
                if path.is_symlink():
                    raise RecordRemovalError('invalid_evidence',
                                             'Symlink in retained inputs')
                if path.is_file():
                    actual.add(path.relative_to(self.root).as_posix())
            if actual != expected or _digest(
                    self.root /
                    'inventory.jsonl') != manifest['inventory_sha256']:
                raise RecordRemovalError(
                    'invalid_evidence', 'Unlisted or missing retained payload')
        return {'valid': True, 'records': len(identifiers)}

    def _prediction(self, identifier):
        record = self._payload(f'rows/{identifier}.json')
        sample = self._payload(f'samples/{identifier}.json')
        if (record.get('prediction_id') != identifier
                or record.get('origin') != 'original_forward'
                or sample.get('origin') != 'original_forward' or hashlib.sha256(
                    _json(sample)).hexdigest() != record.get('sample_sha256')):
            raise RecordRemovalError('sample_mismatch',
                                     'Retained sample differs from prediction')
        return record, sample

    def _payload(self, relative):
        expected = self._metadata[1].get(relative)
        if expected is None:
            raise RecordRemovalError('invalid_identity',
                                     'Prediction is not in retained inventory')
        content = _bytes(_path(self.root, relative))
        if hashlib.sha256(content).hexdigest() != expected:
            raise RecordRemovalError('invalid_evidence',
                                     'Retained payload changed')
        try:
            result = json.loads(content)
            if not isinstance(result, dict):
                raise ValueError('Expected retained object')
            return result
        except (ValueError, TypeError) as error:
            raise RecordRemovalError('invalid_evidence',
                                     'Malformed retained payload') from error

    def iter_records(self):
        for name in sorted(self._metadata[1]):
            if name.startswith('rows/'):
                yield self.record(name[5:-5])

    def record(self, prediction_id):
        self.manifest
        return self._payload(f'rows/{_identifier(prediction_id)}.json')

    def sample(self, prediction_id):
        self.manifest
        return self._payload(f'samples/{_identifier(prediction_id)}.json')

    def export(self, destination):
        self.validate()
        destination = _export_destination(self.root, destination)
        shutil.copytree(self.root, destination)
        return self.load(destination)

    def record_removals(self, *, model, prediction_id, method='exact',
                        records=None, diagnostics=False, max_records=1024,
                        timeout_seconds: float = 120,
                        max_sample_bytes=64 * 1024 * 1024):
        """Remove each selected record independently from the retained prediction."""
        return record_removals(self, model=model, prediction_id=prediction_id,
                               method=method, records=records,
                               diagnostics=diagnostics, max_records=max_records,
                               timeout_seconds=timeout_seconds,
                               max_sample_bytes=max_sample_bytes)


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
                'raw_without',
                'probability_without',
                'raw_change',
                'probability_change',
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
        envelope = _read(Path(path), code='invalid_result')
        if not isinstance(envelope, dict):
            raise RecordRemovalError('invalid_result',
                                     'Expected a result object')
        data = envelope.get('result')
        if not isinstance(data, dict):
            raise RecordRemovalError('invalid_result',
                                     'Expected a result object')
        try:
            valid = envelope.get('sha256') == hashlib.sha256(
                _json(data)).hexdigest()
        except (ValueError, TypeError):
            valid = False
        if not valid:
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


def record_removals(bundle, *, model, prediction_id, method, records,
                    diagnostics, max_records, timeout_seconds,
                    max_sample_bytes):
    """Run bounded CPU scoring without changing the caller's Torch settings."""
    if sys.platform != 'linux':
        raise RecordRemovalError(
            'unsupported_runtime',
            'Record removal requires a qualified Linux CPU runtime')
    _identifier(prediction_id)
    if method not in ('exact', 'estimator'):
        raise RecordRemovalError('unsupported_method',
                                 'Choose exact or estimator')
    if type(diagnostics) is not bool:
        raise TypeError('diagnostics must be a boolean')
    for name, value in (('max_records', max_records), ('max_sample_bytes',
                                                       max_sample_bytes)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if (type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise ValueError('timeout_seconds must be finite and positive')
    if isinstance(records, (str, bytes)):
        raise TypeError('records must be an iterable of owner IDs')
    if records is not None:
        records = list(dict.fromkeys(_identifier(value) for value in records))
    sample_path = _path(bundle.root, f'samples/{prediction_id}.json')
    if not sample_path.is_file():
        raise RecordRemovalError(
            'sample_unavailable',
            'Original prediction inputs were not retained')
    if sample_path.stat().st_size > max_sample_bytes:
        raise RecordRemovalError('budget_exceeded',
                                 'Retained sample exceeds max_sample_bytes')
    manifest = bundle.manifest
    record, sample = bundle._prediction(prediction_id)
    request = {
        'sample': sample,
        'record': record,
        'provenance': manifest['provenance'],
        'prediction_id': prediction_id,
        'method': method,
        'records': records,
        'diagnostics': diagnostics,
        'max_records': max_records,
        'parent_manifest_sha256': bundle._metadata[0]
    }
    with tempfile.TemporaryDirectory(prefix='record-removals-') as temporary:
        root = Path(temporary)
        if hasattr(model, '_fitted'):
            from kumo_core.artifacts import stage_model_bundle
            try:
                training = model._fitted('record_removals')
                model_dir = stage_model_bundle(training.artifact_paths,
                                               root / 'model')
            except (ValueError, OSError, KeyError) as error:
                raise RecordRemovalError(
                    'model_mismatch',
                    'Cannot load fitted model artifacts') from error
        else:
            from kumo_core.artifacts import stage_model_bundle

            from kumo.engine.trainer._spec import (
                MANIFEST_FILE,
                read_bundle_artifact_paths,
            )
            model_dir = Path(model).absolute()
            if (model_dir / MANIFEST_FILE).is_file():
                try:
                    paths, _ = read_bundle_artifact_paths(model_dir)
                    model_dir = stage_model_bundle(paths, root / 'model')
                except (ValueError, OSError, KeyError) as error:
                    raise RecordRemovalError(
                        'model_mismatch',
                        'Cannot load saved model bundle') from error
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
