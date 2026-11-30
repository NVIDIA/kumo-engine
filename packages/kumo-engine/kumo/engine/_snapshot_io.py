# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from kumo_core.artifacts import PROVENANCE_FILE
from kumo_core.io.artifact import ArtifactFile
from kumo_core.io.transfer import TransferWork
from kumo_core.io.transfer import check_cancelled as _stopped
from pyarrow.fs import FileSystem

_FORMAT = 1
_MANIFEST = 'kumo_snapshot.json'
_INDEX_MANIFEST = '_MANIFEST.json'
_RANGE_BYTES = 64 << 20
_CHUNK = 8 << 20
_KEY = re.compile('[0-9a-f]{64}')
_GENERATION = re.compile('[0-9a-f]{32}')
_EXPORT_IDENTITY = '.kumo_export'
_DONE = '_DONE'
_ABANDONED_SECONDS = 24 * 3600

logger = logging.getLogger(__name__)


def _location(connector: Any, path: str) -> Tuple[FileSystem, str]:
    from kumo.engine.connector import file_store

    store = file_store(connector, path)
    if store is None:
        raise NotImplementedError(
            f'{type(connector).__name__} cannot hold a snapshot export; use '
            'an S3, GCS or file connector.')
    return store


def _files(filesystem: FileSystem) -> Any:
    from kumo_core.object_store_sink import _ArrowExportFiles

    return _ArrowExportFiles(filesystem, None)


def _check_key(graph_key: Any, data_version: Any, snapshot_id: Any) -> None:
    from kumo.engine.graph import _snapshot_id

    if not (isinstance(graph_key, str) and isinstance(data_version, str)
            and _KEY.fullmatch(graph_key) and _KEY.fullmatch(data_version)
            and snapshot_id == _snapshot_id(graph_key, data_version)):
        raise ValueError(f'{snapshot_id!r} is not a snapshot id.')


def _transfer(connector: Any, path: str, items: Sequence[Any],
              sizes: Sequence[int], work: Callable[..., Any] | TransferWork[Any, Any],
              action: str) -> List[Any]:
    from kumo_core.io.transfer import transfer_files

    return transfer_files(lambda: _location(connector, path)[0], items,
                          sizes, work, action)


def _read_json(filesystem: FileSystem, path: str) -> Optional[Any]:
    try:
        return json.loads(_files(filesystem).read_text(path))
    except FileNotFoundError:
        return None


def _read_bytes(filesystem: FileSystem, path: str) -> bytes:
    with filesystem.open_input_stream(path) as reader:
        return reader.readall()


def _listed_sizes(index_manifest: bytes) -> Dict[str, int]:
    return {
        entry['rel_path']: int(entry['size_bytes'])
        for entry in json.loads(index_manifest)['files']
    }


def _open_output(filesystem: FileSystem, path: str, size: int) -> Any:
    from kumo_core.object_store_sink import open_sized

    _files(filesystem).makedirs(path.rsplit('/', 1)[0])
    return open_sized(filesystem, path, size)


def _write(filesystem: FileSystem, path: str, payload: bytes) -> None:
    with _open_output(filesystem, path, len(payload)) as writer:
        writer.write(payload)


def _fingerprint(index_manifest: bytes) -> str:
    return hashlib.sha256(index_manifest).hexdigest()


def _snapshot_manifest(snapshot: Any) -> bytes:
    from kumo.engine._manifest import (
        RECONSTRUCTED,
        SnapshotManifest,
        SnapshotParents,
        manifest_bytes,
    )
    try:
        return (Path(snapshot.index_path) / PROVENANCE_FILE).read_bytes()
    except OSError:
        return manifest_bytes(
            SnapshotManifest(id=snapshot.id,
                             parents=SnapshotParents(source_tables={}),
                             **RECONSTRUCTED))


def export_location(snapshot: Any, path: str) -> str:
    graph_key, data_version = snapshot._graph_key, snapshot._data_version
    _check_key(graph_key, data_version, snapshot.id)
    return f"{path.rstrip('/')}/{graph_key}/{data_version[:16]}"


def store(snapshot: Any, settings: Any) -> None:
    from kumo.engine._manifest import SnapshotManifest
    from kumo.engine._mlops import snapshot_path

    try:
        settings.locate(Path(snapshot.index_path) / PROVENANCE_FILE,
                        SnapshotManifest, snapshot_path(snapshot))
        connector = settings.root.connector
        path = settings.root.location('snapshots')
        filesystem, root = _location(connector,
                                     export_location(snapshot, path))
        try:
            marker = _read_json(filesystem, f'{root}/{_MANIFEST}')
        except ValueError:
            marker = None
        if not (isinstance(marker, dict) and marker.get('format') == _FORMAT
                and marker.get('snapshot_id') == snapshot.id):
            export(snapshot, connector, path)
    except Exception as error:
        raise RuntimeError(f"Could not store snapshot {snapshot.id} under the "
                           f"artifact root: {error}") from error


def export(
    snapshot: Any, connector: Any, path: str, *,
    on_file_uploaded: Callable[[str, ArtifactFile], None] | None = None,
) -> str:
    """Export a graph with optional per-file upload notifications.

    Args:
        snapshot: Completed producer-local graph.
        connector: Shared-storage connector.
        path: Connector-relative snapshot export parent.
        on_file_uploaded: Called after successful upload close, outside upload retries.
    Returns:
        Committed connector-relative snapshot export location.
    Raises:
        OSError: If upload fails after retries.
        Exception: Propagates notification failures without retrying completed uploads.
    """
    from diskgraph import snapshot_range_checksums
    from kumo.engine._provenance import environment
    source = Path(snapshot.index_path)
    graph_key, data_version = snapshot._graph_key, snapshot._data_version
    location = export_location(snapshot, path)
    snapshot_manifest = _snapshot_manifest(snapshot)
    if _holds_copy(connector, location, snapshot.id, source,
                   snapshot_manifest):
        logger.info('%s already holds an identical export of snapshot %s; '
                    'reused it', location, snapshot.id)
        return location
    index_manifest = (source / _INDEX_MANIFEST).read_bytes()
    sizes = _listed_sizes(index_manifest)
    generation = uuid.uuid4().hex
    filesystem, root = _location(connector, location)
    base = f'{root}/{generation}'

    def upload(client: FileSystem, name: str,
               stop: threading.Event) -> ArtifactFile | None:
        size = sizes[name]
        digest = hashlib.sha256() if on_file_uploaded is not None else None
        with open(source / name, 'rb', buffering=0) as reader, _open_output(
                client, f'{base}/index/{name}', size) as writer:
            for offset in range(0, size, _CHUNK):
                _stopped(stop)
                chunk = reader.read(min(_CHUNK, size - offset))
                if len(chunk) != min(_CHUNK, size - offset):
                    raise OSError(f'{source / name} changed while it was '
                                  'exported')
                writer.write(chunk)
                if digest is not None:
                    digest.update(chunk)
        return (None if digest is None else
                ArtifactFile(f'index/{name}', size, digest.hexdigest()))

    def uploaded(entry: ArtifactFile | None) -> None:
        if on_file_uploaded is not None and entry is not None:
            on_file_uploaded(base, entry)

    names = sorted(sizes, key=lambda name: -sizes[name])
    work = upload if on_file_uploaded is None else TransferWork(upload, uploaded)
    with ThreadPoolExecutor(1) as pool:
        checksums = pool.submit(snapshot_range_checksums, str(source),
                                _RANGE_BYTES)
        _transfer(connector, location, names,
                  [sizes[name] for name in names],
                  work,
                  'export')
        crc32 = checksums.result()
    _write(filesystem, f'{base}/index/{_INDEX_MANIFEST}', index_manifest)
    _write(filesystem, f'{base}/{PROVENANCE_FILE}', snapshot_manifest)
    if on_file_uploaded is not None:
        for name, payload in ((f'index/{_INDEX_MANIFEST}', index_manifest),
                              (PROVENANCE_FILE, snapshot_manifest)):
            on_file_uploaded(base, ArtifactFile(name, len(payload),
                                               hashlib.sha256(payload).hexdigest()))
    marker = {
        'format': _FORMAT,
        'snapshot_id': snapshot.id,
        'generation': generation,
        'graph_key': graph_key,
        'data_version': data_version,
        'index_manifest': _fingerprint(index_manifest),
        'graph_config': snapshot.graph_config,
        'environment': environment().to_dict(),
        'range_bytes': _RANGE_BYTES,
        'crc32': crc32,
    }
    _commit(filesystem, root, generation, json.dumps(marker).encode())
    try:
        (source / _EXPORT_IDENTITY).write_text(export_identity(marker))
    except OSError:
        pass
    return location


def _holds_copy(connector: Any, location: str, snapshot_id: str,
                index: Path, snapshot_manifest: bytes) -> bool:
    from kumo_core.object_store_sink import file_sizes

    try:
        root, manifest = read(connector, location)
        if (manifest.get('snapshot_id') != snapshot_id
                or not holds_export(index, manifest)):
            return False
        filesystem, _ = _location(connector, location)
        remote = file_sizes(filesystem, root)
        listed = _listed_sizes((index / _INDEX_MANIFEST).read_bytes())
        if (_DONE not in remote
                or f'index/{_INDEX_MANIFEST}' not in remote) or any(
                    remote.get(f'index/{name}') != size
                    for name, size in listed.items()):
            return False
        return _read_bytes(filesystem,
                           f'{root}/{PROVENANCE_FILE}') == snapshot_manifest
    except Exception:
        return False


def _commit(filesystem: FileSystem, root: str, generation: str,
            marker: bytes) -> None:
    if filesystem.type_name == 'local':
        staged = f'{root}/{generation}/{_MANIFEST}'
        _write(filesystem, staged, marker)
        filesystem.move(staged, f'{root}/{_MANIFEST}')
    else:
        _write(filesystem, f'{root}/{_MANIFEST}', marker)
    _write(filesystem, f'{root}/{generation}/{_DONE}', b'')
    _clean(filesystem, root)


def _clean(filesystem: FileSystem, root: str) -> None:
    from pyarrow.fs import FileSelector, FileType

    try:
        newest: Dict[str, float] = {}
        done = set()
        for info in filesystem.get_file_info(
                FileSelector(root, recursive=True, allow_not_found=True)):
            name, _, rest = info.path[len(root) + 1:].partition('/')
            if (not rest or info.type is not FileType.File
                    or not _GENERATION.fullmatch(name)):
                continue
            mtime = info.mtime.timestamp() if info.mtime else time.time()
            newest[name] = max(newest.get(name, 0.0), mtime)
            if rest == _DONE:
                done.add(name)
        marker = _read_json(filesystem, f'{root}/{_MANIFEST}') or {}
        keep = marker.get('generation')
        stale = time.time() - _ABANDONED_SECONDS
        for name, mtime in newest.items():
            if name != keep and (name in done or mtime < stale):
                filesystem.delete_dir(f'{root}/{name}')
    except Exception as error:
        logger.warning('Could not remove old snapshot exports under %s: %s',
                       root, error)


def _corrupt(path: str, detail: str) -> ValueError:
    return ValueError(f'The snapshot export at {path} is corrupt ({detail}); '
                      'delete it and run GraphSnapshot.export again.')


def read(connector: Any, path: str) -> Tuple[str, dict]:
    filesystem, root = _location(connector, path)
    try:
        manifest = _read_json(filesystem, f'{root}/{_MANIFEST}')
    except ValueError as error:
        raise _corrupt(path, f'unreadable {_MANIFEST}: {error}') from error
    if manifest is None:
        raise FileNotFoundError(
            f'No snapshot export at {root} (no {_MANIFEST}); check the path.')
    if not isinstance(manifest, dict):
        raise _corrupt(path, 'manifest is not a JSON object')
    if manifest.get('format') != _FORMAT:
        raise ValueError(
            f"Snapshot export at {path} has format "
            f"{manifest.get('format')!r}, not {_FORMAT}; load it with the "
            f"kumo-engine that exported it.")
    _check_key(manifest.get('graph_key'), manifest.get('data_version'),
               manifest.get('snapshot_id'))
    span, crcs = manifest.get('range_bytes'), manifest.get('crc32')
    generation = manifest.get('generation')
    if (type(span) is not int or span <= 0 or not isinstance(crcs, dict)
            or not isinstance(manifest.get('index_manifest'), str)
            or not isinstance(manifest.get('graph_config'), dict)
            or not isinstance(generation, str)
            or not _GENERATION.fullmatch(generation)):
        raise _corrupt(path, 'malformed manifest')
    return f'{root}/{generation}', manifest


def export_identity(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(
        [manifest['range_bytes'], manifest['crc32'],
         manifest['index_manifest']], sort_keys=True).encode()).hexdigest()


def holds_export(index: Path, manifest: dict) -> bool:
    from diskgraph import snapshot_range_checksums

    identity = export_identity(manifest)
    try:
        return (index / _EXPORT_IDENTITY).read_text() == identity
    except FileNotFoundError:
        pass
    if snapshot_range_checksums(str(index),
                                manifest['range_bytes']) != manifest['crc32']:
        return False
    (index / _EXPORT_IDENTITY).write_text(identity)
    return True


def _download(root: str, staging: Path, client: FileSystem,
              item: Tuple[str, int, int], stop: threading.Event) -> None:
    name, offset, length = item
    with (client.open_input_file(f'{root}/index/{name}') as reader,
          open(staging / name, 'r+b') as writer):
        # Each range has its own stream, so parallel seeks cannot change
        # another range's position. Binary writes preserve Windows bytes.
        writer.seek(offset)
        for start in range(offset, offset + length, _CHUNK):
            _stopped(stop)
            want = min(_CHUNK, offset + length - start)
            chunk = reader.read_at(want, start)
            if len(chunk) != want:
                raise ValueError(f'{name} is truncated')
            writer.write(chunk)
        writer.flush()
        getattr(os, 'fdatasync', os.fsync)(writer.fileno())


def _index_files(
        path: str, root: str, manifest: dict, connector: Any
) -> Tuple[bytes, List[Tuple[str, int]], Optional[bytes]]:
    from kumo_core.sources.layout import confined

    filesystem, _ = _location(connector, path)
    index_manifest = _read_bytes(filesystem, f'{root}/index/{_INDEX_MANIFEST}')
    if _fingerprint(index_manifest) != manifest['index_manifest']:
        raise _corrupt(path, f'{_INDEX_MANIFEST} is not the exported one')
    try:
        files = [(confined(entry['rel_path']), int(entry['size_bytes']))
                 for entry in json.loads(index_manifest)['files']]
    except Exception as error:
        raise _corrupt(path, f'bad {_INDEX_MANIFEST}: {error}') from error
    if len({name for name, _ in files}) != len(files):
        raise _corrupt(path, f'{_INDEX_MANIFEST} lists a file twice')
    try:
        snapshot_manifest = _read_bytes(filesystem, f'{root}/{PROVENANCE_FILE}')
    except FileNotFoundError:
        snapshot_manifest = None
    return index_manifest, files, snapshot_manifest


def exported_build_id(connector: Any, path: str, root: str) -> Optional[str]:
    """Read native identity to find an already imported build before copying."""
    filesystem, _ = _location(connector, path)
    try:
        metadata = json.loads(_read_bytes(filesystem, f'{root}/index/index_metadata.json'))
    except ValueError:
        return None  # The normal load reports the native compatibility error.
    return metadata.get('index_build_id') if isinstance(metadata, dict) else None


def load_into(connector: Any, path: str, root: str, manifest: dict,
              target: Path, *, prefetched: Path | None = None) -> None:
    """Install a snapshot using verified prefetched files and missing remote ranges.

    Args:
        connector: Shared-storage connector.
        path: Export location for authentication and errors.
        root: Resolved committed generation directory.
        manifest: Complete snapshot export metadata.
        target: Local native import destination.
        prefetched: Files downloaded during upload, or None for a normal load.
    Raises:
        ValueError: If native integrity or exported checksums differ.
        OSError: If allocation, transfer, or installation fails.
    """
    from kumo_core.diskgraph.snapshot import (
        DiskgraphIngestResult,
        write_diskgraph_success_marker,
    )
    from kumo_core.io.filesystem import fsync_directory
    from kumo_core.sources.transfer import discard_destination

    span = manifest['range_bytes']
    index_manifest, files, snapshot_manifest = _index_files(
        path, root, manifest, connector)
    staging = target.with_name(f'{target.name}.loading')
    discard_destination(str(target))
    discard_destination(str(staging))
    try:
        warmed = {}
        if prefetched is not None:
            for name, size in files:
                source = prefetched / name
                if source.is_file() and source.stat().st_size == size:
                    warmed[name] = source
        _allocate(staging, [(name, size) for name, size in files if name not in warmed])
        for name, source in warmed.items():
            (staging / name).parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, staging / name)
        ranges = sorted(((name, offset, min(span, size - offset))
                         for name, size in files
                         if name not in warmed
                         for offset in range(0, size, span)),
                        key=lambda item: -item[2])
        try:
            _transfer(connector, path, ranges, [item[2] for item in ranges],
                      partial(_download, root, staging), 'load')
        except ValueError as error:
            raise _corrupt(path, str(error)) from error
        (staging / _INDEX_MANIFEST).write_bytes(index_manifest)
        write_diskgraph_success_marker(str(staging),
                                       DiskgraphIngestResult.for_index(target))
        _verify(path, staging, manifest)
        _check_readable(staging, manifest)
        (staging / _EXPORT_IDENTITY).write_text(export_identity(manifest))
        if snapshot_manifest is not None:
            (staging / PROVENANCE_FILE).write_bytes(snapshot_manifest)
        for directory in sorted({(staging / name).parent
                                 for name, _ in files} | {staging}):
            fsync_directory(directory)
        os.rename(staging, target)
        fsync_directory(target.parent)
    except BaseException:
        discard_destination(str(staging))
        raise


def _allocate(staging: Path, files: List[Tuple[str, int]]) -> None:
    staging.mkdir(parents=True)
    needed = sum(size for _, size in files)
    if shutil.disk_usage(staging).free < needed:
        raise OSError(f'Loading this snapshot needs {needed} free bytes '
                      f'in {staging}.')
    for name, size in files:
        (staging / name).parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(staging / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        try:
            if size and hasattr(os, 'posix_fallocate'):
                os.posix_fallocate(fd, 0, size)
            elif size:  # macOS has no posix_fallocate.
                os.ftruncate(fd, size)
        finally:
            os.close(fd)


def _verify(path: str, staging: Path, manifest: dict) -> None:
    from diskgraph import (
        DiskgraphCorruptionError,
        snapshot_range_checksums,
        verify_snapshot_integrity,
    )

    span = manifest['range_bytes']
    try:
        verify_snapshot_integrity(str(staging))
        loaded = snapshot_range_checksums(str(staging), span)
    except DiskgraphCorruptionError as error:
        raise _corrupt(path, str(error)) from error
    for name, crcs in sorted(loaded.items()):
        expected = manifest['crc32'].get(name)
        if crcs != expected:
            offset = next((index * span for index, crc in enumerate(crcs)
                           if not expected or index >= len(expected)
                           or crc != expected[index]), 0)
            raise _corrupt(path,
                           f'{name} failed its checksum at offset {offset}')


def _check_readable(index: Path, manifest: dict) -> None:
    from diskgraph import SamplerEngine

    try:
        SamplerEngine(str(index), num_threads=1)
    except Exception as error:
        built = (manifest.get('environment') or {}).get('kumo_engine')
        raise RuntimeError(
            f'This DiskGraph cannot open the snapshot exported by kumo-engine '
            f'{built} ({error}); load it with that kumo-engine.') from error
