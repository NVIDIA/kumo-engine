# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""A model's dependencies, recorded at fit and resolved at predict."""

import hashlib
import importlib
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import (
    Any,
    Callable,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
)

from kumo_core.artifacts import PROVENANCE_FILE

from kumo.engine._manifest import (
    AssetManifest,
    Dependency,
    ModelManifest,
    manifest_bytes,
    read_manifest,
    stamp,
)

Location = Union[str, Tuple[Any, str]]
Hint = Callable[[str, str], str]
_READERS = (('@', 'SnowflakeConnector'), ('/Volumes/', 'DatabricksConnector'),
            ('s3://', 'S3Connector'), ('gs://', 'GCSConnector'),
            ('abfss://', 'ADLSConnector'))

_LOCATIONS: ContextVar[Tuple[Location, ...]] = ContextVar(
    'kumo_asset_locations', default=())
_HINT: ContextVar[Optional[Hint]] = ContextVar('kumo_asset_hint',
                                               default=None)


@contextmanager
def asset_locations(locations: Sequence[Location],
                    hint: Optional[Hint] = None) -> Iterator[None]:
    r"""Asset roots to look in first, and how to hint at a missing reader."""
    token = _LOCATIONS.set((*locations, *_LOCATIONS.get()))
    hinted = _HINT.set(hint or _HINT.get())
    try:
        yield
    finally:
        _HINT.reset(hinted)
        _LOCATIONS.reset(token)


class Asset(Protocol):
    r"""A content-addressed file or directory a model predicts with."""

    asset_kind: str
    name: str
    version: Optional[str]

    def fingerprint(self) -> str:
        ...

    def files(self) -> Mapping[str, Path]:
        ...


class MissingDependencyError(RuntimeError):
    r"""A model's dependency is in none of the places looked in."""


class FileAsset:
    r"""A plain file, or a directory of files."""
    def __init__(self, asset_kind: str, name: str, path: Union[str, Path],
                 version: Optional[str] = None) -> None:
        self.asset_kind, self.name, self.version = asset_kind, name, version
        self.path = Path(path)

    def files(self) -> Mapping[str, Path]:
        if self.path.is_file():
            return {self.path.name: self.path}
        return {
            path.relative_to(self.path).as_posix(): path
            for path in sorted(self.path.rglob('*'))
            if path.is_file() and path.name != PROVENANCE_FILE
        }

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for name, path in sorted(self.files().items()):
            digest.update(f'{name}\0{path.stat().st_size}\0'.encode())
            with open(path, 'rb') as handle:
                for block in iter(lambda: handle.read(1 << 20), b''):
                    digest.update(block)
        return digest.hexdigest()

    @classmethod
    def load(cls, directory: Path, dependency: Dependency) -> 'FileAsset':
        files = [
            path for path in directory.iterdir()
            if path.is_file() and path.name != PROVENANCE_FILE
        ]
        return cls(str(dependency.asset_kind), dependency.name,
                   files[0] if len(files) == 1 else directory,
                   dependency.version)


def predictor(entry_point: str) -> Dependency:
    return Dependency(kind='predictor', name=entry_point)


def package(name: str, version: str, extras: Sequence[str]) -> Dependency:
    return Dependency(kind='package', name=name, version=version,
                      extras=list(extras))


def entry_point(value: Any) -> str:
    cls = type(value)
    return f'{cls.__module__}:{cls.__qualname__}'


def imported(entry: str) -> Any:
    module, _, name = entry.partition(':')
    value: Any = importlib.import_module(module)
    for part in name.split('.'):
        value = getattr(value, part)
    return value


class Dependencies:
    r"""Records a fit's dependencies and resolves a model's assets."""
    def __init__(self, records: Sequence[Dependency] = (),
                 settings: Any = None) -> None:
        self.records: List[Dependency] = list(records)
        self.errors: List[BaseException] = []
        self._settings = settings
        self._locations = list(_LOCATIONS.get())
        self._hint = _HINT.get()

    @classmethod
    def of(cls, manifest: Optional[ModelManifest],
           settings: Any = None) -> 'Dependencies':
        return cls((manifest and manifest.dependencies) or (), settings)

    def add(self, dependency: Dependency) -> Dependency:
        self.records.append(dependency)
        return dependency

    def require(self, asset: Asset) -> Dependency:
        sha256 = asset.fingerprint()
        location = None
        settings = self._settings
        if settings is not None and settings.wants('model'):
            try:
                location = _store(asset, sha256, settings)
            except Exception as error:
                self.errors.append(error)
        return self.add(
            Dependency(kind='asset', name=asset.name, version=asset.version,
                       asset_kind=asset.asset_kind, sha256=sha256,
                       entry_point=entry_point(asset), packing='external',
                       location=location))

    def assets(self, asset_kind: str) -> List[Dependency]:
        return [
            record for record in self.records
            if record.kind == 'asset' and record.asset_kind == asset_kind
        ]

    def resolve(self, asset_kind: str, name: str) -> Path:
        r"""A local directory holding the asset, checked by sha256."""
        record = next((record for record in self.assets(asset_kind)
                       if record.name == name), None)
        if record is None:
            raise MissingDependencyError(
                f'The model has no {asset_kind} dependency named {name!r}.')
        tried = []
        for connector, path in self.candidates(record):
            tried.append(str(path))
            try:
                directory = _fetch(connector, path, str(record.sha256))
            except (FileNotFoundError, OSError, ValueError):
                continue
            if directory is not None and _verified(directory, record):
                return directory
        location = record.location or ''
        reader = next(
            (name
             for prefix, name in _READERS if location.startswith(prefix) or (
                 prefix == 'abfss://' and location.lower().startswith(prefix))),
            None)
        if reader is not None and self._hint is not None:
            raise MissingDependencyError(
                f"Cannot read {asset_kind} {name!r} (sha256 {record.sha256}) "
                f"at {location}: {self._hint(reader, location)}.")
        raise MissingDependencyError(
            f"The model needs {asset_kind} {name!r} (sha256 "
            f"{record.sha256}), which is in none of "
            f"{tried or 'no configured locations'}; predict in a kumo.mlops "
            f"block whose artifact root holds it.")

    def candidates(self, record: Dependency) -> List[Tuple[Any, str]]:
        from kumo.engine.connector import connector_for_root

        relative = f'{record.asset_kind}/{record.sha256}'
        found: List[Tuple[Any, str]] = []
        for location in self._locations:
            if isinstance(location, str):
                found.append((connector_for_root(location), relative))
            else:
                connector, path = location
                found.append((connector, f"{path.rstrip('/')}/{relative}"))
        if record.location and not record.location.startswith('@'):
            parent, _, leaf = record.location.rstrip('/').rpartition('/')
            try:
                found.append((connector_for_root(parent or '/'), leaf))
            except ValueError:
                pass
        settings = self._settings
        if settings is not None:
            found.append((settings.root.connector,
                          settings.root.location(f'assets/{relative}')))
            if record.location and reads(settings.root.connector,
                                         record.location):
                found.append((settings.root.connector, record.location))
        return found


def reads(connector: Any, location: str) -> bool:
    r"""Whether ``connector`` reads the stored ``location`` itself."""
    from kumo.engine.connector import (
        ADLSConnector,
        FileConnector,
        GCSConnector,
        S3Connector,
        is_file_destination,
    )

    if isinstance(connector, ADLSConnector):
        if not location.lower().startswith('abfss://'):
            return False
        try:
            connector.sink_backend._resolved_directory(connector, location)
        except ValueError:
            return False
        return True
    for kind, prefix in ((S3Connector, 's3://'), (GCSConnector, 'gs://'),
                         (FileConnector, None)):
        if isinstance(connector, kind):
            return prefix is not None and location.startswith(prefix)
    return (location.startswith(('@', '/Volumes/'))
            and is_file_destination(connector, location))


def stored_roots(manifest: Optional[ModelManifest],
                 accepts: Callable[[str], bool]) -> List[str]:
    return sorted({
        record.location.rsplit('/', 2)[0]
        for record in Dependencies.of(manifest).records
        if record.location and accepts(record.location)
    })


def connector_roots(manifest: Optional[ModelManifest],
                    connector: Any) -> List[Tuple[Any, str]]:
    r"""The asset roots of ``manifest`` that ``connector`` reads."""
    if connector is None:
        return []
    return [(connector, root) for root in stored_roots(
        manifest, lambda location: reads(connector, location))]


@contextmanager
def assets_through(connector: Any, bundle: Union[str, Path],
                   hint: Hint) -> Iterator[None]:
    r"""Resolves ``bundle``'s stored assets through ``connector`` too."""
    from kumo.engine.trainer._provenance import read_provenance

    with asset_locations(
            connector_roots(read_provenance(Path(bundle)), connector), hint):
        yield


def _store(asset: Asset, sha256: str, settings: Any) -> Optional[str]:
    from kumo_core.object_store_sink import _prepared

    from kumo.engine.connector import file_store

    relative = f'assets/{asset.asset_kind}/{sha256}'
    try:
        filesystem, root = file_store(settings.root.connector,
                                      settings.root.location(relative))
        root = root.rstrip('/')
        marker = f'{root}/{PROVENANCE_FILE}'
        if filesystem.get_file_info(marker).is_file:
            return settings.root.uri(relative)
        _prepared(filesystem, root)
        files = list(asset.files().items())

        def _upload(item: Tuple[str, Path]) -> None:
            name, path = item
            with open(path, 'rb') as reader, \
                    filesystem.open_output_stream(f'{root}/{name}') as writer:
                shutil.copyfileobj(reader, writer, 1 << 20)

        if len(files) > 1:
            from kumo.engine._artifact_transfer import (
                artifact_transfer_workers,
            )

            workers = min(artifact_transfer_workers(), len(files))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_upload, files))
        else:
            for item in files:
                _upload(item)
        location = settings.root.uri(relative)
        with filesystem.open_output_stream(marker) as writer:
            writer.write(manifest_bytes(_manifest(asset, sha256, location)))
        return location
    except Exception as error:
        raise RuntimeError(
            f"Could not store {asset.asset_kind} {asset.name!r} under the "
            f"artifact root: {error}") from error


def _manifest(asset: Asset, sha256: str, location: str) -> AssetManifest:
    return AssetManifest(id=sha256, location=location,
                         asset_kind=asset.asset_kind,
                         name=asset.name, version=asset.version,
                         format=entry_point(asset),
                         source=str(getattr(asset, 'path', '') or '') or None,
                         **stamp())


def _fetch(connector: Any, path: str, sha256: str) -> Optional[Path]:
    from pyarrow.fs import FileSelector, FileType, LocalFileSystem

    from kumo.engine.connector import file_store

    store = file_store(connector, path)
    if store is None:
        return None
    filesystem, root = store
    root = root.rstrip('/')
    if filesystem.get_file_info(
            f'{root}/{PROVENANCE_FILE}').type != FileType.File:
        return None
    if isinstance(filesystem, LocalFileSystem):
        return Path(root)
    cache = os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache'
    target = Path(cache) / 'kumo' / 'assets' / sha256
    if (target / PROVENANCE_FILE).is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=f'.{sha256}-', dir=target.parent))
    try:
        entries = [
            info for info in filesystem.get_file_info(
                FileSelector(root, recursive=True))
            if info.type == FileType.File
        ]

        def _download(info: Any) -> None:
            local = partial / info.path[len(root) + 1:]
            local.parent.mkdir(parents=True, exist_ok=True)
            with filesystem.open_input_stream(info.path) as reader, \
                    open(local, 'wb') as writer:
                shutil.copyfileobj(reader, writer, 1 << 20)

        if len(entries) > 1:
            from kumo.engine._artifact_transfer import (
                artifact_transfer_workers,
            )

            workers = min(artifact_transfer_workers(), len(entries))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_download, entries))
        else:
            for info in entries:
                _download(info)
        try:
            partial.rename(target)
        except OSError:
            if not (target / PROVENANCE_FILE).is_file():
                raise
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    return target


def _verified(directory: Path, record: Dependency) -> bool:
    stored = read_manifest(directory / PROVENANCE_FILE, AssetManifest)
    if stored is None or stored.id != record.sha256:
        return False
    return bool(loaded(directory, record).fingerprint() == record.sha256)


def loaded(directory: Path, record: Dependency) -> Any:
    return imported(record.entry_point or '').load(directory, record)
