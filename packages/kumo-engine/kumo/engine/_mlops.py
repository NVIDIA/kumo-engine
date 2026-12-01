# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import contextlib
import contextvars
import os
import posixpath
import re
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import (
    Any,
    FrozenSet,
    Iterable,
    Iterator,
    Literal,
    Optional,
    Tuple,
    Type,
    Union,
)

from kumo.engine._manifest import KINDS, M, read_manifest, write_manifest
from kumo.engine.storage import ArtifactRootLike, ArtifactStore
from kumoapi.plugin import ModelRegistryLocation, check_model_alias


@dataclass(frozen=True)
class MLOps:
    r"""MLOps settings.

    Args:
        artifact_root: a URI, local path, ``(connector, path)`` pair, or ArtifactStore.
        registry: where each fit registers its model, through the tracker.
        store: artifact kinds to store; ``True`` for all, ``False`` none.
        on_error: ``'warn'`` or ``'raise'`` when MLOps fails.
    """

    artifact_root: ArtifactRootLike | ArtifactStore
    tracking: Any = field(default=None, kw_only=True)
    registry: Any = field(default=None, kw_only=True)
    store: Union[bool, Iterable[str]] = field(default=True, kw_only=True)
    on_error: Literal['warn', 'raise'] = field(default='warn', kw_only=True)
    root: ArtifactStore = field(init=False, repr=False, compare=False)
    kinds: FrozenSet[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.on_error not in ('warn', 'raise'):
            raise ValueError(f"on_error must be 'warn' or 'raise', not "
                             f"{self.on_error!r}.")
        root = (self.artifact_root if isinstance(self.artifact_root, ArtifactStore)
                else ArtifactStore(self.artifact_root))
        kinds = (frozenset(KINDS) if self.store is True else
                 frozenset() if self.store is False else frozenset(self.store))
        unknown = sorted(kinds - set(KINDS))
        if unknown:
            raise ValueError(f'Unknown store kinds {unknown}; choose from '
                             f'{list(KINDS)}.')
        if kinds:
            _require_writable(root)
        from kumo.engine._tracking import as_tracking

        tracker = as_tracking(self.tracking)
        if self.registry is not None:
            self._check_registry(tracker)
        if tracker is not None:
            tracker.check(self.registry)
        object.__setattr__(self, 'root', root)
        object.__setattr__(self, 'kinds', kinds)

    def _check_registry(self, tracker: Any) -> None:
        from kumo.engine.trainer.output_config import (
            ModelOutputConfig,
            check_model_location,
        )

        registry = self.registry
        if not isinstance(registry, ModelRegistryLocation):
            raise TypeError(
                f'registry takes a ModelRegistryLocation, not '
                f'{type(registry).__name__}; the tracker registers it.')
        if registry.alias is not None:
            check_model_alias(registry.alias)
        if tracker is not None and tracker.log_model is not None:
            if registry.version is not None:
                raise ValueError('the tracker assigns registered model '
                                 'versions; leave ModelRegistryLocation.version unset.')
            return
        connector = None if tracker is None else tracker.connector
        if connector is None:
            raise ValueError(
                'registry= needs tracking=MlflowTracking(...) or '
                'SnowflakeTracking(connector, ...).')
        check_model_location(ModelOutputConfig(connector, location=registry))

    def snapshot_uri(self, snapshot: Any) -> str:
        r"""Where a `GraphSnapshot`, or a snapshot id, is stored."""
        return self.root.uri(snapshot_path(snapshot))

    def wants(self, kind: str) -> bool:
        return kind in self.kinds

    def locate(self, path: Path, kind: Type[M], relative: str) -> Optional[M]:
        r"""Sets the manifest at ``path`` to say it is at ``relative``."""
        location = self.root.uri(relative)
        manifest = read_manifest(path, kind)
        if manifest is not None and manifest.location != location:
            manifest = replace(manifest, location=location)
            write_manifest(path, manifest)
        return manifest


def _require_writable(root: ArtifactStore) -> None:
    from uuid import uuid4

    from kumo.engine.connector import file_store

    store = file_store(root.connector,
                       root.location(f'.kumo-write-check-{uuid4().hex}'))
    if store is None:
        return
    filesystem, probe = store
    try:
        if filesystem.type_name == 'local':
            _require_local_writable(probe)
        else:
            _write_and_delete(filesystem, root.connector, probe)
    except Exception as error:
        raise PermissionError(
            f'kumo.MLOps cannot write under artifact_root {root.uri("")!r} '
            f'({type(error).__name__}: {error}); grant write and delete '
            f'rights or pick another root.') from error


def _require_local_writable(probe: str) -> None:
    existing = posixpath.dirname(probe)
    while not os.path.exists(existing):
        existing = posixpath.dirname(existing)
    if not os.access(existing, os.W_OK | os.X_OK):
        raise PermissionError(f'{existing} is not writable')


def _write_and_delete(filesystem: Any, connector: Any, probe: str) -> None:
    try:
        filesystem.open_output_stream(probe).close()
    except FileNotFoundError:
        filesystem.create_dir(posixpath.dirname(probe), recursive=True)
        filesystem.open_output_stream(probe).close()
    delete = getattr(connector.sink_backend, 'delete_file', None)
    if delete is None:
        filesystem.delete_file(probe)
    else:
        delete(connector, probe)


_CURRENT: contextvars.ContextVar[Optional[MLOps]] = contextvars.ContextVar(
    'kumo_mlops', default=None)


@contextlib.contextmanager
def mlops(settings: MLOps) -> Iterator[MLOps]:
    r"""Turns MLOps on, as ``settings`` says, for the calls in the block."""
    if not isinstance(settings, MLOps):
        raise TypeError('kumo.mlops() takes a kumo.MLOps')
    from kumo.engine.config import _get_compute_cluster

    cluster = _get_compute_cluster()
    if cluster is not None:
        cluster.require_matching_store(settings.root)
    token = _CURRENT.set(settings)
    try:
        yield settings
    finally:
        _CURRENT.reset(token)


def resolve(settings: Optional[MLOps] = None) -> Optional[MLOps]:
    return settings if settings is not None else _CURRENT.get()


def raise_on_error(settings: Optional[MLOps], error: Optional[BaseException],
                   call: str, stacklevel: int = 2) -> None:
    if error is None or settings is None:
        return
    message = f'{call} finished, but MLOps failed: {full_error(error)}'
    if settings.on_error == 'raise':
        raise RuntimeError(message) from error
    warn_failure(message, error, stacklevel + 1)


def full_error(error: BaseException) -> str:
    return f'{type(error).__name__}: {error}'


def warn_failure(message: str, error: BaseException, stacklevel: int = 2,
                 also: Optional[BaseException] = None) -> None:
    r"""Warns ``message`` once per ``error`` (and ``also``)."""
    if getattr(error, '_kumo_warned', False):
        return
    warnings.warn(message, UserWarning, stacklevel=stacklevel + 1)
    for reported in (error, also):
        try:
            setattr(reported, '_kumo_warned', True)
        except AttributeError:
            pass


def on_root(source: Any, path: str) -> Tuple[Any, str]:
    if isinstance(source, MLOps):
        return source.root.connector, source.root.location(path.lstrip('/'))
    return source, path


def snapshot_path(snapshot: Any) -> str:
    snapshot_id = snapshot if isinstance(snapshot, str) else snapshot.id
    return 'snapshots/' + snapshot_id.replace('@', '/')


_SNAPSHOT_ID = re.compile(r'[0-9a-f]+@[0-9a-f]+')


def snapshot_uri(snapshot: Any,
                 settings: Optional[MLOps] = None) -> Optional[str]:
    r"""A snapshot location; an object or id is read from the root."""
    if snapshot is None or (isinstance(snapshot, str)
                            and not _SNAPSHOT_ID.fullmatch(snapshot)):
        return snapshot
    settings = resolve(settings)
    if settings is None:
        raise ValueError(
            'A snapshot object or id needs a kumo.mlops block; otherwise '
            'pass the URI snapshot.export(...) returned.')
    return settings.snapshot_uri(snapshot)
