# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prediction, training table and model export destinations."""

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Mapping, Optional, Tuple, cast

from kumo_core.sources.object_store_sessions import ObjectStoreSessions
from kumoapi.jobs import MetadataField, PredictionArtifactType, WriteMode
from kumoapi.plugin import (
    FileArtifactSink,
    ModelRegistryLocation,
    SourceConnector,
    check_model_alias,
)
from kumoapi.prediction_outputs import resolve_prediction_output_paths

from kumo.engine.connector import file_store, is_file_destination
from kumo.engine.connector.base import Connector


@dataclass(frozen=True)
class PredictionOutputConfig:
    """Where prediction outputs go, via ``connector``.

    Args:
        path: A directory or file on a file destination, else a table.
        output_paths: Exact predictions and embeddings destinations, neither
            inside the other.
        extra_fields: Only for ``Trainer.predict``.
        write_mode: ``APPEND`` adds ``PREDICTION_ID`` and ``BUNDLE_ID`` to a
            table; ``OVERWRITE`` replaces a table, a file, or an earlier Kumo
            export in a folder; a folder holding other files is refused, and
            nothing is deleted.
    """

    connector: Connector
    artifact_type: Optional[PredictionArtifactType] = None
    table_name: Optional[str] = None
    write_mode: Optional[WriteMode] = None
    extra_fields: List[MetadataField] = field(default_factory=list)

    output_paths: Optional[Mapping[str, str]] = None
    path: Optional[str] = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.path is not None:
            if (self.output_paths is not None
                    or self.artifact_type is not None
                    or self.table_name is not None):
                raise ValueError('path replaces output_paths, artifact_type '
                                 'and table_name; pass only one form.')
            if is_file_destination(self.connector, self.path):
                object.__setattr__(self, 'output_paths',
                                   {'predictions': self.path})
            else:
                object.__setattr__(self, 'artifact_type',
                                   PredictionArtifactType.PREDICTIONS)
                object.__setattr__(self, 'table_name', self.path)
        if self.output_paths is not None:
            paths = resolve_prediction_output_paths(
                self.output_paths, output_types=self.artifact_type,
                output_table_name=self.table_name)
            if not all(
                    is_file_destination(self.connector, path)
                    for path in paths.values()):
                raise ValueError(
                    'output_paths requires a file or object-store connector '
                    '(or a volume or stage path it holds)')
            sink = self.connector.sink_backend
            targets = paths
            if isinstance(sink, ObjectStoreSessions):
                # Reject aliases; retain caller paths.
                targets = resolve_prediction_output_paths({
                    kind:
                    sink._resolved(cast(SourceConnector, self.connector),
                                   path)[1]
                    for kind, path in paths.items()
                })
            _reject_nesting(paths, targets)
            object.__setattr__(self, 'output_paths', paths)
        elif self.artifact_type is None or self.table_name is None:
            raise ValueError(
                'Specify path, output_paths, or artifact_type and table_name')
        if self.write_mode is None and not all(
                is_file_destination(self.connector, path)
                for path in self.destinations().values()):
            object.__setattr__(self, 'write_mode', WriteMode.OVERWRITE)

    def destinations(self) -> dict[str, str]:
        if self.output_paths is not None:
            return dict(self.output_paths)
        assert self.artifact_type is not None and self.table_name is not None
        return {self.artifact_type.value.lower(): self.table_name}

    def writer(self) -> FileArtifactSink:
        sink = self.connector.sink_backend
        if not isinstance(sink, FileArtifactSink):
            raise NotImplementedError(
                'Prediction export requires FileArtifactSink.write_files; '
                'this sink only supports in-memory table output')
        return sink

    def _write(self, destination: str, files: List[str],
               export_id: Optional[str], ids: Tuple[Optional[str], ...],
               sidecars: Optional[Mapping[str, bytes]] = None) -> str:
        from kumo_core.sources import layout

        writer = self.writer()
        extra: Dict[str, Any] = {}
        # A single file is overwritten in place, without a replace.
        if (self.write_mode is WriteMode.OVERWRITE
                and (destination.endswith('/') or len(files) > 1)
                and is_file_destination(self.connector, destination)):
            if getattr(writer, 'supports_replace', False):
                extra['replace'] = True
            else:
                _require_unoccupied(self.connector, destination, export_id)
        if not is_file_destination(self.connector, destination):
            columns = {name: value for name, value in zip(
                ('PREDICTION_ID', 'BUNDLE_ID'), ids) if value}
            if columns and self.write_mode is WriteMode.APPEND:
                extra['extra_columns'] = columns
        elif (sidecars is not None
              and layout.file_type(destination.rstrip('/')) != layout.CSV):
            extra['sidecars'] = sidecars
        return writer.write_files(
            self.connector, destination, files,
            self.write_mode or WriteMode.OVERWRITE, export_id=export_id,
            **extra)


@dataclass(frozen=True)
class TrainingTableOutputConfig:
    """Export a training table to ``table_name`` via ``connector``.

    File and object-store destinations are directories.

    Args:
        table_name: A table, or on a file destination a folder the export
            owns, which should hold only the export's files.
        write_mode: ``OVERWRITE`` replaces a table, or an earlier Kumo export
            in the folder; a folder holding other files is refused, and
            nothing is deleted. By default a file destination must be empty
            or hold this export.

    The ``_KUMO_EXPORT`` marker makes a folder Kumo's, so replacing it also
    deletes files added after the export. Replacement isn't atomic: a reader
    in between finds no ``_SUCCESS``, a failure can leave a partial folder,
    and two exports to one folder mustn't run at once.
    """

    connector: Connector
    table_name: str
    write_mode: Optional[WriteMode] = None

    def __post_init__(self) -> None:
        if is_file_destination(self.connector, self.table_name):
            if not self.table_name.endswith('/'):
                object.__setattr__(self, 'table_name', self.table_name + '/')
        elif self.write_mode is None:
            object.__setattr__(self, 'write_mode', WriteMode.OVERWRITE)


def _require_unoccupied(connector: Connector, destination: str,
                        export_id: Optional[str]) -> None:
    """Refuse a directory that a sink without ``supports_replace`` would
    have to replace: such a sink is never asked to delete."""
    from kumo_core.artifact_export import ArtifactDestinationConflict, Occupant
    from kumo_core.object_store_sink import export_occupant

    store = file_store(connector, destination)
    if store is not None and export_occupant(*store, export_id) not in (
            Occupant.NOTHING, Occupant.THIS_EXPORT):
        raise ArtifactDestinationConflict(
            f"Output directory '{destination}' already contains data, and "
            f"{type(connector.sink_backend).__name__} can't replace it. "
            "Choose an empty destination path.")


def _reject_nesting(paths: Mapping[str, str],
                    targets: Mapping[str, str]) -> None:
    """Refuse outputs whose ``targets`` hold one another: writing or
    replacing the outer folder would mix in or delete the inner output.
    Case and quotes are ignored, as stage names and some local filesystems
    can spell one folder several ways."""
    folders = {
        kind: [
            part for part in target.casefold().replace('"', '').split('/')
            if part
        ]
        for kind, target in targets.items()
    }
    for (first, a), (second, b) in combinations(folders.items(), 2):
        shared = min(len(a), len(b))
        if a[:shared] == b[:shared]:
            raise ValueError(
                f"The {first} destination '{paths[first]}' and the {second} "
                f"destination '{paths[second]}' overlap; give each output a "
                "folder of its own.")


@dataclass(frozen=True)
class SnapshotOutputConfig:
    """Where `GraphSnapshot.export` writes."""

    connector: Connector
    path: str


SERVING_SNAPSHOT_KEY = 'kumo.serving_snapshot'
SERVING_OPTION_PREFIX = 'kumo.serving.'
SERVING_OPTIONS = ('cuda_version', 'python_version', 'function_type',
                   'pip_repository')


@dataclass(frozen=True)
class ModelOutputConfig:
    """Publish a model to one ``path`` or registry ``location``."""

    connector: Connector
    path: Optional[str] = None
    location: Optional[ModelRegistryLocation] = None
    serving_snapshot: Any = None
    serving_options: Optional[Mapping[str, str]] = None

    def __post_init__(self) -> None:
        if (self.path is None) == (self.location is None):
            raise ValueError("Exactly one of path or location must be set.")
        unknown = sorted(set(self.serving_options or {}) -
                         set(SERVING_OPTIONS))
        if unknown:
            raise ValueError(f"Unknown serving_options {unknown}; expected "
                             f"any of {list(SERVING_OPTIONS)}.")


def check_model_location(config: ModelOutputConfig) -> None:
    """Raises ``ValueError`` unless ``config.location`` is registrable."""
    location = config.location
    if location is None:
        return
    if location.alias:
        check_model_alias(location.alias)
    check = getattr(config.connector.sink_backend, 'check_model_location',
                    None)
    if callable(check):
        check(config.connector, location)
