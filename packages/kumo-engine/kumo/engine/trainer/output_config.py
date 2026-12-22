# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prediction, training table and model export destinations."""

from contextlib import ExitStack
from dataclasses import dataclass, field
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
        output_paths: Exact predictions and embeddings destinations.
        extra_fields: Only for ``Trainer.predict``.
        write_mode: ``APPEND`` adds ``PREDICTION_ID`` and ``BUNDLE_ID`` to a
            table; ``OVERWRITE`` empties a file destination first. Table exports
            omit capture-only row identities; these remain in local prediction
            files and retained evidence bundles.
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
            if isinstance(sink, ObjectStoreSessions):
                # Reject aliases; retain caller paths.
                resolve_prediction_output_paths({
                    kind:
                    sink._resolved(cast(SourceConnector, self.connector),
                                   path)[1]
                    for kind, path in paths.items()
                })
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
        from kumo_core.object_store_sink import holds_export
        from kumo_core.sources import layout

        store = file_store(self.connector, destination)
        if (self.write_mode is WriteMode.OVERWRITE and store is not None
                and (destination.endswith('/') or len(files) > 1)
                and not (export_id and holds_export(*store, export_id))):
            store[0].delete_dir_contents(store[1], missing_dir_ok=True)
        extra: Dict[str, Any] = {}
        if not is_file_destination(self.connector, destination):
            columns = {name: value for name, value in zip(
                ('PREDICTION_ID', 'BUNDLE_ID'), ids) if value}
            if columns and self.write_mode is WriteMode.APPEND:
                extra['extra_columns'] = columns
        elif (sidecars is not None
              and layout.file_type(destination.rstrip('/')) != layout.CSV):
            extra['sidecars'] = sidecars
        with ExitStack() as staging:
            if not is_file_destination(self.connector, destination):
                from kumo_core.artifact_export import prepared_artifact_file
                from kumo_core.artifact_staging import (
                    selected_local_parquet_files,
                )

                files = [str(path) for path in selected_local_parquet_files(files)]
                from pyarrow import parquet

                evidence_columns = ('PREDICTION_ID', 'TASK_ROW_ID', 'CUTOFF_NS')
                projected = []
                for path in files:
                    names = parquet.read_schema(path).names
                    if all(name in names for name in evidence_columns):
                        path = staging.enter_context(prepared_artifact_file(
                            path, drop_columns=evidence_columns))
                    projected.append(path)
                files = projected
            return self.writer().write_files(
                self.connector, destination, files,
                self.write_mode or WriteMode.OVERWRITE, export_id=export_id,
                **extra)


@dataclass(frozen=True)
class TrainingTableOutputConfig:
    """Export a training table to ``table_name`` via ``connector``.

    File and object-store destinations are directories.
    """

    connector: Connector
    table_name: str
    write_mode: WriteMode = WriteMode.OVERWRITE

    def __post_init__(self) -> None:
        if (not self.table_name.endswith('/')
                and is_file_destination(self.connector, self.table_name)):
            object.__setattr__(self, 'table_name', self.table_name + '/')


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
