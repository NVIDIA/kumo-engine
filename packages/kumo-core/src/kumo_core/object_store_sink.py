# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import os
import posixpath
import shutil
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Mapping, Optional, Tuple

import pandas as pd
from kumoapi.jobs import WriteMode
from kumoapi.plugin import (
    FileStoreSink,
    ModelRegistryLocation,
    PublishedModel,
    SourceConnector,
)
from pyarrow.fs import FileInfo, FileSystem

if TYPE_CHECKING:
    from kumo_core.artifact_export import Occupant

_CHUNK = 8 * 1024 * 1024
_LOG = logging.getLogger(__name__)
_OBJECT_STORES = frozenset({'s3', 'gcs', 'abfs'})


def _chunked(filesystem: FileSystem) -> bool:
    from kumo_core.chunked_fs import ChunkedFileHandler
    from pyarrow.fs import PyFileSystem

    return isinstance(filesystem, PyFileSystem) and isinstance(
        filesystem.handler, ChunkedFileHandler)


def open_sized(filesystem: FileSystem, path: str, size: int) -> Any:
    if _chunked(filesystem):
        from kumo_core.chunked_fs import SIZE_KEY

        return filesystem.open_output_stream(
            path, metadata={SIZE_KEY: str(size)})
    return filesystem.open_output_stream(path)


def upload_file(filesystem: FileSystem, source: str,
                destination: str) -> None:
    with open(source, 'rb') as reader, open_sized(
            filesystem, destination, os.path.getsize(source)) as writer:
        shutil.copyfileobj(reader, writer, _CHUNK)


def upload_bundle(filesystem: FileSystem, destination: str,
                  bundle_dir: str) -> None:
    from kumo_core.artifacts import PROVENANCE_FILE

    root = Path(bundle_dir)
    for source in sorted((item for item in root.rglob('*') if item.is_file()),
                         key=lambda item:
                         (item.name == PROVENANCE_FILE, item)):
        target = f'{destination}/{source.relative_to(root).as_posix()}'
        _prepared(filesystem, posixpath.dirname(target))
        upload_file(filesystem, str(source), target)


def holds_bundle(filesystem: FileSystem, destination: str,
                 bundle_dir: str) -> bool:
    from kumo_core.artifacts import PROVENANCE_FILE

    root = Path(bundle_dir)
    local = {
        path.relative_to(root).as_posix(): path.stat().st_size
        for path in root.rglob('*') if path.is_file()
    }
    remote = file_sizes(filesystem, destination)
    if remote != local or PROVENANCE_FILE not in local:
        return False
    with filesystem.open_input_stream(
            f'{destination}/{PROVENANCE_FILE}') as reader:
        return reader.readall() == (root / PROVENANCE_FILE).read_bytes()


def file_sizes(filesystem: FileSystem, directory: str) -> dict[str, int]:
    from pyarrow.fs import FileSelector, FileType

    return {
        info.path[len(directory) + 1:]: info.size
        for info in filesystem.get_file_info(
            FileSelector(directory, recursive=True, allow_not_found=True))
        if info.type is FileType.File
    }


class ObjectStoreSinkBackend(ABC):
    scheme: str
    provider: str
    #: ``write_files`` takes ``replace``.
    supports_replace = True

    @abstractmethod
    def _destination(self, connector: SourceConnector,
                     coordinate: str) -> Tuple[FileSystem, str]:
        """Return the authenticated filesystem and validated bucket/key path."""
        raise NotImplementedError

    def holds_files(self, connector: SourceConnector, path: str) -> bool:
        return True

    def filesystem(self, connector: SourceConnector,
                   path: str) -> Tuple[FileSystem, str]:
        filesystem, resolved = self._model_destination(connector, path)
        return filesystem, resolved.rstrip('/')

    def _resolved_directory(
        self,
        connector: SourceConnector,
        coordinate: str,
    ) -> Optional[Tuple[str, str, Optional[str]]]:
        """Return resolved storage coordinates, or defer to ``_destination``."""
        return None

    def _model_destination(self, connector: SourceConnector,
                           coordinate: str) -> Tuple[FileSystem, str]:
        """Resolve a model directory, which may have provider-specific roots."""
        resolved = self._resolved_directory(connector, coordinate)
        if resolved is None:
            return self._destination(connector, coordinate)
        bucket, path, region = resolved
        return self._filesystem(connector, bucket, region), path

    def _uri(self, path: str) -> str:
        return f'{self.scheme}://{path}'

    def write_table(
        self,
        connector: SourceConnector,
        table_name: str,
        frame: pd.DataFrame,
        write_mode: WriteMode = WriteMode.OVERWRITE,
        project_id: Optional[str] = None,
        *,
        export_id: Optional[str] = None,
    ) -> str:
        """Write a frame as one object, or parts when the path ends in a slash.

        Streaming output is not transactional: Arrow closes its output stream
        after serialization errors, which can publish partial data.
        """
        del project_id
        if write_mode is not WriteMode.OVERWRITE:
            raise NotImplementedError(
                f"The local backend cannot write {write_mode} to an object "
                f"store yet (artifact_export area): the hosted connector "
                f"has no append for a file destination either; write to a "
                f"new path, or export to a warehouse")

        filesystem, path = self._destination(connector, table_name)
        return self._write(filesystem, frame, path, export_id)

    def write_files(self, connector, table_name, files,
                    write_mode=WriteMode.OVERWRITE, project_id=None, *,
                    export_id=None, extra_columns=None,
                    sidecars: Mapping[str, bytes] = {}, replace=False):
        """Export selected Parquet without collecting their rows.

        A directory holding files Kumo didn't write is refused. One holding
        an earlier Kumo export is refused too, unless ``replace`` deletes its
        entries first.
        """
        del project_id
        if write_mode is not WriteMode.OVERWRITE:
            raise NotImplementedError(
                'Object-store artifact output does not support APPEND')
        from kumo_core.artifact_export import (
            ArtifactDestinationConflict,
            Occupant,
            export_selected_files,
        )
        from kumo_core.sources import layout
        filesystem, path = self._destination(connector, table_name)
        kind = layout.file_type(path.rstrip('/')) or layout.PARQUET
        if export_id and holds_export(filesystem, path, export_id):
            _LOG.info('%s already holds a complete copy of export %s; reused '
                      'it', path, export_id)
            return self._uri(f'{path.rstrip("/")}/')
        identity = export_id or str(files)
        if path.endswith('/') or len(files) > 1:
            occupant = self._admit(connector, table_name, filesystem, path,
                                   identity, replace=replace)
            if replace and occupant is Occupant.EARLIER_EXPORT:
                _clear(filesystem, path.rstrip('/'))
        storage = _ArrowExportFiles(filesystem, extra_columns)
        try:
            _, output = export_selected_files(
                files, path, fs=storage, identity=identity, file_type=kind,
                convert_csv=storage.convert_csv, sidecars=sidecars)
        except ArtifactDestinationConflict:
            raise self._conflict(path, '') from None
        return self._uri(output)

    def preflight_write_files(self, connector, table_name, write_mode=None,
                              *, export_id=None):
        """Refuse, before any work, a directory this export may not use."""
        if not table_name.endswith('/'):
            return
        filesystem, path = self._destination(connector, table_name)
        self._check_directory(connector, table_name, filesystem, path,
                              write_mode, export_id)

    def _check_directory(self, connector, table_name, filesystem, path,
                         write_mode, export_id) -> None:
        from kumo_core.artifact_export import Occupant

        replace = write_mode is WriteMode.OVERWRITE
        occupant = self._admit(connector, table_name, filesystem, path,
                               export_id, replace=replace)
        if occupant is Occupant.EARLIER_EXPORT:
            if not replace:
                raise self._conflict(path)
            # Refuse now a folder the writer's clear would refuse.
            _deletions(filesystem, path.rstrip('/'))

    def _admit(self, connector, table_name, filesystem, path, identity, *,
               replace):
        """Return the occupant of directory ``path``, refusing files Kumo
        didn't write, and a storage root that ``replace`` would empty."""
        from kumo_core.artifact_export import (
            ArtifactDestinationConflict,
            Occupant,
            foreign_files_conflict,
        )

        occupant = export_occupant(filesystem, path, identity)
        uri = f"{self._uri(path.rstrip('/'))}/"
        if occupant is Occupant.FOREIGN:
            raise foreign_files_conflict(uri, table_name)
        if (occupant is Occupant.EARLIER_EXPORT and replace
                and self._storage_root(connector, path)):
            raise ArtifactDestinationConflict(
                f"Output directory '{uri}' is a storage root, which an export "
                "never replaces. Export to a folder below it.")
        return occupant

    def _storage_root(self, connector, path: str) -> bool:
        """Whether ``path`` is a whole bucket or container."""
        del connector
        return posixpath.dirname(path.rstrip('/')) in ('', '/')

    def _conflict(
        self, path: str,
        hint: str = ', or replace it with write_mode=WriteMode.OVERWRITE'
    ) -> ValueError:
        from kumo_core.artifact_export import ArtifactDestinationConflict

        return ArtifactDestinationConflict(
            f"Output directory '{self._uri(path.rstrip('/'))}/' already "
            "contains data from another export. Choose an empty destination "
            f"path{hint}.")

    def publish_model(
        self,
        connector: SourceConnector,
        bundle_dir: str,
        *,
        path: Optional[str] = None,
        location: Optional[ModelRegistryLocation] = None,
        metadata: Mapping[str, str] = {},
        metrics: Mapping[str, float] = {},
        project_id: Optional[str] = None,
    ) -> PublishedModel:
        """Upload a bundle, preserving relative paths and existing remote files."""
        del metrics, project_id
        if location is not None:
            raise NotImplementedError(
                f"The local backend does not publish to a {self.provider} "
                f"model registry (artifact_export area): an object store "
                f"has no version catalog; give the export config an "
                f"output_path instead of an output_location")
        if not path:
            raise ValueError(
                f"Publishing a model to {self.provider} needs a destination "
                f"path. Set output_path on the ModelExportConfig.")

        filesystem, destination = self.filesystem(connector, path)
        if holds_bundle(filesystem, destination, bundle_dir):
            _LOG.info('%s already holds this model bundle; reused it',
                      destination)
        else:
            upload_bundle(filesystem, destination, bundle_dir)
        return PublishedModel(
            name=posixpath.basename(destination),
            version=destination,
            uri=self._uri(destination),
            metadata=dict(metadata),
        )

    def _download_file(self, filesystem, source, destination):
        """Providers may transfer a model file without the streaming fallback."""
        with filesystem.open_input_stream(source) as reader, \
                open(destination, 'wb') as writer:
            shutil.copyfileobj(reader, writer, _CHUNK)

    def fetch_model(
        self,
        connector: SourceConnector,
        local_dir: str,
        *,
        path: Optional[str] = None,
        location: Optional[ModelRegistryLocation] = None,
        project_id: Optional[str] = None,
    ) -> PublishedModel:
        """Replace the local directory with the published bundle."""
        del project_id
        from kumo_core.sources.layout import confined
        from pyarrow.fs import FileSelector, FileType

        if location is not None:
            raise NotImplementedError(
                f"The local backend does not import a model by name from "
                f"{self.provider} (artifact_export area): an object store "
                f"has no version catalog; name the path the bundle was "
                f"published to")
        if not path:
            raise ValueError(
                f"Importing a model from {self.provider} needs the path it "
                f"was published to. Reuse the output_path from the export "
                f"config.")

        filesystem, source = self.filesystem(connector, path)
        destination = Path(local_dir)
        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True)
        found = False
        selector = FileSelector(source, recursive=True, allow_not_found=True)
        for info in filesystem.get_file_info(selector):
            if info.type is not FileType.File:
                continue
            found = True
            # Remote keys are untrusted.
            target = destination / confined(info.path[len(source) + 1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            self._download_file(filesystem, info.path, str(target))
        if not found:
            raise ValueError(
                f"Nothing is published at {self._uri(source)}. Check the "
                f"path the model was exported to.")
        return PublishedModel(name=posixpath.basename(source), version=source,
                              uri=self._uri(source))

    def _write(self, filesystem: FileSystem, frame: pd.DataFrame, path: str,
               export_id: Optional[str] = None) -> str:
        from kumo_core.artifact_export import EXPORT_MARKER_NAME
        from kumo_core.sources import layout

        partitioned = path.endswith('/')
        kind = layout.file_type(path.rstrip('/')) or layout.PARQUET
        if partitioned:
            directory = path.rstrip('/')
            marker = _marker(export_id)
            occupied = self._occupied(filesystem, directory, marker)
            _prepared(filesystem, directory)
            if marker is not None and not occupied:
                with filesystem.open_output_stream(
                        f'{directory}/{EXPORT_MARKER_NAME}') as writer:
                    writer.write(marker.encode('utf-8'))
            _write_one(filesystem, frame, f'{directory}/part-00000.{kind}',
                       kind)
            with filesystem.open_output_stream(f'{directory}/_SUCCESS'):
                pass
            return self._uri(f'{directory}/')
        if not path.casefold().endswith(f'.{kind}'):
            path += f'.{kind}'
        _prepared(filesystem, posixpath.dirname(path))
        _write_one(filesystem, frame, path, kind)
        return self._uri(path)

    def _occupied(self, filesystem: FileSystem, directory: str,
                  marker: Optional[str]) -> bool:
        from kumo_core.artifact_export import EXPORT_MARKER_NAME
        from pyarrow.fs import FileSelector, FileType

        # A partitioned export can contain only directories here. Writing a
        # new part beside them would combine two exports when read as a dataset.
        # A matching marker permits retries of the same export.
        selector = FileSelector(directory, recursive=False,
                                allow_not_found=True)
        if not filesystem.get_file_info(selector):
            return False
        path = f'{directory}/{EXPORT_MARKER_NAME}'
        if marker is not None and filesystem.get_file_info(
                path).type is FileType.File:
            with filesystem.open_input_stream(path) as reader:
                if reader.readall().decode('utf-8') == marker:
                    return True
        raise self._conflict(directory, '')


def _write_one(filesystem: FileSystem, frame: pd.DataFrame, path: str,
               kind: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from kumo_core.artifact_export import flatten_arrays_for_csv
    from kumo_core.sources import layout
    from pyarrow import csv

    # The frame may have a non-default index; never export it as a data column.
    if kind == layout.CSV:
        table = pa.Table.from_pandas(flatten_arrays_for_csv(frame),
                                     preserve_index=False)
        with filesystem.open_output_stream(path) as writer:
            csv.write_csv(table, writer)
        return
    table = pa.Table.from_pandas(frame, preserve_index=False)
    if not _chunked(filesystem):
        pq.write_table(table, path, filesystem=filesystem)
        return
    from kumo_core.chunked_fs import spool_root

    # Spool to learn the size.
    with tempfile.TemporaryDirectory(
            dir=spool_root(filesystem.handler)) as spool:
        local = os.path.join(spool, 'frame.parquet')
        pq.write_table(table, local)
        upload_file(filesystem, local, path)


def _prepared(filesystem: FileSystem, directory: str) -> None:
    # Object stores need no parents; create_dir would add visible marker objects.
    # Use type_name so Arrow builds without GCS support can still use S3.
    if filesystem.type_name in _OBJECT_STORES:
        return
    from pyarrow.fs import SubTreeFileSystem
    if isinstance(filesystem, SubTreeFileSystem):
        if filesystem.base_fs.type_name in _OBJECT_STORES:
            return
    if directory:
        filesystem.create_dir(directory, recursive=True)


def holds_export(filesystem: FileSystem, path: str, export_id: str) -> bool:
    from kumo_core.artifact_export import EXPORT_MARKER_NAME
    from pyarrow.fs import FileType

    directory = path.rstrip('/')
    try:
        if filesystem.get_file_info(
                f'{directory}/_SUCCESS').type is not FileType.File:
            return False
        with filesystem.open_input_stream(
                f'{directory}/{EXPORT_MARKER_NAME}') as reader:
            return reader.readall().decode('utf-8') == _marker(export_id)
    except (FileNotFoundError, OSError):
        return False


def _marker(export_id: Optional[str]) -> Optional[str]:
    from kumo_core.artifact_export import export_marker

    if not export_id:
        return None
    return export_marker(export_id)


def export_occupant(filesystem: FileSystem, path: str,
                    identity: Optional[str]) -> 'Occupant':
    """The occupant of directory ``path``, as :func:`directory_occupant`."""
    from kumo_core.artifact_export import directory_occupant

    return directory_occupant(f"{path.rstrip('/')}/",
                              fs=_ArrowExportFiles(filesystem, None),
                              identity=identity)


def _entries(filesystem: FileSystem, directory: str) -> List[FileInfo]:
    """What ``directory`` holds, as occupancy and replacement both see it.

    GCS shows a folder that has no folder object only in a recursive
    listing, so there every object below ``directory`` is listed. A chunked
    store is listed raw: its selector hides an unfinished chunk group, and a
    volume's listing hides an empty folder.
    """
    from pyarrow.fs import FileSelector, FileType

    if _chunked(filesystem):
        return [
            FileInfo(path, FileType.Directory if folder else FileType.File)
            for path, folder in filesystem.handler.raw_entries(directory)
        ]
    return filesystem.get_file_info(
        FileSelector(directory, allow_not_found=True,
                     recursive=filesystem.type_name == 'gcs'))


def _deletions(filesystem: FileSystem,
               directory: str) -> List[Tuple[str, bool]]:
    """``(path, is_folder)`` for each entry :func:`_clear` deletes, in order.

    ``_SUCCESS`` comes first and the folder's own marker last, so a clear
    that fails partway leaves an unpublished folder that is still Kumo's to
    replace. Files precede folders, and deeper folders shallower ones, so a
    file and a folder sharing a name are both deleted. An entry that isn't a
    path below ``directory``, such as the folder itself that S3 lists for a
    key like ``out//x``, raises before anything is deleted.
    """
    from kumo_core.artifact_export import EXPORT_MARKER_NAME
    from pyarrow.fs import FileType

    base = _posix(filesystem, directory).rstrip('/') + '/'
    plan = []
    for entry in _entries(filesystem, directory):
        path = _posix(filesystem, entry.path)
        relative = path[len(base):] if path.startswith(base) else ''
        if '' in relative.split('/'):
            raise OSError(f"Listing '{directory}' returned '{entry.path}', "
                          'which is not a path below it; nothing was deleted.')
        folder = entry.type is FileType.Directory
        plan.append(((relative != '_SUCCESS', relative == EXPORT_MARKER_NAME,
                      folder, -relative.count('/')), entry.path, folder))
    return [(path, folder) for _, path, folder in sorted(plan)]


def _clear(filesystem: FileSystem, directory: str) -> None:
    """Delete everything listed in ``directory`` by its exact path, keeping
    the directory itself: a pattern-matching delete can reach a sibling."""
    for path, folder in _deletions(filesystem, directory):
        if folder:
            # Arrow's recursive S3 delete misses a key that ends in '/' and
            # holds data. No export writes one, and the leftover key only
            # makes the folder refused as foreign, so it isn't handled.
            filesystem.delete_dir(path)
        else:
            filesystem.delete_file(path)


def _posix(filesystem: FileSystem, path: str) -> str:
    # Arrow lists local Windows paths with forward slashes.
    if filesystem.type_name != 'local':
        return path
    return path.replace(os.sep, '/')


class _ArrowExportFiles:
    """Adapt authenticated Arrow output to the shared hosted export operation."""
    def __init__(self, filesystem, extra_columns):
        self.filesystem = filesystem
        self.extra_columns = extra_columns

    def exists(self, path):
        from pyarrow.fs import FileType
        if path.endswith('/'):
            # A folder exists when its listing has entries: a chunked store
            # infers a folder from the files below it, and GCS reports a
            # folder it may not list as missing, where the listing raises.
            return bool(self.listdir(path, 1))
        return self.filesystem.get_file_info(path).type is not FileType.NotFound

    def isdir(self, path):
        from pyarrow.fs import FileType
        return self.filesystem.get_file_info(path).type is FileType.Directory

    def listdir(self, path, max_items=None):
        return [entry.path for entry in _entries(self.filesystem, path)
                [:max_items]]

    def read_text(self, path):
        with self.filesystem.open_input_stream(path) as reader:
            return reader.readall().decode('utf-8')

    def write_text(self, path, value):
        self.write_bytes(path, value.encode('utf-8'))

    def write_bytes(self, path, value):
        with self.filesystem.open_output_stream(path) as writer:
            writer.write(value)

    def makedirs(self, path, exist_ok=True):
        _prepared(self.filesystem, path)

    def touch(self, path):
        with self.filesystem.open_output_stream(path):
            pass

    def rm(self, path):
        self.filesystem.delete_file(path)

    def filesize(self, path):
        return self.filesystem.get_file_info(path).size

    def dirsize(self, path):
        from pyarrow.fs import FileSelector, FileType
        return sum(info.size for info in self.filesystem.get_file_info(
            FileSelector(path, recursive=True)) if info.type is FileType.File)

    def copy_file(self, source, destination, overwrite=True):
        from kumo_core.artifact_export import prepared_artifact_file

        # CSV conversion already applied this destination's metadata.
        columns = self.extra_columns if source.endswith('.parquet') else None
        with prepared_artifact_file(source, columns) as prepared:
            upload_file(self.filesystem, prepared, destination)

    def copy_files_threaded(self, pairs, overwrite, max_workers):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(
                executor.map(
                    lambda pair: self.copy_file(*pair, overwrite=overwrite),
                    pairs))

    def convert_csv(self, source, destination):
        from kumo_core.artifact_export import (
            parquet_to_csv,
            prepared_artifact_file,
        )
        with prepared_artifact_file(source, self.extra_columns) as prepared:
            parquet_to_csv(prepared, destination)


class FilesystemSink(ObjectStoreSinkBackend):
    def __init__(self, sink: FileStoreSink) -> None:
        self._sink = sink
        self.provider = type(sink).__name__

    def _destination(self, connector, coordinate):
        filesystem, path = self._sink.filesystem(connector, coordinate)
        return filesystem, path + ('/' if coordinate.endswith('/') else '')

    def _uri(self, path: str) -> str:
        return path

    def _storage_root(self, connector, path: str) -> bool:
        # A stage or volume root has no parent the sink holds files in.
        return not self._sink.holds_files(
            connector, posixpath.dirname(path.rstrip('/')))


class FileStoreRouting:
    """Routes ``holds_files`` paths to :class:`FilesystemSink`."""
    supports_replace = True

    def _route(self, connector, path, method):
        if path is not None and self.holds_files(connector, path):
            return FilesystemSink(self)
        rest = super()
        if not hasattr(rest, method):
            raise NotImplementedError(
                f'{type(self).__name__} cannot {method} outside its files')
        return rest

    def write_table(self, connector, table_name, frame,
                    write_mode=WriteMode.OVERWRITE, project_id=None, *,
                    export_id=None):
        return self._route(connector, table_name, 'write_table').write_table(
            connector, table_name, frame, write_mode, project_id,
            export_id=export_id)

    def write_files(self, connector, table_name, files,
                    write_mode=WriteMode.OVERWRITE, project_id=None, *,
                    export_id=None, extra_columns=None, sidecars={},
                    replace=False):
        sink = self._route(connector, table_name, 'write_files')
        files_only = {
            'sidecars': sidecars,
            'replace': replace
        } if isinstance(sink, FilesystemSink) else {}
        return sink.write_files(
            connector, table_name, files, write_mode, project_id,
            export_id=export_id, extra_columns=extra_columns, **files_only)

    def publish_model(self, connector, bundle_dir, *, path=None, location=None,
                      metadata={}, metrics={}, project_id=None):
        sink = self._route(connector, path if location is None else None,
                           'publish_model')
        return sink.publish_model(connector, bundle_dir, path=path,
                                  location=location, metadata=metadata,
                                  metrics=metrics, project_id=project_id)

    def fetch_model(self, connector, local_dir, *, path=None, location=None,
                    project_id=None):
        sink = self._route(connector, path if location is None else None,
                           'fetch_model')
        return sink.fetch_model(connector, local_dir, path=path,
                                location=location, project_id=project_id)

    def preflight_write_files(self, connector, table_name, write_mode=None,
                              *, export_id=None):
        if self.holds_files(connector, table_name):
            FilesystemSink(self).preflight_write_files(
                connector, table_name, write_mode, export_id=export_id)
