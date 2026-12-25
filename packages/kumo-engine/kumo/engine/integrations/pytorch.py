# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""Connector tables as local or remote Parquet for kumo-pytorch (experimental)."""

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Tuple, Union

from kumo_core.sources.object_store_backend import ObjectStoreSourceBackend
from kumoapi.data_source import DataSourceType

from kumo.engine._scratch import get_scratch_dir
from kumo.engine.connector._staging import stage_source_table
from kumo.engine.connector.source_table import SourceTable

if TYPE_CHECKING:
    from kumo.pytorch import api

_REMOTE_OBJECT_STORE_TYPES = frozenset({
    DataSourceType.S3,
    DataSourceType.GCS,
    DataSourceType.ADLS,
})


@dataclass(frozen=True)
class StagedTable:
    r"""One table staged or resolved by `stage_tables`."""
    #: Directory of the table's local Parquet parts, or a remote object-store
    #: URI (``s3://...``, ``gs://...``, ``abfss://...``) when handed off with
    #: ``remote_passthrough=True``.
    path: Union[Path, str]
    #: The connector's data version when staged/resolved, if it reports one.
    version: Optional[str]
    #: Resolved remote Parquet object URIs when handed off without copying.
    uris: Optional[Tuple[str, ...]] = None
    #: Whether ``path`` references remote object storage directly.
    remote: bool = False


@dataclass(frozen=True)
class StagedTables:
    r"""Tables staged by one `stage_tables` call, keyed by the names passed
    to it."""
    root: Optional[Path]
    tables: Mapping[str, StagedTable]

    def source(self, name: str) -> 'api.Parquet':
        r"""Table ``name`` as a kumo-pytorch source, for a `Dataset` or an
        `AnchorTable`."""
        return _api().Parquet(path=str(self.tables[name].path))

    def dataset(self) -> 'api.Dataset':
        r"""Every table as a kumo-pytorch `Dataset`."""
        return _api().Dataset(
            tables={name: self.source(name)
                    for name in self.tables})

    def remove(self) -> None:
        r"""Deletes any locally staged files (a no-op for pure remote handoff)."""
        if self.root is not None and self.root.exists():
            shutil.rmtree(self.root)


def _is_remote_object_store(table: SourceTable) -> bool:
    return (table.sql is None
            and getattr(table.connector, 'source_type', None)
            in _REMOTE_OBJECT_STORE_TYPES)


def _resolve_remote_table(table: SourceTable) -> StagedTable:
    r"""Resolve an S3/GCS/ADLS Parquet table to its remote URI(s) without
    downloading any data."""
    backend = table.connector.source_backend
    if (isinstance(backend, ObjectStoreSourceBackend)
            and getattr(backend, 'scheme', None) in ('s3', 'gs')):
        reader, resolved_name = backend._reader(table.connector,
                                                table.table_name)
        resolved_path, kind = reader.resolve(resolved_name)
        if kind != 'parquet':
            raise NotImplementedError(
                f'Remote passthrough for {table.table_name!r} requires '
                f'Parquet data; got {kind!r}.')
        found = reader._objects(resolved_name, resolved_path)
        if not found:
            raise RuntimeError(
                f'Remote table {table.table_name!r} resolved to no Parquet '
                f'files.')
        uris = tuple(f'{backend.scheme}://{entry.path}' for entry in found)
        remote_uri = f'{backend.scheme}://{resolved_path}'.rstrip('/')
        version = reader._data_version(resolved_path, found)
        return StagedTable(path=remote_uri,
                           version=version,
                           uris=uris,
                           remote=True)

    if hasattr(backend, 'get_table_config'):
        config = backend.get_table_config(table.connector, table.table_name)
        file_type = getattr(getattr(config, 'source_table', None), 'file_type',
                            None)
        if file_type is not None:
            normalized = str(getattr(file_type, 'value', file_type)).lower()
            if normalized != 'parquet':
                raise NotImplementedError(
                    f'Remote passthrough for {table.table_name!r} requires '
                    f'Parquet data; got {normalized!r}.')

    urls = tuple(backend.get_download_urls(table.connector, table.table_name))
    if not urls:
        raise RuntimeError(
            f'Remote table {table.table_name!r} resolved to no Parquet files.')

    location = (backend.table_location(table.connector, table.table_name)
                if hasattr(backend, 'table_location') else None)
    if len(urls) == 1 and (
            location is None
            or urls[0].rstrip('/') == f"{location.rstrip('/')}.parquet"):
        remote_uri = urls[0]
    elif location is not None:
        remote_uri = location
    else:
        remote_uri = urls[0]

    version = (backend.get_data_version(table.connector, table.table_name)
               if hasattr(backend, 'get_data_version') else None)
    return StagedTable(path=remote_uri,
                       version=version,
                       uris=urls,
                       remote=True)


def stage_tables(
    tables: Mapping[str, SourceTable],
    *,
    remote_passthrough: bool = False,
) -> StagedTables:
    r"""Stages each table through its connector as local Parquet, or hands off
    remote object-store Parquet URIs directly without copying.

    Each locally staged call writes a new directory under the scratch
    directory's ``staging/pytorch/``, so tables staged earlier stay as they
    were. The caller removes the staged files with `StagedTables.remove`.
    Columns have the types the connector stages, which can differ from the
    source's.

    When ``remote_passthrough=True``, S3, GCS, and ADLS connector tables are
    resolved to their remote Parquet URIs (``s3://...``, ``gs://...``,
    ``abfss://...``) without downloading bytes onto local scratch storage.

    Args:
        tables: the name kumo-pytorch uses for each table, to
            ``connector["TABLE"]`` or ``connector.sql(...)``.
        remote_passthrough: when True, hand off S3/GCS/ADLS Parquet tables as
            remote URIs directly instead of staging a local copy.
    """
    _api()  # Fail before staging if kumo-pytorch is missing.
    for name, table in tables.items():
        if not isinstance(table, SourceTable):
            raise TypeError(f'{name!r} must be a connector table, not '
                            f'{type(table).__name__}.')
    directory: Optional[Path] = None
    staged = {}
    try:
        for index, (name, table) in enumerate(tables.items()):
            if remote_passthrough and _is_remote_object_store(table):
                staged[name] = _resolve_remote_table(table)
                continue
            if directory is None:
                parent = get_scratch_dir() / 'staging' / 'pytorch'
                parent.mkdir(parents=True, exist_ok=True)
                directory = Path(
                    tempfile.mkdtemp(prefix='tables-', dir=parent))
            # Numbered directories keep table names out of paths. The catalog's
            # dtypes stop object stores casting stored Parquet types, such as
            # decimals. Warehouses stage the same either way; passing them for
            # every connector keeps per-backend rules out of this bridge.
            path, version = stage_source_table(
                table, directory / f'{index:03d}',
                dtypes={column.name: column.dtype
                        for column in table.columns})
            staged[name] = StagedTable(path, version)
    except BaseException:
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
        raise
    return StagedTables(directory, staged)


def _api() -> Any:
    try:
        from kumo.pytorch import api
    except ImportError as error:
        raise ImportError(
            'Staging tables for kumo-pytorch needs the kumo-pytorch '
            'package.') from error
    return api
