# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from tempfile import TemporaryDirectory
from typing import Callable, Optional

from huggingface_hub import HfUri
from kumo_core.sources import layout
from kumo_core.sources.identity import SourceVersion
from kumo_core.sources.object_store import (
    ObjectStoreSourceReader,
    _arrow_errors,
)
from kumo_core.sources.object_store_backend import ObjectStoreSourceBackend
from kumoapi.source_table import FileType
from pyarrow.fs import LocalFileSystem

from . import location, session


@dataclass(frozen=True)
class HFTable:
    uri: str
    file_type: FileType


@dataclass
class _HubReader(ObjectStoreSourceReader):
    content_id: Callable[[str], str] = field(kw_only=True)
    bucket: bool = field(default=False, kw_only=True)

    def _data_version(self, path, entries):
        # Stamping lists hidden parts that reading skips.
        hashes = sorted(
            (entry.path[len(self.root):], self.content_id(entry.path))
            for entry in entries
            if not layout.is_hidden(entry.path[len(path.rstrip('/')) + 1:]))
        return SourceVersion(
            hashlib.sha256(json.dumps(hashes).encode()).hexdigest(), 'exact')

    def _read(self, table, path, kind, found, dest, columns, aliases,
              worker_ceiling, *, count_copied_rows=False):
        if not self.bucket or kind != layout.PARQUET:
            return super()._read(table, path, kind, found, dest, columns,
                                 aliases, worker_ceiling,
                                 count_copied_rows=count_copied_rows)
        # A bucket path can be overwritten mid-read; its stamped content
        # hashes cannot, so read local copies downloaded by them.
        local = ObjectStoreSourceReader(LocalFileSystem(),
                                        ingest_converts=self.ingest_converts)
        with TemporaryDirectory(
                dir=os.path.dirname(os.path.abspath(dest))) as raw:
            with _arrow_errors(table):
                paths = self._download_objects(path, found, raw, worker_ceiling,
                                               parquet=True)
            return local._read(
                table,
                paths[0] if path.rstrip('/') == found[0].path else raw, kind,
                local.filesystem.get_file_info(list(paths)), dest, columns,
                aliases, worker_ceiling, count_copied_rows=count_copied_rows)


class HFSourceBackend(ObjectStoreSourceBackend):
    """Reads every repository file at one resolved commit; versions are
    hashes of the files' content ids, so unrelated commits keep them."""

    scheme = 'hf'
    mode = None

    def __init__(self, root: Optional[str] = None,
                 token: session.Token = None) -> None:
        self._root = None if root is None else location.parse(root)
        self._token = token

    def _base(self, table_name: str) -> tuple[HfUri, str]:
        if self._root is not None:
            return self._root, table_name
        uri = location.parse(table_name)
        return replace(uri, path_in_repo=''), uri.path_in_repo

    def _reader(self, connector, table_name):
        base, name = self._base(table_name)
        return self._over(base), name

    def _discovery(self, connector):
        if self._root is None:
            raise NotImplementedError(
                "An HFConnector without root_dir cannot list tables.")
        return self._over(self._root)

    def _root_for(self, connector):
        return None

    def _over(self, base: HfUri) -> _HubReader:
        api, filesystem = session.connect(self._token)

        def content_id(source: str) -> str:
            info = filesystem.info(source)
            return info.get('blob_id') or info['xet_hash']

        return _HubReader(session.arrow(filesystem),
                          root=location.path(session.pinned(api, base)),
                          fetch=filesystem.get_file, content_id=content_id,
                          bucket=base.is_bucket)

    def get_table_config(self, connector, table_name, project_id=None):
        base, name = self._base(table_name)
        reader = self._over(base)
        path, kind = reader.resolve(name)
        relative = path[len(reader.root):].strip('/')
        uri = location.child(base, relative) if relative else base
        return HFTable(uri.to_uri(), FileType(kind.upper()))

    def table_location(self, connector, table_name):
        base, name = self._base(table_name)
        return (location.child(base, name) if name else base).to_uri()
