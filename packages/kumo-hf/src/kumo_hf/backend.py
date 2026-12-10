# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Optional, Sequence, Tuple

from huggingface_hub import HfUri
from kumo_core.sources import layout
from kumo_core.sources.identity import SourceVersion
from kumo_core.sources.object_store import ObjectStoreSourceReader
from kumo_core.sources.object_store_backend import ObjectStoreSourceBackend
from kumo_core.sources.prepare import ReadOutput
from kumoapi.source_table import FileType
from kumoapi.typing import Dtype
from pyarrow.fs import LocalFileSystem

from . import location, session
from .errors import translated


@dataclass(frozen=True)
class HFTable:
    uri: str
    file_type: FileType


@dataclass
class _HubReader(ObjectStoreSourceReader):
    #: The commit a repository is read at; ``None`` for a bucket, whose
    #: ``object_identity`` is each file's content hash.
    commit: Optional[str] = field(default=None, kw_only=True)

    def _data_version(self, path: str, entries: Sequence[Any]) -> str:
        if self.commit is not None:
            return SourceVersion(self.commit, 'exact')
        identity = self.object_identity
        assert identity is not None
        hashes = sorted(
            (entry.path, *identity(entry.path)) for entry in entries)
        return SourceVersion(
            hashlib.sha256(json.dumps(hashes).encode()).hexdigest(), 'exact')

    def _read(self, table: str, path: str, kind: str, found: Sequence[Any],
              dest: str, columns: Optional[Mapping[str, Dtype]],
              aliases: Mapping[str, str], worker_ceiling: Optional[int], *,
              count_copied_rows: bool = False) -> ReadOutput:
        if self.commit is not None or kind != layout.PARQUET:
            return super()._read(table, path, kind, found, dest, columns,
                                 aliases, worker_ceiling,
                                 count_copied_rows=count_copied_rows)
        # A bucket object can be replaced mid-read; a download is by content
        # hash, so it is the object that was stamped.
        local = ObjectStoreSourceReader(LocalFileSystem(),
                                        ingest_converts=self.ingest_converts)
        with TemporaryDirectory(prefix='kumo-hf-', dir=os.path.dirname(
                os.path.abspath(dest))) as raw:
            paths = self._download_objects(path, found, raw, worker_ceiling,
                                           parquet=True)
            return local._read(
                table,
                paths[0] if path.rstrip('/') == found[0].path else raw, kind,
                local.filesystem.get_file_info(list(paths)), dest, columns,
                aliases, worker_ceiling, count_copied_rows=count_copied_rows)


class HFSourceBackend(ObjectStoreSourceBackend):
    r"""Reads Hugging Face Hub repositories and buckets in this process.

    A repository read resolves its revision to a commit once, reads every
    file at that commit and is stamped with it. A bucket read is stamped with
    its files' content hashes and downloads them by those hashes.
    """

    scheme = 'hf'
    mode = None

    def __init__(self, root: Optional[str] = None,
                 token: session.Token = None) -> None:
        self._root = None if root is None else location.parse(root)
        self._token = token

    def __repr__(self) -> str:
        return f'{type(self).__name__}(root={self._root!r})'

    def _base(self, table_name: str) -> Tuple[HfUri, str]:
        """What a reader is rooted at, and ``table_name`` below it."""
        if self._root is not None:
            return self._root, table_name
        uri = location.parse(table_name)
        return replace(uri, path_in_repo=''), uri.path_in_repo

    def _reader(self, connector: Any,
                table_name: str) -> Tuple[_HubReader, str]:
        base, name = self._base(table_name)
        return self._over(base), name

    def _discovery(self, connector: Any) -> _HubReader:
        if self._root is None:
            raise NotImplementedError(
                "An HFConnector without root_dir cannot list tables. Pass a "
                "full 'hf://' URI to table(), or set root_dir.")
        return self._over(self._root)

    def _root_for(self, connector: Any) -> None:
        return None

    def _over(self, base: HfUri) -> _HubReader:
        api, filesystem = session.connect(self._token)
        pinned = session.pinned(api, base)

        def fetch(source: str, target: str) -> None:
            with translated(location.PROTOCOL + source):
                filesystem.get_file(source, target)

        def identity(source: str) -> Tuple[str, ...]:
            return (filesystem.info(source)['xet_hash'], )

        return _HubReader(session.arrow(filesystem), root=location.path(pinned),
                          fetch=fetch,
                          object_identity=identity if base.is_bucket else None,
                          commit=pinned.revision)

    def get_table_config(self, connector: Any, table_name: str,
                         project_id: Optional[str] = None) -> HFTable:
        del project_id
        base, name = self._base(table_name)
        reader = self._over(base)
        path, kind = reader.resolve(name)
        relative = path[len(reader.root):].strip('/')
        uri = location.child(base, relative) if relative else base
        return HFTable(uri.to_uri(), FileType(kind.upper()))

    def table_location(self, connector: Any, table_name: str) -> str:
        base, name = self._base(table_name)
        return (location.child(base, name) if name else base).to_uri()
