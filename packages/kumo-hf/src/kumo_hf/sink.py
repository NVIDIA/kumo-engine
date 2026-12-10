# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import posixpath
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, List, Optional, Tuple

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfUri
from kumo_core.object_store_sink import (
    ObjectStoreSinkBackend,
    holds_bundle,
    holds_export,
)
from kumoapi.jobs import WriteMode
from kumoapi.plugin import PublishedModel
from pyarrow.fs import FileSystem, LocalFileSystem

from . import session
from .location import child, parse
from .location import path as hub_path


class _Staging(ObjectStoreSinkBackend):
    provider = 'Hugging Face'

    def __init__(self, root: str) -> None:
        self.root = root

    def _destination(self, connector: Any,
                     coordinate: str) -> Tuple[FileSystem, str]:
        return LocalFileSystem(), os.path.join(self.root, coordinate)

    def _uri(self, path: str) -> str:
        return path


class HFSinkBackend(ObjectStoreSinkBackend):
    r"""Writes Hugging Face Hub buckets as object storage, and repositories
    one commit per artifact.

    A repository artifact is staged locally and lands as a single commit on
    the revision's branch, made on top of the commit it was checked against.
    Overwriting a directory deletes the old one in that same commit.
    """

    scheme = 'hf'
    provider = 'Hugging Face'

    def __init__(self, root: Optional[str] = None,
                 token: session.Token = None) -> None:
        self._root = None if root is None else parse(root)
        self._token = token

    def __repr__(self) -> str:
        return f'{type(self).__name__}(root={self._root!r})'

    def _location(self, coordinate: str) -> HfUri:
        if self._root is None:
            return parse(coordinate)
        return (child(self._root, coordinate) if coordinate else self._root)

    def holds_files(self, connector: Any, path: str) -> bool:
        return self._location(path).is_bucket

    def _destination(self, connector: Any,
                     coordinate: str) -> Tuple[FileSystem, str]:
        api, filesystem = session.connect(self._token)
        uri = session.pinned(api, self._location(coordinate))
        suffix = '/' if coordinate.endswith('/') else ''
        return session.arrow(filesystem), hub_path(uri) + suffix

    def preflight_write_files(self, connector, table_name, write_mode=None):
        if not self.holds_files(connector, table_name):
            # The repository and its branch must exist before any scoring.
            self._destination(connector, table_name)
        super().preflight_write_files(connector, table_name, write_mode)

    def _download_file(self, filesystem: Any, source: str,
                       destination: str) -> None:
        filesystem.handler.fs.get_file(source, destination)

    def write_table(self, connector, table_name, frame,
                    write_mode=WriteMode.OVERWRITE, project_id=None, *,
                    export_id=None):
        if self.holds_files(connector, table_name):
            return super().write_table(connector, table_name, frame, write_mode,
                                       project_id, export_id=export_id)
        return self._commit(
            table_name, lambda staging, path: staging.write_table(
                connector, path, frame, write_mode, export_id=export_id))

    def write_files(self, connector, table_name, files,
                    write_mode=WriteMode.OVERWRITE, project_id=None, *,
                    export_id=None, extra_columns=None, sidecars={}):
        if self.holds_files(connector, table_name):
            return super().write_files(connector, table_name, files, write_mode,
                                       project_id, export_id=export_id,
                                       extra_columns=extra_columns,
                                       sidecars=sidecars)
        if write_mode is not WriteMode.OVERWRITE:
            raise NotImplementedError(
                'A Hugging Face repository has no APPEND output; write to a '
                'new path.')

        def reused(filesystem: FileSystem, head: HfUri) -> Optional[str]:
            held = export_id and holds_export(filesystem, hub_path(head),
                                              export_id)
            return head.to_uri() + '/' if held else None

        return self._commit(
            table_name, lambda staging, path: staging.write_files(
                connector, path, files, write_mode, export_id=export_id,
                extra_columns=extra_columns, sidecars=sidecars), reused)

    def publish_model(self, connector, bundle_dir, *, path=None, location=None,
                      metadata={}, metrics={}, project_id=None):
        if not path or location is not None or self.holds_files(
                connector, path):
            return super().publish_model(connector, bundle_dir, path=path,
                                         location=location, metadata=metadata,
                                         metrics=metrics, project_id=project_id)

        def reused(filesystem: FileSystem, head: HfUri) -> Optional[str]:
            held = holds_bundle(filesystem, hub_path(head), bundle_dir)
            return head.to_uri() if held else None

        uri = self._commit(
            path, lambda staging, relative: staging.publish_model(
                connector, bundle_dir, path=relative).version, reused)
        return PublishedModel(name=posixpath.basename(path.rstrip('/')),
                              version=uri, uri=uri, metadata=dict(metadata))

    def _commit(
        self, coordinate: str, write: Callable[[_Staging, str], str],
        reused: Callable[[FileSystem, HfUri], Optional[str]] = lambda *_: None
    ) -> str:
        """Stage ``write`` locally and land it as one commit; returns the
        written location pinned to the commit that holds it."""
        api, filesystem = session.connect(self._token)
        uri = self._location(coordinate)
        head = session.pinned(api, uri)
        existing = reused(session.arrow(filesystem), head)
        if existing is not None:
            return existing
        folder = uri.path_in_repo
        suffix = '/' if coordinate.endswith('/') else ''
        with TemporaryDirectory(prefix='kumo-hf-commit-') as staging:
            written = write(_Staging(staging), (folder or '.') + suffix)
            operations: List[Any] = [
                CommitOperationAdd(
                    file.relative_to(staging).as_posix(), str(file))
                for file in sorted(Path(staging).rglob('*')) if file.is_file()
            ]
            if (folder and os.path.isdir(os.path.join(staging, folder))
                    and filesystem.isdir(hub_path(head))):
                operations.insert(0, CommitOperationDelete(folder + '/'))
            commit = api.create_commit(
                uri.id, operations, repo_type=uri.type, revision=uri.revision,
                parent_commit=head.revision,
                commit_message=f'Write {folder or "/"} with kumo-engine')
            relative = os.path.relpath(written, staging)
        pinned = replace(uri, revision=commit.oid,
                         path_in_repo='' if relative == '.' else relative)
        return pinned.to_uri() + ('/' if written.endswith('/') else '')
