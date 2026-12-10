# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Hub on local disk: commit ``sha`` of ``datasets/org/name`` is the
directory ``datasets/org/name@sha`` (``org/name@sha`` for a model, as
HfFileSystem names it), and a bucket is ``buckets/ns/name``."""

import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx2
from fsspec.implementations.dirfs import DirFileSystem
from fsspec.implementations.local import LocalFileSystem
from huggingface_hub import CommitOperationAdd
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError


def response(status: int) -> httpx2.Response:
    return httpx2.Response(status,
                           request=httpx2.Request('GET', 'https://hub.test'))


class Hub:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.branches: dict = {}
        self.commits: list = []
        self.resolved = 0
        self.gated: set = set()

    def tree(self, repo: str, sha: str) -> Path:
        return self.root / f"{repo.removeprefix('models/')}@{sha}"

    def repo(self, repo: str, files: dict, branch: str = 'main') -> str:
        parent = self.branches.get((repo, branch))
        sha = hashlib.sha1(f'{repo}{len(self.commits)}'.encode()).hexdigest()
        target = self.tree(repo, sha)
        if parent is not None:
            shutil.copytree(self.tree(repo, parent), target)
        for name, data in files.items():
            if data is None:
                path = target / name
                (shutil.rmtree if path.is_dir() else Path.unlink)(path)
                continue
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_bytes(data)
        self.branches[(repo, branch)] = sha
        self.commits.append(sha)
        return sha

    def repo_info(self, repo_id, *, repo_type, revision, expand):
        self.resolved += 1
        key = (f'{repo_type}s/{repo_id}', revision or 'main')
        if key not in self.branches:
            raise RepositoryNotFoundError('Repository Not Found',
                                          response=response(404))
        return SimpleNamespace(sha=self.branches[key], gated=key[0]
                               in self.gated)

    def auth_check(self, repo_id, *, repo_type):
        raise GatedRepoError('Cannot access gated repo', response=response(401))

    def create_commit(self, repo_id, operations, *, repo_type, revision,
                      parent_commit, commit_message):
        repo, branch = f'{repo_type}s/{repo_id}', revision or 'main'
        assert self.branches[(repo, branch)] == parent_commit
        changes = {}
        for operation in operations:
            if isinstance(operation, CommitOperationAdd):
                changes[operation.path_in_repo] = Path(
                    operation.path_or_fileobj).read_bytes()
            else:
                changes[operation.path_in_repo.rstrip('/')] = None
        head = self.tree(repo, parent_commit)
        if all(data is not None and (head / name).is_file() and (
                head / name).read_bytes() == data
               for name, data in changes.items()):
            return SimpleNamespace(oid=parent_commit)  # As the Hub: no-op.
        return SimpleNamespace(oid=self.repo(repo, changes, branch))


class HubFileSystem(DirFileSystem):
    def __init__(self, root: Path) -> None:
        super().__init__(path=str(root), fs=LocalFileSystem())

    def info(self, path, **kwargs):
        info = super().info(path, **kwargs)
        if info['type'] == 'file' and path.startswith('buckets/'):
            info['xet_hash'] = hashlib.sha256(self.cat_file(path)).hexdigest()
        return info


def install(monkeypatch, tmp_path: Path) -> Hub:
    hub = Hub(tmp_path)
    monkeypatch.setattr('kumo_hf.session.connect', lambda token:
                        (hub, HubFileSystem(tmp_path)))
    return hub
