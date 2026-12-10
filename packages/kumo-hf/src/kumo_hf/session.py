# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from typing import Tuple, Union

from huggingface_hub import HfApi, HfFileSystem, HfUri
from pyarrow.fs import FileSystem, FSSpecHandler, PyFileSystem

from .errors import translated

Token = Union[str, bool, None]


def connect(token: Token) -> Tuple[HfApi, HfFileSystem]:
    """A client and a filesystem with an empty listing cache, so every
    operation lists the Hub afresh."""
    return HfApi(token=token), HfFileSystem(token=token,
                                            skip_instance_cache=True)


def pinned(api: HfApi, uri: HfUri) -> HfUri:
    """``uri`` at the commit its revision names now; buckets have none."""
    if uri.is_bucket:
        return uri
    with translated(uri.to_uri()):
        info = api.repo_info(uri.id, repo_type=uri.type, revision=uri.revision,
                             expand=['sha', 'gated'])
        if info.gated:
            # A gated repository lists its files to anyone; reads fail later.
            api.auth_check(uri.id, repo_type=uri.type)
    return replace(uri, revision=info.sha)


def arrow(filesystem: HfFileSystem) -> FileSystem:
    return PyFileSystem(FSSpecHandler(filesystem))
