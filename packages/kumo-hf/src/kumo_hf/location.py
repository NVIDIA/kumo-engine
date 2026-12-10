# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``hf://`` locations in huggingface_hub's own grammar:
``hf://[models/|datasets/]org/name[@revision][/path]`` and
``hf://buckets/namespace/name[/path]``."""

import posixpath
from dataclasses import replace

from huggingface_hub import HfUri, parse_hf_uri

PROTOCOL = 'hf://'


def parse(uri: str) -> HfUri:
    if not uri.startswith(PROTOCOL):
        raise ValueError(f'{uri!r} is not an {PROTOCOL} URI.')
    parsed = parse_hf_uri(uri)
    if parsed.type not in ('dataset', 'model', 'bucket'):
        raise ValueError(f'{uri!r} is not a dataset, model or bucket.')
    if any(part in ('.', '..') for part in parsed.path_in_repo.split('/')):
        raise ValueError(f'{uri!r} contains a relative path segment.')
    return parsed


def normalize_root(root: str) -> str:
    return parse(root).to_uri()


def child(base: HfUri, name: str) -> HfUri:
    if any(part in ('', '.', '..') for part in name.rstrip('/').split('/')):
        raise ValueError(f'{name!r} is not a relative path below '
                         f'{base.to_uri()}.')
    return replace(
        base, path_in_repo=posixpath.join(base.path_in_repo, name.rstrip('/')))


def path(uri: HfUri) -> str:
    """The ``HfFileSystem`` path of ``uri``, which names a model repository
    without its type."""
    path = uri.to_uri().removeprefix(PROTOCOL)
    return path.removeprefix('models/') if uri.type == 'model' else path
