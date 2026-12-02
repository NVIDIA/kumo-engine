# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared file operations for Snowflake named internal stages."""

import posixpath
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

from kumo_snowflake.session import (
    SnowflakeSession,
    _require_snowpark,
    _rows,
    resolved,
)

_IDENTIFIER = (r'(?:[A-Za-z_][A-Za-z0-9_$]*|"(?:[A-Za-z0-9_$ .-]|"")+")')
_STAGE_LOCATION_BODY = (rf'(?P<stage>@(?P<database>{_IDENTIFIER})\.'
                        rf'(?P<schema>{_IDENTIFIER})\.(?P<name>{_IDENTIFIER}))'
                        r'(?:/(?P<prefix>[A-Za-z0-9_$=+.,/\-]+))?')
_STAGE_LOCATION = re.compile(rf'^{_STAGE_LOCATION_BODY}$')


@lru_cache(maxsize=2048)
def _split_normalized_stage_location(normalized: str) -> Tuple[str, str, str]:
    r"""Parses one normalized stage location, caching its validated shape."""
    match = _STAGE_LOCATION.fullmatch(normalized)
    if match is None:
        raise ValueError(
            f"Snowflake stage location {normalized!r} must be a fully-qualified "
            "named stage such as '@DB.SCHEMA.KUMO_ARTIFACTS/prefix'. User "
            "and table stages are not supported.")
    prefix = match.group('prefix') or ''
    if any(part in ('', '.', '..') for part in prefix.split('/') if prefix):
        raise ValueError(
            f'Snowflake stage prefix {prefix!r} must not contain empty, dot, '
            'or parent-directory components.')
    return match.group('stage'), prefix, match.group('name')


def _split_stage_location(location: str) -> Tuple[str, str, str]:
    r"""Returns the stage, normalized prefix, and stage identifier."""
    if not isinstance(location, str):
        raise TypeError(f'a Snowflake stage location must be a string, got '
                        f'{type(location).__name__}')
    return _split_normalized_stage_location(location.rstrip('/'))


def _stage_join(location: str, *parts: str, directory: bool = False) -> str:
    r"""Joins safe relative components onto a validated stage location."""
    stage, prefix, _ = _split_stage_location(location)
    clean = [prefix] if prefix else []
    for part in parts:
        value = str(part).replace('\\', '/').strip('/')
        if not value:
            continue
        if any(piece in ('', '.', '..') for piece in value.split('/')):
            raise ValueError(f'Unsafe Snowflake stage path component {part!r}.')
        clean.append(value)
    suffix = posixpath.join(*clean) if clean else ''
    joined = f'{stage}/{suffix}' if suffix else stage
    return joined + ('/' if directory else '')


def _safe_relative(value: str) -> str:
    r"""Normalizes a stage-relative file name and refuses traversal."""
    relative = value.replace('\\', '/').strip('/')
    if not relative or any(part in ('', '.', '..')
                           for part in relative.split('/')):
        raise ValueError(f'Unsafe Snowflake staged file name {value!r}.')
    return relative


def _relative_stage_name(name: str, location: str) -> Optional[str]:
    r"""Returns a LIST row's name relative to the location being listed.

    Snowflake may prefix an internal-stage result with the stage name, while
    external storage can return a provider path. Searching for the exact
    caller-supplied prefix handles both shapes without depending on the
    current database or identifier case.
    """
    _, prefix, stage_identifier = _split_stage_location(location)
    value = str(name).replace('\\', '/').rstrip('/')
    stage_prefix = resolved(stage_identifier) + '/'
    has_stage_prefix = (
        value.startswith(stage_prefix) if stage_identifier.startswith('"') else
        value[:len(stage_prefix)].casefold() == stage_prefix.casefold())
    if has_stage_prefix:
        value = value[len(stage_prefix):]
    if prefix:
        if value == prefix:
            return ''
        if value.startswith(prefix + '/'):
            return value[len(prefix) + 1:]
        marker = '/' + prefix + '/'
        offset = value.find(marker)
        if offset >= 0:
            return value[offset + len(marker):]
        return None
    # Every location used by this module has a prefix by the time LIST runs,
    # but retain a useful fallback for a caller listing a bare stage.
    return value.split('/', 1)[1] if '/' in value else value


@dataclass(frozen=True)
class _StageObject:
    relative: str
    size: int


class _StageFiles:
    """File operations shared by the stage filesystem."""
    def __init__(self, session: SnowflakeSession) -> None:
        _require_snowpark(session)
        self._session = session

    def _list(self, location: str, *,
              tree: bool = True) -> Dict[str, _StageObject]:
        rows = _rows(self._session,
                     f'LIST {_stage_join(location, directory=tree)}')
        objects: Dict[str, _StageObject] = {}
        for row in rows:
            relative = _relative_stage_name(str(row[0]), location)
            if relative is None:
                continue
            # An exact-file LIST has an empty relative name. Preserve it for
            # the filesystem's exact-file lookup.
            key = relative if not relative else _safe_relative(relative)
            if key in objects:
                raise ValueError(
                    f'Snowflake listed {key!r} more than once under '
                    f'{location!r}.')
            objects[key] = _StageObject(key, int(row[1]))
        return objects

    def _put(self, source: Path, target_dir: str) -> None:
        results = self._session.file.put(str(source), target_dir, parallel=1,
                                         auto_compress=False,
                                         source_compression='NONE',
                                         overwrite=True)
        if not results:
            raise RuntimeError(
                f'Snowflake reported no result while uploading {source} to '
                f'{target_dir}.')

    def remove(self, location: str) -> None:
        r"""Removes every object under a stage location."""
        _rows(self._session, f'REMOVE {_stage_join(location, directory=True)}')
