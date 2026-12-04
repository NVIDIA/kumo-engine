# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct Kumo Engine neural components, imported only when graph models are built."""

from __future__ import annotations

import hashlib
import importlib
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from torch import nn

from tfm.contracts.errors import ExtraUnavailableError


def hetero_gnn(**kwargs: Any) -> nn.Module:
    """Instantiate the installed Engine class. Never substitute a local GNN."""
    try:
        module = importlib.import_module("kumo_core.modeling.gnn.hetero")
    except ImportError as error:
        raise ExtraUnavailableError(
            "GNNEncoder requires Kumo Engine's HeteroGNN and its PyG dependencies. "
            "Run `uv sync --extra dev --extra kumo` (pinned kumo-core source). "
            f"Import failed: {error}"
        ) from error
    return module.HeteroGNN(**kwargs)


@lru_cache(maxsize=1)
def engine_version() -> str:
    """Version and installed Engine source digest for exact checkpoint reuse."""
    try:
        identity = "kumo-core:" + version("kumo-core")
    except PackageNotFoundError:
        identity = "kumo-engine:" + version("kumo-engine")
    spec = find_spec("kumo_core")
    if spec is None or spec.submodule_search_locations is None:
        raise ExtraUnavailableError("Cannot identify installed Kumo Engine sources")
    digest = hashlib.sha256()
    found = False
    for location in sorted(spec.submodule_search_locations):
        root = Path(location)
        for path in sorted(root.rglob("*.py")):
            found = True
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
    if not found:
        raise ExtraUnavailableError("Cannot fingerprint installed Kumo Engine sources")
    return identity + ":sha256:" + digest.hexdigest()
