# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional snapshot cache failures obey the configured MLOps error policy."""

from pathlib import Path
from unittest.mock import Mock

import pytest

import kumo.engine as kumo
from kumo.engine._artifact_repository import ArtifactRepository
from kumo.engine._scratch import scoped_scratch_dir


@pytest.mark.parametrize("operation", ["lookup", "load"])
@pytest.mark.parametrize("policy", ["warn", "raise"])
def test_snapshot_cache_failure_honors_mlops_policy(
    graph: kumo.Graph,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    policy: str,
) -> None:
    """Warn mode reuses healthy local data; strict mode rejects failed cache reads."""
    with scoped_scratch_dir(tmp_path / "scratch"):
        settings = kumo.MLOps(str(tmp_path / "exports"), on_error=policy)
        first = graph.snapshot(mlops=settings)
        monkeypatch.setattr(
            ArtifactRepository,
            operation,
            Mock(side_effect=PermissionError("cache access denied")),
        )
        publication = Mock(return_value=first.artifact_handle)
        monkeypatch.setattr(ArtifactRepository, "publish_snapshot", publication)
        if policy == "raise":
            with pytest.raises(RuntimeError, match="Graph.snapshot cache.*denied"):
                graph.snapshot(mlops=settings)
            publication.assert_not_called()
        else:
            with pytest.warns(UserWarning, match="Graph.snapshot cache.*denied"):
                restored = graph.snapshot(mlops=settings)
            assert restored.id == first.id
            assert restored.index_path == first.index_path
            publication.assert_called_once()
