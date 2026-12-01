# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

import kumo.settings


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    monkeypatch.setattr(kumo.settings, "_configured", None)
    monkeypatch.setattr(kumo.settings, "_DEFAULT_SCRATCH_DIR", tmp_path / "default")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def test_configure_sets_the_scratch_dir_and_creates_nothing(tmp_path):
    assert kumo.settings.scratch_dir() == tmp_path / "default"
    kumo.settings.configure(scratch_dir=Path("~/configured"))
    assert kumo.settings.scratch_dir() == tmp_path / "home" / "configured"
    kumo.settings.configure(scratch_dir=None)
    assert kumo.settings.scratch_dir() == tmp_path / "home" / "configured"
    assert not (tmp_path / "home").exists()


@pytest.mark.parametrize("path", ["s3://bucket/scratch", "@stage/scratch"])
def test_remote_paths_are_rejected(path):
    with pytest.raises(ValueError, match="scratch_dir must be a local filesystem path"):
        kumo.settings.configure(scratch_dir=path)


@pytest.mark.parametrize("connector_pair", [False, True])
def test_cluster_root_inputs_are_forwarded_unchanged(
    monkeypatch: pytest.MonkeyPatch, connector_pair: bool
) -> None:
    """Cluster settings accept existing root arguments without adding a wrapper."""
    import sys
    from types import ModuleType
    from unittest.mock import Mock

    runtime = ModuleType("kumo.engine.config")
    configure = Mock()
    monkeypatch.setattr(runtime, "_configure_cluster", configure, raising=False)
    monkeypatch.setitem(sys.modules, "kumo.engine.config", runtime)
    root = (object(), "artifacts") if connector_pair else "s3://bucket/artifacts"
    placement = kumo.settings.ComputeClusterConfig()

    kumo.settings.configure(cluster_config=placement, artifact_root=root)

    configure.assert_called_once_with(placement, root)
    assert configure.call_args.args[1] is root
    assert not hasattr(kumo.settings, "ArtifactRoot")


@pytest.mark.parametrize("root", [17, {}, (), (object(),), (object(), 17)])
def test_invalid_cluster_root_preserves_scratch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, root: object
) -> None:
    """Malformed root arguments fail before changing scratch or invoking Engine."""
    import sys
    from types import ModuleType
    from typing import cast
    from unittest.mock import Mock

    runtime = ModuleType("kumo.engine.config")
    configure = Mock()
    monkeypatch.setattr(runtime, "_configure_cluster", configure, raising=False)
    monkeypatch.setitem(sys.modules, "kumo.engine.config", runtime)
    previous = kumo.settings.scratch_dir()

    with pytest.raises(TypeError, match="artifact_root"):
        kumo.settings.configure(
            scratch_dir=tmp_path / "changed",
            cluster_config=kumo.settings.ComputeClusterConfig(),
            artifact_root=cast(str | tuple[object, str], root),
        )

    assert kumo.settings.scratch_dir() == previous
    configure.assert_not_called()
