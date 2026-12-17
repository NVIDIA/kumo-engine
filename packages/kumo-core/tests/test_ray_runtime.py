# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional Ray discovery preserves caller ownership and import diagnostics."""

from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
from kumo_core.ray_runtime import available_node_cpus, get_ray


def test_ray_import_does_not_require_a_version_or_initialized_runtime() -> None:
    """Dependency discovery leaves runtime compatibility and setup to the caller."""
    module = ModuleType("ray")
    initialize = MagicMock()
    module.__dict__.update({"__version__": "another-version", "init": initialize})
    with patch.dict("sys.modules", {"ray": module}):
        assert get_ray() is module
    initialize.assert_not_called()


def test_missing_ray_reports_the_optional_extra() -> None:
    """Explain how to install the backend without making Ray a local dependency."""
    with (
        patch.dict("sys.modules", {"ray": None}),
        pytest.raises(ModuleNotFoundError, match=r"kumo-core\[ray\]") as caught,
    ):
        get_ray()
    assert caught.value.name == "ray"


def test_ray_import_preserves_missing_transitive_dependency() -> None:
    """Do not disguise a broken Ray installation as a missing Ray package."""
    error = ModuleNotFoundError("missing Ray dependency", name="other_dependency")
    with (
        patch("builtins.__import__", side_effect=error),
        pytest.raises(ModuleNotFoundError) as caught,
    ):
        get_ray()
    assert caught.value is error


@pytest.mark.parametrize("initialized", [False, True])
def test_initialized_runtime_requirement(initialized: bool) -> None:
    """Validate initialization without starting or stopping the runtime."""
    ray = MagicMock()
    ray.is_initialized.return_value = initialized
    with patch.dict("sys.modules", {"ray": ray}):
        if initialized:
            assert get_ray(require_initialized=True) is ray
        else:
            with pytest.raises(RuntimeError, match="Initialize Ray"):
                get_ray(require_initialized=True)
    ray.init.assert_not_called()
    ray.shutdown.assert_not_called()


def test_available_node_cpus_uses_free_whole_resources() -> None:
    """Use free CPUs rather than total capacity, rounding fractional CPUs down."""
    ray = MagicMock()
    state = ModuleType("ray._private.state")
    query = MagicMock(
        return_value={
            "worker": {"CPU": 7.0},
            "busy": {},
            "fractional": {"CPU": 0.5},
            "partial": {"CPU": 2.75},
            "negative": {"CPU": -1.0},
        }
    )
    state.__dict__["available_resources_per_node"] = query
    with patch.dict("sys.modules", {"ray": ray, state.__name__: state}):
        assert available_node_cpus() == {
            "worker": 7,
            "busy": 0,
            "fractional": 0,
            "partial": 2,
            "negative": 0,
        }
    ray.is_initialized.assert_called_once_with()
    query.assert_called_once_with()
    ray.init.assert_not_called()
