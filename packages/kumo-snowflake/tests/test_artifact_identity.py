# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage artifact authentication uses the caller's principal without a registry."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
from kumo_core.sources.principals import Principal
from kumoapi.data_source import (
    SnowflakeAuthenticationKind,
    SnowflakeIdentityConfig,
)


@pytest.fixture
def artifacts(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the stage adapter with a mocked Snowpark session boundary."""
    session = ModuleType("kumo_snowflake.session")
    session.SnowflakeSession = object
    for name in (
        "_quoted_literal",
        "_require_snowpark",
        "_rows",
        "_sessions",
        "resolved",
    ):
        setattr(session, name, Mock())
    monkeypatch.setitem(sys.modules, session.__name__, session)
    path = Path(__file__).parents[1] / "src/kumo_snowflake/artifacts.py"
    spec = importlib.util.spec_from_file_location("_stage_artifact_identity_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_stage_uses_supplied_principal(artifacts: ModuleType) -> None:
    """Explicit principals open target-free sessions without wrapper adapters."""
    principal = Principal(
        "stage-test",
        SnowflakeIdentityConfig(
            account="account",
            authentication=SnowflakeAuthenticationKind.OAUTH_TOKEN_FILE,
        ),
        None,
    )
    location = artifacts.StageArtifactLocation("@DB.SCHEMA.ARTIFACTS/root", principal)
    result = location._session()
    artifacts._sessions.get.assert_called_once_with(principal, None)
    artifacts._require_snowpark.assert_called_once_with(result)


def test_stage_rejects_name_lookup(artifacts: ModuleType) -> None:
    """A removed name reference fails before opening any Snowflake connection."""
    location = artifacts.StageArtifactLocation("@DB.SCHEMA.ARTIFACTS", "old-name")
    with pytest.raises(ValueError, match="lookup is no longer supported"):
        location._session()
    artifacts._sessions.get.assert_not_called()
