# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit principals carry provider configuration and credential material."""

import pickle
from types import SimpleNamespace
from typing import cast

import pytest
from kumo_core.sources.object_store_sessions import ObjectStoreSessions
from kumo_core.sources.principals import Principal
from kumoapi.data_source import (
    IdentityType,
    S3AmbientAuthentication,
    S3IdentityConfig,
    SnowflakeAuthenticationKind,
    SnowflakeIdentityConfig,
    SnowflakeKeyPairCredentials,
)


@pytest.fixture
def principal() -> Principal:
    """Provide an explicit Snowflake principal with redacted credential types."""
    return Principal(
        name="snowflake-test",
        config=SnowflakeIdentityConfig(
            account="account",
            username="reader",
            authentication=SnowflakeAuthenticationKind.KEY_PAIR,
        ),
        credentials=SnowflakeKeyPairCredentials(private_key="unused"),
    )


def test_principal_preserves_configuration_and_credentials(
    principal: Principal,
) -> None:
    """A principal remains self-contained after crossing a process boundary."""
    restored = pickle.loads(pickle.dumps(principal))
    assert restored == principal
    assert restored.type is IdentityType.SNOWFLAKE
    assert restored.credentials.private_key.get_secret_value() == "unused"
    assert "unused" not in repr(restored)


def test_ambient_principal_needs_no_stored_credentials() -> None:
    """Worker-local authentication is explicit in the supplied principal config."""
    principal = Principal(
        "ambient", S3IdentityConfig(authentication=S3AmbientAuthentication()), None
    )
    assert principal.type is IdentityType.S3
    assert principal.credentials is None


def test_object_store_accepts_explicit_ambient_principal() -> None:
    """An ambient configuration is still an explicit authentication choice."""
    principal = Principal(
        "ambient", S3IdentityConfig(authentication=S3AmbientAuthentication()), None
    )
    backend = cast(ObjectStoreSessions, SimpleNamespace(namespace="s3"))

    ObjectStoreSessions.__init__(backend, principal)

    assert backend._identity is principal


@pytest.mark.parametrize(
    "identity", [None, "name", "identity-id", "", SimpleNamespace(slug="slug")]
)
def test_missing_or_invalid_backend_identity_is_rejected(identity: object) -> None:
    """Missing principals fail before credential discovery or connector lookup."""
    backend = cast(ObjectStoreSessions, SimpleNamespace(namespace="s3"))

    with pytest.raises(TypeError, match="explicit Principal"):
        ObjectStoreSessions.__init__(backend, cast(Principal, identity))
