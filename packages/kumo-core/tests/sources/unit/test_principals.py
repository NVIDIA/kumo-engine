# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Principals carry explicit authentication without registry lookup or fallback."""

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


@pytest.mark.parametrize("connector_identity", [None, "legacy", "other-principal"])
def test_object_store_uses_only_backend_principal(
    principal: Principal,
    connector_identity: object,
) -> None:
    """Connector identity metadata cannot override the backend's credentials."""
    other = Principal("other", principal.config, principal.credentials)
    connector = SimpleNamespace(
        id="source",
        identity=other
        if connector_identity == "other-principal"
        else connector_identity,
    )
    backend = cast(ObjectStoreSessions, SimpleNamespace(_identity=principal))

    assert ObjectStoreSessions._principal(backend, connector) is principal


def test_object_store_without_principal_uses_ambient_authentication(
    principal: Principal,
) -> None:
    """A principal on a connector cannot replace an unset backend principal."""
    connector = SimpleNamespace(id="source", identity=principal)
    backend = cast(ObjectStoreSessions, SimpleNamespace(_identity=None))

    assert ObjectStoreSessions._principal(backend, connector) is None


@pytest.mark.parametrize(
    "identity", ["name", "identity-id", "", SimpleNamespace(slug="slug")]
)
def test_invalid_backend_identity_is_rejected(
    principal: Principal,
    identity: object,
) -> None:
    """Invalid backend credentials fail even when a connector has a principal."""
    connector = SimpleNamespace(id="source", identity=principal)
    backend = cast(ObjectStoreSessions, SimpleNamespace(_identity=identity))

    with pytest.raises(ValueError, match="lookup is no longer supported"):
        ObjectStoreSessions._principal(backend, connector)
