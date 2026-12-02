# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Principals resolve from supplied values without process-local registration."""

import pickle
from types import SimpleNamespace

import pytest
from kumo_core.sources.principals import Principal, resolve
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
    assert resolve([principal], connector="source") is principal
    assert principal.type is IdentityType.S3
    assert principal.credentials is None


def test_identity_wrappers_require_engine_normalization(principal: Principal) -> None:
    """Core accepts connection data rather than inspecting wrapper interfaces."""
    identity = SimpleNamespace(principal=principal)
    with pytest.raises(ValueError, match="needs a Principal"):
        resolve([identity], connector="source")


def test_connector_identity_precedes_backend_default(principal: Principal) -> None:
    """Resolution retains caller preference among explicit principals."""
    default = Principal("default", principal.config, principal.credentials)
    assert resolve([principal, default], connector="source") is principal


def test_supplied_default_can_authenticate_credential_free_metadata(
    principal: Principal,
) -> None:
    """Hosted connector metadata can be paired with an explicit backend principal."""
    metadata = SimpleNamespace(slug="remote-identity")
    assert (
        resolve([metadata, "remote-identity", principal], connector="source")
        is principal
    )


@pytest.mark.parametrize("candidates", [[], [None], [None, None]])
def test_unset_optional_identity_selects_ambient_authentication(
    candidates: list[None],
) -> None:
    """Ambient authentication is selected only when no identity was supplied."""
    assert resolve(candidates, connector="source", optional=True) is None


@pytest.mark.parametrize(
    "reference", ["name", "identity-id", "", SimpleNamespace(slug="slug")]
)
@pytest.mark.parametrize("optional", [False, True])
def test_names_and_ids_cannot_silently_select_ambient_authentication(
    reference: object,
    optional: bool,
) -> None:
    """Removed references raise an actionable error without echoing their contents."""
    with pytest.raises(ValueError, match="lookup is no longer supported"):
        resolve([reference], connector="source", optional=optional)


def test_missing_required_identity_reports_provider_instructions() -> None:
    """Failures describe direct identity inputs rather than a removed registry."""
    with pytest.raises(ValueError, match="Pass a Principal") as error:
        resolve([None], connector="source", fallback="Pass a Principal.")
    assert "needs a Principal" in str(error.value)
    assert "create_identity" not in str(error.value)


def test_invalid_principal_property_is_rejected() -> None:
    """Core rejects wrappers regardless of the shape of their principal property."""
    with pytest.raises(ValueError, match="needs a Principal"):
        resolve([SimpleNamespace(principal="invalid")], connector="source")
