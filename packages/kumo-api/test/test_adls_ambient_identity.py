# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local ADLS ambient authentication preserves the hosted identity contract."""

from dataclasses import asdict

import pytest
from pydantic import SecretStr, TypeAdapter, ValidationError

from kumoapi.data_source import (
    ADLSAmbientIdentityConfig,
    AzureCloud,
    CreateIdentityArgs,
    IdentityConfig,
    IdentityType,
    S3AccessKeyCredentials,
    validate_identity_credentials_match,
)


def test_ambient_config_has_no_stored_credentials_or_default_cloud() -> None:
    """Ambient authentication selects its authority from the storage endpoint."""
    config = ADLSAmbientIdentityConfig()

    validate_identity_credentials_match(config, None)

    assert config.type is IdentityType.ADLS
    assert config.mode == "ambient"
    assert config.cloud is None


@pytest.mark.parametrize("cloud", list(AzureCloud))
def test_ambient_config_can_constrain_the_cloud(cloud: AzureCloud) -> None:
    """Callers may require a specific Azure cloud explicitly."""
    assert ADLSAmbientIdentityConfig(cloud=cloud).cloud is cloud


def test_ambient_config_rejects_unused_stored_credentials() -> None:
    """An ambient principal cannot silently ignore supplied secret material."""
    config = ADLSAmbientIdentityConfig()
    credentials = S3AccessKeyCredentials(access_key_id=SecretStr("unused"),
                                         secret_access_key=SecretStr("unused"))

    with pytest.raises(ValueError,
                       match="config and credential types must match"):
        validate_identity_credentials_match(config, credentials)


def test_hosted_identity_schema_remains_workload_only() -> None:
    """Local ambient ADLS configs do not expand hosted identity schemas."""
    schema = TypeAdapter(IdentityConfig).json_schema()
    fields = schema["$defs"]["ADLSIdentityConfig"]

    assert set(fields["required"]) == {"tenant_id", "client_id", "cloud"}
    assert "ADLSAmbientIdentityConfig" not in schema["$defs"]
    with pytest.raises(ValidationError):
        TypeAdapter(CreateIdentityArgs).validate_python({
            "display_name":
            "ambient",
            "config":
            asdict(ADLSAmbientIdentityConfig()),
        })
