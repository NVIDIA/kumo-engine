# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import atexit
import threading
from typing import TypeAlias

from azure.identity import DefaultAzureCredential, WorkloadIdentityCredential
from azure.storage.filedatalake import DataLakeServiceClient
from kumo_core.sources.principals import Principal
from kumoapi.data_source import (
    ADLSAmbientIdentityConfig,
    ADLSIdentityConfig,
    AzureCloud,
)

from .client import create_client
from .clouds import CLOUDS
from .errors import translated

_AzureCredential: TypeAlias = DefaultAzureCredential | WorkloadIdentityCredential


def credential_for(
    principal: Principal, endpoint_suffix: str,
) -> tuple[_AzureCredential, str]:
    """Resolve credentials for the endpoint's Azure cloud.

    Args:
        principal: Explicit ambient or workload identity configuration.
        endpoint_suffix: Azure Data Lake endpoint suffix identifying the cloud.

    Returns:
        An owned Azure credential and the storage audience.

    Raises:
        ValueError: The endpoint is unsupported or conflicts with the identity.
    """
    cloud = next(
        (cloud
         for cloud, values in CLOUDS.items() if values[0] == endpoint_suffix),
        None)
    if cloud is None:
        raise ValueError('Unsupported ADLS endpoint suffix')
    _, audience, authority = CLOUDS[cloud]
    config = principal.config
    if not isinstance(config, (ADLSIdentityConfig, ADLSAmbientIdentityConfig)):
        raise ValueError('The selected identity is not an ADLS identity')
    if config.cloud is not None and config.cloud != cloud:
        raise ValueError(
            'ADLS endpoint does not match the selected identity cloud')
    if isinstance(config, ADLSAmbientIdentityConfig):
        return DefaultAzureCredential(authority=authority), audience
    # Workload identities must never fall back to another ambient principal.
    return WorkloadIdentityCredential(tenant_id=config.tenant_id,
                                      client_id=config.client_id,
                                      authority=authority), audience


_LOCK = threading.RLock()
_SESSIONS: dict[tuple[str, str, str, str],
                tuple[DataLakeServiceClient, _AzureCredential]] = {}


def session_for(
    principal: Principal, account: str, suffix: str
) -> DataLakeServiceClient:
    """Return a cached client bound to an explicit principal and storage account.

    Args:
        principal: Ambient or workload authentication configuration.
        account: Azure storage account name.
        suffix: Data Lake endpoint suffix selecting the Azure cloud.

    Returns:
        The session cache's storage client.

    Raises:
        ValueError: The identity and endpoint configuration are incompatible.
    """
    # Config participates in the key so a rotated identity cannot reuse a
    # client signed as its predecessor. Tokens refresh inside Azure Identity.
    key = (principal.name, repr(principal.config), account, suffix)
    with _LOCK:
        if key not in _SESSIONS:
            with translated():
                credential, _ = credential_for(principal, suffix)
                try:
                    client = create_client(credential, account, suffix)
                except BaseException:
                    credential.close()
                    raise
                _SESSIONS[key] = client, credential
        return _SESSIONS[key][0]


def close(identity_name: str | None = None) -> None:
    """Drop a principal's clients, or every session during process shutdown."""
    with _LOCK:
        keys = [
            key for key in _SESSIONS
            if identity_name is None or key[0] == identity_name
        ]
        sessions = [_SESSIONS.pop(key) for key in keys]
    for client, credential in sessions:
        for resource in (client, credential):
            try:
                resource.close()
            except Exception:
                # Teardown must not prevent closing the remaining sessions
                # or mask the caller's original authentication failure.
                pass


atexit.register(close)


def probe(principal: Principal) -> None:
    """Validate token acquisition; this does not attest storage permissions."""
    config = principal.config
    if not isinstance(config, (ADLSIdentityConfig, ADLSAmbientIdentityConfig)):
        raise ValueError('The selected identity is not an ADLS identity')
    cloud = AzureCloud.PUBLIC if config.cloud is None else config.cloud
    with translated():
        credential, audience = credential_for(principal, CLOUDS[cloud][0])
        with credential:
            credential.get_token(f'{audience}/.default')
