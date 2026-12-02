# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No-argument object-store identities select ambient authentication explicitly."""

import pickle

import pytest
from kumoapi.data_source import (
    ADLSAmbientIdentityConfig,
    ADLSIdentityConfig,
    AzureCloud,
)

from kumo.engine.connector import (
    ADLSConnector,
    ADLSIdentity,
    BigQueryConnector,
    BigQueryIdentity,
    GCSConnector,
    GCSIdentity,
    S3Connector,
    S3Identity,
)


@pytest.mark.parametrize(
    "connector_type,identity_type",
    [
        (S3Connector, S3Identity),
        (GCSConnector, GCSIdentity),
        (ADLSConnector, ADLSIdentity),
    ],
)
def test_omitted_identity_normalizes_to_explicit_ambient_principal(
    connector_type: type[S3Connector] | type[GCSConnector] | type[ADLSConnector],
    identity_type: type[S3Identity] | type[GCSIdentity] | type[ADLSIdentity],
) -> None:
    """Default connectors pass one ambient principal to both provider backends."""
    connector = connector_type()

    assert isinstance(connector.identity, identity_type)
    assert connector._principal is not None
    assert connector._principal.credentials is None
    assert connector.source_backend._identity is connector._principal
    assert connector.sink_backend._identity is connector._principal


def test_ambient_adls_identity_survives_worker_transport() -> None:
    """Serialization retains ambient selection while deferring credential lookup."""
    identity = pickle.loads(pickle.dumps(ADLSIdentity()))

    principal = identity.principal
    assert isinstance(principal.config, ADLSAmbientIdentityConfig)
    assert principal.config.cloud is None
    assert principal.credentials is None


def test_workload_adls_identity_keeps_public_cloud_default() -> None:
    """Existing workload identity calls retain their original configuration."""
    identity = ADLSIdentity(tenant_id="tenant", client_id="client")

    assert identity.principal.config == ADLSIdentityConfig(
        tenant_id="tenant", client_id="client", cloud=AzureCloud.PUBLIC
    )


@pytest.mark.parametrize("tenant_id,client_id", [("tenant", None), (None, "client")])
def test_partial_workload_identity_does_not_select_ambient_auth(
    tenant_id: str | None,
    client_id: str | None,
) -> None:
    """Incomplete workload credentials fail instead of selecting another identity."""
    with pytest.raises(ValueError, match="supplied together"):
        ADLSIdentity(tenant_id=tenant_id, client_id=client_id)


def test_bigquery_omitted_identity_uses_ambient_principal() -> None:
    """Default BigQuery authentication is explicit and resolved only on use."""
    connector = BigQueryConnector(project_id="sample-project", dataset_id="dataset")

    assert isinstance(connector.identity, BigQueryIdentity)
    assert connector._principal is not None
    assert connector._principal.credentials is None
    assert connector.source_backend._connection.identity is connector._principal
    assert connector.sink_backend._connection is connector.source_backend._connection
