# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct credentials resolve without process-local registration."""

import pickle
import uuid

import pytest
from kumo.engine.connector.identity import S3Identity
from kumo_core.sources.principals import Principal, resolve


def test_direct_identity_survives_pickle_without_store() -> None:
    """Transported convenience identities supply explicit connection principals."""
    original = S3Identity(access_key_id="example", secret_access_key="secret")
    identity = pickle.loads(pickle.dumps(original))
    principal = resolve([identity.principal], connector="s3")
    assert identity.slug == original.slug
    assert principal.credentials.secret_access_key.get_secret_value() == "secret"
    assert "secret" not in repr(identity)


def test_random_slugs_do_not_encode_credentials() -> None:
    """Equivalent credentials have unrelated public identifiers."""
    identities = [
        S3Identity(access_key_id="example", secret_access_key="secret")
        for _ in range(5)
    ]
    assert len({identity.slug for identity in identities}) == 5


def test_colliding_slugs_do_not_alias_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct resolution uses the supplied principal even with identical names."""
    monkeypatch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=1))
    first = S3Identity(access_key_id="first", secret_access_key="secret1")
    second = S3Identity(access_key_id="second", secret_access_key="secret2")
    assert first.slug == second.slug
    assert second.principal.credentials.access_key_id.get_secret_value() == "second"


@pytest.mark.parametrize("reference", ["legacy", "legacy-slug", "identity-legacy"])
def test_legacy_name_and_id_require_explicit_identity(reference: str) -> None:
    """Names and IDs cannot select credentials from a removed global registry."""
    with pytest.raises(ValueError, match="lookup is no longer supported"):
        resolve([reference], connector="s3", optional=True)


def test_core_rejects_unnormalized_engine_identity() -> None:
    """Convenience identities are normalized in engine, outside the core API."""
    with pytest.raises(ValueError, match="needs a Principal"):
        resolve([S3Identity()], connector="s3")


@pytest.mark.parametrize("provider", ["s3", "gcs", "bigquery", "databricks"])
def test_source_backends_use_explicit_principals(provider: str) -> None:
    """Provider authentication paths consume supplied identities without lookup."""
    from types import SimpleNamespace

    from kumo.engine.connector import (
        BigQueryConnector,
        BigQueryIdentity,
        DatabricksConnector,
        DatabricksIdentity,
        GCSConnector,
        GCSIdentity,
        S3Connector,
    )

    connectors = {
        "s3": lambda: S3Connector(identity=S3Identity()),
        "gcs": lambda: GCSConnector(identity=GCSIdentity()),
        "bigquery": lambda: BigQueryConnector(
            project_id="test-project", dataset_id="dataset", identity=BigQueryIdentity()
        ),
        "databricks": lambda: DatabricksConnector(
            catalog="catalog",
            schema_name="schema",
            warehouse_id="warehouse",
            identity=DatabricksIdentity(),
        ),
    }
    connector = connectors[provider]()
    backend = connector.source_backend
    principal = backend._identity
    assert isinstance(principal, Principal)
    assert principal == connector.identity.principal
    assert connector.sink_backend._identity is principal
    assert backend._principal(connector) is principal
    backend._identity = principal
    assert (
        backend._principal(SimpleNamespace(id="remote", identity_id="remote-id"))
        is principal
    )
