# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct credentials resolve without process-local registration."""

import pickle
import uuid

import pytest
from kumo.engine.connector.identity import S3Identity
from kumo_core.sources.principals import PrincipalStore, identity_id, resolve
from kumoapi.data_source import CreateIdentityArgs


def test_direct_identity_survives_pickle_without_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workers resolve credentials even when their identity store is empty."""
    isolated = PrincipalStore()
    monkeypatch.setattr("kumo_core.sources.principals.store", isolated)
    original = S3Identity(access_key_id="example", secret_access_key="secret")
    identity = pickle.loads(pickle.dumps(original))
    principal = resolve([identity], connector="s3", config_example="", fallback="")
    assert isolated.names() == []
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


def test_legacy_name_id_and_slug_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Existing registered callers still resolve by every legacy identifier."""
    isolated = PrincipalStore()
    monkeypatch.setattr("kumo_core.sources.principals.store", isolated)
    identity = S3Identity()
    isolated.create(
        CreateIdentityArgs(
            display_name="legacy", slug="legacy-slug", config=identity.principal.config
        )
    )
    for reference in ("legacy", "legacy-slug", identity_id("legacy")):
        principal = resolve([reference], connector="s3", config_example="", fallback="")
        assert principal.name == "legacy"


def test_structural_direct_identity_needs_no_store_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Core accepts principal-bearing objects without importing engine types."""
    from types import SimpleNamespace

    isolated = PrincipalStore()
    monkeypatch.setattr("kumo_core.sources.principals.store", isolated)
    identity = SimpleNamespace(principal=S3Identity().principal)
    assert (
        resolve([identity], connector="s3", config_example="", fallback="")
        == identity.principal
    )
    assert isolated.names() == []
