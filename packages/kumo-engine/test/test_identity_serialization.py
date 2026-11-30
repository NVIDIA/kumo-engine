# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connector identities retain their registration across worker processes."""

import pickle

import pytest
from kumo.engine import SnowflakeConnector, SnowflakeIdentity
from kumo_core.sources.principals import PrincipalStore


@pytest.mark.parametrize("already_registered", [False, True])
def test_worker_restores_identity_registration(
    monkeypatch: pytest.MonkeyPatch,
    already_registered: bool,
) -> None:
    """Deserializing a connector registers its identity exactly once."""
    sender = PrincipalStore()
    monkeypatch.setattr("kumo.engine.connector.identity.store", sender)
    identity = SnowflakeIdentity(account="test-account")
    connector = SnowflakeConnector(
        identity=identity, warehouse="WH", database="DB", schema_name="SC"
    )
    serialized = pickle.dumps(connector)
    receiver = sender if already_registered else PrincipalStore()
    monkeypatch.setattr("kumo.engine.connector.identity.store", receiver)

    restored = pickle.loads(serialized)

    assert receiver.names() == [identity.slug]
    assert receiver.get(restored.identity_id) == sender.get(identity.slug)


def test_conflicting_worker_identity_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A serialized identity cannot alias a different existing principal."""
    monkeypatch.setattr("kumo.engine.connector.identity.store", PrincipalStore())
    original = SnowflakeIdentity(account="first-account")
    conflicting = SnowflakeIdentity(account="second-account")
    conflicting._slug = original.slug

    with pytest.raises(ValueError, match="conflicts"):
        pickle.loads(pickle.dumps(conflicting))
