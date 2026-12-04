# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider identities retain credentials across transport."""

import pickle

from kumo.engine.connector.identity import S3Identity


def test_identity_retains_credentials_across_pickle() -> None:
    """Transported convenience identities supply explicit connection principals."""
    original = S3Identity(access_key_id="example", secret_access_key="secret")
    identity = pickle.loads(pickle.dumps(original))
    principal = identity.principal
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
