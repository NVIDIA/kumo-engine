# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engine connectors own and share provider connections without global caches."""

import pickle
from unittest.mock import Mock

import pytest

from kumo.engine.connector import (
    BigQueryConnector,
    BigQueryIdentity,
    SnowflakeConnector,
    SnowflakeIdentity,
)


@pytest.fixture(params=["bigquery", "snowflake"])
def connectors(
    request: pytest.FixtureRequest,
) -> tuple[
    BigQueryConnector | SnowflakeConnector, BigQueryConnector | SnowflakeConnector
]:
    """Build distinct connectors using the same public identity and target."""
    if request.param == "bigquery":
        identity = BigQueryIdentity()
        first, second = (
            BigQueryConnector(
                project_id="sample-project",
                dataset_id="dataset",
                identity=identity,
            )
            for _ in range(2)
        )
        return first, second
    snowflake_identity = SnowflakeIdentity(
        account="account", username="reader", password="unused"
    )
    first, second = (
        SnowflakeConnector(
            warehouse="WH",
            database="DB",
            schema_name="SCHEMA",
            identity=snowflake_identity,
        )
        for _ in range(2)
    )
    return first, second


def test_connection_is_shared_by_backends_but_not_by_connectors(
    connectors: tuple[
        BigQueryConnector | SnowflakeConnector, BigQueryConnector | SnowflakeConnector
    ],
) -> None:
    """Equal identity names and targets never merge separate connector owners."""
    first, second = connectors

    assert first._principal is not None and second._principal is not None
    assert first._principal.name == second._principal.name
    assert vars(first.source_backend)["_connection"] is getattr(
        first.sink_backend, "_connection"
    )
    assert vars(first.source_backend)["_connection"] is not getattr(
        second.source_backend, "_connection"
    )


def test_initialized_connectors_pickle_with_one_fresh_owner(
    connectors: tuple[
        BigQueryConnector | SnowflakeConnector, BigQueryConnector | SnowflakeConnector
    ],
) -> None:
    """Cached backend objects retain a shared worker-local owner after transport."""
    connector, _ = connectors
    owner = vars(connector.source_backend)["_connection"]
    assert vars(connector.sink_backend)["_connection"] is owner

    restored = pickle.loads(pickle.dumps(connector))

    assert vars(restored.source_backend)["_connection"] is getattr(
        restored.sink_backend, "_connection"
    )
    assert vars(restored.source_backend)["_connection"] is restored._connection
    assert restored._connection is not owner
    assert restored._connection.identity == owner.identity


def test_close_is_lazy_and_closes_only_the_owned_connection(
    connectors: tuple[
        BigQueryConnector | SnowflakeConnector, BigQueryConnector | SnowflakeConnector
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing an unused connector opens nothing and cannot close another owner."""
    first, second = connectors
    first.close()
    assert "_connection" not in first.__dict__
    first_owner = vars(first.source_backend)["_connection"]
    second_owner = vars(second.source_backend)["_connection"]
    first_close = Mock()
    second_close = Mock()
    monkeypatch.setattr(first_owner, "close", first_close)
    monkeypatch.setattr(second_owner, "close", second_close)

    first.close()

    first_close.assert_called_once_with()
    second_close.assert_not_called()
