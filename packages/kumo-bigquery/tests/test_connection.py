# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connector-owned Google clients isolate authentication and worker state."""

import pickle
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kumo_bigquery import session
from kumo_bigquery.backend import BigQuerySourceBackend
from kumo_bigquery.sink import BigQuerySinkBackend
from kumo_core.sources.principals import Principal
from kumoapi.data_source import (
    BigQueryConnectorResourceConfig,
    BigQueryIdentityConfig,
    GoogleServiceAccountKeyAuthentication,
    GoogleServiceAccountKeyCredentials,
)


@pytest.fixture
def principals() -> tuple[Principal, Principal]:
    """Supply different credentials and accounts under the same display name."""

    def principal(index: int) -> Principal:
        return Principal(
            "shared-name",
            BigQueryIdentityConfig(
                authentication=GoogleServiceAccountKeyAuthentication(
                    project_id="sample-project",
                    client_email=f"reader{index}@sample-project.iam.gserviceaccount.com",
                    client_id=str(index),
                    auth_uri="https://accounts.google.com/o/oauth2/auth",
                    token_uri="https://oauth2.googleapis.com/token",
                )
            ),
            GoogleServiceAccountKeyCredentials(
                private_key_id=f"key-{index}", private_key=f"unused-{index}"
            ),
        )

    return principal(1), principal(2)


@pytest.mark.parametrize("kind", ["query", "read", "write", "storage"])
def test_clients_are_reused_only_within_their_owner(
    monkeypatch: pytest.MonkeyPatch,
    principals: tuple[Principal, Principal],
    kind: str,
) -> None:
    """Same-name principals never reuse another connector's authenticated client."""
    credentials = [Mock(token="first"), Mock(token="second")]
    resolve = Mock(side_effect=credentials)
    build = Mock(side_effect=lambda credential, **_: Mock(credentials=credential))
    monkeypatch.setattr(session, "_credentials_for", resolve)
    monkeypatch.setattr(session, f"_{kind}_client", build)
    first = session.BigQueryConnection(principals[0])
    second = session.BigQueryConnection(principals[1])
    options: dict[str, object] = (
        {"project": "sample-project"} if kind in {"query", "storage"} else {}
    )
    if kind == "query":
        options = {
            "connector": SimpleNamespace(
                config=BigQueryConnectorResourceConfig(
                    project_id="sample-project", dataset_id="dataset", location="US"
                )
            )
        }

    first_client = getattr(first, f"{kind}_client")(**options)
    repeated = getattr(first, f"{kind}_client")(**options)
    second_client = getattr(second, f"{kind}_client")(**options)

    assert repeated is first_client
    assert second_client is not first_client
    assert first_client.credentials is credentials[0]
    assert second_client.credentials is credentials[1]
    assert [call.args[0] for call in resolve.call_args_list] == list(principals)


def test_source_and_sink_share_owner_without_serializing_live_clients(
    monkeypatch: pytest.MonkeyPatch,
    principals: tuple[Principal, Principal],
) -> None:
    """Worker deserialization preserves sharing but opens independent clients."""
    monkeypatch.setattr(session, "_credentials_for", lambda _: Mock(token="token"))
    build = Mock(side_effect=lambda _: Mock())
    monkeypatch.setattr(session, "_read_client", build)
    owner = session.BigQueryConnection(principals[0])
    source = BigQuerySourceBackend(connection=owner)
    sink = BigQuerySinkBackend(connection=owner)
    live = owner.read_client()

    restored_source, restored_sink = pickle.loads(pickle.dumps((source, sink)))
    restored = restored_source._connection

    assert source._connection is sink._connection
    assert restored is restored_sink._connection
    assert restored is not owner
    assert restored.identity == owner.identity
    assert build.call_count == 1
    assert restored.read_client() is not live
    assert build.call_count == 2
    live.close.assert_not_called()


def test_concurrent_calls_open_one_client_and_close_allows_reopening(
    monkeypatch: pytest.MonkeyPatch,
    principals: tuple[Principal, Principal],
) -> None:
    """Concurrent users share one lazy client; close retires it exactly once."""
    monkeypatch.setattr(session, "_credentials_for", lambda _: Mock(token="token"))
    build = Mock(side_effect=lambda _: Mock())
    monkeypatch.setattr(session, "_read_client", build)
    owner = session.BigQueryConnection(principals[0])

    with ThreadPoolExecutor(max_workers=4) as pool:
        clients = list(pool.map(lambda _: owner.read_client(), range(8)))
    owner.close()
    owner.close()
    reopened = owner.read_client()

    assert all(client is clients[0] for client in clients)
    clients[0].close.assert_called_once_with()
    assert reopened is not clients[0]
    assert build.call_count == 2


def test_close_attempts_every_client_after_a_failure(
    monkeypatch: pytest.MonkeyPatch,
    principals: tuple[Principal, Principal],
) -> None:
    """Cleanup errors cannot leave other owned clients unclosed or cached."""
    monkeypatch.setattr(session, "_credentials_for", lambda _: Mock(token="token"))
    read = Mock()
    read.close.side_effect = RuntimeError("close failed")
    write = Mock()
    monkeypatch.setattr(session, "_read_client", lambda _: read)
    monkeypatch.setattr(session, "_write_client", lambda _: write)
    owner = session.BigQueryConnection(principals[0])
    owner.read_client()
    owner.write_client()

    with pytest.raises(RuntimeError, match="close failed"):
        owner.close()

    read.close.assert_called_once_with()
    write.close.assert_called_once_with()
    owner.close()
    assert read.close.call_count == 1


def test_backend_table_locations_use_the_data_project(
    principals: tuple[Principal, Principal],
) -> None:
    """Diagnostic locations identify source data independently of billing."""
    connector = SimpleNamespace(
        config=BigQueryConnectorResourceConfig(
            project_id="sample-project",
            dataset_id="dataset",
            location="US",
            billing_project_id="billing-project",
        )
    )
    owner = session.BigQueryConnection(principals[0])
    source = BigQuerySourceBackend(owner)
    sink = BigQuerySinkBackend(owner)

    assert source.table_location(connector, "events") == "sample-project.dataset.events"
    assert sink.table_location(connector, "events") == "sample-project.dataset.events"
