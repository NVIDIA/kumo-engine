# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connector-owned Snowpark sessions isolate accounts and worker state."""

import gc
import logging
import pickle
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kumo_core.sources.principals import Principal
from kumo_snowflake import session
from kumo_snowflake.backend import SnowflakeSourceBackend
from kumo_snowflake.sink import SnowflakeSinkBackend
from kumoapi.data_source import (
    SnowflakeAuthenticationKind,
    SnowflakeConnectorResourceConfig,
    SnowflakeIdentityConfig,
    SnowflakePasswordCredentials,
)
from kumoapi.plugin import SourceConnector


@pytest.fixture
def principals() -> tuple[Principal, Principal]:
    """Supply two accounts with distinct credentials under one display name."""

    def principal(index: int) -> Principal:
        return Principal(
            "shared-name",
            SnowflakeIdentityConfig(
                account=f"account-{index}",
                username=f"reader-{index}",
                authentication=SnowflakeAuthenticationKind.PASSWORD,
            ),
            SnowflakePasswordCredentials(password=f"unused-{index}"),
        )

    return principal(1), principal(2)


@pytest.fixture
def connector() -> SourceConnector:
    """Supply a fixed warehouse target without any authentication fallback."""
    return SimpleNamespace(
        id="connector",
        config=SnowflakeConnectorResourceConfig(
            warehouse="WH", database="DB", schema_name="SCHEMA"
        ),
    )


@pytest.fixture
def connect(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Mock Snowpark creation while keeping real owner and liveness behavior."""
    build = Mock(
        side_effect=lambda *_: Mock(connection=SimpleNamespace(is_closed=lambda: False))
    )
    monkeypatch.setattr(session, "_connect", build)
    return build


def test_same_name_principals_have_independent_sessions(
    principals: tuple[Principal, Principal],
    connector: SourceConnector,
    connect: Mock,
) -> None:
    """Sharing a display name cannot cause cross-account session reuse."""
    first = session.SnowflakeConnection(principals[0])
    second = session.SnowflakeConnection(principals[1])

    live = first.get(connector)

    assert first.get(connector) is live
    assert second.get(connector) is not live
    assert [call.args[0] for call in connect.call_args_list] == list(principals)


def test_source_and_sink_share_owner_without_serializing_live_sessions(
    principals: tuple[Principal, Principal],
    connector: SourceConnector,
    connect: Mock,
) -> None:
    """Workers share their own source/sink owner without inheriting an open session."""
    owner = session.SnowflakeConnection(principals[0])
    source = SnowflakeSourceBackend(connection=owner)
    sink = SnowflakeSinkBackend(connection=owner)
    live = source._connection.get(connector)
    assert sink._connection.get(connector) is live

    restored_source, restored_sink = pickle.loads(pickle.dumps((source, sink)))
    restored = restored_source._connection

    assert restored is restored_sink._connection
    assert restored is not owner
    assert restored.identity == owner.identity
    assert connect.call_count == 1
    assert restored_source._connection.get(connector) is not live
    assert connect.call_count == 2
    live.close.assert_not_called()


def test_concurrent_calls_open_one_session_and_close_allows_reopening(
    principals: tuple[Principal, Principal],
    connector: SourceConnector,
    connect: Mock,
) -> None:
    """Concurrent backend operations reuse the owner's lazy session."""
    owner = session.SnowflakeConnection(principals[0])

    with ThreadPoolExecutor(max_workers=4) as pool:
        sessions = list(pool.map(lambda _: owner.get(connector), range(8)))
    owner.close()
    owner.close()
    reopened = owner.get(connector)

    assert all(live is sessions[0] for live in sessions)
    sessions[0].close.assert_called_once_with()
    assert reopened is not sessions[0]
    assert connect.call_count == 2


def test_closed_session_is_replaced(
    principals: tuple[Principal, Principal],
    connector: SourceConnector,
    connect: Mock,
) -> None:
    """A driver-closed session is never returned to a subsequent caller."""
    owner = session.SnowflakeConnection(principals[0])
    live = owner.get(connector)
    live.connection.is_closed = lambda: True

    assert owner.get(connector) is not live
    live.close.assert_called_once_with()
    assert connect.call_count == 2


def test_distinct_targets_never_reuse_session_context(
    principals: tuple[Principal, Principal],
    connector: SourceConnector,
    connect: Mock,
) -> None:
    """Direct backend use cannot leak a warehouse or role across targets."""
    owner = session.SnowflakeConnection(principals[0])
    other = SimpleNamespace(
        id="other",
        config=SnowflakeConnectorResourceConfig(
            warehouse="OTHER_WH", database="DB", schema_name="SCHEMA", role="OTHER_ROLE"
        ),
    )

    assert owner.get(connector) is not owner.get(other)
    assert connect.call_count == 2


def test_backends_keep_account_qualified_table_locations(
    principals: tuple[Principal, Principal],
    connector: SourceConnector,
) -> None:
    """Removing the base class preserves table quoting and diagnostic locations."""
    owner = session.SnowflakeConnection(principals[0])
    source = SnowflakeSourceBackend(owner)
    sink = SnowflakeSinkBackend(owner)
    expected = 'account-1/"DB"."SCHEMA"."table""name"'

    assert source.table_location(connector, 'table"name') == expected
    assert sink.table_location(connector, 'table"name') == expected


def test_table_locations_without_credentials_remain_available(
    connector: SourceConnector,
) -> None:
    """Diagnostics do not need to authenticate or open a session."""
    source = SnowflakeSourceBackend(session.SnowflakeConnection(None))

    assert source.table_location(connector, "events") == '"DB"."SCHEMA"."events"'


@pytest.mark.parametrize("fresh", [False, True])
def test_failed_stale_session_cleanup_still_reconnects(
    principals: tuple[Principal, Principal],
    connector: SourceConnector,
    connect: Mock,
    caplog: pytest.LogCaptureFixture,
    fresh: bool,
) -> None:
    """Cleanup errors do not prevent replacing an unusable or forced-fresh session."""
    owner = session.SnowflakeConnection(principals[0])
    stale = owner.get(connector)
    stale.connection.is_closed = lambda: not fresh
    stale.close.side_effect = RuntimeError("sensitive credential detail")
    caplog.set_level(logging.ERROR, logger=session.__name__)

    replacement = owner.get(connector, fresh=fresh)

    assert replacement is not stale
    assert owner.get(connector) is replacement
    stale.close.assert_called_once_with()
    assert connect.call_count == 2
    assert "reconnecting" in caplog.text
    assert "sensitive credential detail" not in caplog.text


def test_reconnection_failure_is_not_hidden_by_cleanup_handling(
    principals: tuple[Principal, Principal],
    connector: SourceConnector,
    connect: Mock,
) -> None:
    """Connection creation errors still propagate after stale-session cleanup fails."""
    owner = session.SnowflakeConnection(principals[0])
    stale = owner.get(connector)
    stale.connection.is_closed = lambda: True
    stale.close.side_effect = RuntimeError("old session cleanup failed")
    connect.side_effect = RuntimeError("replacement connection failed")

    with pytest.raises(RuntimeError, match="replacement connection failed"):
        owner.get(connector)


def test_discarded_owner_closes_its_sessions(
    principals: tuple[Principal, Principal],
    connector: SourceConnector,
    connect: Mock,
) -> None:
    """Snowpark's session registry does not keep an otherwise unused owner alive."""
    owner = session.SnowflakeConnection(principals[0])
    live = owner.get(connector)
    owner_ref = weakref.ref(owner)

    del owner
    gc.collect()

    assert owner_ref() is None
    live.close.assert_called_once_with()
    assert connect.call_count == 1


def test_stage_filesystem_retains_its_connection_owner(
    principals: tuple[Principal, Principal],
    connector: SourceConnector,
    connect: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A borrowed filesystem keeps its owner alive after the connector is discarded."""
    monkeypatch.setattr("kumo_snowflake.sink._require_snowpark", lambda _: None)
    monkeypatch.setattr("kumo_snowflake.artifacts._require_snowpark", lambda _: None)
    owner = session.SnowflakeConnection(principals[0])
    live = owner.get(connector)
    backend = SnowflakeSinkBackend(owner)
    filesystem, _ = backend.filesystem(connector, "@DB.SCHEMA.STAGE/root")
    owner_ref = weakref.ref(owner)

    del owner, backend
    gc.collect()
    assert owner_ref() is not None
    live.close.assert_not_called()

    del filesystem
    gc.collect()
    assert owner_ref() is None
    live.close.assert_called_once_with()
    assert connect.call_count == 1


def test_destructor_logs_cleanup_failure_without_secret_contents(
    principals: tuple[Principal, Principal],
    connector: SourceConnector,
    connect: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Finalization reports failure without leaking credentials or raising."""
    owner = session.SnowflakeConnection(principals[0])
    live = owner.get(connector)
    live.close.side_effect = RuntimeError("sensitive credential detail")
    caplog.set_level(logging.ERROR, logger=session.__name__)

    del owner
    gc.collect()

    live.close.assert_called_once_with()
    assert connect.call_count == 1
    assert "Snowflake connection cleanup failed (RuntimeError)" in caplog.text
    assert "sensitive credential detail" not in caplog.text
