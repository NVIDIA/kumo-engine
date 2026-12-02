# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""Opening a Snowflake connection for a connector, and talking to it.

The bottom of the package: everything above it -- the reader, the sink, the
staging helpers -- reaches a warehouse through this module and nothing else.
That is what keeps one identity rule for both directions of the connection. A
reader that resolved an identity differently from the writer beside it is the
drift this arrangement exists to prevent.

A session is *built here* from the credentials an identity holds, rather than
handed in by the caller. That is what lets the warehouse, database, schema and
role a connector names be set when the connection is made. The alternative --
adopting a session the caller already had and issuing ``USE WAREHOUSE`` on it
-- meant mutating an object shared with whoever else held it, which had to be
serialized with a lock, left the caller's session pointing somewhere it had
not asked for, and could not apply ``role`` at all.

Each engine connector owns its sessions and shares them between its source
and sink backends. Independent connectors never share authenticated sessions.
"""

from __future__ import annotations

import threading
from contextlib import ExitStack, contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple, TypeAlias, Union

from kumo_core.sources.principals import Principal
from kumo_core.sources.sql import resolve_snowflake_identifier
from kumo_snowflake.keys import load_private_key, private_key_bytes
from kumoapi.data_source import (
    SnowflakeAuthenticationKind,
    SnowflakeConnectorResourceConfig,
    SnowflakeIdentityConfig,
    SnowflakeKeyPairCredentials,
    SnowflakePasswordCredentials,
)
from kumoapi.plugin import SourceConnector
from pydantic import SecretStr
from snowflake.snowpark import Session

#: What this module builds and hands upward.
SnowflakeSession: TypeAlias = Session

#: Where Snowpark Container Services mounts the OAuth token, when an identity
#: names no path of its own.
DEFAULT_TOKEN_PATH = '/snowflake/session/token'

#: What ``Session.builder.configs`` is handed. Values are mixed because a
#: key pair reaches the driver as DER bytes while everything else is a string.
_ConnectSettings = Dict[str, Union[str, bytes, bool]]

_TargetKey = Tuple[Tuple[str, str], ...]


def _target_config(
        connector: SourceConnector) -> SnowflakeConnectorResourceConfig:
    r"""Narrows a connector's target to this provider's own.

    A host routes on ``connector.source_type``, so in practice this always
    holds. Checking it is what turns a host that got that wrong into a
    sentence naming what arrived, rather than an attribute error from
    somewhere further in -- the same reason the identity above narrows.
    """
    config = connector.config
    if not isinstance(config, SnowflakeConnectorResourceConfig):
        raise ValueError(
            f"Connector {connector.id!r} points at a "
            f"{config.type.value} target, so it cannot be read as Snowflake.")
    return config


def _quoted(name: str) -> str:
    r"""Quotes an identifier for use in Snowflake SQL."""
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def _quoted_literal(value: str) -> str:
    r"""Escapes a value for use inside a single-quoted SQL literal.

    ``COPY FILES ... FILES = (...)`` takes a list of names, not a bind, so a
    staged path is interpolated; doubling any quote is what keeps a name
    containing one from ending the literal early.
    """
    return value.replace("'", "''")


def _require_snowpark(session: object) -> None:
    r"""Refuses anything that is not a Snowpark session.

    This module builds its own sessions, so a failure here means a caller
    reached in with something else -- a bare DB-API connection, most likely.
    Staging unloads a table and then reads back what landed, and Snowpark is
    what carries a session's warehouse, role and database context through
    those statements.
    """
    if not isinstance(session, Session):
        raise TypeError(
            f"A Snowflake session must be a Snowpark 'Session'; got "
            f"{type(session).__name__!r}.")


def _rows(session: SnowflakeSession, sql: str,
          params: Optional[List[Any]] = None,
          timeout: Optional[int] = None) -> List[Any]:
    r"""Runs ``sql`` and returns its rows as sequences.

    Rows are normalized to tuples so that no driver type escapes this function:
    everything above it works in terms of the schema this module advertised,
    not in terms of what the client produced.

    ``timeout`` bounds the statement in the warehouse rather than the wait
    here, so a query that outlives it is cancelled instead of left running
    while this process stops waiting for it.
    """
    _require_snowpark(session)
    result = session.sql(sql, params=params) if params else session.sql(sql)
    if timeout is None:
        return [tuple(row) for row in result.collect()]
    return [
        tuple(row) for row in result.collect(
            statement_params={
                'STATEMENT_TIMEOUT_IN_SECONDS': str(int(timeout))
            })
    ]


def resolved(value: str) -> str:
    return resolve_snowflake_identifier(value)


def _private_key_der(pem: str, passphrase: Optional[str]) -> bytes:
    r"""Snowflake's driver takes a key-pair credential as DER bytes.

    ``cryptography`` ships with ``snowflake-connector-python``, so parsing
    here costs no dependency the caller did not already have.
    """
    from cryptography.hazmat.primitives import serialization
    return private_key_bytes(load_private_key(pem, passphrase),
                             serialization.Encoding.DER)


def _secret(value: Optional[SecretStr]) -> Optional[str]:
    r"""Unwraps a ``SecretStr`` at the one point the material is used."""
    return None if value is None else value.get_secret_value()


def _snowflake_config(principal: Principal) -> SnowflakeIdentityConfig:
    r"""Narrows an identity to this warehouse's own configuration.

    A connector dispatches on its source type, so a mismatch here means the
    identity named on it belongs to a different provider. Saying so beats the
    attribute error that reading an account off, say, a Databricks config
    would otherwise raise from somewhere further in.
    """
    config = principal.config
    if not isinstance(config, SnowflakeIdentityConfig):
        raise ValueError(
            f"Identity {principal.name!r} is a {config.type.value} "
            f"identity, so it cannot open a Snowflake connection.")
    return config


def _authentication(principal: Principal) -> _ConnectSettings:
    r"""The connect parameters that prove who this identity is.

    Split from the target parameters below because they answer different
    questions -- *who* rather than *where* -- and because only this half
    touches secret material.
    """
    config = _snowflake_config(principal)
    credentials = principal.credentials
    kind = config.authentication
    settings: _ConnectSettings = {'account': config.account}

    if kind is SnowflakeAuthenticationKind.OAUTH_TOKEN_FILE:
        # Ambient by construction: the token is a file the container runtime
        # mounts, and the identity holds only where to read it. Read on every
        # connect rather than cached, because the runtime refreshes the file
        # in place and a token read once goes stale.
        path = config.token_path or DEFAULT_TOKEN_PATH
        try:
            with open(path, 'r', encoding='utf-8') as handle:
                token = handle.read().strip()
        except OSError as error:
            raise ValueError(
                f"Identity {principal.name!r} authenticates with the "
                f"Snowflake OAuth token at {path}, which cannot be read: "
                f"{error.strerror}. This identity works only inside Snowpark "
                f"Container Services, which mounts that file; outside it, "
                f"create an identity with a key pair or a password.") from None
        # A full graph materialization can run without issuing a Snowflake
        # statement for several hours.  Keep the server session alive so the
        # final artifact import does not discover that its mounted OAuth
        # token has expired after all model work has completed.
        settings.update(token=token, authenticator='oauth',
                        client_session_keep_alive=True)
        if config.host:
            settings['host'] = config.host
        return settings

    if config.username is None:
        raise ValueError(f"Identity {principal.name!r} authenticates with "
                         f"{kind.value} but names no username.")
    settings['user'] = config.username
    if isinstance(credentials, SnowflakePasswordCredentials):
        settings['password'] = _secret(credentials.password) or ''
    elif isinstance(credentials, SnowflakeKeyPairCredentials):
        settings['private_key'] = _private_key_der(
            _secret(credentials.private_key) or '',
            _secret(credentials.private_key_passphrase))
    else:
        raise ValueError(
            f"Identity {principal.name!r} declares {kind.value} but holds "
            f"{type(credentials).__name__} credentials.")
    return settings


def _target(connector: Optional[SourceConnector]) -> Dict[str, str]:
    r"""The connect parameters that say *where* statements run.

    Set at connect time, which is the whole reason this module builds its own
    session: a warehouse selected here belongs to this connection, so no other
    caller can move it and nothing has to be restored afterwards.
    """
    if connector is None:
        return {}
    config = _target_config(connector)
    # Connection parameters are identifier *expressions*. Retain delimiters
    # so the driver can distinguish an unquoted name (which Snowflake folds)
    # from a quoted, case-sensitive one. Exact catalog names are derived only
    # for cache identity and SQL/catalog work.
    settings: Dict[str, str] = {
        'database': config.database,
        'schema': config.schema_name,
        # Required by the config, so there is no "no warehouse" case to carry:
        # a connector that named none could not have been constructed.
        'warehouse': config.warehouse,
    }
    if config.role:
        settings['role'] = config.role
    return settings


def _target_key(connector: Optional[SourceConnector]) -> _TargetKey:
    # Cache equivalent unquoted spellings together, but keep case-sensitive
    # quoted identifiers distinct. This is catalog identity, unlike _target's
    # declared connection syntax.
    settings = {
        name: resolved(value)
        for name, value in _target(connector).items()
    }
    return tuple(sorted(settings.items()))


def _is_live(session: Session) -> bool:
    r"""Whether a cached session is still usable, without asking Snowflake.

    ``is_closed`` is the driver's own view, so this costs no round trip --
    which matters because it runs on every cache hit, and the cache exists
    precisely to avoid paying for a connection.

    It catches a session closed underneath us, not one Snowflake expired
    server-side while the driver still believes it holds it. The driver
    refreshes its own token, so that window is narrow; a caller who lands in
    it sees the reconnect error the source area already translates.
    """
    try:
        return not session.connection.is_closed()
    except Exception:
        # A session too broken to report on is not one to hand out.
        return False


class SnowflakeConnection:
    """Own lazy Snowflake sessions for one connector's authentication.

    Args:
        identity: Explicit principal used to open every session.

    Sessions are separated by target when a backend is used directly. Pickling
    retains only the principal; receiving workers open their own sessions.
    """

    def __init__(self, identity: Principal | None) -> None:
        self._identity = identity
        self._lock = threading.RLock()
        self._sessions: dict[_TargetKey, Session] = {}

    @property
    def identity(self) -> Principal | None:
        """Return the principal bound to this connection owner."""
        return self._identity

    def __reduce__(
        self,
    ) -> tuple[type[SnowflakeConnection], tuple[Principal | None]]:
        """Serialize authentication without live sessions or locks."""
        return type(self), (self.identity,)

    def get(self, connector: SourceConnector | None, *, fresh: bool = False) -> Session:
        """Return a live session for the target, opening or replacing it as needed.

        Args:
            connector: Target database, schema, warehouse, and role.
            fresh: Close and replace an existing session.

        Returns:
            A session owned by this connection.

        Raises:
            TypeError: No explicit principal was supplied.
            RuntimeError: Snowflake authentication or connection creation fails.
        """
        if not isinstance(self.identity, Principal):
            raise TypeError(
                "Snowflake backend needs a Principal containing "
                "authentication configuration.")
        key = _target_key(connector)
        with self._lock:
            session = self._sessions.get(key)
            if session is not None and not fresh and _is_live(session):
                return session
            if session is not None:
                del self._sessions[key]
                session.close()
            session = _connect(self.identity, connector)
            self._sessions[key] = session
            return session

    def close(self) -> None:
        """Forget and close all owned sessions; subsequent calls reopen them.

        Raises:
            Exception: A driver fails to close a session, after all closes run.
        """
        with self._lock, ExitStack() as cleanup:
            sessions = list(self._sessions.values())
            self._sessions.clear()
            for session in sessions:
                cleanup.callback(session.close)


@contextmanager
def _owned_session(principal: Principal,
                   connector: Optional[SourceConnector]) -> Iterator[Session]:
    """Open one uncached session and close it when the caller finishes.

    Recovery uses this instead of replacing a cache entry because another
    request can legitimately still be using that shared session.
    """
    session = _connect(principal, connector)
    try:
        yield session
    finally:
        try:
            session.close()
        except Exception:
            pass


def _connect(principal: Principal,
             connector: Optional[SourceConnector]) -> Session:
    settings = {
        **_authentication(principal),
        **_target(connector),
        'application': 'nvidia/kumo-engine',
        'ocsp_fail_open': True,
    }
    try:
        return Session.builder.configs(settings).create()
    except Exception as error:
        where = f' for {connector.id!r}' if connector is not None else ''
        raise RuntimeError(
            f"Could not open a Snowflake session{where} with identity "
            f"{principal.name!r}: {error}") from error


def probe(principal: Principal) -> None:
    r"""Opens a connection for :obj:`principal` and closes it again.

    Half of the ``kumoai_studio.identities`` lifecycle: what proves a credential
    works, rather than reporting what was configured.

    Deliberately not cached: this is asked when a caller wants to know whether
    the credentials work *now*, so reusing a session opened earlier would
    answer a question nobody asked.
    """
    session = _connect(principal, None)
    try:
        session.sql('SELECT 1').collect()
    finally:
        try:
            session.close()
        except Exception:
            # The answer this call exists for is whether `SELECT 1` ran, and
            # that is already settled. A session that will not close cleanly
            # expires server-side on its own, and raising here would replace a
            # credential verdict with a teardown complaint.
            pass


class _SnowflakeSessions:
    r"""Resolving a connector to a live Snowpark session.

    Shared by the two areas that talk to a warehouse --
    :class:`~kumo_snowflake.backend.SnowflakeSourceBackend` and
    :class:`~kumo_snowflake.sink.SnowflakeSinkBackend` --
    because a session is resolved the same way whichever direction the data is
    moving. A reader that resolved identities differently from the writer
    beside it is the whole reason this class is not written twice.

    Args:
        identity: Principal used for all connections opened by this backend.
        connection: Connector-owned connection shared with its other backend.
            Supply this instead of identity.
    """

    def __init__(self, identity: Principal | None = None, *,
                 connection: SnowflakeConnection | None = None) -> None:
        if identity is not None and connection is not None:
            raise ValueError("Pass identity or connection, not both.")
        self._connection = (connection if connection is not None
                            else SnowflakeConnection(identity))

    @property
    def _identity(self) -> Principal | None:
        return self._connection.identity

    @contextmanager
    def _session(self, connector: SourceConnector, *,
                 fresh: bool = False) -> Iterator[SnowflakeSession]:
        r"""Yields a session already pointed at this connector's target.

        No lock and nothing to restore: the session belongs to this
        ``(identity, target)`` pair, so no other caller can move it out from
        under the statements run here.
        """
        self._principal(connector)
        yield self._connection.get(connector, fresh=fresh)

    def _principal(self, connector: SourceConnector) -> Principal:
        if isinstance(self._identity, Principal):
            return self._identity
        raise ValueError(
            f"Connector {connector.id!r} needs a Principal passed to its backend. "
            "Identity name, ID, and slug lookup is no longer supported.")

    def table_location(self, connector: SourceConnector,
                       table_name: str) -> str:
        """``account/"DB"."SCHEMA"."TABLE"``; the account when it resolves."""
        try:
            account = _snowflake_config(self._principal(connector)).account
        except Exception:
            account = None
        qualified = self._qualified(connector, table_name)
        return f'{account}/{qualified}' if account else qualified

    @staticmethod
    def _qualified(connector: SourceConnector, table_name: str) -> str:
        return (f'{_quoted(resolved(_target_config(connector).database))}.'
                f'{_quoted(resolved(_target_config(connector).schema_name))}.'
                f'{_quoted(table_name)}')
