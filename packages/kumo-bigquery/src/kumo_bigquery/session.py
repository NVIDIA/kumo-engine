# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""Turning a connector into BigQuery clients, and talking to them.

An identity resolves to ``google.auth`` credentials rather than to a client,
because BigQuery is reached through four clients and credentials are the one
thing all four are built from. This module is not lazy about the Google
client libraries the way the SDK's copy of it was: ``kumo_bigquery`` already
carries them as unconditional base dependencies (the platform reader needs
them too), so importing them here costs nothing that importing this package
at all did not already cost.
"""

from __future__ import annotations

import threading
from contextlib import ExitStack
from typing import Any, List

import google.auth.transport.requests
from google.auth.credentials import Credentials
from google.cloud import bigquery, bigquery_storage, storage
from kumo_bigquery.auth import google_credentials
from kumo_core.sources.principals import Principal
from kumoapi.data_source import (
    BigQueryConnectorResourceConfig,
    BigQueryIdentityConfig,
)
from kumoapi.plugin import SourceConnector

#: What an impersonated token is minted for. The platform uses the same scope
#: for BigQuery (``rest/config/identity.py``'s ``_google_scope``), so a local
#: read and a platform read reach the same APIs as the same principal.
_CLOUD_PLATFORM_SCOPE = 'https://www.googleapis.com/auth/cloud-platform'


def _target_config(
        connector: SourceConnector) -> BigQueryConnectorResourceConfig:
    r"""Narrows a connector's target to this provider's own.

    A host routes on ``connector.source_type``, so in practice this always
    holds. Checking it is what turns a host that got that wrong into a
    sentence naming what arrived, rather than an attribute error from
    somewhere further in -- the same reason the identity above narrows.
    """
    config = connector.config
    if not isinstance(config, BigQueryConnectorResourceConfig):
        raise ValueError(
            f"Connector {connector.id!r} points at a "
            f"{config.type.value} target, so it cannot be read as BigQuery.")
    return config


def _name(connector: SourceConnector, table_name: str) -> str:
    config = _target_config(connector)
    return f'{config.project_id}.{config.dataset_id}.{table_name}'


def _qualified(connector: SourceConnector, table_name: str) -> str:
    return f'`{_name(connector, table_name)}`'


def _billing_project(connector: SourceConnector) -> str:
    r"""A dataset is frequently shared read-only, so the project holding the
    data is one its readers cannot run a job in.
    """
    config = _target_config(connector)
    return config.billing_project_id or config.project_id


def _require_credentials(credentials: object) -> None:
    r"""Checked structurally rather than against
    ``google.auth.credentials.Credentials``, so refusing one is not itself
    what makes this module import Google.
    """
    if not (hasattr(credentials, 'refresh') and hasattr(credentials, 'token')):
        raise TypeError(
            f"A BigQuery identity must resolve to google.auth credentials; "
            f"got {type(credentials).__name__!r}.")


def _credentials_for(principal: Principal) -> Credentials:
    r"""Builds the Google credentials a BigQuery identity describes.

    The build itself is :func:`kumo_bigquery.auth.google_credentials`; what
    stays here is the fence, which has to name the area a caller reached for.
    """
    config = principal.config
    if not isinstance(config, BigQueryIdentityConfig):
        raise ValueError(
            f"Identity {principal.name!r} is a {config.type.value} "
            f"identity, so it cannot reach BigQuery.")
    return google_credentials(principal.name, config.authentication,
                              principal.credentials,
                              scope=_CLOUD_PLATFORM_SCOPE)


def probe(principal: Principal) -> None:
    r"""Proves an identity can authenticate.

    Half of the ``kumoai_studio.identities`` lifecycle. Deliberately not cached, and
    not routed through a connector: this is asked when a caller wants to
    know whether the credentials work *now*.
    """
    credentials = _credentials_for(principal)
    _require_credentials(credentials)
    credentials.refresh(google.auth.transport.requests.Request())


def _query_client(credentials: Credentials, *, project: str,
                  location: str) -> Any:
    r"""``location`` is the connector's, because a job submitted without one
    is resolved against the caller's default region and fails on a dataset
    that lives elsewhere.
    """
    return bigquery.Client(credentials=credentials, project=project,
                           location=location)


def _read_client(credentials: Credentials) -> Any:
    return bigquery_storage.BigQueryReadClient(credentials=credentials)


def _write_client(credentials: Credentials) -> Any:
    return bigquery_storage.BigQueryWriteClient(credentials=credentials)


def _storage_client(credentials: Credentials, *, project: str) -> Any:
    return storage.Client(credentials=credentials, project=project)


class BigQueryConnection:
    """Own lazy Google clients for one connector's authentication.

    Args:
        identity: Explicit principal used to authenticate every client.

    Pickling retains only the principal; clients and locks are worker-local.
    """

    def __init__(self, identity: Principal | None) -> None:
        self._identity = identity
        self._lock = threading.RLock()
        self._query: dict[tuple[str, str], Any] = {}
        self._read: Any = None
        self._write: Any = None
        self._storage: dict[str, Any] = {}

    @property
    def identity(self) -> Principal | None:
        """Return the principal bound to this connection owner."""
        return self._identity

    def __reduce__(
        self,
    ) -> tuple[type[BigQueryConnection], tuple[Principal | None]]:
        """Serialize authentication without live Google clients or locks."""
        return type(self), (self.identity,)

    def credentials(self) -> Credentials:
        """Build credentials from this connection's explicit principal.

        Returns:
            Google authentication credentials.

        Raises:
            ValueError: The principal config is invalid for BigQuery.
            TypeError: The principal is absent or credentials are unsupported.
        """
        if not isinstance(self.identity, Principal):
            raise TypeError(
                "BigQuery backend needs a Principal containing "
                "authentication configuration.")
        credentials = _credentials_for(self.identity)
        _require_credentials(credentials)
        return credentials

    def query_client(self, *, project: str, location: str) -> Any:
        """Return the cached query client for the given billing project and region."""
        key = (project, location)
        with self._lock:
            client = self._query.get(key)
            if client is None:
                client = _query_client(self.credentials(), project=project,
                                       location=location)
                self._query[key] = client
            return client

    def read_client(self) -> Any:
        """Return this connection's cached Storage Read API client."""
        with self._lock:
            if self._read is None:
                self._read = _read_client(self.credentials())
            return self._read

    def write_client(self) -> Any:
        """Return this connection's cached Storage Write API client."""
        with self._lock:
            if self._write is None:
                self._write = _write_client(self.credentials())
            return self._write

    def storage_client(self, *, project: str) -> Any:
        """Return the cached Cloud Storage client for the given billing project."""
        with self._lock:
            client = self._storage.get(project)
            if client is None:
                client = _storage_client(self.credentials(), project=project)
                self._storage[project] = client
            return client

    def close(self) -> None:
        """Forget and close every owned client; subsequent calls reopen them.

        Raises:
            Exception: A client fails to close, after all closes run.
        """
        with self._lock, ExitStack() as cleanup:
            clients = [*self._query.values(), *self._storage.values()]
            if self._read is not None:
                clients.append(self._read)
            if self._write is not None:
                clients.append(self._write)
            self._query.clear()
            self._storage.clear()
            self._read = self._write = None
            for client in clients:
                cleanup.callback(client.close)


def _rows(client: Any, sql: str, job_config: Any = None) -> List[Any]:
    r"""Rows are normalized to tuples so that no client type escapes this
    function. A job configuration is passed only when there is one, so a read
    of a physical table asks for exactly what it always did.
    """
    from kumo_bigquery.sql import query_result

    return [tuple(row) for row in query_result(client.query, sql, job_config)]


class _BigQuerySessions:
    r"""Resolving a connector to the BigQuery clients built from its
    identity.

    Args:
        identity: Principal used for all connections opened by this backend.
        connection: Connector-owned clients shared with its other backend.
            Supply this instead of identity.
    """

    def __init__(self, identity: Principal | None = None, *,
                 connection: BigQueryConnection | None = None) -> None:
        if identity is not None and connection is not None:
            raise ValueError("Pass identity or connection, not both.")
        self._connection = (connection if connection is not None
                            else BigQueryConnection(identity))

    @property
    def _identity(self) -> Principal | None:
        return self._connection.identity

    def _credentials(self, connector: SourceConnector) -> Credentials:
        r"""Raw credentials for a connector, for the one caller that needs
        them directly rather than a client built from them:
        ``backend.py``'s reader construction hands a credentials object
        straight to ``BigQuerySourceReader``.

        Defined here rather than inlined at the call site so that a test
        replacing ``_credentials_for`` at the module level -- see
        ``test/_identities.py``'s ``use_session`` -- is seen by every path
        that resolves credentials, including this one. A module that
        imported ``_credentials_for`` directly would keep its own binding of
        the original function and miss the replacement.
        """
        self._principal(connector)
        return self._connection.credentials()

    def table_location(self, connector: SourceConnector,
                       table_name: str) -> str:
        return _name(connector, table_name)

    def _client(self, connector: SourceConnector) -> Any:
        self._principal(connector)
        return self._connection.query_client(
            project=_billing_project(connector),
            location=_target_config(connector).location)

    def _principal(self, connector: SourceConnector) -> Principal:
        if isinstance(self._identity, Principal):
            return self._identity
        raise ValueError(
            f"Connector {connector.id!r} needs a Principal passed to its backend. "
            "Identity name, ID, and slug lookup is no longer supported.")
