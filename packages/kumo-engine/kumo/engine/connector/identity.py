# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained provider identities with random, credential-independent slugs.

Explicit credentials travel with identities when pickled. Ambient authentication
and referenced token files are resolved independently on each worker.
"""

import uuid
from typing import Optional

from kumo_core.sources.principals import Principal
from kumoapi.data_source import (
    ADLSAmbientIdentityConfig,
    ADLSIdentityConfig,
    AzureCloud,
    BigQueryIdentityConfig,
    DatabricksAuthenticationKind,
    DatabricksIdentityConfig,
    DatabricksOAuthCredentials,
    GCSIdentityConfig,
    GoogleAmbientAuthentication,
    GoogleIdentityAuthentication,
    GoogleServiceAccountKeyAuthentication,
    GoogleServiceAccountKeyCredentials,
    GoogleWorkloadIdentityAuthentication,
    IdentityConfig,
    IdentityCredentials,
    S3AccessKeyAuthentication,
    S3AccessKeyCredentials,
    S3AmbientAuthentication,
    S3AssumeRoleAuthentication,
    S3ConnectionConfig,
    S3IdentityConfig,
    SnowflakeAuthenticationKind,
    SnowflakeIdentityConfig,
    SnowflakeKeyPairCredentials,
    SnowflakePasswordCredentials,
    validate_identity_credentials_match,
)


class Identity:
    r"""Base class for per-provider identity objects.

    Args:
        config: The provider's `kumoapi.data_source.*IdentityConfig`.
        credentials: The matching `kumoapi.data_source.*Credentials`, or
            `None` where the authentication kind carries none (ambient AWS/
            GCP, or a Snowflake OAuth token file).
    """

    def __init__(
        self,
        config: IdentityConfig | ADLSAmbientIdentityConfig,
        credentials: Optional[IdentityCredentials] = None,
    ) -> None:
        validate_identity_credentials_match(config, credentials)
        self._config = config
        self._credentials = credentials
        self._slug = "identity-" + uuid.uuid4().hex

    @property
    def principal(self) -> Principal:
        """Return this identity's connection principal, including credentials."""
        return Principal(self._slug, self._config, self._credentials)

    @property
    def slug(self) -> str:
        """Return the stable, credential-independent identity slug."""
        return self._slug

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(slug={self._slug!r})"


class SnowflakeIdentity(Identity):
    r"""A Snowflake principal, authenticated by password, key pair, or an
    ambient OAuth token file (Snowpark Container Services).

    Specify at most one of `password`/`private_key`. Neither means OAuth
    token-file authentication, matching `SnowflakeAuthenticationKind.
    OAUTH_TOKEN_FILE`.
    """

    def __init__(
        self,
        *,
        account: str,
        username: Optional[str] = None,
        password: Optional[str] = None,
        private_key: Optional[str] = None,
        private_key_passphrase: Optional[str] = None,
        host: Optional[str] = None,
        token_path: Optional[str] = None,
    ) -> None:
        if password is not None and private_key is not None:
            raise ValueError(
                "Specify at most one of password or private_key.")
        credentials: Optional[IdentityCredentials]
        if password is not None:
            authentication = SnowflakeAuthenticationKind.PASSWORD
            credentials = SnowflakePasswordCredentials(password=password)
        elif private_key is not None:
            authentication = SnowflakeAuthenticationKind.KEY_PAIR
            credentials = SnowflakeKeyPairCredentials(
                private_key=private_key,
                private_key_passphrase=private_key_passphrase,
            )
        else:
            authentication = SnowflakeAuthenticationKind.OAUTH_TOKEN_FILE
            credentials = None
        config = SnowflakeIdentityConfig(
            account=account,
            authentication=authentication,
            username=username,
            host=host,
            token_path=token_path,
        )
        super().__init__(config, credentials)


class S3Identity(Identity):
    r"""An AWS principal, authenticated by access key, assume-role, or the
    ambient AWS credential chain (instance profile, `aws configure`,
    environment).

    Specify `access_key_id`/`secret_access_key` together for access-key auth,
    `role_arn` alone for assume-role auth, or neither for the ambient chain.
    """

    def __init__(
        self,
        *,
        access_key_id: Optional[str] = None,
        secret_access_key: Optional[str] = None,
        session_token: Optional[str] = None,
        role_arn: Optional[str] = None,
        partition: str = 'aws',
        connection: Optional[S3ConnectionConfig] = None,
    ) -> None:
        credentials: Optional[IdentityCredentials]
        if access_key_id is not None or secret_access_key is not None:
            if access_key_id is None or secret_access_key is None:
                raise ValueError(
                    "access_key_id and secret_access_key must be given "
                    "together.")
            authentication = S3AccessKeyAuthentication()
            credentials = S3AccessKeyCredentials(
                access_key_id=access_key_id,
                secret_access_key=secret_access_key,
                session_token=session_token,
            )
        elif role_arn is not None:
            authentication = S3AssumeRoleAuthentication(
                partition=partition, role_arn=role_arn)
            credentials = None
        else:
            authentication = S3AmbientAuthentication()
            credentials = None
        config = S3IdentityConfig(authentication=authentication,
                                  connection=connection)
        super().__init__(config, credentials)


def _google_authentication(
    *,
    service_account_key: Optional[dict] = None,
    workload_service_account_email: Optional[str] = None,
) -> tuple[GoogleIdentityAuthentication, Optional[IdentityCredentials]]:
    if service_account_key is not None:
        authentication = GoogleServiceAccountKeyAuthentication(
            project_id=service_account_key['project_id'],
            client_email=service_account_key['client_email'],
            client_id=service_account_key['client_id'],
            auth_uri=service_account_key['auth_uri'],
            token_uri=service_account_key['token_uri'],
        )
        credentials: Optional[IdentityCredentials] = (
            GoogleServiceAccountKeyCredentials(
                private_key_id=service_account_key['private_key_id'],
                private_key=service_account_key['private_key'],
            ))
        return authentication, credentials
    if workload_service_account_email is not None:
        return GoogleWorkloadIdentityAuthentication(
            service_account_email=workload_service_account_email), None
    return GoogleAmbientAuthentication(), None


class GCSIdentity(Identity):
    r"""A Google Cloud principal for GCS, authenticated by a service-account
    key, workload identity impersonation, or Kumo's ambient GCP chain.

    Args:
        service_account_key: A parsed service-account key JSON (the dict a
            downloaded key file deserializes to).
        workload_service_account_email: A service account to impersonate via
            workload identity. Mutually exclusive with
            `service_account_key`; omit both for the ambient chain.
    """

    def __init__(
        self,
        *,
        service_account_key: Optional[dict] = None,
        workload_service_account_email: Optional[str] = None,
    ) -> None:
        authentication, credentials = _google_authentication(
            service_account_key=service_account_key,
            workload_service_account_email=workload_service_account_email,
        )
        config = GCSIdentityConfig(authentication=authentication)
        super().__init__(config, credentials)


class BigQueryIdentity(Identity):
    r"""A Google Cloud principal for BigQuery. See `GCSIdentity`."""

    def __init__(
        self,
        *,
        service_account_key: Optional[dict] = None,
        workload_service_account_email: Optional[str] = None,
    ) -> None:
        authentication, credentials = _google_authentication(
            service_account_key=service_account_key,
            workload_service_account_email=workload_service_account_email,
        )
        config = BigQueryIdentityConfig(authentication=authentication)
        super().__init__(config, credentials)


class DatabricksIdentity(Identity):
    r"""A Databricks principal, authenticated by a service principal's OAuth
    client ID/secret, or by Databricks' own ambient auth-resolution chain.

    Specify `host`/`client_id`/`client_secret` together for OAuth
    service-principal auth. Specify none of them for the ambient chain --
    the same chain a bare `databricks.sdk.WorkspaceClient()` resolves,
    which a notebook's attached execution context satisfies on its own.
    """

    def __init__(
        self,
        *,
        host: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
    ) -> None:
        explicit = (host, client_id, client_secret)
        if any(value is not None for value in explicit) and not all(
                value is not None for value in explicit):
            raise ValueError(
                "host, client_id, and client_secret must be given together, "
                "or all omitted to defer to the ambient auth chain.")
        credentials: Optional[IdentityCredentials]
        if host is not None:
            authentication = DatabricksAuthenticationKind.OAUTH
            credentials = DatabricksOAuthCredentials(
                client_secret=client_secret)
        else:
            authentication = DatabricksAuthenticationKind.AMBIENT
            credentials = None
        config = DatabricksIdentityConfig(
            host=host,
            client_id=client_id,
            authentication=authentication,
        )
        super().__init__(config, credentials)


class ADLSIdentity(Identity):
    """Azure authentication through ambient credentials or a workload token.

    Args:
        tenant_id: Workload tenant, supplied together with client_id. Omit both
            to select the ambient Azure credential chain.
        client_id: Workload application, supplied together with tenant_id.
        cloud: Optional cloud constraint for ambient authentication. Workload
            identities default to public Azure. Ambient storage connections
            infer the cloud from their target endpoint when this is omitted.

    Raises:
        ValueError: Only one workload identifier is supplied, or fields are invalid.
    """

    def __init__(self, *, tenant_id: str | None = None,
                 client_id: str | None = None,
                 cloud: AzureCloud | None = None) -> None:
        if tenant_id is None and client_id is None:
            super().__init__(ADLSAmbientIdentityConfig(cloud=cloud))
            return
        if tenant_id is None or client_id is None:
            raise ValueError("tenant_id and client_id must be supplied together.")
        super().__init__(ADLSIdentityConfig(
            tenant_id=tenant_id, client_id=client_id,
            cloud=AzureCloud.PUBLIC if cloud is None else cloud))
