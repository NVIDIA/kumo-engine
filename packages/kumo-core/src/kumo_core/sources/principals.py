# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained connection principals with no process-global identity registry."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, overload, runtime_checkable

from kumoapi.data_source import IdentityConfig, IdentityCredentials, IdentityType

__all__ = ["DirectIdentity", "IdentityRef", "Principal", "resolve"]


@dataclass(frozen=True)
class Principal:
    """Configuration and credentials used to open a provider connection.

    Args:
        name: Stable connection-cache key, independent of credential contents.
        config: Provider account and authentication configuration.
        credentials: Explicit credentials, or None for worker-local authentication.
    """

    name: str
    config: IdentityConfig
    credentials: IdentityCredentials | None

    @property
    def type(self) -> IdentityType:
        """Return the provider selected by this principal's configuration."""
        return self.config.type


@runtime_checkable
class DirectIdentity(Protocol):
    """An identity supplying its connection principal directly."""

    @property
    def principal(self) -> Principal:
        """Return configuration and credentials for a fresh local session."""
        ...


IdentityRef = Principal | DirectIdentity


@overload
def resolve(
    candidates: Sequence[object],
    *,
    connector: object,
    fallback: str = "",
    optional: Literal[False] = False,
) -> Principal: ...


@overload
def resolve(
    candidates: Sequence[object],
    *,
    connector: object,
    fallback: str = "",
    optional: Literal[True],
) -> Principal | None: ...


@overload
def resolve(
    candidates: Sequence[object],
    *,
    connector: object,
    fallback: str = "",
    optional: bool,
) -> Principal | None: ...


def resolve(
    candidates: Sequence[object],
    *,
    connector: object,
    fallback: str = "",
    optional: bool = False,
) -> Principal | None:
    """Select the first supplied principal or principal-bearing identity.

    Args:
        candidates: Connector identity and backend default, in preference order.
            None entries are ignored. Names, IDs, and credential-free metadata
            cannot authenticate; a later explicit principal may supply a default.
        connector: Connector identifier used in error messages.
        fallback: Provider-specific instructions appended to missing-identity errors.
        optional: Allow no identity to select ambient authentication.

    Returns:
        The first available principal, or None when optional and none was supplied.

    Raises:
        TypeError: An identity's principal property returns an invalid value.
        ValueError: Supplied references cannot authenticate or an identity is required.
    """
    supplied = False
    for candidate in candidates:
        if candidate is None:
            continue
        supplied = True
        if isinstance(candidate, Principal):
            return candidate
        if isinstance(candidate, DirectIdentity):
            principal = candidate.principal
            if not isinstance(principal, Principal):
                raise TypeError("Identity.principal must return a Principal.")
            return principal
    if optional and not supplied:
        return None
    raise ValueError(
        f"Connector {getattr(connector, 'id', connector)!r} needs an identity "
        "object or Principal containing authentication configuration. "
        "Identity name, ID, and slug lookup is no longer supported. "
        f"{fallback}".rstrip()
    )
