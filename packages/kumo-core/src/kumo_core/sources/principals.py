# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained connection principals with no process-global identity registry."""

from dataclasses import dataclass

from kumoapi.data_source import IdentityConfig, IdentityCredentials, IdentityType

__all__ = ["Principal"]


@dataclass(frozen=True)
class Principal:
    """Configuration and credentials used to open a provider connection.

    Args:
        name: Diagnostic label, independent of credentials and connection ownership.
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
