# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit ambient principals for provider tests with mocked authentication."""

from kumo_core.sources.principals import Principal
from kumoapi.data_source import (
    ADLSAmbientIdentityConfig,
    GCSIdentityConfig,
    GoogleAmbientAuthentication,
    S3AmbientAuthentication,
    S3IdentityConfig,
)

AMBIENT_S3_PRINCIPAL = Principal(
    "ambient-s3", S3IdentityConfig(authentication=S3AmbientAuthentication()), None
)
AMBIENT_GCS_PRINCIPAL = Principal(
    "ambient-gcs", GCSIdentityConfig(authentication=GoogleAmbientAuthentication()), None
)
AMBIENT_ADLS_PRINCIPAL = Principal("ambient-adls", ADLSAmbientIdentityConfig(), None)
