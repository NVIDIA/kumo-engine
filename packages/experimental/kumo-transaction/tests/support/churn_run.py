# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared synthetic CPU data and configuration used by the churn contract tests."""

from examples.pragma_like.prepare_demo import (
    N_USERS,
    PROFILE_ATTRIBUTES,
    churn_book,
    churn_run_config,
)

__all__ = ["N_USERS", "PROFILE_ATTRIBUTES", "churn_book", "churn_run_config"]
