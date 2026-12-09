# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validation for an optional process-wide PyTorch intra-op budget."""


def validate_cpu_threads(cpu_threads: int | None) -> None:
    if cpu_threads is not None and (
            type(cpu_threads) is not int or cpu_threads < 1):
        raise ValueError('cpu_threads must be a positive integer or None')
