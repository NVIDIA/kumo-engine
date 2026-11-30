# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deliberate faults for the correctness gate's must-fail controls (prototype only).

``KUMO_PROTO_FAULT=broken_resume`` makes producers resume one batch late;
``KUMO_PROTO_FAULT=k_dealing`` makes producers deal chunk ``c`` shifted by ``c mod K``.
Both act only on the remote path, so the gate must catch them against `Runtime.local()`.
"""

from __future__ import annotations

import os


def active(name: str) -> bool:
    return name in os.environ.get("KUMO_PROTO_FAULT", "").split(",")
