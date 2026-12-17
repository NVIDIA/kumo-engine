# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descriptors and fixed text vectors for typed relational rows."""

from collections.abc import Mapping
from dataclasses import dataclass

from torch import Tensor

from tfm.contracts.graph import EdgeType

NUMBER, TEXT, DATE = range(3)
TEXT_MODEL = "intfloat/e5-small-v2"
TEXT_REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
TEXT_WIDTH = 384


@dataclass(frozen=True)
class TypedGraphSchema:
    """Map each adjacent value/presence pair to its column descriptor and type.

    Text values index the fixed semantic bank. The same bank supplies column,
    relation and empty-record descriptors. Neither the schema nor the bank is
    a learned parameter of the graph encoder.
    """

    fields: Mapping[str, tuple[tuple[int, int], ...]]
    roles: Mapping[EdgeType, int]
    semantic: Tensor
    empty: int
