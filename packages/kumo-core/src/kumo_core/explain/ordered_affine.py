# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Float64 coordinate-ordered accumulation for the existing affine rule."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import torch


@lru_cache(maxsize=1)
def _accumulator():
    """Load the explicitly built CPU helper on first allocation."""
    _library_path = os.environ.get(
        "KUMO_RELEVANCE_AFFINE_LIBRARY",
        str(Path(__file__).with_name("_ordered_affine.so")),
    )
    try:
        _library = ctypes.CDLL(_library_path)
    except OSError as exc:
        raise ImportError(
            "Record relevance requires the ordered affine helper; build ordered_affine.c "
            "as documented in record_relevance.md and set KUMO_RELEVANCE_AFFINE_LIBRARY."
        ) from exc
    _accumulate = _library.ordered_sum
    _accumulate.argtypes = [ctypes.c_void_p] * 4 + [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
    ]
    _accumulate.restype = ctypes.c_int
    return _accumulate


def ordered_sum(weight, scale, transpose=False):
    if type(transpose) is not bool:
        raise ValueError("transpose must be a bool")
    if (
        not isinstance(weight, torch.Tensor)
        or not isinstance(scale, torch.Tensor)
        or weight.device.type != "cpu"
        or scale.device.type != "cpu"
        or weight.dtype != torch.float64
        or scale.dtype != torch.float64
        or weight.layout != torch.strided
        or scale.layout != torch.strided
        or weight.ndim != 2
        or scale.ndim != 1
        or scale.numel() != weight.shape[1 if transpose else 0]
    ):
        raise ValueError("ordered_sum requires compatible dense CPU float64 tensors")
    weight = weight.resolve_neg().contiguous()
    scale = scale.resolve_neg().contiguous()
    output = torch.empty(
        weight.shape[0 if transpose else 1], dtype=torch.float64, device="cpu"
    )
    term = torch.empty_like(output)
    code = _accumulator()(
        weight.data_ptr(),
        scale.data_ptr(),
        output.data_ptr(),
        term.data_ptr(),
        weight.shape[0],
        weight.shape[1],
        int(transpose),
    )
    if code:
        name = (
            ("reconstruction term", "reconstruction sum")
            if transpose
            else ("reverse coefficient term", "reverse coefficient")
        )
        raise ValueError("nonfinite " + name[code - 1])
    return output
