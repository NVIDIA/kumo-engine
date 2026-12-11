# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ray sampler tensor transport with private, writable CPU storage on receipt."""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray

from kumo_core.ray_runtime import get_ray

_TensorPayload: TypeAlias = tuple[NDArray[np.uint8], torch.dtype, tuple[int, ...]]
_PIN_RECEIVED_TENSORS = ContextVar("pin_received_ray_tensors", default=False)


@contextmanager
def _pin_received_tensors(enabled: bool) -> Iterator[None]:
    """Select pinned CPU allocation for tensor decoding in the current context.

    Args:
        enabled: Whether this CUDA-capable receiver requested pinned storage.

    Yields:
        A scope in which the Ray tensor decoder honors the requested setting.
    """
    token = _PIN_RECEIVED_TENSORS.set(enabled)
    try:
        yield
    finally:
        _PIN_RECEIVED_TENSORS.reset(token)


def _serialize_tensor(tensor: torch.Tensor) -> _TensorPayload:
    """Expose logical CPU tensor bytes; copy only to resolve views or strides."""
    if (
        tensor.device.type != "cpu"
        or tensor.layout != torch.strided
        or tensor.is_quantized
        or tensor.is_nested
        or tensor.requires_grad
    ):
        raise ValueError("Ray sampling tensors must be detached, dense CPU tensors")
    contiguous = tensor.resolve_conj().resolve_neg().contiguous()
    array = contiguous.reshape(-1).view(torch.uint8).numpy()
    return array, tensor.dtype, tuple(tensor.shape)


def _deserialize_tensor(payload: _TensorPayload) -> torch.Tensor:
    """Copy logical bytes into writable CPU storage independent of Ray buffers."""
    array, dtype, shape = payload
    if (
        array.dtype != np.uint8
        or array.ndim != 1
        or not array.flags.c_contiguous
        or any(size < 0 for size in shape)
        or array.nbytes != math.prod(shape) * dtype.itemsize
    ):
        raise ValueError("Ray tensor bytes do not match their dtype and shape")
    if not array.size:
        return torch.empty(shape, dtype=dtype, device="cpu")
    if _PIN_RECEIVED_TENSORS.get():
        tensor = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        np.copyto(tensor.reshape(-1).view(torch.uint8).numpy(), array)
        return tensor
    return torch.from_numpy(array.copy()).view(dtype).reshape(shape)


def register_ray_tensor_serializer() -> None:
    """Register NumPy-backed CPU tensor transport in this Ray process.

    Call in sampler actors after Ray initialization. Ray includes the
    reconstruction callback with each tensor; receivers only need this module
    installed. Their serializers remain unchanged. Registration affects every
    ordinary ``torch.Tensor`` sent from this process and leaves local subprocess
    pickling unchanged. Repeating
    registration replaces the same codec and is safe after Ray reinitialization.

    The codec uses Ray's existing NumPy out-of-band transport, including on Ray
    2.37. Each received tensor copies its logical bytes into private, writable
    CPU storage, optionally pinned by the receiver for CUDA transfer. Retained
    targets and in-place writes are independent of Ray's object-store buffers.
    NumPy transport avoids Torch storage pickling; receiver ownership requires
    one copy per tensor.

    Raises:
        ModuleNotFoundError: Ray is not installed.
        RuntimeError: Ray has not been initialized or registration fails.
    """
    ray = get_ray(require_initialized=True)
    ray.util.register_serializer(
        torch.Tensor, serializer=_serialize_tensor, deserializer=_deserialize_tensor
    )
