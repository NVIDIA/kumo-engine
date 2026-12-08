# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check tensor values, storage ownership, and opt-in Ray codec registration."""

import gc
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from kumo_core import ray_tensor_serialization as codec


@pytest.mark.parametrize(
    "tensor",
    [
        torch.arange(12).reshape(3, 4),
        torch.tensor(3.5),
        torch.empty(0, 2),
        torch.tensor([True, False]),
        torch.arange(6, dtype=torch.bfloat16),
        torch.tensor([1 + 2j, 3 - 4j]).conj(),
        torch.arange(12).reshape(3, 4).t(),
        torch.arange(20)[4:10],
    ],
)
def test_round_trip_preserves_values_dtype_shape(tensor: torch.Tensor) -> None:
    """Logical values survive scalar, empty, sliced, and non-NumPy dtypes."""
    payload = codec._serialize_tensor(tensor)
    received = codec._deserialize_tensor(payload)
    assert received.dtype == tensor.dtype and received.shape == tensor.shape
    assert torch.equal(received, tensor)
    assert payload[0].nbytes == tensor.numel() * tensor.element_size()
    if tensor.numel():
        assert received.data_ptr() == payload[0].ctypes.data


def test_contiguous_tensor_uses_its_original_bytes() -> None:
    """A contiguous tensor view exposes only its logical slice without a copy."""
    tensor = torch.arange(100)[10:20]
    array, _, _ = codec._serialize_tensor(tensor)
    assert array.ctypes.data == tensor.data_ptr()
    assert array.nbytes == 10 * tensor.element_size()


def test_tensor_keeps_received_buffer_alive() -> None:
    """The reconstructed tensor retains its storage after payload owners expire."""
    tensor = torch.arange(10)
    payload = codec._serialize_tensor(tensor)
    received = codec._deserialize_tensor(payload)
    del tensor, payload
    gc.collect()
    assert received.tolist() == list(range(10))


@pytest.mark.parametrize(
    "tensor",
    [
        torch.ones(2, requires_grad=True),
        torch.ones(2, device="meta"),
        torch.eye(2).to_sparse(),
        torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.qint8),
    ],
)
def test_unsupported_tensor_is_rejected(tensor: torch.Tensor) -> None:
    """The sampling-only codec never silently drops gradients or device state."""
    with pytest.raises(ValueError, match="detached, dense CPU"):
        codec._serialize_tensor(tensor)


@pytest.mark.parametrize(
    "payload",
    [
        (np.zeros(4, dtype=np.float32), torch.float32, (4,)),
        (np.zeros((2, 2), dtype=np.uint8), torch.float32, (1,)),
        (np.zeros(8, dtype=np.uint8)[::2], torch.float32, (1,)),
        (np.zeros(3, dtype=np.uint8), torch.float32, (1,)),
        (np.zeros(4, dtype=np.uint8), torch.float32, (-1,)),
    ],
)
def test_inconsistent_payload_is_rejected(payload: codec._TensorPayload) -> None:
    """Invalid dtype, layout, byte count, and shape fail before reconstruction."""
    with pytest.raises(ValueError, match="dtype and shape"):
        codec._deserialize_tensor(payload)


def test_registration_is_explicit_and_repeatable() -> None:
    """Use Ray's public API only after checking its caller-owned lifecycle."""
    register = Mock()
    runtime = SimpleNamespace(util=SimpleNamespace(register_serializer=register))
    with patch.object(codec, "get_ray", return_value=runtime) as get_ray:
        codec.register_ray_tensor_serializer()
        codec.register_ray_tensor_serializer()
    assert get_ray.call_count == 2
    get_ray.assert_called_with(require_initialized=True)
    assert register.call_count == 2
    register.assert_called_with(
        torch.Tensor,
        serializer=codec._serialize_tensor,
        deserializer=codec._deserialize_tensor,
    )


def test_empty_receive_ignores_ambient_default_device() -> None:
    """Even an empty remote CPU tensor stays on CPU under a device context."""
    with torch.device("meta"):
        result = codec._deserialize_tensor(
            (np.empty(0, dtype=np.uint8), torch.float32, (0, 2))
        )
    assert result.device.type == "cpu" and result.shape == (0, 2)
