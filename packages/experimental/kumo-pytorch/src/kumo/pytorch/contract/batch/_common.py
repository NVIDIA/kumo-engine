# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small helpers shared by the declarations in this package."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
from typing import Any

import torch

from kumo.pytorch.contract._frozen import FrozenMapping


def _mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return FrozenMapping(dict(value))


def _probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between zero and one")


def _map_tensors(value: Any, function: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        return function(value)
    if isinstance(value, FrozenMapping):
        return FrozenMapping({name: _map_tensors(item, function) for name, item in value.items()})
    if isinstance(value, OrderedDict):
        return OrderedDict((name, _map_tensors(item, function)) for name, item in value.items())
    if isinstance(value, Mapping):
        return {name: _map_tensors(item, function) for name, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_map_tensors(item, function) for item in value)
    if isinstance(value, list):
        return [_map_tensors(item, function) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return type(value)(
            **{
                item.name: _map_tensors(getattr(value, item.name), function)
                for item in fields(value)
            }
        )
    return value


def _move(value: Any, device: torch.device | str, non_blocking: bool) -> Any:
    return _map_tensors(value, lambda tensor: tensor.to(device, non_blocking=non_blocking))


def _pin(value: Any) -> Any:
    return _map_tensors(
        value, lambda tensor: tensor if (tensor.is_cuda or tensor.is_pinned()) else tensor.pin_memory()
    )
