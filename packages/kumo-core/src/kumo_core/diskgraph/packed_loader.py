# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack local worker results before IPC and reconstruct them in the consumer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Generic, TypeVar

import torch
from torch import Tensor
from torch_geometric.data import HeteroData

from kumo_core.diskgraph.hetero_batch import (
    BufferRequirement,
    PackedHeteroBatch,
    pack_hetero_batch,
    unpack_hetero_batch,
)

_Input = TypeVar("_Input")


def _allocate_shared_buffers(
    requirements: tuple[BufferRequirement, ...],
) -> tuple[Tensor, ...]:
    return tuple(
        torch.empty(requirement.elements, dtype=requirement.dtype).share_memory_()
        for requirement in requirements
    )


@dataclass(frozen=True, slots=True)
class _PackedLoaderBatch:
    """Let PyTorch pin physical dtype buffers before graph reconstruction."""

    batch: PackedHeteroBatch

    def pin_memory(self) -> _PackedLoaderBatch:
        """Return an envelope with each dtype buffer pinned once.

        Returns:
            A new envelope with unchanged metadata and tensor layouts.

        Raises:
            RuntimeError: If Torch cannot allocate pinned CPU memory.
        """
        return _PackedLoaderBatch(
            replace(
                self.batch,
                buffers=tuple(buffer.pin_memory() for buffer in self.batch.buffers),
            )
        )


@dataclass(frozen=True, slots=True)
class _PackedCollate(Generic[_Input]):
    """Encode a worker result and pack directly into its shared CPU buffers."""

    collate: Callable[[_Input], HeteroData]

    def __call__(self, batch: _Input) -> _PackedLoaderBatch:
        return _PackedLoaderBatch(
            pack_hetero_batch(self.collate(batch), allocate=_allocate_shared_buffers)
        )


def _unpack_loader_batch(batch: object) -> object:
    if isinstance(batch, _PackedLoaderBatch):
        return unpack_hetero_batch(batch.batch)
    return batch
