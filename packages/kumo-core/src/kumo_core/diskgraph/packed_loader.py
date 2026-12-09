# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coalesce tensors in the queue feeder and receive native HeteroData."""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler
from typing import Generic, Self, TypeVar

from torch._utils import ExceptionWrapper
from torch_geometric.data import HeteroData

from kumo_core.diskgraph.hetero_batch import _pin_hetero_batch, coalesce_hetero_batch

_Input = TypeVar("_Input")
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _PendingHeteroBatch:
    """Own a completed worker graph until the queue feeder serializes it."""

    data: HeteroData
    pin_memory: bool


def _receive_batch(
    result: HeteroData | ExceptionWrapper,
) -> HeteroData | ExceptionWrapper:
    """Expose the native graph or error to PyTorch's normal receiver path."""
    return result


def _reduce_batch(
    batch: _PendingHeteroBatch,
) -> tuple[
    Callable[[HeteroData | ExceptionWrapper], HeteroData | ExceptionWrapper],
    tuple[HeteroData | ExceptionWrapper],
]:
    """Pack in the serializing thread and forward failures as worker errors."""
    result: HeteroData | ExceptionWrapper
    try:
        data = coalesce_hetero_batch(batch.data)
        result = _PinnableHeteroData(data) if batch.pin_memory else data
    except Exception:
        # Queue feeder exceptions otherwise drop the result and strand its reader.
        logger.exception("Failed to pack a DataLoader result in its queue feeder")
        result = ExceptionWrapper(where="in the DataLoader queue feeder")
    return _receive_batch, (result,)


ForkingPickler.register(_PendingHeteroBatch, _reduce_batch)


class _PinnableHeteroData(HeteroData):
    """Use native PyG serialization with a storage-aware pinning hook."""

    def __init__(self, data: HeteroData | None = None) -> None:
        """Borrow a shallow PyG graph copy without copying tensor values.

        Args:
            data: Coalesced graph, or None to construct an empty graph.
        """
        super().__init__()
        if data is not None:
            self.__dict__.update(copy.copy(data).__dict__)
            for store in self.stores:
                store._parent = self

    def pin_memory(self, *args: str) -> Self:
        """Pin backing storages once while preserving tensor aliases and views.

        Args:
            *args: Optional attribute names, retaining PyG's selective behavior.

        Returns:
            This graph with pinned CPU tensors.

        Raises:
            RuntimeError: If Torch cannot allocate pinned CPU memory.
        """
        if args:
            return super().pin_memory(*args)
        _pin_hetero_batch(self)
        return self


@dataclass(frozen=True, slots=True)
class _PackedCollate(Generic[_Input]):
    """Defer shared-buffer allocation and copying to multiprocessing pickling.

    Args:
        collate: Native runtime-to-HeteroData collator.
        pin_memory: Install a PyG pinning hook for physical backing storages.
    """

    collate: Callable[[_Input], HeteroData]
    pin_memory: bool = False

    def __call__(self, batch: _Input) -> _PendingHeteroBatch:
        """Queue a worker-owned graph without copying its tensor values.

        Args:
            batch: Input accepted by the runtime collator.

        Returns:
            A pending result whose reducer packs tensors in the queue feeder.
            The graph must remain read-only until serialization completes.
        """
        return _PendingHeteroBatch(self.collate(batch), self.pin_memory)
