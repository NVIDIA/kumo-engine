# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coalesce tensors in the queue feeder and receive native HeteroData."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from multiprocessing.reduction import ForkingPickler
from typing import Generic, Self, TypeVar, cast

import torch
from torch import Tensor
from torch._utils import ExceptionWrapper
from torch.utils._pytree import tree_leaves, tree_map_only
from torch_geometric.data import HeteroData

from kumo_core.diskgraph.hetero_batch import (
    _map_tensors,
    _pin_hetero_batch,
    coalesce_hetero_batch,
)
from kumo_core.training.config import _dev_shm_bytes

_Input = TypeVar("_Input")
_Value = TypeVar("_Value")
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _PendingHeteroBatch:
    """Own a completed worker graph until the queue feeder serializes it."""

    data: HeteroData
    shared_memory_limit: int | None = None


def as_packed_hetero_data(data: HeteroData) -> _PackedHeteroData:
    """Enable storage-aware pinning and transfers without copying a packed graph.

    Args:
        data: Native HeteroData whose dense tensors already view packed backing
            buffers. This function records storage ownership; it does not pack
            independent tensors or change graph/store relationships.

    Returns:
        The same graph with packed storage ownership and transfer methods.

    Raises:
        TypeError: If data is not a native HeteroData or a previously marked graph.
    """
    if type(data) not in (HeteroData, _PackedHeteroData):
        raise TypeError("Expected native HeteroData with packed tensor storages")
    object.__setattr__(data, "__class__", _PackedHeteroData)
    result = cast(_PackedHeteroData, data)
    result._record_storages()
    return result


def _receive_batch(
    result: HeteroData | ExceptionWrapper,
) -> HeteroData | ExceptionWrapper:
    """Mark the received graph and record storages in the receiving process."""
    if isinstance(result, HeteroData):
        return as_packed_hetero_data(result)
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
        if batch.shared_memory_limit is None:
            result = coalesce_hetero_batch(batch.data)
        else:
            result = coalesce_hetero_batch(
                batch.data, shared_memory_limit=batch.shared_memory_limit
            )

    except Exception:
        # Queue feeder exceptions otherwise drop the result and strand its reader.
        logger.exception("Failed to pack a DataLoader result in its queue feeder")
        result = ExceptionWrapper(where="in the DataLoader queue feeder")
    return _receive_batch, (result,)


ForkingPickler.register(_PendingHeteroBatch, _reduce_batch)


class _PackedHeteroData(HeteroData):
    """Track packed storage, pin it once, and transfer whole backing buffers."""

    _packed_storages: dict[int, torch.UntypedStorage]

    def _record_storages(self, *, retain_existing_only: bool = False) -> None:
        """Refresh receiver-local storage identities for this batch's lifetime.

        Args:
            retain_existing_only: Track only buffers still referenced after a
                per-tensor transfer; independently copied tensors are not packed.
        """
        previous = self._packed_storages if retain_existing_only else None
        storages: dict[int, torch.UntypedStorage] = {}

        def record(tensor: Tensor) -> Tensor:
            storage = tensor.untyped_storage()
            if previous is None or storage._cdata in previous:
                storages[storage._cdata] = storage
            return tensor

        _map_tensors(self, record)
        object.__setattr__(self, "_packed_storages", storages)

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
            super().pin_memory(*args)
        else:
            _pin_hetero_batch(self)
        self._record_storages()
        return self

    def to(
        self,
        device: torch.device | str | int,
        *args: str,
        non_blocking: bool = False,
    ) -> Self:
        """Transfer backing buffers once and reconstruct their tensor views.

        Args:
            device: Destination accepted by PyG's device transfer interface.
            *args: Optional attributes; selective transfers retain PyG behavior.
            non_blocking: Enqueue CUDA copies without a host wait per buffer.

        Returns:
            This graph with transferred tensors, preserving aliases and strides.

        Raises:
            RuntimeError: If the destination allocation or transfer fails.
        """
        destination = torch.device(device)
        if args or destination.type != "cuda" or not non_blocking:
            super().to(device, *args, non_blocking=non_blocking)
            self._record_storages(retain_existing_only=True)
            return self
        buffers: dict[tuple[torch.dtype, int], Tensor] = {}

        def transfer(tensor: Tensor) -> Tensor:
            if tensor.device == destination:
                return tensor
            storage = tensor.untyped_storage()
            key = (tensor.dtype, storage._cdata)
            if key not in buffers:
                base = tensor.as_strided(
                    (storage.nbytes() // tensor.element_size(),),
                    (1,),
                    storage_offset=0,
                )
                buffers[key] = base.to(destination, non_blocking=True)
            return buffers[key].as_strided(
                tensor.shape, tensor.stride(), storage_offset=tensor.storage_offset()
            )

        _map_tensors(self, transfer)
        self._record_storages()
        return self


@dataclass(frozen=True, slots=True)
class _PackedCollate(Generic[_Input]):
    """Defer shared-buffer allocation and copying to multiprocessing pickling.

    Args:
        collate: Native runtime-to-HeteroData collator.
        shared_memory_limit: Optional per-batch allocation limit in bytes.
    """

    collate: Callable[[_Input], HeteroData]
    shared_memory_limit: int | None = None

    def with_shared_memory_budget(
        self,
        num_workers: int,
        prefetch_factor: int,
    ) -> Self:
        """Budget actual packed bytes against the maximum live batch count.

        Args:
            num_workers: Number of worker subprocesses in the starting pool.
            prefetch_factor: Maximum outstanding batches per worker.

        Returns:
            A collator capped to 90% of currently available SHM divided among
            prefetched batches and two consumer-held batches. If the platform
            cannot report SHM capacity, preserve the existing collator.

        Raises:
            ValueError: If workers or prefetch depth are not positive.
        """
        if num_workers < 1 or prefetch_factor < 1:
            raise ValueError("Workers and prefetch depth must be positive")
        available = _dev_shm_bytes()
        if available is None:
            return self
        in_flight_batches = num_workers * prefetch_factor + 2
        limit = (available * 9 // 10) // in_flight_batches
        return replace(self, shared_memory_limit=limit)

    def __call__(self, batch: _Input) -> _PendingHeteroBatch:
        """Queue a worker-owned graph without copying its tensor values.

        Args:
            batch: Input accepted by the runtime collator.

        Returns:
            A pending result whose reducer packs tensors in the queue feeder.
            The graph must remain read-only until serialization completes.
        """
        return _PendingHeteroBatch(self.collate(batch), self.shared_memory_limit)


def _copy_packed_tensors(value: _Value, batch: object) -> _Value:
    """Separate retained views from the packed input buffers they reference.

    Args:
        value: Tensor or nested output/metric containers to retain.
        batch: Input graph, or a container of input graphs.

    Returns:
        The value with views into packed input storage detached and copied on
        their existing device. Other leaves retain their identity.
    """
    batches = [
        item for item in tree_leaves(batch) if isinstance(item, _PackedHeteroData)
    ]
    if not batches:
        return value
    storage_ids = {key for item in batches for key in item._packed_storages}
    copies: dict[int, Tensor] = {}

    def separate(tensor: Tensor) -> Tensor:
        if (
            tensor.layout != torch.strided
            or tensor.untyped_storage()._cdata not in storage_ids
        ):
            return tensor
        identity = id(tensor)
        if identity not in copies:
            copies[identity] = tensor.detach().clone()
        return copies[identity]

    return tree_map_only(Tensor, separate, value)
