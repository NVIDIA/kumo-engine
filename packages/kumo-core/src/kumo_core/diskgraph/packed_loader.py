# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coalesce local worker tensors and send HeteroData through normal pickling."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Self, TypeVar

from torch_geometric.data import HeteroData

from kumo_core.diskgraph.hetero_batch import _pin_hetero_batch, coalesce_hetero_batch

_Input = TypeVar("_Input")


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
    """Copy worker tensor values into shared buffers without a custom wire type.

    Args:
        collate: Native runtime-to-HeteroData collator.
        pin_memory: Install a PyG pinning hook for physical backing storages.
    """

    collate: Callable[[_Input], HeteroData]
    pin_memory: bool = False

    def __call__(self, batch: _Input) -> HeteroData:
        """Return a graph ready for normal PyTorch subprocess transport.

        Args:
            batch: Input accepted by the runtime collator.

        Returns:
            HeteroData with coalesced shared CPU tensor storage.

        Raises:
            ValueError: If the collator supplies unsupported tensor layouts.
        """
        data = coalesce_hetero_batch(self.collate(batch))
        return _PinnableHeteroData(data) if self.pin_memory else data
