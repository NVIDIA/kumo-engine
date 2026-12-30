# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The prototype's two workloads over one H&M index: fixed-size GNN and length-capped sequence."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import kumo.settings
from e2e.flows import hm_gnn, hm_pragma
from e2e.flows.common import anchors, dataset
from kumo.pytorch.api import AnchorTable, Batching, DataLoaderSpec, DiskGraphEngine, prepare
from kumo.pytorch.datasets import hm

#: Token budget for the sequence workload: about 15-60 customers per batch at size xs.
MAX_TOKENS = 2048


def token_capped_contract() -> DataLoaderSpec:
    """The PRAGMA-style pretraining contract, with batches capped by history tokens."""
    contract = hm_pragma.pretraining_contract()
    batching = Batching(max_samples=256, max_tokens=MAX_TOKENS, length_input="history")
    return dataclasses.replace(contract, batch=dataclasses.replace(contract.batch, batching=batching))


CONTRACTS: Mapping[str, Callable[[], DataLoaderSpec]] = {
    "gnn": hm_gnn.contract,
    "sequence": token_capped_contract,
}

#: Pass settings per workload: fixed-size batches of 32; token-capped chunks of 2 x 64.
PASSES: Mapping[str, Mapping[str, object]] = {
    "gnn": {"batch_size": 32},
    "sequence": {"batch_size": 64, "chunk_batches": 2},
}


@dataclass(frozen=True)
class Workload:
    """H&M data and a DiskGraph index built once under ``root/kumo``."""

    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def scratch(self) -> Path:
        return self.root / "kumo"

    @property
    def index(self) -> Path:
        return Path((self.root / "INDEX").read_text().strip())

    def engine(self) -> DiskGraphEngine:
        """The index as an existing-index engine: every run, local or remote, reads it."""
        return DiskGraphEngine.from_snapshot(
            SimpleNamespace(index_path=str(self.index), id=None), num_threads=4
        )

    def anchors(self) -> AnchorTable:
        return anchors(self.data)


def build(root: Path, size: str = "xs") -> Workload:
    """Generate the data and ingest it once; reuse both when already there."""
    workload = Workload(root)
    if (root / "INDEX").exists():
        return workload
    if not workload.data.exists():
        hm(workload.data, size)
    saved = kumo.settings._configured
    kumo.settings.configure(scratch_dir=workload.scratch)
    try:
        engine = DiskGraphEngine(num_threads=4)
        with prepare(hm_gnn.contract(), dataset(workload.data), engine):
            pass
    finally:
        kumo.settings._configured = saved
    (root / "INDEX").write_text(str(engine.index))
    return workload
