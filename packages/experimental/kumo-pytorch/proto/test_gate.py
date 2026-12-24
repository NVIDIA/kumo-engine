# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The correctness gate (prototype plan §4.1): one unchanged script, byte-identical batches.

Every case runs ``proto/gate_script.py`` under `Runtime.local()` and under a feeder
runtime, with W real processes (``torchrun``, gloo) for W > 1, and compares every rank's
batches (tensor dtype, shape and bytes; metadata; dict key order), fingerprints and
fitted state. Two shuffled epochs and a mid-epoch resume per run. Two must-fail controls
check that a broken resume and a K-dependent dealing are caught.

    pytest proto/test_gate.py   (on devapp_dk; about 15 minutes)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proto.gate import compare, run
from proto.workload import Workload, build

_LOCAL: dict[tuple[str, int], list[dict[str, Any]]] = {}


def runtime(feeders: int, producers: int, channels: list[str], **cluster: Any) -> dict[str, Any]:
    return {
        "cluster": {"kind": "subprocess", "replicas": feeders, "channels": channels, **cluster},
        "producers_per_feeder": producers,
        "channels": channels,
    }


@pytest.fixture(scope="module")
def workload(tmp_path_factory: pytest.TempPathFactory) -> Workload:
    return build(tmp_path_factory.mktemp("gate-hm-xs"))


def local(workload: Workload, contract: str, world: int, tmp: Path) -> list[dict[str, Any]]:
    key = (contract, world)
    if key not in _LOCAL:
        _LOCAL[key] = run(workload.root, tmp / "local", contract=contract, world_size=world)
    return _LOCAL[key]


# (feeders, producers): K = 1, 2, 4 over the TCP channel, both workloads, W = 1, 2, 7
TOPOLOGIES = [(1, 1), (2, 1), (2, 2)]


@pytest.mark.parametrize("world", [1, 2, 7])
@pytest.mark.parametrize(("feeders", "producers"), TOPOLOGIES)
@pytest.mark.parametrize("contract", ["gnn", "sequence"])
def test_k_producers_feeding_w_ranks(
    workload: Workload, tmp_path: Path, contract: str, feeders: int, producers: int, world: int
) -> None:
    remote = run(
        workload.root, tmp_path / "remote", contract=contract, world_size=world,
        runtime=runtime(feeders, producers, ["tcp"]),
    )
    assert compare(remote, local(workload, contract, world, tmp_path)) > 0


@pytest.mark.parametrize("contract", ["gnn", "sequence"])
def test_k_32(workload: Workload, tmp_path: Path, contract: str) -> None:
    remote = run(
        workload.root, tmp_path / "remote", contract=contract, world_size=2,
        runtime=runtime(2, 16, ["tcp"]),
    )
    assert compare(remote, local(workload, contract, 2, tmp_path)) > 0


@pytest.mark.parametrize("channel", ["inprocess", "shm"])
@pytest.mark.parametrize("contract", ["gnn", "sequence"])
def test_t1_one_feeder_one_producer(
    workload: Workload, tmp_path: Path, contract: str, channel: str
) -> None:
    remote = run(
        workload.root, tmp_path / "remote", contract=contract, world_size=1,
        runtime=runtime(1, 1, [channel]),
    )
    assert compare(remote, local(workload, contract, 1, tmp_path)) > 0


@pytest.mark.parametrize("world", [2, 7])
def test_t2_two_feeders_four_producers(workload: Workload, tmp_path: Path, world: int) -> None:
    remote = run(
        workload.root, tmp_path / "remote", contract="sequence", world_size=world,
        runtime=runtime(2, 4, ["tcp"]),
    )
    assert compare(remote, local(workload, "sequence", world, tmp_path)) > 0


@pytest.mark.parametrize("channel", ["grpc", "flight", "shm", "inprocess"])
def test_every_channel_under_ddp(workload: Workload, tmp_path: Path, channel: str) -> None:
    remote = run(
        workload.root, tmp_path / "remote", contract="sequence", world_size=2,
        runtime=runtime(1, 2, [channel]),
    )
    assert compare(remote, local(workload, "sequence", 2, tmp_path)) > 0


def test_replicas_through_the_store(workload: Workload, tmp_path: Path) -> None:
    remote = run(
        workload.root, tmp_path / "remote", contract="sequence", world_size=2,
        runtime=runtime(2, 2, ["tcp"], store=f"file://{tmp_path / 'store'}"),
    )
    assert compare(remote, local(workload, "sequence", 2, tmp_path)) > 0


@pytest.mark.parametrize(
    ("contract", "fault"),
    [("sequence", "broken_resume"), ("gnn", "broken_resume"), ("sequence", "k_dealing")],
)
def test_the_gate_catches_a_deliberate_fault(
    workload: Workload, tmp_path: Path, contract: str, fault: str
) -> None:
    remote = run(
        workload.root, tmp_path / "remote", contract=contract, world_size=2,
        runtime=runtime(1, 2, ["tcp"]), env={"KUMO_PROTO_FAULT": fault},
    )
    with pytest.raises(AssertionError):
        compare(remote, local(workload, contract, 2, tmp_path))
