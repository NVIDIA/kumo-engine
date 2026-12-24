# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fault drills, tiers 0 and 1 (prototype plan §4.4; Fault tolerance sketch §6).

Each drill runs ``proto/drill_script.py`` with W = 2 ranks under ``torchrun`` against
2 feeders x 2 producers over TCP (subprocess launcher, roster in a file store), strikes
mid-epoch, and compares every rank's batches byte for byte with an uninterrupted
`Runtime.local()` run of the same script, as the gate does. Both workloads: fixed-size
GNN and the length-capped sequence workload under scheme A.

    pytest proto/test_drills.py   (on devapp_dk; about 20 minutes)

``KUMO_DRILL_REPORT=<file>`` appends one JSON row per drill (proto/RESULTS-ft.md).
"""

from __future__ import annotations

import os
import signal
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kumo.pytorch.runtime import wire
from proto.drills import BATCH_SIZE, DRILL_SCRIPT, Drill, alive, probe_fenced, summary
from proto.gate import compare, run
from proto.workload import Workload, build

CONTRACTS = ["gnn", "sequence"]
#: Strike once rank 0 has taken this many batches of epoch 0.
STRIKE_AT = 10

_LOCAL: dict[str, list[dict[str, Any]]] = {}


@pytest.fixture(scope="module")
def workload(tmp_path_factory: pytest.TempPathFactory) -> Workload:
    return build(tmp_path_factory.mktemp("drills-hm-xs"))


def local(workload: Workload, contract: str, tmp: Path) -> list[dict[str, Any]]:
    if contract not in _LOCAL:
        _LOCAL[contract] = run(
            workload.root, tmp / "local", contract=contract, world_size=2,
            script=DRILL_SCRIPT, env={"KUMO_DRILL_STEP": "0", "KUMO_DRILL_BATCH_SIZE": str(BATCH_SIZE)},
        )
    return _LOCAL[contract]


@pytest.fixture
def drill(workload: Workload, tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[Drill]:
    contract = request.node.callspec.params["contract"]
    drill = Drill(workload.root, tmp_path / "remote", contract, f"drill-{uuid.uuid4().hex[:8]}")
    yield drill
    drill.cleanup()


def identical(drill: Drill, workload: Workload, records: list[dict[str, Any]], tmp: Path) -> int:
    return compare(records, local(workload, drill.contract, tmp))


@pytest.mark.parametrize("contract", CONTRACTS)
def test_a_dropped_stream_reconnects_from_its_position(
    drill: Drill, workload: Workload, tmp_path: Path, contract: str
) -> None:
    drill.start()
    drill.wait_progress(0, STRIKE_AT)
    fault = drill.mark("strike", what="close one stream's socket on each rank")
    drill.flag("drop-stream.rank0")
    drill.flag("drop-stream.rank1")
    records = drill.finish()
    reconnected = drill.events("reconnected")
    assert {event["rank"] for event in reconnected} == {0, 1}
    assert not drill.events("rerouted"), "a dropped stream should reconnect to the same producer"
    batches = identical(drill, workload, records, tmp_path)
    summary(drill, "drop a stream", fault, batches=batches, reconnects=len(reconnected))


@pytest.mark.parametrize("contract", CONTRACTS)
def test_a_killed_producer_is_routed_around_and_its_feeder_replaced(
    drill: Drill, workload: Workload, tmp_path: Path, contract: str
) -> None:
    drill.start()
    drill.wait_roster()
    drill.wait_progress(0, STRIKE_AT)
    fault = drill.mark("strike", what="SIGKILL producer 0 of slot 1")
    os.kill(int(drill.producer(1, 0)["pid"]), signal.SIGKILL)
    replaced = drill.wait_event("replaced", slot=1)
    records = drill.finish()
    rerouted = [e for e in drill.events("rerouted") if e["time"] >= fault]
    assert rerouted
    batches = identical(drill, workload, records, tmp_path)
    summary(
        drill, "kill a producer", fault, batches=batches, reroutes=len(rerouted),
        first_reroute_s=round(min(e["time"] for e in rerouted) - fault, 2),
        replaced_s=round(replaced["time"] - fault, 2),
    )


@pytest.mark.parametrize("contract", CONTRACTS)
def test_a_killed_feeder_is_replaced_by_a_new_incarnation(
    drill: Drill, workload: Workload, tmp_path: Path, contract: str
) -> None:
    drill.start()
    drill.wait_roster()
    drill.wait_progress(0, STRIKE_AT)
    fault = drill.mark("strike", what="SIGKILL feeder slot 1")
    os.kill(drill.feeder_pid(1), signal.SIGKILL)
    replaced = drill.wait_event("replaced", slot=1)
    records = drill.finish()
    assert replaced["incarnation"] == 2
    served = [e for e in drill.events("stream opened") if e["target"][:2] == [1, 2]]
    assert served, "no rank used the replacement"
    rerouted = [e for e in drill.events("rerouted") if e["time"] >= fault]
    batches = identical(drill, workload, records, tmp_path)
    summary(
        drill, "kill a feeder", fault, batches=batches, reroutes=len(rerouted),
        first_reroute_s=round(min(e["time"] for e in rerouted) - fault, 2) if rerouted else None,
        replaced_s=round(replaced["time"] - fault, 2), served_by_replacement=len(served),
    )


@pytest.mark.parametrize("contract", CONTRACTS)
def test_a_paused_feeder_is_replaced_and_its_zombie_fenced(
    drill: Drill, workload: Workload, tmp_path: Path, contract: str
) -> None:
    drill.start()
    old = drill.wait_roster()
    record = old.slot(1)
    assert record is not None
    zombie = int(record.report["pid"])  # type: ignore[call-overload]
    endpoint = str(record.report["producers"][0]["endpoints"]["tcp"])  # type: ignore[index]
    drill.wait_progress(0, STRIKE_AT)
    drill.flag("lose-stop.slot1")  # stop can't reach it, as for a partitioned host
    fault = drill.mark("strike", what="SIGSTOP feeder slot 1 and its producers")
    os.killpg(zombie, signal.SIGSTOP)
    suspect = drill.wait_event("suspect", slot=1)
    replaced = drill.wait_event("replaced", slot=1)
    os.killpg(zombie, signal.SIGCONT)
    resumed = drill.mark("strike", what="SIGCONT the old incarnation")
    current = drill.roster().generation
    refused = probe_fenced(endpoint, current)
    assert isinstance(refused, wire.FencedError), refused
    drill.unflag("lose-stop.slot1")
    deadline = time.monotonic() + 60
    while alive(zombie) and time.monotonic() < deadline:
        time.sleep(0.1)
    gone = time.time()
    assert not alive(zombie), "the zombie outlived its lease and the reconcile loop"
    stopped_by = "reconcile" if any(
        "1.1" in str(e.get("handles")) for e in drill.events("stopped strays")
    ) else "own lease"
    records = drill.finish()
    stalled = [e for e in drill.events("excluded") if e["time"] >= fault and e["stalled"]]
    assert stalled, "no rank hedged away from the paused feeder"
    batches = identical(drill, workload, records, tmp_path)
    summary(
        drill, "pause a feeder (SIGSTOP), then resume it", fault, batches=batches,
        hedged_s=round(min(e["time"] for e in stalled) - fault, 2),
        suspect_s=round(suspect["time"] - fault, 2),
        replaced_s=round(replaced["time"] - fault, 2),
        zombie_refused=type(refused).__name__, zombie_gone_s=round(gone - resumed, 2),
        zombie_stopped_by=stopped_by,
    )


@pytest.mark.parametrize("contract", CONTRACTS)
def test_one_rank_cut_from_a_feeder_routes_around_it_alone(
    drill: Drill, workload: Workload, tmp_path: Path, contract: str
) -> None:
    drill.start()
    drill.wait_roster()
    drill.wait_progress(0, STRIKE_AT)
    fault = drill.mark("strike", what="rank 1 loses its path to slot 1")
    drill.flag("cut.rank1.slot1")
    verdict = drill.wait_event("path fault", slot=1)
    records = drill.finish()
    assert not drill.events("draining"), "the leader replaced a feeder only one rank can't reach"
    assert all(e["rank"] == 1 for e in drill.events("rerouted"))
    late = [e for e in drill.events("stream opened") if e["time"] > fault and e["rank"] == 0]
    assert any(e["target"][0] == 1 for e in late), "rank 0 stopped using slot 1"
    batches = identical(drill, workload, records, tmp_path)
    summary(
        drill, "cut one rank from one feeder", fault, batches=batches,
        leader_verdict_s=round(verdict["time"] - fault, 2), replaced=0,
    )


@pytest.mark.parametrize("contract", CONTRACTS)
def test_a_killed_rank_0_restarts_and_readopts_the_feeders(
    drill: Drill, workload: Workload, tmp_path: Path, contract: str
) -> None:
    drill.start(max_restarts=1)
    first = drill.wait_roster()
    drill.wait_progress(0, STRIKE_AT)
    fault = drill.mark("strike", what="SIGKILL rank 0; torchrun restarts every rank")
    os.kill(drill.rank_pid(0), signal.SIGKILL)
    records = drill.finish()
    restarted = [e for e in drill.events("leader started") if e["time"] > fault]
    assert len(restarted) == 1 and restarted[0]["adopted"] == [0, 1] and not restarted[0]["launched"]
    assert drill.roster().generation > first.generation
    batches = identical(drill, workload, records, tmp_path)
    summary(
        drill, "kill rank 0 (torchrun restart)", fault, batches=batches,
        readopted=restarted[0]["adopted"], leader_back_s=round(restarted[0]["time"] - fault, 2),
    )


@pytest.mark.parametrize("contract", CONTRACTS)
def test_a_killed_job_resumes_and_readopts_the_feeders(
    drill: Drill, workload: Workload, tmp_path: Path, contract: str
) -> None:
    drill.start()
    drill.wait_roster()
    drill.wait_progress(0, STRIKE_AT)
    fault = drill.mark("strike", what="SIGKILL torchrun and every rank")
    drill.kill_job()
    drill.start()
    records = drill.finish()
    restarted = [e for e in drill.events("leader started") if e["time"] > fault]
    assert len(restarted) == 1 and restarted[0]["adopted"] == [0, 1]
    batches = identical(drill, workload, records, tmp_path)
    summary(
        drill, "kill the whole job, rerun it", fault, batches=batches,
        readopted=restarted[0]["adopted"], leader_back_s=round(restarted[0]["time"] - fault, 2),
    )


@pytest.mark.parametrize("contract", CONTRACTS)
def test_a_notebook_kernel_leads_and_its_spawned_ranks_follow_a_replacement(
    drill: Drill, workload: Workload, tmp_path: Path, contract: str
) -> None:
    drill.notebook = True
    drill.start()
    drill.wait_roster()
    drill.wait_progress(0, STRIKE_AT)
    fault = drill.mark("strike", what="SIGKILL feeder slot 1 under a notebook kernel")
    os.kill(drill.feeder_pid(1), signal.SIGKILL)
    replaced = drill.wait_event("replaced", slot=1)
    records = drill.finish()
    assert replaced["incarnation"] == 2
    served = [e for e in drill.events("stream opened") if e["target"][:2] == [1, 2]]
    assert {e["rank"] for e in served} == {0, 1}, "a spawned rank never saw the new roster"
    batches = identical(drill, workload, records, tmp_path)
    summary(
        drill, "notebook: kill a feeder", fault, batches=batches,
        replaced_s=round(replaced["time"] - fault, 2), served_by_replacement=len(served),
    )


@pytest.mark.parametrize("contract", CONTRACTS)
def test_a_spawned_rank_cut_from_a_feeder_reports_to_the_kernel(
    drill: Drill, workload: Workload, tmp_path: Path, contract: str
) -> None:
    drill.notebook = True
    drill.start()
    drill.wait_roster()
    drill.wait_progress(0, STRIKE_AT)
    fault = drill.mark("strike", what="spawned rank 1 loses its path to slot 1")
    drill.flag("cut.rank1.slot1")
    verdict = drill.wait_event("path fault", slot=1)
    records = drill.finish()
    assert verdict["ranks"] == [2], "follower rank r reports as rank r + 1"
    assert not drill.events("draining")
    assert all(e["rank"] == 1 for e in drill.events("rerouted"))
    batches = identical(drill, workload, records, tmp_path)
    summary(
        drill, "notebook: cut one rank from one feeder", fault, batches=batches,
        leader_verdict_s=round(verdict["time"] - fault, 2), replaced=0,
    )
