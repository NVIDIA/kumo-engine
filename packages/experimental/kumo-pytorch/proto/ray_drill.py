# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The feeder-kill drill through the Ray launcher: find, stop and replace off one box.

Ranks run here (W = 2, torchrun); feeders are detached Ray actors on the cluster this
host joined (``ray start --address=...``). The kill hook is a Ray task pinned to the
feeder's node that SIGKILLs the feeder process, so the actor sees its child die.

    python proto/ray_drill.py --root ~/scratch/ft-ray/xs --store s3://bucket/ft/store
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import uuid
from pathlib import Path

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proto.drills import BATCH_SIZE, DRILL_SCRIPT, Drill, summary  # noqa: E402
from proto.gate import compare, run  # noqa: E402
from proto.workload import build  # noqa: E402

STRIKE_AT = 10


@ray.remote(num_cpus=0)
def _kill(pid: int) -> str:
    os.kill(pid, signal.SIGKILL)
    return os.uname().nodename


def kill_on_node(host: str, pid: int) -> str:
    """SIGKILL ``pid`` on the Ray node whose hostname is ``host``."""
    if not ray.is_initialized():
        ray.init(address="auto", namespace="kumo-drill", log_to_driver=False)
    node = next(n["NodeID"] for n in ray.nodes() if n["Alive"] and n["NodeManagerHostname"] == host)
    strategy = NodeAffinitySchedulingStrategy(node, soft=False)
    return str(ray.get(_kill.options(scheduling_strategy=strategy).remote(pid)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--store", required=True)
    parser.add_argument("--contract", default="sequence")
    args = parser.parse_args()
    workload = build(args.root)
    local = run(
        workload.root, args.out / "local", contract=args.contract, world_size=2,
        script=DRILL_SCRIPT, env={"KUMO_DRILL_STEP": "0", "KUMO_DRILL_BATCH_SIZE": str(BATCH_SIZE)},
    )
    drill = Drill(
        workload.root, args.out / "remote", args.contract, f"ray-{uuid.uuid4().hex[:8]}",
        cluster={"kind": "ray", "address": "auto"}, store_uri=args.store,
    )
    drill.start()
    try:
        roster = drill.wait_roster(timeout=300)
        record = roster.slot(1)
        assert record is not None
        drill.wait_progress(0, STRIKE_AT, timeout=300)
        fault = drill.mark("strike", what="SIGKILL feeder slot 1 on its Ray node")
        killed_on = kill_on_node(str(record.report["host"]), int(record.report["pid"]))  # type: ignore[call-overload]
        replaced = drill.wait_event("replaced", slot=1, timeout=300)
        records = drill.finish(timeout=900)
    except BaseException:
        drill.cleanup()
        raise
    batches = compare(records, local)
    after = drill.roster().slot(1)
    assert after is not None and after.incarnation == 2
    rerouted = [e for e in drill.events("rerouted") if e["time"] >= fault]
    left = [
        a["name"] for a in ray.util.list_named_actors(all_namespaces=True)
        if a["name"].startswith(f"kumo-feeder.{drill.job_id}.")
    ]
    row = summary(
        drill, "kill a feeder (Ray launcher)", fault, batches=batches, killed_on=killed_on,
        replaced_on=str(after.report["host"]), reroutes=len(rerouted),
        first_reroute_s=round(min(e["time"] for e in rerouted) - fault, 2) if rerouted else None,
        replaced_s=round(replaced["time"] - fault, 2), actors_left=left,
    )
    print(json.dumps(row))


if __name__ == "__main__":
    main()
