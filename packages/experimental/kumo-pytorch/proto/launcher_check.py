# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Labels, find, events and "exit frees the machine" through one launcher.

Starts two feeders with a short lease, lists them by job ID, then goes silent (stops
renewing, as a dead rank 0 would) and polls ``find`` and ``events`` until the feeders'
exits have freed what the launcher started. Whatever is still listed is stopped at the end.

    python proto/launcher_check.py --cluster ec2.json --lease 20s
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kumo.pytorch.runtime import Cluster, FaultPolicy  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster", type=Path, required=True)
    parser.add_argument("--lease", default="20s")
    parser.add_argument("--wait", type=float, default=300.0)
    args = parser.parse_args()
    config = json.loads(args.cluster.read_text())
    kind = config.pop("kind")
    job_id = f"chk-{uuid.uuid4().hex[:8]}"
    factory = {"ray": Cluster.ray, "k8s": Cluster.k8s, "ec2": Cluster.ec2}[kind]
    cluster = factory(2, job_id=job_id, policy=FaultPolicy(lease_grace=args.lease), **config)
    launcher = cluster.launcher
    assert launcher is not None
    started = time.perf_counter()
    topology = cluster.start(producers=1)
    ready = time.perf_counter() - started
    found = launcher.find(job_id)
    events = getattr(launcher, "events", None)
    record: dict[str, object] = {
        "kind": kind, "job_id": job_id, "ready_seconds": round(ready, 1),
        "found": sorted(f"{h.labels.slot}.{h.labels.incarnation}" for h in found),
        "hosts": [feeder.host for feeder in topology.feeders],
        "events_running": [] if events is None else sorted(e.kind for e in events(found)),
    }
    cluster._lease_stop.set()
    silent = time.perf_counter()
    exited_after = None
    while time.perf_counter() - silent < args.wait:
        listed = launcher.find(job_id)
        kinds = [] if events is None else [f"{e.kind}:{e.detail}" for e in events(found)]
        if not listed or (kinds and all(k.startswith("exited") for k in kinds)):
            exited_after = time.perf_counter() - silent
            record["after_lease"] = {"listed": len(listed), "events": kinds}
            break
        time.sleep(3)
    record["freed_seconds_after_silence"] = None if exited_after is None else round(exited_after, 1)
    leftover = launcher.find(job_id)
    record["left_listed_after_exit"] = len(leftover)
    if leftover:
        launcher.stop(leftover)
    time.sleep(5)
    record["listed_after_stop"] = len(launcher.find(job_id))
    print(json.dumps(record))


if __name__ == "__main__":
    main()
