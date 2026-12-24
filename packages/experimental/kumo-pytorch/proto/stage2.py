# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage 2: the gate subset and T4-T8 through the Ray, k8s and EC2 launchers.

Infrastructure (subnets, images, the store) is not in the repository: each command takes
a cluster configuration file, a `Runtime.from_config` ``cluster`` mapping without
``replicas``, ``channels`` or ``job_id``, which the command fills in per run.

    python proto/stage2.py seed  --root ~/scratch/s2-xs --size xs --store s3://bucket/store
    python proto/stage2.py gate  --root ~/scratch/s2-xs --cluster ec2.json --name EC2
    python proto/stage2.py bench --root ~/scratch/s1-bench --cluster ray.json --runs T4,T5

Ranks run here (``torchrun``, gloo); feeders run wherever the launcher puts them. Each
line printed is one JSON record.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kumo.pytorch.feeder.service import index_key  # noqa: E402
from kumo.pytorch.runtime.store import open_store  # noqa: E402
from proto.bench import measure  # noqa: E402
from proto.gate import LOCAL, compare, run  # noqa: E402
from proto.workload import build  # noqa: E402

#: name: (workload, W, feeders, producers, channel), plan §3.1. T4's Ray-core channel is
#: not built (FINDINGS F29), so T4 runs over TCP.
RUNS: Mapping[str, tuple[str, int, int, int, str]] = {
    "T4": ("sequence", 1, 4, 8, "tcp"),
    "T5": ("gnn", 4, 2, 8, "flight"),
    "T6-flight": ("sequence", 4, 4, 8, "flight"),
    "T6-grpc": ("sequence", 4, 4, 8, "grpc"),
    "T7": ("gnn", 8, 4, 8, "flight"),
    "T8": ("sequence", 4, 2, 16, "tcp"),
}


def runtime(cluster: Mapping[str, Any], feeders: int, producers: int, channel: str) -> dict[str, Any]:
    return {
        "cluster": {
            **cluster,
            "replicas": feeders,
            "channels": [channel],
            "job_id": f"s2-{uuid.uuid4().hex[:10]}",
        },
        "producers_per_feeder": producers,
        "channels": [channel],
    }


def seed(args: argparse.Namespace) -> None:
    """Build the workload here and put its index in the store, as a previous job would have."""
    workload = build(args.root, args.size)
    store = open_store(args.store)
    assert store is not None
    started = time.perf_counter()
    manifest = store.publish(str(workload.index), index_key(str(workload.index)))
    print(json.dumps({
        "seeded": manifest.key, "files": len(manifest.files), "seconds": time.perf_counter() - started,
    }))


def gate(args: argparse.Namespace) -> None:
    cluster = json.loads(args.cluster.read_text())
    workload = build(args.root, args.size)
    for contract in args.contracts.split(","):
        out = Path(tempfile.mkdtemp(prefix=f"s2-gate-{contract}-"))
        local = run(workload.root, out / "local", contract=contract, world_size=args.world)
        started = time.perf_counter()
        config = runtime(cluster, args.feeders, args.producers, args.channel)
        remote = run(workload.root, out / "remote", contract=contract, world_size=args.world, runtime=config)
        compared = compare(remote, local)
        print(json.dumps({
            "gate": args.name, "contract": contract, "world": args.world,
            "feeders": args.feeders, "producers": args.producers, "channel": args.channel,
            "identical_batches": compared, "seconds": time.perf_counter() - started,
            "first_batch": max(record["first_batch"] for record in remote),
        }), flush=True)


def bench(args: argparse.Namespace) -> None:
    cluster = json.loads(args.cluster.read_text())
    workload = build(args.root, args.size)
    for name in args.runs.split(","):
        contract, world, feeders, producers, channel = RUNS[name]
        if args.world:
            world = args.world
        if args.local:
            result = measure(workload.root, contract, world, dict(LOCAL), args.batches)
            print(json.dumps({"run": f"{name} local", "world": world, **result}), flush=True)
        started = time.perf_counter()
        result = measure(
            workload.root, contract, world, runtime(cluster, feeders, producers, channel), args.batches
        )
        print(json.dumps({
            "run": name, "contract": contract, "world": world, "feeders": feeders,
            "producers": producers, "channel": channel, "wall_seconds": time.perf_counter() - started,
            **result,
        }), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("seed", "gate", "bench"):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--size", default="xs")
    commands.choices["seed"].add_argument("--store", required=True)
    for name in ("gate", "bench"):
        commands.choices[name].add_argument("--cluster", type=Path, required=True)
    gate_parser = commands.choices["gate"]
    gate_parser.add_argument("--name", required=True)
    gate_parser.add_argument("--contracts", default="gnn,sequence")
    gate_parser.add_argument("--world", type=int, default=2)
    gate_parser.add_argument("--feeders", type=int, default=2)
    gate_parser.add_argument("--producers", type=int, default=2)
    gate_parser.add_argument("--channel", default="tcp")
    bench_parser = commands.choices["bench"]
    bench_parser.add_argument("--runs", required=True)
    bench_parser.add_argument("--batches", type=int, default=150)
    bench_parser.add_argument("--world", type=int, default=0)
    bench_parser.add_argument("--local", action="store_true", help="also measure Runtime.local()")
    args = parser.parse_args()
    {"seed": seed, "gate": gate, "bench": bench}[args.command](args)


if __name__ == "__main__":
    main()
