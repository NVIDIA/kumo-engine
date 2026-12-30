# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T7: ranks as pods on two nodes, rank 0 launching feeder pods from inside the cluster.

One rank pod per node runs ``torchrun --nnodes=2`` with the bench script; rank 0's runtime
is the k8s cluster configuration given, so it creates the feeder pods itself. Pods mount
the checkout and the workload by hostPath (a dev cluster stand-in for an image), use host
networking, and write their records to a shared directory, which this script reads.

    python proto/k8s_ranks.py --cluster k8s-internal.json --root ~/scratch/s1-bench \\
        --context kind-arch04 --kubeconfig kind.kubeconfig --namespace arch04-proto
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proto.stage2 import RUNS, runtime  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]


def kubectl(args: argparse.Namespace, *command: str, stdin: str | None = None) -> str:
    done = subprocess.run(
        ["kubectl", "--context", args.context, "--kubeconfig", args.kubeconfig, "--namespace", args.namespace, *command],
        input=stdin, capture_output=True, text=True, check=True,
    )
    return done.stdout


def rank_pod(args: argparse.Namespace, cluster: dict[str, Any], node: str, node_rank: int,
             master: str, out: Path, run: str) -> dict[str, Any]:
    contract, world, feeders, producers, channel = RUNS[run]
    per_node = world // 2
    config = runtime(cluster, feeders, producers, channel)
    env = {
        "KUMO_GATE_ROOT": str(args.root), "KUMO_GATE_OUT": str(out), "KUMO_GATE_CONTRACT": contract,
        "KUMO_RUNTIME": json.dumps(config), "KUMO_BENCH_BATCHES": str(args.batches),
        "KUMO_BENCH_PASS": json.dumps({"gnn": {"batch_size": 256}, "sequence": {"batch_size": 256, "chunk_batches": 8}}[contract]),
        "PYTHONPATH": str(PACKAGE), "OMP_NUM_THREADS": "1", "GLOO_SOCKET_IFNAME": "eth0",
        "PATH": f"{args.bin}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    }
    command = [
        args.python, "-m", "torch.distributed.run", "--nnodes=2", f"--nproc-per-node={per_node}",
        f"--node-rank={node_rank}", f"--master-addr={master}", "--master-port=29600",
        str(PACKAGE / "proto" / "bench_script.py"),
    ]
    mounts = [("scratch", args.mount), ("uvpython", args.uv_python)]
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": f"arch04-ranks-{node_rank}", "labels": {"app.kubernetes.io/name": "arch04-ranks"}},
        "spec": {
            "restartPolicy": "Never", "nodeName": node, "hostNetwork": True, "dnsPolicy": "Default",
            "containers": [{
                "name": "ranks", "image": args.image, "command": command, "workingDir": str(PACKAGE),
                "env": [{"name": key, "value": value} for key, value in env.items()],
                "volumeMounts": [{"name": name, "mountPath": path} for name, path in mounts],
            }],
            "volumes": [{"name": name, "hostPath": {"path": path}} for name, path in mounts],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster", type=Path, required=True, help="k8s cluster config as seen from a pod")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--context", required=True)
    parser.add_argument("--kubeconfig", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--run", default="T7")
    parser.add_argument("--batches", type=int, default=150)
    parser.add_argument("--image", default="ubuntu:22.04")
    parser.add_argument("--python", required=True)
    parser.add_argument("--bin", required=True, help="a directory with kubectl, mounted in the pods")
    parser.add_argument("--mount", required=True, help="hostPath holding the checkout, workload and output")
    parser.add_argument("--uv-python", required=True)
    args = parser.parse_args()
    cluster = json.loads(args.cluster.read_text())
    nodes = json.loads(kubectl(args, "get", "nodes", "-o", "json"))["items"]
    workers = sorted(
        (n["metadata"]["name"], next(a["address"] for a in n["status"]["addresses"] if a["type"] == "InternalIP"))
        for n in nodes if "node-role.kubernetes.io/control-plane" not in n["metadata"]["labels"]
    )[:2]
    out = Path(tempfile.mkdtemp(prefix="t7-", dir=args.mount))
    run = f"{args.run}-{uuid.uuid4().hex[:6]}"
    pods = [rank_pod(args, cluster, name, rank, workers[0][1], out, args.run) for rank, (name, _) in enumerate(workers)]
    started = time.perf_counter()
    kubectl(args, "create", "-f", "-", stdin=json.dumps({"apiVersion": "v1", "kind": "List", "items": pods}))
    try:
        while True:
            phases = [
                json.loads(kubectl(args, "get", "pod", pod["metadata"]["name"], "-o", "json"))["status"].get("phase")
                for pod in pods
            ]
            if all(phase in ("Succeeded", "Failed") for phase in phases):
                break
            time.sleep(2)
        if phases != ["Succeeded", "Succeeded"]:
            logs = kubectl(args, "logs", pods[0]["metadata"]["name"], "--tail=40")
            print(json.dumps({"run": run, "error": phases, "log": logs[-3000:]}))
            return
    finally:
        kubectl(args, "delete", "pod", "--ignore-not-found", "--wait=false", *[p["metadata"]["name"] for p in pods])
    contract, world, feeders, producers, channel = RUNS[args.run]
    ranks = [json.loads(path.read_text()) for path in sorted(out.glob("rank*.json"))]
    print(json.dumps({
        "run": args.run, "contract": contract, "world": world, "nodes": [name for name, _ in workers],
        "feeders": feeders, "producers": producers, "channel": channel,
        "wall_seconds": time.perf_counter() - started, "ranks": len(ranks),
        "batches_per_second": sum(r["steady_batches_per_second"] for r in ranks),
        "first_batch_seconds": max(r["first_batch_seconds"] for r in ranks),
        "setup_seconds": max(r["setup_seconds"] for r in ranks),
        "decode_ms_per_batch": sum(r["decode_ms_per_batch"] for r in ranks) / len(ranks),
        "batches": sum(r["batches"] for r in ranks),
    }))


if __name__ == "__main__":
    main()
