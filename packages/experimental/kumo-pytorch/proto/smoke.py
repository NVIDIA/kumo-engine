# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Quick check: one contract, one world size, local against one runtime configuration."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proto.gate import LOCAL, compare, run  # noqa: E402
from proto.workload import build  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--contract", default="sequence")
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--runtime", default='{"cluster": {"kind": "subprocess", "replicas": 1}}')
    args = parser.parse_args()
    workload = build(args.root)
    config = json.loads(args.runtime)
    started = time.perf_counter()
    local = run(workload.root, args.root / "out" / "local", contract=args.contract, world_size=args.world)
    middle = time.perf_counter()
    remote = run(workload.root, args.root / "out" / "remote", contract=args.contract, world_size=args.world, runtime=config)
    done = time.perf_counter()
    count = compare(remote, local)
    print(f"IDENTICAL {count} batches; local {middle - started:.1f}s remote {done - middle:.1f}s; {remote[0]['runtime']}")


if __name__ == "__main__":
    main()
