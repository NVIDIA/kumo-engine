# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generic feeder server: ``python -m kumo.pytorch.feeder --listen HOST:PORT ...``.

It takes no user code; contracts, datasets and anchors arrive from rank 0 as data.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import torch

import kumo.settings
from kumo.pytorch.feeder.service import FeederService
from kumo.pytorch.runtime import wire


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m kumo.pytorch.feeder")
    parser.add_argument("--listen", default="0.0.0.0:8815", help="HOST:PORT; port 0 picks one")
    parser.add_argument("--data-root", required=True, help="local cache of the store; Kumo root")
    parser.add_argument("--job-id", default="attached")
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--incarnation", type=int, default=1)
    parser.add_argument("--producers", type=int, default=1)
    parser.add_argument("--channels", default="tcp,flight")
    parser.add_argument("--report", help="write the ready report (endpoints) here")
    parser.add_argument("--lease-ttl", type=float, default=0.0, help="exit when unrenewed; 0: never")
    parser.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.torch_threads)
    kumo.settings.configure(scratch_dir=args.data_root)
    host, _, port = args.listen.rpartition(":")
    service = FeederService(
        f"grpc+tcp://{host}:{port}",
        host=host,
        data_root=args.data_root,
        labels={"job_id": args.job_id, "slot": args.slot, "incarnation": args.incarnation},
        lease_ttl=args.lease_ttl,
    )
    service.start_producers(args.producers, args.channels.split(","), args.torch_threads)
    ready = service.report(args.report)
    print(wire.READY + " " + ready["control"], flush=True)
    sys.stdout = sys.stderr
    service.watch_lease()
    service.serve()


if __name__ == "__main__":
    main()
