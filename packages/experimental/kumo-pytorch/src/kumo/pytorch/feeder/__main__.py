# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generic feeder server: ``python -m kumo.pytorch.feeder --listen HOST:PORT ...``.

It takes no user code; contracts, datasets and anchors arrive from rank 0 as data.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from collections.abc import Sequence

import torch

import kumo.settings
from kumo.pytorch.feeder.service import FeederService
from kumo.pytorch.runtime import wire


def url_host(address: str) -> str:
    """An address as a URL's host: IPv6 literals in brackets."""
    return f"[{address}]" if ":" in address and not address.startswith("[") else address


def advertised(listen_host: str, advertise: str) -> str:
    """The address to report: explicit, ``KUMO_ADVERTISE`` (a pod's IP), or the outbound one."""
    if advertise != "auto":
        return url_host(advertise)
    if os.environ.get("KUMO_ADVERTISE"):
        return url_host(os.environ["KUMO_ADVERTISE"])
    if listen_host not in ("0.0.0.0", "", "::", "[::]"):
        return listen_host
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect(("10.255.255.255", 1))  # no packet is sent; picks the routed interface
        return str(probe.getsockname()[0])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m kumo.pytorch.feeder")
    parser.add_argument("--listen", default="0.0.0.0:8815", help="HOST:PORT; port 0 picks one")
    parser.add_argument(
        "--advertise", default="auto", help="address ranks reach this host at; auto: this host's own"
    )
    parser.add_argument("--store", help="the artifact store URI; ready reports go there too")
    parser.add_argument("--data-root", required=True, help="local cache of the store; Kumo root")
    parser.add_argument("--job-id", default="attached")
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--incarnation", type=int, default=1)
    parser.add_argument("--producers", type=int, default=1)
    parser.add_argument("--channels", default="tcp,flight")
    parser.add_argument("--report", help="the ready report's path, in the store if there is one")
    parser.add_argument("--lease-ttl", type=float, default=0.0, help="exit when unrenewed; 0: never")
    parser.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.torch_threads)
    kumo.settings.configure(scratch_dir=args.data_root)
    host, _, port = args.listen.rpartition(":")
    advertise = advertised(host, args.advertise)
    if advertise.startswith("[") and host in ("0.0.0.0", ""):
        host = "[::]"  # an IPv6 pod network (e.g. an IPv6 EKS cluster)
    service = FeederService(
        f"grpc+tcp://{host}:{port}",
        host=host,
        advertise=advertise,
        data_root=args.data_root,
        labels={"job_id": args.job_id, "slot": args.slot, "incarnation": args.incarnation},
        lease_ttl=args.lease_ttl,
        store=args.store,
    )
    service.start_producers(args.producers, args.channels.split(","), args.torch_threads)
    ready = service.report(args.report)
    print(wire.READY + " " + ready["control"], flush=True)
    sys.stdout = sys.stderr
    service.watch_lease()
    service.serve()


if __name__ == "__main__":
    main()
