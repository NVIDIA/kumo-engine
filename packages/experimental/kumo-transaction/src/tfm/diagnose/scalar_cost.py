# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wall time and sampled host-process memory during one explanation."""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread

_SAMPLE_SECONDS = 0.01


def _resident_bytes() -> int | None:
    if sys.platform != "linux":
        return None
    try:
        resident_pages = Path("/proc/self/statm").read_text().split()[1]
        return int(resident_pages) * int(os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError, IndexError):
        return None


@contextmanager
def measure_scalar_cost() -> Iterator[dict[str, int | float | None]]:
    """Fill the measurements on exit. RSS includes the whole process and is sampled."""
    measures: dict[str, int | float | None] = {}
    at_start = _resident_bytes()
    peak = at_start
    stopped = Event()

    def observe() -> None:
        nonlocal peak
        rss = _resident_bytes()
        if rss is not None:
            peak = rss if peak is None else max(peak, rss)

    def sample() -> None:
        while not stopped.wait(_SAMPLE_SECONDS):
            observe()

    worker = None
    if at_start is not None:
        worker = Thread(target=sample, daemon=True)
        worker.start()
    started = time.perf_counter()
    try:
        yield measures
    finally:
        elapsed = time.perf_counter() - started
        stopped.set()
        if worker is not None:
            worker.join()
            observe()
        measures.update(
            runtime_seconds=elapsed,
            start_process_rss_bytes=at_start,
            sampled_peak_process_rss_bytes=peak,
            rss_sample_interval_seconds=_SAMPLE_SECONDS if worker is not None else None,
        )
