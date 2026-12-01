# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded, retryable artifact transfers with caller-local authentication."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from contextvars import copy_context
from dataclasses import dataclass
from functools import partial
from typing import Generic, TypeVar

from pyarrow.fs import FileSystem

from kumo_core.sources.object_store import copies
from kumo_core.sources.parallel import WorkCancelled, run_in_parallel

logger = logging.getLogger(__name__)
Item = TypeVar("Item")
Result = TypeVar("Result")
_ATTEMPTS = 3
_PROGRESS_SECONDS = 30


@dataclass(frozen=True)
class TransferWork(Generic[Item, Result]):
    """Transfer work with a serialized notification outside the upload retry loop.

    Args:
        run: Filesystem I/O that may be retried.
        completed: Called once after a successful stream close.
    """

    run: Callable[[FileSystem, Item, threading.Event], Result]
    completed: Callable[[Result], None]


def check_cancelled(stop: threading.Event) -> None:
    """Raise WorkCancelled if another transfer failed.

    Args:
        stop: Cancellation signal shared by this transfer batch.
    Raises:
        WorkCancelled: If cancellation was requested.
    """
    if stop.is_set():
        raise WorkCancelled("abandoned after another transfer failed")


class _Client:
    def __init__(self, filesystem: Callable[[], FileSystem]) -> None:
        self._make = filesystem
        self.current = filesystem()
        self._lock = threading.Lock()

    def renew(self, stale: FileSystem) -> None:
        with self._lock:
            if self.current is stale:
                self.current = self._make()


def _retried(
    client: _Client,
    work: Callable[[FileSystem, Item, threading.Event], Result],
    item: Item,
    stop: threading.Event,
) -> Result:
    for attempt in range(_ATTEMPTS):
        check_cancelled(stop)
        current = client.current
        try:
            return work(current, item, stop)
        except (FileNotFoundError, PermissionError):
            raise
        except OSError as error:
            if attempt + 1 == _ATTEMPTS:
                raise
            logger.warning("Retrying artifact transfer (%s)", type(error).__name__)
            client.renew(current)
            stop.wait(2**attempt)
    raise AssertionError("unreachable transfer retry")


def transfer_files(
    filesystem: Callable[[], FileSystem],
    items: Sequence[Item],
    sizes: Sequence[int],
    work: Callable[[FileSystem, Item, threading.Event], Result]
    | TransferWork[Item, Result],
    action: str,
) -> list[Result]:
    """Transfer files or ranges using the shared I/O and memory budget.

    Args:
        filesystem: Factory resolving authentication; called again after I/O errors.
        items: Independent files or ranges in scheduling order.
        sizes: Byte sizes corresponding to items.
        work: Transfer callback accepting a filesystem, item, and cancellation event.
        action: Progress description without credentials or object locations.
    Returns:
        Callback results in input order.
    Raises:
        ValueError: If inventory lengths differ or a size is negative.
        OSError: If a transfer fails after retries.
        Exception: Propagates callback validation failures after cancelling peers.
    """
    if len(items) != len(sizes) or any(size < 0 for size in sizes):
        raise ValueError("Transfer inventory must have one nonnegative size per item")
    if not items:
        return []
    stop = threading.Event()
    total = sum(sizes)
    moved = 0
    started = last_logged = time.monotonic()
    progress_lock = threading.Lock()
    notification_lock = threading.Lock()
    callback = work.completed if isinstance(work, TransferWork) else None
    operation = work.run if isinstance(work, TransferWork) else work
    with copies(items) as workers:
        client = _Client(filesystem)
        logger.info(
            "Artifact %s: %d files, %d bytes, %d workers",
            action,
            len(items),
            total,
            workers,
        )

        def run(item: Item, size: int) -> Result:
            nonlocal moved, last_logged
            result = _retried(client, operation, item, stop)
            if callback is not None:
                with notification_lock:
                    check_cancelled(stop)
                    callback(result)
            with progress_lock:
                moved += size
                now = time.monotonic()
                if now - last_logged >= _PROGRESS_SECONDS or moved == total:
                    last_logged = now
                    logger.info(
                        "Artifact %s: %d of %d bytes, %.2f GB/s",
                        action,
                        moved,
                        total,
                        moved / max(now - started, 1e-9) / 1e9,
                    )
            return result

        return run_in_parallel(
            [
                partial(copy_context().run, run, item, size)
                for item, size in zip(items, sizes)
            ],
            workers=workers,
            stop=stop,
        )
