# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded completion-order delivery of actor-encoded graphs in one process."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Generator, Iterator
from queue import Empty, Queue
from threading import Event, Lock, Semaphore, Thread

from torch_geometric.data import HeteroData

from kumo_core.diskgraph.batch_contract import BatchRequest, HeteroBatchPayload
from kumo_core.diskgraph.ray_sampling import (
    RayBackendConfig,
    SamplingUnavailableError,
    _SamplerPool,
)
from kumo_core.ray_tensor_serialization import _pin_received_tensors

logger = logging.getLogger(__name__)


class _RemoteIterator(Iterator[HeteroData]):
    def __init__(
        self,
        requests: Generator[BatchRequest, None, None],
        config: RayBackendConfig,
        sampling_prefetch_factor: int = 2,
        *,
        pin_memory: bool = False,
    ) -> None:
        if type(sampling_prefetch_factor) is not int or sampling_prefetch_factor < 1:
            raise ValueError("sampling_prefetch_factor must be a positive integer")
        self.samplers = _SamplerPool(config)
        self.requests = requests
        self.depth = sampling_prefetch_factor
        self._pin_memory = pin_memory
        self._credits = Semaphore(self.depth)
        self._credit_available = Event()
        self._stop = Event()
        self._close_lock = Lock()
        self._delivery_lock = Lock()
        self._iteration_lock = Lock()
        self._close_complete = False
        self._drain_error: Exception | None = None
        self._ready: Queue[HeteroBatchPayload | Exception | None] = Queue()
        self._dispatcher = Thread(
            target=self._dispatch, name="remote-sampling-receiver", daemon=True
        )
        self._dispatcher.start()

    @property
    def closed(self) -> bool:
        """Whether cancellation has fenced further trainer delivery."""
        return self._stop.is_set()

    def __next__(self) -> HeteroData:
        try:
            with self._iteration_lock:
                if self.closed:
                    raise StopIteration
                try:
                    item = self._ready.get(timeout=self.samplers.config.request_timeout)
                except Empty as error:
                    raise TimeoutError("Remote batch delivery timed out") from error
                if self.closed or item is None:
                    raise StopIteration
                if isinstance(item, Exception):
                    raise item
                batch = item
                with self._delivery_lock:
                    if self.closed:
                        raise StopIteration
                    self._credits.release()
                    self._credit_available.set()
                    return batch
        except BaseException as error:
            # Includes consumer interruption: no iterator may abandon owned RPCs.
            try:
                self.close()
            except Exception as cleanup_error:
                if isinstance(error, StopIteration):
                    raise
                error.add_note(
                    f"Remote sampling cleanup also failed: {cleanup_error!r}"
                )
                logger.warning(
                    "Remote cleanup failed while handling %s",
                    type(error).__name__,
                    exc_info=True,
                )
            raise

    def _dispatch(self) -> None:
        from ray import ObjectRef

        pending: dict[ObjectRef[HeteroBatchPayload], tuple[BatchRequest, int]] = {}
        retries: deque[tuple[BatchRequest, int]] = deque()
        exhausted = False
        # Uncaught thread failures would otherwise look like normal exhaustion.
        try:
            while not self.closed:
                while self.samplers.available and not self.closed:
                    if retries:
                        request, attempts = retries.popleft()
                    else:
                        if exhausted:
                            break
                        try:
                            request = next(self.requests)
                        except StopIteration:
                            exhausted = True
                            break
                        attempts = 0
                    pending[self.samplers.submit(request)] = (request, attempts)
                if not pending:
                    if retries:
                        raise SamplingUnavailableError(
                            "No healthy sampling actor remains"
                        )
                    if exhausted or self.closed:
                        return
                    self._credit_available.wait(0.05)
                    self._credit_available.clear()
                    continue
                if not self._credits.acquire(False):
                    self._credit_available.wait(0.05)
                    self._credit_available.clear()
                    continue
                ready, _ = self.samplers.ray.wait(
                    list(pending), num_returns=1, timeout=0.05, fetch_local=False
                )
                if not ready:
                    self._credits.release()
                    continue
                result = ready[0]
                request, attempts = pending.pop(result)
                try:
                    with _pin_received_tensors(self._pin_memory):
                        payload = self.samplers.get(result)
                except (
                    self.samplers.ray.exceptions.ActorDiedError,
                    self.samplers.ray.exceptions.ObjectLostError,
                ) as error:
                    self._credits.release()
                    if attempts >= self.samplers.config.max_retries:
                        raise SamplingUnavailableError(
                            "Remote sampling retry budget exhausted"
                        ) from error
                    retries.append((request, attempts + 1))
                    logger.warning("Retrying remote sampling after %s", error)
                    continue
                if not self.closed:
                    self._ready.put(payload)
                del payload, result
                ready.clear()
        except Exception as error:
            if self.closed:
                logger.debug("Remote receiver stopped during cancellation: %s", error)
            else:
                logger.exception("Remote sampling receiver failed")
                self._ready.put(error)
        finally:
            try:
                self.samplers.close()
            except Exception as error:
                logger.warning(
                    "Remote sampling drain failed; retaining cleanup ownership",
                    exc_info=True,
                )
                self._drain_error = error
                self._ready.put(error)
            finally:
                try:
                    self.requests.close()
                except Exception as error:
                    if self.closed:
                        logger.warning(
                            "Remote request schedule cleanup failed", exc_info=True
                        )
                    else:
                        self._ready.put(error)
                finally:
                    self._ready.put(None)

    def close(self) -> None:
        """Fence delivery, cancel requests, and confirm serial actors have drained.

        Raises:
            RuntimeError: If the receiver cannot stop within the transport budget.
            ray.exceptions.RayError: If outstanding actor work cannot be drained.
        """
        with self._close_lock:
            if self._close_complete:
                return
            with self._delivery_lock:
                self._stop.set()
            self._credit_available.set()
            self._ready.put(None)
            try:
                self.samplers.cancel()
            finally:
                self._dispatcher.join(2 * self.samplers.config.request_timeout + 1)
            if self._dispatcher.is_alive():
                raise RuntimeError("Remote sampling receiver did not drain")
            with self._iteration_lock:
                if self._drain_error is not None:
                    self.samplers.close()
                    logger.warning(
                        "Retried remote request drain: %s", self._drain_error
                    )
                    self._drain_error = None
                while True:
                    try:
                        self._ready.get_nowait()
                    except Empty:
                        break
            self._close_complete = True
