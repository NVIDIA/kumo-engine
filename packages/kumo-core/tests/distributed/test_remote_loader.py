# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Completion-order, credit ownership, and cancellation at the Ray boundary."""

from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass
from threading import Condition, Event, Thread
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock
from weakref import WeakSet

import pytest
import torch
from diskgraph.sampling_options import SamplingOptions
from diskgraph.sampling_plan import SamplingPlan
from kumo_core.diskgraph import ray_sampling
from kumo_core.diskgraph.batch_contract import (
    BatchRequest,
    HeteroBatchPayload,
)
from kumo_core.diskgraph.lightning_data import (
    DiskgraphTaskBatchIterable,
    RemoteDataLoader,
    _ShuffleStreamState,
)
from kumo_core.diskgraph.ray_sampling import RayBackendConfig, SamplerActor
from torch_frame import TensorFrame
from torch_geometric.data import HeteroData

ray = pytest.importorskip("ray")


@dataclass(eq=False)
class _Ref:
    value: HeteroBatchPayload | None
    ordinal: int = -1


class _Source(DiskgraphTaskBatchIterable):
    def __init__(
        self, config: RayBackendConfig, count: int = 8, prefetch_factor: int = 2
    ) -> None:
        super().__init__(
            manifest_path="unused",
            stage="train",
            sampling_plan=SamplingPlan(),
            batch_size=1,
            shuffle=False,
            drop_last=False,
            base_seed=42,
            shuffle_state=_ShuffleStreamState(),
            num_seeds=count,
            sampling_backend=config,
            sampling_prefetch_factor=prefetch_factor,
        )
        self.count = count
        self.finalized = Event()

    def __len__(self) -> int:
        return self.count

    def iter_requests(self) -> Generator[BatchRequest, None, None]:
        try:
            for ordinal in range(self.count):
                yield BatchRequest(
                    0,
                    0,
                    1,
                    ordinal,
                    (ordinal,),
                    SamplingOptions(stage="train", batch_size=1),
                    42,
                    1,
                )
        finally:
            self.finalized.set()


class _Transport:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, actors: int = 3) -> None:
        self.changed = Condition()
        self.submitted: list[BatchRequest] = []
        self.received = 0
        self.pause = False
        self.failure: Exception | None = None
        self.cancelled: list[_Ref] = []
        self.drain = Mock(side_effect=lambda: _Ref(None))
        self.actors = tuple(
            SimpleNamespace(
                sample=SimpleNamespace(remote=self.sample),
                drain=SimpleNamespace(remote=self.drain),
            )
            for _ in range(actors)
        )
        transport = SimpleNamespace(
            is_initialized=lambda: True,
            get=self.get,
            wait=self.wait,
            cancel=lambda ref, **_options: self.cancelled.append(ref),
            exceptions=ray.exceptions,
        )
        monkeypatch.setattr(ray_sampling, "get_ray", lambda **kwargs: transport)
        self.config = RayBackendConfig(
            cast(tuple[SamplerActor, ...], self.actors),
            "task",
            42,
            1,
            request_timeout=1,
        )

    def sample(self, request: BatchRequest) -> _Ref:
        graph = HeteroData()
        graph["nodes"].n_id = torch.tensor([request.batch_ordinal])
        graph["nodes"].batch_size = 1
        graph["nodes"].num_sampled_nodes = [1]
        graph["nodes"].tf = TensorFrame({}, {}, num_rows=1)
        with self.changed:
            self.submitted.append(request)
            self.changed.notify_all()
        return _Ref(graph, request.batch_ordinal)

    def get(self, ref: _Ref, **_options: object) -> HeteroBatchPayload | None:
        if ref.value is not None:
            if self.failure is not None:
                raise self.failure
            with self.changed:
                self.received += 1
                self.changed.notify_all()
        return ref.value

    def wait(
        self, refs: list[_Ref], **_options: object
    ) -> tuple[list[_Ref], list[_Ref]]:
        assert _options["fetch_local"] is False
        if self.pause:
            Event().wait(0.005)
            return [], refs
        ready = max(refs, key=lambda ref: ref.ordinal)
        return [ready], [ref for ref in refs if ref is not ready]

    def await_submitted(self, count: int) -> None:
        with self.changed:
            assert self.changed.wait_for(
                lambda: len(self.submitted) >= count, timeout=3
            )


def test_completion_order_and_refill_without_another_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bound trainer buffers independently and overlap sampling with model work."""
    transport = _Transport(monkeypatch)
    source = _Source(transport.config)
    encoder = Mock(side_effect=AssertionError("trainer must not encode"))
    monkeypatch.setattr(
        "kumo_core.diskgraph.runtime_adapter.runtime_batch_to_hetero", encoder
    )
    with RemoteDataLoader(source) as loader:
        iterator = iter(loader)
        with transport.changed:
            assert transport.changed.wait_for(
                lambda: transport.received == 2, timeout=3
            )
        transport.await_submitted(5)
        assert loader.num_workers == 0
        assert not loader.in_order
        first = next(iterator)
        assert first["nodes"].n_id.item() == 2
        # The producer refills while the trainer is between calls to next().
        transport.await_submitted(6)
        assert len(transport.submitted) == 6
        actual = [first, *iterator]
        assert sorted(int(batch["nodes"].n_id.item()) for batch in actual) == list(
            range(8)
        )
        assert len(loader) == len(source)
    encoder.assert_not_called()
    assert source.finalized.is_set()


def test_prediction_reconstruction_retains_remote_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lightning's replacement loader remains registered during partial scoring."""
    from pytorch_lightning.trainer.states import RunningStage
    from pytorch_lightning.utilities.data import _update_dataloader

    transport = _Transport(monkeypatch)
    source = _Source(transport.config)
    source.sampling_prefetch_factor = 4
    source.replay = False
    source.stages = ("predict",)
    source._remote_loaders = WeakSet()
    original = RemoteDataLoader(source)
    rebuilt = _update_dataloader(original, original.sampler, RunningStage.PREDICTING)
    assert isinstance(rebuilt, RemoteDataLoader)
    assert rebuilt in source._remote_loaders
    assert rebuilt.phase == "predict"
    assert rebuilt.num_workers == 0
    try:
        next(iter(rebuilt))
        assert source._remote_iterator is not None
        assert source._remote_iterator.depth == 4
    finally:
        for loader in tuple(source._remote_loaders):
            loader.close()
    active = source._remote_iterator
    assert active is not None and active.closed
    assert not active._dispatcher.is_alive()


def test_received_graph_retains_credit_until_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hold a prefetch credit until the trainer actually receives its graph."""
    transport = _Transport(monkeypatch)
    entered, release = Event(), Event()
    with RemoteDataLoader(_Source(transport.config)) as loader:
        iterator = iter(loader)
        active = loader._batch_dataset._remote_iterator
        assert active is not None
        get = active._ready.get

        def blocked_get(
            block: bool = True, timeout: float | None = None
        ) -> HeteroData | Exception | None:
            payload = get(block, timeout)
            entered.set()
            assert release.wait(3)
            return payload

        monkeypatch.setattr(active._ready, "get", blocked_get)
        results: list[HeteroData] = []
        consumer = Thread(target=lambda: results.append(next(iterator)))
        consumer.start()
        try:
            assert entered.wait(3)
            transport.await_submitted(5)
            with transport.changed:
                assert not transport.changed.wait_for(
                    lambda: transport.received > 2, timeout=0.1
                )
        finally:
            release.set()
            consumer.join(3)
        assert not consumer.is_alive()
        assert len(results) == 1
        transport.await_submitted(6)


def test_close_wakes_consumer_and_drains_before_epoch_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drain outstanding serial calls before a new epoch can reuse its actors."""
    transport = _Transport(monkeypatch)
    transport.pause = True
    source = _Source(transport.config)
    with RemoteDataLoader(source) as loader:
        iterator = iter(loader)
        transport.await_submitted(3)
        stopped = Event()

        def consume() -> None:
            assert next(iterator, None) is None
            stopped.set()

        consumer = Thread(target=consume)
        consumer.start()
        loader.close()
        consumer.join(3)
        assert stopped.is_set()
        assert len(transport.cancelled) >= 3
        assert transport.drain.call_count == 3
        assert source.finalized.is_set()
        active = loader._batch_dataset._remote_iterator
        assert active is not None
        assert not active._dispatcher.is_alive()
        # Starting another iterator must also close an abandoned previous epoch.
        transport.pause = False
        assert len(list(loader)) == len(source)


@pytest.mark.parametrize("where", ["receive", "deserialize", "schedule"])
def test_failures_propagate_and_stop_receiver(
    monkeypatch: pytest.MonkeyPatch,
    where: str,
) -> None:
    """Forward errors to the trainer and release all owned actor requests."""
    transport = _Transport(monkeypatch)
    source = _Source(transport.config)
    error = (
        ray.exceptions.RaySystemError(ValueError(f"{where} failed"))
        if where == "deserialize"
        else ValueError(f"{where} failed")
    )
    if where in ("receive", "deserialize"):
        transport.failure = error
    else:

        def fail_schedule() -> Generator[BatchRequest, None, None]:
            yield from ()
            raise error

        monkeypatch.setattr(source, "iter_requests", fail_schedule)
    with RemoteDataLoader(source) as loader:
        with pytest.raises(type(error), match=f"{where} failed"):
            next(iter(loader))
        active = loader._batch_dataset._remote_iterator
        assert active is not None
        assert not active._dispatcher.is_alive()


def test_empty_epoch_and_abandoned_iterator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Support empty ranks and close an unconsumed iterator on epoch reset."""
    transport = _Transport(monkeypatch)
    with RemoteDataLoader(_Source(transport.config, 0)) as loader:
        assert list(loader) == []
    transport.pause = True
    with RemoteDataLoader(_Source(transport.config)) as loader:
        first = iter(loader)
        transport.await_submitted(3)
        second = iter(loader)
        assert next(first, None) is None
        transport.pause = False
        assert len(list(second)) == 8


def test_drain_timeout_can_be_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed drain retains ownership until a subsequent close succeeds."""
    transport = _Transport(monkeypatch)
    transport.pause = True
    loader = RemoteDataLoader(_Source(transport.config))
    iter(loader)
    transport.await_submitted(3)
    transport.drain.side_effect = TimeoutError("drain timed out")
    with pytest.raises(TimeoutError, match="drain timed out"):
        loader.close()
    transport.drain.side_effect = lambda: _Ref(None)
    loader.close()
    loader.close()


@pytest.mark.parametrize("failure", ["object", "actor"])
def test_confirmed_transport_loss_retries_same_request(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Retry the same request on a healthy actor without using a buffer slot."""
    original_get = _Transport.get
    lost: list[int] = []

    def lose_once(
        transport: _Transport,
        ref: _Ref,
        **options: object,
    ) -> HeteroBatchPayload | None:
        if ref.value is not None and not lost:
            lost.append(ref.ordinal)
            if failure == "actor":
                raise ray.exceptions.ActorDiedError()
            raise ray.exceptions.ObjectLostError("0" * 56, None, "test")
        return original_get(transport, ref, **options)

    monkeypatch.setattr(_Transport, "get", lose_once)
    transport = _Transport(monkeypatch)
    with RemoteDataLoader(_Source(transport.config)) as loader:
        received = list(loader)
    assert sorted(int(batch["nodes"].n_id.item()) for batch in received) == list(
        range(8)
    )
    assert len(transport.submitted) == 9
    assert sum(request.batch_ordinal == lost[0] for request in transport.submitted) == 2


def test_task_dataset_owns_direct_remote_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct dataset users receive graphs and cannot pickle a live receiver."""
    transport = _Transport(monkeypatch)
    source = _Source(transport.config)
    try:
        first = iter(source)
        assert isinstance(next(first), HeteroData)
        previous = source._remote_iterator
        assert previous is not None
        source.__dict__["_runtime_index_handle"] = object()
        state = source.__getstate__()
        assert isinstance(state, dict)
        assert state["_remote_iterator"] is None
        assert "_runtime_index_handle" not in state
        # Replacing the dataset iterator drains its previous receiver directly.
        second = iter(source)
        assert previous.closed
        assert not previous._dispatcher.is_alive()
        assert next(first, None) is None
        assert len(list(second)) == len(source)
    finally:
        source.close()


def test_remote_dataset_rejects_subprocess_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a forked remote dataset before it can connect or submit requests."""
    transport = _Transport(monkeypatch)
    source = _Source(transport.config)
    monkeypatch.setattr(
        "kumo_core.diskgraph.lightning_data.get_worker_info", lambda: object()
    )
    with pytest.raises(ValueError, match="in-process DataLoader"):
        iter(source)
    assert not transport.submitted


def test_remote_loader_requires_a_remote_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent an unencoded local schedule from entering the remote-only loader."""
    transport = _Transport(monkeypatch)
    source = _Source(transport.config)
    source.sampling_backend = None
    with pytest.raises(ValueError, match="remote sampling backend"):
        RemoteDataLoader(source)


def test_remote_loader_context_keeps_consumer_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report a failed drain without hiding an RHS model error.

    Args:
        monkeypatch: Fixture for the transport and loader cleanup mocks.
    """
    transport = _Transport(monkeypatch)
    loader = RemoteDataLoader(_Source(transport.config))
    cleanup = Mock(side_effect=TimeoutError("drain timed out"))
    monkeypatch.setattr(loader, "close", cleanup)

    with pytest.raises(ValueError, match="RHS forward failed") as failure, loader:
        raise ValueError("RHS forward failed")

    cleanup.assert_called_once_with()
    assert "drain timed out" in failure.value.__notes__[0]


@pytest.mark.parametrize("stage", ["val", "test", "predict"])
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("prefetch_factor", [None, 1, 4])
def test_evaluation_selects_remote_or_local_loader(
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    remote: bool,
    prefetch_factor: int | None,
) -> None:
    """Remote phases use actors; local evaluation retains its configured workers."""
    from kumo_core.diskgraph import lightning_data

    backend = Mock(engine_seed=42) if remote else None
    module = Mock(sampling_backend=backend, base_seed=42, num_workers=3)
    module._explain_capture_stage = None
    module._num_seeds_for_stages.return_value = 8
    module._max_eval_batches.return_value = None
    module._pseudo_time_options.return_value = None
    module._seed_runtime_options.return_value = {}
    module.runtime_options = {}
    module.eval_loader_kwargs = {"batch_size": 2}
    module.pin_memory = False
    module.persistent_workers = True
    module.prefetch_factor = prefetch_factor
    iterable, loader = Mock(), Mock()
    monkeypatch.setattr(lightning_data, "DiskgraphTaskBatchIterable", iterable)
    monkeypatch.setattr(lightning_data, "_WorkerPoolDataLoader", loader)
    monkeypatch.setattr(lightning_data, "RemoteDataLoader", loader)
    actual = lightning_data.DiskgraphLightningDataModule._make_dataloader(module, stage)
    assert actual is loader.return_value
    if not remote:
        assert loader.call_args.kwargs["num_workers"] == 3
    else:
        assert iterable.return_value._remote_loaders is module._remote_loaders
        module.shutdown_dataloader_workers.assert_called_once_with(stage)
    if not remote:
        assert loader.call_args.kwargs["phase"] == stage
    assert iterable.call_args.kwargs["sampling_backend"] is backend
    assert iterable.call_args.kwargs["dataloader_num_workers"] == (0 if remote else 3)
    assert iterable.call_args.kwargs["attach_pkeys"] is True

    assert iterable.call_args.kwargs["sampling_prefetch_factor"] == (
        2 if prefetch_factor is None else prefetch_factor
    )
    if not remote:
        assert loader.call_args.kwargs.get("prefetch_factor") == prefetch_factor


@pytest.mark.parametrize(
    "actors,prefetch_factor", [(1, 1), (1, 4), (3, 1), (3, 2), (64, 2)]
)
def test_buffer_limit_keeps_all_actors_available(
    monkeypatch: pytest.MonkeyPatch, actors: int, prefetch_factor: int
) -> None:
    """A fixed trainer buffer limit retains concurrency across the entire pool."""
    transport = _Transport(monkeypatch, actors)
    count = actors + prefetch_factor + 3
    source = _Source(transport.config, count, prefetch_factor)
    with RemoteDataLoader(source) as loader:
        iterator = iter(loader)
        transport.await_submitted(actors + prefetch_factor)
        with transport.changed:
            assert transport.received == prefetch_factor
            assert not transport.changed.wait_for(
                lambda: transport.received > prefetch_factor, timeout=0.1
            )
        first = next(iterator)
        with transport.changed:
            assert transport.changed.wait_for(
                lambda: transport.received == prefetch_factor + 1, timeout=3
            )
        actual = [first, *iterator]
    assert sorted(int(batch["nodes"].n_id.item()) for batch in actual) == list(
        range(count)
    )
    assert source.finalized.is_set()


@pytest.mark.parametrize("prefetch_factor", [0, -1, True])
def test_invalid_remote_prefetch_limit_fails_before_submission(
    monkeypatch: pytest.MonkeyPatch, prefetch_factor: int
) -> None:
    """Reject invalid buffer limits before allocating any remote work."""
    transport = _Transport(monkeypatch)
    source = _Source(transport.config, prefetch_factor=prefetch_factor)
    with pytest.raises(ValueError, match="positive integer"):
        iter(source)
    assert not transport.submitted


@pytest.mark.parametrize(
    "error_type", [KeyError, AssertionError, IndexError, Exception]
)
def test_unexpected_scheduler_failure_cannot_shorten_an_epoch(
    monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    """Partial delivery must still report errors outside the former catch list."""
    transport = _Transport(monkeypatch)
    source = _Source(transport.config)
    original = source.iter_requests
    error = error_type("scheduler failed after partial delivery")

    def fail_schedule() -> Generator[BatchRequest, None, None]:
        """Raise an unexpected scheduler error partway through eight batches."""
        with closing(original()) as requests:
            for request in requests:
                if request.batch_ordinal == 4:
                    raise error
                yield request

    monkeypatch.setattr(source, "iter_requests", fail_schedule)
    received: list[HeteroData] = []
    with RemoteDataLoader(source) as loader:
        with pytest.raises(error_type) as failure:
            received.extend(loader)
        assert failure.value is error
        assert len(received) == 2
        active = source._remote_iterator
        assert active is not None and active._close_complete
        assert not active._dispatcher.is_alive()
    assert source.finalized.is_set()


def test_unexpected_drain_failure_retains_cleanup_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plain barrier-submission exception cannot mark native work as drained."""
    transport = _Transport(monkeypatch)
    transport.pause = True
    loader = RemoteDataLoader(_Source(transport.config))
    iter(loader)
    transport.await_submitted(3)
    transport.drain.side_effect = Exception("barrier submission failed")
    with pytest.raises(Exception, match="barrier submission failed"):
        loader.close()
    active = loader._batch_dataset._remote_iterator
    assert active is not None
    assert active._drain_error is not None
    assert not active._close_complete

    transport.drain.side_effect = lambda: _Ref(None)
    loader.close()
    assert active._close_complete
    assert active._drain_error is None
    assert not active._dispatcher.is_alive()


def test_scheduler_error_survives_secondary_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Preserve the original epoch failure when native cleanup also fails."""
    transport = _Transport(monkeypatch)
    transport.drain.side_effect = Exception("cleanup failed")
    source = _Source(transport.config)
    original = source.iter_requests
    error = KeyError("missing stage metadata")

    def fail_schedule() -> Generator[BatchRequest, None, None]:
        """Raise after requests are pending, requiring an actor drain."""
        with closing(original()) as requests:
            for request in requests:
                if request.batch_ordinal == 2:
                    raise error
                yield request

    monkeypatch.setattr(source, "iter_requests", fail_schedule)
    loader = RemoteDataLoader(source)
    try:
        with pytest.raises(KeyError) as failure:
            next(iter(loader))
        assert failure.value is error
        assert "Remote cleanup failed" in caplog.text
        active = source._remote_iterator
        assert active is not None and not active._close_complete
    finally:
        transport.drain.side_effect = lambda: _Ref(None)
        loader.close()
