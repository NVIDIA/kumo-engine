# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded native tensor delivery, ordering, prefetch and producer ownership."""

from threading import Event, get_ident

import pytest
import torch

from tfm.contracts.batch import TransactionBatch
from tfm.data.native_batches import NativeBatches
from tfm.data.native_tensors import NativeTensorAdapter


class Task:
    def __init__(self):
        self.calls = []
        self.closed = []

    def count(self, split):
        return 6

    def batches(self, **kwargs):
        self.calls.append(kwargs)
        try:
            yield from range(3)
        finally:
            self.closed.append(get_ident())


def adapt(value):
    return TransactionBatch(torch.full((2, 2), value), torch.ones((2, 2), dtype=torch.bool))


def test_one_continuous_native_iterator_per_epoch():
    task = Task()
    with NativeBatches(task, adapt, batch_size=2, seed=41) as batches:
        assert len(batches) == 3
        assert [b.input_ids[0, 0].item() for b in batches] == [0, 1, 2]
        assert [b.input_ids[0, 0].item() for b in batches] == [0, 1, 2]
    assert [c["epoch"] for c in task.calls] == [0, 1]
    assert all(c["shuffle"] and c["seed"] == 41 for c in task.calls)
    assert len(task.closed) == 2
    assert all(thread != get_ident() for thread in task.closed)


def test_next_cpu_batch_is_adapted_before_consumer_resumes():
    task, started, release = Task(), Event(), Event()

    def adapter(value):
        if value == 1:
            started.set()
            assert release.wait(3), "test did not release lookahead"
        return adapt(value)

    batches = NativeBatches(task, adapter, batch_size=2, seed=0)
    iterator = iter(batches)
    try:
        assert next(iterator).input_ids[0, 0] == 0
        assert started.wait(3), "lookahead did not start while consumer held the first batch"
        assert not task.closed
    finally:
        release.set()
        batches.close()
    assert len(task.closed) == 1
    with pytest.raises(ValueError, match="closed"):
        iter(batches)


def test_adapter_failure_closes_native_iterator_and_propagates():
    task = Task()

    def bad(value):
        raise RuntimeError("tensor adapter failed")

    with NativeBatches(task, bad, batch_size=2, seed=0) as batches:
        with pytest.raises(RuntimeError, match="tensor adapter failed"):
            next(iter(batches))
    assert len(task.closed) == 1


@pytest.mark.parametrize("stop_early", (False, True))
def test_grouped_sequence_training_prefetches_eight_in_order(monkeypatch, stop_early):
    ready = Event()
    adapted = []

    class SequenceTask(Task):
        def count(self, split):
            return 20

        def batches(self, **kwargs):
            self.calls.append(kwargs)
            try:
                yield from range(10)
            finally:
                self.closed.append(get_ident())

    def adapt_sequence(self, value):
        batch = adapt(value)
        adapted.append(value)
        if value == 8:
            ready.set()
        return batch

    task = SequenceTask()
    adapter = object.__new__(NativeTensorAdapter)
    adapter.mode = "sequence"
    monkeypatch.setattr(NativeTensorAdapter, "__call__", adapt_sequence)
    with NativeBatches(
        task, adapter, batch_size=2, seed=0, retrieval_group_size=32, direct_adapter=True
    ) as batches:
        iterator = iter(batches)
        assert next(iterator).input_ids[0, 0] == 0
        assert ready.wait(3), "eight minibatches must be ready while the consumer holds one"
        assert adapted == list(range(9))
        if not stop_early:
            assert [batch.input_ids[0, 0].item() for batch in iterator] == list(range(1, 10))
    assert len(task.calls) == len(task.closed) == 1
    assert task.calls[0]["retrieval_group_size"] == 32
    assert len(adapted) == (9 if stop_early else 10)


@pytest.mark.parametrize("fail", (False, True))
def test_grouped_direct_hybrid_overlaps_read_and_preserves_reader_close(monkeypatch, fail):
    read_next = Event()
    reader_threads, adapter_threads = [], []

    class HybridTask(Task):
        def batches(self, **kwargs):
            self.calls.append(kwargs)
            reader_threads.append(get_ident())
            assert not torch.is_grad_enabled()
            try:
                yield 0
                read_next.set()
                yield 1
            finally:
                self.closed.append(get_ident())

    def adapt_hybrid(self, value):
        adapter_threads.append(get_ident())
        assert not torch.is_grad_enabled()
        if value == 0:
            assert read_next.wait(3), "next read did not overlap adaptation"
            if fail:
                raise RuntimeError("hybrid adapter failed")
        return adapt(value)

    task = HybridTask()
    adapter = object.__new__(NativeTensorAdapter)
    adapter.mode = "hybrid"
    monkeypatch.setattr(NativeTensorAdapter, "__call__", adapt_hybrid)
    with torch.inference_mode():
        with NativeBatches(
            task, adapter, batch_size=2, seed=0, retrieval_group_size=8, direct_adapter=True
        ) as batches:
            iterator = iter(batches)
            if fail:
                with pytest.raises(RuntimeError, match="hybrid adapter failed"):
                    next(iterator)
            else:
                first = next(iterator)
                assert first.input_ids[0, 0] == 0
                assert not first.input_ids.is_inference()
    assert task.closed == reader_threads
    assert len(reader_threads) == 1 and adapter_threads
    assert all(thread != reader_threads[0] for thread in adapter_threads)


def test_rank_selection_and_validation_order_are_native():
    task = Task()
    decorated = []

    def post_adapt(batch):
        decorated.append(batch)
        return batch

    with NativeBatches(
        task,
        adapt,
        batch_size=2,
        seed=9,
        shuffle=False,
        retrieval_group_size=8,
        direct_adapter=True,
        post_adapt=post_adapt,
    ) as batches:
        with batches.for_rank(1, 2) as ranked:
            assert len(ranked) == 2
            delivered = [*ranked, *ranked]
    assert len(decorated) == len(delivered)
    assert all(a is b for a, b in zip(decorated, delivered, strict=True))
    assert all(c["rank"] == 1 and c["world_size"] == 2 for c in task.calls)
    assert all(c["epoch"] == 0 and not c["shuffle"] for c in task.calls)
    assert all("model_adapter" not in c and "retrieval_group_size" not in c for c in task.calls)


def test_active_sources_reject_concurrent_consumers():
    with NativeBatches(Task(), adapt, batch_size=2, seed=0) as batches:
        iterator = iter(batches)
        with pytest.raises(ValueError, match="active iterator"):
            iter(batches)
        next(iterator)
        iterator.close()
        assert len(list(batches)) == 3


def test_prefetch_uses_normal_no_grad_tensors_inside_inference_mode():
    def adapter(value):
        assert not torch.is_grad_enabled()
        batch = adapt(value)
        assert not batch.input_ids.is_inference()
        assert batch.input_ids._version == 0
        return batch

    with torch.inference_mode():
        with NativeBatches(Task(), adapter, batch_size=2, seed=0) as batches:
            assert len(list(batches)) == 3


def test_rank_length_accounts_for_native_padding():
    task = Task()
    task.count = lambda split: 5
    with NativeBatches(task, adapt, batch_size=2, seed=0) as batches:
        with batches.for_rank(1, 2) as ranked:
            assert ranked.owned_samples == 2
            assert ranked.samples == 3
            assert len(ranked) == 2
