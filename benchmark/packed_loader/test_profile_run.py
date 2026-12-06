# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that profiling envelopes preserve transport and shutdown behavior."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import profile_run as profile
import pytest


class _Payload:
    def pin_memory(self) -> _Payload:
        return self


@pytest.fixture(autouse=True)
def reset_profile(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate recorded batches and the scale-bench stage file."""
    monkeypatch.setattr(profile, "_BATCHES", [])
    monkeypatch.setattr(profile, "_CONFIGS", [])
    monkeypatch.setattr(profile, "_OUT", tmp_path)


def test_collate_preserves_original_payload() -> None:
    """Keep the collator's value intact while recording production timing."""
    payload = _Payload()
    envelope = profile._TimedCollate(lambda _: payload)(None)
    assert envelope.payload is payload
    assert envelope.collate_ns >= 0
    assert envelope.pack_ns == 0
    assert envelope.ready_ns > 0


def test_pin_delegates_to_payload() -> None:
    """Retain the original transport's pinning semantics."""
    envelope = profile._TimedPayload(_Payload(), 1, 2, 3)
    assert envelope.pin_memory() is envelope
    assert isinstance(envelope.payload, _Payload)
    assert envelope.pin_ns >= 0


def test_receiver_preserves_shutdown_hook(tmp_path: Path) -> None:
    """Record queue timing without hiding the underlying worker shutdown hook."""
    (tmp_path / ".stage").write_text("fit")
    payload = _Payload()
    envelope = profile._TimedPayload(payload, 1, 2, 3)

    class Source:
        def __iter__(self) -> Source:
            return self

        def __next__(self) -> profile._TimedPayload:
            return envelope

        def _shutdown_workers(self) -> str:
            return "closed"

    receiver = profile._TimedReceiver(Source())
    assert next(receiver) is payload
    assert receiver._shutdown_workers() == "closed"
    assert profile._BATCHES[0]["stage"] == "fit"
    assert profile._BATCHES[0]["collate_ns"] == 2
    assert profile._BATCHES[0]["pack_ns"] == 3
    assert int(profile._BATCHES[0]["consumer_wait_ns"]) >= 0


def test_receiver_rejects_uninstrumented_payload() -> None:
    """Fail if timing would otherwise silently omit worker measurements."""
    receiver = profile._TimedReceiver(iter([_Payload()]))
    with pytest.raises(TypeError, match="instrumented"):
        next(receiver)


def test_stage_before_runner_starts() -> None:
    """Label resource samples taken before the scale-bench stage file exists."""
    assert profile._stage() == "initialization"


def test_loader_instrumentation_keeps_worker_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrap existing loader methods without replacing their implementation."""
    import sys
    import types

    class Loader:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class DataModule:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class WorkerIterator:
        def __init__(self, iterator: Any) -> None:
            self._iterator = iterator
            self.phase = "train"

        def __next__(self) -> Any:
            return next(self._iterator)

    module = types.ModuleType("kumo_core.diskgraph.lightning_data")
    monkeypatch.setattr(module, "_WorkerPoolDataLoader", Loader, raising=False)
    monkeypatch.setattr(module, "_WorkerPoolIterator", WorkerIterator, raising=False)
    monkeypatch.setattr(
        module, "DiskgraphLightningDataModule", DataModule, raising=False
    )
    core = types.ModuleType("kumo_core")
    diskgraph = SimpleNamespace(lightning_data=module)
    monkeypatch.setattr(core, "diskgraph", diskgraph, raising=False)
    monkeypatch.setitem(sys.modules, "kumo_core", core)
    monkeypatch.setitem(sys.modules, "kumo_core.diskgraph", diskgraph)
    monkeypatch.setitem(sys.modules, "kumo_core.diskgraph.lightning_data", module)

    profile._install(4, 8, True)
    data_module = DataModule()
    assert data_module.kwargs == {
        "num_workers": 4,
        "prefetch_factor": 8,
        "pin_memory": True,
        "runtime_options": {"neg_rnd_seed": 7},
    }
    loader = Loader(collate_fn=lambda value: value)
    envelope = loader.kwargs["collate_fn"]("batch")
    iterator = WorkerIterator(iter([envelope]))
    assert next(iterator) == "batch"
    assert int(profile._BATCHES[0]["fetch_total_ns"]) >= 0


def test_monitor_records_cgroup_io(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Use cumulative cgroup IO counters so worker exit cannot lower totals."""
    import json
    import threading

    process = SimpleNamespace(
        pid=42,
        children=lambda **_: [],
        memory_info=lambda: SimpleNamespace(rss=1024),
        memory_full_info=lambda: SimpleNamespace(pss=768),
        num_fds=lambda: 7,
        io_counters=lambda: SimpleNamespace(read_bytes=4096),
    )
    monkeypatch.setattr(profile.psutil, "Process", lambda: process)
    monkeypatch.setattr(profile, "_stage", lambda: "fit")
    original_read = Path.read_text

    def read(path: Path, *args: Any, **kwargs: Any) -> str:
        if str(path) == "/proc/42/stat":
            return "42 (worker) " + " ".join(["0"] * 9 + ["11"])
        if str(path) == "/proc/self/cgroup":
            return "0::/pr600.service\n"
        if str(path).startswith("/sys/fs/cgroup/pr600.service/"):
            if path.name == "memory.stat":
                return "file 512\nanon 256\npgmajfault 11\nworkingset_refault_file 4\n"
            if path.name == "io.stat":
                return "259:0 rbytes=4096 wbytes=1024 rios=3\n"
            return "1024\n"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    stop = threading.Event()
    monkeypatch.setattr(stop, "wait", lambda _: stop.set())
    output = tmp_path / "resources.jsonl"

    profile._monitor(stop, output)

    row = json.loads(output.read_text())
    assert row["cgroup_read_bytes"] == 4096
    assert row["cgroup_major_faults"] == 11
    assert row["cgroup_refault_file"] == 4
    assert row["pss_bytes"] == 768
    assert row["fds"] == 7


def test_training_table_is_frozen_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Keep exactly the same labels and splits across comparison processes."""
    import sys
    import types

    generated: list[object] = []

    class Query:
        query = "synthetic query"

        def generate_training_table(self, snapshot: object) -> SimpleNamespace:
            generated.append(snapshot)
            return SimpleNamespace(query=self.query, rows=[1, 2, 3])

    engine = types.ModuleType("kumo.engine")
    monkeypatch.setattr(engine, "PredictiveQuery", Query, raising=False)
    monkeypatch.setitem(sys.modules, "kumo.engine", engine)
    profile._freeze_training_table(tmp_path / "table.pkl")
    query = Query()

    first = query.generate_training_table("snapshot")
    second = query.generate_training_table("snapshot")

    assert first.rows == second.rows
    assert generated == ["snapshot"]
    query.query = "different query"
    with pytest.raises(ValueError, match="different query"):
        query.generate_training_table("snapshot")


def test_payload_pickles_while_runner_owns_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep IPC envelope classes importable while runpy executes the runner."""
    import pickle
    import sys
    import types

    monkeypatch.setitem(sys.modules, "__main__", types.ModuleType("__main__"))
    envelope = profile._TimedPayload("batch", 1, 2, 3)

    restored = pickle.loads(pickle.dumps(envelope))

    assert restored.payload == "batch"
    assert restored.ready_ns == 1
