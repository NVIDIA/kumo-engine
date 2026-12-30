# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The runtime API: ambient resolution, lifecycle, refusals, leases, the store, attaching."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import kumo.settings
import torch

from kumo.pytorch.runtime import (
    Cluster,
    FaultPolicy,
    Runtime,
    current_runtime,
    set_runtime,
    spawn_ranks,
)
from kumo.pytorch.runtime.store import FileArtifactStore

pytest.importorskip("diskgraph")
pytest.importorskip("pyarrow.flight")

from e2e.flows import hm_gnn  # noqa: E402
from e2e.flows.common import TABLES  # noqa: E402
from kumo.pytorch.api import (  # noqa: E402
    AnchorTable,
    Dataset,
    DiskGraphEngine,
    Encode,
    Fields,
    InMemoryRows,
    Input,
    ValidationError,
    ZScore,
    prepare,
)
from proto.gate import assert_identical  # noqa: E402
from proto.notebooks.lifecycle import DumpConfig, dump_batches, local_batches  # noqa: E402
from proto.workload import PASSES, Workload, build, token_capped_contract  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def workload(tmp_path_factory: pytest.TempPathFactory) -> Workload:
    return build(tmp_path_factory.mktemp("hm-xs"))


@pytest.fixture(autouse=True)
def isolated_kumo_scratch(workload: Workload, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kumo.settings, "_configured", workload.scratch)


def _alive(pid: int) -> bool:
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return False
    return "\nState:\tZ" not in status


def _wait_gone(pids: list[int], timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(_alive(pid) for pid in pids):
            return True
        time.sleep(0.2)
    return False


def _pids(runtime: Runtime) -> list[int]:
    assert runtime.topology is not None
    return [
        pid
        for feeder in runtime.topology.feeders
        for pid in (feeder.pid, *(producer.pid for producer in feeder.producers))
    ]


def _first_batch(workload: Workload) -> object:
    with prepare(hm_gnn.contract(), None, workload.engine()) as plan:
        task = plan.materialize(workload.anchors(), fit_split="train")
        return next(task.batches(split="train", **PASSES["gnn"], output_format="model"))  # type: ignore[arg-type]


# -- the current runtime ------------------------------------------------------------------


def test_the_innermost_with_block_wins_then_the_session_runtime_then_local() -> None:
    local = Runtime.local()
    assert current_runtime() is local
    session = Runtime(cluster=Cluster.subprocess())
    outer = Runtime(cluster=Cluster.subprocess())
    inner = Runtime(cluster=Cluster.subprocess())
    set_runtime(session)
    try:
        assert current_runtime() is session
        with outer:
            assert current_runtime() is outer
            with inner:
                assert current_runtime() is inner
                with local:
                    assert current_runtime() is local
                assert current_runtime() is inner
            seen: list[Runtime] = []
            thread = threading.Thread(target=lambda: seen.append(current_runtime()))
            thread.start()
            thread.join()
            assert seen == [session]  # a with block is this context's, the session is everyone's
            assert current_runtime() is outer
        assert current_runtime() is session
    finally:
        set_runtime(None)
    assert current_runtime() is local
    # never started, so leaving the blocks shut them down without launching anything
    assert not outer.running and not inner.running


def test_prepare_captures_the_runtime_once(workload: Workload) -> None:
    runtime = Runtime(cluster=Cluster.subprocess(), channels=["tcp"])
    with runtime:
        plan = prepare(hm_gnn.contract(), None, workload.engine())
    assert plan.runtime is runtime
    # leaving the owning block shut it down; the captured plan refuses rather than run locally
    with pytest.raises(RuntimeError, match="runtime shut down"):
        plan.materialize(workload.anchors(), fit_split="train")
    local_plan = prepare(hm_gnn.contract(), None, workload.engine())
    assert local_plan.runtime is Runtime.local()
    local_plan.close()


# -- lifecycle ----------------------------------------------------------------------------


def test_a_with_block_owns_a_runtime_that_is_not_running_yet(workload: Workload) -> None:
    expected = _first_batch(workload)
    runtime = Runtime(cluster=Cluster.subprocess(), channels=["tcp"])
    with runtime:
        assert not runtime.running  # lazy: nothing launches until the first prepare
        assert_identical(_first_batch(workload), expected)
        assert runtime.running
        pids = _pids(runtime)
        assert all(_alive(pid) for pid in pids)
    assert not runtime.running
    assert _wait_gone(pids)
    with pytest.raises(RuntimeError, match="shut down"):
        runtime.start()
    runtime.shutdown()  # idempotent


def test_a_with_block_on_a_started_runtime_leaves_it_running(workload: Workload) -> None:
    runtime = Runtime(cluster=Cluster.subprocess(), channels=["tcp"])
    runtime.start()
    runtime.start()  # a no-op when running
    pids = _pids(runtime)
    with runtime:
        _first_batch(workload)
    assert runtime.running
    with runtime:  # one runtime, many plans
        _first_batch(workload)
    assert all(_alive(pid) for pid in pids)
    runtime.shutdown()
    assert _wait_gone(pids)


def test_set_runtime_neither_starts_nor_stops(workload: Workload) -> None:
    runtime = Runtime(cluster=Cluster.subprocess(), channels=["tcp"])
    set_runtime(runtime)
    try:
        assert not runtime.running
        _first_batch(workload)  # lazily started by prepare
        assert runtime.running
    finally:
        set_runtime(None)
    assert runtime.running
    pids = _pids(runtime)
    runtime.shutdown()
    assert _wait_gone(pids)


def test_a_killed_driver_leaves_no_feeder_behind(workload: Workload) -> None:
    driver = subprocess.Popen(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                f"""
                import time, kumo.settings
                kumo.settings.configure(scratch_dir={str(workload.scratch)!r})
                from kumo.pytorch.runtime import Cluster, FaultPolicy, Runtime
                runtime = Runtime(
                    cluster=Cluster.subprocess(1, policy=FaultPolicy(lease_grace="3s")),
                    producers_per_feeder=2,
                )
                runtime.start()
                feeder = runtime.topology.feeders[0]
                print(feeder.pid, *(p.pid for p in feeder.producers), flush=True)
                time.sleep(600)
                """
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(PACKAGE)},
    )
    assert driver.stdout is not None
    pids = [int(pid) for pid in driver.stdout.readline().split()]
    assert len(pids) == 3 and all(_alive(pid) for pid in pids)
    os.kill(driver.pid, signal.SIGKILL)
    driver.wait()
    assert _wait_gone(pids, timeout=20), "the lease did not stop the feeder and its producers"


# -- refused before anything launches -----------------------------------------------------


def test_in_memory_rows_are_refused_before_a_feeder_starts(workload: Workload) -> None:
    runtime = Runtime(cluster=Cluster.subprocess())
    in_memory = Dataset({name: InMemoryRows(()) for name in TABLES})
    with runtime:
        with pytest.raises(ValidationError) as refused:
            prepare(hm_gnn.contract(), in_memory, workload.engine())
        assert not runtime.running
    assert "RUNTIME-IN-MEMORY" in {issue.code for issue in refused.value.issues}


def test_in_memory_anchors_are_refused_before_they_are_shipped(workload: Workload) -> None:
    rows = [{"customer_id": 1, "cutoff": 0, "sample_id": 0, "split": "train"}]
    table = replace(workload.anchors(), source=InMemoryRows(rows))
    assert isinstance(table, AnchorTable)
    with Runtime(cluster=Cluster.subprocess(), channels=["tcp"]):
        with prepare(hm_gnn.contract(), None, workload.engine()) as plan:
            with pytest.raises(ValidationError) as refused:
                plan.materialize(table, fit_split="train")
    assert {issue.code for issue in refused.value.issues} & {"RUNTIME-IN-MEMORY"}


def test_custom_encoders_are_refused_before_a_feeder_starts(workload: Workload) -> None:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class ClippedZScore(ZScore):
        limit: float = 3.0

    contract = hm_gnn.contract()
    customer = contract.batch.inputs["customer"]
    assert isinstance(customer.representation, Fields)
    custom = replace(
        customer.representation,
        fields=(Encode("age", ClippedZScore()), *customer.representation.fields[1:]),
    )
    inputs = {**contract.batch.inputs, "customer": Input(customer.source, custom, customer.layout)}
    contract = replace(contract, batch=replace(contract.batch, inputs=inputs))
    runtime = Runtime(cluster=Cluster.subprocess())
    with runtime:
        with pytest.raises(ValidationError) as refused:
            prepare(contract, None, workload.engine())
        assert not runtime.running
    assert any(
        issue.code == "RUNTIME-CUSTOM-CODE" and "ClippedZScore" in issue.message
        for issue in refused.value.issues
    )


# -- attached feeders ---------------------------------------------------------------------


def test_endpoints_attach_and_shutdown_leaves_the_feeder_running(
    workload: Workload, tmp_path: Path
) -> None:
    expected = _first_batch(workload)
    report = tmp_path / "ready.json"
    process = subprocess.Popen(
        [
            sys.executable, "-m", "kumo.pytorch.feeder",
            "--listen", "127.0.0.1:0",
            "--data-root", str(workload.scratch),
            "--producers", "2",
            "--channels", "tcp",
            "--report", str(report),
        ],
        stdout=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 120
        while not report.exists():
            assert time.monotonic() < deadline and process.poll() is None
            time.sleep(0.1)
        url = json.loads(report.read_text())["control"]
        for _ in range(2):  # successive runtimes share the attached feeder
            with Runtime(cluster=Cluster.endpoints([url]), producers_per_feeder=2):
                assert_identical(_first_batch(workload), expected)
            time.sleep(0.5)
            assert process.poll() is None
    finally:
        process.terminate()
        process.wait(timeout=10)


# -- the artifact store -------------------------------------------------------------------


def test_publish_commits_once_and_fetch_verifies(tmp_path: Path) -> None:
    store = FileArtifactStore(tmp_path / "store")
    first, second = tmp_path / "a", tmp_path / "b"
    for directory, text in ((first, "one"), (second, "two")):
        (directory / "nested").mkdir(parents=True)
        (directory / "nested" / "file.bin").write_text(text)
    assert store.committed("k") is None
    winner = store.publish(str(first), "k")
    assert store.publish(str(second), "k") == winner  # first commit wins; the loser adopts it
    fetched = Path(store.fetch("k", str(tmp_path / "cache" / "k")))
    assert (fetched / "nested" / "file.bin").read_text() == "one"
    stamp = (fetched / "nested" / "file.bin").stat().st_mtime_ns
    assert store.fetch("k", str(fetched)) == str(fetched)  # a matching local copy is reused
    assert (fetched / "nested" / "file.bin").stat().st_mtime_ns == stamp
    upload = tmp_path / "store" / "k" / "uploads" / winner.upload / "nested" / "file.bin"
    upload.write_text("tampered")
    with pytest.raises(ValueError, match="digest"):
        store.fetch("k", str(tmp_path / "elsewhere" / "k"))
    with pytest.raises(TimeoutError):
        store.fetch("never", str(tmp_path / "never"), timeout=0.3)


def test_replicas_fetch_the_index_through_the_store(workload: Workload, tmp_path: Path) -> None:
    expected = _first_batch(workload)
    store = f"file://{tmp_path / 'store'}"
    with Runtime(cluster=Cluster.subprocess(2, store=store), channels=["tcp"]):
        assert_identical(_first_batch(workload), expected)
    committed = [path.parent.name for path in (tmp_path / "store").glob("*/MANIFEST.json")]
    assert any(key.startswith("index-") for key in committed)
    assert list((workload.scratch / "replicas").glob("index-*/.kumo-manifest.json"))


def test_spawned_ranks_adopt_the_leaders_task(workload: Workload, tmp_path: Path) -> None:
    """A notebook kernel leads: its ranks attach, adopt its task and see local's batches."""
    check = DumpConfig(task="sequence", out=str(tmp_path), batches=2)
    with prepare(token_capped_contract(), None, workload.engine()) as plan:
        task = plan.materialize(workload.anchors(), fit_split="train")
        expected = [local_batches(task, check, rank, 2) for rank in range(2)]
    runtime = Runtime(cluster=Cluster.subprocess(1), producers_per_feeder=2, channels=["tcp"])
    with runtime:
        with prepare(token_capped_contract(), None, workload.engine()) as plan:
            task = plan.materialize(workload.anchors(), fit_split="train")
            for _ in range(2):  # a second cell reuses the same feeders, plan and task
                spawn_ranks(
                    dump_batches, check, world_size=2, tasks={"sequence": task}, backend="gloo"
                )
                for rank in range(2):
                    saved = torch.load(tmp_path / f"rank{rank}.pt", weights_only=False)
                    assert saved["fingerprints"] == dict(task.fingerprints)
                    assert_identical(saved["batches"], expected[rank])
            health = runtime.feeder_health()
            assert health[0]["open_tasks"] == 1 and health[0]["calls"]["materialize"] == 1
        with pytest.raises(RuntimeError, match="only the leader"):
            Runtime.attach(runtime.handle()).handle()


def test_fault_policy_parses_lease_grace() -> None:
    from kumo.pytorch.runtime.cluster import parse_duration

    assert parse_duration(FaultPolicy().lease_grace) == 300
    assert parse_duration("1.5s") == 1.5


# -- SSD-less GPU trainer ranks (F6) ------------------------------------------------------


def _unresolved_gnn_contract() -> object:
    spec = hm_gnn.contract()
    tables = tuple(
        replace(
            table,
            columns=None if table.columns is None else {name: None for name in table.columns},
        )
        for table in spec.schema.tables
    )
    return replace(spec, schema=replace(spec.schema, tables=tables))


def _ssd_less_ddp_worker(
    rank: int,
    world_size: int,
    master_port: int,
    control_url: str,
    missing_index_path: str,
    anchors: AnchorTable,
    expected_contract_fp: str,
    out_dir: str,
) -> None:
    import torch.distributed as dist

    rank_scratch = Path(out_dir) / f"rank-{rank}-empty-scratch"
    kumo.settings.configure(scratch_dir=rank_scratch)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        assert not Path(missing_index_path).exists()
        with Runtime(cluster=Cluster.endpoints([control_url]), producers_per_feeder=2, channels=["tcp"]):
            engine = DiskGraphEngine.from_snapshot(
                SimpleNamespace(index_path=missing_index_path, id=None),
                num_threads=4,
            )
            with prepare(_unresolved_gnn_contract(), None, engine) as plan:  # type: ignore[arg-type]
                assert plan.contract.fingerprint == expected_contract_fp
                assert plan.remote_snapshot is not None
                assert not Path(missing_index_path).exists()
                assert not (rank_scratch / "indexes").exists()
                task = plan.materialize(anchors, fit_split="train")
                batches = list(
                    task.batches(
                        split="train",
                        rank=rank,
                        world_size=world_size,
                        **PASSES["gnn"],
                        output_format="model",
                    )
                )  # type: ignore[arg-type]
                torch.save(
                    {
                        "contract_fingerprint": plan.contract.fingerprint,
                        "dataset_fingerprint": plan._dataset_fingerprint,
                        "task_fingerprints": dict(task.fingerprints),
                        "batches": batches,
                    },
                    Path(out_dir) / f"ddp-rank-{rank}.pt",
                )
    finally:
        dist.destroy_process_group()


def test_ssd_less_trainer_resolves_remote_snapshot_and_matches_local(
    workload: Workload, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F6: trainer ranks with zero local DiskGraph index files resolve schema on slot 0
    and stream byte-identical batches to Runtime.local() across 1 and 2 DDP ranks."""
    import socket

    import torch.multiprocessing as mp

    authored_contract = hm_gnn.contract()
    unresolved = _unresolved_gnn_contract()
    with prepare(authored_contract, None, workload.engine()) as local_plan:
        full_contract = local_plan.contract
        expected_dataset_fp = local_plan._dataset_fingerprint
        local_task = local_plan.materialize(workload.anchors(), fit_split="train")
        expected_task_fps = dict(local_task.fingerprints)
        expected_single = list(
            local_task.batches(split="train", **PASSES["gnn"], output_format="model")
        )  # type: ignore[arg-type]
        expected_ddp = [
            list(
                local_task.batches(
                    split="train",
                    rank=r,
                    world_size=2,
                    **PASSES["gnn"],
                    output_format="model",
                )
            )  # type: ignore[arg-type]
            for r in range(2)
        ]

    # Publish the index to an artifact store, then start a remote feeder whose own scratch
    # starts empty (so slot 0 fetches by build ID from the store while trainers have neither
    # the store nor any local index files).
    store_dir = tmp_path / "remote-store"
    FileArtifactStore(store_dir).publish(str(workload.index), f"index-{workload.index.name}")
    feeder_scratch = tmp_path / "feeder-ssd"
    feeder_scratch.mkdir()
    report = tmp_path / "feeder-ready.json"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "kumo.pytorch.feeder",
            "--listen",
            "127.0.0.1:0",
            "--data-root",
            str(feeder_scratch),
            "--producers",
            "2",
            "--channels",
            "tcp",
            "--store",
            f"file://{store_dir}",
            "--report",
            str(report),
        ],
        stdout=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 120
        while not report.exists():
            assert time.monotonic() < deadline and process.poll() is None
            time.sleep(0.1)
        control_url = json.loads(report.read_text())["control"]

        # Point the trainer's scratch_dir to an empty directory and its snapshot to a
        # completely non-existent local path carrying only the physical build ID.
        trainer_empty_scratch = tmp_path / "trainer-no-ssd"
        monkeypatch.setattr(kumo.settings, "_configured", trainer_empty_scratch)
        missing_local_index = tmp_path / "nonexistent-local-nvme" / "indexes" / workload.index.name
        assert not missing_local_index.exists()
        assert not trainer_empty_scratch.exists()

        with Runtime(cluster=Cluster.endpoints([control_url]), producers_per_feeder=2, channels=["tcp"]):
            engine = DiskGraphEngine.from_snapshot(
                SimpleNamespace(index_path=str(missing_local_index), id=None),
                num_threads=4,
            )
            assert not missing_local_index.exists()
            assert not trainer_empty_scratch.exists()

            # Schema mismatch against the remote snapshot still raises ValidationError cleanly.
            bad_table = replace(
                full_contract.schema.tables[0],
                columns={**full_contract.schema.tables[0].columns, "no_such_column": None},  # type: ignore[dict-item]
            )
            bad_contract = replace(
                full_contract,
                schema=replace(
                    full_contract.schema,
                    tables=(bad_table, *full_contract.schema.tables[1:]),
                ),
            )
            with pytest.raises(ValidationError, match="no_such_column"):
                prepare(bad_contract, None, engine)

            with prepare(unresolved, None, engine) as plan:  # type: ignore[arg-type]
                assert plan.contract == full_contract
                assert plan._dataset_fingerprint == expected_dataset_fp
                assert plan.remote_snapshot is not None
                assert plan.remote_snapshot.key == f"index-{workload.index.name}"
                assert not missing_local_index.exists()
                assert not trainer_empty_scratch.exists()

                task = plan.materialize(workload.anchors(), fit_split="train")
                assert dict(task.fingerprints) == expected_task_fps
                actual_single = list(
                    task.batches(split="train", **PASSES["gnn"], output_format="model")
                )  # type: ignore[arg-type]
                assert_identical(actual_single, expected_single)
                assert not missing_local_index.exists()
                assert not trainer_empty_scratch.exists()

        # Verify 2-rank DDP: rank 0 resolves on slot 0 and hands the resolved contract +
        # remote snapshot reference to rank 1 via Rendezvous; neither rank has local SSD files.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        ddp_out = tmp_path / "ddp-out"
        ddp_out.mkdir()
        mp.spawn(
            _ssd_less_ddp_worker,
            args=(
                2,
                port,
                control_url,
                str(missing_local_index),
                workload.anchors(),
                full_contract.fingerprint,
                str(ddp_out),
            ),
            nprocs=2,
            join=True,
        )
        for rank in range(2):
            saved = torch.load(ddp_out / f"ddp-rank-{rank}.pt", weights_only=False)
            assert saved["contract_fingerprint"] == full_contract.fingerprint
            assert saved["dataset_fingerprint"] == expected_dataset_fp
            assert saved["task_fingerprints"] == expected_task_fps
            assert_identical(saved["batches"], expected_ddp[rank])
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_ssd_less_trainer_streams_omnisage_v5_split_from_feeder_owned_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end PR 3 + PR 4 + F6: a feeder-owned v5 split OmniSage index (walks, candidate
    draws, node values, shaped array features) serves an SSD-less trainer pointing to a
    non-existent local index path with zero store and byte-identical batches to local."""
    from tests.e2e.omnisage_fixture import make_fixture, spec
    from tests.e2e.omnisage_verify import Oracle

    feeder_root = tmp_path / "feeder-nvme"
    feeder_root.mkdir()
    monkeypatch.setenv("DISKGRAPH_INDEX_LAYOUT", "split")
    monkeypatch.setattr(kumo.settings, "_configured", feeder_root)

    omnisage = make_fixture(tmp_path / "omnisage-src", pins=32, anchors=48, width=16)
    oracle = Oracle(omnisage)
    omnisage_contract = spec(omnisage, 7)

    ingest_engine = DiskGraphEngine(num_threads=1, random_seed=42)
    with prepare(omnisage_contract, omnisage.dataset, ingest_engine):
        pass
    real_index = ingest_engine.index
    assert any(real_index.rglob("feature_offsets.bin")), "expected v5 split DiskGraph shard"

    local_snapshot_engine = DiskGraphEngine.from_snapshot(
        SimpleNamespace(index_path=str(real_index), id=None),
        num_threads=1,
        random_seed=42,
    )
    with prepare(omnisage_contract, None, local_snapshot_engine) as local_plan:
        resolved_omnisage = local_plan.contract
        local_task = local_plan.materialize(omnisage.anchors)
        expected_fps = dict(local_task.fingerprints)
        expected_batches = list(local_task.batches(output_format="model"))

    report = tmp_path / "omnisage-feeder-ready.json"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "kumo.pytorch.feeder",
            "--listen",
            "127.0.0.1:0",
            "--data-root",
            str(feeder_root),
            "--producers",
            "1",
            "--channels",
            "tcp",
            "--report",
            str(report),
        ],
        stdout=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 120
        while not report.exists():
            assert time.monotonic() < deadline and process.poll() is None
            time.sleep(0.1)
        control_url = json.loads(report.read_text())["control"]

        trainer_empty = tmp_path / "trainer-empty-scratch"
        monkeypatch.setattr(kumo.settings, "_configured", trainer_empty)
        nonexistent_index = tmp_path / "missing-host-disk" / "indexes" / real_index.name
        assert not nonexistent_index.exists()

        # Omit non-array column types so slot 0 resolves them from the feeder's v5 split index.
        unresolved_tables = tuple(
            replace(
                table,
                columns={
                    name: (dtype if dtype is not None and dtype.shape else None)
                    for name, dtype in table.columns.items()
                },
            )
            for table in omnisage_contract.schema.tables
        )
        unresolved_omnisage = replace(
            omnisage_contract,
            schema=replace(omnisage_contract.schema, tables=unresolved_tables),
        )

        with Runtime(cluster=Cluster.endpoints([control_url]), producers_per_feeder=1, channels=["tcp"]):
            remote_engine = DiskGraphEngine.from_snapshot(
                SimpleNamespace(index_path=str(nonexistent_index), id=None),
                num_threads=1,
                random_seed=42,
            )
            with prepare(unresolved_omnisage, None, remote_engine) as plan:
                assert plan.contract == resolved_omnisage
                assert not nonexistent_index.exists()
                assert not trainer_empty.exists()
                task = plan.materialize(omnisage.anchors)
                assert dict(task.fingerprints) == expected_fps
                remote_batches = list(task.batches(output_format="model"))
                assert_identical(remote_batches, expected_batches)
                counts = oracle.verify_epoch(remote_batches)
                assert counts["anchors"] == 48 and counts["batches"] == 7
                assert counts["scored_edges"] > counts["graph_roots"]
                assert not nonexistent_index.exists()
                assert not trainer_empty.exists()
    finally:
        process.terminate()
        process.wait(timeout=10)


# -- KPB1 flat 64B-aligned zero-copy pinned-slab wire format (F23) ------------------------


def test_wire_kpb1_dtypes_empty_noncontiguous_nested_arrow_and_zero_copy() -> None:
    """F23: KPB1 round-trips all dtypes, 0-element & non-contiguous tensors, nested dicts/tuples,
    and Arrow arrays bit-identically with 64B alignment and zero-copy CPU views."""
    import pyarrow as pa

    from kumo.pytorch.contract.batch import Batch
    from kumo.pytorch.runtime import wire

    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    batch = Batch(
        inputs={
            "f16": torch.tensor([[1.5, -2.25], [0.0, float("inf")]], dtype=torch.float16),
            "bf16": torch.tensor([0.5, -0.5, 3.25], dtype=torch.bfloat16),
            "f32": torch.tensor([1.0, -0.0, float("nan")], dtype=torch.float32),
            "f64": torch.tensor([1.25, -4.5], dtype=torch.float64),
            "i8": torch.tensor([-128, 0, 127], dtype=torch.int8),
            "i16": torch.tensor([-1000, 1000], dtype=torch.int16),
            "i32": torch.tensor([1, 2, 3], dtype=torch.int32),
            "i64": torch.tensor([10, 20, 30], dtype=torch.int64),
            "u8": torch.tensor([0, 42, 255], dtype=torch.uint8),
            "bool": torch.tensor([True, False, True], dtype=torch.bool),
            "empty_1d": torch.empty((0,), dtype=torch.float16),
            "empty_2d": torch.empty((0, 16), dtype=torch.int64),
            "scalar": torch.tensor(7.5, dtype=torch.float32),
            "non_contiguous_t": base.t(),
            "non_contiguous_slice": base[::2, 1::2],
            "nested": {
                "pair": (torch.arange(4, dtype=torch.int64), ("a", 1, 2.5, True, None)),
                ("src", "rel", "dst"): [torch.zeros(3, dtype=torch.float16)],
            },
            "arrow_arr": pa.array(["x", None, "z"], type=pa.string()),
            "arrow_chunked": pa.chunked_array([[1, 2], [None, 4]], type=pa.int64()),
        },
        targets={"y": torch.tensor([1.0, 0.0], dtype=torch.float32)},
        metadata={
            "sample_ids": ("s0", "s1"),
            "splits": ("train", "train"),
            "extra": {"flag": False, "count": 2},
        },
    )

    encoded = wire.encode_batch(batch)
    assert bytes(memoryview(encoded)[:4]) == b"KPB1"

    decoded_cpu = wire.decode_batch(encoded, pin_memory=False)
    assert_identical(decoded_cpu, batch)
    assert not decoded_cpu.inputs["f32"].is_pinned()
    assert decoded_cpu.inputs["f32"].data_ptr() % 64 == 0
    assert decoded_cpu.inputs["f16"].data_ptr() % 64 == 0
    assert decoded_cpu.inputs["bf16"].data_ptr() % 64 == 0

    # Writable buffer CPU decode is zero-copy (view shares the encoded slab's address range).
    raw_bytes_decoded = wire.decode_batch(bytes(encoded), pin_memory=False)
    assert_identical(raw_bytes_decoded, batch)

    # Verify legacy torch.save ZIP/pickle frame remains decodable.
    import io

    legacy_buf = io.BytesIO()
    torch.save(batch, legacy_buf)
    assert_identical(wire.decode_batch(legacy_buf.getvalue(), pin_memory=False), batch)


def test_wire_kpb1_pin_memory_and_shm_cpu_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """F23: decode_batch(pin_memory=True) returns 64B-aligned pinned tensor views on CUDA,
    and SharedMemoryChannel closes cleanly even when pin_memory is disabled (CPU mode)."""
    from kumo.pytorch.contract.batch import Batch
    from kumo.pytorch.runtime import wire
    from kumo.pytorch.runtime.channels import Pipe, get_channel

    batch = Batch(
        inputs={
            "emb_f16": torch.randn(32, 64, dtype=torch.float16),
            "emb_bf16": torch.randn(16, 32, dtype=torch.bfloat16),
            "emb_f32": torch.randn(32, 64, dtype=torch.float32),
            "idx": torch.arange(32, dtype=torch.int64),
            "mask": torch.ones(32, dtype=torch.bool),
            "empty": torch.empty((0, 8), dtype=torch.float32),
        },
        targets={"y": torch.randn(32, dtype=torch.float32)},
        metadata={"sample_ids": tuple(f"id-{i}" for i in range(32))},
    )
    encoded = wire.encode_batch(batch)

    if torch.cuda.is_available():
        pinned = wire.decode_batch(encoded, pin_memory=True)
        assert_identical(pinned, batch)
        for name in ("emb_f16", "emb_bf16", "emb_f32", "idx", "mask"):
            tensor = pinned.inputs[name]
            assert tensor.is_pinned(), f"{name} should be pinned on CUDA"
            assert tensor.data_ptr() % 64 == 0, f"{name} should be 64B aligned"
        assert pinned.targets["y"].is_pinned()

    # SharedMemoryChannel must not leak exported buffer pointers into segment.buf on CPU mode.
    monkeypatch.setenv("KUMO_WIRE_PIN_MEMORY", "0")
    channel = get_channel("shm")
    errors: list[BaseException] = []

    def handler(request: object, pipe: Pipe) -> None:
        try:
            pipe.send(wire.BATCH, {}, wire.Payload(batch))
            pipe.send(wire.DONE, {})
        except BaseException as exc:
            errors.append(exc)

    endpoint = channel.serve(handler, "127.0.0.1")
    conn = channel.connect(endpoint)
    pipe = conn.open({})
    try:
        msg = pipe.recv()
        assert msg is not None and msg.kind == wire.BATCH and msg.batch is not None
        assert_identical(msg.batch, batch)
        assert not msg.batch.inputs["emb_f32"].is_pinned()
        end = pipe.recv()
        assert end is not None and end.kind == wire.DONE
        assert not errors
    finally:
        pipe.close()
        conn.close()
        channel.stop()
