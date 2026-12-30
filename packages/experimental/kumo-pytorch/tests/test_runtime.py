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
    ALL_ANCHORS,
    AnchorTable,
    Artifact,
    Dataset,
    DiskGraphEngine,
    Encode,
    Fields,
    InMemoryRows,
    Input,
    Parquet,
    ValidationError,
    ZScore,
    check,
    load_weights,
    prepare,
    preview,
    save_weights,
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


def test_ssd_less_trainer_streams_from_feeder_owned_index(
    workload: Workload, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F6: a feeder that already holds the index under its own data_root/indexes/<id> serves
    an SSD-less trainer pointing to a non-existent local index path with zero store and
    byte-identical batches to local."""
    authored_contract = hm_gnn.contract()
    unresolved = _unresolved_gnn_contract()
    with prepare(authored_contract, None, workload.engine()) as local_plan:
        resolved_contract = local_plan.contract
        local_task = local_plan.materialize(workload.anchors(), fit_split="train")
        expected_fps = dict(local_task.fingerprints)
        expected_batches = list(
            local_task.batches(split="train", **PASSES["gnn"], output_format="model")
        )  # type: ignore[arg-type]

    feeder_root = workload.index.parent.parent
    report = tmp_path / "feeder-owned-ready.json"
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
        nonexistent_index = tmp_path / "missing-host-disk" / "indexes" / workload.index.name
        assert not nonexistent_index.exists()

        with Runtime(cluster=Cluster.endpoints([control_url]), producers_per_feeder=1, channels=["tcp"]):
            remote_engine = DiskGraphEngine.from_snapshot(
                SimpleNamespace(index_path=str(nonexistent_index), id=None),
                num_threads=4,
            )
            with prepare(unresolved, None, remote_engine) as plan:  # type: ignore[arg-type]
                assert plan.contract == resolved_contract
                assert not nonexistent_index.exists()
                assert not trainer_empty.exists()
                task = plan.materialize(workload.anchors(), fit_split="train")
                assert dict(task.fingerprints) == expected_fps
                remote_batches = list(
                    task.batches(split="train", **PASSES["gnn"], output_format="model")
                )  # type: ignore[arg-type]
                assert_identical(remote_batches, expected_batches)
                assert not nonexistent_index.exists()
                assert not trainer_empty.exists()
    finally:
        process.terminate()
        process.wait(timeout=10)


def _ssd_less_adopted_worker(context, args):
    """Spawned rank worker (SSD-less): verifies adopted task batches, preview, request_batches, artifact."""
    requests, scratch_base = args
    rank_scratch = Path(scratch_base) / f"adopted-rank-{context.rank}-no-ssd"
    kumo.settings.configure(scratch_dir=rank_scratch)
    gnn_task = context.tasks["gnn"]
    seq_task = context.tasks["seq"]
    batches = list(
        gnn_task.batches(
            split="train",
            rank=context.rank,
            world_size=context.world_size,
            **PASSES["gnn"],
            output_format="model",
        )
    )
    preview_res = preview(seq_task, requests, seed=7)
    req_batches = list(seq_task.request_batches(requests, batch_size=2, seed=7))
    artifact = gnn_task.to_artifact()
    assert not rank_scratch.exists()
    return {
        "fingerprints": dict(gnn_task.fingerprints),
        "batches": batches,
        "preview": preview_res,
        "req_batches": req_batches,
        "artifact_fp": artifact.fitted_state.fingerprint,
    }


def test_ssd_less_audit_all_entrypoints(
    workload: Workload, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exhaustive SSD-less audit: api.check, api.preview, materialize(inference=True),
    Task.request_batches, Task.to_artifact/Artifact.save/load/save_weights/load_weights,
    remote AnchorTable & Dataset validation, from_snapshot guards, close(), and share/adopt."""
    from dataclasses import dataclass

    from kumo.pytorch.engines.parquet_anchors import ParquetAnchors

    authored_contract = hm_gnn.contract()
    unresolved = _unresolved_gnn_contract()
    seq_contract = token_capped_contract()
    sample_requests = tuple(ParquetAnchors(workload.anchors()).fetch(ALL_ANCHORS, [0, 1, 2]))

    # Compute local reference outputs for every entrypoint.
    local_engine = workload.engine()
    expected_contract_preview = preview(authored_contract, None, local_engine, sample_requests, seed=7)
    with prepare(authored_contract, None, local_engine) as local_plan:
        full_contract = local_plan.contract
        local_task = local_plan.materialize(workload.anchors(), fit_split="train")
        expected_gnn_task_preview = local_task.preview(sample_requests, seed=7)
        expected_gnn_task_req_batches = list(
            local_task.request_batches(sample_requests, batch_size=2, seed=7)
        )
        expected_train_artifact = local_task.to_artifact()
        expected_ddp_batches = [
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
        local_req_task = local_plan.materialize(
            sample_requests, fitted=expected_train_artifact.fitted_state, inference=True
        )
        expected_gnn_req_batches = list(
            local_req_task.request_batches(sample_requests, batch_size=2, seed=7)
        )
        expected_gnn_req_preview = local_req_task.preview(sample_requests, seed=7)
    with prepare(authored_contract, None, local_engine, inference=True) as local_inf_plan:
        local_inf_task = local_inf_plan.materialize(
            workload.anchors(), fitted=expected_train_artifact.fitted_state
        )
        expected_inf_batches = list(
            local_inf_task.batches(split="train", **PASSES["gnn"], output_format="model")
        )  # type: ignore[arg-type]
        local_inf_inputs_only = local_inf_plan.materialize(
            workload.anchors(), fitted=expected_train_artifact.fitted_state.inputs
        )
        expected_inf_inputs_only_batches = list(
            local_inf_inputs_only.batches(split="train", **PASSES["gnn"], output_format="model")
        )  # type: ignore[arg-type]
    with prepare(seq_contract, None, local_engine) as local_seq_plan:
        local_seq_task = local_seq_plan.materialize(workload.anchors(), fit_split="train")
        expected_seq_preview = local_seq_task.preview(sample_requests, seed=7)
        expected_seq_req_batches = list(
            local_seq_task.request_batches(sample_requests, batch_size=2, seed=7)
        )
        local_seq_artifact = local_seq_task.to_artifact()
    with prepare(seq_contract, None, local_engine, inference=True) as local_seq_inf_plan:
        local_seq_inf_task = local_seq_inf_plan.materialize(
            workload.anchors(), fitted=local_seq_artifact.fitted_state
        )
        expected_seq_inf_req_batches = list(
            local_seq_inf_task.request_batches(sample_requests, batch_size=2, seed=7)
        )

    # Start a remote feeder backed by an artifact store; its own scratch starts empty.
    store_dir = tmp_path / "audit-store"
    FileArtifactStore(store_dir).publish(str(workload.index), f"index-{workload.index.name}")
    feeder_scratch = tmp_path / "audit-feeder-ssd"
    feeder_scratch.mkdir()
    report = tmp_path / "audit-feeder-ready.json"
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

        trainer_empty = tmp_path / "audit-trainer-no-ssd"
        monkeypatch.setattr(kumo.settings, "_configured", trainer_empty)
        missing_index = tmp_path / "nonexistent-nvme" / "indexes" / workload.index.name
        assert not missing_index.exists()
        assert not trainer_empty.exists()

        # Guard checks on DiskGraphEngine.from_snapshot before and during remote Runtime.
        for bad_path in (None, "", "   ", "/", ".", ".."):
            with pytest.raises(ValueError, match="snapshot.index_path"):
                DiskGraphEngine.from_snapshot(
                    SimpleNamespace(index_path=bad_path, id=None), remote=True
                )

        remote_outside = DiskGraphEngine.from_snapshot(
            SimpleNamespace(index_path=str(missing_index), id=None), remote=True
        )
        with pytest.raises(AttributeError, match="not available locally"):
            _ = remote_outside.schema
        local_issues = check(unresolved, None, remote_outside)  # type: ignore[arg-type]
        assert local_issues and "owner feeder" in local_issues[0].message

        @dataclass(frozen=True)
        class CustomZScore(ZScore):
            limit: float = 2.0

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
        customer_in = full_contract.batch.inputs["customer"]
        assert isinstance(customer_in.representation, Fields)
        custom_contract = replace(
            full_contract,
            batch=replace(
                full_contract.batch,
                inputs={
                    **full_contract.batch.inputs,
                    "customer": Input(
                        customer_in.source,
                        replace(
                            customer_in.representation,
                            fields=(
                                Encode("age", CustomZScore()),
                                *customer_in.representation.fields[1:],
                            ),
                        ),
                        customer_in.layout,
                    ),
                },
            ),
        )
        s3_anchors = replace(workload.anchors(), source=Parquet("s3://bucket/anchors.parquet"))
        in_memory_anchors = replace(
            workload.anchors(),
            source=InMemoryRows([{"customer_id": 1, "cutoff": 0, "sample_id": 0, "split": "train"}]),
        )
        missing_anchors = replace(
            workload.anchors(), source=Parquet(str(tmp_path / "does-not-exist-anchors.parquet"))
        )

        with Runtime(
            cluster=Cluster.endpoints([control_url]), producers_per_feeder=2, channels=["tcp"]
        ) as runtime:
            engine = DiskGraphEngine.from_snapshot(
                SimpleNamespace(index_path=str(missing_index), id=None),
                num_threads=4,
            )

            # 1. api.check() on SSD-less trainer delegates schema & contract checks to owner feeder.
            assert check(unresolved, None, engine) == ()  # type: ignore[arg-type]
            assert check(unresolved, None, engine, anchors=workload.anchors()) == ()  # type: ignore[arg-type]
            assert check(unresolved, None, engine, inference=True) == ()  # type: ignore[arg-type]
            bad_issues = check(bad_contract, None, engine)
            assert any("no_such_column" in issue.message for issue in bad_issues)
            s3_issues = check(unresolved, None, engine, anchors=s3_anchors)  # type: ignore[arg-type]
            assert "DG-REMOTE-PARQUET" in {issue.code for issue in s3_issues}
            mem_issues = check(unresolved, None, engine, anchors=in_memory_anchors)  # type: ignore[arg-type]
            assert {"RUNTIME-IN-MEMORY", "DG-SOURCE-KIND"} <= {issue.code for issue in mem_issues}
            missing_anchor_issues = check(unresolved, None, engine, anchors=missing_anchors)  # type: ignore[arg-type]
            assert any(issue.path == "anchors.source.path" for issue in missing_anchor_issues)
            custom_issues = check(custom_contract, None, engine)
            assert "RUNTIME-CUSTOM-CODE" in {issue.code for issue in custom_issues}
            ds_issues = check(
                unresolved,  # type: ignore[arg-type]
                Dataset({name: Parquet(f"s3://bucket/{name}.parquet") for name in TABLES}),
                engine,
            )
            assert any(issue.path == "dataset" for issue in ds_issues)
            s3_ds_issues = check(
                full_contract,
                Dataset({name: Parquet(f"s3://bucket/{name}.parquet") for name in TABLES}),
                DiskGraphEngine(num_threads=4),
            )
            assert "DG-REMOTE-PARQUET" in {issue.code for issue in s3_ds_issues}
            assert not missing_index.exists() and not trainer_empty.exists()

            # 2. api.preview() contract form (positional None & kwarg form) without local index.
            remote_contract_preview = preview(unresolved, None, engine, sample_requests, seed=7)  # type: ignore[arg-type]
            assert remote_contract_preview.samples == expected_contract_preview.samples
            assert remote_contract_preview.encoding_summary == expected_contract_preview.encoding_summary
            assert_identical(remote_contract_preview.batch, expected_contract_preview.batch)
            kwarg_preview = preview(unresolved, engine=engine, requests=sample_requests, seed=7)  # type: ignore[arg-type]
            assert_identical(kwarg_preview.batch, expected_contract_preview.batch)
            with pytest.raises(ValueError, match="limited to 8"):
                preview(unresolved, None, engine, sample_requests * 3, seed=7)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="at least one"):
                preview(unresolved, None, engine, (), seed=7)  # type: ignore[arg-type]
            assert runtime.feeder_health()[0]["open_plans"] == 0

            # 3-6. Open plan -> materialize -> task preview -> request_batches -> artifact ->
            #      inference=True -> remote AnchorTable error guards -> share/adopt -> close().
            with prepare(unresolved, None, engine) as plan:  # type: ignore[arg-type]
                # Remote AnchorTable refusals raise ValidationError, never raw FileNotFoundError.
                with pytest.raises(ValidationError) as s3_err:
                    plan.materialize(s3_anchors, fit_split="train")
                assert "DG-REMOTE-PARQUET" in {i.code for i in s3_err.value.issues}
                with pytest.raises(ValidationError) as mem_err:
                    plan.materialize(in_memory_anchors, fit_split="train")
                assert "RUNTIME-IN-MEMORY" in {i.code for i in mem_err.value.issues}
                with pytest.raises(ValidationError) as missing_err:
                    plan.materialize(missing_anchors, fit_split="train")
                assert any(i.path == "anchors.source.path" for i in missing_err.value.issues)

                # Simulate cross-host _stage_anchors with a missing local anchor path: must not
                # raise raw FileNotFoundError, must surface ValidationError from owner feeder.
                with monkeypatch.context() as mp_ctx:
                    mp_ctx.setattr("kumo.pytorch.runtime.runtime.here", lambda: "different-trainer-host")
                    with pytest.raises(ValidationError) as cross_missing_err:
                        plan.materialize(missing_anchors, fit_split="train")
                    assert any(
                        i.path == "anchors.source.path" for i in cross_missing_err.value.issues
                    )

                task = plan.materialize(workload.anchors(), fit_split="train")
                assert_identical(
                    task.preview(sample_requests, seed=7).batch,
                    expected_gnn_task_preview.batch,
                )
                assert_identical(
                    list(task.request_batches(sample_requests, batch_size=2, seed=7)),
                    expected_gnn_task_req_batches,
                )

                # Task.to_artifact() / Artifact.save() / Artifact.load() / save_weights / load_weights.
                artifact = task.to_artifact()
                artifact_dir = tmp_path / "saved-artifact"
                artifact.save(artifact_dir)
                for filename in ("contract.json", "fitted-state.json", "task.json", "manifest.json"):
                    content = (artifact_dir / filename).read_text()
                    assert str(feeder_scratch) not in content, f"unportable feeder path in {filename}"
                col_stats = (
                    (artifact.fitted_state.fit.get("inputs") or {})
                    .get("statistics", {})
                    .get("col_stats", [])
                )
                assert all(not str(entry).startswith("/") for entry in col_stats)

                loaded = Artifact.load(artifact_dir)
                assert loaded == artifact
                assert loaded.fitted_state == expected_train_artifact.fitted_state

                weights_path = tmp_path / "model.pt"
                weights = {"proj.weight": torch.randn(4, 4), "proj.bias": torch.zeros(4)}
                save_weights(weights_path, weights, loaded.fitted_state)
                restored_weights = load_weights(weights_path, loaded.fitted_state)
                assert set(restored_weights) == set(weights)
                for name in weights:
                    assert torch.equal(restored_weights[name], weights[name])

                # Plan.materialize(..., inference=True) on non-inference plan with full & inputs-only state.
                inf_on_train_plan = plan.materialize(
                    workload.anchors(), fitted=loaded.fitted_state, inference=True
                )
                assert inf_on_train_plan.inference
                assert_identical(
                    list(
                        inf_on_train_plan.batches(
                            split="train", **PASSES["gnn"], output_format="model"
                        )  # type: ignore[arg-type]
                    ),
                    expected_inf_batches,
                )
                inf_inputs_only = plan.materialize(
                    workload.anchors(), fitted=loaded.fitted_state.inputs, inference=True
                )
                assert_identical(
                    list(
                        inf_inputs_only.batches(
                            split="train", **PASSES["gnn"], output_format="model"
                        )  # type: ignore[arg-type]
                    ),
                    expected_inf_inputs_only_batches,
                )
                with pytest.raises(ValueError, match="input half"):
                    inf_inputs_only.to_artifact()

                # Plan.materialize(requests, ...) + task.preview() + request_batches() on hosted plan.
                req_only_task = plan.materialize(
                    sample_requests, fitted=loaded.fitted_state, inference=True
                )
                assert_identical(
                    req_only_task.preview(sample_requests, seed=7).batch,
                    expected_gnn_req_preview.batch,
                )
                assert_identical(
                    list(req_only_task.request_batches(sample_requests, batch_size=2, seed=7)),
                    expected_gnn_req_batches,
                )
                with pytest.raises(ValueError, match="AnchorTable"):
                    req_only_task.batches(split="train", batch_size=2)

                # AnchorTable-materialized task.preview() + task.request_batches() + share/adopt.
                with prepare(seq_contract, None, engine) as seq_plan:
                    seq_task = seq_plan.materialize(workload.anchors(), fit_split="train")
                    remote_seq_preview = preview(seq_task, sample_requests, seed=7)
                    assert remote_seq_preview.samples == expected_seq_preview.samples
                    assert remote_seq_preview.encoding_summary == expected_seq_preview.encoding_summary
                    assert_identical(remote_seq_preview.batch, expected_seq_preview.batch)
                    assert_identical(
                        seq_task.preview(sample_requests, seed=7).batch,
                        expected_seq_preview.batch,
                    )
                    assert_identical(
                        list(seq_task.request_batches(sample_requests, batch_size=2, seed=7)),
                        expected_seq_req_batches,
                    )

                    # Runtime.share() / Runtime.adopt() via spawn_ranks on SSD-less ranks.
                    adopted_results = spawn_ranks(
                        _ssd_less_adopted_worker,
                        (sample_requests, str(tmp_path)),
                        world_size=2,
                        tasks={"gnn": task, "seq": seq_task},
                        backend="gloo",
                        runtime=runtime,
                    )
                    for rank, res in enumerate(adopted_results):
                        assert res["fingerprints"] == dict(task.fingerprints)
                        assert_identical(res["batches"], expected_ddp_batches[rank])
                        assert_identical(res["preview"].batch, expected_seq_preview.batch)
                        assert_identical(res["req_batches"], expected_seq_req_batches)
                        assert res["artifact_fp"] == artifact.fitted_state.fingerprint

                    # Direct Runtime.attach + Runtime.adopt + close lifecycle.
                    attached_rt = Runtime.attach(runtime.handle())
                    try:
                        adopted_direct = attached_rt.adopt(runtime.share(seq_task))
                        assert dict(adopted_direct.fingerprints) == dict(seq_task.fingerprints)
                        assert_identical(
                            list(
                                adopted_direct.request_batches(sample_requests, batch_size=2, seed=7)
                            ),
                            expected_seq_req_batches,
                        )
                        adopted_direct.close()
                        adopted_direct.close()  # idempotent
                    finally:
                        attached_rt.shutdown()

                    seq_inf_task = seq_plan.materialize(
                        workload.anchors(),
                        fitted=seq_task.to_artifact().fitted_state,
                        inference=True,
                    )
                    assert_identical(
                        list(seq_inf_task.request_batches(sample_requests, batch_size=2, seed=7)),
                        expected_seq_inf_req_batches,
                    )

                task.close()
                task.close()  # idempotent
            plan.close()  # idempotent
            assert runtime.feeder_health()[0]["open_plans"] == 0

            # prepare(..., inference=True) from loaded Artifact.contract on SSD-less trainer.
            with prepare(loaded.contract, None, engine, inference=True) as inf_plan:
                assert inf_plan.inference
                inf_task = inf_plan.materialize(workload.anchors(), fitted=loaded.fitted_state)
                actual_inf = list(
                    inf_task.batches(split="train", **PASSES["gnn"], output_format="model")
                )  # type: ignore[arg-type]
                assert all(batch.targets == {} for batch in actual_inf)
                assert_identical(actual_inf, expected_inf_batches)
            assert runtime.feeder_health()[0]["open_plans"] == 0
            assert not missing_index.exists()
            assert not trainer_empty.exists()
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_ssd_less_missing_build_without_store_reports_clear_error(
    workload: Workload, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F6 guard: requesting a build ID absent from a store-less feeder reports a clear
    missing-build error rather than a misleading cross-root error."""
    feeder_scratch = tmp_path / "empty-feeder-no-store"
    feeder_scratch.mkdir()
    report = tmp_path / "empty-feeder-ready.json"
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

        trainer_empty = tmp_path / "trainer-empty"
        monkeypatch.setattr(kumo.settings, "_configured", trainer_empty)
        missing = tmp_path / "absent-nvme" / "indexes" / "nonexistent-build-id-123"
        with Runtime(cluster=Cluster.endpoints([control_url]), producers_per_feeder=1, channels=["tcp"]):
            engine = DiskGraphEngine.from_snapshot(
                SimpleNamespace(index_path=str(missing), id=None), num_threads=2
            )
            issues = check(_unresolved_gnn_contract(), None, engine)  # type: ignore[arg-type]
            assert any("no artifact store configured" in issue.message for issue in issues)
            with pytest.raises(ValueError, match="no artifact store configured"):
                prepare(_unresolved_gnn_contract(), None, engine)  # type: ignore[arg-type]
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

    # Non-KPB1 frames (including legacy torch.save ZIP/pickle blobs) are rejected cleanly.
    import io

    legacy_buf = io.BytesIO()
    torch.save(batch, legacy_buf)
    with pytest.raises(ValueError, match="invalid KPB1"):
        wire.decode_batch(legacy_buf.getvalue(), pin_memory=False)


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
