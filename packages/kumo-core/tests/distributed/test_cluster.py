# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Node placement and lifecycle using a mocked, caller-owned Ray runtime."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kumo_core.distributed import ComputeClusterConfig, WorkerPool


def _cluster(config: ComputeClusterConfig) -> WorkerPool:
    return WorkerPool(config, worker_type=object)


@pytest.mark.parametrize(
    "options",
    [
        {"num_workers": 0},
        {"num_workers": True},
        {"cpus_per_worker": 0},
        {"cpus_per_worker": float("nan")},
        {"cpus_per_worker": float("inf")},
        {"resources": {"disk": -1}},
        {"resources": {"CPU": 1}},
        {"resources": {"": 1}},
        {"worker_root": "relative"},
    ],
)
def test_invalid_placement_fails_before_ray(options: dict) -> None:
    """Invalid resource budgets never submit actors or allocate local directories."""
    with pytest.raises(ValueError):
        ComputeClusterConfig(**options)


@pytest.mark.parametrize(
    "workers,cpus,expected",
    [
        (None, None, [("a" * 56, 4), ("b" * 56, 8)]),
        (None, 2, [("a" * 56, 2), ("b" * 56, 2)]),
        (None, 6, [("b" * 56, 6)]),
        (1, None, [("a" * 56, 4)]),
        (2, None, [("a" * 56, 4), ("b" * 56, 8)]),
    ],
)
def test_cluster_owns_only_remote_actors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workers: int | None,
    cpus: float | None,
    expected: list[tuple[str, float]],
) -> None:
    """Placement excludes the trainer and closing preserves the Ray runtime."""
    ray = pytest.importorskip("ray")

    actors = [Mock() for _ in expected]
    actor_type = Mock()
    actor_type.options.return_value = actor_type
    actor_type.remote.side_effect = actors
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_node_id=lambda: "driver"),
    )
    monkeypatch.setattr(
        ray,
        "nodes",
        lambda: (
            [
                {
                    "Alive": True,
                    "NodeID": name,
                    "Resources": {"CPU": capacity, "disk": 1},
                }
                for name, capacity in (
                    ("driver", 16),
                    ("empty", 0),
                    ("a" * 56, 4),
                    ("b" * 56, 8),
                )
            ]
            + [
                {
                    "Alive": False,
                    "NodeID": "dead",
                    "Resources": {"CPU": 8, "disk": 1},
                },
                {"Alive": True, "NodeID": "no-disk", "Resources": {"CPU": 8}},
            ]
        ),
    )
    monkeypatch.setattr(ray, "remote", Mock(return_value=actor_type))
    monkeypatch.setattr(
        ray, "get", Mock(return_value=[("node", "root")] * len(expected))
    )
    kill, shutdown = Mock(), Mock()
    monkeypatch.setattr(ray, "kill", kill)
    monkeypatch.setattr(ray, "shutdown", shutdown)
    cluster = _cluster(
        ComputeClusterConfig(
            resources={"disk": 1},
            **({"num_workers": workers} if workers is not None else {}),
            **({"cpus_per_worker": cpus} if cpus is not None else {}),
        ),
    )
    cluster.start()
    try:
        assert cluster._active
        assert [(worker.node_id, worker.cpus) for worker in cluster.workers] == expected
        assert [worker.actor for worker in cluster.workers] == actors
        assert all(
            worker.root == cluster.config.worker_root for worker in cluster.workers
        )
        placements = [
            (
                call.kwargs["scheduling_strategy"].node_id,
                call.kwargs["num_cpus"],
            )
            for call in actor_type.options.call_args_list
        ]
        assert placements == expected
        assert all(len(call.args) == 1 for call in actor_type.remote.call_args_list)
    finally:
        cluster.close()
    assert not cluster._active and not cluster.actors
    assert kill.call_count == len(expected)
    shutdown.assert_not_called()


@pytest.mark.parametrize("workers,available", [(None, 0), (1, 0), (3, 2)])
def test_cluster_requires_enough_eligible_nodes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, workers: int | None, available: int
) -> None:
    """An empty default selection or unmet explicit count fails before actors start."""
    ray = pytest.importorskip("ray")

    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_node_id=lambda: "driver"),
    )
    monkeypatch.setattr(
        ray,
        "nodes",
        lambda: [
            {"Alive": True, "NodeID": name, "Resources": {"CPU": 4}}
            for name in ["driver", *[str(index) for index in range(available)]]
        ],
    )
    start = Mock()
    monkeypatch.setattr(ray, "remote", start)

    cluster = _cluster(ComputeClusterConfig(num_workers=workers))
    with pytest.raises(RuntimeError, match="Not enough distinct remote"):
        cluster.start()

    start.assert_not_called()


def test_uninitialized_runtime_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cluster creation never initializes Ray implicitly."""
    ray = pytest.importorskip("ray")

    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    initialize = Mock()
    monkeypatch.setattr(ray, "init", initialize)
    cluster = _cluster(ComputeClusterConfig())
    with pytest.raises(RuntimeError, match="Initialize Ray"):
        cluster.start()
    with pytest.raises(RuntimeError, match="inactive"):
        cluster.require_active()
    assert not cluster.workers
    initialize.assert_not_called()


@pytest.mark.parametrize("failure", ["creation", "readiness"])
def test_startup_failure_releases_only_owned_actors(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Failed placement releases partial ownership without shutting down Ray."""
    ray = pytest.importorskip("ray")

    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_node_id=lambda: "driver"),
    )
    monkeypatch.setattr(
        ray,
        "nodes",
        lambda: [
            {"Alive": True, "NodeID": node, "Resources": {"CPU": 2}}
            for node in ("a" * 56, "b" * 56)
        ],
    )
    actor = Mock()
    actor_type = Mock()
    actor_type.options.return_value = actor_type
    actor_type.remote.side_effect = (
        [actor, RuntimeError("creation failed")]
        if failure == "creation"
        else [actor, actor]
    )
    monkeypatch.setattr(ray, "remote", Mock(return_value=actor_type))
    monkeypatch.setattr(ray, "get", Mock(side_effect=RuntimeError("readiness failed")))
    kill, shutdown = Mock(), Mock()
    monkeypatch.setattr(ray, "kill", kill)
    monkeypatch.setattr(ray, "shutdown", shutdown)
    cluster = _cluster(ComputeClusterConfig())
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        cluster.start()
    assert not cluster.workers
    with pytest.raises(RuntimeError, match="inactive"):
        cluster.require_active()
    assert kill.call_count == (1 if failure == "creation" else 2)
    cluster.close()
    assert kill.call_count == (1 if failure == "creation" else 2)
    shutdown.assert_not_called()


def test_core_import_does_not_require_engine_or_ray() -> None:
    """Importing distributed infrastructure does not load either optional runtime."""
    import subprocess
    import sys
    import textwrap

    program = textwrap.dedent("""
        import importlib.abc
        import sys

        class BlockRuntime(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "ray" or fullname.startswith("kumo.engine"):
                    raise ModuleNotFoundError(fullname)

        sys.meta_path.insert(0, BlockRuntime())
        from kumo_core.distributed import ComputeClusterConfig, WorkerPool
        cluster = WorkerPool(ComputeClusterConfig(), worker_type=object)
        assert cluster.workers == ()
        assert "ray" not in sys.modules
        assert "kumo.engine" not in sys.modules
    """)
    subprocess.run([sys.executable, "-c", program], check=True, capture_output=True)
