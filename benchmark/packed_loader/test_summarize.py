# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for benchmark summary definitions and failed-cell handling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import summarize


def test_distribution_uses_nearest_rank_p95() -> None:
    """Compute milliseconds without hiding latency outliers in the median."""
    result = summarize._distribution([1_000_000, 2_000_000, 30_000_000])
    assert result == {"mean_ms": 11.0, "median_ms": 2.0, "p95_ms": 30.0}
    assert summarize._distribution([]) == {}


def test_failed_fit_is_rejected(tmp_path: Path) -> None:
    """Do not summarize a failed run as a completed throughput measurement."""
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"stages": {"fit": {"ok": False}}}))
    with pytest.raises(ValueError, match="completed fit"):
        summarize._trial(path, 0)


@pytest.mark.parametrize("reuse_iterator", [False, True])
def test_completed_trial_excludes_loader_startup(
    tmp_path: Path, reuse_iterator: bool
) -> None:
    """Exclude the requested warmup separately for each iterator."""
    run = tmp_path / "commerce-100M-p2-r1-baseline"
    run.mkdir()
    path = run / "results.json"
    path.write_text(
        json.dumps(
            {
                "stages": {
                    "snapshot": {"index_bytes": 1024},
                    "fit": {
                        "ok": True,
                        "seconds": 30,
                        "fit_s": 20,
                        "batch_size": 256,
                        "train_its": 0.3,
                        "epochs": {
                            "0": {"train_steps": 2, "train_elapsed_s": 10},
                            "1": {"train_steps": 2, "train_elapsed_s": 5},
                        },
                    },
                }
            }
        )
    )
    profile = tmp_path / (run.name + "-profile")
    profile.mkdir()
    (profile / "environment.json").write_text("{}")
    batches: list[dict[str, int | str]] = []
    for index in (1, 1) if reuse_iterator else (1, 2):
        batches.extend(
            {"phase": "train", "iterator": index, "fetch_total_ns": duration}
            for duration in (100_000_000, 1_000_000)
        )
        batches.append({"phase": "val", "iterator": 3, "fetch_total_ns": 90_000_000})
    (profile / "batches.jsonl").write_text(
        "\n".join(json.dumps(row) for row in batches)
    )
    resources = [
        {
            "stage": "fit",
            "time_ns": value * 1000,
            "fds": 20,
            "cgroup_read_bytes": value,
            "cgroup_major_faults": 2,
            "cgroup_refault_file": 1,
        }
        for value in (1024, 2048, 3072, 4096)
    ]
    (profile / "resources.jsonl").write_text(
        "\n".join(json.dumps(row) for row in resources)
    )

    result = summarize._trial(path, 1)

    assert result["training_batches"] == 4
    assert result["steady_batches"] == 2
    assert result["fit_seconds"] == 20
    assert result["training_elapsed_seconds"] == 15
    assert result["train_iterations_per_second"] == pytest.approx(4 / 15)
    assert result["runner_mean_epoch_iterations_per_second"] == 0.3
    assert result["all_training_fetch"] == {
        "mean_ms": 50.5,
        "median_ms": 50.5,
        "p95_ms": 100.0,
    }
    assert result["startup_training_fetch"] == {
        "mean_ms": 100.0,
        "median_ms": 100.0,
        "p95_ms": 100.0,
    }
    assert result["timings"] == {
        field: (
            {"mean_ms": 1, "median_ms": 1, "p95_ms": 1}
            if field == "fetch_total_ns"
            else {}
        )
        for field in (
            "consumer_wait_ns",
            "ready_to_received_ns",
            "collate_ns",
            "pack_ns",
            "pin_ns",
            "unpack_ns",
            "fetch_total_ns",
        )
    }
    assert result["fit_resource_deltas"] == {
        "cgroup_read_bytes": 3072,
        "cgroup_major_faults": 0,
        "cgroup_refault_file": 0,
    }
    assert result["fit_late_half_deltas"] == {
        "cgroup_read_bytes": 1024,
        "cgroup_major_faults": 0,
        "cgroup_refault_file": 0,
        "elapsed_ns": 1024000,
    }
