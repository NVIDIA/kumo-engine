# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize completed PR600 trials without treating failed cells as results."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from itertools import groupby
from pathlib import Path


def _distribution(values: list[int]) -> dict[str, float]:
    """Return mean, median, and nearest-rank p95 durations in milliseconds."""
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "mean_ms": statistics.mean(ordered) / 1e6,
        "median_ms": statistics.median(ordered) / 1e6,
        "p95_ms": ordered[(len(ordered) * 95 + 99) // 100 - 1] / 1e6,
    }


def _trial(path: Path, warmup: int) -> dict[str, object]:
    """Require successful fit and summarize its raw timing/resource records."""
    run = json.loads(path.read_text())
    fit = run["stages"].get("fit", {})
    profile = path.parent.with_name(path.parent.name + "-profile")
    if run.get("errors") or not fit.get("ok") or fit.get("cuda_oom_halvings", 0):
        raise ValueError(f"Not a completed fit: {path}")
    if not (profile / "batches.jsonl").is_file():
        raise ValueError(f"Missing batch profile: {profile}")
    rows = [
        json.loads(line)
        for line in (profile / "batches.jsonl").read_text().splitlines()
    ]
    train = [row for row in rows if row.get("phase") == "train"]
    if not train:
        raise ValueError(f"No training batches: {profile}")
    train_groups = [
        list(group)
        for (phase, _), group in groupby(
            rows, key=lambda row: (row.get("phase"), row["iterator"])
        )
        if phase == "train"
    ]
    steady = [row for group in train_groups for row in group[warmup:]]
    if not steady:
        raise ValueError(f"Insufficient batches after warmup: {path}")
    resources = [
        json.loads(line)
        for line in (profile / "resources.jsonl").read_text().splitlines()
    ]
    fit_resources = [row for row in resources if row["stage"] == "fit"]
    if len(fit_resources) < 2:
        raise ValueError(f"Insufficient fit resource samples: {path}")
    timings = {
        field: _distribution([row[field] for row in steady if field in row])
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
    peaks = {
        field: max(row.get(field, 0) for row in fit_resources)
        for field in (
            "fds",
            "main_fds",
            "rss_bytes",
            "pss_bytes",
            "cgroup_memory_bytes",
            "cgroup_memory_peak_bytes",
            "cgroup_file_bytes",
            "cgroup_anon_bytes",
        )
    }
    counters = {
        field: fit_resources[-1][field] - fit_resources[0][field]
        for field in ("cgroup_read_bytes", "cgroup_major_faults", "cgroup_refault_file")
    }
    late_resources = fit_resources[len(fit_resources) // 2 :]
    late_counters = {
        field: late_resources[-1][field] - late_resources[0][field]
        for field in counters
    }
    late_counters["elapsed_ns"] = (
        late_resources[-1]["time_ns"] - late_resources[0]["time_ns"]
    )
    epochs = fit.get("epochs", {})
    train_seconds = sum(epoch.get("train_elapsed_s", 0) for epoch in epochs.values())
    train_steps = sum(epoch.get("train_steps", 0) for epoch in epochs.values())
    train_rate = (
        train_steps / train_seconds
        if epochs
        and all(epoch.get("train_elapsed_s", 0) > 0 for epoch in epochs.values())
        else None
    )
    return {
        "trial": path.parent.name,
        "fit_seconds": fit.get("fit_s", fit["seconds"]),
        "train_iterations_per_second": train_rate,
        "runner_mean_epoch_iterations_per_second": fit.get("train_its"),
        "training_elapsed_seconds": train_seconds,
        "epochs": epochs,
        "batch_size": fit.get("batch_size"),
        "metrics": fit.get("metrics"),
        "training_batches": len(train),
        "sampled_nodes": sum(row.get("sampled_nodes", 0) for row in train),
        "sampled_edges": sum(row.get("sampled_edges", 0) for row in train),
        "seed_signature": hashlib.sha256(
            "".join(row.get("seed_signature", "") for row in train).encode()
        ).hexdigest(),
        "steady_batches": len(steady),
        "index_bytes": run["stages"]["snapshot"]["index_bytes"],
        "timings": timings,
        "all_training_fetch": _distribution([row["fetch_total_ns"] for row in train]),
        "startup_training_fetch": _distribution(
            [row["fetch_total_ns"] for group in train_groups for row in group[:warmup]]
        ),
        "fit_resource_peaks": peaks,
        "fit_resource_deltas": counters,
        "fit_late_half_deltas": late_counters,
        "environment": json.loads((profile / "environment.json").read_text()),
        "cuda": (
            json.loads((profile / "cuda.json").read_text())
            if (profile / "cuda.json").exists()
            else None
        ),
    }


def main() -> None:
    """Write completed trial summaries and an explicit list of invalid cells.

    Raises:
        SystemExit: If any discovered measured trial is incomplete or invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("warmup must be nonnegative")
    complete = (args.root / "matrix.status").is_file()
    if not complete and not args.allow_partial:
        raise SystemExit("Matrix is incomplete; use --allow-partial for progress only")
    trials: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    for exit_path in sorted(args.root.glob("*.exit")):
        path = exit_path.with_suffix("") / "results.json"
        if exit_path.read_text().strip() != "0" or not path.exists():
            errors.append({"path": str(exit_path), "error": "Failed or missing result"})
    for path in sorted(args.root.glob("*-r*-*/results.json")):
        try:
            trials.append(_trial(path, args.warmup))
        except (ValueError, KeyError, FileNotFoundError) as error:
            errors.append({"path": str(path), "error": str(error)})
    args.output.write_text(
        json.dumps({"complete": complete, "trials": trials, "errors": errors}, indent=2)
    )
    if errors or not trials:
        raise SystemExit("No valid trials or some trials failed; inspect the output")


if __name__ == "__main__":
    main()
