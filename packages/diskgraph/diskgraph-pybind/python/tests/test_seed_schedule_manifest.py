# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Metadata-only scheduling agrees with sampling through the local graph reader."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from diskgraph import RuntimeIndex, SamplingOptions
from diskgraph.sampling_options import WeightedSeedSampling
from diskgraph.seed_schedule import make_seed_schedule
from test_runtime_batch_iterator_e2e import (
    _sampling_plan,
    seed_table_fixture,  # noqa: F401 -- native ingest fixture
)


@pytest.mark.parametrize("mode", ["flat", "selected", "weighted", "rhs"])
@pytest.mark.parametrize("worker_id", [0, 1])
def test_metadata_schedule_matches_local(
    seed_table_fixture: dict[str, object],  # noqa: F811 -- native ingest fixture
    mode: str,
    worker_id: int,
    tmp_path: Path,
) -> None:
    """Shards and epochs use the local runtime's exact seed order in each mode."""
    manifest = json.loads(Path(str(seed_table_fixture["manifest_path"])).read_text())
    options = SamplingOptions(
        stage="train",
        batch_size=2,
        num_workers=2,
        worker_id=worker_id,
        epoch=3,
        rnd_seed=17,
        shuffle=True,
        sampling_plan=_sampling_plan(),
        entity_node_type="users",
    )
    if mode == "selected":
        options = replace(
            options, shuffle=False, selected_stage_node_ids=[4, 1, 4, 0, 5]
        )
    elif mode == "rhs":
        options = replace(options, rhs_seed_node_type="users", rhs_seed_time=1000)
    elif mode == "weighted":
        stage = manifest["stages"]["train"]
        false_path, true_path = tmp_path / "false.bin", tmp_path / "true.bin"
        false_path.write_bytes(
            b"".join(value.to_bytes(8, "little") for value in [0, 1])
        )
        true_path.write_bytes((2).to_bytes(8, "little"))
        stage["binary_label_index"] = {
            "false_node_ids": str(false_path),
            "false_count": 2,
            "true_node_ids": str(true_path),
            "true_count": 1,
        }
        options = replace(
            options,
            weighted_seed_sampling=WeightedSeedSampling(
                num_samples=17, false_weight=1.0, true_weight=3.0
            ),
        )
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps(manifest))
    local, local_count = RuntimeIndex(str(path), rnd_seed=17, num_threads=1).iter(
        options
    )
    schedule, count = make_seed_schedule(str(path), options)
    expected = [batch.task.tt_stage_node_ids.to_pylist() for batch in local]
    actual = list(iter(schedule.next_seed_ids, None))
    assert count == local_count
    assert actual == expected
