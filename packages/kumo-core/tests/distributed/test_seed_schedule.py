# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Metadata-only seed scheduling without opening trainer-side graph readers."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypedDict
from unittest.mock import Mock

import pytest
from diskgraph import DiskgraphConfigError
from diskgraph.sampling_options import SamplingOptions
from diskgraph.seed_schedule import SeedSchedule, make_seed_schedule


class SeedShard(TypedDict):
    """Inclusive shard ID range in a metadata fixture."""

    min_id: int
    max_id: int


class SeedTableMetadata(TypedDict):
    """Table metadata read by the native schedule factory."""

    name: str
    shards: list[SeedShard]


class SeedIndexMetadata(TypedDict):
    """Minimal index metadata sufficient to schedule seeds."""

    node_types: list[SeedTableMetadata]


class StageMetadata(TypedDict):
    """Synthetic stage metadata whose row count can be changed by a test."""

    table_name: str
    index_path: str
    row_count: int


class ManifestMetadata(TypedDict):
    """Synthetic task manifest containing only scheduling metadata."""

    kind: str
    graph: dict[str, str]
    stages: dict[str, StageMetadata]


@dataclass
class MetadataFixture:
    """Typed synthetic metadata and graph-reader guards used by schedule tests."""

    manifest: ManifestMetadata
    seed_index: SeedIndexMetadata
    rhs_index: SeedIndexMetadata
    manifest_path: Path
    parent: Path
    forbidden: Mock


@pytest.fixture
def metadata(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MetadataFixture:
    """Provide only task/shard metadata; fail if a graph reader is constructed."""
    import diskgraph

    parent = tmp_path / "snapshot"
    extension = parent / "train_tables/task"
    extension.mkdir(parents=True)
    manifest: ManifestMetadata = {
        "kind": "diskgraph_task_dataset",
        "graph": {"index_path": str(parent)},
        "stages": {
            "train": {
                "table_name": "seeds",
                "index_path": str(extension),
                "row_count": 5,
            }
        },
    }
    seed_index: SeedIndexMetadata = {
        "node_types": [
            {
                "name": "seeds",
                "shards": [
                    {"min_id": 10, "max_id": 12},
                    {"min_id": 20, "max_id": 21},
                ],
            }
        ],
    }
    rhs_index: SeedIndexMetadata = {
        "node_types": [
            {
                "name": "users",
                "shards": [
                    {"min_id": 5, "max_id": 6},
                    {"min_id": 8, "max_id": 9},
                ],
            }
        ],
    }
    forbidden = Mock(side_effect=AssertionError("Trainer must not open graph data"))
    monkeypatch.setattr(diskgraph, "RuntimeIndex", forbidden)
    monkeypatch.setattr(diskgraph, "SamplerEngine", forbidden)
    return MetadataFixture(
        manifest, seed_index, rhs_index, tmp_path / "runtime.json", parent, forbidden
    )


_OPTIONS = SamplingOptions(stage="train", batch_size=2, rnd_seed=42)


def _schedule(
    metadata: MetadataFixture, options: SamplingOptions
) -> tuple[SeedSchedule, int]:
    """Persist mutable fixture metadata and invoke the real native factory."""
    metadata.manifest_path.write_text(json.dumps(metadata.manifest))
    (metadata.parent / "index_metadata.json").write_text(json.dumps(metadata.rhs_index))
    (metadata.parent / "train_tables/task/index_metadata.json").write_text(
        json.dumps(metadata.seed_index)
    )
    return make_seed_schedule(str(metadata.manifest_path), options)


def test_stage_metadata_produces_canonical_ids(metadata: MetadataFixture) -> None:
    """Sparse stage ranges map to canonical ids without opening graph data."""
    schedule, count = _schedule(metadata, _OPTIONS)
    assert count == 5
    assert [schedule.next_seed_ids() for _ in range(4)] == [
        [10, 11],
        [12, 20],
        [21],
        None,
    ]
    metadata.forbidden.assert_not_called()


def test_selected_ids_keep_order_duplicates_and_sharding(
    metadata: MetadataFixture,
) -> None:
    """Logical worker sharding preserves the caller's explicit seed selection."""
    schedule, count = _schedule(
        metadata,
        replace(
            _OPTIONS,
            num_workers=2,
            worker_id=1,
            selected_stage_node_ids=[12, 20, 12, 21, 10],
        ),
    )
    assert count == 2
    assert schedule.next_seed_ids() == [20, 21]
    assert schedule.next_seed_ids() is None


def test_rhs_uses_parent_metadata_and_dense_candidate_domain(
    metadata: MetadataFixture,
) -> None:
    """RHS scheduling uses the parent table's enclosing native node-id range."""
    schedule, count = _schedule(metadata, replace(_OPTIONS, rhs_seed_node_type="users"))
    assert count == 5
    assert [schedule.next_seed_ids() for _ in range(4)] == [
        [5, 6],
        [7, 8],
        [9],
        None,
    ]


@pytest.mark.parametrize("failure", ["stage", "empty", "table", "rhs"])
def test_missing_seed_metadata_fails_before_sampling(
    metadata: MetadataFixture, failure: str
) -> None:
    """Invalid task/table metadata cannot silently select a different seed domain."""
    options = _OPTIONS
    if failure == "stage":
        options = replace(options, stage="missing")
    elif failure == "empty":
        metadata.manifest["stages"]["train"]["row_count"] = 0
    elif failure == "table":
        metadata.seed_index["node_types"] = []
    else:
        options = replace(options, rhs_seed_node_type="users")
        metadata.rhs_index["node_types"][0]["shards"] = []
    with pytest.raises(DiskgraphConfigError):
        _schedule(metadata, options)
    metadata.forbidden.assert_not_called()


def test_schedule_requires_resolved_engine_seed(metadata: MetadataFixture) -> None:
    """The metadata adapter must not guess the seed of an unopened index."""
    with pytest.raises(DiskgraphConfigError, match="resolved rnd_seed"):
        make_seed_schedule("runtime.json", SamplingOptions(stage="train", batch_size=2))
    assert not metadata.manifest_path.exists()
