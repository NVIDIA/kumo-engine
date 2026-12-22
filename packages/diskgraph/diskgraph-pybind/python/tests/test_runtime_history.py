# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""History and event merges accompany native runtime iteration."""

import json
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pytest
from diskgraph import (
    DiskgraphConfigError,
    RuntimeHistory,
    RuntimeHistoryAggregate,
    RuntimeHistorySequence,
    RuntimeHistoryStats,
    RuntimeHistoryTimings,
    RuntimeIndex,
    SamplerEngine,
    ingest,
)
from diskgraph.sampling_options import SamplingOptions
from diskgraph.sampling_plan import FanoutSpec, LayerSpec, SamplingPlan
from test_runtime_batch_iterator_e2e import (
    _sampling_plan,
)
from test_runtime_batch_iterator_e2e import (
    seed_table_fixture as seed_table_fixture,  # noqa: PLC0414
)
from test_stateless_sampling import _assert_equal


def _orders_history_plan(sampler: SamplerEngine) -> dict[str, object]:
    relation = next(
        relation["name"]
        for relation in json.loads(sampler.get_type_mapping())["edge_relations"]
        if relation["src_type"] == "users"
    )
    return {
        "frames": [
            {
                "name": "recent",
                "root_type": "users",
                "path": [{"relation": relation, "destination_type": "orders"}],
                "time_column": "order_time",
                "start_seconds": -2000,
                "stop_seconds": 0,
                "distinct": True,
                "columns": ["order_id"],
            }
        ],
        "sequences": [
            {
                "name": "orders",
                "frame": "recent",
                "columns": ["order_id"],
                "order": "ascending",
                "limit": 4,
            }
        ],
        "aggregates": [{"name": "count", "frame": "recent", "operation": "count"}],
    }


@pytest.mark.parametrize("fetch_during_traversal", [False, True])
def test_graph_and_history_match_across_storage_layouts(
    seed_table_fixture: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fetch_during_traversal: bool,
) -> None:
    """Compare two temporal hops, features and ordered history against fused storage."""
    manifest = json.loads(Path(seed_table_fixture["manifest_path"]).read_text())
    manifest["task"] = {"is_temporal": True}
    fanout = FanoutSpec(4, "temporal_most_recent", "uniform_fallback")
    options = SamplingOptions(
        stage="train",
        entity_node_type="users",
        batch_size=3,
        sampling_plan=SamplingPlan(
            [LayerSpec(default_fanout=fanout) for _ in range(2)]
        ),
        fused=fetch_during_traversal,
    )
    outputs = {}
    for graph_layout in ("fused", "split"):
        parent = tmp_path / graph_layout
        monkeypatch.setenv("DISKGRAPH_INDEX_LAYOUT", graph_layout)
        ingest(
            config_json=json.dumps(seed_table_fixture["parent_config"]),
            output_dir=str(parent),
            col_stats=False,
        )
        assert any(parent.rglob("features.bin")) == (graph_layout == "split")
        manifest["graph"]["index_path"] = str(parent)

        for task_layout in ("fused", "split"):
            task = tmp_path / f"{graph_layout}-{task_layout}"
            monkeypatch.setenv("DISKGRAPH_INDEX_LAYOUT", task_layout)
            ingest(
                config_json=json.dumps(seed_table_fixture["seed_config"]),
                output_dir=str(task),
                col_stats=True,
                parent_index_path=str(parent),
            )
            assert any(task.rglob("features.bin")) == (task_layout == "split")
            manifest["stages"]["train"]["index_path"] = str(task)
            path = task / "manifest.json"
            path.write_text(json.dumps(manifest))

            # Readers must infer each layout from its own files.
            monkeypatch.delenv("DISKGRAPH_INDEX_LAYOUT")
            sampler = SamplerEngine(str(parent), num_threads=2)
            index = RuntimeIndex(str(path), rnd_seed=42, num_threads=2)
            iterator, _ = index.iter(options)
            history = _orders_history_plan(sampler)
            iterator.with_history(sampler, "users", json.dumps(history), "[]")
            outputs[graph_layout, task_layout] = list(iterator)

    expected = outputs.pop(("fused", "fused"))
    assert len(expected) == 2
    for batch in expected:
        counts = batch.graphs["main"].num_sampled_edges_dict
        assert sorted(e.counts.to_pylist() for e in counts) == [[0, 6], [6, 0]]
        assert batch.raw_features["orders"].num_rows == 6
        assert batch.history is not None
        sequence = batch.history.sequences[0]
        assert sequence.offsets.to_pylist() == [0, 2, 4, 6]
        assert batch.history.aggregates[0].values.to_pylist() == [2, 2, 2]
    for batches in outputs.values():
        _assert_equal(batches, expected)


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("temporal", [False, True])
def test_runtime_history_uses_batch_anchors(
    seed_table_fixture: dict[str, str | int],
    tmp_path: Path,
    batch_size: int,
    temporal: bool,
) -> None:
    """Match each history row and merge index to its batch seed and cutoff."""
    sampler = SamplerEngine(cast(str, seed_table_fixture["parent_root"]))
    plan = _orders_history_plan(sampler)
    manifest = json.loads(
        Path(cast(str, seed_table_fixture["manifest_path"])).read_text()
    )
    manifest["task"] = {"is_temporal": temporal}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    index = RuntimeIndex(str(manifest_path), num_threads=1)
    iterator, _ = index.iter(
        SamplingOptions(
            stage="train",
            sampling_plan=_sampling_plan(),
            num_workers=1,
            worker_id=0,
            shuffle=False,
            epoch=0,
            batch_size=batch_size,
            entity_node_type="users",
        )
    )
    iterator.with_neighborhoods(
        json.dumps(
            {
                "context": {
                    "plan": {
                        "layers": [
                            {
                                "fanouts": {},
                                "default_fanout": {
                                    "fanout": 4,
                                    "mode": "uniform",
                                    "absent_key_policy": "uniform_fallback",
                                },
                            }
                        ]
                        * 2
                    },
                    "projections": {},
                },
            }
        )
    )
    iterator.with_history(
        sampler,
        "users",
        json.dumps(plan),
        json.dumps(
            [
                {
                    "name": "events",
                    "sequences": ["orders"],
                    "ascending": [True],
                    "maximum": 1,
                    "keep_last": True,
                    "descending": False,
                }
            ]
        ),
    )

    user_node_ids = sampler.lookup_node_ids(
        "users",
        pa.array(range(cast(int, seed_table_fixture["n_users"])), type=pa.int64()),
    )
    user_keys = {node_id: key for key, node_id in enumerate(user_node_ids)}
    batches = list(iterator)

    assert sum(len(batch.task.seed_node_ids) for batch in batches) == 6
    for batch in batches:
        assert "context" in batch.graphs
        assert isinstance(batch.history, RuntimeHistory)
        assert isinstance(batch.history.stats, RuntimeHistoryStats)
        assert isinstance(batch.history.timings_ns, RuntimeHistoryTimings)
        aggregate = batch.history.aggregates[0]
        assert isinstance(aggregate, RuntimeHistoryAggregate)
        assert aggregate.name == "count"
        assert aggregate.values.to_pylist() == [2 if temporal else 0] * len(
            batch.task.seed_node_ids
        )
        sequence = batch.history.sequences[0]
        assert isinstance(sequence, RuntimeHistorySequence)
        seeds = batch.task.seed_node_ids.to_pylist()
        offsets, order = batch.history_merges["events"]
        if temporal:
            assert sequence.offsets.to_pylist() == list(range(0, 2 * len(seeds) + 1, 2))
            assert sequence.batch.column("order_id").to_pylist() == [
                user_keys[seed] * 4 + event for seed in seeds for event in (0, 1)
            ]
            assert offsets.to_pylist() == list(range(len(seeds) + 1))
            assert order.to_pylist() == list(range(1, 2 * len(seeds), 2))
        else:
            assert sequence.offsets.to_pylist() == [0] * (len(seeds) + 1)
            assert offsets.to_pylist() == [0] * (len(seeds) + 1)
            assert order.to_pylist() == []


def test_runtime_history_rejects_invalid_merge_configuration(
    seed_table_fixture: dict[str, str | int],
) -> None:
    """Reject unknown sequence names and mismatched sort orders at setup."""
    sampler = SamplerEngine(cast(str, seed_table_fixture["parent_root"]))
    index = RuntimeIndex(cast(str, seed_table_fixture["manifest_path"]))
    iterator, _ = index.iter(
        SamplingOptions(
            stage="train",
            sampling_plan=_sampling_plan(),
            num_workers=1,
            worker_id=0,
            shuffle=False,
            epoch=0,
            batch_size=3,
            entity_node_type="users",
        )
    )
    plan = json.dumps({"frames": [], "sequences": [], "aggregates": []})
    for ascending, message in [([], "counts differ"), ([True], "missing")]:
        with pytest.raises(DiskgraphConfigError, match=message):
            iterator.with_history(
                sampler,
                "users",
                plan,
                json.dumps(
                    [
                        {
                            "name": "events",
                            "sequences": ["missing"],
                            "ascending": ascending,
                            "maximum": 1,
                            "keep_last": True,
                            "descending": False,
                        }
                    ]
                ),
            )
