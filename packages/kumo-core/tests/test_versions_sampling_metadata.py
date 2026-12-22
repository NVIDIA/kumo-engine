# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import diskgraph
import pytest
from kumo_core.diskgraph.metadata import (
    load_diskgraph_schema,
    normalize_diskgraph_edge_type,
    read_index_metadata_dict,
)
from kumo_core.model_plan import TrainingTableGenerationPlan
from kumo_core.pquery import (
    build_native_pquery_task_plan,
    normalize_graph,
    parse_and_validate_query,
)
from kumo_core.task_dataset import DiskgraphTaskManifest
from kumo_core.train.diskgraph_nested_trainer import (
    DiskgraphNestedTrainer,
    _edge_types_from_index_metadata,
    _without_unsampled_versions,
)
from tests.test_pquery import graph_config
from torch_geometric.sampler.base import NumNeighbors

USERS_VERSIONS = [
    {"name": "users__versions", "src_type": "users__versions", "dst_type": "users"},
    {"name": "users__versions_reverse", "src_type": "users", "dst_type": "users__versions"},
]


def _index(tmp_path: Path, versions: bool) -> Path:
    meta = {
        "node_types": [
            {"name": "users", "max_id": 5, "primary_key_map": {"column": "id"},
             "create_time_col": "signup"},
            {"name": "orders", "max_id": 9, "primary_key_map": {"column": "id"}},
        ],
        "edge_relations": [
            {"name": "orders_user_id_to_users_id", "src_type": "orders", "dst_type": "users"},
        ],
    }
    (tmp_path / "index_metadata.json").write_text(json.dumps(meta))
    if versions:
        (tmp_path / "versions").mkdir()
    return tmp_path


@pytest.fixture
def engine_report(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def info(path: str) -> str:
        calls.append(path)
        return json.dumps({"tables": {
            "users": {"changed_columns": ["age"], "mutable_fkeys": [],
                      "versions_relations": USERS_VERSIONS},
            "orders": {"changed_columns": [], "mutable_fkeys": ["user_id"]},
        }})

    monkeypatch.setattr(diskgraph, "versioned_tables_info", info)
    return calls


def test_index_metadata_adds_engine_reported_versions_type(
    tmp_path: Path, engine_report: list[str]
) -> None:
    meta = read_index_metadata_dict(_index(tmp_path, versions=True))
    assert engine_report == [str(tmp_path)]
    names = [node["name"] for node in meta["node_types"]]
    assert names == ["users", "orders", "users__versions"]
    versions = meta["node_types"][-1]
    assert versions == {
        "name": "users__versions",
        "max_id": 5,
        "create_time_col": "changed_at",
        "versions_of": "users",
        "changed_columns": ["age"],
    }
    assert meta["edge_relations"][1:] == USERS_VERSIONS


def test_index_metadata_without_versions_is_unchanged(
    tmp_path: Path, engine_report: list[str]
) -> None:
    meta = read_index_metadata_dict(_index(tmp_path, versions=False))
    assert engine_report == []
    assert [node["name"] for node in meta["node_types"]] == ["users", "orders"]
    assert len(meta["edge_relations"]) == 1


def test_versions_edges_normalize_to_versions_and_rev_versions(
    tmp_path: Path, engine_report: list[str]
) -> None:
    schema = load_diskgraph_schema(str(_index(tmp_path, versions=True)))
    assert schema.table_names == ["orders", "users", "users__versions"]
    assert schema.num_nodes_dict["users__versions"] == 6
    assert ("users__versions", "versions", "users") in schema.edge_types
    assert ("users", "rev_versions", "users__versions") in schema.edge_types
    assert schema.get_foreign_keys("users__versions") == []
    for relation in USERS_VERSIONS:
        raw = (relation["src_type"], relation["name"], relation["dst_type"])
        assert schema.edge_type_remap[raw] == normalize_diskgraph_edge_type(*raw)


def test_task_dataset_versions_type_carries_only_changed_columns(
    tmp_path: Path, engine_report: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "index").mkdir()
    index = _index(tmp_path / "index", versions=True)
    monkeypatch.setattr(
        "kumo_core.pquery.read_col_stats",
        lambda _index, table, _kind: ({
            "users": '{"age__MEAN": 42, "label__CATEGORY_COUNTS": []}',
            "products": '{"price__MEAN": 10}',
            "orders": '{"placeholder": 0}',
        }[table]),
    )
    graph = normalize_graph(graph_config())
    query = parse_and_validate_query(
        "PREDICT LIST_DISTINCT(orders.product_id) RANK TOP 3 FOR EACH users.id", graph)
    plan = build_native_pquery_task_plan(
        query=query,
        graph=graph,
        training_table_generation_plan=TrainingTableGenerationPlan(),
        run_id="versions-1",
        graph_index_path=str(index),
        scratch_dir=str(tmp_path / "scratch"),
        artifact_dir=str(tmp_path / "artifacts"),
    )
    task = plan.task_dataset
    nodes = task.feature_schema["node_types"]
    base = nodes["users"]
    assert base["feature_columns"] == ["label", "age"]
    assert nodes["users__versions"] == {
        **base,
        "feature_columns": ["age"],
        "column_specs": [spec for spec in base["column_specs"] if spec["column_name"] == "age"],
        "mapper_key": "users__versions",
        "time_column": "changed_at",
    }
    assert task.graph_node_types[-1] == "users__versions"
    assert ("users__versions", "versions", "users") in task.graph_edge_types


def _versions_plan(index: Path, values: dict):
    trainer = DiskgraphNestedTrainer.__new__(DiskgraphNestedTrainer)
    trainer.sampler_kwargs = SimpleNamespace(
        num_neighbors=NumNeighbors(values, default=[2]),
        temporal_strategy="last",
    )
    manifest = SimpleNamespace(graph_runtime_metadata={"graph_index_path": str(index)})
    return trainer._build_ttng_sampling_plan(manifest)


def test_versions_fanout_samples_the_reverse_relation(
    tmp_path: Path, engine_report: list[str]
) -> None:
    index = _index(tmp_path, versions=True)
    plan = _versions_plan(index, {("users__versions", "versions", "users"): [3]})
    fanouts = plan.layers[0].fanouts
    assert fanouts["users__versions_reverse"].fanout == 3
    assert "users__versions" not in fanouts


def test_versions_fanout_refused_without_versions(
    tmp_path: Path, engine_report: list[str]
) -> None:
    index = _index(tmp_path, versions=False)
    with pytest.raises(ValueError, match="no versions sidecar"):
        _versions_plan(index, {("users__versions", "versions", "users"): [3]})
    plan = _versions_plan(index, {("users__versions", "versions", "users"): [0]})
    assert plan.layers[0].fanouts == {}


def test_plan_graph_lists_versions_table_for_the_hop_key(
    tmp_path: Path, engine_report: list[str]
) -> None:
    from kumo_core.pquery import PlanGraphKey, to_plan_graph

    graph = normalize_graph(graph_config())
    assert "users__versions" not in to_plan_graph(graph)
    versions = to_plan_graph(graph, graph_index_path=str(_index(tmp_path, versions=True)))
    table = versions["users__versions"]
    assert table.fkeys == (PlanGraphKey("versions", "users", "id"),)
    assert [col.name for col in table.cols] == ["age", "changed_at"]
    (tmp_path / "plain").mkdir()
    plain = _index(tmp_path / "plain", versions=False)
    assert "users__versions" not in to_plan_graph(graph, graph_index_path=str(plain))


def _model_manifest() -> DiskgraphTaskManifest:
    return DiskgraphTaskManifest(
        manifest_path="",
        runtime_manifest_path="",
        manifest={},
        metadata={},
        feature_schema={"node_types": {"users": {}, "orders": {}, "users__versions": {}},
                        "target_encoder_input": None},
        graph_runtime_metadata={
            "graph_index_path": "unused",
            "node_types": ["users", "orders", "users__versions"],
            "edge_types": [
                {"src": "orders", "rel": "user_id", "dst": "users"},
                {"src": "users__versions", "rel": "versions", "dst": "users"},
            ],
        },
    )


@pytest.mark.parametrize("values", [
    [8, 8],
    {("users__versions", "versions", "users"): [0, 0]},
])
def test_model_leaves_out_versions_type_that_no_hop_samples(values) -> None:
    default = None if isinstance(values, list) else [8, 8]
    manifest = _without_unsampled_versions(_model_manifest(), NumNeighbors(values, default=default))
    assert list(manifest.feature_schema["node_types"]) == ["users", "orders"]
    assert manifest.graph_runtime_metadata["node_types"] == ["users", "orders"]
    assert manifest.graph_runtime_metadata["edge_types"] == [
        {"src": "orders", "rel": "user_id", "dst": "users"},
    ]


@pytest.mark.parametrize("edge_type", [
    ("users__versions", "versions", "users"),
    ("users", "rev_versions", "users__versions"),
])
def test_model_keeps_versions_type_that_a_hop_samples(edge_type) -> None:
    manifest = _model_manifest()
    values = {edge_type: [0, 3]}
    assert _without_unsampled_versions(manifest, NumNeighbors(values, default=[8, 8])) is manifest


def test_model_edge_types_skip_versions_relations_of_dropped_types(
    tmp_path: Path, engine_report: list[str]
) -> None:
    index = _index(tmp_path, versions=True)
    meta = {"graph_index_path": str(index), "node_types": ["users", "orders"]}
    assert _edge_types_from_index_metadata(meta) == [("orders", "user_id", "users")]
    meta["node_types"].append("users__versions")
    assert _edge_types_from_index_metadata(meta)[1:] == [
        ("users__versions", "versions", "users"),
        ("users", "rev_versions", "users__versions"),
    ]
