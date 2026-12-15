# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise projection, publication and reuse independently of any model frontend."""

import json
from pathlib import Path

import diskgraph
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from diskgraph.task_index import FittedColumn, TaskIndexSpec


def test_projected_index(orders_graph, tmp_path):
    base = Path(orders_graph)
    sampler = diskgraph.SamplerEngine(str(base), num_threads=2)
    meta = json.loads((base / "index_metadata.json").read_text())
    relations = {
        r["name"]
        for r in meta["edge_relations"]
        if "merchants" not in {r["src_type"], r["dst_type"]}
    }

    def spec(identity, encode):
        return TaskIndexSpec(
            {
                "users": {"user_id": None, "age": FittedColumn(identity, encode)},
                "orders_parquet": {"order_id": None, "timestamp": None},
            },
            relations,
            {("orders_parquet", "user_id", "users")},
            "users",
            {},
            {},
        )

    def fail(_):
        raise ValueError("encoding failed")

    with pytest.raises(diskgraph.DiskgraphConfigError, match="encoding failed"):
        spec("age", fail).materialize(base, tmp_path, sampler)
    assert not list((tmp_path / "task_indexes").iterdir())

    def encode(ages):
        return pc.cast(pc.add(ages, 1), pa.int32())

    first = spec("age", encode).materialize(base, tmp_path, sampler)
    assert not first["reused"]
    view = Path(first["index_path"])
    assert not (view / "nodes" / "merchants").exists()
    graph = diskgraph.SamplerEngine(str(view), num_threads=2)
    keys = pa.array(["u3", "u1", "u2"])
    ids = sampler.lookup_node_ids("users", keys)
    assert graph.lookup_node_ids("users", keys) == ids

    def ages(source):
        request = {"node_type": "users", "node_ids": ids, "feature_names": ["age"]}
        return [
            value
            for part in source.fetch_features([request])
            if part["type"] == "feature"
            for value in part["batch"]["age"].to_pylist()
        ]

    assert ages(graph) == [36, 26, 31]
    assert ages(sampler) == [35, 25, 30]
    again = spec("age", fail).materialize(base, tmp_path, sampler)
    assert again == {**first, "reused": True}
    other = spec("new mapping", encode).materialize(base, tmp_path, sampler)
    assert other["build_id"] != first["build_id"]
    assert other["index_path"] != first["index_path"]
    (view / "fitted.json").write_text(
        json.dumps({"fingerprint": "wrong", "build_id": first["build_id"]})
    )
    with pytest.raises(ValueError, match="incompatible"):
        spec("age", fail).materialize(base, tmp_path, sampler)
