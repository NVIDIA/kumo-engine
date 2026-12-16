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


@pytest.fixture
def projection(orders_graph, tmp_path):
    base = Path(orders_graph)
    sampler = diskgraph.SamplerEngine(str(base), num_threads=2)
    meta = json.loads((base / "index_metadata.json").read_text())
    relations = {
        r["name"]
        for r in meta["edge_relations"]
        if "merchants" not in {r["src_type"], r["dst_type"]}
    }

    def project(*, users=None, orders=None, destination=None):
        return TaskIndexSpec(
            {
                "users": {"user_id": None, **(users or {})},
                "orders_parquet": {
                    "order_id": None,
                    "timestamp": None,
                    **(orders or {}),
                },
            },
            relations,
            "users",
            {},
            {},
        ).materialize(base, destination or tmp_path / "encoded", sampler)

    return sampler, project


def test_projected_index(projection, tmp_path):
    sampler, project = projection

    def ages_index(identity, encode):
        return project(users={"age": FittedColumn(identity, encode)})

    def fail(_):
        raise ValueError("encoding failed")

    with pytest.raises(diskgraph.DiskgraphConfigError, match="encoding failed"):
        ages_index("age", fail)
    assert not list((tmp_path / "encoded").iterdir())

    def encode(ages):
        return pc.cast(pc.add(ages, 1), pa.int32())

    first = ages_index("age", encode)
    assert not first["reused"]
    view = Path(first["index_path"])
    config = json.loads((view / "diskgraph_config.json").read_text())
    assert all(not table["fkeys"] for table in config["tables"])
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
    assert view.parent == tmp_path / "encoded"
    # A hit must not invoke the encoder, even while another reader is live.
    assert ages_index("age", fail) == dict(first, reused=True)
    changed = ages_index("new mapping", encode)
    assert not changed["reused"]
    assert changed["build_id"] != first["build_id"]
    assert ages(graph) == [36, 26, 31]


@pytest.mark.parametrize("key", ["fingerprint", "build_id"])
def test_incompatible_projection_is_not_reused(projection, key):
    _, project = projection
    path = Path(project()["index_path"]) / "fitted.json"
    receipt = json.loads(path.read_text())
    receipt[key] = "wrong"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="incompatible fitted task index"):
        project()


def test_concurrent_publication_reopens_winner(projection, monkeypatch):
    _, project = projection
    rename = Path.rename
    winner = []

    def publish_other_first(staged, destination):
        with monkeypatch.context() as patch:
            patch.setattr(Path, "rename", rename)
            winner.append(project())
        return rename(staged, destination)

    monkeypatch.setattr(Path, "rename", publish_other_first)
    other = project()
    assert not winner[0]["reused"]
    assert other == dict(winner[0], reused=True)


def test_destination_must_be_outside_base(projection, orders_graph):
    _, project = projection
    with pytest.raises(ValueError, match="separate task directory"):
        project(destination=Path(orders_graph) / "encoded")


def test_reuse_refuses_redirected_graph(projection, tmp_path):
    _, project = projection
    view = Path(project()["index_path"])
    original = view.rename(tmp_path / "original")
    view.symlink_to(original, target_is_directory=True)
    with pytest.raises(ValueError, match="must not redirect"):
        project()


def test_incomplete_shard_is_not_published(projection, tmp_path, monkeypatch):
    from diskgraph import _c

    _, project = projection
    write = _c._write_task_table

    def incomplete(base, dest, name, *args):
        write(base, dest, name, *args)
        next((dest / "nodes" / name).glob("shard-*/offsets.bin")).unlink()

    monkeypatch.setattr(_c, "_write_task_table", incomplete)
    with pytest.raises(diskgraph.DiskgraphSystemError):
        project()
    assert not list((tmp_path / "encoded").iterdir())


def test_fitted_scalar_ids_use_varints(projection):
    _, project = projection

    def round_trip(values):
        expected = pa.array(values, type=pa.int32())
        column = FittedColumn(str(values), lambda _: expected)
        result = project(users={"age": column})
        view = Path(result["index_path"])
        graph = diskgraph.SamplerEngine(str(view), num_threads=2)
        request = {
            "node_type": "users",
            "node_ids": [0, 1, 2],
            "feature_names": ["age"],
        }
        batches = [
            p["batch"]
            for p in graph.fetch_features([request])
            if p["type"] == "feature"
        ]
        actual = pa.Table.from_batches(batches)["age"].combine_chunks()
        assert actual.equals(expected)
        return (view / "nodes" / "users" / "shard-00000" / "edges.bin").stat().st_size

    # Zigzag uses one byte through 63, two for 64 and five at each int32 limit.
    small = round_trip([0, 63, None])
    assert round_trip([0, 64, None]) == small + 1
    assert round_trip([-(1 << 31), (1 << 31) - 1, None]) == small + 8


@pytest.mark.parametrize("pieces,width", [(2, 2), (3500, 3), (850_000, 4)])
def test_fitted_record_width(projection, pieces, width):
    _, project = projection
    # Four columns of five-byte IDs can cross the 24-bit record limit while
    # each individual list stays within the RowPack reader's array bound.
    fields = ("amount", "channel", "user_id", "merchant_id")
    values = pa.concat_arrays(
        [
            pa.array([11], pa.int32()),
            pa.repeat(pa.scalar(1 << 29, pa.int32()), pieces),
            pa.array([22], pa.int32()),
        ]
    )
    expected = pa.ListArray.from_arrays([0, 1, pieces + 1, pieces + 2], values)
    calls = []

    def encode(raw):
        calls.append(len(raw))
        return expected

    result = project(
        orders={key: FittedColumn(key, encode, pieces=True) for key in fields}
    )
    assert calls == [3] * len(fields)
    view = Path(result["index_path"])
    for table, size in (("users", 2), ("orders_parquet", width)):
        offsets = view / "nodes" / table / "shard-00000" / "offsets.bin"
        assert offsets.read_bytes()[24:26] == bytes([size, size])

    # The middle row can widen the shard. Read both neighbors to exercise
    # the rewritten prefix and subsequent rows.
    graph = diskgraph.SamplerEngine(str(view), num_threads=2)
    request = {
        "node_type": "orders_parquet",
        "node_ids": [0, 1, 2],
        "feature_names": ["amount"],
    }
    batches = [
        p["batch"] for p in graph.fetch_features([request]) if p["type"] == "feature"
    ]
    actual = pa.Table.from_batches(batches)["amount"].combine_chunks()
    assert actual.cast(expected.type).equals(expected)


def test_oversize_fitted_list_is_not_published(projection, tmp_path):
    _, project = projection

    def encode(_):
        values = pa.repeat(pa.scalar(1, pa.int32()), 1_000_001)
        return pa.ListArray.from_arrays([0, 0, len(values), len(values)], values)

    with pytest.raises(diskgraph.DiskgraphConfigError, match="RowPack limit"):
        project(users={"age": FittedColumn("pieces", encode, pieces=True)})
    assert not list((tmp_path / "encoded").iterdir())
