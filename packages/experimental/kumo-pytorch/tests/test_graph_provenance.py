# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph provenance names each node's source row and how sampling reached it."""

from dataclasses import replace

import pyarrow as pa
import pytest

from kumo.pytorch import api
from tests.test_sampled_graph_topology import sampled_plan as sampled_plan

pytest.importorskip("diskgraph")


def _edges(graph):
    """Every edge as ``(hop, source table, source, destination table, destination, step)``."""
    result = []
    for key, edge in graph["edges"].items():
        counts = graph["num_sampled_edges"][key]
        hops = [hop + 1 for hop, count in enumerate(counts) for _ in range(count)]
        for (source, destination), hop in zip(edge["index"].T.tolist(), hops, strict=True):
            step = {"relation": edge["relation"], "direction": edge["direction"]}
            result.append(
                (hop, edge["source_type"], source, edge["destination_type"], destination, step)
            )
    return result


@pytest.mark.parametrize("output_format", ["model", "inspectable"])
def test_sampled_nodes_name_their_key_hop_and_discovering_edge(sampled_plan, output_format):
    plan, anchors = sampled_plan
    with plan.materialize(anchors, fit_split="train") as task:
        batch = next(task.batches(split="train", output_format=output_format, provenance=True))
    graph = batch.inputs["graph"]
    nodes = batch.metadata["provenance"].nodes["graph"]
    assert set(nodes) == set(graph["nodes"])
    edges = _edges(graph)
    rows = {table: table_rows.to_pylist() for table, table_rows in nodes.items()}
    for table, table_rows in nodes.items():
        assert table_rows.column_names == ["sample", "key", "hop", "path"]
        assert table_rows.schema.field("key").type == pa.int64()
        assert table_rows["key"].to_pylist() == graph["nodes"][table]["ids"].tolist()
        assert table_rows["sample"].to_pylist() == graph["nodes"][table]["batch"].tolist()
        for index, row in enumerate(rows[table]):
            if row["hop"] == 0:
                assert row["path"] == []
                continue
            # The first edge that reaches the node in its hop gives its path.
            hop, parent_table, parent, _, _, step = next(
                edge for edge in edges if edge[0] == row["hop"] and edge[3:5] == (table, index)
            )
            parent_row = rows[parent_table][parent]
            assert parent_row["hop"] == hop - 1 and parent_row["sample"] == row["sample"]
            assert row["path"] == [*parent_row["path"], step]
    seeds = nodes["people"].filter(pa.compute.equal(nodes["people"]["hop"], 0))
    assert seeds["key"].to_pylist() == batch.metadata["entity_ids"].tolist()


def test_discovery_hops_survive_a_cycle(tmp_path):
    from tests import test_sampled_graph_topology as topology

    captured = {}
    original = api.Task.batches

    def traced(self, **options):
        batches = original(self, **{**options, "provenance": True})
        for batch in batches:
            captured["batch"] = batch
            yield batch

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(api.Task, "batches", traced)
        topology.test_sampled_hops_preserve_discovery_in_a_cycle(tmp_path)
    people = captured["batch"].metadata["provenance"].nodes["graph"]["people"].to_pylist()
    assert [row["key"] for row in people] == [1, 2, 3, 4]
    assert [row["hop"] for row in people] == [0, 1, 2, 3]
    # D is three manager hops from A, though a reverse edge would make it one.
    assert [step["relation"] for step in people[3]["path"]] == ["manager"] * 3


def test_relations_topology_names_keys_without_discovery(sampled_plan):
    plan, anchors = sampled_plan
    contract = plan.contract
    graph = contract.batch.inputs["graph"]
    relations = replace(
        contract,
        batch=replace(
            contract.batch,
            inputs={
                "graph": replace(
                    graph, representation=replace(graph.representation, topology="relations")
                )
            },
        ),
    )
    dataset = plan.dataset
    with api.prepare(relations, dataset, api.DiskGraphEngine(num_threads=2)) as other:
        with other.materialize(anchors, fit_split="train") as task:
            batch = next(task.batches(split="train", provenance=True))
    nodes = batch.metadata["provenance"].nodes["graph"]
    for table, rows in nodes.items():
        assert rows["key"].to_pylist() == batch.inputs["graph"]["nodes"][table]["ids"].tolist()
        assert rows["hop"].null_count == len(rows)
