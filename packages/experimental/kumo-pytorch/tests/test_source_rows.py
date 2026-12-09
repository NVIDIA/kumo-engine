# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``Task.source_rows`` returns the stored rows a sample's provenance names."""

from __future__ import annotations

import pyarrow.compute as pc
import pytest

from kumo.pytorch import api
from tests.test_provenance import TABLES, _binding, _contract
from tests.test_sampled_graph_topology import sampled_plan as sampled_plan


@pytest.mark.parametrize(
    "engine,output_format",
    [("in_memory", "inspectable"), ("diskgraph", "inspectable"), ("diskgraph", "model")],
)
def test_source_rows_are_the_stored_rows_provenance_names(tmp_path, engine, output_format):
    dataset, anchors, bound = _binding(engine, tmp_path)
    with api.prepare(_contract(), dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (batch,) = task.batches(output_format=output_format, provenance=True)
            for sample in range(batch.batch_size):
                rows = task.source_rows(batch, sample=sample)
                named = {}
                for events in batch.metadata["provenance"].events.values():
                    events = events.filter(pc.equal(events["sample"], sample))
                    for table, key in zip(events["table"].to_pylist(), events["key"].to_pylist()):
                        named.setdefault(table, set()).add(str(key))
                assert {
                    table: {str(key) for key in got["id"].to_pylist()}
                    for table, got in rows.items()
                } == named
                for table, got in rows.items():
                    assert got.schema == TABLES[table].schema
                    stored = TABLES[table].filter(pc.is_in(TABLES[table]["id"], got["id"]))
                    assert got.sort_by("id").equals(stored.sort_by("id"))


def test_source_rows_cover_graph_nodes(sampled_plan):
    plan, anchors = sampled_plan
    with plan.materialize(anchors, fit_split="train") as task:
        batch = next(task.batches(split="train", output_format="model", provenance=True))
        rows = task.source_rows(batch, sample=0)
    nodes = batch.metadata["provenance"].nodes["graph"]
    for table, got in rows.items():
        expected = nodes[table].filter(pc.equal(nodes[table]["sample"], 0))["key"]
        assert got["id"].to_pylist() == list(dict.fromkeys(expected.to_pylist()))


def test_source_rows_require_provenance(tmp_path):
    dataset, anchors, bound = _binding("in_memory", tmp_path)
    with api.prepare(_contract(), dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (batch,) = task.batches()
            with pytest.raises(ValueError, match="provenance=True"):
                task.source_rows(batch, sample=0)
            (batch,) = task.batches(provenance=True)
            with pytest.raises(ValueError, match="outside a batch of 2"):
                task.source_rows(batch, sample=2)
