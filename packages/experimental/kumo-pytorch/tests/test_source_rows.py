# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``Task.source_rows`` returns the stored rows a sample's provenance names."""

from __future__ import annotations

from dataclasses import replace

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from kumo.pytorch import api
from tests.test_provenance import ROUTES, TABLES, _binding, _contract, _keyed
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


def _rows_for_every_sample(contract, dataset, anchors, bound, output_format):
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (batch,) = task.batches(output_format=output_format, provenance=True)
            return [task.source_rows(batch, sample=sample) for sample in range(batch.batch_size)]


@pytest.mark.parametrize("engine,output_format", ROUTES)
def test_source_rows_find_uint64_keys(tmp_path, engine, output_format):
    keys = {
        "orders": pa.array([2**63 + i for i in range(8)], pa.uint64()),
        "visits": pa.array([2**64 - 3, 2**64 - 2, 2**64 - 1], pa.uint64()),
    }
    uint64 = api.DType("uint64")
    found = _rows_for_every_sample(
        *_keyed(tmp_path, engine, keys, {"orders": uint64, "visits": uint64}), output_format
    )
    # The uncapped `stream` input names every order and visit of the two users.
    for table in ("orders", "visits"):
        got = [key for rows in found for key in rows[table]["id"].to_pylist()]
        assert sorted(got) == keys[table].to_pylist()


def test_source_rows_decode_mixed_binary_keys(tmp_path):
    keys = {"orders": pa.array([f"o{i}".encode() for i in range(8)], pa.binary())}
    types = {"orders": api.DType("bytes"), "visits": api.DType("int64")}
    found = _rows_for_every_sample(*_keyed(tmp_path, "in_memory", keys, types), "inspectable")
    orders = [key for rows in found for key in rows["orders"]["id"].to_pylist()]
    assert sorted(orders) == sorted(keys["orders"].to_pylist())


@pytest.mark.parametrize("engine,shards", [("in_memory", 1), ("diskgraph", 1), ("diskgraph", 3)])
def test_keyless_lookup_omits_missing_row_ids(tmp_path, engine, shards):
    contract = _contract()
    schema = contract.schema
    keyless = tuple(
        replace(table, primary_key=None) if table.name == "orders" else table
        for table in schema.tables
    )
    contract = replace(contract, schema=replace(schema, tables=keyless))
    dataset, anchors, bound = _binding(engine, tmp_path)
    if shards > 1:
        bound = api.DiskGraphEngine(num_threads=1, num_shards=shards)
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (batch,) = task.batches(provenance=True)
            events = batch.metadata["provenance"].events["stream"]
            ids = sorted(
                {
                    key
                    for table, key in zip(events["table"].to_pylist(), events["key"].to_pylist())
                    if table == "orders"
                }
            )
            source = task._assembler._source

            def lookup(keys):
                return source.source_rows("orders", pa.array(keys, pa.int64()))

            single = {key: lookup([key]).to_pylist() for key in ids}
            # The stream reads every order, so the IDs name the 8 stored orders.
            assert sorted(row["id"] for rows in single.values() for row in rows) == sorted(
                TABLES["orders"]["id"].to_pylist()
            )
            missing = [max(ids) + 1, 2**40, -1]
            mixed = lookup([ids[0], missing[0], ids[1], missing[1], ids[0], missing[2]])
            assert mixed.to_pylist() == single[ids[0]] + single[ids[1]] + single[ids[0]]
            empty = lookup(missing)
            assert empty.num_rows == 0 and empty.schema == TABLES["orders"].schema
            # A null ID names no stored row, so it is left out like a missing one.
            nullable = lookup([ids[0], None, ids[1], ids[0]])
            assert nullable.to_pylist() == single[ids[0]] + single[ids[1]] + single[ids[0]]
            nulls = lookup([None, None])
            assert nulls.num_rows == 0 and nulls.schema == TABLES["orders"].schema
