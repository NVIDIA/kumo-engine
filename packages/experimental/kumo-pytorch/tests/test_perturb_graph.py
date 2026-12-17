# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``Task.perturb`` rebuilds graph neighborhoods from each variant's edited rows.

The reference for every variant is a fresh task over the stored data with the
edit applied, prepared again and given the same fitted state.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from kumo.pytorch import api
from kumo.pytorch.edits import DeleteRows, InsertRow, SetCell, ShiftTime

TS = pa.timestamp("s", tz="UTC")
UTC = dt.UTC
SCHEMA = api.DataSchema(
    tables=(
        api.TableSpec(
            "users",
            "id",
            {"id": api.DType("int64"), "age": api.DType("float64")},
            time_column=api.NON_TEMPORAL,
        ),
        api.TableSpec(
            "txns",
            "id",
            {
                "id": api.DType("int64"),
                "user": api.DType("int64"),
                "merchant": api.DType("int64"),
                "time": api.DType("timestamp", unit="s", timezone="UTC"),
                "amount": api.DType("float64"),
            },
            time_column="time",
        ),
        api.TableSpec(
            "merchants",
            "id",
            {"id": api.DType("int64"), "risk": api.DType("float64")},
            time_column=api.NON_TEMPORAL,
        ),
        api.TableSpec(
            "tags",
            None,
            {"merchant": api.DType("int64"), "label": api.DType("float64")},
            time_column=api.NON_TEMPORAL,
        ),
    ),
    relations=(
        api.RelationSpec("payer", "txns", "user", "users", "id"),
        api.RelationSpec("payee", "txns", "merchant", "merchants", "id"),
        api.RelationSpec("tagged", "tags", "merchant", "merchants", "id"),
    ),
)
MERCHANTS = range(100, 105)


def _tables(seed: int = 0) -> dict[str, pa.Table]:
    generator = random.Random(seed)
    return {
        "users": pa.table({"id": [1, 2, 3, 4], "age": [20.0, 21.0, 22.0, 23.0]}),
        "merchants": pa.table({"id": list(MERCHANTS), "risk": [0.0, 0.1, 0.2, 0.3, 0.4]}),
        "txns": pa.table(
            {
                "id": list(range(1000, 1040)),
                "user": [generator.randint(1, 4) for _ in range(40)],
                "merchant": [generator.choice(MERCHANTS) for _ in range(40)],
                "time": pa.array(generator.sample(range(1000), 40), type=TS),
                "amount": [float(generator.randint(1, 99)) for _ in range(40)],
            }
        ),
        "tags": pa.table(
            {
                "merchant": [generator.choice(MERCHANTS) for _ in range(12)],
                "label": [float(index) for index in range(12)],
            }
        ),
    }


def _neighborhood(strategy=None, tags: int = 20) -> api.NeighborhoodSpec:
    return api.NeighborhoodSpec(
        (
            api.GraphLayer((api.GraphSample("payer", 3, direction="reverse", strategy=strategy),)),
            api.GraphLayer((api.GraphSample("payee", 1),)),
            api.GraphLayer(
                (
                    api.GraphSample("payee", 2, direction="reverse", strategy=strategy),
                    api.GraphSample("tagged", tags, direction="reverse"),
                )
            ),
        )
    )


def _contract(topology="relations", neighborhood=None) -> api.DataLoaderSpec:
    fields = {
        "users": api.Fields((api.Encode("age", api.Raw()),)),
        "txns": api.Fields((api.Encode("amount", api.Raw()),)),
        "merchants": api.Fields((api.Encode("risk", api.Raw()),)),
        "tags": api.Fields((api.Encode("label", api.Raw()),)),
    }
    graph = api.Input(
        api.NeighborhoodSource("g"), api.Graph(node_fields=fields, topology=topology), None
    )
    return api.DataLoaderSpec(
        SCHEMA,
        api.SampleSpec(
            entity=api.EntitySpec("users"), neighborhoods={"g": neighborhood or _neighborhood()}
        ),
        api.BatchSpec(inputs={"graph": graph}),
    )


def _binding(engine: str, tables: dict[str, pa.Table], path: Path, user: int, at: int):
    if engine == "in_memory":
        rows = {name: api.InMemoryRows(table.to_pylist()) for name, table in tables.items()}
        anchors = api.InMemoryRows([{"id": user, "at": at}])
        return api.Dataset(rows), api.AnchorTable(anchors, "id", "at"), api.InMemoryEngine()
    pytest.importorskip("diskgraph")
    path.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, table in tables.items():
        pq.write_table(table, path / f"{name}.parquet")
        sources[name] = api.Parquet(str(path / f"{name}.parquet"))
    pq.write_table(pa.table({"id": [user], "at": pa.array([at], TS)}), path / "anchors.parquet")
    anchors = api.AnchorTable(api.Parquet(str(path / "anchors.parquet")), "id", "at")
    return api.Dataset(sources), anchors, api.DiskGraphEngine(num_threads=1)


def _tensors(value, prefix=""):
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, dict):
        for key in sorted(value):
            yield from _tensors(value[key], f"{prefix}.{key}")
    elif isinstance(value, list) and all(type(item) is int for item in value):
        yield prefix, torch.tensor(value, dtype=torch.long)


def _inputs(batch: api.Batch) -> dict[str, torch.Tensor]:
    return dict(_tensors(batch.inputs))


def _same(left: dict, right: dict) -> bool:
    return left.keys() == right.keys() and all(
        left[name].shape == right[name].shape and torch.equal(left[name], right[name])
        for name in left
    )


def _format(engine: str) -> str:
    return "model" if engine == "diskgraph" else "inspectable"


def _reference(engine, contract, tables, path, user, at, fitted=None) -> api.Batch:
    """``Task.batches`` for one anchor over ``tables``, fitted again or with ``fitted``."""
    dataset, anchors, bound = _binding(engine, tables, path, user, at)
    with api.prepare(contract, dataset, bound) as plan:
        if fitted is None:
            task = plan.materialize(anchors, fit_split=api.ALL_ANCHORS)
        else:
            task = plan.materialize(anchors, fitted=fitted, inference=True)
        with task:
            (batch,) = task.batches(batch_size=1, output_format=_format(engine))
    return batch


def _apply(tables, edits, at, *, future: bool) -> dict[str, pa.Table]:
    """The edits in plain Python, as perturb defines them.

    A shift past the as-of time drops the row. Recent sampling never reads a
    row after the as-of time, so a shift of one is a no-op unless ``future``.
    A keyless row is unlinked rather than removed, so later row IDs keep
    their positions.
    """
    cutoff = dt.datetime.fromtimestamp(at, UTC)
    rows = {name: table.to_pylist() for name, table in tables.items()}
    for position, row in enumerate(rows["tags"]):
        row["_id"] = position
    for edit in edits:
        identity = "_id" if edit.table == "tags" else "id"
        items = rows[edit.table]
        if isinstance(edit, DeleteRows) and edit.table == "tags":
            for row in items:
                if row["_id"] in edit.keys:
                    row["merchant"] = None
        elif isinstance(edit, DeleteRows):
            rows[edit.table] = [row for row in items if row[identity] not in edit.keys]
        elif isinstance(edit, SetCell):
            for row in items:
                if row[identity] == edit.key:
                    row[edit.column] = edit.value
        elif isinstance(edit, ShiftTime):
            kept = []
            for row in items:
                if row["id"] in edit.keys and (future or row["time"] <= cutoff):
                    before = row["time"] <= cutoff
                    row["time"] += dt.timedelta(seconds=edit.seconds)
                    if before and row["time"] > cutoff:
                        continue
                kept.append(row)
            rows[edit.table] = kept
        else:
            row = dict(edit.row, time=dt.datetime.fromtimestamp(edit.row["time"], UTC))
            if row["time"] <= cutoff:
                items.append(row)
    for row in rows["tags"]:
        del row["_id"]
    return {name: pa.Table.from_pylist(items, tables[name].schema) for name, items in rows.items()}


def _random_edits(generator: random.Random, tables, user: int) -> list:
    txns = tables["txns"].to_pylist()
    edits: list = []
    for _ in range(generator.randint(1, 3)):
        choice = generator.randrange(8)
        txn = generator.choice(txns)["id"]
        if choice == 0:
            edits.append(DeleteRows("txns", [txn]))
        elif choice == 1:
            edits.append(SetCell("txns", txn, "amount", float(generator.randint(0, 9))))
        elif choice == 2:
            edits.append(SetCell("txns", txn, "merchant", generator.choice(MERCHANTS)))
        elif choice == 3:
            edits.append(ShiftTime("txns", [txn], generator.choice([-300, -50, 50, 300])))
        elif choice == 4:
            row = {
                "id": 5000 + generator.randrange(10**6),
                "user": generator.choice([user, user, 2]),
                "merchant": generator.choice(MERCHANTS),
                "time": generator.randrange(1000),
                "amount": 1.5,
            }
            edits.append(InsertRow("txns", row))
        elif choice == 5:
            edits.append(DeleteRows("merchants", [generator.choice(MERCHANTS)]))
        elif choice == 6:
            edits.append(SetCell("merchants", generator.choice(MERCHANTS), "risk", 9.0))
        else:
            edits.append(DeleteRows("tags", [generator.randrange(12)]))
    return edits


CASES = [
    pytest.param("in_memory", "relations", None, id="in_memory-recent"),
    pytest.param("in_memory", "relations", "uniform", id="in_memory-uniform"),
    pytest.param("diskgraph", "relations", None, id="diskgraph-relations"),
    pytest.param("diskgraph", "sampled", None, id="diskgraph-sampled"),
]


@pytest.mark.parametrize("engine,topology,strategy", [*CASES[:3], *CASES[3:]])
@pytest.mark.parametrize("user,at", [(1, 900), (3, 600)])
def test_sample_zero_is_the_unedited_request(engine, topology, strategy, user, at, tmp_path):
    contract = _contract(topology, _neighborhood(strategy, tags=2))
    dataset, anchors, bound = _binding(engine, _tables(), tmp_path, user, at)
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (expected,) = task.batches(batch_size=1, output_format=_format(engine))
            request = api.SampleRequest(expected.metadata["sample_ids"][0], user, at)
            built = task.perturb(request, [[]], batch_size=1)
    assert _same(_inputs(built[0]), _inputs(expected))
    assert _same(_inputs(built[1]), _inputs(expected))


@pytest.mark.parametrize("engine,topology,strategy", CASES)
def test_random_edits_equal_preparing_the_edited_data(engine, topology, strategy, tmp_path):
    """Each variant equals a task over the stored data with its edits applied."""
    generator = random.Random(3)
    tables = _tables(1)
    contract = _contract(topology, _neighborhood(strategy))
    user, at = 2, 700
    variants = [_random_edits(generator, tables, user) for _ in range(8)]
    dataset, anchors, bound = _binding(engine, tables, tmp_path / "stored", user, at)
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            fitted = task.fitted_state
            (stored,) = task.batches(batch_size=1, output_format=_format(engine))
            request = api.SampleRequest(stored.metadata["sample_ids"][0], user, at)
            built = [_inputs(batch) for batch in task.perturb(request, variants, batch_size=1)]
    changed = 0
    for index, edits in enumerate(variants, start=1):
        edited = _apply(tables, edits, at, future=strategy == "uniform")
        path = tmp_path / f"variant-{index}"
        expected = _inputs(_reference(engine, contract, edited, path, user, at, fitted))
        assert _same(built[index], expected), edits
        changed += not _same(built[index], built[0])
    assert changed >= 4


@pytest.mark.parametrize("engine,topology", [("in_memory", "relations"), ("diskgraph", "sampled")])
def test_deleting_the_newest_neighbour_pulls_in_the_next(engine, topology, tmp_path):
    tables = _tables()
    at = 900
    user_rows = [
        row
        for row in tables["txns"].to_pylist()
        if row["user"] == 1 and row["time"] <= dt.datetime.fromtimestamp(at, UTC)
    ]
    newest = [row["id"] for row in sorted(user_rows, key=lambda row: row["time"], reverse=True)]
    assert len(newest) > 3
    contract = _contract(topology)
    dataset, anchors, bound = _binding(engine, tables, tmp_path, 1, at)
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            request = api.SampleRequest("a", 1, at)
            (batch,) = task.perturb(request, [[DeleteRows("txns", [newest[0]])]], provenance=True)
    nodes = batch.metadata["provenance"].nodes["graph"]["txns"].to_pylist()

    def first_hop(sample: int) -> set[int]:
        return {
            row["key"]
            for row in nodes
            if row["sample"] == sample
            and (row["hop"] == 1 if topology == "sampled" else row["key"] in newest)
        }

    assert first_hop(0) == set(newest[:3])
    assert first_hop(1) == set(newest[1:4])
    if topology == "sampled":
        (path,) = {
            str(row["path"]) for row in nodes if row["sample"] == 1 and row["key"] == newest[3]
        }
        assert "'relation': 'payer'" in path and "'direction': 'reverse'" in path
    assert batch.metadata["edits"]["applied"].to_pylist() == [True]


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_uniform_draws_differ_only_by_the_edit(engine, tmp_path):
    """Two of five tags are drawn per merchant; an edit elsewhere keeps the draw."""
    tables = _tables()
    neighborhood = api.NeighborhoodSpec(
        (
            api.GraphLayer((api.GraphSample("payer", 3, direction="reverse"),)),
            api.GraphLayer((api.GraphSample("payee", 1),)),
            api.GraphLayer((api.GraphSample("tagged", 2, direction="reverse"),)),
        )
    )
    tag_rows = tables["tags"].to_pylist()
    contract = _contract("relations", neighborhood)
    dataset, anchors, bound = _binding(engine, tables, tmp_path, 1, 900)
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            request = api.SampleRequest("a", 1, 900)
            (unedited,) = task.perturb(request, [[]], provenance=True)
            drawn = _keys(unedited, "tags", 0)
            merchants = _keys(unedited, "merchants", 0)
            busy = [
                merchant
                for merchant in merchants
                if sum(row["merchant"] == merchant for row in tag_rows) > 2
            ]
            assert busy
            merchant = busy[0]
            (one,) = [tag for tag in drawn if tag_rows[tag]["merchant"] == merchant][:1]
            variants = [
                [SetCell("users", 1, "age", 50.0)],
                [DeleteRows("tags", [one])],
            ]
            (batch,) = task.perturb(request, variants, provenance=True)
    assert _keys(batch, "tags", 1) == drawn
    after = _keys(batch, "tags", 2)
    assert one not in after
    assert drawn - {one} <= after
    replacement = after - drawn
    assert len(replacement) == 1 and tag_rows[replacement.pop()]["merchant"] == merchant


def _keys(batch: api.Batch, table: str, sample: int) -> set:
    rows = batch.metadata["provenance"].nodes["graph"][table].to_pylist()
    return {row["key"] for row in rows if row["sample"] == sample}


@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_an_edit_links_a_row_the_neighborhood_did_not_reach(engine, tmp_path):
    """Pointing a transaction at an unreached merchant brings in that merchant's rows."""
    tables = _tables()
    at = 900
    contract = _contract()
    dataset, anchors, bound = _binding(engine, tables, tmp_path / "stored", 1, at)
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            fitted = task.fitted_state
            request = api.SampleRequest("a", 1, at)
            (unedited,) = task.perturb(request, [[]], provenance=True)
            reached = _keys(unedited, "merchants", 0)
            (merchant,) = sorted(set(MERCHANTS) - reached)[:1]
            first = min(
                _keys(unedited, "txns", 0)
                & {row["id"] for row in tables["txns"].to_pylist() if row["user"] == 1}
            )
            edit = [SetCell("txns", first, "merchant", merchant)]
            sample_id = task.batches(batch_size=1).__next__().metadata["sample_ids"][0]
            built = task.perturb(
                replace(request, sample_id=sample_id), [edit], batch_size=1, provenance=True
            )
    assert merchant in _keys(built[1], "merchants", 0)
    edited = _apply(tables, edit, at, future=False)
    expected = _reference(engine, contract, edited, tmp_path / "edited", 1, at, fitted)
    assert _same(_inputs(built[1]), _inputs(expected))


def test_graph_edits_are_reported():
    tables = _tables()
    at = 600
    rows = tables["txns"].to_pylist()
    contract = _contract()
    dataset, anchors, bound = _binding("in_memory", tables, Path("unused"), 1, at)
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            request = api.SampleRequest("a", 1, at)
            (unedited,) = task.perturb(request, [[]], provenance=True)
            sampled = _keys(unedited, "txns", 0)
            mine = [row["id"] for row in rows if row["user"] == 1]
            unread = [
                key
                for key in mine
                if key not in sampled and rows[key - 1000]["time"].timestamp() <= at
            ]
            later = [key for key in mine if rows[key - 1000]["time"].timestamp() > at]
            variants = [
                [SetCell("txns", min(sampled), "amount", -1.0)],  # a sampled node's feature
                [SetCell("txns", unread[0], "amount", -1.0)],  # read, but past the fanout
                [DeleteRows("txns", [later[0]])],  # after the as-of time: never read
            ]
            (batch,) = task.perturb(request, variants)
    report = batch.metadata["edits"].to_pylist()
    assert [row["applied"] for row in report] == [True, False, False]
    assert report[1]["reason"] == "the sample is the same as sample 0"
    assert "no row the anchor reads" in report[2]["reason"]


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
def test_serving_perturb_samples_graphs_from_the_supplied_rows(output_format):
    tables = _tables()
    at = 900
    contract = _contract()
    dataset, anchors, bound = _binding("in_memory", tables, Path("unused"), 1, at)
    variants = [[DeleteRows("txns", [1001])], [SetCell("merchants", 100, "risk", 5.0)]]
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            request = api.SampleRequest("a", 1, at)
            expected = [_inputs(batch) for batch in task.perturb(request, variants, batch_size=1)]
            server = api.ServingAssembler(task.to_artifact())
    rows = {name: table.to_pylist() for name, table in tables.items()}
    built = server.perturb(rows, request, variants, batch_size=1, output_format=output_format)
    built = [_inputs(batch) for batch in built]
    assert all(_same(left, right) for left, right in zip(built, expected, strict=True))


def _with_events(topology, strategy) -> api.DataLoaderSpec:
    """The graph contract plus the user's transactions as events and aggregates."""
    contract = _contract(topology, _neighborhood(strategy))
    spend = api.Rows(("payer",), time=api.TimeWindow("time", None, 0))
    values = {
        "count": api.Aggregate(spend, "count"),
        "total": api.Aggregate(spend, "sum", "amount"),
    }
    profile = api.Input(
        api.EntitySource(),
        api.Fields(tuple(api.Encode(name, api.Raw()) for name in values)),
        api.Separate(),
    )
    history = api.Input(
        api.EventSource(("spend",), max_events=3),
        api.Fields((api.Encode("amount", api.Raw()),)),
        api.Padded(),
    )
    return replace(
        contract,
        sample=replace(
            contract.sample,
            entity_values=values,
            events={"spend": api.EventSpec(spend, {"amount": api.Field("amount")})},
        ),
        batch=replace(
            contract.batch,
            inputs={**contract.batch.inputs, "profile": profile, "history": history},
        ),
    )


@pytest.mark.parametrize("engine,topology,strategy", CASES)
def test_model_output_equals_inspectable(engine, topology, strategy, tmp_path):
    """Graphs, events and aggregates of several anchors, in one call, in both formats."""
    generator = random.Random(3)
    tables = _tables(1)
    dataset, anchors, bound = _binding(engine, tables, tmp_path, 2, 700)
    with api.prepare(_with_events(topology, strategy), dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (stored,) = task.batches(batch_size=1, output_format=_format(engine))
            items = [
                (
                    api.SampleRequest(stored.metadata["sample_ids"][0], 2, 700),
                    [_random_edits(generator, tables, 2) for _ in range(12)],
                ),
                (
                    api.SampleRequest("other", 3, 600),
                    [_random_edits(generator, tables, 3) for _ in range(5)],
                ),
            ]
            for batch_size in (None, 3):
                inspectable = task.perturb_many(items, batch_size=batch_size)
                model = task.perturb_many(items, batch_size=batch_size, output_format="model")
                for left, right in zip(inspectable, model, strict=True):
                    assert _same(_inputs(left), _inputs(right))
                    assert left.metadata["edits"].equals(right.metadata["edits"])
            (alone,) = task.perturb(items[0][0], [], output_format="model")
    assert _same(_inputs(alone), _inputs(stored))


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
def test_float_reductions_equal_diskgraph_bit_for_bit(output_format, tmp_path):
    """Sums, means and deviations follow DiskGraph's row order and accumulation."""
    pytest.importorskip("diskgraph")
    generator = random.Random(4)
    count = 300
    tables = {
        **_tables(),
        "txns": pa.table(
            {
                "id": generator.sample(range(1000, 100_000), count),
                "user": [generator.randint(1, 3) for _ in range(count)],
                "merchant": [generator.choice(MERCHANTS) for _ in range(count)],
                # Many equal times, so the order of rows within a time matters.
                "time": pa.array([generator.randrange(30) * 100 for _ in range(count)], TS),
                "amount": [
                    generator.uniform(-1000, 1000) * 10 ** generator.randint(-4, 4)
                    for _ in range(count)
                ],
            }
        ),
    }
    spend = api.Rows(("payer",), time=api.TimeWindow("time", None, 0))
    by_merchant = api.GroupBy(spend, ("merchant",), {"total": api.Reduce("sum", "amount")})
    values = {
        "sum": api.Aggregate(spend, "sum", "amount"),
        "mean": api.Aggregate(spend, "mean", "amount"),
        "var": api.Aggregate(spend, "var_sample", "amount"),
        "std": api.Aggregate(api.Rows(("payer",)), "std_population", "amount"),
        "grouped": api.Aggregate(by_merchant, "sum", "total"),
    }
    profile = api.Input(
        api.EntitySource(),
        api.Fields(tuple(api.Encode(name, api.Raw()) for name in values)),
        api.Separate(),
    )
    contract = api.DataLoaderSpec(
        SCHEMA,
        api.SampleSpec(entity=api.EntitySpec("users"), entity_values=values),
        api.BatchSpec(inputs={"profile": profile}),
    )
    dataset, anchors, bound = _binding("diskgraph", tables, tmp_path, 1, 2000)
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (native,) = task.batches(batch_size=1, output_format="model")
            request = api.SampleRequest(native.metadata["sample_ids"][0], 1, 2000)
            unrelated = [SetCell("users", 1, "age", 3.0)]
            (batch,) = task.perturb(request, [unrelated], output_format=output_format)
    for name in values:
        expected = native.inputs["profile"][name]["values"]
        assert torch.equal(batch.inputs["profile"][name]["values"], expected.repeat(2)), name


def _graph_contract(engine: str, neighborhood, tables=("users", "txns", "merchants")):
    """``_contract`` over ``neighborhood``, with node fields for ``tables`` only."""
    contract = _contract("sampled" if engine == "diskgraph" else "relations", neighborhood)
    graph = contract.batch.inputs["graph"]
    fields = {
        name: value for name, value in graph.representation.node_fields.items() if name in tables
    }
    representation = replace(graph.representation, node_fields=fields)
    inputs = {"graph": replace(graph, representation=representation)}
    return replace(contract, batch=replace(contract.batch, inputs=inputs))


def _user_txns(times, merchants=None, amounts=None) -> dict[str, pa.Table]:
    """``_tables(1)`` with only user 2's txns, at ``times``."""
    count = len(times)
    txns = pa.table(
        {
            "id": list(range(1000, 1000 + count)),
            "user": [2] * count,
            "merchant": merchants or [100] * count,
            "time": pa.array(times, TS),
            "amount": amounts or [float(index + 1) for index in range(count)],
        }
    )
    return dict(_tables(1), txns=txns)


def _perturbed_and_expected(engine, contract, tables, edits, tmp_path, output_format):
    """Variant 1 of ``edits`` for user 2 at 700, and the edited data prepared again."""
    dataset, anchors, bound = _binding(engine, tables, tmp_path / "stored", 2, 700)
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            fitted = task.fitted_state
            (stored,) = task.batches(batch_size=1, output_format=_format(engine))
            request = api.SampleRequest(stored.metadata["sample_ids"][0], 2, 700)
            built = task.perturb(request, [edits], batch_size=1, output_format=output_format)
    edited = _apply(tables, edits, 700, future=True)
    return built[1], _reference(engine, contract, edited, tmp_path / "edited", 2, 700, fitted)


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_a_reinserted_key_is_stored_after_the_other_rows(engine, output_format, tmp_path):
    """Deleting a txn and inserting it again places it last, as preparing the edit would."""
    neighborhood = api.NeighborhoodSpec(
        (
            api.GraphLayer((api.GraphSample("payer", 2, direction="reverse", strategy="recent"),)),
            api.GraphLayer((api.GraphSample("payee", 1),)),
        )
    )
    tables = _user_txns([100, 200], merchants=[100, 101])
    replacement = {"id": 1000, "user": 2, "merchant": 100, "time": 100, "amount": 99.0}
    edits = [DeleteRows("txns", [1000]), InsertRow("txns", replacement)]
    contract = _graph_contract(engine, neighborhood)
    built, expected = _perturbed_and_expected(
        engine, contract, tables, edits, tmp_path, output_format
    )
    assert _same(_inputs(built), _inputs(expected))
    assert built.inputs["graph"]["nodes"]["merchants"]["ids"].tolist() == [101, 100]


RECENT_ONE = api.NeighborhoodSpec(
    (api.GraphLayer((api.GraphSample("payer", 1, direction="reverse", strategy="recent"),)),)
)


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
@pytest.mark.parametrize("time", [400, 450])
def test_an_edit_making_equally_recent_neighbors_is_exact_or_refused(
    engine, time, output_format, tmp_path
):
    """Moving txn 1000 to 400 ties it with txn 1003. DiskGraph cannot replay that tie's order."""
    tables = _user_txns([100, 200, 300, 400])
    contract = _graph_contract(engine, RECENT_ONE, ("users", "txns"))
    edits = [SetCell("txns", 1000, "time", time)]
    if engine == "diskgraph" and time == 400:
        with pytest.raises(ValueError, match="order among txns rows of equal time"):
            _perturbed_and_expected(engine, contract, tables, edits, tmp_path, output_format)
        return
    built, expected = _perturbed_and_expected(
        engine, contract, tables, edits, tmp_path, output_format
    )
    assert _same(_inputs(built), _inputs(expected))


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
@pytest.mark.parametrize("edit", ["feature", "delete", "time"])
def test_uniform_draws_after_a_graph_edit_are_exact_or_refused(
    engine, edit, output_format, tmp_path
):
    """DiskGraph's uniform draws change with the index, so only a feature edit is replayed."""
    neighborhood = api.NeighborhoodSpec(
        (api.GraphLayer((api.GraphSample("payer", 3, direction="reverse", strategy="uniform"),)),)
    )
    tables = _user_txns([100 * index for index in range(1, 9)])
    contract = _graph_contract(engine, neighborhood, ("users", "txns"))
    edits = {
        "feature": [SetCell("txns", 1003, "amount", 50.0)],
        "delete": [DeleteRows("txns", [1003])],
        "time": [ShiftTime("txns", [1003], 30)],
    }[edit]
    if engine == "diskgraph" and edit != "feature":
        with pytest.raises(ValueError, match="uniform draw of txns rows"):
            _perturbed_and_expected(engine, contract, tables, edits, tmp_path, output_format)
        return
    built, expected = _perturbed_and_expected(
        engine, contract, tables, edits, tmp_path, output_format
    )
    assert _same(_inputs(built), _inputs(expected))


@pytest.mark.parametrize("output_format", ["inspectable", "model"])
@pytest.mark.parametrize("engine", ["in_memory", "diskgraph"])
def test_editing_a_graph_row_without_a_time(engine, output_format, tmp_path):
    """InMemory reaches a txn with no time through a uniform hop; DiskGraph drops it on ingest."""
    neighborhood = api.NeighborhoodSpec(
        (api.GraphLayer((api.GraphSample("payer", 5, direction="reverse", strategy="uniform"),)),)
    )
    tables = _user_txns([None, 100])
    contract = _graph_contract(engine, neighborhood, ("users", "txns"))
    edits = [SetCell("txns", 1000, "amount", 99.0)]
    with pytest.warns(UserWarning) if engine == "diskgraph" else _nothing():
        built, expected = _perturbed_and_expected(
            engine, contract, tables, edits, tmp_path, output_format
        )
    assert _same(_inputs(built), _inputs(expected))
    amounts = built.inputs["graph"]["nodes"]["txns"]["features"]["amount"]["values"].tolist()
    assert amounts == ([99.0, 2.0] if engine == "in_memory" else [2.0])


def _nothing():
    import contextlib

    return contextlib.nullcontext()
