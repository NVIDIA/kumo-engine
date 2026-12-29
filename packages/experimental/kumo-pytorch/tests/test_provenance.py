# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``provenance=True`` names the source row behind every event and token."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from kumo.pytorch import api
from kumo.pytorch.output import flatten_rows

UTC = dt.UTC
AT = 100

# Two users, two event tables keyed by different types, one keyless table.
TABLES = {
    "users": pa.table({"id": [1, 2]}),
    "orders": pa.table(
        {
            "id": [f"o{i}" for i in range(8)],
            "user": [1, 1, 1, 1, 1, 2, 2, 2],
            "time": pa.array([10, 20, 30, 40, 50, 15, 25, 35], type=pa.timestamp("s", tz="UTC")),
            "value": [float(i) for i in range(8)],
            "kind": ["a", "b", "a", "c", "b", "a", "a", "c"],
        }
    ),
    "visits": pa.table(
        {
            "id": [100, 101, 102],
            "user": [1, 2, 2],
            "time": pa.array([22, 12, 60], type=pa.timestamp("s", tz="UTC")),
            "value": [1000.0, 1001.0, 1002.0],
            "kind": ["w", "w", "x"],
        }
    ),
}


def _event_columns(key: str) -> dict[str, api.DType]:
    return {
        "id": api.DType(key),
        "user": api.DType("int64"),
        "time": api.DType("timestamp", unit="s", timezone="UTC"),
        "value": api.DType("float64"),
        "kind": api.DType("string"),
    }


SCHEMA = api.DataSchema(
    tables=(
        api.TableSpec("users", "id", {"id": api.DType("int64")}, time_column=api.NON_TEMPORAL),
        api.TableSpec("orders", "id", _event_columns("string"), time_column="time"),
        api.TableSpec("visits", "id", _event_columns("int64"), time_column="time"),
    ),
    relations=tuple(
        api.RelationSpec(name, "users", "id", name, "user") for name in ("orders", "visits")
    ),
)
SAMPLE = api.SampleSpec(
    api.EntitySpec("users"),
    events={
        name: api.EventSpec(
            api.Rows((name,), time=api.TimeWindow("time", None, 0)),
            {"value": api.Field("value"), "kind": api.Field("kind")},
        )
        for name in ("orders", "visits")
    },
)
SPACES = {
    "tokens": api.IdSpace(specials={"pad": "pad", "unknown": "unknown", "missing": "missing"})
}


def _contract(*, keep: str = "last", order: str = "ascending") -> api.DataLoaderSpec:
    def token(field: str, encoding: api.ValueEncoding) -> api.Encode:
        return api.Encode(field, encoding, id_space="tokens")

    return api.DataLoaderSpec(
        SCHEMA,
        SAMPLE,
        api.BatchSpec(
            inputs={
                "history": api.Input(
                    api.EventSource(("orders", "visits"), max_events=3, keep=keep, order=order),
                    api.Fields((api.Encode("value", api.Raw()),)),
                    api.Padded(),
                ),
                "stream": api.Input(
                    api.EventSource(("orders", "visits")),
                    api.Fields(
                        (token("kind", api.Vocabulary()), token("value", api.Buckets(4))),
                        row=api.Tokens(),
                        history=api.Flatten(max_tokens=7, keep="last"),
                        field_names="fields",
                        field_space="tokens",
                    ),
                    api.Packed(),
                ),
                "nested": api.Input(
                    api.EventSource(("orders",)),
                    api.Fields((token("kind", api.Vocabulary()),), row=api.Tokens()),
                    api.Nested(fields=api.Padded(), events=api.Padded()),
                ),
            },
            id_spaces=SPACES,
            field_names={"fields": api.FieldNames()},
            batching=api.Batching(max_samples=2),
        ),
    )


def _binding(engine: str, tmp_path: Path) -> tuple[api.Dataset, api.AnchorTable, api.Engine]:
    if engine == "in_memory":
        rows = {name: api.InMemoryRows(table.to_pylist()) for name, table in TABLES.items()}
        anchors = api.InMemoryRows([{"id": 1, "at": AT}, {"id": 2, "at": AT}])
        return api.Dataset(rows), api.AnchorTable(anchors, "id", "at"), api.InMemoryEngine()
    pytest.importorskip("diskgraph")
    tmp_path.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, table in TABLES.items():
        pq.write_table(table, tmp_path / f"{name}.parquet")
        sources[name] = api.Parquet(str(tmp_path / f"{name}.parquet"))
    pq.write_table(pa.table({"id": [1, 2], "at": [AT, AT]}), tmp_path / "anchors.parquet")
    anchors = api.AnchorTable(api.Parquet(str(tmp_path / "anchors.parquet")), "id", "at")
    return api.Dataset(sources), anchors, api.DiskGraphEngine(num_threads=1, num_shards=1)


def _batches(contract, engine, tmp_path, **options) -> list[api.Batch]:
    dataset, anchors, bound = _binding(engine, tmp_path)
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            return list(task.batches(**options))


def _source_rows() -> dict[tuple[str, object], dict[str, object]]:
    return {
        (table, row["id"]): row
        for table in ("orders", "visits")
        for row in TABLES[table].to_pylist()
    }


def _eligible(user: int) -> set[tuple[str, str]]:
    return {
        (table, str(row["id"]))
        for (table, _), row in _source_rows().items()
        if row["user"] == user and row["time"] < dt.datetime.fromtimestamp(AT, UTC)
    }


ROUTES = [
    pytest.param("in_memory", "inspectable", id="in_memory"),
    pytest.param("diskgraph", "inspectable", id="diskgraph-inspectable"),
    pytest.param("diskgraph", "model", id="diskgraph-model"),
]


@pytest.mark.parametrize("engine,output_format", ROUTES)
@pytest.mark.parametrize("keep", ["first", "last"])
@pytest.mark.parametrize("order", ["ascending", "descending"])
def test_event_rows_join_back_to_the_source(tmp_path, engine, output_format, keep, order):
    (batch,) = _batches(
        _contract(keep=keep, order=order),
        engine,
        tmp_path,
        output_format=output_format,
        provenance=True,
    )
    events = batch.metadata["provenance"].events["history"]
    assert events.schema.field("key").type == pa.string()  # keys of two types
    assert events.schema.field("time").type == pa.int64()
    values = batch.inputs["history"]["value"]["values"]
    source = _source_rows()
    included = events.filter(pa.compute.invert(events["excluded"])).to_pylist()
    assert [row["row"] for row in included] == list(range(len(included)))
    for row in included:
        stored = source[row["table"], int(row["key"]) if row["table"] == "visits" else row["key"]]
        assert row["component"] == row["table"]
        assert stored["value"] == values[row["sample"], row["position"]].item()
        assert int(stored["time"].timestamp()) == row["time"]
    for sample, user in enumerate((1, 2)):
        read = {(r["table"], r["key"]) for r in events.to_pylist() if r["sample"] == sample}
        kept = [r for r in included if r["sample"] == sample]
        assert len(kept) == min(3, len(_eligible(user)))
        times = [r["time"] for r in kept]
        assert times == sorted(times, reverse=order == "descending")
        older = {r["time"] for r in kept} if keep == "last" else set()
        dropped = [r for r in events.to_pylist() if r["sample"] == sample and r["excluded"]]
        assert all(r["time"] < min(older) for r in dropped) if older else True
        # DiskGraph may cap native reads, so it can list fewer excluded rows.
        assert read <= _eligible(user)
        if engine == "in_memory":
            assert read == _eligible(user)


@pytest.mark.parametrize("engine,output_format", ROUTES)
def test_tokens_name_their_event_and_column(tmp_path, engine, output_format):
    (batch,) = _batches(_contract(), engine, tmp_path, output_format=output_format, provenance=True)
    provenance = batch.metadata["provenance"]
    stream = batch.inputs["stream"]
    tokens = provenance.tokens["stream"]
    assert tokens.fields == ("kind", "value")
    assert tokens.columns == (
        {"orders": "orders.kind", "visits": "visits.kind"},
        {"orders": "orders.value", "visits": "visits.value"},
    )
    assert tokens.field_slots.shape == stream["value_ids"].shape
    events = provenance.events["stream"].to_pylist()
    by_row = {row["row"]: row for row in events}
    for row, slot in zip(
        stream["source_event_indices"].tolist(), tokens.field_slots.tolist(), strict=True
    ):
        assert slot in (0, 1)
        assert by_row[row]["table"] in tokens.columns[slot]
    # Each retained event contributes one token per field, in field order.
    per_event = {}
    for row, slot in zip(stream["source_event_indices"].tolist(), tokens.field_slots.tolist()):
        per_event.setdefault(row, []).append(slot)
    assert all(slots == [0, 1] for slots in per_event.values())

    nested = provenance.tokens["nested"]
    assert nested.field_slots.shape == batch.inputs["nested"]["value_ids"].shape
    valid = batch.inputs["nested"]["valid"]
    assert (nested.field_slots[valid] == 0).all() and (nested.field_slots[~valid] == -1).all()


@pytest.mark.parametrize("engine,output_format", ROUTES)
def test_provenance_off_changes_nothing(tmp_path, engine, output_format):
    contract = _contract()
    (plain,) = _batches(contract, engine, tmp_path / "a", output_format=output_format)
    (traced,) = _batches(
        contract, engine, tmp_path / "b", output_format=output_format, provenance=True
    )
    assert "provenance" not in plain.metadata
    assert set(traced.metadata) - set(plain.metadata) == {"provenance"}
    _assert_same(plain.inputs, traced.inputs)
    _assert_same(plain.targets, traced.targets)


def _assert_same(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_same(left[key], right[key])
    elif isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    else:
        assert left == right


def test_provenance_stays_out_of_inputs_and_moves_with_the_batch(tmp_path):
    (batch,) = _batches(_contract(), "in_memory", tmp_path, provenance=True)
    assert "provenance" not in batch.inputs
    moved = batch.to("meta")
    provenance = moved.metadata["provenance"]
    assert isinstance(provenance, api.Provenance)
    assert provenance.tokens["stream"].field_slots.device.type == "meta"
    assert provenance.events["history"].equals(batch.metadata["provenance"].events["history"])


def test_request_batches_and_serving_name_supplied_rows(tmp_path):
    rows = {name: table.to_pylist() for name, table in TABLES.items()}
    requests = [api.SampleRequest(f"user-{user}", user, AT) for user in (1, 2)]
    dataset = api.Dataset({name: api.InMemoryRows(value) for name, value in rows.items()})
    with api.prepare(_contract(), dataset, api.InMemoryEngine()) as plan:
        with plan.materialize(requests) as task:
            (expected,) = task.request_batches(requests, provenance=True)
            artifact = task.to_artifact()
    (served,) = api.ServingAssembler(artifact).assemble(rows, requests, provenance=True)
    for name in ("history", "stream", "nested"):
        assert (
            served.metadata["provenance"]
            .events[name]
            .equals(expected.metadata["provenance"].events[name])
        )


class _StreamAdapter:
    """Encodes ``stream`` exactly as ordinary model output does, outside its tracing."""

    def encode_input(self, name, spec, get_tokens, row_bounds):
        if name != "stream":
            return NotImplemented
        tokens = flatten_rows(get_tokens(), row_bounds, spec.representation.history, {})
        return tokens.output(spec.layout, pad=0, field_ids=True)


@pytest.mark.parametrize(
    "options,message",
    [
        ({"output_format": "columnar"}, "columnar"),
        ({"output_format": "model", "retrieval_group_size": 2}, "retrieval_group_size"),
        ({"output_format": "model", "model_adapter": _StreamAdapter()}, "model_adapter"),
        ({"provenance": 1}, "must be a bool"),
    ],
)
def test_unsupported_routes_are_refused(tmp_path, options, message):
    dataset, anchors, engine = _binding("diskgraph", tmp_path)
    with api.prepare(_contract(), dataset, engine) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            with pytest.raises(ValueError, match=message):
                task.batches(**{"provenance": True, **options})


def test_model_adapter_output_matches_but_cannot_be_traced(tmp_path):
    # The adapter's stream equals ordinary model output, but provenance can't
    # see which events Flatten kept inside it, so the pair is refused.
    dataset, anchors, engine = _binding("diskgraph", tmp_path)
    with api.prepare(_contract(), dataset, engine) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (ordinary,) = task.batches(output_format="model")
            (adapted,) = task.batches(output_format="model", model_adapter=_StreamAdapter())
            _assert_same(ordinary.inputs, adapted.inputs)
            with pytest.raises(ValueError, match="model_adapter"):
                task.batches(output_format="model", model_adapter=_StreamAdapter(), provenance=True)


@pytest.mark.parametrize("engine,output_format", ROUTES)
def test_events_that_lose_every_token_are_excluded(tmp_path, engine, output_format):
    (batch,) = _batches(_contract(), engine, tmp_path, output_format=output_format, provenance=True)
    events = batch.metadata["provenance"].events["stream"]
    included = events.filter(pa.compute.invert(events["excluded"]))
    # Flatten(max_tokens=7) drops whole events; only events with a token stay included.
    assert set(included["row"].to_pylist()) == set(
        batch.inputs["stream"]["source_event_indices"].tolist()
    )
    # Both users' 11 events are read; the 7-token budget keeps 3 per user.
    assert (events.num_rows, included.num_rows) == (11, 6)


def _keyed(tmp_path, engine, keys: dict[str, pa.Array], types: dict[str, api.DType]):
    """The base contract with ``orders`` and ``visits`` re-keyed."""
    tables = {
        name: table.set_column(0, "id", keys[name]) if name in keys else table
        for name, table in TABLES.items()
    }
    schema = api.DataSchema(
        tables=(
            next(table for table in SCHEMA.tables if table.name == "users"),
            *(
                api.TableSpec(
                    name, "id", {**_event_columns("string"), "id": types[name]}, time_column="time"
                )
                for name in ("orders", "visits")
            ),
        ),
        relations=SCHEMA.relations,
    )
    contract = api.DataLoaderSpec(schema, SAMPLE, _contract().batch)
    if engine == "in_memory":
        dataset = api.Dataset({n: api.InMemoryRows(t.to_pylist()) for n, t in tables.items()})
        anchors = api.AnchorTable(
            api.InMemoryRows([{"id": 1, "at": AT}, {"id": 2, "at": AT}]), "id", "at"
        )
        bound = api.InMemoryEngine()
    else:
        pytest.importorskip("diskgraph")
        sources = {}
        for name, table in tables.items():
            pq.write_table(table, tmp_path / f"{name}.parquet")
            sources[name] = api.Parquet(str(tmp_path / f"{name}.parquet"))
        pq.write_table(pa.table({"id": [1, 2], "at": [AT, AT]}), tmp_path / "anchors.parquet")
        anchors = api.AnchorTable(api.Parquet(str(tmp_path / "anchors.parquet")), "id", "at")
        dataset, bound = api.Dataset(sources), api.DiskGraphEngine(num_threads=1, num_shards=1)
    return contract, dataset, anchors, bound


@pytest.mark.parametrize("engine,output_format", ROUTES)
def test_uint64_keys_keep_their_type(tmp_path, engine, output_format):
    big = [2**63 + i for i in range(8)]
    keys = {
        "orders": pa.array(big, pa.uint64()),
        "visits": pa.array([2**64 - 3, 2**64 - 2, 2**64 - 1], pa.uint64()),
    }
    uint64 = api.DType("uint64")
    contract, dataset, anchors, bound = _keyed(
        tmp_path, engine, keys, {"orders": uint64, "visits": uint64}
    )
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (batch,) = task.batches(output_format=output_format, provenance=True)
    events = batch.metadata["provenance"].events["history"]
    assert events.schema.field("key").type == pa.uint64()
    assert set(events["key"].to_pylist()) <= set(big) | set(keys["visits"].to_pylist())


def test_mixed_binary_keys_are_hex_strings(tmp_path):
    # DiskGraph has no binary keys.
    engine, output_format = "in_memory", "inspectable"
    keys = {"orders": pa.array([f"o{i}".encode() for i in range(8)], pa.binary())}
    contract, dataset, anchors, bound = _keyed(
        tmp_path,
        engine,
        keys,
        {"orders": api.DType("bytes"), "visits": api.DType("int64")},
    )
    with api.prepare(contract, dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (batch,) = task.batches(output_format=output_format, provenance=True)
    rows = batch.metadata["provenance"].events["history"].to_pylist()
    orders = {bytes.fromhex(row["key"]) for row in rows if row["table"] == "orders"}
    assert orders <= {f"o{i}".encode() for i in range(8)} and orders
    assert {row["key"] for row in rows if row["table"] == "visits"} <= {"100", "101", "102"}


def test_a_batch_without_events_has_empty_provenance():
    dataset, anchors, bound = _binding("in_memory", Path("unused"))
    with api.prepare(_contract(), dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            (batch,) = task.request_batches([api.SampleRequest("early", 2, 5)], provenance=True)
    assert batch.metadata["provenance"].events["history"].num_rows == 0


@pytest.mark.parametrize("engine,output_format", ROUTES)
def test_composite_tokens_encode_every_field(tmp_path, engine, output_format):
    boundaries = (2.5, 5.5)  # no stored value sits on a boundary
    fields = (
        api.Encode("kind", api.Vocabulary()),
        api.Encode("value", api.Buckets(boundaries=boundaries)),
    )

    def composite(history):
        return api.Input(
            api.EventSource(("orders", "visits")),
            api.Fields(fields, row=api.Composite(id_space="tokens"), history=history),
            api.Padded(),
        )

    spaces = {"tokens": api.IdSpace(specials={**SPACES["tokens"].specials, "sep": "sep"})}
    contract = _contract()
    contract = replace(
        contract,
        batch=replace(
            contract.batch,
            inputs={
                "grouped": composite(api.Grouped()),
                "flattened": composite(api.Flatten(max_tokens=100, separator="sep")),
            },
            id_spaces=spaces,
        ),
    )
    (batch,) = _batches(contract, engine, tmp_path, output_format=output_format, provenance=True)
    provenance = batch.metadata["provenance"]
    stored = {(table, str(key)): row for (table, key), row in _source_rows().items()}
    columns = tuple(
        {name: f"{name}.{field}" for name in ("orders", "visits")} for field in ("kind", "value")
    )
    for name in ("grouped", "flattened"):
        tokens = provenance.tokens[name]
        assert tokens.fields == ("kind", "value") and tokens.columns == columns
        events = provenance.events[name].to_pylist()
        source = {row["row"]: (row["table"], row["key"]) for row in events if not row["excluded"]}
        encoded = batch.inputs[name]
        assert tokens.field_slots.shape == encoded["value_ids"].shape
        seen, by_tuple = set(), {}
        for valid, row, slot, value in zip(
            encoded["valid"].flatten().tolist(),
            encoded["source_event_indices"].flatten().tolist(),
            tokens.field_slots.flatten().tolist(),
            encoded["value_ids"].flatten().tolist(),
            strict=True,
        ):
            if not valid or row < 0:
                assert slot == -1  # padding and separators encode no field
                continue
            assert slot == api.TokenProvenance.ALL_FIELDS
            # The tuple the token encodes, read through `columns` from the stored row.
            table, key = source[row]
            read = {
                field: stored[(table, key)][column[table].split(".")[1]]
                for field, column in zip(tokens.fields, tokens.columns, strict=True)
            }
            encoded_tuple = (read["kind"], sum(read["value"] > cut for cut in boundaries))
            assert by_tuple.setdefault(encoded_tuple, value) == value
            seen.add(row)
        # Distinct tuples get distinct tokens, and every included event has one.
        assert len(set(by_tuple.values())) == len(by_tuple) > 1
        assert seen == set(source)


@pytest.mark.parametrize("engine,output_format", ROUTES)
def test_mixed_key_type_does_not_depend_on_the_batch(tmp_path, engine, output_format):
    # `history` and `stream` declare orders (string keys) and visits (int64
    # keys), so their keys are strings even in a batch that read only visits,
    # or nothing; `nested` reads only orders and keeps their string type.
    requests = [
        api.SampleRequest("only-visits", 2, 13),
        api.SampleRequest("both", 1, AT),
        api.SampleRequest("nothing", 2, 5),
    ]
    dataset, anchors, bound = _binding(engine, tmp_path)
    with api.prepare(_contract(), dataset, bound) as plan:
        with plan.materialize(anchors, fit_split=api.ALL_ANCHORS) as task:
            runs = {
                size: list(
                    task.request_batches(
                        requests, batch_size=size, output_format=output_format, provenance=True
                    )
                )
                for size in (1, len(requests))
            }
    per_sample = {}
    for size, batches in runs.items():
        for name in ("history", "stream", "nested"):
            tables = [batch.metadata["provenance"].events[name] for batch in batches]
            assert {table.schema.field("key").type for table in tables} == {pa.string()}
            pa.concat_tables(tables)  # one schema for the whole run
        found = []
        for batch in batches:
            stream = batch.metadata["provenance"].events["stream"].to_pylist()
            for sample in range(batch.batch_size):
                found.append(
                    {(row["table"], row["key"]) for row in stream if row["sample"] == sample}
                )
        per_sample[size] = found
    # Every event the sample's cutoff admits, from the stored rows alone.
    expected = [
        {
            (table, str(row["id"]))
            for (table, _), row in _source_rows().items()
            if row["user"] == request.entity_id
            and row["time"] <= dt.datetime.fromtimestamp(request.as_of_time, UTC)
        }
        for request in requests
    ]
    assert expected[0] == {("visits", "101")} and not expected[2]
    assert per_sample[1] == per_sample[len(requests)] == expected


@pytest.mark.parametrize("key_type", ["int64", "string"])
def test_current_and_history_components_keep_their_own_tables(key_type):
    # `events` and `current_events` are separate namespaces: one component name
    # reads orders as history and visits as the current event.
    rows = {name: table.to_pylist() for name, table in TABLES.items()}
    schema = SCHEMA
    if key_type == "string":
        # Same key type in both tables: a mix-up would be silent, not an error.
        schema = api.DataSchema(
            tables=tuple(
                api.TableSpec("visits", "id", _event_columns("string"), time_column="time")
                if table.name == "visits"
                else table
                for table in SCHEMA.tables
            ),
            relations=SCHEMA.relations,
        )
        for row in rows["visits"]:
            row["id"] = f"v{row['id']}"
    sample = api.SampleSpec(
        api.EntitySpec("users"),
        events={
            "activity": api.EventSpec(
                api.Rows(("orders",), time=api.TimeWindow("time", None, 0)),
                {"value": api.Field("value"), "kind": api.Field("kind")},
            )
        },
        current_events={
            "activity": api.EventSpec(
                api.Rows(("visits",), time=api.TimeWindow("time", -1, 0)),
                {"value": api.Field("value"), "kind": api.Field("kind")},
                limit=1,
            )
        },
    )

    def source(collection: str) -> api.EventSource:
        return api.EventSource(("activity",), collection=collection)

    contract = api.DataLoaderSpec(
        schema,
        sample,
        api.BatchSpec(
            inputs={
                "past": api.Input(
                    source("history"), api.Fields((api.Encode("value", api.Raw()),)), api.Padded()
                ),
                "now": api.Input(
                    source("current"), api.Fields((api.Encode("value", api.Raw()),)), api.Padded()
                ),
                "now_tokens": api.Input(
                    source("current"),
                    api.Fields(
                        (api.Encode("kind", api.Vocabulary(), id_space="tokens"),),
                        row=api.Tokens(),
                    ),
                    api.Nested(fields=api.Padded(), events=api.Padded()),
                ),
            },
            id_spaces=SPACES,
        ),
    )
    requests = [api.SampleRequest("one", 1, 22), api.SampleRequest("two", 2, 12)]
    stored = {(table, row["id"]): row for table in ("orders", "visits") for row in rows[table]}
    dataset = api.Dataset({name: api.InMemoryRows(value) for name, value in rows.items()})
    with api.prepare(contract, dataset, api.InMemoryEngine()) as plan:
        with plan.materialize(requests) as task:
            (batch,) = task.request_batches(requests, batch_size=2, provenance=True)
            fetched = [task.source_rows(batch, sample=sample) for sample in (0, 1)]
            artifact = task.to_artifact()
    provenance = batch.metadata["provenance"]
    expected = {
        "past": {0: {("orders", "o0"), ("orders", "o1")}, 1: set()},
        "now": {0: {("visits", rows["visits"][0]["id"])}, 1: {("visits", rows["visits"][1]["id"])}},
    }
    for name, tables in expected.items():
        events = provenance.events[name].to_pylist()
        for sample, named in tables.items():
            assert {(r["table"], r["key"]) for r in events if r["sample"] == sample} == named
        values = batch.inputs[name]["value"]["values"]
        for row in events:
            assert (
                stored[row["table"], row["key"]]["value"] == values[row["sample"], row["position"]]
            )
    assert provenance.events["now"].schema.field("key").type == getattr(pa, key_type)()
    assert provenance.tokens["now_tokens"].columns == ({"activity": "visits.kind"},)
    for sample, found in enumerate(fetched):
        assert found["visits"]["id"].to_pylist() == [rows["visits"][sample]["id"]]
    (served,) = api.ServingAssembler(artifact).assemble(rows, requests, provenance=True)
    for name in ("past", "now", "now_tokens"):
        assert served.metadata["provenance"].events[name].equals(provenance.events[name])
