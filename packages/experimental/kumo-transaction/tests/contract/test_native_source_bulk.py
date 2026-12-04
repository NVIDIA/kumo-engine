# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bulk identities, direct bindings and lazy numeric observations retain contracts."""

import sqlite3
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tfm.contracts.errors import SchemaError, UnsupportedCombinationError
from tfm.contracts.relational import RelationalForeignKey, RelationalTable
from tfm.contracts.table_source import GraphTableMetadata, TableSource
from tfm.data._native_keys import dense_integer_order, key_columns
from tfm.data.native_source import KEY_ORDER, ROW_ID, NativeSourceFiles, _key
from tfm.data.native_validation import require_training_amount
from tfm.data.relational import key_token

START = datetime(2024, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize("clock_kind", ["timestamp", "date"])
@pytest.mark.parametrize("graph_only", [False, True])
@pytest.mark.parametrize("block_size", [1, 3])
def test_identity_inserts_include_exact_clocks_without_later_updates(
    tmp_path, clock_kind, graph_only, block_size
):
    source = source_files(tmp_path, amount=(2.0, 3.0, 4.0, 5.0))
    table = pq.read_table(source.files["events"])
    events = [START + timedelta(days=i) for i in range(4)]
    known = events if graph_only else [value + timedelta(days=1) for value in events]
    dtype = pa.date32() if clock_kind == "date" else pa.timestamp("us", tz="UTC")
    table = table.set_column(table.schema.get_field_index("at"), "at", pa.array(events, type=dtype))
    table = table.append_column("known", pa.array(known, type=dtype))
    micros = [int(value.timestamp()) * 1_000_000 for value in known]
    if graph_only:
        table = table.append_column("observed_us", pa.array(micros, type=pa.int64()))
        table = table.append_column("rank", dense_integer_order(0, 4, 4))
    pq.write_table(table, source.files["events"])
    source = replace(
        source,
        tables=(source.tables[0], replace(source.tables[1], available_at="known")),
        graph_metadata={"events": GraphTableMetadata("observed_us", "rank")} if graph_only else {},
    )
    expected = [(i, micros[i], int(events[i].timestamp()) * 1_000_000) for i in range(4)]

    class CheckedSource(NativeSourceFiles):
        def _write_sources(self):
            assert (
                list(
                    self.connection.execute(
                        "SELECT code,available_us,event_us FROM identities WHERE table_name='events' ORDER BY code"
                    )
                )
                == expected
            )
            assert list(
                self.connection.execute(
                    "SELECT available_us,event_us FROM identities WHERE table_name='roots' ORDER BY code"
                )
            ) == [(None, None), (None, None)]
            self.connection.set_authorizer(
                lambda action, table, *_: (
                    sqlite3.SQLITE_DENY
                    if action == sqlite3.SQLITE_UPDATE and table == "identities"
                    else sqlite3.SQLITE_OK
                )
            )
            return super()._write_sources()

    with CheckedSource(
        source, tmp_path / "work", graph_only=graph_only, block_size=block_size
    ) as prepared:
        assert (
            list(
                prepared.connection.execute(
                    "SELECT code,available_us,event_us FROM identities WHERE table_name='events' ORDER BY code"
                )
            )
            == expected
        )


@pytest.mark.parametrize("dtype", [pa.int8(), pa.int32(), pa.int64(), pa.uint32(), pa.uint64()])
def test_normalized_dense_fks_bypass_sql_staging_with_nullable_bounds(tmp_path, dtype):
    source = source_files(tmp_path)
    table = pq.read_table(source.files["events"])
    values = [0, None, 1, 0]
    table = table.set_column(
        table.schema.get_field_index("owner"), "owner", pa.array(values, type=dtype)
    )
    pq.write_table(table, source.files["events"])

    class CheckedSource(NativeSourceFiles):
        def _write_sources(self):
            self.connection.set_authorizer(
                lambda action, table, *_: (
                    sqlite3.SQLITE_DENY
                    if table == "source_fk_batch"
                    and action in {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_DELETE}
                    else sqlite3.SQLITE_OK
                )
            )
            return super()._write_sources()

    with CheckedSource(source, tmp_path / "work", graph_only=False, block_size=3) as prepared:
        assert pq.read_table(prepared.source.files["events"])["__tfm_fk_0"].to_pylist() == values
        assert list(
            prepared.connection.execute("SELECT parent,degree FROM fanouts ORDER BY parent")
        ) == [(0, 2), (1, 1)]


@pytest.mark.parametrize(
    "values",
    [
        pa.array([-1, 0, 1, None]),
        pa.array([0, 2, 1, None]),
        pa.array([0, 2**64 - 1, 1, None], type=pa.uint64()),
        pa.array([0.0, 1.0, 0.0, None]),
        pa.array([False, True, False, None]),
        pa.array(["0", "1", "0", None]),
    ],
)
def test_normalized_dense_fks_reject_invalid_or_differently_typed_references(tmp_path, values):
    source = source_files(tmp_path)
    table = pq.read_table(source.files["events"])
    pq.write_table(
        table.set_column(table.schema.get_field_index("owner"), "owner", values),
        source.files["events"],
    )
    with pytest.raises(SchemaError, match="missing source row"):
        NativeSourceFiles(source, tmp_path / "work", graph_only=False)


@pytest.mark.parametrize("count", [0, 1, 2, 10, 11, 20, 100, 101, 1000, 1001, 10000, 10001])
def test_dense_key_ranks_match_typed_json_order_in_bounded_blocks(count):
    ordered = sorted(range(count), key=lambda key: key_token((key,)))
    expected = {key: 2**32 - 1 - rank for rank, key in enumerate(ordered)}
    assert dense_integer_order(0, 0, count).to_pylist() == []
    for start in range(0, count, 37):
        stop = min(start + 37, count)
        assert dense_integer_order(start, stop, count).to_pylist() == [
            expected[key] for key in range(start, stop)
        ]


def test_dense_key_ranks_at_uint32_limit_match_decimal_trie_oracle():
    def subtree(prefix, count):
        if prefix == 0:
            return 1
        low, high, size = prefix, prefix + 1, 0
        while low < count:
            size += min(count, high) - low
            low, high = low * 10, high * 10
        return size

    def rank(key, count):
        if key == 0:
            return 0
        result, prefix = 1, ""
        for digit in str(key):
            for earlier in range(1 if not prefix else 0, int(digit)):
                result += subtree(int(prefix + str(earlier)), count)
            prefix += digit
        return result + subtree(key, count) - 1

    for count in (2**32 - 1, 2**32):
        for start in (0, 8, 98, 998, 9998, 99998, 999998, 9999998, 99999998, 999999998, count - 3):
            stop = min(start + 5, count)
            assert dense_integer_order(start, stop, count).to_pylist() == [
                2**32 - 1 - rank(key, count) for key in range(start, stop)
            ]


@pytest.mark.parametrize("kind", ["dense", "permuted", "gapped", "string", "composite"])
@pytest.mark.parametrize("block_size", [1, 3, 65536])
def test_dense_sources_skip_sql_rank_rows_without_changing_normalized_order(
    tmp_path, kind, block_size
):
    source = source_files(tmp_path)
    table = pq.read_table(source.files["events"])
    keys = {
        "dense": [0, 1, 2, 3],
        "permuted": [1, 0, 2, 3],
        "gapped": [0, 1, 2, 4],
        "string": ["0", "1", "2", "3"],
        "composite": [0, 1, 2, 3],
    }[kind]
    table = table.set_column(table.schema.get_field_index("id"), "id", pa.array(keys))
    columns = ("id",)
    if kind == "composite":
        table = table.append_column("tenant", pa.array([0] * 4))
        columns = ("tenant", "id")
    pq.write_table(table, source.files["events"])
    source = replace(source, tables=(source.tables[0], replace(source.tables[1], key=columns)))
    expected_keys = [tuple(row[column] for column in columns) for row in table.to_pylist()]
    order = {key: 2**32 - 1 - i for i, key in enumerate(sorted(expected_keys, key=key_token))}
    with NativeSourceFiles(source, tmp_path / "work", block_size=block_size) as prepared:
        assert prepared.connection.execute(
            "SELECT COUNT(*) FROM canonical_ranks WHERE table_name='events'"
        ).fetchone()[0] == (0 if kind == "dense" else 4)
        assert pq.read_table(prepared.source.files["events"])[KEY_ORDER].to_pylist() == [
            order[key] for key in expected_keys
        ]


@pytest.mark.parametrize(
    "values",
    [
        pa.array([0, -1, 2**63 - 1, None], type=pa.int64()),
        pa.array([0, 2**64 - 1, None], type=pa.uint64()),
        pa.array([True, False, None]),
        pa.array(["one", '"\\', None], type=pa.large_string()),
        pa.array(["", "one", "a-1", '"\\', "".join(map(chr, range(32))), "é🙂", r"\u0000", None]),
        pa.array([1.0, -0.0, 1e100, None], type=pa.float64()),
        pa.array([date(2024, 1, 1), None]),
        pa.array([START, START + timedelta(microseconds=1), None]),
    ],
)
def test_arrow_key_bytes_match_scalar_oracle_including_nulls(values):
    block = pa.record_batch([values], names=["id"])
    actual, ordered = key_columns(
        block, ("id",), "fixture.key", _key, nullable=True, canonical=True
    )
    rows = values.to_pylist()
    assert actual.to_pylist() == [None if v is None else _key((v,), "fixture.key") for v in rows]
    assert ordered.to_pylist() == [None if v is None else key_token((v,)) for v in rows]
    with pytest.raises(SchemaError, match="null"):
        key_columns(block, ("id",), "fixture.key", _key, canonical=True)


def test_composite_key_rules_keep_partial_nulls_invalid():
    block = pa.record_batch([pa.array([1, None]), pa.array(["x", None])], names=["tenant", "id"])
    keys, ordered = key_columns(
        block, ("tenant", "id"), "fixture.key", _key, nullable=True, canonical=True
    )
    assert keys.to_pylist() == [_key((1, "x"), "fixture.key"), None]
    assert ordered.to_pylist() == [key_token((1, "x")), None]
    invalid = pa.record_batch(
        [pa.array([1]), pa.array([None], type=pa.string())], names=["tenant", "id"]
    )
    with pytest.raises(SchemaError, match="null"):
        key_columns(invalid, ("tenant", "id"), "fixture.key", _key, nullable=True)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_bulk_float_keys_reject_nonfinite_like_scalar_validation(value):
    with pytest.raises(UnsupportedCombinationError, match="finite"):
        key_columns(pa.record_batch([[value]], names=["id"]), ("id",), "fixture.key", _key)


def source_files(tmp_path, *, root_ids=(0, 1), amount=(2.0, 3.0, float("nan"), 5.0)):
    roots = tmp_path / "roots.parquet"
    events = tmp_path / "events.parquet"
    pq.write_table(
        pa.table({"id": pa.array(root_ids, type=pa.int64()), "signal": [1.0, 2.0]}), roots
    )
    pq.write_table(
        pa.table(
            {
                "id": [0, 1, 2, 3],
                "owner": [root_ids[0], None, root_ids[1], root_ids[0]],
                "at": [START] * 4,
                "amount": amount,
                "other": [9.0] * 4,
            }
        ),
        events,
    )
    return TableSource(
        (
            RelationalTable("roots", ("id",), numeric={"signal": "signal"}, immutable=True),
            RelationalTable(
                "events",
                ("id",),
                numeric={"amount": "amount", "other": "other"},
                event_time="at",
                available_at="at",
            ),
        ),
        (RelationalForeignKey("owns", "roots", "events", ("owner",)),),
        {"roots": roots, "events": events},
    )


def test_bulk_foreign_key_join_never_calls_per_row_lookup(tmp_path, monkeypatch):
    source = source_files(tmp_path, root_ids=(3, 2))

    def forbidden(*args):
        raise AssertionError("Per-row FK lookup")

    monkeypatch.setattr(NativeSourceFiles, "code", forbidden)
    with NativeSourceFiles(source, tmp_path / "normalized", block_size=1) as prepared:
        events = pq.read_table(prepared.source.files["events"])
        assert events["__tfm_fk_0"].to_pylist() == [0, None, 1, 0]
        assert prepared.connection.execute(
            "SELECT parent,child FROM links ORDER BY child"
        ).fetchall() == [(0, 0), (1, 2), (0, 3)]


@pytest.mark.parametrize("root_ids", [(0, 1), (3, 2)])
def test_direct_parquet_requires_exact_identity_without_clock_or_missingness_conversion(
    tmp_path, root_ids
):
    source = source_files(tmp_path, root_ids=root_ids)
    with NativeSourceFiles(source, tmp_path / "normalized", block_size=1) as prepared:
        direct = root_ids == (0, 1)
        assert (prepared.source.files["roots"] == source.files["roots"]) == direct
        assert prepared.direct_tables == ({"roots"} if direct else set())
        assert prepared.source.tables[0].key == (("id",) if direct else (ROW_ID,))
        # Even identity-mapped timed keys need an explicit canonical secondary
        # rank and normalized clocks; they must not silently use native ties.
        assert prepared.source.files["events"] != source.files["events"]
        assert KEY_ORDER in pq.read_schema(prepared.source.files["events"]).names


def test_direct_source_mutation_is_rejected_before_native_ingestion(tmp_path):
    source = source_files(tmp_path)
    with NativeSourceFiles(source, tmp_path / "normalized") as prepared:
        rows = pq.read_table(source.files["roots"])
        pq.write_table(rows.set_column(1, "signal", pa.array([4.0, 5.0])), source.files["roots"])
        with pytest.raises(SchemaError, match="direct source snapshot changed"):
            prepared.assert_direct_sources()


def test_identity_detection_preserves_extreme_nonidentity_integer_keys(tmp_path):
    source = source_files(tmp_path)
    pq.write_table(
        pa.table({"id": pa.array([0, -(2**63)], type=pa.int64()), "signal": [1.0, 2.0]}),
        source.files["roots"],
    )
    rows = pq.read_table(source.files["events"])
    pq.write_table(
        rows.set_column(1, "owner", pa.array([0, None, -(2**63), 0], type=pa.int64())),
        source.files["events"],
    )
    with NativeSourceFiles(source, tmp_path / "normalized") as prepared:
        assert not prepared.direct_tables
        assert pq.read_table(prepared.source.files["events"])["__tfm_fk_0"].to_pylist() == [
            0,
            None,
            1,
            0,
        ]


def test_raw_nonfinite_numeric_values_use_owned_normalization(tmp_path):
    source = source_files(tmp_path)
    rows = pq.read_table(source.files["roots"])
    pq.write_table(
        rows.set_column(1, "signal", pa.array([float("inf"), 1.0])), source.files["roots"]
    )
    with NativeSourceFiles(source, tmp_path / "normalized") as prepared:
        assert not prepared.direct_tables
        assert pq.read_table(prepared.source.files["roots"])["signal"].to_pylist() == [None, 1.0]


def test_amount_guard_stops_lazy_cache_early_and_future_fields_complete_once(tmp_path):
    source = source_files(tmp_path)
    with NativeSourceFiles(source, tmp_path / "normalized", block_size=2) as prepared:
        db = prepared.connection
        assert db.execute("SELECT COUNT(*) FROM numbers").fetchone()[0] == 0
        db.execute("CREATE TABLE anchors(root INTEGER,cutoff INTEGER,split TEXT)")
        db.execute("INSERT INTO anchors VALUES (0,1704067200,'train')")
        db.commit()
        require_training_amount(
            prepared, root="roots", paths={"events": ("owns",)}, amount_key="amount"
        )
        assert db.execute("SELECT COUNT(*) FROM numbers").fetchone()[0] == 2
        assert ("events", "amount") not in prepared._number_fields
        prepared.ensure_numbers({"events": ("amount",)})
        expected = [(0, 2.0), (1, 3.0), (3, 5.0)]
        assert db.execute("SELECT code,value FROM numbers ORDER BY code").fetchall() == expected
        prepared.ensure_numbers({"events": ("amount",)})
        assert db.execute("SELECT code,value FROM numbers ORDER BY code").fetchall() == expected
        assert db.execute("SELECT DISTINCT field FROM numbers").fetchall() == [("amount",)]


@pytest.mark.parametrize("eligible_last", [False, True])
def test_amount_guard_eligibility_work_grows_linearly_across_blocks(tmp_path, eligible_last):
    def cost(count):
        directory = tmp_path / str(count)
        directory.mkdir()
        source = source_files(directory)
        at = [START + timedelta(days=1)] * count
        if eligible_last:
            at[-1] = START
        pq.write_table(
            pa.table(
                {
                    "id": range(count),
                    "owner": [0] * count,
                    "at": at,
                    "amount": [1.0] * count,
                    "other": [9.0] * count,
                }
            ),
            source.files["events"],
        )
        with NativeSourceFiles(source, directory / "normalized", block_size=64) as prepared:
            db = prepared.connection
            db.execute("CREATE TABLE anchors(root INTEGER,cutoff INTEGER,split TEXT)")
            db.execute("INSERT INTO anchors VALUES (0,1704067200,'train')")
            db.commit()
            active, operations = False, 0

            def trace(sql):
                nonlocal active
                active = sql.startswith("SELECT 1 ")

            def progress():
                nonlocal operations
                if active:
                    operations += 100
                return 0

            db.set_trace_callback(trace)
            db.set_progress_handler(progress, 100)
            try:
                if eligible_last:
                    require_training_amount(
                        prepared, root="roots", paths={"events": ("owns",)}, amount_key="amount"
                    )
                else:
                    with pytest.raises(SchemaError, match="No eligible training-history"):
                        require_training_amount(
                            prepared,
                            root="roots",
                            paths={"events": ("owns",)},
                            amount_key="amount",
                        )
            finally:
                db.set_progress_handler(None, 0)
                db.set_trace_callback(None)
            assert db.execute("SELECT COUNT(*) FROM numbers").fetchone()[0] == count
            return operations

    small, large = cost(1024), cost(2048)
    # Count SQLite VM work, not wall time; rescanning growing prefixes is quadratic.
    assert small > 0
    assert large <= 2.75 * small + 500, (small, large)


@pytest.mark.parametrize("prefilled", [0, 2, 4])
def test_amount_guard_keeps_previously_cached_coverage(tmp_path, prefilled):
    from itertools import islice

    source = source_files(tmp_path, amount=(1.0, 1.0, 1.0, 1.0))
    rows = pq.read_table(source.files["events"])
    pq.write_table(
        rows.set_column(2, "at", pa.array([START + timedelta(days=1)] * 3 + [START])),
        source.files["events"],
    )
    with NativeSourceFiles(source, tmp_path / "normalized", block_size=1) as prepared:
        db = prepared.connection
        db.execute("CREATE TABLE anchors(root INTEGER,cutoff INTEGER,split TEXT)")
        db.execute("INSERT INTO anchors VALUES (0,1704067200,'train')")
        db.commit()
        list(islice(prepared.number_blocks("events", "amount"), prefilled))
        require_training_amount(
            prepared, root="roots", paths={"events": ("owns",)}, amount_key="amount"
        )
        assert db.execute("SELECT COUNT(*) FROM numbers").fetchone()[0] == 4


@pytest.mark.parametrize("mode", ["graph", "hybrid", "history"])
@pytest.mark.parametrize(
    "literal_path", ["plain", "brackets", "question", "star", "parent", "work"]
)
def test_direct_and_normalized_bindings_keep_exact_native_batches_and_labels(
    tmp_path, mode, literal_path
):
    pytest.importorskip("kumo.pytorch.api")
    from tfm.data.native_inputs import NativeInputs

    source = source_files(tmp_path)
    if literal_path not in {"plain", "work"}:
        literal = (
            tmp_path
            / {
                "brackets": "roots[1].parquet",
                "question": "roots?.parquet",
                "star": "roots*.parquet",
                "parent": "data[1]/roots.parquet",
            }[literal_path]
        )
        decoy = (
            tmp_path / "data1/roots.parquet"
            if literal_path == "parent"
            else tmp_path / "roots1.parquet"
        )
        literal.parent.mkdir(exist_ok=True)
        decoy.parent.mkdir(exist_ok=True)
        source.files["roots"].rename(literal)
        pq.write_table(pa.table({"id": [0, 1], "signal": [901.0, 902.0]}), decoy)
        source = replace(source, files={**source.files, "roots": literal})
    anchors = tmp_path / "anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [0, 1],
                "sample_id": ["one", "two"],
                "cutoff": [START + timedelta(days=1)] * 2,
                "split": ["train", "train"],
                "target": [0.0, 1.0],
                "label_available_us": [1704067200000000] * 2,
                "label_cutoff_us": [1704153600000000] * 2,
            }
        ),
        anchors,
    )
    results = []
    for direct in (True, False):
        with patch.object(
            NativeSourceFiles,
            "_can_bind_directly",
            NativeSourceFiles._can_bind_directly if direct else lambda *args: False,
        ):
            with NativeInputs(
                source,
                root="roots",
                history_paths={"events": ("owns",)},
                anchors=anchors,
                work_dir=tmp_path
                / (f"work[1]-{direct}" if literal_path == "work" else f"work-{direct}"),
                max_events=8,
                batch_size=2,
                depth=2,
            ) as inputs:
                with inputs.batches(
                    "train", mode=mode, shuffle=False, require_labels=True
                ) as batches:
                    batch = next(iter(batches))
                results.append(batch)
                assert bool(inputs.normalized.direct_tables) == direct
                assert any(
                    k.startswith("first_batch:")
                    for k in inputs.preparation_profile()["stage_seconds"]
                )
    from collections.abc import Mapping
    from dataclasses import fields, is_dataclass

    import torch

    def compare(left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif is_dataclass(left):
            for field in fields(left):
                if not field.name.startswith("_"):
                    compare(getattr(left, field.name), getattr(right, field.name))
        elif isinstance(left, Mapping):
            assert list(left) == list(right)
            for key in left:
                compare(left[key], right[key])
        else:
            assert left == right

    compare(*results)


def test_empty_direct_view_uses_an_unreachable_declared_primary_key(tmp_path):
    from tfm.data.native_views import SourceRows, source_view

    source = source_files(tmp_path)
    rows = pq.read_table(source.files["roots"]).append_column(
        "partition", pa.array(["train", "train"])
    )
    pq.write_table(rows, source.files["roots"])
    with NativeSourceFiles(source, tmp_path / "normalized") as prepared:
        filtered = source_view(
            prepared.source,
            {"roots": SourceRows(partition_column="partition", partitions=("missing",))},
            tmp_path / "view",
        )
        sentinel = pq.read_table(filtered.files["roots"])
        assert sentinel["id"].to_pylist() == [2]
        assert sentinel["signal"].to_pylist() == [None]


def test_reference_rows_read_direct_keys_and_reject_mutated_sources(tmp_path):
    from types import SimpleNamespace

    from tfm.data.native_reference import ReferenceRows

    source = source_files(tmp_path)
    with NativeSourceFiles(source, tmp_path / "normalized") as prepared:
        inputs = SimpleNamespace(normalized=prepared, source=prepared.source, original=source)
        reader = ReferenceRows(inputs)
        assert reader.db.execute(
            "SELECT code FROM reference_rows WHERE table_name='roots' ORDER BY code"
        ).fetchall() == [(0,), (1,)]
        rows = pq.read_table(source.files["roots"])
        pq.write_table(rows.set_column(1, "signal", pa.array([6.0, 7.0])), source.files["roots"])
        with pytest.raises(SchemaError, match="direct source snapshot changed"):
            ReferenceRows(inputs)
