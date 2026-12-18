# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from datetime import datetime, timezone

import diskgraph
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from diskgraph.history_inputs import scd2_to_audit, snapshots_to_audit

T1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
T2 = datetime(2026, 2, 1, tzinfo=timezone.utc)
T3 = datetime(2026, 3, 1, tzinfo=timezone.utc)
SCHEMA = pa.schema([
    ("id", pa.int64()),
    ("name", pa.string()),
    ("score", pa.float64()),
    ("count", pa.int64()),
    ("active", pa.bool_()),
    ("seen_at", pa.timestamp("us", tz="UTC")),
])


def micros(moment):
    return int(moment.timestamp()) * 1_000_000


def at(day):
    return datetime(2025, 12, day, 0, 0, 0, 123456, tzinfo=timezone.utc)


def rows(*values):
    return pa.Table.from_pylist(
        [dict(zip(SCHEMA.names, row)) for row in values], schema=SCHEMA
    )


def write(path, table):
    pq.write_table(table, path)
    return path


def audit_rows(result):
    table = pq.read_table(result["audit_log"]["paths"][0])
    return sorted(
        (row["key"], row["column"], row["old_value"], row["new_value"], row["changed_at"])
        for row in table.to_pylist()
    )


def config(base):
    columns = [
        {"name": "id", "ingested_dtype": "int64"},
        {"name": "name", "ingested_dtype": "string", "semantic_type": "categorical"},
        {"name": "score", "ingested_dtype": "float64"},
        {"name": "count", "ingested_dtype": "int64"},
        {"name": "active", "ingested_dtype": "bool"},
        {"name": "seen_at", "ingested_dtype": "timestamp"},
    ]
    return json.dumps({
        "dataset_name": "inputs",
        "num_shards": 1,
        "timestamp_unit": "microseconds",
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "columns": columns,
            "source": {"type": "parquet", "paths": [str(base)]},
        }],
    })


def build(result, tmp_path):
    spec = json.dumps({"tables": {"users": {"audit_log": result["audit_log"]}}})
    index = tmp_path / "index"
    diskgraph.ingest_with_history(config(result["base"]), spec, str(index))
    return diskgraph.SamplerEngine(str(index))


def read(engine, pk, anchor):
    nid = engine.lookup_node_ids("users", pa.array([pk], pa.int64()))[0]
    events = engine.fetch_features([{
        "node_type": "users",
        "node_ids": [nid],
        "feature_names": SCHEMA.names[1:],
        "anchor_time": micros(anchor),
    }])
    batches = [event["batch"] for event in events if event["type"] == "feature"]
    row = pa.Table.from_batches(batches).to_pylist()[0]
    return tuple(row[name] for name in SCHEMA.names[1:])


def expected(row):
    seen_at = row["seen_at"] and row["seen_at"].replace(tzinfo=None)
    return tuple(seen_at if name == "seen_at" else row[name] for name in SCHEMA.names[1:])


S1 = rows(
    (1, "ann", 1.5, 1, True, at(1)),
    (2, "bob", 0.2, 2, False, None),
)
S2 = rows(
    (1, "anna", 1.5, 1, False, at(2)),
    (2, "bob", 1e300, 2, False, at(3)),
)
S3 = rows(
    (1, "annie", 1.5, 4, False, at(2)),
    (2, "bob", 1e-50, 2, True, at(3)),
)


@pytest.fixture
def three_snapshots(tmp_path):
    return [
        (write(tmp_path / "s3.parquet", S3), T3),
        (write(tmp_path / "s1.parquet", S1), T1),
        (write(tmp_path / "s2.parquet", S2), T2),
    ]


def test_snapshots_give_the_latest_snapshot_as_base(three_snapshots, tmp_path):
    result = snapshots_to_audit(three_snapshots, "id", tmp_path / "out")

    assert pq.read_table(result["base"]).sort_by("id").equals(S3)


def test_snapshots_give_one_audit_row_per_changed_cell(three_snapshots, tmp_path):
    result = snapshots_to_audit(three_snapshots, "id", tmp_path / "out")

    assert [row[:4] for row in audit_rows(result)] == [
        (1, "active", "true", "false"),
        (1, "count", "1", "4"),
        (1, "name", "ann", "anna"),
        (1, "name", "anna", "annie"),
        (1, "seen_at", "2025-12-01T00:00:00.123456Z", "2025-12-02T00:00:00.123456Z"),
        (2, "active", "false", "true"),
        (2, "score", "0.2", "1e+300"),
        (2, "score", "1e+300", "1e-50"),
        (2, "seen_at", None, "2025-12-03T00:00:00.123456Z"),
    ]
    times = {(row[0], row[1], row[3]): row[4] for row in audit_rows(result)}
    assert times[(1, "name", "anna")] == T2
    assert times[(1, "name", "annie")] == T3
    assert result["report"] == {"snapshots": 3, "base_rows": 2, "audit_rows": 9,
                                "deleted_keys": 0}


@pytest.mark.parametrize("tz", ["UTC", None])
def test_the_engine_reads_each_snapshot_at_its_time(tmp_path, tz):
    stamp = pa.timestamp("us", tz=tz)
    three_snapshots = []
    for n, (table, moment) in enumerate([(S1, T1), (S2, T2), (S3, T3)]):
        table = table.set_column(5, "seen_at", table["seen_at"].cast(stamp))
        three_snapshots.append((write(tmp_path / f"s{n}.parquet", table), moment))
    engine = build(snapshots_to_audit(three_snapshots, "id", tmp_path / "out"), tmp_path)

    for table, moment in [(S1, T1), (S2, T2), (S3, T3)]:
        for row in table.to_pylist():
            assert read(engine, row["id"], moment) == expected(row)


def test_an_older_snapshot_may_order_and_type_its_columns_differently(three_snapshots, tmp_path):
    gone = rows((3, "cyd", 3.0, 3, True, None))
    older = pa.concat_tables([S1, gone])
    older = older.select(["count", "id", "name", "seen_at", "active", "score"])
    older = older.set_column(0, "count", older["count"].cast(pa.int32()))
    three_snapshots[1] = (write(tmp_path / "s1.parquet", older), T1)

    result = snapshots_to_audit(three_snapshots, "id", tmp_path / "out")

    assert pq.read_table(result["base"]).sort_by("id").equals(pa.concat_tables([S3, gone]))


def test_a_key_that_first_shows_in_a_newer_snapshot_has_no_audit_rows(tmp_path):
    newer = rows((1, "ann", 1.5, 1, True, None), (3, "cyd", 3.0, 3, True, None))
    snapshots = [
        (write(tmp_path / "a.parquet", rows((1, "ann", 1.5, 1, True, None))), T1),
        (write(tmp_path / "b.parquet", newer), T2),
    ]

    result = snapshots_to_audit(snapshots, "id", tmp_path / "out")

    assert audit_rows(result) == []
    assert pq.read_table(result["base"]).sort_by("id").equals(newer)


def test_a_deleted_key_keeps_its_last_state_in_the_base(tmp_path):
    older = rows((1, "ann", 1.5, 1, True, None), (2, "bob", 2.0, 2, False, None))
    middle = rows((1, "ann", 1.5, 1, True, None), (2, "bobby", 2.0, 2, False, None))
    snapshots = [
        (write(tmp_path / "a.parquet", older), T1),
        (write(tmp_path / "b.parquet", middle), T2),
        (write(tmp_path / "c.parquet", rows((1, "ann", 1.5, 1, True, None))), T3),
    ]

    result = snapshots_to_audit(snapshots, "id", tmp_path / "out")

    assert pq.read_table(result["base"]).sort_by("id").equals(middle)
    assert [row[:4] for row in audit_rows(result)] == [(2, "name", "bob", "bobby")]
    assert result["report"]["deleted_keys"] == 1
    engine = build(result, tmp_path)
    assert read(engine, 2, T1)[0] == "bob"
    assert read(engine, 2, T2)[0] == "bobby"


def test_a_key_that_comes_back_after_a_delete_is_refused(tmp_path):
    one = rows((1, "ann", 1.5, 1, True, None))
    snapshots = [
        (write(tmp_path / "a.parquet", one), T1),
        (write(tmp_path / "b.parquet", rows((2, "bob", 2.0, 2, False, None))), T2),
        (write(tmp_path / "c.parquet", one), T3),
    ]

    with pytest.raises(ValueError, match="comes back"):
        snapshots_to_audit(snapshots, "id", tmp_path / "out")


def test_a_duplicate_key_in_a_snapshot_is_refused(tmp_path):
    twice = rows((1, "ann", 1.5, 1, True, None), (1, "anna", 1.5, 1, True, None))
    snapshots = [(write(tmp_path / "a.parquet", twice), T1)]

    with pytest.raises(ValueError, match="duplicate key"):
        snapshots_to_audit(snapshots, "id", tmp_path / "out")


def test_snapshots_with_different_columns_are_refused(tmp_path):
    snapshots = [
        (write(tmp_path / "a.parquet", S1.drop_columns(["count"])), T1),
        (write(tmp_path / "b.parquet", S2), T2),
    ]

    with pytest.raises(ValueError, match="columns"):
        snapshots_to_audit(snapshots, "id", tmp_path / "out")


def scd2(*values, current=True):
    table = rows(*(row[:6] for row in values))
    table = table.append_column("valid_from", pa.array([row[6] for row in values],
                                                       pa.timestamp("us", tz="UTC")))
    table = table.append_column("valid_to", pa.array([row[7] for row in values],
                                                     pa.timestamp("us", tz="UTC")))
    if current:
        table = table.append_column("is_current", pa.array([row[7] is None for row in values]))
    return table


SCD2 = scd2(
    (1, "ann", 1.5, 1, True, at(1), T1, T2),
    (2, "bob", 0.2, 2, False, None, T1, T3),
    (1, "anna", 1.5, 1, False, at(2), T2, T3),
    (1, "annie", 1.5, 4, False, at(2), T3, None),
    (2, "bob", 1e300, 2, True, at(3), T3, None),
)


def convert_scd2(table, tmp_path, **options):
    path = write(tmp_path / "scd2.parquet", table)
    return scd2_to_audit([path], "id", "valid_from", "valid_to", tmp_path / "out",
                         ignore_columns=["is_current"], **options)


def test_scd2_gives_the_newest_version_of_each_key_as_base(tmp_path):
    result = convert_scd2(SCD2, tmp_path)

    expected = rows((1, "annie", 1.5, 4, False, at(2)), (2, "bob", 1e300, 2, True, at(3)))
    assert pq.read_table(result["base"]).sort_by("id").equals(expected)


def test_scd2_gives_one_audit_row_per_changed_cell_at_valid_from(tmp_path):
    result = convert_scd2(SCD2, tmp_path)

    assert audit_rows(result) == [
        (1, "active", "true", "false", T2),
        (1, "count", "1", "4", T3),
        (1, "name", "ann", "anna", T2),
        (1, "name", "anna", "annie", T3),
        (1, "seen_at", "2025-12-01T00:00:00.123456Z", "2025-12-02T00:00:00.123456Z", T2),
        (2, "active", "false", "true", T3),
        (2, "score", "0.2", "1e+300", T3),
        (2, "seen_at", None, "2025-12-03T00:00:00.123456Z", T3),
    ]
    assert result["report"] == {"versions": 5, "base_rows": 2, "audit_rows": 8,
                                "overlaps": 0, "duplicates": 0}


def test_the_engine_reads_each_scd2_version_in_its_interval(tmp_path):
    engine = build(convert_scd2(SCD2, tmp_path), tmp_path)

    for version in SCD2.to_pylist():
        assert read(engine, version["id"], version["valid_from"]) == expected(version)


def test_a_deleted_scd2_key_keeps_its_last_version_in_the_base(tmp_path):
    table = scd2(
        (1, "ann", 1.5, 1, True, None, T1, T2),
        (1, "anna", 1.5, 1, True, None, T2, T3),
    )

    result = convert_scd2(table, tmp_path)

    assert pq.read_table(result["base"]).to_pylist()[0]["name"] == "anna"
    assert [row[:4] for row in audit_rows(result)] == [(1, "name", "ann", "anna")]


def test_overlapping_scd2_versions_are_logged_and_kept(tmp_path, caplog):
    table = scd2(
        (1, "ann", 1.5, 1, True, None, T1, T3),
        (1, "anna", 1.5, 1, True, None, T2, None),
        (2, "bob", 2.0, 2, True, None, T1, None),
        (2, "bobby", 2.0, 2, True, None, T2, None),
    )

    with caplog.at_level(logging.WARNING, logger="diskgraph.history_inputs"):
        result = convert_scd2(table, tmp_path)

    assert "overlap" in caplog.text
    assert result["report"]["overlaps"] == 2
    assert audit_rows(result) == [(1, "name", "ann", "anna", T2), (2, "name", "bob", "bobby", T2)]


def test_two_scd2_versions_with_one_valid_from_keep_the_later_row(tmp_path, caplog):
    table = scd2(
        (1, "ann", 1.5, 1, True, None, T1, T2),
        (1, "anne", 1.5, 1, True, None, T2, None),
        (1, "anna", 1.5, 1, True, None, T2, None),
    )

    with caplog.at_level(logging.WARNING, logger="diskgraph.history_inputs"):
        result = convert_scd2(table, tmp_path)

    assert "same valid_from" in caplog.text
    assert result["report"]["duplicates"] == 1
    assert audit_rows(result) == [(1, "name", "ann", "anna", T2)]


def test_a_gap_between_scd2_versions_is_refused(tmp_path):
    table = scd2(
        (1, "ann", 1.5, 1, True, None, T1, T2),
        (1, "anna", 1.5, 1, True, None, T3, None),
    )

    with pytest.raises(ValueError, match="gap"):
        convert_scd2(table, tmp_path)
