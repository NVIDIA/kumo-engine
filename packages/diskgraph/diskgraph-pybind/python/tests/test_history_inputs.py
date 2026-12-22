# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import diskgraph
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

NEW_ROW = "a key with no base row: versions only change existing rows"
LAST_VALUE_MISMATCH = "the last new_value differs from the stored row"
END_TIME = "an end-time change deletes or restores the row, which versions never do"
DUPLICATE_CELL_TIME = "two changes of one cell at one changed_at"
NEW_COLUMN = "a column not in the table: versions only change its columns"
COLUMN_MISMATCH = "the stored row columns differ from the config columns"
FOREIGN_KEY = "a foreign-key change moves edges"

AUDIT_ROLES = {
    "key": "row_key",
    "column": "field",
    "old_value": "before",
    "new_value": "after",
    "changed_at": "at",
}

TS_US = pa.timestamp("us", tz="UTC")
T1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
T2 = datetime(2026, 2, 1, tzinfo=timezone.utc)
T3 = datetime(2026, 3, 1, tzinfo=timezone.utc)

SCHEMA = pa.schema([
    ("id", pa.int64()),
    ("name", pa.string()),
    ("score", pa.float64()),
    ("count", pa.int64()),
    ("active", pa.bool_()),
    ("seen_at", TS_US),
])


def micros(moment: datetime) -> int:
    return int(moment.timestamp()) * 1_000_000


def at(day: int) -> datetime:
    return datetime(2025, 12, day, 0, 0, 0, 123456, tzinfo=timezone.utc)


def rows(*values) -> pa.Table:
    return pa.Table.from_pylist(
        [dict(zip(SCHEMA.names, row)) for row in values], schema=SCHEMA
    )


def write(path: Path, table: pa.Table) -> Path:
    pq.write_table(table, path)
    return path


def users_config(base: Path, *, timestamp_unit: str = "microseconds") -> str:
    return json.dumps({
        "dataset_name": "inputs",
        "num_shards": 2,
        "timestamp_unit": timestamp_unit,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "name", "ingested_dtype": "string", "semantic_type": "categorical"},
                {"name": "score", "ingested_dtype": "float64"},
                {"name": "count", "ingested_dtype": "int64"},
                {"name": "active", "ingested_dtype": "bool"},
                {"name": "seen_at", "ingested_dtype": "timestamp"},
            ],
            "source": {"type": "parquet", "paths": [str(base)]},
        }],
    })


def snapshots_spec(
    paths: Sequence[Path],
    *,
    times: Sequence[datetime] | None = None,
    snapshot_time: str | None = None,
    ignore_columns: Sequence[str] | None = None,
    table: str = "users",
) -> str:
    body: dict = {"paths": [str(p) for p in paths]}
    if times is not None:
        body["times"] = [t.isoformat() for t in times]
    if snapshot_time is not None:
        body["snapshot_time"] = snapshot_time
    if ignore_columns is not None:
        body["ignore_columns"] = list(ignore_columns)
    return json.dumps({"tables": {table: {"snapshots": body}}})


def scd2_spec(
    path: Path,
    *,
    valid_from: str = "valid_from",
    valid_to: str = "valid_to",
    ignore_columns: Sequence[str] | None = ("is_current",),
    table: str = "users",
) -> str:
    body: dict = {
        "paths": [str(path)],
        "valid_from": valid_from,
        "valid_to": valid_to,
    }
    if ignore_columns is not None:
        body["ignore_columns"] = list(ignore_columns)
    return json.dumps({"tables": {table: {"scd2": body}}})


def refusal(error) -> tuple[str, dict]:
    first, report = str(error.value).split("\n", 1)
    return first, json.loads(report)


def assert_refused(
    cfg: str,
    spec: str,
    out: Path,
    reason: str,
    *,
    mode: str = "versions",
    **kwargs,
) -> None:
    with pytest.raises(diskgraph.DiskgraphDataError) as err:
        diskgraph.ingest_with_history(cfg, spec, str(out), mode=mode, **kwargs)
    assert reason in refusal(err)[0]


def _find_rel(engine: diskgraph.SamplerEngine, src: str, dst: str) -> str:
    for rel in json.loads(engine.get_type_mapping())["edge_relations"]:
        if rel["src_type"] == src and rel["dst_type"] == dst:
            return rel["name"]
    raise AssertionError(f"no relation {src} -> {dst}")


def _sample_feats(
    engine: diskgraph.SamplerEngine,
    seeds: dict[str, list[int]],
    plan: dict,
    seed_ts: dict[str, list[int]],
    *,
    unit: diskgraph.TimeUnit = diskgraph.TimeUnit.Microseconds,
) -> dict[str, pa.Table]:
    ntypes = json.loads(engine.get_type_mapping())["node_types"]
    batches: dict[str, list[pa.RecordBatch]] = {}
    for ev in engine.sample(
        seeds,
        json.dumps(plan),
        fused=True,
        seed_timestamps=seed_ts,
        swap_edge_direction=False,
        seed_timestamp_unit=unit,
    ):
        if ev["type"] == "feature":
            batches.setdefault(ntypes[ev["type_id"]], []).append(ev["batch"])
    return {k: pa.Table.from_batches(v) for k, v in batches.items()}


def _pit_plan(*layers: tuple[str, str]) -> dict:
    return {
        "layers": [
            {
                "fanouts": {
                    rel: {
                        "fanout": 1,
                        "mode": "temporal_most_recent",
                        "absent_key_policy": policy,
                    }
                },
                "default_fanout": None,
            }
            for rel, policy in layers
        ]
    }


def read_row(
    engine: diskgraph.SamplerEngine,
    mode: str,
    pk: int,
    anchor: datetime,
    columns: list[str] | None = None,
) -> tuple:
    cols = columns or SCHEMA.names[1:]
    nid = engine.lookup_node_ids("users", pa.array([pk], pa.int64()))[0]
    if mode == "versions":
        events = engine.fetch_features([{
            "node_type": "users",
            "node_ids": [nid],
            "feature_names": cols,
            "anchor_time": micros(anchor),
        }])
        batches = [ev["batch"] for ev in events if ev["type"] == "feature"]
        row = pa.Table.from_batches(batches).to_pylist()[0]
        return tuple(row[name] for name in cols)

    rel = _find_rel(engine, "users", "users__events")
    feats = _sample_feats(
        engine,
        {"users": [nid]},
        _pit_plan((rel, "reject_plan")),
        {"users": [micros(anchor)]},
        unit=diskgraph.TimeUnit.Microseconds,
    )
    merged: dict = {}
    for tbl_name in ("users", "users__events"):
        if tbl_name in feats:
            merged.update(feats[tbl_name].to_pylist()[0])
    return tuple(merged[name] for name in cols)


def expected(row: dict, columns: list[str] | None = None) -> tuple:
    cols = columns or SCHEMA.names[1:]
    seen_at = row.get("seen_at")
    seen_at_naive = seen_at.replace(tzinfo=None) if seen_at is not None else None
    return tuple(seen_at_naive if name == "seen_at" else row[name] for name in cols)


def assert_all_versions(
    engine: diskgraph.SamplerEngine,
    mode: str,
    versions: Sequence[tuple[pa.Table, datetime]],
) -> None:
    for table, moment in versions:
        for row in table.to_pylist():
            assert read_row(engine, mode, row["id"], moment) == expected(row)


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


def scd2(*values, current: bool = True) -> pa.Table:
    table = rows(*(row[:6] for row in values))
    table = table.append_column("valid_from", pa.array([row[6] for row in values], TS_US))
    table = table.append_column("valid_to", pa.array([row[7] for row in values], TS_US))
    if current:
        table = table.append_column(
            "is_current", pa.array([row[7] is None for row in values])
        )
    return table


SCD2 = scd2(
    (1, "ann", 1.5, 1, True, at(1), T1, T2),
    (2, "bob", 0.2, 2, False, None, T1, T3),
    (1, "anna", 1.5, 1, False, at(2), T2, T3),
    (1, "annie", 1.5, 4, False, at(2), T3, None),
    (2, "bob", 1e300, 2, True, at(3), T3, None),
)
SCD2_BASE = rows(
    (1, "annie", 1.5, 4, False, at(2)),
    (2, "bob", 1e300, 2, True, at(3)),
)


@pytest.mark.parametrize("mode", ["versions", "event_table"])
@pytest.mark.parametrize("tz", ["UTC", None])
def test_dated_snapshots_times_read_each_version(tmp_path: Path, mode: str, tz: str | None):
    stamp = pa.timestamp("us", tz=tz)
    tables = [
        table.set_column(5, "seen_at", table["seen_at"].cast(stamp))
        for table in (S1, S2, S3)
    ]
    base = write(tmp_path / "base.parquet", tables[-1])
    # Deliberately supply paths/times out of chronological order.
    p3 = write(tmp_path / "s3.parquet", tables[2])
    p1 = write(tmp_path / "s1.parquet", tables[0])
    p2 = write(tmp_path / "s2.parquet", tables[1])
    spec = snapshots_spec([p3, p1, p2], times=[T3, T1, T2])
    idx = tmp_path / f"idx_{mode}_{tz}"
    res = json.loads(
        diskgraph.ingest_with_history(users_config(base), spec, str(idx), mode=mode)
    )
    if mode == "versions":
        assert res["versions"]["status"] == "ok"
        assert res["versions"]["tables"] == {"users": {"changes": 9, "nodes": 2}}
    else:
        assert res["event_tables"]["status"] == "ok"
        assert res["event_tables"]["tables"]["users"]["event_table"] == "users__events"

    assert_all_versions(diskgraph.SamplerEngine(str(idx)), mode, list(zip(tables, (T1, T2, T3))))


def test_dated_snapshots_direct_build_versions_and_materialize_event_tables(tmp_path: Path):
    base = write(tmp_path / "base.parquet", S3)
    paths = [write(tmp_path / f"s{i}.parquet", tbl) for i, tbl in enumerate((S1, S2, S3), 1)]
    spec = snapshots_spec(paths, times=[T1, T2, T3])
    versions = ((S1, T1), (S2, T2), (S3, T3))

    ver_dir = tmp_path / "ver_idx"
    diskgraph.ingest(users_config(base), str(ver_dir))
    bv_report = json.loads(diskgraph.build_versions(str(ver_dir), spec))
    assert bv_report["status"] == "ok"
    assert bv_report["tables"] == {"users": {"changes": 9, "nodes": 2}}
    assert_all_versions(diskgraph.SamplerEngine(str(ver_dir)), "versions", versions)

    mat = json.loads(
        diskgraph.materialize_event_tables(users_config(base), spec, str(tmp_path / "ev_parquet"))
    )
    assert mat["report"]["status"] == "ok"
    assert mat["report"]["tables"]["users"]["event_table"] == "users__events"
    ev_idx = tmp_path / "ev_idx"
    diskgraph.ingest(json.dumps(mat["config"]), str(ev_idx))
    assert_all_versions(diskgraph.SamplerEngine(str(ev_idx)), "event_table", versions)


@pytest.mark.parametrize("mode", ["versions", "event_table"])
def test_snapshots_with_snapshot_time_column_and_ignore_columns(tmp_path: Path, mode: str):
    base = write(tmp_path / "base.parquet", S3)
    stacked = pa.concat_tables([
        table.append_column("snap_ts", pa.array([moment] * table.num_rows, TS_US))
        .append_column("etl_batch", pa.array([batch_id] * table.num_rows, pa.int64()))
        for batch_id, (table, moment) in enumerate([(S1, T1), (S2, T2), (S3, T3)], start=1)
    ])
    # Deliberately vary column order and ignore both an extra column and a base column.
    stacked = stacked.select(
        ["snap_ts", "etl_batch", "count", "id", "name", "seen_at", "active", "score"]
    )
    snap_path = write(tmp_path / "stacked.parquet", stacked)
    spec = snapshots_spec(
        [snap_path], snapshot_time="snap_ts", ignore_columns=["etl_batch", "count"]
    )
    idx = tmp_path / f"idx_{mode}"
    res = json.loads(
        diskgraph.ingest_with_history(users_config(base), spec, str(idx), mode=mode)
    )
    if mode == "versions":
        # `count` is ignored, so 8 changes instead of 9.
        assert res["versions"]["tables"] == {"users": {"changes": 8, "nodes": 2}}
    else:
        assert "count" not in res["event_tables"]["tables"]["users"]["mutated_columns"]

    engine = diskgraph.SamplerEngine(str(idx))
    tracked = ["name", "score", "active", "seen_at"]
    for table, moment in ((S1, T1), (S2, T2), (S3, T3)):
        for row in table.to_pylist():
            assert read_row(engine, mode, row["id"], moment, tracked) == expected(row, tracked)
            # `count` was ignored so it stays at its base (S3) value across all anchors.
            base_count = 4 if row["id"] == 1 else 2
            assert read_row(engine, mode, row["id"], moment, ["count"]) == (base_count,)


@pytest.mark.parametrize("mode", ["versions", "event_table"])
def test_scd2_reads_each_version_in_its_interval(tmp_path: Path, mode: str):
    base = write(tmp_path / "base.parquet", SCD2_BASE)
    spec = scd2_spec(write(tmp_path / "scd2.parquet", SCD2))
    idx = tmp_path / f"scd2_{mode}"
    res = json.loads(
        diskgraph.ingest_with_history(users_config(base), spec, str(idx), mode=mode)
    )
    if mode == "versions":
        assert res["versions"]["status"] == "ok"
        assert res["versions"]["tables"] == {"users": {"changes": 8, "nodes": 2}}
    else:
        assert res["event_tables"]["status"] == "ok"
        ev_tbl = {t["name"]: t for t in res["config"]["tables"]}["users__events"]
        assert ev_tbl["create_time"] == "valid_from"

    engine = diskgraph.SamplerEngine(str(idx))
    for version in SCD2.to_pylist():
        assert read_row(engine, mode, version["id"], version["valid_from"]) == expected(version)


def test_scd2_direct_build_versions_and_materialize_event_tables(tmp_path: Path):
    base = write(tmp_path / "base.parquet", SCD2_BASE)
    spec = scd2_spec(write(tmp_path / "scd2.parquet", SCD2))

    ver_dir = tmp_path / "ver_idx"
    diskgraph.ingest(users_config(base), str(ver_dir))
    bv_report = json.loads(diskgraph.build_versions(str(ver_dir), spec))
    assert bv_report["status"] == "ok"
    assert bv_report["tables"] == {"users": {"changes": 8, "nodes": 2}}

    mat = json.loads(
        diskgraph.materialize_event_tables(users_config(base), spec, str(tmp_path / "ev_out"))
    )
    assert mat["report"]["status"] == "ok"
    assert mat["report"]["tables"]["users"]["event_table"] == "users__events"


@pytest.mark.parametrize("mode", ["versions", "event_table"])
def test_scd2_overlaps_and_duplicate_valid_from_are_handled(tmp_path: Path, mode: str):
    base = write(
        tmp_path / "base.parquet",
        rows((1, "anna", 1.5, 1, True, None), (2, "bobby", 2.0, 2, True, None)),
    )
    # Key 1 has duplicate valid_from=T2 (later row "anna" kept) and overlap on T1..T3.
    # Key 2 has open-ended overlap on T1..None then T2..None.
    table = scd2(
        (1, "ann", 1.5, 1, True, None, T1, T3),
        (1, "anne", 1.5, 1, True, None, T2, None),
        (1, "anna", 1.5, 1, True, None, T2, None),
        (2, "bob", 2.0, 2, True, None, T1, None),
        (2, "bobby", 2.0, 2, True, None, T2, None),
    )
    spec = scd2_spec(write(tmp_path / "scd2_overlap.parquet", table))
    idx = tmp_path / f"overlap_{mode}"
    diskgraph.ingest_with_history(users_config(base), spec, str(idx), mode=mode)
    engine = diskgraph.SamplerEngine(str(idx))
    assert read_row(engine, mode, 1, T1, ["name"]) == ("ann",)
    assert read_row(engine, mode, 1, T2, ["name"]) == ("anna",)
    assert read_row(engine, mode, 2, T1, ["name"]) == ("bob",)
    assert read_row(engine, mode, 2, T2, ["name"]) == ("bobby",)


@pytest.mark.parametrize("mode", ["versions", "event_table"])
def test_mixed_per_table_history_kinds_in_one_spec(tmp_path: Path, mode: str):
    users_p = write(
        tmp_path / "users.parquet",
        pa.table({"id": pa.array([1, 2], pa.int64()), "tier": ["gold", "silver"]}),
    )
    items_p = write(
        tmp_path / "items.parquet",
        pa.table({
            "id": pa.array([10, 20], pa.int64()),
            "price": pa.array([25.0, 5.0], pa.float64()),
        }),
    )
    stores_p = write(
        tmp_path / "stores.parquet",
        pa.table({"id": pa.array([100], pa.int64()), "region": ["west"]}),
    )

    audit_p = write(
        tmp_path / "users_audit.parquet",
        pa.table({
            "row_key": pa.array([1], pa.int64()),
            "field": ["tier"],
            "before": ["bronze"],
            "after": ["gold"],
            "at": pa.array([1_000], pa.timestamp("s")),
        }),
    )
    items_snap = write(
        tmp_path / "items_snaps.parquet",
        pa.table({
            "id": pa.array([10, 10], pa.int64()),
            "price": pa.array([15.0, 25.0], pa.float64()),
            "snap_ts": pa.array([1_000, 2_000], pa.timestamp("s")),
        }),
    )
    stores_scd2 = write(
        tmp_path / "stores_scd2.parquet",
        pa.table({
            "id": pa.array([100, 100], pa.int64()),
            "region": ["east", "west"],
            "vf": pa.array([500, 1_500], pa.timestamp("s")),
            "vt": pa.array([1_500, None], pa.timestamp("s")),
        }),
    )

    def _tbl(name: str, path: Path, col: dict) -> dict:
        return {
            "name": name,
            "primary_key": "id",
            "columns": [{"name": "id", "ingested_dtype": "int64"}, col],
            "source": {"type": "parquet", "paths": [str(path)]},
        }

    cfg = json.dumps({
        "dataset_name": "mixed",
        "num_shards": 2,
        "tables": [
            _tbl("users", users_p, {
                "name": "tier", "ingested_dtype": "string", "semantic_type": "categorical"
            }),
            _tbl("items", items_p, {"name": "price", "ingested_dtype": "float64"}),
            _tbl("stores", stores_p, {
                "name": "region", "ingested_dtype": "string", "semantic_type": "categorical"
            }),
        ],
    })
    spec = json.dumps({
        "tables": {
            "users": {"audit_log": {"paths": [str(audit_p)], **AUDIT_ROLES}},
            "items": {"snapshots": {"paths": [str(items_snap)], "snapshot_time": "snap_ts"}},
            "stores": {"scd2": {"paths": [str(stores_scd2)], "valid_from": "vf", "valid_to": "vt"}},
        }
    })
    idx = tmp_path / f"mixed_{mode}"
    res = json.loads(diskgraph.ingest_with_history(cfg, spec, str(idx), mode=mode))
    section = "versions" if mode == "versions" else "event_tables"
    assert set(res[section]["tables"].keys()) == {"users", "items", "stores"}

    engine = diskgraph.SamplerEngine(str(idx))

    def fetch_col(table: str, pk: int, col: str, tau: int):
        nid = engine.lookup_node_ids(table, pa.array([pk], pa.int64()))[0]
        if mode == "versions":
            events = engine.fetch_features([{
                "node_type": table,
                "node_ids": [nid],
                "feature_names": [col],
                "anchor_time": tau,
            }])
            batches = [ev["batch"] for ev in events if ev["type"] == "feature"]
            return pa.Table.from_batches(batches).column(col).to_pylist()[0]
        ev_tbl = f"{table}__events"
        feats = _sample_feats(
            engine,
            {table: [nid]},
            _pit_plan((_find_rel(engine, table, ev_tbl), "reject_plan")),
            {table: [tau]},
            unit=diskgraph.TimeUnit.Seconds,
        )
        return feats[ev_tbl].column(col).to_pylist()[0]

    assert fetch_col("users", 1, "tier", 999) == "bronze"
    assert fetch_col("users", 1, "tier", 1_000) == "gold"
    assert fetch_col("items", 10, "price", 1_500) == 15.0
    assert fetch_col("items", 10, "price", 2_000) == 25.0
    assert fetch_col("stores", 100, "region", 1_000) == "east"
    assert fetch_col("stores", 100, "region", 1_500) == "west"


@pytest.mark.parametrize("kind", ["snapshots_times", "snapshots_col", "scd2"])
@pytest.mark.parametrize("mode", ["versions", "event_table"])
def test_mutable_foreign_keys_refused_unless_enabled(tmp_path: Path, kind: str, mode: str):
    groups_p = write(
        tmp_path / "groups.parquet",
        pa.table({"id": pa.array([10, 20], pa.int64()), "name": ["Group A", "Group B"]}),
    )

    def _tickets(group_ids: list[int]) -> pa.Table:
        return pa.table({
            "id": pa.array([1, 2], pa.int64()),
            "created_at": pa.array([500, 500], pa.timestamp("s")),
            "assignment_group": pa.array(group_ids, pa.int64()),
            "title": ["t1", "t2"],
        })

    v1, v2 = _tickets([10, 10]), _tickets([20, 10])
    tickets_p = write(tmp_path / "tickets.parquet", v2)
    cfg = json.dumps({
        "dataset_name": f"mfk_{kind}_{mode}",
        "num_shards": 2,
        "tables": [
            {
                "name": "groups",
                "primary_key": "id",
                "columns": [
                    {"name": "id", "ingested_dtype": "int64"},
                    {"name": "name", "ingested_dtype": "string", "semantic_type": "categorical"},
                ],
                "source": {"type": "parquet", "paths": [str(groups_p)]},
            },
            {
                "name": "tickets",
                "primary_key": "id",
                "create_time": "created_at",
                "columns": [
                    {"name": "id", "ingested_dtype": "int64"},
                    {"name": "created_at", "ingested_dtype": "timestamp"},
                    {"name": "assignment_group", "ingested_dtype": "int64"},
                    {"name": "title", "ingested_dtype": "string"},
                ],
                "fkeys": [{
                    "src_column": "assignment_group",
                    "dst_table": "groups",
                    "reverse": {
                        "time": {"table": "tickets", "column": "created_at", "unit": "s"}
                    },
                }],
                "source": {"type": "parquet", "paths": [str(tickets_p)]},
            },
        ],
    })

    if kind == "snapshots_times":
        s1 = write(tmp_path / "t_s1.parquet", v1)
        s2 = write(tmp_path / "t_s2.parquet", v2)
        spec = snapshots_spec(
            [s1, s2],
            times=[
                datetime.fromtimestamp(1_000, tz=timezone.utc),
                datetime.fromtimestamp(2_000, tz=timezone.utc),
            ],
            table="tickets",
        )
    elif kind == "snapshots_col":
        stacked = pa.concat_tables([
            v1.append_column("snap_ts", pa.array([1_000, 1_000], pa.timestamp("s"))),
            v2.append_column("snap_ts", pa.array([2_000, 2_000], pa.timestamp("s"))),
        ])
        spec = snapshots_spec(
            [write(tmp_path / "t_stacked.parquet", stacked)],
            snapshot_time="snap_ts",
            table="tickets",
        )
    else:
        scd2_tbl = pa.concat_tables([
            v1.append_column("vf", pa.array([1_000, 1_000], pa.timestamp("s")))
              .append_column("vt", pa.array([2_000, None], pa.timestamp("s"))),
            v2.slice(0, 1)
              .append_column("vf", pa.array([2_000], pa.timestamp("s")))
              .append_column("vt", pa.array([None], pa.timestamp("s"))),
        ])
        spec = scd2_spec(
            write(tmp_path / "t_scd2.parquet", scd2_tbl),
            valid_from="vf",
            valid_to="vt",
            ignore_columns=None,
            table="tickets",
        )

    assert_refused(
        cfg,
        spec,
        tmp_path / f"refused_{kind}_{mode}",
        FOREIGN_KEY,
        mode=mode,
        allow_mutable_fkeys=False,
    )

    ok_dir = tmp_path / f"ok_{kind}_{mode}"
    diskgraph.ingest_with_history(cfg, spec, str(ok_dir), mode=mode, allow_mutable_fkeys=True)
    engine = diskgraph.SamplerEngine(str(ok_dir))
    t1_nid, t2_nid = engine.lookup_node_ids("tickets", pa.array([1, 2], pa.int64()))

    if mode == "versions":
        plan = _pit_plan((_find_rel(engine, "tickets", "groups"), "uniform_fallback"))
    else:
        plan = _pit_plan(
            (_find_rel(engine, "tickets", "tickets__events"), "reject_plan"),
            (_find_rel(engine, "tickets__events", "groups"), "uniform_fallback"),
        )

    def group_at(nid: int, tau: int) -> tuple[int, str]:
        g = _sample_feats(
            engine,
            {"tickets": [nid]},
            plan,
            {"tickets": [tau]},
            unit=diskgraph.TimeUnit.Seconds,
        )["groups"]
        return (g["id"][0].as_py(), g["name"][0].as_py())

    assert group_at(t1_nid, 1_500) == (10, "Group A")
    assert group_at(t1_nid, 2_500) == (20, "Group B")
    assert group_at(t2_nid, 1_500) == (10, "Group A")
    assert group_at(t2_nid, 2_500) == (10, "Group A")


@pytest.mark.parametrize("mode", ["versions", "event_table"])
def test_refuses_new_row_for_deleted_key_in_snapshots_and_scd2(tmp_path: Path, mode: str):
    # Base table only has key 1; history also references deleted key 2 -> NEW_ROW.
    cfg = users_config(write(tmp_path / "base.parquet", rows((1, "annie", 1.5, 4, False, at(2)))))
    paths = [write(tmp_path / f"s{i}.parquet", tbl) for i, tbl in enumerate((S1, S2, S3), 1)]
    assert_refused(
        cfg, snapshots_spec(paths, times=[T1, T2, T3]), tmp_path / f"snap_nr_{mode}", NEW_ROW,
        mode=mode,
    )
    assert_refused(
        cfg, scd2_spec(write(tmp_path / "scd2.parquet", SCD2)), tmp_path / f"scd2_nr_{mode}",
        NEW_ROW, mode=mode,
    )


@pytest.mark.parametrize("mode", ["versions", "event_table"])
def test_refuses_last_value_mismatch_in_snapshots_and_scd2(tmp_path: Path, mode: str):
    # Base has "wrong_name" for key 1 while latest snapshot / scd2 has "annie".
    cfg = users_config(write(
        tmp_path / "bad_base.parquet",
        rows((1, "wrong_name", 1.5, 4, False, at(2)), (2, "bob", 1e-50, 2, True, at(3))),
    ))
    snap = snapshots_spec(
        [write(tmp_path / "s1.parquet", S1), write(tmp_path / "s3.parquet", S3)],
        times=[T1, T3],
    )
    assert_refused(cfg, snap, tmp_path / f"snap_lmm_{mode}", LAST_VALUE_MISMATCH, mode=mode)
    assert_refused(
        cfg, scd2_spec(write(tmp_path / "scd2.parquet", SCD2)), tmp_path / f"scd2_lmm_{mode}",
        LAST_VALUE_MISMATCH, mode=mode,
    )


@pytest.mark.parametrize("mode", ["versions", "event_table"])
def test_refuses_timeline_gaps_deletes_duplicates_and_schema_mismatches(tmp_path: Path, mode: str):
    cfg = users_config(write(tmp_path / "base.parquet", S3))

    # 1. Key comes back after disappearing in an intermediate snapshot -> END_TIME.
    reappear = snapshots_spec(
        [
            write(tmp_path / "reappear_a.parquet", rows((1, "ann", 1.5, 1, True, at(1)))),
            write(tmp_path / "reappear_b.parquet", rows((2, "bob", 1e300, 2, False, at(3)))),
            write(tmp_path / "reappear_c.parquet", S3),
        ],
        times=[T1, T2, T3],
    )
    assert_refused(cfg, reappear, tmp_path / f"reappear_{mode}", END_TIME, mode=mode)

    # 2. Key present in older snapshot but missing from latest snapshot -> END_TIME.
    missing_latest = snapshots_spec(
        [
            write(tmp_path / "s1_m.parquet", S1),
            write(tmp_path / "last_missing.parquet", rows((1, "annie", 1.5, 4, False, at(2)))),
        ],
        times=[T1, T3],
    )
    assert_refused(cfg, missing_latest, tmp_path / f"missing_latest_{mode}", END_TIME, mode=mode)

    # 3. Gap between two SCD2 versions -> END_TIME.
    gap_tbl = scd2(
        (1, "ann", 1.5, 1, True, at(1), T1, T2),
        (1, "annie", 1.5, 4, False, at(2), T3, None),
    )
    assert_refused(
        cfg, scd2_spec(write(tmp_path / "scd2_gap.parquet", gap_tbl)),
        tmp_path / f"gap_{mode}", END_TIME, mode=mode,
    )

    # 4. Duplicate key in a single snapshot -> DUPLICATE_CELL_TIME.
    dup_tbl = rows(
        (1, "ann", 1.5, 1, True, at(1)),
        (1, "annie", 1.5, 4, False, at(2)),
    )
    assert_refused(
        cfg, snapshots_spec([write(tmp_path / "dup.parquet", dup_tbl)], times=[T3]),
        tmp_path / f"dup_{mode}", DUPLICATE_CELL_TIME, mode=mode,
    )

    # 5. Unexpected extra column not in ignore_columns -> NEW_COLUMN.
    extra_path = write(
        tmp_path / "extra.parquet",
        S3.append_column("unexpected", pa.array([1, 2], pa.int64())),
    )
    assert_refused(
        cfg, snapshots_spec([extra_path], times=[T3]),
        tmp_path / f"extra_{mode}", NEW_COLUMN, mode=mode,
    )

    # 6. Missing base column in snapshot -> COLUMN_MISMATCH.
    missing_col_path = write(tmp_path / "missing_col.parquet", S3.drop_columns(["count"]))
    assert_refused(
        cfg, snapshots_spec([missing_col_path], times=[T3]),
        tmp_path / f"missing_col_{mode}", COLUMN_MISMATCH, mode=mode,
    )


@pytest.mark.parametrize(
    "bad_table_spec, match",
    [
        ({"snapshots": {"paths": ["a.parquet"], "times": []}}, "one time per path"),
        (
            {
                "snapshots": {
                    "paths": ["a.parquet", "b.parquet"],
                    "times": [T1.isoformat(), T1.isoformat()],
                }
            },
            "duplicate timestamp",
        ),
        (
            {
                "snapshots": {
                    "paths": ["a.parquet"],
                    "snapshot_time": "ts",
                    "times": [T1.isoformat()],
                }
            },
            "not both",
        ),
        ({"snapshots": {"paths": ["a.parquet"]}}, "either 'snapshot_time' or 'times'"),
        ({"scd2": {"paths": ["a.parquet"], "valid_from": "vf", "valid_to": "vf"}}, "distinct"),
    ],
)
def test_invalid_snapshot_or_scd2_specs_raise_config_error(
    tmp_path: Path, bad_table_spec: dict, match: str
):
    base = write(tmp_path / "base.parquet", S3)
    spec = json.dumps({"tables": {"users": bad_table_spec}})
    with pytest.raises(diskgraph.DiskgraphConfigError, match=match):
        diskgraph.ingest_with_history(users_config(base), spec, str(tmp_path / "idx"))
