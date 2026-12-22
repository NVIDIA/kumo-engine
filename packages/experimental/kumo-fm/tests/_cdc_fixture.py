# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared CDC / state-history snapshot fixtures for kumo.fm tests (no SDM dependency)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from kumo.pytorch import api


def _at(second: int) -> datetime:
    return datetime.fromtimestamp(second, tz=timezone.utc)


def _optional_sdm():
    try:
        import sdm
    except ImportError:
        return None
    return sdm


def _write_audit_log(
    path: Path, changes: list[tuple[int, str, str | None, str | None, int]]
) -> Path:
    keys, cols, old, new, changed_at = (list(values) for values in zip(*changes, strict=True))
    pq.write_table(
        pa.table(
            {
                "row_key": pa.array(keys, pa.int64()),
                "field": pa.array(cols, pa.string()),
                "before": pa.array(old, pa.string()),
                "after": pa.array(new, pa.string()),
                "at": pa.array(changed_at, pa.timestamp("s")),
            }
        ),
        path,
    )
    return path


def _find_relation(schema: api.DataSchema, left_table: str, right_table: str) -> str:
    for rel in schema.relations:
        if rel.left_table == left_table and rel.right_table == right_table:
            return rel.name
    raise AssertionError(f"Missing relation {left_table} -> {right_table} in {schema.relations}")


def _build_cdc_snapshot(
    tmp_path: Path, *, cr_temporal: bool = True, include_incidents: bool = True
):
    """Build a versioned ke.Graph snapshot with mutable attributes and nullable/non-nullable mutable FKs.

    Timeline for change_request cr_id=1:
      - [500, 1000): state="open", priority="low", group_id=10 ("group_a"), parent_id=None
      - [1000, 2000): state="in_progress", priority="high", group_id=20 ("group_b"), parent_id=100 ("parent_alpha")
      - [2000, +inf): state="closed", priority="high", group_id=20 ("group_b"), parent_id=100 ("parent_alpha")

    Timeline for change_request cr_id=2:
      - [500, 1500): state="open", priority="medium", group_id=10 ("group_a"), parent_id=None
      - [1500, +inf): state="closed", priority="low", group_id=30 ("group_c"), parent_id=None
    """
    from kumoapi.typing import Stype

    from kumo import engine as kumo

    source = tmp_path / "source"
    source.mkdir(parents=True, exist_ok=True)

    pq.write_table(
        pa.table(
            {
                "group_id": pa.array([10, 20, 30], pa.int64()),
                "name": pa.array(["group_a", "group_b", "group_c"], pa.string()),
            }
        ),
        source / "groups.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "parent_id": pa.array([100], pa.int64()),
                "label": pa.array(["parent_alpha"], pa.string()),
            }
        ),
        source / "parents.parquet",
    )

    cr_cols: dict[str, pa.Array] = {
        "cr_id": pa.array([1, 2], pa.int64()),
        "state": pa.array(["closed", "closed"], pa.string()),
        "priority": pa.array(["high", "low"], pa.string()),
        "group_id": pa.array([20, 30], pa.int64()),
        "parent_id": pa.array([100, None], pa.int64()),
    }
    if cr_temporal:
        cr_cols["created_at"] = pa.array([500, 500], pa.timestamp("s"))
    pq.write_table(pa.table(cr_cols), source / "change_request.parquet")

    audit_path = _write_audit_log(
        source / "audit.parquet",
        [
            (1, "state", "open", "in_progress", 1_000),
            (1, "priority", "low", "high", 1_000),
            (1, "group_id", "10", "20", 1_000),
            (1, "parent_id", None, "100", 1_000),
            (1, "state", "in_progress", "closed", 2_000),
            (2, "state", "open", "closed", 1_500),
            (2, "priority", "medium", "low", 1_500),
            (2, "group_id", "10", "30", 1_500),
        ],
    )

    connector = kumo.FileConnector(root_dir=str(source))
    tables = {
        "groups": kumo.Table.from_source_table(
            connector["groups.parquet"], primary_key="group_id"
        ),
        "parents": kumo.Table.from_source_table(
            connector["parents.parquet"], primary_key="parent_id"
        ),
        "change_request": (
            kumo.Table.from_source_table(
                connector["change_request.parquet"],
                primary_key="cr_id",
                time_column="created_at" if cr_temporal else None,
            )
            .with_column("group_id", stype=Stype.ID)
            .with_column("parent_id", stype=Stype.ID)
        ),
    }
    edges = [
        kumo.Edge(src_table="change_request", fkey="group_id", dst_table="groups"),
        kumo.Edge(src_table="change_request", fkey="parent_id", dst_table="parents"),
    ]

    if include_incidents:
        pq.write_table(
            pa.table(
                {
                    "inc_id": pa.array([1, 2, 3, 4], pa.int64()),
                    "cr_id": pa.array([1, 1, 1, 2], pa.int64()),
                    "occurred_at": pa.array([1_050, 1_400, 1_450, 900], pa.timestamp("s")),
                }
            ),
            source / "incidents.parquet",
        )
        tables["incidents"] = kumo.Table.from_source_table(
            connector["incidents.parquet"],
            primary_key="inc_id",
            time_column="occurred_at",
        ).with_column("cr_id", stype=Stype.ID)
        edges.append(kumo.Edge(src_table="incidents", fkey="cr_id", dst_table="change_request"))

    history = {
        "tables": {
            "change_request": {
                "audit_log": {
                    "paths": [str(audit_path)],
                    "key": "row_key",
                    "column": "field",
                    "old_value": "before",
                    "new_value": "after",
                    "changed_at": "at",
                }
            }
        }
    }

    graph = kumo.Graph(tables=tables, edges=edges)
    snapshot = graph.snapshot(
        history=history,
        history_mode="versions",
        allow_mutable_fkeys=True,
    )
    engine = api.DiskGraphEngine.from_snapshot(snapshot, num_threads=2)
    return snapshot, engine


def _cr_state_table(rows: list[tuple[int, int, str, str, int, int | None]]) -> pa.Table:
    cr_ids, created, states, priorities, groups, parents = (
        list(col) for col in zip(*rows, strict=True)
    )
    return pa.table(
        {
            "cr_id": pa.array(cr_ids, pa.int64()),
            "created_at": pa.array(created, pa.timestamp("s")),
            "state": pa.array(states, pa.string()),
            "priority": pa.array(priorities, pa.string()),
            "group_id": pa.array(groups, pa.int64()),
            "parent_id": pa.array(parents, pa.int64()),
        }
    )


def _build_state_history_snapshot(tmp_path: Path, *, history_kind: str, history_mode: str):
    """Build a Graph.snapshot from dated snapshots (times / snapshot_time) or SCD2."""
    from kumoapi.typing import Stype

    from kumo import engine as kumo

    source = tmp_path / "source"
    source.mkdir(parents=True, exist_ok=True)

    pq.write_table(
        pa.table(
            {
                "group_id": pa.array([10, 20, 30], pa.int64()),
                "name": pa.array(["group_a", "group_b", "group_c"], pa.string()),
            }
        ),
        source / "groups.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "parent_id": pa.array([100], pa.int64()),
                "label": pa.array(["parent_alpha"], pa.string()),
            }
        ),
        source / "parents.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "inc_id": pa.array([1, 2, 3, 4], pa.int64()),
                "cr_id": pa.array([1, 1, 1, 2], pa.int64()),
                "occurred_at": pa.array([1_050, 1_400, 1_450, 900], pa.timestamp("s")),
            }
        ),
        source / "incidents.parquet",
    )

    snapshots = [
        (
            600,
            _cr_state_table(
                [
                    (1, 500, "open", "low", 10, None),
                    (2, 500, "open", "medium", 10, None),
                ]
            ),
        ),
        (
            1_000,
            _cr_state_table(
                [
                    (1, 500, "in_progress", "high", 20, 100),
                    (2, 500, "open", "medium", 10, None),
                ]
            ),
        ),
        (
            1_500,
            _cr_state_table(
                [
                    (1, 500, "in_progress", "high", 20, 100),
                    (2, 500, "closed", "low", 30, None),
                ]
            ),
        ),
        (
            2_000,
            _cr_state_table(
                [
                    (1, 500, "closed", "high", 20, 100),
                    (2, 500, "closed", "low", 30, None),
                ]
            ),
        ),
    ]
    pq.write_table(snapshots[-1][1], source / "change_request.parquet")

    if history_kind == "snapshots_times":
        paths = []
        times = []
        for idx, (sec, tbl) in enumerate(snapshots):
            path = source / f"cr_snap_{idx}.parquet"
            pq.write_table(tbl, path)
            paths.append(str(path))
            times.append(_at(sec).isoformat())
        table_history: dict[str, object] = {
            "snapshots": {"paths": paths, "times": times}
        }
    elif history_kind == "snapshots_column":
        stacked = pa.concat_tables(
            [
                tbl.append_column(
                    "snapshot_ts", pa.array([sec] * tbl.num_rows, pa.timestamp("s"))
                )
                for sec, tbl in snapshots
            ]
        )
        stacked_path = source / "cr_stacked.parquet"
        pq.write_table(stacked, stacked_path)
        table_history = {
            "snapshots": {
                "paths": [str(stacked_path)],
                "snapshot_time": "snapshot_ts",
            }
        }
    elif history_kind == "scd2":
        scd2_rows = _cr_state_table(
            [
                (1, 500, "open", "low", 10, None),
                (1, 500, "in_progress", "high", 20, 100),
                (1, 500, "closed", "high", 20, 100),
                (2, 500, "open", "medium", 10, None),
                (2, 500, "closed", "low", 30, None),
            ]
        )
        valid_from = [600, 1_000, 2_000, 600, 1_500]
        valid_to = [1_000, 2_000, None, 1_500, None]
        scd2_table = (
            scd2_rows.append_column(
                "valid_from", pa.array(valid_from, pa.timestamp("s"))
            )
            .append_column("valid_to", pa.array(valid_to, pa.timestamp("s")))
            .append_column(
                "is_current", pa.array([vt is None for vt in valid_to], pa.bool_())
            )
        )
        scd2_path = source / "cr_scd2.parquet"
        pq.write_table(scd2_table, scd2_path)
        table_history = {
            "scd2": {
                "paths": [str(scd2_path)],
                "valid_from": "valid_from",
                "valid_to": "valid_to",
                "ignore_columns": ["is_current"],
            }
        }
    else:
        raise ValueError(f"Unsupported history_kind: {history_kind!r}")

    connector = kumo.FileConnector(root_dir=str(source))
    tables = {
        "groups": kumo.Table.from_source_table(
            connector["groups.parquet"], primary_key="group_id"
        ),
        "parents": kumo.Table.from_source_table(
            connector["parents.parquet"], primary_key="parent_id"
        ),
        "change_request": (
            kumo.Table.from_source_table(
                connector["change_request.parquet"],
                primary_key="cr_id",
                time_column="created_at",
            )
            .with_column("group_id", stype=Stype.ID)
            .with_column("parent_id", stype=Stype.ID)
        ),
        "incidents": kumo.Table.from_source_table(
            connector["incidents.parquet"],
            primary_key="inc_id",
            time_column="occurred_at",
        ).with_column("cr_id", stype=Stype.ID),
    }
    edges = [
        kumo.Edge(src_table="change_request", fkey="group_id", dst_table="groups"),
        kumo.Edge(src_table="change_request", fkey="parent_id", dst_table="parents"),
        kumo.Edge(src_table="incidents", fkey="cr_id", dst_table="change_request"),
    ]
    graph = kumo.Graph(tables=tables, edges=edges)
    snapshot = graph.snapshot(
        history={"tables": {"change_request": table_history}},
        history_mode=history_mode,
        allow_mutable_fkeys=True,
    )
    engine = api.DiskGraphEngine.from_snapshot(snapshot, num_threads=2)
    return snapshot, engine
