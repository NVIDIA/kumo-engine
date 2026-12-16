# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end CDC / temporal history + ExternalTarget tests for kumo.fm."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_native_json import assert_payload_matches_tables

from kumo import fm, settings
from kumo.pytorch import api

kumo = pytest.importorskip("kumo.engine")
sdm = pytest.importorskip("sdm")
from kumoapi.typing import Stype  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/local_sdm"))
from adapter import arrow_to_sdm  # noqa: E402


def _at(second: int) -> datetime:
    return datetime.fromtimestamp(second, tz=timezone.utc)


def _write_audit_log(path: Path, changes: list[tuple[int, str, str | None, str | None, int]]) -> Path:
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


def _build_cdc_snapshot(tmp_path: Path, *, cr_temporal: bool = True, include_incidents: bool = True):
    """Build a versioned ke.Graph snapshot with mutable attributes and nullable/non-nullable mutable FKs.

    Timeline for change_request cr_id=1:
      - [500, 1000): state="open", priority="low", group_id=10 ("group_a"), parent_id=None
      - [1000, 2000): state="in_progress", priority="high", group_id=20 ("group_b"), parent_id=100 ("parent_alpha")
      - [2000, +inf): state="closed", priority="high", group_id=20 ("group_b"), parent_id=100 ("parent_alpha")

    Timeline for change_request cr_id=2:
      - [500, 1500): state="open", priority="medium", group_id=10 ("group_a"), parent_id=None
      - [1500, +inf): state="closed", priority="low", group_id=30 ("group_c"), parent_id=None
    """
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
        "groups": kumo.Table.from_source_table(connector["groups.parquet"], primary_key="group_id"),
        "parents": kumo.Table.from_source_table(connector["parents.parquet"], primary_key="parent_id"),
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


def test_cdc_computed_target_pit_attributes_mutable_fks_and_sdm(tmp_path):
    """Computed Aggregate target + PIT entity attributes + mutable FKs (including NULL -> non-NULL)
    into NON_TEMPORAL lookup tables + same entity at t_before and t_after in one batch -> sdm.RelatedTables.
    """
    previous = settings.scratch_dir()
    kumo.configure(scratch_dir=tmp_path / "root")
    try:
        _, engine = _build_cdc_snapshot(tmp_path, cr_temporal=True, include_incidents=True)
        assert engine.has_history is True
        assert "change_request" in engine.versioned_tables

        group_rel = _find_relation(engine.schema, "change_request", "groups")
        parent_rel = _find_relation(engine.schema, "change_request", "parents")
        inc_rel = _find_relation(engine.schema, "incidents", "change_request")
        assert engine.has_versioned_relation(group_rel, "forward") is True
        assert engine.has_versioned_relation(parent_rel, "forward") is True

        # Confirm lookup tables truly have NO clock (ZERO fake sys_created_on).
        by_name = {t.name: t for t in engine.schema.tables}
        assert by_name["groups"].time_column == api.NON_TEMPORAL
        assert by_name["parents"].time_column == api.NON_TEMPORAL

        target = api.Aggregate(
            api.Rows(path=(inc_rel,), time=api.TimeWindow("occurred_at", start=0, stop=300)),
            "count",
        )
        layer = api.GraphLayer(
            (
                api.GraphSample(group_rel, direction="forward", fanout=1, strategy=None),
                api.GraphSample(parent_rel, direction="forward", fanout=1, strategy=None),
                api.GraphSample(inc_rel, direction="reverse", fanout=4, strategy="recent"),
            )
        )
        sample = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={"future_incidents": target},
            neighborhoods={"history": api.NeighborhoodSpec((layer,))},
        )
        features = {
            "change_request": ["state", "priority", "group_id", "parent_id"],
            "groups": ["name"],
            "parents": ["label"],
            "incidents": ["occurred_at"],
        }

        # Context queries CR 1 at BOTH t_before=800 and t_after=1200 in ONE batch!
        context = fm.Context(
            pairs=[(1, _at(800), 101), (1, _at(1_200), 102), (2, _at(800), 103)]
        )
        query = fm.Query(
            pairs=[(1, _at(1_800), 201), (1, _at(2_500), 202), (2, _at(1_800), 203)]
        )

        with fm.prepare(
            engine=engine,
            sample=sample,
            target="future_incidents",
            task="regression",
            features=features,
            batch_size=10,
        ) as loader:
            batch = loader.load(context=context, query=query)

            # Query-only batch with CR 1 at t_before=800 and t_after=1200 side-by-side.
            side_by_side = loader.load(
                query=fm.Query(pairs=[(1, _at(800), 301), (1, _at(1_200), 302)])
            )

        # 1. Verify computed labels and wire encoding parity.
        ctx_inst = batch.tables("context")["instance_table"]
        assert ctx_inst["instance_id"].to_pylist() == [101, 102, 103]
        assert ctx_inst["__fm_target"].to_pylist() == [1.0, 2.0, 1.0]
        assert "__fm_target" not in batch.tables("predict")["instance_table"].column_names
        assert_payload_matches_tables(batch)

        # 2. Verify exact PIT attributes and mutable FKs in context PayloadBatch.
        ctx_rel = batch.tables("context")["related_tables"]
        group_edge = "__fm_edge_" + group_rel
        parent_edge = "__fm_edge_" + parent_rel
        ctx_cr = ctx_rel["change_request"].to_pylist()
        assert [
            (r["instance_id"], r["cr_id"], r["state"], r["priority"], r[group_edge], r[parent_edge])
            for r in ctx_cr
        ] == [
            (101, 1, "open", "low", 10, None),
            (102, 1, "in_progress", "high", 20, 100),
            (103, 2, "open", "medium", 10, None),
        ]
        # Composite ["instance_id", pk] isolation on NON_TEMPORAL lookup tables.
        assert ctx_rel["groups"].to_pylist() == [
            {"instance_id": 101, "group_id": 10, "name": "group_a"},
            {"instance_id": 102, "group_id": 20, "name": "group_b"},
            {"instance_id": 103, "group_id": 10, "name": "group_a"},
        ]
        # Nullable mutable FK: instance 101 (t=800) has NO parent row; instance 102 (t=1200) has parent 100!
        assert ctx_rel["parents"].to_pylist() == [
            {"instance_id": 102, "parent_id": 100, "label": "parent_alpha"},
        ]

        # 3. Verify exact PIT attributes in predict PayloadBatch (t=1800 vs t=2500 for CR 1, t=1800 for CR 2).
        pred_rel = batch.tables("predict")["related_tables"]
        assert [
            (r["instance_id"], r["cr_id"], r["state"], r["priority"], r[group_edge], r[parent_edge])
            for r in pred_rel["change_request"].to_pylist()
        ] == [
            (201, 1, "in_progress", "high", 20, 100),
            (202, 1, "closed", "high", 20, 100),
            (203, 2, "closed", "low", 30, None),
        ]
        assert pred_rel["groups"].to_pylist() == [
            {"instance_id": 201, "group_id": 20, "name": "group_b"},
            {"instance_id": 202, "group_id": 20, "name": "group_b"},
            {"instance_id": 203, "group_id": 30, "name": "group_c"},
        ]

        # Also check side-by-side query batch (t=800 vs t=1200).
        sbs_rel = side_by_side.tables("predict")["related_tables"]
        assert [
            (r["instance_id"], r["state"], r[group_edge], r[parent_edge])
            for r in sbs_rel["change_request"].to_pylist()
        ] == [
            (301, "open", 10, None),
            (302, "in_progress", 20, 100),
        ]

        # 4. Verify decoded sdm.RelatedTables via examples/local_sdm/adapter.py!
        sdm_inputs = arrow_to_sdm(batch)
        assert isinstance(sdm_inputs["related_context_tables"], sdm.RelatedTables)
        assert isinstance(sdm_inputs["related_query_tables"], sdm.RelatedTables)
        assert "__fm_target" not in sdm_inputs["x_query"].stypes
        assert sdm_inputs["y_context"].to_arrow()["__fm_target"].to_pylist() == [1.0, 2.0, 1.0]

        sdm_ctx_cr = sdm_inputs["related_context_tables"].tables["change_request"].to_arrow().to_pylist()
        assert [
            (r["instance_id"], r["cr_id"], r["state"], r[group_edge], r[parent_edge])
            for r in sdm_ctx_cr
        ] == [
            (101, 1, "open", 10, None),
            (102, 1, "in_progress", 20, 100),
            (103, 2, "open", 10, None),
        ]
        sdm_ctx_groups = sdm_inputs["related_context_tables"].tables["groups"].to_arrow().to_pylist()
        assert sdm_ctx_groups == [
            {"instance_id": 101, "group_id": 10, "name": "group_a"},
            {"instance_id": 102, "group_id": 20, "name": "group_b"},
            {"instance_id": 103, "group_id": 10, "name": "group_a"},
        ]
        sdm_ctx_parents = sdm_inputs["related_context_tables"].tables["parents"].to_arrow().to_pylist()
        assert sdm_ctx_parents == [
            {"instance_id": 102, "parent_id": 100, "label": "parent_alpha"},
        ]
        # Verify composite ["instance_id", col] relationships & task_links in sdm.RelatedTables.
        assert any(
            rel.left_table == "change_request"
            and list(rel.left_columns) == ["instance_id", group_edge]
            and rel.right_table == "groups"
            and list(rel.right_columns) == ["instance_id", "group_id"]
            for rel in sdm_inputs["related_context_tables"].relationships
        )
        assert any(
            rel.left_table == "change_request"
            and list(rel.left_columns) == ["instance_id", parent_edge]
            and rel.right_table == "parents"
            and list(rel.right_columns) == ["instance_id", "parent_id"]
            for rel in sdm_inputs["related_context_tables"].relationships
        )
    finally:
        kumo.configure(scratch_dir=previous)


def test_cdc_external_target_end_to_end_and_guards(tmp_path):
    """ExternalTarget + CDC versioned attributes + mutable FKs -> PayloadBatch & sdm.RelatedTables,
    plus strict null/leakage/dtype/computed-mixing guards.
    """
    previous = settings.scratch_dir()
    kumo.configure(scratch_dir=tmp_path / "root")
    try:
        _, engine = _build_cdc_snapshot(tmp_path, cr_temporal=True, include_incidents=True)
        group_rel = _find_relation(engine.schema, "change_request", "groups")
        parent_rel = _find_relation(engine.schema, "change_request", "parents")
        inc_rel = _find_relation(engine.schema, "incidents", "change_request")

        layer = api.GraphLayer(
            (
                api.GraphSample(group_rel, direction="forward", fanout=1, strategy=None),
                api.GraphSample(parent_rel, direction="forward", fanout=1, strategy=None),
            )
        )
        features = {
            "change_request": ["state", "priority"],
            "groups": ["name"],
            "parents": ["label"],
        }

        # 1. Binary classification ExternalTarget end-to-end into PayloadBatch and sdm.RelatedTables.
        bin_sample = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={"failed": api.ExternalTarget(api.DType("bool"))},
            neighborhoods={"history": api.NeighborhoodSpec((layer,))},
        )
        with fm.prepare(
            engine=engine,
            sample=bin_sample,
            target="failed",
            task="binary_classification",
            classes={False: "ok", True: "fail"},
            features=features,
        ) as loader:
            assert loader._labels is None

            batch = loader.load(
                context=fm.Context(
                    pairs=[(1, _at(800), 10), (1, _at(1_200), 11), (2, _at(800), 12)],
                    labels=[False, True, False],
                    label_known_at=[_at(1_500), _at(2_000), _at(1_500)],
                ),
                query=fm.Query(pairs=[(1, _at(2_000), 20), (2, _at(2_500), 21)]),
            )

            # Verify omitted label_known_at falls back to anchor_time <= cutoff and succeeds.
            batch_no_known = loader.load(
                context=fm.Context(
                    pairs=[(1, _at(800), 10), (2, _at(800), 12)],
                    labels=[False, True],
                ),
                query=fm.Query(pairs=[(1, _at(2_000), 20)]),
            )
            assert batch_no_known.tables("context")["instance_table"]["__fm_target"].to_pylist() == [
                "ok",
                "fail",
            ]

            # Guard: missing labels on ExternalTarget.
            with pytest.raises(ValueError, match="requires context labels"):
                loader.load(
                    context=fm.Context(pairs=[(1, _at(800), 10)]),
                    query=fm.Query(pairs=[(1, _at(2_000), 20)]),
                )

            # Guard: label=None refused.
            with pytest.raises(ValueError, match="is null for occurrence IDs \\[11\\]"):
                loader.load(
                    context=fm.Context(
                        pairs=[(1, _at(800), 10), (1, _at(1_200), 11)],
                        labels=[False, None],
                        label_known_at=[_at(1_500), _at(1_800)],
                    ),
                    query=fm.Query(pairs=[(1, _at(2_000), 20)]),
                )

            # Guard: label_known_at > min(query.anchor_time) (future leakage!).
            with pytest.raises(ValueError, match="label_known_at is not observable"):
                loader.load(
                    context=fm.Context(
                        pairs=[(1, _at(800), 10)],
                        labels=[True],
                        label_known_at=[_at(2_001)],
                    ),
                    query=fm.Query(pairs=[(1, _at(2_000), 20), (2, _at(2_500), 21)]),
                )

            # Guard: label_known_at < anchor_time.
            with pytest.raises(ValueError, match="label_known_at cannot precede anchor_time"):
                loader.load(
                    context=fm.Context(
                        pairs=[(1, _at(1_200), 10)],
                        labels=[True],
                        label_known_at=[_at(1_100)],
                    ),
                    query=fm.Query(pairs=[(1, _at(2_000), 20)]),
                )

            # Guard: omitted label_known_at with anchor_time > min(query.anchor_time).
            with pytest.raises(ValueError, match="anchor_time is not observable"):
                loader.load(
                    context=fm.Context(
                        pairs=[(1, _at(2_001), 10)],
                        labels=[True],
                    ),
                    query=fm.Query(pairs=[(1, _at(2_000), 20)]),
                )

            # Guard: label length mismatch.
            with pytest.raises(ValueError, match="labels length must match"):
                loader.load(
                    context=fm.Context(
                        pairs=[(1, _at(800), 10), (2, _at(800), 11)],
                        labels=[True],
                    ),
                    query=fm.Query(pairs=[(1, _at(2_000), 20)]),
                )

        # Verify PayloadBatch + wire encoding + sdm.RelatedTables.
        assert batch.tables("context")["instance_table"]["__fm_target"].to_pylist() == [
            "ok",
            "fail",
            "ok",
        ]
        group_edge = "__fm_edge_" + group_rel
        parent_edge = "__fm_edge_" + parent_rel
        assert [
            (r["instance_id"], r["state"], r[group_edge], r[parent_edge])
            for r in batch.tables("context")["related_tables"]["change_request"].to_pylist()
        ] == [
            (10, "open", 10, None),
            (11, "in_progress", 20, 100),
            (12, "open", 10, None),
        ]
        assert_payload_matches_tables(batch)

        sdm_inputs = arrow_to_sdm(batch)
        assert isinstance(sdm_inputs["related_context_tables"], sdm.RelatedTables)
        assert isinstance(sdm_inputs["related_query_tables"], sdm.RelatedTables)
        assert sdm_inputs["y_context"].stypes == {"__fm_target": "categorical"}
        assert sdm_inputs["y_context"].to_arrow()["__fm_target"].to_pylist() == ["ok", "fail", "ok"]
        assert "__fm_target" not in sdm_inputs["x_query"].stypes

        # 2. Regression ExternalTarget + NaN / bool rejection.
        reg_sample = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={"duration": api.ExternalTarget(api.DType("float64"))},
            neighborhoods={"history": api.NeighborhoodSpec((layer,))},
        )
        with fm.prepare(
            engine=engine,
            sample=reg_sample,
            target="duration",
            task="regression",
            features=features,
        ) as loader:
            reg_batch = loader.load(
                context=fm.Context(
                    pairs=[(1, _at(800), 1), (2, _at(800), 2)],
                    labels=[12.5, 4],
                    label_known_at=[_at(1_000), _at(1_000)],
                ),
                query=fm.Query(pairs=[(1, _at(2_000), 3)]),
            )
            assert reg_batch.tables("context")["instance_table"]["__fm_target"].type == pa.float64()
            assert reg_batch.tables("context")["instance_table"]["__fm_target"].to_pylist() == [12.5, 4.0]
            with pytest.raises(ValueError, match="finite numbers"):
                loader.load(
                    context=fm.Context(pairs=[(1, _at(800), 1)], labels=[float("nan")]),
                    query=fm.Query(pairs=[(1, _at(2_000), 3)]),
                )
            with pytest.raises(ValueError, match="does not accept booleans"):
                loader.load(
                    context=fm.Context(pairs=[(1, _at(800), 1)], labels=[True]),
                    query=fm.Query(pairs=[(1, _at(2_000), 3)]),
                )

        # 3. Incompatible ExternalTarget dtype validation at prepare() time.
        bad_reg = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={"duration": api.ExternalTarget(api.DType("string"))},
            neighborhoods={"history": api.NeighborhoodSpec((layer,))},
        )
        with pytest.raises(ValueError, match="Regression ExternalTarget requires a numeric dtype"):
            fm.prepare(
                engine=engine, sample=bad_reg, target="duration", task="regression", features=features
            )

        bad_cls = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={"failed": api.ExternalTarget(api.DType("string"))},
            neighborhoods={"history": api.NeighborhoodSpec((layer,))},
        )
        with pytest.raises(ValueError, match="incompatible with ExternalTarget dtype"):
            fm.prepare(
                engine=engine,
                sample=bad_cls,
                target="failed",
                task="binary_classification",
                classes={0: "ok", 1: "fail"},
                features=features,
            )

        # 4. Guard: Context.labels / label_known_at refused on computed Aggregate target!
        computed_sample = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={
                "future_incidents": api.Aggregate(
                    api.Rows(path=(inc_rel,), time=api.TimeWindow("occurred_at", start=0, stop=300)),
                    "count",
                )
            },
            neighborhoods={"history": api.NeighborhoodSpec((layer,))},
        )
        with fm.prepare(
            engine=engine,
            sample=computed_sample,
            target="future_incidents",
            task="regression",
            features=features,
        ) as loader:
            with pytest.raises(ValueError, match="cannot be mixed with caller-supplied"):
                loader.load(
                    context=fm.Context(pairs=[(1, _at(800), 1)], labels=[1.0]),
                    query=fm.Query(pairs=[(1, _at(2_000), 2)]),
                )
            with pytest.raises(ValueError, match="cannot be mixed with caller-supplied"):
                loader.load(
                    context=fm.Context(pairs=[(1, _at(800), 1)], label_known_at=[_at(1_100)]),
                    query=fm.Query(pairs=[(1, _at(2_000), 2)]),
                )
    finally:
        kumo.configure(scratch_dir=previous)


def test_cdc_all_non_temporal_versioned_graph(tmp_path):
    """All-NON_TEMPORAL versioned graph (ZERO time columns anywhere!) + ExternalTarget:
    verify both forward FK lookup (change_request -> groups/parents) AND reverse hop into
    versioned NON_TEMPORAL table (groups -> change_request) return exact PIT features & FKs.
    """
    previous = settings.scratch_dir()
    kumo.configure(scratch_dir=tmp_path / "root")
    try:
        _, engine = _build_cdc_snapshot(tmp_path, cr_temporal=False, include_incidents=False)
        assert engine.has_history is True
        assert "change_request" in engine.versioned_tables
        assert all(table.time_column == api.NON_TEMPORAL for table in engine.schema.tables)

        group_rel = _find_relation(engine.schema, "change_request", "groups")
        parent_rel = _find_relation(engine.schema, "change_request", "parents")

        # (a) Entity = NON_TEMPORAL versioned change_request -> forward lookups to NON_TEMPORAL groups/parents.
        fwd_layer = api.GraphLayer(
            (
                api.GraphSample(group_rel, direction="forward", fanout=1, strategy=None),
                api.GraphSample(parent_rel, direction="forward", fanout=1, strategy=None),
            )
        )
        fwd_sample = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={"risk": api.ExternalTarget(api.DType("float64"))},
            neighborhoods={"history": api.NeighborhoodSpec((fwd_layer,))},
        )
        with fm.prepare(
            engine=engine,
            sample=fwd_sample,
            target="risk",
            task="regression",
            features={
                "change_request": ["state", "priority", "group_id", "parent_id"],
                "groups": ["name"],
                "parents": ["label"],
            },
        ) as loader:
            batch = loader.load(
                context=fm.Context(
                    pairs=[(1, _at(800), 1), (1, _at(1_200), 2)],
                    labels=[0.1, 0.9],
                    label_known_at=[_at(1_500), _at(1_800)],
                ),
                query=fm.Query(pairs=[(1, _at(2_500), 3), (2, _at(2_500), 4)]),
            )

        group_edge = "__fm_edge_" + group_rel
        parent_edge = "__fm_edge_" + parent_rel
        ctx_cr = batch.tables("context")["related_tables"]["change_request"].to_pylist()
        assert [
            (r["instance_id"], r["cr_id"], r["state"], r["priority"], r[group_edge], r[parent_edge])
            for r in ctx_cr
        ] == [
            (1, 1, "open", "low", 10, None),
            (2, 1, "in_progress", "high", 20, 100),
        ]
        assert batch.tables("context")["related_tables"]["groups"].to_pylist() == [
            {"instance_id": 1, "group_id": 10, "name": "group_a"},
            {"instance_id": 2, "group_id": 20, "name": "group_b"},
        ]
        assert batch.tables("context")["related_tables"]["parents"].to_pylist() == [
            {"instance_id": 2, "parent_id": 100, "label": "parent_alpha"},
        ]
        pred_cr = batch.tables("predict")["related_tables"]["change_request"].to_pylist()
        assert [
            (r["instance_id"], r["cr_id"], r["state"], r["priority"], r[group_edge], r[parent_edge])
            for r in pred_cr
        ] == [
            (3, 1, "closed", "high", 20, 100),
            (4, 2, "closed", "low", 30, None),
        ]
        assert batch.tables("context")["instance_table"]["__fm_target"].to_pylist() == [0.1, 0.9]
        assert_payload_matches_tables(batch)

        sdm_inputs = arrow_to_sdm(batch)
        assert isinstance(sdm_inputs["related_context_tables"], sdm.RelatedTables)
        assert sdm_inputs["y_context"].to_arrow()["__fm_target"].to_pylist() == pytest.approx([0.1, 0.9])

        # (b) Reverse hop from NON_TEMPORAL groups -> versioned NON_TEMPORAL change_request!
        rev_layer = api.GraphLayer(
            (api.GraphSample(group_rel, direction="reverse", fanout=10, strategy=None),)
        )
        rev_sample = api.SampleSpec(
            entity=api.EntitySpec("groups"),
            targets={"load": api.ExternalTarget(api.DType("int64"))},
            neighborhoods={"history": api.NeighborhoodSpec((rev_layer,))},
        )
        with fm.prepare(
            engine=engine,
            sample=rev_sample,
            target="load",
            task="regression",
            features={"groups": ["name"], "change_request": ["state"]},
        ) as loader:
            rev_batch = loader.load(
                context=fm.Context(
                    pairs=[(10, _at(800), 10), (10, _at(1_200), 11), (20, _at(800), 12), (20, _at(1_200), 13)],
                    labels=[2, 1, 0, 1],
                ),
                query=fm.Query(pairs=[(10, _at(2_000), 20), (20, _at(2_000), 21)]),
            )

        # At t=800: Group 10 owns CR 1 (open) & CR 2 (open); Group 20 owns none.
        # At t=1200: CR 1 moved to Group 20 (in_progress); Group 10 owns only CR 2 (open).
        rev_cr = rev_batch.tables("context")["related_tables"]["change_request"].to_pylist()
        assert [
            (r["instance_id"], r["cr_id"], r["state"], r[group_edge])
            for r in rev_cr
        ] == [
            (10, 1, "open", 10),
            (10, 2, "open", 10),
            (11, 2, "open", 10),
            (13, 1, "in_progress", 20),
        ]
        assert_payload_matches_tables(rev_batch)
    finally:
        kumo.configure(scratch_dir=previous)


def test_cdc_custom_aliased_reversed_schema(tmp_path):
    """Custom aliased AND reversed (parent_is_source=True) DataSchema passed to fm.prepare(..., schema=...)
    on a versioned snapshot with mutable FKs must produce identical PIT attributes, mutable FKs, and labels.
    """
    previous = settings.scratch_dir()
    kumo.configure(scratch_dir=tmp_path / "root")
    try:
        # (a) Temporal CR + incidents + NON_TEMPORAL lookup tables with aliased/reversed relations.
        _, engine = _build_cdc_snapshot(tmp_path / "temporal", cr_temporal=True, include_incidents=True)
        group_rel = _find_relation(engine.schema, "change_request", "groups")
        parent_rel = _find_relation(engine.schema, "change_request", "parents")
        inc_rel = _find_relation(engine.schema, "incidents", "change_request")

        custom_schema = api.DataSchema(
            tables=engine.schema.tables,
            relations=(
                api.RelationSpec("assigned_group", "groups", "group_id", "change_request", "group_id"),
                api.RelationSpec("parent_link", "parents", "parent_id", "change_request", "parent_id"),
                api.RelationSpec("cr_incidents", "change_request", "cr_id", "incidents", "cr_id"),
            ),
        )
        assert engine.has_versioned_relation("assigned_group", "reverse", schema=custom_schema) is True
        assert engine.has_versioned_relation("assigned_group", "forward", schema=custom_schema) is True
        assert engine.has_versioned_relation("parent_link", "reverse", schema=custom_schema) is True

        features = {
            "change_request": ["state", "priority", "group_id", "parent_id"],
            "groups": ["name"],
            "parents": ["label"],
            "incidents": ["occurred_at"],
        }
        context = fm.Context(
            pairs=[(1, _at(800), 101), (1, _at(1_200), 102), (2, _at(800), 103)]
        )
        query = fm.Query(
            pairs=[(1, _at(1_800), 201), (1, _at(2_500), 202), (2, _at(1_800), 203)]
        )

        default_sample = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={
                "future_incidents": api.Aggregate(
                    api.Rows(path=(inc_rel,), time=api.TimeWindow("occurred_at", start=0, stop=300)),
                    "count",
                )
            },
            neighborhoods={
                "history": api.NeighborhoodSpec(
                    (
                        api.GraphLayer(
                            (
                                api.GraphSample(group_rel, direction="forward", fanout=1, strategy=None),
                                api.GraphSample(parent_rel, direction="forward", fanout=1, strategy=None),
                                api.GraphSample(inc_rel, direction="reverse", fanout=4, strategy="recent"),
                            )
                        ),
                    )
                )
            },
        )
        custom_sample = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={
                "future_incidents": api.Aggregate(
                    api.Rows(path=("cr_incidents",), time=api.TimeWindow("occurred_at", start=0, stop=300)),
                    "count",
                )
            },
            neighborhoods={
                "history": api.NeighborhoodSpec(
                    (
                        api.GraphLayer(
                            (
                                api.GraphSample("assigned_group", direction="reverse", fanout=1, strategy=None),
                                api.GraphSample("parent_link", direction="reverse", fanout=1, strategy=None),
                                api.GraphSample("cr_incidents", direction="forward", fanout=4, strategy="recent"),
                            )
                        ),
                    )
                )
            },
        )

        with fm.prepare(
            engine=engine,
            sample=default_sample,
            target="future_incidents",
            task="regression",
            features=features,
        ) as default_loader:
            expected_batch = default_loader.load(context=context, query=query)

        with fm.prepare(
            engine=engine,
            schema=custom_schema,
            sample=custom_sample,
            target="future_incidents",
            task="regression",
            features=features,
        ) as custom_loader:
            actual_batch = custom_loader.load(context=context, query=query)

        assert_payload_matches_tables(actual_batch)
        assert (
            actual_batch.tables("context")["instance_table"]["__fm_target"].to_pylist()
            == expected_batch.tables("context")["instance_table"]["__fm_target"].to_pylist()
            == [1.0, 2.0, 1.0]
        )

        for split in ("context", "predict"):
            exp_rel = expected_batch.tables(split)["related_tables"]
            act_rel = actual_batch.tables(split)["related_tables"]
            assert [
                (
                    r["instance_id"],
                    r["cr_id"],
                    r["state"],
                    r["priority"],
                    r["__fm_edge_assigned_group"],
                    r["__fm_edge_parent_link"],
                )
                for r in act_rel["change_request"].to_pylist()
            ] == [
                (
                    r["instance_id"],
                    r["cr_id"],
                    r["state"],
                    r["priority"],
                    r["__fm_edge_" + group_rel],
                    r["__fm_edge_" + parent_rel],
                )
                for r in exp_rel["change_request"].to_pylist()
            ]
            assert act_rel["groups"].to_pylist() == exp_rel["groups"].to_pylist()
            assert act_rel["parents"].to_pylist() == exp_rel["parents"].to_pylist()

        # (b) All-NON_TEMPORAL versioned snapshot: parent_is_source=True forward hop groups -> change_request.
        _, nt_engine = _build_cdc_snapshot(tmp_path / "timeless", cr_temporal=False, include_incidents=False)
        nt_custom_schema = api.DataSchema(
            tables=nt_engine.schema.tables,
            relations=(
                api.RelationSpec("assigned_group", "groups", "group_id", "change_request", "group_id"),
                api.RelationSpec("parent_link", "parents", "parent_id", "change_request", "parent_id"),
            ),
        )
        nt_sample = api.SampleSpec(
            entity=api.EntitySpec("groups"),
            targets={"load": api.ExternalTarget(api.DType("int64"))},
            neighborhoods={
                "history": api.NeighborhoodSpec(
                    (
                        api.GraphLayer(
                            (api.GraphSample("assigned_group", direction="forward", fanout=10, strategy=None),)
                        ),
                    )
                )
            },
        )
        with fm.prepare(
            engine=nt_engine,
            schema=nt_custom_schema,
            sample=nt_sample,
            target="load",
            task="regression",
            features={"groups": ["name"], "change_request": ["state"]},
        ) as nt_loader:
            nt_batch = nt_loader.load(
                context=fm.Context(
                    pairs=[(10, _at(800), 10), (10, _at(1_200), 11), (20, _at(800), 12), (20, _at(1_200), 13)],
                    labels=[2, 1, 0, 1],
                ),
                query=fm.Query(pairs=[(10, _at(2_000), 20), (20, _at(2_000), 21)]),
            )

        assert [
            (r["instance_id"], r["cr_id"], r["state"], r["__fm_edge_assigned_group"])
            for r in nt_batch.tables("context")["related_tables"]["change_request"].to_pylist()
        ] == [
            (10, 1, "open", 10),
            (10, 2, "open", 10),
            (11, 2, "open", 10),
            (13, 1, "in_progress", 20),
        ]
        assert_payload_matches_tables(nt_batch)
    finally:
        kumo.configure(scratch_dir=previous)


def test_cdc_external_target_multibatch_iterables_and_malformed_classes(tmp_path):
    """Multi-batch ExternalTarget (batch_size=2 with 6 context rows) + mixed label_known_at +
    np.ndarray / pa.Array / generator labels, plus strict rejection of malformed classes maps.
    """
    previous = settings.scratch_dir()
    kumo.configure(scratch_dir=tmp_path / "root")
    try:
        _, engine = _build_cdc_snapshot(tmp_path, cr_temporal=True, include_incidents=False)
        group_rel = _find_relation(engine.schema, "change_request", "groups")
        parent_rel = _find_relation(engine.schema, "change_request", "parents")

        layer = api.GraphLayer(
            (
                api.GraphSample(group_rel, direction="forward", fanout=1, strategy=None),
                api.GraphSample(parent_rel, direction="forward", fanout=1, strategy=None),
            )
        )
        features = {
            "change_request": ["state", "priority"],
            "groups": ["name"],
            "parents": ["label"],
        }

        context_pairs = [
            (1, _at(800), 501),
            (1, _at(1_200), 502),
            (2, _at(800), 503),
            (2, _at(1_600), 504),
            (1, _at(2_100), 505),
            (2, _at(1_200), 506),
        ]
        mixed_known_at = [_at(1_500), None, _at(1_800), None, _at(2_200), None]
        query_pairs = [(1, _at(2_200), 601), (2, _at(2_500), 602), (1, _at(2_600), 603)]

        # 1. Binary classification ExternalTarget with batch_size=2 across np.ndarray, pa.Array, generator.
        bin_sample = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={"failed": api.ExternalTarget(api.DType("bool"))},
            neighborhoods={"history": api.NeighborhoodSpec((layer,))},
        )
        raw_bools = [False, True, True, False, True, False]
        expected_names = ["ok", "fail", "fail", "ok", "fail", "ok"]
        label_sources = [
            np.array(raw_bools, dtype=np.bool_),
            pa.array(raw_bools, type=pa.bool_()),
            (flag for flag in raw_bools),
        ]
        with fm.prepare(
            engine=engine,
            sample=bin_sample,
            target="failed",
            task="binary_classification",
            classes={False: "ok", True: "fail"},
            features=features,
            batch_size=2,
        ) as loader:
            for source in label_sources:
                batch = loader.load(
                    context=fm.Context(
                        pairs=context_pairs,
                        labels=source,
                        label_known_at=mixed_known_at,
                    ),
                    query=fm.Query(pairs=query_pairs),
                )
                ctx_inst = batch.tables("context")["instance_table"]
                assert ctx_inst["instance_id"].to_pylist() == [501, 502, 503, 504, 505, 506]
                assert ctx_inst["__fm_target"].to_pylist() == expected_names
                assert [
                    (r["instance_id"], r["state"])
                    for r in batch.tables("context")["related_tables"]["change_request"].to_pylist()
                ] == [
                    (501, "open"),
                    (502, "in_progress"),
                    (503, "open"),
                    (504, "closed"),
                    (505, "closed"),
                    (506, "open"),
                ]
                assert_payload_matches_tables(batch)

            # Mixed label_known_at: None entry whose anchor_time > earliest query is rejected.
            with pytest.raises(ValueError, match="anchor_time is not observable"):
                loader.load(
                    context=fm.Context(
                        pairs=[(1, _at(800), 1), (1, _at(2_300), 2)],
                        labels=[False, True],
                        label_known_at=[_at(1_500), None],
                    ),
                    query=fm.Query(pairs=query_pairs),
                )

        # 2. Regression ExternalTarget with batch_size=2 across np.ndarray, pa.Array, generator.
        reg_sample = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={"score": api.ExternalTarget(api.DType("float64"))},
            neighborhoods={"history": api.NeighborhoodSpec((layer,))},
        )
        raw_floats = [1.25, 2.5, 3.75, 4.0, 5.5, 6.25]
        with fm.prepare(
            engine=engine,
            sample=reg_sample,
            target="score",
            task="regression",
            features=features,
            batch_size=2,
        ) as reg_loader:
            for source in (
                np.array(raw_floats, dtype=np.float64),
                pa.array(raw_floats, type=pa.float64()),
                (val for val in raw_floats),
            ):
                reg_batch = reg_loader.load(
                    context=fm.Context(
                        pairs=context_pairs,
                        labels=source,
                        label_known_at=mixed_known_at,
                    ),
                    query=fm.Query(pairs=query_pairs),
                )
                ctx_inst = reg_batch.tables("context")["instance_table"]
                assert ctx_inst["instance_id"].to_pylist() == [501, 502, 503, 504, 505, 506]
                assert ctx_inst["__fm_target"].to_pylist() == raw_floats
                assert_payload_matches_tables(reg_batch)

        # 3. Malformed classes rejected cleanly at fm.prepare() time.
        malformed_cases = [
            ("int64", {1.5: "yes", 1.0: "no"}, "incompatible with ExternalTarget dtype"),
            ("int64", {"1": "a", 1: "b"}, "incompatible with ExternalTarget dtype"),
            ("float64", {float("inf"): "a", 0.0: "b"}, "incompatible with ExternalTarget dtype"),
            ("float64", {float("nan"): "a", 0.0: "b"}, "incompatible with ExternalTarget dtype"),
            ("bool", {False: 0, True: "0"}, "two-entry raw-value to class-name map"),
        ]
        for dtype_name, bad_classes, match in malformed_cases:
            bad_sample = api.SampleSpec(
                entity=api.EntitySpec("change_request"),
                targets={"bad": api.ExternalTarget(api.DType(dtype_name))},
                neighborhoods={"history": api.NeighborhoodSpec((layer,))},
            )
            with pytest.raises(ValueError, match=match):
                fm.prepare(
                    engine=engine,
                    sample=bad_sample,
                    target="bad",
                    task="binary_classification",
                    classes=bad_classes,
                    features=features,
                )
    finally:
        kumo.configure(scratch_dir=previous)
