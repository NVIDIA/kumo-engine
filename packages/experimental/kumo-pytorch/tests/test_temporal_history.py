# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for CDC / temporal history support on DiskGraphEngine."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kumo.pytorch import api
from kumo.pytorch.index_binding import open_index
from kumo.pytorch.materialization import (
    _compile_diskgraph_config,
    _history_payload,
    ensure_diskgraph_index,
    read_index_metadata,
    read_versioned_info,
)

diskgraph = pytest.importorskip("diskgraph")

AUDIT_ROLES = {
    "key": "row_key",
    "column": "field",
    "old_value": "before",
    "new_value": "after",
    "changed_at": "at",
}


def _snapshot(index: Path, snapshot_id: str = "graph@version") -> SimpleNamespace:
    return SimpleNamespace(index_path=index, id=snapshot_id, graph_config={})


def _write_audit_parquet(path: Path, changes: list[tuple]) -> Path:
    keys, cols, old, new, at = (list(values) for values in zip(*changes, strict=True))
    pq.write_table(
        pa.table(
            {
                "row_key": pa.array(keys, pa.int64()),
                "field": pa.array(cols, pa.string()),
                "before": pa.array(old, pa.string()),
                "after": pa.array(new, pa.string()),
                "at": pa.array(at, pa.timestamp("s")),
            }
        ),
        path,
    )
    return path


def _build_change_request_fixture(
    root: Path,
    *,
    cr_temporal: bool = True,
) -> tuple[api.DataSchema, api.Dataset, dict, Path]:
    """Create change_request (versioned entity) + groups (NON_TEMPORAL lookup) + audit log.

    Timeline for change_request id=1 (created at t=500):
      - [500, 1000): state="open", priority="low", assignment_group=10 ("Group A")
      - [1000, 2000): state="in_progress", priority="high", assignment_group=20 ("Group B")
      - [2000, +inf): state="closed", priority="high", assignment_group=20 ("Group B")

    Timeline for change_request id=2 (created at t=500):
      - [500, 1500): state="open", priority="medium", assignment_group=10 ("Group A")
      - [1500, +inf): state="closed", priority="low", assignment_group=30 ("Group C")
    """
    sources = root / "sources"
    sources.mkdir(parents=True, exist_ok=True)

    groups_path = sources / "groups.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array([10, 20, 30], pa.int64()),
                "name": pa.array(["Group A", "Group B", "Group C"], pa.string()),
            }
        ),
        groups_path,
    )

    cr_columns: dict[str, pa.Array] = {
        "id": pa.array([1, 2], pa.int64()),
        "state": pa.array(["closed", "closed"], pa.string()),
        "priority": pa.array(["high", "low"], pa.string()),
        "assignment_group": pa.array([20, 30], pa.int64()),
    }
    if cr_temporal:
        cr_columns["created_at"] = pa.array([500, 500], pa.timestamp("s"))
    cr_path = sources / "change_request.parquet"
    cr_table = pa.table(cr_columns)
    pq.write_table(cr_table, cr_path)

    audit_path = _write_audit_parquet(
        sources / "audit.parquet",
        [
            (1, "state", "open", "in_progress", 1_000),
            (1, "priority", "low", "high", 1_000),
            (1, "assignment_group", "10", "20", 1_000),
            (1, "state", "in_progress", "closed", 2_000),
            (2, "state", "open", "closed", 1_500),
            (2, "priority", "medium", "low", 1_500),
            (2, "assignment_group", "10", "30", 1_500),
        ],
    )

    groups_schema = {
        "id": api.DType("int64"),
        "name": api.DType("string"),
    }
    cr_schema = {
        "id": api.DType("int64"),
        "state": api.DType("string"),
        "priority": api.DType("string"),
        "assignment_group": api.DType("int64"),
    }
    if cr_temporal:
        cr_schema["created_at"] = api.DType("timestamp", unit="s", timezone="UTC")

    schema = api.DataSchema(
        tables=(
            api.TableSpec("groups", "id", groups_schema, time_column=api.NON_TEMPORAL),
            api.TableSpec(
                "change_request",
                "id",
                cr_schema,
                time_column="created_at" if cr_temporal else api.NON_TEMPORAL,
            ),
        ),
        relations=(
            api.RelationSpec("assigned_to", "change_request", "assignment_group", "groups", "id"),
        ),
    )
    dataset = api.Dataset(
        {
            "groups": api.Parquet(str(groups_path)),
            "change_request": api.Parquet(str(cr_path)),
        }
    )
    history = {
        "tables": {
            "change_request": {
                "audit_log": {
                    "paths": [str(audit_path)],
                    **AUDIT_ROLES,
                }
            }
        }
    }
    return schema, dataset, history, audit_path


def _graph_contract(
    schema: api.DataSchema,
    *,
    root_table: str = "change_request",
    direction: str = "forward",
    fanout: int = 4,
    max_samples: int = 4,
    include_encoders: bool = False,
) -> api.DataLoaderSpec:
    cr_fields = (
        api.Encode("state", api.Vocabulary() if include_encoders else api.Raw()),
        api.Encode("priority", api.Raw()),
        api.Encode("assignment_group", api.Raw()),
    )
    group_fields = (api.Encode("name", api.Raw()),)
    return api.DataLoaderSpec(
        schema,
        api.SampleSpec(
            entity=api.EntitySpec(root_table),
            neighborhoods={
                "nbhd": api.NeighborhoodSpec(
                    (
                        api.GraphLayer(
                            (
                                api.GraphSample(
                                    "assigned_to",
                                    fanout=fanout,
                                    direction=direction,
                                ),
                            )
                        ),
                    )
                )
            },
        ),
        api.BatchSpec(
            inputs={
                "graph": api.Input(
                    api.NeighborhoodSource("nbhd"),
                    api.Graph(
                        node_fields={
                            "change_request": api.Fields(cr_fields),
                            "groups": api.Fields(group_fields),
                        }
                    ),
                    None,
                )
            },
            batching=api.Batching(max_samples=max_samples),
        ),
    )


def _entity_contract(schema: api.DataSchema, *, max_samples: int = 4) -> api.DataLoaderSpec:
    return api.DataLoaderSpec(
        schema,
        api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            entity_values={
                "state": api.Field(column="state"),
                "priority": api.Field(column="priority"),
                "assignment_group": api.Field(column="assignment_group"),
            },
        ),
        api.BatchSpec(
            inputs={
                "entity": api.Input(
                    api.EntitySource(),
                    api.Fields(
                        (
                            api.Encode("state", api.Raw()),
                            api.Encode("priority", api.Raw()),
                            api.Encode("assignment_group", api.Raw()),
                        )
                    ),
                    api.Separate(),
                )
            },
            batching=api.Batching(max_samples=max_samples),
        ),
    )


def _ensure_v2_metadata_layout(index: Path) -> None:
    """Ensure the index uses the v2 stub + index_metadata.v2.json layout.

    On wheels that already write index_metadata.v2.json, this is a no-op.
    On slightly older wheels, this converts index_metadata.json to the exact
    v2 stub format produced by diskgraph_core::metadata::v2_metadata_stub_json.
    """
    v2_path = index / "index_metadata.v2.json"
    if v2_path.is_file():
        return
    meta_path = index / "index_metadata.json"
    meta = json.loads(meta_path.read_text())
    required_features = list(meta.get("required_features") or [])
    if (index / "versions" / "manifest.json").is_file() and "versions/v2" not in required_features:
        required_features.append("versions/v2")
    if (
        (index / "versions" / "_edges" / "manifest.json").is_file()
        and "edge_versions/v1" not in required_features
    ):
        required_features.append("edge_versions/v1")
    meta["required_features"] = required_features
    v2_path.write_text(json.dumps(meta, indent=2) + "\n")
    stub = {
        "format_version": 2,
        "metadata_file": "index_metadata.v2.json",
        "index_build_id": meta.get("index_build_id"),
        "timestamp_unit": meta.get("timestamp_unit"),
        "required_features": required_features,
        "error": (
            "This DiskGraph index contains temporal history and cannot be opened "
            "by older DiskGraph wheels that lack temporal-history support."
        ),
    }
    meta_path.write_text(json.dumps(stub, indent=2) + "\n")


def _extract_columnar_cr_and_groups(batch) -> dict[str, tuple[str, str, int, list[str]]]:
    """Map sample_id -> (state, priority, assignment_group, sorted target group names)."""
    graph = batch.inputs["graph"]
    sample_ids = list(batch.metadata["sample_ids"])
    cr = graph.nodes["change_request"]
    groups = graph.nodes["groups"]
    edge = graph.edges["assigned_to"]

    cr_owners = cr.owners.to_pylist()
    states = cr.features["state"].to_pylist()
    priorities = cr.features["priority"].to_pylist()
    agroups = cr.features["assignment_group"].to_pylist()

    group_owners = groups.owners.to_pylist()
    group_names = groups.features["name"].to_pylist()

    cr_by_owner: dict[int, tuple[str, str, int]] = {}
    for idx, owner in enumerate(cr_owners):
        cr_by_owner[owner] = (states[idx], priorities[idx], agroups[idx])

    groups_by_owner: dict[int, list[str]] = {i: [] for i in range(len(sample_ids))}
    for src_idx, dst_idx in zip(
        edge.index["source"].to_pylist(),
        edge.index["destination"].to_pylist(),
        strict=True,
    ):
        assert cr_owners[src_idx] == group_owners[dst_idx]
        groups_by_owner[cr_owners[src_idx]].append(group_names[dst_idx])

    return {
        sample_ids[owner]: (*cr_by_owner[owner], sorted(groups_by_owner[owner]))
        for owner in range(len(sample_ids))
    }


def _raw_values(field_output) -> list:
    values = field_output["values"]
    return values.tolist() if hasattr(values, "tolist") else list(values)


def _extract_inspectable_cr_and_groups(batch) -> dict[str, tuple[str, str, int, list[str]]]:
    """Map sample_id -> (state, priority, assignment_group, sorted target group names)."""
    graph = batch.inputs["graph"]
    sample_ids = list(batch.metadata["sample_ids"])
    cr = graph["nodes"]["change_request"]
    groups = graph["nodes"]["groups"]
    edge_index = graph["edges"]["assigned_to"]["index"]

    cr_owners = cr["batch"].tolist()
    states = _raw_values(cr["features"]["state"])
    priorities = _raw_values(cr["features"]["priority"])
    agroups = _raw_values(cr["features"]["assignment_group"])

    group_owners = groups["batch"].tolist()
    group_names = _raw_values(groups["features"]["name"])

    cr_by_owner: dict[int, tuple[str, str, int]] = {}
    for idx, owner in enumerate(cr_owners):
        cr_by_owner[owner] = (states[idx], priorities[idx], agroups[idx])

    groups_by_owner: dict[int, list[str]] = {i: [] for i in range(len(sample_ids))}
    for src_idx, dst_idx in zip(edge_index[0].tolist(), edge_index[1].tolist(), strict=True):
        assert cr_owners[src_idx] == group_owners[dst_idx]
        groups_by_owner[cr_owners[src_idx]].append(group_names[dst_idx])

    return {
        sample_ids[owner]: (*cr_by_owner[owner], sorted(groups_by_owner[owner]))
        for owner in range(len(sample_ids))
    }


# ---------------------------------------------------------------------------
# 1. Native DiskGraphEngine(history=..., allow_mutable_fkeys=True)
#    columnar & inspectable + same entity at two timestamps + reverse traversal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("output_format", ["columnar", "inspectable"])
def test_native_history_pit_attributes_and_mutable_fk_same_batch(tmp_path, output_format):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _graph_contract(schema, root_table="change_request", direction="forward")

    anchor_path = tmp_path / "anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "cr_id": pa.array([1, 1, 1, 2], pa.int64()),
                "as_of": pa.array([800, 1_200, 2_500, 1_000], pa.timestamp("s")),
                "sample_id": pa.array(["cr1_before", "cr1_mid", "cr1_after", "cr2_before"]),
            }
        ),
        anchor_path,
    )
    anchors = api.AnchorTable(
        api.Parquet(str(anchor_path)),
        entity_id="cr_id",
        as_of_time="as_of",
        sample_id="sample_id",
    )

    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    assert engine.has_history is True

    with api.prepare(contract, dataset, engine) as plan:
        assert plan._source.has_history is True
        with plan.materialize(anchors) as task:
            batches = list(task.batches(output_format=output_format))
            assert len(batches) == 1
            batch = batches[0]
            observed = (
                _extract_columnar_cr_and_groups(batch)
                if output_format == "columnar"
                else _extract_inspectable_cr_and_groups(batch)
            )

    assert observed == {
        "cr1_before": ("open", "low", 10, ["Group A"]),
        "cr1_mid": ("in_progress", "high", 20, ["Group B"]),
        "cr1_after": ("closed", "high", 20, ["Group B"]),
        "cr2_before": ("open", "medium", 10, ["Group A"]),
    }


@pytest.mark.parametrize("output_format", ["columnar", "inspectable"])
def test_reverse_traversal_from_non_temporal_lookup_table(tmp_path, output_format):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _graph_contract(schema, root_table="groups", direction="reverse", fanout=10)

    anchor_path = tmp_path / "group_anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "group_id": pa.array([10, 10, 20, 20], pa.int64()),
                "as_of": pa.array([800, 1_200, 800, 1_200], pa.timestamp("s")),
                "sample_id": pa.array(["g10_early", "g10_mid", "g20_early", "g20_mid"]),
            }
        ),
        anchor_path,
    )
    anchors = api.AnchorTable(
        api.Parquet(str(anchor_path)),
        entity_id="group_id",
        as_of_time="as_of",
        sample_id="sample_id",
    )

    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )

    with api.prepare(contract, dataset, engine) as plan:
        with plan.materialize(anchors) as task:
            batch = next(iter(task.batches(output_format=output_format)))
            sample_ids = list(batch.metadata["sample_ids"])
            graph = batch.inputs["graph"]
            if output_format == "columnar":
                cr_ids = graph.nodes["change_request"].ids.to_pylist()
                cr_owners = graph.nodes["change_request"].owners.to_pylist()
                cr_states = graph.nodes["change_request"].features["state"].to_pylist()
            else:
                cr = graph["nodes"]["change_request"]
                cr_ids = cr["ids"].tolist()
                cr_owners = cr["batch"].tolist()
                cr_states = _raw_values(cr["features"]["state"])

            members_by_sample: dict[str, set[tuple[int, str]]] = {sid: set() for sid in sample_ids}
            for cr_id, owner, state in zip(cr_ids, cr_owners, cr_states, strict=True):
                members_by_sample[sample_ids[owner]].add((cr_id, state))

    # At t=800: Group 10 owns CR 1 (open) & CR 2 (open); Group 20 owns nothing.
    # At t=1200: CR 1 moved to Group 20 (in_progress); Group 10 only owns CR 2 (open).
    assert members_by_sample == {
        "g10_early": {(1, "open"), (2, "open")},
        "g10_mid": {(2, "open")},
        "g20_early": set(),
        "g20_mid": {(1, "in_progress")},
    }


# ---------------------------------------------------------------------------
# 2. All-NON_TEMPORAL schema + history=...
# ---------------------------------------------------------------------------


def test_non_temporal_schema_with_history_requires_as_of_time_and_serves_pit(tmp_path):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=False)
    graph_spec = _graph_contract(schema, root_table="change_request", direction="forward")
    assert graph_spec.requires_anchor_time is False

    anchor_path = tmp_path / "anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "cr_id": pa.array([1, 1], pa.int64()),
                "as_of": pa.array([800, 1_200], pa.timestamp("s")),
                "sample_id": pa.array(["before", "after"]),
            }
        ),
        anchor_path,
    )
    anchors_without_time = api.AnchorTable(
        api.Parquet(str(anchor_path)),
        entity_id="cr_id",
        sample_id="sample_id",
    )
    anchors_with_time = api.AnchorTable(
        api.Parquet(str(anchor_path)),
        entity_id="cr_id",
        as_of_time="as_of",
        sample_id="sample_id",
    )

    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    assert engine.has_history is True

    # Without as_of_time -> check() refuses with anchors.as_of_time issue.
    missing_time_issues = api.check(graph_spec, dataset, engine, anchors=anchors_without_time)
    assert any(issue.path == "anchors.as_of_time" for issue in missing_time_issues)
    assert any("temporal history" in issue.message for issue in missing_time_issues)

    # With as_of_time -> check() succeeds even though all tables are NON_TEMPORAL.
    assert api.check(graph_spec, dataset, engine, anchors=anchors_with_time) == ()

    with api.prepare(graph_spec, dataset, engine) as plan:
        with pytest.raises(api.ValidationError, match="temporal history"):
            plan.materialize(anchors_without_time)
        with plan.materialize(anchors_with_time) as task:
            batch = next(iter(task.batches(output_format="columnar")))
            assert _extract_columnar_cr_and_groups(batch) == {
                "before": ("open", "low", 10, ["Group A"]),
                "after": ("in_progress", "high", 20, ["Group B"]),
            }

    # Also test EntitySource on all-NON_TEMPORAL schema + history.
    entity_spec = _entity_contract(schema)
    assert entity_spec.requires_anchor_time is False
    assert api.check(entity_spec, dataset, engine, anchors=anchors_with_time) == ()
    with api.prepare(entity_spec, dataset, engine) as plan:
        with plan.materialize(anchors_with_time) as task:
            batch = next(iter(task.batches(output_format="inspectable")))
            by_sid = {
                sid: (state, priority, agroup)
                for sid, state, priority, agroup in zip(
                    batch.metadata["sample_ids"],
                    _raw_values(batch.inputs["entity"]["state"]),
                    _raw_values(batch.inputs["entity"]["priority"]),
                    _raw_values(batch.inputs["entity"]["assignment_group"]),
                    strict=True,
                )
            }
            assert by_sid == {
                "before": ("open", "low", 10),
                "after": ("in_progress", "high", 20),
            }


# ---------------------------------------------------------------------------
# 3. DiskGraphEngine.from_snapshot(...) on existing versioned index
#    (both index_manifest.json and native _MANIFEST.json)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("manifest_kind", ["pytorch", "native"])
def test_from_snapshot_opens_versioned_index_and_serves_pit_without_dataset(
    tmp_path, manifest_kind
):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _graph_contract(schema, root_table="change_request", direction="forward")

    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    with api.prepare(contract, dataset, engine):
        pass
    index = engine.index

    if manifest_kind == "native":
        # Create a pure native snapshot with _MANIFEST.json + _SUCCESS and no index_manifest.json.
        config_json = (index / "diskgraph_config.json").read_text()
        history_json = json.dumps(history)
        native_id = diskgraph.new_index_build_id()
        native_index = tmp_path / "indexes" / native_id
        diskgraph.ingest(
            config_json,
            str(native_index),
            col_stats=False,
            cat_count_strategy="none",
            success_marker_content="{}",
            index_build_id=native_id,
        )
        diskgraph.build_versions(str(native_index), history_json, allow_mutable_fkeys=True)
        assert (native_index / "_MANIFEST.json").is_file()
        assert not (native_index / "index_manifest.json").exists()
        index = native_index
    else:
        assert (index / "index_manifest.json").is_file()

    assert (index / "versions" / "manifest.json").is_file()
    assert (index / "versions" / "_edges" / "manifest.json").is_file()

    # Delete source Parquet files to prove snapshot opening never touches them.
    shutil.rmtree(tmp_path / "sources")

    reopened = api.DiskGraphEngine.from_snapshot(_snapshot(index), num_threads=1)
    assert reopened.has_history is True
    assert "change_request" in reopened._binding.versioned_tables
    assert reopened._binding.versioned_relations

    anchor_path = tmp_path / "snapshot_anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "cr_id": pa.array([1, 1], pa.int64()),
                "as_of": pa.array([800, 1_200], pa.timestamp("s")),
                "sample_id": pa.array(["t800", "t1200"]),
            }
        ),
        anchor_path,
    )
    anchors = api.AnchorTable(
        api.Parquet(str(anchor_path)),
        entity_id="cr_id",
        as_of_time="as_of",
        sample_id="sample_id",
    )

    with api.prepare(contract=contract, engine=reopened) as plan:
        with plan.materialize(anchors) as task:
            batch = next(iter(task.batches(output_format="columnar")))
            assert _extract_columnar_cr_and_groups(batch) == {
                "t800": ("open", "low", 10, ["Group A"]),
                "t1200": ("in_progress", "high", 20, ["Group B"]),
            }


# ---------------------------------------------------------------------------
# 4. preview() and request_batches() return exact PIT attributes
#    (exercises _feature_arrays anchor_times grouping & PyArrow take scatter)
# ---------------------------------------------------------------------------


def test_preview_and_request_batches_return_exact_pit_attributes(tmp_path):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    requests = [
        api.SampleRequest("cr1_t2500", 1, 2_500),
        api.SampleRequest("cr1_t800", 1, 800),
        api.SampleRequest("cr2_t1000", 2, 1_000),
        api.SampleRequest("cr1_t1200", 1, 1_200),
        api.SampleRequest("cr2_t2000", 2, 2_000),
    ]

    # (a) EntitySource via preview() and request_batches() (interleaved cutoffs).
    entity_spec = _entity_contract(schema, max_samples=5)
    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    preview_result = api.preview(entity_spec, dataset, engine, requests)
    expected_entity = {
        "cr1_t2500": ("closed", "high", 20),
        "cr1_t800": ("open", "low", 10),
        "cr2_t1000": ("open", "medium", 10),
        "cr1_t1200": ("in_progress", "high", 20),
        "cr2_t2000": ("closed", "low", 30),
    }
    observed_preview = {
        sid: (state, priority, agroup)
        for sid, state, priority, agroup in zip(
            preview_result.batch.metadata["sample_ids"],
            _raw_values(preview_result.batch.inputs["entity"]["state"]),
            _raw_values(preview_result.batch.inputs["entity"]["priority"]),
            _raw_values(preview_result.batch.inputs["entity"]["assignment_group"]),
            strict=True,
        )
    }
    assert observed_preview == expected_entity

    with api.prepare(entity_spec, dataset, engine) as plan:
        with plan.materialize(requests) as task:
            batch = next(iter(task.request_batches(requests, output_format="inspectable")))
            observed_req = {
                sid: (state, priority, agroup)
                for sid, state, priority, agroup in zip(
                    batch.metadata["sample_ids"],
                    _raw_values(batch.inputs["entity"]["state"]),
                    _raw_values(batch.inputs["entity"]["priority"]),
                    _raw_values(batch.inputs["entity"]["assignment_group"]),
                    strict=True,
                )
            }
            assert observed_req == expected_entity

    # (b) Graph input via preview() and request_batches() (also exercises fit_graph_fields
    #     with a Vocabulary encoder and _graph_output with root_cutoffs).
    graph_spec = _graph_contract(
        schema,
        root_table="change_request",
        direction="forward",
        max_samples=5,
        include_encoders=True,
    )
    graph_preview = api.preview(graph_spec, dataset, engine, requests)
    graph = graph_preview.batch.inputs["graph"]
    cr_owners = graph["nodes"]["change_request"]["batch"].tolist()
    encoded_states = _raw_values(graph["nodes"]["change_request"]["features"]["state"])
    priorities = _raw_values(graph["nodes"]["change_request"]["features"]["priority"])
    agroups = _raw_values(graph["nodes"]["change_request"]["features"]["assignment_group"])
    group_owners = graph["nodes"]["groups"]["batch"].tolist()
    group_names = _raw_values(graph["nodes"]["groups"]["features"]["name"])
    edge_index = graph["edges"]["assigned_to"]["index"]

    by_sid = {}
    state_by_sid = {}
    sample_ids = list(graph_preview.batch.metadata["sample_ids"])
    groups_by_owner: dict[int, list[str]] = {i: [] for i in range(len(sample_ids))}
    for src_idx, dst_idx in zip(edge_index[0].tolist(), edge_index[1].tolist(), strict=True):
        assert cr_owners[src_idx] == group_owners[dst_idx]
        groups_by_owner[cr_owners[src_idx]].append(group_names[dst_idx])
    for idx, owner in enumerate(cr_owners):
        sid = sample_ids[owner]
        state_by_sid[sid] = encoded_states[idx]
        by_sid[sid] = (
            priorities[idx],
            agroups[idx],
            sorted(groups_by_owner[owner]),
        )

    assert by_sid == {
        "cr1_t2500": ("high", 20, ["Group B"]),
        "cr1_t800": ("low", 10, ["Group A"]),
        "cr2_t1000": ("medium", 10, ["Group A"]),
        "cr1_t1200": ("high", 20, ["Group B"]),
        "cr2_t2000": ("low", 30, ["Group C"]),
    }
    # Changed column 'state' is fitted from PIT values, not base-row stats ('closed' only):
    # early ('open'), mid ('in_progress'), and late ('closed') must get 3 distinct known IDs.
    assert state_by_sid["cr1_t800"] == state_by_sid["cr2_t1000"]
    assert state_by_sid["cr1_t2500"] == state_by_sid["cr2_t2000"]
    distinct_states = {
        state_by_sid["cr1_t800"],
        state_by_sid["cr1_t1200"],
        state_by_sid["cr1_t2500"],
    }
    assert len(distinct_states) == 3
    assert all(code > 0 for code in distinct_states)

    # Verify request_batches() with Raw graph fields returns exact PIT state/priority/group.
    raw_graph_spec = _graph_contract(
        schema, root_table="change_request", direction="forward", max_samples=5
    )
    with api.prepare(raw_graph_spec, dataset, engine) as plan:
        with plan.materialize(requests) as task:
            batch = next(iter(task.request_batches(requests, output_format="inspectable")))
            assert _extract_inspectable_cr_and_groups(batch) == {
                "cr1_t2500": ("closed", "high", 20, ["Group B"]),
                "cr1_t800": ("open", "low", 10, ["Group A"]),
                "cr2_t1000": ("open", "medium", 10, ["Group A"]),
                "cr1_t1200": ("in_progress", "high", 20, ["Group B"]),
                "cr2_t2000": ("closed", "low", 30, ["Group C"]),
            }


# ---------------------------------------------------------------------------
# 5. Fail-closed checks, JSON file paths, option validation, binding reuse
# ---------------------------------------------------------------------------


def test_history_json_file_resolves_relative_paths_and_rejects_remote_uris(tmp_path):
    schema, dataset, _, audit_path = _build_change_request_fixture(tmp_path, cr_temporal=True)
    history_file = tmp_path / "sources" / "history.json"
    history_file.write_text(
        json.dumps(
            {
                "tables": {
                    "change_request": {
                        "audit_log": {
                            "paths": ["audit.parquet"],
                            **AUDIT_ROLES,
                        }
                    }
                }
            }
        )
    )

    normalized, payload = _history_payload(
        history_file,
        history_mode="versions",
        allow_mutable_fkeys=True,
        max_versions_per_node=50,
    )
    assert normalized["tables"]["change_request"]["audit_log"]["paths"] == [
        str(audit_path.resolve())
    ]
    assert payload["files"]["tables.change_request.audit_log"][0]["path"] == str(
        audit_path.resolve()
    )

    # Also verify top-level unified audit_log relative path resolution.
    unified_file = tmp_path / "sources" / "unified_history.json"
    unified_file.write_text(
        json.dumps(
            {
                "audit_log": {
                    "paths": ["audit.parquet"],
                    "table_column": "tbl",
                    **AUDIT_ROLES,
                }
            }
        )
    )
    unified_norm, unified_payload = _history_payload(
        unified_file,
        history_mode="versions",
        allow_mutable_fkeys=False,
        max_versions_per_node=50,
    )
    assert unified_norm["audit_log"]["paths"] == [str(audit_path.resolve())]
    assert unified_payload["files"]["audit_log"][0]["path"] == str(audit_path.resolve())

    # Remote URI must be rejected with DG-REMOTE-PARQUET.
    with pytest.raises(ValueError, match="DG-REMOTE-PARQUET"):
        _history_payload(
            {
                "tables": {
                    "change_request": {
                        "audit_log": {
                            "paths": ["s3://bucket/audit.parquet"],
                            **AUDIT_ROLES,
                        }
                    }
                }
            },
            history_mode="versions",
            allow_mutable_fkeys=False,
            max_versions_per_node=50,
        )

    # Passing history_file path directly to DiskGraphEngine builds cleanly.
    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history_file,
        allow_mutable_fkeys=True,
    )
    with api.prepare(_entity_contract(schema), dataset, engine) as plan:
        assert plan._source.has_history is True


@pytest.mark.parametrize(
    "kwargs,exc",
    [
        ({"history_mode": "event_table"}, ValueError),
        ({"allow_mutable_fkeys": "yes"}, TypeError),
        ({"max_versions_per_node": 0}, ValueError),
        ({"max_versions_per_node": -5}, ValueError),
        ({"max_versions_per_node": True}, ValueError),
        ({"mem_budget_mb": 0}, ValueError),
        ({"mem_budget_mb": False}, ValueError),
        ({"history": 123}, TypeError),
    ],
)
def test_engine_eagerly_validates_history_options(kwargs, exc):
    with pytest.raises(exc):
        api.DiskGraphEngine(**kwargs)


def test_fail_closed_v2_metadata_and_sidecar_verification(tmp_path):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _graph_contract(schema, root_table="change_request", direction="forward")
    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    with api.prepare(contract, dataset, engine):
        pass
    base = engine.index
    _ensure_v2_metadata_layout(base)
    assert read_index_metadata(base)["index_build_id"] == engine.index_build_id

    # Verify a v2-stub snapshot opens cleanly with read_index_metadata + from_snapshot.
    v2_reopened = api.DiskGraphEngine.from_snapshot(_snapshot(base), num_threads=1)
    assert v2_reopened.has_history is True
    assert "change_request" in v2_reopened._binding.versioned_tables

    # (a) Missing index_metadata.v2.json fails closed.
    missing_v2 = tmp_path / "indexes" / "missing_v2"
    shutil.copytree(base, missing_v2)
    (missing_v2 / "index_metadata.v2.json").unlink()
    with pytest.raises(ValueError, match="index_metadata.v2.json"):
        read_index_metadata(missing_v2)
    with pytest.raises(ValueError, match="index_metadata.v2.json"):
        api.DiskGraphEngine.from_snapshot(_snapshot(missing_v2))

    # (b) Corrupt index_metadata.v2.json fails closed.
    corrupt_v2 = tmp_path / "indexes" / "corrupt_v2"
    shutil.copytree(base, corrupt_v2)
    (corrupt_v2 / "index_metadata.v2.json").write_text("{not valid json")
    with pytest.raises(ValueError, match="index_metadata.v2.json"):
        read_index_metadata(corrupt_v2)

    # (c) Unsupported metadata_file redirect fails closed.
    bad_redirect = tmp_path / "indexes" / "bad_redirect"
    shutil.copytree(base, bad_redirect)
    stub = json.loads((bad_redirect / "index_metadata.json").read_text())
    stub["metadata_file"] = "other.json"
    (bad_redirect / "index_metadata.json").write_text(json.dumps(stub))
    with pytest.raises(ValueError, match="unsupported DiskGraph metadata redirect"):
        read_index_metadata(bad_redirect)

    # (d) Stub vs v2 field mismatch fails closed.
    mismatch_v2 = tmp_path / "indexes" / "mismatch_v2"
    shutil.copytree(base, mismatch_v2)
    v2 = json.loads((mismatch_v2 / "index_metadata.v2.json").read_text())
    v2["index_build_id"] = "tampered-build-id"
    (mismatch_v2 / "index_metadata.v2.json").write_text(json.dumps(v2))
    with pytest.raises(ValueError, match="inconsistent DiskGraph metadata field"):
        read_index_metadata(mismatch_v2)

    # (e) Missing versions/manifest.json when required_features declares versions/v2 fails closed.
    missing_ver = tmp_path / "indexes" / "missing_ver"
    shutil.copytree(base, missing_ver)
    (missing_ver / "versions" / "manifest.json").unlink()
    with pytest.raises((ValueError, diskgraph.DiskgraphDataError), match="versions/v2"):
        read_versioned_info(missing_ver)
    with pytest.raises((ValueError, diskgraph.DiskgraphDataError), match="versions/v2"):
        api.DiskGraphEngine.from_snapshot(_snapshot(missing_ver))

    # (f) Missing versions/_edges/manifest.json when edge_versions/v1 is required fails closed.
    missing_edge_ver = tmp_path / "indexes" / "missing_edge_ver"
    shutil.copytree(base, missing_edge_ver)
    (missing_edge_ver / "versions" / "_edges" / "manifest.json").unlink()
    with pytest.raises((ValueError, diskgraph.DiskgraphDataError), match="edge_versions/v1"):
        read_versioned_info(missing_edge_ver)


def test_modified_audit_log_invalidates_index_reuse_and_tampered_manifest_fails_validate_files(
    tmp_path,
):
    schema, dataset, history, audit_path = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _graph_contract(schema, root_table="change_request", direction="forward")
    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    with api.prepare(contract, dataset, engine):
        pass
    index = engine.index

    # Reusing the same engine with unchanged history succeeds.
    with api.prepare(contract, dataset, engine):
        pass

    # Reusing without history fails validate_binding.
    with pytest.raises(ValueError, match="different history"):
        ensure_diskgraph_index(schema, dataset, index, index_build_id=engine.index_build_id)

    # Binding a snapshot, then tampering with versions/manifest.json fails validate_files().
    bound_engine = api.DiskGraphEngine.from_snapshot(_snapshot(index), num_threads=1)
    manifest_path = index / "versions" / "manifest.json"
    original_manifest = manifest_path.read_text()
    try:
        manifest_path.write_text(original_manifest + " ")
        with pytest.raises(ValueError, match="metadata changed after binding"):
            bound_engine._binding.validate_files()
        with pytest.raises(ValueError, match="metadata changed after binding"):
            api.prepare(contract=contract, engine=bound_engine)
    finally:
        manifest_path.write_text(original_manifest)

    # Modifying the audit log Parquet file invalidates index reuse via validate_binding.
    _write_audit_parquet(
        audit_path,
        [
            (1, "state", "open", "in_progress", 1_000),
            (1, "priority", "low", "high", 1_000),
            (1, "assignment_group", "10", "20", 1_000),
            (1, "state", "in_progress", "closed", 2_000),
            (2, "state", "open", "closed", 1_500),
            (2, "priority", "medium", "low", 1_500),
            (2, "assignment_group", "10", "30", 1_500),
            (2, "priority", "low", "critical", 2_500),
        ],
    )
    with pytest.raises(ValueError, match="different history"):
        api.prepare(contract, dataset, engine)


# ---------------------------------------------------------------------------
# 6. InMemoryRows anchors on versioned snapshot, public versioned metadata API,
#    uniform_fallback promotion, and max_versions_per_node cap vs unbounded
# ---------------------------------------------------------------------------


def test_in_memory_rows_anchors_against_versioned_snapshot_columnar(tmp_path):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _graph_contract(schema, root_table="change_request", direction="forward")

    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    with api.prepare(contract, dataset, engine):
        pass
    index = engine.index

    # Remove source Parquet files to verify snapshot serves purely from index.
    shutil.rmtree(tmp_path / "sources")

    reopened = api.DiskGraphEngine.from_snapshot(_snapshot(index), num_threads=1)
    anchors = api.AnchorTable(
        api.InMemoryRows(
            [
                {"cr_id": 1, "as_of": 800, "sample_id": "cr1_before"},
                {"cr_id": 1, "as_of": 1_200, "sample_id": "cr1_mid"},
                {"cr_id": 1, "as_of": 2_500, "sample_id": "cr1_after"},
                {"cr_id": 2, "as_of": 1_000, "sample_id": "cr2_before"},
            ]
        ),
        entity_id="cr_id",
        as_of_time="as_of",
        sample_id="sample_id",
    )

    with api.prepare(contract=contract, engine=reopened) as plan:
        with plan.materialize(anchors) as task:
            batches = list(task.batches(output_format="columnar"))
            assert len(batches) == 1
            assert _extract_columnar_cr_and_groups(batches[0]) == {
                "cr1_before": ("open", "low", 10, ["Group A"]),
                "cr1_mid": ("in_progress", "high", 20, ["Group B"]),
                "cr1_after": ("closed", "high", 20, ["Group B"]),
                "cr2_before": ("open", "medium", 10, ["Group A"]),
            }


def test_versioned_metadata_properties_and_sampling_plan_fallback(tmp_path):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _graph_contract(schema, root_table="change_request", direction="forward")

    # Unversioned engine reports empty versioned sets before and after prepare().
    plain_engine = api.DiskGraphEngine(num_threads=1)
    assert plain_engine.versioned_tables == frozenset()
    assert plain_engine.versioned_relations == frozenset()
    assert plain_engine.has_versioned_relation("assigned_to") is False
    with api.prepare(contract, dataset, plain_engine) as plain_plan:
        assert plain_engine.versioned_tables == frozenset()
        assert plain_engine.versioned_relations == frozenset()
        assert plain_engine.has_versioned_relation("assigned_to") is False
        # Unversioned NON_TEMPORAL target keeps uniform + RejectPlan.
        plain_sp, _ = plain_plan._source._sampling_plan(
            plain_plan.contract.sample.neighborhoods["nbhd"]
        )
        assert "Uniform" in repr(plain_sp)
        assert "RejectPlan" in repr(plain_sp)

    # Fresh versioned engine before prepare(): index not yet materialized.
    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    assert engine.has_history is True
    assert engine.versioned_tables == frozenset()
    assert engine.versioned_relations == frozenset()
    assert engine.has_versioned_relation("assigned_to") is False

    with api.prepare(contract, dataset, engine) as plan:
        # Promoted traversal to NON_TEMPORAL target uses TemporalMostRecent + UniformFallback.
        versioned_sp, _ = plan._source._sampling_plan(
            plan.contract.sample.neighborhoods["nbhd"]
        )
        assert "TemporalMostRecent" in repr(versioned_sp)
        assert "UniformFallback" in repr(versioned_sp)

    # After prepare(): dataset engine exposes versioned metadata and logical relation lookup.
    assert engine.versioned_tables == frozenset({"change_request"})
    assert engine.versioned_relations
    assert engine.has_versioned_relation("assigned_to") is True
    assert engine.has_versioned_relation("assigned_to", "forward") is True
    assert engine.has_versioned_relation("assigned_to", "reverse") is True
    assert engine.has_versioned_relation("unknown_relation") is False
    for physical in engine.versioned_relations:
        assert engine.has_versioned_relation(physical) is True
    with pytest.raises(ValueError, match="direction"):
        engine.has_versioned_relation("assigned_to", "sideways")

    # Reopened from PyTorch snapshot preserves logical relation mapping.
    reopened = api.DiskGraphEngine.from_snapshot(_snapshot(engine.index), num_threads=1)
    assert reopened.versioned_tables == frozenset({"change_request"})
    assert reopened.versioned_relations == engine.versioned_relations
    assert reopened.has_versioned_relation("assigned_to", "forward") is True
    assert reopened.has_versioned_relation("assigned_to", "reverse") is True
    assert reopened.has_versioned_relation("unknown_relation") is False

    # Reopened from native _MANIFEST.json snapshot resolves physical relation names.
    config_json = (engine.index / "diskgraph_config.json").read_text()
    native_id = diskgraph.new_index_build_id()
    native_index = tmp_path / "indexes" / native_id
    diskgraph.ingest(
        config_json,
        str(native_index),
        col_stats=False,
        cat_count_strategy="none",
        success_marker_content="{}",
        index_build_id=native_id,
    )
    diskgraph.build_versions(str(native_index), json.dumps(history), allow_mutable_fkeys=True)
    native_reopened = api.DiskGraphEngine.from_snapshot(_snapshot(native_index), num_threads=1)
    assert native_reopened.versioned_tables == frozenset({"change_request"})
    assert native_reopened.versioned_relations == engine.versioned_relations
    physical_fwd = "change_request_assignment_group_to_groups_id"
    assert native_reopened.has_versioned_relation(physical_fwd, "forward") is True
    assert native_reopened.has_versioned_relation(physical_fwd, "reverse") is True


def test_max_versions_per_node_cap_and_unbounded(tmp_path):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _entity_contract(schema)

    # CR id=1 has 2 state changes (t=1000 and t=2000), so max_versions_per_node=1 must refuse.
    capped_engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
        max_versions_per_node=1,
    )
    with pytest.raises(diskgraph.DiskgraphDataError, match="max_versions_per_node"):
        with api.prepare(contract, dataset, capped_engine):
            pass

    # Build a 55-change history (> default cap of 50) to verify default refuses while None allows.
    many_root = tmp_path / "many"
    many_root.mkdir()
    cr_path = many_root / "change_request.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array([1], pa.int64()),
                "state": pa.array(["s55"], pa.string()),
                "priority": pa.array(["high"], pa.string()),
                "assignment_group": pa.array([10], pa.int64()),
                "created_at": pa.array([10], pa.timestamp("s")),
            }
        ),
        cr_path,
    )
    groups_path = many_root / "groups.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array([10], pa.int64()),
                "name": pa.array(["Group A"], pa.string()),
            }
        ),
        groups_path,
    )
    many_changes = [(1, "state", f"s{i}", f"s{i + 1}", 100 * (i + 1)) for i in range(55)]
    many_audit = _write_audit_parquet(many_root / "audit.parquet", many_changes)
    many_dataset = api.Dataset(
        {
            "groups": api.Parquet(str(groups_path)),
            "change_request": api.Parquet(str(cr_path)),
        }
    )
    many_history = {
        "tables": {
            "change_request": {
                "audit_log": {
                    "paths": [str(many_audit)],
                    **AUDIT_ROLES,
                }
            }
        }
    }

    default_capped = api.DiskGraphEngine(num_threads=1, history=many_history)
    with pytest.raises(diskgraph.DiskgraphDataError, match="max_versions_per_node"):
        with api.prepare(contract, many_dataset, default_capped):
            pass

    unbounded = api.DiskGraphEngine(
        num_threads=1,
        history=many_history,
        max_versions_per_node=None,
    )
    requests = [
        api.SampleRequest("t50", 1, 50),
        api.SampleRequest("t2550", 1, 2_550),
        api.SampleRequest("t6000", 1, 6_000),
    ]
    result = api.preview(contract, many_dataset, unbounded, requests)
    states = dict(
        zip(
            result.batch.metadata["sample_ids"],
            _raw_values(result.batch.inputs["entity"]["state"]),
            strict=True,
        )
    )
    assert states == {
        "t50": "s0",
        "t2550": "s25",
        "t6000": "s55",
    }


# ---------------------------------------------------------------------------
# 7. Review regression tests: fail-closed metadata/required_features,
#    has_versioned_relation schema/direction resolution, _feature_arrays guards
# ---------------------------------------------------------------------------


def test_split_brain_v2_metadata_and_required_features_fail_closed(tmp_path):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _graph_contract(schema, root_table="change_request", direction="forward")
    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    with api.prepare(contract, dataset, engine):
        pass
    base = engine.index
    _ensure_v2_metadata_layout(base)

    # (a) Split-brain: index_metadata.v2.json exists alongside index_metadata.json
    #     that omits the "metadata_file" pointer.
    split_brain = tmp_path / "indexes" / "split_brain"
    shutil.copytree(base, split_brain)
    v2_payload = json.loads((split_brain / "index_metadata.v2.json").read_text())
    v2_payload.pop("metadata_file", None)
    (split_brain / "index_metadata.json").write_text(json.dumps(v2_payload))
    with pytest.raises(ValueError, match="metadata_file"):
        read_index_metadata(split_brain)
    with pytest.raises(ValueError, match="metadata_file"):
        open_index(split_brain)

    # (b) Unknown feature in required_features fails closed in read_versioned_info and open_index.
    unknown_feat = tmp_path / "indexes" / "unknown_feat"
    shutil.copytree(base, unknown_feat)
    for filename in ("index_metadata.json", "index_metadata.v2.json"):
        payload = json.loads((unknown_feat / filename).read_text())
        payload["required_features"] = ["versions/v2", "versions/v3"]
        (unknown_feat / filename).write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="versions/v3"):
        read_versioned_info(unknown_feat)
    with pytest.raises(ValueError, match="versions/v3"):
        open_index(unknown_feat)

    # (c) Non-list required_features (e.g. bare string or list with non-str) fails closed.
    for case_name, bad_value in (
        ("str_feat", "versions/v2"),
        ("int_elem_feat", ["versions/v2", 123]),
    ):
        bad_dir = tmp_path / "indexes" / case_name
        shutil.copytree(base, bad_dir)
        for filename in ("index_metadata.json", "index_metadata.v2.json"):
            payload = json.loads((bad_dir / filename).read_text())
            payload["required_features"] = bad_value
            (bad_dir / filename).write_text(json.dumps(payload))
        with pytest.raises(ValueError, match="required_features"):
            read_versioned_info(bad_dir)
        with pytest.raises(ValueError, match="required_features"):
            open_index(bad_dir)


def test_has_versioned_relation_custom_aliased_reversed_schema_and_physical_direction(tmp_path):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _graph_contract(schema, root_table="change_request", direction="forward")
    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    with api.prepare(contract, dataset, engine):
        pass

    reopened = api.DiskGraphEngine.from_snapshot(_snapshot(engine.index), num_threads=1)
    physical_fwd = "change_request_assignment_group_to_groups_id"
    physical_rev = f"{physical_fwd}_reverse"

    # Custom aliased & reversed DataSchema: logical forward goes groups -> change_request
    # (physical_rev), logical reverse goes change_request -> groups (physical_fwd).
    custom_schema = api.DataSchema(
        tables=schema.tables,
        relations=(
            api.RelationSpec("group_members", "groups", "id", "change_request", "assignment_group"),
        ),
    )

    assert reopened.has_versioned_relation("group_members") is False
    assert reopened.has_versioned_relation("group_members", "forward", schema=custom_schema) is True
    assert reopened.has_versioned_relation("group_members", "reverse", schema=custom_schema) is True

    # Restrict to forward physical edge only to verify directionality for both custom
    # aliased/reversed schemas and direct physical names.
    fwd_only = api.DiskGraphEngine.from_snapshot(_snapshot(engine.index), num_threads=1)
    fwd_only._binding = replace(fwd_only._binding, versioned_relations=frozenset({physical_fwd}))

    assert (
        fwd_only.has_versioned_relation("group_members", "forward", schema=custom_schema) is False
    )
    assert fwd_only.has_versioned_relation("group_members", "reverse", schema=custom_schema) is True
    assert fwd_only.has_versioned_relation(physical_fwd, "forward") is True
    assert fwd_only.has_versioned_relation(physical_fwd, "reverse") is False
    assert fwd_only.has_versioned_relation(physical_rev, "forward") is False
    assert fwd_only.has_versioned_relation(physical_rev, "reverse") is True

    # Restrict to reverse physical edge only to verify the mirror case.
    rev_only = api.DiskGraphEngine.from_snapshot(_snapshot(engine.index), num_threads=1)
    rev_only._binding = replace(rev_only._binding, versioned_relations=frozenset({physical_rev}))

    assert rev_only.has_versioned_relation("group_members", "forward", schema=custom_schema) is True
    assert (
        rev_only.has_versioned_relation("group_members", "reverse", schema=custom_schema) is False
    )
    assert rev_only.has_versioned_relation(physical_fwd, "forward") is False
    assert rev_only.has_versioned_relation(physical_fwd, "reverse") is True
    assert rev_only.has_versioned_relation(physical_rev, "forward") is True
    assert rev_only.has_versioned_relation(physical_rev, "reverse") is False


def test_feature_arrays_empty_node_ids_and_anchor_times_length_validation(tmp_path):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _graph_contract(schema, root_table="change_request", direction="forward")
    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )

    with api.prepare(contract, dataset, engine) as plan:
        source = plan._source

        # Empty node_ids without runtime batch returns typed empty Arrow arrays.
        empty = source._feature_arrays(
            "change_request", [], ("state", "assignment_group"), anchor_times=[]
        )
        assert set(empty) == {"state", "assignment_group"}
        assert len(empty["state"]) == 0
        assert empty["state"].type == pa.string()
        assert len(empty["assignment_group"]) == 0
        assert empty["assignment_group"].type == pa.int64()

        # Empty node_ids with an active _runtime_batch having empty record_batches
        # must return early instead of calling pa.Table.from_batches([]).
        fake_runtime = SimpleNamespace(
            raw_features={"change_request": SimpleNamespace(record_batches=[])},
            graphs={
                "main": SimpleNamespace(node_ids={"change_request": pa.array([], pa.uint64())})
            },
        )
        saved_runtime = getattr(source, "_runtime_batch", None)
        source._runtime_batch = fake_runtime
        try:
            empty_with_runtime = source._feature_arrays(
                "change_request", [], ("state",), anchor_times=[]
            )
            assert len(empty_with_runtime["state"]) == 0
            assert empty_with_runtime["state"].type == pa.string()
            assert source._feature_arrays("change_request", [], (), anchor_times=[]) == {}
        finally:
            source._runtime_batch = saved_runtime

        # Mismatched anchor_times length fails closed even before early returns and
        # even for non-versioned tables.
        with pytest.raises(ValueError, match="anchor_times length"):
            source._feature_arrays("change_request", [], (), anchor_times=[1_000])
        with pytest.raises(ValueError, match="anchor_times length"):
            source._feature_arrays("change_request", [], ("state",), anchor_times=[1_000])
        with pytest.raises(ValueError, match="anchor_times length"):
            source._feature_arrays("change_request", [0, 1], ("state",), anchor_times=[1_000])
        with pytest.raises(ValueError, match="anchor_times length"):
            source._feature_arrays("groups", [0, 1], ("name",), anchor_times=[1_000])


# ---------------------------------------------------------------------------
# 8. Dated snapshots (times & snapshot_time + ignore_columns) and SCD2
#    in both versions mode (DiskGraphEngine) and event_table mode (from_snapshot)
#    plus _history_payload() validation & os.PathLike handling
# ---------------------------------------------------------------------------


class _StrPathLike:
    """Custom os.PathLike returning str to test generic PathLike support."""

    def __init__(self, value: str | Path) -> None:
        self._value = str(value)

    def __fspath__(self) -> str:
        return self._value


class _BytesPathLike:
    """Custom os.PathLike returning bytes (must be rejected cleanly)."""

    def __init__(self, value: bytes) -> None:
        self._value = value

    def __fspath__(self) -> bytes:
        return self._value


def _cr_state_table(
    states: list[str],
    priorities: list[str],
    assignment_groups: list[int],
    *,
    ids: list[int] | None = None,
    created_at: list[int] | None = None,
) -> pa.Table:
    row_ids = [1, 2] if ids is None else ids
    created = [500] * len(row_ids) if created_at is None else created_at
    return pa.table(
        {
            "id": pa.array(row_ids, pa.int64()),
            "state": pa.array(states, pa.string()),
            "priority": pa.array(priorities, pa.string()),
            "assignment_group": pa.array(assignment_groups, pa.int64()),
            "created_at": pa.array(created, pa.timestamp("s")),
        }
    )


def _build_state_history_fixture(
    root: Path,
    kind: str,
    *,
    use_pathlike: bool = False,
) -> tuple[api.DataSchema, api.Dataset, dict]:
    """Create change_request + groups dataset with snapshots or scd2 history.

    Timeline for change_request id=1 (created at t=500):
      - [600, 1000): state="open", priority="low", assignment_group=10 ("Group A")
      - [1000, 2000): state="in_progress", priority="high", assignment_group=20 ("Group B")
      - [2000, +inf): state="closed", priority="high", assignment_group=20 ("Group B")

    Timeline for change_request id=2 (created at t=500):
      - [600, 1500): state="open", priority="medium", assignment_group=10 ("Group A")
      - [1500, +inf): state="closed", priority="low", assignment_group=30 ("Group C")
    """
    schema, dataset, _, _ = _build_change_request_fixture(root, cr_temporal=True)
    sources = root / "sources"

    snap_specs = [
        (600, _cr_state_table(["open", "open"], ["low", "medium"], [10, 10])),
        (1_000, _cr_state_table(["in_progress", "open"], ["high", "medium"], [20, 10])),
        (1_500, _cr_state_table(["in_progress", "closed"], ["high", "low"], [20, 30])),
        (2_000, _cr_state_table(["closed", "closed"], ["high", "low"], [20, 30])),
    ]

    if kind == "snapshots_times":
        snap_paths: list[Path] = []
        times: list[str] = []
        for idx, (ts, tbl) in enumerate(snap_specs):
            path = sources / f"cr_snap_{idx}.parquet"
            pq.write_table(
                tbl.append_column("batch_tag", pa.array([f"b{idx}"] * len(tbl), pa.string())),
                path,
            )
            snap_paths.append(path)
            times.append(datetime.fromtimestamp(ts, tz=UTC).isoformat())
        raw_paths = [_StrPathLike(p) if use_pathlike else str(p) for p in snap_paths]
        table_history: dict = {
            "snapshots": {
                "paths": raw_paths,
                "times": times,
                "ignore_columns": ["batch_tag"],
            }
        }
    elif kind == "snapshots_column":
        stacked_dir = sources / "cr_stacked_snaps"
        stacked_dir.mkdir(parents=True, exist_ok=True)
        for part_idx, chunk in enumerate((snap_specs[:2], snap_specs[2:])):
            part_tbl = pa.concat_tables(
                [
                    tbl.append_column(
                        "snapshot_ts", pa.array([ts] * len(tbl), pa.timestamp("s"))
                    ).append_column("etl_run", pa.array([part_idx + 1] * len(tbl), pa.int64()))
                    for ts, tbl in chunk
                ]
            )
            pq.write_table(part_tbl, stacked_dir / f"part-{part_idx}.parquet")
        dir_ref = _StrPathLike(stacked_dir) if use_pathlike else str(stacked_dir)
        table_history = {
            "snapshots": {
                "paths": [dir_ref],
                "snapshot_time": "snapshot_ts",
                "ignore_columns": ["etl_run"],
            }
        }
    elif kind == "scd2":
        scd2_dir = sources / "cr_scd2"
        scd2_dir.mkdir(parents=True, exist_ok=True)
        part0 = _cr_state_table(
            ["open", "in_progress", "closed"],
            ["low", "high", "high"],
            [10, 20, 20],
            ids=[1, 1, 1],
        )
        part0 = (
            part0.append_column("valid_from", pa.array([600, 1_000, 2_000], pa.timestamp("s")))
            .append_column("valid_to", pa.array([1_000, 2_000, None], pa.timestamp("s")))
            .append_column("is_current", pa.array([False, False, True], pa.bool_()))
        )
        part1 = _cr_state_table(
            ["open", "closed"],
            ["medium", "low"],
            [10, 30],
            ids=[2, 2],
        )
        part1 = (
            part1.append_column("valid_from", pa.array([600, 1_500], pa.timestamp("s")))
            .append_column("valid_to", pa.array([1_500, None], pa.timestamp("s")))
            .append_column("is_current", pa.array([False, True], pa.bool_()))
        )
        pq.write_table(part0, scd2_dir / "part-0.parquet")
        pq.write_table(part1, scd2_dir / "part-1.parquet")
        dir_ref = _StrPathLike(scd2_dir) if use_pathlike else str(scd2_dir)
        table_history = {
            "scd2": {
                "paths": [dir_ref],
                "valid_from": "valid_from",
                "valid_to": "valid_to",
                "ignore_columns": ["is_current"],
            }
        }
    else:
        raise AssertionError(f"unexpected fixture kind: {kind!r}")

    return schema, dataset, {"tables": {"change_request": table_history}}


def _event_table_graph_contract(ev_schema: api.DataSchema) -> api.DataLoaderSpec:
    return api.DataLoaderSpec(
        ev_schema,
        api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            neighborhoods={
                "nbhd": api.NeighborhoodSpec(
                    (
                        api.GraphLayer(
                            (
                                api.GraphSample(
                                    "change_request__events_id_to_change_request_id",
                                    fanout=1,
                                    direction="reverse",
                                    strategy="recent",
                                ),
                            )
                        ),
                        api.GraphLayer(
                            (
                                api.GraphSample(
                                    "change_request__events_assignment_group_to_groups_id",
                                    fanout=1,
                                    direction="forward",
                                    strategy="uniform",
                                ),
                            )
                        ),
                    )
                )
            },
        ),
        api.BatchSpec(
            inputs={
                "graph": api.Input(
                    api.NeighborhoodSource("nbhd"),
                    api.Graph(
                        node_fields={
                            "change_request__events": api.Fields(
                                (
                                    api.Encode("state", api.Raw()),
                                    api.Encode("priority", api.Raw()),
                                    api.Encode("assignment_group", api.Raw()),
                                )
                            ),
                            "groups": api.Fields((api.Encode("name", api.Raw()),)),
                        }
                    ),
                    None,
                )
            },
            batching=api.Batching(max_samples=5),
        ),
    )


def _extract_columnar_event_table_cr_and_groups(
    batch,
) -> dict[str, tuple[str, str, int, list[str]]]:
    """Map sample_id -> (state, priority, assignment_group, sorted group names) for event_table."""
    graph = batch.inputs["graph"]
    sample_ids = list(batch.metadata["sample_ids"])
    ev = graph.nodes["change_request__events"]
    groups = graph.nodes["groups"]
    edge = graph.edges["change_request__events_assignment_group_to_groups_id"]

    ev_owners = ev.owners.to_pylist()
    states = ev.features["state"].to_pylist()
    priorities = ev.features["priority"].to_pylist()
    agroups = ev.features["assignment_group"].to_pylist()

    group_owners = groups.owners.to_pylist()
    group_names = groups.features["name"].to_pylist()

    ev_by_owner: dict[int, tuple[str, str, int]] = {}
    for idx, owner in enumerate(ev_owners):
        ev_by_owner[owner] = (states[idx], priorities[idx], agroups[idx])

    groups_by_owner: dict[int, list[str]] = {i: [] for i in range(len(sample_ids))}
    for src_idx, dst_idx in zip(
        edge.index["source"].to_pylist(),
        edge.index["destination"].to_pylist(),
        strict=True,
    ):
        assert ev_owners[src_idx] == group_owners[dst_idx]
        groups_by_owner[ev_owners[src_idx]].append(group_names[dst_idx])

    return {
        sample_ids[owner]: (*ev_by_owner[owner], sorted(groups_by_owner[owner]))
        for owner in range(len(sample_ids))
    }


def _pit_anchor_table(path: Path) -> api.AnchorTable:
    pq.write_table(
        pa.table(
            {
                "cr_id": pa.array([1, 1, 1, 2, 2], pa.int64()),
                "as_of": pa.array([800, 1_200, 2_500, 1_000, 2_000], pa.timestamp("s")),
                "sample_id": pa.array(
                    ["cr1_before", "cr1_mid", "cr1_after", "cr2_before", "cr2_after"]
                ),
            }
        ),
        path,
    )
    return api.AnchorTable(
        api.Parquet(str(path)),
        entity_id="cr_id",
        as_of_time="as_of",
        sample_id="sample_id",
    )


_EXPECTED_PIT_STATE = {
    "cr1_before": ("open", "low", 10, ["Group A"]),
    "cr1_mid": ("in_progress", "high", 20, ["Group B"]),
    "cr1_after": ("closed", "high", 20, ["Group B"]),
    "cr2_before": ("open", "medium", 10, ["Group A"]),
    "cr2_after": ("closed", "low", 30, ["Group C"]),
}


@pytest.mark.parametrize("kind", ["snapshots_times", "snapshots_column", "scd2"])
@pytest.mark.parametrize("output_format", ["columnar", "inspectable"])
def test_state_history_versions_mode_pit_features_and_mutable_fkeys(
    tmp_path, kind, output_format
):
    schema, dataset, history = _build_state_history_fixture(tmp_path, kind, use_pathlike=True)
    contract = _graph_contract(
        schema, root_table="change_request", direction="forward", max_samples=5
    )
    anchors = _pit_anchor_table(tmp_path / "anchors.parquet")

    # Refuses mutable FKs unless allow_mutable_fkeys=True.
    refused_engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=False,
    )
    with pytest.raises(diskgraph.DiskgraphDataError, match="foreign-key change"):
        with api.prepare(contract, dataset, refused_engine):
            pass

    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    assert engine.has_history is True

    with api.prepare(contract, dataset, engine) as plan:
        assert plan._source.has_history is True
        assert "change_request" in engine.versioned_tables
        assert engine.has_versioned_relation("assigned_to", "forward") is True
        assert engine.has_versioned_relation("assigned_to", "reverse") is True
        with plan.materialize(anchors) as task:
            batches = list(task.batches(output_format=output_format))
            assert len(batches) == 1
            observed = (
                _extract_columnar_cr_and_groups(batches[0])
                if output_format == "columnar"
                else _extract_inspectable_cr_and_groups(batches[0])
            )
    assert observed == _EXPECTED_PIT_STATE

    # Reverse traversal from NON_TEMPORAL lookup table sees PIT membership via edge versions.
    rev_contract = _graph_contract(schema, root_table="groups", direction="reverse", fanout=10)
    group_anchor_path = tmp_path / "group_anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "group_id": pa.array([10, 10, 20, 30], pa.int64()),
                "as_of": pa.array([800, 1_200, 1_200, 2_000], pa.timestamp("s")),
                "sample_id": pa.array(["g10_early", "g10_mid", "g20_mid", "g30_late"]),
            }
        ),
        group_anchor_path,
    )
    group_anchors = api.AnchorTable(
        api.Parquet(str(group_anchor_path)),
        entity_id="group_id",
        as_of_time="as_of",
        sample_id="sample_id",
    )
    with api.prepare(rev_contract, dataset, engine) as rev_plan:
        with rev_plan.materialize(group_anchors) as rev_task:
            batch = next(iter(rev_task.batches(output_format="columnar")))
            sample_ids = list(batch.metadata["sample_ids"])
            cr = batch.inputs["graph"].nodes["change_request"]
            members: dict[str, set[tuple[int, str]]] = {sid: set() for sid in sample_ids}
            for cr_id, owner, state in zip(
                cr.ids.to_pylist(),
                cr.owners.to_pylist(),
                cr.features["state"].to_pylist(),
                strict=True,
            ):
                members[sample_ids[owner]].add((cr_id, state))
    assert members == {
        "g10_early": {(1, "open"), (2, "open")},
        "g10_mid": {(2, "open")},
        "g20_mid": {(1, "in_progress")},
        "g30_late": {(2, "closed")},
    }


@pytest.mark.parametrize(
    "kind,expected_time_col",
    [
        ("snapshots_times", "changed_at"),
        ("snapshots_column", "snapshot_ts"),
        ("scd2", "valid_from"),
    ],
)
def test_state_history_event_table_mode_via_from_snapshot_pit_and_mutable_fkeys(
    tmp_path, kind, expected_time_col
):
    schema, dataset, history = _build_state_history_fixture(tmp_path, kind, use_pathlike=True)
    normalized_history, _ = _history_payload(
        history,
        history_mode="versions",
        allow_mutable_fkeys=True,
        max_versions_per_node=50,
    )
    config, _, _ = _compile_diskgraph_config(
        schema, dataset, num_shards=1, dataset_name="default"
    )
    config_json = json.dumps(config, sort_keys=True, separators=(",", ":"))
    history_json = json.dumps(normalized_history, sort_keys=True, separators=(",", ":"))

    # Refuses mutable FKs in event_table mode unless allow_mutable_fkeys=True.
    refused_index = tmp_path / "indexes" / diskgraph.new_index_build_id()
    with pytest.raises(diskgraph.DiskgraphDataError, match="foreign-key change"):
        diskgraph.ingest_with_history(
            config_json,
            history_json,
            str(refused_index),
            mode="event_table",
            allow_mutable_fkeys=False,
            col_stats=False,
            cat_count_strategy="none",
        )

    ev_id = diskgraph.new_index_build_id()
    ev_index = tmp_path / "indexes" / ev_id
    diskgraph.ingest_with_history(
        config_json,
        history_json,
        str(ev_index),
        mode="event_table",
        allow_mutable_fkeys=True,
        col_stats=False,
        cat_count_strategy="none",
        success_marker_content="{}",
        index_build_id=ev_id,
    )

    # Remove sources to prove from_snapshot serves PIT purely from the event_table snapshot.
    shutil.rmtree(tmp_path / "sources")

    reopened = api.DiskGraphEngine.from_snapshot(_snapshot(ev_index), num_threads=1)
    tables_by_name = {t.name: t for t in reopened.schema.tables}
    assert "change_request__events" in tables_by_name
    assert tables_by_name["change_request__events"].time_column == expected_time_col

    contract = _event_table_graph_contract(reopened.schema)
    anchors = _pit_anchor_table(tmp_path / "ev_anchors.parquet")
    with api.prepare(contract=contract, engine=reopened) as plan:
        with plan.materialize(anchors) as task:
            batches = list(task.batches(output_format="columnar"))
            assert len(batches) == 1
            assert _extract_columnar_event_table_cr_and_groups(batches[0]) == _EXPECTED_PIT_STATE


def test_history_payload_validation_kinds_snapshots_times_and_pathlike(tmp_path):
    part_dir = tmp_path / "parts"
    part_dir.mkdir()
    p0 = part_dir / "part-0.parquet"
    p1 = part_dir / "part-1.parquet"
    pq.write_table(pa.table({"id": [1]}), p0)
    pq.write_table(pa.table({"id": [2]}), p1)
    t0 = "2026-01-01T00:00:00+00:00"
    t1 = "2026-02-01T00:00:00+00:00"

    def _run(spec):
        return _history_payload(
            spec,
            history_mode="versions",
            allow_mutable_fkeys=False,
            max_versions_per_node=50,
        )

    # (a) Reject missing kind under tables.<name>.
    with pytest.raises(
        ValueError,
        match="needs exactly one of 'audit_log', 'snapshots', or 'scd2'",
    ):
        _run({"tables": {"change_request": {}}})

    # (b) Reject multiple kinds under tables.<name>.
    audit_entry = {"paths": [str(p0)], **AUDIT_ROLES}
    snap_entry = {"paths": [str(p0)], "times": [t0]}
    scd2_entry = {"paths": [str(p0)], "valid_from": "vf", "valid_to": "vt"}
    for multi in (
        {"audit_log": audit_entry, "snapshots": snap_entry},
        {"audit_log": audit_entry, "scd2": scd2_entry},
        {"snapshots": snap_entry, "scd2": scd2_entry},
        {"audit_log": audit_entry, "snapshots": snap_entry, "scd2": scd2_entry},
    ):
        with pytest.raises(
            ValueError,
            match="needs exactly one of 'audit_log', 'snapshots', or 'scd2'",
        ):
            _run({"tables": {"change_request": multi}})

    # (c) Reject directory or multi-file glob when snapshots uses 1:1 'times'.
    with pytest.raises(ValueError, match="exactly one Parquet file per path"):
        _run(
            {
                "tables": {
                    "change_request": {
                        "snapshots": {"paths": [str(part_dir)], "times": [t0]},
                    }
                }
            }
        )
    with pytest.raises(ValueError, match="exactly one Parquet file per path"):
        _run(
            {
                "tables": {
                    "change_request": {
                        "snapshots": {"paths": [str(part_dir / "part-*.parquet")], "times": [t0]},
                    }
                }
            }
        )

    # (d) Multi-file directory & glob expansion still works for audit_log, scd2, and
    #     snapshots with snapshot_time.
    for kind, body in (
        ("audit_log", {"paths": [str(part_dir)], **AUDIT_ROLES}),
        (
            "scd2",
            {"paths": [str(part_dir / "part-*.parquet")], "valid_from": "vf", "valid_to": "vt"},
        ),
        ("snapshots", {"paths": [str(part_dir)], "snapshot_time": "snap_ts"}),
    ):
        norm, payload = _run({"tables": {"change_request": {kind: body}}})
        assert norm["tables"]["change_request"][kind]["paths"] == [
            str(p0.resolve()),
            str(p1.resolve()),
        ]
        assert len(payload["files"][f"tables.change_request.{kind}"]) == 2

    # (e) os.PathLike objects work cleanly in paths and as the history JSON file path;
    #     bytes-returning PathLike is rejected with TypeError.
    norm_pl, _ = _run(
        {
            "tables": {
                "change_request": {
                    "snapshots": {
                        "paths": [_StrPathLike(p0), _StrPathLike(p1)],
                        "times": [t0, t1],
                    }
                }
            }
        }
    )
    resolved_snap_paths = norm_pl["tables"]["change_request"]["snapshots"]["paths"]
    assert resolved_snap_paths == [
        str(p0.resolve()),
        str(p1.resolve()),
    ]
    assert all(isinstance(p, str) for p in resolved_snap_paths)

    history_json = tmp_path / "scd2_history.json"
    history_json.write_text(
        json.dumps(
            {
                "tables": {
                    "change_request": {
                        "scd2": {
                            "paths": [os.path.join("parts", "part-0.parquet")],
                            "valid_from": "vf",
                            "valid_to": "vt",
                        }
                    }
                }
            }
        )
    )
    norm_file, _ = _run(_StrPathLike(history_json))
    assert norm_file["tables"]["change_request"]["scd2"]["paths"] == [str(p0.resolve())]

    with pytest.raises(TypeError, match="resolve to str paths"):
        _run(
            {
                "tables": {
                    "change_request": {
                        "scd2": {
                            "paths": [_BytesPathLike(os.fsencode(p0))],
                            "valid_from": "vf",
                            "valid_to": "vt",
                        }
                    }
                }
            }
        )
    with pytest.raises(TypeError, match="mapping or a path to a JSON file"):
        _run(_BytesPathLike(os.fsencode(history_json)))
    with pytest.raises(TypeError, match="mapping or a path to a JSON file"):
        api.DiskGraphEngine(history=_BytesPathLike(os.fsencode(history_json)))


# ---------------------------------------------------------------------------
# 9. Review follow-up regressions: runtime cutoff verification, as_of_time=None
#    refusal & mixed types, base-stats / token_lengths guards, uniform strategy
#    on timed vs timeless versioned targets, sidecar manifest & history path checks
# ---------------------------------------------------------------------------


def test_feature_arrays_verifies_runtime_prefetched_cutoffs_before_reuse(tmp_path):
    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _graph_contract(schema, root_table="change_request", direction="forward")
    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    with api.prepare(contract, dataset, engine) as plan:
        source = plan._source
        node_ids = source._root_ids("change_request", [api.SampleRequest("s1", 1, 800)])
        stale_batch = pa.RecordBatch.from_pydict({"state": ["stale_value"]})
        fake_runtime = SimpleNamespace(
            task=SimpleNamespace(seed_timestamps=pa.array([2_500], type=pa.int64())),
            raw_features={"change_request": SimpleNamespace(record_batches=[stale_batch])},
            graphs={
                "main": SimpleNamespace(
                    node_ids={"change_request": pa.array(node_ids, type=pa.uint64())},
                    batch_dict={"change_request": pa.array([0], type=pa.uint64())},
                )
            },
        )
        saved = getattr(source, "_runtime_batch", None)
        source._runtime_batch = fake_runtime
        try:
            # Mismatched cutoff (requested 800 vs prefetched 2500) must NOT reuse stale_batch.
            mismatched = source._feature_arrays(
                "change_request", node_ids, ("state",), anchor_times=[800]
            )
            assert mismatched["state"].to_pylist() == ["open"]

            # Missing anchor_times on a versioned table must NOT reuse prefetched raw_features;
            # it falls through to DiskGraph where reading a changed column without anchor_time
            # fails closed.
            with pytest.raises(diskgraph.DiskgraphConfigError, match="no anchor time"):
                source._feature_arrays("change_request", node_ids, ("state",))

            # Matching cutoff (requested 2500 == prefetched 2500) reuses prefetched raw_features.
            matched = source._feature_arrays(
                "change_request", node_ids, ("state",), anchor_times=[2_500]
            )
            assert matched["state"].to_pylist() == ["stale_value"]
        finally:
            source._runtime_batch = saved


def test_as_of_time_none_refused_on_history_engine_and_mixed_as_of_time_types(tmp_path):
    from datetime import date

    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    # Include a Vocabulary encoder on an unchanged table ('groups.name') so _pinned_from_stats()
    # runs and computes max(cutoff_nanos(request.as_of_time)) across mixed request timestamp types.
    contract = api.DataLoaderSpec(
        schema,
        api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            neighborhoods={
                "nbhd": api.NeighborhoodSpec(
                    (api.GraphLayer((api.GraphSample("assigned_to", fanout=4),)),)
                )
            },
        ),
        api.BatchSpec(
            inputs={
                "graph": api.Input(
                    api.NeighborhoodSource("nbhd"),
                    api.Graph(
                        node_fields={
                            "change_request": api.Fields((api.Encode("state", api.Vocabulary()),)),
                            "groups": api.Fields((api.Encode("name", api.Vocabulary()),)),
                        }
                    ),
                    None,
                )
            },
            batching=api.Batching(max_samples=4),
        ),
    )
    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    with api.prepare(contract, dataset, engine) as plan:
        # DiskGraphSource._cutoff(None) fails closed when has_history is True.
        with pytest.raises(ValueError, match="as_of_time is required"):
            plan._source._cutoff(None)

        # SampleRequest with as_of_time=None is refused at materialize() and request_batches().
        with pytest.raises(ValueError, match="as_of_time is required"):
            plan.materialize([api.SampleRequest("none_req", 1, None)])

        valid_requests = [
            api.SampleRequest("int_early", 1, 800),
            api.SampleRequest("dt_mid", 1, datetime(1970, 1, 1, 0, 20, 0, tzinfo=UTC)),
            api.SampleRequest("date_late", 2, date(1970, 1, 2)),
        ]
        # Mixed int / datetime / date as_of_time values normalize cleanly without TypeError.
        with plan.materialize(valid_requests) as task:
            with pytest.raises(ValueError, match="as_of_time is required"):
                list(task.request_batches([api.SampleRequest("none_req", 1, None)]))
            batch = next(iter(task.request_batches(valid_requests, output_format="inspectable")))
            assert set(batch.metadata["sample_ids"]) == {"int_early", "dt_mid", "date_late"}


def test_changed_columns_not_pinned_from_base_stats_and_refused_for_token_lengths(tmp_path):
    from kumo.pytorch.column_stats import TableColumnEncoder

    schema, dataset, history, _ = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = api.DataLoaderSpec(
        schema,
        api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            neighborhoods={
                "nbhd": api.NeighborhoodSpec(
                    (api.GraphLayer((api.GraphSample("assigned_to", fanout=4),)),)
                )
            },
        ),
        api.BatchSpec(
            inputs={
                "graph": api.Input(
                    api.NeighborhoodSource("nbhd"),
                    api.Graph(
                        node_fields={
                            "change_request": api.Fields((api.Encode("state", api.Vocabulary()),)),
                            "groups": api.Fields((api.Encode("name", api.Vocabulary()),)),
                        }
                    ),
                    None,
                )
            },
            batching=api.Batching(max_samples=4),
        ),
    )
    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    requests = [
        api.SampleRequest("cr1_early", 1, 800),
        api.SampleRequest("cr1_mid", 1, 1_200),
        api.SampleRequest("cr1_late", 1, 2_500),
    ]
    with api.prepare(contract, dataset, engine) as plan:
        source = plan._source
        assert "state" in source._versioned_changed_columns["change_request"]

        # Direct column_stats skips changed columns; direct column_text refuses them.
        stats = source.column_stats([("change_request", "state", "categorical")], None)
        assert stats.columns == {}
        text_encoder = TableColumnEncoder(
            api.Text(vocabulary_size=32),
            api.DType("string"),
            (("change_request", "state"),),
        )
        with pytest.raises(ValueError, match="versioned changed columns"):
            source.column_text(text_encoder, None)

        # Direct token_lengths refuses changed columns on versioned tables.
        with pytest.raises(ValueError, match="versioned changed columns"):
            source.token_lengths("change_request", [("state", "{}", 0)], [], None)
        with pytest.raises(ValueError, match="versioned changed columns"):
            source.token_lengths("change_request", [], ["state"], None)

        # Plan._pinned_from_stats pins unchanged 'groups.name' but NOT changed
        # 'change_request.state'.
        with plan.materialize(requests) as task:
            encoders = task.fitted_state._input_state.encoders
            state_enc = encoders[
                json.dumps(
                    ["inputs", "graph", "graph", "change_request", "state"],
                    separators=(",", ":"),
                )
            ]
            assert {value for value, _ in state_enc.entries} == {"open", "in_progress", "closed"}
            group_enc = encoders[
                json.dumps(
                    ["inputs", "graph", "graph", "groups", "name"],
                    separators=(",", ":"),
                )
            ]
            # Unchanged groups.name was pinned from base stats and includes Group C too.
            assert {"Group A", "Group B", "Group C"} <= {value for value, _ in group_enc.entries}

    # Event-source length_input referencing a changed column of a versioned table is refused.
    len_contract = api.DataLoaderSpec(
        schema,
        api.SampleSpec(
            entity=api.EntitySpec("groups"),
            events={
                "changes": api.EventSpec(
                    api.Rows(("assigned_to",)),
                    fields={"state": api.Field(column="state")},
                )
            },
        ),
        api.BatchSpec(
            inputs={
                "history": api.Input(
                    api.EventSource(("changes",)),
                    api.Fields(
                        (api.Encode("state", api.Vocabulary(), id_space="tokens"),),
                        row=api.Tokens(),
                        history=api.Flatten(max_tokens=16),
                    ),
                    api.Packed(),
                )
            },
            id_spaces={"tokens": api.IdSpace(specials={"pad": "<pad>"})},
            batching=api.Batching(max_samples=2, max_tokens=16, length_input="history"),
        ),
    )
    with api.prepare(len_contract, dataset, engine) as len_plan:
        with pytest.raises(ValueError, match="versioned changed columns"):
            len_plan.materialize([api.SampleRequest("g10", 10, 1_200)])


def test_uniform_strategy_on_timed_vs_timeless_versioned_targets(tmp_path):
    # (a) Timed versioned target ('change_request' with created_at): explicit strategy="uniform"
    #     must fail closed instead of silently rewriting to causal temporal_most_recent.
    timed_schema, timed_dataset, timed_history, _ = _build_change_request_fixture(
        tmp_path / "timed", cr_temporal=True
    )
    timed_uniform_contract = api.DataLoaderSpec(
        timed_schema,
        api.SampleSpec(
            entity=api.EntitySpec("groups"),
            neighborhoods={
                "nbhd": api.NeighborhoodSpec(
                    (
                        api.GraphLayer(
                            (
                                api.GraphSample(
                                    "assigned_to",
                                    fanout=4,
                                    direction="reverse",
                                    strategy="uniform",
                                ),
                            )
                        ),
                    )
                )
            },
        ),
        api.BatchSpec(
            inputs={
                "graph": api.Input(
                    api.NeighborhoodSource("nbhd"),
                    api.Graph(
                        node_fields={
                            "change_request": api.Fields((api.Encode("state", api.Raw()),)),
                            "groups": api.Fields((api.Encode("name", api.Raw()),)),
                        }
                    ),
                    None,
                )
            },
            batching=api.Batching(max_samples=4),
        ),
    )
    timed_engine = api.DiskGraphEngine(
        num_threads=1,
        history=timed_history,
        allow_mutable_fkeys=True,
    )
    with api.prepare(timed_uniform_contract, timed_dataset, timed_engine) as plan:
        with pytest.raises(ValueError, match="strategy='uniform' on timed versioned"):
            plan._source._sampling_plan(plan.contract.sample.neighborhoods["nbhd"])
        with pytest.raises(ValueError, match="strategy='uniform' on timed versioned"):
            with plan.materialize([api.SampleRequest("g10", 10, 1_200)]) as task:
                list(task.request_batches([api.SampleRequest("g10", 10, 1_200)]))

    # (b) Timeless versioned target ('change_request' with NON_TEMPORAL): strategy="uniform"
    #     legitimately rewrites to ('temporal_most_recent', 'uniform_fallback') and works.
    timeless_schema, timeless_dataset, timeless_history, _ = _build_change_request_fixture(
        tmp_path / "timeless", cr_temporal=False
    )
    timeless_uniform_contract = _graph_contract(
        timeless_schema, root_table="groups", direction="reverse", fanout=4
    )
    timeless_engine = api.DiskGraphEngine(
        num_threads=1,
        history=timeless_history,
        allow_mutable_fkeys=True,
    )
    with api.prepare(timeless_uniform_contract, timeless_dataset, timeless_engine) as plan:
        sp, _ = plan._source._sampling_plan(plan.contract.sample.neighborhoods["nbhd"])
        assert "TemporalMostRecent" in repr(sp)
        assert "UniformFallback" in repr(sp)


def test_sidecar_manifest_verification_and_history_path_validation(tmp_path, monkeypatch):
    schema, dataset, history, audit_path = _build_change_request_fixture(tmp_path, cr_temporal=True)
    contract = _graph_contract(schema, root_table="change_request", direction="forward")
    engine = api.DiskGraphEngine(
        num_threads=1,
        history=history,
        allow_mutable_fkeys=True,
    )
    with api.prepare(contract, dataset, engine):
        pass
    base = engine.index
    _ensure_v2_metadata_layout(base)

    # Sidecar manifest checks for both versions/manifest.json and versions/_edges/manifest.json.
    for case_name, rel_path, key, bad_val, match in (
        (
            "ver_bad_build",
            "versions/manifest.json",
            "base_index_build_id",
            "wrong-id",
            r"build_id|index build",
        ),
        (
            "ver_bad_unit",
            "versions/manifest.json",
            "timestamp_unit",
            "milliseconds",
            r"timestamp_unit|clock",
        ),
        (
            "ver_empty",
            "versions/manifest.json",
            "tables",
            {},
            r"declares no tables|no tables",
        ),
        (
            "edge_bad_build",
            "versions/_edges/manifest.json",
            "base_index_build_id",
            "wrong-id",
            r"build_id|index build",
        ),
        (
            "edge_bad_unit",
            "versions/_edges/manifest.json",
            "timestamp_unit",
            "milliseconds",
            r"timestamp_unit|clock",
        ),
        (
            "edge_empty",
            "versions/_edges/manifest.json",
            "relations",
            {},
            r"declares no relations|no relations",
        ),
    ):
        copy_dir = tmp_path / "indexes" / case_name
        shutil.copytree(base, copy_dir)
        manifest_path = copy_dir / rel_path
        payload = json.loads(manifest_path.read_text())
        payload[key] = bad_val
        manifest_path.write_text(json.dumps(payload))
        with pytest.raises((ValueError, diskgraph.DiskgraphDataError), match=match):
            read_versioned_info(copy_dir)

    # Remote history JSON URI is rejected with DG-REMOTE-PARQUET.
    with pytest.raises(ValueError, match="DG-REMOTE-PARQUET"):
        _history_payload(
            "s3://bucket/history.json",
            history_mode="versions",
            allow_mutable_fkeys=False,
            max_versions_per_node=50,
        )

    # Tilde expansion via .expanduser().resolve() resolves ~/history.json cleanly.
    monkeypatch.setenv("HOME", str(tmp_path))
    tilde_file = tmp_path / "tilde_history.json"
    tilde_file.write_text(
        json.dumps(
            {
                "tables": {
                    "change_request": {
                        "audit_log": {
                            "paths": [str(audit_path)],
                            **AUDIT_ROLES,
                        }
                    }
                }
            }
        )
    )
    normalized, _ = _history_payload(
        "~/tilde_history.json",
        history_mode="versions",
        allow_mutable_fkeys=False,
        max_versions_per_node=50,
    )
    assert normalized["tables"]["change_request"]["audit_log"]["paths"] == [
        str(audit_path.resolve())
    ]

