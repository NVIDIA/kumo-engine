# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Installed-wheel connector → snapshot → FM, including exported reuse."""
import hashlib
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import diskgraph
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_native_json import assert_payload_matches_tables

from kumo import fm, settings
from kumo.pytorch import api

kumo = pytest.importorskip("kumo.engine")
from kumoapi.typing import Stype  # noqa: E402


def inventory(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def at(second):
    return datetime.fromtimestamp(second, tz=timezone.utc)


def test_connector_export_reuse_and_aliased_relation(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    pq.write_table(pa.table({"id": [-5, 9007199254740993]}), source / "users.parquet")
    pq.write_table(pa.table({"id": [1, 2, 3, 4],
                             "user": [-5, -5, -5, 9007199254740993],
                             "at": pa.array([10, 20, 30, 10], pa.timestamp("s"))}),
                   source / "events.parquet")
    connector = kumo.FileConnector(root_dir=str(source))
    previous = settings.scratch_dir()
    kumo.configure(scratch_dir=tmp_path / "producer")
    graph = kumo.Graph(tables={
        "users": kumo.Table.from_source_table(connector["users.parquet"], primary_key="id"),
        "events": kumo.Table.from_source_table(connector["events.parquet"],
                                               primary_key="id", time_column="at").with_column("user", stype=Stype.ID),
    }, edges=[kumo.Edge(src_table="events", fkey="user", dst_table="users")])
    try:
        snapshot = graph.snapshot()
        assert snapshot.index_path.parent == (tmp_path / "producer" / "indexes")
        original_hashes = inventory(snapshot.index_path)

        def run(snapshot):
            engine = api.DiskGraphEngine.from_snapshot(snapshot, num_threads=2)
            captured_root = settings.scratch_dir().resolve()
            assert engine.index == snapshot.index_path
            # Adoption captures this root for both label and graph tasks.
            kumo.configure(scratch_dir=tmp_path / "other")
            physical = engine.schema.relations[0]
            alias = api.RelationSpec("events_selected", physical.left_table,
                                     physical.left_key, physical.right_table, physical.right_key)
            schema = api.DataSchema(engine.schema.tables, (alias,))
            future = api.Aggregate(api.Rows(
                path=(alias.name,), time=api.TimeWindow("at", start=0, stop=10)), "count")
            layer = api.GraphLayer((api.GraphSample(
                alias.name, direction="reverse", fanout=2, strategy="recent"),))
            sample = api.SampleSpec(
                entity=api.EntitySpec("users"), targets={"next": future},
                neighborhoods={"history": api.NeighborhoodSpec((layer,))})
            ingest = diskgraph.ingest
            extensions = []

            def ingest_task(*args, **kwargs):
                assert kwargs.get("parent_index_path") == str(engine.index), "unexpected base ingest"
                extensions.append(args[1])
                assert Path(args[1]).parent == captured_root / "tasks" / engine.index_build_id
                return ingest(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(diskgraph, "ingest", ingest_task)
                return load(engine, schema, sample, extensions)

        def load(engine, schema, sample, extensions):
            with fm.prepare(engine=engine, schema=schema, sample=sample, target="next",
                            task="regression", features={"users": [], "events": ["at"]},
                            batch_size=1) as loader:
                batch = loader.load(context=fm.Context(pairs=[(-5, at(15), 88),
                                                              (-5, at(15), 89), (9007199254740993, at(15), 90)]),
                                    query=fm.Query(pairs=[(-5, at(40), 91),
                                                          (9007199254740993, at(40), 92)]))
            assert extensions  # Every observed ingest was checked for captured-root/task-only placement.
            assert not (tmp_path / "other").exists()
            context = batch.tables("context")
            assert [(row["instance_id"], row["__fm_target"])
                    for row in context["instance_table"].to_pylist()] == [
                        (88, 1.0), (89, 1.0), (90, 0.0)]
            rows = context["related_tables"]["events"].to_pylist()
            assert [(row["instance_id"], row["id"], row["__fm_edge_events_selected"])
                    for row in rows] == [(88, 1, -5), (89, 1, -5),
                                         (90, 4, 9007199254740993)]
            assert "__fm_target" not in batch.tables("predict")["instance_table"].column_names
            arrays, _ = assert_payload_matches_tables(batch)
            wire = json.loads(arrays)["context"]["related_tables"]["events"]
            records = [dict(zip(wire["columns"], row, strict=True)) for row in wire["rows"]]
            assert [(row["instance_id"], row["id"], row["__fm_edge_events_selected"])
                    for row in records] == [(88, 1, -5), (89, 1, -5), (90, 4, "9007199254740993")]
            return batch.tables("predict")["related_tables"]["events"]
        first = run(snapshot)
        assert inventory(snapshot.index_path) == original_hashes
        exports = kumo.FileConnector(root_dir=str(tmp_path / "exports"))
        location = snapshot.export(kumo.SnapshotOutputConfig(exports, "saved"))
        shutil.rmtree(source)
        shutil.rmtree(tmp_path / "producer")
        kumo.configure(scratch_dir=tmp_path / "consumer")
        reopened = kumo.GraphSnapshot.load_from_connector(exports, path=location)
        exported_hashes = inventory(reopened.index_path)
        second = run(reopened)
        assert first.equals(second)
        assert inventory(reopened.index_path) == exported_hashes
    finally:
        kumo.configure(scratch_dir=previous)


def test_example_build_index_and_load_batch_without_sdm(tmp_path, monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/local_sdm"))
    monkeypatch.setitem(sys.modules, "sdm", None)
    from connector_to_prediction import build_index_and_load_batch

    batch = build_index_and_load_batch(tmp_path / "example")
    indexes = sorted((tmp_path / "example/producer/indexes").iterdir())
    assert len(indexes) == 1
    index_hashes = inventory(indexes[0])
    second = build_index_and_load_batch(tmp_path / "example")
    assert sorted((tmp_path / "example/producer/indexes").iterdir()) == indexes
    assert inventory(indexes[0]) == index_hashes
    for candidate in (batch, second):
        arrays, _ = assert_payload_matches_tables(candidate)
        wire = json.loads(arrays)
        context = wire["context"]["instance_table"]
        records = [dict(zip(context["columns"], row, strict=True)) for row in context["rows"]]
        assert [(row["__fm_entity_key"], row["__fm_target"]) for row in records] == [
            (user, "yes" if user % 2 == 0 else "no") for user in range(32)]
        predict = wire["predict"]["instance_table"]
        records = [dict(zip(predict["columns"], row, strict=True)) for row in predict["rows"]]
        assert [row["__fm_entity_key"] for row in records] == list(range(8))
        assert "__fm_target" not in predict["columns"]


def test_snapshot_projects_fm_columns_and_widens_numeric_features(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    pq.write_table(pa.table({"id": [7], "age": pa.array([42], pa.int32()),
                             "score": pa.array([1.25], pa.float32()),
                             "unused": pa.array([4], pa.uint16())}), source / "users.parquet")
    pq.write_table(pa.table({"id": [1, 2], "user": [7, 7],
                             "at": pa.array([10, 20], pa.timestamp("s")),
                             "amount": pa.array([2.5, 3.5], pa.float32())}), source / "events.parquet")
    pq.write_table(pa.table({"unused": pa.array([9], pa.uint16())}), source / "unrelated.parquet")
    connector = kumo.FileConnector(root_dir=str(source))
    previous = settings.scratch_dir()
    kumo.configure(scratch_dir=tmp_path / "root")
    try:
        graph = kumo.Graph(tables={
            "users": kumo.Table.from_source_table(connector["users.parquet"], primary_key="id"),
            "events": kumo.Table.from_source_table(connector["events.parquet"], primary_key="id",
                                                   time_column="at").with_column("user", stype=Stype.ID),
            "unrelated": kumo.Table.from_source_table(connector["unrelated.parquet"]),
        }, edges=[kumo.Edge(src_table="events", fkey="user", dst_table="users")])
        engine = api.DiskGraphEngine.from_snapshot(graph.snapshot(), num_threads=2)
        users_schema = next(table for table in engine.schema.tables if table.name == "users")
        assert users_schema.columns["age"].to_arrow() == pa.int32()
        assert users_schema.columns["score"].to_arrow() == pa.float32()
        relation = engine.schema.relations[0].name
        target = api.Aggregate(api.Rows(path=(relation,),
                                        time=api.TimeWindow("at", start=0, stop=10)), "sum", "amount")
        layer = api.GraphLayer((api.GraphSample(relation, direction="reverse", fanout=2,
                                                strategy="recent"),))
        sample = api.SampleSpec(entity=api.EntitySpec("users"), targets={"next": target},
                                neighborhoods={"history": api.NeighborhoodSpec((layer,))})
        for features, expect_projected in (
            ({"users": [], "events": []}, False),
            ({"users": (name for name in ("age", "score")), "events": []}, True),
        ):
            with fm.prepare(engine=engine, sample=sample, target="next", task="regression",
                            features=features) as loader:
                batch = loader.load(context=fm.Context(pairs=[(7, at(15))]),
                                    query=fm.Query(pairs=[(7, at(40))]))
            tables = batch.tables("context")
            assert tables["instance_table"]["__fm_target"].to_pylist() == [3.5]
            users = tables["related_tables"]["users"]
            assert "unused" not in users.column_names
            assert "unrelated" not in tables["related_tables"]
            if expect_projected:
                assert users.column_names == ["instance_id", "id", "age", "score"]
                assert users["age"].type == pa.int64()
                assert users["score"].type == pa.float64()
                assert users["age"].to_pylist() == [42]
                assert users["score"].to_pylist() == [1.25]
            else:
                assert users.column_names == ["instance_id", "id"]
    finally:
        kumo.configure(scratch_dir=previous)


@pytest.mark.parametrize("entity", [9007199254740993, "客户/7"])
def test_repeated_loads_keep_anchors_in_memory_and_tasks_in_captured_root(tmp_path, monkeypatch, entity):
    source = tmp_path / "source"
    source.mkdir()
    pq.write_table(pa.table({"id": [entity]}), source / "users.parquet")
    pq.write_table(pa.table({"id": [1, 2], "user": [entity, entity],
                             "at": pa.array([10, 20], pa.timestamp("s"))}), source / "events.parquet")
    connector = kumo.FileConnector(root_dir=str(source))
    previous = settings.scratch_dir()
    root = tmp_path / "captured"
    kumo.configure(scratch_dir=root)
    try:
        graph = kumo.Graph(tables={
            "users": kumo.Table.from_source_table(connector["users.parquet"], primary_key="id"),
            "events": kumo.Table.from_source_table(connector["events.parquet"], primary_key="id",
                                                   time_column="at").with_column("user", stype=Stype.ID),
        }, edges=[kumo.Edge(src_table="events", fkey="user", dst_table="users")])
        engine = api.DiskGraphEngine.from_snapshot(graph.snapshot(), num_threads=2)
        relation = engine.schema.relations[0].name
        layer = api.GraphLayer((api.GraphSample(relation, direction="reverse", fanout=2,
                                                strategy="recent"),))
        sample = api.SampleSpec(entity=api.EntitySpec("users"), targets={"next": api.Aggregate(
            api.Rows(path=(relation,), time=api.TimeWindow("at", start=0, stop=10)), "count")},
            neighborhoods={"history": api.NeighborhoodSpec((layer,))})
        system_temp = tmp_path / "system-temp"
        system_temp.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(system_temp))
        kumo.configure(scratch_dir=tmp_path / "other")
        ingest = diskgraph.ingest
        task_paths = []

        def tracked_ingest(*args, **kwargs):
            task_paths.append(Path(args[1]))
            assert Path(args[1]).parent == root / "tasks" / engine.index_build_id
            return ingest(*args, **kwargs)

        monkeypatch.setattr(diskgraph, "ingest", tracked_ingest)
        context_ids, query_ids = [9007199254740993, -11], [-9007199254740993, 0]
        context = fm.Context(pairs=[(entity, at(15), identifier) for identifier in context_ids])
        query = fm.Query(pairs=[(entity, at(40), identifier) for identifier in query_ids])
        with fm.prepare(engine=engine, sample=sample, target="next", task="regression",
                        features={"users": [], "events": []}, batch_size=1) as loader:
            for _ in range(3):
                batch = loader.load(context=context, query=query)
                assert not list(system_temp.iterdir())
                assert not (tmp_path / "other").exists()
                instances = batch.tables("context")["instance_table"]
                assert instances["instance_id"].to_pylist() == context_ids
                assert instances["__fm_entity_key"].to_pylist() == [entity, entity]
                assert instances["__fm_anchor"].to_pylist() == [at(15), at(15)]
                assert instances["__fm_target"].to_pylist() == [1.0, 1.0]
                assert batch.tables("predict")["instance_table"]["instance_id"].to_pylist() == query_ids
        assert task_paths
        assert all(path.parent == root / "tasks" / engine.index_build_id for path in task_paths)
        assert not list(system_temp.iterdir())
    finally:
        kumo.configure(scratch_dir=previous)
