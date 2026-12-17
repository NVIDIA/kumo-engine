# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for decoupled context loading, streaming chunked iter_query, and default_neighborhood."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from _correctness import instant, make_case, prepare, sample_for
from test_cdc_history import _build_cdc_snapshot, _find_relation
from test_native_json import assert_payload_matches_tables

from kumo import fm, settings
from kumo.pytorch import api

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/local_sdm"))
from adapter import arrow_to_sdm, arrow_to_sdm_context, arrow_to_sdm_query  # noqa: E402


def _at(second: int) -> datetime:
    return datetime.fromtimestamp(second, tz=timezone.utc)


def _concat_predict_chunks(chunks: list[fm.PayloadBatch]) -> tuple[pa.Table, dict[str, pa.Table]]:
    inst = pa.concat_tables([c.tables("predict")["instance_table"] for c in chunks])
    table_names = list(chunks[0].tables("predict")["related_tables"].keys())
    related = {
        name: pa.concat_tables([c.tables("predict")["related_tables"][name] for c in chunks])
        for name in table_names
    }
    return inst, related


@pytest.mark.parametrize("string_keys", [False, True], ids=["int64-keys", "unicode-keys"])
@pytest.mark.parametrize("chunk_size", [1, 2, 10])
def test_decoupled_load_context_and_iter_query_bit_exact_with_oneshot(
    tmp_path, string_keys, chunk_size
):
    engine, keys, _ = make_case(tmp_path, string_keys=string_keys)
    context = fm.Context(
        pairs=[
            (keys[1], instant(10), 2**53 + 1),
            (keys[0], instant(10), -7),
            (keys[1], instant(10), 0),
            (keys[-1], instant(10), 2**63 - 1),
        ]
    )
    query = fm.Query(
        pairs=[
            (keys[-1], instant(30), 101),
            (keys[0], instant(30), 102),
            (keys[1], instant(30), 103),
            (keys[0], instant(30), 104),
            (keys[1], instant(30), 105),
        ]
    )
    with prepare(engine, sample=sample_for(), batch_size=chunk_size) as loader:
        oneshot = loader.load(context=context, query=query)
        ctx_only = loader.load_context(context, cutoff=instant(30))
        ctx_via_load = loader.load(context=context, cutoff=instant(30))
        with loader.materialize(context=context, cutoff=instant(30)) as req:
            ctx_via_mat = req.load()
        chunks = list(loader.iter_query(query, batch_size=chunk_size))

    assert ctx_only.splits == ("context",)
    assert ctx_via_load.splits == ("context",)
    assert ctx_via_mat.splits == ("context",)
    for candidate in (ctx_only, ctx_via_load, ctx_via_mat):
        assert candidate.tables("context")["instance_table"].equals(
            oneshot.tables("context")["instance_table"]
        )
        for name, table in oneshot.tables("context")["related_tables"].items():
            assert candidate.tables("context")["related_tables"][name].equals(table)
        assert_payload_matches_tables(candidate)

    expected_chunks = -(-5 // chunk_size)
    assert len(chunks) == expected_chunks
    for chunk in chunks:
        assert chunk.splits == ("predict",)
        assert "__fm_target" not in chunk.tables("predict")["instance_table"].column_names
        assert_payload_matches_tables(chunk)

    cat_inst, cat_rel = _concat_predict_chunks(chunks)
    assert cat_inst.equals(oneshot.tables("predict")["instance_table"])
    for name, table in oneshot.tables("predict")["related_tables"].items():
        assert cat_rel[name].equals(table)


def test_iter_query_single_materialization_and_early_break_cleanup(tmp_path):
    engine, keys, _ = make_case(tmp_path, string_keys=False)
    query_pairs = [(keys[i % len(keys)], instant(30), 1000 + i) for i in range(7)]
    query = fm.Query(pairs=query_pairs)

    with prepare(engine, sample=sample_for(), batch_size=2) as loader:
        orig_materialize = loader._graphs.materialize
        materialize_calls = 0
        task_exits = 0

        class _TrackedTask:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                self._inner.__enter__()
                return self._inner

            def __exit__(self, exc_type, exc, tb):
                nonlocal task_exits
                task_exits += 1
                return self._inner.__exit__(exc_type, exc, tb)

        def _spy_materialize(*args, **kwargs):
            nonlocal materialize_calls
            materialize_calls += 1
            return _TrackedTask(orig_materialize(*args, **kwargs))

        loader._graphs.materialize = _spy_materialize

        # 1. Full iteration yielding 4 chunks (7 rows / batch_size=2): materialize called ONCE!
        chunks = list(loader.iter_query(query, batch_size=2))
        assert len(chunks) == 4
        assert [len(c.tables("predict")["instance_table"]) for c in chunks] == [2, 2, 2, 1]
        assert materialize_calls == 1
        assert task_exits == 1

        # 2. Early break out of iterator: materialize called once more and task closed cleanly!
        gen = loader.iter_query(query, batch_size=2)
        first = next(gen)
        assert len(first.tables("predict")["instance_table"]) == 2
        assert materialize_calls == 2
        assert task_exits == 1
        gen.close()
        assert task_exits == 2

        # 3. Early break in a `for` loop (generator GC/finalization closes task).
        for chunk in loader.iter_query(query, batch_size=2):
            assert len(chunk.tables("predict")["instance_table"]) == 2
            break
        assert materialize_calls == 3
        assert task_exits == 3


def test_iter_query_validation_and_per_chunk_budgets(tmp_path):
    engine, keys, _ = make_case(tmp_path, string_keys=False)
    query = fm.Query(pairs=[(keys[i % len(keys)], instant(30), i) for i in range(6)])

    with prepare(
        engine, sample=sample_for(), batch_size=2, budgets={"max_instances": 3}
    ) as loader:
        for bad in (0, -1, True, False, 1.5, "2"):
            with pytest.raises(ValueError, match="batch_size must be a positive integer"):
                loader.iter_query(query, batch_size=bad)

        # Total rows (6) > max_instances (3), but chunk_size=2 <= 3 succeeds per yielded chunk!
        chunks = list(loader.iter_query(query, batch_size=2))
        assert len(chunks) == 3
        assert [
            c.tables("predict")["instance_table"]["instance_id"].to_pylist() for c in chunks
        ] == [[0, 1], [2, 3], [4, 5]]

        # Requesting chunk_size=4 with 6 rows violates per-chunk max_instances=3!
        with pytest.raises(ValueError, match="instance budget"):
            list(loader.iter_query(query, batch_size=4))

        with pytest.raises(TypeError, match="iter_query requires"):
            loader.iter_query({"not": "a query"})

    with pytest.raises(RuntimeError, match="closed"):
        loader.iter_query(query)


def test_cutoff_leakage_and_backward_compat_guards(tmp_path):
    engine, keys, _ = make_case(tmp_path, string_keys=False)
    ctx = fm.Context(pairs=[(keys[0], instant(10), 1)])
    qry = fm.Query(pairs=[(keys[0], instant(20), 2)])

    with prepare(engine, sample=sample_for(), batch_size=4) as loader:
        # Backward compat: query=None AND cutoff=None MUST still raise "Context labels require a query cutoff".
        with pytest.raises(ValueError, match="Context labels require a query cutoff"):
            loader.materialize(context=ctx)
        with pytest.raises(ValueError, match="Context labels require a query cutoff"):
            loader.load(context=ctx)
        with pytest.raises(ValueError, match="Context labels require a query cutoff"):
            loader.load_context(ctx, cutoff=None)

        # Explicit cutoff with query=None succeeds when anchor_time + horizon (10+10=20) <= cutoff.
        ok = loader.load(context=ctx, cutoff=instant(20))
        assert ok.splits == ("context",)

        # Explicit cutoff with anchor_time + horizon > cutoff rejected.
        with pytest.raises(ValueError, match="not observable"):
            loader.load(context=ctx, cutoff=instant(19))
        with pytest.raises(ValueError, match="not observable"):
            loader.load_context(ctx, cutoff=instant(19))

        # Both query and cutoff provided: cutoff <= min(query.anchor_time) allowed; > rejected.
        both_ok = loader.load(context=ctx, query=qry, cutoff=instant(20))
        assert both_ok.splits == ("context", "predict")
        with pytest.raises(ValueError, match="Cutoff cannot exceed"):
            loader.load(context=ctx, query=qry, cutoff=instant(21))


def test_anchor_table_parquet_context_and_streaming_query_with_timestamps_and_splits(tmp_path):
    """AnchorTable(Parquet(...)) for load_context (computed + external target, label_known_at,
    single-target fallback, split filtering) and iter_query (multi-file dir, splits, diverse
    timestamp dtypes: tz-aware us, naive ms, naive us, s).
    """
    engine, keys, _ = make_case(tmp_path, string_keys=False)

    # 1. Computed target with multi-split Parquet AnchorTable.
    mixed_path = tmp_path / "anchors_mixed.parquet"
    pq.write_table(
        pa.table(
            {
                "uid": pa.array([keys[0], keys[1], keys[-1], keys[0], keys[1]], pa.int64()),
                "at": pa.array(
                    [instant(10), instant(10), instant(30), instant(30), instant(30)],
                    pa.timestamp("us", tz="UTC"),
                ),
                "split": pa.array(["train", "train", "test", "test", "test"], pa.string()),
            }
        ),
        mixed_path,
    )
    mixed_anchor = api.AnchorTable(
        api.Parquet(str(mixed_path)),
        entity_id="uid",
        as_of_time="at",
        split="split",
    )

    with prepare(engine, sample=sample_for(), batch_size=2) as loader:
        ctx_batch = loader.load_context(mixed_anchor, cutoff=instant(25), split="train")
        assert ctx_batch.splits == ("context",)
        ctx_inst = ctx_batch.tables("context")["instance_table"]
        assert ctx_inst["instance_id"].to_pylist() == [0, 1]
        assert ctx_inst["__fm_entity_key"].to_pylist() == [keys[0], keys[1]]
        assert ctx_inst["__fm_anchor"].type == pa.timestamp("us", tz="UTC")

        # Streaming iter_query over split="test" preserves global 0-based anchor positions [2, 3, 4].
        test_chunks = list(loader.iter_query(mixed_anchor, batch_size=2, split="test"))
        assert len(test_chunks) == 2
        cat_inst, _ = _concat_predict_chunks(test_chunks)
        assert cat_inst["instance_id"].to_pylist() == [2, 3, 4]
        assert cat_inst["__fm_entity_key"].to_pylist() == [keys[-1], keys[0], keys[1]]
        assert "__fm_target" not in cat_inst.column_names

        # Cutoff violation on computed target Parquet AnchorTable.
        with pytest.raises(ValueError, match="not observable"):
            loader.load_context(mixed_anchor, cutoff=instant(15), split="train")

    # 2. Multi-file Parquet directory + various timestamp dtypes for iter_query.
    for unit_name, ts_type in (
        ("us_utc", pa.timestamp("us", tz="UTC")),
        ("ms_naive", pa.timestamp("ms")),
        ("us_naive", pa.timestamp("us")),
        ("s_naive", pa.timestamp("s")),
    ):
        parts_dir = tmp_path / f"multi_{unit_name}"
        parts_dir.mkdir()
        t_values = [
            datetime(2025, 1, 1, 0, 0, 30, tzinfo=timezone.utc)
            if ts_type.tz is not None
            else datetime(2025, 1, 1, 0, 0, 30)
        ]
        pq.write_table(
            pa.table(
                {
                    "uid": pa.array([keys[0], keys[1]], pa.int64()),
                    "ts": pa.array(t_values * 2, ts_type),
                }
            ),
            parts_dir / "part-00000.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "uid": pa.array([keys[-1]], pa.int64()),
                    "ts": pa.array(t_values, ts_type),
                }
            ),
            parts_dir / "part-00001.parquet",
        )
        dir_anchor = api.AnchorTable(api.Parquet(str(parts_dir)), entity_id="uid", as_of_time="ts")
        with prepare(engine, sample=sample_for(), batch_size=2) as loader:
            chunks = list(loader.iter_query(dir_anchor, batch_size=2))
        assert [len(c.tables("predict")["instance_table"]) for c in chunks] == [2, 1]
        cat_inst, _ = _concat_predict_chunks(chunks)
        assert cat_inst["instance_id"].to_pylist() == [0, 1, 2]
        assert cat_inst["__fm_anchor"].type == pa.timestamp("us", tz="UTC")
        assert cat_inst["__fm_anchor"].to_pylist() == [
            datetime(2025, 1, 1, 0, 0, 30, tzinfo=timezone.utc)
        ] * 3

    # 3. ExternalTarget AnchorTable(Parquet(...)) with single-target fallback and label_known_at.
    ext_path = tmp_path / "ext_context.parquet"
    pq.write_table(
        pa.table(
            {
                "uid": pa.array([keys[0], keys[1]], pa.int64()),
                "sid": pa.array([501, 502], pa.int64()),
                "at": pa.array([instant(10), instant(12)], pa.timestamp("us", tz="UTC")),
                "label_known_at": pa.array([instant(18), instant(20)], pa.timestamp("us", tz="UTC")),
                "y_col": pa.array([True, False], pa.bool_()),
            }
        ),
        ext_path,
    )
    # Intentionally map under a different single key name ("other_name") to test len(targets)==1 fallback.
    ext_anchor = api.AnchorTable(
        api.Parquet(str(ext_path)),
        entity_id="uid",
        sample_id="sid",
        as_of_time="at",
        targets={"other_name": "y_col"},
        metadata=("label_known_at",),
    )
    ext_sample = api.SampleSpec(
        entity=api.EntitySpec("users"),
        targets={"churn": api.ExternalTarget(api.DType("bool"))},
        neighborhoods=sample_for().neighborhoods,
    )
    with fm.prepare(
        engine=engine,
        sample=ext_sample,
        target="churn",
        task="binary_classification",
        classes={False: "stay", True: "leave"},
        features={"users": [], "events": ["at", "amount"]},
    ) as loader:
        batch = loader.load_context(ext_anchor, cutoff=instant(20))
        ctx_inst = batch.tables("context")["instance_table"]
        assert ctx_inst["instance_id"].to_pylist() == [501, 502]
        assert ctx_inst["__fm_target"].to_pylist() == ["leave", "stay"]

        # label_known_at (20) > cutoff (19) MUST fail!
        with pytest.raises(ValueError, match="label_known_at is not observable"):
            loader.load_context(ext_anchor, cutoff=instant(19))

        # iter_query ignores targets on AnchorTable so predict batch NEVER has __fm_target!
        pred_chunks = list(loader.iter_query(ext_anchor, batch_size=1))
        assert len(pred_chunks) == 2
        for chunk in pred_chunks:
            assert "__fm_target" not in chunk.tables("predict")["instance_table"].column_names

        # Guard: label_known_at < anchor_time rejected on Parquet AnchorTable.
        bad_known_path = tmp_path / "bad_known.parquet"
        pq.write_table(
            pa.table(
                {
                    "uid": pa.array([keys[0]], pa.int64()),
                    "at": pa.array([instant(15)], pa.timestamp("us", tz="UTC")),
                    "label_known_at": pa.array([instant(14)], pa.timestamp("us", tz="UTC")),
                    "y_col": pa.array([True], pa.bool_()),
                }
            ),
            bad_known_path,
        )
        bad_known_anchor = api.AnchorTable(
            api.Parquet(str(bad_known_path)),
            entity_id="uid",
            as_of_time="at",
            targets={"churn": "y_col"},
            metadata=("label_known_at",),
        )
        with pytest.raises(ValueError, match="label_known_at cannot precede anchor_time"):
            loader.load_context(bad_known_anchor, cutoff=instant(20))

        # Guard: duplicate sample_id across chunks in iter_query rejected.
        dup_path = tmp_path / "dup_sid.parquet"
        pq.write_table(
            pa.table(
                {
                    "uid": pa.array([keys[0], keys[1], keys[0]], pa.int64()),
                    "sid": pa.array([10, 11, 10], pa.int64()),
                    "at": pa.array([instant(30)] * 3, pa.timestamp("us", tz="UTC")),
                }
            ),
            dup_path,
        )
        dup_anchor = api.AnchorTable(
            api.Parquet(str(dup_path)), entity_id="uid", sample_id="sid", as_of_time="at"
        )
        with pytest.raises(ValueError, match="Duplicate occurrence ID"):
            list(loader.iter_query(dup_anchor, batch_size=2))


def test_default_neighborhood_timed_lookup_and_cdc_versioned(tmp_path):
    # 1. Pure schema (no engine): timed hops use "recent", forward FK->PK into timeless uses
    # "uniform"/fanout=1, unversioned 1-to-many reverse hop into timeless table is skipped.
    schema = api.DataSchema(
        tables=(
            api.TableSpec("users", "user_id", {"user_id": api.DType("int64")}, time_column=api.NON_TEMPORAL),
            api.TableSpec(
                "profiles",
                "profile_id",
                {"profile_id": api.DType("int64"), "user_id": api.DType("int64")},
                time_column=api.NON_TEMPORAL,
            ),
            api.TableSpec(
                "orders",
                "order_id",
                {
                    "order_id": api.DType("int64"),
                    "user_id": api.DType("int64"),
                    "item_id": api.DType("int64"),
                    "at": api.DType("timestamp", unit="s", timezone="UTC"),
                },
                time_column="at",
            ),
            api.TableSpec("items", "item_id", {"item_id": api.DType("int64")}, time_column=api.NON_TEMPORAL),
        ),
        relations=(
            api.RelationSpec("profile_user", "profiles", "user_id", "users", "user_id"),
            api.RelationSpec("order_user", "orders", "user_id", "users", "user_id"),
            api.RelationSpec("order_item", "orders", "item_id", "items", "item_id"),
        ),
    )

    nb = fm.default_neighborhood(schema, "users", hops=2, fanout=6)
    assert len(nb.layers) == 2
    # Layer 0 from users: skips unversioned timeless reverse hop to profiles; takes timed orders!
    assert nb.layers[0].samples == (
        api.GraphSample("order_user", fanout=6, direction="reverse", strategy="recent"),
    )
    # Layer 1 from orders: forward FK->PK lookups to users and items (uniform, fanout=1).
    assert set(nb.layers[1].samples) == {
        api.GraphSample("order_user", fanout=1, direction="forward", strategy="uniform"),
        api.GraphSample("order_item", fanout=1, direction="forward", strategy="uniform"),
    }

    # With a versioned engine marking `profiles` as versioned: reverse hop users -> profiles IS included!
    ver_engine = SimpleNamespace(
        versioned_tables=frozenset({"profiles"}),
        has_versioned_relation=lambda rel, direction, *, schema=None: False,
    )
    nb_ver = fm.default_neighborhood(schema, "users", hops=1, fanout=5, engine=ver_engine)
    assert set(nb_ver.layers[0].samples) == {
        api.GraphSample("profile_user", fanout=5, direction="reverse", strategy="uniform"),
        api.GraphSample("order_user", fanout=5, direction="reverse", strategy="recent"),
    }

    # With a versioned relation (mutable FK) even when dest is not in versioned_tables!
    ver_rel_engine = SimpleNamespace(
        versioned_tables=frozenset(),
        has_versioned_relation=lambda rel, direction, *, schema=None: (rel, direction)
        == ("profile_user", "reverse"),
    )
    nb_ver_rel = fm.default_neighborhood(schema, "users", hops=1, fanout=5, engine=ver_rel_engine)
    assert set(nb_ver_rel.layers[0].samples) == {
        api.GraphSample("profile_user", fanout=5, direction="reverse", strategy="uniform"),
        api.GraphSample("order_user", fanout=5, direction="reverse", strategy="recent"),
    }

    # Validation guards
    with pytest.raises(ValueError, match="hops must be a positive integer"):
        fm.default_neighborhood(schema, "users", hops=0)
    with pytest.raises(ValueError, match="fanout must be a positive integer"):
        fm.default_neighborhood(schema, "users", fanout=True)
    with pytest.raises(ValueError, match="Unknown entity table"):
        fm.default_neighborhood(schema, "missing")

    # 2. End-to-end with a real CDC snapshot + fm.prepare!
    kumo = pytest.importorskip("kumo.engine")
    previous = settings.scratch_dir()
    kumo.configure(scratch_dir=tmp_path / "root")
    try:
        _, engine = _build_cdc_snapshot(tmp_path, cr_temporal=False, include_incidents=False)
        # All-NON_TEMPORAL versioned CDC graph: groups -> change_request (versioned) -> parents!
        nb_cdc = fm.default_neighborhood(engine.schema, "groups", hops=2, fanout=4, engine=engine)
        assert len(nb_cdc.layers) == 2
        group_rel = _find_relation(engine.schema, "change_request", "groups")
        parent_rel = _find_relation(engine.schema, "change_request", "parents")
        assert nb_cdc.layers[0].samples == (
            api.GraphSample(group_rel, fanout=4, direction="reverse", strategy="uniform"),
        )
        assert set(nb_cdc.layers[1].samples) == {
            api.GraphSample(group_rel, fanout=1, direction="forward", strategy="uniform"),
            api.GraphSample(parent_rel, fanout=1, direction="forward", strategy="uniform"),
        }
        sample = api.SampleSpec(
            entity=api.EntitySpec("groups"),
            targets={"load": api.ExternalTarget(api.DType("int64"))},
            neighborhoods={"history": nb_cdc},
        )
        with fm.prepare(
            engine=engine,
            sample=sample,
            target="load",
            task="regression",
            features={
                "groups": ["name"],
                "change_request": ["state"],
                "parents": ["label"],
            },
        ) as loader:
            ctx = loader.load_context(
                fm.Context(pairs=[(10, _at(800), 1), (20, _at(1_200), 2)], labels=[2, 1]),
                cutoff=_at(1_500),
            )
            preds = list(loader.iter_query(fm.Query(pairs=[(10, _at(2_000), 10)]), batch_size=1))
        assert ctx.tables("context")["instance_table"]["__fm_target"].to_pylist() == [2.0, 1.0]
        assert len(preds) == 1
        assert "__fm_target" not in preds[0].tables("predict")["instance_table"].column_names
    finally:
        kumo.configure(scratch_dir=previous)


def test_training_table_and_prediction_table_end_to_end_on_cdc_snapshot(tmp_path):
    """End-to-end kumo.engine.TrainingTable (PQL + CTT) and PredictionTable (PQL + custom)
    against a CDC versions/ snapshot, verifying PIT attributes, mutable FKs, zero target
    leakage in predict batches, multi-part staged files, and sdm adapter compatibility.
    """
    kumo = pytest.importorskip("kumo.engine")
    sdm = pytest.importorskip("sdm")
    from kumoapi.model_plan import TrainingTableGenerationPlan
    from kumoapi.train import TrainingTableSpec

    previous = settings.scratch_dir()
    kumo.configure(scratch_dir=tmp_path / "root")
    try:
        snapshot, engine = _build_cdc_snapshot(tmp_path, cr_temporal=True, include_incidents=True)
        group_rel = _find_relation(engine.schema, "change_request", "groups")
        parent_rel = _find_relation(engine.schema, "change_request", "parents")
        inc_rel = _find_relation(engine.schema, "incidents", "change_request")

        # --- (A) CTT: TrainingTable.from_source_table + PredictionTable.from_source_table ---
        pq_query = kumo.PredictiveQuery(
            graph=snapshot,
            query="PREDICT COUNT(incidents.*, 0, 5, minutes) FOR EACH change_request.cr_id",
        )
        custom_dir = tmp_path / "custom_tables"
        custom_dir.mkdir()
        pq.write_table(
            pa.table(
                {
                    "ENTITY1": pa.array([1, 1, 2, 1, 2], pa.int64()),
                    "TIMESTAMP": pa.array(
                        [800, 1_200, 800, 1_800, 2_500], pa.timestamp("s")
                    ),
                    "TARGET1": pa.array([1.0, 2.0, 1.0, 0.0, 0.0], pa.float64()),
                    "SPLIT": pa.array([0, 0, 0, 2, 2], pa.int64()),
                }
            ),
            custom_dir / "ctt.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "ENTITY1": pa.array([1, 1, 2], pa.int64()),
                    "TIMESTAMP": pa.array([800, 1_800, 2_500], pa.timestamp("s")),
                }
            ),
            custom_dir / "cpt.parquet",
        )
        custom_conn = kumo.FileConnector(root_dir=str(custom_dir))
        ctt = kumo.TrainingTable.from_source_table(
            custom_conn["ctt.parquet"],
            TrainingTableSpec(split_col="SPLIT"),
            pq=pq_query,
            snapshot=snapshot,
        )
        cpt = kumo.PredictionTable.from_source_table(
            custom_conn["cpt.parquet"],
            pq=pq_query,
            snapshot=snapshot,
        )

        # Build FM loader with ExternalTarget + default_neighborhood (1 hop).
        nb = fm.default_neighborhood(engine.schema, "change_request", hops=1, fanout=4, engine=engine)
        ext_sample = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={"future_inc": api.ExternalTarget(api.DType("float64"))},
            neighborhoods={"history": nb},
        )
        features = {
            "change_request": ["state", "priority", "group_id", "parent_id"],
            "groups": ["name"],
            "parents": ["label"],
            "incidents": ["occurred_at"],
        }
        group_edge = "__fm_edge_" + group_rel
        parent_edge = "__fm_edge_" + parent_rel

        with fm.prepare(
            engine=engine,
            sample=ext_sample,
            target="future_inc",
            task="regression",
            features=features,
            batch_size=2,
        ) as loader:
            # 1. load_context directly from CTT staged Parquet parts (no tt.export()!).
            ctx_batch = loader.load_context(ctt, cutoff=_at(1_500), split="train")
            assert ctx_batch.splits == ("context",)
            ctx_inst = ctx_batch.tables("context")["instance_table"]
            assert ctx_inst["__fm_target"].to_pylist() == [1.0, 2.0, 1.0]
            ctx_cr = ctx_batch.tables("context")["related_tables"]["change_request"].to_pylist()
            # Verify exact PIT CDC attributes & mutable FKs for t=800 vs t=1200!
            assert [
                (r["cr_id"], r["state"], r["priority"], r[group_edge], r[parent_edge])
                for r in ctx_cr
            ] == [
                (1, "open", "low", 10, None),
                (1, "in_progress", "high", 20, 100),
                (2, "open", "medium", 10, None),
            ]
            assert_payload_matches_tables(ctx_batch)

            # 2. iter_query directly from CTT (default split="test"), verifying ZERO target leakage!
            ctt_test_chunks = list(loader.iter_query(ctt, batch_size=1))
            assert len(ctt_test_chunks) == 2
            for chunk in ctt_test_chunks:
                assert "__fm_target" not in chunk.tables("predict")["instance_table"].column_names
                assert_payload_matches_tables(chunk)
            cat_inst, cat_rel = _concat_predict_chunks(ctt_test_chunks)
            assert cat_inst["__fm_entity_key"].to_pylist() == [1, 2]
            assert [
                (r["cr_id"], r["state"], r[group_edge], r[parent_edge])
                for r in cat_rel["change_request"].to_pylist()
            ] == [
                (1, "in_progress", 20, 100),
                (2, "closed", 30, None),
            ]

            # 3. iter_query directly from custom PredictionTable!
            cpt_chunks = list(loader.iter_query(cpt, batch_size=2))
            assert [len(c.tables("predict")["instance_table"]) for c in cpt_chunks] == [2, 1]
            cpt_inst, cpt_rel = _concat_predict_chunks(cpt_chunks)
            assert "__fm_target" not in cpt_inst.column_names
            assert [
                (r["cr_id"], r["state"], r[group_edge], r[parent_edge])
                for r in cpt_rel["change_request"].to_pylist()
            ] == [
                (1, "open", 10, None),
                (1, "in_progress", 20, 100),
                (2, "closed", 30, None),
            ]

            # 4. Verify adapter.py decoupled arrow_to_sdm_context + arrow_to_sdm_query with real sdm!
            sdm_ctx = arrow_to_sdm_context(ctx_batch)
            assert isinstance(sdm_ctx["related_context_tables"], sdm.RelatedTables)
            assert "__fm_target" not in sdm_ctx["x_context"].stypes
            assert sdm_ctx["y_context"].to_arrow()["__fm_target"].to_pylist() == [1.0, 2.0, 1.0]

            for chunk in cpt_chunks:
                sdm_q = arrow_to_sdm_query(chunk)
                assert isinstance(sdm_q["related_query_tables"], sdm.RelatedTables)
                assert "__fm_target" not in sdm_q["x_query"].stypes

        # --- (B) PQL: generate_training_table + generate_prediction_table ---
        pql_tt = pq_query.generate_training_table(
            snapshot,
            plan=TrainingTableGenerationPlan(
                split="TemporalSplit([0.6, 0.2, 0.2])",
                timeframe_step=1,
            ),
        )
        pql_pt = pq_query.generate_prediction_table(
            snapshot,
            prediction_time=_at(2_500).replace(tzinfo=None),
        )
        computed_sample = api.SampleSpec(
            entity=api.EntitySpec("change_request"),
            targets={
                "future_inc": api.Aggregate(
                    api.Rows(path=(inc_rel,), time=api.TimeWindow("occurred_at", start=0, stop=300)),
                    "count",
                )
            },
            neighborhoods={"history": nb},
        )
        with fm.prepare(
            engine=engine,
            sample=computed_sample,
            target="future_inc",
            task="regression",
            features=features,
            batch_size=2,
        ) as comp_loader:
            pql_ctx = comp_loader.load_context(pql_tt, cutoff=_at(2_500), split="train")
            assert pql_ctx.splits == ("context",)
            assert len(pql_ctx.tables("context")["instance_table"]) >= 1
            assert_payload_matches_tables(pql_ctx)

            pql_pred_chunks = list(comp_loader.iter_query(pql_pt, batch_size=1))
            assert len(pql_pred_chunks) == pql_pt.row_count
            pql_inst, pql_rel = _concat_predict_chunks(pql_pred_chunks)
            assert "__fm_target" not in pql_inst.column_names
            # At prediction_time=2500: both CR 1 and CR 2 are closed!
            cr_by_id = {
                r["cr_id"]: (r["state"], r[group_edge], r[parent_edge])
                for r in pql_rel["change_request"].to_pylist()
            }
            assert cr_by_id == {
                1: ("closed", 20, 100),
                2: ("closed", 30, None),
            }

        # PQL TrainingTable with ExternalTarget reads TARGET1 directly from staged Parquet!
        with fm.prepare(
            engine=engine,
            sample=ext_sample,
            target="future_inc",
            task="regression",
            features=features,
            batch_size=2,
        ) as ext_pql_loader:
            pql_ext_ctx = ext_pql_loader.load_context(pql_tt, cutoff=_at(2_500), split="train")
            assert pql_ext_ctx.tables("context")["instance_table"].equals(
                pql_ctx.tables("context")["instance_table"]
            )

        # --- (C) Multi-part staged TrainingTable (multiple part files in one stage) ---
        multipart_dir = tmp_path / "multipart_tt"
        (multipart_dir / "train_a").mkdir(parents=True)
        (multipart_dir / "train_b").mkdir(parents=True)
        pq.write_table(
            pa.table(
                {
                    "ENTITY1": pa.array([1], pa.int64()),
                    "TIMESTAMP": pa.array([800], pa.timestamp("s")),
                    "TARGET1": pa.array([1.0], pa.float64()),
                }
            ),
            multipart_dir / "train_a" / "p0.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "ENTITY1": pa.array([2], pa.int64()),
                    "TIMESTAMP": pa.array([800], pa.timestamp("s")),
                    "TARGET1": pa.array([2.0], pa.float64()),
                }
            ),
            multipart_dir / "train_b" / "p1.parquet",
        )
        (multipart_dir / "tt_ingest_spec.json").write_text(
            json.dumps(
                {
                    "tt_id": "multipart",
                    "split_stages": [
                        {
                            "key": "train",
                            "parts": ["train_a/p0.parquet", "train_b/p1.parquet"],
                        }
                    ],
                }
            )
        )
        fake_tt = SimpleNamespace(
            staging_dir=multipart_dir,
            train_table_path=multipart_dir / "tt.parquet",
            required_stages=("train",),
            generation_plan=None,
        )
        with fm.prepare(
            engine=engine,
            sample=ext_sample,
            target="future_inc",
            task="regression",
            features=features,
            batch_size=2,
        ) as loader:
            mp_ctx = loader.load_context(fake_tt, cutoff=_at(1_500), split="train")
            assert mp_ctx.tables("context")["instance_table"]["__fm_entity_key"].to_pylist() == [1, 2]
            assert mp_ctx.tables("context")["instance_table"]["__fm_target"].to_pylist() == [1.0, 2.0]
            mp_pred = list(loader.iter_query(fake_tt, batch_size=1, split="train"))
            assert len(mp_pred) == 2
            assert _concat_predict_chunks(mp_pred)[0]["__fm_entity_key"].to_pylist() == [1, 2]
    finally:
        kumo.configure(scratch_dir=previous)


def test_adapter_decoupled_helpers_match_oneshot_and_guard_missing_splits(tmp_path):
    sdm = pytest.importorskip("sdm")
    engine, keys, _ = make_case(tmp_path, string_keys=False)
    context = fm.Context(pairs=[(keys[0], instant(10), 1), (keys[1], instant(10), 2)])
    query = fm.Query(pairs=[(keys[0], instant(30), 10), (keys[-1], instant(30), 11)])

    with prepare(engine, sample=sample_for(), batch_size=1) as loader:
        oneshot = loader.load(context=context, query=query)
        ctx_only = loader.load_context(context, cutoff=instant(30))
        q_chunks = list(loader.iter_query(query, batch_size=2))

    combined = arrow_to_sdm(oneshot)
    ctx_sdm = arrow_to_sdm_context(ctx_only)
    q_sdm = arrow_to_sdm_query(q_chunks[0])

    assert isinstance(ctx_sdm["related_context_tables"], sdm.RelatedTables)
    assert isinstance(q_sdm["related_query_tables"], sdm.RelatedTables)
    assert ctx_sdm["x_context"].to_arrow().equals(combined["x_context"].to_arrow())
    assert ctx_sdm["y_context"].to_arrow().equals(combined["y_context"].to_arrow())
    assert q_sdm["x_query"].to_arrow().equals(combined["x_query"].to_arrow())
    assert "__fm_target" not in q_sdm["x_query"].stypes

    with pytest.raises(ValueError, match="context split"):
        arrow_to_sdm_context(q_chunks[0])
    with pytest.raises(ValueError, match="predict split"):
        arrow_to_sdm_query(ctx_only)
    with pytest.raises(ValueError, match="both context and predict"):
        arrow_to_sdm(ctx_only)


def test_validate_unique_sample_ids_external_sort_spill_and_guards(tmp_path):
    """Bounded external-sort uniqueness check across spilled runs, part files, splits, and types."""
    from kumo.fm._snapshot import _validate_unique_sample_ids

    # 1. Multi-file Parquet with interleaved values + int64 extremes across many spilled runs.
    unique_dir = tmp_path / "unique_parts"
    unique_dir.mkdir()
    part0_ids = [2**63 - 1, 10, -(2**63), 2**53 + 1, 5, 2**53 + 2, -1]
    part1_ids = [42, 0, 11, 6, 100, -2, 7, 99]
    pq.write_table(
        pa.table(
            {
                "uid": pa.array([1] * len(part0_ids), pa.int64()),
                "sid": pa.array(part0_ids, pa.int64()),
                "split": pa.array(["test"] * len(part0_ids), pa.string()),
            }
        ),
        unique_dir / "part-00000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "uid": pa.array([1] * len(part1_ids), pa.int64()),
                "sid": pa.array(part1_ids, pa.int64()),
                "split": pa.array(["test"] * len(part1_ids), pa.string()),
            }
        ),
        unique_dir / "part-00001.parquet",
    )
    unique_anchor = api.AnchorTable(
        api.Parquet(str(unique_dir)), entity_id="uid", sample_id="sid", split="split"
    )
    # Single-pass k-way merge (5 runs of size 3, tiny merge block size=2).
    _validate_unique_sample_ids(unique_anchor, chunk_size=3, _merge_block_size=2)
    # Multi-pass merge (_max_open_runs=2 forces hierarchical run merging!).
    _validate_unique_sample_ids(
        unique_anchor, chunk_size=3, _max_open_runs=2, _merge_block_size=2
    )

    # 2. Cross-run & cross-part duplicate caught during external merge (NOT within one chunk!).
    dup_dir = tmp_path / "dup_parts"
    dup_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "uid": pa.array([1, 2, 3, 4, 5], pa.int64()),
                "raw_sid": pa.array([100, 50, 20, 30, 10], pa.int64()),
                "split": pa.array(["test", "test", "test", "test", "test"], pa.string()),
            }
        ),
        dup_dir / "part-00000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "uid": pa.array([6, 7, 8, 9], pa.int64()),
                "raw_sid": pa.array([40, 60, 50, 70], pa.int64()),
                "split": pa.array(["test", "test", "test", "test"], pa.string()),
            }
        ),
        dup_dir / "part-00001.parquet",
    )
    dup_anchor = api.AnchorTable(
        api.Parquet(str(dup_dir), columns={"raw_sid": "sid"}),
        entity_id="uid",
        sample_id="sid",
        split="split",
    )
    with pytest.raises(ValueError, match="Duplicate occurrence ID within a split"):
        _validate_unique_sample_ids(dup_anchor, chunk_size=3, _merge_block_size=2)
    with pytest.raises(ValueError, match="Duplicate occurrence ID within a split"):
        _validate_unique_sample_ids(
            dup_anchor, chunk_size=3, _max_open_runs=2, _merge_block_size=2
        )

    # 3. Split-scoped validation: duplicate in "train" does not block "test", but blocks all-splits.
    split_path = tmp_path / "split_dups.parquet"
    pq.write_table(
        pa.table(
            {
                "uid": pa.array([1, 2, 3, 4, 5, 6, 7, 8], pa.int64()),
                "sid": pa.array([1, 2, 1, 10, 20, 30, 40, 2], pa.int64()),
                "split": pa.array(
                    ["train", "train", "train", "test", "test", "test", "test", "test"],
                    pa.string(),
                ),
            }
        ),
        split_path,
    )
    split_anchor = api.AnchorTable(
        api.Parquet(str(split_path)), entity_id="uid", sample_id="sid", split="split"
    )
    # "test" has [10, 20, 30, 40, 2] -> unique across multiple spilled runs!
    _validate_unique_sample_ids(split_anchor, selected_split="test", chunk_size=2)
    # "train" has [1, 2, 1] -> duplicate!
    with pytest.raises(ValueError, match="Duplicate occurrence ID within a split"):
        _validate_unique_sample_ids(split_anchor, selected_split="train", chunk_size=2)
    # selected_split=None checks all rows together -> duplicates (1 and 2)!
    with pytest.raises(ValueError, match="Duplicate occurrence ID within a split"):
        _validate_unique_sample_ids(split_anchor, selected_split=None, chunk_size=2)

    # 4. Null and non-integer sample_id guards on Parquet.
    for name, col, pattern in (
        ("null", pa.array([1, None, 3], pa.int64()), "Unexpected null value in sample_id"),
        ("float", pa.array([1.0, 2.0], pa.float64()), "FM requires int64 sample_id"),
        ("str", pa.array(["a", "b"], pa.string()), "FM requires int64 sample_id"),
        ("bool", pa.array([True, False], pa.bool_()), "FM requires int64 sample_id"),
    ):
        bad_path = tmp_path / f"bad_{name}.parquet"
        pq.write_table(
            pa.table({"uid": pa.array(list(range(len(col))), pa.int64()), "sid": col}),
            bad_path,
        )
        bad_anchor = api.AnchorTable(api.Parquet(str(bad_path)), entity_id="uid", sample_id="sid")
        with pytest.raises(ValueError, match=pattern):
            _validate_unique_sample_ids(bad_anchor, chunk_size=2)

    # 5. InMemoryRows: unique, duplicate, split filter, null & non-integer guards.
    mem_anchor = api.AnchorTable(
        api.InMemoryRows(
            [
                {"uid": 1, "sid": 10, "split": "train"},
                {"uid": 2, "sid": 10, "split": "train"},
                {"uid": 3, "sid": 10, "split": "test"},
                {"uid": 4, "sid": 20, "split": "test"},
            ]
        ),
        entity_id="uid",
        sample_id="sid",
        split="split",
    )
    _validate_unique_sample_ids(mem_anchor, selected_split="test")
    with pytest.raises(ValueError, match="Duplicate occurrence ID within a split"):
        _validate_unique_sample_ids(mem_anchor, selected_split="train")
    with pytest.raises(ValueError, match="Unexpected null value in sample_id"):
        _validate_unique_sample_ids(
            api.AnchorTable(
                api.InMemoryRows([{"uid": 1, "sid": None}]), entity_id="uid", sample_id="sid"
            )
        )
    with pytest.raises(ValueError, match="FM requires int64 sample_id"):
        _validate_unique_sample_ids(
            api.AnchorTable(
                api.InMemoryRows([{"uid": 1, "sid": True}]), entity_id="uid", sample_id="sid"
            )
        )

    # 6. End-to-end iter_query on multi-part Parquet with duplicate across parts raises cleanly.
    engine, keys, _ = make_case(tmp_path, string_keys=False)
    e2e_dup_dir = tmp_path / "e2e_dup_parts"
    e2e_dup_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "uid": pa.array([keys[0], keys[1]], pa.int64()),
                "sid": pa.array([101, 102], pa.int64()),
                "at": pa.array([instant(30), instant(30)], pa.timestamp("us", tz="UTC")),
            }
        ),
        e2e_dup_dir / "part-00000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "uid": pa.array([keys[-1], keys[0]], pa.int64()),
                "sid": pa.array([103, 101], pa.int64()),
                "at": pa.array([instant(30), instant(30)], pa.timestamp("us", tz="UTC")),
            }
        ),
        e2e_dup_dir / "part-00001.parquet",
    )
    e2e_anchor = api.AnchorTable(
        api.Parquet(str(e2e_dup_dir)), entity_id="uid", sample_id="sid", as_of_time="at"
    )
    with prepare(engine, sample=sample_for(), batch_size=2) as loader:
        with pytest.raises(ValueError, match="Duplicate occurrence ID within a split"):
            list(loader.iter_query(e2e_anchor, batch_size=2))

