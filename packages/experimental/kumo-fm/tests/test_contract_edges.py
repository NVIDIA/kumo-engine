# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Population, plan and budget contracts, including outstanding review findings."""
from datetime import UTC, date, datetime, timedelta, timezone

import pyarrow as pa
import pytest
from _correctness import instant, make_case, prepare, sample_for

from kumo import fm
from kumo.fm._snapshot import _rows, _schema_view, _selected_graph
from kumo.pytorch import api


@pytest.fixture
def case(tmp_path):
    return make_case(tmp_path)


@pytest.mark.parametrize("population,split,exception,match", [
    (fm.Query(), "predict", ValueError, "at least one"),
    (fm.Context(), "context", ValueError, "at least one"),
    (fm.Query(entities=[1], at=instant(1), pairs=[(1, instant(1))]), "predict", ValueError, "Choose"),
    (fm.Context(entities=[1], pairs=[(1, instant(1))]), "context", ValueError, "Choose"),
    (fm.Query(pairs=[(1,)]), "predict", ValueError, "Occurrences require"),
    (fm.Query(pairs=[(1, instant(1), 2, 3)]), "predict", ValueError, "Occurrences require"),
    (fm.Query(pairs=[(None, instant(1))]), "predict", ValueError, "null"),
    (fm.Query(pairs=[(True, instant(1))]), "predict", ValueError, "int64"),
    (fm.Query(pairs=[(2**63, instant(1))]), "predict", ValueError, "int64"),
    (fm.Query(pairs=[(1.0, instant(1))]), "predict", ValueError, "int64"),
    (fm.Query(pairs=[("1", instant(1))]), "predict", ValueError, "int64"),
    (fm.Query(pairs=[(1, datetime(2025, 1, 1))]), "predict", ValueError, "UTC offset"),
    (fm.Query(pairs=[(1, None)]), "predict", ValueError, "UTC offset"),
    (fm.Query(pairs=[(1, instant(1), True)]), "predict", ValueError, "int64"),
    (fm.Query(pairs=[(1, instant(1), 2**63)]), "predict", ValueError, "int64"),
    (fm.Context(entities=[1], times=[instant(1)]), "predict", TypeError, "fm.Query"),
    (fm.Query(entities=[1], at=instant(1)), "context", TypeError, "fm.Context"),
])
def test_population_rejects_invalid_inputs(population, split, exception, match):
    with pytest.raises(exception, match=match):
        _rows(population, split, "int64")


@pytest.mark.parametrize("value", ["1970-01-01T02:00:10+02:00", instant(10),
                                   instant(10).astimezone(timezone(timedelta(hours=-8)))])
def test_offsets_normalize_to_utc(value):
    anchor_time = _rows(fm.Query(pairs=[(1, value)]), "predict", "int64")[0]["anchor_time"]
    assert anchor_time == instant(10)
    assert anchor_time.utcoffset() == timedelta(0)


def test_date_and_generator_population():
    rows = _rows(fm.Context(entities=iter(["001", "用户"]), times=iter([date(2025, 1, 1)])),
                 "context", "string", max_instances=2)
    assert [r["entity_key"] for r in rows] == ["001", "用户"]
    assert [r["instance_id"] for r in rows] == [0, 1]
    assert rows[0]["anchor_time"] == datetime(2025, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize("budget", [0, -1, True, 1.5, "10", None])
def test_invalid_budget_values(case, budget):
    with pytest.raises(ValueError, match="max_instances.*positive integer"):
        prepare(case[0], budgets={"max_instances": budget})


@pytest.mark.parametrize("batch_size", [0, -1, True, False, None, 1.5, "10"])
def test_invalid_batch_size(case, batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        prepare(case[0], batch_size=batch_size)


@pytest.mark.parametrize("classes", [
    None, {}, {0: "no"}, {0: "same", 1: "same"},
    {False: 0, True: "0"}, {0: "a", 1: "b", 2: "c"},
])
def test_invalid_class_maps(case, classes):
    with pytest.raises(ValueError, match="two-entry"):
        prepare(case[0], task="binary_classification", classes=classes)


def test_ambiguous_classification_alias_is_rejected(case):
    with pytest.raises(ValueError, match="task must be.*binary_classification"):
        prepare(case[0], task="classification", classes={False: "no", True: "yes"})


@pytest.mark.parametrize("features", [
    {"users": []},
    {"users": [], "events": ["missing"]},
    {"users": [], "events": ["text", "text"]},
])
def test_invalid_projections(case, features):
    with pytest.raises(ValueError, match="features|projection"):
        prepare(case[0], features=features)


def test_unknown_budget_key_is_rejected(case):
    with (pytest.raises((TypeError, ValueError), match="max_payload_byte|[Uu]nknown"),
          prepare(case[0], budgets={"max_payload_byte": 1})):
        pass


def test_default_strategy_matches_explicit_recent(case):
    engine, keys, _ = case
    population = fm.Query(entities=keys, at=instant(30))
    with prepare(engine) as explicit:
        expected = explicit.load(query=population)
    with prepare(engine, sample=sample_for(strategy=None)) as implicit:
        actual = implicit.load(query=population)
    assert actual.encode() == expected.encode()


@pytest.mark.parametrize("dtype", [pa.int32(), pa.float32(), pa.binary(), pa.decimal128(10, 2)])
def test_unprojected_unsupported_columns_do_not_block_fm(tmp_path, dtype):
    engine, keys, _ = make_case(tmp_path, ignored_dtype=dtype)
    with prepare(engine) as loader:
        batch = loader.load(query=fm.Query(entities=[keys[0]], at=instant(30)))
    assert "unused" not in batch.tables("predict")["related_tables"]["events"].column_names


def test_generated_edge_feature_name_is_reserved(case):
    engine, _, _ = case
    tables = tuple(
        api.TableSpec(
            t.name,
            t.primary_key,
            {**t.columns, "__fm_edge_activity": api.DType("int64")},
            time_column=t.time_column,
        )
        for t in engine.schema.tables
    )
    schema = api.DataSchema(tables, engine.schema.relations)
    with pytest.raises(ValueError, match="reserv|colli"):
        _selected_graph(schema, sample_for(),
                        {"users": [], "events": ["__fm_edge_activity"]},
                        _schema_view(schema, sample_for(),
                                     {"users": [], "events": ["__fm_edge_activity"]}))


@pytest.mark.parametrize("batch_size", [1, 100])
def test_candidate_budget_is_independent_of_batch_size(case, batch_size):
    engine, keys, _ = case
    with (prepare(engine, batch_size=batch_size, budgets={"max_candidate_rows": 10}) as loader,
          pytest.raises(ValueError, match="budget")):
        loader.load(query=fm.Query(pairs=[(keys[0], instant(30), i) for i in range(4)]))


@pytest.mark.parametrize("ids,values,valid,classes,match", [
    ([1], [1], [], None, "misaligned"),
    ([1], [], [True], None, "misaligned"),
    ([1], [1], [False], None, "context target.*null"),
    ([99], [1], [True], None, "Unexpected"),
    ([1, 1], [1, 2], [True, True], None, "duplicated"),
    ([1], [2], [True], {0: "no", 1: "yes"}, "outside declared classes"),
    ([1], [float("nan")], [True], None, "finite numbers"),
    ([1], [float("inf")], [True], None, "finite numbers"),
    ([1], [float("-inf")], [True], None, "finite numbers"),
    ([], [], [], None, "Missing FM context labels"),
])
def test_context_label_corruption_fails_closed(case, monkeypatch, ids, values, valid, classes, match):
    from types import SimpleNamespace

    import numpy as np

    class Task:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def batches(self, **_):
            yield SimpleNamespace(metadata={"sample_ids": ids}, targets={"label": {
                "values": np.array(values), "valid": np.array(valid)}})

    engine, keys, _ = case
    options = {} if classes is None else {"task": "binary_classification", "classes": classes}
    with prepare(engine, **options) as loader:
        monkeypatch.setattr(loader, "_labels", SimpleNamespace(materialize=lambda _: Task()))
        with pytest.raises(ValueError, match=match):
            loader.load(context=fm.Context(pairs=[(keys[0], instant(10), 1)]),
                        query=fm.Query(pairs=[(keys[0], instant(20), 2)]))


@pytest.mark.parametrize("dtype", [pa.int32(), pa.float32()])
def test_projected_narrow_scalars_widen_losslessly(tmp_path, dtype):
    engine, keys, events = make_case(tmp_path, amount_dtype=dtype)
    with prepare(engine, features={"users": [], "events": ["amount"]}) as loader:
        batch = loader.load(query=fm.Query(entities=[keys[0]], at=instant(30)))
    table = batch.tables("predict")["related_tables"]["events"]
    assert table["amount"].type == (pa.int64() if pa.types.is_integer(dtype) else pa.float64())
    source = {e["id"]: e["amount"] for e in events}
    assert table["amount"].to_pylist() == [source[key] for key in table["id"].to_pylist()]


def test_utcoffset_none_tzinfo_and_negative_ns_floor_parity():
    from datetime import tzinfo

    from kumo.fm._snapshot import _tick_to_datetime
    from kumo.fm._types import (
        coerce_anchor_timestamp,
        coerce_anchor_timestamp_ns,
        coerce_anchor_timestamps_arrow,
        coerce_anchor_timestamps_ns_arrow,
        timestamp,
    )

    class _NoOffsetTZ(tzinfo):
        def utcoffset(self, dt):
            return None

        def tzname(self, dt):
            return None

        def dst(self, dt):
            return None

    ambiguous = datetime(2025, 1, 1, 12, 0, 0, tzinfo=_NoOffsetTZ())
    with pytest.raises(ValueError, match="UTC offset"):
        timestamp(ambiguous)
    assert coerce_anchor_timestamp(ambiguous) == datetime(2025, 1, 1, 12, 0, 0, tzinfo=UTC)
    assert coerce_anchor_timestamp_ns(ambiguous) == coerce_anchor_timestamp_ns(
        datetime(2025, 1, 1, 12, 0, 0, tzinfo=UTC)
    )

    # Negative nanosecond scalars MUST floor to microseconds (matching Arrow and _tick_to_datetime).
    for ns_val, expected_us in ((-1, -1), (-999, -1), (-1000, -1), (-1001, -2), (999, 0), (1000, 1)):
        expected_dt = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=expected_us)
        for tz in (None, "UTC", "America/New_York"):
            scalar = pa.scalar(ns_val, type=pa.timestamp("ns", tz=tz))
            arr = pa.array([ns_val], type=pa.timestamp("ns", tz=tz))
            assert coerce_anchor_timestamp(scalar) == expected_dt
            assert coerce_anchor_timestamps_arrow(arr).to_pylist() == [expected_dt]
            assert _tick_to_datetime(ns_val, "nanoseconds") == expected_dt
            assert coerce_anchor_timestamp_ns(scalar) == ns_val
            assert coerce_anchor_timestamps_ns_arrow(arr) == [ns_val]


def test_external_class_membership_rejects_narrowing_and_accepts_large_string(case):
    from kumo.fm._snapshot import (
        _class_keys,
        _external_labels_array,
        _external_labels_from_arrow,
        _validate_external_target,
    )

    # 1. float64 -> float32 rounding (1.0 + 2**-30 rounds to 1.0f32) rejected BEFORE narrowing!
    f32_classes = {0.0: "no", 1.0: "yes"}
    seeds_f32 = [{"instance_id": 1, "label": 1.0 + 2**-30}]
    with pytest.raises(ValueError, match="outside declared classes"):
        _external_labels_array(
            seeds_f32, target="y", dtype=pa.float32(), task="binary_classification", classes=f32_classes
        )
    with pytest.raises(ValueError, match="outside declared classes"):
        _external_labels_from_arrow(
            pa.array([1.0 + 2**-30], type=pa.float64()),
            pa.array([1], type=pa.int64()),
            target="y",
            dtype=pa.float32(),
            task="binary_classification",
            classes=f32_classes,
        )

    # 2. int -> float64 lossy rounding (2**53 + 1 rounds to float(2**53)) rejected BEFORE narrowing!
    big_classes = {0.0: "no", float(2**53): "yes"}
    with pytest.raises(ValueError, match="outside declared classes"):
        _external_labels_array(
            [{"instance_id": 1, "label": 2**53 + 1}],
            target="y",
            dtype=pa.float64(),
            task="binary_classification",
            classes=big_classes,
        )
    with pytest.raises(ValueError, match="outside declared classes"):
        _external_labels_from_arrow(
            pa.array([2**53 + 1], type=pa.int64()),
            pa.array([1], type=pa.int64()),
            target="y",
            dtype=pa.float64(),
            task="binary_classification",
            classes=big_classes,
        )
    # Exact 2**53 is accepted in both Python and Arrow paths.
    assert _external_labels_array(
        [{"instance_id": 1, "label": 2**53}],
        target="y",
        dtype=pa.float64(),
        task="binary_classification",
        classes=big_classes,
    ).to_pylist() == ["yes"]
    assert _external_labels_from_arrow(
        pa.array([2**53], type=pa.int64()),
        pa.array([1], type=pa.int64()),
        target="y",
        dtype=pa.float64(),
        task="binary_classification",
        classes=big_classes,
    ).to_pylist() == ["yes"]

    # 3. pa.large_string() accepted alongside pa.string() in _class_keys and _validate_external_target.
    str_classes = {"neg": "no", "pos": "yes"}
    assert _class_keys(pa.large_string(), str_classes) == (["neg", "pos"], ["no", "yes"])

    class _LargeStrSpec:
        class dtype:
            @staticmethod
            def to_arrow():
                return pa.large_string()

    assert _validate_external_target(_LargeStrSpec(), "binary_classification", str_classes) == pa.large_string()
    assert _external_labels_array(
        [{"instance_id": 1, "label": "pos"}, {"instance_id": 2, "label": "neg"}],
        target="y",
        dtype=pa.large_string(),
        task="binary_classification",
        classes=str_classes,
    ).to_pylist() == ["yes", "no"]
    assert _external_labels_from_arrow(
        pa.array(["pos", "neg"], type=pa.large_string()),
        pa.array([1, 2], type=pa.int64()),
        target="y",
        dtype=pa.large_string(),
        task="binary_classification",
        classes=str_classes,
    ).to_pylist() == ["yes", "no"]


def test_mutable_class_names_frozen_at_prepare(case):
    class _MutableLabel:
        def __init__(self, text):
            self.text = text

        def __str__(self):
            return self.text

    engine, keys, _ = case
    neg, pos = _MutableLabel("no"), _MutableLabel("yes")
    classes = {False: neg, True: pos}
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
        classes=classes,
        features={"users": [], "events": ["at", "amount"]},
    ) as loader:
        neg.text = "mutated_no"
        pos.text = "mutated_yes"
        classes[False] = "replaced"
        batch = loader.load(
            context=fm.Context(
                pairs=[(keys[0], instant(10), 1), (keys[1], instant(10), 2)],
                labels=[False, True],
            ),
            query=fm.Query(pairs=[(keys[0], instant(30), 3)]),
        )
    assert batch.metadata["task"]["target"]["classes"] == ["no", "yes"]
    assert batch.tables("context")["instance_table"]["__fm_target"].to_pylist() == ["no", "yes"]
