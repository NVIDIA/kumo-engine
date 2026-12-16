# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise task-owned projections with empty histories, ties and nulls."""

import json
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kumo.pytorch import api
from tests.test_model_history_limits import history_data as history_data
from tests.test_preview import _equal


@pytest.mark.parametrize("missing", ["emit", "skip_event"])
def test_task_directory_and_rematerialization(history_data, tmp_path, missing):
    schema, dataset, _, _ = history_data
    rows = api.Rows(("orders",), api.TimeWindow("at", stop=0))
    sample = api.SampleSpec(
        api.EntitySpec("users"),
        entity_values={
            "count": api.Aggregate(rows, "count", "id"),
            # Both use the same column but have distinct final token IDs.
            "first": api.Field("id"),
            "second": api.Field("id"),
        },
        events={
            "history": api.EventSpec(
                rows,
                {"kind": api.Field("kind"), "amount": api.Field("amount")},
                order="descending",
                limit=3,
            )
        },
    )

    def fields(*uses, policy="emit"):
        return api.Fields(
            tuple(api.Encode(k, c, id_space="ids") for k, c in uses),
            row=api.Tokens(missing=policy),
        )

    batch = api.BatchSpec(
        {
            "profile": api.Input(
                api.EntitySource(),
                fields(
                    ("first", api.Vocabulary()),
                    ("second", api.Vocabulary()),
                    ("count", api.Vocabulary()),
                ),
                api.Padded(),
            ),
            "history": api.Input(
                api.EventSource(("history",)),
                fields(
                    ("kind", api.Text(vocabulary_size=64)),
                    ("amount", api.Buckets(bins=2)),
                    policy=missing,
                ),
                api.Nested(fields=api.Packed(), events=api.Padded()),
            ),
        },
        id_spaces={
            "ids": api.IdSpace(specials={"pad": "pad", "unknown": "unknown", "missing": "missing"})
        },
    )
    path = tmp_path / "anchors.parquet"
    pq.write_table(pa.table({"id": [1, 2, 1, 3], "cutoff": [2, 5, 5, 2]}), path)
    anchors = api.AnchorTable(api.Parquet(str(path)), "id", "cutoff")
    with api.prepare(
        api.DataLoaderSpec(schema, sample, batch),
        dataset,
        api.DiskGraphEngine(num_threads=2, num_shards=2),
    ) as plan:
        with pytest.raises(TypeError, match="bool"):
            plan.materialize(anchors, task_index="yes")
        with pytest.raises(ValueError, match="AnchorTable"):
            plan.materialize([], task_index=True)
        with plan.materialize(anchors) as baseline:
            assert baseline.task_index_info is None
            with plan.materialize(anchors, task_index=True) as fitted:
                view = Path(fitted.task_index_info["index_path"])
                assert not fitted.task_index_info["reused"]
                build_id = fitted.task_index_info["build_id"]
                task_dir = Path(fitted._anchors._temporary.name)
                paths = plan._require_open()._paths
                assert task_dir.parent == paths.task_dir("probe").parent
                assert view == task_dir / "encoded"
                assert not (paths.cache_dir / "task_indexes").exists()
                assert not (view / "fitted.json").exists()
                manifest = fitted._anchors._manifest
                assert manifest["graph"]["index_path"] == str(view)
                extension = task_dir / "anchors"
                assert manifest["stages"]["stage_0"]["index_path"] == str(extension)
                metadata = json.loads((extension / "index_metadata.json").read_text())
                assert metadata["parent_index_build_id"] == build_id
                nodes = json.loads((view / "index_metadata.json").read_text())["node_types"]
                assert {n["name"]: n["max_id"] + 1 for n in nodes} == {"orders": 8, "users": 3}
                _compare(baseline, fitted)
                with pytest.raises(ValueError, match="model-format"):
                    list(fitted.batches(output_format="inspectable"))
                with pytest.raises(ValueError, match="AnchorTable"):
                    list(fitted.request_batches([]))
                with pytest.raises(ValueError, match="AnchorTable"):
                    fitted.preview([api.SampleRequest(2, 1, 5)])
            # Releasing this task must leave the original sampler usable.
            assert not task_dir.exists()
            assert len(list(baseline.batches(batch_size=2, output_format="model"))) == 2
            # Same graph, new anchors and cutoff. Row 70 was outside all original histories.
            other = tmp_path / "new.parquet"
            pq.write_table(pa.table({"id": [1, 2], "cutoff": [7, 2]}), other)
            changed = api.AnchorTable(api.Parquet(str(other)), "id", "cutoff")
            state = baseline.fitted_state
            with (
                plan.materialize(changed, fitted=state) as expected,
                plan.materialize(changed, fitted=state, task_index=True) as rebuilt,
            ):
                assert rebuilt.task_index_info["build_id"] != build_id
                assert Path(rebuilt.task_index_info["index_path"]) != view
                _compare(expected, rebuilt)


@pytest.fixture
def token_task(history_data, tmp_path):
    schema, dataset, _, _ = history_data
    rows = api.Rows(("orders",), api.TimeWindow("at", stop=0))
    sample = api.SampleSpec(
        api.EntitySpec("users"),
        events={
            "history": api.EventSpec(
                rows,
                {k: api.Field(k) for k in ("id", "amount", "kind")},
            )
        },
    )
    batch = api.BatchSpec(
        inputs={
            "history": api.Input(
                api.EventSource(("history",)),
                api.Fields(
                    (
                        api.Encode("amount", api.Buckets(bins=2), id_space="ids"),
                        api.Encode("kind", api.Vocabulary(), id_space="ids"),
                    ),
                    row=api.Tokens(),
                ),
                api.Nested(fields=api.Packed(), events=api.Padded()),
            ),
        },
        id_spaces={"ids": api.IdSpace(specials={k: k for k in ("pad", "unknown", "missing")})},
    )
    path = tmp_path / "anchors.parquet"
    pq.write_table(pa.table({"id": [1, 2, 3], "cutoff": [5, 5, 3]}), path)
    anchors = api.AnchorTable(api.Parquet(str(path)), "id", "cutoff")
    return api.DataLoaderSpec(schema, sample, batch), dataset, anchors


@pytest.mark.parametrize(
    ("token_key", "raw_key"),
    [("entity/count", None), ("count", "entity/count"), ("entity/count", "count")],
)
def test_qualified_entity_consumer(token_task, token_key, raw_key):
    spec, dataset, anchors = token_task
    sample = replace(
        spec.sample,
        entity_values={"count": api.Aggregate(spec.sample.events["history"].rows, "count", "id")},
    )
    inputs = dict(spec.batch.inputs)
    inputs["tokens"] = api.Input(
        api.EntitySource(),
        api.Fields((api.Encode(token_key, api.Vocabulary(), id_space="ids"),), row=api.Tokens()),
        api.Padded(),
    )
    if raw_key:
        inputs["raw"] = api.Input(
            api.EntitySource(), api.Fields((api.Encode(raw_key, api.Raw()),)), api.Separate()
        )
    spec = replace(spec, sample=sample, batch=replace(spec.batch, inputs=inputs))
    with (
        api.prepare(spec, dataset, api.DiskGraphEngine(num_threads=2)) as plan,
        plan.materialize(anchors) as ordinary,
        plan.materialize(anchors, task_index=True) as fitted,
    ):
        _compare(ordinary, fitted)


@pytest.mark.parametrize("unit", ["s", "ms"])
def test_fitted_anchor_timestamp_uses_payload_ticks(token_task, unit):
    spec, dataset, anchors = token_task
    stamp = api.Constant(5000, api.DType("timestamp", unit=unit, timezone="UTC"))
    sample = replace(spec.sample, entity_values={"stamp": stamp})
    tokens = api.Input(
        api.EntitySource(),
        api.Fields((api.Encode("stamp", api.Vocabulary(), id_space="ids"),), row=api.Tokens()),
        api.Padded(),
    )
    batch = replace(spec.batch, inputs={**spec.batch.inputs, "stamp": tokens})
    spec = replace(spec, sample=sample, batch=batch)
    with (
        api.prepare(spec, dataset, api.DiskGraphEngine(num_threads=2)) as plan,
        plan.materialize(anchors) as ordinary,
        plan.materialize(anchors, task_index=True) as fitted,
    ):
        _compare(ordinary, fitted)


@pytest.mark.parametrize("label", ["raw", "threshold", "no_eligible_columns"])
def test_aligned_target_reads_raw_alias(token_task, label):
    spec, dataset, anchors = token_task
    event = spec.sample.events["history"]
    event = replace(event, fields={**event.fields, "alias": api.Field("amount")})
    sample = replace(spec.sample, events={"history": event})
    other = "kind" if label == "no_eligible_columns" else "id"
    columns = api.Input(
        api.EventSource(("history",)),
        api.Fields((api.Encode(other, api.Vocabulary()),)),
        api.Padded(),
    )
    if label == "threshold":
        threshold = api.ThresholdEventLabel(
            "high", "alias", api.DType("string"), api.Vocabulary(), threshold=25
        )
        target = api.AlignedEventTarget("other", (), derived=(threshold,))
    else:
        target = api.AlignedEventTarget("other", (api.Encode("alias", api.Raw()),))
    batch = replace(
        spec.batch, inputs={**spec.batch.inputs, "other": columns}, targets={"label": target}
    )
    with (
        api.prepare(
            replace(spec, sample=sample, batch=batch), dataset, api.DiskGraphEngine(num_threads=2)
        ) as plan,
        plan.materialize(anchors) as ordinary,
    ):
        if label == "no_eligible_columns":
            with pytest.raises(ValueError, match="directly encodable"):
                plan.materialize(anchors, task_index=True)
        else:
            with plan.materialize(anchors, task_index=True) as fitted:
                _compare(ordinary, fitted)


def test_projected_empty_shards_and_mixed_case_tables(token_task):
    spec, dataset, anchors = token_task
    tables = {t.name: t for t in spec.schema.tables}
    schema = api.DataSchema(
        (replace(tables["users"], name="Users"), tables["orders"]),
        (api.RelationSpec("orders", "Users", "id", "orders", "owner"),),
    )
    sample = replace(spec.sample, entity=api.EntitySpec("Users"))
    dataset = api.Dataset({"Users": dataset.tables["users"], "orders": dataset.tables["orders"]})
    # More shards than users guarantees an empty shard.
    engine = api.DiskGraphEngine(num_threads=2, num_shards=5)
    with (
        api.prepare(replace(spec, schema=schema, sample=sample), dataset, engine) as plan,
        plan.materialize(anchors) as ordinary,
    ):
        with plan.materialize(anchors, fitted=ordinary.fitted_state, task_index=True) as first:
            with plan.materialize(anchors, fitted=ordinary.fitted_state, task_index=True) as task:
                other = Path(task.task_index_info["index_path"])
                assert other != Path(first.task_index_info["index_path"])
                _compare(ordinary, task)
                with pytest.raises(ValueError, match="AnchorTable"):
                    task.preview([api.SampleRequest(2, 1, 5)])
            assert not other.exists()
            _compare(ordinary, first)


def test_failed_projection_removes_task_directory(token_task, monkeypatch):
    from diskgraph.task_index import TaskIndexSpec

    spec, dataset, anchors = token_task
    with api.prepare(spec, dataset, api.DiskGraphEngine(num_threads=2)) as plan:
        task_root = plan._require_open()._paths.task_dir("probe").parent

        def interrupt(self, base, destination, sampler):
            destination.mkdir()
            raise RuntimeError("interrupted projection")

        monkeypatch.setattr(TaskIndexSpec, "materialize", interrupt)
        with pytest.raises(RuntimeError, match="interrupted projection"):
            plan.materialize(anchors, task_index=True)
        assert not list(task_root.iterdir())


def test_failed_anchor_ingest_cleans_private_graph(token_task, monkeypatch):
    import diskgraph

    spec, dataset, anchors = token_task
    ingest = diskgraph.ingest
    with api.prepare(spec, dataset, api.DiskGraphEngine(num_threads=2)) as plan:
        base = Path(plan.engine.index)
        attempted = []

        def fail_on_projection(config, destination, **options):
            parent = Path(options["parent_index_path"])
            if parent != base:
                attempted.append(parent)
                assert (parent / "index_metadata.json").is_file()
                assert parent.parent == Path(destination).parent
                raise RuntimeError("interrupted anchor ingest")
            return ingest(config, destination, **options)

        monkeypatch.setattr(diskgraph, "ingest", fail_on_projection)
        with pytest.raises(RuntimeError, match="interrupted anchor ingest"):
            plan.materialize(anchors, task_index=True)
        assert len(attempted) == 1
        assert not attempted[0].parent.exists()
        assert (base / "index_metadata.json").is_file()
        with plan.materialize(anchors) as ordinary:
            assert len(list(ordinary.batches(output_format="model", batch_size=2))) == 2


def _compare(baseline, fitted):
    assert (
        baseline.manifest["fitted_state_fingerprint"] == fitted.manifest["fitted_state_fingerprint"]
    )
    options = dict(batch_size=2, output_format="model", shuffle=True, seed=42)
    for a, b in zip(baseline.batches(**options), fitted.batches(**options), strict=True):
        _equal(a.inputs, b.inputs)
        _equal(a.targets, b.targets)
        _equal(a.metadata, b.metadata)


def test_fitted_text_slice_preserves_empty_missing_and_piece_offsets():
    from kumo.pytorch.assembly import _encoded_column, _tag_fitted
    from kumo.pytorch.encoding import OutputBinding, fit_encoder
    from kumo.pytorch.engines.fitted_columns import store

    binding = OutputBinding(
        fit_encoder(
            "description", api.Text(vocabulary_size=64), api.DType("string"), ["red shirt", "shirt"]
        )
    )
    raw = pa.array(["outside slice", "", None, "red shirt"])
    stored = store(binding, raw).slice(1)
    _equal(
        _encoded_column(binding, _tag_fitted(stored), model=True),
        binding.encode_arrow(raw.slice(1)),
    )


def test_masked_history_across_limits_and_vocabulary_changes(history_data, tmp_path):
    schema, dataset, _, _ = history_data
    engine = api.DiskGraphEngine(num_threads=2)
    path = tmp_path / "anchors.parquet"
    pq.write_table(pa.table({"id": [1, 2, 1, 3], "cutoff": [2, 5, 5, 2]}), path)
    anchors = api.AnchorTable(api.Parquet(str(path)), "id", "cutoff")
    sample = api.SampleSpec(
        api.EntitySpec("users"),
        events={
            "orders": api.EventSpec(
                api.Rows(("orders",), api.TimeWindow("at", stop=0)),
                {"kind": api.Field("kind")},
            )
        },
    )
    roles = {name: name for name in ("pad", "mask", "unknown", "missing", "event")}
    for limit, known in ((1, "old"), (4, "old"), (4, "middle")):
        vocab = api.Vocabulary(values=((known, 2),))
        batch = api.BatchSpec(
            inputs={
                "history": api.Input(
                    api.EventSource(("orders",), max_events=limit, keep="last"),
                    api.Fields((api.Encode("kind", vocab, id_space="ids"),), row=api.Tokens()),
                    api.Nested(fields=api.Packed(), events=api.Padded()),
                ),
            },
            id_spaces={"ids": api.IdSpace(specials=roles)},
            targets={
                "masked": api.MaskedValuesTarget(
                    input="history",
                    token_probability=0.5,
                    event_probability=0.1,
                    key_probability=0.0,
                )
            },
        )
        with (
            api.prepare(api.DataLoaderSpec(schema, sample, batch), dataset, engine) as plan,
            plan.materialize(anchors) as ordinary,
            plan.materialize(anchors, task_index=True) as fitted,
        ):
            _compare(ordinary, fitted)
