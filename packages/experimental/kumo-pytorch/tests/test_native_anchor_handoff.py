# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native anchor identity/partition and real model-facing GNN parity."""

from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from kumo.pytorch import api
from kumo.pytorch.engines.native_anchors import NativeAnchors

diskgraph = pytest.importorskip("diskgraph", reason="requires the optional native DiskGraph engine")


@pytest.fixture
def native_task(tmp_path, request):
    schema = api.DataSchema(
        tables=(
            api.TableSpec("users", "id", {"id": api.DType("string")}, time_column=api.NON_TEMPORAL),
            api.TableSpec(
                "events",
                "id",
                {
                    "id": api.DType("int64"),
                    "user": api.DType("string"),
                    "time": api.DType("timestamp", unit="s", timezone="UTC"),
                    "amount": api.DType("float64"),
                },
                time_column="time",
            ),
        ),
        relations=(api.RelationSpec("activity", "users", "id", "events", "user"),),
    )
    users = tmp_path / "users.parquet"
    events = tmp_path / "events.parquet"
    pq.write_table(pa.table({"id": ["u1", "u2", "u3"]}), users)
    pq.write_table(
        pa.table(
            {
                "id": list(range(9)),
                "user": [f"u{i // 3 + 1}" for i in range(9)],
                "time": pa.array([10, 20, 30] * 3, type=pa.timestamp("s", tz="UTC")),
                "amount": [float(i) for i in range(9)],
            }
        ),
        events,
    )
    sample = api.SampleSpec(
        entity=api.EntitySpec("users", entity_type="user"),
        neighborhoods={
            "graph": api.NeighborhoodSpec(
                (api.GraphLayer((api.GraphSample("activity", 2, strategy="recent"),)),)
            )
        },
        targets={"label": api.ExternalTarget(dtype=api.DType("float64"))},
    )
    contract = api.DataLoaderSpec(
        schema,
        sample,
        api.BatchSpec(
            inputs={
                "graph": api.Input(
                    api.NeighborhoodSource("graph"),
                    api.Graph(
                        node_fields={
                            "events": api.Fields((api.Encode("amount", api.Raw()),)),
                            **(
                                {"users": api.Fields((api.Encode("id", api.Raw()),))}
                                if getattr(request, "param", None) == "raw-string"
                                else {}
                            ),
                        }
                    ),
                    None,
                )
            },
            targets={"label": api.LabelTarget("label", api.Raw())},
            batching=api.Batching(max_samples=2),
        ),
    )
    rows = pa.table(
        {
            "sid": ["a", "b", "c", "d", "e", "f", "g"],
            "entity": ["u1", "u1", "u2", "u2", "u3", "u1", "u2"],
            "cutoff": [25] * 7,
            "label": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            "split": ["train", "train", "valid", "train", None, "train", "valid"],
            # These have always been legal AnchorTable metadata; RowPack does not
            # support list/struct scalars, so their exact Arrow values must survive.
            "details": [{"parts": [i, i + 1], "note": None} for i in range(7)],
        }
    )
    anchors_path = tmp_path / "anchors.parquet"
    pq.write_table(rows, anchors_path)
    table = api.AnchorTable(
        api.Parquet(str(anchors_path)),
        "entity",
        "cutoff",
        sample_id="sid",
        split="split",
        targets={"label": "label"},
        metadata=("details",),
    )
    dataset = api.Dataset(
        tables={"users": api.Parquet(str(users)), "events": api.Parquet(str(events))}
    )
    with api.prepare(contract, dataset, api.DiskGraphEngine(num_threads=1)) as plan:
        with plan.materialize(table, fit_split="train") as task:
            yield plan, task, table


def test_native_task_payload_coverage_shuffle_and_bounds(native_task):
    plan, task, table = native_task
    anchors = task._anchors
    assert isinstance(anchors, NativeAnchors)
    assert not hasattr(anchors, "_columns")  # no second full anchor column store
    assert anchors.count() == 7
    assert anchors.splits() == ("train", "valid")
    assert anchors.count(frozenset({None, "valid"})) == 3
    with pytest.raises(ValueError, match="no anchors"):
        anchors.count(frozenset({"missing"}))
    requests = anchors.fetch(api.ALL_ANCHORS, [6, 0, 6])
    assert [request.sample_id for request in requests] == ["e", "a", "e"]
    assert requests[0].metadata["details"] == {"parts": [4, 5], "note": None}
    assert requests[1].entity_id == "u1" and requests[1].targets[0].value == 1.0
    with pytest.raises(IndexError):
        anchors.fetch(api.ALL_ANCHORS, [7])
    kwargs = dict(seed=3, epoch=0, shuffle=True, world_size=3)
    orders = [list(anchors.order(api.ALL_ANCHORS, rank=rank, **kwargs)) for rank in range(3)]
    assert sorted(value for order in orders for value in order) == list(range(7))
    assert orders == [
        list(anchors.order(api.ALL_ANCHORS, rank=rank, **kwargs)) for rank in range(3)
    ]


@pytest.mark.parametrize(
    "selection,expected",
    [
        (api.ALL_ANCHORS, list("abcdefg")),
        (frozenset({"train", "valid"}), list("abcdfg")),
        (frozenset({"valid", None}), list("ceg")),
    ],
)
def test_unshuffled_mixed_splits_preserve_source_order(native_task, selection, expected):
    _, task, _ = native_task
    anchors = task._anchors
    kwargs = dict(seed=0, epoch=0, shuffle=False)
    assert [row.sample_id for row in anchors.fitting_requests(selection)] == expected
    for rank in range(3):
        order = list(anchors.order(selection, rank=rank, world_size=3, **kwargs))
        assert [row.sample_id for row in anchors.fetch(selection, order)] == expected[rank::3]
        actual = list(task.batches(split=selection, rank=rank, world_size=3, output_format="model"))
        # Production refit preserves complete native stage batches; unlike
        # inspection/fitting order it does not globally mix split rows.
        groups = [
            [sid for sid in "abdf" if sid in expected],
            [sid for sid in "cg" if sid in expected],
            [sid for sid in "e" if sid in expected],
        ]
        assert list(_by_sample(actual)) == [sid for group in groups for sid in group[rank::3]]


def _by_sample(batches):
    result = {}
    for batch in batches:
        for i, (sid, padding) in enumerate(
            zip(batch.metadata["sample_ids"], batch.metadata["is_padding"].tolist(), strict=True)
        ):
            if not padding:
                result[sid] = batch.targets["label"]["values"][i].item()
    return result


def test_gnn_handoff_reuses_sampling_and_projected_features(native_task, monkeypatch):
    plan, task, table = native_task
    source = task._assembler._source
    expected = list(
        task.request_batches(
            task._anchors.fetch(frozenset({"train"}), range(4)), output_format="model"
        )
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("GNN hot path repeated sampling or feature fetching")

    original = source._sampler

    class Guard:
        def __getattr__(self, name):
            return unexpected if name in {"sample", "fetch_features"} else getattr(original, name)

    monkeypatch.setattr(source, "_sampler", Guard())

    def no_requests(*args, **kwargs):
        raise AssertionError("native batch was converted back into requests")

    monkeypatch.setattr(task._anchors, "_requests", no_requests)
    monkeypatch.setattr(source, "build_model_ordered", no_requests)
    actual = list(task.batches(split="train", output_format="model"))
    assert _by_sample(actual) == {"a": 1.0, "b": 2.0, "d": 4.0, "f": 6.0}
    for old, new in zip(expected, actual, strict=True):
        assert old.metadata["sample_ids"] == new.metadata["sample_ids"]
        for table in old.inputs["graph"]["nodes"]:
            a, b = old.inputs["graph"]["nodes"][table], new.inputs["graph"]["nodes"][table]
            if isinstance(a["ids"], torch.Tensor):
                assert torch.equal(a["ids"], b["ids"])
            else:
                assert a["ids"] == b["ids"]
            assert torch.equal(a["batch"], b["batch"])
            for name, field in a["features"].items():
                for key, values in field.items():
                    assert torch.equal(values, b["features"][name][key])
        assert torch.equal(
            old.inputs["graph"]["edges"]["activity"]["index"],
            new.inputs["graph"]["edges"]["activity"]["index"],
        )


@pytest.mark.parametrize("world_size", [1, 3, 10])
def test_native_batch_padding_partial_drop_last_and_resume(native_task, world_size):
    _, task, _ = native_task
    batches = [
        list(
            task.batches(
                rank=rank,
                world_size=world_size,
                seed=7,
                epoch=2,
                shuffle=True,
                output_format="model",
            )
        )
        for rank in range(world_size)
    ]
    assert sorted(sid for rank in batches for sid in _by_sample(rank)) == list("abcdefg")
    assert {sum(len(batch.metadata["sample_ids"]) for batch in rank) for rank in batches} == {
        sum(-(-count // world_size) for count in (4, 2, 1))
    }
    first = task.batches(output_format="model")
    next(first)
    saved = first.state_dict()
    restored = task.batches(output_format="model")
    restored.load_state_dict(saved)
    assert [batch.metadata["sample_ids"] for batch in restored] == [
        batch.metadata["sample_ids"] for batch in first
    ]
    dropped = list(task.batches(drop_last=True, output_format="model"))
    assert sum(len(batch.metadata["sample_ids"]) for batch in dropped) == 6


@pytest.mark.parametrize("world_size", [2, 3, 10])
def test_native_single_split_padding_keeps_columnar_batch_path(
    native_task, monkeypatch, world_size
):
    from tests.test_preview import _equal

    plan, original, table = native_task
    task = plan.materialize(replace(table, split=None), fitted=original.fitted_state)
    requests = task._anchors.fetch(api.ALL_ANCHORS, range(7))
    expected = [
        list(
            task.request_batches(requests, rank=rank, world_size=world_size, output_format="model")
        )
        for rank in range(world_size)
    ]

    def unexpected(*args, **kwargs):
        raise AssertionError("uneven shard fell back to per-anchor requests")

    monkeypatch.setattr(task._anchors, "_requests", unexpected)
    monkeypatch.setattr(task._assembler._source, "build_model_ordered", unexpected)
    for rank in range(world_size):
        actual = list(task.batches(rank=rank, world_size=world_size, output_format="model"))
        assert len(actual) == len(expected[rank])
        for a, b in zip(expected[rank], actual, strict=True):
            _equal(a.inputs, b.inputs)
            _equal(a.targets, b.targets)
            assert torch.equal(a.metadata["is_padding"], b.metadata["is_padding"])
            assert a.metadata["request_metadata"] == b.metadata["request_metadata"]
            # Request batches name padding before splitting; native iteration
            # names it within the final batch. Real identities must match.
            for left, right, padded in zip(
                a.metadata["sample_ids"],
                b.metadata["sample_ids"],
                b.metadata["is_padding"],
                strict=True,
            ):
                if not padded:
                    assert left == right
            assert len(set(b.metadata["sample_ids"])) == len(b.metadata["sample_ids"])
    task.close()


def test_native_default_ids_remain_original_row_ordinals(native_task):
    plan, _, table = native_task
    with plan.materialize(replace(table, sample_id=None), fit_split="train") as task:
        rows = task._anchors.fetch(api.ALL_ANCHORS, range(7))
        assert [row.sample_id for row in rows] == [0, 1, 3, 5, 2, 6, 4]
        path = task._anchors.path
    assert not path.exists()
    assert plan._source._sampler is not None


def test_windows_uses_native_reader_without_symlink_privileges(native_task, monkeypatch):
    from pathlib import Path

    plan, original, table = native_task

    def forbidden(*args, **kwargs):
        pytest.fail("native task construction requires symlink privileges")

    monkeypatch.setattr(Path, "symlink_to", forbidden)
    with plan.materialize(table, fitted=original.fitted_state) as task:
        assert isinstance(task._anchors, NativeAnchors)
        assert [
            sid
            for batch in task.batches(split="train", output_format="model")
            for sid in batch.metadata["sample_ids"]
        ] == ["a", "b", "d", "f"]


@pytest.mark.parametrize("selection", [api.ALL_ANCHORS, frozenset({"train", "valid"})])
def test_cross_split_shuffle_keeps_complete_native_stage_batches(
    native_task, selection, monkeypatch
):
    _, task, table = native_task

    def forbidden(*args, **kwargs):
        raise AssertionError("refit reentered Python anchor requests")

    monkeypatch.setattr(task._anchors, "_requests", forbidden)
    rows = pq.read_table(table.source.path)
    splits = dict(zip(rows["sid"].to_pylist(), rows["split"].to_pylist(), strict=True))
    expected = set("abcdefg" if selection is api.ALL_ANCHORS else "abcdfg")
    orders = []
    for epoch in (0, 1, 0):
        batches = list(
            task.batches(split=selection, epoch=epoch, seed=19, shuffle=True, output_format="model")
        )
        ids = [sid for batch in batches for sid in batch.metadata["sample_ids"]]
        assert set(ids) == expected and len(ids) == len(expected)
        assert all(
            len({splits[sid] for sid in batch.metadata["sample_ids"]}) == 1 for batch in batches
        )
        orders.append(ids)
    assert orders[0] == orders[2]


def test_empty_native_anchors_and_cleanup(native_task, tmp_path):
    plan, task, table = native_task
    data = pq.read_table(table.source.path)
    empty = tmp_path / "empty.parquet"
    pq.write_table(data.slice(0, 0), empty)
    with plan.materialize(
        replace(table, source=api.Parquet(str(empty))), fitted=task.fitted_state
    ) as empty_task:
        assert isinstance(empty_task._anchors, NativeAnchors)
        assert empty_task.count() == 0
        assert list(empty_task.batches(output_format="model")) == []
    assert plan._source._sampler is not None


@pytest.mark.parametrize("lifetime", ["del", "cycle", "plan-close"])
def test_unclosed_native_tasks_release_readers_and_owned_files(native_task, monkeypatch, lifetime):
    import gc
    import weakref
    from pathlib import Path

    plan, previous, table = native_task
    source = plan._require_open()
    base = Path(source._index_path)
    before = {p.relative_to(base): p.read_bytes() for p in base.rglob("*") if p.is_file()}
    cache = source._paths.cache_dir / "retained"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("keep")
    task = plan.materialize(table, fitted=previous.fitted_state)
    anchors = task._anchors
    extension, scratch = Path(anchors._temporary.name), anchors.path
    reference = weakref.ref(task)
    cleanup = anchors._temporary.cleanup
    cleaned = []

    def cleanup_after_reader_release():
        assert anchors._runtime is None
        assert anchors._history_engine is None
        assert source._sampler_context is None
        cleaned.append(True)
        cleanup()

    monkeypatch.setattr(anchors._temporary, "cleanup", cleanup_after_reader_release)
    if lifetime == "plan-close":
        close_source = source.close

        def close_source_after_tasks():
            assert not extension.exists()
            assert not scratch.exists()
            close_source()

        monkeypatch.setattr(source, "close", close_source_after_tasks)
        # Keep both Tasks alive: plan.close must release their resources itself.
        plan.close()
        plan.close()
        task.close()
        assert reference() is task
    else:
        if lifetime == "cycle":
            task.cycle = task
        del task
        gc.collect()
        assert reference() is None
        # Cleanup detached its finalizer; another close remains harmless.
        anchors.close()
        assert plan._source is source
    assert cleaned == [True]
    assert not extension.exists()
    assert not scratch.exists()
    assert cache.read_text() == "keep"
    assert {p.relative_to(base): p.read_bytes() for p in base.rglob("*") if p.is_file()} == before


def test_unclosed_native_task_is_cleaned_at_interpreter_exit(native_task, tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    plan, _, table = native_task
    source = plan._require_open()
    contract = tmp_path / "exit-contract.json"
    contract.write_text(plan.contract.to_json())
    result = tmp_path / "exit-task.json"
    script = """
import json, sys
from pathlib import Path
from types import SimpleNamespace
import kumo.settings
from kumo.pytorch import api
root, base, contract, anchors, result = sys.argv[1:]
kumo.settings.configure(scratch_dir=root)
engine = api.DiskGraphEngine.from_snapshot(SimpleNamespace(index_path=base, id="exit-test"))
plan = api.prepare(contract=api.DataLoaderSpec.from_json(Path(contract).read_text()), engine=engine)
table = api.AnchorTable(api.Parquet(anchors), "entity", "cutoff", sample_id="sid", split="split",
                        targets={"label": "label"}, metadata=("details",))
task = plan.materialize(table, fit_split="train")
Path(result).write_text(json.dumps([task._anchors._temporary.name, str(task._anchors.path)]))
# Keep plan and task live until normal interpreter shutdown; never close either.
"""
    subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(source._paths.root),
            source._index_path,
            str(contract),
            table.source.path,
            str(result),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert all(not Path(path).exists() for path in json.loads(result.read_text()))
    assert Path(source._index_path).is_dir()


@pytest.mark.parametrize(
    "column,value,match,error",
    [
        ("entity", "missing", "unknown graph entity", ValueError),
        ("entity", None, "null primary key", diskgraph.DiskgraphDataError),
        ("cutoff", None, "cannot be NULL", ValueError),
    ],
)
def test_invalid_native_anchors_do_not_drop_rows(
    native_task, tmp_path, column, value, match, error
):
    plan, task, table = native_task
    data = pq.read_table(table.source.path)
    altered = pa.array([value] + data[column].to_pylist()[1:], type=data[column].type)
    data = data.set_column(data.schema.get_field_index(column), column, altered)
    invalid = tmp_path / "invalid.parquet"
    pq.write_table(data, invalid)
    before = set(tmp_path.glob(".anchors-*"))
    with pytest.raises(error, match=match):
        plan.materialize(replace(table, source=api.Parquet(str(invalid))), fitted=task.fitted_state)
    assert set(tmp_path.glob(".anchors-*")) == before


@pytest.mark.parametrize("layout", [api.Packed(), api.Padded()])
def test_sequence_native_anchors_reuse_ids_and_existing_temporal_loader(
    native_task, layout, monkeypatch
):
    from tests.test_preview import _equal

    original, _, table = native_task
    history = api.Rows(path=("activity",), time=api.TimeWindow("time", None, 0))
    sample = api.SampleSpec(
        entity=original.contract.sample.entity,
        entity_values={"count": api.Aggregate(history, "count", dtype=api.DType("int64"))},
        events={"history": api.EventSpec(history, {"amount": api.Field("amount")})},
        targets=original.contract.sample.targets,
    )
    contract = replace(
        original.contract,
        sample=sample,
        batch=api.BatchSpec(
            inputs={
                "history": api.Input(
                    api.EventSource(("history",)),
                    api.Fields((api.Encode("amount", api.Raw()),)),
                    layout,
                ),
                "entity": api.Input(
                    api.EntitySource(),
                    api.Fields((api.Encode("count", api.Raw()),)),
                    api.Separate(),
                ),
            },
            targets={"label": api.LabelTarget("label", api.Raw())},
            batching=api.Batching(max_samples=2),
        ),
    )
    with api.prepare(contract, original.dataset, original.engine) as plan:
        with plan.materialize(table, fit_split="train") as task:
            assert isinstance(task._anchors, NativeAnchors)
            requests = task._anchors.fetch(frozenset({"train"}), range(4))
            expected = list(task.request_batches(requests, output_format="model"))
            source = task._assembler._source
            sampler = source._sampler

            class Guard:
                def __getattr__(self, name):
                    if name == "lookup_node_ids":
                        raise AssertionError("sequence batch repeated native anchor ID lookup")
                    return getattr(sampler, name)

            monkeypatch.setattr(source, "_sampler", Guard())
            actual = list(task.batches(split="train", output_format="model"))
            for old, new in zip(expected, actual, strict=True):
                _equal(old.inputs, new.inputs)
                _equal(old.targets, new.targets)
                assert old.metadata["sample_ids"] == new.metadata["sample_ids"]
                assert old.metadata["request_metadata"] == new.metadata["request_metadata"]


@pytest.mark.parametrize("layout", [api.Packed(), api.Padded()])
@pytest.mark.parametrize("order,keep", [("ascending", "first"), ("descending", "last")])
@pytest.mark.parametrize("rank,world_size", [(0, 1), (1, 3), (9, 10)])
def test_native_sequence_iterator_retrieves_and_merges_without_python_requests(
    native_task, monkeypatch, layout, order, keep, rank, world_size
):
    from tests.test_preview import _equal

    original, _, table = native_task
    history = api.Rows(path=("activity",), time=api.TimeWindow("time", None, 0))
    sample = api.SampleSpec(
        entity=original.contract.sample.entity,
        events={
            name: api.EventSpec(history, {"amount": api.Field("amount")})
            for name in ("transactions", "visits")
        },
        targets=original.contract.sample.targets,
    )
    contract = replace(
        original.contract,
        sample=sample,
        batch=api.BatchSpec(
            inputs={
                "history": api.Input(
                    api.EventSource(
                        ("transactions", "visits"), max_events=3, order=order, keep=keep
                    ),
                    api.Fields((api.Encode("amount", api.Raw()),)),
                    layout,
                )
            },
            targets={"label": api.LabelTarget("label", api.Raw())},
            batching=api.Batching(max_samples=2),
        ),
    )
    with api.prepare(contract, original.dataset, original.engine) as plan:
        with plan.materialize(table, fit_split="train") as task:
            requests = task._anchors.fetch(frozenset({"train"}), range(4))
            expected = list(
                task.request_batches(
                    requests, rank=rank, world_size=world_size, output_format="model"
                )
            )
            source = task._assembler._source

            def unexpected(*args, **kwargs):
                raise AssertionError("history iteration crossed a per-request Python path")

            sampler = source._sampler

            class Guard:
                def __getattr__(self, name):
                    if name in {"query_temporal", "lookup_node_ids", "sample", "fetch_features"}:
                        return unexpected
                    return getattr(sampler, name)

            monkeypatch.setattr(source, "_sampler", Guard())
            monkeypatch.setattr(source, "build_model_ordered", unexpected)
            monkeypatch.setattr(source, "merge_event_streams", unexpected)
            monkeypatch.setattr(task._anchors, "_requests", unexpected)
            actual = list(
                task.batches(split="train", rank=rank, world_size=world_size, output_format="model")
            )
            assert len(actual) == len(expected)
            for a, b in zip(expected, actual, strict=True):
                _equal(a.inputs, b.inputs)
                _equal(a.targets, b.targets)
                assert a.metadata["sample_ids"] == b.metadata["sample_ids"]
                assert a.metadata["request_metadata"] == b.metadata["request_metadata"]


@pytest.mark.parametrize("native_task", ["raw-string"], indirect=True)
def test_native_model_keeps_existing_contract_validation(native_task, monkeypatch):
    _, task, _ = native_task

    def no_read(*args, **kwargs):
        pytest.fail("an invalid tensor contract must be rejected before native reading")

    monkeypatch.setattr(task._anchors, "_iter", no_read)
    with pytest.raises(ValueError, match="Raw string requires inspectable output"):
        list(task.batches(split="train", output_format="model"))


def _base_index_mappings(index):
    """Count file mappings rather than comparing RSS of shared file pages."""
    import sys
    from collections import Counter
    from pathlib import Path

    if sys.platform != "linux":
        pytest.skip("/proc mapping accounting requires Linux")
    prefix = str(Path(index).resolve() / "nodes") + "/"
    counts = Counter()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[5].startswith(prefix):
            counts[tuple(parts[2:5])] += 1  # offset, device, inode
    assert counts, "expected mapped base-index files"
    return counts


def test_native_anchor_history_share_one_combined_reader(native_task):
    plan, task, _ = native_task
    from pathlib import Path

    source = plan._source
    assert task._anchors._history_engine is source._sampler
    assert any(
        name.startswith(Path(task._anchors._temporary.name).name + "/")
        for name in source._node_types
    )
    assert set(_base_index_mappings(source._index_path).values()) == {1}
    for epoch in range(2):
        list(task.batches(split="train", epoch=epoch, output_format="model"))
    assert set(_base_index_mappings(source._index_path).values()) == {1}


def test_replacing_closed_anchor_task_releases_old_reader(native_task):
    plan, task, table = native_task
    fitted = task.fitted_state
    task.close()
    with plan.materialize(table, fitted=fitted) as restored:
        assert restored._anchors._history_engine is plan._source._sampler
        assert set(_base_index_mappings(plan._source._index_path).values()) == {1}
        assert sum(len(b.metadata["sample_ids"]) for b in restored.batches(split="train")) == 4


def test_three_named_neighborhoods_share_native_anchor_schedule(native_task, monkeypatch):
    plan, task, table = native_task
    sample = replace(
        plan.contract.sample,
        neighborhoods={
            name: api.NeighborhoodSpec((api.GraphLayer((api.GraphSample("activity", fanout),)),))
            for name, fanout in (("small", 1), ("medium", 2), ("large", 3))
        },
    )
    original = plan.contract.batch.inputs["graph"]
    inputs = {
        name: replace(original, source=api.NeighborhoodSource(name))
        for name in sample.neighborhoods
    }
    # Two model inputs referencing the same named neighborhood reuse its graph.
    inputs["small_copy"] = inputs["small"]
    contract = replace(
        plan.contract, sample=sample, batch=replace(plan.contract.batch, inputs=inputs)
    )
    with api.prepare(contract, plan.dataset, plan.engine) as prepared:
        with prepared.materialize(table, fit_split="train") as native:

            def forbidden(*args, **kwargs):
                raise AssertionError("multi-neighborhood iteration used request-based sampling")

            monkeypatch.setattr(native._anchors, "_requests", forbidden)
            monkeypatch.setattr(native._assembler._source, "_sample_graph_events", forbidden)
            batches = list(native.batches(split="train", output_format="model"))
            assert _by_sample(batches) == {"a": 1.0, "b": 2.0, "d": 4.0, "f": 6.0}
            for batch in batches:
                assert len(batch.inputs["small"]["nodes"]["events"]["ids"]) == batch.batch_size
                assert len(batch.inputs["medium"]["nodes"]["events"]["ids"]) == 2 * batch.batch_size
                assert torch.equal(
                    batch.inputs["small"]["edges"]["activity"]["index"],
                    batch.inputs["small_copy"]["edges"]["activity"]["index"],
                )
                for name in inputs:
                    values = batch.inputs[name]["nodes"]["events"]["features"]["amount"]["values"]
                    assert torch.isfinite(values).all()


def test_native_extension_uses_managed_task_directory_without_symlinks(native_task, monkeypatch):
    from pathlib import Path

    plan, previous, table = native_task

    def forbidden(*args, **kwargs):
        raise AssertionError("native task constructed a symlink graph view")

    monkeypatch.setattr(Path, "symlink_to", forbidden)
    with plan.materialize(table, fitted=previous.fitted_state) as task:
        extension = Path(task._anchors._temporary.name)
        assert extension.parent == plan._require_open()._paths.task_dir("probe").parent
        assert (extension / "index_metadata.json").is_file()
        assert not any(path.is_symlink() for path in extension.iterdir())
        assert _by_sample(task.batches(split="train", output_format="model")) == {
            "a": 1.0,
            "b": 2.0,
            "d": 4.0,
            "f": 6.0,
        }
    assert not extension.exists()


@pytest.mark.parametrize("boundary", ["ingest", "runtime"])
@pytest.mark.parametrize("field", ["graph", "stage"])
def test_manifest_placement_is_checked_before_native_calls(
    native_task, monkeypatch, boundary, field
):
    import kumo.pytorch.engines.native_anchors as module

    plan, previous, table = native_task
    source = plan._require_open()
    verify = module.verify_task_manifest
    ingest = source._diskgraph.ingest
    manifests = []
    ingested = []

    def corrupt(manifest):
        entry = manifest["graph"] if field == "graph" else next(iter(manifest["stages"].values()))
        entry["index_path"] = str(source._paths.root.parent / "outside")

    def check(manifest, **options):
        manifests.append(manifest)
        if boundary == "ingest":
            corrupt(manifest)
        verify(manifest, **options)

    def ingest_then_corrupt(*args, **kwargs):
        ingested.append(True)
        result = ingest(*args, **kwargs)
        # Simulate a manifest changed between the pre-ingest check and handoff.
        corrupt(manifests[-1])
        return result

    def forbidden_runtime(*args, **kwargs):
        pytest.fail("invalid manifest reached the native runtime")

    monkeypatch.setattr(module, "verify_task_manifest", check)
    monkeypatch.setattr(source._diskgraph, "ingest", ingest_then_corrupt)
    monkeypatch.setattr(source._diskgraph, "RuntimeIndex", forbidden_runtime)
    with pytest.raises(ValueError, match="index_path"):
        plan.materialize(table, fitted=previous.fitted_state)
    assert len(ingested) == (0 if boundary == "ingest" else 1)
    assert len(manifests) == (1 if boundary == "ingest" else 2)


def test_snapshot_manifest_preserves_producer_layout_after_reconfiguration(native_task):
    import shutil
    from pathlib import Path
    from types import SimpleNamespace

    import kumo.settings

    plan, _, table = native_task
    source = plan._require_open()
    base = source._paths.root / "producer-snapshots" / "graph-version"
    shutil.copytree(source._index_path, base)
    engine = api.DiskGraphEngine.from_snapshot(
        SimpleNamespace(index_path=base, id="graph@version"), num_threads=1
    )
    new_root = source._paths.root / "reconfigured"
    kumo.settings.configure(scratch_dir=new_root)
    with api.prepare(contract=plan.contract, engine=engine) as bound:
        with bound.materialize(table, fit_split="train") as task:
            manifest = task._anchors._manifest
            assert Path(manifest["graph"]["index_path"]) == base
            assert {Path(stage["index_path"]) for stage in manifest["stages"].values()} == {
                engine._paths.task_dir(task._anchors._temporary.task_id)
            }
            assert _by_sample(task.batches(split="train", output_format="model")) == {
                "a": 1.0,
                "b": 2.0,
                "d": 4.0,
                "f": 6.0,
            }
    assert not new_root.exists()


@pytest.mark.parametrize("neighborhood_count", [1, 2])
def test_native_graph_projection_allows_keyless_nonentity_tables(
    native_task, monkeypatch, neighborhood_count
):
    import copy

    plan, _, table = native_task
    sample = replace(
        plan.contract.sample,
        neighborhoods={
            f"n{i}": plan.contract.sample.neighborhoods["graph"] for i in range(neighborhood_count)
        },
    )
    original = plan.contract.batch.inputs["graph"]
    contract = replace(
        plan.contract,
        sample=sample,
        batch=replace(
            plan.contract.batch,
            inputs={
                name: replace(original, source=api.NeighborhoodSource(name))
                for name in sample.neighborhoods
            },
        ),
    )
    with api.prepare(contract, plan.dataset, plan.engine) as prepared:
        with prepared.materialize(table, fit_split="train") as native:
            source = native._assembler._source
            # Emulate main's keyless schema at the adapter boundary. The old
            # branch's TableSpec constructor still requires a PK; native graph
            # topology already carries dense node identity independently of it.
            definition = copy.copy(source._tables["events"])
            object.__setattr__(definition, "primary_key", None)
            monkeypatch.setitem(source._tables, "events", definition)
            actual = list(native.batches(split="train", output_format="model"))
            assert _by_sample(actual) == {"a": 1.0, "b": 2.0, "d": 4.0, "f": 6.0}
            for batch in actual:
                for name in sample.neighborhoods:
                    nodes = batch.inputs[name]["nodes"]["events"]
                    assert nodes["ids"].numel() == 2 * batch.batch_size
                    assert torch.isfinite(nodes["features"]["amount"]["values"]).all()


def _scored_graph_plan(native_task, tmp_path):
    plan, _, _ = native_task
    tables = {table.name: table for table in plan.contract.schema.tables}
    tables["users"] = replace(
        tables["users"], columns={"id": api.DType("string"), "score": api.DType("float64")}
    )
    path = tmp_path / "scored_users.parquet"
    pq.write_table(pa.table({"id": ["u1", "u2", "u3"], "score": [0.5, 1.5, 2.5]}), path)
    entity = api.Input(
        api.EntitySource(), api.Fields((api.Encode("score", api.Raw()),)), api.Separate()
    )
    contract = replace(
        plan.contract,
        schema=replace(plan.contract.schema, tables=tuple(tables.values())),
        sample=replace(plan.contract.sample, entity_values={"score": api.Field("score")}),
        batch=replace(plan.contract.batch, inputs={**plan.contract.batch.inputs, "entity": entity}),
    )
    dataset = api.Dataset(tables={**plan.dataset.tables, "users": api.Parquet(str(path))})
    engine = api.DiskGraphEngine(num_threads=1)
    return api.prepare(contract, dataset, engine)


def test_materialized_entity_fields_skip_projection_and_keep_graph_reuse(
    native_task, tmp_path, monkeypatch
):
    _, _, table = native_task
    with _scored_graph_plan(native_task, tmp_path) as prepared:
        with prepared.materialize(table, fit_split="train") as task:
            native = task._anchors
            projections = []
            iterate = native._iter

            def spy(stage, **kwargs):
                projections.append(kwargs.get("projections"))
                return iterate(stage, **kwargs)

            def resampled(*args, **kwargs):
                raise AssertionError("native graph topology was sampled again")

            sampler = task._assembler._source._sampler

            class Guard:
                def __getattr__(self, name):
                    return resampled if name == "sample" else getattr(sampler, name)

            monkeypatch.setattr(native, "_iter", spy)
            monkeypatch.setattr(task._assembler._source, "_sampler", Guard())
            batches = list(task.batches(split=frozenset({"train", "valid"}), shuffle=True, epoch=1))
            assert sum(batch.batch_size for batch in batches) == 6
            assert projections and all("score" not in p["users"] for p in projections)


def test_native_scalar_anchor_cursor_survives_fitted_reload(native_task, tmp_path, monkeypatch):
    _, _, table = native_task

    def fallback(*args, **kwargs):
        pytest.fail("expected native DiskGraph delivery from Parquet anchors")

    def batches(task):
        assert isinstance(task._anchors, NativeAnchors)
        monkeypatch.setattr(task._anchors, "_requests", fallback)
        monkeypatch.setattr(task._assembler, "batches", fallback)
        return task.batches(split="train", shuffle=False, output_format="model")

    with _scored_graph_plan(native_task, tmp_path) as prepared:
        with prepared.materialize(table, fit_split="train") as task:
            stream = batches(task)
            assert next(stream).metadata["sample_ids"] == ("a", "b")
            cursor = stream.state_dict()
            (last,) = stream
            assert last.metadata["sample_ids"] == ("d", "f")
            assert last.targets["label"]["values"].tolist() == [4.0, 6.0]
            path = tmp_path / "artifact"
            task.to_artifact().save(path)
        fitted = api.Artifact.load(path).fitted_state
        with prepared.materialize(table, fitted=fitted) as reloaded:
            resumed = batches(reloaded)
            resumed.load_state_dict(cursor)
            (restored,) = resumed
            assert restored.metadata["sample_ids"] == last.metadata["sample_ids"]
            torch.testing.assert_close(
                restored.targets["label"]["values"], last.targets["label"]["values"]
            )

        # The same path and binding now give train order d, b, a, f.
        rows = pq.read_table(table.source.path)
        pq.write_table(rows.take([3, 1, 2, 0, 4, 5, 6]), table.source.path)
        with prepared.materialize(table, fitted=fitted) as changed:
            resumed = batches(changed)
            with pytest.raises(ValueError, match="this state was saved for a different task"):
                resumed.load_state_dict(cursor)


def test_native_cursor_rejects_replaced_sample_id_dictionary(native_task):
    plan, original, table = native_task
    rows = pq.read_table(table.source.path)
    ids = rows["sid"].combine_chunks().dictionary_encode()

    def write_ids(dictionary):
        column = pa.DictionaryArray.from_arrays(ids.indices, dictionary)
        pq.write_table(
            rows.set_column(rows.schema.get_field_index("sid"), "sid", column), table.source.path
        )

    def stream(task):
        assert isinstance(task._anchors, NativeAnchors)
        return task.batches(split="train", shuffle=False, output_format="model")

    write_ids(ids.dictionary)
    with plan.materialize(table, fitted=original.fitted_state) as task:
        batches = stream(task)
        assert next(batches).metadata["sample_ids"] == ("a", "b")
        cursor = batches.state_dict()

    with plan.materialize(table, fitted=original.fitted_state) as task:
        batches = stream(task)
        batches.load_state_dict(cursor)
        (restored,) = batches
        assert restored.metadata["sample_ids"] == ("d", "f")
        assert restored.targets["label"]["values"].tolist() == [4.0, 6.0]

    # Keep the index buffers and every other column; swap only the meanings of a and d.
    write_ids(ids.dictionary.take([3, 1, 2, 0, 4, 5, 6]))
    with plan.materialize(table, fitted=original.fitted_state) as task:
        with pytest.raises(ValueError, match="this state was saved for a different task"):
            stream(task).load_state_dict(cursor)


def test_in_memory_columnar_anchors_match_parquet_and_cleanup(native_task):
    from tests.test_inspectable_graph_batches import _equal

    plan, _, table = native_task
    contract = replace(
        plan.contract,
        sample=replace(plan.contract.sample, targets={}),
        batch=replace(plan.contract.batch, targets={}),
    )
    parquet = replace(table, targets={})
    rows = pq.read_table(table.source.path).to_pylist()
    memory = replace(parquet, source=api.InMemoryRows(rows))
    outputs, digests, directories = [], [], []
    with api.prepare(contract, plan.dataset, plan.engine) as graph_plan:
        for anchors in (parquet, memory):
            with graph_plan.materialize(anchors, fit_split="train") as task:
                directories.append(task._anchors.path)
                digests.append(task._anchors.snapshot_digest)
                outputs.append(list(task.batches(output_format="columnar", shuffle=False)))
            assert not directories[-1].exists()
    with api.prepare(contract, plan.dataset, plan.engine) as graph_plan:
        with graph_plan.materialize(memory, fit_split="train") as repeated:
            assert repeated._anchors.snapshot_digest == digests[1]
        changed_rows = [dict(row) for row in rows]
        changed_rows[0]["sid"] = "changed"
        with graph_plan.materialize(
            replace(memory, source=api.InMemoryRows(changed_rows)), fit_split="train"
        ) as changed:
            assert changed._anchors.snapshot_digest != digests[1]
    for expected, actual in zip(outputs[0], outputs[1], strict=True):
        _equal(actual.metadata, expected.metadata)
        left, right = actual.inputs["graph"], expected.inputs["graph"]
        assert left.root_type == right.root_type
        assert left.nodes.keys() == right.nodes.keys()
        assert left.edges.keys() == right.edges.keys()
        for name in left.nodes:
            assert left.nodes[name].ids.equals(right.nodes[name].ids)
            assert left.nodes[name].owners.equals(right.nodes[name].owners)
            assert left.nodes[name].features.equals(right.nodes[name].features)
        for name in left.edges:
            assert left.edges[name].source_type == right.edges[name].source_type
            assert left.edges[name].destination_type == right.edges[name].destination_type
            assert left.edges[name].index.equals(right.edges[name].index)


@pytest.mark.parametrize(
    "rows,match",
    [
        ([], "at least one row"),
        ([{"entity": "u1", "cutoff": 25}], "lacks columns"),
        (
            [{"entity": "u1", "cutoff": 25, "sid": "one"}, {"entity": "u2", "cutoff": 25}],
            "row 1 lacks columns",
        ),
        ([1], "must be a mapping"),
    ],
)
def test_in_memory_anchor_preflight_rejects_invalid_rows_without_allocating(
    native_task, rows, match
):
    plan, active_task, _ = native_task
    task_root = active_task._anchors.path.parent
    before = set(task_root.iterdir())
    invalid = api.AnchorTable(
        api.InMemoryRows(rows), entity_id="entity", as_of_time="cutoff", sample_id="sid"
    )
    issues = api.check(plan.contract, plan.dataset, plan.engine, anchors=invalid)
    assert any(issue.path == "anchors.source.rows" and match in issue.message for issue in issues)
    with pytest.raises(api.ValidationError, match=match):
        plan.materialize(invalid)
    assert set(task_root.iterdir()) == before


def test_in_memory_anchor_support_does_not_allow_in_memory_base_datasets(native_task):
    plan, _, _ = native_task
    dataset = api.Dataset({name: api.InMemoryRows([]) for name in plan.dataset.tables})
    assert any(
        issue.code == "DG-SOURCE-KIND" for issue in api.check(plan.contract, dataset, plan.engine)
    )


def test_in_memory_anchor_candidates_stay_unsupported(native_task):
    plan, _, _ = native_task
    anchors = api.AnchorTable(
        api.InMemoryRows([{"entity": "u1", "cutoff": 25, "candidates": []}]),
        entity_id="entity",
        as_of_time="cutoff",
        candidates={"unknown": api.CandidateColumn("candidates", "entity")},
    )
    assert any(
        issue.code == "DG-CANDIDATE-SETS"
        for issue in api.check(plan.contract, plan.dataset, plan.engine, anchors=anchors)
    )


def test_in_memory_anchor_type_conversion_failure_allocates_no_task(native_task):
    plan, active_task, _ = native_task
    task_root = active_task._anchors.path.parent
    before = set(task_root.iterdir())
    anchors = api.AnchorTable(
        api.InMemoryRows(
            [
                {"entity": "u1", "cutoff": 25, "sid": "one"},
                {"entity": "u2", "cutoff": 25, "sid": ["inconsistent"]},
            ]
        ),
        entity_id="entity",
        as_of_time="cutoff",
        sample_id="sid",
    )
    issues = api.check(plan.contract, plan.dataset, plan.engine, anchors=anchors)
    assert any(
        issue.path == "anchors.source.rows"
        and "consistent Arrow-compatible column types" in issue.message
        for issue in issues
    )
    with pytest.raises(api.ValidationError, match="consistent Arrow-compatible column types"):
        plan.materialize(anchors)
    assert set(task_root.iterdir()) == before


def test_in_memory_anchor_preserves_sub_microsecond_nanoseconds(native_task):
    pd = pytest.importorskip("pandas")
    from kumo.pytorch.engines.native_anchors import _memory_arrow_table

    plan, _, _ = native_task
    ts_utc = pd.Timestamp("2026-01-01T00:00:25.123456789Z")
    ts_utc_2 = pd.Timestamp("2026-01-01T00:00:26.000000007Z")
    ts_naive = pd.Timestamp("2026-01-01 00:00:25.987654321")

    anchors = api.AnchorTable(
        api.InMemoryRows(
            [
                {"entity": "u1", "cutoff": ts_utc, "sid": "s1", "naive_ts": ts_naive},
                {"entity": "u2", "cutoff": ts_utc_2, "sid": "s2", "naive_ts": None},
            ]
        ),
        entity_id="entity",
        as_of_time="cutoff",
        sample_id="sid",
        metadata=("naive_ts",),
    )
    arrow_table = _memory_arrow_table(anchors)
    assert arrow_table.schema.field("cutoff").type == pa.timestamp("ns", tz="UTC")
    assert arrow_table.column("cutoff")[0].value == ts_utc.value
    assert arrow_table.column("cutoff")[1].value == ts_utc_2.value
    assert arrow_table.schema.field("naive_ts").type == pa.timestamp("ns")
    assert arrow_table.column("naive_ts")[0].value == ts_naive.value

    with plan.materialize(anchors, fit_split=None) as task:
        fetched = task._anchors.fetch(api.ALL_ANCHORS, [0, 1])
        assert isinstance(fetched[0].as_of_time, pa.TimestampScalar)
        assert fetched[0].as_of_time.value == ts_utc.value
        assert isinstance(fetched[1].as_of_time, pa.TimestampScalar)
        assert fetched[1].as_of_time.value == ts_utc_2.value


def test_native_fallback_assemble_clears_runtime_batch_across_yield(native_task):
    _, task, _ = native_task
    source = task._assembler._source
    # Inspectable output with non-batchable path (or mixed splits) exercises assemble() directly.
    iterator = task.batches(
        split=frozenset({"train", "valid"}),
        shuffle=False,
        output_format="inspectable",
    )
    first_batch = next(iterator)
    assert first_batch is not None
    assert getattr(source, "_runtime_batch", None) is None
    list(iterator)
    assert getattr(source, "_runtime_batch", None) is None

