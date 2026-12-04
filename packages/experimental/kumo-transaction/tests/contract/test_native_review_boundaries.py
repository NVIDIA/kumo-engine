# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Review regressions at native loader validation and resource boundaries."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch import nn

from tfm.contracts.errors import SchemaError, UnsupportedCombinationError
from tfm.contracts.graph import GraphAnchor
from tfm.data.native_batches import NativeBatches
from tfm.data.native_source import NativeSourceFiles, _clocks, _key, source_key_values
from tfm.data.relational import RelationalAnchor
from tfm.data.relational_batches import anchor_chunks
from tfm.training.selection import validation_loss


def test_split_batch_count_matches_separate_partial_tails():
    class Task:
        def count(self, split):
            assert isinstance(split, str)
            return 5

    batches = NativeBatches(Task(), lambda b: b, split=("a", "b", "c"), batch_size=4, seed=0)
    assert batches.samples == batches.owned_samples == 15
    assert len(batches) == 6
    rank = batches.for_rank(1, 2)
    assert rank.owned_samples == 6 and rank.samples == 9 and len(rank) == 3


def test_unstarted_iterator_can_close_and_restart():
    class Task:
        def count(self, split):
            return 0

        def batches(self, **kwargs):
            return iter(())

    with NativeBatches(Task(), lambda b: b, batch_size=1, seed=0) as batches:
        first = iter(batches)
        first.close()
        assert list(batches) == []


def test_cross_thread_close_rejected_before_losing_iterator():
    class Task:
        def count(self, split):
            return 1

        def batches(self, **kwargs):
            return iter((1,))

    with NativeBatches(Task(), lambda b: b, batch_size=1, seed=0) as batches:
        active = iter(batches)
        with ThreadPoolExecutor(1) as worker:
            with pytest.raises(RuntimeError, match="consumer thread"):
                worker.submit(batches.close).result()
        assert batches._active is active.source and not batches._closed
        assert list(active) == [1]


@pytest.mark.parametrize("during", ["acquire", "close"])
def test_validation_restores_training_on_iterator_failure(during):
    class Failing:
        def __iter__(self):
            if during == "acquire":
                raise RuntimeError("acquire")
            return self

        def __next__(self):
            raise StopIteration

        def close(self):
            raise RuntimeError("close")

    model = nn.Linear(1, 1).train()
    with pytest.raises(RuntimeError, match=during):
        validation_loss(model, Failing(), torch.device("cpu"))
    assert model.training


@pytest.mark.parametrize("fraction", [1, 999, 1000, 1_000_000, 999_999_999])
def test_nanosecond_clocks_fail_with_explicit_loader_error(fraction):
    block = pa.record_batch(
        [pa.array([1_704_067_200_000_000_000 + fraction], type=pa.timestamp("ns", tz="UTC"))],
        names=["at"],
    )
    with pytest.raises(UnsupportedCombinationError, match="whole-second.*python"):
        _clocks(block, "at", "events.at")


def test_whole_second_ns_clocks_remain_exact():
    value = 1_704_067_200_000_000_000
    block = pa.record_batch([pa.array([value], type=pa.timestamp("ns", tz="UTC"))], names=["at"])
    assert _clocks(block, "at", "events.at").to_pylist() == [value // 1000]


def test_submicrosecond_source_keys_never_decode_to_another_root():
    value = pa.scalar(1, type=pa.timestamp("ns", tz="UTC")).as_py()
    with pytest.raises(SchemaError, match="sub-microsecond"):
        _key((value,), "roots.key")
    with pytest.raises(SchemaError, match="Sub-microsecond"):
        source_key_values('[{"__tfm_datetime__":"2024-01-01T00:00:00.000000001+00:00"}]')


def test_graph_chunks_distinguish_dst_fold_instants():
    zone = ZoneInfo("America/New_York")
    earlier = datetime(2024, 11, 3, 1, 30, tzinfo=zone, fold=0)
    later = earlier.replace(fold=1)
    a = RelationalAnchor(GraphAnchor("a", "root", earlier), "train", label_cutoff=earlier)
    b = RelationalAnchor(GraphAnchor("b", "root", later), "train", label_cutoff=later)
    assert len(list(anchor_chunks([a, b], 8, True))) == 2
    assert len(list(anchor_chunks([a, b], 8, False))) == 2


def test_source_symlink_retarget_cannot_change_feature_pass(tmp_path):
    from test_native_source_bulk import source_files

    source = source_files(tmp_path)
    original = source.files["events"]
    alternate = tmp_path / "alternate.parquet"
    rows = pq.read_table(original)
    pq.write_table(
        rows.set_column(rows.schema.get_field_index("amount"), "amount", pa.array([99.0] * 4)),
        alternate,
    )
    link = tmp_path / "current.parquet"
    link.symlink_to(original)
    source = replace(source, files={**source.files, "events": link})

    class Swapped(NativeSourceFiles):
        def _write_sources(self):
            link.unlink()
            link.symlink_to(alternate)
            try:
                return super()._write_sources()
            finally:
                link.unlink()
                link.symlink_to(original)

    with Swapped(source, tmp_path / "normalized") as normalized:
        output = pq.read_table(normalized.source.files["events"])
        assert output["amount"][0].as_py() == 2.0


def test_engine_identity_changes_with_installed_source_even_at_same_version(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tfm.extras import kumo

    source = tmp_path / "hetero.py"
    source.write_text("def aggregate(x): return x.sum()\n")
    monkeypatch.setattr(kumo, "version", lambda name: "0.1.0.dev1")
    monkeypatch.setattr(
        kumo, "find_spec", lambda name: SimpleNamespace(submodule_search_locations=[str(tmp_path)])
    )
    kumo.engine_version.cache_clear()
    try:
        before = kumo.engine_version()
        source.write_text("def aggregate(x): return x.mean()\n")
        kumo.engine_version.cache_clear()
        after = kumo.engine_version()
        assert before != after
        assert before.startswith("kumo-core:0.1.0.dev1:sha256:")
    finally:
        kumo.engine_version.cache_clear()


def test_label_scratch_table_is_reusable_and_cleaned_after_failure(tmp_path):
    from test_native_source_bulk import source_files

    from tfm.config import RelationalTaskConfig
    from tfm.data.native_anchors import task_anchors

    with NativeSourceFiles(source_files(tmp_path), tmp_path / "normalized") as source:
        task = RelationalTaskConfig(
            root="roots",
            history_paths={"events": ("owns",)},
            cutoffs={"predict": "2024-01-02T00:00:00Z"},
        )
        for name in ("first", "second"):
            task_anchors(source, task, tmp_path / f"{name}.parquet")
        with pytest.raises(SchemaError, match="requires"):
            task_anchors(source, task.model_copy(update={"cutoffs": {}}), tmp_path / "bad.parquet")
        task_anchors(source, task, tmp_path / "retry.parquet")
        assert (
            source.connection.execute(
                "SELECT name FROM sqlite_temp_master WHERE name='task_labels'"
            ).fetchall()
            == []
        )


def test_registry_constructor_closes_connection_on_schema_failure(tmp_path, monkeypatch):
    import sqlite3

    from test_native_source_bulk import source_files

    from tfm.data import native_source

    class Broken(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql.startswith("CREATE TABLE identities"):
                raise OSError("registry full")
            return super().execute(sql, *args)

    db = sqlite3.connect(":memory:", factory=Broken)
    monkeypatch.setattr(native_source.sqlite3, "connect", lambda *args: db)
    with pytest.raises(OSError, match="registry full"):
        NativeSourceFiles(source_files(tmp_path), tmp_path / "normalized")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        db.execute("SELECT 1")


def test_prediction_history_rejects_different_cutoff_and_window(tmp_path):
    from test_relational_inputs import day, six_hop_declaration

    from tfm.data.relational import RelationalSource
    from tfm.data.relational_batches import RelationalBatches
    from tfm.features.tokenizers.key_value_time import KeyValueTimeTokenizer

    dataset, original_task = six_hop_declaration()
    task = original_task.model_copy(
        update={"cutoffs": {"predict": day(30).isoformat()}, "labels": None}
    )
    source = RelationalSource(dataset, task)
    with RelationalBatches(source) as inputs:
        tokenizer = KeyValueTimeTokenizer()
        tokenizer.fit(inputs.histories("predict"))
        (batch,) = inputs.batches(
            "predict", mode="sequence", tokenizer=tokenizer, batch_size=8, require_labels=False
        )
        for changed in (
            replace(batch.anchors[0], cutoff=day(29)),
            replace(batch.anchors[0], observation_start=day(1)),
        ):
            with pytest.raises(ValueError, match="anchors/cutoffs"):
                replace(batch, anchors=(changed, *batch.anchors[1:]))


def test_pragmatiq_rejects_null_owner_and_unknown_source_before_conversion(tmp_path):
    from tfm.config import load_recipe_config
    from tfm.data.adapters.native_transactions import pragmatiq_tables

    root = tmp_path / "book"
    root.mkdir()
    config = load_recipe_config("recipes/blueprint_v2/config.smoke.yaml").data.model_copy(
        update={"path": str(root), "load_labels": False}
    )

    def write(owner, source):
        pq.write_table(
            pa.table(
                {
                    "user_id": pa.array([owner, "None"], type=pa.string()),
                    "source": [source, "transaction"],
                    "ts": [datetime(2024, 1, 1, tzinfo=UTC)] * 2,
                    "fields": pa.array(
                        [[("amount", "1")], [("amount", "2")]],
                        type=pa.map_(pa.string(), pa.string()),
                    ),
                }
            ),
            root / "events.parquet",
        )

    write(None, "transaction")
    with pytest.raises(SchemaError, match="owner.*null"):
        pragmatiq_tables(config, seed=0, fixture_dir=tmp_path / "null")
    write("owner", "transacton")
    with pytest.raises(SchemaError, match="Unknown.*source"):
        pragmatiq_tables(config, seed=0, fixture_dir=tmp_path / "unknown")
    write("owner", "transaction")
    tables = pragmatiq_tables(config, seed=0, fixture_dir=tmp_path / "valid")
    assert "None" in pq.read_table(tables.files["users"])["id"].to_pylist()


def test_pragmatiq_custom_amount_is_not_also_text(tmp_path):
    from tfm.config import load_recipe_config
    from tfm.data.adapters.native_transactions import pragmatiq_tables

    root = tmp_path / "book"
    root.mkdir()
    pq.write_table(
        pa.table(
            {
                "user_id": ["owner"],
                "source": ["transaction"],
                "ts": [datetime(2024, 1, 1, tzinfo=UTC)],
                "fields": pa.array(
                    [[("description", "2.5")]], type=pa.map_(pa.string(), pa.string())
                ),
            }
        ),
        root / "events.parquet",
    )
    config = load_recipe_config("recipes/blueprint_v2/config.smoke.yaml").data.model_copy(
        update={"path": str(root), "load_labels": False, "amount_field": "description"}
    )
    source = pragmatiq_tables(config, seed=0, fixture_dir=tmp_path / "source")
    events = next(t for t in source.tables if t.name == "events")
    assert "description" in events.numeric and "description" not in events.text


def test_pragmal_preset_remains_python_for_distributed_finetuning():
    from tfm.config import load_recipe_config

    config = load_recipe_config("recipes/pragma_like/config.pragma_l.yaml")
    assert config.data.loader == "python"


def test_profile_shortcut_rejects_late_relationship_clock(tmp_path):
    from test_native_source_bulk import source_files

    from tfm.data.native_projection import history_projection

    with NativeSourceFiles(source_files(tmp_path), tmp_path / "normalized") as source:
        source.connection.execute("UPDATE links SET available_us=available_us+1000000")
        with pytest.raises(UnsupportedCombinationError, match="ownership was learned after"):
            history_projection(
                source,
                root="roots",
                paths={"__profile_facts": ("owns",)},
                directory=tmp_path / "projection",
            )


def test_flat_projection_user_fallback_and_dropped_source_warning(tmp_path):
    from tfm.config import load_recipe_config
    from tfm.data.adapters.native_transactions import _ScalarBook
    from tfm.data.native_financial import financial_source

    config = load_recipe_config("recipes/blueprint_v2/config.smoke.yaml")
    with _ScalarBook(tmp_path / "book", "amount") as book:
        for name, source, values in [
            ("zero", "transaction", {"user": 0.0}),
            ("missing", "transaction", {}),
            ("app", "app", {}),
        ]:
            book.event(
                "A", name, 1704067200000000, source, {"amount": 2.0, **values}, {}, {}, None, None
            )
        source = book.tables(config.data)
    with pytest.warns(UserWarning, match="app.*1"):
        projected, _ = financial_source(source, ("CUST",), tmp_path / "financial")
    rows = pq.read_table(projected.files["events"]).to_pylist()
    assert {row["id"]: row["flat_CUST"] for row in rows} == {"zero": "CUST_0", "missing": "CUST_65"}


def test_csv_state_type_does_not_depend_on_first_arrow_block(tmp_path):
    import csv

    from tfm.config import load_recipe_config
    from tfm.data.adapters.native_transactions import tabformer_tables
    from tfm.data.adapters.tabformer import write_tabformer_fixture

    root = write_tabformer_fixture(tmp_path / "book", n_users=2, events_per_user=2)
    rows = pq.read_table(root / "temporal_split/train.parquet").to_pylist()
    for path in (root / "temporal_split").glob("*.parquet"):
        path.unlink()
    row = {**rows[0], "Merchant State": "", "Unused": "x" * 1500}
    with (root / "raw/card_transaction.v1.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerows([row] * 1000)
        writer.writerow({**row, "Merchant State": "CA"})
    config = load_recipe_config("recipes/blueprint_v1/config.smoke.yaml").data.model_copy(
        update={
            "adapter": "tabformer",
            "path": str(root),
            "load_labels": False,
            "split_protocol": "temporal",
        }
    )
    source = tabformer_tables(config, seed=0, fixture_dir=tmp_path / "source")
    events = next(table for table in source.tables if table.name == "events")
    states = pq.read_table(source.files["events"])[events.categorical["merchant_state"]].to_pylist()
    assert len(states) == 1001 and states[:1000] == ["XX"] * 1000 and states[-1] == "CA"


def test_label_free_sequence_cap_accepts_ties(tmp_path):
    from tfm.config import load_recipe_config
    from tfm.data.adapters.native_transactions import _ScalarBook
    from tfm.data.native_transaction_anchors import sequence_anchors

    config = load_recipe_config("recipes/blueprint_v2/config.smoke.yaml")
    config.data.split_protocol = "precomputed"
    config.data.load_labels = False
    config.data.sequence_length = 1
    with _ScalarBook(tmp_path / "book", "amount") as book:
        for name, part, at in [
            ("a", "train", 0),
            ("b", "train", 0),
            ("c", "validation", 1),
            ("d", "test", 2),
        ]:
            book.event(
                "one",
                name,
                1704067200000000 + at * 1000000,
                "transaction",
                {"amount": 1},
                {},
                {},
                None,
                None,
                partition=part,
            )
        source = book.tables(config.data)
    with NativeSourceFiles(source, tmp_path / "normalized") as normalized:
        output = sequence_anchors(normalized, config, tmp_path / "anchors.parquet")
        assert {row["split"] for row in pq.read_table(output).to_pylist()} == {
            "train",
            "validation",
            "test",
        }


def test_heldout_labels_cannot_cover_unlabeled_training_partition(tmp_path):
    from tfm.config import load_recipe_config
    from tfm.data.adapters.native_transactions import _ScalarBook
    from tfm.data.native_transaction_anchors import sequence_anchors

    config = load_recipe_config("recipes/blueprint_v2/config.smoke.yaml")
    config.data.split_protocol = "precomputed"
    config.data.load_labels = True
    instant = 1704067200000000
    with _ScalarBook(tmp_path / "book", "amount") as book:
        book.event(
            "one", "app", instant, "app", {"amount": 1}, {}, {}, None, None, partition="train"
        )
        book.event(
            "one",
            "heldout",
            instant,
            "transaction",
            {"amount": 1},
            {},
            {},
            1.0,
            instant,
            partition="validation",
        )
        book.event(
            "one",
            "later-app",
            instant + 1000000,
            "app",
            {"amount": 1},
            {},
            {},
            None,
            None,
            partition="validation",
        )
        book.event(
            "one",
            "test",
            instant + 2000000,
            "transaction",
            {"amount": 1},
            {},
            {},
            0.0,
            instant + 2000000,
            partition="test",
        )
        source = book.tables(config.data)
    with NativeSourceFiles(source, tmp_path / "normalized") as normalized:
        with pytest.raises(SchemaError, match="coverage"):
            sequence_anchors(normalized, config, tmp_path / "anchors.parquet")


def test_forecast_selection_is_bounded_before_accumulating_cutoffs(sample_events, monkeypatch):
    from datetime import timedelta
    from types import SimpleNamespace

    from tfm.data import native_history

    events = [event for event in sample_events if event.entity_id == sample_events[0].entity_id]
    rows = [
        SimpleNamespace(
            entity_id=events[0].entity_id,
            timestamp=max(event.event_timestamp for event in events) + timedelta(days=i),
        )
        for i in range(256)
    ]

    class Source:
        def __init__(self, events):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def bind(self, requests, splits):
            assert len(requests) == len(rows)
            return self

        def batches(self, **kwargs):
            for start in range(0, len(rows), 128):
                yield range(start, min(start + 128, len(rows)))

        def decode(self, batch):
            return {i: tuple(events) for i in batch}

    monkeypatch.setattr(native_history, "NativeHistories", Source)
    monkeypatch.setattr(
        native_history,
        "_histories",
        lambda *_: pytest.fail("Cannot accumulate uncapped histories for all cutoffs"),
    )
    selected = native_history.build_sequences_at_label_cutoffs(
        events, rows, max_events=3, loader="kumo_pytorch"
    )
    assert [row for _, row in selected] == rows
    assert all(len(sequence.events) == 3 for sequence, _ in selected)


def test_empty_parquet_row_groups_do_not_break_clock_origin(tmp_path):
    from tfm.data.native_index import _clock_anchor

    path = tmp_path / "rows.parquet"
    values = pa.table(
        {"at": pa.array([datetime(2024, 1, 1, tzinfo=UTC)], type=pa.timestamp("us", tz="UTC"))}
    )
    with pq.ParquetWriter(path, values.schema) as writer:
        writer.write_table(values.slice(0, 0))
        writer.write_table(values)
    assert _clock_anchor({"name": "events", "source": {"paths": [str(path)]}}, "at") == 1704067200


def test_flat_budget_requires_bos_and_eos():
    from tfm.data.native_tensors import NativeTensorAdapter

    with pytest.raises(ValueError, match="positive per-event"):
        NativeTensorAdapter(None, root="root", mode="flat", depth=1, max_tokens=1)


def test_repeated_relational_path_merges_convergent_states():
    from tfm.config import RelationalTaskConfig
    from tfm.contracts.relational import RelationalDataset, RelationalForeignKey, RelationalTable
    from tfm.data.relational import RelationalSource, key_token

    count = 100
    dataset = RelationalDataset(
        (
            RelationalTable("roots", ("id",), immutable=True),
            RelationalTable("accounts", ("id",), immutable=True),
            RelationalTable("events", ("id",), event_time="at", available_at="at"),
        ),
        (
            RelationalForeignKey("owns", "roots", "accounts", ("owner",)),
            RelationalForeignKey("returns", "roots", "accounts", ("owner",)),
            RelationalForeignKey("activity", "accounts", "events", ("account",)),
        ),
        {
            "roots": ({"id": "root"},),
            "accounts": tuple({"id": i, "owner": "root"} for i in range(count)),
            "events": tuple(
                {"id": i, "account": i, "at": datetime(2024, 1, 1, tzinfo=UTC)}
                for i in range(count)
            ),
        },
    )
    task = RelationalTaskConfig(
        root="roots",
        history_paths={"loop": ("owns", "returns", "owns", "activity")},
        cutoffs={"predict": "2024-01-02T00:00:00Z"},
    )
    source = RelationalSource(dataset, task)
    states = source._candidates(
        key_token(("root",)), source.paths["loop"], datetime(2024, 1, 2, tzinfo=UTC)
    )
    assert len(states) == count


def test_custom_source_loader_cache_is_rejected_during_config_validation(monkeypatch):
    from pydantic import ValidationError

    from tfm.config import RecipeConfig, load_recipe_config
    from tfm.data import loaders

    raw = load_recipe_config("recipes/blueprint_v2/config.smoke.yaml").model_dump(mode="json")
    monkeypatch.setattr(loaders, "_LOADERS", loaders.Registry("loader"))
    loaders.register_loader(
        "review_custom", loaders.SourceLoader(lambda *args: None, {"name": "review_custom"})
    )
    raw["data"].update(loader="review_custom", token_cache="unused.kvt")
    with pytest.raises(ValidationError, match="Custom source loaders do not support token caches"):
        RecipeConfig.model_validate(raw)


def test_ns_key_check_precedes_python_conversion():
    from tfm.data._native_keys import key_columns

    block = pa.record_batch([pa.array([1], type=pa.timestamp("ns", tz="UTC"))], names=["id"])
    with pytest.raises(SchemaError, match="sub-microsecond"):
        key_columns(
            block,
            ("id",),
            "roots.key",
            lambda *_: pytest.fail("Arrow must reject before Python scalar conversion"),
        )
