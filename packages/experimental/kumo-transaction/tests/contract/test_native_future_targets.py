# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disk-cached future labels match the separate reference oracle, not capped inputs."""

from dataclasses import replace
from datetime import UTC, datetime

import pyarrow.parquet as pq
import pytest
import torch

from tfm.config import load_recipe_config
from tfm.contracts.graph import GraphAnchor, utc_us
from tfm.data.adapters.synthetic_relational import declaration, source_files
from tfm.data.graph import FutureTargetTransform, GraphSampler, future_subgraph_targets
from tfm.data.native_anchors import task_anchors
from tfm.data.native_source import NativeSourceFiles
from tfm.data.native_targets import NativeFutureTargets
from tfm.data.relational import RelationalSource, key_token


def prepared(tmp_path, *, fanout=1):
    config = load_recipe_config("recipes/relational_inputs/config.yaml")
    task = config.data.relational
    assert task is not None
    source = source_files(config.data, seed=config.seed, fixture_dir=tmp_path / "source")
    normalized = NativeSourceFiles(source, tmp_path / "normalized", block_size=2)
    try:
        path = task_anchors(normalized, task, tmp_path / "anchors.parquet")
        normalized.connection.execute(
            "CREATE TABLE anchors (sample_id TEXT PRIMARY KEY,root INTEGER,cutoff INTEGER,split TEXT)"
        )
        anchors = []
        for row in pq.read_table(path).to_pylist():
            code = normalized.code(task.root, (row["id"],))
            normalized.connection.execute(
                "INSERT INTO anchors VALUES (?,?,?,?)",
                (row["sample_id"], code, utc_us(row["cutoff"]) // 1_000_000, row["split"]),
            )
            anchors.append((row["split"], GraphAnchor(row["sample_id"], row["id"], row["cutoff"])))
        normalized.connection.commit()
        cache = NativeFutureTargets(
            normalized,
            root=task.root,
            depth=2,
            fanout=fanout,
            horizon_us=2 * 86400_000_000,
            partition_end_us=utc_us(datetime(2024, 1, 21, tzinfo=UTC)),
            observed_through_us=utc_us(datetime(2024, 1, 31, tzinfo=UTC)),
        )
        cache.prepare()
        return config, normalized, cache, anchors
    except BaseException:
        normalized.close()
        raise


def test_native_future_targets_and_streamed_transform_match_reference(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Future labels must not sample historical model inputs at a future cutoff"
        )

    monkeypatch.setattr(GraphSampler, "sample", forbidden)
    config, normalized, cache, anchors = prepared(tmp_path)
    try:
        assert config.data.relational is not None
        source = RelationalSource(declaration(config.data), config.data.relational)
        sampler = GraphSampler(source.graph(), depth=6, fanout=1)

        train_reference = None
        for split in ("train", "validation"):
            selected = tuple(anchor for name, anchor in anchors if name == split)
            expected = future_subgraph_targets(
                sampler,
                tuple(
                    replace(anchor, entity_id=key_token((anchor.entity_id,))) for anchor in selected
                ),
                config.data.relational.root,
                horizon_us=cache.horizon_us,
                depth=2,
                partition_end_us=cache.partition_us,
            )
            actual = cache.raw(selected)
            assert actual.columns == expected.columns
            torch.testing.assert_close(actual.values, expected.values, rtol=0, atol=0)
            torch.testing.assert_close(actual.valid, expected.valid, rtol=0, atol=0)
            torch.testing.assert_close(actual.available_us, expected.available_us, rtol=0, atol=0)
            if split == "train":
                train_reference = expected
            else:
                assert (
                    max(
                        actual.values[:, i].max()
                        for i, c in enumerate(actual.columns)
                        if c.endswith("/count")
                    )
                    > 1
                )  # terminal rows are not capped to fanout=1
        assert train_reference is not None
        reference = FutureTargetTransform.fit(train_reference)
        fitted = cache.fit()
        assert fitted.selected == reference.selected
        torch.testing.assert_close(fitted.mean, reference.mean, rtol=0, atol=0)
        torch.testing.assert_close(fitted.scale, reference.scale, rtol=0, atol=0)
    finally:
        cache.close()
        normalized.close()


def test_future_cache_owns_tensors_and_binds_root_and_cutoff(tmp_path):
    _, normalized, cache, anchors = prepared(tmp_path)
    try:
        selected = tuple(anchor for split, anchor in anchors if split == "train")
        first = cache.raw(selected)
        expected = first.values.clone()
        first.values.add_(1)
        with pytest.raises(ValueError, match="mutat|changed"):
            first.assert_validated()
        torch.testing.assert_close(cache.raw(selected).values, expected, rtol=0, atol=0)
        with pytest.raises(ValueError, match="exact requested anchor"):
            cache.raw((replace(selected[0], entity_id="different"),))
        with pytest.raises(ValueError, match="exact requested anchor"):
            cache.raw((replace(selected[0], cutoff=datetime(2024, 1, 1, tzinfo=UTC)),))
    finally:
        cache.close()
        normalized.close()


def test_future_cache_reader_count_stays_bounded_across_epoch_threads(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    _, normalized, cache, anchors = prepared(tmp_path)
    try:
        selected = tuple(anchor for split, anchor in anchors if split == "train")
        expected = cache.raw(selected)
        for _ in range(8):
            with ThreadPoolExecutor(max_workers=1) as worker:
                actual = worker.submit(cache.raw, selected).result()
            torch.testing.assert_close(actual.values, expected.values, rtol=0, atol=0)
            assert actual.values.data_ptr() != expected.values.data_ptr()
        assert len(cache._readers) == 1
        cache.close()
        with pytest.raises(ValueError, match="closed"):
            cache.raw(selected)
    finally:
        cache.close()
        normalized.close()


def test_future_reader_escapes_source_directory_uri(tmp_path):
    _, normalized, cache, anchors = prepared(tmp_path / "source ? with#markers")
    try:
        values = cache.raw(tuple(anchor for split, anchor in anchors if split == "train"))
        assert values.values.shape[0] > 0
        assert values.valid.any()
    finally:
        cache.close()
        normalized.close()


@pytest.mark.parametrize("partition_seconds", [24, 30])
@pytest.mark.parametrize("link_seconds", [15, 21])
def test_late_terminal_observation_delays_target_instead_of_erasing_event(
    tmp_path, partition_seconds, link_seconds
):
    from datetime import timedelta

    import pyarrow as pa

    from tfm.contracts.relational import RelationalForeignKey, RelationalTable
    from tfm.contracts.table_source import TableSource

    start = datetime(2024, 1, 1, tzinfo=UTC)
    pq.write_table(pa.table({"id": ["one"]}), tmp_path / "users.parquet")
    pq.write_table(
        pa.table(
            {
                "id": ["late"],
                "owner": ["one"],
                "amount": [4.0],
                "at": [start + timedelta(seconds=15)],
                "known": [start + timedelta(seconds=25)],
            }
        ),
        tmp_path / "events.parquet",
    )
    source = TableSource(
        (
            RelationalTable("users", ("id",), immutable=True),
            RelationalTable(
                "events",
                ("id",),
                numeric={"amount": "amount"},
                event_time="at",
                available_at="known",
            ),
        ),
        (RelationalForeignKey("events", "users", "events", ("owner",)),),
        {n: tmp_path / f"{n}.parquet" for n in ("users", "events")},
    )
    with NativeSourceFiles(source, tmp_path / "normalized") as normalized:
        # Exercise target membership with independent, explicit relationship clocks.
        normalized.connection.execute(
            "UPDATE links SET available_us=?", (utc_us(start) + link_seconds * 1_000_000,)
        )
        normalized.connection.execute(
            "CREATE TABLE anchors (sample_id TEXT,root INTEGER,cutoff INTEGER,split TEXT)"
        )
        normalized.connection.execute(
            "INSERT INTO anchors VALUES (?,?,?,?)", ("one", 0, int(start.timestamp()) + 10, "train")
        )
        cache = NativeFutureTargets(
            normalized,
            root="users",
            depth=1,
            fanout=10,
            horizon_us=10_000_000,
            observed_through_us=utc_us(start) + 30_000_000,
            partition_end_us=utc_us(start) + partition_seconds * 1_000_000,
        )
        try:
            if partition_seconds == 24 and link_seconds == 15:
                with pytest.raises(ValueError, match="declared partition"):
                    cache.prepare(("train",))
            else:
                cache.prepare(("train",))
                target = cache.raw((GraphAnchor("one", "one", start + timedelta(seconds=10)),))
                assert target.values[0, 0] == (1 if link_seconds == 15 else 0)
                assert target.available_us.tolist() == [
                    utc_us(start) + (25 if link_seconds == 15 else 20) * 1_000_000
                ]
        finally:
            cache.close()


@pytest.mark.parametrize("categorical_only", [False, True])
def test_categorical_counts_use_future_windows_and_train_only_vocabularies(
    tmp_path, categorical_only
):
    from datetime import timedelta

    import pyarrow as pa

    from tfm.contracts.relational import RelationalForeignKey, RelationalTable
    from tfm.contracts.table_source import TableSource

    start = datetime(2024, 1, 1, tzinfo=UTC)
    owners = ("train-a", "train-b", "validation", "empty")
    rows = [
        ("train-a", 10, "past"),
        ("train-a", 11, "fuel"),
        ("train-a", 12, "grocery"),
        ("train-a", 20, "grocery"),
        ("train-a", 21, "too-late"),
        ("train-b", 12, "fuel"),
        ("train-b", 13, None),
        ("validation", 16, "fuel"),
        ("validation", 18, "new"),
    ]
    if categorical_only:
        rows = [
            ("train-a", 11, "fuel"),
            ("train-b", 12, "grocery"),
            ("validation", 16, "fuel"),
            ("validation", 18, "new"),
        ]
    codes = {"fuel": 1, "grocery": 2, "new": 3, "past": 4, "too-late": 5}
    pq.write_table(pa.table({"id": list(owners)}), tmp_path / "owners.parquet")
    pq.write_table(
        pa.table(
            {
                "id": list(range(len(rows))),
                "owner": [owner for owner, _, _ in rows],
                "at": [start + timedelta(seconds=second) for _, second, _ in rows],
                "category": [codes.get(value) for _, _, value in rows],
            }
        ),
        tmp_path / "events.parquet",
    )
    source = TableSource(
        (
            RelationalTable("owners", ("id",), immutable=True),
            RelationalTable(
                "events",
                ("id",),
                categorical={"kind": "category"},
                event_time="at",
                available_at="at",
            ),
        ),
        (RelationalForeignKey("events", "owners", "events", ("owner",)),),
        {name: tmp_path / f"{name}.parquet" for name in ("owners", "events")},
    )
    end = utc_us(start) + 20_000_000
    cutoff = start + timedelta(seconds=10)
    anchors = tuple(GraphAnchor(owner, owner, cutoff) for owner in owners)
    with NativeSourceFiles(source, tmp_path / "normalized", block_size=2) as normalized:
        normalized.connection.execute(
            "CREATE TABLE anchors (sample_id TEXT,root INTEGER,cutoff INTEGER,split TEXT)"
        )
        normalized.connection.executemany(
            "INSERT INTO anchors VALUES (?,?,?,?)",
            (
                (
                    owner,
                    normalized.code("owners", (owner,)),
                    int(cutoff.timestamp()),
                    "train" if owner.startswith("train") else "validation",
                )
                for owner in owners
            ),
        )
        with NativeFutureTargets(
            normalized,
            root="owners",
            depth=1,
            fanout=1,
            horizon_us=10_000_000,
            observed_through_us=end,
            partition_end_us=end,
            categorical_kl=True,
        ) as cache:
            cache.prepare()
            transform = cache.fit()
            assert cache.categories is not None
            assert cache.categories.vocabularies[0].categories == ("1", "2")
            normalized_target = cache.normalized(anchors, transform)
            assert normalized_target.categorical_groups == (3,)
            width = normalized_target.numeric_width
            assert width == int(not categorical_only)
            expected = torch.tensor(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.5], [0.0, 0.0, 0.0]]
                if categorical_only
                else [[1 / 3, 2 / 3, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.0, 0.0, 0.0]]
            )
            torch.testing.assert_close(normalized_target.values[:, width:], expected)
            assert normalized_target.valid[:, width:].tolist() == [[True] * 3] * 3 + [[False] * 3]
            lengths = dict(
                normalized.connection.execute(
                    "SELECT sample_id,length(indices_blob) FROM future_category_vectors"
                )
            )
            assert lengths["empty"] == 0 and lengths["validation"] == 16
            assert normalized_target.available_us.tolist() == [end] * len(anchors)


def test_bulk_targets_match_sql_with_native_parent_reductions(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from datetime import timedelta
    from types import SimpleNamespace

    import pyarrow as pa

    from tfm.contracts.errors import SchemaError
    from tfm.contracts.relational import RelationalForeignKey, RelationalTable
    from tfm.contracts.table_source import TableSource
    from tfm.data import native_future_bulk
    from tfm.data.native_spec import with_graph
    from tfm.data.prepared_future_source import PreparedFutureSource
    from tfm.extras.kumo_pytorch import native_api, temporary_engine

    pytest.importorskip("kumo.pytorch.api")
    start = datetime(2024, 1, 1, tzinfo=UTC)

    def times(seconds):
        return [start + timedelta(seconds=s) for s in seconds]

    files = {}
    rows = {
        "owners": {"id": ["a", "b", "c"]},
        "venues": {"id": [0, 1], "at": times([11, 12]), "fee": [7.0, 9.0]},
        "events": {
            "id": [30, 2, 11, 10, 4, 5, 6, 7, 8],
            "owner": ["a", "a", "a", "a", "b", "b", "c", "c", "c"],
            "venue": [0, 0, 1, 1, 0, 1, 0, 0, 1],
            "at": times([10, 20, 20, 20, 17, 17, 13, 19, 21]),
            "amount": [100.0, -2.25, None, 4.0, 8.0, 12.5, None, -5.25, 50.0],
            "kind": ["past", "one", "one", "two", "one", "two", "unseen", "one", "too-late"],
            "flag": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        },
    }
    for name, data in rows.items():
        files[name] = tmp_path / f"{name}.parquet"
        pq.write_table(pa.table(data), files[name])
    source = TableSource(
        (
            RelationalTable("owners", ("id",), immutable=True),
            RelationalTable(
                "venues", ("id",), numeric={"fee": "fee"}, event_time="at", available_at="at"
            ),
            RelationalTable(
                "events",
                ("id",),
                numeric={"amount": "amount", "flag": "flag"},
                categorical={"kind": "kind"},
                event_time="at",
                available_at="at",
            ),
        ),
        (
            RelationalForeignKey("owner", "owners", "events", ("owner",)),
            RelationalForeignKey("venue", "venues", "events", ("venue",)),
        ),
        files,
    )
    cutoff = start + timedelta(seconds=10)
    anchors = tuple(GraphAnchor(owner, owner, cutoff) for owner in rows["owners"]["id"])
    output = {}
    diskgraph_calls = []
    native = native_future_bulk.diskgraph_reductions

    def tracked(*args, **kwargs):
        value = native(*args, **kwargs)
        diskgraph_calls.append(len(value))
        return value

    monkeypatch.setattr(native_future_bulk, "diskgraph_reductions", tracked)
    for mode in ("reference", "cold", "warm", "recovery", "changed-window", "prepared", "retyped"):
        bulk = mode != "reference"
        if mode == "recovery":
            archive = next((tmp_path / "shared-labels").glob("*.sqlite"))
            archive.write_bytes(b"invalid label bank")
        with ExitStack() as stack:
            normalized = stack.enter_context(NativeSourceFiles(source, tmp_path / f"tables-{mode}"))
            db = normalized.connection
            db.execute(
                "CREATE TABLE anchors (sample_id TEXT,root INTEGER,cutoff INTEGER,split TEXT)"
            )
            db.executemany(
                "INSERT INTO anchors VALUES (?,?,?,?)",
                (
                    (a.sample_id, j, int(cutoff.timestamp()), "train" if j < 2 else "validation")
                    for j, a in enumerate(anchors)
                ),
            )
            db.commit()
            snapshot = None
            if bulk:
                api = native_api()
                contract = with_graph(None, normalized.source, root="owners", depth=3, fanout=2)
                dataset = api.Dataset(
                    {
                        t.name: api.Parquet(str(normalized.source.files[t.name]))
                        for t in contract.schema.tables
                    }
                )
                engine = temporary_engine(stack)
                stack.enter_context(api.prepare(contract, dataset, engine))
                snapshot = SimpleNamespace(index_path=engine.index, id=None)
            original = normalized
            if mode in {"prepared", "retyped"}:
                declaration = normalized.source
                if mode == "retyped":
                    declaration = replace(
                        declaration,
                        tables=tuple(
                            replace(
                                table,
                                numeric={"amount": "amount"},
                                categorical={"kind": "kind", "flag": "flag"},
                            )
                            if table.name == "events"
                            else table
                            for table in declaration.tables
                        ),
                    )
                anchor_path = tmp_path / f"anchors-{mode}.parquet"
                pq.write_table(
                    pa.Table.from_pylist(
                        [
                            dict(
                                sample_id=a.sample_id,
                                root=j,
                                cutoff=cutoff,
                                split="train" if j < 2 else "validation",
                                entity_id=a.entity_id,
                            )
                            for j, a in enumerate(anchors)
                        ]
                    ),
                    anchor_path,
                )
                options = dict(
                    root="owners",
                    anchors=anchor_path,
                    splits=("train", "validation"),
                    original_keys={table.name: table.key for table in source.tables},
                    snapshot=snapshot,
                )
                if mode == "prepared":
                    wrong_anchors = tmp_path / "wrong-anchors.parquet"
                    bad = pq.read_table(anchor_path)
                    pq.write_table(
                        bad.set_column(
                            bad.schema.get_field_index("entity_id"),
                            "entity_id",
                            pa.array(["wrong", "b", "c"]),
                        ),
                        wrong_anchors,
                    )
                    with pytest.raises(SchemaError, match="anchor identity"):
                        PreparedFutureSource(
                            declaration,
                            tmp_path / "rejected",
                            **(options | {"anchors": wrong_anchors}),
                        )
                    assert not (tmp_path / "rejected" / "keys.sqlite").exists()
                    other = tmp_path / "other-events.parquet"
                    other.write_bytes(declaration.files["events"].read_bytes())
                    with pytest.raises(ValueError, match="dataset|Parquet"):
                        PreparedFutureSource(
                            replace(declaration, files=dict(declaration.files) | {"events": other}),
                            tmp_path / "rejected",
                            **options,
                        )
                original = stack.enter_context(
                    PreparedFutureSource(
                        declaration,
                        tmp_path / f"targets-{mode}",
                        binary_categorical=frozenset({("events", "flag")})
                        if mode == "retyped"
                        else frozenset(),
                        **options,
                    )
                )
                assert original.connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                ).fetchall() == [("anchors",), ("identities",)]
                snapshot = None
            cache = stack.enter_context(
                NativeFutureTargets(
                    original,
                    root="owners",
                    depth=3,
                    fanout=2,
                    horizon_us=9_000_000 if mode == "changed-window" else 10_000_000,
                    observed_through_us=utc_us(start) + 20_000_000,
                    partition_end_us=utc_us(start) + 20_000_000,
                    categorical_kl=True,
                    snapshot=snapshot,
                    bulk=bulk,
                    cache_directory=tmp_path / "shared-labels"
                    if bulk and mode not in {"prepared", "retyped"}
                    else None,
                )
            )
            cache.prepare()
            assert cache.reused_bank == (mode == "warm")
            transform = cache.fit()
            output[mode] = (
                cache.raw(anchors),
                cache.normalized(anchors, transform),
                cache.categories.vocabularies,
            )
    assert len(diskgraph_calls) == 5 and min(diskgraph_calls) >= 1
    assert len(list((tmp_path / "shared-labels").glob("*.sqlite"))) == 2
    expected_result = output["reference"]
    venue_count = expected_result[0].columns.index("2/events/rev_venue/venues/count")
    assert expected_result[0].values[0, venue_count] == 1
    assert not torch.equal(expected_result[0].values, output["changed-window"][0].values)
    for mode in ("cold", "warm", "recovery", "prepared"):
        retrieved = output[mode]
        for expected, actual in zip(expected_result[:2], retrieved[:2], strict=True):
            assert expected.columns == actual.columns
            torch.testing.assert_close(expected.values, actual.values)
            torch.testing.assert_close(expected.valid, actual.valid, rtol=0, atol=0)
            torch.testing.assert_close(expected.available_us, actual.available_us, rtol=0, atol=0)
        assert expected_result[2] == retrieved[2]
    assert any(
        group.group.endswith("categorical:flag") and group.categories == ("False", "True")
        for group in output["retyped"][2]
    )


def test_bulk_matches_reference_with_pooled_roundoff_and_sparse_values(tmp_path):
    from datetime import timedelta

    import pyarrow as pa

    from tfm.contracts.relational import RelationalForeignKey, RelationalTable
    from tfm.contracts.table_source import TableSource

    cutoff = datetime(2024, 1, 1, tzinfo=UTC)
    at = cutoff + timedelta(seconds=1)
    noise = 5000
    data = {
        "owners": pa.table({"id": [0, 1, 2]}),
        "groups": pa.table({"id": [0, 1, 2], "owner": [0, 0, 2]}),
        "events": pa.table(
            {
                "id": range(noise + 4),
                "group": [0, 0, 1, 1] + [2] * noise,
                "at": [at] * (noise + 4),
                "amount": [1e16, 1.0, -1e16, 128.0] + [4.0] * noise,
                "offset": [1e16, 1e16 + 2, 1e16 + 4, 1e16 + 6] + [10.0] * noise,
                "sparse": [None, float("nan"), float("inf"), 5.0] + [None] * noise,
            }
        ),
    }
    files = {name: tmp_path / f"{name}.parquet" for name in data}
    for name, table in data.items():
        pq.write_table(table, files[name])
    source = TableSource(
        (
            RelationalTable("owners", ("id",), immutable=True),
            RelationalTable("groups", ("id",), immutable=True),
            RelationalTable(
                "events",
                ("id",),
                numeric={name: name for name in ("amount", "offset", "sparse")},
                event_time="at",
                available_at="at",
            ),
        ),
        (
            RelationalForeignKey("groups", "owners", "groups", ("owner",)),
            RelationalForeignKey("events", "groups", "events", ("group",)),
        ),
        files,
    )
    anchors = (GraphAnchor("selected", "0", cutoff), GraphAnchor("empty", "1", cutoff))
    output = {}
    for bulk in (False, True):
        with (
            NativeSourceFiles(source, tmp_path / f"rows-{bulk}") as normalized,
            NativeFutureTargets(
                normalized,
                root="owners",
                depth=2,
                fanout=2,
                horizon_us=1_000_000,
                observed_through_us=utc_us(at),
                partition_end_us=utc_us(at),
                bulk=bulk,
            ) as targets,
        ):
            db = normalized.connection
            db.execute(
                "CREATE TABLE anchors (sample_id TEXT PRIMARY KEY,root INTEGER,cutoff INTEGER,split TEXT)"
            )
            db.executemany(
                "INSERT INTO anchors VALUES (?,?,?,?)",
                (
                    (a.sample_id, i, utc_us(cutoff) // 1_000_000, "train")
                    for i, a in enumerate(anchors)
                ),
            )
            db.commit()
            if not bulk:
                normalized.ensure_numbers(targets._numeric_fields)
                instructions = 0

                def progress():
                    nonlocal instructions
                    instructions += 1000
                    return 0

                db.set_progress_handler(progress, 1000)
                try:
                    targets._raw(0, utc_us(cutoff))
                finally:
                    db.set_progress_handler(None, 0)
                assert instructions < 10_000
            targets.prepare(("train",))
            output[bulk] = targets.raw(anchors)
    actual, expected = output[True], output[False]
    assert actual.columns == expected.columns
    torch.testing.assert_close(actual.values, expected.values, rtol=0, atol=0)
    torch.testing.assert_close(actual.valid, expected.valid, rtol=0, atol=0)
    torch.testing.assert_close(actual.available_us, expected.available_us, rtol=0, atol=0)
    assert actual.values[0, actual.columns.index("2/groups/events/events/raw:amount/sum")] == 129
    assert (
        actual.values[0, actual.columns.index("2/groups/events/events/raw:sparse/finite_count")]
        == 1
    )


def test_bulk_membership_orders_static_times_after_timed_neighbors():
    import sqlite3
    from types import SimpleNamespace

    from tfm.contracts.relational import RelationalForeignKey, RelationalTable
    from tfm.data.native_future_bulk import _Index

    db = sqlite3.connect(":memory:")
    try:
        db.execute(
            "CREATE TABLE identities (table_name TEXT, code INTEGER, source_key TEXT, "
            "event_us INTEGER, available_us INTEGER)"
        )
        db.executemany(
            "INSERT INTO identities VALUES (?,?,?,?,?)",
            [
                ("owners", 0, "x", None, None),
                ("events", 0, "a", None, None),
                ("events", 1, "b", 10, 10),
            ],
        )
        db.execute(
            "CREATE TABLE links (role TEXT,parent INTEGER,child INTEGER,available_us INTEGER)"
        )
        db.executemany(
            "INSERT INTO links VALUES (?,?,?,?)", [("owner", 0, 0, None), ("owner", 0, 1, 10)]
        )
        registry = SimpleNamespace(connection=db, counts={"owners": 1, "events": 2})
        tables = {
            "owners": RelationalTable("owners", ("id",), immutable=True),
            "events": RelationalTable("events", ("id",), event_time="at", available_at="at"),
        }
        role = RelationalForeignKey("owner", "owners", "events", ("owner",))
        index = _Index(registry, tables, [(role, True, "owners", "events", "owner")], 5, 15)
        assert index.shells("owners", 0, 15, depth=2, fanout=1)[1]["events"].tolist() == [1]
    finally:
        db.close()
