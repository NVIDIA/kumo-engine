# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact cached labels for shared terminals, arbitrary floats and missingness."""

import hashlib
import struct
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tfm.contracts.errors import SchemaError
from tfm.contracts.graph import GraphAnchor, utc_us
from tfm.contracts.relational import RelationalForeignKey, RelationalTable
from tfm.contracts.table_source import TableSource
from tfm.data.loaders import SourceLoader, register_loader, resolve_loader
from tfm.data.native_inputs import NativeInputs
from tfm.data.native_target_rows import DiskGraphFutureTargets
from tfm.data.native_targets import NativeFutureTargets

pytest.importorskip("diskgraph")
pytest.importorskip("kumo.pytorch.api")

AT = datetime(2024, 1, 3, tzinfo=UTC)


def fixture(
    tmp_path, *, delayed=False, self_link=False, repeated_alias=False, validation_cutoff=AT
):
    tables = {
        "owners": pa.table({"id": ["a", "b"]}),
        "groups": pa.table({"id": ["g", "h"]}),
        "members": pa.table(
            {
                "id": ["a1", "a2", "b1", "b2"],
                "owner": ["a", "a", "b", "b"],
                "group": ["g", "h", "g", "h"],
            }
        ),
    }
    rows = []
    for i, (amount, offset, nullable) in enumerate(
        [
            (4.0, 1e16, None),
            (7.0, 1.0, 1.0),
            (1e16, 1e16, None),
            (1.0, 1e16 + 2, float("nan")),
            (-1e16, 1e16 + 4, float("inf")),
            (3.0, 2e6, 5.0),
        ]
    ):
        for group in ("g", "h"):
            at = AT + timedelta(seconds=i - 1)
            rows.append(
                {
                    "id": f"{group}{i}",
                    "group": group,
                    "at": at,
                    "known": at + timedelta(seconds=1 if delayed else 0),
                    "amount": amount,
                    "offset": offset,
                    "nullable": nullable,
                    "zero": -0.0,
                }
            )
    if self_link:
        for row in rows:
            index = int(row["id"][1:])
            row["previous"] = row["id"][0] + str(index - 1) if index else None
    tables["events"] = pa.Table.from_pylist(rows)
    tables["empty"] = pa.table(
        {
            "id": pa.array([], type=pa.int64()),
            "group": pa.array([], type=pa.string()),
            "at": pa.array([], type=pa.timestamp("us", tz="UTC")),
            "amount": pa.array([], type=pa.float64()),
        }
    )
    source_tables = [
        RelationalTable("owners", ("id",), immutable=True),
        RelationalTable("groups", ("id",), immutable=True),
        RelationalTable("members", ("id",), immutable=True),
        RelationalTable(
            "events",
            ("id",),
            numeric={k: k for k in ("amount", "offset", "nullable", "zero")},
            event_time="at",
            available_at="known" if delayed else "at",
        ),
    ]
    source_tables.append(
        RelationalTable(
            "empty", ("id",), numeric={"amount": "amount"}, event_time="at", available_at="at"
        )
    )
    roles = (
        RelationalForeignKey("members_owner", "owners", "members", ("owner",)),
        RelationalForeignKey("members_group", "groups", "members", ("group",)),
        RelationalForeignKey("events", "groups", "events", ("group",)),
        RelationalForeignKey("empty", "groups", "empty", ("group",)),
    )
    if self_link:
        roles += (RelationalForeignKey("previous", "events", "events", ("previous",)),)
    files = {}
    for name, table in tables.items():
        path = tmp_path / f"{name}.parquet"
        pq.write_table(table, path)
        files[name] = path
    anchors = tmp_path / "anchors.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"id": "a", "sample_id": "train-a", "cutoff": AT, "split": "train"},
                {
                    "id": "b",
                    "sample_id": "val-b",
                    "cutoff": validation_cutoff,
                    "split": "validation",
                },
            ]
        ),
        anchors,
    )
    targets = (
        None
        if not repeated_alias
        else {
            "events": {
                "raw:amount": "amount",
                "copy": "amount",
                "raw:offset": "offset",
                "raw:nullable": "nullable",
                "raw:zero": "zero",
            },
            "empty": {"raw:amount": "amount"},
        }
    )
    source = TableSource(
        tuple(source_tables),
        roles,
        files,
        observed_through=AT + timedelta(seconds=10),
        future_numeric=targets,
    )
    engines = []
    original = resolve_loader("kumo_pytorch")

    def factory(resources, *, work_dir, num_threads):
        engine = original.engine_factory(resources, work_dir=work_dir, num_threads=num_threads)
        engines.append(engine)
        return engine

    loader = "future_rows_" + hashlib.sha256(str(tmp_path).encode()).hexdigest()[:12]
    register_loader(loader, SourceLoader(factory, dict(original.provenance)))
    inputs = NativeInputs(
        source,
        root="owners",
        loader=loader,
        history_paths={},
        graph_only=True,
        anchors=anchors,
        work_dir=tmp_path / "native",
        max_events=16,
        batch_size=2,
        depth=6,
        fanout=10,
    )
    try:
        inputs.task("graph")
        return inputs, Path(engines[-1].index)
    except BaseException:
        inputs.close()
        raise


@pytest.mark.parametrize("delayed", [False, True])
@pytest.mark.parametrize("cache_bytes", [0, 64, 4096])
@pytest.mark.parametrize("self_link", [False, True])
def test_cached_teacher_matches_global_reference_exactly(tmp_path, delayed, cache_bytes, self_link):
    inputs, index = fixture(tmp_path, delayed=delayed, self_link=self_link)
    try:
        seen = []
        with DiskGraphFutureTargets(
            inputs.normalized,
            index_path=index,
            root="owners",
            depth=6,
            fanout=2,
            horizon_us=3_000_000,
            cutoffs=(utc_us(AT), utc_us(AT) + 1_000_000),
            observed_through_us=utc_us(AT) + 10_000_000,
            partition_end_us=utc_us(AT) + 10_000_000,
            cache_bytes=cache_bytes,
            verify_samples=2,
            progress=lambda n, seconds: seen.append(n),
        ) as teacher:
            for cutoff in (utc_us(AT), utc_us(AT) + 1_000_000):
                for user in ("a", "b", "a"):
                    code = inputs.normalized.code("owners", (user,))
                    actual = teacher._raw(code, cutoff)
                    expected = NativeFutureTargets._raw(teacher, code, cutoff)
                    assert actual == expected
                    assert [struct.pack("!d", value) for value in actual[0]] == [
                        struct.pack("!d", value) for value in expected[0]
                    ]
                    if not delayed and cutoff == utc_us(AT):
                        column = teacher.columns.index("3/groups/events/events/raw:amount/sum")
                        assert actual[0][column] == 2.0  # cancellation must retain both units

                    assert actual[2] >= cutoff + teacher.horizon_us
            assert teacher.completed == 6
            assert len(teacher.verified) == 4
            assert seen == [1, 2, 3, 4, 5, 6]
            assert teacher._bytes <= cache_bytes
            assert len(teacher._terminal) <= teacher._entries
            if not delayed:
                assert teacher.native_calls > 0
            if cache_bytes >= 4096:
                assert teacher.cache_hits > 0
            with pytest.raises(ValueError, match="declared numeric windows"):
                teacher._raw(0, utc_us(AT) - 1_000_000)
    finally:
        inputs.close()


def test_numeric_files_are_removed_on_close(tmp_path):
    inputs, index = fixture(tmp_path)
    try:
        teacher = DiskGraphFutureTargets(
            inputs.normalized,
            index_path=index,
            root="owners",
            depth=6,
            fanout=1,
            horizon_us=3_000_000,
            observed_through_us=utc_us(AT) + 10_000_000,
            partition_end_us=utc_us(AT) + 10_000_000,
            verify_samples=0,
        )
        path = Path(teacher._directory.name)
        assert path.is_dir()
        teacher._raw(0, utc_us(AT))
        assert teacher.profile()["cached_terminal_bytes"] > 0
        teacher.close()
        teacher.close()
        assert not path.exists()
        assert teacher.profile()["cached_terminal_bytes"] == 0
    finally:
        inputs.close()


def test_prepare_uses_exact_backend_at_both_cutoffs_without_sqlite_numbers(tmp_path):
    later = AT + timedelta(seconds=1)
    inputs, index = fixture(tmp_path, validation_cutoff=later)
    try:
        with DiskGraphFutureTargets(
            inputs.normalized,
            index_path=index,
            root="owners",
            depth=6,
            fanout=2,
            horizon_us=3_000_000,
            observed_through_us=utc_us(AT) + 10_000_000,
            partition_end_us=utc_us(AT) + 10_000_000,
            cutoffs=(utc_us(AT), utc_us(later)),
            verify_samples=0,
        ) as teacher:
            teacher.prepare()
            batch = teacher.raw((GraphAnchor("train-a", "a", AT), GraphAnchor("val-b", "b", later)))
            assert batch.available_us.tolist() == [
                utc_us(AT) + 3_000_000,
                utc_us(later) + 3_000_000,
            ]
            assert teacher.completed == 2
            assert teacher.native_calls > 0
            assert teacher.db.execute("SELECT count(*) FROM numbers").fetchone() == (0,)
    finally:
        inputs.close()


def test_teacher_checks_source_snapshot_after_loading_numeric_columns(tmp_path, monkeypatch):
    inputs, index = fixture(tmp_path)
    try:
        source = inputs.normalized
        check = source.assert_direct_sources
        checks = 0

        def changed_after_loading():
            nonlocal checks
            checks += 1
            check()
            if checks == 2:
                assert list(source.directory.glob("future-numeric-*/column-*.npy"))
                raise SchemaError("source snapshot changed")

        monkeypatch.setattr(source, "assert_direct_sources", changed_after_loading)
        with pytest.raises(SchemaError, match="source snapshot changed"):
            DiskGraphFutureTargets(
                source,
                index_path=index,
                root="owners",
                depth=6,
                fanout=2,
                horizon_us=3_000_000,
                observed_through_us=utc_us(AT) + 10_000_000,
                partition_end_us=utc_us(AT) + 10_000_000,
                verify_samples=0,
            )
        assert not list(source.directory.glob("future-numeric-*"))
        assert (
            source.connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name='future_cache'"
            ).fetchone()
            is None
        )
    finally:
        inputs.close()


def test_repeated_target_aliases_share_numeric_storage(tmp_path):
    inputs, index = fixture(tmp_path, repeated_alias=True)
    try:
        with DiskGraphFutureTargets(
            inputs.normalized,
            index_path=index,
            root="owners",
            depth=6,
            fanout=2,
            horizon_us=3_000_000,
            observed_through_us=utc_us(AT) + 10_000_000,
            partition_end_us=utc_us(AT) + 10_000_000,
        ) as teacher:
            actual = teacher._raw(0, utc_us(AT))
            assert actual == NativeFutureTargets._raw(teacher, 0, utc_us(AT))
            first = teacher.columns.index("3/groups/events/events/raw:amount/sum")
            second = teacher.columns.index("3/groups/events/events/copy/sum")
            assert actual[0][first] == actual[0][second] == 2.0
    finally:
        inputs.close()
