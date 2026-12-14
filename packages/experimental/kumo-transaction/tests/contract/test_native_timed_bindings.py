# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supplied timed graph metadata preserves reference sampling without rewrites."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from tfm.config import RelationalTaskConfig
from tfm.contracts.errors import SchemaError, UnsupportedCombinationError
from tfm.contracts.relational import RelationalDataset, RelationalForeignKey, RelationalTable
from tfm.contracts.table_source import GraphTableMetadata, TableSource
from tfm.data.graph import GraphSampler
from tfm.data.native_inputs import NativeInputs
from tfm.data.native_source import MAX_KEY_ORDER, NativeSourceFiles, file_sha256
from tfm.data.relational import RelationalSource, key_token

START = datetime(2024, 1, 1, tzinfo=UTC)


def fixture(tmp_path):
    tables = [RelationalTable("accounts", ("id",), numeric={"signal": "signal"}, immutable=True)]
    rows = {"accounts": [{"id": 0, "signal": 100.0}, {"id": 1, "signal": 200.0}]}
    roles, metadata = [], {}
    ranks = {key: rank for rank, key in enumerate(sorted(range(13), key=lambda k: key_token((k,))))}
    for name in ("transactions", "daily_balances"):
        tables.append(
            RelationalTable(
                name,
                ("id",),
                numeric={"amount": "amount", "signal": "signal"},
                event_time="at",
                available_at="at",
            )
        )
        roles.append(RelationalForeignKey(f"{name}_account", "accounts", name, ("account_id",)))
        metadata[name] = GraphTableMetadata("clock_us", "key_order")
        records = []
        for key in range(13):
            at = START + timedelta(days=3 if key == 12 else 1 if key in {0, 1, 2, 9, 10, 11} else 2)
            records.append(
                {
                    "id": key,
                    "account_id": 0,
                    "at": at,
                    "amount": None if key == 10 else float(key + 1),
                    "signal": float(1000 + key),
                    "clock_us": int(at.timestamp()) * 1_000_000,
                    "key_order": MAX_KEY_ORDER - ranks[key],
                }
            )
        rows[name] = records
    files = {}
    for name, records in rows.items():
        table = pa.Table.from_pylist(records)
        if name in metadata:
            table = table.set_column(
                table.schema.get_field_index("key_order"),
                "key_order",
                pa.array([r["key_order"] for r in records], type=pa.uint32()),
            )
        files[name] = tmp_path / f"{name}.parquet"
        pq.write_table(table, files[name])
    return TableSource(tuple(tables), tuple(roles), files, graph_metadata=metadata), rows


def same(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif is_dataclass(left):
        for field in fields(left):
            if not field.name.startswith("_"):
                same(getattr(left, field.name), getattr(right, field.name))
    elif isinstance(left, Mapping):
        assert list(left) == list(right)
        for key in left:
            same(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            same(a, b)
    else:
        assert left == right


def membership(batch):
    nodes = {
        name: sorted(
            (int(component), tuple(value.tolist()), int(clock))
            for component, value, clock in zip(
                batch.node_sample[name],
                batch.node_features[name],
                batch.node_available_us[name],
                strict=True,
            )
        )
        for name in batch.node_features
    }
    edges = {
        role: sorted(
            (
                int(batch.node_sample[role[0]][s]),
                tuple(batch.node_features[role[0]][s].tolist()),
                tuple(batch.node_features[role[2]][t].tolist()),
                int(clock),
            )
            for (s, t), clock in zip(index.T.tolist(), batch.edge_available_us[role], strict=True)
        )
        for role, index in batch.edge_index.items()
    }
    return nodes, edges


@pytest.mark.parametrize("sharing", ["shared", "disjoint"])
@pytest.mark.parametrize("day", [1, 2])
@pytest.mark.parametrize("separate_clock_names", [False, True])
@pytest.mark.parametrize("order_name", ["key_order", "signal - amount", "key`order\\tail"])
def test_timed_graph_bindings_match_normalized_tensors_and_reference(
    tmp_path, sharing, day, separate_clock_names, order_name
):
    pytest.importorskip("kumo.pytorch.api")
    source, rows = fixture(tmp_path)
    if order_name != "key_order":
        for name in source.graph_metadata:
            table = pq.read_table(source.files[name])
            pq.write_table(
                table.rename_columns(
                    [order_name if c == "key_order" else c for c in table.column_names]
                ),
                source.files[name],
            )
        source = replace(
            source,
            graph_metadata={
                name: replace(value, canonical_order=order_name)
                for name, value in source.graph_metadata.items()
            },
        )
    if separate_clock_names:
        for name in source.graph_metadata:
            table = pq.read_table(source.files[name])
            pq.write_table(table.append_column("known", table["at"]), source.files[name])
            for record in rows[name]:
                record["known"] = record["at"]
        source = replace(
            source,
            tables=tuple(
                replace(t, available_at="known") if not t.immutable else t for t in source.tables
            ),
        )
    before = {name: file_sha256(path) for name, path in source.files.items()}
    cutoff = START + timedelta(days=day)
    anchors = tmp_path / "anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [0, 0, 1],
                "sample_id": ["first", "repeat", "empty"],
                "cutoff": [cutoff] * 3,
                "split": ["train"] * 3,
            }
        ),
        anchors,
    )
    paths = {name: (f"{name}_account",) for name in source.graph_metadata}
    reference = GraphSampler(
        RelationalSource(
            RelationalDataset(
                source.tables,
                source.relationships,
                {name: tuple(records) for name, records in rows.items()},
            ),
            RelationalTaskConfig(
                root="accounts", history_paths=paths, cutoffs={"train": cutoff.isoformat()}
            ),
        ).graph(),
        depth=6,
        fanout=10,
    )
    results = []
    for direct in (False, True):
        with NativeInputs(
            source,
            root="accounts",
            history_paths=paths,
            anchors=anchors,
            work_dir=tmp_path / f"work-{direct}",
            max_events=32,
            batch_size=3,
            depth=6,
            fanout=10,
            graph_only=direct,
        ) as inputs:
            assert inputs.normalized.direct_tables == (
                {"accounts", "transactions", "daily_balances"} if direct else {"accounts"}
            )
            for name in source.graph_metadata:
                assert (inputs.source.files[name] == source.files[name]) == direct
            with inputs.batches("train", mode="graph", shuffle=False, sharing=sharing) as batches:
                (batch,) = list(batches)
            expected = reference.sample(
                tuple(replace(a, entity_id=key_token((int(a.entity_id),))) for a in batch.anchors),
                "accounts",
                sharing=sharing,
            )
            assert membership(batch) == membership(expected)
            for name in source.graph_metadata:
                selected = {int(value) - 1000 for value in batch.node_features[name][:, 2].tolist()}
                assert selected == (
                    {0, 1, 2, 9, 10, 11} if day == 1 else {0, 1, 3, 4, 5, 6, 7, 8, 10, 11}
                )
                # Only the two declared numeric value/presence pairs reach the model.
                assert batch.node_features[name].shape[1] == 4
            if direct:
                for mode in ("history", "hybrid"):
                    with pytest.raises(
                        UnsupportedCombinationError, match="Graph-only source binding"
                    ):
                        inputs.task(mode)
            results.append(batch)
    same(*results)
    assert before == {name: file_sha256(path) for name, path in source.files.items()}


def test_timed_binding_writes_no_feature_parquet(tmp_path):
    source, _ = fixture(tmp_path)
    with (
        patch.object(pq, "ParquetWriter", side_effect=AssertionError("Unexpected feature rewrite")),
        patch.object(
            NativeSourceFiles,
            "_foreign_codes",
            side_effect=AssertionError("Unexpected identity lookup"),
        ),
    ):
        with NativeSourceFiles(source, tmp_path / "work", graph_only=True) as prepared:
            assert prepared.direct_tables == set(source.files)
            assert prepared.source.files == source.files


@pytest.mark.parametrize("sharing", ["shared", "disjoint"])
def test_shared_physical_fk_normalizes_only_affected_table(tmp_path, sharing):
    pytest.importorskip("kumo.pytorch.api")
    source, _ = fixture(tmp_path)
    original = source.relationships[0]
    alias = replace(original, name="transactions_account_alias")
    source = replace(source, relationships=(*source.relationships, alias))
    anchors = tmp_path / "anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [0, 0],
                "sample_id": ["first", "repeat"],
                "cutoff": [START + timedelta(days=2)] * 2,
                "split": ["train"] * 2,
            }
        ),
        anchors,
    )
    results = []
    for direct in (False, True):
        with NativeInputs(
            source,
            root="accounts",
            history_paths={"transactions": (original.name,)},
            anchors=anchors,
            work_dir=tmp_path / f"work-{direct}",
            max_events=32,
            batch_size=2,
            depth=6,
            fanout=10,
            graph_only=direct,
        ) as inputs:
            with inputs.batches("train", mode="graph", shuffle=False, sharing=sharing) as batches:
                (batch,) = list(batches)
            assert inputs.normalized.direct_tables == (
                {"accounts", "daily_balances"} if direct else {"accounts"}
            )
            for role in (original, alias):
                edges = batch.edge_index[(role.parent, role.name, role.child)]
                assert edges.shape[1] == (10 if sharing == "shared" else 20)
            results.append(batch)
    same(*results)


@pytest.mark.parametrize("relationship_clock", [False, True])
def test_direct_registry_reads_only_clocks_and_fks(tmp_path, relationship_clock):
    source, _ = fixture(tmp_path)
    path = source.files["transactions"]
    table = pq.read_table(path)
    if relationship_clock:
        table = table.append_column("fk_known_at", table["at"])
        source = replace(
            source,
            relationships=tuple(
                replace(role, available_at="fk_known_at") if role.child == "transactions" else role
                for role in source.relationships
            ),
        )
    pq.write_table(
        table.append_column("undeclared_payload", pa.array(["unused"] * len(table))), path
    )
    reads = []
    original = pq.ParquetFile.iter_batches

    def observe(reader, *args, **kwargs):
        for block in original(reader, *args, **kwargs):
            reads.append(set(block.schema.names))
            yield block

    with patch.object(pq.ParquetFile, "iter_batches", observe):
        with NativeSourceFiles(source, tmp_path / "work", graph_only=True) as prepared:
            assert prepared.direct_tables == set(source.files)
    assert reads
    assert all("undeclared_payload" not in columns for columns in reads)
    # Clock/rank/FK validation and registry population share one bounded pass.
    # Features are still validated in a separate projected scan.
    registry_reads = [columns for columns in reads if "account_id" in columns]
    assert len(registry_reads) == 2
    # Clocks are inserted alongside the keys before metadata/FK validation.
    assert len([columns for columns in reads if "at" in columns]) == 4
    expected = {"at", "account_id", "clock_us", "key_order"}
    assert all(columns <= expected | {"fk_known_at"} for columns in registry_reads)
    if relationship_clock:
        assert expected | {"fk_known_at"} in registry_reads


@pytest.mark.parametrize("collision", ["forward", "reverse", "cascade"])
@pytest.mark.parametrize("reverse_tables", [False, True])
@pytest.mark.parametrize("sharing", ["shared", "disjoint"])
def test_cross_table_physical_names_normalize_affected_children(
    tmp_path, collision, reverse_tables, sharing
):
    pytest.importorskip("kumo.pytorch.api")
    source, _ = fixture(tmp_path)
    daily = pq.read_table(source.files["daily_balances"])
    daily = daily.rename_columns(
        ["balances_account_id" if name == "account_id" else name for name in daily.column_names]
    )
    path = tmp_path / "daily.parquet"
    pq.write_table(daily, path)
    tables = [*source.tables, replace(source.tables[-1], name="daily")]
    files = {**source.files, "daily": path}
    parent = "accounts"
    if collision == "reverse":
        # The forward name ending in accounts_id_reverse collides with the
        # other binding's generated reverse name ending in accounts_id_reverse.
        parent = "accounts_id"
        tables.append(RelationalTable(parent, ("reverse",), immutable=True))
        files[parent] = tmp_path / f"{parent}.parquet"
        pq.write_table(pa.table({"reverse": [0, 1]}), files[parent])
    roles = [
        *source.relationships,
        RelationalForeignKey("daily_account", parent, "daily", ("balances_account_id",)),
    ]
    metadata = {**source.graph_metadata, "daily": source.graph_metadata["daily_balances"]}
    if collision == "cascade":
        # Normalizing daily changes its PK from id to __tfm_row_id, making
        # these previously distinct names collide on the following plan pass.
        tables.append(RelationalTable("daily___tfm_row", ("id",), immutable=True))
        files["daily___tfm_row"] = tmp_path / "daily-parent.parquet"
        pq.write_table(pa.table({"id": [0, 1]}), files["daily___tfm_row"])
        for name, column, target in (
            ("activity", "daily_account_id", "daily"),
            ("activity_daily", "account_id", "daily___tfm_row"),
        ):
            table = pq.read_table(source.files["daily_balances"])
            table = table.rename_columns(
                [column if c == "account_id" else c for c in table.column_names]
            )
            files[name] = tmp_path / f"{name}.parquet"
            pq.write_table(table, files[name])
            tables.append(replace(source.tables[-1], name=name))
            metadata[name] = source.graph_metadata["daily_balances"]
            roles.append(RelationalForeignKey(f"{name}_owner", target, name, (column,)))
    source = replace(
        source,
        tables=tuple(reversed(tables)) if reverse_tables else tuple(tables),
        files=files,
        relationships=tuple(roles),
        graph_metadata=metadata,
    )
    before = {name: file_sha256(path) for name, path in files.items()}
    anchors = tmp_path / "anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [0, 0],
                "sample_id": ["first", "repeat"],
                "cutoff": [START + timedelta(days=2)] * 2,
                "split": ["train"] * 2,
            }
        ),
        anchors,
    )
    results = []
    for direct in (False, True):
        with NativeInputs(
            source,
            root="accounts",
            history_paths={"balances": ("daily_balances_account",)},
            anchors=anchors,
            work_dir=tmp_path / f"work-{direct}",
            max_events=32,
            batch_size=2,
            depth=6,
            fanout=10,
            graph_only=direct,
        ) as inputs:
            with inputs.batches("train", mode="graph", shuffle=False, sharing=sharing) as batches:
                (batch,) = list(batches)
            expected = {"accounts", "transactions"} if direct else {"accounts"}
            if collision == "reverse":
                expected.add("accounts_id")
            if collision == "cascade":
                expected.add("daily___tfm_row")
            assert inputs.normalized.direct_tables == expected
            assert list(
                inputs.normalized.connection.execute(
                    "SELECT role,parent,degree FROM fanouts ORDER BY role,parent"
                )
            ) == sorted((role.name, 0, 13) for role in roles)
            edge_count = 10 if sharing == "shared" else 20
            assert (
                batch.edge_index[("accounts", "daily_balances_account", "daily_balances")].shape[1]
                == edge_count
            )
            assert batch.edge_index[(parent, "daily_account", "daily")].shape[1] == (
                0 if collision == "reverse" else edge_count
            )
            results.append(batch)
    same(*results)
    assert before == {name: file_sha256(path) for name, path in files.items()}


@pytest.mark.parametrize("parent", [-1, 2, None])
def test_direct_identity_fks_are_validated_without_remapping(tmp_path, parent):
    source, _ = fixture(tmp_path)
    path = source.files["transactions"]
    table = pq.read_table(path)
    values = table["account_id"].to_pylist()
    values[0] = parent
    pq.write_table(
        table.set_column(
            table.schema.get_field_index("account_id"),
            "account_id",
            pa.array(values, type=pa.int64()),
        ),
        path,
    )
    if parent is not None:
        with pytest.raises(SchemaError, match="accounts.key: reference to a missing source row"):
            NativeSourceFiles(source, tmp_path / "work", graph_only=True)
    else:
        with NativeSourceFiles(source, tmp_path / "work", graph_only=True) as prepared:
            assert "transactions" in prepared.direct_tables
            assert (
                prepared.connection.execute(
                    "SELECT parent FROM links WHERE role='transactions_account' AND child=0"
                ).fetchone()
                is None
            )


@pytest.mark.parametrize("column,value", [("clock_us", 0), ("key_order", 0)])
@pytest.mark.parametrize("graph_only", [False, True])
def test_declared_timed_metadata_is_checked_before_any_binding(tmp_path, column, value, graph_only):
    source, _ = fixture(tmp_path)
    path = source.files["transactions"]
    table = pq.read_table(path)
    values = table[column].to_pylist()
    values[0] = value
    table = table.set_column(
        table.schema.get_field_index(column), column, pa.array(values, type=table[column].type)
    )
    pq.write_table(table, path)
    with pytest.raises(SchemaError, match="graph (availability|order) differs"):
        NativeSourceFiles(source, tmp_path / "work", graph_only=graph_only)


def test_direct_timed_source_mutation_is_rejected(tmp_path):
    source, _ = fixture(tmp_path)
    with NativeSourceFiles(source, tmp_path / "work", graph_only=True) as prepared:
        path = source.files["transactions"]
        pq.write_table(pq.read_table(path), path)
        with pytest.raises(SchemaError, match="direct source snapshot changed"):
            prepared.assert_direct_sources()


@pytest.mark.parametrize(
    "reason",
    ["no_metadata", "history_plan", "parent_keys", "distinct_clocks", "nonfinite", "pk_fk"],
)
def test_timed_tables_normalize_when_metadata_cannot_supply_the_binding(tmp_path, reason):
    source, _ = fixture(tmp_path)
    graph_only = reason != "history_plan"
    if reason == "no_metadata":
        source = replace(source, graph_metadata={})
    elif reason == "parent_keys":
        roots = pq.read_table(source.files["accounts"])
        pq.write_table(roots.set_column(0, "id", pa.array([5, 6])), source.files["accounts"])
        for name in source.graph_metadata:
            table = pq.read_table(source.files[name])
            pq.write_table(
                table.set_column(
                    table.schema.get_field_index("account_id"), "account_id", pa.array([5] * 13)
                ),
                source.files[name],
            )
    elif reason == "distinct_clocks":
        table = pq.read_table(source.files["transactions"])
        at = [v + timedelta(seconds=1) for v in table["at"].to_pylist()]
        table = table.append_column("known", pa.array(at))
        table = table.set_column(
            table.schema.get_field_index("clock_us"),
            "clock_us",
            pa.array([int(v.timestamp()) * 1_000_000 for v in at]),
        )
        pq.write_table(table, source.files["transactions"])
        source = replace(
            source,
            tables=tuple(
                replace(t, available_at="known") if t.name == "transactions" else t
                for t in source.tables
            ),
        )
    elif reason == "nonfinite":
        table = pq.read_table(source.files["transactions"])
        values = table["amount"].to_pylist()
        values[0] = float("inf")
        pq.write_table(
            table.set_column(table.schema.get_field_index("amount"), "amount", pa.array(values)),
            source.files["transactions"],
        )
    elif reason == "pk_fk":
        pq.write_table(
            pa.table({"id": range(13), "signal": [float(i) for i in range(13)]}),
            source.files["accounts"],
        )
        source = replace(
            source,
            relationships=tuple(
                replace(role, columns=("id",)) if role.child == "transactions" else role
                for role in source.relationships
            ),
        )
    with NativeSourceFiles(source, tmp_path / "work", graph_only=graph_only) as prepared:
        assert "transactions" not in prepared.direct_tables
        assert prepared.source.files["transactions"] != source.files["transactions"]
        assert "transactions" not in prepared.source.graph_metadata
        assert prepared.connection.execute(
            "SELECT parent FROM links WHERE role='transactions_account' AND child=0"
        ).fetchone() == (0,)


@pytest.mark.parametrize(
    "column,dtype,null",
    [
        ("clock_us", pa.float64(), False),
        ("key_order", pa.int64(), False),
        ("clock_us", pa.int64(), True),
        ("key_order", pa.uint32(), True),
    ],
)
def test_supplied_metadata_rejects_wrong_types_and_nulls(tmp_path, column, dtype, null):
    source, _ = fixture(tmp_path)
    path = source.files["transactions"]
    table = pq.read_table(path)
    values = table[column].to_pylist()
    if null:
        values[0] = None
    pq.write_table(
        table.set_column(
            table.schema.get_field_index(column), column, pa.array(values, type=dtype)
        ),
        path,
    )
    with pytest.raises(SchemaError, match="graph (metadata|availability|order)"):
        NativeSourceFiles(source, tmp_path / "work", graph_only=True)


@pytest.mark.parametrize("field", ["clock_us", "key_order"])
def test_graph_metadata_cannot_be_a_model_feature(tmp_path, field):
    source, _ = fixture(tmp_path)
    source = replace(
        source,
        tables=tuple(
            replace(t, numeric={**t.numeric, "leak": field}) if t.name == "transactions" else t
            for t in source.tables
        ),
    )
    with pytest.raises(SchemaError, match="cannot be model inputs"):
        NativeSourceFiles(source, tmp_path / "work", graph_only=True)


@pytest.mark.parametrize("day", [0, 2])
def test_filtered_timed_views_preserve_exact_clock_and_edge_tensors(tmp_path, day):
    pytest.importorskip("kumo.pytorch.api")
    from tfm.data.native_views import SourceRows

    source, _ = fixture(tmp_path)
    anchors = tmp_path / "anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [0],
                "sample_id": ["one"],
                "cutoff": [START + timedelta(days=2)],
                "split": ["train"],
            }
        ),
        anchors,
    )
    results = []
    for direct in (False, True):
        with NativeInputs(
            source,
            root="accounts",
            history_paths={"events": ("transactions_account",)},
            anchors=anchors,
            work_dir=tmp_path / f"work-{direct}",
            max_events=32,
            batch_size=1,
            depth=2,
            fanout=10,
            graph_only=direct,
            views={
                "filtered": {
                    "transactions": SourceRows(
                        before_us=int((START + timedelta(days=day)).timestamp()) * 1_000_000
                    )
                }
            },
            fit_view="filtered",
            split_views={"train": "filtered"},
        ) as inputs:
            with inputs.batches("train", mode="graph", shuffle=False) as batches:
                (batch,) = list(batches)
            assert len(batch.node_features["transactions"]) == (0 if day == 0 else 6)
            results.append(batch)
    same(*results)


def test_empty_supplied_timed_table_uses_normalized_optional_representation(tmp_path):
    source, _ = fixture(tmp_path)
    path = source.files["transactions"]
    pq.write_table(pq.read_table(path).slice(0, 0), path)
    with NativeSourceFiles(source, tmp_path / "work", graph_only=True) as prepared:
        assert prepared.counts["transactions"] == 0
        assert "transactions" not in prepared.direct_tables


def test_provider_must_support_supplied_order_columns(tmp_path, monkeypatch):
    pytest.importorskip("kumo.pytorch.api")
    from tfm.data import native_inputs
    from tfm.data.loaders import SourceLoader
    from tfm.extras.kumo_pytorch import temporary_engine

    source, _ = fixture(tmp_path)
    anchors = tmp_path / "anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [0],
                "sample_id": ["one"],
                "cutoff": [START + timedelta(days=2)],
                "split": ["train"],
            }
        ),
        anchors,
    )
    provider = SourceLoader(
        lambda resources, **kwargs: temporary_engine(resources, num_threads=1),
        {"name": "no_metadata"},
    )
    monkeypatch.setattr(native_inputs, "resolve_loader", lambda _: provider)
    with NativeInputs(
        source,
        root="accounts",
        history_paths={"events": ("transactions_account",)},
        anchors=anchors,
        work_dir=tmp_path / "work",
        max_events=32,
        batch_size=1,
        graph_only=True,
    ) as inputs:
        with pytest.raises(UnsupportedCombinationError, match="transactions.*bind_graph_metadata"):
            inputs.task("graph")
