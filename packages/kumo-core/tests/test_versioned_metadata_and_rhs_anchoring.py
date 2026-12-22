# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Targeted unit tests for F1 (v2 index metadata resolution) and F3 (LP RHS anchoring)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from kumo_core.diskgraph.lightning_data import (
    DiskgraphLightningDataModule,
    _index_np_time_unit,
    _num_nodes_for_type,
)
from kumo_core.diskgraph.metadata import (
    load_diskgraph_schema,
    read_index_metadata_dict,
    resolve_index_metadata_path,
)
from kumo_core.diskgraph.snapshot import (
    DiskgraphSnapshotError,
    validate_cached_source_times,
)
from kumo_core.diskgraph.stores import (
    DiskgraphFeatureStore,
    table_has_versioned_features,
)
from kumo_core.evaluation.suite import MetricStore
from kumo_core.train.diskgraph_nested_trainer import (
    _edge_types_from_index_metadata,
    _get_num_nodes_from_index_metadata,
    _load_index_metadata,
)
from kumo_core.train.hybrid_link_gnn_module import HybridLinkGNNLightningModule
from kumo_core.train.shallow_rhs_link_gnn_module import (
    ShallowRHSLinkGNNLightningModule,
)
from kumo_core.types import TaskType
from kumoapi.train import TrainingStage
from kumoapi.typing import Stype
from torch_frame import TensorFrame


def _v2_stub(
    *,
    timestamp_unit: str = "milliseconds",
    index_build_id: str = "build-v2",
    required_features: list[str] | None = None,
) -> dict:
    return {
        "format_version": 2,
        "metadata_file": "index_metadata.v2.json",
        "index_build_id": index_build_id,
        "timestamp_unit": timestamp_unit,
        "required_features": (
            ["versions/v2"] if required_features is None else required_features
        ),
        "error": "Requires temporal-history DiskGraph wheel.",
    }


def _full_metadata(
    *,
    timestamp_unit: str = "milliseconds",
    index_build_id: str = "build-v2",
    required_features: list[str] | None = None,
) -> dict:
    meta: dict = {
        "index_build_id": index_build_id,
        "timestamp_unit": timestamp_unit,
        "node_types": [
            {
                "name": "users",
                "max_id": 9,
                "primary_key_map": {"column": "user_id"},
                "create_time_col": "created_at",
                "shards": [{"min_id": 0, "max_id": 9}],
            },
            {
                "name": "items",
                "max_id": 19,
                "primary_key_map": {"column": "item_id"},
                "create_time_col": "listed_at",
                "shards": [{"min_id": 0, "max_id": 19}],
            },
        ],
        "edge_relations": [
            {
                "name": "orders_item_id_to_items_item_id",
                "src_type": "orders",
                "dst_type": "items",
            },
        ],
    }
    if required_features is not None:
        meta["required_features"] = required_features
    return meta


# ---------------------------------------------------------------------------
# F1: index_metadata.v2.json resolution across kumo-core readers
# ---------------------------------------------------------------------------


def test_read_index_metadata_dict_prefers_v2_and_falls_back_to_v1(
    tmp_path: Path,
) -> None:
    v2_dir = tmp_path / "versioned"
    v2_dir.mkdir()
    (v2_dir / "index_metadata.json").write_text(
        json.dumps(_v2_stub(timestamp_unit="milliseconds"))
    )
    (v2_dir / "index_metadata.v2.json").write_text(
        json.dumps(
            _full_metadata(
                timestamp_unit="milliseconds",
                required_features=["versions/v2"],
            )
        )
    )

    assert resolve_index_metadata_path(v2_dir) == v2_dir / "index_metadata.v2.json"
    meta = read_index_metadata_dict(v2_dir)
    assert len(meta["node_types"]) == 2
    assert meta["timestamp_unit"] == "milliseconds"

    # Unversioned index: only index_metadata.json exists.
    v1_dir = tmp_path / "unversioned"
    v1_dir.mkdir()
    (v1_dir / "index_metadata.json").write_text(
        json.dumps(_full_metadata(timestamp_unit="seconds"))
    )

    assert resolve_index_metadata_path(v1_dir) == v1_dir / "index_metadata.json"
    v1_meta = read_index_metadata_dict(v1_dir)
    assert len(v1_meta["node_types"]) == 2
    assert v1_meta["timestamp_unit"] == "seconds"


def test_v2_metadata_resolution_fails_closed_on_inconsistent_or_orphan_files(
    tmp_path: Path,
) -> None:
    # 1. v2 stub without companion index_metadata.v2.json
    missing_v2 = tmp_path / "missing_v2"
    missing_v2.mkdir()
    (missing_v2 / "index_metadata.json").write_text(json.dumps(_v2_stub()))
    with pytest.raises(ValueError, match="missing companion"):
        resolve_index_metadata_path(missing_v2)
    with pytest.raises(ValueError, match="missing companion"):
        read_index_metadata_dict(missing_v2)

    # 2. Orphan index_metadata.v2.json without index_metadata.json
    orphan_only = tmp_path / "orphan_only"
    orphan_only.mkdir()
    (orphan_only / "index_metadata.v2.json").write_text(
        json.dumps(_full_metadata(required_features=["versions/v2"]))
    )
    with pytest.raises(ValueError, match="Orphan"):
        resolve_index_metadata_path(orphan_only)
    with pytest.raises(ValueError, match="Orphan"):
        read_index_metadata_dict(orphan_only)

    # 3. Orphan index_metadata.v2.json paired with a non-stub v1 index_metadata.json
    orphan_v1 = tmp_path / "orphan_v1"
    orphan_v1.mkdir()
    (orphan_v1 / "index_metadata.json").write_text(json.dumps(_full_metadata()))
    (orphan_v1 / "index_metadata.v2.json").write_text(
        json.dumps(_full_metadata(required_features=["versions/v2"]))
    )
    with pytest.raises(ValueError, match="Orphan"):
        resolve_index_metadata_path(orphan_v1)

    # 4. Malformed v2 stub (wrong metadata_file)
    bad_stub = tmp_path / "bad_stub"
    bad_stub.mkdir()
    stub = _v2_stub()
    stub["metadata_file"] = "other.json"
    (bad_stub / "index_metadata.json").write_text(json.dumps(stub))
    (bad_stub / "index_metadata.v2.json").write_text(
        json.dumps(_full_metadata(required_features=["versions/v2"]))
    )
    with pytest.raises(ValueError, match="Malformed v2 metadata stub"):
        resolve_index_metadata_path(bad_stub)

    # 5. Field mismatches on index_build_id, timestamp_unit, required_features
    for field_name, stub_kw, v2_kw in (
        (
            "timestamp_unit",
            {"timestamp_unit": "seconds"},
            {"timestamp_unit": "milliseconds", "required_features": ["versions/v2"]},
        ),
        (
            "index_build_id",
            {"index_build_id": "build-a"},
            {"index_build_id": "build-b", "required_features": ["versions/v2"]},
        ),
        (
            "required_features",
            {"required_features": ["versions/v2"]},
            {"required_features": ["versions/v2", "edge_versions/v1"]},
        ),
    ):
        mismatch = tmp_path / f"mismatch_{field_name}"
        mismatch.mkdir()
        (mismatch / "index_metadata.json").write_text(json.dumps(_v2_stub(**stub_kw)))
        (mismatch / "index_metadata.v2.json").write_text(
            json.dumps(_full_metadata(**v2_kw))
        )
        with pytest.raises(ValueError, match=field_name):
            resolve_index_metadata_path(mismatch)
        with pytest.raises(ValueError, match=field_name):
            read_index_metadata_dict(mismatch)


def test_kumo_core_metadata_readers_use_v2_over_stub(tmp_path: Path) -> None:
    (tmp_path / "index_metadata.json").write_text(
        json.dumps(_v2_stub(timestamp_unit="milliseconds"))
    )
    (tmp_path / "index_metadata.v2.json").write_text(
        json.dumps(
            _full_metadata(
                timestamp_unit="milliseconds",
                required_features=["versions/v2"],
            )
        )
    )

    # metadata.load_diskgraph_schema
    schema = load_diskgraph_schema(str(tmp_path))
    assert schema.table_names == ["items", "users"]
    assert schema.num_nodes_dict == {"users": 10, "items": 20}
    assert schema.pkey_dict == {"users": "user_id", "items": "item_id"}
    assert schema.edge_types == [("orders", "item_id", "items")]

    # stores.DiskgraphFeatureStore._get_ns_per_index_unit
    store = DiskgraphFeatureStore(
        str(tmp_path), {}, {"users": 10, "items": 20}, ["users", "items"]
    )
    assert store._get_ns_per_index_unit() == 1_000_000

    # lightning_data helpers
    runtime_meta = {"graph_index_path": str(tmp_path)}
    assert _num_nodes_for_type(runtime_meta, "items") == 20
    assert _index_np_time_unit(runtime_meta) == "ms"

    # diskgraph_nested_trainer helpers
    loaded = _load_index_metadata(runtime_meta)
    assert loaded["timestamp_unit"] == "milliseconds"
    assert _get_num_nodes_from_index_metadata(runtime_meta, "users") == 10
    assert _edge_types_from_index_metadata(runtime_meta) == [
        ("orders", "item_id", "items")
    ]

    # snapshot.validate_cached_source_times inspects v2 node_types, not the stub.
    validate_cached_source_times(str(tmp_path))
    bad_v2 = _full_metadata(
        timestamp_unit="milliseconds",
        required_features=["versions/v2"],
    )
    bad_v2["node_types"][0]["shards"] = []
    (tmp_path / "index_metadata.v2.json").write_text(json.dumps(bad_v2))
    with pytest.raises(DiskgraphSnapshotError, match="has no usable rows"):
        validate_cached_source_times(str(tmp_path))


# ---------------------------------------------------------------------------
# F3.1: _rhs_has_versioned_features fails closed
# ---------------------------------------------------------------------------


class _ShallowAnchorHarness(ShallowRHSLinkGNNLightningModule):
    """Minimal harness exposing ShallowRHS anchoring methods without torch/PL init."""

    def __init__(
        self,
        *,
        index_path: str | None,
        stage_time_dict: dict[TrainingStage, tuple[int, int]],
        rhs_name: str = "items",
        task_type: TaskType = TaskType.TEMPORAL_LINK_PREDICTION,
    ) -> None:
        self.task_type = task_type
        self.entity_table_names = ("users", rhs_name)

        def _stage_max(stg: TrainingStage) -> torch.Tensor | None:
            rng = stage_time_dict.get(stg)
            return None if rng is None else torch.tensor([rng[1]], dtype=torch.long)

        self._dm = SimpleNamespace(
            feature_store=SimpleNamespace(_index_path=index_path),
            _stage_time_dict=dict(stage_time_dict),
            train_time=_stage_max(TrainingStage.TRAIN),
            val_time=_stage_max(TrainingStage.VAL),
            test_time=_stage_max(TrainingStage.TEST),
            predict_time=_stage_max(TrainingStage.PRED),
        )

    @property
    def rhs_name(self) -> str:
        return self.entity_table_names[1]

    @property
    def datamodule(self):  # type: ignore[override]
        return self._dm


def test_rhs_has_versioned_features_fails_closed_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(_index_path: str) -> str:
        raise RuntimeError("corrupt versions/manifest.json")

    monkeypatch.setitem(
        sys.modules,
        "diskgraph",
        SimpleNamespace(versioned_tables_info=_boom),
    )
    harness = _ShallowAnchorHarness(
        index_path="/fake/index",
        stage_time_dict={TrainingStage.TRAIN: (100, 200)},
    )
    with pytest.raises(RuntimeError, match="corrupt versions/manifest.json"):
        harness._rhs_has_versioned_features()
    # Must NOT have cached False after failure.
    assert getattr(harness, "_rhs_versioned_cache", None) is None

    # Non-DiskGraph feature store (no _index_path) is safely treated as non-versioned.
    non_dg = _ShallowAnchorHarness(
        index_path=None,
        stage_time_dict={TrainingStage.TRAIN: (100, 200)},
    )
    assert non_dg._rhs_has_versioned_features() is False
    assert table_has_versioned_features(None, "items") is False


# ---------------------------------------------------------------------------
# F3.2: HybridLinkGNNLightningModule.train_step syncs RHS features per batch
# ---------------------------------------------------------------------------


def test_hybrid_train_step_calls_sync_train_rhs_features_before_common_step() -> None:
    calls: list[str] = []

    class _SentinelStop(Exception):
        pass

    module = object.__new__(HybridLinkGNNLightningModule)

    def _fake_sync(batch):
        calls.append("sync")
        assert batch is sentinel_batch

    def _fake_common_step(batch):
        calls.append("common_step")
        raise _SentinelStop()

    module._sync_train_rhs_features_for_batch = _fake_sync  # type: ignore[method-assign]
    module.common_step = _fake_common_step  # type: ignore[method-assign]

    sentinel_batch = SimpleNamespace()
    with pytest.raises(_SentinelStop):
        HybridLinkGNNLightningModule.train_step(module, sentinel_batch, 0)

    assert calls == ["sync", "common_step"]


# ---------------------------------------------------------------------------
# F3.3: Versioned RHS VAL/TEST anchoring uses stage_min (not stage_max)
# ---------------------------------------------------------------------------


def test_shallow_rhs_val_test_anchor_uses_stage_min_when_versioned(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    info_payload = json.dumps({"tables": {"items": {"changed_columns": ["price"]}}})
    monkeypatch.setitem(
        sys.modules,
        "diskgraph",
        SimpleNamespace(versioned_tables_info=lambda _p: info_payload),
    )

    stage_times = {
        TrainingStage.TRAIN: (100, 200),
        TrainingStage.VAL: (300, 500),
        TrainingStage.TEST: (600, 900),
        TrainingStage.PRED: (1000, 1000),
    }
    harness = _ShallowAnchorHarness(
        index_path="/fake/index",
        stage_time_dict=stage_times,
    )

    with caplog.at_level(logging.WARNING):
        assert harness._rhs_feature_anchor_ns(TrainingStage.VAL) == 300
        # Second call for VAL should not spam another warning.
        assert harness._rhs_feature_anchor_ns(TrainingStage.VAL) == 300
        assert harness._rhs_feature_anchor_ns(TrainingStage.TEST) == 600
        assert harness._rhs_feature_anchor_ns(TrainingStage.PRED).item() == 1000

    val_warnings = [r for r in caplog.records if " val " in r.getMessage().lower()]
    test_warnings = [r for r in caplog.records if " test " in r.getMessage().lower()]
    assert len(caplog.records) == 2
    assert len(val_warnings) == 1
    assert len(test_warnings) == 1
    assert "TWO_TOWER" not in val_warnings[0].getMessage()
    assert "single-anchor" in val_warnings[0].getMessage()
    assert "300" in val_warnings[0].getMessage()


def test_shallow_rhs_val_test_anchor_unchanged_when_unversioned(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "diskgraph",
        SimpleNamespace(versioned_tables_info=lambda _p: json.dumps({"tables": {}})),
    )
    stage_times = {
        TrainingStage.VAL: (300, 500),
        TrainingStage.TEST: (600, 900),
    }
    harness = _ShallowAnchorHarness(
        index_path="/fake/index",
        stage_time_dict=stage_times,
    )

    with caplog.at_level(logging.WARNING):
        assert harness._rhs_feature_anchor_ns(TrainingStage.VAL).item() == 500
        assert harness._rhs_feature_anchor_ns(TrainingStage.TEST).item() == 900
    assert not caplog.records


def test_datamodule_rhs_val_test_dataloader_anchors_at_stage_min_when_versioned(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    info_payload = json.dumps({"tables": {"items": {"changed_columns": ["price"]}}})
    monkeypatch.setitem(
        sys.modules,
        "diskgraph",
        SimpleNamespace(versioned_tables_info=lambda _p: info_payload),
    )

    dm = object.__new__(DiskgraphLightningDataModule)
    dm.task_manifest = SimpleNamespace(
        graph_runtime_metadata={"graph_index_path": "/fake/index"},
        target_node_type="items",
    )
    dm._rhs_node_type = "items"
    dm._stage_time_dict = {
        TrainingStage.VAL: (300, 500),
        TrainingStage.TEST: (600, 900),
    }

    captured: list[tuple[int, str]] = []

    def _fake_make_rhs(seed_time, stage: str):
        captured.append((int(seed_time.item()), stage))
        return Mock()

    dm._make_rhs_dataloader = _fake_make_rhs  # type: ignore[method-assign]

    with caplog.at_level(logging.WARNING):
        dm.rhs_val_dataloader()
        dm.rhs_val_dataloader()  # Warn only once per stage.
        dm.rhs_test_dataloader()

    assert captured == [(300, "val"), (300, "val"), (600, "test")]
    assert len(caplog.records) == 2

    # Unversioned graph remains 100% unchanged (uses stage max).
    monkeypatch.setitem(
        sys.modules,
        "diskgraph",
        SimpleNamespace(versioned_tables_info=lambda _p: json.dumps({"tables": {}})),
    )
    dm_unver = object.__new__(DiskgraphLightningDataModule)
    dm_unver.task_manifest = SimpleNamespace(
        graph_runtime_metadata={"graph_index_path": "/fake/index"},
        target_node_type="items",
    )
    dm_unver._rhs_node_type = "items"
    dm_unver._stage_time_dict = {
        TrainingStage.VAL: (300, 500),
        TrainingStage.TEST: (600, 900),
    }
    captured_unver: list[tuple[int, str]] = []
    dm_unver._make_rhs_dataloader = lambda seed_time, stage: captured_unver.append(  # type: ignore[method-assign]
        (int(seed_time.item()), stage)
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        dm_unver.rhs_val_dataloader()
        dm_unver.rhs_test_dataloader()
    assert captured_unver == [(500, "val"), (900, "test")]
    assert not caplog.records


def test_eval_suite_diversity_anchors_at_stage_min_when_rhs_versioned(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    info_payload = json.dumps({"tables": {"items": {"changed_columns": ["cat"]}}})
    monkeypatch.setitem(
        sys.modules,
        "diskgraph",
        SimpleNamespace(versioned_tables_info=lambda _p: info_payload),
    )

    seen_anchors: list[int | None] = []

    class _RecordingFeatureStore(DiskgraphFeatureStore):
        def __init__(self, index_path: str) -> None:
            from kumo_core.features.stores.feature import (
                FeatureStoreTableSchema,
            )

            super().__init__(
                index_path,
                {"items": FeatureStoreTableSchema(mapper_dict={}, pkey_name="id")},
                {"items": 3},
                ["users", "items"],
            )

        def _get_tensor(self, attr):
            seen_anchors.append(self.current_anchor_ns())
            return TensorFrame(
                feat_dict={Stype.categorical: torch.tensor([[0], [1], [0]])},
                col_names_dict={Stype.categorical: ["cat"]},
            )

    fs = _RecordingFeatureStore("/fake/index")
    dm = SimpleNamespace(
        feature_store=fs,
        _stage_time_dict={
            TrainingStage.TRAIN: (100, 200),
            TrainingStage.VAL: (300, 500),
            TrainingStage.TEST: (600, 900),
        },
        train_time=torch.tensor([200]),
        val_time=torch.tensor([500]),
        test_time=torch.tensor([900]),
    )
    module = SimpleNamespace(
        datamodule=dm,
        entity_table_names=("users", "items"),
        task_type=TaskType.TEMPORAL_LINK_PREDICTION,
    )

    store = MetricStore(TaskType.TEMPORAL_LINK_PREDICTION)
    with caplog.at_level(logging.WARNING):
        store.init_metrics(["diversity[cat]@5"], module)  # type: ignore[arg-type]

    assert seen_anchors == [100, 300, 600]
    assert any(" val " in r.getMessage().lower() for r in caplog.records)
    assert any(" test " in r.getMessage().lower() for r in caplog.records)

    # Unversioned RHS keeps legacy stage_max anchors with no warning.
    monkeypatch.setitem(
        sys.modules,
        "diskgraph",
        SimpleNamespace(versioned_tables_info=lambda _p: json.dumps({"tables": {}})),
    )
    seen_anchors.clear()
    caplog.clear()
    store_unver = MetricStore(TaskType.TEMPORAL_LINK_PREDICTION)
    with caplog.at_level(logging.WARNING):
        store_unver.init_metrics(["diversity[cat]@5"], module)  # type: ignore[arg-type]
    assert seen_anchors == [200, 500, 900]
    assert not caplog.records


def test_valid_rhs_node_idx_anchors_at_stage_min_when_versioned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kumo_core.diskgraph.lightning_data import DiskgraphValidRHS
    from kumo_core.train.base_link_module import BaseLinkLightningModule

    info_payload = json.dumps({"tables": {"items": {"changed_columns": ["price"]}}})
    monkeypatch.setitem(
        sys.modules,
        "diskgraph",
        SimpleNamespace(versioned_tables_info=lambda _p: info_payload),
    )

    # Item 0 created at t=100 (<= 300), item 1 created at t=400 (between min=300 and max=500).
    valid_rhs = DiskgraphValidRHS(
        num_rhs_nodes=2,
        unix_start_offset=0,
        unix_end_offset=0,
        create_time=torch.tensor([100, 400], dtype=torch.long),
    )

    # 1. ShallowRHS on_evaluation_start uses _rhs_feature_anchor_ns(stage) == 300
    #    for BOTH valid_rhs_node_idx AND feature_store anchoring.
    harness = _ShallowAnchorHarness(
        index_path="/fake/index",
        stage_time_dict={TrainingStage.VAL: (300, 500)},
    )
    torch.nn.Module.__init__(harness)
    harness._device = torch.device("cpu")
    harness._dm.lp_train_table = valid_rhs
    harness._trainer = SimpleNamespace(datamodule=harness._dm)
    harness.canonical_rhs_node_idx = None
    harness.rhs_emb_mode = SimpleNamespace(use_rhs_feature=True)
    fetched_anchors: list[int | None] = []

    class _AnchorStore:
        def __init__(self) -> None:
            self._index_path = "/fake/index"
            self._cur: int | None = None

        def at_anchor(self, anchor):
            import contextlib

            @contextlib.contextmanager
            def _ctx():
                prev = self._cur
                self._cur = anchor
                try:
                    yield
                finally:
                    self._cur = prev

            return _ctx()

    anchor_store = _AnchorStore()
    harness._dm.feature_store = anchor_store
    harness.rhs_embedding = SimpleNamespace(
        filter=lambda idx: None,
        fetch_feats=lambda fs, name: fetched_anchors.append(fs._cur),
        get_mips_index=lambda: "mips",
    )
    # Bypass BaseLinkLightningModule.on_evaluation_start metrics reset.
    monkeypatch.setattr(
        BaseLinkLightningModule, "on_evaluation_start", lambda self, stage: None
    )
    monkeypatch.setattr(
        type(harness), "device", property(lambda self: self._device)
    )
    monkeypatch.setattr(
        type(harness),
        "lp_train_table",
        property(lambda self: self._dm.lp_train_table),
    )

    harness.on_evaluation_start(TrainingStage.VAL)
    assert harness.valid_rhs_node_idx.tolist() == [0]
    assert fetched_anchors == [300]

    # 2. BaseLinkLightningModule._rhs_valid_at_stage_time (Two-Tower) uses
    #    dm._rhs_eval_seed_time(stage) == 300 so node 1 is also excluded.
    dm = object.__new__(DiskgraphLightningDataModule)
    dm.task_manifest = SimpleNamespace(
        graph_runtime_metadata={"graph_index_path": "/fake/index"},
        target_node_type="items",
    )
    dm._rhs_node_type = "items"
    dm._stage_time_dict = {TrainingStage.VAL: (300, 500)}
    dm._lp_train_table = valid_rhs
    dm._lp_train_table_built = True

    from kumo_core.train.link_gnn_module import LinkGNNLightningModule

    two_tower = object.__new__(LinkGNNLightningModule)
    torch.nn.Module.__init__(two_tower)
    two_tower.task_type = TaskType.TEMPORAL_LINK_PREDICTION
    two_tower.canonical_rhs_node_idx = None
    two_tower._trainer = SimpleNamespace(datamodule=dm)
    monkeypatch.setattr(
        LinkGNNLightningModule, "datamodule", property(lambda self: dm)
    )
    monkeypatch.setattr(
        LinkGNNLightningModule,
        "lp_train_table",
        property(lambda self: dm.lp_train_table),
    )
    monkeypatch.setattr(
        LinkGNNLightningModule,
        "device",
        property(lambda self: torch.device("cpu")),
    )

    valid_tt = two_tower._rhs_valid_at_stage_time(TrainingStage.VAL)
    assert valid_tt is not None and valid_tt.tolist() == [0]


def test_subgraph_collector_fetches_versioned_rhs_per_distinct_seed_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pandas as pd
    from kumo_core.explain.subgraph_collector import _fetch_rhs_df

    # Store returns price = node_id * 1000 + anchor_ns so each (node, ts) is unique.
    seen_calls: list[tuple[int | None, list[int]]] = []

    class _PerAnchorStore(DiskgraphFeatureStore):
        def __init__(self) -> None:
            from kumo_core.features.stores.feature import (
                FeatureStoreTableSchema,
            )

            super().__init__(
                "/fake/index",
                {"items": FeatureStoreTableSchema(mapper_dict={}, pkey_name="id")},
                {"items": 10},
                ["users", "items"],
            )

        def get_tensor_mapper(self, table_name, col_name):
            return SimpleNamespace(
                backward=lambda tensor: pd.Series(tensor.tolist())
            )

        def _get_tensor(self, attr):
            anchor = self.current_anchor_ns()
            idx = attr.index
            seen_calls.append((anchor, idx.tolist()))
            vals = torch.tensor(
                [[int(n) * 1000 + int(anchor or 0)] for n in idx.tolist()],
                dtype=torch.long,
            )
            return TensorFrame(
                feat_dict={Stype.numerical: vals},
                col_names_dict={Stype.numerical: ["price"]},
            )

    fs = _PerAnchorStore()
    # Mixed order of timestamps: row 0 -> (node 2, t=200), row 1 -> (node 1, t=100),
    # row 2 -> (node 2, t=100), row 3 -> (node 1, t=200).
    node_idx = torch.tensor([2, 1, 2, 1], dtype=torch.long)
    per_row_times = torch.tensor([200, 100, 100, 200], dtype=torch.long)

    df = _fetch_rhs_df(
        fs,
        "items",
        node_idx,
        anchor_ns=100,
        per_row_times=per_row_times,
        is_versioned=True,
    )
    assert df["price"].tolist() == [2200, 1100, 2100, 1200]
    assert seen_calls == [(100, [1, 2]), (200, [1, 2])]


def test_shallow_rhs_has_versioned_features_skips_detached_feature_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In lookup-only DiskGraph mode, datamodule._data is None and accessing
    datamodule.feature_store raises RuntimeError. _rhs_has_versioned_features
    must read graph_index_path from task_manifest without touching feature_store.
    """
    seen_paths: list[str] = []

    def _fake_table_has_versioned(index_path: str | None, table: str) -> bool:
        assert index_path is not None
        seen_paths.append(index_path)
        return table == "items" and index_path == "/fake/versioned"

    monkeypatch.setattr(
        "kumo_core.train.shallow_rhs_link_gnn_module."
        "table_has_versioned_features",
        _fake_table_has_versioned,
    )

    class _DetachedDiskgraphDM:
        _data = None
        _stage_time_dict = {
            TrainingStage.VAL: (1000, 2000),
        }
        val_time = 2000

        def __init__(self, index_path: str) -> None:
            self.task_manifest = SimpleNamespace(
                graph_runtime_metadata={"graph_index_path": index_path},
            )

        @property
        def feature_store(self):
            raise RuntimeError(
                "DiskgraphLightningDataModule.data is only populated "
                "when runtime feature access and graph metadata are attached."
            )

    for idx_path, expected_anchor in (
        ("/fake/unversioned", 2000),
        ("/fake/versioned", 1000),
    ):
        mod = _ShallowAnchorHarness(
            index_path=None,
            stage_time_dict={TrainingStage.VAL: (1000, 2000)},
            rhs_name="items",
            task_type=TaskType.TEMPORAL_LINK_PREDICTION,
        )
        mod._dm = _DetachedDiskgraphDM(idx_path)
        assert mod._rhs_feature_anchor_ns(TrainingStage.VAL) == expected_anchor

    assert seen_paths == ["/fake/unversioned", "/fake/versioned"]
