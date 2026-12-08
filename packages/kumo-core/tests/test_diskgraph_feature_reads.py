# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import pickle
import sys
from types import SimpleNamespace
from unittest.mock import Mock, mock_open, patch

import numpy as np
import pyarrow as pa
import pytest
import torch
from kumo_core.diskgraph.stores import DiskgraphFeatureStore
from kumo_core.encoders.config import EncodersConfig
from kumo_core.modeling.retrieval.rhs_embedding import RHSEmbedding
from kumoapi.encoder import NAStrategy, Numerical
from kumoapi.model_plan import RHSEmbeddingMode
from kumoapi.typing import Stype
from torch_frame import TensorFrame


@pytest.fixture(autouse=True)
def mock_native_sampler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock the native module; these tests exercise the Python store boundary."""
    monkeypatch.setitem(sys.modules, "diskgraph", SimpleNamespace(SamplerEngine=Mock()))


@pytest.fixture
def store() -> DiskgraphFeatureStore:
    """Return a metadata-only store with mocked snapshot files."""
    metadata = json.dumps(
        {
            "node_types": [
                {
                    "name": "items",
                    "max_id": 5,
                    "primary_key_map": {"column": "id"},
                }
            ]
        }
    )
    with patch("builtins.open", mock_open(read_data=metadata)):
        return DiskgraphFeatureStore.for_explain(
            index_path="/snapshot",
            encoders=EncodersConfig({"items": {"value": Numerical()}}),
            entity_table_names=["items"],
            time_col_dict={"items": "created_at"},
            end_time_col_dict={"items": "ended_at"},
        )


def test_metadata_and_lazy_engine(store: DiskgraphFeatureStore) -> None:
    """Construction loads metadata without creating a native engine."""
    assert store._engine is None
    assert store.table_names == ["items"]
    assert store.entity_table_names == ["items"]
    assert store.train_table_name is None
    assert store.get_tensor_size("items", "tf") == (6,)
    assert store.get_pkey_name("items") == "id"
    assert store.get_time_col_name("items") == "created_at"
    assert store.get_end_time_col_name("items") == "ended_at"


@pytest.mark.parametrize("max_id", [None, -1])
def test_empty_table_metadata(max_id: int | None) -> None:
    """Empty tables keep their size without an in-memory fallback."""
    metadata = json.dumps(
        {
            "node_types": [
                {
                    "name": "items",
                    "max_id": max_id,
                    "primary_key_map": {"column": "id"},
                }
            ]
        }
    )
    with patch("builtins.open", mock_open(read_data=metadata)):
        empty_store = DiskgraphFeatureStore.for_explain(
            index_path="/snapshot",
            encoders=EncodersConfig(),
            entity_table_names=["items"],
        )
    assert empty_store.get_tensor_size("items", "tf") == (0,)
    assert len(empty_store["items", "pkey", :]) == 0


def test_primary_key_order_and_engine_reuse(store: DiskgraphFeatureStore) -> None:
    """Indexed lookups preserve request order and share one lazy engine."""
    batch = pa.record_batch({"id": ["item-4", "item-1", "item-4"]})
    engine = Mock()
    engine.fetch_features.return_value = [{"type": "feature", "batch": batch}]
    with patch("diskgraph.SamplerEngine", return_value=engine) as constructor:
        for _ in range(2):
            result = store["items", "pkey", torch.tensor([4, 1, 4])]
            np.testing.assert_array_equal(result, ["item-4", "item-1", "item-4"])
    constructor.assert_called_once_with("/snapshot")
    engine.fetch_features.assert_called_with(
        [
            {
                "node_type": "items",
                "node_ids": [4, 1, 4],
                "feature_names": ["id"],
            }
        ]
    )


def test_tensor_frame_read(store: DiskgraphFeatureStore) -> None:
    """Encoded features retain the order and row count of the requested nodes."""
    engine = Mock()
    engine.fetch_features.return_value = [
        {
            "type": "feature",
            "batch": pa.record_batch({"value": [4.0, 1.0]}),
        }
    ]
    with patch("diskgraph.SamplerEngine", return_value=engine):
        result = store["items", "tf", torch.tensor([4, 1])]
    assert isinstance(result, TensorFrame)
    assert result.num_rows == 2
    values = next(iter(result.feat_dict.values()))
    torch.testing.assert_close(values.flatten(), torch.tensor([4.0, 1.0]))


@pytest.mark.parametrize(
    "mode",
    [
        RHSEmbeddingMode.FEATURE,
        RHSEmbeddingMode.SHALLOW_FEATURE,
        RHSEmbeddingMode.FUSION,
    ],
)
@pytest.mark.parametrize("filtered", [False, True])
def test_rhs_feature_prefetch(
    store: DiskgraphFeatureStore,
    mode: RHSEmbeddingMode,
    filtered: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RHS modes fetch and cache indexed DiskGraph features across chunks."""
    monkeypatch.setattr("kumo_core.modeling.retrieval.rhs_embedding.FS_BATCH_SIZE", 1)
    model = RHSEmbedding(
        emb_mode=mode,
        num_nodes=6,
        embedding_dim=4,
        encoder_dict={"value": Numerical(na_strategy=NAStrategy.ZERO)},
    )
    node_ids = [4, 1] if filtered else list(range(6))
    if filtered:
        model.filter(torch.tensor(node_ids))
    engine = Mock()
    engine.fetch_features.side_effect = [
        [{"type": "feature", "batch": pa.record_batch({"value": [float(node)]})}]
        for node in node_ids
    ]
    with patch("diskgraph.SamplerEngine", return_value=engine):
        model.fetch_feats(store, "items")
        if not filtered:
            model.fetch_feats(store, "items")

    assert model._feats is not None
    assert all(features.size(0) == len(node_ids) for features in model._feats)
    assert model._filtered_feats is filtered
    assert [
        call.args[0][0]["node_ids"] for call in engine.fetch_features.call_args_list
    ] == [[node] for node in node_ids]


@pytest.mark.parametrize("attribute", ["time", "end_time"])
def test_temporal_read_nanoseconds(
    store: DiskgraphFeatureStore,
    attribute: str,
) -> None:
    """Second-resolution timestamps are normalized to nanoseconds."""
    column = "created_at" if attribute == "time" else "ended_at"
    engine = Mock()
    engine.fetch_features.return_value = [
        {
            "type": "feature",
            "batch": pa.record_batch({column: pa.array([123, 456], pa.timestamp("s"))}),
        }
    ]
    with patch("diskgraph.SamplerEngine", return_value=engine):
        result = store["items", attribute, torch.tensor([4, 1])]
    torch.testing.assert_close(result, torch.tensor([123, 456]) * 1_000_000_000)


def test_full_primary_keys_are_chunked(store: DiskgraphFeatureStore) -> None:
    """Full-table reads preserve keys across engine request boundaries."""
    store._diskgraph_num_nodes["items"] = 50_001
    engine = Mock()
    engine.fetch_features.side_effect = [
        [{"type": "feature", "batch": pa.record_batch({"id": list(range(50_000))})}],
        [{"type": "feature", "batch": pa.record_batch({"id": [50_000]})}],
    ]
    with patch("diskgraph.SamplerEngine", return_value=engine):
        result = store["items", "pkey", :]
    np.testing.assert_array_equal(result, np.arange(50_001))
    requests = engine.fetch_features.call_args_list
    assert len(requests) == 2
    assert len(requests[0].args[0][0]["node_ids"]) == 50_000
    assert requests[1].args[0][0]["node_ids"] == [50_000]


@pytest.mark.parametrize("attribute", ["tf", "pkey", "time", "end_time"])
def test_empty_read_skips_engine(
    store: DiskgraphFeatureStore,
    attribute: str,
) -> None:
    """Empty node selections keep their schema without invoking DiskGraph."""
    with patch("diskgraph.SamplerEngine") as constructor:
        result = store["items", attribute, torch.empty(0, dtype=torch.long)]
    assert len(result) == 0
    constructor.assert_not_called()


def test_unencoded_table_preserves_row_count(store: DiskgraphFeatureStore) -> None:
    """A table without model features still represents every requested node."""
    store._table_schema_dict["items"].mapper_dict.clear()
    with patch("diskgraph.SamplerEngine") as constructor:
        result = store["items", "tf", torch.tensor([4, 1])]
    assert isinstance(result, TensorFrame)
    assert result.num_rows == 2
    assert result.feat_dict == {}
    constructor.assert_not_called()


def test_pickle_drops_native_engine(store: DiskgraphFeatureStore) -> None:
    """Serialization retains metadata and discards unpicklable native state."""
    store._engine = Mock()
    restored = pickle.loads(pickle.dumps(store))
    assert restored._engine is None
    assert restored.entity_table_names == ["items"]
    assert restored.get_tensor_size("items", "tf") == (6,)
    assert store._engine is not None


@pytest.mark.parametrize("attribute", ["tf", "pkey", "time", "end_time"])
@pytest.mark.parametrize("response", ["no_events", "missing_column"])
def test_missing_reads_preserve_legacy_fallbacks(
    store: DiskgraphFeatureStore,
    attribute: str,
    response: str,
) -> None:
    """Missing events or columns retain the old per-attribute placeholders."""
    engine = Mock()
    engine.fetch_features.return_value = (
        []
        if response == "no_events"
        else [{"type": "feature", "batch": pa.record_batch({"unrequested": [4, 1]})}]
    )
    store._engine = engine

    result = store["items", attribute, torch.tensor([4, 1])]

    if attribute == "tf":
        assert isinstance(result, TensorFrame)
        assert result.num_rows == 0
        assert result.col_names_dict == {Stype.numerical: ["value"]}
    elif attribute == "pkey":
        np.testing.assert_array_equal(result, np.arange(2))
    else:
        torch.testing.assert_close(result, torch.zeros(2, dtype=torch.long))


@pytest.mark.parametrize("attribute", ["tf", "pkey", "time", "end_time"])
def test_partial_responses_preserve_returned_rows(
    store: DiskgraphFeatureStore,
    attribute: str,
) -> None:
    """Skipped node IDs retain the legacy shorter response without raising."""
    column = {
        "tf": "value",
        "pkey": "id",
        "time": "created_at",
        "end_time": "ended_at",
    }[attribute]
    values = (
        pa.array([123], pa.timestamp("s"))
        if attribute in {"time", "end_time"}
        else pa.array([4.0])
    )
    engine = Mock()
    engine.fetch_features.return_value = [
        {"type": "feature", "batch": pa.record_batch({column: values})}
    ]
    store._engine = engine

    result = store["items", attribute, torch.tensor([4, 1])]

    assert len(result) == 1
    if attribute == "tf":
        torch.testing.assert_close(
            next(iter(result.feat_dict.values())).flatten(), torch.tensor([4.0])
        )
    elif attribute == "pkey":
        np.testing.assert_array_equal(result, [4.0])
    else:
        torch.testing.assert_close(result, torch.tensor([123_000_000_000]))


def test_partial_feature_columns_preserve_available_mappers(
    store: DiskgraphFeatureStore,
) -> None:
    """Missing feature columns do not prevent encoding the returned columns."""
    schema = store._table_schema_dict["items"]
    schema.mapper_dict["missing"] = schema.mapper_dict["value"]
    engine = Mock()
    engine.fetch_features.return_value = [
        {"type": "feature", "batch": pa.record_batch({"value": [4.0, 1.0]})}
    ]
    store._engine = engine

    result = store["items", "tf", torch.tensor([4, 1])]

    assert result.num_rows == 2
    assert result.col_names_dict == {Stype.numerical: ["value"]}
    torch.testing.assert_close(
        next(iter(result.feat_dict.values())).flatten(), torch.tensor([4.0, 1.0])
    )


def test_anchored_feature_read_forwards_anchor_time(
    store: DiskgraphFeatureStore,
) -> None:
    """at_anchor forwards anchor_time in index units and restores on exit."""
    engine = Mock()
    engine.fetch_features.return_value = [
        {"type": "feature", "batch": pa.record_batch({"value": [4.0, 1.0]})}
    ]
    store._engine = engine

    anchor_sec = 1_768_000_000
    with store.at_anchor(torch.tensor([anchor_sec * 1_000_000_000])):
        store["items", "tf", torch.tensor([4, 1])]
    assert store._anchor_time_ns is None
    store["items", "tf", torch.tensor([4, 1])]

    first_req = engine.fetch_features.call_args_list[0].args[0][0]
    second_req = engine.fetch_features.call_args_list[1].args[0][0]
    assert first_req["anchor_time"] == anchor_sec
    assert "anchor_time" not in second_req


def test_rhs_feature_prefetch_refetches_when_anchor_changes(
    store: DiskgraphFeatureStore,
) -> None:
    """RHSEmbedding refetches cached features when the PIT anchor advances."""
    model = RHSEmbedding(
        emb_mode=RHSEmbeddingMode.FUSION,
        num_nodes=6,
        embedding_dim=4,
        encoder_dict={"value": Numerical(na_strategy=NAStrategy.ZERO)},
    )
    engine = Mock()
    engine.fetch_features.side_effect = [
        [{"type": "feature", "batch": pa.record_batch({"value": [1.0] * 6})}],
        [{"type": "feature", "batch": pa.record_batch({"value": [9.0] * 6})}],
    ]
    store._engine = engine

    with store.at_anchor(100 * 1_000_000_000):
        model.fetch_feats(store, "items")
        model.fetch_feats(store, "items")  # same anchor -> cached
    with store.at_anchor(200 * 1_000_000_000):
        model.fetch_feats(store, "items")  # new anchor -> refetched

    assert engine.fetch_features.call_count == 2
    assert engine.fetch_features.call_args_list[0].args[0][0]["anchor_time"] == 100
    assert engine.fetch_features.call_args_list[1].args[0][0]["anchor_time"] == 200


def test_anchored_feature_store_thread_and_pickle_safety(
    store: DiskgraphFeatureStore,
    tmp_path,
) -> None:
    """Anchors are isolated per thread/context, never pickled, and validate inputs."""
    import pickle
    import threading

    seen: dict[str, int | None] = {}
    barrier = threading.Barrier(2)

    def worker(name: str, anchor_ns: int) -> None:
        with store.at_anchor(anchor_ns):
            barrier.wait()
            seen[name] = store.current_anchor_ns()

    t1 = threading.Thread(target=worker, args=("t1", 111_000_000_000))
    t2 = threading.Thread(target=worker, args=("t2", 222_000_000_000))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert seen == {"t1": 111_000_000_000, "t2": 222_000_000_000}
    assert store.current_anchor_ns() is None

    # Active anchor is not captured by pickling.
    with store.at_anchor(333_000_000_000):
        state = store.__getstate__()
        assert "_anchor_time_ns" not in state
        restored = pickle.loads(pickle.dumps(store))
        assert restored.current_anchor_ns() is None

    # Multi-value tensor anchor with distinct timestamps fails closed.
    with pytest.raises(ValueError, match="single anchor timestamp"):
        with store.at_anchor(torch.tensor([100, 200])):
            pass
    # Repeated identical values are accepted.
    with store.at_anchor(torch.tensor([500, 500])):
        assert store.current_anchor_ns() == 500

    # Strict timestamp_unit lookup supports minutes and rejects unknown units.
    import json

    meta_dir = tmp_path / "idx_min"
    meta_dir.mkdir()
    (meta_dir / "index_metadata.json").write_text(json.dumps({"timestamp_unit": "minutes"}))
    store_min = DiskgraphFeatureStore(
        str(meta_dir),
        store._table_schema_dict,
        store._diskgraph_num_nodes,
        store._entity_table_names,
    )
    assert store_min._get_ns_per_index_unit() == 60_000_000_000

    bad_dir = tmp_path / "idx_bad"
    bad_dir.mkdir()
    (bad_dir / "index_metadata.json").write_text(json.dumps({"timestamp_unit": "fortnights"}))
    store_bad = DiskgraphFeatureStore(
        str(bad_dir),
        store._table_schema_dict,
        store._diskgraph_num_nodes,
        store._entity_table_names,
    )
    with pytest.raises(ValueError, match="Unsupported DiskGraph timestamp_unit"):
        store_bad._get_ns_per_index_unit()


def test_rhs_embedding_forward_invalidates_stale_anchor_cache(
    store: DiskgraphFeatureStore,
) -> None:
    """forward() never serves stale TRAIN-anchored _feats under a new PRED anchor."""
    model = RHSEmbedding(
        emb_mode=RHSEmbeddingMode.FUSION,
        num_nodes=6,
        embedding_dim=4,
        encoder_dict={"value": Numerical(na_strategy=NAStrategy.ZERO)},
    )
    engine = Mock()
    engine.fetch_features.side_effect = [
        [{"type": "feature", "batch": pa.record_batch({"value": [1.0] * 6})}],
        [{"type": "feature", "batch": pa.record_batch({"value": [9.0, 9.0]})}],
    ]
    store._engine = engine

    with store.at_anchor(100 * 1_000_000_000):
        model.fetch_feats(store, "items")
    with store.at_anchor(200 * 1_000_000_000), torch.no_grad():
        out = model(torch.tensor([0, 1]), feature_store=store, table_name="items")
    assert out.shape == (2, 4)
    assert engine.fetch_features.call_count == 2
    assert engine.fetch_features.call_args_list[1].args[0][0]["anchor_time"] == 200


def test_sampler_kwargs_edge_key_roundtrip() -> None:
    """SamplerKwargs preserves leading/trailing '_' and qualified '__events' keys."""
    from kumo_core.io.json import from_json_dict, to_json_dict
    from kumo_core.training.config import SamplerKwargs, _KUMO_EDGE_KEY, _unglue_edge_type_key
    from torch_geometric.sampler.base import NumNeighbors

    assert _unglue_edge_type_key(
        f"ds.tickets__events{_KUMO_EDGE_KEY}rel{_KUMO_EDGE_KEY}ds.groups"
    ) == ("ds.tickets__events", "rel", "ds.groups")

    edge_trailing = ("src_", "rel", "_dst")
    edge_dunder = ("tickets__events", "rev_fk", "tickets")
    cfg = SamplerKwargs(num_neighbors=NumNeighbors({edge_trailing: [4], edge_dunder: [8]}))
    dumped = to_json_dict(cfg)
    assert f"src_{_KUMO_EDGE_KEY}rel{_KUMO_EDGE_KEY}_dst" in dumped["num_neighbors"]["values"]
    assert f"tickets__events{_KUMO_EDGE_KEY}rev_fk{_KUMO_EDGE_KEY}tickets" in dumped["num_neighbors"]["values"]
    restored = from_json_dict(dumped, SamplerKwargs)
    resolved = restored.num_neighbors.get_values([edge_trailing, edge_dunder])
    assert resolved[edge_trailing] == [4]
    assert resolved[edge_dunder] == [8]
