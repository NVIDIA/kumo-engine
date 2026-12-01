# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the patched installed adapter and prediction/evaluation consumers."""

import pickle
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa
import pytest
import torch
import torch_geometric.data as geometric
from kumo_core.diskgraph import runtime_adapter as adapter
from kumo_core.explain import subgraph_collector as collector
from kumo_core.train import base_module as base
from kumo_core.train import diskgraph_nested_trainer as nested

KEYS = [
    pa.array([2**53 + 3, None, -9], type=pa.int64()),
    pa.array([2**63 + 11, None, 9], type=pa.uint64()),
    pa.array(["a", None, "c"], type=pa.string()),
    pa.array(["a", None, "c"], type=pa.large_string()),
]


@pytest.mark.parametrize("keys", KEYS)
def test_adapter_ipc_and_tensor_transfer(keys: pa.Array) -> None:
    """Keep exact Arrow keys through pickle and graph tensor transfer."""
    graph = geometric.HeteroData()
    graph["entity"].n_id = torch.arange(len(keys))
    graph["empty"].n_id = torch.empty(0, dtype=torch.long)
    rows = pa.record_batch({"id": keys})

    adapter._attach_pkeys_and_times(
        graph, {"entity": rows}, {"entity": "id", "empty": "id"}, {}
    )
    restored = pickle.loads(pickle.dumps(graph, protocol=5))
    cpu_buffers = restored["entity"].pkey.buffers()
    restored = restored.to("cpu")

    assert isinstance(restored["entity"].pkey, pa.Array)
    assert restored["entity"].pkey.equals(keys)
    assert restored["entity"].pkey.buffers() == cpu_buffers
    assert restored["entity"].n_id.device.type == "cpu"
    assert restored["empty"].pkey.equals(pa.nulls(0))


def test_training_omits_primary_keys() -> None:
    """Preserve the training path's existing omission of unused keys."""
    graph = geometric.HeteroData()
    graph["entity"].n_id = torch.arange(2)

    adapter._attach_pkeys_and_times(
        graph,
        {"entity": pa.record_batch({"id": [1, 2]})},
        {"entity": "id"},
        {},
        attach_pkeys=False,
    )

    assert "pkey" not in graph["entity"]


@pytest.mark.parametrize("keys", KEYS)
def test_evaluation_aggregation(keys: pa.Array) -> None:
    """Keep keys when evaluation combines outputs from multiple batches."""
    module = SimpleNamespace(compute_metrics=MagicMock(), outputs={})
    outputs = [
        {"pkey": keys.slice(0, 1), "logits": torch.zeros(1, 1)},
        {"pkey": keys.slice(1), "logits": torch.ones(2, 1)},
    ]

    result = base.BaseLightningModule.evaluation_epoch_end(module, "val", outputs)

    assert isinstance(result["pkey"], pa.ChunkedArray)
    assert result["pkey"].combine_chunks().equals(keys)
    assert result["logits"].shape == (3, 1)


@pytest.mark.parametrize("keys", KEYS)
def test_output_formatter_preserves_key_type(keys: pa.Array) -> None:
    """Keep nullable strings and large integers exact at the legacy frame boundary."""
    frame = nested._pkey_frame(pa.chunked_array([keys]), ["entity_id"])

    restored = pa.Table.from_pandas(frame, preserve_index=False).column("entity_id")

    assert restored.combine_chunks().equals(keys)


def test_output_formatter_rejects_multiple_names() -> None:
    """Reject an ambiguous single-array mapping to multiple key columns."""
    with pytest.raises(ValueError, match="one key column"):
        nested._pkey_frame(pa.array([1]), ["first", "second"])


def test_explainer_output_aggregation() -> None:
    """Keep Arrow keys when prediction batches are combined for explainers."""
    keys = pa.array(["first", None, "last"])
    explainer = MagicMock()
    trainer = SimpleNamespace(
        datamodule=object(),
        predict_loop=SimpleNamespace(
            _predictions=[
                [
                    {"pkey": keys.slice(0, 1)},
                    {"pkey": keys.slice(1)},
                ]
            ]
        ),
    )
    module = SimpleNamespace(
        explainers=[explainer], trainer=trainer, _embedding_step_outputs=None
    )

    base.BaseLightningModule.on_predict_end(module)

    outputs = explainer.explain_end.call_args.kwargs["outputs"]
    assert outputs["pkey"].combine_chunks().equals(keys)


@pytest.mark.parametrize("keys", KEYS)
def test_collector_arrow_key_selection(keys: pa.Array) -> None:
    """Keep sampled tables in Arrow until the selected formatter runs."""
    graph = geometric.HeteroData()
    for name, values in (("entity", keys), ("neighbor", keys)):
        graph[name].pkey = values
        graph[name].n_id = torch.arange(3)
        graph[name].tf = SimpleNamespace()
    graph["entity"].input_id = torch.arange(3)
    graph["entity"].batch_size = 1
    graph["entity", "neighbor_id", "neighbor"].edge_index = torch.tensor(
        [[0, 1], [2, 0]]
    )
    feature_store = MagicMock()
    feature_store.table_names = ["entity", "neighbor"]
    names = {"entity": "entity_id", "neighbor": "neighbor_pk"}
    feature_store.get_pkey_name.side_effect = names.get
    feature_store.get_time_col_name.return_value = None
    graph_store = MagicMock()
    graph_store.get_foreign_keys.side_effect = lambda name: (
        [("neighbor_id", "neighbor")] if name == "entity" else []
    )
    formatter = MagicMock()
    instance = SimpleNamespace(
        formats=["csv"],
        task_type=collector.TaskType.BINARY_CLASSIFICATION,
        format_csv=formatter,
    )

    with (
        patch.object(
            collector, "_tf_to_table", return_value=pa.table({"x": [0, 1, 2]})
        ),
        patch.object(
            collector.pd, "DataFrame", side_effect=AssertionError("eager frame")
        ),
        patch.object(
            collector, "keys_to_numpy", side_effect=AssertionError("eager keys")
        ),
    ):
        collector.SubgraphCollector._collect_batch(
            instance,
            graph,
            SimpleNamespace(),
            SimpleNamespace(data=(feature_store, graph_store)),
            {"logits": torch.zeros(1)},
            collector.TrainingStage.PRED,
            0,
        )

    tables = formatter.call_args.args[2]
    assert formatter.call_args.args[1] == keys.slice(0, 1).to_pylist()
    assert isinstance(tables["entity"], pa.Table)
    column = tables["entity"].column("entity_id")
    assert column.combine_chunks().equals(keys)
    assert column.chunk(0).buffers()[-1].address == keys.buffers()[-1].address
    assert "neighbor_id" not in tables["entity"].column_names
    frame = collector._format_collected_table(
        tables["entity"], "entity", graph, feature_store, graph_store
    )
    assert frame.columns.tolist() == ["entity_id", "neighbor_id", "x"]
    assert frame["entity_id"].tolist() == keys.to_pylist()
    assert frame["neighbor_id"].tolist() == [keys[2].as_py(), keys[0].as_py(), -1]


@pytest.mark.parametrize("output_format", ["output", "rfm"])
def test_collector_skips_unused_sampled_tables(output_format: str) -> None:
    """Avoid decoding sampled features for formats that do not consume them."""
    graph = geometric.HeteroData()
    graph["entity"].pkey = pa.array([7])
    graph["entity"].input_id = torch.arange(1)
    graph["entity"].batch_size = 1
    formatter = MagicMock()
    instance = SimpleNamespace(
        formats=[output_format],
        task_type=collector.TaskType.BINARY_CLASSIFICATION,
        format_output=formatter,
        format_rfm=formatter,
    )
    with patch.object(
        collector, "_tf_to_table", side_effect=AssertionError("unused features")
    ):
        collector.SubgraphCollector._collect_batch(
            instance,
            graph,
            SimpleNamespace(),
            SimpleNamespace(data=(MagicMock(), MagicMock())),
            {"logits": torch.zeros(1)},
            collector.TrainingStage.PRED,
            0,
        )
    formatter.assert_called_once()


@pytest.mark.parametrize("keys", KEYS)
def test_format_rhs_tables(keys: pa.Array) -> None:
    """Preserve exact nullable RHS keys and repeated prediction order."""
    indices = pa.table({"node_id": [4, 9, 15], "pkey": keys})
    predictions = pa.table({"value": [20, 10, 20], "id": keys.take([2, 0, 2])})

    lookup, features = collector._format_rhs_tables(indices, predictions, "id")

    assert lookup.index.tolist() == [4, 9, 15]
    assert lookup["id"].tolist() == keys.to_pylist()
    assert features["id"].tolist() == keys.take([2, 0, 2]).to_pylist()
    assert features["value"].tolist() == [20, 10, 20]
    assert collector._format_rhs_tables(None, None, None) == (None, None)
    with pytest.raises(ValueError, match="primary-key name"):
        collector._format_rhs_tables(indices, predictions, None)


def test_decode_features_to_arrow() -> None:
    """Decode feature tensors and retain unsupported columns without a frame."""
    mapper = MagicMock()
    mapper.backward.return_value = pa.array([1.5, None, 3.0]).to_pandas()
    store = MagicMock()
    store.get_tensor_mapper.return_value = mapper
    features = torch.arange(3).reshape(-1, 1)
    tensor_frame = SimpleNamespace(
        feat_dict={"numerical": features},
        col_names_dict={"numerical": ["value"]},
        _unsupported_feat_dict={"raw": pa.array(["a", None, "b"])},
    )

    table = collector._tf_to_table(tensor_frame, "entity", store)

    assert isinstance(table, pa.Table)
    assert table.column("value").to_pylist() == [1.5, None, 3.0]
    assert table.column("raw").to_pylist() == ["a", None, "b"]
    store.get_tensor_mapper.assert_called_once_with("entity", "value")


@pytest.fixture
def auto_setup_kumo_backend() -> bool:
    """Keep adapter and consumer tests independent of external services."""
    return False


@pytest.mark.parametrize(
    "keys",
    [
        pa.array(["left-a", None]),
        pa.array([2**53 + 3, None], type=pa.int64()),
        pa.array([2**63 + 11, None], type=pa.uint64()),
    ],
)
@pytest.mark.parametrize("neighbors", [1, 2])
def test_link_prediction_arrow_keys(keys: pa.Array, neighbors: int) -> None:
    """Keep nullable link anchors exact when repeating recommendation rows."""
    result = nested._build_ttng_lp_chunk_output(
        {
            "pkey": keys,
            "target": torch.zeros(2, neighbors, dtype=torch.long),
            "score": torch.full((2, neighbors), 0.9),
        },
        rhs_node_ids=np.array([0]),
        rhs_pk_arr=np.array(["right-a"]),
        rhs_pk_type=pa.string(),
        lhs_fkey_name="ENTITY",
        time_col="TIMESTAMP",
        ignore_time_col=True,
        job_start_time=None,
        emit_predictions=True,
        emit_embeddings=False,
        lhs_table="left",
        rhs_table="right",
        embedding_extra_fields=set(),
        embedding_ids_as_string=False,
    )
    expected = keys.take(np.repeat(np.arange(2), neighbors))
    assert result.table.column("ENTITY").combine_chunks().equals(expected)


@pytest.mark.parametrize("keys", KEYS)
def test_collector_arrow_rhs_lookup(keys: pa.Array) -> None:
    """Collect repeated RHS predictions without materializing formatting frames."""
    graph = geometric.HeteroData()
    graph["left"].pkey = pa.array(["seed-a", "seed-b"])
    graph["left"].batch_size = 2
    graph["left"].input_id = torch.arange(2)
    feature_store = MagicMock()
    feature_store.get_pkey_name.return_value = "rhs_id"
    feature_store.__getitem__.side_effect = lambda request: (
        keys if request[1] == "pkey" else SimpleNamespace()
    )
    formatter = MagicMock()
    instance = SimpleNamespace(
        formats=["output"],
        task_type=collector.TaskType.STATIC_LINK_PREDICTION,
        format_output=formatter,
    )
    module = SimpleNamespace(entity_table_names=("left", "right"))
    target = torch.tensor([[9, 4], [9, 15]])
    with (
        patch.object(
            collector, "_tf_to_table", return_value=pa.table({"value": [10, 20, 30]})
        ),
        patch.object(
            collector.pd, "DataFrame", side_effect=AssertionError("eager frame")
        ),
    ):
        collector.SubgraphCollector._collect_batch(
            instance,
            graph,
            module,
            SimpleNamespace(data=(feature_store, MagicMock())),
            {"target": target},
            collector.TrainingStage.PRED,
            0,
        )

    index_table, _, predictions = formatter.call_args.args[5:8]
    assert index_table.column("node_id").to_pylist() == [4, 9, 15]
    assert index_table.column("pkey").combine_chunks().equals(keys)
    assert (
        predictions.column("rhs_id").to_pylist() == keys.take([1, 0, 1, 2]).to_pylist()
    )
    assert predictions.column("rhs_id").type == keys.type
    assert predictions.column("value").to_pylist() == [20, 10, 20, 30]


def test_format_collected_table_foreign_key_overwrites() -> None:
    """Preserve missing, null, reverse-edge, and repeated assignment semantics."""
    graph = geometric.HeteroData()
    graph["entity"].n_id = torch.arange(4)
    graph["neighbor"].pkey = pa.array(["a", None, "c"])
    graph["entity", "neighbor_id", "neighbor"].edge_index = torch.tensor(
        [[0, 0, 1], [0, 2, 1]]
    )
    graph["neighbor", "rev_neighbor_id", "entity"].edge_index = torch.tensor([[0], [0]])
    table = pa.table({"id": [10, 11, 12, 13], "value": [1, 2, 3, 4]})
    store = MagicMock()
    store.get_pkey_name.return_value = "id"
    schema = MagicMock()
    schema.get_foreign_keys.return_value = [("neighbor_id", "neighbor")]

    frame = collector._format_collected_table(table, "entity", graph, store, schema)

    assert frame["neighbor_id"].tolist() == ["a", None, -1, -1]
    assert frame["id"].tolist() == [10, 11, 12, 13]


def test_collector_empty_tables_and_timestamps() -> None:
    """Collect typed empty tables and canonical nanosecond times in Arrow."""
    graph = geometric.HeteroData()
    graph["entity"].pkey = pa.array([7])
    graph["entity"].n_id = torch.arange(1)
    graph["entity"].batch_size = 1
    graph["entity"].input_id = torch.arange(1)
    graph["entity"].time = torch.tensor([1_700_000_000_000_000_000])
    graph["empty"].pkey = pa.array([], type=pa.string())
    graph["empty"].n_id = torch.empty(0, dtype=torch.long)
    for name in ("entity", "empty"):
        graph[name].tf = SimpleNamespace(
            feat_dict={}, col_names_dict={}, _unsupported_feat_dict={}
        )
    store = MagicMock()
    store.table_names = ["entity", "empty"]
    store.get_pkey_name.return_value = "id"
    store.get_time_col_name.return_value = "time"
    formatter = MagicMock()
    instance = SimpleNamespace(
        formats=["csv"],
        task_type=collector.TaskType.BINARY_CLASSIFICATION,
        format_csv=formatter,
    )

    collector.SubgraphCollector._collect_batch(
        instance,
        graph,
        SimpleNamespace(),
        SimpleNamespace(data=(store, MagicMock())),
        {"logits": torch.zeros(1)},
        collector.TrainingStage.PRED,
        0,
    )

    tables = formatter.call_args.args[2]
    assert tables["empty"].num_rows == 0
    assert tables["empty"].schema.field("id").type == pa.string()
    assert tables["empty"].schema.field("time").type == pa.timestamp("ns")
    assert tables["entity"].column("time").cast(pa.int64()).to_pylist() == [
        1_700_000_000_000_000_000
    ]


def test_csv_formatter_preserves_seed_order_and_large_keys() -> None:
    """Format Arrow rows into per-seed CSV frames without rounding keys."""
    graph = geometric.HeteroData()
    graph["entity"].n_id = torch.arange(3)
    graph["entity"].batch = torch.tensor([1, 0, 1])
    keys = pa.array([2**63 + 11, None, 2**63 + 12], type=pa.uint64())
    table = pa.table({"id": keys, "value": [1.0, 2.0, 3.0]})
    store = MagicMock()
    store.get_pkey_name.return_value = "id"
    schema = MagicMock()
    schema.get_foreign_keys.return_value = []

    with (
        patch.object(collector.fsutil, "makedirs"),
        patch.object(collector.shutil, "make_archive"),
        patch.object(collector.pd.DataFrame, "to_csv", autospec=True) as write_csv,
    ):
        collector.SubgraphCollector.format_csv(
            SimpleNamespace(root_dir="/unused", _idx=0),
            graph,
            ["seed-a", "seed-b"],
            {"entity": table},
            {"entity": {"value": torch.tensor([0.1, 0.2, 0.3])}},
            collector.TrainingStage.PRED,
            store,
            schema,
        )

    first, second = [call.args[0] for call in write_csv.call_args_list]
    assert first["id"].tolist() == [None]
    assert second["id"].tolist() == [2**63 + 11, 2**63 + 12]
    assert second["value"].tolist() == [1.0, 3.0]
    assert second["value_KUMO_SCORE"].tolist() == pytest.approx([0.1, 0.3])


@pytest.mark.parametrize("keys", KEYS)
def test_link_output_formatter_accepts_arrow_tables(keys: pa.Array) -> None:
    """Format nullable RHS IDs and features only at JSON serialization time."""
    indices = pa.table({"node_id": [4, 9, 15], "pkey": keys})
    predictions = pa.table({"value": [20.0, 10.0], "rhs_id": keys.take([1, 0])})
    store = MagicMock()
    store.get_pkey_name.return_value = "rhs_id"
    store.get_tensor_mapper.return_value.stype = collector.Stype.numerical

    with (
        patch.object(collector.fsutil, "makedirs"),
        patch.object(collector, "save_json") as save,
    ):
        collector.SubgraphCollector.format_output(
            SimpleNamespace(
                root_dir="/unused",
                _idx=0,
                task_type=collector.TaskType.STATIC_LINK_PREDICTION,
            ),
            SimpleNamespace(rhs_name="right"),
            ["seed"],
            {},
            collector.TrainingStage.PRED,
            store,
            indices,
            torch.tensor([[9, 4]]),
            predictions,
        )

    output = save.call_args.args[0]
    assert [node.id for node in output.prediction] == keys.take([1, 0]).to_pylist()
    assert [node.cols[0].value for node in output.prediction] == [20.0, 10.0]
