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
from kumo_core.encoders.target.numerical import NumericalTargetEncoder
from kumo_core.explain import subgraph_collector as collector
from kumo_core.train import base_module as base
from kumo_core.train import diskgraph_nested_trainer as nested
from kumo_core.types import TaskType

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
@pytest.mark.parametrize("chunked", [False, True])
def test_evaluation_aggregation(keys: pa.Array, chunked: bool) -> None:
    """Keep keys when evaluation combines outputs from multiple batches."""
    module = SimpleNamespace(compute_metrics=MagicMock(), outputs={})
    values = pa.chunked_array([keys.slice(0, 1), keys.slice(1)]) if chunked else keys
    outputs = [
        {"pkey": values.slice(0, 1), "logits": torch.zeros(1, 1)},
        {"pkey": values.slice(1), "logits": torch.ones(2, 1)},
    ]

    result = base.BaseLightningModule.evaluation_epoch_end(module, "val", outputs)

    assert isinstance(result["pkey"], pa.ChunkedArray)
    assert result["pkey"].combine_chunks().equals(keys)
    assert all(
        chunk.buffers()[-1].address == keys.buffers()[-1].address
        for chunk in result["pkey"].chunks
    )
    assert result["logits"].shape == (3, 1)


@pytest.mark.parametrize("dtype", [pa.int64(), pa.string(), pa.large_string()])
@pytest.mark.parametrize("chunked", [False, True])
def test_evaluation_aggregation_empty_keys(dtype: pa.DataType, chunked: bool) -> None:
    """Preserve key types for empty arrays and chunked arrays during evaluation."""
    keys = pa.chunked_array([], type=dtype) if chunked else pa.array([], type=dtype)
    module = SimpleNamespace(compute_metrics=MagicMock(), outputs={})

    result = base.BaseLightningModule.evaluation_epoch_end(
        module, "val", [{"pkey": keys}]
    )

    assert result["pkey"].type == dtype
    assert len(result["pkey"]) == 0


@pytest.mark.parametrize("keys", KEYS)
@pytest.mark.parametrize("chunked", [False, True])
def test_output_formatter_preserves_key_type(keys: pa.Array, chunked: bool) -> None:
    """Keep nullable strings and large integers exact in evaluation Arrow tables."""
    values = pa.chunked_array([keys.slice(0, 1), keys.slice(1)]) if chunked else keys
    trainer = SimpleNamespace(
        task=SimpleNamespace(task_type=TaskType.REGRESSION),
        encoders=SimpleNamespace(
            target=SimpleNamespace(col_name="TARGET", encoder=object())
        ),
        target_encoder=NumericalTargetEncoder(offset=0.0, scale=1.0),
        datamodule=SimpleNamespace(
            task_manifest=SimpleNamespace(
                train_table_columns={"seed_id_column": "entity_id", "time_column": None}
            )
        ),
        pl_model=SimpleNamespace(loss=None),
    )

    table = nested.DiskgraphNestedTrainer._build_eval_df(
        trainer,
        {
            "pkey": values,
            "target": torch.zeros(len(keys), 1),
            "pred": torch.ones(len(keys), 1),
        },
    )

    assert isinstance(table, pa.Table)
    assert table["entity_id"].combine_chunks().equals(keys)
    assert table.schema.pandas_metadata is None


@pytest.mark.parametrize("keys", KEYS)
@pytest.mark.parametrize("chunked", [False, True])
def test_explainer_output_aggregation(keys: pa.Array, chunked: bool) -> None:
    """Keep Arrow keys when prediction batches are combined for explainers."""
    values = pa.chunked_array([keys.slice(0, 1), keys.slice(1)]) if chunked else keys
    explainer = MagicMock()
    trainer = SimpleNamespace(
        datamodule=object(),
        predict_loop=SimpleNamespace(
            _predictions=[
                [
                    {"pkey": values.slice(0, 1)},
                    {"pkey": values.slice(1)},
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
    assert all(
        chunk.buffers()[-1].address == keys.buffers()[-1].address
        for chunk in outputs["pkey"].chunks
    )


@pytest.mark.parametrize("keys", KEYS)
@pytest.mark.parametrize("chunked", [False, True])
def test_collector_arrow_key_selection(keys: pa.Array, chunked: bool) -> None:
    """Convert keys directly into Arrow-backed columns under the frame contract."""
    graph = geometric.HeteroData()
    values = pa.chunked_array([keys.slice(0, 1), keys.slice(1)]) if chunked else keys
    for name in ("entity", "neighbor"):
        graph[name].pkey = values
        graph[name].n_id = torch.arange(3)
        graph[name].tf = SimpleNamespace()
    graph["entity"].input_id = torch.arange(3)
    graph["entity"].batch_size = 1
    graph["entity", "neighbor_id", "neighbor"].edge_index = torch.tensor(
        [[0, 1], [2, 0]]
    )
    store = MagicMock()
    store.table_names = ["entity", "neighbor"]
    store.get_pkey_name.side_effect = {"entity": "entity_id", "neighbor": "id"}.get
    store.get_time_col_name.return_value = None
    schema = MagicMock()
    schema.get_foreign_keys.side_effect = lambda name: (
        [("neighbor_id", "neighbor")] if name == "entity" else []
    )
    formatter = MagicMock()
    instance = SimpleNamespace(formats=["csv"], format_csv=formatter)
    features = pa.table({"value": [1.0, 2.0, 3.0]}).to_pandas()

    with (
        patch.object(collector, "_tf_to_df", return_value=features),
        patch.object(
            collector, "_set_column_values", wraps=collector._set_column_values
        ) as assign,
    ):
        collector.SubgraphCollector._collect_batch(
            instance,
            graph,
            SimpleNamespace(),
            SimpleNamespace(data=(store, schema)),
            {"logits": torch.zeros(1)},
            collector.TrainingStage.PRED,
            0,
        )

    frame = formatter.call_args.args[2]["entity"]
    assert isinstance(frame, collector.pd.DataFrame)
    assert frame["entity_id"].dtype == collector.pd.ArrowDtype(keys.type)
    column = pa.Table.from_pandas(frame[["entity_id"]]).column("entity_id")
    assert column.combine_chunks().equals(keys)
    assert column.chunk(0).buffers()[-1].address == keys.buffers()[-1].address
    assert frame["neighbor_id"].tolist() == [keys[2].as_py(), keys[0].as_py(), -1]
    seeds = formatter.call_args.args[1]
    assert isinstance(seeds, (pa.Array, pa.ChunkedArray))
    assert seeds.to_pylist() == keys.slice(0, 1).to_pylist()
    first_chunk = seeds.chunk(0) if isinstance(seeds, pa.ChunkedArray) else seeds
    assert first_chunk.buffers()[-1].address == keys.buffers()[-1].address
    assert assign.call_count == 1
    assigned_keys = assign.call_args.args[3]
    assert isinstance(assigned_keys, (pa.Array, pa.ChunkedArray))
    assert assigned_keys.to_pylist() == keys.take([2, 0]).to_pylist()


@pytest.mark.parametrize("keys", KEYS)
def test_historical_items_preserves_arrow_dataframe_keys(keys: pa.Array) -> None:
    """Keep exact primary keys when row features would coerce integers to float."""
    frame = pa.table({"id": keys}).to_pandas(types_mapper=collector.pd.ArrowDtype)
    frame["value"] = [1.0, 2.0, 3.0]
    frame["category"] = [2**53 + 1, 2**53 + 3, 2**53 + 5]
    store = MagicMock()
    store.get_pkey_name.return_value = "id"
    store.get_time_col_name.return_value = None
    store.get_tensor_mapper.return_value.stype = collector.Stype.numerical
    instance = SimpleNamespace(
        root_dir="/unused",
        _idx=0,
        target_to_entity_paths=[[], [("entity", "rel", "history")]],
    )
    with (
        patch.object(
            collector,
            "get_target_rhs_id",
            return_value=(torch.arange(3), torch.zeros(3, dtype=torch.long)),
        ),
        patch.object(collector.fsutil, "makedirs"),
        patch.object(collector, "save_json") as save,
    ):
        collector.SubgraphCollector.format_historical_items(
            instance,
            geometric.HeteroData(),
            pa.array(["seed"]),
            {"history": frame},
            collector.TrainingStage.PRED,
            store,
        )

    nodes = save.call_args.args[0].nodes
    assert [node.id for node in nodes] == keys.to_pylist()
    assert [node.cols[1].value for node in nodes] == [2**53 + 1, 2**53 + 3, 2**53 + 5]


@pytest.fixture
def auto_setup_kumo_backend() -> bool:
    """Keep adapter and consumer tests independent of external services."""
    return False


@pytest.mark.parametrize(
    "keys",
    [
        pa.array(["left-a", None]),
        pa.array([-7, None], type=pa.int32()),
        pa.array([2**53 + 3, None], type=pa.uint64()),
        pa.array([2**53 + 3, None], type=pa.int64()),
        pa.array([2**63 + 11, None], type=pa.uint64()),
    ],
)
@pytest.mark.parametrize("neighbors", [1, 2])
@pytest.mark.parametrize("emit_embeddings", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_link_prediction_arrow_keys(
    keys: pa.Array,
    neighbors: int,
    emit_embeddings: bool,
    chunked: bool,
) -> None:
    """Keep nullable link anchors exact in recommendation and embedding rows."""
    values = pa.chunked_array([keys.slice(0, 1), keys.slice(1)]) if chunked else keys
    result = nested._build_ttng_lp_chunk_output(
        {
            "pkey": values,
            "target": torch.zeros(2, neighbors, dtype=torch.long),
            "score": torch.full((2, neighbors), 0.9),
            "lhs_embedding": torch.ones(2, 3),
        },
        rhs_node_ids=np.array([0]),
        rhs_pk_arr=pa.array(["right-a"]),
        lhs_fkey_name="ENTITY",
        time_col="TIMESTAMP",
        ignore_time_col=True,
        job_start_time=None,
        emit_predictions=True,
        emit_embeddings=emit_embeddings,
        lhs_table="left",
        rhs_table="right",
        embedding_extra_fields=set(),
    )

    expected = keys.take(np.repeat(np.arange(2), neighbors))
    assert result.table.column("ENTITY").combine_chunks().equals(expected)
    if emit_embeddings:
        assert result.embedding is not None
        assert result.embedding.column("ID").type == pa.string()
        assert (
            result.embedding.column("ID")
            .combine_chunks()
            .equals(keys.cast(pa.string()))
        )
        assert result.embedding.column("EMBEDDING").to_pylist() == [[1.0] * 3] * 2
    else:
        assert result.embedding is None


@pytest.mark.parametrize("keys", KEYS)
@pytest.mark.parametrize("chunked", [False, True])
def test_set_column_values_arrow_keys(keys: pa.Array, chunked: bool) -> None:
    """Preserve nulls, placeholders, and last-write behavior for Arrow keys."""
    frame = collector.pd.DataFrame({"neighbor_id": [-1, -1, -1]})
    values = pa.chunked_array([keys.slice(0, 1), keys.slice(1)]) if chunked else keys

    collector._set_column_values(
        frame, "neighbor_id", np.array([1, 0, 1], dtype=np.int64), values
    )

    assert frame["neighbor_id"].tolist() == [None, keys[2].as_py(), -1]
    assert frame["neighbor_id"].dtype == object


@pytest.mark.parametrize("keys", KEYS)
@pytest.mark.parametrize("chunked", [False, True])
def test_nested_json_formats_arrow_seed_entities(keys: pa.Array, chunked: bool) -> None:
    """Materialize exact nullable seed scalars only when constructing JSON output."""
    graph = geometric.HeteroData()
    graph["entity"].pkey = keys
    graph["entity"].n_id = torch.arange(3)
    graph["entity"].input_id = torch.arange(3)
    graph["entity"].batch_size = 3
    graph["entity"].batch = torch.arange(3)
    graph["entity"].num_sampled_nodes = [3]
    frame = pa.table({"id": keys}).to_pandas(types_mapper=collector.pd.ArrowDtype)
    frame["value"] = [1.0, 2.0, 3.0]
    store = MagicMock()
    store.get_pkey_name.return_value = "id"
    store.get_time_col_name.return_value = None
    store.get_tensor_mapper.return_value.stype = collector.Stype.numerical
    schema = MagicMock()
    schema.get_foreign_keys.return_value = []
    instance = SimpleNamespace(
        root_dir="/unused",
        _idx=0,
        max_num_facts=16,
        task_type=collector.TaskType.BINARY_CLASSIFICATION,
    )
    seeds = pa.chunked_array([keys.slice(0, 1), keys.slice(1)]) if chunked else keys

    with (
        patch.object(collector.fsutil, "makedirs"),
        patch.object(collector, "save_json") as save,
    ):
        collector.SubgraphCollector.format_subgraph_json(
            instance,
            graph,
            seeds,
            {"entity": frame},
            {},
            collector.TrainingStage.PRED,
            store,
            schema,
            SimpleNamespace(),
        )

    nested = [call.args[0] for call in save.call_args_list[::2]]
    assert [subgraph.id for subgraph in nested] == keys.to_pylist()
    graphs = [call.args[0] for call in save.call_args_list[1::2]]
    assert [
        subgraph.subgraph_store.nodes[index].pkey
        for index, subgraph in enumerate(graphs)
    ] == keys.to_pylist()
