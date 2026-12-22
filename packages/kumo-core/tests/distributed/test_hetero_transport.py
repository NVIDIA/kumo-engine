# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct HeteroData transport using Ray's registered CPU tensor codec."""

import gc
from collections.abc import Iterator
from dataclasses import replace
from types import ModuleType
from typing import cast
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from kumo_core.diskgraph.batch_contract import SamplingContractError
from kumo_core.diskgraph.ray_sampling import (
    RayRuntimeIndex,
    ReplicaConfig,
    _SamplerReplica,
)
from kumoapi.typing import Stype
from torch_frame import TensorFrame
from torch_frame.data import MultiEmbeddingTensor, MultiNestedTensor
from torch_geometric.data import HeteroData


def _graph() -> HeteroData:
    graph = HeteroData()
    node = graph["nodes"]
    node.n_id = torch.tensor([11, 12], dtype=torch.int64)
    node.batch = torch.tensor([0, 1], dtype=torch.int64)
    node.y = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    node.batch_size = 2
    node.num_sampled_nodes = [2, 0]
    node.pkey = np.empty(0, dtype=object)
    node.tf = TensorFrame(
        {
            Stype.numerical: torch.tensor([[1.5], [float("nan")]], dtype=torch.float32),
            Stype.categorical: torch.tensor([[1], [0]], dtype=torch.int64),
            Stype.timestamp: torch.arange(32, dtype=torch.float64).reshape(2, 1, 16),
            Stype.text: MultiNestedTensor(
                num_rows=2,
                num_cols=1,
                values=torch.tensor([3, 4, 5]),
                offset=torch.tensor([0, 2, 3]),
            ),
            Stype.sequence: MultiEmbeddingTensor(
                num_rows=2,
                num_cols=1,
                values=torch.arange(6, dtype=torch.float32).reshape(2, 3),
                offset=torch.tensor([0, 3]),
            ),
            Stype.multicategorical: MultiNestedTensor(
                num_rows=2,
                num_cols=1,
                values=torch.tensor([1, 2], dtype=torch.int64),
                offset=torch.tensor([0, 2, 2], dtype=torch.int64),
            ),
        },
        {
            kind: [kind.value]
            for kind in (
                Stype.numerical,
                Stype.categorical,
                Stype.timestamp,
                Stype.multicategorical,
                Stype.text,
                Stype.sequence,
            )
        },
        num_rows=2,
    )
    edge = graph["nodes", "connects", "nodes"]
    edge.edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    edge.num_sampled_edges = [2]
    return graph


def _assert_graph(actual: HeteroData, expected: HeteroData) -> None:
    assert actual.node_types == expected.node_types
    assert actual.edge_types == expected.edge_types
    for name in expected.node_types:
        one, two = actual[name], expected[name]
        assert one.batch_size == two.batch_size
        assert one.num_sampled_nodes == two.num_sampled_nodes
        for key in ("n_id", "batch", "y"):
            torch.testing.assert_close(one[key], two[key], equal_nan=True)
        assert one.tf.col_names_dict == two.tf.col_names_dict
        for kind, value in two.tf.feat_dict.items():
            if isinstance(value, (MultiNestedTensor, MultiEmbeddingTensor)):
                torch.testing.assert_close(one.tf.feat_dict[kind].values, value.values)
                torch.testing.assert_close(one.tf.feat_dict[kind].offset, value.offset)
            else:
                torch.testing.assert_close(
                    one.tf.feat_dict[kind], value, equal_nan=True
                )
    for key in expected.edge_types:
        torch.testing.assert_close(actual[key].edge_index, expected[key].edge_index)
        assert actual[key].num_sampled_edges == expected[key].num_sampled_edges


@pytest.fixture(scope="module")
def tensor_ray() -> Iterator[ModuleType]:
    """Start an isolated runtime without changing the receiver's tensor codec."""
    ray = pytest.importorskip("ray")
    ray.init(num_cpus=1, include_dashboard=False, object_store_memory=100 * 1024**2)
    try:
        yield ray
    finally:
        ray.shutdown()


def _round_trip(ray: ModuleType, graph: HeteroData) -> HeteroData:
    """Use sender-only registration and forbid Torch storage loads on receipt."""

    def send(value: HeteroData) -> HeteroData:
        from kumo_core.ray_tensor_serialization import register_ray_tensor_serializer

        register_ray_tensor_serializer()
        return value

    reference = ray.remote(send).remote(graph)
    with patch(
        "torch.storage._load_from_bytes",
        side_effect=AssertionError("legacy tensor decode"),
    ):
        result = ray.get(reference)
    assert isinstance(result, HeteroData)
    return result


def test_graph_values_and_lifetime_without_custom_metadata(
    tensor_ray: ModuleType,
) -> None:
    """Ray restores TensorFrame, ragged features, graph attributes and tensor aliases."""
    from datetime import date

    graph = _graph()
    graph.shared = graph["nodes"].n_id
    graph["nodes"].description = {"created": date(2026, 1, 1)}
    graph["nodes", "connects", "nodes"].score = torch.ones(2)
    result = _round_trip(tensor_ray, graph)
    _assert_graph(result, graph)
    assert result.shared is result["nodes"].n_id
    assert result["nodes"].description == graph["nodes"].description
    torch.testing.assert_close(
        result["nodes", "connects", "nodes"].score, torch.ones(2)
    )
    del graph
    gc.collect()
    assert result.shared.tolist() == [11, 12]


@pytest.mark.parametrize(
    "dtype", [torch.bool, torch.float16, torch.bfloat16, torch.complex64]
)
def test_graph_tensor_dtypes_scalars_and_empty_shapes(
    tensor_ray: ModuleType, dtype: torch.dtype
) -> None:
    """Tensor metadata handles scalar/empty tensors and non-NumPy dtypes."""
    graph = _graph()
    graph["nodes"].special = torch.tensor([0, 1], dtype=dtype)
    graph["nodes"].scalar = torch.tensor(1, dtype=dtype)
    graph["nodes"].empty = torch.empty((0, 3), dtype=dtype)
    result = _round_trip(tensor_ray, graph)
    for name in ("special", "scalar", "empty"):
        torch.testing.assert_close(result["nodes"][name], graph["nodes"][name])


def test_views_transmit_only_logical_tensor_storage(tensor_ray: ModuleType) -> None:
    """Distinct views never serialize their entire larger backing allocation."""
    graph = _graph()
    storage = torch.arange(67 * 1024)
    for index in range(67):
        graph["nodes"][f"feature_{index}"] = storage[index * 1024 : (index + 1) * 1024]
    graph["nodes"].strided = torch.arange(8).reshape(2, 4)[:, ::2]
    result = _round_trip(tensor_ray, graph)
    for index in range(67):
        received = result["nodes"][f"feature_{index}"]
        assert (
            received.untyped_storage().nbytes()
            == received.numel() * received.element_size()
        )
        torch.testing.assert_close(received, graph["nodes"][f"feature_{index}"])
    torch.testing.assert_close(result["nodes"].strided, graph["nodes"].strided)


def test_actor_returns_the_encoder_graph_without_packing() -> None:
    """Actor encoding preserves the graph and tensor objects until Ray serializes them."""
    from tests.distributed.test_ray_sampling import _batch, _config, _request

    request = _request()
    expected = _graph()
    encoder = Mock(return_value=expected)
    replica = object.__new__(_SamplerReplica)
    replica.config = replace(_config(), batch_encoder=encoder)
    replica.index, replica.contexts = Mock(), []
    raw = _batch(request)
    context = Mock()
    context.sample_request.return_value = raw
    replica.index.iter.return_value = context, 2
    assert replica.sample(request) is expected
    encoder.assert_called_once_with(raw)


def test_replica_registers_codec_before_opening_native_index() -> None:
    """Actual sender initialization opts into the public Ray serializer API."""
    from tests.distributed.test_ray_sampling import _config

    index = Mock()
    index._tables = {}
    with (
        patch.object(ReplicaConfig, "verify"),
        patch("diskgraph.RuntimeIndex", return_value=index),
        patch(
            "kumo_core.diskgraph.ray_sampling.register_ray_tensor_serializer"
        ) as register,
    ):
        _SamplerReplica(_config())
    register.assert_called_once_with()
    index._resolve.assert_called_once_with()


def test_reference_client_accepts_graph_and_rejects_raw_batch() -> None:
    """The reference client delivers HeteroData without an unpacking step."""
    from tests.distributed.test_ray_sampling import _batch, _request

    request = _request()
    graph = _graph()
    client = object.__new__(RayRuntimeIndex)
    with patch.object(client, "_receive", return_value=graph):
        assert client._sample(request) is graph
    with (
        patch.object(client, "_receive", return_value=_batch(request)),
        pytest.raises(SamplingContractError, match="HeteroData"),
    ):
        client._sample(request)


def test_receiving_graph_does_not_change_trainer_serialization(
    tensor_ray: ModuleType,
) -> None:
    """Sampler-only registration leaves unrelated trainable tensors supported."""
    _round_trip(tensor_ray, _graph())
    tensor = torch.ones(2, requires_grad=True)
    received = tensor_ray.get(tensor_ray.put(tensor))
    assert received.requires_grad
    torch.testing.assert_close(received, tensor)


def test_received_mutations_do_not_change_ray_objects(tensor_ray: ModuleType) -> None:
    """Plasma-sized tensors are private across repeated reads of a live object."""

    def send() -> HeteroData:
        """Create a tensor payload large enough to use Ray's object store."""
        from kumo_core.ray_tensor_serialization import register_ray_tensor_serializer

        register_ray_tensor_serializer()
        graph = HeteroData()
        graph["nodes"].x = torch.arange(256 * 1024, dtype=torch.float32)
        graph["nodes"].y = torch.tensor([0, 1])
        graph.shared = graph["nodes"].x
        return graph

    reference = tensor_ray.remote(send).remote()
    with patch(
        "torch.storage._load_from_bytes", side_effect=AssertionError("Torch pickle")
    ):
        first = tensor_ray.get(reference)
        first["nodes"].x.zero_()
        first["nodes"].y.fill_(7)
        second = tensor_ray.get(reference)
    assert first.shared is first["nodes"].x
    assert torch.count_nonzero(first.shared) == 0
    torch.testing.assert_close(second["nodes"].x, torch.arange(256 * 1024).float())
    assert second["nodes"].y.tolist() == [0, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pin_memory", [False, True])
def test_remote_loader_decodes_pinned_tensors_before_collation(
    tensor_ray: ModuleType, pin_memory: bool
) -> None:
    """Exercise the Ray receive thread, loader opt-out, and CUDA transfer hook."""
    from diskgraph.runtime_batch import RuntimeBatch
    from kumo_core.diskgraph.batch_contract import BatchRequest
    from kumo_core.diskgraph.lightning_data import (
        DiskgraphLightningDataModule,
        RemoteDataLoader,
    )
    from kumo_core.diskgraph.ray_sampling import RayBackendConfig, SamplerActor
    from kumo_core.ray_tensor_serialization import register_ray_tensor_serializer
    from tests.distributed.test_remote_loader import _Source

    class Replica:
        """Sample a minimal graph using the ordinary tensor codec."""

        def __init__(self) -> None:
            register_ray_tensor_serializer()

        def sample(self, request: BatchRequest) -> HeteroData:
            """Return independent tensor fields for the requested seed."""
            graph = HeteroData()
            graph["nodes"].x = torch.tensor(request.seed_ids)
            graph["nodes"].y = torch.tensor([17])
            return graph

        def drain(self) -> None:
            """Acknowledge preceding requests before loader shutdown."""

    def collate(graph: RuntimeBatch | HeteroData) -> HeteroData:
        assert isinstance(graph, HeteroData)
        assert graph["nodes"].x.is_pinned() is pin_memory
        assert graph["nodes"].y.is_pinned() is pin_memory
        return graph

    actor = tensor_ray.remote(Replica).remote()
    config = RayBackendConfig((cast(SamplerActor, actor),), "task", 42, 1)
    module = object.__new__(DiskgraphLightningDataModule)
    module.pin_memory = pin_memory
    try:
        with RemoteDataLoader(
            _Source(config, count=1), collate_fn=collate, pin_memory=pin_memory
        ) as loader:
            (batch,) = loader
            x, y = batch["nodes"].x, batch["nodes"].y
            assert x.untyped_storage().data_ptr() != y.untyped_storage().data_ptr()
            if pin_memory:
                with patch.object(
                    HeteroData, "to", autospec=True, side_effect=HeteroData.to
                ) as to:
                    received = module.transfer_batch_to_device(
                        batch, torch.device("cuda"), 0
                    )
                to.assert_called_once_with(
                    batch, torch.device("cuda"), non_blocking=True
                )
                assert received["nodes"].y.is_cuda
                torch.testing.assert_close(
                    received["nodes"].y.cpu(), torch.tensor([17])
                )
    finally:
        tensor_ray.kill(actor, no_restart=True)
