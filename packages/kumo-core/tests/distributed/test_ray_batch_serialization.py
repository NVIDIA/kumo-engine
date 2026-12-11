# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check packed graph ownership, native metadata, and actual Ray actor delivery."""

from __future__ import annotations

import gc
import io
import pickle
import tempfile
import weakref
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pyarrow as pa
import pytest
import ray
import torch
from kumo_core.diskgraph import ray_batch_serialization as codec
from kumo_core.diskgraph.packed_loader import (
    _copy_packed_tensors,
    _PackedHeteroData,
)
from torch import Tensor
from torch_frame import TensorFrame, stype
from torch_geometric.data import HeteroData


def _graph() -> HeteroData:
    """Create mixed-dtype values, aliases, private edges, and Arrow seed keys."""
    graph = HeteroData()
    graph["node"].x = torch.arange(12, dtype=torch.float32).view(3, 4).t()
    graph["node"].y = torch.arange(4)
    graph["node"].alias = graph["node"].y
    graph["node"].empty = torch.empty(0, 3)
    graph["node"].scalar = torch.tensor(2.0)
    graph["node"].pkey = pa.array(["a", None, "longer key", "d"])
    graph["node"].tf = TensorFrame(
        {stype.numerical: torch.arange(4, dtype=torch.float32).view(4, 1)},
        {stype.numerical: ["feature"]},
    )
    edge = graph["node", "link", "node"]
    edge.edge_index = torch.tensor([[0, 1], [1, 2]])
    edge._orig_edge_index = edge.edge_index[:, ::2]
    graph.transport_metadata = {"graph": graph, "nested": [(graph["node"].y,)]}
    return graph


def test_graph_round_trip_packs_dtypes_and_preserves_metadata() -> None:
    """Restore native graph cycles, TorchFrame, private fields, and tensor aliases."""
    original = _graph()
    original_tensor = original["node"].x
    payload = codec._serialize_batch(original)
    received = codec._deserialize_batch(payload)

    assert isinstance(received, _PackedHeteroData)
    assert len(payload[1]) == len(received._packed_storages) == 2
    assert original["node"].x is original_tensor
    assert received["node"].y is received["node"].alias
    assert received.transport_metadata["graph"] is received
    assert received.transport_metadata["nested"][0][0] is received["node"].y
    assert received["node"].pkey.equals(original["node"].pkey)
    assert received["node"]._parent() is received
    torch.testing.assert_close(received["node"].x, original_tensor)
    torch.testing.assert_close(
        received["node"].tf.feat_dict[stype.numerical],
        original["node"].tf.feat_dict[stype.numerical],
    )
    edge = ("node", "link", "node")
    torch.testing.assert_close(
        received[edge]._orig_edge_index, original[edge]._orig_edge_index
    )
    assert received["node"].empty.shape == (0, 3)
    assert received["node"].scalar.shape == ()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.complex64, torch.bool])
def test_non_numpy_dtype_and_logical_views(dtype: torch.dtype) -> None:
    """Pack logical values without requiring NumPy support for their dtype."""
    graph = HeteroData()
    graph["node"].x = torch.ones(3, dtype=dtype)
    if dtype == torch.complex64:
        graph["node"].x = torch.tensor([1 + 2j, 3 - 4j]).conj()
    received = codec._deserialize_batch(codec._serialize_batch(graph))
    torch.testing.assert_close(received["node"].x, graph["node"].x)


def test_received_buffers_are_writable_and_independent() -> None:
    """Neither writes nor retaining a received graph depend on Ray-owned arrays."""
    payload = codec._serialize_batch(_graph())
    references = [weakref.ref(array) for array, _, _ in payload[1]]
    for array, _, _ in payload[1]:
        array.flags.writeable = False
    del array
    first = codec._deserialize_batch(payload)
    second = codec._deserialize_batch(payload)
    first["node"].y.fill_(99)
    torch.testing.assert_close(second["node"].y, torch.arange(4))
    del payload
    gc.collect()
    assert all(reference() is None for reference in references)


def test_retained_target_does_not_hold_the_full_packed_storage() -> None:
    """Selectively clone metric targets into independently sized storage."""
    graph = codec._deserialize_batch(codec._serialize_batch(_graph()))
    target = _copy_packed_tensors(graph["node"].y, graph)
    assert target.untyped_storage().nbytes() == 4 * target.element_size()
    graph["node"].y.fill_(99)
    torch.testing.assert_close(target, torch.arange(4))


def test_forwarding_packed_graph_does_not_pickle_runtime_storage_records() -> None:
    """A received graph can be forwarded without embedding its entire storage twice."""
    graph = HeteroData()
    graph["node"].x = torch.ones(100000)
    packed = codec._deserialize_batch(codec._serialize_batch(graph))
    payload = codec._serialize_batch(packed)
    assert len(payload[0]) < 10000
    assert sum(array.nbytes for array, _, _ in payload[1]) == 400000
    torch.testing.assert_close(
        codec._deserialize_batch(payload)["node"].x, graph["node"].x
    )


@pytest.mark.parametrize(
    "tensor",
    [
        torch.ones(2, requires_grad=True),
        torch.ones(2, device="meta"),
        torch.eye(2).to_sparse(),
    ],
)
def test_unsupported_tensor_is_rejected(tensor: Tensor) -> None:
    """Fail before shipping graph values that the CPU sampler cannot produce."""
    graph = HeteroData()
    graph["node"].x = tensor
    with pytest.raises(ValueError, match="detached, dense CPU"):
        codec._serialize_batch(graph)


@pytest.mark.parametrize(
    "reference",
    [
        None,
        (0,),
        (0, 3, 0, (1,)),
        (0, 0, -1, (1,)),
        (0, 0, 0, (-1,)),
        (0, 0, 0, (True,)),
        (0, 0, 0, (99,)),
    ],
)
def test_invalid_tensor_reference_is_rejected(reference: object) -> None:
    """Validate view indices, shapes and bounds before constructing a tensor."""
    unpickler = codec._BatchUnpickler(io.BytesIO(), (torch.zeros(4),))
    with pytest.raises(ValueError):
        unpickler.persistent_load(reference)


def test_registration_is_actor_local_and_repeatable() -> None:
    """Use Ray's public registration API after checking initialization."""
    register = Mock()
    runtime = SimpleNamespace(util=SimpleNamespace(register_serializer=register))
    with patch.object(codec, "get_ray", return_value=runtime) as get_ray:
        codec.register_ray_batch_serializer()
        codec.register_ray_batch_serializer()
    assert get_ray.call_count == 2
    get_ray.assert_called_with(require_initialized=True)
    register.assert_called_with(
        HeteroData,
        serializer=codec._serialize_batch,
        deserializer=codec._deserialize_batch,
    )


def test_empty_graph_and_invalid_graph_payload() -> None:
    """Graphs with no tensors work; non-graph metadata fails clearly."""
    received = codec._deserialize_batch(codec._serialize_batch(HeteroData()))
    assert isinstance(received, _PackedHeteroData) and not received._packed_storages
    with pytest.raises(TypeError, match="HeteroData"):
        codec._deserialize_batch((pickle.dumps({"x": 1}), ()))


class _Replica:
    """Use exactly the actor-side registration needed by remote sampling."""

    def __init__(self) -> None:
        codec.register_ray_batch_serializer()

    def sample(self) -> HeteroData:
        """Return a fresh native graph for serialization in the actor process."""
        return _graph()


@pytest.fixture(scope="module")
def ray_cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ModuleType]:
    """Start and stop an isolated local Ray runtime for transport checks."""
    temporary = Path(tempfile.mkdtemp(prefix="kray-"))
    (tmp_path_factory.mktemp("ray-log-location") / "directory.txt").write_text(
        str(temporary)
    )
    ray.init(
        address="local",
        num_cpus=1,
        include_dashboard=False,
        object_store_memory=100 * 1024**2,
        _node_ip_address="127.0.0.1",
        _temp_dir=str(temporary),
    )
    try:
        yield ray
    finally:
        ray.shutdown()


def test_actual_ray_actor_returns_packed_writable_graph(
    ray_cluster: ModuleType,
) -> None:
    """Receiver registration is unnecessary; each actor result owns its CPU storage."""
    import sys

    ray = ray_cluster
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    actor = ray.remote(_Replica).remote()
    try:
        first = ray.get(actor.sample.remote())
        assert isinstance(first, _PackedHeteroData)
        assert len(first._packed_storages) == 2
        first["node"].y.fill_(99)
        second = ray.get(actor.sample.remote())
        torch.testing.assert_close(second["node"].y, torch.arange(4))
        assert second["node"].pkey.equals(_graph()["node"].pkey)
    finally:
        ray.kill(actor, no_restart=True)


def test_dynamic_python_metadata_and_nested_tensor_aliases() -> None:
    """Retain Ray cloudpickle support for local classes and callable metadata."""

    class Details:
        """Hold metadata defined outside an importable module namespace."""

        def __init__(self, value: Tensor) -> None:
            self.value = value

    graph = _graph()
    graph["node"].details = Details(graph["node"].y)
    graph["node"].transform = lambda value: value + 2
    received = codec._deserialize_batch(codec._serialize_batch(graph))
    assert received["node"].details.value is received["node"].y
    assert received["node"].transform(3) == 5


def test_conflicting_tensor_identity_is_rejected() -> None:
    """A repeated identity cannot silently select a different buffer slice."""
    unpickler = codec._BatchUnpickler(io.BytesIO(), (torch.arange(8),))
    unpickler.persistent_load((0, 0, 0, (4,)))
    with pytest.raises(ValueError, match="Conflicting"):
        unpickler.persistent_load((0, 0, 4, (4,)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_remote_decoded_batch_pins_and_bulk_transfers() -> None:
    """A decoded graph uses exactly two copies and preserves private CUDA fields."""
    graph = codec._deserialize_batch(codec._serialize_batch(_graph()))
    expected = graph["node"].x.clone()
    graph.pin_memory()
    cpu_storages = set(graph._packed_storages)
    assert len(cpu_storages) == 2
    assert graph["node"].x.is_pinned()
    original_to = Tensor.to
    transfers: list[bool] = []

    def transfer(tensor: Tensor, device: torch.device, *, non_blocking: bool) -> Tensor:
        transfers.append(non_blocking)
        return original_to(tensor, device, non_blocking=non_blocking)

    with patch.object(Tensor, "to", transfer):
        graph.to("cuda", non_blocking=True)
    assert transfers == [True, True]
    assert len(graph._packed_storages) == 2
    assert graph["node"].x.is_cuda
    assert graph["node", "link", "node"]._orig_edge_index.is_cuda
    assert graph["node"].y is graph["node"].alias
    torch.testing.assert_close(graph["node"].x.cpu(), expected)


def test_opaque_metadata_tensor_has_independent_small_storage() -> None:
    """Retaining a hidden metadata-only tensor must not retain packed features."""

    class Details:
        """Hold a small tensor outside the model input traversal."""

        def __init__(self) -> None:
            self.value = torch.tensor([17.0])

    graph = HeteroData()
    graph["node"].x = torch.ones(100000)
    graph["node"].details = Details()
    received = codec._deserialize_batch(codec._serialize_batch(graph))
    hidden = received["node"].details.value
    assert hidden.untyped_storage().nbytes() == hidden.element_size()
    assert hidden.untyped_storage()._cdata not in received._packed_storages
    del graph, received
    gc.collect()
    torch.testing.assert_close(hidden, torch.tensor([17.0]))


def test_custom_graph_in_metadata_retains_its_class() -> None:
    """Packing a native graph must not erase custom nested graph behavior."""

    class CustomGraph(HeteroData):
        """Represent user-defined graph metadata."""

        def describe(self) -> str:
            """Return a custom behavior absent from ordinary HeteroData."""
            return "custom"

    graph = _graph()
    graph["node"].extra_graph = CustomGraph()
    graph["node"].extra_graph["inner"].x = torch.ones(2)
    received = codec._deserialize_batch(codec._serialize_batch(graph))
    assert received["node"].extra_graph.describe() == "custom"


class _LoaderReplica:
    """Produce the encoded graph contract consumed by the actual remote loader."""

    def __init__(self) -> None:
        codec.register_ray_batch_serializer()

    def sample(self, request: object) -> HeteroData:
        """Encode the explicit seed IDs without opening a graph snapshot."""
        from kumo_core.diskgraph.batch_contract import BatchRequest

        assert isinstance(request, BatchRequest)
        graph = HeteroData()
        node = graph["nodes"]
        node.n_id = torch.tensor(request.seed_ids)
        node.x = node.n_id.float().view(-1, 1)
        node.y = node.n_id.clone()
        node.batch_size = len(request.seed_ids)
        node.num_sampled_nodes = [len(request.seed_ids)]
        node.tf = TensorFrame({}, {}, num_rows=len(request.seed_ids))
        return graph

    def drain(self) -> None:
        """Acknowledge preceding actor requests before loader shutdown."""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_real_actor_remote_loader_and_datamodule_bulk_transfer(
    ray_cluster: ModuleType,
) -> None:
    """Receive real Ray results, pin via the loader, and use the actual CUDA hook."""
    import sys
    from typing import cast

    from kumo_core.diskgraph.lightning_data import (
        DiskgraphLightningDataModule,
        RemoteDataLoader,
    )
    from kumo_core.diskgraph.ray_sampling import RayBackendConfig, SamplerActor
    from tests.distributed.test_remote_loader import _Source

    ray = ray_cluster
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    actor = ray.remote(_LoaderReplica).remote()
    config = RayBackendConfig((cast(SamplerActor, actor),), "task", 42, 1)
    module = object.__new__(DiskgraphLightningDataModule)
    module.pin_memory = True
    original_to = Tensor.to
    transfers: list[bool] = []

    def transfer(tensor: Tensor, device: torch.device, *, non_blocking: bool) -> Tensor:
        transfers.append(non_blocking)
        return original_to(tensor, device, non_blocking=non_blocking)

    values = []
    try:
        with (
            RemoteDataLoader(_Source(config, count=4)) as loader,
            patch.object(Tensor, "to", transfer),
        ):
            for batch in loader:
                assert isinstance(batch, _PackedHeteroData)
                assert batch["nodes"].x.is_pinned()
                assert len(batch._packed_storages) == 2
                output = module.transfer_batch_to_device(batch, torch.device("cuda"), 0)
                target = _copy_packed_tensors(output["nodes"].y, output)
                assert target.untyped_storage().nbytes() == target.element_size()
                values.append(output["nodes"].n_id.cpu().item())
        assert sorted(values) == [0, 1, 2, 3]
        assert transfers == [True] * 8
    finally:
        ray.kill(actor, no_restart=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hidden_public_tensor_alias_keeps_only_its_small_cpu_allocation() -> None:
    """Pinning must not leave an opaque alias retaining a full feature buffer."""

    class Details:
        """Retain a public target outside the model-input traversal."""

        def __init__(self, value: Tensor) -> None:
            self.value = value

    graph = _graph()
    graph["node"].details = Details(graph["node"].y)
    received = codec._deserialize_batch(codec._serialize_batch(graph))
    assert received["node"].details.value is received["node"].y
    received.pin_memory()
    hidden = received["node"].details.value
    assert hidden.untyped_storage().nbytes() == hidden.numel() * hidden.element_size()
    assert received["node"].y.is_pinned()
    del graph, received
    gc.collect()
    torch.testing.assert_close(hidden, torch.arange(4))
