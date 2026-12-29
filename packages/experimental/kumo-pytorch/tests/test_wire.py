# SPDX-License-Identifier: Apache-2.0

"""Tests for the KPB1 64-byte-aligned pinned-slab batch wire format and channels."""

from __future__ import annotations

import io
import struct
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import torch

from kumo.pytorch.contract._frozen import FrozenMapping
from kumo.pytorch.contract.batch import Batch
from kumo.pytorch.contract.batch.columnar import ColumnarEdges, ColumnarGraph, ColumnarNodes
from kumo.pytorch.runtime import wire
from kumo.pytorch.runtime.channels import Pipe, get_channel
from proto.gate import assert_identical


@dataclass(frozen=True)
class _TensorHolder:
    values: torch.Tensor
    mask: torch.Tensor
    tag: str

    def __post_init__(self) -> None:
        if not isinstance(self.values, torch.Tensor) or not isinstance(self.mask, torch.Tensor):
            raise TypeError("values and mask must be torch.Tensor")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _TensorHolder):
            return NotImplemented
        return (
            self.tag == other.tag
            and self.values.dtype == other.values.dtype
            and self.values.shape == other.values.shape
            and torch.equal(
                self.values.contiguous().reshape(-1).view(torch.uint8),
                other.values.contiguous().reshape(-1).view(torch.uint8),
            )
            and self.mask.dtype == other.mask.dtype
            and self.mask.shape == other.mask.shape
            and torch.equal(self.mask, other.mask)
        )


class _CustomTensor(torch.Tensor):
    pass


def _all_dtypes() -> list[torch.dtype]:
    names = [
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "bool",
        "complex64",
        "complex128",
        "float8_e4m3fn",
        "float8_e5m2",
    ]
    return [getattr(torch, name) for name in names if hasattr(torch, name)]


def _sample_tensor(dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    numel = int(np.prod(shape)) if shape else 1
    if numel == 0:
        return torch.empty(shape, dtype=dtype)
    if dtype is torch.bool:
        return (torch.arange(numel) % 2 == 0).reshape(shape)
    if dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    ):
        return (torch.arange(numel, dtype=torch.float32) * 0.25 - 1.0).reshape(shape).to(dtype)
    if dtype.is_floating_point or dtype.is_complex:
        return (torch.arange(numel, dtype=torch.float32) * 0.125 - 0.5).reshape(shape).to(dtype)
    return torch.arange(numel, dtype=torch.int64).reshape(shape).to(dtype)


def _iter_tensors(value: Any):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict | FrozenMapping | OrderedDict):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _iter_tensors(item)
    elif isinstance(value, _TensorHolder):
        yield value.values
        yield value.mask


def _rich_batch() -> Batch:
    inputs: dict[str, Any] = {}
    for dtype in _all_dtypes():
        key = str(dtype).removeprefix("torch.")
        inputs[key] = {
            "scalar": _sample_tensor(dtype, ()),
            "vec": _sample_tensor(dtype, (7,)),
            "mat": _sample_tensor(dtype, (3, 5)),
            "empty1d": _sample_tensor(dtype, (0,)),
            "empty2d": _sample_tensor(dtype, (0, 16)),
        }

    # Special IEEE-754 bit patterns: -0.0, +0.0, NaN, +inf, -inf
    special_vals = [0.0, -0.0, float("nan"), float("inf"), float("-inf")]
    inputs["special_fp"] = {
        "f32": torch.tensor(special_vals, dtype=torch.float32),
        "f16": torch.tensor(special_vals, dtype=torch.float16),
        "bf16": torch.tensor(special_vals, dtype=torch.bfloat16),
    }

    # Non-contiguous transpose, strided slice, and non-zero storage_offset slice
    base = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    inputs["views"] = {
        "transposed": base.t(),
        "strided": base[::2, 1::2],
        "offset_slice": base[3:6],
    }

    # Nested candidate graph dicts with tuple keys, FrozenMapping, OrderedDict, and tensor dataclass
    inputs["candidates"] = {
        "query": {
            "nodes": {"items": {"ids": torch.arange(12, dtype=torch.int64)}},
            "edges": {
                ("items", "walk", "groups"): {
                    "index": torch.randint(0, 12, (2, 18), dtype=torch.int64),
                    "score": torch.linspace(0.0, 1.0, 18, dtype=torch.float32),
                }
            },
            "counts": FrozenMapping({"items": (12,), "groups": (6,)}),
        },
        "scored": OrderedDict(
            [
                (
                    "holder",
                    _TensorHolder(
                        torch.randn(4, 8, dtype=torch.float16),
                        torch.ones(4, dtype=torch.bool),
                        "h",
                    ),
                ),
                ("empty_list", []),
                ("tuple_mix", (1, 2.5, True, False, None, "abc", b"\x00\xff")),
            ]
        ),
    }

    # Inspectable Arrow arrays & columnar graph dataclass
    arrow_arrays = {
        "int64_nulls": pa.array([1, None, 3, 4], type=pa.int64()),
        "chunked": pa.chunked_array([[10, 20], [None, 40]]),
        "strings": pa.array(["alpha", None, "gamma"]),
        "timestamps": pa.array([1000, None, 2000], type=pa.timestamp("s", tz="UTC")),
        "decimals": pa.array([Decimal("1.25"), None, Decimal("-3.50")], type=pa.decimal128(10, 2)),
        "fixed_list": pa.FixedSizeListArray.from_arrays(
            pa.array([1.0, 2.0, 3.0, 4.0], type=pa.float32()), 2
        ),
        "structs": pa.array([{"k": 1}, None, {"k": 2}], type=pa.struct([("k", pa.int64())])),
    }
    columnar = ColumnarGraph(
        root_type="items",
        nodes={
            "items": ColumnarNodes(
                ids=pa.array([1, 2], type=pa.int64()),
                owners=pa.array([0, 1], type=pa.uint32()),
                features=pa.table({"x": pa.array([1.5, None], type=pa.float32())}),
            )
        },
        edges={
            "e": ColumnarEdges(
                source_type="items",
                destination_type="items",
                index=pa.table(
                    {
                        "source": pa.array([0], type=pa.uint32()),
                        "destination": pa.array([1], type=pa.uint32()),
                    }
                ),
            )
        },
        num_sampled_nodes={"items": (2,)},
        num_sampled_edges={"e": (1,)},
    )

    targets = {
        "y": torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32),
        "empty": torch.empty((0,), dtype=torch.int64),
    }
    metadata = {
        "sample_ids": torch.arange(3, dtype=torch.int64),
        "is_padding": torch.tensor([False, False, True], dtype=torch.bool),
        "splits": ("train", "train", "train"),
        "tags": {"a", "b"},
        "frozen_tags": frozenset({"c", "d"}),
        "inspectable": arrow_arrays,
        "columnar": columnar,
        "fingerprints": {"z_last": "1", "a_first": "2"},  # preserves key order
    }
    return Batch(inputs=inputs, targets=targets, metadata=metadata)


def test_kpb1_frame_layout_alignment_and_determinism() -> None:
    batch = _rich_batch()
    encoded_a = wire.encode_batch(batch)
    encoded_b = wire.encode_batch(batch)
    mv = memoryview(encoded_a)
    assert bytes(mv[:4]) == wire.MAGIC == b"KPB1"
    (header_len,) = struct.unpack_from("<I", mv, 4)
    slab_offset = (8 + header_len + 63) & ~63
    assert slab_offset % 64 == 0
    assert bytes(mv[8 + header_len : slab_offset]) == b"\x00" * (slab_offset - (8 + header_len))
    assert bytes(encoded_a) == bytes(encoded_b)

    decoded = wire.decode_batch(encoded_a, pin_memory=False)
    assert_identical(decoded, batch)
    for tensor in _iter_tensors(decoded.inputs):
        if tensor.numel() > 0:
            assert tensor.data_ptr() % 64 == 0


def test_kpb1_empty_and_zero_length_only_batches() -> None:
    empty = Batch(inputs={}, targets={}, metadata={"sample_ids": ()})
    raw_empty = wire.encode_batch(empty)
    assert bytes(memoryview(raw_empty)[:4]) == wire.MAGIC
    assert_identical(wire.decode_batch(raw_empty, pin_memory=False), empty)

    zero_only = Batch(
        inputs={
            "a": torch.empty((0, 8), dtype=torch.float16),
            "b": torch.empty((0,), dtype=torch.bool),
        },
        targets={"t": torch.empty((0, 4), dtype=torch.float32)},
        metadata={"sample_ids": torch.empty((0,), dtype=torch.int64)},
    )
    raw_zero = wire.encode_batch(zero_only)
    assert bytes(memoryview(raw_zero)[:4]) == wire.MAGIC
    decoded = wire.decode_batch(raw_zero, pin_memory=False)
    assert_identical(decoded, zero_only)


def test_kpb1_pin_memory_modes_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    batch = _rich_batch()
    encoded = wire.encode_batch(batch)

    unpinned = wire.decode_batch(encoded, pin_memory=False)
    assert_identical(unpinned, batch)
    for tensor in _iter_tensors(unpinned.inputs):
        assert not tensor.is_pinned()

    # Env var opt-out when pin_memory is None
    monkeypatch.setenv("KUMO_WIRE_PIN_MEMORY", "0")
    env_off = wire.decode_batch(encoded, pin_memory=None)
    for tensor in _iter_tensors(env_off.inputs):
        assert not tensor.is_pinned()
    monkeypatch.delenv("KUMO_WIRE_PIN_MEMORY")

    # Graceful fallback when CUDA is unavailable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    no_cuda_auto = wire.decode_batch(encoded, pin_memory=None)
    no_cuda_req = wire.decode_batch(encoded, pin_memory=True)
    assert_identical(no_cuda_auto, batch)
    assert_identical(no_cuda_req, batch)
    for tensor in _iter_tensors(no_cuda_req.inputs):
        assert not tensor.is_pinned()
    monkeypatch.undo()

    if not torch.cuda.is_available():
        return

    # Auto-pin on CUDA: pinned views, 64B aligned, pin_memory() no-op, async H2D, torch.save safe
    pinned = wire.decode_batch(encoded, pin_memory=None)
    assert_identical(pinned, batch)
    for tensor in _iter_tensors(pinned.inputs):
        if tensor.numel() > 0:
            assert tensor.is_pinned()
            assert tensor.data_ptr() % 64 == 0
            assert tensor.pin_memory() is tensor

    # torch.save / torch.load compatibility on decoded mixed-dtype pinned batch
    buf = io.BytesIO()
    torch.save(pinned, buf)
    reloaded = torch.load(io.BytesIO(buf.getvalue()), weights_only=False)
    assert_identical(reloaded, batch)

    # Async H2D copy via DeviceStaging + CUDA input tensor roundtrip
    from kumo.pytorch.runtime.staging import DeviceStaging

    staged_batches = list(DeviceStaging(iter([pinned]), "cuda:0", depth=1))
    assert len(staged_batches) == 1
    assert_identical(staged_batches[0].to("cpu"), batch.to("cpu"))

    gpu_batch = Batch(
        inputs={"x": torch.randn(16, 32, dtype=torch.float16, device="cuda")},
        targets={"y": torch.arange(16, dtype=torch.int64, device="cuda")},
        metadata={"sample_ids": torch.arange(16, dtype=torch.int64)},
    )
    gpu_encoded = wire.encode_batch(gpu_batch)
    assert bytes(memoryview(gpu_encoded)[:4]) == wire.MAGIC
    gpu_decoded = wire.decode_batch(gpu_encoded, pin_memory=True)
    assert gpu_decoded.inputs["x"].device.type == "cpu"
    assert gpu_decoded.inputs["x"].is_pinned()
    assert torch.equal(gpu_decoded.inputs["x"], gpu_batch.inputs["x"].cpu())

    # Graceful fallback if pinned allocation raises RuntimeError
    orig_empty = torch.empty

    def _fail_pin(*args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("pin_memory"):
            raise RuntimeError("simulated pinned allocation failure")
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _fail_pin)
    fallback = wire.decode_batch(encoded, pin_memory=True)
    assert_identical(fallback, batch)
    for tensor in _iter_tensors(fallback.inputs):
        assert not tensor.is_pinned()


def test_kpb1_validation_errors() -> None:
    batch = Batch(
        inputs={"x": torch.randn(4, 4, dtype=torch.float32)},
        targets={},
        metadata={"sample_ids": torch.arange(4, dtype=torch.int64)},
    )

    # Non-KPB1 frame (including legacy torch.save blob) raises ValueError
    buf = io.BytesIO()
    torch.save(batch, buf)
    legacy_blob = buf.getvalue()
    assert legacy_blob[:4] != wire.MAGIC
    with pytest.raises(ValueError, match="invalid KPB1"):
        wire.decode_batch(legacy_blob)

    # Truncated KPB1 frame raises ValueError
    encoded = bytes(wire.encode_batch(batch))
    with pytest.raises(ValueError, match="truncated KPB1"):
        wire.decode_batch(encoded[:4])
    with pytest.raises(ValueError, match="truncated KPB1"):
        wire.decode_batch(encoded[:12])
    with pytest.raises(ValueError, match="truncated KPB1"):
        wire.decode_batch(encoded[:-4])

    # Non-Batch input raises TypeError
    with pytest.raises(TypeError, match="expected Batch"):
        wire.encode_batch({"not": "a batch"})  # type: ignore[arg-type]

    # Custom torch.Tensor subclass raises TypeError
    custom = Batch(
        inputs={"sub": _CustomTensor(torch.tensor([1.0, 2.0]))},
        targets={},
        metadata={},
    )
    with pytest.raises(TypeError, match="unsupported tensor subclass"):
        wire.encode_batch(custom)

    # Non-strided tensor layout raises ValueError
    sparse = Batch(
        inputs={"s": torch.sparse_coo_tensor([[0, 1], [1, 0]], [1.0, 2.0], (2, 2))},
        targets={},
        metadata={},
    )
    with pytest.raises(ValueError, match="unsupported tensor layout"):
        wire.encode_batch(sparse)


def test_payload_encodes_once_under_concurrency() -> None:
    batch = _rich_batch()
    payload = wire.Payload(batch)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: payload.data(), range(16)))
    first = results[0]
    assert all(item is first for item in results)
    assert_identical(wire.decode_batch(first, pin_memory=False), batch)


@pytest.mark.parametrize("channel_name", ["tcp", "shm", "flight", "grpc"])
def test_channels_roundtrip_kpb1_payload(channel_name: str) -> None:
    if channel_name == "flight":
        pytest.importorskip("pyarrow.flight")
    if channel_name == "grpc":
        pytest.importorskip("grpc")

    batch = _rich_batch()
    channel = get_channel(channel_name)
    server_errors: list[BaseException] = []

    def handler(request: Any, pipe: Pipe) -> None:
        try:
            pipe.send(wire.BATCH, {"seq": 0}, wire.Payload(batch))
            pipe.send(wire.DONE, {})
        except BaseException as exc:
            server_errors.append(exc)

    endpoint = channel.serve(handler, "127.0.0.1")
    conn = channel.connect(endpoint)
    pipe = conn.open({"test": channel_name})
    try:
        msg = pipe.recv()
        assert msg is not None and msg.kind == wire.BATCH and msg.batch is not None
        assert_identical(msg.batch, batch)
        done = pipe.recv()
        assert done is not None and done.kind == wire.DONE
        assert pipe.stats.batches == 1 and pipe.stats.bytes > 4096
        assert not server_errors
    finally:
        pipe.close()
        conn.close()
        channel.stop()
