# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What crosses process boundaries: control replies, stream messages and batch payloads.

Control data is pickled on a trusted network. Batch payloads use the ``KPB1`` flat-slab
binary frame format (64-byte-aligned tensor slabs with zero-copy pinned-slab decode on
CUDA hosts).
"""

from __future__ import annotations

import os
import pickle
import struct
import threading
import traceback
import warnings
from collections import OrderedDict
from dataclasses import dataclass, is_dataclass
from dataclasses import fields as dataclass_fields
from typing import Any, Literal, TypeAlias

import pyarrow as pa
import torch

from kumo.pytorch.contract._frozen import FrozenMapping
from kumo.pytorch.contract.batch import Batch

WireBuffer: TypeAlias = bytes | bytearray | memoryview

# client -> producer
OPEN = 1
CREDIT = 2
WANT = 3
# producer -> client
BATCH = 10
COUNT = 11
END = 12
ERROR = 13
DONE = 14

LATEST = "__latest_anchor__"
READY = "KUMO_READY"


class FencedError(ConnectionError):
    """A stream refused because its feeder's lease is older than the rank's roster."""


@dataclass(frozen=True)
class Reply:
    """One control-action answer: a value, or the remote exception and traceback."""

    status: Literal["ok", "error"]
    value: object = None
    error: BaseException | None = None
    traceback: str = ""


def dumps(value: object) -> bytes:
    return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)


def loads(data: bytes | memoryview) -> object:
    return pickle.loads(data)


def error_reply(error: BaseException) -> Reply:
    text = "".join(traceback.format_exception(error))
    try:
        portable: BaseException = pickle.loads(dumps(error))
    except Exception:
        portable = RuntimeError(f"{type(error).__name__}: {error}")
    return Reply("error", error=portable, traceback=text)


def raise_remote(reply: Reply) -> None:
    error = reply.error if reply.error is not None else RuntimeError("remote call failed")
    error.add_note(f"raised remotely:\n{reply.traceback}")
    raise error


MAGIC = b"KPB1"
_KPB1_PREFIX = struct.Struct("<4sI")
_SLAB_ALIGN = 64
_SLAB_ALIGN_MASK = _SLAB_ALIGN - 1
_ZERO_PAD = bytes(_SLAB_ALIGN)

_DTYPE_NAMES: tuple[str, ...] = (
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
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
)
_NAME_TO_DTYPE: dict[str, torch.dtype] = {
    name: getattr(torch, name) for name in _DTYPE_NAMES if hasattr(torch, name)
}
_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    dtype: name for name, dtype in _NAME_TO_DTYPE.items()
}
_SCALAR_TYPES = (int, float, bool, str, bytes, type(None))
_PIN_DISABLE_VALUES = frozenset({"0", "false", "no", "off"})


class _TensorRef:
    """Placeholder for a slab-stored tensor inside a ``KPB1`` header."""

    __slots__ = ("index",)

    def __init__(self, index: int) -> None:
        self.index = index

    def __reduce__(self) -> tuple[type[_TensorRef], tuple[int]]:
        return _TensorRef, (self.index,)


class _DataclassRef:
    """Placeholder for a dataclass whose fields contained extracted tensors."""

    __slots__ = ("cls", "fields")

    def __init__(self, cls: type[Any], fields: dict[str, Any]) -> None:
        self.cls = cls
        self.fields = fields

    def __reduce__(self) -> tuple[type[_DataclassRef], tuple[type[Any], dict[str, Any]]]:
        return _DataclassRef, (self.cls, self.fields)


def _align64(value: int) -> int:
    return (value + _SLAB_ALIGN_MASK) & ~_SLAB_ALIGN_MASK


def _extract_tree(value: Any, extracted_tensors: list[torch.Tensor]) -> Any:
    t_val = type(value)
    if t_val in _SCALAR_TYPES:
        return value
    if t_val is torch.Tensor:
        if value.layout != torch.strided:
            raise ValueError(f"unsupported tensor layout for KPB1: {value.layout}")
        if value.dtype not in _DTYPE_TO_NAME:
            raise ValueError(f"unsupported tensor dtype for KPB1: {value.dtype}")
        tensor = value.detach()
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        index = len(extracted_tensors)
        extracted_tensors.append(tensor)
        return _TensorRef(index)
    if t_val is dict:
        return {k: _extract_tree(v, extracted_tensors) for k, v in value.items()}
    if t_val is list:
        return [_extract_tree(v, extracted_tensors) for v in value]
    if t_val is tuple:
        return tuple(_extract_tree(v, extracted_tensors) for v in value)
    if t_val is FrozenMapping:
        return FrozenMapping({k: _extract_tree(v, extracted_tensors) for k, v in value.items()})
    if t_val is OrderedDict:
        return OrderedDict((k, _extract_tree(v, extracted_tensors)) for k, v in value.items())
    if isinstance(value, torch.Tensor):
        raise TypeError(f"unsupported tensor subclass for KPB1: {t_val.__name__}")
    if is_dataclass(value) and not isinstance(value, type):
        before = len(extracted_tensors)
        extracted = {
            f.name: _extract_tree(getattr(value, f.name), extracted_tensors)
            for f in dataclass_fields(value)
        }
        if len(extracted_tensors) == before:
            return value
        return _DataclassRef(t_val, extracted)
    return value


def _restore_tree(value: Any, tensors: list[torch.Tensor]) -> Any:
    t_val = type(value)
    if t_val is _TensorRef:
        return tensors[value.index]
    if t_val in _SCALAR_TYPES:
        return value
    if t_val is dict:
        return {k: _restore_tree(v, tensors) for k, v in value.items()}
    if t_val is list:
        return [_restore_tree(v, tensors) for v in value]
    if t_val is tuple:
        return tuple(_restore_tree(v, tensors) for v in value)
    if t_val is FrozenMapping:
        return FrozenMapping({k: _restore_tree(v, tensors) for k, v in value.items()})
    if t_val is _DataclassRef:
        return value.cls(**{k: _restore_tree(v, tensors) for k, v in value.fields.items()})
    if t_val is OrderedDict:
        return OrderedDict((k, _restore_tree(v, tensors)) for k, v in value.items())
    return value


def _should_pin_memory(pin_memory: bool | None) -> bool:
    if pin_memory is not None:
        return bool(pin_memory) and torch.cuda.is_available()
    env = os.environ.get("KUMO_WIRE_PIN_MEMORY")
    if env is not None and env.strip().lower() in _PIN_DISABLE_VALUES:
        return False
    return torch.cuda.is_available()


def _alloc_slab(nbytes: int, use_pin: bool) -> torch.Tensor:
    if use_pin:
        try:
            return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        except RuntimeError:
            pass
    return torch.empty(nbytes, dtype=torch.uint8)


def _copy_into_slab(slab: torch.Tensor, frame_bytes: memoryview, offset: int, count: int) -> None:
    """Copy ``count`` bytes from ``frame_bytes`` at ``offset`` into ``slab`` (releases GIL)."""
    if frame_bytes.readonly:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            src = torch.frombuffer(frame_bytes, dtype=torch.uint8, count=count, offset=offset)
    else:
        src = torch.frombuffer(frame_bytes, dtype=torch.uint8, count=count, offset=offset)
    slab.copy_(src)
    del src


def encode_batch(batch: Batch) -> memoryview:
    """Encode ``batch`` into one 64-byte-aligned ``KPB1`` flat-slab buffer.

    Frame layout: ``MAGIC (4B) + u32 header_len + header_bytes + 64B pad + tensor_slab``.
    Non-empty tensors are placed at 64-byte-aligned offsets grouped by dtype inside the
    single contiguous slab so decode can allocate pinned slabs without mixed-dtype storage
    conflicts.
    """
    if type(batch) is not Batch:
        raise TypeError(f"expected Batch, got {type(batch).__name__}")

    extracted_tensors: list[torch.Tensor] = []
    inputs_skel = _extract_tree(batch.inputs, extracted_tensors)
    targets_skel = _extract_tree(batch.targets, extracted_tensors)
    metadata_skel = _extract_tree(batch.metadata, extracted_tensors)

    tensor_descriptors: list[tuple[str, tuple[int, ...], int, int]] = [("", (), 0, 0)] * len(
        extracted_tensors
    )
    by_dtype: dict[str, list[int]] = {}
    for index, tensor in enumerate(extracted_tensors):
        dtype_name = _DTYPE_TO_NAME[tensor.dtype]
        shape = tuple(tensor.shape)
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes == 0:
            tensor_descriptors[index] = (dtype_name, shape, 0, 0)
        else:
            by_dtype.setdefault(dtype_name, []).append(index)

    dtype_regions: list[tuple[str, int, int]] = []
    pending_writes: list[tuple[int, int, torch.Tensor]] = []
    slab_bytes = 0
    for dtype_name, indices in by_dtype.items():
        region_start = _align64(slab_bytes)
        write_pos = region_start
        for index in indices:
            tensor = extracted_tensors[index]
            nbytes = tensor.numel() * tensor.element_size()
            offset = _align64(write_pos)
            tensor_descriptors[index] = (dtype_name, tuple(tensor.shape), offset, nbytes)
            pending_writes.append((offset, nbytes, tensor.reshape(-1).view(torch.uint8)))
            write_pos = offset + nbytes
        dtype_regions.append((dtype_name, region_start, write_pos - region_start))
        slab_bytes = write_pos

    header_bytes = pickle.dumps(
        (
            inputs_skel,
            targets_skel,
            metadata_skel,
            tensor_descriptors,
            dtype_regions,
            slab_bytes,
        ),
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    header_len = len(header_bytes)
    if header_len > 0xFFFFFFFF:
        raise ValueError(f"KPB1 header exceeds 4 GiB limit: {header_len} bytes")

    slab_offset = _align64(_KPB1_PREFIX.size + header_len)
    total_size = slab_offset + slab_bytes
    frame_buf = pa.allocate_buffer(total_size)
    frame_bytes = memoryview(frame_buf).cast("B")
    _KPB1_PREFIX.pack_into(frame_bytes, 0, MAGIC, header_len)
    header_end = _KPB1_PREFIX.size + header_len
    frame_bytes[_KPB1_PREFIX.size : header_end] = header_bytes
    if slab_offset > header_end:
        frame_bytes[header_end:slab_offset] = _ZERO_PAD[: slab_offset - header_end]
    if pending_writes:
        frame_u8 = torch.frombuffer(frame_bytes, dtype=torch.uint8)
        prev_end = slab_offset
        for offset, nbytes, raw in pending_writes:
            dst_start = slab_offset + offset
            if dst_start > prev_end:
                frame_bytes[prev_end:dst_start] = _ZERO_PAD[: dst_start - prev_end]
            frame_u8[dst_start : dst_start + nbytes].copy_(raw)
            prev_end = dst_start + nbytes
    return frame_bytes


def decode_batch(
    data: WireBuffer, *, pin_memory: bool | None = None, copy: bool = False
) -> Batch:
    """Decode a ``KPB1`` flat-slab frame into a `Batch`.

    When ``pin_memory`` is ``None``, automatically allocates page-locked slabs if CUDA is
    available (unless disabled via ``KUMO_WIRE_PIN_MEMORY=0``), falling back gracefully to
    unpinned CPU memory if CUDA is unavailable or pinned allocation fails.
    When ``pin_memory=False`` and ``data`` is a writable buffer (and ``copy=False``), wraps
    each dtype region zero-copy via ``torch.frombuffer``.
    """
    frame_bytes = memoryview(data)
    if frame_bytes.ndim != 1 or frame_bytes.itemsize != 1 or frame_bytes.format != "B":
        frame_bytes = frame_bytes.cast("B")
    if len(frame_bytes) < _KPB1_PREFIX.size:
        raise ValueError(
            f"truncated KPB1 frame: need at least {_KPB1_PREFIX.size} bytes, got {len(frame_bytes)}"
        )
    magic, header_len = _KPB1_PREFIX.unpack_from(frame_bytes, 0)
    if magic != MAGIC:
        raise ValueError(f"invalid KPB1 frame magic: expected {MAGIC!r}, got {magic!r}")

    header_end = _KPB1_PREFIX.size + header_len
    slab_offset = _align64(header_end)
    if slab_offset > len(frame_bytes):
        raise ValueError(
            f"truncated KPB1 frame: header needs {slab_offset} bytes, got {len(frame_bytes)}"
        )

    (
        inputs_skel,
        targets_skel,
        metadata_skel,
        tensor_descriptors,
        dtype_regions,
        slab_bytes,
    ) = pickle.loads(frame_bytes[_KPB1_PREFIX.size : header_end])
    if slab_offset + slab_bytes > len(frame_bytes):
        needed = slab_offset + slab_bytes
        raise ValueError(
            f"truncated KPB1 frame: slab needs {needed} bytes, got {len(frame_bytes)}"
        )

    use_pin = _should_pin_memory(pin_memory)
    zero_copy_cpu = not use_pin and not frame_bytes.readonly and not copy
    dtype_slabs: dict[str, tuple[int, torch.Tensor]] = {}
    for dtype_name, region_start, region_len in dtype_regions:
        if zero_copy_cpu:
            slab = torch.frombuffer(
                frame_bytes,
                dtype=torch.uint8,
                count=region_len,
                offset=slab_offset + region_start,
            )
        else:
            slab = _alloc_slab(region_len, use_pin)
            _copy_into_slab(slab, frame_bytes, slab_offset + region_start, region_len)
        dtype_slabs[dtype_name] = (region_start, slab)

    tensors: list[torch.Tensor] = []
    for dtype_name, shape, offset, nbytes in tensor_descriptors:
        dtype = _NAME_TO_DTYPE[dtype_name]
        if nbytes == 0:
            tensors.append(torch.empty(shape, dtype=dtype))
        else:
            region_start, slab = dtype_slabs[dtype_name]
            rel = offset - region_start
            tensors.append(slab[rel : rel + nbytes].view(dtype).reshape(shape))

    return Batch(
        inputs=_restore_tree(inputs_skel, tensors),
        targets=_restore_tree(targets_skel, tensors),
        metadata=_restore_tree(metadata_skel, tensors),
    )


class Payload:
    """A batch on its way out: encoded at most once however many streams send it."""

    __slots__ = ("batch", "_data", "_lock")

    def __init__(self, batch: Batch) -> None:
        self.batch = batch
        self._data: memoryview | None = None
        self._lock = threading.Lock()

    def data(self) -> memoryview:
        cached = self._data
        if cached is not None:
            return cached
        with self._lock:
            if self._data is None:
                self._data = encode_batch(self.batch)
            return self._data


_FRAME = struct.Struct("<BIQ")


def frame(kind: int, header: dict, payload: WireBuffer | None) -> list[WireBuffer]:
    """One stream message as length-prefixed parts: kind, pickled header, payload."""
    head = dumps(header)
    body: WireBuffer = b"" if payload is None else payload
    return [_FRAME.pack(kind, len(head), len(body)), head, body]


FRAME_SIZE = _FRAME.size


def unframe_prefix(prefix: WireBuffer) -> tuple[int, int, int]:
    return _FRAME.unpack(prefix)


def split_frame(data: WireBuffer) -> tuple[int, dict, memoryview]:
    """The inverse of `frame` over one contiguous buffer."""
    view = memoryview(data)
    kind, head, body = _FRAME.unpack(view[:FRAME_SIZE])
    header = loads(view[FRAME_SIZE : FRAME_SIZE + head])
    assert isinstance(header, dict)
    return kind, header, view[FRAME_SIZE + head : FRAME_SIZE + head + body]
