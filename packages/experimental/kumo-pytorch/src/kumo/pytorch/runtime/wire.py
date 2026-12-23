# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What crosses process boundaries: control replies, stream messages and batch payloads.

Prototype wire: pickled control data on a trusted network, one ``torch.save`` blob per
batch. The request and the batch format are the same over every channel.
"""

from __future__ import annotations

import io
import pickle
import struct
import traceback
from dataclasses import dataclass
from typing import Literal

import torch

from kumo.pytorch.contract.batch import Batch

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


def encode_batch(batch: Batch) -> bytes:
    buffer = io.BytesIO()
    torch.save(batch, buffer)
    return buffer.getvalue()


def decode_batch(data: bytes | memoryview) -> Batch:
    value = torch.load(io.BytesIO(data), weights_only=False)
    if not isinstance(value, Batch):
        raise TypeError(f"a producer sent {type(value).__name__}, not a Batch")
    return value


class Payload:
    """A batch on its way out: encoded at most once however many streams send it."""

    __slots__ = ("batch", "_data")

    def __init__(self, batch: Batch) -> None:
        self.batch = batch
        self._data: bytes | None = None

    def data(self) -> bytes:
        if self._data is None:
            self._data = encode_batch(self.batch)
        return self._data


_FRAME = struct.Struct("<BIQ")


def frame(kind: int, header: dict, payload: bytes | None) -> list[bytes]:
    """One stream message as length-prefixed parts: kind, pickled header, payload."""
    head = dumps(header)
    body = payload or b""
    return [_FRAME.pack(kind, len(head), len(body)), head, body]


FRAME_SIZE = _FRAME.size


def unframe_prefix(prefix: bytes) -> tuple[int, int, int]:
    return _FRAME.unpack(prefix)


def split_frame(data: bytes | memoryview) -> tuple[int, dict, memoryview]:
    """The inverse of `frame` over one contiguous buffer."""
    view = memoryview(data)
    kind, head, body = _FRAME.unpack(view[:FRAME_SIZE])
    header = loads(view[FRAME_SIZE : FRAME_SIZE + head])
    assert isinstance(header, dict)
    return kind, header, view[FRAME_SIZE + head : FRAME_SIZE + head + body]
