# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable terminals retain CPU, tensor-mutation and parent-binding checks."""

from collections import namedtuple
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import pytest
import torch

from tfm.contracts import validation


@pytest.mark.parametrize(
    "value",
    [
        (),
        (None,),
        (
            "x",
            1,
            2.0,
            True,
            b"x",
            None,
            date(2024, 1, 1),
            datetime(2024, 1, 1, tzinfo=UTC),
            time(1),
            timedelta(seconds=1),
        ),
    ],
)
def test_exact_flat_tuple_is_original_constant_without_tensors_or_guards(value):
    validation.require_cpu(value)
    layout = validation._Layout.build(value)
    assert layout.kind == "constant" and layout.original() is value
    assert not layout.record.tensors and not layout.record.bindings and not layout.record.containers
    transferred, moved = layout.transfer(torch.device("cpu"), False, True, {})
    assert transferred is value and moved is layout


def test_parent_attribute_replacement_detected_even_same_contents():
    @dataclass
    class Holder:
        ids: tuple

    holder = Holder(tuple(["same", "contents"]))
    layout = validation._Layout.build(holder)
    object.__setattr__(holder, "ids", tuple(["same", "contents"]))
    with pytest.raises(ValueError, match="mutated"):
        layout.record.check()


def test_mutable_mapping_parent_replacement_detected():
    obj = {"ids": tuple(["same", "contents"])}
    layout = validation._Layout.build(obj)
    obj["ids"] = tuple(["same", "contents"])
    with pytest.raises(ValueError, match="mutated"):
        layout.record.check()


def test_nested_tuple_falls_back_and_preserves_original():
    value = (("x",),)
    layout = validation._Layout.build(value)
    assert layout.kind == "tuple" and layout.original() is value


@pytest.mark.parametrize(
    "factory",
    [
        lambda x: (x,),
        lambda x: namedtuple("Pair", "value")(x),
        lambda x: type("TupleSubclass", (tuple,), {})([x]),
    ],
)
def test_mutable_children_still_have_guards(factory):
    child = [1, 2]
    value = factory(child)
    layout = validation._Layout.build(value)
    assert layout.kind == "tuple"
    child.append(3)
    with pytest.raises(ValueError, match="mutated"):
        layout.record.check()


@pytest.mark.parametrize(
    "factory",
    [
        lambda x: (x,),
        lambda x: namedtuple("Pair", "value")(x),
        lambda x: type("TupleSubclass", (tuple,), {})([x]),
    ],
)
def test_tensor_children_still_have_cpu_and_mutation_checks(factory):
    value = factory(torch.zeros(2))
    validation.require_cpu(value)
    layout = validation._Layout.build(value)
    assert layout.kind == "tuple" and len(layout.record.tensors) == 1
    value[0].add_(1)
    with pytest.raises(ValueError, match="mutated"):
        layout.record.check()
    with pytest.raises(ValueError, match="CPU"):
        validation.require_cpu(factory(torch.empty(2, device="meta")))


def test_exact_str_subclass_mutable_dataclass_is_not_terminal():
    @dataclass
    class StringMetadata(str):
        values: list[int]

    value = (StringMetadata([1, 2]),)
    layout = validation._Layout.build(value)
    assert layout.kind == "tuple"
    value[0].values.append(3)
    with pytest.raises(ValueError, match="mutated"):
        layout.record.check()


def test_tuple_subclass_flat_terminals_is_not_shortcut():
    class Special(tuple):
        pass

    value = Special(["x", 1])
    layout = validation._Layout.build(value)
    assert layout.kind == "tuple" and layout.original() is value


def test_inference_tensor_is_not_skipped():
    with torch.inference_mode():
        value = (torch.zeros(1),)
    with pytest.raises(ValueError, match="versioned"):
        validation._Layout.build(value)
