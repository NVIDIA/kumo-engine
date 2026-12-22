# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Retained values own storage only when they reference packed input buffers."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from kumo_core.diskgraph.hetero_batch import coalesce_hetero_batch
from kumo_core.diskgraph.packed_loader import (
    _copy_packed_tensors,
    _PackedHeteroData,
    _receive_batch,
)
from kumo_core.evaluation.classification import BinaryAUROC
from kumo_core.train.base_module import BaseLightningModule, _to_cpu
from kumoapi.task import TaskType
from kumoapi.train import TrainingStage
from torch import Tensor
from torch_geometric.data import HeteroData


def _batch(packed: bool) -> HeteroData:
    """Build small retained fields and larger topology/features of both dtypes."""
    batch = HeteroData()
    batch["node"].n_id = torch.arange(4)
    batch["node"].time = torch.tensor([100, 200])
    batch["node"].y = torch.tensor([0, 1])
    batch["node"].x = torch.arange(800, dtype=torch.float32).view(4, 200)
    batch["node", "edge", "node"].edge_index = torch.zeros(2, 1000, dtype=torch.long)
    if packed:
        received = _receive_batch(coalesce_hetero_batch(batch))
        assert isinstance(received, _PackedHeteroData)
        return received
    for value in (batch["node"].n_id, batch["node"].time, batch["node"].y):
        value.share_memory_()
    return batch


@pytest.mark.parametrize("packed", [False, True])
def test_only_retained_packed_views_are_copied(packed: bool) -> None:
    """Plain shared inputs and independent computed outputs avoid extra copies."""
    batch = _batch(packed)
    time = batch["node"].time
    independent = time + 1
    values = {
        "time": time,
        "alias": time,
        "id": batch["node"].n_id[:2],
        "target": batch["node"].y,
        "computed": independent,
        "metadata": None,
    }

    retained = _copy_packed_tensors(values, batch)

    for key in ("time", "id", "target"):
        source = cast(Tensor, values[key])
        output = cast(Tensor, retained[key])
        torch.testing.assert_close(output, source)
        assert (
            output.untyped_storage()._cdata != source.untyped_storage()._cdata
        ) is packed
        if packed:
            assert (
                output.untyped_storage().nbytes()
                == output.numel() * output.element_size()
            )
    assert retained["time"] is retained["alias"]
    assert retained["computed"] is independent
    assert retained["metadata"] is None
    if not packed:
        assert retained is values
    assert _copy_packed_tensors(retained, batch)["time"] is retained["time"]


@pytest.mark.parametrize("packed", [False, True])
def test_cpu_output_retention_covers_nested_distributions(packed: bool) -> None:
    """Nested tensors detach recursively while only packed storage is copied."""
    batch = _batch(packed)
    value = batch["node"].x[:, 0]
    output = _to_cpu({"time": batch["node"].time, "prob": {"mean": value}}, batch)
    assert (
        output["prob"]["mean"].untyped_storage()._cdata
        != value.untyped_storage()._cdata
    ) is packed
    torch.testing.assert_close(output["prob"]["mean"], value)


def test_retained_cpu_outputs_release_original_batch_buffers() -> None:
    """Keeping timestamps/targets alive must not keep topology/features alive."""
    batch = _batch(True)
    storage = weakref.ref(batch["node"].time.untyped_storage())
    output = _to_cpu({"time": batch["node"].time, "target": batch["node"].y}, batch)

    del batch
    gc.collect()

    assert storage() is None
    torch.testing.assert_close(output["time"], torch.tensor([100, 200]))
    torch.testing.assert_close(output["target"], torch.tensor([0, 1]))


@pytest.mark.parametrize("packed", [False, True])
def test_classification_metric_target_uses_conditional_copy(packed: bool) -> None:
    """Actual AUROC accumulation releases packed categorical target storage."""
    batch = _batch(packed)
    metric = BinaryAUROC()
    module = cast(
        BaseLightningModule,
        SimpleNamespace(
            task_type=TaskType.BINARY_CLASSIFICATION,
            metric_store=SimpleNamespace(get_metric_collection=lambda stage: metric),
        ),
    )
    target = batch["node"].y

    BaseLightningModule.update_metrics(
        module, TrainingStage.TRAIN, torch.tensor([0.2, 0.8]), target, batch=batch
    )

    retained = metric.target[0]
    assert (
        retained.untyped_storage()._cdata != target.untyped_storage()._cdata
    ) is packed
    assert metric.compute().item() == 1


@pytest.mark.parametrize("stage", ["validation", "test"])
@pytest.mark.parametrize("packed", [False, True])
def test_evaluation_accumulation_uses_batch_ownership(stage: str, packed: bool) -> None:
    """Run the real evaluation callback through its output-retention boundary."""
    batch = _batch(packed)
    module = cast(
        BaseLightningModule,
        SimpleNamespace(
            _batch_dump_dir="",
            explainers=[],
            is_explaining=lambda: False,
            is_fitting=False,
            _validation_step_outputs=[],
            _test_step_outputs=[],
            evaluation_step=lambda batch, stage, index: {"time": batch["node"].time},
        ),
    )

    if stage == "validation":
        BaseLightningModule.validation_step(module, batch, 0)
        output = module._validation_step_outputs[0]
    else:
        BaseLightningModule.test_step(module, batch, 0)
        output = module._test_step_outputs[0]

    retained = output["time"]
    assert isinstance(retained, Tensor)
    assert (
        retained.untyped_storage()._cdata != batch["node"].time.untyped_storage()._cdata
    ) is packed


@pytest.mark.parametrize("packed", [False, True])
def test_prediction_updates_shared_output_dictionary(packed: bool) -> None:
    """The writer's pending dictionary sees the module's independent CPU fields."""
    batch = _batch(packed)
    output = {"time": batch["node"].time, "id": batch["node"].n_id[:2]}
    pending = output
    module = cast(BaseLightningModule, SimpleNamespace(explainers=[]))

    with torch.enable_grad():
        BaseLightningModule.on_predict_batch_end(module, output, batch, 0)

    assert output is pending
    assert (
        pending["time"].untyped_storage()._cdata
        != batch["node"].time.untyped_storage()._cdata
    ) is packed


def test_multiple_packed_graphs_protect_all_input_storages() -> None:
    """Hyperedge batches may retain values from more than one input graph."""
    first, second = _batch(True), _batch(True)
    output = _copy_packed_tensors((first["node"].y, second["node"].y), (first, second))
    for copied, batch in zip(output, (first, second), strict=True):
        assert (
            copied.untyped_storage()._cdata != batch["node"].y.untyped_storage()._cdata
        )


def test_pin_memory_refreshes_storage_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Copies after pinning recognize new buffers and release old shared buffers."""
    batch = _batch(True)
    original = weakref.ref(batch["node"].time.untyped_storage())
    monkeypatch.setattr(Tensor, "pin_memory", lambda tensor: tensor.clone())

    batch.pin_memory()
    gc.collect()
    output = _copy_packed_tensors(batch["node"].time, batch)

    assert original() is None
    assert (
        output.untyped_storage()._cdata != batch["node"].time.untyped_storage()._cdata
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_transfer_needs_no_additional_retention_copy() -> None:
    """GPU outputs avoid retention clones and perform only their CPU transfer."""
    batch = _batch(True).to("cuda")
    value = batch["node"].time
    assert _copy_packed_tensors(value, batch) is value
    output = _to_cpu({"time": value}, batch)
    assert output["time"].device.type == "cpu"
    torch.testing.assert_close(output["time"], value.cpu())
