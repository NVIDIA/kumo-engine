# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native sampling, Python actor encoding, async delivery, and Lightning fit."""

import json
from collections.abc import Iterator
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest
from test_runtime_batch_iterator_e2e import (
    _sampling_plan,
    seed_table_fixture,  # noqa: F401 -- shared native ingest fixture
)

pytest.importorskip("ray")
pytest.importorskip("kumo_core")

import pytorch_lightning as pl
import ray
import torch
from diskgraph import RuntimeIndex, SamplingOptions
from kumo_core.diskgraph.batch_contract import BatchRequest, SamplingContractError
from kumo_core.diskgraph.lightning_data import (
    DiskgraphLightningDataModule,
    DiskgraphTaskBatchIterable,
    RemoteDataLoader,
)
from kumo_core.diskgraph.ray_sampling import (
    RayBackendConfig,
    RayRuntimeIndex,
    ReplicaConfig,
    SamplerActor,
    start_sampling_replicas,
    stop_sampling_replicas,
)
from kumo_core.encoders.target.numerical import NumericalTargetEncoder
from kumo_core.encoders.tensor_mapper import NumericalTensorMapper
from kumo_core.task_dataset import DiskgraphTaskManifest
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from torch_frame import TensorFrame
from torch_geometric.data import HeteroData


@pytest.fixture(scope="module")
def remote_module(
    seed_table_fixture: dict[str, str | int],  # noqa: F811 -- imported fixture
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[DiskgraphLightningDataModule]:
    """Start actual native actors with the DataModule's fitted Python encoder."""
    root = tmp_path_factory.mktemp("remote_datamodule")
    original = Path(str(seed_table_fixture["manifest_path"]))
    runtime = json.loads(original.read_text())
    runtime["stages"] = {
        stage: runtime["stages"]["train"]
        for stage in ("train", "val", "test", "predict")
    }
    manifest_path = root / "runtime_manifest.json"
    manifest_path.write_text(json.dumps(runtime))
    (root / "split_info.json").write_text(
        json.dumps(
            {
                "stage_counts": {
                    stage: seed_table_fixture["n_seeds"] for stage in runtime["stages"]
                },
                "stage_seed_times": {
                    "val": [1_000_000_000_000, 1_000_000_000_000],
                    "test": [2_000_000_000_000, 2_000_000_000_000],
                    "predict": [3_000_000_000_000, 3_000_000_000_000],
                },
            }
        )
    )
    manifest = DiskgraphTaskManifest(
        str(root / "manifest.json"),
        str(manifest_path),
        {"artifact_root": str(root), "split_info_path": "split_info.json"},
        {
            "train_table_name": "train_seeds",
            "seed_node_type": "users",
            "target_node_type": "orders",
            "task_type": "regression",
            "train_table_columns": {
                "seed_id_column": "ENTITY1",
                "target_column": "TARGET1",
                "time_column": "TIMESTAMP",
            },
        },
        {
            "node_types": {
                "users": {"mapper_key": "users", "feature_columns": []},
                "orders": {"mapper_key": "orders", "feature_columns": ["order_id"]},
            }
        },
        {"graph_index_path": str(seed_table_fixture["parent_root"])},
    )
    module = DiskgraphLightningDataModule(
        manifest,
        {"users": {}, "orders": {"order_id": NumericalTensorMapper()}},
        sampling_plan=_sampling_plan(),
        train_batch_size=2,
        eval_batch_size=2,
        base_seed=42,
        shuffle_train=False,
        num_workers=4,
        prefetch_factor=1,
        runtime_options={"num_threads": 1},
        resolve_entity_node_type="users",
        target_encoder=NumericalTargetEncoder(offset=0, scale=1),
    )
    snapshot = Path(str(seed_table_fixture["parent_root"])) / "index_metadata.json"
    encoder = module.remote_batch_encoder()
    snapshot_digest = sha256(snapshot.read_bytes()).hexdigest()
    task_digest = sha256(manifest_path.read_bytes()).hexdigest()
    ray.init(
        num_cpus=2,
        namespace="remote-datamodule",
        include_dashboard=False,
        object_store_memory=100 * 1024**2,
        _node_ip_address="127.0.0.1",
    )
    actors: tuple[SamplerActor, ...] = ()
    try:
        placement = NodeAffinitySchedulingStrategy(
            ray.get_runtime_context().get_node_id(), soft=False
        )
        config = ReplicaConfig(
            str(manifest_path),
            str(snapshot),
            snapshot_digest,
            task_digest,
            42,
            1,
            encoder,
        )
        actors = start_sampling_replicas([config, config], [placement, placement])
        module.sampling_backend = RayBackendConfig(
            actors,
            task_digest,
            42,
            None,
        )
        yield module
    finally:
        module.teardown()
        stop_sampling_replicas(actors)
        ray.shutdown()


def test_remote_training_and_evaluation_batches_match_local(
    remote_module: DiskgraphLightningDataModule,
) -> None:
    """Use the same epoch/options, mappers, labels, graph, and sampled counts."""
    module = remote_module
    backend = module.sampling_backend
    assert backend is not None
    loader = module.train_dataloader()
    assert isinstance(loader, RemoteDataLoader)
    assert loader.num_workers == 0
    source = cast(DiskgraphTaskBatchIterable, loader.dataset)
    assert source is loader._batch_dataset
    assert source.sampling_prefetch_factor == module.prefetch_factor == 1
    requests = list(source.iter_requests())
    assert len(requests) == len(loader) > 0
    index = RuntimeIndex(
        module.task_manifest.runtime_manifest_path, rnd_seed=42, num_threads=1
    )
    context, _ = index.iter(requests[0].options)
    encoder = module.remote_batch_encoder()
    references = {
        tuple(request.seed_ids): encoder(context.sample_request(list(request.seed_ids)))
        for request in requests
    }
    with (
        patch(
            "kumo_core.diskgraph.lightning_data.runtime_batch_to_hetero",
            side_effect=AssertionError("remote batches must not be re-encoded"),
        ) as trainer_encode,
        patch(
            "torch.storage._load_from_bytes",
            side_effect=AssertionError("remote batches must use the tensor codec"),
        ),
    ):
        received = list(loader)
    trainer_encode.assert_not_called()
    assert len(received) == len(references)
    for actual in received:
        key = tuple(actual["users"].input_id.tolist())
        expected = references[key]
        assert set(actual.node_types) == set(expected.node_types)
        assert set(actual.edge_types) == set(expected.edge_types)
        for name in actual.node_types + actual.edge_types:
            assert set(actual[name].keys()) == set(expected[name].keys())
            for attribute, value in expected[name].items():
                received_value = actual[name][attribute]
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(received_value, value)
                elif isinstance(value, TensorFrame):
                    assert received_value.col_names_dict == value.col_names_dict
                    assert received_value.num_rows == value.num_rows
                    for stype, tensor in value.feat_dict.items():
                        torch.testing.assert_close(
                            received_value.feat_dict[stype], tensor
                        )
                else:
                    assert received_value == value
    for method in (
        module.val_dataloader,
        module.test_dataloader,
        module.predict_dataloader,
    ):
        module.sampling_backend = None
        workers = module.num_workers
        module.num_workers = 0
        local = method()
        try:
            expected = {
                tuple(batch["users"].input_id.tolist()): batch for batch in local
            }
        finally:
            module.shutdown_dataloader_workers()
            module.num_workers = workers
            module.sampling_backend = backend
        remote = method()
        assert isinstance(remote, RemoteDataLoader)
        assert remote.num_workers == 0
        assert remote._batch_dataset.sampling_prefetch_factor == 1
        assert not remote.in_order
        assert all(
            request.attach_pkeys for request in remote._batch_dataset.iter_requests()
        )
        try:
            with (
                patch(
                    "diskgraph.RuntimeIndex",
                    side_effect=AssertionError(
                        "evaluation must not sample on the driver"
                    ),
                ),
                patch(
                    "kumo_core.diskgraph.lightning_data.runtime_batch_to_hetero",
                    side_effect=AssertionError("evaluation must be encoded on actors"),
                ),
            ):
                actual_batches = list(remote)
            assert len(actual_batches) == len(expected)
            for actual in actual_batches:
                reference = expected[tuple(actual["users"].input_id.tolist())]
                assert actual["users"].pkey.equals(reference["users"].pkey)
                torch.testing.assert_close(
                    actual["train_seeds"].time, reference["train_seeds"].time
                )
        finally:
            module.shutdown_dataloader_workers()
    module.sampling_backend = replace(backend, engine_seed=43)
    try:
        with pytest.raises(SamplingContractError, match="seed differs"):
            module.train_dataloader()
    finally:
        module.sampling_backend = backend


@pytest.mark.parametrize(
    "stage, anchor_seconds", [("val", 1000), ("test", 2000), ("predict", 3000)]
)
def test_remote_rhs_samples_catalog_with_active_anchor_loader(
    remote_module: DiskgraphLightningDataModule,
    stage: str,
    anchor_seconds: int,
) -> None:
    """Sample the RHS at its stage anchor while the main loader is prefetching.

    Args:
        remote_module: DataModule with native Ray sampler actors.
        stage: Stage that owns the main loader and RHS catalog pass.
        anchor_seconds: Expected RHS seed time in seconds.
    """
    module = remote_module
    make_rhs = getattr(module, f"rhs_{stage}_dataloader")
    make_anchors = getattr(module, f"{stage}_dataloader")
    backend = module.sampling_backend
    module.sampling_backend = None
    try:
        local_loader = make_rhs()
        local_source = cast(DiskgraphTaskBatchIterable, local_loader.dataset)
        local = {
            tuple(batch["orders"].n_id[: batch["orders"].batch_size].tolist()): batch
            for batch in local_loader
        }
    finally:
        module.sampling_backend = backend
    anchors = make_anchors()
    assert isinstance(anchors, RemoteDataLoader)

    with (
        anchors,
        patch("diskgraph.RuntimeIndex", side_effect=AssertionError("driver sampling")),
        patch(
            "kumo_core.diskgraph.lightning_data.runtime_batch_to_hetero",
            side_effect=AssertionError("driver encoding"),
        ),
    ):
        anchor_iter = iter(anchors)
        rhs = make_rhs()
        assert isinstance(rhs, RemoteDataLoader)
        assert rhs.num_workers == 0 and not rhs.in_order
        assert rhs._batch_dataset.sampling_prefetch_factor == module.prefetch_factor
        requests = list(rhs._batch_dataset.iter_requests())
        assert requests
        for request in requests:
            assert not request.attach_pkeys
            projections = request.options.projections
            assert projections is not None
            assert projections == local_source.projections
            assert "user_id" not in projections["users"]
            assert "order_id" in projections["orders"]  # Also a model feature.
            assert "order_time" in projections["orders"]
        with rhs:
            received = list(rhs)
        anchor_batches = list(anchor_iter)
        assert len(anchor_batches) == len(anchors)
        assert all("pkey" in batch["users"] for batch in anchor_batches)

    assert len(received) == len(local) > 1
    seen = set()
    for batch in received:
        target = batch["orders"]
        key = tuple(target.n_id[: target.batch_size].tolist())
        assert key not in seen
        seen.add(key)
        reference = local[key]["orders"]
        assert "pkey" not in reference
        assert "pkey" not in target
        torch.testing.assert_close(target.seed_time, reference.seed_time)
        torch.testing.assert_close(target.tf.feat_dict, reference.tf.feat_dict)
        assert torch.all(target.seed_time == anchor_seconds * 10**9)


class _Model(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.validation_batches = 0

    def training_step(self, batch: HeteroData, batch_idx: int) -> torch.Tensor:
        assert batch["orders"].tf.num_cols > 0
        return (self.weight - batch["train_seeds"].y.float().mean()).square()

    def validation_step(self, batch: HeteroData, batch_idx: int) -> None:
        assert torch.isfinite(batch["train_seeds"].y).all()
        self.validation_batches += 1

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.01)


def test_lightning_fit_restarts_remote_epochs_and_drains_on_limit(
    remote_module: DiskgraphLightningDataModule,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise optimizer steps, epoch restart, and an early training limit."""
    epochs: list[int] = []
    original_schedule = RayRuntimeIndex.iter_requests

    def record_schedule(
        index: RayRuntimeIndex,
        options: SamplingOptions,
    ) -> tuple[Iterator[BatchRequest], int]:
        if options.stage == "train":
            epochs.append(options.epoch)
        return original_schedule(index, options)

    monkeypatch.setattr(RayRuntimeIndex, "iter_requests", record_schedule)
    model = _Model()
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=2,
        limit_train_batches=2,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        callbacks=[DiskgraphLightningDataModule.shuffle_stream_callback()],
    )
    trainer.fit(model, datamodule=remote_module)
    assert epochs == [0, 1]
    assert trainer.global_step == 4
    assert model.weight.item() != 1.0
    assert model.validation_batches == 2
    assert remote_module.active_dataloader_worker_pids == ()
    for loader in remote_module._remote_loaders:
        active = loader._batch_dataset._remote_iterator
        assert active is None or (active.closed and not active._dispatcher.is_alive())
