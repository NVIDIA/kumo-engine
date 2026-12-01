# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytorch_lightning as pl
import torch
from kumo_core.encoders.fused.sequence import FusedSequenceEncoder
from kumoapi.encoder import NumericalList
from kumoapi.typing import ColStatType
from observations import EpochObserver, process_resources
from torch.utils.data import DataLoader, TensorDataset
from torch_frame.data import MultiEmbeddingTensor


class TinyModel(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        encoder = NumericalList()
        encoder._stats = {ColStatType.SEQUENCE_MAX_LENGTH: 2,
                          ColStatType.SEQUENCE_MIN_LENGTH: 2}
        self.sequence = FusedSequenceEncoder({'features': encoder}, exclude_cols=[],
                                             out_channels=1, enc_mode='fuse')

    def training_step(self, batch, batch_idx):
        features = MultiEmbeddingTensor.from_tensor_list([batch[0]])
        return self.sequence(features).square().mean()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=.01)


def test_natural_epoch_observation() -> None:
    observer = EpochObserver()
    trainer = pl.Trainer(max_epochs=2, accelerator='cpu', devices=1, logger=False,
                         enable_checkpointing=False, enable_progress_bar=False,
                         enable_model_summary=False, callbacks=[observer])
    trainer.fit(TinyModel(), DataLoader(TensorDataset(torch.ones(6, 2)), batch_size=2))
    assert [item['epoch'] for item in observer.records] == [1, 2]
    assert [item['completed_batches'] for item in observer.records] == [3, 3]
    assert [item['expected_batches'] for item in observer.records] == [3, 3]
    assert [item['global_step'] for item in observer.records] == [3, 6]
    for epoch in observer.records:
        assert epoch['fused_sequence_modules'] == [dict(
            module_path='sequence', columns=['features'], dimensions=[2], scalers=[None],
            mode='fuse', parameter_devices=['cpu'], gradient_materialized=True)]


def test_process_resource_units() -> None:
    usage = process_resources()
    assert usage['self']['max_rss_bytes'] > 1024**2
    assert usage['self']['user_cpu_seconds'] >= 0
    assert usage['children']['system_cpu_seconds'] >= 0
