# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight training work and process-resource observations."""

import resource
import sys
import time

import pytorch_lightning as pl
from kumo_core.encoders.fused.sequence import FusedSequenceEncoder


def process_resources() -> dict:
    """Cumulative process usage; child values include only reaped children."""
    result = {}
    for name, who in (('self', resource.RUSAGE_SELF), ('children', resource.RUSAGE_CHILDREN)):
        usage = resource.getrusage(who)
        result[name] = dict(user_cpu_seconds=usage.ru_utime, system_cpu_seconds=usage.ru_stime,
                            max_rss_bytes=usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
                            minor_faults=usage.ru_minflt, major_faults=usage.ru_majflt,
                            input_blocks=usage.ru_inblock, output_blocks=usage.ru_oublock)
    return result


class EpochObserver(pl.Callback):
    """Observe natural batch counts and fused encoder gradient participation."""

    def __init__(self) -> None:
        self.records: list[dict] = []
        self._gradients: dict[int, list[dict]] = {}
        self._started = time.perf_counter()

    def on_after_backward(self, trainer: pl.Trainer, module: pl.LightningModule) -> None:
        epoch = int(trainer.current_epoch) + 1
        if epoch in self._gradients:
            return
        modules = []
        for name, encoder in module.named_modules():
            if isinstance(encoder, FusedSequenceEncoder):
                parameters = list(encoder.parameters())
                modules.append(dict(module_path=name, columns=encoder.col_names,
                                    dimensions=encoder.col_dims, scalers=encoder.scalers,
                                    mode=encoder.enc_mode,
                                    parameter_devices=sorted({str(p.device) for p in parameters}),
                                    gradient_materialized=any(p.grad is not None for p in parameters
                                                              if p.requires_grad)))
        if not modules or any(item['gradient_materialized'] for item in modules):
            self._gradients[epoch] = modules

    def on_train_epoch_end(self, trainer: pl.Trainer, module: pl.LightningModule) -> None:
        epoch = int(trainer.current_epoch) + 1
        progress = trainer.fit_loop.epoch_loop.batch_progress.current
        self.records.append(dict(epoch=epoch, completed_batches=int(progress.completed),
                                 expected_batches=int(trainer.num_training_batches),
                                 global_step=int(trainer.global_step),
                                 fused_sequence_modules=self._gradients.get(epoch, []),
                                 elapsed_seconds=time.perf_counter() - self._started))
