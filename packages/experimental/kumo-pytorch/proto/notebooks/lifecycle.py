# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The notebook's contracts, models and rank functions (spawned ranks must import them).

PRAGMA-style lifecycle over H&M: pretrain a hierarchical encoder on token-capped batches
(masked values, next article, contrastive customer segments), fine-tune a LoRA classifier
for "buys next week", then score held-out anchors.
"""

from __future__ import annotations

import dataclasses
import subprocess
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from e2e.flows.hm_pragma import WIDTH, PragmaEncoder, vocabulary_size
from e2e.metrics import auroc
from kumo.pytorch.api import (
    Artifact,
    Batch,
    DataLoaderSpec,
    Encode,
    EntitySource,
    EventSource,
    Fields,
    Flatten,
    Input,
    LabelTarget,
    MatchingGroupTarget,
    NextTokenTarget,
    Padded,
    Raw,
    Separate,
    Tokens,
    Vocabulary,
)
from kumo.pytorch.models.fusion import add_transformer_lora
from kumo.pytorch.models.protocols import LabeledBatch, ModelState
from kumo.pytorch.objectives import (
    ClassificationObjective,
    ContrastiveObjective,
    MaskedValueObjective,
    NextTokenObjective,
)
from kumo.pytorch.runtime import DeviceStaging, RankContext
from proto.workload import token_capped_contract

#: Articles per customer in the next-token input (its most recent purchases).
NEXT_TOKENS = 48
#: Pass shape for every cell: up to 256 customers and 2048 history tokens per batch,
#: dealt to ranks in chunks of 8 batches (scheme A).
PASS: Mapping[str, int] = {"batch_size": 256, "chunk_batches": 8}
LORA_RANK = 8


# -- contracts ----------------------------------------------------------------------------


def pretraining_contract() -> DataLoaderSpec:
    """The token-capped PRAGMA contract plus a next-article sequence and a segment group."""
    contract = token_capped_contract()
    batch = contract.batch
    masked = dataclasses.replace(batch.targets["masked"], fields=("price", "channel"))
    inputs = {
        **batch.inputs,
        "articles": Input(
            EventSource(("transactions",), max_events=NEXT_TOKENS, keep="last"),
            Fields(
                (Encode("article", Vocabulary(), id_space="pragma"),),
                row=Tokens(),
                history=Flatten(max_tokens=NEXT_TOKENS, keep="last"),
            ),
            Padded(),
        ),
        "segment": Input(
            EntitySource(),
            Fields((Encode("club", Vocabulary()), Encode("news", Vocabulary()))),
            Separate(),
        ),
    }
    targets = {
        "masked": masked,
        "next": NextTokenTarget(input="articles"),
        "group": MatchingGroupTarget(input="segment", fields=("club", "news")),
    }
    return dataclasses.replace(
        contract, batch=dataclasses.replace(batch, inputs=inputs, targets=targets)
    )


def finetuning_contract(pretrained: Artifact) -> DataLoaderSpec:
    """The pretrained bound contract with the next-week label as its only target.

    Every input stays, used or not: dropping one drops its tokens from the pinned ID space.
    """
    bound = pretrained.bound_contract
    return dataclasses.replace(
        bound,
        batch=dataclasses.replace(
            bound.batch, targets={"label": LabelTarget("purchases_next_week", Raw())}
        ),
    )


# -- models -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tokens:
    """What `NextTokenObjective` and `ContrastiveObjective` read from a batch."""

    target_ids: torch.Tensor
    contrastive_groups: torch.Tensor


class PretrainModel(nn.Module):
    """One encoder, three objectives: masked values, next article (causal), segments."""

    def __init__(self, vocabulary: int, *, contrastive_weight: float = 0.1) -> None:
        super().__init__()
        self.encoder = PragmaEncoder(vocabulary)
        self.positions = nn.Embedding(NEXT_TOKENS, WIDTH)
        layer = nn.TransformerEncoderLayer(WIDTH, 4, 2 * WIDTH, 0.1, batch_first=True)
        self.causal = nn.TransformerEncoder(layer, 2)
        self.masked = MaskedValueObjective(self.encoder.tokens)
        self.next = NextTokenObjective(self.encoder.tokens)
        self.contrastive = ContrastiveObjective(temperature=0.5)
        self.contrastive_weight = contrastive_weight

    def forward(self, batch: Batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        customer, context = self.encoder(batch)
        masked = batch.targets["masked"]
        valid = masked["valid"]
        state = ModelState(
            context,
            valid,
            {"entity": customer},
            {
                "masked_value_embeddings": context[valid],
                "masked_value_targets": masked["values"][valid],
            },
        )
        masked_loss = self.masked(state, batch).loss

        articles = batch.inputs["articles"]
        ids, present = articles["value_ids"], articles["valid"]
        nxt = batch.targets["next"]
        values, valid = nxt["values"], nxt["valid"]
        if ids.shape[1] == 0:  # no customer has bought yet (e.g. a padding batch): one empty slot
            ids, values = ids.new_zeros(ids.shape[0], 1), values.new_zeros(values.shape[0], 1)
            present, valid = present.new_zeros(ids.shape), valid.new_zeros(ids.shape)
        length = ids.shape[1]
        hidden = self.encoder.tokens(ids) + self.positions.weight[:length]
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=ids.device), 1)
        hidden = self.causal(hidden, mask=causal, src_key_padding_mask=~present, is_causal=True)
        supervised = present & valid
        tokens = _Tokens(values, batch.targets["group"]["values"])
        next_loss = self.next(ModelState(hidden, supervised, {}, {}), tokens).loss
        contrastive_loss = self.contrastive(
            ModelState(hidden, supervised, {"entity": customer}, {}), tokens
        ).loss
        total = masked_loss + next_loss + self.contrastive_weight * contrastive_loss
        parts = {
            "masked": masked_loss.detach(),
            "next": next_loss.detach(),
            "contrastive": contrastive_loss.detach(),
        }
        return total, parts


class Classifier(nn.Module):
    """Fine-tuning: the encoder frozen with LoRA adapters, a two-class head on the summary."""

    def __init__(self, encoder: PragmaEncoder) -> None:
        super().__init__()
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        add_transformer_lora(encoder, rank=LORA_RANK)
        self.encoder = encoder
        self.objective = ClassificationObjective(WIDTH, 2)

    def logits(self, batch: Batch) -> torch.Tensor:
        customer, _ = self.encoder(batch)
        return self.objective.projection(customer)

    def forward(self, batch: Batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        customer, _ = self.encoder(batch)
        labels = (batch.targets["label"]["values"] > 0).long()
        state = ModelState(customer, labels > -1, {"entity": customer}, {})
        loss = self.objective(state, LabeledBatch(batch, labels)).loss
        return loss, {"classification": loss.detach()}


# -- measurement --------------------------------------------------------------------------


class GpuSampler:
    """``nvidia-smi`` every 100 ms for one GPU: mean utilization over a window."""

    def __init__(self, device: torch.device) -> None:
        self.samples: list[tuple[float, float]] = []
        self._process: subprocess.Popen[str] | None = None
        if device.type != "cuda":
            return
        self._process = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                str(device.index),
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "100",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        for line in self._process.stdout:
            text = line.strip()
            if text.replace(".", "", 1).isdigit():
                self.samples.append((time.perf_counter(), float(text)))

    def mean(self, begin: float, end: float) -> float:
        inside = [util for at, util in self.samples if begin <= at <= end]
        return sum(inside) / len(inside) if inside else -1.0

    def close(self) -> None:
        if self._process is not None:
            self._process.terminate()


@dataclass
class PassRecord:
    """One rank's pass: steps, steady rate, wait for data, GPU utilization, losses."""

    steps: int = 0
    first_batch_seconds: float = 0.0
    seconds: float = 0.0
    steady_batches_per_second: float = 0.0
    wait_ms_per_batch: float = 0.0
    gpu_util: float = -1.0
    losses: dict[str, list[float]] = field(default_factory=dict)


class Timed:
    """Batches staged on the rank's GPU (or taken as is on CPU), with the wait measured."""

    def __init__(self, batches: Iterator[Batch], device: torch.device) -> None:
        self._source = batches
        self._staging = DeviceStaging(batches, device) if device.type == "cuda" else None
        self._iterator: Iterator[Batch] = iter(
            self._staging if self._staging is not None else batches
        )
        self._wait = 0.0
        self.taken = 0

    def __iter__(self) -> Iterator[Batch]:
        return self

    def __next__(self) -> Batch:
        started = time.perf_counter()
        batch = next(self._iterator)
        self._wait += time.perf_counter() - started
        self.taken += 1
        return batch

    @property
    def wait_seconds(self) -> float:
        if self._staging is not None:
            return self._staging.stats.wait_seconds
        return self._wait

    def close(self) -> None:
        if self._staging is not None:
            self._staging.close()
        close = getattr(self._source, "close", None)
        if close is not None:
            close()


def _wrap(module: nn.Module, context: RankContext) -> nn.Module:
    module = module.to(context.device)
    if context.world_size == 1:
        return module
    ids = [context.device.index] if context.device.type == "cuda" else None
    return DistributedDataParallel(module, device_ids=ids)


def _train(
    context: RankContext,
    task_name: str,
    module: nn.Module,
    *,
    epochs: int,
    max_steps: int,
    lr: float,
    seed: int,
    log_every: int,
) -> PassRecord:
    task = context.tasks[task_name]
    wrapped = _wrap(module, context)
    optimizer = torch.optim.AdamW([p for p in wrapped.parameters() if p.requires_grad], lr=lr)
    sampler = GpuSampler(context.device)
    record = PassRecord()
    window: dict[str, list[float]] = {}
    wait = 0.0
    times: list[float] = []
    if context.world_size > 1:
        dist.barrier()
    begin = time.perf_counter()
    for epoch in range(epochs):
        batches = Timed(
            task.batches(
                **PASS,
                split="train",
                epoch=epoch,
                seed=seed,
                shuffle=True,
                rank=context.rank,
                world_size=context.world_size,
                output_format="model",
            ),
            context.device,
        )
        for batch in batches:
            wrapped.train()
            loss, parts = wrapped(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            times.append(time.perf_counter())
            for name, value in parts.items():
                window.setdefault(name, []).append(float(value))
            if len(times) % log_every == 0:
                for name, values in window.items():
                    record.losses.setdefault(name, []).append(float(np.mean(values)))
                window = {}
            if batches.taken >= max_steps:
                break
        wait += batches.wait_seconds
        batches.close()
    for name, values in window.items():
        record.losses.setdefault(name, []).append(float(np.mean(values)))
    if context.device.type == "cuda":
        torch.cuda.synchronize(context.device)
    end = time.perf_counter()
    sampler.close()
    record.steps = len(times)
    record.first_batch_seconds = times[0] - begin
    record.seconds = end - begin
    record.steady_batches_per_second = (
        (len(times) - 1) / (end - times[0]) if len(times) > 1 else 0.0
    )
    record.wait_ms_per_batch = 1000 * wait / max(1, len(times))
    record.gpu_util = sampler.mean(times[0], end)
    return record


# -- rank functions (each runs in every spawned rank) --------------------------------------


@dataclass(frozen=True)
class PretrainConfig:
    epochs: int = 1
    max_steps: int = 400
    lr: float = 2e-3
    seed: int = 0
    log_every: int = 25


@dataclass
class RankResult:
    rank: int
    attached_seconds: float
    startup_seconds: float  # kernel spawn to tasks adopted in this rank
    record: PassRecord
    state: dict[str, torch.Tensor] | None = None
    scores: dict[int, float] | None = None
    labels: dict[int, int] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _result(context: RankContext, record: PassRecord) -> RankResult:
    return RankResult(
        context.rank, context.attached_seconds, time.time() - context.spawned_at, record
    )


def pretrain(context: RankContext, config: PretrainConfig) -> RankResult:
    torch.manual_seed(config.seed)
    started = time.time()
    model = PretrainModel(vocabulary_size(context.tasks["pretrain"].manifest))
    startup = started - context.spawned_at
    record = _train(
        context,
        "pretrain",
        model,
        epochs=config.epochs,
        max_steps=config.max_steps,
        lr=config.lr,
        seed=config.seed,
        log_every=config.log_every,
    )
    result = RankResult(context.rank, context.attached_seconds, startup, record)
    if context.rank == 0:
        result.state = {k: v.detach().cpu() for k, v in model.encoder.state_dict().items()}
    return result


@dataclass(frozen=True)
class FinetuneConfig:
    encoder_state: dict[str, torch.Tensor] | None  # None: no pretraining (the baseline)
    epochs: int = 1
    max_steps: int = 300
    lr: float = 3e-3
    seed: int = 0
    log_every: int = 25
    val_steps: int = 100


def _scores(
    context: RankContext,
    task_name: str,
    model: Classifier,
    *,
    split: str,
    max_steps: int,
    labels: bool,
) -> tuple[dict[int, float], dict[int, int], PassRecord]:
    task = context.tasks[task_name]
    sampler = GpuSampler(context.device)
    scores: dict[int, float] = {}
    truth: dict[int, int] = {}
    model.eval()
    times: list[float] = []
    begin = time.perf_counter()
    batches = Timed(
        task.batches(
            **PASS,
            split=split,
            rank=context.rank,
            world_size=context.world_size,
            output_format="model",
        ),
        context.device,
    )
    with torch.no_grad():
        for batch in batches:
            probability = torch.softmax(model.logits(batch), -1)[:, 1].double().cpu().tolist()
            padding = batch.metadata["is_padding"].tolist()
            ids = list(batch.metadata["sample_ids"])
            label_values = (
                (batch.targets["label"]["values"] > 0).long().cpu().tolist()
                if labels
                else [0] * len(ids)
            )
            for sample, value, pad, label in zip(
                ids, probability, padding, label_values, strict=True
            ):
                if not pad:
                    scores[int(sample)] = value
                    truth[int(sample)] = label
            times.append(time.perf_counter())
            if batches.taken >= max_steps:
                break
    if context.device.type == "cuda":
        torch.cuda.synchronize(context.device)
    end = time.perf_counter()
    batches.close()
    sampler.close()
    record = PassRecord(
        steps=len(times),
        first_batch_seconds=times[0] - begin if times else 0.0,
        seconds=end - begin,
        steady_batches_per_second=(len(times) - 1) / (end - times[0]) if len(times) > 1 else 0.0,
        wait_ms_per_batch=1000 * batches.wait_seconds / max(1, len(times)),
        gpu_util=sampler.mean(times[0], end) if times else -1.0,
    )
    return scores, truth, record


def finetune(context: RankContext, config: FinetuneConfig) -> RankResult:
    torch.manual_seed(config.seed)
    started = time.time()
    encoder = PragmaEncoder(vocabulary_size(context.tasks["finetune"].manifest))
    if config.encoder_state is not None:
        encoder.load_state_dict(config.encoder_state)
    model = Classifier(encoder)
    record = _train(
        context,
        "finetune",
        model,
        epochs=config.epochs,
        max_steps=config.max_steps,
        lr=config.lr,
        seed=config.seed,
        log_every=config.log_every,
    )
    scores, truth, validation = _scores(
        context, "finetune", model, split="val", max_steps=config.val_steps, labels=True
    )
    result = RankResult(
        context.rank, context.attached_seconds, started - context.spawned_at, record
    )
    result.scores, result.labels = scores, truth
    result.extra["validation"] = validation
    if context.rank == 0:
        result.state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return result


@dataclass(frozen=True)
class InferConfig:
    model_state: dict[str, torch.Tensor]
    out: str
    max_steps: int = 1_000_000


def infer(context: RankContext, config: InferConfig) -> RankResult:
    started = time.time()
    model = Classifier(PragmaEncoder(vocabulary_size(context.tasks["infer"].manifest)))
    model.load_state_dict(config.model_state)
    model = model.to(context.device)
    scores, _, record = _scores(
        context, "infer", model, split="test", max_steps=config.max_steps, labels=False
    )
    ids = sorted(scores)
    out = Path(config.out)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "sample_id": pa.array(ids, pa.int64()),
                "score": pa.array([scores[i] for i in ids], pa.float64()),
            }
        ),
        out / f"predictions-rank{context.rank}.parquet",
    )
    result = RankResult(
        context.rank, context.attached_seconds, started - context.spawned_at, record
    )
    result.extra["predictions"] = len(ids)
    return result


@dataclass(frozen=True)
class DumpConfig:
    task: str
    out: str
    batches: int = 3
    epoch: int = 0
    seed: int = 0


def dump_batches(context: RankContext, config: DumpConfig) -> RankResult:
    """The rank's first few batches as delivered (before device staging), saved to disk."""
    task = context.tasks[config.task]
    iterator = task.batches(
        **PASS,
        split="train",
        epoch=config.epoch,
        seed=config.seed,
        shuffle=True,
        rank=context.rank,
        world_size=context.world_size,
        output_format="model",
    )
    taken: list[Batch] = []
    for batch in iterator:
        taken.append(batch)
        if len(taken) >= config.batches:
            break
    iterator.close()  # type: ignore[attr-defined]
    torch.save(
        {"batches": taken, "fingerprints": dict(task.fingerprints)},
        Path(config.out) / f"rank{context.rank}.pt",
    )
    return _result(context, PassRecord(steps=len(taken)))


def local_batches(task: Any, config: DumpConfig, rank: int, world_size: int) -> list[Batch]:
    """The same rank's first batches from a task materialized under `Runtime.local()`."""
    iterator = task.batches(
        **PASS,
        split="train",
        epoch=config.epoch,
        seed=config.seed,
        shuffle=True,
        rank=rank,
        world_size=world_size,
        output_format="model",
    )
    taken: list[Batch] = []
    for batch in iterator:
        taken.append(batch)
        if len(taken) >= config.batches:
            break
    iterator.close()
    return taken


# -- kernel-side summaries ------------------------------------------------------------------


def cell_row(
    name: str, wall: float, results: Sequence[RankResult], *, record: str = "record"
) -> dict[str, Any]:
    """One table row per cell: rates summed over ranks; wait, GPU util and startup averaged."""
    records = [r.record if record == "record" else r.extra[record] for r in results]
    return {
        "cell": name,
        "wall_s": round(wall, 1),
        "rank_startup_s": round(max(r.startup_seconds for r in results), 1),
        "steps_per_rank": min(p.steps for p in records),
        "batches_per_s": round(sum(p.steady_batches_per_second for p in records), 1),
        "rank_wait_ms_per_batch": round(float(np.mean([p.wait_ms_per_batch for p in records])), 2),
        "gpu_util_pct": round(float(np.mean([p.gpu_util for p in records])), 1),
        "first_batch_s": round(max(p.first_batch_seconds for p in records), 2),
    }


def loss_curve(results: Sequence[RankResult]) -> dict[str, list[float]]:
    """Rank 0's windowed losses (the objectives' global means, so every rank agrees)."""
    return {
        name: [round(v, 4) for v in values] for name, values in results[0].record.losses.items()
    }


def validation_auroc(results: Sequence[RankResult]) -> float:
    scores: dict[int, float] = {}
    labels: dict[int, int] = {}
    for result in results:
        scores.update(result.scores or {})
        labels.update(result.labels or {})
    ids = sorted(scores)
    return float(auroc(np.array([labels[i] for i in ids]), np.array([scores[i] for i in ids])))
