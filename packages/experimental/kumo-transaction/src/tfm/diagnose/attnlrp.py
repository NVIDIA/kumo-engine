# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental AttnLRP for one scalar of an evaluation-mode PRAGMA-like model.

The local backward rules implement Achtibat et al. (ICML 2024), sections 3.2-3.3:
https://proceedings.mlr.press/v235/achtibat24a.html . TimeRoPE angles condition
the linear rotation. Calendar relevance is measured at the sin/cos inputs.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tfm.contracts.kvt import KeyValueTimeBatch
from tfm.features.tokenizers.key_value_time import EVT, MASK, USR
from tfm.inference.churn_bundle import EMBEDDING_ATOL
from tfm.layers.kvt_encoders import EncoderBlock, KVTEventEncoder, sinusoidal_position
from tfm.layers.masks import attention_bias
from tfm.layers.profile_history import ProfileHistoryModel
from tfm.pooling.usr_token import UsrTokenPool
from tfm.position.time_rope import TimeRoPEModule, rotate_half


@dataclass(frozen=True)
class MaskedLogit:
    """Logit at one already-masked event and token position, for one vocabulary id."""

    event: int
    position: int
    token_id: int


@dataclass(frozen=True)
class UsrCoordinate:
    """One coordinate of the pooled customer vector."""

    index: int


@dataclass(frozen=True)
class NeuralExplanation:
    """Occurrence-level signed relevance and the independent forward comparison."""

    value: float
    probability: float | None
    embedding: Tensor
    relevance: dict[str, Tensor]
    accounting: dict[str, float]
    embedding_max_abs_diff: float
    target_abs_diff: float
    runtime_seconds: float
    peak_cuda_bytes: int | None


BackwardRule = Callable[..., tuple[Tensor, ...]]


class _LocalRule(torch.autograd.Function):
    """Let autograd transport relevance along indexing, packing and concatenation.

    Only computational layers replace their local VJP. The output of each
    backward rule already contains relevance (the top-level seed is the scalar).
    """

    @staticmethod
    def forward(
        ctx: Any, operation: Callable[..., Tensor], distribute: BackwardRule, *inputs: Tensor
    ) -> Tensor:
        output = operation(*inputs)
        ctx.distribute = distribute
        ctx.save_for_backward(output, *inputs)
        return output

    @staticmethod
    def backward(ctx: Any, relevance: Tensor) -> tuple[Any, ...]:
        return None, None, *ctx.distribute(relevance.float(), *ctx.saved_tensors)


class _Rules:
    def __init__(self, lrp: bool, epsilon: float = 1e-6) -> None:
        self.lrp = lrp
        self.epsilon = epsilon
        self.losses: dict[str, list[Tensor]] = {
            "bias": [],
            "stabilizer": [],
            "softmax_bias": [],
        }

    def apply(
        self, forward: Callable[..., Tensor], backward: BackwardRule, *inputs: Tensor
    ) -> Tensor:
        if self.lrp:
            return cast(Tensor, _LocalRule.apply(forward, backward, *inputs))
        return forward(*inputs)

    def density(self, relevance: Tensor, output: Tensor, bias: Tensor | None = None) -> Tensor:
        """R/(y + sign(y) epsilon), with +epsilon for exactly zero."""
        stabilizer = torch.where(output < 0, -self.epsilon, self.epsilon)
        density = relevance / (output.float() + stabilizer)
        self.losses["stabilizer"].append((density * stabilizer).sum(dtype=torch.float64))
        if bias is not None:
            self.losses["bias"].append((density * bias).sum(dtype=torch.float64))
        return density

    def linear(self, x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
        def backward(r: Tensor, y: Tensor, x: Tensor) -> tuple[Tensor]:
            density = self.density(r, y, bias)
            return (x * (density @ weight.float()),)

        return self.apply(lambda x: F.linear(x, weight, bias), backward, x)

    def logit(self, states: Tensor, weight: Tensor, row: int, target: MaskedLogit) -> Tensor:
        # Preserve the deployed head's matrix shape. Evaluating a single dot
        # as a GEMV can change FP32 rounding by more than the replay tolerance.
        position = (row, target.event, target.position)

        def forward(x: Tensor) -> Tensor:
            logits = torch.matmul(x, weight.t())
            return logits[*position, target.token_id].clone()

        def backward(r: Tensor, y: Tensor, x: Tensor) -> tuple[Tensor]:
            result = torch.zeros_like(x)
            result[position] = x[position] * weight[target.token_id] * self.density(r, y)
            return (result,)

        return self.apply(forward, backward, states)

    def add(self, x: Tensor, y: Tensor) -> Tensor:
        def backward(r: Tensor, z: Tensor, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
            density = self.density(r, z)
            return x * density, y * density

        return self.apply(torch.add, backward, x, y)

    def matmul(self, x: Tensor, y: Tensor, scale: float = 1.0) -> Tensor:
        def backward(r: Tensor, z: Tensor, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
            density = self.density(r, z) * (0.5 * scale)
            return (
                x * (density @ y.float().transpose(-1, -2)),
                y * (x.float().transpose(-1, -2) @ density),
            )

        return self.apply(lambda x, y: (x @ y) * scale, backward, x, y)

    def softmax(self, scores: Tensor, visible: Tensor) -> Tensor:
        def forward(x: Tensor) -> Tensor:
            masked = x.masked_fill(~visible, torch.finfo(x.dtype).min)
            return masked.softmax(-1).masked_fill(~visible, 0.0)

        def backward(r: Tensor, weights: Tensor, scores: Tensor) -> tuple[Tensor]:
            live = r.masked_fill(~visible, 0)
            propagated = scores * (live - weights * live.sum(-1, keepdim=True))
            self.losses["softmax_bias"].append((live - propagated).sum(dtype=torch.float64))
            return (propagated,)

        return self.apply(forward, backward, scores)

    def gelu(self, x: Tensor) -> Tensor:
        return self.apply(F.gelu, lambda r, _y, _x: (r,), x)

    def feedforward(self, x: Tensor, layers: nn.Sequential) -> Tensor:
        first, activation, second = layers[0], layers[1], layers[2]
        if not (
            isinstance(first, nn.Linear)
            and isinstance(activation, nn.GELU)
            and isinstance(second, nn.Linear)
        ):
            raise ValueError("Expected a Linear, GELU, Linear feed-forward stack.")
        hidden = self.gelu(self.linear(x, first.weight, first.bias))
        return self.linear(hidden, second.weight, second.bias)

    def norm(self, x: Tensor, norm: nn.LayerNorm) -> Tensor:
        def backward(r: Tensor, y: Tensor, x: Tensor) -> tuple[Tensor]:
            density = self.density(r, y, norm.bias)
            # Freeze the normalization denominator. Differentiate centering and
            # the learned affine map, so beta retains its bias relevance.
            inv_std = torch.rsqrt(x.float().var(-1, keepdim=True, unbiased=False) + norm.eps)
            scaled = density * norm.weight * inv_std
            return (x * (scaled - scaled.mean(-1, keepdim=True)),)

        return self.apply(norm, backward, x)

    def rotate(self, x: Tensor, rope: TimeRoPEModule, positions: Tensor) -> Tensor:
        frequencies = torch.einsum("bt,d->btd", positions.float(), rope.inv_freq)
        angles = torch.cat([frequencies, frequencies], dim=-1).unsqueeze(1)
        cosine, sine = angles.cos(), angles.sin()

        def backward(r: Tensor, y: Tensor, x: Tensor) -> tuple[Tensor]:
            density = self.density(r, y)
            return (x * (cosine * density - rotate_half(sine * density)),)

        return self.apply(lambda x: x * cosine + rotate_half(x) * sine, backward, x)


class _Block(nn.Module):
    def __init__(self, block: nn.Module, rules: _Rules) -> None:
        super().__init__()
        if not isinstance(block, EncoderBlock):
            raise ValueError("Expected a PRAGMA-like EncoderBlock.")
        self.block = block
        self.rules = rules

    def forward(
        self,
        hidden: Tensor,
        mask: Tensor,
        *,
        rope_positions: Tensor | None = None,
        segment_ids: Tensor | None = None,
    ) -> Tensor:
        block, rules = self.block, self.rules
        batch, seq, dim = hidden.shape
        normalized = rules.norm(hidden, block.norm1)
        qkv = rules.linear(normalized, block.qkv.weight)
        qkv = qkv.view(batch, seq, 3, block.num_heads, block.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind()
        if block.rope is not None and rope_positions is not None:
            q = rules.rotate(q, block.rope, rope_positions)
            k = rules.rotate(k, block.rope, rope_positions)
        if rules.lrp:
            visible = attention_bias(mask, causal=block.causal, segment_ids=segment_ids)
            scores = rules.matmul(q, k.transpose(-1, -2), 1.0 / math.sqrt(block.head_dim))
            attention = rules.matmul(rules.softmax(scores, visible), v)
        else:
            attention = block.attn(q, k, v, mask, causal=block.causal, segment_ids=segment_ids)
        mixed = attention.transpose(1, 2).contiguous().view(batch, seq, dim)
        hidden = rules.add(hidden, rules.linear(mixed, block.out.weight))
        ff = rules.norm(hidden, block.norm2)
        return rules.add(hidden, rules.feedforward(ff, block.ff))


class _Norm(nn.Module):
    def __init__(self, norm: nn.LayerNorm, rules: _Rules) -> None:
        super().__init__()
        self.norm = norm
        self.rules = rules

    def forward(self, x: Tensor) -> Tensor:
        return self.rules.norm(x, self.norm)


class _EventEncoder(KVTEventEncoder):
    """Reuse event packing, dead-row handling, segment IDs and scatter exactly."""

    def __init__(self, original: KVTEventEncoder, rules: _Rules) -> None:
        nn.Module.__init__(self)
        self.varlen = original.varlen
        self.evt = None
        self.blocks = nn.ModuleList(_Block(block, rules) for block in original.blocks)
        self.norm = _Norm(original.norm, rules)  # type: ignore[assignment]
        self.summary_occurrences: Tensor | None = None

    def _run(self, hidden: Tensor, mask: Tensor) -> Tensor:
        # Detach a separate EVT leaf for each event before any grouping, even
        # though the tied embedding backing these occurrences has one weight.
        evt = hidden[:, :1].detach().requires_grad_()
        self.summary_occurrences = evt
        return super()._run(torch.cat([evt, hidden[:, 1:]], dim=1), mask)


class _Path:
    """A single forward graph. All leaves identify actual input occurrences."""

    def __init__(self, model: ProfileHistoryModel, rules: _Rules) -> None:
        self.model = model
        self.rules = rules
        self.inputs: dict[str, Tensor] = {}
        self.events = _EventEncoder(model.event_encoder, rules)

    def leaf(self, name: str, value: Tensor) -> Tensor:
        self.inputs[name] = value.detach().requires_grad_()
        return self.inputs[name]

    def tokens(self, kind: str, keys: Tensor, values: Tensor, positions: Tensor) -> Tensor:
        model = self.model
        key = self.leaf(f"{kind}_key", model.embed(keys))
        value = self.leaf(f"{kind}_value", model.embed(values))
        position = self.leaf(
            f"{kind}_position",
            sinusoidal_position(positions, model.hidden_size, model.spec.max_position),
        )
        return self.rules.add(self.rules.add(key, value), position)

    def calendar(self, batch: KeyValueTimeBatch) -> Tensor:
        calendar, rules = self.model.calendar, self.rules
        angles = [
            2.0
            * math.pi
            * torch.fmod(batch.event_array(f.array).double() - f.origin, f.period).float()
            / f.period
            for f in calendar.features
        ]
        x = self.leaf("calendar", torch.stack([v for a in angles for v in (a.sin(), a.cos())], -1))
        return rules.feedforward(x, calendar.net)

    def forward(
        self, b: KeyValueTimeBatch, row: int, target: MaskedLogit | UsrCoordinate
    ) -> tuple[Tensor, Tensor]:
        model, rules = self.model, self.rules
        tokens = self.tokens("event", b.key_ids, b.value_ids, b.positions)
        event, within = self.events(tokens, b.token_mask, b.event_mask, model.embed.weight[EVT])
        if self.events.summary_occurrences is not None:
            self.inputs["evt"] = self.events.summary_occurrences
        event = rules.add(event, self.calendar(b) * b.event_mask.unsqueeze(-1))
        profile = self.tokens("profile", b.prof_key_ids, b.prof_value_ids, b.prof_positions)
        usr = self.leaf("usr", model.embed.weight[USR].expand(b.batch_size, 1, -1))
        profile = torch.cat([usr, profile], dim=1)
        mask = torch.cat([torch.ones_like(b.prof_mask[:, :1]), b.prof_mask], dim=1)
        times = torch.cat([torch.zeros_like(b.prof_time_log[:, :1]), b.prof_time_log], dim=1)
        for block in model.profile_encoder.blocks:
            profile = _Block(block, rules)(profile, mask, rope_positions=times)
        profile = rules.norm(profile, model.profile_encoder.norm)[:, :1]
        history = torch.cat([profile, event], dim=1)
        mask = torch.cat([torch.ones_like(b.event_mask[:, :1]), b.event_mask], dim=1)
        times = torch.cat([torch.zeros_like(b.time_log[:, :1]), b.time_log], dim=1)
        for block in model.history_blocks:
            history = _Block(block, rules)(history, mask, rope_positions=times)
        history = rules.norm(history, model.history_norm)
        embedding = history[row, 0]
        if isinstance(target, UsrCoordinate):
            return embedding, embedding[target.index]
        event_hidden = history[:, 1:, None].expand_as(within)
        customer_hidden = history[:, :1, None].expand_as(within)
        projected = rules.linear(
            torch.cat([within, event_hidden, customer_hidden], -1), model.mlm_proj.weight
        )
        # Tied weights in the output head are fixed coefficients.
        return embedding, rules.logit(projected, model.embed.weight, row, target)

    def relevance(self, scalar: Tensor, batch: KeyValueTimeBatch) -> dict[str, Tensor]:
        leaves = list(self.inputs.values())
        seed = scalar.detach() if self.rules.lrp else torch.ones_like(scalar)
        gradients = torch.autograd.grad(scalar, leaves, grad_outputs=seed, allow_unused=True)
        result: dict[str, Tensor] = {}
        for (name, leaf), grad in zip(self.inputs.items(), gradients, strict=True):
            values = torch.zeros_like(leaf) if grad is None else grad
            if not self.rules.lrp:
                values = values * leaf.detach()
            values = values.float()
            if name == "calendar":
                result[name] = values.unflatten(-1, (-1, 2)).sum(-1)
            elif name == "evt":
                mask = batch.event_mask.bool()
                evt = values.sum(-1).flatten()
                result[name] = (
                    torch.zeros_like(mask, dtype=evt.dtype).masked_scatter(mask, evt)
                    if self.events.varlen
                    else evt.reshape_as(mask)
                )
            elif name == "usr":
                result[name] = values.sum((-1, -2))
            else:
                result[name] = values.sum(-1)
        if "evt" not in result:
            result["evt"] = torch.zeros_like(batch.event_mask, dtype=torch.float32)
        return {name: values.detach().cpu() for name, values in result.items()}


def _validate_target(
    model: ProfileHistoryModel, b: KeyValueTimeBatch, row: int, target: MaskedLogit | UsrCoordinate
) -> None:
    if not isinstance(model, ProfileHistoryModel) or not isinstance(
        model.readout_spec, UsrTokenPool
    ):
        raise ValueError(
            "AttnLRP requires the PRAGMA-like profile_history model with usr_token readout."
        )
    if model.training:
        raise ValueError("Load the model in eval mode for deterministic attribution.")
    if not 0 <= row < b.batch_size:
        raise ValueError("The selected customer row is outside this batch.")
    if isinstance(target, UsrCoordinate):
        if not 0 <= target.index < model.hidden_size:
            raise ValueError("The selected coordinate is outside the customer embedding.")
        return
    if not (
        0 <= target.event < b.key_ids.size(1)
        and 0 <= target.position < b.key_ids.size(2)
        and 0 <= target.token_id < model.vocab_size
    ):
        raise ValueError("The masked target event, position or token id is out of range.")
    event, position = target.event, target.position
    key = b.key_ids[row, event, position]
    same_field = b.token_mask[row, event].bool() & (b.key_ids[row, event] == key)
    if not (
        b.event_mask[row, event]
        and b.token_mask[row, event, position]
        and (b.value_ids[row, event, same_field] == MASK).all()
    ):
        raise ValueError(
            "Mask every visible value token of the selected field before explaining it."
        )


@torch.enable_grad()
def explain(
    model: ProfileHistoryModel,
    batch: KeyValueTimeBatch,
    target: MaskedLogit | UsrCoordinate,
    *,
    row: int = 0,
    method: Literal["attnlrp", "input_x_gradient"] = "attnlrp",
    precision: Literal["fp32", "bf16"] = "fp32",
) -> NeuralExplanation:
    """Explain one scalar, gated against the ordinary forward pass at the same precision.

    Use an explicitly masked batch for MaskedLogit. Accounting distinguishes
    affine bias, softmax's Taylor remainder, epsilon and numerical residual.
    For gradient-times-input only the total input relevance and residual apply.
    GPU memory is the incremental peak allocated by this call, including replay.
    """
    _validate_target(model, batch, row, target)
    if method not in ("attnlrp", "input_x_gradient") or precision not in ("fp32", "bf16"):
        raise ValueError("Unsupported attribution method or precision.")
    device = batch.key_ids.device
    baseline_bytes = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        baseline_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    rules = _Rules(lrp=method == "attnlrp")
    path = _Path(model, rules)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
        with torch.no_grad():
            original = model(batch, compute_loss=False)
            assert original.embeddings is not None and original.logits is not None
            original_embedding = original.embeddings[row].float().clone()
            probability = None
            if isinstance(target, MaskedLogit):
                logits = original.logits[row, target.event, target.position].float()
                reference = logits[target.token_id].clone()
                probability = float(logits.softmax(-1)[target.token_id])
                del logits
            else:
                reference = original_embedding[target.index]
            del original
        embedding, scalar = path.forward(batch, row, target)
    embedding_gap = float((embedding.detach().float() - original_embedding).abs().max())
    target_gap = float((scalar.detach().float() - reference).abs())
    if not (embedding_gap <= EMBEDDING_ATOL and target_gap <= EMBEDDING_ATOL):
        raise ValueError(
            f"Attribution forward parity failed at {precision}: embedding gap {embedding_gap:g}, "
            f"target gap {target_gap:g}, absolute tolerance {EMBEDDING_ATOL:g}."
        )
    relevance = path.relevance(scalar, batch)
    value = float(scalar.detach())
    input_sum = sum(float(v.sum(dtype=torch.float64)) for v in relevance.values())
    accounting = {
        name: float(torch.stack(terms).sum()) if terms else 0.0
        for name, terms in rules.losses.items()
    }
    accounting["unexplained"] = value - input_sum - sum(accounting.values())
    accounting["input_sum"] = input_sum
    accounting["residual"] = value - input_sum
    if not all(math.isfinite(x) for x in accounting.values()):
        raise FloatingPointError("Attribution produced non-finite relevance.")
    peak = (
        torch.cuda.max_memory_allocated(device) - baseline_bytes if device.type == "cuda" else None
    )
    return NeuralExplanation(
        value,
        probability,
        embedding.detach().float().cpu(),
        relevance,
        accounting,
        embedding_gap,
        target_gap,
        time.perf_counter() - started,
        peak,
    )
