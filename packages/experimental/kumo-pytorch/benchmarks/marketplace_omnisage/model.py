# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Marketplace OmniSage Mode B model + standalone decoupled serving query towers.

Implements the full OmniSage (arXiv:2504.17811v3) joint objective for the `marketplace` schema:
  - `f_prod`: 1-layer Transformer (d=768, 12 heads, FFN=3072 -> D=256) with `--cls-only` fast toggle.
  - `g_img` & `g_txt` (+ `g_deg`): 4-layer 1024-d ReLU feature-alignment MLPs (no LN, App. A.3.2).
  - `T`: 4-layer causal User Transformer (d=512, 4 heads, FFN=2048, GELU -> D=256).
  - Synchronized `CountMinSketch` (DDP `all_reduce` on label counts).
  - FP32-accumulated `_ChunkedSoftmax` (Algorithm 1) with DDP `all_gather` negatives & local grad.
  - `is_padding` row masking for DDP-balanced tails and empty-batch `NaN` guards.
  - `--history-no-grad` Mode A toggle for clean A/B comparison against end-to-end Mode B.
  - Zero-Kumo-dependency serving breakout via `export_serving_artifacts(out_dir)`.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MarketplaceOmniSageConfig:
    d_img: int = 512
    d_txt: int = 256
    graph_width: int = 768
    graph_heads: int = 12
    graph_ffn_width: int = 3072
    feature_width: int = 1024
    user_width: int = 512
    user_heads: int = 4
    user_ffn_width: int = 2048
    user_layers: int = 4
    embedding_width: int = 256
    max_neighbors: int = 50
    max_history: int = 128
    inverse_temperature: float = 10.0
    family_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    chunk_size: int = 1024
    softmax_direct_max_elements: int = 16_000_000
    cms_width: int = 65536
    cms_depth: int = 4
    cls_only: bool = False
    history_no_grad: bool = False  # False = Mode B (end-to-end); True = Mode A (frozen history)
    ddp_all_gather_negatives: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MarketplaceOmniSageConfig:
        d = dict(data)
        if "family_weights" in d and isinstance(d["family_weights"], list):
            d["family_weights"] = tuple(float(x) for x in d["family_weights"])
        return cls(**d)


# ---------------------------------------------------------------------------
# Synchronized Count-Min Sketch (DDP-safe)
# ---------------------------------------------------------------------------
class CountMinSketch(nn.Module):
    """Persistent DDP-synchronized training-label frequency sketch (OmniSage §3.3)."""

    def __init__(self, width: int = 65536, depth: int = 4, seed: int = 527) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.prime = 2147483647  # 2^31 - 1
        self.width = int(width)
        self.depth = int(depth)
        self.register_buffer("a", torch.randint(1, self.prime, (depth, 1), generator=gen))
        self.register_buffer("b", torch.randint(0, self.prime, (depth, 1), generator=gen))
        self.register_buffer("table", torch.zeros(depth, width, dtype=torch.long))
        self.register_buffer("total", torch.zeros((), dtype=torch.long))

    def _buckets(self, ids: torch.Tensor) -> torch.Tensor:
        ids64 = ids.to(torch.long)
        return ((self.a * (ids64 % self.prime) + self.b) % self.prime) % self.table.shape[1]

    @torch.no_grad()
    def observe(
        self,
        ids: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        sync_ddp: bool = True,
    ) -> None:
        delta_table = torch.zeros_like(self.table)
        delta_total = torch.zeros_like(self.total)
        if ids.numel() > 0:
            indices = self._buckets(ids)
            if valid_mask is None:
                delta_table.scatter_add_(1, indices, torch.ones_like(indices))
                delta_total.fill_(ids.numel())
            else:
                v_long = valid_mask.to(torch.long)
                delta_table.scatter_add_(1, indices, v_long.unsqueeze(0).expand_as(indices))
                delta_total = v_long.sum()
        if sync_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(delta_table, op=dist.ReduceOp.SUM)
            dist.all_reduce(delta_total, op=dist.ReduceOp.SUM)
        self.table.add_(delta_table)
        self.total.add_(delta_total)

    def log_q(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.numel() == 0:
            return ids.new_empty((0,), dtype=torch.float32)
        counts = self.table.gather(1, self._buckets(ids)).amin(dim=0)
        return counts.clamp_min(1).float().log() - self.total.clamp_min(1).float().log()


# ---------------------------------------------------------------------------
# DDP All-Gather Negatives (with local gradient preservation)
# ---------------------------------------------------------------------------
class _AllGatherWithLocalGrad(torch.autograd.Function):
    """Gather embeddings across DDP ranks while preserving exact local-rank gradients."""

    @staticmethod
    def forward(ctx, local_tensor: torch.Tensor) -> torch.Tensor:
        world = dist.get_world_size()
        rank = dist.get_rank()
        local_n = torch.tensor([local_tensor.shape[0]], dtype=torch.long, device=local_tensor.device)
        sizes = [torch.zeros_like(local_n) for _ in range(world)]
        dist.all_gather(sizes, local_n)
        size_list = [int(s.item()) for s in sizes]
        max_n = max(size_list)
        ctx.rank = rank
        ctx.size_list = size_list

        if local_tensor.shape[0] < max_n:
            pad = local_tensor.new_zeros((max_n - local_tensor.shape[0], *local_tensor.shape[1:]))
            send = torch.cat([local_tensor, pad], dim=0).contiguous()
        else:
            send = local_tensor.contiguous()
        gathered = [torch.empty_like(send) for _ in range(world)]
        dist.all_gather(gathered, send)
        trimmed = [g[:sz] for g, sz in zip(gathered, size_list, strict=True)]
        return torch.cat(trimmed, dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        # Each rank computes contrastive loss against the full gathered pool, so
        # sum gradients across all ranks before slicing back to the local shard
        # (otherwise (W-1)/W of repulsive negative gradients are dropped).
        grad_sum = grad_output.contiguous().clone()
        dist.all_reduce(grad_sum, op=dist.ReduceOp.SUM)
        start = sum(ctx.size_list[: ctx.rank])
        end = start + ctx.size_list[ctx.rank]
        return grad_sum[start:end].contiguous()


def _gather_negatives_ddp(
    neg_embs: torch.Tensor,
    neg_ids: torch.Tensor,
    enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not (enabled and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return neg_embs, neg_ids
    world = dist.get_world_size()
    all_embs = _AllGatherWithLocalGrad.apply(neg_embs)
    with torch.no_grad():
        local_n = torch.tensor([neg_ids.shape[0]], dtype=torch.long, device=neg_ids.device)
        sizes = [torch.zeros_like(local_n) for _ in range(world)]
        dist.all_gather(sizes, local_n)
        size_list = [int(s.item()) for s in sizes]
        max_n = max(size_list)
        if neg_ids.shape[0] < max_n:
            pad = neg_ids.new_full((max_n - neg_ids.shape[0],), -1)
            send = torch.cat([neg_ids, pad], dim=0).contiguous()
        else:
            send = neg_ids.contiguous()
        gathered_ids = [torch.empty_like(send) for _ in range(world)]
        dist.all_gather(gathered_ids, send)
        all_ids = torch.cat([g[:sz] for g, sz in zip(gathered_ids, size_list, strict=True)], dim=0)
    return all_embs, all_ids


# ---------------------------------------------------------------------------
# FP32-Accumulated Chunked Sampled Softmax (OmniSage Algorithm 1)
# ---------------------------------------------------------------------------
class _ChunkedSoftmax(torch.autograd.Function):
    """Memory-efficient FP32-accumulated sampled softmax (Algorithm 1)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        p: torch.Tensor,
        n: torch.Tensor,
        p_log_q: torch.Tensor,
        n_log_q: torch.Tensor,
        labels: torch.Tensor,
        negative_ids: torch.Tensor,
        owners: torch.Tensor | None,
        known_keys: torch.Tensor | None,
        cardinality: int,
        self_ids: torch.Tensor | None,
        neg_valid: torch.Tensor | None,
        weights: torch.Tensor,
        scale: float,
        chunk_size: int,
    ) -> torch.Tensor:
        dtype = torch.promote_types(q.dtype, torch.float32)
        query, positive, negative = q.to(dtype), p.to(dtype), n.to(dtype)
        p_lq = p_log_q.to(dtype)
        n_lq = n_log_q.to(dtype)
        gq = torch.zeros_like(query)
        gp = torch.zeros_like(positive)
        gn = torch.zeros_like(negative)
        total = query.new_zeros(())

        has_known = known_keys is not None and known_keys.numel() > 0
        neg_invalid_row = (~neg_valid)[None, :] if neg_valid is not None else None
        for start in range(0, query.shape[0], chunk_size):
            take = slice(start, start + chunk_size)
            a = query[take]
            b = positive[take]
            pos = (a * b).sum(dim=1) * scale - p_lq[take]
            neg = (a @ negative.T) * scale - n_lq
            invalid = labels[take, None] == negative_ids[None, :]
            if neg_invalid_row is not None:
                invalid = invalid | neg_invalid_row
            if self_ids is not None:
                invalid = invalid | (self_ids[take, None] == negative_ids[None, :])
            if has_known and owners is not None:
                pairs = owners[take, None] * cardinality + negative_ids[None, :]
                loc = torch.searchsorted(known_keys, pairs).clamp_max(known_keys.shape[0] - 1)
                invalid = invalid | (known_keys[loc] == pairs)
            logits = torch.cat([pos[:, None], neg.masked_fill(invalid, -torch.inf)], dim=1)
            log_prob = logits.log_softmax(dim=1)
            w = weights[take].to(dtype)
            total = total - (log_prob[:, 0] * w).sum()
            grad = log_prob.exp()
            grad[:, 0] -= 1.0
            grad *= (scale * w)[:, None]
            gp[take] = grad[:, :1] * a
            gq[take] = grad[:, :1] * b + grad[:, 1:] @ negative
            gn.addmm_(grad[:, 1:].T, a)

        ctx.save_for_backward(gq.to(q.dtype), gp.to(p.dtype), gn.to(n.dtype))
        return total

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        gq, gp, gn = ctx.saved_tensors
        return (gq * grad_output, gp * grad_output, gn * grad_output, *(None,) * 12)


def sampled_softmax(
    q: torch.Tensor,
    p: torch.Tensor,
    n: torch.Tensor,
    positive_ids: torch.Tensor,
    negative_ids: torch.Tensor,
    sketch: CountMinSketch,
    *,
    scale: float,
    chunk_size: int = 1024,
    direct_max_elements: int = 8_000_000,
    weights: torch.Tensor | None = None,
    self_ids: torch.Tensor | None = None,
    neg_valid: torch.Tensor | None = None,
    owners: torch.Tensor | None = None,
    known: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Equation 1 sampled softmax with accidental-hit masking & FP32 accumulation.

    Uses fused FP32 `F.cross_entropy` directly when the logit matrix `Q * N` fits within
    `direct_max_elements` (default 8M floats = 32 MB), and falls back to `_ChunkedSoftmax`
    (with vectorized chunks of size `chunk_size`) for larger negative pools.
    """
    if q.numel() == 0:
        return q.sum() * 0.0 + p.sum() * 0.0 + n.sum() * 0.0
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if weights is None:
        weights = q.new_full((q.shape[0],), 1.0 / q.shape[0], dtype=torch.float32)

    p_log_q = sketch.log_q(positive_ids)
    n_log_q = sketch.log_q(negative_ids)
    f_scale = float(scale)

    use_direct = direct_max_elements > 0 and (q.shape[0] * n.shape[0]) <= direct_max_elements

    # Zero-sync direct path: avoids `torch.unique` CUDA syncs when known-pair mask fits in matmul budget.
    if use_direct:
        with torch.autocast(device_type=q.device.type, enabled=False):
            dtype = torch.promote_types(q.dtype, torch.float32)
            query, positive, negative = q.to(dtype), p.to(dtype), n.to(dtype)
            pos = (query * positive).sum(dim=1) * f_scale - p_log_q.to(dtype)
            neg = (query @ negative.T) * f_scale - n_log_q.to(dtype)
            invalid = positive_ids[:, None] == negative_ids[None, :]
            if neg_valid is not None:
                invalid = invalid | (~neg_valid)[None, :]
            if self_ids is not None:
                invalid = invalid | (self_ids[:, None] == negative_ids[None, :])
            if known is not None and known[0].numel() > 0 and owners is not None:
                known_q, known_p = known
                m_known = int(known_q.shape[0])
                if (q.shape[0] * m_known + m_known * n.shape[0]) <= direct_max_elements:
                    q_match = (owners[:, None] == known_q[None, :]).to(torch.float32)
                    p_match = (known_p[:, None] == negative_ids[None, :]).to(torch.float32)
                    invalid = invalid | ((q_match @ p_match) > 0.5)
                else:
                    vals = [positive_ids, negative_ids, known_p]
                    if self_ids is not None:
                        vals.append(self_ids)
                    vocab = torch.unique(torch.cat(vals))
                    neg_code = torch.searchsorted(vocab, negative_ids)
                    known_code = torch.searchsorted(vocab, known_p)
                    cardinality = int(vocab.shape[0])
                    known_keys = torch.unique(known_q.to(torch.long) * cardinality + known_code)
                    pairs = owners[:, None] * cardinality + neg_code[None, :]
                    loc = torch.searchsorted(known_keys, pairs).clamp_max(known_keys.shape[0] - 1)
                    invalid = invalid | (known_keys[loc] == pairs)
            logits = torch.cat([pos[:, None], neg.masked_fill(invalid, -torch.inf)], dim=1)
            targets = torch.zeros(query.shape[0], dtype=torch.long, device=query.device)
            per_row = F.cross_entropy(logits, targets, reduction="none")
            return (per_row * weights.to(dtype)).sum()

    known_keys: torch.Tensor | None = None
    cardinality = 0
    pos_code, neg_code, self_code = positive_ids, negative_ids, self_ids
    if known is not None and known[0].numel() > 0:
        vals = [positive_ids, negative_ids, known[1]]
        if self_ids is not None:
            vals.append(self_ids)
        vocab = torch.unique(torch.cat(vals))
        pos_code = torch.searchsorted(vocab, positive_ids)
        neg_code = torch.searchsorted(vocab, negative_ids)
        known_code = torch.searchsorted(vocab, known[1])
        cardinality = int(vocab.shape[0])
        known_keys = torch.unique(known[0].to(torch.long) * cardinality + known_code)
        if self_ids is not None:
            self_code = torch.searchsorted(vocab, self_ids)

    # Explicitly disable autocast so FP32 accumulators inside _ChunkedSoftmax stay FP32.
    with torch.autocast(device_type=q.device.type, enabled=False):
        return _ChunkedSoftmax.apply(
            q,
            p,
            n,
            p_log_q,
            n_log_q,
            pos_code,
            neg_code,
            owners,
            known_keys,
            cardinality,
            self_code,
            neg_valid,
            weights,
            f_scale,
            int(chunk_size),
        )


# ---------------------------------------------------------------------------
# Submodules: f_prod, ContentQueryTower (g_img/g_txt), UserQueryTower (T)
# ---------------------------------------------------------------------------
def _feature_mlp(in_features: int, hidden: int, output: int) -> nn.Sequential:
    """4-layer ReLU MLP with input LayerNorm (rescales unit-norm CLIP vectors) and no output norm."""
    layers: list[nn.Module] = []
    if in_features > 1:
        layers.append(nn.LayerNorm(in_features))
    layers.extend(
        [
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output),
        ]
    )
    return nn.Sequential(*layers)


def _align_input_dtype(x: torch.Tensor, ref_dtype: torch.dtype) -> torch.Tensor:
    """Cast native float16 feature inputs only when autocast is inactive and dtypes differ."""
    if x.dtype == ref_dtype:
        return x
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return x
    return x.to(ref_dtype)


def _active_compute_dtype(device: torch.device, ref_dtype: torch.dtype) -> torch.dtype:
    """Return active autocast compute dtype (bf16/fp16) when enabled, else `ref_dtype`."""
    if device.type == "cuda" and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if device.type == "cpu" and torch.is_autocast_enabled("cpu"):
        return torch.get_autocast_dtype("cpu")
    return ref_dtype


class _SDPASelfAttentionBlock(nn.Module):
    """Compile-friendly 1-layer bidirectional self-attention block using Flash/MemEfficient SDPA."""

    def __init__(self, width: int, heads: int, ffn_width: int) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width={width} must be divisible by heads={heads}")
        self.heads = int(heads)
        self.head_dim = int(width // heads)
        self.qkv = nn.Linear(width, 3 * width)
        self.out_proj = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.ffn1 = nn.Linear(width, ffn_width)
        self.ffn2 = nn.Linear(ffn_width, width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, seq: torch.Tensor, attend_mask: torch.Tensor | None) -> torch.Tensor:
        bsz, seq_len, width = seq.shape
        qkv = self.qkv(seq).reshape(bsz, seq_len, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attend_mask)
        attn = attn.transpose(1, 2).reshape(bsz, seq_len, width)
        h = self.norm1(seq + self.out_proj(attn))
        h = self.norm2(h + self.ffn2(F.relu(self.ffn1(h))))
        return h[:, 0, :]


class _CLSCrossAttentionBlock(nn.Module):
    """Fast `--cls-only` SDPA block: attends only from `[CLS]` (1 query) to all S tokens, then FFN on CLS only."""

    def __init__(self, width: int, heads: int, ffn_width: int) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width={width} must be divisible by heads={heads}")
        self.heads = int(heads)
        self.head_dim = int(width // heads)
        self.q_proj = nn.Linear(width, width)
        self.kv_proj = nn.Linear(width, 2 * width)
        self.out_proj = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.ffn1 = nn.Linear(width, ffn_width)
        self.ffn2 = nn.Linear(ffn_width, width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, seq: torch.Tensor, attend_mask: torch.Tensor | None) -> torch.Tensor:
        bsz, seq_len, width = seq.shape
        cls_q = seq[:, :1, :]
        q = self.q_proj(cls_q).reshape(bsz, 1, self.heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(seq).reshape(bsz, seq_len, 2, self.heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attend_mask)
        attn = attn.transpose(1, 2).reshape(bsz, width)
        h = self.norm1(cls_q[:, 0, :] + self.out_proj(attn))
        return self.norm2(h + self.ffn2(F.relu(self.ffn1(h))))


class _CausalSDPALayer(nn.Module):
    """Compile- and TorchScript-friendly causal self-attention layer using `SDPA(is_causal=True)`."""

    def __init__(self, width: int, heads: int, ffn_width: int) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width={width} must be divisible by heads={heads}")
        self.heads = int(heads)
        self.head_dim = int(width // heads)
        self.qkv = nn.Linear(width, 3 * width)
        self.out_proj = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.ffn1 = nn.Linear(width, ffn_width)
        self.ffn2 = nn.Linear(ffn_width, width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, width = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).reshape(bsz, seq_len, width)
        h = self.norm1(x + self.out_proj(attn))
        return self.norm2(h + self.ffn2(F.gelu(self.ffn1(h))))


class ProductEntityEmbedder(nn.Module):
    """OmniSage `f_prod`: 1-layer SDPA Transformer (d=768, 12 heads, FFN=3072 -> D=256) with `--cls-only` toggle."""

    def __init__(self, config: MarketplaceOmniSageConfig) -> None:
        super().__init__()
        self.config = config
        h = config.graph_width
        self.own_img = nn.Sequential(nn.LayerNorm(config.d_img), nn.Linear(config.d_img, h), nn.LayerNorm(h), nn.ReLU())
        self.own_txt = nn.Sequential(nn.LayerNorm(config.d_txt), nn.Linear(config.d_txt, h), nn.LayerNorm(h), nn.ReLU())
        self.own_deg = nn.Sequential(nn.Linear(1, h), nn.LayerNorm(h))
        self.neighbor_proj = nn.Sequential(
            nn.LayerNorm(config.d_img + config.d_txt),
            nn.Linear(config.d_img + config.d_txt, h),
            nn.LayerNorm(h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.LayerNorm(h),
        )
        self.score_gate = nn.Sequential(nn.Linear(1, h), nn.Sigmoid())
        self.cls = nn.Parameter(torch.empty(1, 1, h))
        # 4 self tokens ([CLS], img, txt, degree) + up to max_neighbors copurchase tokens
        self.position = nn.Parameter(torch.empty(1, 4 + config.max_neighbors, h))
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.position, std=0.02)

        if config.cls_only:
            self.cls_block: _CLSCrossAttentionBlock | None = _CLSCrossAttentionBlock(
                h, config.graph_heads, config.graph_ffn_width
            )
            self.transformer: _SDPASelfAttentionBlock | None = None
        else:
            self.cls_block = None
            self.transformer = _SDPASelfAttentionBlock(h, config.graph_heads, config.graph_ffn_width)
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, config.embedding_width))

    def _encode_subset(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        deg: torch.Tensor,
        count: int,
        root_indices: torch.Tensor | None,
        src: torch.Tensor,
        dst: torch.Tensor,
        score: torch.Tensor,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if root_indices is None:
            root_img = img[:count]
            root_txt = txt[:count]
            root_deg = deg[:count]
            e_src, e_dst, e_score, e_rank = src, dst, score, rank
        else:
            count = int(root_indices.shape[0])
            if count == 0:
                return img.new_empty((0, self.config.embedding_width))
            root_img = img[root_indices]
            root_txt = txt[root_indices]
            root_deg = deg[root_indices]
            # Remap global root index -> subset local index
            remap = torch.full((img.shape[0],), -1, dtype=torch.long, device=img.device)
            remap[root_indices] = torch.arange(count, device=img.device)
            if src.numel() > 0:
                mapped = remap[src]
                keep = mapped >= 0
                e_src, e_dst, e_score = mapped[keep], dst[keep], score[keep]
                e_rank = rank[keep] if rank is not None else None
            else:
                e_src, e_dst, e_score, e_rank = src, dst, score, rank

        ref_dtype = self.cls.dtype
        active_dtype = _active_compute_dtype(img.device, ref_dtype)
        self_tokens = torch.stack(
            [
                self.cls.expand(count, 1, -1).squeeze(1),
                self.own_img(_align_input_dtype(root_img, ref_dtype)),
                self.own_txt(_align_input_dtype(root_txt, ref_dtype)),
                self.own_deg(root_deg.float().log1p().reshape(-1, 1)),
            ],
            dim=1,
        ).to(active_dtype)

        seq = self_tokens
        attend_mask: torch.Tensor | None = None

        if e_src.shape[0] > 0:
            # Project unique destination nodes once when dense edges outnumber batch nodes; else project edge dsts.
            if e_dst.shape[0] > img.shape[0]:
                all_raw = torch.cat(
                    [_align_input_dtype(img, ref_dtype), _align_input_dtype(txt, ref_dtype)],
                    dim=1,
                )
                nbr_base = self.neighbor_proj(all_raw)[e_dst]
            else:
                nbr_raw = torch.cat(
                    [_align_input_dtype(img[e_dst], ref_dtype), _align_input_dtype(txt[e_dst], ref_dtype)],
                    dim=1,
                )
                nbr_base = self.neighbor_proj(nbr_raw)
            nbr_val = (nbr_base * self.score_gate(e_score.float().log1p()[:, None])).to(active_dtype)
            cap = self.config.max_neighbors

            if e_rank is not None:
                # Zero-argsort, zero-bincount, zero-sync vectorized scatter using pre-sorted 0-based DiskGraph rank!
                # Sentinel slot `4 + cap` absorbs any out-of-range edges without boolean indexing or CUDA syncs.
                valid = (e_src >= 0) & (e_src < count) & (e_rank >= 0) & (e_rank < cap)
                safe_src = torch.where(valid, e_src, 0)
                safe_slot = torch.where(valid, e_rank + 4, 4 + cap)

                seq_buf = self_tokens.new_zeros((count, 4 + cap + 1, self_tokens.shape[2]))
                seq_buf[:, :4, :] = self_tokens
                seq_buf[safe_src, safe_slot] = nbr_val
                seq = seq_buf[:, : 4 + cap, :]

                attend_buf = torch.zeros((count, 4 + cap + 1), dtype=torch.bool, device=seq.device)
                attend_buf[:, :4] = True
                attend_buf[safe_src, safe_slot] = True
                attend_mask = attend_buf[:, : 4 + cap].unsqueeze(1).unsqueeze(2)
            else:
                # Fallback when `rank` is absent: sort per root descending by walk score, capped at max_neighbors.
                if root_indices is None:
                    in_bounds = (e_src >= 0) & (e_src < count)
                    e_src, e_score, nbr_val = e_src[in_bounds], e_score[in_bounds], nbr_val[in_bounds]
                if e_src.numel() > 0:
                    order = torch.argsort(e_score, descending=True, stable=True)
                    order = order[torch.argsort(e_src[order], stable=True)]
                    owner = e_src[order]
                    lengths = owner.bincount(minlength=count)
                    starts = lengths.cumsum(0) - lengths
                    slots = torch.arange(owner.shape[0], device=owner.device) - starts[owner]
                    valid_slot = slots < cap
                    if valid_slot.any():
                        owner_v = owner[valid_slot]
                        slots_v = slots[valid_slot]
                        vals_v = nbr_val[order[valid_slot]]
                        max_k = min(int(lengths.max().item()), cap)
                        seq = self_tokens.new_zeros((count, 4 + max_k, self_tokens.shape[2]))
                        seq[:, :4, :] = self_tokens
                        seq[owner_v, slots_v + 4] = vals_v
                        attend = torch.ones((count, 4 + max_k), dtype=torch.bool, device=seq.device)
                        attend[:, 4:] = torch.arange(max_k, device=seq.device)[None, :] < lengths.clamp_max(cap)[:, None]
                        attend_mask = attend.unsqueeze(1).unsqueeze(2)

        seq = seq + self.position[:, : seq.shape[1], :].to(seq.dtype)
        if self.cls_block is not None:
            cls_hidden = self.cls_block(seq, attend_mask=attend_mask)
        else:
            assert self.transformer is not None
            cls_hidden = self.transformer(seq, attend_mask=attend_mask)
        return F.normalize(self.head(cls_hidden), dim=1)

    def forward(
        self,
        graph: dict[str, Any],
        count: int,
        *,
        history_only_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prod_nodes = graph["nodes"]["products"]
        feats = prod_nodes["features"]
        img = feats["img_emb"]["values"]
        txt = feats["txt_emb"]["values"]
        deg = feats["degree"]["values"]

        cp_edge = graph["edges"].get("cp.products")
        rank: torch.Tensor | None = None
        if cp_edge is not None and cp_edge["index"].numel() > 0:
            src, dst = cp_edge["index"].long()
            score = cp_edge["score"].flatten()
            raw_rank = cp_edge.get("rank")
            if raw_rank is not None:
                rank = raw_rank.flatten().long()
        else:
            src = torch.empty((0,), dtype=torch.long, device=img.device)
            dst = torch.empty((0,), dtype=torch.long, device=img.device)
            score = torch.empty((0,), dtype=torch.float32, device=img.device)
            if cp_edge is not None and "rank" in cp_edge:
                rank = torch.empty((0,), dtype=torch.long, device=img.device)

        if count == 0:
            return img.new_empty((0, self.config.embedding_width))

        # Mode A optimization: run history-only roots under torch.no_grad() to save activations & backward FLOPs.
        if self.config.history_no_grad and history_only_mask is not None and history_only_mask.any():
            grad_idx = torch.where(~history_only_mask[:count])[0]
            nograd_idx = torch.where(history_only_mask[:count])[0]
            out = img.new_empty((count, self.config.embedding_width))
            if grad_idx.numel() > 0:
                out_g = self._encode_subset(img, txt, deg, int(grad_idx.shape[0]), grad_idx, src, dst, score, rank)
                out = out.to(out_g.dtype)
                out[grad_idx] = out_g
            with torch.no_grad():
                out_ng = self._encode_subset(
                    img, txt, deg, int(nograd_idx.shape[0]), nograd_idx, src, dst, score, rank
                )
                out[nograd_idx] = out_ng.to(out.dtype)
            return out

        # Standard Mode B: encode all `count` roots directly in one zero-remap batched pass.
        return self._encode_subset(img, txt, deg, count, None, src, dst, score, rank)


class ContentQueryTower(nn.Module):
    """Standalone zero-Kumo-dependency Content Query Tower (`g_img`, `g_txt`, `g_deg`).

    Used online for:
      - Text-to-Product search (`encode_text(clip_txt_256)`)
      - Image-to-Product search (`encode_image(clip_img_512)`)
      - Cold-Start product mid-day ANN upsert (`encode_content(img_512, txt_256)`)
    """

    def __init__(
        self,
        d_img: int = 512,
        d_txt: int = 256,
        feature_width: int = 1024,
        embedding_width: int = 256,
    ) -> None:
        super().__init__()
        self.d_img = int(d_img)
        self.d_txt = int(d_txt)
        self.feature_width = int(feature_width)
        self.embedding_width = int(embedding_width)
        self.g_img = _feature_mlp(d_img, feature_width, embedding_width)
        self.g_txt = _feature_mlp(d_txt, feature_width, embedding_width)
        self.g_deg = _feature_mlp(1, feature_width, embedding_width)

    def forward(self, name: str, x: torch.Tensor) -> torch.Tensor:
        if name == "img_emb":
            if not torch.jit.is_scripting():
                x = _align_input_dtype(x, self.g_img[0].weight.dtype)
            return self.g_img(x)
        if name == "txt_emb":
            if not torch.jit.is_scripting():
                x = _align_input_dtype(x, self.g_txt[0].weight.dtype)
            return self.g_txt(x)
        if name == "degree":
            if not torch.jit.is_scripting():
                x = _align_input_dtype(x, self.g_deg[0].weight.dtype)
            return self.g_deg(x)
        raise ValueError("Unknown feature modality: " + name)

    def forward_raw(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return self.forward(name, x)

    def encode_text(self, txt_emb: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized 256-d product-space query embedding for text search."""
        return F.normalize(self.g_txt(txt_emb), dim=-1)

    def encode_image(self, img_emb: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized 256-d product-space query embedding for visual search."""
        return F.normalize(self.g_img(img_emb), dim=-1)

    def encode_content(
        self,
        img_emb: torch.Tensor,
        txt_emb: torch.Tensor,
        img_weight: float = 0.5,
    ) -> torch.Tensor:
        """Fuse `g_img` and `g_txt` into a unit-norm cold-start product embedding for ANN upsert."""
        z_img = F.normalize(self.g_img(img_emb), dim=-1)
        z_txt = F.normalize(self.g_txt(txt_emb), dim=-1)
        return F.normalize(img_weight * z_img + (1.0 - img_weight) * z_txt, dim=-1)


class UserQueryTower(nn.Module):
    """Standalone zero-Kumo-dependency 4-layer causal User Transformer `T` (d=512, 4 heads, FFN=2048)."""

    def __init__(
        self,
        embedding_width: int = 256,
        user_width: int = 512,
        user_heads: int = 4,
        user_ffn_width: int = 2048,
        user_layers: int = 4,
        max_history: int = 128,
    ) -> None:
        super().__init__()
        self.embedding_width = int(embedding_width)
        self.user_width = int(user_width)
        self.user_heads = int(user_heads)
        self.user_ffn_width = int(user_ffn_width)
        self.user_layers = int(user_layers)
        self.max_history = int(max_history)

        self.projection = nn.Linear(embedding_width, user_width)
        self.position = nn.Parameter(torch.empty(max_history, user_width))
        nn.init.normal_(self.position, std=0.02)
        self.layers = nn.ModuleList(
            _CausalSDPALayer(user_width, user_heads, user_ffn_width)
            for _ in range(user_layers)
        )
        self.output = nn.Linear(user_width, embedding_width)

    def forward(self, history_embs: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Return causal user state embeddings `(B, L, D)` (zeroed on padded slots)."""
        length = history_embs.shape[1]
        if length > self.max_history:
            raise ValueError(f"history length {length} exceeds max_history={self.max_history}")
        x = self.projection(history_embs) + self.position[:length]
        for layer in self.layers:
            x = layer(x)
        out = F.normalize(self.output(x), dim=-1)
        return out.masked_fill(~valid[:, :, None], 0.0)

    def encode_user(self, history_embs: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Online serving helper: return the last valid causal user query vector `(B, D)`."""
        seq_out = self.forward(history_embs, valid)
        lengths = valid.long().sum(dim=1)
        last_idx = (lengths - 1).clamp_min(0)
        batch_idx = torch.arange(seq_out.shape[0], device=seq_out.device)
        q = seq_out[batch_idx, last_idx]
        # Zero out completely empty histories cleanly
        return q.masked_fill((lengths == 0)[:, None], 0.0)


# ---------------------------------------------------------------------------
# Full MarketplaceOmniSage Model
# ---------------------------------------------------------------------------
def _selected_edges(src: torch.Tensor, dst: torch.Tensor, roots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect each selected root's copurchase neighbors, retaining repeated root selections."""
    if src.numel() == 0 or roots.numel() == 0:
        return src.new_empty((0,)), dst.new_empty((0,))
    order = torch.argsort(src, stable=True)
    ordered = src[order]
    starts = torch.searchsorted(ordered, roots)
    counts = torch.searchsorted(ordered, roots, right=True) - starts
    owner = torch.repeat_interleave(torch.arange(roots.shape[0], device=roots.device), counts)
    if owner.numel() == 0:
        return owner, dst.new_empty((0,))
    slots = torch.arange(owner.shape[0], device=owner.device) - (counts.cumsum(0) - counts)[owner]
    return owner, dst[order[starts[owner] + slots]]


class MarketplaceOmniSage(nn.Module):
    """Joint Mode B / Mode A OmniSage model for the `marketplace` benchmark."""

    def __init__(self, config: MarketplaceOmniSageConfig | None = None) -> None:
        super().__init__()
        self.config = config or MarketplaceOmniSageConfig()
        c = self.config
        self.f_prod = ProductEntityEmbedder(c)
        self.content_tower = ContentQueryTower(
            d_img=c.d_img,
            d_txt=c.d_txt,
            feature_width=c.feature_width,
            embedding_width=c.embedding_width,
        )
        self.user_tower = UserQueryTower(
            embedding_width=c.embedding_width,
            user_width=c.user_width,
            user_heads=c.user_heads,
            user_ffn_width=c.user_ffn_width,
            user_layers=c.user_layers,
            max_history=c.max_history,
        )
        self.sketch = CountMinSketch(width=c.cms_width, depth=c.cms_depth)

    def _loss(
        self,
        root_ids: torch.Tensor,
        prod_embs: torch.Tensor,
        q: torch.Tensor,
        positive: torch.Tensor,
        in_batch: torch.Tensor,
        random_negatives: torch.Tensor,
        in_batch_valid: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if q.numel() == 0 or positive.numel() == 0:
            return prod_embs.sum() * 0.0
        neg_local_idx = torch.cat([in_batch, random_negatives], dim=0)
        neg_embs_local = prod_embs[neg_local_idx]
        neg_ids_local = root_ids[neg_local_idx]
        neg_valid: torch.Tensor | None = None
        if in_batch_valid is not None:
            rand_valid = torch.ones((random_negatives.shape[0],), dtype=torch.bool, device=in_batch_valid.device)
            neg_valid_local = torch.cat([in_batch_valid, rand_valid], dim=0)
            if (
                self.config.ddp_all_gather_negatives
                and dist.is_available()
                and dist.is_initialized()
                and dist.get_world_size() > 1
            ):
                neg_embs_local = neg_embs_local[neg_valid_local]
                neg_ids_local = neg_ids_local[neg_valid_local]
            else:
                neg_valid = neg_valid_local
        neg_embs, neg_ids = _gather_negatives_ddp(
            neg_embs_local,
            neg_ids_local,
            enabled=self.config.ddp_all_gather_negatives,
        )
        return sampled_softmax(
            q,
            prod_embs[positive],
            neg_embs,
            root_ids[positive],
            neg_ids,
            self.sketch,
            scale=self.config.inverse_temperature,
            chunk_size=self.config.chunk_size,
            direct_max_elements=self.config.softmax_direct_max_elements,
            neg_valid=neg_valid,
            **kwargs,
        )

    def _feature_queries(
        self,
        graph: dict[str, Any],
        roots: torch.Tensor,
        num_roots: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute feature-alignment queries, owner indices, and normalized per-query weights (zero CUDA syncs when `rank` present)."""
        feats = graph["nodes"]["products"]["features"]
        img = feats["img_emb"]["values"]
        txt = feats["txt_emb"]["values"]
        deg = feats["degree"]["values"].float().log1p().reshape(-1, 1)

        n_roots_feat = int(roots.shape[0])
        root_owner = torch.arange(n_roots_feat, device=roots.device)
        qs = [
            F.normalize(self.content_tower("img_emb", img[roots]), dim=-1),
            F.normalize(self.content_tower("txt_emb", txt[roots]), dim=-1),
            F.normalize(self.content_tower("degree", deg[roots]), dim=-1),
        ]
        owners = [root_owner, root_owner, root_owner]

        # Also align 1-hop copurchase neighbor modalities (up to 4 top-ranked neighbors/root)
        cp_edge = graph["edges"].get("cp.products")
        if cp_edge is not None and cp_edge["index"].numel() > 0:
            src, dst = cp_edge["index"].long()
            raw_rank = cp_edge.get("rank")
            if raw_rank is not None:
                # Zero-sync fixed-shape top-4 neighbor gather via sentinel column 4
                rank = raw_rank.flatten().long()
                valid_e = (src >= 0) & (src < num_roots) & (rank >= 0) & (rank < 4)
                safe_s = torch.where(valid_e, src, 0)
                safe_r = torch.where(valid_e, rank, 4)
                nbr4 = torch.full((max(num_roots, 1), 5), -1, dtype=torch.long, device=img.device)
                nbr4[safe_s, safe_r] = dst
                sel_dst = nbr4[roots, :4]  # (B_feat, 4)
                sel_valid = sel_dst >= 0
                counts_per_root = (3 + 2 * sel_valid.sum(dim=1)).float()
                inv_denom = 1.0 / (counts_per_root * float(n_roots_feat))

                safe_dst = sel_dst.clamp_min(0).reshape(-1)
                nbr_owner = root_owner[:, None].expand_as(sel_dst).reshape(-1)
                w_nbr = sel_valid.reshape(-1).float() * inv_denom[nbr_owner]

                qs.append(F.normalize(self.content_tower("img_emb", img[safe_dst]), dim=-1))
                owners.append(nbr_owner)
                qs.append(F.normalize(self.content_tower("txt_emb", txt[safe_dst]), dim=-1))
                owners.append(nbr_owner)
                weights = torch.cat([inv_denom, inv_denom, inv_denom, w_nbr, w_nbr], dim=0)
                return torch.cat(qs, dim=0), torch.cat(owners, dim=0), weights

            nbr_owner, nbr_dst = _selected_edges(src, dst, roots)
            if nbr_owner.numel() > n_roots_feat * 4:
                step = max(1, nbr_owner.numel() // (n_roots_feat * 4))
                nbr_owner = nbr_owner[::step]
                nbr_dst = nbr_dst[::step]
            if nbr_owner.numel() > 0:
                qs.append(F.normalize(self.content_tower("img_emb", img[nbr_dst]), dim=-1))
                owners.append(nbr_owner)
                qs.append(F.normalize(self.content_tower("txt_emb", txt[nbr_dst]), dim=-1))
                owners.append(nbr_owner)

        all_owners = torch.cat(owners, dim=0)
        counts_per_root = all_owners.bincount(minlength=n_roots_feat).clamp_min(1)
        weights = 1.0 / (counts_per_root[all_owners].float() * float(n_roots_feat))
        return torch.cat(qs, dim=0), all_owners, weights

    def forward(self, batch: Any) -> dict[str, torch.Tensor]:
        c = self.config
        root_ids: torch.Tensor = batch.root_ids
        num_roots = int(root_ids.shape[0])
        prod_embs = self.f_prod(
            batch.graph,
            num_roots,
            history_only_mask=getattr(batch, "history_only_mask", None),
        )
        zero = prod_embs.new_zeros(())

        # ---- Filter out DDP `is_padding` rows cleanly across all 3 objectives ----
        active_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        pair_pad_map = getattr(batch, "pair_is_padding", None) or {}
        for name, (q_idx, p_idx) in batch.pairs.items():
            pad = pair_pad_map.get(name)
            if pad is not None and pad.numel() == q_idx.numel():
                keep = ~pad.bool()
                q_idx, p_idx = q_idx[keep], p_idx[keep]
            active_pairs[name] = (q_idx, p_idx)

        feat_roots = batch.features
        feat_pad = getattr(batch, "feature_is_padding", None)
        if feat_pad is not None and feat_pad.numel() == feat_roots.numel():
            feat_roots = feat_roots[~feat_pad.bool()]

        history = batch.history
        future = batch.future
        seq_pad = getattr(batch, "sequence_is_padding", None)
        if seq_pad is not None and seq_pad.numel() == history.shape[0]:
            keep_seq = ~seq_pad.bool()
            history = history[keep_seq]
            future = future[keep_seq]

        if history.numel() > 0:
            valid = history >= 0
            steps = valid[:, :-1] & valid[:, 1:]
            next_pos_flat = history[:, 1:].clamp_min(0).reshape(-1)
            steps_flat = steps.reshape(-1)
            has_future = valid.any(dim=1) & (future >= 0)
            future_clamped = future.clamp_min(0)
        else:
            valid = history.new_zeros(history.shape, dtype=torch.bool)
            steps = history.new_zeros((history.shape[0], max(0, history.shape[1] - 1)), dtype=torch.bool)
            next_pos_flat = root_ids.new_empty((0,), dtype=torch.long)
            steps_flat = root_ids.new_empty((0,), dtype=torch.bool)
            has_future = root_ids.new_empty((0,), dtype=torch.bool)
            future_clamped = root_ids.new_empty((0,), dtype=torch.long)

        # ---- Update synchronized Count-Min Sketch once per step without CUDA syncs ----
        if self.training:
            obs_parts: list[torch.Tensor] = []
            mask_parts: list[torch.Tensor] = []
            for arr in (feat_roots, batch.negatives):
                if arr.numel() > 0:
                    obs_parts.append(arr)
                    mask_parts.append(torch.ones((arr.shape[0],), dtype=torch.bool, device=arr.device))
            for _, p_idx in active_pairs.values():
                if p_idx.numel() > 0:
                    obs_parts.append(p_idx)
                    mask_parts.append(torch.ones((p_idx.shape[0],), dtype=torch.bool, device=p_idx.device))
            if next_pos_flat.numel() > 0:
                obs_parts.append(next_pos_flat)
                mask_parts.append(steps_flat)
            if future_clamped.numel() > 0:
                obs_parts.append(future_clamped)
                mask_parts.append(has_future)
            if obs_parts:
                obs_ids = root_ids[torch.cat(obs_parts, dim=0)]
                obs_valid = torch.cat(mask_parts, dim=0)
                self.sketch.observe(obs_ids, valid_mask=obs_valid, sync_ddp=True)
            else:
                self.sketch.observe(root_ids.new_empty((0,)), sync_ddp=True)

        # ---- Objective 1: Pairwise Contrastive Loss (copurchase + logged engagement) ----
        losses: dict[str, torch.Tensor] = {}
        pair_loss = zero
        used_prod = False
        n_sources = max(len(active_pairs), 1)
        all_known_q = [q for q, _ in active_pairs.values() if q.numel() > 0]
        all_known_p = [root_ids[p] for _, p in active_pairs.values() if p.numel() > 0]
        known_tuple = (
            (torch.cat(all_known_q, dim=0), torch.cat(all_known_p, dim=0)) if all_known_q else None
        )
        for name, (q_idx, p_idx) in active_pairs.items():
            if q_idx.numel() > 0:
                val = self._loss(
                    root_ids,
                    prod_embs,
                    prod_embs[q_idx],
                    p_idx,
                    p_idx,
                    batch.negatives,
                    owners=q_idx,
                    known=known_tuple,
                    self_ids=root_ids[q_idx],
                )
                used_prod = True
            else:
                val = zero
            losses[f"pair/{name}"] = val
            pair_loss = pair_loss + (1.0 / n_sources) * val

        # ---- Objective 2: Feature-Alignment Loss (g_img, g_txt, g_deg -> f_prod) ----
        used_content = False
        if feat_roots.numel() > 0:
            queries, owners, weights = self._feature_queries(batch.graph, feat_roots, num_roots)
            feature_loss = self._loss(
                root_ids,
                prod_embs,
                queries,
                feat_roots[owners],
                feat_roots,
                batch.negatives,
                weights=weights,
            )
            used_content = True
            used_prod = True
        else:
            feature_loss = zero

        # ---- Objective 3: Causal User Sequence Loss (Next-Item + Future-Window, zero CUDA syncs) ----
        used_user = False
        if history.shape[0] > 0 and history.shape[1] > 0:
            hist_embs = prod_embs[history.clamp_min(0)]
            if c.history_no_grad:
                hist_embs = hist_embs.detach()
            user_states = self.user_tower(hist_embs, valid)
            d_emb = user_states.shape[-1]

            if next_pos_flat.numel() > 0:
                steps_f = steps_flat.float()
                w_next = steps_f / steps_f.sum().clamp_min(1.0)
                next_loss = self._loss(
                    root_ids,
                    prod_embs,
                    user_states[:, :-1].reshape(-1, d_emb),
                    next_pos_flat,
                    next_pos_flat,
                    batch.negatives,
                    in_batch_valid=steps_flat,
                    weights=w_next,
                )
                used_user = True
                used_prod = True
            else:
                next_loss = zero

            # Empty future-batch NaN guard (zero sync): invalid slots get weight 0.0 -> loss == 0.0 cleanly!
            fut_mask = valid & has_future[:, None]
            fut_f = fut_mask.reshape(-1).float()
            w_fut = fut_f / fut_f.sum().clamp_min(1.0)
            fut_pos_flat = future_clamped[:, None].expand_as(valid).reshape(-1)
            future_loss = self._loss(
                root_ids,
                prod_embs,
                user_states.reshape(-1, d_emb),
                fut_pos_flat,
                future_clamped,
                batch.negatives,
                in_batch_valid=has_future,
                weights=w_fut,
            )
            used_user = True
            used_prod = True
        else:
            next_loss = zero
            future_loss = zero

        w_pair, w_feat, w_seq = c.family_weights
        total = w_pair * pair_loss + w_feat * feature_loss + w_seq * (next_loss + future_loss)
        # Lazy zero anchors: only attach when a tower was skipped so hot steps avoid ~80 extra sum kernels
        # while DDP (`find_unused_parameters=False`) remains 100% safe on empty-task tails.
        if not used_prod:
            total = total + prod_embs.sum() * 0.0
        if not used_content:
            total = total + sum(p.sum() * 0.0 for p in self.content_tower.parameters())
        if not used_user:
            total = total + sum(p.sum() * 0.0 for p in self.user_tower.parameters())
        return {
            **losses,
            "pair": pair_loss,
            "feature": feature_loss,
            "next": next_loss,
            "future": future_loss,
            "total": total,
        }

    # -----------------------------------------------------------------------
    # Clean Decoupled Serving Breakout (Zero Kumo Dependencies!)
    # -----------------------------------------------------------------------
    def export_serving_artifacts(
        self,
        out_dir: str | Path,
        *,
        export_torchscript: bool = True,
        export_onnx: bool = False,
    ) -> dict[str, Any]:
        """Export standalone `UserQueryTower` (`T`) and `ContentQueryTower` (`g_img`/`g_txt`).

        Produced artifacts have ZERO dependency on `kumo` or `DiskGraph`: they load with plain
        PyTorch (`load_user_query_tower` / `load_content_query_tower`) or TorchScript/ONNX runtime.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        c = self.config

        user_ckpt_path = out / "user_query_tower.pt"
        content_ckpt_path = out / "content_query_tower.pt"

        user_meta = {
            "embedding_width": c.embedding_width,
            "user_width": c.user_width,
            "user_heads": c.user_heads,
            "user_ffn_width": c.user_ffn_width,
            "user_layers": c.user_layers,
            "max_history": c.max_history,
        }
        content_meta = {
            "d_img": c.d_img,
            "d_txt": c.d_txt,
            "feature_width": c.feature_width,
            "embedding_width": c.embedding_width,
        }

        user_tower_mod = getattr(self.user_tower, "_orig_mod", self.user_tower)
        content_tower_mod = getattr(self.content_tower, "_orig_mod", self.content_tower)
        user_sd = {k: v.detach().cpu() for k, v in user_tower_mod.state_dict().items()}
        content_sd = {k: v.detach().cpu() for k, v in content_tower_mod.state_dict().items()}

        torch.save(
            {"config": user_meta, "state_dict": user_sd},
            user_ckpt_path,
        )
        torch.save(
            {
                "config": content_meta,
                "state_dict": content_sd,
            },
            content_ckpt_path,
        )

        artifacts: dict[str, str] = {
            "user_query_tower_pt": str(user_ckpt_path),
            "content_query_tower_pt": str(content_ckpt_path),
        }

        # Optional TorchScript export (CPU-traced for portable serving deployment)
        if export_torchscript:
            user_cpu = UserQueryTower(**user_meta).eval()
            user_cpu.load_state_dict(user_sd)
            content_cpu = ContentQueryTower(**content_meta).eval()
            content_cpu.load_state_dict(content_sd)

            class _UserServeWrapper(nn.Module):
                def __init__(self, tower: UserQueryTower) -> None:
                    super().__init__()
                    self.tower = tower

                def forward(self, hist: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
                    return self.tower.encode_user(hist, valid)

            class _TextServeWrapper(nn.Module):
                def __init__(self, tower: ContentQueryTower) -> None:
                    super().__init__()
                    self.tower = tower

                def forward(self, txt: torch.Tensor) -> torch.Tensor:
                    return self.tower.encode_text(txt)

            class _ContentServeWrapper(nn.Module):
                def __init__(self, tower: ContentQueryTower) -> None:
                    super().__init__()
                    self.tower = tower

                def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
                    return self.tower.encode_content(img, txt)

            with torch.no_grad():
                # Use torch.jit.script for UserQueryTower so dynamic history lengths L work cleanly!
                u_ts = torch.jit.script(_UserServeWrapper(user_cpu))
                t_ts = torch.jit.script(_TextServeWrapper(content_cpu))
                c_ts = torch.jit.script(_ContentServeWrapper(content_cpu))
            u_ts_path = out / "user_query_tower.ts"
            t_ts_path = out / "content_text_tower.ts"
            c_ts_path = out / "content_fusion_tower.ts"
            u_ts.save(str(u_ts_path))
            t_ts.save(str(t_ts_path))
            c_ts.save(str(c_ts_path))
            artifacts["user_query_tower_ts"] = str(u_ts_path)
            artifacts["content_text_tower_ts"] = str(t_ts_path)
            artifacts["content_fusion_tower_ts"] = str(c_ts_path)

        if export_onnx:
            content_cpu = ContentQueryTower(**content_meta).eval()
            content_cpu.load_state_dict(content_sd)
            onnx_path = out / "content_text_tower.onnx"
            try:
                torch.onnx.export(
                    content_cpu.g_txt,
                    (torch.randn(1, c.d_txt),),
                    str(onnx_path),
                    input_names=["txt_emb"],
                    output_names=["prod_query"],
                    dynamic_axes={"txt_emb": {0: "batch"}, "prod_query": {0: "batch"}},
                )
                artifacts["content_text_tower_onnx"] = str(onnx_path)
            except Exception as exc:
                artifacts["onnx_export_skipped"] = f"{type(exc).__name__}: {exc}"

        checksums = {}
        for k, p in artifacts.items():
            path = Path(p)
            if path.is_file():
                checksums[k] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]

        manifest = {
            "model_config": c.to_dict(),
            "user_tower": user_meta,
            "content_tower": content_meta,
            "artifacts": artifacts,
            "sha256_prefix": checksums,
        }
        manifest_path = out / "serving_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        manifest["manifest_path"] = str(manifest_path)
        return manifest


def _clean_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return a CPU state_dict with any `torch.compile` (`_orig_mod.`) prefixes stripped."""
    mod = getattr(module, "_orig_mod", module)
    out: dict[str, torch.Tensor] = {}
    for k, v in mod.state_dict().items():
        clean_k = k.replace("._orig_mod.", ".")
        if clean_k.startswith("_orig_mod."):
            clean_k = clean_k[len("_orig_mod.") :]
        out[clean_k] = v.detach().cpu()
    return out


def _convert_legacy_user_tower_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map legacy `nn.TransformerEncoderLayer` keys to `_CausalSDPALayer` keys if needed."""
    if not any(".self_attn.in_proj_weight" in k for k in sd):
        return sd
    mapped: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k.replace(".self_attn.in_proj_weight", ".qkv.weight")
        nk = nk.replace(".self_attn.in_proj_bias", ".qkv.bias")
        nk = nk.replace(".self_attn.out_proj.weight", ".out_proj.weight")
        nk = nk.replace(".self_attn.out_proj.bias", ".out_proj.bias")
        nk = nk.replace(".linear1.weight", ".ffn1.weight")
        nk = nk.replace(".linear1.bias", ".ffn1.bias")
        nk = nk.replace(".linear2.weight", ".ffn2.weight")
        nk = nk.replace(".linear2.bias", ".ffn2.bias")
        mapped[nk] = v
    return mapped


def save_omnisage_checkpoint(
    model: MarketplaceOmniSage,
    path: str | Path,
    *,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save full `MarketplaceOmniSage` checkpoint (including `f_prod`, `content_tower`, `user_tower`, `sketch`)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "config": model.config.to_dict(),
        "state_dict": _clean_state_dict(model),
    }
    if extra:
        payload["extra"] = dict(extra)
    torch.save(payload, p)
    return p


def load_omnisage_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[MarketplaceOmniSage, dict[str, Any]]:
    """Load a full `MarketplaceOmniSage` checkpoint for offline batch inference or evaluation."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = MarketplaceOmniSageConfig.from_dict(ckpt["config"])
    model = MarketplaceOmniSage(cfg)
    raw_sd = ckpt["state_dict"]
    clean_sd = {k.replace("._orig_mod.", "."): v for k, v in raw_sd.items()}
    model.load_state_dict(clean_sd)
    return model.to(device).eval(), dict(ckpt.get("extra", {}))


def load_user_query_tower(artifact_dir: str | Path, device: str | torch.device = "cpu") -> UserQueryTower:
    """Load standalone `UserQueryTower` (`T`) with zero Kumo dependencies."""
    ckpt = torch.load(Path(artifact_dir) / "user_query_tower.pt", map_location="cpu", weights_only=True)
    tower = UserQueryTower(**ckpt["config"])
    tower.load_state_dict(_convert_legacy_user_tower_state_dict(ckpt["state_dict"]))
    return tower.to(device).eval()


def load_content_query_tower(artifact_dir: str | Path, device: str | torch.device = "cpu") -> ContentQueryTower:
    """Load standalone `ContentQueryTower` (`g_img`, `g_txt`, `g_deg`) with zero Kumo dependencies."""
    ckpt = torch.load(Path(artifact_dir) / "content_query_tower.pt", map_location="cpu", weights_only=True)
    tower = ContentQueryTower(**ckpt["config"])
    tower.load_state_dict(ckpt["state_dict"])
    return tower.to(device).eval()


def build_optimizer(
    model: nn.Module,
    *,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    total_steps: int = 1000,
    warmup_steps: int = 50,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """AdamW + linear warmup + cosine decay schedule (OmniSage Appendix A.3.3)."""
    use_fused = torch.cuda.is_available() and any(p.is_cuda for p in model.parameters())
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=use_fused)
    except TypeError:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    w = max(1, int(warmup_steps))
    t = max(w + 1, int(total_steps))

    def lr_lambda(step: int) -> float:
        if step < w:
            return float(step + 1) / float(w)
        progress = min(1.0, float(step - w + 1) / float(t - w + 1))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
