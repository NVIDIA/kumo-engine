# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OmniSage Mode B analytical Roofline + Speed-of-Light (SoL) model and non-blocking 5-timer profiler.

Provides:
1. Verified GPU and disaggregated NVMe feeder hardware presets (A10G, L40S, g7e RTX PRO 6000 BW,
   H100 SXM5, i7ie.48xlarge, i3en.24xlarge, local_nvme).
2. Exact analytical Mode B FLOPs, HBM traffic, Arithmetic Intensity, GPU SoL ms/step, and
   pipelined Dataloader SoL ms/step (T_nvme, T_fcpu, T_nic, T_decode, T_h2d).
3. `RooflineProfiler`: a zero-sync-on-hot-path 5-timer step profiler using a 2-step deferred
   `torch.cuda.Event` ring buffer, computing GPU MFU %, E2E MFU %, SoL Efficiency %, GPU Busy %,
   binding bottleneck diagnosis, per-step JSONL logging, and an end-of-run summary table.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch


# ---------------------------------------------------------------------------
# 1. Hardware Presets (GPU Trainers & Disaggregated NVMe Feeders)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GPUHardwarePreset:
    """Published GPU compute, HBM, PCIe, and NVLink ceilings."""

    name: str
    display_name: str
    peak_bf16_tflops: float
    peak_fp16_tflops: float
    peak_fp32_tflops: float
    hbm_bw_tb_s: float
    vram_gib: float
    pcie_h2d_gb_s: float
    nvlink_bw_gb_s: float = 0.0  # unidirectional effective AllReduce BW per GPU

    def peak_tflops(self, dtype: str) -> float:
        d = dtype.lower()
        if d in ("bf16", "bfloat16"):
            return self.peak_bf16_tflops
        if d in ("fp16", "float16"):
            return self.peak_fp16_tflops
        if d in ("fp32", "float32"):
            return self.peak_fp32_tflops
        raise ValueError(f"Unsupported dtype {dtype!r}; expected bf16, fp16, or fp32")

    def ridge_point(self, dtype: str) -> float:
        """Compute-to-memory ridge point in FLOPs/Byte."""
        return self.peak_tflops(dtype) / self.hbm_bw_tb_s


@dataclass(frozen=True)
class FeederHardwarePreset:
    """Disaggregated CPU/NVMe feeder hardware ceilings."""

    name: str
    display_name: str
    nic_gbps: float
    nic_efficiency: float
    hw_iops: float
    pread_iops: float
    mmap_iops: float
    vcpus: int
    ram_gib: float
    nvme_tb: float
    v5_ram_walk_rec_per_s: float
    cpu_pack_gb_s: float = 12.0  # Arrow/tensor serialization throughput per feeder

    @property
    def nic_effective_gb_s(self) -> float:
        return (self.nic_gbps / 8.0) * self.nic_efficiency

    def effective_iops(self, io_mode: str) -> float:
        m = io_mode.lower()
        if "hw" in m:
            return self.hw_iops
        if "pread" in m or "uring" in m:
            return self.pread_iops
        if "mmap" in m:
            return self.mmap_iops
        raise ValueError(f"Unknown io_mode {io_mode!r}")


GPU_PRESETS: dict[str, GPUHardwarePreset] = {
    "a10g": GPUHardwarePreset(
        name="a10g",
        display_name="NVIDIA A10G (g5)",
        peak_bf16_tflops=125.0,
        peak_fp16_tflops=125.0,
        peak_fp32_tflops=31.2,
        hbm_bw_tb_s=0.600,
        vram_gib=24.0,
        pcie_h2d_gb_s=22.0,
        nvlink_bw_gb_s=20.0,
    ),
    "l40s": GPUHardwarePreset(
        name="l40s",
        display_name="NVIDIA L40S (g6e)",
        peak_bf16_tflops=362.05,
        peak_fp16_tflops=362.05,
        peak_fp32_tflops=91.6,
        hbm_bw_tb_s=0.864,
        vram_gib=48.0,
        pcie_h2d_gb_s=24.0,
        nvlink_bw_gb_s=24.0,
    ),
    "g7e": GPUHardwarePreset(
        name="g7e",
        display_name="NVIDIA RTX PRO 6000 BW (AWS g7e)",
        peak_bf16_tflops=467.8,
        peak_fp16_tflops=467.8,
        peak_fp32_tflops=117.0,
        hbm_bw_tb_s=1.597,
        vram_gib=96.0,
        pcie_h2d_gb_s=48.0,
        nvlink_bw_gb_s=48.0,
    ),
    "h100": GPUHardwarePreset(
        name="h100",
        display_name="NVIDIA H100 SXM5 (p5)",
        peak_bf16_tflops=989.4,
        peak_fp16_tflops=989.4,
        peak_fp32_tflops=67.0,
        hbm_bw_tb_s=3.350,
        vram_gib=80.0,
        pcie_h2d_gb_s=50.0,
        nvlink_bw_gb_s=350.0,
    ),
}

_GPU_ALIASES: dict[str, str] = {
    "rtx_pro_6000_bw": "g7e",
    "rtx_pro_6000": "g7e",
    "g5": "a10g",
    "g6e": "l40s",
    "p5": "h100",
}

FEEDER_PRESETS: dict[str, FeederHardwarePreset] = {
    "i7ie.48xlarge": FeederHardwarePreset(
        name="i7ie.48xlarge",
        display_name="AWS i7ie.48xlarge (120 TB NVMe, 1.5 TiB RAM)",
        nic_gbps=200.0,
        nic_efficiency=0.85,
        hw_iops=5_200_000.0,
        pread_iops=3_500_000.0,
        mmap_iops=1_350_000.0,
        vcpus=192,
        ram_gib=1536.0,
        nvme_tb=120.0,
        v5_ram_walk_rec_per_s=20_000_000.0,
        cpu_pack_gb_s=18.0,
    ),
    "i3en.24xlarge": FeederHardwarePreset(
        name="i3en.24xlarge",
        display_name="AWS i3en.24xlarge (60 TB NVMe, 768 GiB RAM)",
        nic_gbps=100.0,
        nic_efficiency=0.85,
        hw_iops=2_000_000.0,
        pread_iops=1_600_000.0,
        mmap_iops=850_000.0,
        vcpus=96,
        ram_gib=768.0,
        nvme_tb=60.0,
        v5_ram_walk_rec_per_s=10_000_000.0,
        cpu_pack_gb_s=10.0,
    ),
    "local_nvme": FeederHardwarePreset(
        name="local_nvme",
        display_name="Local Single-Host NVMe (SHM)",
        nic_gbps=320.0,  # local SHM / loopback effective bandwidth (~40 GB/s)
        nic_efficiency=0.90,
        hw_iops=800_000.0,
        pread_iops=500_000.0,
        mmap_iops=250_000.0,
        vcpus=16,
        ram_gib=64.0,
        nvme_tb=2.0,
        v5_ram_walk_rec_per_s=3_000_000.0,
        cpu_pack_gb_s=8.0,
    ),
}


def get_gpu_preset(name: str = "auto") -> GPUHardwarePreset:
    """Resolve a GPU hardware preset by name or auto-detect from local CUDA device."""
    key = name.lower().strip()
    if key == "auto":
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0).lower()
            if "h100" in dev_name:
                return GPU_PRESETS["h100"]
            if "pro 6000" in dev_name or "blackwell" in dev_name or "b200" in dev_name:
                return GPU_PRESETS["g7e"]
            if "l40s" in dev_name:
                return GPU_PRESETS["l40s"]
            if "a10g" in dev_name or "a10" in dev_name:
                return GPU_PRESETS["a10g"]
        return GPU_PRESETS["a10g"]
    key = _GPU_ALIASES.get(key, key)
    if key not in GPU_PRESETS:
        raise ValueError(f"Unknown GPU preset {name!r}; known: {sorted(GPU_PRESETS)}")
    return GPU_PRESETS[key]


def get_feeder_preset(name: str = "i7ie.48xlarge") -> FeederHardwarePreset:
    """Resolve a feeder hardware preset by name."""
    key = name.lower().strip()
    for preset_key, preset in FEEDER_PRESETS.items():
        if preset_key.lower() == key:
            return preset
    raise ValueError(f"Unknown feeder preset {name!r}; known: {sorted(FEEDER_PRESETS)}")


def _dtype_bytes(dtype: str) -> int:
    d = dtype.lower()
    if d in ("bf16", "bfloat16", "fp16", "float16"):
        return 2
    if d in ("fp32", "float32"):
        return 4
    raise ValueError(f"Unsupported dtype {dtype!r}")


# ---------------------------------------------------------------------------
# 2. Analytical Mode B Roofline & Dataloader SoL Calculator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModeBWorkloadConfig:
    """Workload configuration for OmniSage Mode B (or Mode A) Roofline modeling."""

    b_pair: int = 512
    b_feat: int = 512
    b_seq: int = 128
    seq_len: int = 64  # L: user history length
    top_k: int = 50  # K: top-k copurchase neighbors per root
    n_uniq: int | None = None  # Deduplicated (prod_id, ts) roots per GPU step; auto-estimated if None
    r_neg: int = 512  # Uniform random negatives per GPU step
    dtype: str = "bf16"
    n_feeders: int = 1
    world_size: int = 1
    b_walk: int = 1024  # PPR random walk budget B_walk
    restart: float = 0.25  # PPR restart probability gamma
    cls_only: bool = False  # Fast CLS-only cross-attention in f_prod
    mode: str = "B"  # "B" = full grad through history f_prod; "A" = history_no_grad

    # Model architecture constants (matching MarketplaceOmniSage)
    d_img: int = 512
    d_txt: int = 256
    d_graph: int = 768
    n_graph_heads: int = 12
    d_graph_ffn: int = 3072
    d_feat_hidden: int = 1024
    n_feat_layers: int = 4
    d_user: int = 512
    n_user_heads: int = 4
    d_user_ffn: int = 2048
    n_user_layers: int = 4
    d_emb: int = 256

    # Dataloader storage / topology assumptions
    storage_mode: str = "v5_split_pread"  # "v5_split_pread" | "v5_split_mmap" | "v4_fused_mmap"
    physical_steps_per_hop: int = 1  # 1 = EdgeTableSpec direct hop; 2 = 2-step link table
    p_miss_feat: float = 0.55  # Feature page-cache miss rate (0.55 for 10TB fp16 on 1.5TiB feeder)
    unique_nbr_ratio: float = 0.45  # Unique neighbor feature fetches / (N_uniq * K) after batch dedup
    wire_emb_bytes: int = 2  # fp16 on wire (2 B) or fp32 (4 B)
    trainer_nic_gb_s: float = 25.0  # Trainer host NIC ceiling (200 Gbps = 25 GB/s on g7e)
    decode_gb_s: float = 24.0  # Trainer CPU decode/staging throughput

    def resolved_n_uniq(self) -> int:
        if self.n_uniq is not None:
            return int(self.n_uniq)
        # Mode B unions pair endpoints + feature roots + user history + future targets + random negs.
        # Empirical repeat/overlap factor across history & pairs is ~0.72.
        raw = 2 * self.b_pair + self.b_feat + int(round(self.b_seq * (self.seq_len + 1) * 0.72)) + self.r_neg
        return max(raw, 1)

    def resolved_n_grad_roots(self) -> int:
        """Number of f_prod roots receiving backward gradients."""
        n_total = self.resolved_n_uniq()
        if self.mode.upper() == "B":
            return n_total
        # Mode A (--history-no-grad): only pair endpoints, feature roots, future targets, and negs get grad.
        non_hist = 2 * self.b_pair + self.b_feat + self.b_seq + self.r_neg
        return min(n_total, max(non_hist, 1))


@dataclass(frozen=True)
class RooflineReport:
    """Complete theoretical GPU + Dataloader Speed-of-Light (SoL) breakdown."""

    gpu: str
    feeder: str
    dtype: str
    mode: str
    cls_only: bool
    n_uniq: int
    world_size: int
    n_feeders: int

    # FLOPs breakdown (forward + backward, in GFLOPs)
    flops_f_prod_g: float
    flops_feature_mlps_g: float
    flops_user_tower_g: float
    flops_softmax_g: float
    total_flops_g: float

    # HBM traffic & Roofline
    total_hbm_bytes_gb: float
    arithmetic_intensity: float
    gpu_ridge_point: float
    gpu_regime: str  # "COMPUTE_BOUND" | "MEMORY_BOUND"

    # GPU SoL (ms/step)
    t_gpu_compute_ms: float
    t_gpu_hbm_ms: float
    t_ddp_allreduce_ms: float
    t_gpu_sol_ms: float

    # Dataloader SoL (ms/step)
    walk_rec_per_seed: float
    iops_per_step_global: float
    wire_mb_per_gpu_step: float
    t_nvme_ms: float
    t_fcpu_ms: float
    t_nic_ms: float
    t_decode_ms: float
    t_h2d_ms: float
    t_dataloader_sol_ms: float

    # End-to-End SoL
    t_e2e_sol_ms: float
    max_steps_per_sec: float
    theoretical_bottleneck: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_table(self) -> str:
        lines = [
            "=== OmniSage Mode B Analytical Roofline & Speed-of-Light (SoL) ===",
            f"  GPU: {self.gpu} | Feeder: {self.feeder} x{self.n_feeders} | World: {self.world_size} GPU(s)",
            f"  Mode: {self.mode} | cls_only={self.cls_only} | dtype={self.dtype} | N_uniq/GPU={self.n_uniq:,}",
            "  ------------------------------------------------------------------",
            f"  FLOPs (fwd+bwd):   {self.total_flops_g:8.2f} GFLOPs/GPU/step "
            f"(f_prod={self.flops_f_prod_g:.1f}, g={self.flops_feature_mlps_g:.1f}, "
            f"T={self.flops_user_tower_g:.1f}, softmax={self.flops_softmax_g:.1f})",
            f"  HBM Traffic:       {self.total_hbm_bytes_gb:8.3f} GB/GPU/step",
            f"  Arith. Intensity:  {self.arithmetic_intensity:8.1f} FLOPs/B "
            f"(GPU ridge={self.gpu_ridge_point:.1f} -> {self.gpu_regime})",
            "  ------------------------------------------------------------------",
            f"  GPU Compute SoL:   {self.t_gpu_compute_ms:8.3f} ms/step",
            f"  GPU HBM SoL:       {self.t_gpu_hbm_ms:8.3f} ms/step",
            f"  DDP AllReduce:     {self.t_ddp_allreduce_ms:8.3f} ms/step",
            f"  >> GPU SoL:        {self.t_gpu_sol_ms:8.3f} ms/step",
            "  ------------------------------------------------------------------",
            f"  T_nvme:            {self.t_nvme_ms:8.3f} ms/step ({self.iops_per_step_global/1e3:,.1f}k IOPS/step global)",
            f"  T_fcpu:            {self.t_fcpu_ms:8.3f} ms/step ({self.walk_rec_per_seed:.1f} walk_rec/seed)",
            f"  T_nic:             {self.t_nic_ms:8.3f} ms/step ({self.wire_mb_per_gpu_step:.2f} MB/GPU/step)",
            f"  T_decode:          {self.t_decode_ms:8.3f} ms/step",
            f"  T_h2d:             {self.t_h2d_ms:8.3f} ms/step",
            f"  >> Dataloader SoL: {self.t_dataloader_sol_ms:8.3f} ms/step",
            "  ------------------------------------------------------------------",
            f"  >> E2E SoL:        {self.t_e2e_sol_ms:8.3f} ms/step ({self.max_steps_per_sec:6.2f} steps/s)",
            f"  >> Binding Limit:  {self.theoretical_bottleneck}",
        ]
        return "\n".join(lines)


def _model_param_count(cfg: ModeBWorkloadConfig) -> int:
    """Exact trainable parameter count of MarketplaceOmniSage."""
    dg, df, du, de = cfg.d_graph, cfg.d_feat_hidden, cfg.d_user, cfg.d_emb
    d_in = cfg.d_img + cfg.d_txt
    # f_prod: own projections + neighbor 2-layer MLP + score gate + 1-layer Transformer + head
    f_prod = (
        cfg.d_img * dg + cfg.d_txt * dg + 1 * dg
        + d_in * dg + dg * dg + 1 * dg
        + 4 * dg * dg + 2 * dg * cfg.d_graph_ffn + 4 * dg
        + dg * dg + dg * de
        + (4 + cfg.top_k + 1) * dg
    )
    # g_img, g_txt, g_deg (4-layer MLPs: in -> df -> df -> df -> de)
    g_img = cfg.d_img * df + 2 * df * df + df * de
    g_txt = cfg.d_txt * df + 2 * df * df + df * de
    g_deg = 1 * df + 2 * df * df + df * de
    # T: 4-layer causal Transformer
    user_t = (
        de * du + cfg.seq_len * du + du * de
        + cfg.n_user_layers * (4 * du * du + 2 * du * cfg.d_user_ffn + 4 * du)
    )
    return int(f_prod + g_img + g_txt + g_deg + user_t)


def compute_mode_b_roofline(
    cfg: ModeBWorkloadConfig,
    gpu: GPUHardwarePreset | str = "auto",
    feeder: FeederHardwarePreset | str = "i7ie.48xlarge",
) -> RooflineReport:
    """Compute exact analytical Mode B GPU & Dataloader Roofline + Speed-of-Light metrics."""
    gpu_hw = get_gpu_preset(gpu) if isinstance(gpu, str) else gpu
    feeder_hw = get_feeder_preset(feeder) if isinstance(feeder, str) else feeder

    elem_b = _dtype_bytes(cfg.dtype)
    n_uniq = cfg.resolved_n_uniq()
    n_grad_roots = cfg.resolved_n_grad_roots()
    n_nograd_roots = max(0, n_uniq - n_grad_roots)
    # Effective fwd+bwd multiplier for f_prod: 3x for grad roots, 1x for no-grad roots
    f_prod_eff_roots = 3.0 * n_grad_roots + 1.0 * n_nograd_roots

    dg = cfg.d_graph
    s_len = 4 + cfg.top_k  # [CLS], img, txt, degree, + K neighbor tokens
    d_in = cfg.d_img + cfg.d_txt

    # ---- 1. f_prod FLOPs (per forward root, then scaled by f_prod_eff_roots) ----
    # Self & neighbor input projections + score gate
    f_in_fwd = 2.0 * (cfg.d_img * dg + cfg.d_txt * dg + 1 * dg) + cfg.top_k * (
        2.0 * d_in * dg + 2.0 * dg * dg + 2.0 * dg + dg
    )
    if cfg.cls_only:
        # CLS-only cross-attention: Q for 1 CLS token, K/V for S tokens, O for 1 CLS token, FFN on 1 CLS token
        f_attn_fwd = (
            2.0 * (1 * dg * dg)  # Q proj
            + 2.0 * (2 * s_len * dg * dg)  # K, V proj
            + 4.0 * (1 * s_len * dg)  # QK^T + AV
            + 2.0 * (1 * dg * dg)  # Out proj
        )
        f_ffn_fwd = 4.0 * (1 * dg * cfg.d_graph_ffn)
    else:
        # Full S x S TransformerEncoderLayer
        f_attn_fwd = 8.0 * s_len * dg * dg + 4.0 * s_len * s_len * dg
        f_ffn_fwd = 4.0 * s_len * dg * cfg.d_graph_ffn
    f_head_fwd = 2.0 * (dg * dg + dg * cfg.d_emb)
    flops_f_prod = f_prod_eff_roots * (f_in_fwd + f_attn_fwd + f_ffn_fwd + f_head_fwd)

    # ---- 2. Feature Alignment MLPs (g_img, g_txt, g_deg) ----
    df = cfg.d_feat_hidden
    # Applied to b_feat roots (and optionally sampled neighbor modalities: ~2 modalities/root + degree)
    g_img_fwd = 2.0 * (cfg.d_img * df + 2.0 * df * df + df * cfg.d_emb)
    g_txt_fwd = 2.0 * (cfg.d_txt * df + 2.0 * df * df + df * cfg.d_emb)
    g_deg_fwd = 2.0 * (1 * df + 2.0 * df * df + df * cfg.d_emb)
    # Include root modalities + expected 1-hop neighbor feature queries (avg 4 sampled neighbors per root)
    n_feat_mult = 1.0 + min(cfg.top_k, 4)
    flops_feat = 3.0 * cfg.b_feat * (n_feat_mult * (g_img_fwd + g_txt_fwd) + g_deg_fwd)

    # ---- 3. User Query Tower T (4-layer causal Transformer) ----
    du = cfg.d_user
    L = cfg.seq_len
    t_proj_fwd = 2.0 * L * (cfg.d_emb * du + du * cfg.d_emb)
    # Each causal layer: QKV+O = 8*L*du^2, causal attn ~ 2*L^2*du (SDPA) or 4*L^2*du (dense mask -> use 4 for exact match)
    t_layer_fwd = 8.0 * L * du * du + 4.0 * L * L * du + 4.0 * L * du * cfg.d_user_ffn
    flops_user = 3.0 * cfg.b_seq * (t_proj_fwd + cfg.n_user_layers * t_layer_fwd)

    # ---- 4. Sampled Softmax (_ChunkedSoftmax, FP32 accumulation) ----
    n_neg_pair = cfg.b_pair * cfg.world_size + cfg.r_neg
    n_neg_feat = cfg.b_feat * cfg.world_size + cfg.r_neg
    n_neg_next = cfg.b_seq * max(L - 1, 1) + cfg.r_neg
    n_neg_fut = cfg.b_seq * cfg.world_size + cfg.r_neg
    # Pair + Feature + Next-item + Future-item matmuls: 2 * Q * N_neg * D fwd -> x3 with bwd
    sm_pairs = 2.0 * cfg.b_pair * n_neg_pair * cfg.d_emb
    sm_feat = 2.0 * (cfg.b_feat * (2 * n_feat_mult + 1)) * n_neg_feat * cfg.d_emb
    sm_next = 2.0 * (cfg.b_seq * max(L - 1, 1)) * n_neg_next * cfg.d_emb
    sm_fut = 2.0 * (cfg.b_seq * L) * n_neg_fut * cfg.d_emb
    flops_softmax = 3.0 * (sm_pairs + sm_feat + sm_next + sm_fut)

    total_flops = flops_f_prod + flops_feat + flops_user + flops_softmax

    # ---- 5. HBM Memory Traffic (Bytes per GPU step) ----
    n_params = _model_param_count(cfg)
    # Weights read in fwd + bwd + grad write + AdamW state (FP32 master + m + v + grad = 20 B/param)
    hbm_params = n_params * (3 * elem_b + 20)
    # Input features read for roots + K neighbors
    hbm_inputs = n_uniq * (1 + cfg.top_k) * d_in * elem_b
    # f_prod activations (Q/K/V, attention scores, FFN hidden) fwd+bwd
    if cfg.cls_only:
        f_act_per_root = (
            s_len * dg * 4  # input + K + V
            + cfg.n_graph_heads * s_len * 2  # CLS attention scores + probs
            + (dg + cfg.d_graph_ffn) * 4  # CLS FFN + head
        ) * elem_b
    else:
        f_act_per_root = (
            s_len * dg * 8  # seq, Q, K, V, out, residual
            + cfg.n_graph_heads * s_len * s_len * 2  # S x S attention matrix
            + s_len * cfg.d_graph_ffn * 2  # FFN
        ) * elem_b
    hbm_f_prod = (3.0 * n_grad_roots + 1.0 * n_nograd_roots) * f_act_per_root
    # Feature MLP + User tower activations
    hbm_feat_act = 3.0 * cfg.b_feat * n_feat_mult * (4 * df) * elem_b
    hbm_user_act = 3.0 * cfg.b_seq * cfg.n_user_layers * (
        L * du * 6 + cfg.n_user_heads * L * L * 2 + L * cfg.d_user_ffn * 2
    ) * elem_b
    # Softmax logits (chunked in FP32 -> read/write embeddings + chunked logits)
    hbm_softmax = 4.0 * 3.0 * (
        cfg.b_pair * n_neg_pair
        + cfg.b_feat * (2 * n_feat_mult + 1) * n_neg_feat
        + cfg.b_seq * max(L - 1, 1) * n_neg_next
        + cfg.b_seq * L * n_neg_fut
    ) * 0.25  # chunked softmax keeps logits largely in L2/SRAM; ~1 B/logit effective HBM spill

    total_hbm_bytes = float(hbm_params + hbm_inputs + hbm_f_prod + hbm_feat_act + hbm_user_act + hbm_softmax)

    # ---- 6. GPU SoL (ms/step) ----
    peak_tflops = gpu_hw.peak_tflops(cfg.dtype)
    t_gpu_compute_ms = (total_flops / (peak_tflops * 1e12)) * 1e3
    t_gpu_hbm_ms = (total_hbm_bytes / (gpu_hw.hbm_bw_tb_s * 1e12)) * 1e3
    ai = total_flops / max(total_hbm_bytes, 1.0)
    ridge = gpu_hw.ridge_point(cfg.dtype)
    gpu_regime = "COMPUTE_BOUND" if ai >= ridge else "MEMORY_BOUND"

    if cfg.world_size > 1 and gpu_hw.nvlink_bw_gb_s > 0:
        ring_factor = 2.0 * (cfg.world_size - 1) / cfg.world_size
        grad_bytes = n_params * elem_b
        t_ddp_allreduce_ms = (ring_factor * grad_bytes / (gpu_hw.nvlink_bw_gb_s * 1e9)) * 1e3 + 0.15
    else:
        t_ddp_allreduce_ms = 0.0
    t_gpu_sol_ms = max(t_gpu_compute_ms, t_gpu_hbm_ms) + t_ddp_allreduce_ms

    # ---- 7. Disaggregated Dataloader SoL (ms/step) ----
    # Expected random-walk record visits per seed:
    # Each walk step visits `physical_steps_per_hop` records; geometric length ~ 1/restart,
    # capped by walk budget B_walk, with deduplication across repeated visits (~0.35 unique factor).
    n_uniq_global = n_uniq * cfg.world_size
    walk_rec_per_seed = cfg.b_walk * cfg.physical_steps_per_hop * (0.28 + 0.09 * (1.0 - cfg.restart))
    # Feature fetches per step (deduplicated roots + unique neighbors)
    feat_reads_global = n_uniq_global * (1.0 + cfg.unique_nbr_ratio * cfg.top_k)

    sm = cfg.storage_mode.lower()
    if sm.startswith("v5"):
        # v5 split keeps graph topology RAM-resident; only feature misses hit NVMe!
        iops_per_step_global = feat_reads_global * cfg.p_miss_feat
        io_mode = "pread" if "pread" in sm else "mmap"
    else:
        # v4 fused puts topology + embeddings together -> both walk steps & features hit NVMe
        iops_per_step_global = n_uniq_global * walk_rec_per_seed + feat_reads_global * cfg.p_miss_feat
        io_mode = "mmap"

    agg_iops = cfg.n_feeders * feeder_hw.effective_iops(io_mode)
    t_nvme_ms = (iops_per_step_global / max(agg_iops, 1.0)) * 1e3

    # Feeder CPU: walk execution + batch packing
    total_walk_rec_global = n_uniq_global * walk_rec_per_seed
    t_fcpu_walk_ms = (total_walk_rec_global / (cfg.n_feeders * feeder_hw.v5_ram_walk_rec_per_s)) * 1e3

    # Wire payload per GPU step: unique node embeddings + CSR edges + metadata
    unique_nodes_per_gpu = n_uniq * (1.0 + cfg.unique_nbr_ratio * cfg.top_k)
    emb_bytes_per_gpu = unique_nodes_per_gpu * (d_in * cfg.wire_emb_bytes + 12)  # id + deg
    edge_bytes_per_gpu = n_uniq * cfg.top_k * 20  # src(8) + dst(8) + score(4)
    seq_bytes_per_gpu = cfg.b_seq * cfg.seq_len * 16 + cfg.b_pair * 24
    wire_bytes_per_gpu = float(emb_bytes_per_gpu + edge_bytes_per_gpu + seq_bytes_per_gpu)
    wire_bytes_global = wire_bytes_per_gpu * cfg.world_size

    t_fcpu_pack_ms = (wire_bytes_global / (cfg.n_feeders * feeder_hw.cpu_pack_gb_s * 1e9)) * 1e3
    t_fcpu_ms = t_fcpu_walk_ms + t_fcpu_pack_ms

    # NIC: limited by min(aggregate feeder egress, trainer ingress)
    agg_nic_gb_s = min(cfg.n_feeders * feeder_hw.nic_effective_gb_s, cfg.trainer_nic_gb_s)
    t_nic_ms = (wire_bytes_global / (agg_nic_gb_s * 1e9)) * 1e3

    # Trainer CPU decode & PCIe H2D (per GPU, parallel across GPUs)
    t_decode_ms = (wire_bytes_per_gpu / (cfg.decode_gb_s * 1e9)) * 1e3
    t_h2d_ms = (wire_bytes_per_gpu / (gpu_hw.pcie_h2d_gb_s * 1e9)) * 1e3

    dl_stages = {
        "FEEDER_NVME_IOPS": t_nvme_ms,
        "FEEDER_CPU_WALK_PACK": t_fcpu_ms,
        "NETWORK_NIC": t_nic_ms,
        "TRAINER_CPU_DECODE": t_decode_ms,
        "TRAINER_PCIE_H2D": t_h2d_ms,
    }
    t_dataloader_sol_ms = max(dl_stages.values())
    t_e2e_sol_ms = max(t_gpu_sol_ms, t_dataloader_sol_ms)
    max_steps_per_sec = 1000.0 / max(t_e2e_sol_ms, 1e-6)

    if t_gpu_sol_ms >= t_dataloader_sol_ms:
        binding = f"GPU_{gpu_regime}"
    else:
        binding = max(dl_stages.items(), key=lambda kv: kv[1])[0]

    return RooflineReport(
        gpu=gpu_hw.display_name,
        feeder=feeder_hw.display_name,
        dtype=cfg.dtype,
        mode=cfg.mode.upper(),
        cls_only=cfg.cls_only,
        n_uniq=n_uniq,
        world_size=cfg.world_size,
        n_feeders=cfg.n_feeders,
        flops_f_prod_g=flops_f_prod / 1e9,
        flops_feature_mlps_g=flops_feat / 1e9,
        flops_user_tower_g=flops_user / 1e9,
        flops_softmax_g=flops_softmax / 1e9,
        total_flops_g=total_flops / 1e9,
        total_hbm_bytes_gb=total_hbm_bytes / 1e9,
        arithmetic_intensity=ai,
        gpu_ridge_point=ridge,
        gpu_regime=gpu_regime,
        t_gpu_compute_ms=t_gpu_compute_ms,
        t_gpu_hbm_ms=t_gpu_hbm_ms,
        t_ddp_allreduce_ms=t_ddp_allreduce_ms,
        t_gpu_sol_ms=t_gpu_sol_ms,
        walk_rec_per_seed=walk_rec_per_seed,
        iops_per_step_global=iops_per_step_global,
        wire_mb_per_gpu_step=wire_bytes_per_gpu / 1e6,
        t_nvme_ms=t_nvme_ms,
        t_fcpu_ms=t_fcpu_ms,
        t_nic_ms=t_nic_ms,
        t_decode_ms=t_decode_ms,
        t_h2d_ms=t_h2d_ms,
        t_dataloader_sol_ms=t_dataloader_sol_ms,
        t_e2e_sol_ms=t_e2e_sol_ms,
        max_steps_per_sec=max_steps_per_sec,
        theoretical_bottleneck=binding,
    )


# ---------------------------------------------------------------------------
# 3. Non-Blocking 5-Timer Step Profiler (2-Step Deferred CUDA Event Ring)
# ---------------------------------------------------------------------------
@dataclass
class StepTimingRecord:
    step: int
    warmup: bool
    t_data_wait_ms: float
    t_decode_ms: float
    t_h2d_ms: float
    t_gpu_cuda_event_ms: float
    t_step_ms: float
    n_uniq: int
    step_flops_g: float
    achieved_tflops: float
    e2e_tflops: float
    gpu_mfu_pct: float
    e2e_mfu_pct: float
    gpu_sol_eff_pct: float
    e2e_sol_eff_pct: float
    gpu_busy_pct: float
    loss_total: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _PendingSlot:
    step: int
    warmup: bool
    t_data_wait_ms: float
    t_decode_ms: float
    t_h2d_cpu_ms: float
    t_gpu_cpu_ms: float
    t_step_ms: float
    n_uniq: int
    step_flops_g: float
    loss_total: float | None
    h2d_start: torch.cuda.Event | None = None
    h2d_end: torch.cuda.Event | None = None
    gpu_start: torch.cuda.Event | None = None
    gpu_end: torch.cuda.Event | None = None


class RooflineProfiler:
    """Non-blocking 5-timer profiler with a 2-step deferred `torch.cuda.Event` ring buffer.

    Zero `torch.cuda.synchronize()` calls occur on the active training step: CUDA events for
    step `k` are harvested when step `k + defer_steps` reuses ring slot `k % ring_size`
    (after `evt.synchronize()` on the already-completed older event), and any final in-flight
    slots are drained on `.flush()`.
    """

    def __init__(
        self,
        roofline: RooflineReport,
        gpu_preset: GPUHardwarePreset,
        *,
        warmup_steps: int = 2,
        defer_steps: int = 2,
        use_cuda: bool | None = None,
        jsonl_path: str | Path | None = None,
    ) -> None:
        self.roofline = roofline
        self.gpu_preset = gpu_preset
        self.warmup_steps = int(warmup_steps)
        self.defer_steps = max(1, int(defer_steps))
        self.ring_size = self.defer_steps + 1
        self.use_cuda = torch.cuda.is_available() if use_cuda is None else bool(use_cuda)
        self.peak_tflops = gpu_preset.peak_tflops(roofline.dtype)
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self._jsonl_file = None
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._jsonl_file = self.jsonl_path.open("w", encoding="utf-8")

        # Pre-allocate CUDA event ring buffer
        self._ring: list[_PendingSlot | None] = [None] * self.ring_size
        self._events: list[tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = []
        if self.use_cuda:
            for _ in range(self.ring_size):
                self._events.append(
                    (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                )

        # Active step scratch state
        self._step_idx = 0
        self._t_step0 = 0.0
        self._t_data_wait_ms = 0.0
        self._t_decode_ms = 0.0
        self._t_h2d_cpu_ms = 0.0
        self._t_gpu_cpu_ms = 0.0
        self._active_slot_idx = 0
        self.records: list[StepTimingRecord] = []

    def begin_step(self, step: int) -> None:
        self._step_idx = step
        self._active_slot_idx = step % self.ring_size
        # Harvest completed older slot (from step - ring_size) before reusing its CUDA events
        if self._ring[self._active_slot_idx] is not None:
            self._harvest_slot(self._active_slot_idx)
        self._t_step0 = time.perf_counter()
        self._t_data_wait_ms = 0.0
        self._t_decode_ms = 0.0
        self._t_h2d_cpu_ms = 0.0
        self._t_gpu_cpu_ms = 0.0

    def record_data_wait(self, dt_ms: float) -> None:
        self._t_data_wait_ms = float(dt_ms)

    def record_decode(self, dt_ms: float) -> None:
        self._t_decode_ms = float(dt_ms)

    def begin_h2d(self) -> float:
        if self.use_cuda:
            self._events[self._active_slot_idx][0].record()
        return time.perf_counter()

    def end_h2d(self, t0: float) -> None:
        if self.use_cuda:
            self._events[self._active_slot_idx][1].record()
        self._t_h2d_cpu_ms = (time.perf_counter() - t0) * 1e3

    def begin_gpu(self) -> float:
        if self.use_cuda:
            self._events[self._active_slot_idx][2].record()
        return time.perf_counter()

    def end_gpu(self, t0: float) -> None:
        if self.use_cuda:
            self._events[self._active_slot_idx][3].record()
        self._t_gpu_cpu_ms = (time.perf_counter() - t0) * 1e3

    def end_step(
        self,
        *,
        n_uniq: int | None = None,
        step_flops_g: float | None = None,
        loss_total: float | None = None,
    ) -> None:
        t_step_ms = (time.perf_counter() - self._t_step0) * 1e3
        evts = self._events[self._active_slot_idx] if self.use_cuda else (None, None, None, None)
        self._ring[self._active_slot_idx] = _PendingSlot(
            step=self._step_idx,
            warmup=self._step_idx < self.warmup_steps,
            t_data_wait_ms=self._t_data_wait_ms,
            t_decode_ms=self._t_decode_ms,
            t_h2d_cpu_ms=self._t_h2d_cpu_ms,
            t_gpu_cpu_ms=self._t_gpu_cpu_ms,
            t_step_ms=t_step_ms,
            n_uniq=int(n_uniq if n_uniq is not None else self.roofline.n_uniq),
            step_flops_g=float(step_flops_g if step_flops_g is not None else self.roofline.total_flops_g),
            loss_total=loss_total,
            h2d_start=evts[0],
            h2d_end=evts[1],
            gpu_start=evts[2],
            gpu_end=evts[3],
        )

    def _harvest_slot(self, slot_idx: int) -> None:
        slot = self._ring[slot_idx]
        if slot is None:
            return
        self._ring[slot_idx] = None
        if self.use_cuda and slot.gpu_end is not None and slot.gpu_start is not None:
            slot.gpu_end.synchronize()
            t_gpu_ms = max(float(slot.gpu_start.elapsed_time(slot.gpu_end)), 1e-4)
            t_h2d_ms = (
                max(float(slot.h2d_start.elapsed_time(slot.h2d_end)), 0.0)
                if slot.h2d_start is not None and slot.h2d_end is not None
                else slot.t_h2d_cpu_ms
            )
        else:
            t_gpu_ms = max(slot.t_gpu_cpu_ms, 1e-4)
            t_h2d_ms = slot.t_h2d_cpu_ms

        # Guard against async CPU step wall time looking slightly smaller than queued GPU kernel time
        t_step_eff = max(slot.t_step_ms, t_gpu_ms) if slot.t_step_ms > 0 else t_gpu_ms
        # Scale step FLOPs proportionally if actual n_uniq differs slightly from nominal
        flops_g = slot.step_flops_g
        flops_ratio = flops_g / max(self.roofline.total_flops_g, 1e-6)
        step_gpu_sol_ms = self.roofline.t_gpu_sol_ms * flops_ratio
        step_e2e_sol_ms = max(step_gpu_sol_ms, self.roofline.t_dataloader_sol_ms)
        achieved_tflops = (flops_g / 1e3) / (t_gpu_ms / 1e3)
        e2e_tflops = (flops_g / 1e3) / (t_step_eff / 1e3)
        gpu_mfu_pct = 100.0 * achieved_tflops / max(self.peak_tflops, 1e-6)
        e2e_mfu_pct = 100.0 * e2e_tflops / max(self.peak_tflops, 1e-6)
        gpu_sol_eff_pct = min(100.0, 100.0 * step_gpu_sol_ms / t_gpu_ms)
        e2e_sol_eff_pct = min(100.0, 100.0 * step_e2e_sol_ms / t_step_eff)
        gpu_busy_pct = min(100.0, 100.0 * t_gpu_ms / t_step_eff)

        rec = StepTimingRecord(
            step=slot.step,
            warmup=slot.warmup,
            t_data_wait_ms=slot.t_data_wait_ms,
            t_decode_ms=slot.t_decode_ms,
            t_h2d_ms=t_h2d_ms,
            t_gpu_cuda_event_ms=t_gpu_ms,
            t_step_ms=slot.t_step_ms,
            n_uniq=slot.n_uniq,
            step_flops_g=flops_g,
            achieved_tflops=achieved_tflops,
            e2e_tflops=e2e_tflops,
            gpu_mfu_pct=gpu_mfu_pct,
            e2e_mfu_pct=e2e_mfu_pct,
            gpu_sol_eff_pct=gpu_sol_eff_pct,
            e2e_sol_eff_pct=e2e_sol_eff_pct,
            gpu_busy_pct=gpu_busy_pct,
            loss_total=slot.loss_total,
        )
        self.records.append(rec)
        if self._jsonl_file is not None:
            self._jsonl_file.write(json.dumps(rec.to_dict()) + "\n")
            self._jsonl_file.flush()

    def flush(self) -> list[StepTimingRecord]:
        """Drain remaining deferred slots in chronological step order."""
        pending = [(slot.step, idx) for idx, slot in enumerate(self._ring) if slot is not None]
        for _, idx in sorted(pending):
            self._harvest_slot(idx)
        self.records.sort(key=lambda r: r.step)
        if self._jsonl_file is not None:
            self._jsonl_file.close()
            self._jsonl_file = None
        return self.records

    def summarize(self) -> dict[str, Any]:
        """Compute steady-state summary metrics and diagnose the empirical binding bottleneck."""
        self.flush()
        measured = [r for r in self.records if not r.warmup] or list(self.records)
        if not measured:
            raise ValueError("No steps were recorded by RooflineProfiler")

        def _med(fn) -> float:
            return float(statistics.median(fn(r) for r in measured))

        def _mean(fn) -> float:
            return float(statistics.mean(fn(r) for r in measured))

        t_wait = _med(lambda r: r.t_data_wait_ms)
        t_dec = _med(lambda r: r.t_decode_ms)
        t_h2d = _med(lambda r: r.t_h2d_ms)
        t_gpu = _med(lambda r: r.t_gpu_cuda_event_ms)
        t_step = _med(lambda r: r.t_step_ms)
        t_step_eff = max(t_step, t_gpu)

        achieved_tflops = _mean(lambda r: r.achieved_tflops)
        e2e_tflops = _mean(lambda r: r.e2e_tflops)
        gpu_mfu = 100.0 * achieved_tflops / max(self.peak_tflops, 1e-6)
        e2e_mfu = 100.0 * e2e_tflops / max(self.peak_tflops, 1e-6)
        gpu_sol_eff = _mean(lambda r: r.gpu_sol_eff_pct)
        e2e_sol_eff = _mean(lambda r: r.e2e_sol_eff_pct)
        gpu_busy = min(100.0, 100.0 * t_gpu / max(t_step_eff, 1e-4))

        # Diagnose empirical binding bottleneck
        if t_wait > 0.35 * t_step_eff and t_wait >= max(t_dec, t_h2d):
            bottleneck = "DATA_WAIT_BOUND (Feeder/NVMe/NIC)"
        elif t_dec > 0.30 * t_step_eff and t_dec >= t_h2d:
            bottleneck = "CPU_DECODE_BOUND (Host Collation)"
        elif t_h2d > 0.25 * t_step_eff:
            bottleneck = "H2D_PCIE_BOUND"
        elif gpu_busy < 75.0:
            bottleneck = "CPU_LAUNCH_OR_PIPELINE_BUBBLE"
        elif gpu_sol_eff < 35.0:
            bottleneck = f"GPU_KERNEL_EFFICIENCY_GAP ({self.roofline.gpu_regime})"
        else:
            bottleneck = f"GPU_{self.roofline.gpu_regime}"

        return {
            "measured_steps": len(measured),
            "warmup_steps": len(self.records) - len(measured),
            "median_ms": {
                "t_data_wait_ms": t_wait,
                "t_decode_ms": t_dec,
                "t_h2d_ms": t_h2d,
                "t_gpu_cuda_event_ms": t_gpu,
                "t_step_ms": t_step,
            },
            "throughput": {
                "steps_per_sec": 1000.0 / max(t_step_eff, 1e-4),
                "achieved_tflops": achieved_tflops,
                "e2e_tflops": e2e_tflops,
            },
            "efficiency_pct": {
                "gpu_mfu_pct": gpu_mfu,
                "e2e_mfu_pct": e2e_mfu,
                "gpu_sol_efficiency_pct": gpu_sol_eff,
                "e2e_sol_efficiency_pct": e2e_sol_eff,
                "gpu_busy_pct": gpu_busy,
            },
            "empirical_bottleneck": bottleneck,
            "theoretical_roofline": self.roofline.to_dict(),
        }

    def format_summary_table(self) -> str:
        s = self.summarize()
        m = s["median_ms"]
        e = s["efficiency_pct"]
        th = s["throughput"]
        rf = self.roofline
        lines = [
            "=== OmniSage 5-Timer Roofline vs. Actual Summary ===",
            f"  Measured Steps: {s['measured_steps']} (warmup={s['warmup_steps']}) | "
            f"GPU: {rf.gpu} | Mode {rf.mode} (cls_only={rf.cls_only}, {rf.dtype})",
            "  ------------------------------------------------------------------",
            f"  Timer                 | Actual (med ms) | Theoretical SoL (ms)",
            f"  ----------------------+-----------------+---------------------",
            f"  T_data_wait           | {m['t_data_wait_ms']:15.3f} | {max(rf.t_nvme_ms, rf.t_fcpu_ms, rf.t_nic_ms):19.3f}",
            f"  T_decode              | {m['t_decode_ms']:15.3f} | {rf.t_decode_ms:19.3f}",
            f"  T_h2d                 | {m['t_h2d_ms']:15.3f} | {rf.t_h2d_ms:19.3f}",
            f"  T_gpu (CUDA event)    | {m['t_gpu_cuda_event_ms']:15.3f} | {rf.t_gpu_sol_ms:19.3f}",
            f"  T_step (E2E wall)     | {m['t_step_ms']:15.3f} | {rf.t_e2e_sol_ms:19.3f}",
            "  ------------------------------------------------------------------",
            f"  Throughput:           {th['steps_per_sec']:7.2f} steps/s  (SoL ceiling: {rf.max_steps_per_sec:.2f} steps/s)",
            f"  Achieved Compute:     {th['achieved_tflops']:7.2f} TFLOPS GPU  |  {th['e2e_tflops']:7.2f} TFLOPS E2E",
            f"  GPU MFU:              {e['gpu_mfu_pct']:6.2f}%  |  E2E MFU:        {e['e2e_mfu_pct']:6.2f}%",
            f"  GPU SoL Efficiency:   {e['gpu_sol_efficiency_pct']:6.2f}%  |  E2E SoL Eff:    {e['e2e_sol_efficiency_pct']:6.2f}%",
            f"  GPU Busy:             {e['gpu_busy_pct']:6.2f}%",
            f"  Binding Bottleneck:   {s['empirical_bottleneck']}  (Theoretical: {rf.theoretical_bottleneck})",
        ]
        return "\n".join(lines)
