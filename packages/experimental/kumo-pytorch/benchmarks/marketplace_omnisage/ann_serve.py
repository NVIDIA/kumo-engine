# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone OmniSage Decoupled Query-Tower + `cuVS` / FAISS / PyTorch ANN Serving Benchmark.

Zero dependency on `kumo` or `DiskGraph` online:
  - Loads standalone `UserQueryTower` (`T`) & `ContentQueryTower` (`g_img`/`g_txt`).
  - Uses an `mmap`'d flat `(N, 256) fp16` product vector store (`offset = row_idx * 512 B`) for
    both `<1 ms` user history gathering AND Stage-2 exact top-1,000 cosine reranking.
  - Primary ANN backend: NVIDIA `cuVS` (`cuvs.neighbors.ivf_pq` / `cuvs.neighbors.cagra`) with
    GPU bitset pre-filtering when installed.
  - Fallbacks: `faiss` (`IVF-PQ` / `FlatIP`), pure-PyTorch GPU `TorchIVFIndex`, and exact PyTorch
    GPU cosine oracle (`ExactTorchIndex`) so Exact vs. ANN recall retention is ALWAYS measured.
  - Evaluates:
      1. Exact vs. ANN Recall@10 / 50 / 100 (Stage-1 raw + Stage-2 `mmap` fp16 rerank)
      2. Discovery Recall@50 (excluding items already in user history)
      3. Cold-Start Product Recall@10 / 50 (mid-day upsert via `g(content)`)
      4. 64-bit Market-Eligibility Bitmask Filtering (0% leakage verification)
      5. p50 / p95 / p99 End-to-End Serving Latency breakdown
      6. Live English CLIP search queries via `/mnt/localssd/marketplace-gen/encoder_bank.npz`
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from .model import (
    ContentQueryTower,
    UserQueryTower,
    load_content_query_tower,
    load_user_query_tower,
)

DEFAULT_ENCODER_BANK = "/mnt/localssd/marketplace-gen/encoder_bank.npz"
DEFAULT_HF_CACHE = "/mnt/localssd/marketplace-gen/.hf_cache"

DEFAULT_LIVE_QUERIES = [
    ("wireless noise cancelling over ear headphones", ("audio", "headphones_acc")),
    ("mirrorless camera telephoto lens", ("cameras", "camera_lenses")),
    ("hyaluronic acid facial skincare serum", ("skincare", "serums_toners")),
    ("ergonomic wireless mechanical keyboard", ("computers", "desk_peripherals")),
    ("waterproof running shoes sneakers", ("footwear", "shoe_care")),
    ("stainless steel nonstick frying pan cookware", ("kitchen", "cookware_acc")),
]


# ---------------------------------------------------------------------------
# Backend Detection
# ---------------------------------------------------------------------------
def detect_available_backends() -> dict[str, Any]:
    """Inspect installed ANN backends (`cuvs`, `faiss`, `torch_ivf`, `exact_torch`)."""
    info: dict[str, Any] = {
        "cuvs": False,
        "cuvs_version": None,
        "faiss": False,
        "faiss_version": None,
        "faiss_gpus": 0,
        "torch_ivf": True,
        "exact_torch": True,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    try:
        import cuvs  # type: ignore

        info["cuvs"] = True
        info["cuvs_version"] = getattr(cuvs, "__version__", "installed")
    except Exception:
        pass
    try:
        import faiss  # type: ignore

        info["faiss"] = True
        info["faiss_version"] = getattr(faiss, "__version__", "installed")
        try:
            info["faiss_gpus"] = int(faiss.get_num_gpus())
        except Exception:
            info["faiss_gpus"] = 0
    except Exception:
        pass
    return info


# ---------------------------------------------------------------------------
# Flat `mmap` (N, 256) fp16 Product Vector Store (512 B/SKU) + Mid-Day Upsert
# ---------------------------------------------------------------------------
class MMapFP16VectorStore:
    """Memory-mapped flat `(N, D) float16` embedding store (`offset = idx * D * 2` bytes).

    Provides `<1 ms` random history gathering for `UserQueryTower` (`T`), Stage-2 exact cosine
    reranking of top-1,000 ANN candidates, and an in-memory mid-day cold-start upsert overlay.
    """

    def __init__(self, path: str | Path, num_items: int, dim: int = 256) -> None:
        self.path = Path(path)
        self.num_items = int(num_items)
        self.dim = int(dim)
        self.bytes_per_item = self.dim * 2
        self._mmap = np.memmap(self.path, dtype=np.float16, mode="r", shape=(self.num_items, self.dim))
        # Mid-day cold-start upsert overlay (item_indices -> normalized fp32 vectors)
        self._delta_ids = np.empty(0, dtype=np.int64)
        self._delta_vecs = np.empty((0, self.dim), dtype=np.float32)
        self._delta_masks = np.empty(0, dtype=np.uint64)

    @classmethod
    def write(cls, path: str | Path, embeddings: np.ndarray) -> MMapFP16VectorStore:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(embeddings, dtype=np.float32)
        norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
        arr_fp16 = np.ascontiguousarray((arr / norms).astype(np.float16))
        mm = np.memmap(p, dtype=np.float16, mode="w+", shape=arr_fp16.shape)
        mm[:] = arr_fp16
        mm.flush()
        del mm
        return cls(p, num_items=arr_fp16.shape[0], dim=arr_fp16.shape[1])

    def upsert_cold_start(
        self,
        item_indices: np.ndarray,
        embeddings: np.ndarray,
        market_masks: np.ndarray | None = None,
    ) -> None:
        """Append mid-day cold-start embeddings (from `g(content)`) into the live delta buffer."""
        ids = np.asarray(item_indices, dtype=np.int64)
        vecs = np.asarray(embeddings, dtype=np.float32)
        vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
        masks = (
            np.asarray(market_masks, dtype=np.uint64)
            if market_masks is not None
            else np.full(len(ids), np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        )
        if len(self._delta_ids) == 0:
            self._delta_ids = ids.copy()
            self._delta_vecs = vecs.copy()
            self._delta_masks = masks.copy()
        else:
            self._delta_ids = np.concatenate([self._delta_ids, ids])
            self._delta_vecs = np.concatenate([self._delta_vecs, vecs], axis=0)
            self._delta_masks = np.concatenate([self._delta_masks, masks])

    def gather_history(self, history_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Gather `(B, L, D)` fp16 history embeddings directly from `mmap` (`<1 ms`)."""
        idx = np.asarray(history_indices, dtype=np.int64)
        valid = (idx >= 0) & (idx < self.num_items)
        safe = np.where(valid, idx, 0)
        gathered = np.array(self._mmap[safe], dtype=np.float32)
        gathered[~valid] = 0.0
        return gathered, valid

    def rerank_exact(
        self,
        queries: np.ndarray,
        candidate_indices: np.ndarray,
        top_k: int,
        *,
        required_masks: np.ndarray | None = None,
        item_masks: np.ndarray | None = None,
        merge_cold_start: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stage-2 exact FP32 cosine rerank from `mmap` fp16 + optional mid-day cold-start merge."""
        q = np.asarray(queries, dtype=np.float32)
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
        cand = np.asarray(candidate_indices, dtype=np.int64)
        bsz, r_cand = cand.shape
        out_ids = np.full((bsz, top_k), -1, dtype=np.int64)
        out_scores = np.full((bsz, top_k), -np.inf, dtype=np.float32)

        valid_cand = (cand >= 0) & (cand < self.num_items)
        safe_cand = np.where(valid_cand, cand, 0)
        # Direct mmap gather of (B, R, D) fp16 -> cast fp32 for exact cosine
        cand_vecs = np.array(self._mmap[safe_cand], dtype=np.float32)
        scores = np.einsum("bd,brd->br", q, cand_vecs)
        scores = np.where(valid_cand, scores, -np.inf)

        if required_masks is not None and item_masks is not None:
            cand_m = item_masks[safe_cand]
            eligible = (cand_m & required_masks[:, None]) == required_masks[:, None]
            scores = np.where(eligible, scores, -np.inf)

        # Merge mid-day cold-start upsert buffer if populated
        if merge_cold_start and len(self._delta_ids) > 0:
            delta_scores = q @ self._delta_vecs.T  # (B, M_cold)
            if required_masks is not None:
                d_elig = (self._delta_masks[None, :] & required_masks[:, None]) == required_masks[:, None]
                delta_scores = np.where(d_elig, delta_scores, -np.inf)
            # Take top-min(top_k, M_cold) from delta and merge with main candidates
            k_d = min(top_k, len(self._delta_ids))
            if k_d < len(self._delta_ids):
                d_part = np.argpartition(-delta_scores, k_d - 1, axis=1)[:, :k_d]
                d_sc = np.take_along_axis(delta_scores, d_part, axis=1)
                d_id = self._delta_ids[d_part]
            else:
                d_sc = delta_scores
                d_id = np.broadcast_to(self._delta_ids[None, :], (bsz, len(self._delta_ids)))
            all_ids = np.concatenate([cand, d_id], axis=1)
            all_sc = np.concatenate([scores, d_sc], axis=1)
        else:
            all_ids = cand
            all_sc = scores

        k_eff = min(top_k, all_ids.shape[1])
        if k_eff < all_ids.shape[1]:
            part = np.argpartition(-all_sc, k_eff - 1, axis=1)[:, :k_eff]
            part_sc = np.take_along_axis(all_sc, part, axis=1)
            part_id = np.take_along_axis(all_ids, part, axis=1)
        else:
            part_sc = all_sc
            part_id = all_ids

        ord_idx = np.argsort(-part_sc, axis=1)
        out_scores[:, :k_eff] = np.take_along_axis(part_sc, ord_idx, axis=1)
        out_ids[:, :k_eff] = np.take_along_axis(part_id, ord_idx, axis=1)
        out_ids = np.where(np.isfinite(out_scores), out_ids, -1)
        return out_ids, out_scores


# ---------------------------------------------------------------------------
# ANN Backends: ExactTorch, cuVS (IVF-PQ / CAGRA), FAISS, TorchIVF
# ---------------------------------------------------------------------------
class BaseANNIndex:
    backend_name: str = "base"

    def build(
        self,
        embeddings: np.ndarray,
        market_masks: np.ndarray | None = None,
    ) -> float:
        raise NotImplementedError

    def search(
        self,
        queries: np.ndarray,
        top_k: int,
        *,
        required_masks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class ExactTorchIndex(BaseANNIndex):
    """Exact GPU (or CPU) cosine similarity oracle with exact 64-bit market bitmask filtering."""

    backend_name = "exact_torch"

    def __init__(self, device: str | torch.device | None = None, chunk_size: int = 131072) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.chunk_size = int(chunk_size)
        self._db: torch.Tensor | None = None
        self._masks_np: np.ndarray | None = None

    def build(self, embeddings: np.ndarray, market_masks: np.ndarray | None = None) -> float:
        t0 = time.perf_counter()
        arr = np.asarray(embeddings, dtype=np.float32)
        arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._db = torch.from_numpy(arr).to(device=self.device, dtype=dtype)
        self._masks_np = (
            np.asarray(market_masks, dtype=np.uint64)
            if market_masks is not None
            else np.full(arr.shape[0], np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3

    @torch.no_grad()
    def search(
        self,
        queries: np.ndarray,
        top_k: int,
        *,
        required_masks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._db is not None and self._masks_np is not None
        q_np = np.asarray(queries, dtype=np.float32)
        q_np = q_np / np.maximum(np.linalg.norm(q_np, axis=1, keepdims=True), 1e-8)
        q = torch.from_numpy(q_np).to(device=self.device, dtype=self._db.dtype)
        n = self._db.shape[0]
        k = min(top_k, n)

        best_scores = torch.full((q.shape[0], k), -float("inf"), device=self.device, dtype=torch.float32)
        best_ids = torch.full((q.shape[0], k), -1, device=self.device, dtype=torch.long)

        for start in range(0, n, self.chunk_size):
            end = min(start + self.chunk_size, n)
            sims = (q @ self._db[start:end].T).float()
            if required_masks is not None:
                chunk_m = self._masks_np[start:end]
                elig = (chunk_m[None, :] & required_masks[:, None]) == required_masks[:, None]
                sims.masked_fill_(~torch.from_numpy(elig).to(self.device), -float("inf"))
            ck = min(k, end - start)
            c_sc, c_idx = torch.topk(sims, ck, dim=1)
            c_idx = c_idx + start
            merged_sc = torch.cat([best_scores, c_sc], dim=1)
            merged_id = torch.cat([best_ids, c_idx], dim=1)
            top_sc, top_pos = torch.topk(merged_sc, k, dim=1)
            best_scores = top_sc
            best_ids = torch.gather(merged_id, 1, top_pos)

        best_ids = torch.where(torch.isfinite(best_scores), best_ids, torch.full_like(best_ids, -1))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return best_ids.cpu().numpy(), best_scores.cpu().numpy()


class CuVSIndex(BaseANNIndex):
    """Primary NVIDIA `cuVS` GPU ANN backend (`ivf_pq` or `cagra`) with GPU bitset pre-filtering."""

    def __init__(
        self,
        algo: str = "ivf_pq",
        *,
        n_lists: int = 1024,
        n_probes: int = 48,
        pq_dim: int = 64,
        pq_bits: int = 8,
    ) -> None:
        self.algo = algo.lower()
        self.backend_name = f"cuvs_{self.algo}"
        self.n_lists = int(n_lists)
        self.n_probes = int(n_probes)
        self.pq_dim = int(pq_dim)
        self.pq_bits = int(pq_bits)
        self._index = None
        self._masks_np: np.ndarray | None = None
        self._n_items = 0

    def build(self, embeddings: np.ndarray, market_masks: np.ndarray | None = None) -> float:
        import cupy as cp  # type: ignore
        from cuvs.neighbors import cagra, ivf_pq  # type: ignore

        t0 = time.perf_counter()
        arr = np.asarray(embeddings, dtype=np.float32)
        arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
        self._n_items = arr.shape[0]
        self._masks_np = (
            np.asarray(market_masks, dtype=np.uint64)
            if market_masks is not None
            else np.full(self._n_items, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        )
        db_gpu = cp.asarray(arr, dtype=cp.float32)
        if self.algo == "cagra":
            params = cagra.IndexParams(metric="inner_product")
            self._index = cagra.build(params, db_gpu)
        else:
            n_lists = min(self.n_lists, max(16, self._n_items // 32))
            params = ivf_pq.IndexParams(
                n_lists=n_lists,
                metric="inner_product",
                pq_dim=min(self.pq_dim, arr.shape[1]),
                pq_bits=self.pq_bits,
            )
            self._index = ivf_pq.build(params, db_gpu)
        cp.cuda.Stream.null.synchronize()
        return (time.perf_counter() - t0) * 1e3

    def search(
        self,
        queries: np.ndarray,
        top_k: int,
        *,
        required_masks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        import cupy as cp  # type: ignore
        from cuvs.neighbors import cagra, ivf_pq  # type: ignore

        assert self._index is not None and self._masks_np is not None
        q_np = np.asarray(queries, dtype=np.float32)
        q_np = q_np / np.maximum(np.linalg.norm(q_np, axis=1, keepdims=True), 1e-8)
        q_gpu = cp.asarray(q_np, dtype=cp.float32)

        # If all queries share one market bitmask and cuvs bitset filter is available, use native GPU bitset pre-filtering!
        native_filter = None
        if required_masks is not None and np.all(required_masks == required_masks[0]):
            try:
                from cuvs.common import Bitset  # type: ignore
                from cuvs.neighbors.filters import from_bitset  # type: ignore

                elig = ((self._masks_np & required_masks[0]) == required_masks[0]).astype(np.bool_)
                packed = np.packbits(elig, bitorder="little")
                pad = (-len(packed)) % 4
                if pad:
                    packed = np.concatenate([packed, np.zeros(pad, dtype=np.uint8)])
                u32 = cp.asarray(packed.view(np.uint32))
                native_filter = from_bitset(Bitset(u32, self._n_items))
            except Exception:
                native_filter = None

        k_search = min(self._n_items, top_k if (required_masks is None or native_filter is not None) else top_k * 4)
        if self.algo == "cagra":
            sp = cagra.SearchParams(itopk_size=max(64, k_search * 2))
            if native_filter is not None:
                dists, inds = cagra.search(sp, self._index, q_gpu, k_search, filter=native_filter)
            else:
                dists, inds = cagra.search(sp, self._index, q_gpu, k_search)
        else:
            sp = ivf_pq.SearchParams(n_probes=self.n_probes)
            if native_filter is not None:
                dists, inds = ivf_pq.search(sp, self._index, q_gpu, k_search, filter=native_filter)
            else:
                dists, inds = ivf_pq.search(sp, self._index, q_gpu, k_search)

        cp.cuda.Stream.null.synchronize()
        ids_np = cp.asnumpy(inds).astype(np.int64)
        sc_np = cp.asnumpy(dists).astype(np.float32)
        if required_masks is not None and native_filter is None:
            return _post_filter_bitmask(ids_np, sc_np, self._masks_np, required_masks, top_k)
        return ids_np[:, :top_k], sc_np[:, :top_k]


class FaissIndex(BaseANNIndex):
    """FAISS `IVF-PQ` (or `FlatIP`) ANN backend with GPU acceleration when available."""

    def __init__(
        self,
        *,
        n_lists: int = 256,
        n_probes: int = 32,
        pq_m: int = 64,
        pq_bits: int = 8,
        use_ivf_pq: bool = True,
    ) -> None:
        self.n_lists = int(n_lists)
        self.n_probes = int(n_probes)
        self.pq_m = int(pq_m)
        self.pq_bits = int(pq_bits)
        self.use_ivf_pq = bool(use_ivf_pq)
        self.backend_name = "faiss_ivf_pq" if use_ivf_pq else "faiss_flat"
        self._index = None
        self._masks_np: np.ndarray | None = None
        self._n_items = 0

    def build(self, embeddings: np.ndarray, market_masks: np.ndarray | None = None) -> float:
        import faiss  # type: ignore

        t0 = time.perf_counter()
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
        self._n_items, d = arr.shape
        self._masks_np = (
            np.asarray(market_masks, dtype=np.uint64)
            if market_masks is not None
            else np.full(self._n_items, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        )

        if self.use_ivf_pq and self._n_items >= 4096:
            n_lists = min(self.n_lists, max(16, self._n_items // 64))
            quantizer = faiss.IndexFlatIP(d)
            m = self.pq_m
            while d % m != 0 and m > 1:
                m //= 2
            idx = faiss.IndexIVFPQ(quantizer, d, n_lists, m, self.pq_bits, faiss.METRIC_INNER_PRODUCT)
            idx.train(arr)
            idx.add(arr)
            idx.nprobe = min(self.n_probes, n_lists)
        else:
            idx = faiss.IndexFlatIP(d)
            idx.add(arr)

        if hasattr(faiss, "get_num_gpus") and faiss.get_num_gpus() > 0:
            try:
                res = faiss.StandardGpuResources()
                idx = faiss.index_cpu_to_gpu(res, 0, idx)
                self._gpu_res = res
            except Exception:
                pass
        self._index = idx
        return (time.perf_counter() - t0) * 1e3

    def search(
        self,
        queries: np.ndarray,
        top_k: int,
        *,
        required_masks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._index is not None and self._masks_np is not None
        q = np.ascontiguousarray(queries, dtype=np.float32)
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
        k_search = min(self._n_items, top_k if required_masks is None else top_k * 4)
        sc, ids = self._index.search(q, k_search)
        ids = ids.astype(np.int64)
        sc = sc.astype(np.float32)
        if required_masks is not None:
            return _post_filter_bitmask(ids, sc, self._masks_np, required_masks, top_k)
        return ids[:, :top_k], sc[:, :top_k]


class TorchIVFIndex(BaseANNIndex):
    """Pure-PyTorch GPU-accelerated IVF coarse-quantizer ANN backend (with 64-bit bitmask pre-filter).

    Ensures a real approximate ANN (coarse centroid routing + inverted list probing) vs. Exact
    oracle recall & latency comparison works on any PyTorch CUDA host even if `cuvs`/`faiss` are
    not installed yet.
    """

    backend_name = "torch_ivf_gpu"

    def __init__(
        self,
        *,
        n_lists: int = 256,
        n_probes: int = 24,
        kmeans_iters: int = 12,
        device: str | torch.device | None = None,
        seed: int = 2026,
    ) -> None:
        self.n_lists = int(n_lists)
        self.n_probes = int(n_probes)
        self.kmeans_iters = int(kmeans_iters)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seed = int(seed)
        self._centroids: torch.Tensor | None = None
        self._db_sorted: torch.Tensor | None = None
        self._orig_ids: torch.Tensor | None = None
        self._list_starts: np.ndarray | None = None
        self._list_ends: np.ndarray | None = None
        self._masks_sorted_np: np.ndarray | None = None

    @torch.no_grad()
    def build(self, embeddings: np.ndarray, market_masks: np.ndarray | None = None) -> float:
        t0 = time.perf_counter()
        arr = np.asarray(embeddings, dtype=np.float32)
        arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
        n, d = arr.shape
        n_lists = min(self.n_lists, max(8, n // 64))
        rng = np.random.default_rng(self.seed)

        # Sample up to 65,536 vectors for fast GPU spherical k-means
        sample_n = min(n, 65536)
        sample_idx = rng.choice(n, size=sample_n, replace=False) if sample_n < n else np.arange(n)
        x_train = torch.from_numpy(arr[sample_idx]).to(self.device)
        init_idx = torch.from_numpy(rng.choice(sample_n, size=n_lists, replace=False)).to(self.device)
        centroids = x_train[init_idx].clone()

        for _ in range(self.kmeans_iters):
            assign = (x_train @ centroids.T).argmax(dim=1)
            new_c = torch.zeros_like(centroids)
            new_c.index_add_(0, assign, x_train)
            counts = torch.bincount(assign, minlength=n_lists).unsqueeze(1).clamp_min(1)
            empty = counts.squeeze(1) == 0
            new_c = F.normalize(new_c / counts, dim=1)
            if empty.any():
                new_c[empty] = centroids[empty]
            centroids = new_c

        # Assign all N items to nearest centroid in chunks
        all_assign = np.empty(n, dtype=np.int64)
        chunk = 65536
        for st in range(0, n, chunk):
            en = min(st + chunk, n)
            xb = torch.from_numpy(arr[st:en]).to(self.device)
            all_assign[st:en] = (xb @ centroids.T).argmax(dim=1).cpu().numpy()

        order = np.argsort(all_assign, kind="stable")
        counts_np = np.bincount(all_assign, minlength=n_lists)
        starts = np.zeros(n_lists, dtype=np.int64)
        np.cumsum(counts_np[:-1], out=starts[1:])
        ends = starts + counts_np

        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._centroids = centroids.to(dtype=dtype)
        self._db_sorted = torch.from_numpy(arr[order]).to(device=self.device, dtype=dtype)
        self._orig_ids = torch.from_numpy(order.astype(np.int64)).to(self.device)
        self._list_starts = starts
        self._list_ends = ends
        raw_masks = (
            np.asarray(market_masks, dtype=np.uint64)
            if market_masks is not None
            else np.full(n, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        )
        self._masks_sorted_np = raw_masks[order]
        self._n_lists_actual = n_lists
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3

    @torch.no_grad()
    def search(
        self,
        queries: np.ndarray,
        top_k: int,
        *,
        required_masks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._centroids is not None and self._db_sorted is not None
        assert self._orig_ids is not None and self._list_starts is not None and self._list_ends is not None
        assert self._masks_sorted_np is not None

        q_np = np.asarray(queries, dtype=np.float32)
        q_np = q_np / np.maximum(np.linalg.norm(q_np, axis=1, keepdims=True), 1e-8)
        q = torch.from_numpy(q_np).to(device=self.device, dtype=self._centroids.dtype)
        probes = min(self.n_probes, self._n_lists_actual)
        probe_lists = torch.topk(q @ self._centroids.T, probes, dim=1).indices.cpu().numpy()

        bsz = q.shape[0]
        out_ids = np.full((bsz, top_k), -1, dtype=np.int64)
        out_scores = np.full((bsz, top_k), -np.inf, dtype=np.float32)

        for i in range(bsz):
            lists_i = probe_lists[i]
            slices = [np.arange(self._list_starts[l], self._list_ends[l], dtype=np.int64) for l in lists_i if self._list_ends[l] > self._list_starts[l]]
            if not slices:
                continue
            cand_pos = np.concatenate(slices)
            if required_masks is not None:
                req = required_masks[i]
                elig = (self._masks_sorted_np[cand_pos] & req) == req
                cand_pos = cand_pos[elig]
                if len(cand_pos) == 0:
                    continue
            pos_t = torch.from_numpy(cand_pos).to(self.device)
            sims = (self._db_sorted[pos_t] @ q[i]).float()
            k_eff = min(top_k, sims.shape[0])
            top_sc, top_p = torch.topk(sims, k_eff)
            out_scores[i, :k_eff] = top_sc.cpu().numpy()
            out_ids[i, :k_eff] = self._orig_ids[pos_t[top_p]].cpu().numpy()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return out_ids, out_scores


def _post_filter_bitmask(
    ids: np.ndarray,
    scores: np.ndarray,
    item_masks: np.ndarray,
    required_masks: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    bsz = ids.shape[0]
    out_ids = np.full((bsz, top_k), -1, dtype=np.int64)
    out_sc = np.full((bsz, top_k), -np.inf, dtype=np.float32)
    for i in range(bsz):
        row_ids = ids[i]
        row_sc = scores[i]
        valid = (row_ids >= 0) & (row_ids < len(item_masks))
        if not valid.any():
            continue
        v_ids = row_ids[valid]
        v_sc = row_sc[valid]
        elig = (item_masks[v_ids] & required_masks[i]) == required_masks[i]
        v_ids, v_sc = v_ids[elig], v_sc[elig]
        k = min(top_k, len(v_ids))
        out_ids[i, :k] = v_ids[:k]
        out_sc[i, :k] = v_sc[:k]
    return out_ids, out_sc


def create_ann_backend(
    backend: str = "auto",
    *,
    n_lists: int = 256,
    n_probes: int = 32,
) -> BaseANNIndex:
    """Instantiate the requested ANN backend (`cuvs_ivf_pq`, `cuvs_cagra`, `faiss`, `torch_ivf`, `exact`)."""
    avail = detect_available_backends()
    b = backend.lower().strip()
    if b == "auto":
        if avail["cuvs"]:
            return CuVSIndex("ivf_pq", n_lists=n_lists, n_probes=n_probes)
        if avail["faiss"]:
            return FaissIndex(n_lists=n_lists, n_probes=n_probes)
        return TorchIVFIndex(n_lists=n_lists, n_probes=n_probes)
    if b in ("cuvs", "cuvs_ivf_pq"):
        return CuVSIndex("ivf_pq", n_lists=n_lists, n_probes=n_probes)
    if b == "cuvs_cagra":
        return CuVSIndex("cagra", n_lists=n_lists, n_probes=n_probes)
    if b in ("faiss", "faiss_ivf_pq"):
        return FaissIndex(n_lists=n_lists, n_probes=n_probes, use_ivf_pq=True)
    if b == "faiss_flat":
        return FaissIndex(use_ivf_pq=False)
    if b in ("torch_ivf", "torch_ivf_gpu"):
        return TorchIVFIndex(n_lists=n_lists, n_probes=n_probes)
    if b in ("exact", "exact_torch"):
        return ExactTorchIndex()
    raise ValueError(f"Unknown ANN backend {backend!r}")


# ---------------------------------------------------------------------------
# Recall Metrics & Live English CLIP Search Queries
# ---------------------------------------------------------------------------
def recall_at_k(pred_ids: np.ndarray, truth_ids: np.ndarray, k: int) -> float:
    """Overlap Recall@K between predicted `(Q, >=K)` and ground-truth `(Q, >=K)` rankings."""
    q = pred_ids.shape[0]
    if q == 0:
        return 0.0
    hits = 0.0
    denom = 0.0
    for i in range(q):
        gt = [int(x) for x in truth_ids[i, :k] if x >= 0]
        if not gt:
            continue
        p_set = set(int(x) for x in pred_ids[i, :k] if x >= 0)
        hits += sum(1 for g in gt if g in p_set)
        denom += len(gt)
    return float(hits / max(denom, 1.0))


def hit_rate_at_k(pred_ids: np.ndarray, target_ids: np.ndarray, k: int) -> float:
    """Fraction of queries where single ground-truth `target_ids[i]` appears in `pred_ids[i, :k]`."""
    valid = target_ids >= 0
    if not valid.any():
        return 0.0
    matches = (pred_ids[valid, :k] == target_ids[valid, None]).any(axis=1)
    return float(matches.mean())


def encode_live_english_queries(
    queries: list[str],
    *,
    bank_path: str = DEFAULT_ENCODER_BANK,
    hf_cache: str = DEFAULT_HF_CACHE,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Encode live English queries into exact `(img_512, txt_256)` CLIP spaces using `encoder_bank.npz`."""
    bank = np.load(bank_path, allow_pickle=False)
    model_id = str(bank["model_name"])
    proj_img = bank["proj_img"].astype(np.float32)
    proj_txt = bank["proj_txt"].astype(np.float32)
    cluster_names = [str(x) for x in bank["cluster_names"]]

    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("HF_HOME", hf_cache)
    try:
        from transformers import CLIPModel, CLIPTokenizerFast

        dtype = torch.float16 if dev.startswith("cuda") else torch.float32
        tok = CLIPTokenizerFast.from_pretrained(model_id, local_files_only=True)
        clip_model = CLIPModel.from_pretrained(model_id, dtype=dtype, local_files_only=True).to(dev).eval()
        with torch.no_grad():
            enc = tok(queries, padding=True, truncation=True, max_length=77, return_tensors="pt").to(dev)
            feats = clip_model.get_text_features(**enc)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            feats = F.normalize(feats.float(), dim=-1).cpu().numpy()
        q_img = feats @ proj_img
        q_img /= np.maximum(np.linalg.norm(q_img, axis=1, keepdims=True), 1e-8)
        q_txt = feats @ proj_txt
        q_txt /= np.maximum(np.linalg.norm(q_txt, axis=1, keepdims=True), 1e-8)
        return q_img.astype(np.float32), q_txt.astype(np.float32), f"live_clip:{model_id}"
    except Exception:
        # Offline keyword-to-centroid fallback using encoder_bank.npz centroids directly
        img_c = bank["img_centroids"].astype(np.float32)
        txt_c = bank["txt_centroids"].astype(np.float32)
        q_img = np.zeros((len(queries), img_c.shape[1]), dtype=np.float32)
        q_txt = np.zeros((len(queries), txt_c.shape[1]), dtype=np.float32)
        for i, text in enumerate(queries):
            tokens = set(text.lower().replace("_", " ").split())
            best_k = 0
            best_overlap = -1
            for k, cname in enumerate(cluster_names):
                ov = len(tokens & set(cname.replace("_", " ").split()))
                if ov > best_overlap:
                    best_overlap = ov
                    best_k = k
            q_img[i] = img_c[best_k]
            q_txt[i] = txt_c[best_k]
        return q_img, q_txt, "bank_centroid_fallback"


# ---------------------------------------------------------------------------
# End-to-End Serving & ANN Evaluation Suite
# ---------------------------------------------------------------------------
def _derive_market_bitmasks(
    merchant_ids: np.ndarray,
    merchants_dir: Path,
    seed: int = 2026,
) -> tuple[np.ndarray, dict[str, int]]:
    """Construct realistic 64-bit market-eligibility bitmasks per product from merchant region & tier."""
    m_files = sorted(merchants_dir.glob("*.parquet"))
    mt = pa.concat_tables([pq.read_table(f, columns=["merchant_id", "region", "tier"]) for f in m_files])
    m_id = mt["merchant_id"].to_numpy(zero_copy_only=False)
    m_reg = mt["region"].to_pylist()
    m_tier = mt["tier"].to_numpy(zero_copy_only=False)

    reg_list = sorted(set(m_reg))
    reg_bit = {r: idx for idx, r in enumerate(reg_list)}

    ord_m = np.argsort(m_id)
    sm_id = m_id[ord_m]
    sm_reg = np.array([reg_bit[m_reg[i]] for i in ord_m], dtype=np.uint64)
    sm_tier = m_tier[ord_m].astype(np.uint64)

    pos = np.clip(np.searchsorted(sm_id, merchant_ids), 0, len(sm_id) - 1)
    rng = np.random.default_rng(seed)
    n = len(merchant_ids)
    # Bit 0..7: primary region (+ global shipping bit for tier >= 2)
    # Bit 8..15: market channels (US, EU, UK, CA, APAC, Express, Prime, B2B)
    masks = (np.uint64(1) << sm_reg[pos])
    global_ship = sm_tier[pos] >= 2
    masks = np.where(global_ship, masks | np.uint64(0xFF), masks)
    # Add realistic channel/compliance bits (bits 8..63)
    extra = rng.integers(0, 1 << 16, size=n, dtype=np.uint64) << np.uint64(8)
    # Bit 63 = in-stock active flag (95% in stock)
    in_stock = (rng.random(n) < 0.95).astype(np.uint64) << np.uint64(63)
    masks = masks | extra | in_stock
    return masks, reg_bit


def run_ann_serving_benchmark(
    dataset_dir: str | Path,
    *,
    artifact_dir: str | Path | None = None,
    prebuilt_emb_dir: str | Path | None = None,
    backend: str = "auto",
    max_products: int | None = 50_000,
    num_queries: int = 256,
    rerank_k: int = 1000,
    n_lists: int = 256,
    n_probes: int = 32,
    encoder_bank_path: str = DEFAULT_ENCODER_BANK,
    work_dir: str | Path | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run the full standalone OmniSage Query-Tower + `cuVS`/FAISS/`mmap` ANN serving benchmark.

    When `prebuilt_emb_dir` is provided (from `batch_infer.py`), loads the DiskGraph `f_prod`-generated
    `products_emb.fp16`, `prod_ids.npy`, and `market_masks.npy` directly with zero Kumo/DiskGraph imports.
    """
    base = Path(dataset_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    avail = detect_available_backends()

    prebuilt_path = Path(prebuilt_emb_dir) if prebuilt_emb_dir is not None else None
    if prebuilt_path is not None and artifact_dir is None and (prebuilt_path / "serving_artifacts").is_dir():
        artifact_dir = prebuilt_path / "serving_artifacts"

    # 1. Load products & categories (aligning exact row order to `prod_ids.npy` when `prebuilt_emb_dir` is used)
    prod_files = sorted((base / "products").glob("*.parquet"))
    if prebuilt_path is not None:
        prebuilt_ids = np.load(prebuilt_path / "prod_ids.npy").astype(np.int64)
        n_total_prebuilt = len(prebuilt_ids)
        emb_file = prebuilt_path / "products_emb.fp16"
        emb_dim = int(emb_file.stat().st_size // (max(n_total_prebuilt, 1) * 2))
        mm_prebuilt = np.memmap(emb_file, dtype=np.float16, mode="r", shape=(n_total_prebuilt, emb_dim))
        n_use = n_total_prebuilt if (max_products is None or max_products <= 0) else min(int(max_products), n_total_prebuilt)
        prod_ids = prebuilt_ids[:n_use].copy()
        catalog_embs = np.array(mm_prebuilt[:n_use], dtype=np.float32)
        del mm_prebuilt
        prebuilt_masks_path = prebuilt_path / "market_masks.npy"
        prebuilt_masks = (
            np.load(prebuilt_masks_path).astype(np.uint64)[:n_use].copy()
            if prebuilt_masks_path.exists()
            else None
        )

        # Load all dataset product metadata and align to exact `prod_ids` order
        ptables = [
            pq.read_table(pf, columns=["prod_id", "created_at", "merchant_id", "category_id", "tags", "img_emb", "txt_emb"])
            for pf in prod_files
        ]
        all_prod = pa.concat_tables(ptables)
        all_pids = all_prod["prod_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        all_ord = np.argsort(all_pids)
        sorted_all_pids = all_pids[all_ord]
        loc = np.searchsorted(sorted_all_pids, prod_ids)
        if np.any(loc >= len(sorted_all_pids)) or np.any(sorted_all_pids[loc] != prod_ids):
            raise ValueError("prebuilt `prod_ids.npy` contains product IDs not found in `dataset_dir/products`")
        src_rows = all_ord[loc]

        n_prod = len(prod_ids)
        prod_created_at = (
            all_prod["created_at"].cast(pa.timestamp("s", tz="UTC")).cast(pa.int64()).to_numpy(zero_copy_only=False)[src_rows]
        )
        merchant_ids = all_prod["merchant_id"].to_numpy(zero_copy_only=False).astype(np.int64)[src_rows]
        cat_ids = all_prod["category_id"].to_numpy(zero_copy_only=False).astype(np.int64)[src_rows]
        all_tags = all_prod["tags"].to_pylist()
        tags = [all_tags[int(i)] for i in src_rows]
        all_img = all_prod["img_emb"].combine_chunks().values.to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(all_pids), 512)
        all_txt = all_prod["txt_emb"].combine_chunks().values.to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(all_pids), 256)
        img_emb = np.ascontiguousarray(all_img[src_rows])
        txt_emb = np.ascontiguousarray(all_txt[src_rows])
        n_cp_shards = len(prod_files)
        embedding_source = "diskgraph_f_prod_mmap"
    else:
        ptables = []
        n_loaded = 0
        cap = int(max_products) if (max_products is not None and max_products > 0) else None
        for pf in prod_files:
            t = pq.read_table(pf, columns=["prod_id", "created_at", "merchant_id", "category_id", "tags", "img_emb", "txt_emb"])
            ptables.append(t)
            n_loaded += t.num_rows
            if cap is not None and n_loaded >= cap:
                break
        prod = pa.concat_tables(ptables)
        if cap is not None and prod.num_rows > cap:
            prod = prod.slice(0, cap)
        n_prod = prod.num_rows
        prod_ids = prod["prod_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        prod_created_at = prod["created_at"].cast(pa.timestamp("s", tz="UTC")).cast(pa.int64()).to_numpy(zero_copy_only=False)
        merchant_ids = prod["merchant_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        cat_ids = prod["category_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        tags = prod["tags"].to_pylist()
        img_emb = prod["img_emb"].combine_chunks().values.to_numpy(zero_copy_only=False).astype(np.float32).reshape(n_prod, 512)
        txt_emb = prod["txt_emb"].combine_chunks().values.to_numpy(zero_copy_only=False).astype(np.float32).reshape(n_prod, 256)
        n_cp_shards = len(ptables)
        prebuilt_masks = None
        catalog_embs = None
        embedding_source = ""

    # Category -> department name lookup
    cat_tbl = pq.read_table(base / "categories" / "part-00000.parquet", columns=["category_id", "name"])
    cat_names = dict(zip(cat_tbl["category_id"].to_pylist(), cat_tbl["name"].to_pylist(), strict=True))

    # Map prod_id -> row index [0..n_prod)
    p_ord = np.argsort(prod_ids)
    sp_ids = prod_ids[p_ord]

    def _map_ids(raw: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(sp_ids, raw)
        in_b = idx < n_prod
        out = np.full(len(raw), -1, dtype=np.int64)
        ok = np.zeros(len(raw), dtype=bool)
        ok[in_b] = sp_ids[idx[in_b]] == raw[in_b]
        out[ok] = p_ord[idx[ok]]
        return out

    # 2. Identify true cold-start products (0 copurchase edges)
    cp_files = sorted((base / "copurchase").glob("*.parquet"))
    deg = np.zeros(n_prod, dtype=np.int64)
    for cf in cp_files[:n_cp_shards]:
        ct = pq.read_table(cf, columns=["src_prod_id", "dst_prod_id"])
        for col in ("src_prod_id", "dst_prod_id"):
            m = _map_ids(ct[col].to_numpy(zero_copy_only=False))
            m = m[m >= 0]
            if len(m):
                deg += np.bincount(m, minlength=n_prod)
    # True newly-listed 7-day cold-start cohort (~5% of catalog, 0 copurchase edges)
    cold_cutoff = int(prod_created_at.max()) - 7 * 86_400
    cold_mask = (prod_created_at >= cold_cutoff) & (deg == 0)
    if not cold_mask.any():
        cold_mask = deg == 0
    cold_indices = np.where(cold_mask)[0]

    # 3. Load standalone Query Towers (or initialize fresh ones if no checkpoint passed)
    if artifact_dir is not None and (Path(artifact_dir) / "user_query_tower.pt").exists():
        user_tower = load_user_query_tower(artifact_dir, device=device)
        content_tower = load_content_query_tower(artifact_dir, device=device)
        trained_towers = True
    else:
        user_tower = UserQueryTower().to(device).eval()
        content_tower = ContentQueryTower().to(device).eval()
        trained_towers = False

    # 4. Build catalog 256-d embeddings (skipped when prebuilt `products_emb.fp16` from DiskGraph `f_prod` is loaded)
    if catalog_embs is None:
        with torch.no_grad():
            if trained_towers:
                embs_list = []
                for st in range(0, n_prod, 4096):
                    en = min(st + 4096, n_prod)
                    bi = torch.from_numpy(img_emb[st:en]).to(device)
                    bt = torch.from_numpy(txt_emb[st:en]).to(device)
                    embs_list.append(content_tower.encode_content(bi, bt).cpu().numpy())
                catalog_embs = np.concatenate(embs_list, axis=0).astype(np.float32)
                embedding_source = "content_tower"
            else:
                norms = np.maximum(np.linalg.norm(txt_emb, axis=1, keepdims=True), 1e-8)
                catalog_embs = (txt_emb / norms).astype(np.float32)
                embedding_source = "clip_txt_fallback"

    # Hold out cold-start products from the daily static ANN index to test mid-day `g(content)` upsert!
    static_embs = catalog_embs.copy()
    if len(cold_indices) > 0:
        # Zero out cold-start rows in static index so ONLY the mid-day upsert buffer can retrieve them!
        static_embs[cold_indices] = 0.0

    # 5. Derive (or load prebuilt) 64-bit market-eligibility bitmasks
    derived_masks, reg_bits = _derive_market_bitmasks(merchant_ids, base / "merchants", seed=seed)
    item_masks = prebuilt_masks if prebuilt_masks is not None else derived_masks

    # 6. Write flat `mmap` (N, 256) fp16 vector store & build Exact + ANN indexes
    tmp_ctx = tempfile.TemporaryDirectory() if work_dir is None else None
    wdir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    mmap_path = wdir / "catalog_embs_fp16.bin"
    store = MMapFP16VectorStore.write(mmap_path, static_embs)

    exact_idx = ExactTorchIndex(device=device)
    exact_build_ms = exact_idx.build(static_embs, market_masks=item_masks)

    ann_idx = create_ann_backend(backend, n_lists=n_lists, n_probes=n_probes)
    ann_build_ms = ann_idx.build(static_embs, market_masks=item_masks)

    # 7. Load real user histories + discovery ground-truth targets from `events`
    ev_files = sorted((base / "events").glob("*.parquet"))
    ev_tbl = pq.read_table(ev_files[0], columns=["user_id", "prod_id", "ts"]).slice(0, 600_000)
    eu = ev_tbl["user_id"].to_numpy(zero_copy_only=False)
    ep = _map_ids(ev_tbl["prod_id"].to_numpy(zero_copy_only=False))
    et = ev_tbl["ts"].cast(pa.timestamp("s", tz="UTC")).cast(pa.int64()).to_numpy(zero_copy_only=False)
    ok_ev = ep >= 0
    eu, ep, et = eu[ok_ev], ep[ok_ev], et[ok_ev]
    ord_ev = np.lexsort((et, eu))
    eu, ep = eu[ord_ev], ep[ord_ev]
    _, u_starts, u_counts = np.unique(eu, return_index=True, return_counts=True)
    active_u = np.where(u_counts >= 6)[0]

    rng = np.random.default_rng(seed)
    n_q = min(num_queries, len(active_u))
    chosen_u = rng.choice(active_u, size=n_q, replace=False) if len(active_u) > n_q else active_u
    hist_len = 32
    hist_arr = np.full((n_q, hist_len), -1, dtype=np.int64)
    discovery_targets = np.full((n_q,), -1, dtype=np.int64)
    for row, ui in enumerate(chosen_u):
        st = int(u_starts[ui])
        cnt = int(u_counts[ui])
        split = max(3, cnt - 2)
        h = ep[st + max(0, split - hist_len) : st + split]
        hist_arr[row, : len(h)] = h
        h_set = set(int(x) for x in h)
        # First future item NOT in user history -> strict Discovery target!
        for cand_p in ep[st + split : st + cnt]:
            if int(cand_p) not in h_set and not cold_mask[int(cand_p)]:
                discovery_targets[row] = int(cand_p)
                break

    # 8. Measure single-query & batched serving latency + Exact vs. ANN Recall@10/50/100
    t_gather0 = time.perf_counter()
    hist_vecs, hist_valid = store.gather_history(hist_arr)
    batch_gather_ms = (time.perf_counter() - t_gather0) * 1e3

    with torch.no_grad():
        hv_t = torch.from_numpy(hist_vecs).to(device)
        hm_t = torch.from_numpy(hist_valid).to(device)
        if trained_towers:
            user_queries = user_tower.encode_user(hv_t, hm_t).cpu().numpy()
        else:
            # Exponentially recency-weighted history pooling in CLIP space + UserTower latency benchmark
            _ = user_tower.encode_user(hv_t[:16], hm_t[:16])
            w = np.exp(np.linspace(-2.0, 0.0, hist_len, dtype=np.float32))[None, :, None] * hist_valid[:, :, None]
            pooled = (hist_vecs * w).sum(axis=1)
            user_queries = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-8)

    # Exact oracle top-100 (unfiltered)
    exact_ids, _ = exact_idx.search(user_queries, top_k=100)
    # Stage-1 ANN top-R (R=rerank_k) -> Stage-2 mmap fp16 exact rerank to top-100
    stage1_ids, _ = ann_idx.search(user_queries, top_k=min(rerank_k, n_prod))
    reranked_ids, _ = store.rerank_exact(user_queries, stage1_ids, top_k=100, merge_cold_start=False)

    rec_s1_10 = recall_at_k(stage1_ids, exact_ids, 10)
    rec_s1_50 = recall_at_k(stage1_ids, exact_ids, 50)
    rec_s1_100 = recall_at_k(stage1_ids, exact_ids, 100)
    rec_s2_10 = recall_at_k(reranked_ids, exact_ids, 10)
    rec_s2_50 = recall_at_k(reranked_ids, exact_ids, 50)
    rec_s2_100 = recall_at_k(reranked_ids, exact_ids, 100)

    # Discovery Recall@50: mask out any item already seen in user history before taking top-50!
    disc_pred = np.full((n_q, 50), -1, dtype=np.int64)
    for i in range(n_q):
        seen = set(int(x) for x in hist_arr[i] if x >= 0)
        kept = [int(x) for x in reranked_ids[i] if x >= 0 and int(x) not in seen][:50]
        disc_pred[i, : len(kept)] = kept
    discovery_recall_50 = hit_rate_at_k(disc_pred, discovery_targets, 50)

    # 9. 64-bit Market-Eligibility Bitmask Filtering Verification
    # Require in-stock bit (bit 63) + specific primary region bit
    reg_list = list(reg_bits.values())
    req_masks = np.array(
        [(np.uint64(1) << np.uint64(63)) | (np.uint64(1) << np.uint64(reg_list[i % len(reg_list)])) for i in range(n_q)],
        dtype=np.uint64,
    )
    exact_filt_ids, _ = exact_idx.search(user_queries, top_k=50, required_masks=req_masks)
    ann_filt_s1, _ = ann_idx.search(user_queries, top_k=min(rerank_k, n_prod), required_masks=req_masks)
    ann_filt_s2, _ = store.rerank_exact(
        user_queries,
        ann_filt_s1,
        top_k=50,
        required_masks=req_masks,
        item_masks=item_masks,
        merge_cold_start=False,
    )
    filtered_recall_50 = recall_at_k(ann_filt_s2, exact_filt_ids, 50)
    # Verify ZERO ineligible items leaked!
    ineligible_count = 0
    total_returned = 0
    for i in range(n_q):
        valid_r = ann_filt_s2[i][ann_filt_s2[i] >= 0]
        total_returned += len(valid_r)
        if len(valid_r) > 0:
            bad = (item_masks[valid_r] & req_masks[i]) != req_masks[i]
            ineligible_count += int(bad.sum())

    # 10. Cold-Start Mid-Day Upsert via `g(content)` (`ContentQueryTower`)
    cold_recall_10 = 0.0
    cold_recall_50 = 0.0
    n_cold_upserted = len(cold_indices)
    if n_cold_upserted > 0:
        # Encode newly listed cold-start products online with g(content) and upsert into delta overlay
        with torch.no_grad():
            if trained_towers:
                cold_chunks = []
                for st in range(0, n_cold_upserted, 4096):
                    sel = cold_indices[st : st + 4096]
                    c_img = torch.from_numpy(img_emb[sel]).to(device)
                    c_txt = torch.from_numpy(txt_emb[sel]).to(device)
                    cold_chunks.append(content_tower.encode_content(c_img, c_txt).cpu().numpy())
                cold_vecs = np.concatenate(cold_chunks, axis=0).astype(np.float32)
            else:
                cold_vecs = catalog_embs[cold_indices]
        store.upsert_cold_start(cold_indices, cold_vecs, market_masks=item_masks[cold_indices])

        # Query with noisy content probes for cold-start items and measure retrieval recall!
        n_cold_q = min(128, n_cold_upserted)
        probe_sel = rng.choice(n_cold_upserted, size=n_cold_q, replace=False)
        probe_targets = cold_indices[probe_sel]
        noise = rng.normal(0.0, 0.05, size=cold_vecs[probe_sel].shape).astype(np.float32)
        probe_q = cold_vecs[probe_sel] + noise
        probe_q /= np.maximum(np.linalg.norm(probe_q, axis=1, keepdims=True), 1e-8)

        c_s1, _ = ann_idx.search(probe_q, top_k=min(200, n_prod))
        c_merged, _ = store.rerank_exact(probe_q, c_s1, top_k=50, merge_cold_start=True)
        cold_recall_10 = hit_rate_at_k(c_merged, probe_targets, 10)
        cold_recall_50 = hit_rate_at_k(c_merged, probe_targets, 50)

    # 11. End-to-End Online Single-Request Latency Benchmark (p50 / p95 / p99 in ms)
    lat_gather, lat_tower, lat_ann, lat_rerank, lat_e2e = [], [], [], [], []
    n_lat = min(100, n_q)
    # Warm up CUDA kernels
    with torch.no_grad():
        _ = user_tower.encode_user(
            torch.from_numpy(hist_vecs[:1]).to(device),
            torch.from_numpy(hist_valid[:1]).to(device),
        )
        if device.type == "cuda":
            torch.cuda.synchronize()

    for i in range(n_lat):
        t0 = time.perf_counter()
        hv1, hm1 = store.gather_history(hist_arr[i : i + 1])
        t1 = time.perf_counter()
        with torch.no_grad():
            q1 = user_tower.encode_user(
                torch.from_numpy(hv1).to(device),
                torch.from_numpy(hm1).to(device),
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            q1_np = q1.cpu().numpy()
        t2 = time.perf_counter()
        s1_i, _ = ann_idx.search(q1_np, top_k=min(rerank_k, n_prod), required_masks=req_masks[i : i + 1])
        t3 = time.perf_counter()
        _ = store.rerank_exact(
            q1_np,
            s1_i,
            top_k=100,
            required_masks=req_masks[i : i + 1],
            item_masks=item_masks,
            merge_cold_start=True,
        )
        t4 = time.perf_counter()
        lat_gather.append((t1 - t0) * 1e3)
        lat_tower.append((t2 - t1) * 1e3)
        lat_ann.append((t3 - t2) * 1e3)
        lat_rerank.append((t4 - t3) * 1e3)
        lat_e2e.append((t4 - t0) * 1e3)

    def _pcts(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        p50, p95, p99 = np.percentile(vals, [50, 95, 99]).tolist()
        return {"p50": round(p50, 3), "p95": round(p95, 3), "p99": round(p99, 3)}

    # 12. Live English CLIP Search Queries
    live_results = []
    live_encoder_mode = "skipped"
    if Path(encoder_bank_path).exists():
        q_texts = [q for q, _ in DEFAULT_LIVE_QUERIES]
        _, q_txt, live_encoder_mode = encode_live_english_queries(q_texts, bank_path=encoder_bank_path)
        if trained_towers:
            with torch.no_grad():
                q_search = content_tower.encode_text(torch.from_numpy(q_txt).to(device)).cpu().numpy()
        else:
            q_search = q_txt
        l_s1, _ = ann_idx.search(q_search, top_k=min(rerank_k, n_prod))
        l_ids, l_sc = store.rerank_exact(q_search, l_s1, top_k=5, merge_cold_start=True)
        for qi, (query_text, expected_depts) in enumerate(DEFAULT_LIVE_QUERIES):
            top_hits = []
            matched = False
            for rank in range(5):
                idx_r = int(l_ids[qi, rank])
                if idx_r < 0:
                    continue
                cname = cat_names.get(int(cat_ids[idx_r]), "unknown")
                if any(d in cname for d in expected_depts):
                    matched = True
                top_hits.append(
                    {
                        "prod_id": int(prod_ids[idx_r]),
                        "score": round(float(l_sc[qi, rank]), 4),
                        "category": cname,
                        "tags": tags[idx_r][:60],
                    }
                )
            live_results.append(
                {
                    "query": query_text,
                    "expected_depts": list(expected_depts),
                    "dept_hit_at_5": matched,
                    "top_5": top_hits,
                }
            )

    if tmp_ctx is not None:
        tmp_ctx.cleanup()

    return {
        "backends_detected": avail,
        "ann_backend_used": ann_idx.backend_name,
        "trained_towers_loaded": trained_towers,
        "embedding_source": embedding_source,
        "prebuilt_emb_dir": str(prebuilt_path) if prebuilt_path is not None else None,
        "zero_kumo_imports_verified": ("kumo" not in sys.modules),
        "catalog_size": n_prod,
        "cold_start_items_upserted": n_cold_upserted,
        "mmap_bytes_per_item": store.bytes_per_item,
        "index_build_ms": {"exact": round(exact_build_ms, 2), "ann": round(ann_build_ms, 2)},
        "recall_vs_exact": {
            "stage1_ann_recall@10": round(rec_s1_10, 4),
            "stage1_ann_recall@50": round(rec_s1_50, 4),
            "stage1_ann_recall@100": round(rec_s1_100, 4),
            "stage2_mmap_rerank_recall@10": round(rec_s2_10, 4),
            "stage2_mmap_rerank_recall@50": round(rec_s2_50, 4),
            "stage2_mmap_rerank_recall@100": round(rec_s2_100, 4),
        },
        "discovery_recall@50": round(discovery_recall_50, 4),
        "cold_start_upsert": {
            "recall@10": round(cold_recall_10, 4),
            "recall@50": round(cold_recall_50, 4),
        },
        "market_bitmask_64bit": {
            "filtered_recall@50_vs_exact": round(filtered_recall_50, 4),
            "ineligible_leaks": ineligible_count,
            "total_filtered_returned": total_returned,
        },
        "latency_ms_single_request": {
            "mmap_history_gather": _pcts(lat_gather),
            "user_query_tower": _pcts(lat_tower),
            "ann_stage1": _pcts(lat_ann),
            "mmap_rerank_and_cold_merge": _pcts(lat_rerank),
            "e2e_total": _pcts(lat_e2e),
        },
        "batch_history_gather_ms": round(batch_gather_ms, 3),
        "live_clip_queries": {
            "encoder": live_encoder_mode,
            "dept_hit_rate@5": round(
                sum(1 for r in live_results if r["dept_hit_at_5"]) / max(len(live_results), 1), 4
            ),
            "queries": live_results,
        },
    }


def format_ann_report(res: dict[str, Any]) -> str:
    r = res["recall_vs_exact"]
    lat = res["latency_ms_single_request"]
    m = res["market_bitmask_64bit"]
    cs = res["cold_start_upsert"]
    lq = res["live_clip_queries"]
    lines = [
        "=== OmniSage Decoupled Query-Tower + ANN Serving Benchmark ===",
        f"  Backend: {res['ann_backend_used']} (cuvs={res['backends_detected']['cuvs']}, "
        f"faiss={res['backends_detected']['faiss']}, gpu={res['backends_detected']['cuda_device']})",
        f"  Embeddings: {res.get('embedding_source', 'unknown')} | zero_kumo_imports={res.get('zero_kumo_imports_verified', False)}",
        f"  Catalog: {res['catalog_size']:,} SKUs | Cold-Start Upserts: {res['cold_start_items_upserted']:,} "
        f"| mmap: {res['mmap_bytes_per_item']} B/SKU (fp16)",
        "  ------------------------------------------------------------------",
        f"  Stage-1 ANN Recall vs Exact:      R@10={r['stage1_ann_recall@10']:.4f}  "
        f"R@50={r['stage1_ann_recall@50']:.4f}  R@100={r['stage1_ann_recall@100']:.4f}",
        f"  Stage-2 mmap fp16 Rerank Recall:  R@10={r['stage2_mmap_rerank_recall@10']:.4f}  "
        f"R@50={r['stage2_mmap_rerank_recall@50']:.4f}  R@100={r['stage2_mmap_rerank_recall@100']:.4f}",
        f"  Discovery Recall@50 (no-hist):    {res['discovery_recall@50']:.4f}",
        f"  Cold-Start Upsert (g(content)):   R@10={cs['recall@10']:.4f}  R@50={cs['recall@50']:.4f}",
        f"  64-bit Market Bitmask Filter:     R@50={m['filtered_recall@50_vs_exact']:.4f}  "
        f"ineligible_leaks={m['ineligible_leaks']}/{m['total_filtered_returned']}",
        "  ------------------------------------------------------------------",
        f"  Online Latency (ms, single-req)   |   p50   |   p95   |   p99",
        f"  ----------------------------------+---------+---------+--------",
        f"  mmap history gather (<1 ms)       | {lat['mmap_history_gather']['p50']:7.3f} | {lat['mmap_history_gather']['p95']:7.3f} | {lat['mmap_history_gather']['p99']:7.3f}",
        f"  UserQueryTower (T)                | {lat['user_query_tower']['p50']:7.3f} | {lat['user_query_tower']['p95']:7.3f} | {lat['user_query_tower']['p99']:7.3f}",
        f"  ANN Stage-1 ({res['ann_backend_used']:<19}) | {lat['ann_stage1']['p50']:7.3f} | {lat['ann_stage1']['p95']:7.3f} | {lat['ann_stage1']['p99']:7.3f}",
        f"  Stage-2 mmap fp16 rerank + delta  | {lat['mmap_rerank_and_cold_merge']['p50']:7.3f} | {lat['mmap_rerank_and_cold_merge']['p95']:7.3f} | {lat['mmap_rerank_and_cold_merge']['p99']:7.3f}",
        f"  >> E2E Serving Latency            | {lat['e2e_total']['p50']:7.3f} | {lat['e2e_total']['p95']:7.3f} | {lat['e2e_total']['p99']:7.3f}",
        "  ------------------------------------------------------------------",
        f"  Live English CLIP Search ({lq['encoder']}): dept_hit@5={lq['dept_hit_rate@5']:.2%}",
    ]
    for q in lq["queries"]:
        top1 = q["top_5"][0] if q["top_5"] else {"category": "none", "score": 0.0}
        mark = "OK" if q["dept_hit_at_5"] else "MISS"
        lines.append(f"    [{mark}] \"{q['query']}\" -> top1={top1['category']} (cos={top1['score']:.3f})")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="OmniSage Standalone Query-Tower + cuVS/FAISS ANN Serving Benchmark")
    p.add_argument("--dataset-dir", type=Path, default=Path("/mnt/localssd/marketplace-gen/data/dev"))
    p.add_argument("--artifact-dir", type=Path, default=None, help="Exported standalone serving_artifacts/ directory")
    p.add_argument(
        "--prebuilt-emb-dir",
        type=Path,
        default=None,
        help="Offline batch inference dir containing `products_emb.fp16`, `prod_ids.npy`, `market_masks.npy`",
    )
    p.add_argument(
        "--backend",
        choices=("auto", "cuvs", "cuvs_ivf_pq", "cuvs_cagra", "faiss", "faiss_ivf_pq", "faiss_flat", "torch_ivf", "exact"),
        default="auto",
    )
    p.add_argument("--max-products", type=int, default=None, help="Cap catalog size (default: all prebuilt SKUs or 50,000)")
    p.add_argument("--num-queries", type=int, default=256)
    p.add_argument("--rerank-k", type=int, default=1000)
    p.add_argument("--n-lists", type=int, default=256)
    p.add_argument("--n-probes", type=int, default=32)
    p.add_argument("--encoder-bank", type=str, default=DEFAULT_ENCODER_BANK)
    p.add_argument("--output-json", type=Path, default=None)
    args = p.parse_args()

    max_prod = args.max_products if args.max_products is not None else (None if args.prebuilt_emb_dir is not None else 50_000)
    res = run_ann_serving_benchmark(
        args.dataset_dir,
        artifact_dir=args.artifact_dir,
        prebuilt_emb_dir=args.prebuilt_emb_dir,
        backend=args.backend,
        max_products=max_prod,
        num_queries=args.num_queries,
        rerank_k=args.rerank_k,
        n_lists=args.n_lists,
        n_probes=args.n_probes,
        encoder_bank_path=args.encoder_bank,
    )
    print(format_ann_report(res))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
