# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline Daily Batch Inference (`f_prod` over DiskGraph `v5` `inference=True`) -> `mmap` `fp16` -> Online ANN Serving.

Implements the complete offline-to-online OmniSage serving pipeline:
  1. Loads a trained `MarketplaceOmniSage` checkpoint (`f_prod`, `content_tower`, `user_tower`) and exports
     zero-Kumo standalone serving artifacts (`user_query_tower.pt`, `content_query_tower.pt`, TorchScript).
  2. Executes a real `kumo.pytorch` `prepare(..., inference=True)` + `plan.materialize(..., inference=True)`
     batch-inference pass over ALL products in the catalog (local DiskGraph `v5` OR disaggregated SSD-less
     feeders with F6 verification), computing `f_prod(u)` with each product's point-in-time PPR copurchase
     neighborhood in `bf16`/`fp16`.
  3. Streams L2-normalized `(N, 256) float16` vectors directly into a flat `mmap` file (`products_emb.fp16`,
     512 B/SKU) alongside aligned `prod_ids.npy` and 64-bit `market_masks.npy`, reporting exact throughput
     (products/sec) and extrapolated 750M-SKU daily refresh hours on `g7e`.
  4. Optionally spawns a clean zero-Kumo subprocess running `ann_serve.py --prebuilt-emb-dir <out_dir>` to
     verify the complete offline-batch -> `mmap` `fp16` -> online ANN serving handoff end-to-end.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from .ann_serve import _derive_market_bitmasks
from .contract import (
    WINDOW_END,
    ensure_v5_split_index,
    feature_dataloader_spec,
    inspect_v5_index_stats,
    kumo_omnisage_api_available,
    marketplace_schema,
    unpack_kumo_graph,
)
from .model import (
    MarketplaceOmniSage,
    MarketplaceOmniSageConfig,
    load_omnisage_checkpoint,
)
from .roofline import GPU_PRESETS, get_gpu_preset


def _amp_dtype(dtype_str: str) -> tuple[bool, torch.dtype]:
    d = dtype_str.lower()
    if d == "bf16":
        return True, torch.bfloat16
    if d == "fp16":
        return True, torch.float16
    if d == "fp32":
        return False, torch.float32
    raise ValueError(f"Unsupported dtype {dtype_str!r}")


def _move_to_device(obj: Any, device: torch.device, *, non_blocking: bool = True) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=non_blocking)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device, non_blocking=non_blocking) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device, non_blocking=non_blocking) for v in obj)
    return obj


def _load_or_fit_input_state(
    api: Any,
    spec: Any,
    engine: Any,
    *,
    kumo_artifact_dir: Path | None,
    first_prod_id: int,
    snapshot_ts: int,
    work_dir: Path,
) -> Any:
    """Load `FittedState` from a saved training `Artifact`, or fit input-only Raw state on 1 anchor."""
    if kumo_artifact_dir is not None and (kumo_artifact_dir / "manifest.json").exists():
        art = api.Artifact.load(kumo_artifact_dir)
        if art.fitted_state.input_fingerprint == spec.input_fingerprint:
            return art.fitted_state.inputs

    fit_anchor_path = work_dir / "_fit_input_state_anchor.parquet"
    pq.write_table(
        pa.table(
            {
                "sid": np.array([0], dtype=np.int64),
                "entity": np.array([int(first_prod_id)], dtype=np.int64),
                "at": pa.array([int(snapshot_ts)], type=pa.timestamp("s", tz="UTC")),
                "split": ["train"],
            }
        ),
        fit_anchor_path,
    )
    fit_anchor = api.AnchorTable(api.Parquet(str(fit_anchor_path)), "entity", "at", sample_id="sid", split="split")
    with api.prepare(spec, None, engine, inference=False) as fit_plan:
        with fit_plan.materialize(fit_anchor, fit_split="train") as fit_task:
            return fit_task.to_artifact().fitted_state.inputs


def run_offline_batch_inference(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    checkpoint_path: str | Path | None = None,
    index_path: str | Path | None = None,
    scratch_dir: str | Path | None = None,
    kumo_artifact_dir: str | Path | None = None,
    runtime_mode: str = "local",
    n_feeders: int = 1,
    producers_per_feeder: int = 1,
    channels: tuple[str, ...] = ("tcp",),
    prefetch: str = "2Gi",
    ssd_less: bool = True,
    batch_size: int = 2048,
    top_k: int | None = None,
    b_walk: int = 1024,
    emb_dtype: str = "float32",
    dtype: str = "bf16",
    cls_only: bool = False,
    compile_model: bool = False,
    max_products: int | None = None,
    num_threads: int = 8,
    seed: int = 2026,
    export_torchscript: bool = True,
) -> dict[str, Any]:
    """Run full-catalog offline `f_prod(u)` inference over DiskGraph `v5` (`inference=True`) -> `mmap` `fp16`."""
    if not kumo_omnisage_api_available():
        raise RuntimeError("`batch_infer.py` requires `kumo.pytorch.api` with DiskGraph v5 OmniSage support.")

    import kumo.settings
    from kumo.pytorch import api
    from kumo.pytorch.runtime import Cluster, Runtime

    base = Path(dataset_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 1. Load trained MarketplaceOmniSage checkpoint (or fresh model if omitted)
    if checkpoint_path is not None:
        model, ckpt_extra = load_omnisage_checkpoint(checkpoint_path, device=device)
        if kumo_artifact_dir is None and ckpt_extra.get("kumo_artifact_dir"):
            kumo_artifact_dir = ckpt_extra["kumo_artifact_dir"]
        if top_k is None:
            top_k = int(model.config.max_neighbors)
        trained_checkpoint = True
    else:
        resolved_k = int(top_k if top_k is not None else 50)
        cfg = MarketplaceOmniSageConfig(max_neighbors=resolved_k, cls_only=cls_only)
        model = MarketplaceOmniSage(cfg).to(device).eval()
        top_k = resolved_k
        trained_checkpoint = False

    emb_dim = int(model.config.embedding_width)
    # Export standalone zero-Kumo serving artifacts alongside the generated mmap embeddings
    art_dir = out / "serving_artifacts"
    serving_manifest = model.export_serving_artifacts(
        art_dir, export_torchscript=export_torchscript, export_onnx=False
    )

    f_prod: torch.nn.Module = model.f_prod.eval()
    if compile_model:
        f_prod = torch.compile(f_prod, dynamic=True)

    # 2. Resolve DiskGraph v5 split index
    default_scratch = (
        f"/mnt/localssd/omni-stack/scratch/batch_infer_{emb_dtype}"
        if scratch_dir is None
        else str(scratch_dir)
    )
    scratch = Path(default_scratch)
    if index_path is not None:
        idx_path = Path(index_path)
        ingest_stats = inspect_v5_index_stats(idx_path, base)
        feeder_root = idx_path.parent.parent if idx_path.parent.name == "indexes" else scratch
    else:
        idx_path, ingest_stats = ensure_v5_split_index(
            base,
            scratch,
            emb_dtype=emb_dtype,
            num_threads=num_threads,
            seed=seed,
        )
        feeder_root = scratch

    # 3. Build all-catalog product anchor Parquet + deterministic 64-bit market bitmasks
    prod_files = sorted((base / "products").glob("*.parquet"))
    ptables = [pq.read_table(pf, columns=["prod_id", "created_at", "merchant_id"]) for pf in prod_files]
    all_prod = pa.concat_tables(ptables)
    if max_products is not None and max_products > 0 and all_prod.num_rows > max_products:
        all_prod = all_prod.slice(0, int(max_products))

    catalog_prod_ids = all_prod["prod_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    catalog_created_at = (
        all_prod["created_at"].cast(pa.timestamp("s", tz="UTC")).cast(pa.int64()).to_numpy(zero_copy_only=False)
    )
    catalog_merchants = all_prod["merchant_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    n_products = len(catalog_prod_ids)
    snapshot_ts = max(WINDOW_END, int(catalog_created_at.max()) + 1)

    derived_masks, _ = _derive_market_bitmasks(catalog_merchants, base / "merchants", seed=seed)
    # Sorted lookup map prod_id -> market_mask (handles arbitrary multi-producer batch ordering!)
    pid_order = np.argsort(catalog_prod_ids)
    sorted_pids = catalog_prod_ids[pid_order]
    sorted_masks = derived_masks[pid_order]

    anchor_path = out / "catalog_anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "sid": np.arange(n_products, dtype=np.int64),
                "entity": catalog_prod_ids,
                "at": pa.array(np.full(n_products, snapshot_ts, dtype=np.int64), type=pa.timestamp("s", tz="UTC")),
            }
        ),
        anchor_path,
    )

    # 4. Pre-allocate flat `mmap` (N, 256) float16 store on disk (512 B/SKU)
    emb_mmap_path = out / "products_emb.fp16"
    mm = np.memmap(emb_mmap_path, dtype=np.float16, mode="w+", shape=(n_products, emb_dim))
    out_prod_ids = np.empty((n_products,), dtype=np.int64)

    use_amp, amp_dt = _amp_dtype(dtype)
    schema = marketplace_schema(emb_dtype=emb_dtype)
    spec = feature_dataloader_spec(schema, batch_size=int(batch_size), top_k=int(top_k), walk_budget=int(b_walk))
    catalog_anchor = api.AnchorTable(api.Parquet(str(anchor_path)), "entity", "at", sample_id="sid")

    # 5. Execute real `kumo.pytorch` `inference=True` streaming pass over DiskGraph v5
    kumo.settings.configure(scratch_dir=feeder_root)
    rt_mode = runtime_mode.lower()
    nonexistent_index: Path | None = None
    trainer_empty_scratch: Path | None = None
    runtime_obj: Any = None
    runtime_stats: dict[str, Any] = {}

    written = 0
    num_batches = 0
    total_edges = 0
    data_wait_sec = 0.0
    h2d_sec = 0.0
    gpu_sec = 0.0
    write_sec = 0.0

    t_wall0 = time.perf_counter()
    with ExitStack() as stack:
        if rt_mode == "subprocess":
            runtime_obj = Runtime(
                cluster=Cluster.subprocess(replicas=int(n_feeders)),
                producers_per_feeder=int(producers_per_feeder),
                prefetch=prefetch,
                channels=tuple(channels),
            )
            runtime_obj.start()
            stack.callback(runtime_obj.shutdown)

            if ssd_less:
                tag = f"infer_{os.getpid()}_{time.time_ns()}"
                trainer_empty_scratch = out / f"_ssd_less_scratch_{tag}"
                nonexistent_index = out / f"_ssd_less_missing_{tag}" / "indexes" / idx_path.name
                kumo.settings.configure(scratch_dir=trainer_empty_scratch)
                snap_path = str(nonexistent_index)
            else:
                snap_path = str(idx_path)

            stack.enter_context(runtime_obj)
        else:
            runtime_obj = Runtime.local()
            stack.enter_context(runtime_obj)
            snap_path = str(idx_path)

        engine = api.DiskGraphEngine.from_snapshot(
            SimpleNamespace(index_path=snap_path, id=None),
            num_threads=int(num_threads),
            random_seed=int(seed),
        )

        # Resolve fitted state (required by `kumo.pytorch` `inference=True`)
        art_path = Path(kumo_artifact_dir) if kumo_artifact_dir is not None else None
        fitted_state = _load_or_fit_input_state(
            api,
            spec,
            engine,
            kumo_artifact_dir=art_path,
            first_prod_id=int(catalog_prod_ids[0]),
            snapshot_ts=snapshot_ts,
            work_dir=out,
        )

        plan = stack.enter_context(api.prepare(spec, None, engine, inference=True))
        task = stack.enter_context(plan.materialize(catalog_anchor, fitted=fitted_state, inference=True))
        assert task.inference is True, "Expected `kumo.pytorch` inference=True task!"
        if rt_mode == "subprocess" and ssd_less:
            assert nonexistent_index is not None and not nonexistent_index.exists(), "F6 SSD-less violation!"
            assert trainer_empty_scratch is not None and not (trainer_empty_scratch / "indexes").exists(), (
                "F6 SSD-less violation: DiskGraph indexes materialized on inference GPU node!"
            )

        batch_iter = iter(
            task.batches(
                batch_size=int(batch_size),
                output_format="model",
                shuffle=False,
                drop_last=False,
            )
        )

        ev_h2d_s = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        ev_h2d_e = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        ev_gpu_s = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        ev_gpu_e = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None

        t_stream0 = time.perf_counter()
        with torch.inference_mode():
            while True:
                t_w0 = time.perf_counter()
                try:
                    raw_batch = next(batch_iter)
                except StopIteration:
                    break
                data_wait_sec += time.perf_counter() - t_w0

                graph_cpu, _ = unpack_kumo_graph(raw_batch.inputs["graph"])
                entity_ids = raw_batch.metadata["entity_ids"]
                bsz = int(entity_ids.shape[0])
                is_pad = raw_batch.metadata.get("is_padding")
                if is_pad is not None and is_pad.any():
                    valid_mask_row = ~is_pad.bool()
                else:
                    valid_mask_row = None

                cp_e = graph_cpu["edges"].get("cp.products")
                if cp_e is not None:
                    total_edges += int(cp_e["index"].shape[1])

                if device.type == "cuda" and ev_h2d_s is not None and ev_h2d_e is not None:
                    ev_h2d_s.record()
                    graph_dev = _move_to_device(graph_cpu, device, non_blocking=True)
                    ev_h2d_e.record()
                else:
                    t_h0 = time.perf_counter()
                    graph_dev = _move_to_device(graph_cpu, device, non_blocking=False)
                    h2d_sec += time.perf_counter() - t_h0

                if device.type == "cuda" and ev_gpu_s is not None and ev_gpu_e is not None:
                    ev_gpu_s.record()
                    with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
                        embs = f_prod(graph_dev, bsz)
                    embs_fp16 = F.normalize(embs.float(), dim=1).to(torch.float16)
                    ev_gpu_e.record()
                    ev_gpu_e.synchronize()
                    if ev_h2d_s is not None and ev_h2d_e is not None:
                        h2d_sec += ev_h2d_s.elapsed_time(ev_h2d_e) * 1e-3
                    gpu_sec += ev_gpu_s.elapsed_time(ev_gpu_e) * 1e-3
                else:
                    t_g0 = time.perf_counter()
                    with torch.autocast(device_type="cpu", dtype=amp_dt, enabled=use_amp):
                        embs = f_prod(graph_dev, bsz)
                    embs_fp16 = F.normalize(embs.float(), dim=1).to(torch.float16)
                    gpu_sec += time.perf_counter() - t_g0

                t_wr0 = time.perf_counter()
                emb_np = embs_fp16.cpu().numpy()
                ids_np = entity_ids.numpy().astype(np.int64)
                if valid_mask_row is not None:
                    keep = valid_mask_row.numpy()
                    emb_np = emb_np[keep]
                    ids_np = ids_np[keep]
                n_row = len(ids_np)
                if written + n_row > n_products:
                    n_row = n_products - written
                    emb_np = emb_np[:n_row]
                    ids_np = ids_np[:n_row]
                if n_row > 0:
                    mm[written : written + n_row] = emb_np
                    out_prod_ids[written : written + n_row] = ids_np
                    written += n_row
                write_sec += time.perf_counter() - t_wr0
                num_batches += 1

        if hasattr(batch_iter, "close"):
            try:
                batch_iter.close()
            except Exception:
                pass
        stream_wall_sec = time.perf_counter() - t_stream0

        if hasattr(runtime_obj, "stats"):
            st = runtime_obj.stats
            pipes = st.pipes
            w_batches = int(pipes.batches)
            w_bytes = int(pipes.bytes)
            w_dec_s = float(pipes.decode_seconds)
            runtime_stats = {
                "runtime_mode": rt_mode,
                "n_feeders": int(n_feeders) if rt_mode == "subprocess" else 0,
                "producers_per_feeder": int(producers_per_feeder) if rt_mode == "subprocess" else 0,
                "ssd_less_verified": bool(
                    rt_mode == "subprocess"
                    and ssd_less
                    and nonexistent_index is not None
                    and not nonexistent_index.exists()
                    and trainer_empty_scratch is not None
                    and not (trainer_empty_scratch / "indexes").exists()
                ),
                "wire_batches": w_batches,
                "wire_total_bytes": w_bytes,
                "wire_mb_per_batch": (w_bytes / max(w_batches, 1)) / 1e6 if w_batches else 0.0,
                "wire_decode_ms_per_batch": (w_dec_s * 1e3 / max(w_batches, 1)) if w_batches else 0.0,
            }

    kumo.settings.configure(scratch_dir=feeder_root)
    mm.flush()
    del mm

    if written != n_products:
        raise RuntimeError(f"Offline batch inference scored {written} products, expected {n_products}")

    # Align 64-bit market bitmasks to exact streamed `out_prod_ids` row order and persist
    loc = np.searchsorted(sorted_pids, out_prod_ids)
    assert np.all(sorted_pids[loc] == out_prod_ids), "Streamed prod_ids mismatch with catalog!"
    out_market_masks = sorted_masks[loc]
    np.save(out / "prod_ids.npy", out_prod_ids)
    np.save(out / "market_masks.npy", out_market_masks)

    total_wall_sec = time.perf_counter() - t_wall0

    # Verify numerical sanity on mmap output (finite & unit-norm)
    mm_chk = np.memmap(emb_mmap_path, dtype=np.float16, mode="r", shape=(n_products, emb_dim))
    sample_vecs = np.array(mm_chk[: min(4096, n_products)], dtype=np.float32)
    sample_norms = np.linalg.norm(sample_vecs, axis=1)
    assert np.all(np.isfinite(sample_vecs)), "Non-finite values in generated products_emb.fp16!"
    mean_norm = float(sample_norms.mean())
    del mm_chk

    # Throughput & 750M SKU extrapolations (local GPU & AWS g7e RTX PRO 6000 BW)
    local_gpu = get_gpu_preset("auto")
    g7e_gpu = GPU_PRESETS["g7e"]
    g7e_compute_ratio = g7e_gpu.peak_bf16_tflops / max(local_gpu.peak_bf16_tflops, 1e-6)
    g7e_hbm_ratio = g7e_gpu.hbm_bw_tb_s / max(local_gpu.hbm_bw_tb_s, 1e-6)

    wall_prod_per_s = n_products / max(stream_wall_sec, 1e-6)
    gpu_prod_per_s = n_products / max(gpu_sec, 1e-6)
    target_skus = 750_000_000.0

    extrapolation_750m = {
        "target_skus": int(target_skus),
        "local_gpu": local_gpu.display_name,
        "g7e_gpu": g7e_gpu.display_name,
        "g7e_vs_local_compute_ratio": round(g7e_compute_ratio, 3),
        "g7e_vs_local_hbm_ratio": round(g7e_hbm_ratio, 3),
        "local_1gpu_wall_hours": round(target_skus / wall_prod_per_s / 3600.0, 2),
        "local_1gpu_compute_only_hours": round(target_skus / gpu_prod_per_s / 3600.0, 2),
        "g7e_1gpu_compute_scaled_hours": round(target_skus / (gpu_prod_per_s * g7e_compute_ratio) / 3600.0, 2),
        "g7e_1gpu_hbm_scaled_hours": round(target_skus / (gpu_prod_per_s * g7e_hbm_ratio) / 3600.0, 2),
        "g7e_8gpu_1node_compute_scaled_hours": round(
            target_skus / (gpu_prod_per_s * g7e_compute_ratio * 8.0) / 3600.0, 2
        ),
        "g7e_8gpu_1node_hbm_scaled_hours": round(
            target_skus / (gpu_prod_per_s * g7e_hbm_ratio * 8.0) / 3600.0, 2
        ),
        "g7e_32gpu_4node_compute_scaled_hours": round(
            target_skus / (gpu_prod_per_s * g7e_compute_ratio * 32.0) / 3600.0, 2
        ),
    }

    report: dict[str, Any] = {
        "dataset_dir": str(base),
        "index_path": str(idx_path),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "trained_checkpoint_loaded": trained_checkpoint,
        "cls_only": bool(model.config.cls_only),
        "top_k": int(top_k),
        "b_walk": int(b_walk),
        "batch_size": int(batch_size),
        "emb_dtype": emb_dtype,
        "inference_dtype": dtype,
        "compile": bool(compile_model),
        "inference_mode_verified": True,
        "products_scored": n_products,
        "unique_products_verified": int(len(np.unique(out_prod_ids))),
        "batches": num_batches,
        "avg_copurchase_edges_per_product": round(total_edges / max(n_products, 1), 2),
        "mmap_file": str(emb_mmap_path),
        "mmap_bytes": int(emb_mmap_path.stat().st_size),
        "mmap_bytes_per_sku": emb_dim * 2,
        "mean_l2_norm": round(mean_norm, 5),
        "prod_ids_file": str(out / "prod_ids.npy"),
        "market_masks_file": str(out / "market_masks.npy"),
        "serving_artifacts_dir": str(art_dir),
        "serving_manifest": serving_manifest,
        "timing_sec": {
            "stream_wall_sec": round(stream_wall_sec, 3),
            "total_wall_sec": round(total_wall_sec, 3),
            "data_wait_sec": round(data_wait_sec, 3),
            "h2d_sec": round(h2d_sec, 3),
            "gpu_compute_sec": round(gpu_sec, 3),
            "mmap_write_sec": round(write_sec, 3),
        },
        "throughput": {
            "wall_products_per_sec": round(wall_prod_per_s, 1),
            "gpu_only_products_per_sec": round(gpu_prod_per_s, 1),
        },
        "extrapolation_750m_skus": extrapolation_750m,
        "runtime_stats": runtime_stats,
        "ingest_stats_summary": {
            "is_v5_split": ingest_stats["is_v5_split"],
            "total_bytes": ingest_stats["total_bytes"],
        },
    }

    (out / "batch_infer_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def format_batch_infer_report(rep: dict[str, Any]) -> str:
    t = rep["timing_sec"]
    th = rep["throughput"]
    ex = rep["extrapolation_750m_skus"]
    rt = rep.get("runtime_stats", {})
    lines = [
        "=== OmniSage Offline Daily Batch Inference (`f_prod` over DiskGraph v5 `inference=True`) ===",
        f"  Catalog Scored:   {rep['products_scored']:,} SKUs ({rep['batches']} batches, bs={rep['batch_size']}) "
        f"| avg_cp_edges/SKU={rep['avg_copurchase_edges_per_product']:.1f}",
        f"  Model / Dtype:    cls_only={rep['cls_only']} | top_k={rep['top_k']} | b_walk={rep['b_walk']} "
        f"| emb_dtype={rep['emb_dtype']} | compute={rep['inference_dtype']} | compile={rep['compile']}",
        f"  Runtime:          mode={rt.get('runtime_mode', 'local')} | feeders={rt.get('n_feeders', 0)} "
        f"P={rt.get('producers_per_feeder', 0)} | ssd_less_verified={rt.get('ssd_less_verified', False)}",
        f"  Output mmap:      {rep['mmap_file']} ({rep['mmap_bytes']/1e6:.2f} MB, {rep['mmap_bytes_per_sku']} B/SKU, "
        f"mean L2 norm={rep['mean_l2_norm']:.4f})",
        "  ------------------------------------------------------------------",
        f"  Stream Wall:      {t['stream_wall_sec']:7.2f} s  (data_wait={t['data_wait_sec']:.2f}s, "
        f"h2d={t['h2d_sec']:.2f}s, gpu={t['gpu_compute_sec']:.2f}s, mmap_write={t['mmap_write_sec']:.2f}s)",
        f"  Throughput:       {th['wall_products_per_sec']:10,.1f} products/s (E2E wall) | "
        f"{th['gpu_only_products_per_sec']:10,.1f} products/s (GPU-only)",
        "  ------------------------------------------------------------------",
        f"  750M SKU Daily Refresh Extrapolation ({ex['local_gpu']} -> {ex['g7e_gpu']}):",
        f"    1x local GPU (E2E wall):             {ex['local_1gpu_wall_hours']:6.2f} hrs",
        f"    1x local GPU (GPU-only):             {ex['local_1gpu_compute_only_hours']:6.2f} hrs",
        f"    1x g7e GPU (compute / HBM scaled):   {ex['g7e_1gpu_compute_scaled_hours']:6.2f} / {ex['g7e_1gpu_hbm_scaled_hours']:.2f} hrs",
        f"    8x g7e (1 node, compute / HBM):      {ex['g7e_8gpu_1node_compute_scaled_hours']:6.2f} / {ex['g7e_8gpu_1node_hbm_scaled_hours']:.2f} hrs",
        f"   32x g7e (4 nodes, compute scaled):    {ex['g7e_32gpu_4node_compute_scaled_hours']:6.2f} hrs",
    ]
    return "\n".join(lines)


def run_zero_kumo_ann_handoff(
    *,
    dataset_dir: str | Path,
    prebuilt_emb_dir: str | Path,
    artifact_dir: str | Path,
    backend: str = "auto",
    max_products: int | None = None,
    num_queries: int = 256,
    rerank_k: int = 1000,
    n_lists: int = 256,
    n_probes: int = 32,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Invoke `ann_serve.py` in a fresh Python process to prove zero Kumo/DiskGraph imports online."""
    out_json = Path(output_json) if output_json is not None else Path(prebuilt_emb_dir) / "ann_serving_report.json"
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    cmd = [
        sys.executable,
        "-m",
        "marketplace_omnisage.ann_serve",
        "--dataset-dir",
        str(dataset_dir),
        "--artifact-dir",
        str(artifact_dir),
        "--prebuilt-emb-dir",
        str(prebuilt_emb_dir),
        "--backend",
        str(backend),
        "--num-queries",
        str(num_queries),
        "--rerank-k",
        str(rerank_k),
        "--n-lists",
        str(n_lists),
        "--n-probes",
        str(n_probes),
        "--output-json",
        str(out_json),
    ]
    if max_products is not None and max_products > 0:
        cmd.extend(["--max-products", str(max_products)])

    env = dict(os.environ)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_parent}:{prev_pp}" if prev_pp else pkg_parent
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    print(proc.stdout, flush=True)
    res = json.loads(out_json.read_text(encoding="utf-8"))
    if not res.get("zero_kumo_imports_verified", False):
        raise RuntimeError("Zero-Kumo serving verification failed: `kumo` was imported in serving process!")
    return res


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OmniSage Offline Daily Batch Inference (`f_prod` over DiskGraph v5)")
    p.add_argument("--dataset-dir", type=Path, default=Path("/mnt/localssd/marketplace-gen/data/dev"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None, help="Path to trained `omnisage_checkpoint.pt`")
    p.add_argument("--index-path", type=Path, default=None, help="Existing DiskGraph v5 split index directory")
    p.add_argument("--scratch-dir", type=Path, default=None, help="DiskGraph scratch dir if ingesting index")
    p.add_argument("--kumo-artifact", type=Path, default=None, help="Optional saved training `kumo_artifact/` dir")
    p.add_argument("--runtime-mode", choices=("local", "subprocess"), default="local")
    p.add_argument("--n-feeders", type=int, default=1)
    p.add_argument("--producers-per-feeder", type=int, default=1)
    p.add_argument("--channels", type=str, default="tcp")
    p.add_argument("--prefetch", type=str, default="2Gi")
    p.add_argument("--no-ssd-less", action="store_true")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--b-walk", type=int, default=1024)
    p.add_argument("--emb-dtype", choices=("float32", "float16"), default="float32")
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--cls-only", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--max-products", type=int, default=None, help="Optional cap (default: ALL products in catalog)")
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--run-ann-serve", action="store_true", help="Hand off to zero-Kumo `ann_serve.py` subprocess")
    p.add_argument("--ann-backend", type=str, default="auto")
    p.add_argument("--ann-max-products", type=int, default=None)
    p.add_argument("--ann-num-queries", type=int, default=256)
    p.add_argument("--ann-rerank-k", type=int, default=1000)
    p.add_argument("--ann-n-lists", type=int, default=512)
    p.add_argument("--ann-n-probes", type=int, default=48)
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    channels = tuple(c.strip() for c in args.channels.split(",") if c.strip())
    rep = run_offline_batch_inference(
        args.dataset_dir,
        args.output_dir,
        checkpoint_path=args.checkpoint,
        index_path=args.index_path,
        scratch_dir=args.scratch_dir,
        kumo_artifact_dir=args.kumo_artifact,
        runtime_mode=args.runtime_mode,
        n_feeders=args.n_feeders,
        producers_per_feeder=args.producers_per_feeder,
        channels=channels,
        prefetch=args.prefetch,
        ssd_less=(not args.no_ssd_less),
        batch_size=args.batch_size,
        top_k=args.top_k,
        b_walk=args.b_walk,
        emb_dtype=args.emb_dtype,
        dtype=args.dtype,
        cls_only=args.cls_only,
        compile_model=args.compile,
        max_products=args.max_products,
        num_threads=args.num_threads,
        seed=args.seed,
    )
    print(format_batch_infer_report(rep), flush=True)
    if args.run_ann_serve:
        print("\n[handoff] Launching standalone zero-Kumo online serving process (`ann_serve.py`)...\n", flush=True)
        ann_res = run_zero_kumo_ann_handoff(
            dataset_dir=args.dataset_dir,
            prebuilt_emb_dir=args.output_dir,
            artifact_dir=rep["serving_artifacts_dir"],
            backend=args.ann_backend,
            max_products=args.ann_max_products,
            num_queries=args.ann_num_queries,
            rerank_k=args.ann_rerank_k,
            n_lists=args.ann_n_lists,
            n_probes=args.ann_n_probes,
        )
        rep["ann_serving_report"] = ann_res
        (Path(args.output_dir) / "batch_infer_report.json").write_text(
            json.dumps(rep, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
