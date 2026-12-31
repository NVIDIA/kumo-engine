# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OmniSage Mode B / Mode A training & Roofline diagnostic CLI (Single-GPU A10G & `torchrun` DDP `g7e`)."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .ann_serve import format_ann_report, run_ann_serving_benchmark
from .contract import (
    KumoModeBDataLoader,
    ParquetModeBSanityLoader,
    ensure_v5_split_index,
    inspect_v5_index_stats,
    kumo_omnisage_api_available,
    make_synthetic_mode_b_batch,
)
from .model import (
    MarketplaceOmniSage,
    MarketplaceOmniSageConfig,
    build_optimizer,
    save_omnisage_checkpoint,
)
from .roofline import (
    ModeBWorkloadConfig,
    RooflineProfiler,
    compute_mode_b_roofline,
    get_feeder_preset,
    get_gpu_preset,
)

RUNG_DEFAULTS: dict[str, dict[str, Any]] = {
    "smoke": {"dataset_dir": "/mnt/localssd/marketplace-gen/data/smoke", "p_miss_feat": 0.0, "max_products": 24_000},
    "dev": {"dataset_dir": "/mnt/localssd/marketplace-gen/data/dev", "p_miss_feat": 0.0, "max_products": 150_000},
    "1tb": {"dataset_dir": "s3://kumo-omnisage/marketplace-1tb", "p_miss_feat": 0.25, "max_products": None},
    "10tb": {"dataset_dir": "s3://kumo-omnisage/marketplace-10tb", "p_miss_feat": 0.55, "max_products": None},
}


def _init_distributed() -> tuple[int, int, int, torch.device]:
    """Initialize `torchrun` DDP if launched with WORLD_SIZE > 1, else single-device."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        if world_size > 1 and not dist.is_initialized():
            dist.init_process_group(backend=backend)
        return rank, local_rank, world_size, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def _cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def _amp_dtype(dtype_str: str) -> tuple[bool, torch.dtype]:
    d = dtype_str.lower()
    if d == "bf16":
        return True, torch.bfloat16
    if d == "fp16":
        return True, torch.float16
    if d == "fp32":
        return False, torch.float32
    raise ValueError(f"Unsupported dtype {dtype_str!r}")


def _build_batch_iterator(args: argparse.Namespace, rank: int, world_size: int, total_steps: int):
    loader_choice = args.loader
    if loader_choice == "auto":
        loader_choice = (
            "kumo"
            if (
                (args.runtime_config is not None or args.index_path is not None or args.scratch_dir is not None)
                and kumo_omnisage_api_available()
            )
            else "parquet"
        )

    if loader_choice == "kumo":
        if not kumo_omnisage_api_available():
            raise RuntimeError(
                "`--loader kumo` requires `kumo.pytorch.api` with WalkSample/DrawNeighbors/DrawRows "
                "(PR 3+4 wheel). Pass `--loader parquet` or `--loader synthetic` for standalone runs."
            )
        default_scratch = (
            f"/mnt/localssd/omni-stack/scratch/{args.rung}_v5_f16"
            if args.emb_dtype == "float16"
            else f"/mnt/localssd/omni-stack/scratch/{args.rung}_v5"
        )
        scratch_dir = Path(args.scratch_dir or default_scratch)
        if args.index_path is not None:
            idx_path = Path(args.index_path)
            ingest_stats = inspect_v5_index_stats(idx_path, args.dataset_dir)
            # Feeder data_root is the parent of `indexes/` if index lives under `<root>/indexes/<uuid>`
            feeder_root = idx_path.parent.parent if idx_path.parent.name == "indexes" else scratch_dir
        else:
            idx_path, ingest_stats = ensure_v5_split_index(
                args.dataset_dir,
                scratch_dir,
                emb_dtype=args.emb_dtype,
                num_threads=args.num_threads,
                seed=args.seed,
            )
            feeder_root = scratch_dir

        channels = tuple(c.strip() for c in args.channels.split(",") if c.strip())
        kumo_loader = KumoModeBDataLoader(
            dataset_dir=args.dataset_dir,
            index_path=idx_path,
            feeder_scratch_dir=feeder_root,
            schedule_cache_dir=scratch_dir / "schedules",
            b_pair=args.b_pair,
            b_feat=args.b_feat,
            b_seq=args.b_seq,
            seq_len=args.seq_len,
            top_k=args.top_k,
            r_neg=args.r_neg,
            b_walk=args.b_walk,
            total_steps=args.schedule_steps or total_steps,
            seed=args.seed,
            num_threads=args.num_threads,
            emb_dtype=args.emb_dtype,
            runtime_mode=args.runtime_mode,
            n_feeders=args.n_feeders,
            producers_per_feeder=args.producers_per_feeder,
            prefetch=args.prefetch,
            channels=channels,
            ssd_less=(not args.no_ssd_less),
            no_graph=args.no_graph,
            pin_memory=torch.cuda.is_available(),
        )
        return "kumo", kumo_loader, ingest_stats

    if loader_choice == "synthetic":
        def _synth_iter():
            step = 0
            while True:
                yield make_synthetic_mode_b_batch(
                    b_pair=args.b_pair,
                    b_feat=args.b_feat,
                    b_seq=args.b_seq,
                    seq_len=args.seq_len,
                    top_k=args.top_k,
                    r_neg=args.r_neg,
                    n_roots=max(args.b_pair * 2 + args.b_feat + args.b_seq * 4, 256),
                    emb_dtype=args.emb_dtype,
                    seed=args.seed + rank * 997 + step,
                )
                step += 1

        return "synthetic", _synth_iter(), None

    rung_info = RUNG_DEFAULTS[args.rung]
    loader = ParquetModeBSanityLoader(
        args.dataset_dir,
        b_pair=args.b_pair,
        b_feat=args.b_feat,
        b_seq=args.b_seq,
        seq_len=args.seq_len,
        top_k=args.top_k,
        r_neg=args.r_neg,
        max_products=args.max_products or rung_info["max_products"],
        seed=args.seed,
        rank=rank,
        world_size=world_size,
        emb_dtype=args.emb_dtype,
        pin_memory=torch.cuda.is_available(),
    )
    return "parquet", iter(loader), None


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    rank, local_rank, world_size, device = _init_distributed()
    is_main = rank == 0
    try:
        torch.manual_seed(args.seed + rank)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # 1. Hardware presets & analytical Mode B Roofline SoL report
        gpu_hw = get_gpu_preset(args.hardware)
        feeder_hw = get_feeder_preset(args.feeder_preset)
        rung_meta = RUNG_DEFAULTS[args.rung]

        wire_emb_bytes = 2 if args.emb_dtype == "float16" else 4
        wl_cfg = ModeBWorkloadConfig(
            b_pair=args.b_pair,
            b_feat=args.b_feat,
            b_seq=args.b_seq,
            seq_len=args.seq_len,
            top_k=args.top_k,
            r_neg=args.r_neg,
            dtype=args.dtype,
            n_feeders=args.n_feeders,
            world_size=world_size,
            b_walk=args.b_walk,
            cls_only=args.cls_only,
            mode=args.mode,
            storage_mode=args.storage_mode,
            p_miss_feat=rung_meta["p_miss_feat"],
            wire_emb_bytes=wire_emb_bytes,
        )
        roofline = compute_mode_b_roofline(wl_cfg, gpu=gpu_hw, feeder=feeder_hw)
        if is_main:
            print(roofline.format_table(), flush=True)

        # 2. Build MarketplaceOmniSage model
        model_cfg = MarketplaceOmniSageConfig(
            max_neighbors=args.top_k,
            max_history=max(args.seq_len, 128),
            cls_only=args.cls_only,
            history_no_grad=(args.mode.upper() == "A"),
            ddp_all_gather_negatives=(world_size > 1),
        )
        raw_model = MarketplaceOmniSage(model_cfg).to(device)
        if args.compile:
            raw_model.f_prod = torch.compile(raw_model.f_prod, dynamic=True)
            raw_model.content_tower = torch.compile(raw_model.content_tower, dynamic=True)
            raw_model.user_tower = torch.compile(raw_model.user_tower, dynamic=True)

        model: torch.nn.Module = (
            DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=False)
            if world_size > 1
            else raw_model
        )
        total_steps = args.warmup_steps + args.steps
        optimizer, scheduler = build_optimizer(
            model,
            lr=args.lr,
            weight_decay=args.weight_decay,
            total_steps=total_steps,
            warmup_steps=args.warmup_steps,
        )
        use_amp, amp_dt = _amp_dtype(args.dtype)
        use_scaler = use_amp and amp_dt == torch.float16 and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        # 3. Data loader & non-blocking 5-timer profiler
        loader_used, batch_source, ingest_stats = _build_batch_iterator(args, rank, world_size, total_steps)
        out_dir = Path(args.output_dir) if args.output_dir else None
        if out_dir is not None and is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = (out_dir / "roofline_steps.jsonl") if (out_dir is not None and is_main) else None
        profiler = RooflineProfiler(
            roofline,
            gpu_hw,
            warmup_steps=args.warmup_steps,
            defer_steps=2,
            use_cuda=(device.type == "cuda"),
            jsonl_path=jsonl_path,
        )

        # 4. Training loop (zero CUDA syncs inside active step!)
        model.train()
        last_losses: dict[str, float] = {}
        loss_history: list[dict[str, Any]] = []
        runtime_stats: dict[str, Any] | None = None
        schedule_summary: dict[str, Any] | None = None

        from contextlib import nullcontext

        kumo_ctx = batch_source if isinstance(batch_source, KumoModeBDataLoader) else nullcontext(batch_source)
        with kumo_ctx as active_loader:
            if isinstance(active_loader, KumoModeBDataLoader):
                schedule_summary = active_loader.schedule_summary
                if is_main:
                    print(
                        f"[train] KumoModeBDataLoader active (runtime={args.runtime_mode}, "
                        f"n_feeders={args.n_feeders}, producers_per_feeder={args.producers_per_feeder}, "
                        f"batch_size={schedule_summary['batch_size']}, "
                        f"mean_pairs={schedule_summary['mean_pairs']:.1f}, "
                        f"mean_hist={schedule_summary['mean_hist_events']:.1f}, "
                        f"mean_fut={schedule_summary['mean_futures']:.1f})",
                        flush=True,
                    )
            for step in range(total_steps):
                profiler.begin_step(step)

                t_w0 = time.perf_counter()
                if isinstance(active_loader, KumoModeBDataLoader):
                    raw_batch, step_idx = active_loader.next_raw_batch()
                else:
                    cpu_batch = next(active_loader)
                profiler.record_data_wait((time.perf_counter() - t_w0) * 1e3)

                t_d0 = time.perf_counter()
                if isinstance(active_loader, KumoModeBDataLoader):
                    cpu_batch = active_loader.decode_raw_batch(raw_batch, step_idx)
                n_uniq_step = cpu_batch.num_roots
                # Recompute exact per-step FLOPs for the actual deduplicated N_uniq in this batch
                step_wl = ModeBWorkloadConfig(
                    b_pair=args.b_pair,
                    b_feat=args.b_feat,
                    b_seq=args.b_seq,
                    seq_len=args.seq_len,
                    top_k=args.top_k,
                    n_uniq=n_uniq_step,
                    r_neg=args.r_neg,
                    dtype=args.dtype,
                    n_feeders=args.n_feeders,
                    world_size=world_size,
                    b_walk=args.b_walk,
                    cls_only=args.cls_only,
                    mode=args.mode,
                    wire_emb_bytes=wire_emb_bytes,
                )
                step_flops_g = compute_mode_b_roofline(step_wl, gpu=gpu_hw, feeder=feeder_hw).total_flops_g
                profiler.record_decode((time.perf_counter() - t_d0) * 1e3)

                t_h0 = profiler.begin_h2d()
                batch = cpu_batch.to(device, non_blocking=(device.type == "cuda"))
                profiler.end_h2d(t_h0)

                t_g0 = profiler.begin_gpu()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
                    losses = model(batch)
                    loss = losses["total"]
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                scheduler.step()
                profiler.end_gpu(t_g0)

                # Avoid `.item()` sync on hot steps unless requested via --log-loss-every
                loss_val = None
                should_log = (
                    step == total_steps - 1
                    or device.type == "cpu"
                    or (args.log_loss_every > 0 and (step % args.log_loss_every == 0 or step == 0))
                )
                if should_log:
                    loss_val = float(loss.detach().item())
                    if not math.isfinite(loss_val):
                        raise FloatingPointError(f"Non-finite loss at step {step}: {loss_val}")
                    last_losses = {k: round(float(v.detach().item()), 5) for k, v in losses.items()}
                    loss_history.append({"step": step, **last_losses})

                profiler.end_step(n_uniq=n_uniq_step, step_flops_g=step_flops_g, loss_total=loss_val)

            if isinstance(active_loader, KumoModeBDataLoader):
                if out_dir is not None and is_main:
                    kumo_art_dir = active_loader.save_artifact(out_dir / "kumo_artifact")
                else:
                    kumo_art_dir = None
                active_loader.close_stream()
                runtime_stats = active_loader.get_runtime_stats()
            else:
                kumo_art_dir = None

        summary = profiler.summarize()
        result: dict[str, Any] = {
            "loader": loader_used,
            "runtime_mode": args.runtime_mode if loader_used == "kumo" else loader_used,
            "mode": args.mode.upper(),
            "cls_only": args.cls_only,
            "compile": args.compile,
            "emb_dtype": args.emb_dtype,
            "no_graph": args.no_graph,
            "rung": args.rung,
            "world_size": world_size,
            "last_losses": last_losses,
            "loss_history": loss_history,
            "roofline_summary": summary,
            "ingest_stats": ingest_stats,
            "schedule_summary": schedule_summary,
            "runtime_stats": runtime_stats,
        }

        if is_main:
            print("\n" + profiler.format_summary_table(), flush=True)
            if runtime_stats is not None:
                print(
                    f"  Runtime Stats: mode={runtime_stats['runtime_mode']} "
                    f"feeders={runtime_stats['n_feeders']} P={runtime_stats['producers_per_feeder']} "
                    f"ssd_less={runtime_stats['ssd_less_verified']} "
                    f"wire_mb/batch={runtime_stats.get('wire_mb_per_batch', 0.0):.2f} "
                    f"F23_wire_decode_ms/batch={runtime_stats.get('wire_decode_ms_per_batch', 0.0):.2f}",
                    flush=True,
                )
            if last_losses:
                print(f"  Final Step Losses: {last_losses}", flush=True)

            # 5. Save full checkpoint + export standalone serving artifacts & optional ANN evaluation
            if out_dir is not None:
                ckpt_path = save_omnisage_checkpoint(
                    raw_model,
                    out_dir / "omnisage_checkpoint.pt",
                    extra={
                        "rung": args.rung,
                        "emb_dtype": args.emb_dtype,
                        "dtype": args.dtype,
                        "top_k": args.top_k,
                        "b_walk": args.b_walk,
                        "kumo_artifact_dir": str(kumo_art_dir) if kumo_art_dir is not None else None,
                    },
                )
                result["checkpoint_path"] = str(ckpt_path)
                if kumo_art_dir is not None:
                    result["kumo_artifact_dir"] = str(kumo_art_dir)

            if out_dir is not None or args.eval_ann:
                art_dir = (out_dir / "serving_artifacts") if out_dir is not None else Path("/tmp/omnisage_serving_artifacts")
                manifest = raw_model.export_serving_artifacts(art_dir, export_torchscript=True, export_onnx=False)
                result["serving_artifacts"] = manifest
                print(f"\n[serve] Exported standalone serving artifacts to {art_dir}", flush=True)

                if args.eval_ann:
                    ann_res = run_ann_serving_benchmark(
                        args.dataset_dir,
                        artifact_dir=art_dir,
                        backend=args.ann_backend,
                        max_products=min(args.ann_max_products, rung_meta["max_products"] or args.ann_max_products),
                    )
                    result["ann_eval"] = ann_res
                    print("\n" + format_ann_report(ann_res), flush=True)

            if out_dir is not None:
                (out_dir / "run_report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

        return result
    finally:
        _cleanup_distributed(world_size)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OmniSage Mode B / Mode A Trainer + Roofline Diagnostic Suite")
    p.add_argument("--rung", choices=("smoke", "dev", "1tb", "10tb"), default="dev")
    p.add_argument("--dataset-dir", type=str, default=None, help="Override default dataset path for --rung")
    p.add_argument("--runtime-config", type=str, default=None, help="JSON config for proto/arch-04 disaggregated feeders")
    p.add_argument("--loader", choices=("auto", "kumo", "parquet", "synthetic"), default="auto")
    p.add_argument("--scratch-dir", type=str, default=None, help="Scratch dir for DiskGraph v5 index & schedules")
    p.add_argument("--index-path", type=str, default=None, help="Existing DiskGraph v5 split index path")
    p.add_argument("--runtime-mode", choices=("local", "subprocess"), default="local")
    p.add_argument("--producers-per-feeder", type=int, default=1)
    p.add_argument("--channels", type=str, default="tcp")
    p.add_argument("--prefetch", type=str, default="2Gi")
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--no-ssd-less", action="store_true", help="Disable F6 SSD-less non-existent path check in subprocess mode")
    p.add_argument("--no-graph", action="store_true", help="Ablation: strip copurchase walk edges in KumoModeBDataLoader")
    p.add_argument("--emb-dtype", choices=("float32", "float16"), default="float32")
    p.add_argument("--schedule-steps", type=int, default=None, help="Unique steps to build in Mode B schedule (loops if < total steps)")
    p.add_argument("--log-loss-every", type=int, default=0, help="Log loss every N steps (0 = final step only for zero hot-path sync)")
    p.add_argument("--mode", choices=("B", "A"), default="B", help="B=full end-to-end history grad; A=history-no-grad")
    p.add_argument("--b-pair", type=int, default=256)
    p.add_argument("--b-feat", type=int, default=256)
    p.add_argument("--b-seq", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--r-neg", type=int, default=256)
    p.add_argument("--b-walk", type=int, default=1024)
    p.add_argument("--cls-only", action="store_true", help="Fast CLS-only cross-attention in f_prod")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on f_prod and T")
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--hardware", type=str, default="auto", help="GPU preset: auto|a10g|l40s|g7e|h100")
    p.add_argument("--feeder-preset", type=str, default="i7ie.48xlarge")
    p.add_argument("--n-feeders", type=int, default=1)
    p.add_argument("--storage-mode", choices=("v5_split_pread", "v5_split_mmap", "v4_fused_mmap"), default="v5_split_pread")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-products", type=int, default=None, help="Cap loaded products in standalone parquet sanity mode")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--eval-ann", action="store_true", help="Export serving towers & run ANN serving benchmark after training")
    p.add_argument("--ann-backend", type=str, default="auto")
    p.add_argument("--ann-max-products", type=int, default=50_000)
    args = p.parse_args(argv)
    if args.dataset_dir is None:
        args.dataset_dir = RUNG_DEFAULTS[args.rung]["dataset_dir"]
    return args


def main() -> None:
    run_training(parse_args())


if __name__ == "__main__":
    main()
