# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive unit + A10G GPU smoke test suite for `marketplace_omnisage`."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from marketplace_omnisage.ann_serve import (
    MMapFP16VectorStore,
    detect_available_backends,
    format_ann_report,
    run_ann_serving_benchmark,
)
from marketplace_omnisage.contract import (
    ParquetModeBSanityLoader,
    make_synthetic_mode_b_batch,
)
from marketplace_omnisage.model import (
    CountMinSketch,
    MarketplaceOmniSage,
    MarketplaceOmniSageConfig,
    load_content_query_tower,
    load_user_query_tower,
    sampled_softmax,
)
from marketplace_omnisage.roofline import (
    FEEDER_PRESETS,
    GPU_PRESETS,
    ModeBWorkloadConfig,
    RooflineProfiler,
    compute_mode_b_roofline,
    get_gpu_preset,
)


def test_roofline_presets_and_scaling() -> None:
    g7e = GPU_PRESETS["g7e"]
    assert math.isclose(g7e.peak_bf16_tflops, 467.8, rel_tol=1e-6)
    assert math.isclose(g7e.hbm_bw_tb_s, 1.597, rel_tol=1e-6)
    i7ie = FEEDER_PRESETS["i7ie.48xlarge"]
    assert math.isclose(i7ie.nic_gbps, 200.0)
    assert math.isclose(i7ie.hw_iops, 5.2e6)
    assert math.isclose(i7ie.pread_iops, 3.5e6)
    assert math.isclose(i7ie.mmap_iops, 1.35e6)

    # Full Mode B vs --cls-only vs Mode A on g7e + 1->2->4 i7ie feeders
    base = ModeBWorkloadConfig(b_pair=1024, b_feat=512, b_seq=256, seq_len=64, top_k=50, world_size=8, n_feeders=1)
    rf_full = compute_mode_b_roofline(base, gpu="g7e", feeder="i7ie.48xlarge")
    rf_cls = compute_mode_b_roofline(ModeBWorkloadConfig(**{**base.__dict__, "cls_only": True}), gpu="g7e", feeder="i7ie.48xlarge")
    rf_mode_a = compute_mode_b_roofline(ModeBWorkloadConfig(**{**base.__dict__, "mode": "A"}), gpu="g7e", feeder="i7ie.48xlarge")
    rf_2f = compute_mode_b_roofline(ModeBWorkloadConfig(**{**base.__dict__, "n_feeders": 2}), gpu="g7e", feeder="i7ie.48xlarge")
    rf_4f = compute_mode_b_roofline(ModeBWorkloadConfig(**{**base.__dict__, "n_feeders": 4}), gpu="g7e", feeder="i7ie.48xlarge")

    assert rf_cls.flops_f_prod_g < rf_full.flops_f_prod_g * 0.45, "cls_only must cut f_prod FLOPs substantially"
    assert rf_mode_a.flops_f_prod_g < rf_full.flops_f_prod_g, "Mode A must reduce f_prod backward FLOPs"
    assert rf_4f.t_nvme_ms < rf_2f.t_nvme_ms < rf_full.t_nvme_ms, "More feeders must reduce T_nvme"
    print(f"[PASS] test_roofline_presets_and_scaling")
    print(
        f"       g7e 8-GPU Mode B full={rf_full.total_flops_g:.1f} GFLOPs (GPU SoL={rf_full.t_gpu_sol_ms:.2f} ms) | "
        f"cls_only={rf_cls.total_flops_g:.1f} GFLOPs (GPU SoL={rf_cls.t_gpu_sol_ms:.2f} ms) | "
        f"i7ie T_nvme: 1f={rf_full.t_nvme_ms:.2f}ms -> 2f={rf_2f.t_nvme_ms:.2f}ms -> 4f={rf_4f.t_nvme_ms:.2f}ms"
    )


def test_chunked_softmax_numerical_parity(device: torch.device) -> None:
    torch.manual_seed(7)
    Q, N, D = 96, 160, 64
    q = torch.randn(Q, D, device=device, requires_grad=True)
    p = torch.randn(Q, D, device=device, requires_grad=True)
    n = torch.randn(N, D, device=device, requires_grad=True)
    pos_ids = torch.randint(0, 500, (Q,), device=device)
    neg_ids = torch.randint(0, 500, (N,), device=device)
    self_ids = torch.randint(0, 500, (Q,), device=device)
    # Include known-positive pairs and neg_valid masking to test both paths identically
    known = (self_ids[:48], pos_ids[:48])
    neg_valid = torch.ones(N, dtype=torch.bool, device=device)
    neg_valid[-13:] = False
    cms = CountMinSketch(width=4096, depth=4).to(device)
    cms.observe(torch.cat([pos_ids, neg_ids]), sync_ddp=False)
    scale = 10.0

    # 1. Forced chunked softmax (chunk_size=19, direct_max_elements=0)
    loss_chunked = sampled_softmax(
        q,
        p,
        n,
        pos_ids,
        neg_ids,
        cms,
        scale=scale,
        chunk_size=19,
        direct_max_elements=0,
        self_ids=self_ids,
        known=known,
        neg_valid=neg_valid,
    )
    loss_chunked.backward()
    gq_c, gp_c, gn_c = q.grad.clone(), p.grad.clone(), n.grad.clone()

    # 2. Direct fused F.cross_entropy path (default direct_max_elements=8M, zero-sync known masking)
    qd = q.detach().clone().requires_grad_(True)
    pd = p.detach().clone().requires_grad_(True)
    nd = n.detach().clone().requires_grad_(True)
    loss_direct = sampled_softmax(
        qd,
        pd,
        nd,
        pos_ids,
        neg_ids,
        cms,
        scale=scale,
        chunk_size=19,
        self_ids=self_ids,
        known=known,
        neg_valid=neg_valid,
    )
    loss_direct.backward()

    # 3. Reference exact FP32 autograd softmax
    q2 = q.detach().clone().requires_grad_(True)
    p2 = p.detach().clone().requires_grad_(True)
    n2 = n.detach().clone().requires_grad_(True)
    pos_logit = (q2 * p2).sum(dim=1) * scale - cms.log_q(pos_ids)
    neg_logit = (q2 @ n2.T) * scale - cms.log_q(neg_ids)
    invalid = (
        (pos_ids[:, None] == neg_ids[None, :])
        | (self_ids[:, None] == neg_ids[None, :])
        | (~neg_valid[None, :])
    )
    # Apply exact known-pair mask: (self_ids[i], neg_ids[j]) in known
    kq, kp = known
    for i in range(Q):
        matches_q = kq == self_ids[i]
        if matches_q.any():
            known_p = kp[matches_q]
            invalid[i] |= (neg_ids[:, None] == known_p[None, :]).any(dim=1)
    logits = torch.cat([pos_logit[:, None], neg_logit.masked_fill(invalid, -torch.inf)], dim=1)
    loss_ref = -logits.log_softmax(dim=1)[:, 0].mean()
    loss_ref.backward()

    assert torch.allclose(loss_chunked, loss_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(gq_c, q2.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(gp_c, p2.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(gn_c, n2.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(loss_direct, loss_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(qd.grad, q2.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(pd.grad, p2.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(nd.grad, n2.grad, atol=1e-5, rtol=1e-4)
    print(
        f"[PASS] test_chunked_softmax_numerical_parity "
        f"(chunked_diff={abs(loss_chunked.item()-loss_ref.item()):.2e}, "
        f"direct_diff={abs(loss_direct.item()-loss_ref.item()):.2e})"
    )


def test_f_prod_rank_vs_argsort_parity_and_fp16(device: torch.device) -> None:
    """Verify exact numerical parity between zero-argsort `rank` scatter and `argsort` fallback."""
    for cls_only in (False, True):
        torch.manual_seed(19)
        cfg = MarketplaceOmniSageConfig(cls_only=cls_only, max_neighbors=12, max_history=32)
        model = MarketplaceOmniSage(cfg).to(device).eval()

        # Build variable-degree graph (0..16 neighbors, exceeding cap=12 to test clamping!)
        g = torch.Generator().manual_seed(23)
        n_roots, n_nodes = 64, 180
        img = torch.nn.functional.normalize(torch.randn(n_nodes, 512, generator=g), dim=1).to(device)
        txt = torch.nn.functional.normalize(torch.randn(n_nodes, 256, generator=g), dim=1).to(device)
        deg = torch.randint(0, 200, (n_nodes,), generator=g).to(device)
        src_l, dst_l, sc_l, rk_l = [], [], [], []
        for r in range(n_roots):
            k = (r * 5) % 17  # 0..16 neighbors including 0-neighbor roots and >cap=12 roots
            if k == 0:
                continue
            sc, _ = torch.sort(torch.rand(k, generator=g) * 10.0 + 0.1, descending=True)
            ds = torch.randint(0, n_nodes, (k,), generator=g)
            src_l.append(torch.full((k,), r, dtype=torch.long))
            dst_l.append(ds)
            sc_l.append(sc)
            rk_l.append(torch.arange(k, dtype=torch.long))
        # Shuffle edge order to confirm both paths are order-independent!
        e_src = torch.cat(src_l)
        e_dst = torch.cat(dst_l)
        e_sc = torch.cat(sc_l)
        e_rk = torch.cat(rk_l)
        perm = torch.randperm(e_src.numel(), generator=g)
        e_src, e_dst, e_sc, e_rk = e_src[perm].to(device), e_dst[perm].to(device), e_sc[perm].to(device), e_rk[perm].to(device)

        nodes_dict = {
            "products": {
                "ids": torch.arange(n_nodes, device=device),
                "features": {"img_emb": {"values": img}, "txt_emb": {"values": txt}, "degree": {"values": deg}},
            }
        }
        g_with_rank = {"nodes": nodes_dict, "edges": {"cp.products": {"index": torch.stack([e_src, e_dst]), "score": e_sc, "rank": e_rk}}}
        g_no_rank = {"nodes": nodes_dict, "edges": {"cp.products": {"index": torch.stack([e_src, e_dst]), "score": e_sc}}}

        with torch.no_grad():
            out_rank = model.f_prod(g_with_rank, n_roots)
            out_sort = model.f_prod(g_no_rank, n_roots)
        max_diff = (out_rank - out_sort).abs().max().item()
        assert torch.allclose(out_rank, out_sort, atol=1e-5, rtol=1e-5), (
            f"f_prod rank vs argsort mismatch (cls_only={cls_only}): max_diff={max_diff}"
        )

        # Also verify backward gradient parity
        model.train()
        model.zero_grad(set_to_none=True)
        model.f_prod(g_with_rank, n_roots).sum().backward()
        g_cls_rank = model.f_prod.cls.grad.clone()
        model.zero_grad(set_to_none=True)
        model.f_prod(g_no_rank, n_roots).sum().backward()
        g_cls_sort = model.f_prod.cls.grad.clone()
        grad_diff = (g_cls_rank - g_cls_sort).abs().max().item()
        assert torch.allclose(g_cls_rank, g_cls_sort, atol=1e-4, rtol=1e-4), (
            f"f_prod rank vs argsort grad mismatch (cls_only={cls_only}): grad_diff={grad_diff}"
        )
        print(f"[PASS] f_prod rank vs argsort parity (cls_only={cls_only}: fwd_diff={max_diff:.2e}, grad_diff={grad_diff:.2e})")

    # Verify native float16 embeddings work cleanly across bf16, fp16, and fp32 training modes
    b16 = make_synthetic_mode_b_batch(
        b_pair=32, b_feat=32, b_seq=16, seq_len=16, top_k=12, r_neg=32, n_roots=128, emb_dtype="float16", device=device
    )
    assert b16.graph["nodes"]["products"]["features"]["img_emb"]["values"].dtype == torch.float16
    assert b16.graph["nodes"]["products"]["features"]["txt_emb"]["values"].dtype == torch.float16
    model = MarketplaceOmniSage(MarketplaceOmniSageConfig(cls_only=True, max_neighbors=12, max_history=32)).to(device).train()
    for mode_name, use_amp, dt in [("fp32", False, torch.float32), ("bf16", device.type == "cuda", torch.bfloat16)]:
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dt, enabled=use_amp):
            loss = model(b16)["total"]
        assert torch.isfinite(loss).item()
        loss.backward()
    print("[PASS] native float16 embedding inputs verified under fp32 & bf16 autocast")


def test_model_modes_padding_empty_future_and_export(device: torch.device) -> None:
    # 1. Mode B (full) + Mode B (cls_only) + Mode A (history_no_grad)
    for label, cfg in [
        ("ModeB_full", MarketplaceOmniSageConfig(cls_only=False, history_no_grad=False, max_neighbors=16, max_history=32)),
        ("ModeB_cls_only", MarketplaceOmniSageConfig(cls_only=True, history_no_grad=False, max_neighbors=16, max_history=32)),
        ("ModeA_hist_nograd", MarketplaceOmniSageConfig(cls_only=False, history_no_grad=True, max_neighbors=16, max_history=32)),
    ]:
        torch.manual_seed(11)
        model = MarketplaceOmniSage(cfg).to(device).train()
        batch = make_synthetic_mode_b_batch(
            b_pair=64, b_feat=64, b_seq=16, seq_len=16, top_k=16, r_neg=64, n_roots=256, device=device
        )
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            losses = model(batch)
        assert all(torch.isfinite(v).item() for v in losses.values()), f"Non-finite loss in {label}: {losses}"
        losses["total"].backward()
        assert model.f_prod.cls.grad is not None and torch.isfinite(model.f_prod.cls.grad).all()
        assert model.content_tower.g_txt[0].weight.grad is not None
        assert model.user_tower.output.weight.grad is not None
        print(f"[PASS] {label}: total={losses['total'].item():.4f} (pair={losses['pair'].item():.3f}, feat={losses['feature'].item():.3f}, next={losses['next'].item():.3f}, fut={losses['future'].item():.3f})")

    # 2. Empty future-batch NaN guard
    model = MarketplaceOmniSage(MarketplaceOmniSageConfig(max_neighbors=16, max_history=32)).to(device).train()
    empty_fut_batch = make_synthetic_mode_b_batch(
        b_pair=32, b_feat=32, b_seq=16, seq_len=16, top_k=8, r_neg=32, n_roots=128, empty_future=True, device=device
    )
    losses_ef = model(empty_fut_batch)
    assert math.isfinite(losses_ef["total"].item()) and losses_ef["future"].item() == 0.0
    losses_ef["total"].backward()
    print("[PASS] empty_future NaN guard verified (future=0.0, finite backward)")

    # 3. DDP `is_padding` filter exact invariance
    model.eval()
    base_b = make_synthetic_mode_b_batch(
        b_pair=32, b_feat=32, b_seq=16, seq_len=16, top_k=8, r_neg=32, n_roots=128, device=device
    )
    # Append 8 dummy padded rows to pairs, features, and sequences marked is_padding=True
    pad_b = make_synthetic_mode_b_batch(
        b_pair=32, b_feat=32, b_seq=16, seq_len=16, top_k=8, r_neg=32, n_roots=128, device=device
    )
    q0, p0 = pad_b.pairs["cp"]
    pad_b.pairs["cp"] = (
        torch.cat([q0, torch.zeros(8, dtype=torch.long, device=device)]),
        torch.cat([p0, torch.ones(8, dtype=torch.long, device=device)]),
    )
    pad_b.pair_is_padding = {
        "cp": torch.cat([torch.zeros(len(q0), dtype=torch.bool, device=device), torch.ones(8, dtype=torch.bool, device=device)])
    }
    pad_b.features = torch.cat([pad_b.features, torch.zeros(8, dtype=torch.long, device=device)])
    pad_b.feature_is_padding = torch.cat(
        [torch.zeros(32, dtype=torch.bool, device=device), torch.ones(8, dtype=torch.bool, device=device)]
    )
    pad_b.history = torch.cat([pad_b.history, torch.zeros((8, 16), dtype=torch.long, device=device)], dim=0)
    pad_b.future = torch.cat([pad_b.future, torch.zeros(8, dtype=torch.long, device=device)], dim=0)
    pad_b.sequence_is_padding = torch.cat(
        [torch.zeros(16, dtype=torch.bool, device=device), torch.ones(8, dtype=torch.bool, device=device)]
    )
    with torch.no_grad():
        l_base = model(base_b)["total"].item()
        l_pad = model(pad_b)["total"].item()
    assert math.isclose(l_base, l_pad, rel_tol=1e-5, abs_tol=1e-5), f"Padding leaked into loss: {l_base} vs {l_pad}"
    print(f"[PASS] is_padding filter exact invariance verified (diff={abs(l_base-l_pad):.2e})")

    # 4. Decoupled standalone serving artifact export + reload parity
    with tempfile.TemporaryDirectory() as tmp:
        manifest = model.export_serving_artifacts(tmp, export_torchscript=True, export_onnx=False)
        u_loaded = load_user_query_tower(tmp, device=device)
        c_loaded = load_content_query_tower(tmp, device=device)
        u_ts = torch.jit.load(manifest["artifacts"]["user_query_tower_ts"], map_location="cpu")
        t_ts = torch.jit.load(manifest["artifacts"]["content_text_tower_ts"], map_location="cpu")

        x_hist = torch.randn(4, 12, 256, device=device)
        x_val = torch.ones(4, 12, dtype=torch.bool, device=device)
        x_txt = torch.randn(4, 256, device=device)
        with torch.no_grad():
            assert torch.allclose(model.user_tower.encode_user(x_hist, x_val), u_loaded.encode_user(x_hist, x_val), atol=1e-6)
            assert torch.allclose(model.content_tower.encode_text(x_txt), c_loaded.encode_text(x_txt), atol=1e-6)
            u_cpu_ref = load_user_query_tower(tmp, device="cpu").encode_user(x_hist.cpu(), x_val.cpu())
            c_cpu_ref = load_content_query_tower(tmp, device="cpu").encode_text(x_txt.cpu())
            assert torch.allclose(u_cpu_ref, u_ts(x_hist.cpu(), x_val.cpu()), atol=1e-6)
            assert torch.allclose(c_cpu_ref, t_ts(x_txt.cpu()), atol=1e-6)
            assert torch.allclose(u_loaded.encode_user(x_hist, x_val).cpu(), u_ts(x_hist.cpu(), x_val.cpu()), atol=1e-4)
    print("[PASS] export_serving_artifacts (.pt + TorchScript .ts) exact reload parity verified")


def test_profiler_and_real_smoke_data(device: torch.device) -> None:
    smoke_dir = Path("/mnt/localssd/marketplace-gen/data/smoke")
    loader = ParquetModeBSanityLoader(
        smoke_dir, b_pair=128, b_feat=128, b_seq=32, seq_len=32, top_k=25, r_neg=128, max_products=24_000
    )
    gpu_hw = get_gpu_preset("auto")
    wl = ModeBWorkloadConfig(b_pair=128, b_feat=128, b_seq=32, seq_len=32, top_k=25, r_neg=128, dtype="bf16", cls_only=True)
    rf = compute_mode_b_roofline(wl, gpu=gpu_hw, feeder="local_nvme")
    model = MarketplaceOmniSage(MarketplaceOmniSageConfig(max_neighbors=25, max_history=64, cls_only=True)).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    with tempfile.TemporaryDirectory() as tmp:
        jsonl = Path(tmp) / "steps.jsonl"
        prof = RooflineProfiler(rf, gpu_hw, warmup_steps=2, defer_steps=2, use_cuda=(device.type == "cuda"), jsonl_path=jsonl)
        for step in range(6):
            prof.begin_step(step)
            b_cpu = loader.sample_batch()
            t_h = prof.begin_h2d()
            b = b_cpu.to(device, non_blocking=(device.type == "cuda"))
            prof.end_h2d(t_h)
            t_g = prof.begin_gpu()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model(b)["total"]
            loss.backward()
            opt.step()
            prof.end_gpu(t_g)
            prof.end_step(n_uniq=b.num_roots)
        summary = prof.summarize()
        lines = jsonl.read_text().strip().splitlines()
        assert len(lines) == 6, f"Expected 6 JSONL records, got {len(lines)}"
        assert summary["measured_steps"] == 4
        assert summary["median_ms"]["t_gpu_cuda_event_ms"] > 0.0
        print(f"[PASS] RooflineProfiler 2-step deferred CUDA event ring + JSONL verified "
              f"(GPU={summary['median_ms']['t_gpu_cuda_event_ms']:.2f} ms, MFU={summary['efficiency_pct']['gpu_mfu_pct']:.1f}%)")


def test_ann_serving_on_dev() -> None:
    dev_dir = Path("/mnt/localssd/marketplace-gen/data/dev")
    res = run_ann_serving_benchmark(
        dev_dir,
        backend="auto",
        max_products=50_000,
        num_queries=128,
        rerank_k=1000,
        n_lists=256,
        n_probes=32,
    )
    assert res["market_bitmask_64bit"]["ineligible_leaks"] == 0, "64-bit bitmask filter leaked ineligible items!"
    assert res["recall_vs_exact"]["stage2_mmap_rerank_recall@50"] > 0.80, "Stage-2 mmap rerank recall unexpectedly low"
    assert res["cold_start_upsert"]["recall@10"] > 0.90, "Cold-start g(content) upsert recall unexpectedly low"
    assert res["live_clip_queries"]["dept_hit_rate@5"] >= 0.65, "Live English CLIP search dept hit rate unexpectedly low"
    print(format_ann_report(res))
    print("[PASS] test_ann_serving_on_dev verified")


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running marketplace_omnisage verification suite on device={device} | backends={detect_available_backends()}\n")
    test_roofline_presets_and_scaling()
    test_chunked_softmax_numerical_parity(device)
    test_f_prod_rank_vs_argsort_parity_and_fp16(device)
    test_model_modes_padding_empty_future_and_export(device)
    test_profiler_and_real_smoke_data(device)
    test_ann_serving_on_dev()
    print("\nALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
