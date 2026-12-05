#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU-accelerated PyTorch HeteroGNN training worker for DiskGraph history benchmarks."""
from __future__ import annotations

import json
import os
import resource
import statistics
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


def _proc_io_read_bytes() -> int:
    try:
        for ln in Path("/proc/self/io").read_text(encoding="utf-8").splitlines():
            if ln.startswith("read_bytes:"):
                return int(ln.split(":", 1)[1].strip())
    except OSError:
        pass
    return 0


def _dict_hash_col(col: pa.Array, vocab_size: int = 1024) -> np.ndarray:
    """Fast vectorized string/binary hashing via Arrow dictionary encoding (O(unique_vals))."""
    if len(col) == 0:
        return np.zeros(0, dtype=np.int64)
    enc = pc.dictionary_encode(col)
    uniq, mod = enc.dictionary.to_pylist(), max(1, vocab_size - 1)
    lut = np.array([0 if v is None else (zlib.crc32(v if isinstance(v, (bytes, bytearray)) else str(v).encode("utf-8")) % mod) + 1 for v in uniq], dtype=np.int64)
    idx = enc.indices.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    out = np.zeros(len(idx), dtype=np.int64)
    if len(lut):
        m = idx >= 0
        out[m] = lut[idx[m]]
    return out


def featurize_arrow_table(table: pa.Table, vocab_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Arrow -> (float32 num_mat, int64 cat_mat) with zero per-row Python loops."""
    n, nums, cats = table.num_rows, [], []
    for field in table.schema:
        col, dt = table.column(field.name).combine_chunks(), field.type
        if pa.types.is_floating(dt) or pa.types.is_integer(dt) or pa.types.is_boolean(dt):
            a = np.nan_to_num(col.cast(pa.float32(), safe=False).fill_null(0.0).to_numpy(zero_copy_only=False).astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
            nums.append(np.sign(a) * np.log1p(np.abs(a)))
        elif pa.types.is_timestamp(dt) or pa.types.is_date(dt):
            ic = col.cast(pa.int32()).cast(pa.int64()) if pa.types.is_date32(dt) else col.cast(pa.int64(), safe=False)
            a = ic.fill_null(0).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            nums.append(np.sign(a) * np.log1p(np.abs(a)))
        elif pa.types.is_string(dt) or pa.types.is_large_string(dt) or pa.types.is_string_view(dt) or pa.types.is_binary(dt):
            cats.append(_dict_hash_col(col, vocab_size=vocab_size))
        elif pa.types.is_list(dt) or pa.types.is_large_list(dt):
            nums.append(np.log1p(np.maximum(pc.list_value_length(col).fill_null(0).cast(pa.float32(), safe=False).to_numpy(zero_copy_only=False).astype(np.float32, copy=False), 0.0)))
    nm = np.ascontiguousarray(np.stack(nums, axis=1), dtype=np.float32) if nums else np.zeros((n, 1), dtype=np.float32)
    cm = np.ascontiguousarray(np.stack(cats, axis=1), dtype=np.int64) if cats else np.zeros((n, 0), dtype=np.int64)
    return nm, cm


def _extract_target(obj: Any, b_len: int) -> np.ndarray:
    col = obj.column(0) if isinstance(obj, pa.RecordBatch) else (obj.combine_chunks() if isinstance(obj, pa.ChunkedArray) else obj)
    if isinstance(col, pa.Array) and (pa.types.is_floating(col.type) or pa.types.is_integer(col.type) or pa.types.is_boolean(col.type)):
        a = col.cast(pa.float32(), safe=False).fill_null(0.0).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        return np.ascontiguousarray(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
    return np.zeros((b_len,), dtype=np.float32)


def _build_plan(dg, engine, ent: str, fact: str | None, evt: str, ev_fanout: int) -> tuple[dict[str, str | None], Any, bool]:
    rev_ev = rev_f = fwd_f = None
    for r in json.loads(engine.get_type_mapping()).get("edge_relations") or []:
        s, d, n = r["src_type"], r["dst_type"], r["name"]
        if s == ent and d == evt and rev_ev is None: rev_ev = n
        if fact and s == ent and d == fact and rev_f is None: rev_f = n
        if fact and s == fact and d == ent and fwd_f is None: fwd_f = n
    rels = {"rev_events": rev_ev, "rev_fact": rev_f, "fwd_fact": fwd_f}
    if hasattr(dg, "FanoutSpec") and hasattr(dg, "SamplingOptions"):
        l0 = {**({rev_ev: dg.FanoutSpec(ev_fanout, "temporal_most_recent", "reject_plan")} if rev_ev else {}),
              **({rev_f: dg.FanoutSpec(4, "temporal_most_recent", "uniform_fallback")} if rev_f else {})}
        ls = ([dg.LayerSpec(fanouts=l0, default_fanout=None)] if l0 else []) + (
            [dg.LayerSpec(fanouts={fwd_f: dg.FanoutSpec(1, "temporal_most_recent", "uniform_fallback")}, default_fanout=None)] if fwd_f else [])
        return rels, dg.SamplingPlan(ls), True
    l0d = {**({rev_ev: {"fanout": ev_fanout, "mode": "temporal_most_recent", "absent_key_policy": "reject_plan"}} if rev_ev else {}),
           **({rev_f: {"fanout": 4, "mode": "temporal_most_recent", "absent_key_policy": "uniform_fallback"}} if rev_f else {})}
    ld = ([{"fanouts": l0d, "default_fanout": None}] if l0d else []) + (
        [{"fanouts": {fwd_f: {"fanout": 1, "mode": "temporal_most_recent", "absent_key_policy": "uniform_fallback"}}, "default_fanout": None}] if fwd_f else [])
    return rels, json.dumps({"layers": ld}), False


def run_train_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Run GPU/CPU HeteroGNN training over DiskGraph RuntimeIndex with CUDA-synced timing."""
    import diskgraph
    import torch
    import torch.nn as nn

    mode, mf_p, idx_dir = payload["mode"], payload["runtime_manifest_path"], payload["index_dir"]
    ent, fact, evt = payload["entity_table"], payload["fact_table"], f"{payload['entity_table']}{payload['table_suffix']}"
    bs, steps, epochs = int(payload["batch_size"]), int(payload.get("train_steps", 0)), int(payload.get("epochs", 0))
    max_steps_ep = int(payload.get("max_steps_per_epoch", 0))
    seed, nthr = int(payload["seed"]), payload.get("num_threads")
    req_dev = str(payload.get("device", "auto")).lower()

    torch.manual_seed(seed)
    if req_dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")
    device = torch.device("cuda" if (req_dev == "cuda" or (req_dev == "auto" and torch.cuda.is_available())) else "cpu")
    is_cuda = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(device) if is_cuda else None

    probe = diskgraph.SamplerEngine(idx_dir, random_seed=seed, num_threads=nthr)
    ev_fanout = 4 if mode == "event_table_sparse" else 1
    rels, plan, use_native = _build_plan(diskgraph, probe, ent, fact, evt, ev_fanout)
    del probe

    rt = diskgraph.RuntimeIndex(mf_p, rnd_seed=seed, num_threads=nthr)
    stage = "train"
    if rt.stage_size(stage) == 0:
        stage = next((k for k, v in (json.loads(Path(mf_p).read_text(encoding="utf-8")).get("stages") or {}).items() if int(v.get("row_count", 0)) > 0), "train")

    vocab_size, emb_dim, hid = 1024, 16, 128

    class TableEnc(nn.Module):
        def __init__(self, nn_: int, nc_: int):
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(vocab_size, emb_dim) for _ in range(nc_)])
            self.net = nn.Sequential(nn.Linear(nn_ + nc_ * emb_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU())
        def forward(self, xn: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
            return self.net(torch.cat([xn, *[e(xc[:, j]) for j, e in enumerate(self.embs)]], dim=1))

    class HeteroGNN(nn.Module):
        def __init__(self, tables: list[str]):
            super().__init__()
            self.tables, self.encs = tables, nn.ModuleDict()
            self.head = nn.Sequential(nn.Linear(hid * len(tables), hid), nn.LayerNorm(hid), nn.GELU(), nn.Linear(hid, hid // 2), nn.GELU(), nn.Linear(hid // 2, 1))
        def ensure(self, ext: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], opt: torch.optim.Optimizer) -> None:
            for t, (nm, cm, _) in ext.items():
                if t not in self.encs and nm.shape[0] > 0:
                    self.encs[t] = TableEnc(nm.shape[1], cm.shape[1]).to(device)
                    opt.add_param_group({"params": self.encs[t].parameters()})
        def forward(self, b_len: int, feats: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> torch.Tensor:
            pooled = []
            for t in self.tables:
                if t in feats and t in self.encs and feats[t][0].shape[0] > 0:
                    xn, xc, si = feats[t]
                    h = self.encs[t](xn, xc)
                    agg = torch.zeros((b_len, hid), device=h.device, dtype=h.dtype).index_add_(0, si, h)
                    cnt = torch.zeros((b_len, 1), device=h.device, dtype=h.dtype).index_add_(0, si, torch.ones((si.shape[0], 1), device=h.device, dtype=h.dtype))
                    pooled.append(agg / cnt.clamp(min=1.0))
                else:
                    pooled.append(torch.zeros((b_len, hid), device=device))
            return self.head(torch.cat(pooled, dim=1)).squeeze(-1)

    target_tables = [ent] + ([evt] if rels["rev_events"] else []) + ([fact] if (rels["rev_fact"] and fact) else [])
    model = HeteroGNN(target_tables).to(device)
    opt, loss_fn = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4), nn.MSELoss()
    _f = lambda o, k, d=None: o.get(k, d) if isinstance(o, dict) else getattr(o, k, d)

    def _extract(batch) -> tuple[int, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray]:
        task = _f(batch, "task")
        b_len, bdict, raw = len(_f(task, "seed_node_ids")), _f(_f(batch, "graphs")["main"], "batch_dict"), _f(batch, "raw_features") or {}
        ext = {}
        for t in target_tables:
            rbs = _f(raw.get(t), "record_batches") if raw.get(t) is not None else None
            if not rbs: continue
            tbl = pa.Table.from_batches(rbs)
            nm, cm = featurize_arrow_table(tbl, vocab_size=vocab_size)
            bi = bdict.get(t) if isinstance(bdict, dict) else None
            si = bi.to_numpy(zero_copy_only=False).astype(np.int64, copy=False) if bi is not None else (np.arange(tbl.num_rows, dtype=np.int64) % max(b_len, 1))
            if (m := min(len(si), nm.shape[0])) > 0:
                ext[t] = (nm[:m], cm[:m], np.ascontiguousarray(np.clip(si[:m], 0, max(b_len - 1, 0)), dtype=np.int64))
        return b_len, ext, _extract_target(_f(task, "target"), b_len)

    def _to_dev(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(a).to(device)

    epoch_metrics: list[dict[str, Any]] = []
    step_ms: list[float] = []
    data_ms: list[float] = []
    completed = tot_samp = 0
    final_loss = 0.0

    def _make_iter(ep_idx: int):
        if use_native:
            it, _ = rt.iter(diskgraph.SamplingOptions(stage=stage, batch_size=bs, sampling_plan=plan, shuffle=True, rnd_seed=seed, epoch=ep_idx, drop_last=False, fused=True, entity_node_type=ent))
        else:
            it, _ = rt.iter(stage=stage, batch_size=bs, sampling_plan=plan, num_workers=1, worker_id=0, shuffle=True, rnd_seed=seed, epoch=ep_idx, drop_last=False, fused=True, entity_node_type=ent)
        return iter(it)

    if epochs > 0:
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        t_all0 = time.perf_counter()
        for ep in range(epochs):
            it_iter = _make_iter(ep)
            ep_steps = ep_samps = 0
            ep_step_ms: list[float] = []
            ep_data_ms: list[float] = []
            io0 = _proc_io_read_bytes()
            flt0 = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
            t_ep0 = time.perf_counter()
            while max_steps_ep <= 0 or ep_steps < max_steps_ep:
                td0 = time.perf_counter()
                try: batch = next(it_iter)
                except StopIteration: break
                b_len, ext_np, y_np = _extract(batch)
                if b_len == 0: continue
                model.ensure(ext_np, opt)
                td1 = time.perf_counter()
                if is_cuda: torch.cuda.synchronize(device)
                tc0 = time.perf_counter()
                feats = {t: (_to_dev(nm), _to_dev(cm), _to_dev(si)) for t, (nm, cm, si) in ext_np.items()}
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(b_len, feats), _to_dev(y_np))
                loss.backward(); opt.step()
                if is_cuda: torch.cuda.synchronize(device)
                tc1 = time.perf_counter()
                final_loss = float(loss.detach().item())
                dm, cm_ = (td1 - td0) * 1000.0, (tc1 - tc0) * 1000.0
                ep_steps += 1; ep_samps += b_len
                ep_data_ms.append(dm); ep_step_ms.append(dm + cm_)
                data_ms.append(dm); step_ms.append(dm + cm_)
            ep_wall = time.perf_counter() - t_ep0
            io1 = _proc_io_read_bytes()
            flt1 = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
            ep_tot = sum(ep_step_ms)
            completed += ep_steps; tot_samp += ep_samps
            epoch_metrics.append({
                "epoch": ep + 1, "steps": ep_steps, "samples": ep_samps,
                "wall_s": round(ep_wall, 4),
                "steps_per_s": round(ep_steps / ep_wall, 2) if ep_wall > 0 else 0.0,
                "samples_per_s": round(ep_samps / ep_wall, 1) if ep_wall > 0 else 0.0,
                "p50_ms": round(float(np.percentile(ep_step_ms, 50)), 3) if ep_step_ms else 0.0,
                "p95_ms": round(float(np.percentile(ep_step_ms, 95)), 3) if ep_step_ms else 0.0,
                "data_pct": round(100.0 * sum(ep_data_ms) / ep_tot, 1) if ep_tot > 0 else 0.0,
                "ssd_read_mb": round(max(0, io1 - io0) / (1024.0**2), 2),
                "majflt": max(0, flt1 - flt0),
            })
        ws = time.perf_counter() - t_all0
    else:
        warmup, total_run = 3, 3 + steps
        epoch = step_idx = 0
        t_loop0 = None
        while step_idx < total_run:
            it_iter = _make_iter(epoch); epoch += 1; had = False
            while step_idx < total_run:
                td0 = time.perf_counter()
                try: batch = next(it_iter)
                except StopIteration: break
                had = True
                b_len, ext_np, y_np = _extract(batch)
                if b_len == 0: continue
                model.ensure(ext_np, opt)
                td1 = time.perf_counter()
                if is_cuda: torch.cuda.synchronize(device)
                tc0 = time.perf_counter()
                feats = {t: (_to_dev(nm), _to_dev(cm), _to_dev(si)) for t, (nm, cm, si) in ext_np.items()}
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(b_len, feats), _to_dev(y_np))
                loss.backward(); opt.step()
                if is_cuda: torch.cuda.synchronize(device)
                tc1 = time.perf_counter()
                final_loss = float(loss.detach().item()); step_idx += 1
                if step_idx == warmup:
                    if is_cuda: torch.cuda.reset_peak_memory_stats(device)
                    t_loop0 = time.perf_counter()
                elif step_idx > warmup:
                    completed += 1; tot_samp += b_len
                    dm, cm_ = (td1 - td0) * 1000.0, (tc1 - tc0) * 1000.0
                    data_ms.append(dm); step_ms.append(dm + cm_)
            if not had: break
        ws = (time.perf_counter() - t_loop0) if t_loop0 is not None else (sum(step_ms) / 1000.0)

    tot_ms = sum(step_ms)
    return {
        "mode": mode, "stage": stage, "event_fanout": ev_fanout,
        "train_device": str(device), "gpu_name": gpu_name,
        "gpu_peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0**2), 2) if is_cuda else 0.0,
        "epochs": epochs, "epoch_metrics": epoch_metrics,
        "train_steps_completed": completed, "train_total_samples": tot_samp, "train_wall_s": round(ws, 4),
        "train_steps_per_s": round(completed / ws, 2) if ws > 0 else 0.0,
        "train_samples_per_s": round(tot_samp / ws, 1) if ws > 0 else 0.0,
        "step_p50_ms": round(float(np.percentile(step_ms, 50)), 3) if step_ms else 0.0,
        "step_p95_ms": round(float(np.percentile(step_ms, 95)), 3) if step_ms else 0.0,
        "train_avg_step_ms": round(statistics.mean(step_ms), 3) if step_ms else 0.0,
        "data_time_pct": round(100.0 * sum(data_ms) / tot_ms, 1) if tot_ms > 0 else 0.0,
        "train_final_loss": round(final_loss, 6),
    }
