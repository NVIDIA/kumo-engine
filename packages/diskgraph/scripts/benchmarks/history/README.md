<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DiskGraph History Modes Benchmark Suite

Workload generator, isolated-subprocess benchmark runner, GPU GNN training worker, and Speed-of-Light (SoL) calculator comparing `baseline`, `versions`, `event_table_ff`, and `event_table_sparse`.

## Layout

| File | Purpose |
|---|---|
| `gen_workload.py` | Streaming vectorized Negative-Binomial (`r=2`) audit generator (`--dataset-dir`/`--config` or `--synthetic-rows`), supporting `--base-state latest\|initial`, `--unified-audit`, and `--verify`. |
| `bench.py` | Isolated-subprocess orchestrator measuring 50 ms polled `peak_ssd_mb`, final SSD breakdown, `peak_rss_mb`, CPU%, `/proc/self/io`, warm & cold-NVMe sampling, TT-gen, GPU training, oracle check, and SoL efficiency. |
| `train_gpu.py` | CUDA/CPU PyTorch `HeteroGNN` worker with vectorized Arrow featurization, H2D transfers, and `torch.cuda.synchronize()` step/data-vs-compute timing. |
| `sol.py` | Analytical Speed-of-Light model for Storage, Build (1T/MT), and Cold-NVMe Sampling with optional `--probe-hw`. |
| `gen_itsm_cfp.py` | Vectorized 21-table / 37-FK enterprise ITSM Change-Failure-Prediction (CFP) generator with unified & per-table `sys_audit` (`--base-state latest\|initial`). |
| `itsm_bench.py` | End-to-end multi-table ITSM CFP benchmark comparing `baseline`, `versions` (on `initial`), `event_table_ff`, `event_table_ff_mutfk`, and `event_table_sparse_mutfk` with 3-hop HeteroGNN GPU training and optional cgroup RAM cap. |

## 1. Generate Workload

```bash
# Standalone synthetic (20 mutable cols + events fact table, latest base state):
python gen_workload.py --synthetic-rows 100000 --avg-mutations 10 --mut-col-frac 0.25 \
  --coedit-prob 0.15 --base-state latest --unified-audit --out-dir <data-dir>/synth_100k --verify

# Existing dataset directory (non-destructive; writes base_latest/ under --out-dir):
python gen_workload.py --dataset-dir <data-dir>/my_dataset --table accounts \
  --avg-mutations 10 --mut-col-frac 0.25 --base-state latest --out-dir <data-dir>/my_hist --verify
```

## 2. Run Benchmarks

```bash
python bench.py \
  --config <data-dir>/synth_100k/config.json \
  --history <data-dir>/synth_100k/history.json \
  --work-dir <work-dir>/run_100k \
  --modes baseline,versions,event_table_ff,event_table_sparse \
  --base-state latest --mem-budget-mb 512 \
  --cold-sampling --memory-max 1G --device auto \
  --sample-batches 200 --train-steps 100
```

## 3. Standalone SoL Analysis

```bash
python sol.py --probe-hw --workload <data-dir>/synth_100k/workload_meta.json \
  --measured <work-dir>/run_100k/results.json --ram-cap-gb 1.0
```

## 4. Multi-Table ITSM CFP Benchmark (21 Tables, Unified + Per-Table Audit)

```bash
# Latest base state (event_table modes + mutable FKs + 3-hop CFP GPU training):
python itsm_bench.py \
  --data-dir <data-dir>/itsm_scale10 --work-dir <work-dir>/itsm_latest \
  --scale 10 --base-state latest \
  --modes baseline,event_table_ff,event_table_ff_mutfk,event_table_sparse_mutfk \
  --cold-sampling --memory-max 2G --epochs 3 --steps-per-epoch 100 --verify-oracle

# Initial base state (includes PR #594 `versions` sidecar on per-table non-FK split):
python itsm_bench.py \
  --data-dir <data-dir>/itsm_scale1_init --work-dir <work-dir>/itsm_init \
  --scale 1 --base-state initial \
  --modes baseline,versions,event_table_ff,event_table_ff_mutfk \
  --epochs 3 --steps-per-epoch 100 --verify-oracle
```

## Metric Legend

- **`peak_ssd_mb`**: Peak SSD usage across `<work-dir>/<mode>` (index + event parquets + `TMPDIR` spill) polled every 50 ms during build.
- **`index_ssd_mb` / `versions_sidecar_mb` / `event_parquet_mb`**: Final on-disk footprint breakdown.
- **`peak_rss_mb` / `cpu_util_pct` / `ssd_read_mb` / `ssd_write_mb` / `ru_majflt`**: Isolated subprocess peak RAM, CPU%, `/proc/self/io` traffic, and major page faults.
- **Cold Sampling**: `POSIX_FADV_DONTNEED` eviction + optional `systemd-run --user --scope -p MemoryMax=<cap> -p MemorySwapMax=0`.
- **`gpu_peak_vram_mb` / `step_p50_ms` / `data_time_pct`**: Peak CUDA VRAM, synchronized step latency, and share of step in sampling + featurization + H2D vs GPU compute.
- **Oracle**: Cell-by-cell point-in-time match rate (`event_table_ff` `f=1` vs `versions`).
