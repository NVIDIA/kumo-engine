<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DiskGraph History Modes Benchmark & Speed-of-Light (SoL) Suite

Reproducible workload generator, warm + cold-NVMe benchmark harness, and first-principles Speed-of-Light (SoL) calculator comparing DiskGraph history modes:

- `baseline` — plain ingest without temporal history
- `versions` — sidecar `build_versions` mode (F1 full-row snapshots)
- `event_table_ff` — `materialize_event_tables(layout="forward_filled")` + ingest
- `event_table_sparse` — `materialize_event_tables(layout="sparse")` + ingest

## Files

| Script | Purpose |
|---|---|
| `gen_history_workload.py` | Vectorized NumPy/PyArrow audit-log generator supporting standalone synthetic datasets (`--synthetic-rows`) or any existing DiskGraph dataset (`--dataset-dir` / `--config`), with Negative Binomial (`r=2`) mutation counts, co-edits, audit-only categories, and `--verify`. |
| `bench_history.py` | End-to-end isolated-subprocess benchmark runner measuring isolated history builds, SSD footprint, warm & cold-NVMe (`POSIX_FADV_DONTNEED` + optional `systemd-run --user --scope` `MemoryMax`) sampling, TT-gen, PyTorch GNN training, 100% point-in-time oracle equivalence, and `% of SoL` efficiency. |
| `sol_model.py` | First-principles analytical Speed-of-Light model for Storage (bytes on SSD), History Build (NVMe I/O vs DRAM BW vs 1T/MT CPU), and Cold NVMe Sampling (`batches/s` & `p50 ms` under a RAM cache cap), including theoretical F3 column-delta headroom. |

## 1. Generate a Reproducible Workload

### Option A: Standalone Self-Contained Synthetic Workload

Generates a wide 20-mutable-column `entities` table + `events` fact table and streams the audit log in bounded-memory chunks (scales cleanly to 40M+ audit changes):

```bash
python gen_history_workload.py \
  --synthetic-rows 100000 \
  --avg-mutations 10 \
  --mut-col-frac 0.25 \
  --coedit-prob 0.15 \
  --seed 42 \
  --out-dir <data-dir>/synth_100k_m10_c25 \
  --verify
```

Sweep `--avg-mutations` (`5`, `10`, `20`) and `--mut-col-frac` (`0.10`, `0.25`, `0.50`, `0.75`) to map the crossover between sidecar `versions` and materialized `event_table` layouts.

### Option B: Existing DiskGraph Dataset Directory

Point `--dataset-dir` at any local directory containing `base_config.json` (or `config.json`) — for example after syncing a dataset from `s3://<bucket>/<prefix>`:

```bash
python gen_history_workload.py \
  --dataset-dir <data-dir>/my_dataset \
  --table accounts \
  --avg-mutations 10 \
  --mut-col-frac 0.25 \
  --out-dir <data-dir>/my_dataset_hist \
  --verify
```

`--verify` checks 100% `before` chain consistency from `v0`, strict `at > ceil(create_time)`, zero duplicate `(row_key, field, at)`, audit-only categories (`"suspended"`, `"restricted"`) absent from `v0`, and prints the realized mutation distribution (`mean`, `p50`, `p95`, `max`, `% unmutated`).

## 2. Run Warm + Cold-NVMe Benchmarks

```bash
python bench_history.py \
  --config <data-dir>/synth_100k_m10_c25/config.json \
  --history <data-dir>/synth_100k_m10_c25/history.json \
  --work-dir <work-dir>/run_m10_c25 \
  --modes baseline,versions,event_table_ff,event_table_sparse \
  --sample-batches 200 \
  --batch-size 256 \
  --train-steps 100 \
  --cold-sampling \
  --memory-max 1G
```

What gets measured in isolated child subprocesses:

1. **Isolated history build** (`iso_build_versions`, `iso_materialize_ff`, `iso_materialize_sparse`) separated from base `ingest` so Peak RSS, CPU %, `/proc/self/io` SSD read/write MB, and major page faults are never masked.
2. **Warm & Cold NVMe sampling** (`SamplerEngine` temporal `f=1`, temporal `f=4`, and uniform check), evicting index files via `os.posix_fadvise(POSIX_FADV_DONTNEED)` and optionally enforcing a Linux cgroup `MemoryMax` cap (`MemorySwapMax=0`) via `systemd-run --user --scope`.
3. **TT-gen + PyTorch GNN training** (`--device auto|cpu|cuda`).
4. **Point-in-time correctness oracle** comparing `event_table_ff` against `versions` cell-by-cell across mutated and unmutated entities at boundary timestamps.
5. **Speed-of-Light (`% of SoL`) comparison table** in both `<work-dir>/results.json` and `<work-dir>/results.md`.

## 3. Inspect Speed-of-Light (`% of SoL`) Efficiency Gaps

Supply a hardware profile JSON (`--hw-profile hw.json`) measured on your target host to calibrate analytical NVMe and CPU bounds:

```json
{
  "name": "nvme_host",
  "seq_read_gbps": 6.5,
  "seq_write_gbps": 4.5,
  "rand4k_iops_16t": 250000,
  "mem_bw_gbps": 80.0,
  "cpu_cores": 16
}
```

Run `sol_model.py` directly against any generated `workload_meta.json` and benchmark `results.json`:

```bash
python sol_model.py \
  --hw-profile hw.json \
  --workload <data-dir>/synth_100k_m10_c25/workload_meta.json \
  --measured <work-dir>/run_m10_c25/results.json \
  --ram-cap-gb 1.0
```

Use the `% of SoL` breakdown to pinpoint optimization headroom:

- **Low Build `% of SoL (MT)` with high `% of SoL (1T)`** → single-threaded bottleneck (parallelize across shards/partitions).
- **Low Storage `% of SoL` on `versions` vs `versions_f3_delta`** → full-row duplication overhead (column-delta sidecar opportunity).
- **Low Cold Sampling `% of SoL` with high `ru_majflt`** → working set exceeding page-cache cap or extra CSR hop page faults.
