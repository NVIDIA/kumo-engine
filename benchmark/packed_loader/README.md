# Packed loader comparison

Compare the former object transport against PR600 using the same synthetic graph,
prepared labels, native DiskGraph binary, dependencies, GPU, worker count, sampling
plan, and model seed. Run one trial at a time on a dedicated Linux GPU host.
Run `run_matrix.sh` as root on a dedicated machine: it creates systemd units
and evicts the host page cache.

The comparison revisions are:

- Baseline: `7ddbb0e7ae`, immediately before packed loader integration.
- Candidate: `65aa765bd2407b4ed9988f38ded53f6c372aa477`.
- Installed runtime: the candidate's `engine-pr-wheel-65aa765bd2407b4ed9988f38ded53f6c372aa477`
  artifact from GitHub Actions run `47394155342`.

Overlay only each revision's `packages/kumo-core/src` on that installed wheel
using `PYTHONPATH`. This holds the native engine and all other packages constant.
Save the wheel SHA-256, dependency freeze, source archive hashes, dataset manifest
and validation-stamp hashes, instance description, storage settings, and runner
source alongside the results.

## Workloads and memory categories

Use `~/kumo-stress-tests/scale-bench` and its validated commerce and fraud datasets.
Commerce is temporal link prediction; fraud is binary node classification. The
nominal rungs are 100M, 1B, and 10B source rows; record actual rows and index bytes.
Use only inputs with a `_VALIDATED.json` stamp.

Report two categories based on measured sizes and behavior:

1. **Index fits the memory budget:** record index bytes, runtime anonymous memory,
   available file-cache capacity, and cold versus steady-state disk activity.
   Capacity to fit does not prove that every index page is resident.
2. **Index exceeds the memory budget:** record the same measurements and confirm
   file-cache refaults, major faults, and physical reads during fitting. An index
   larger than RAM does not establish that a short trial's active working set is
   disk-bound; report that limitation if physical reads do not substantiate it.

The default matrix uses a fresh cgroup with `MemoryMax=100G` and swap disabled per
trial. All measured datasets must use the same storage device and provisioned
IOPS/throughput. Record any capacity expansion.
Snapshot and training-table preparation happen before the comparisons. The
profiling wrapper freezes the generated training-table object so each trial uses
exactly the same rows, timestamps, labels, and splits. It rejects a different
query. The pickle is trusted, local benchmark input; never load an external one.
Retain each pickle together with its referenced training-table staging directory.

Budget construction memory separately: the 10B commerce ingest reached about
480 GiB of anonymous memory. Set `BENCH_REPEATS=0` to prepare indexes and labels
without fitting. Preparation can use a CPU host with more RAM; preserve the data
volume's absolute mount path when returning to the GPU host. Reuse `BENCH_DATA`
with a fresh `BENCH_OUTPUT`, and verify that the snapshot is reused.

The native runtime mixes the per-fit task-table namespace into timestamp-bucket
shuffle seeds. Consequently, a fixed model/native seed and frozen label table do
not guarantee identical batch order across separate fits. Preserve input
fingerprints and actual sampled node/edge counts, balance run order, and report
variation across repetitions. Do not attribute a timing delta smaller than the
workload variation to transport alone.

## Run

The host needs Python, the matching installed wheel, NumPy/SciPy, psutil,
AWS CLI access to the synthetic inputs, systemd, and permission to evict the page
cache. Use `uv` for environment setup. Stage these layouts under `BENCH_ROOT`:

```text
baseline/packages/kumo-core/src/kumo_core/
candidate/packages/kumo-core/src/kumo_core/
scale-bench/kumo/run_e2e.py
scale-bench/scalebench/
profile_run.py
run_matrix.sh
```

The default settings are four workers, prefetch factors 2/4/8, three repetitions,
two epochs of 200 training steps, ten validation/test steps, batch size 256,
fanout 16/8, and model seed 7. The wrapper also sets native negative-sampling
seed 7; that sampler otherwise uses independent thread-local randomness.
Alternate baseline/candidate order between repetitions. Pinning stays disabled
on both sides, matching the product default; this isolates the packed transport
change.

Fraud selects its checkpoint using validation loss. With only ten validation
steps, a rare-positive sample can contain one class and make AUROC undefined.
Keep this setting identical on both transports; these runs measure performance,
not model quality.

```bash
export BENCH_INPUT_ROOT='s3://<dataset-bucket>/<prefix>'
export BENCH_BUCKET='s3://<evidence-bucket>/<new-prefix>'
BENCH_ROOT=/opt/pr600 BENCH_DATA=/mnt/pr600 \
  BENCH_PYTHON=/opt/pr600/env312/bin/python \
  bash benchmark/packed_loader/run_matrix.sh

python benchmark/packed_loader/summarize.py /mnt/pr600/results \
  --output /mnt/pr600/summary.json
```

Use new `BENCH_OUTPUT` and `BENCH_BUCKET` prefixes for every matrix. Outputs are
retained, failed cells stop the matrix, and each measured cell is copied to the
benchmark evidence prefix. `BENCH_BUCKET` controls that destination; both bucket
variables are required. Use an evidence destination authorized for the benchmark.

Start with a separate smoke matrix before the full matrix:

```bash
BENCH_DATA=/mnt/pr600 BENCH_OUTPUT=/mnt/pr600/smoke \
  BENCH_GRAPHS=commerce BENCH_RUNGS=100M BENCH_PREFETCH=2 \
  BENCH_REPEATS=1 BENCH_STEPS=20 BENCH_EPOCHS=1 \
  bash benchmark/packed_loader/run_matrix.sh
```

Smoke runs validate execution; they do not provide the steady-state sample count
required by the default summary. Record GPU OOM retries, actual batch size,
actual steps, and effective native sampler thread counts. Reject comparisons
where these settings differ between versions.

## Interpret the measurements

`profile_run.py` wraps the existing collator and consumer boundary on both
revisions. It delegates pinning and worker shutdown rather than replacing them.

- `consumer_wait_ns`: time blocked in the underlying loader's `next()`.
- `ready_to_received_ns`: worker completion to delivery in the consumer. This
  includes serialization, IPC, optional pinning, ordering and queue residence;
  it is not a serialization-only measurement. More prefetch can increase it.
- `collate_ns`: feature conversion and, on the candidate, packing.
- `pack_ns` and `unpack_ns`: candidate codec costs, measured separately.
- `fetch_total_ns`: the managed iterator's full fetch, including reconstruction.
- Fit seconds and per-epoch training times come from the unchanged runner.
  Fit includes setup, training, validation/test and shutdown; ingestion and label
  preparation are excluded. Report these as end-to-end **fit** measurements.
  Training throughput is total steps divided by total training time. Those
  progress-log times are rounded to whole seconds, so throughput is approximate.
  The summary also preserves the runner's unweighted mean of per-epoch rates.
- Resource samples every 0.5 seconds include process-tree RSS, total and main
  process file descriptors, cumulative cgroup IO, faults, refaults, and memory.
  PSS is sampled every five seconds. Summed RSS double-counts shared pages;
  use cgroup usage/peak and sampled PSS to assess actual memory. The cgroup
  `file` counter includes shared memory as well as filesystem cache; it is not a
  measurement of disk-cache residency alone.
- `cuda.json` records peak PyTorch allocated/reserved GPU bytes; it excludes
  allocations owned directly by Faiss or the CUDA driver.
- Cgroup peak includes the entire measured process lifetime and file cache.
  The sampled fit-only current-memory maximum is a separate statistic.

The summary excludes the first 20 training batches of each iterator for latency
statistics. Preserve those raw batches for startup analysis. Resource peaks and
end-to-end fit timings include startup. Present medians and variation across
repetitions, and keep queue latency, packing overhead and model throughput
separate. Do not extrapolate a short trial to a completed full-dataset epoch.
`fit_late_half_deltas` isolates the latter half of fit resource samples to check
whether physical reads and cache refaults persist beyond startup; it includes
validation/test activity and is not an epoch-specific measurement.

## Validate the harness

```bash
PYTHONPATH=benchmark/packed_loader python -m pytest benchmark/packed_loader -q
python -m ruff check benchmark/packed_loader
python -m ruff format --check benchmark/packed_loader
python -m mypy --follow-imports=silent --ignore-missing-imports benchmark/packed_loader
bash -n benchmark/packed_loader/run_matrix.sh
```
