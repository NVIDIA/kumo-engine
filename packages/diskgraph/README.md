# DiskGraph

DiskGraph is a Rust-based pipeline for turning CSV/Parquet tables into an on-disk graph index and exploring it with a fast TUI.

## Runtime sampling API

Configure local sampling with the same typed options used by remote samplers:

```python
from dataclasses import replace
from diskgraph import RuntimeIndex, SamplingOptions, SamplingPlan

index = RuntimeIndex("runtime_manifest.json", rnd_seed=42, num_threads=4)
options = SamplingOptions(
    stage="train", batch_size=1024, sampling_plan=SamplingPlan(),
    entity_node_type="users", shuffle=True,
)
batches, sample_count = index.iter(options)
next_epoch, _ = index.iter(replace(options, epoch=1))
```

`SamplingOptions` and `WeightedSeedSampling` are frozen Python dataclasses.
`RuntimeIndex.iter` accepts a `SamplingOptions` object rather than keyword
arguments; the underlying Rust iterator API is unchanged. An omitted `rnd_seed`
inherits the index seed, while explicit `None` disables it and is rejected when
shuffling. Projections and selected seed IDs retain their existing dictionary
and list formats; treat those containers as read-only while options are in use.

Both iteration and `iterator.sample_request(seed_ids)` return `RuntimeBatch`
records owned by DiskGraph:

```python
batch = next(batches)
seed_ids = batch.task.seed_node_ids
node_ids = batch.graphs["main"].node_ids
feature_chunks = batch.raw_features["users"].record_batches
```

`RuntimeBatch`, `RuntimeTask`, `RuntimeGraph`, `RuntimeEdge`, `RuntimeEdgeType`,
`RuntimeEdgeCounts`, and `RuntimeFeatureBlock` are mutable dataclasses. Fixed
fields use attributes; graph channels, node types and feature namespaces remain
name-keyed dictionaries. Optional task arrays are `None` when absent. Arrow
arrays and RecordBatches retain their original native buffer owners. No
batch-to-dictionary conversion or adapter-owned batch schema is needed.
Consumer annotations belong in `batch.metadata`. Optional `batch.history`
is a `RuntimeHistory` dataclass with typed `sequences`, `aggregates`,
`timings_ns` and `stats` records. `batch.history_merges` contains
named Arrow offset/order pairs. These classes support ordinary pickle transport;
all processes must use a matching DiskGraph version.


### Sampling defaults and compatibility

The complete field defaults and their effective native behavior are documented
on [`SamplingOptions` and `WeightedSeedSampling`](diskgraph-pybind/python/diskgraph/sampling_options.py).
All 20 previously optional iterator arguments keep their defaults, including
automatic fused-mode selection, inward edges, disjoint neighborhoods, no graph
neighbor replacement, and inherited shuffle seeds. Weighted class multipliers
still default effectively to 1.0; leaving both unset preserves the all-rows
sidecar path when per-row weights are enabled.

Five formerly required iterator arguments now have convenience defaults:

| Field | New default | Effect |
| --- | --- | --- |
| `sampling_plan` | `SamplingPlan()` | Zero traversal layers: seeds only; supply a plan for neighbors. |
| `num_workers` | `1` | One logical shard covers the stage. |
| `worker_id` | `0` | Select that shard. |
| `shuffle` | `False` | Preserve the unshuffled schedule. |
| `epoch` | `0` | Use the initial epoch. |

`stage` and `batch_size` remain required. Defaults do not guarantee every
combination is valid: normal stage graph sampling still requires an explicit
`entity_node_type`; `None` raises the same native configuration error as before.
Negative sampling requires `neg_amount_m` with `neg_rhs_node_type`, and RHS
catalog mode requires `rhs_seed_time` with `rhs_seed_node_type`.

Existing migrated DataModule and
native-anchor callers still pass all five formerly required values explicitly;
these defaults do not replace their configured plans, sharding, or shuffling.
No previous optional default changes. The intentional API break is the typed
options object and typed weighted-seed settings; formerly missing required
arguments can now use the documented convenience defaults.

## Install Rust

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

## Getting Started (Local, tested on GCP Local SSD)

### 1) Start a VM and mount Local SSD

We have a helper that formats and mounts local SSDs as `/mnt/localssd` (override with `DISKGRAPH_DATA_ROOT`). It is **destructive** and has only been tested on GCP so far. If you do not have attached NVMe devices (e.g., on a laptop), set `export DISKGRAPH_DATA_ROOT="$HOME/diskgraph-data"` and skip the local SSD setup.

```bash
sudo ./scripts/localssd-raid0-xfs-tui.sh
```

### 2) Download data to `/mnt/localssd/datasets/`

If you want to use a different base directory, set `DISKGRAPH_DATA_ROOT=/path/to/data` and keep the rest of the paths the same.

Use the H&M download helper (defaults to `/mnt/localssd/datasets/hnm100`):

```bash
./diskgraph-datagenerator/scripts/hnm100_download.sh
```

### 3) Infer `diskgraph_config.json`

```bash
./diskgraph-infer/scripts/infer_config.sh /mnt/localssd/datasets/hnm100
```

This writes `/mnt/localssd/datasets/hnm100/diskgraph_config.json`.

### 4) Ingest to a DiskGraph index

```bash
./diskgraph-ingest/scripts/ingest_local.sh /mnt/localssd/datasets/hnm100
```

By default the output goes to `/mnt/localssd/diskgraph-index/hnm100`.

### 5) Explore (and optionally benchmark)

```bash
./diskgraph-index/scripts/explore_local.sh /mnt/localssd/diskgraph-index/hnm100
./diskgraph-ingest/scripts/perf_explorer.sh hnm100
```

### 6) Run predictive queries (train table TUI)

```bash
./diskgraph-train-table/scripts/train_table.sh /mnt/localssd/diskgraph-index/hnm100
```

Inside the explorer:

```
tables
use <table>
info
node <id>
benchmark 8 30s
```

`benchmark` is optional but handy to sanity-check performance.

### Benchmark ingest runs (S3-driven)

We have a server running 24/7 for ingest benchmarks. To add a dataset to the benchmark rotation, update `scripts/benchmarks/benchmark_configs/config_list.txt`.

```bash
./scripts/benchmarks/benchmark_ingest_systemd.sh install
./scripts/benchmarks/benchmark_ingest_systemd.sh status
./scripts/benchmarks/benchmark_ingest_tail.sh
./scripts/benchmarks/benchmark_ingest_systemd.sh stop
./scripts/benchmarks/benchmark_ingest.sh
./diskgraph-ingest/scripts/perf_explorer.sh
```

Monitor live disk throughput, latency, request sizes, queue depth, and
utilization during a run:

```bash
./scripts/diskstats.sh -d '^nvme'
```

## Generate a synthetic dataset

Use the JSON-driven datagenerator to write Parquet shards under `/mnt/localssd/datasets/<config-name>/`.

```bash
./diskgraph-datagenerator/scripts/generate_dataset.sh diskgraph-datagenerator/configs/small_100m.json
./diskgraph-infer/scripts/infer_config.sh /mnt/localssd/datasets/small_100m
./diskgraph-ingest/scripts/ingest_local.sh /mnt/localssd/datasets/small_100m
```

For cloud storage, pass your output location to the generator:

```bash
cargo run -p diskgraph-datagenerator --release -- \
  --config diskgraph-datagenerator/configs/small_100m.json \
  --output s3://example-bucket/diskgraph-datagenerator/small_100m
./diskgraph-infer/scripts/infer_config.sh s3://example-bucket/diskgraph-datagenerator/small_100m
./diskgraph-ingest/scripts/ingest_s3.sh s3://example-bucket/diskgraph-datagenerator/small_100m
```

## Download ingested graph data from a job

Use this when you have a training or bp job ID and want the raw parquet tables for ingest.

```bash
./diskgraph-datagenerator/scripts/download_ingested_graph.sh --bucket <bucket_name> <customer_name> <job_id>
./diskgraph-infer/scripts/infer_config.sh /mnt/localssd/datasets/<customer_name>_<job_id>
./diskgraph-ingest/scripts/ingest_local.sh /mnt/localssd/datasets/<customer_name>_<job_id>
```

Use `--customer-prefix` if the storage directory differs from the customer name.

## Python wheel builds

The repository's CI builds the native Python wheel for every relevant push and
pull request (`.github/workflows/_diskgraph-wheel.yml`), and the kumo-engine
wheel bundles it. The wheel contains the extension and the standalone `ingest`
binary.

Kumo builds and distributes that artifact from its in-tree
`packages/diskgraph` source. This repository is the sole source of truth for
DiskGraph; make changes here directly. DiskGraph does not publish independently
versioned or development wheels.

See `diskgraph-pybind/README.md` for local and portable Linux build commands.

The Python package build is self-contained from a source checkout. The PEP 517
backend builds and stages the standalone `ingest` binary before delegating to
maturin:

```bash
uv pip install .
```

The base package installs the native extension and bundled standalone ingest
binary. Use the `kumo` extra only when calling Kumo compiler APIs outside an
environment that already installs `kumo-api`.

## Native batch runtime

### Build identity and external extensions

Allocate `index_build_id` with `diskgraph.new_index_build_id()` before ingest
and pass it to `diskgraph.ingest(index_build_id=...)` when the output directory
must be chosen first. Otherwise ingest allocates a fresh ID. A fresh ingest
with a supplied ID refuses an existing output directory; resume the partial
build or choose a new ID instead.
An explicit Encode resume also refuses an output containing `index_metadata.json`
or `_SUCCESS`; rebuilding a completed index requires a fresh ingest with a new ID
and output path so existing extensions cannot attach to changed data.
If resume must restart a partial build with more shards, it may reuse the
supplied ID only when the saved Encode state records that same ID and the
output has not been published. The base's
`index_metadata.json` records this ID; extension ingest records the exact
parent ID there as well. The reader rejects an extension whose parent ID does
not match. Old indexes without IDs remain readable with their old extensions,
but cannot be mixed with ID-bearing builds.
Partial builds with version-2 Encode state cannot resume saved work because that
state lacks build identity. An automatic shard-resize restart without a supplied
ID discards that work and allocates a new ID. Otherwise restart as a fresh ingest,
choosing a new ID and output path if the ID was preallocated.
An exact metadata-preserving copy keeps the ID; distinct ingests allocate new
IDs by default, even for the same source.

The managed-cache writer and external-extension opener are private bindings.
Kumo owns their layout under its configured root. Public `cutoff_col_stats`
writes into the index, and the native `RuntimeIndex` constructor accepts
index-local extension references. The private native opener accepts absolute
external paths and validates parent build identity, not a Kumo placement rule.

[`diskgraph-runtime`](diskgraph-runtime/README.md) provides reusable index ownership
and worker-sharded batch generation without Python or transport dependencies. The
Python binding uses this runtime and converts its batches to Arrow-backed Python
objects.

## Temporal History (Versioned Features & Mutable FKs)

DiskGraph supports point-in-time (PIT) reads over mutable node attributes and
mutable foreign keys via audit logs, in two modes (`"versions"` and
`"event_table"`). For the full end-to-end Kumo Engine user guide (audit-log
schema, `versions` vs. `event_table`, sampling vs. TTGen `history_semantics`
A/B/C worked examples, link-prediction RHS anchoring, virtual `T__versions`,
and troubleshooting), see
[`packages/kumo-engine/docs/temporal-history.md`](../kumo-engine/docs/temporal-history.md).

### DiskGraph Python API

- **One-step ingest (`diskgraph.ingest_with_history`):**
  ```python
  import json, diskgraph

  report = json.loads(diskgraph.ingest_with_history(
      config_json,
      history_json,
      output_dir,
      mode="versions",           # "versions" (default) or "event_table"
      allow_mutable_fkeys=True,  # required if any FK column mutates
      mem_budget_mb=512,         # Pass 1 LZ4 spill budget in MiB (default 512)
      max_versions_per_node=50,  # default per-node cap (int >= 1, or None to disable)
  ))
  ```
  In `mode="versions"`, `output_dataplane_dir` and `success_marker_content` are
  refused so an unversioned index is never published before `versions/` is
  written (in `mode="event_table"`, those kwargs pass through to `ingest`).
- **Two-step ingest (`diskgraph.ingest` + `diskgraph.build_versions`):**
  when publishing an index with `output_dataplane_dir` or
  `success_marker_content`, run `diskgraph.ingest(...)`, then
  `diskgraph.build_versions(index_dir, history_json, allow_mutable_fkeys=False, mem_budget_mb=None, max_versions_per_node=50)`,
  then publish.
- **Standalone event-table materialization (`diskgraph.materialize_event_tables`):**
  rewrites `config_json` and writes `T__events` Parquet files (`base_state="latest"`
  or `"initial"`, `table_suffix="__events"`, `partitions`, `mem_budget_mb`,
  `allow_mutable_fkeys`).
- **Inspect versioned tables (`diskgraph.versioned_tables_info(index_dir)`):**
  returns JSON listing `changed_columns`, `mutable_fkeys`, `min_changed_at`,
  `max_changed_at`, and `timestamp_unit` per versioned table (or `{"tables":{}}`).
- **Audit-log specs & unknown tables:**
  both per-table `tables` specs and unified top-level `audit_log` specs are
  supported in both `"versions"` and `"event_table"` modes. Shared/unified audit
  logs fail closed (`UNKNOWN_TABLE_IN_AUDIT`) when an audit row references a
  table not in the history spec unless `"ignore_unknown_tables": true` is
  explicitly set.
- **Per-node version cap (`max_versions_per_node`, default `50`):**
  node cell-history reads scan a node's change ticks linearly. To prevent
  hot-node read slowdowns, `build_versions` and `ingest_with_history` (as well
  as Kumo Engine's `Graph.snapshot`) default to refusing any node with more than
  50 distinct version ticks (`TOO_MANY_VERSIONS_PER_NODE`). Pass a higher
  integer (e.g., `max_versions_per_node=500`) to raise the cap or
  `max_versions_per_node=None` to disable it.
- **Memory behavior (`mem_budget_mb`, default `512` MiB):**
  Pass 1 (audit-log scan & shard partitioning) is bounded by `mem_budget_mb` via
  LZ4 disk spill. Pass 2 (per-shard sorting & folding) loads active shard
  changes into memory (~80 B/change per active shard, with shard concurrency
  scaled down at tighter budgets—1 shard at `<= 256` MiB, up to 8 at higher
  budgets), so Pass 2 RAM scales with the largest active shard(s) rather than
  being strictly capped at `mem_budget_mb`.
- **Wheel & index compatibility (`index_metadata.v2.json`):**
  `mode="versions"` writes fail-closed v2 metadata: full metadata is written to
  `index_metadata.v2.json` and `index_metadata.json` becomes a stub listing
  `required_features` (`"versions/v2"`, plus `"edge_versions/v1"` when mutable
  FKs are present). Readers on older DiskGraph wheels lacking temporal-history
  support fail closed at open time instead of silently returning latest values,
  and missing `versions/` or `versions/_edges/` manifests also fail closed.
  Unversioned indexes and `mode="event_table"` indexes remain compatible with
  older wheels.
- **PIT feature fetches & TTGen:**
  - `index.fetch_features(...)` accepts per-request `"anchor_time"` (required on
    versioned tables; unanchored reads fail closed).
  - `RuntimeIndex` / sampling requires `seed_timestamps` on versioned node types
    and mutable-FK relations (non-temporal `Uniform` and `DeterministicUniform`
    sampling fail closed).
  - `Compiler(..., history_semantics="window_end" | "fact_time" | "anytime_in_window")`
    controls future-window TTGen resolution over versioned tables and mutable
    FKs. Under `"fact_time"`, fact-table columns and aggregations evaluate at
    each fact's timestamp (`fact_time`), while entity-side columns referenced in
    label row filters evaluate at window end (`tau + W`).

## Contributing notes

### Error handling and logging conventions (required)

We standardized error handling and logging in [PR #140](https://github.com/kumo-ai/kumo-diskgraph/pull/140). Please keep all new work consistent with that contract.

#### 1) Prefer typed Rust errors over stringly errors

- Add/extend crate-local typed error enums (`thiserror`) for new failure modes.
- Avoid introducing ad-hoc `anyhow!(...)` or string errors at API boundaries when a typed variant is possible.
- Keep errors domain-specific (data/config/system) so callers can react correctly.

#### 2) Pybind must map Rust errors to the 3 Python exception classes

In `diskgraph-pybind/src/lib.rs`, route failures to:

- `DiskgraphDataError`
- `DiskgraphConfigError`
- `DiskgraphSystemError`

Use the existing mapping helpers/patterns (for TT-gen, engine, and `anyhow` classification) instead of introducing new generic Python exceptions.

#### 3) Use structured logging via `tracing`

- Use `tracing::{info, debug, warn, error}` with structured fields.
- Prefer context-rich logs at major boundaries (start/finish, row counts, durations, key IDs/paths).
- Keep log levels meaningful (avoid noisy `info` in tight loops).

#### 4) Ensure Rust logs are visible from Python runtime

Pybind uses `pyo3-log` integration so Rust logs flow into Python logging. New pybind entry points should follow the existing initialization and instrumentation style.

#### 5) Review checklist for PRs touching errors/logging

- [ ] New failure paths use typed Rust errors.
- [ ] Pybind maps failures to one of the 3 DiskGraph Python exceptions.
- [ ] No new generic `PyRuntimeError`/`PyValueError` in places where typed mapping should apply.
- [ ] Logs use structured `tracing` fields.
- [ ] Existing logging/error behavior is preserved unless intentionally changed and called out in PR description.

When in doubt, use PR #140 as the reference baseline.
