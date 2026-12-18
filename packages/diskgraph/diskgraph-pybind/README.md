# diskgraph-pybind

PyO3 native Python module wrapping the `DiskGraphEngine` directly, bypassing
Arrow Flight for co-located (same-machine) sampling and feature fetching.

## Prerequisites

- **Rust toolchain** (stable)
- **Python 3.7+**
- **[uv](https://docs.astral.sh/uv/)** (recommended) or pip

Install uv if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Building

The `gxhash` dependency requires AES CPU intrinsics. The workspace
`.cargo/config.toml` sets portable x86_64 and aarch64 flags by default. If
you override `RUSTFLAGS`, keep the target features explicit:

```bash
# x86_64
export RUSTFLAGS="-C target-feature=+aes,+sse2"

# aarch64
export RUSTFLAGS="-C target-feature=+aes,+neon"
```

Do not use `-C target-cpu=native` for wheels or Kumo-deployed builds. It can
embed host-specific instructions such as AVX-512 into the standalone ingest
binary packaged at `diskgraph/bin/ingest`, causing `SIGILL` on workers with a
different CPU. Package builds reject `target-cpu=native`.

### Quick build (no venv setup needed)

```bash
# From the kumo-diskgraph repository root:

# Build a wheel through the package backend. This also stages
# diskgraph/bin/ingest into the wheel.
python -m pip wheel --no-deps --wheel-dir dist .

# Or install into a venv in one step
uv venv .venv
source .venv/bin/activate
uv pip install .
```

The base install includes the native extension and bundled standalone
`diskgraph/bin/ingest` binary. Install `.[kumo]` only when using the
`DiskGraphPlanCompiler` APIs outside a Kumo environment that already provides
`kumo-api`.

Portable Linux wheels should be built through the repository wrapper:

```bash
# From the kumo-diskgraph repository root:
scripts/build_python_wheel.sh --python python3.11 --out target/wheels --zig
```

`--zig` builds the Python extension and bundled `diskgraph/bin/ingest` binary
against manylinux2014 so the resulting Linux wheel is not tied to the build
host's glibc. The wrapper installs `cargo-zigbuild` when needed; pip build
isolation installs the Python build requirements from `pyproject.toml`.

### Using an existing venv (e.g. kumo repo)

```bash
# From the kumo-diskgraph repository root:
source /path/to/your/venv/bin/activate
uv pip install .
```

## Usage

### Typed runtime sampling plans

`diskgraph.SamplingPlan` is an immutable Rust-owned value exposed by PyO3.
DiskGraph owns this contract so the native package remains independent of
`kumo-core`. Constructors accept ordinary Python lists and mappings:

```python
from diskgraph import FanoutSpec, LayerSpec, RuntimeIndex, SamplingPlan

plan = SamplingPlan([
    LayerSpec(default_fanout=FanoutSpec(10, "uniform", "uniform_fallback")),
    LayerSpec(fanouts={
        "orders_to_users": FanoutSpec(5, "temporal_most_recent", "reject_plan"),
    }),
])
index = RuntimeIndex(runtime_manifest_path, rnd_seed=42, num_threads=4)
batches, sample_count = index.iter(
    stage="train", sampling_plan=plan, entity_node_type="users",
    num_workers=1, worker_id=0, shuffle=False, epoch=0, batch_size=128,
)
```

`LayerSpec.fanouts` keys are native relation names. A relation uses its override
or the layer's `default_fanout`; `None` skips relations without an override.
`RuntimeIndex.iter` accepts only the native `SamplingPlan` class. Dictionaries,
JSON strings, `None`, and other types raise `TypeError`; use `SamplingPlan()`
for zero-hop iteration. The binding clones the underlying Rust plan for each
iterator without traversing Python fields or serializing JSON.

Constructors copy their inputs into native values. All properties are read-only:
`layers` is a tuple, and `fanouts` is a read-only mapping. Construct a new plan
to change the configuration. Native values support pickle, including complete
plans passed to spawned worker processes. Construction opens no index and
imports no Torch or training modules.

`SamplerEngine.sample` also accepts native plans. Named neighborhoods accept
`{"name": {"plan": plan, "projections": {}}}` through
`RuntimeBatchIterator.with_neighborhoods`. Both APIs retain their existing JSON
string inputs; the native path passes Rust values without serialization.

`WeightedSampling()` uses the weight stored by ingest on each physical edge.
For example, ingest can index the upstream column `events.amount` on the
reverse foreign key from users to events. Given that index, this function
samples one event for a user at an inclusive cutoff and returns the ordinary
edge batches.

```python
import diskgraph as dg
import pyarrow as pa

def sample_user_events(index_path, user_id, cutoff_seconds):
    engine = dg.SamplerEngine(str(index_path), random_seed=17)
    fanout = dg.FanoutSpec(1, dg.WeightedSampling(), "reject_plan")
    layer = dg.LayerSpec({"events_owner_to_users_id_reverse": fanout})
    roots = engine.lookup_node_ids("users", pa.array([user_id]))
    events = engine.sample(
        {"users": roots}, dg.SamplingPlan([layer]), fused=False,
        swap_edge_direction=False, seed_timestamps={"users": [cutoff_seconds]},
        seed_timestamp_unit=dg.TimeUnit.Seconds,
    )
    return [event["batch"] for event in events if event["type"] == "edge"]
```

An indexed timestamp uses the same cutoff as temporal fanout. Among visible
edge entries, each draw is proportional to the remaining finite positive
weights. Entries are sampled without replacement, including when several
entries lead to the same destination. A missing weight field triggers
`reject_plan` or `uniform_fallback` according to the relation's policy.
An all-zero field yields no edges under either policy.

Omitting the weighting selects the stored value. The explicit
`ExponentialDecay(rate)`, `LinearDecay(half_life_seconds)` and
`CustomExpression(id)` forms still describe transforms that native fanout
does not execute. The `temporal` flag retains its existing plan representation.

`lookup_node_ids` and `canonical_node_mask` parse and query one key at a time
within the supplied Arrow batch. Neither retains a second batch of parsed keys;
only the returned IDs or booleans accumulate.

```python
import json
import diskgraph_pybind

# Load engine from disk index
engine = diskgraph_pybind.SamplerEngine("/path/to/index")

# Schema discovery
mapping = json.loads(engine.get_type_mapping())
print(mapping["node_types"])
print(mapping["edge_relations"])

# Resolve external/raw primary keys before entering the dense-ID sampler.
# Missing, well-formed keys preserve position as None.
import pyarrow as pa
root_ids = engine.lookup_node_ids("users", pa.array(["u1", "missing", "u2"]))
print(root_ids)

# Sample (topology only)
plan = {"layers": [{"fanouts": {"rel_name": {"fanout": 10, "mode": "uniform",
        "absent_key_policy": "uniform_fallback"}}, "default_fanout": None}]}
for event in engine.sample({"node_type": [0, 1, 2]}, json.dumps(plan), fused=False):
    print(event["type"], event.get("rel_id") or event.get("type_id"))

# Sample with fused features
for event in engine.sample({"node_type": [0, 1, 2]}, json.dumps(plan), fused=True):
    if event["type"] == "feature":
        print(event["batch"].num_rows, "feature rows for type", event["type_id"])

# Standalone feature fetch
features = engine.fetch_features([
    {"node_type": "users", "node_ids": [0, 1], "feature_names": []}
])
for event in features:
    print(event["batch"].schema)
```

### Prepared scalar materialization

Scalar feature/target precomputation uses staged `row_aggregate` operations in
`DiskGraphTTPlan`. Prepare once on the sampler that owns the index, then supply
only dense entity IDs and cutoffs in the plan's declared clock for each input chunk
(epoch seconds when the clock is omitted):

```python
prepared = sampler.prepare_aggregate_plan("users", plan_json)
for node_ids, cutoffs in anchor_chunks:
    values = prepared.execute(node_ids, cutoffs, anchor_batch_size=256)
```

Preparation resolves relation handles, projected columns, compatible overlapping
windows and numeric operations once. Execution reuses that state and the sampler
pool; anchor-dependent bounds and row values are evaluated for each chunk. The
handle retains its index and may be used after the original Python sampler is
released. It does not cache anchors or computed results.

All row frames in one query must use the same `cutoff_unit`. Prepared scalar plans
inherit their top-level `timestamp_unit` when a frame omits `cutoff_unit`, including
frames lowered from PQL aggregates. An explicit frame unit takes precedence.
An omitted plan clock, and omitted frame units in direct `query_temporal` calls,
default to seconds. PQL row filters, limits and target-table selection still
require matching seconds plan, cutoff and index clocks.
`diskgraph.convert_ticks(value, from, to)` exposes the shared fixed-clock
request/seed conversion (truncation toward zero, including before 1970).
`rounding="floor"` selects core floor conversion, used by kumo-pytorch to preserve
its no-future-event anchor boundary before 1970. The function
accepts clock names and Arrow abbreviations (`s`, `ms`, `us`, `ns`). Stored typed
timestamps retain ingestion's separate round-up rule; this helper does not
change ingestion semantics.

PQL keeps its existing serialized `aggregate` operations. Execution lowers
single-hop COUNT/SUM/AVG/MIN/MAX, including their filters and limits, to the common
row-aggregate representation. Both representations use the same scalar resolver;
filtered operations preserve PQL's existing traversal/filter/limit semantics.
Specialized list/link-prediction and forecasting output operations remain on
their existing paths. No prototype `aggregate_program` input capsule is needed.

The fluent materializer windows the selected destination frame and rejects
temporal intermediate tables. This does not change PQL's first-hop window policy
or add arbitrary multi-hop temporal support.

### Direct temporal rows

`SamplerEngine.query_temporal(seed_nodes, seed_timestamps, plan_json,
output_format=...)` is the small co-located boundary for clients that already
own their sample table. It accepts one dense root type, aligned epoch-second
cutoffs, and a JSON plan with:

- `frames`: named exact relation paths, an optional relative time window, row
  distinctness, and the union of columns needed by consumers;
- `sequences`: ordered/limited projections of a frame; and
- `aggregates`: reductions over a frame, optionally after one or more nested
  grouping stages.

Frames are the unit of shared work. A sequence and several aggregates naming
the same frame share traversal and projected rowpack decoding. Results include
Arrow sequence batches, aligned offsets/timestamps, scalar aggregate values,
and nanosecond counters for traversal, decode/selection, sequence assembly,
aggregation, and the full native call. `stats.rows_decoded` counts rows sent to
the rowpack decoder. When the final relation has a matching lossless timestamp
sort key, bounded frames discard out-of-window edges before decoding their row
attributes; other relations retain the rowpack timestamp path. This API does
not build training tables, fit encoders, tokenize values, or choose model layouts.

For a one-hop, time-windowed frame with one bounded sequence and no aggregate
consumer, a matching lossless indexed clock allows selection before feature decoding.
The timestamp boundary retains all ties; the existing primary-key ordering and
sequence limit choose the final rows. Distinct frames count distinct node IDs
when choosing that boundary. If a candidate reaches the encoded timestamp
ceiling, selection falls back to full-frame decoding: ingestion may have clamped
its real timestamp. Other frames also retain full-frame decoding. This
reduces rowpack work, not edge scanning: candidate edge buffers still grow with
the adjacency, and boundary ties can require decoding more than the limit.

For one bounded sequence, the full frame can decode only its keys, clock, and
any aggregate input columns, deferring sequence-only payload until exact row
selection. This also covers alternative clocks and timestamp ties that cannot
be capped from edge keys alone. When aggregates share that frame, traversal is
still shared,
preserving the existing filtering, ordering, and reductions. Additional sequence
columns are decoded only after selecting its final rows; shared columns reuse
the full frame's values. To avoid a costly second pass for low-selectivity
histories, this strategy requires the estimated selection to be at most one
quarter of the frame's candidates across the batch; otherwise decoding stays
single-pass. This is a conservative performance heuristic, not a different
answer or refusal. It does not combine different frames or time windows.
`stats.values_decoded` counts rows times projected columns across decoding calls;
`rows_decoded` can increase because selected rows are revisited for missing
columns. Deferred decoding is included in `timings_ns.sequence_assembly`.

`output_format="inspectable"` is the compatibility default: offsets, node IDs,
timestamps, and aggregate vectors are Python lists. `output_format="model"`
returns those vectors as Arrow arrays as well, avoiding one Python object per
value when a caller will immediately encode a batch. Sequence `batch` values
are Arrow `RecordBatch` objects in both formats. Query semantics, ordering,
limits, reductions, nulls, timings, and statistics are identical.

`SamplerEngine.query_temporal_lengths(seed_nodes, seed_timestamps, plan_json)`
is the exact scheduling companion. It visits only frames named by sequences,
shares a frame traversal between all of its sequence consumers, applies each
sequence limit, and returns one Arrow `uint64` length vector per sequence. It
does not build output batches, decode feature columns, sort selected rows, or
materialize aggregates. When the final relation's destination sort-key clock
matches the frame clock at lossless one-tick resolution, relative-window
filtering decodes the timestamp already packed beside each edge. Otherwise it
decodes only the destination rowpack's timestamp column. `timings_ns` separates
traversal and filtering;
`stats` reports which timestamp path ran.

Shared row materialization and length queries seek candidate ranges before
unpacking adjacency when the final relation indexes the requested time column.
Bounds use the existing graph-clock conversion, including cutoff flooring and
window-offset truncation. The search also supports full-width subsecond keys.
Coarse sort-key buckets widen candidate admission; stored row timestamps still
decide membership. Clipped ceiling and floor/NULL regions remain candidates,
and coarse keys never justify applying a sequence cap before row refinement.
Missing/mismatched clocks or unsafe decoder arithmetic keep the scan fallback.
This does not change storage precision, query units, ordering or aggregates.

`edges_visited` counts unpacked candidates, excluding binary-search probes;
length-query `rows_considered` counts candidates after seeking and distinct
handling. These counters describe work, not the original adjacency degree.
The specialized PQL numeric executor retains its existing traversal. See the
[shared-range benchmark](../scripts/benchmarks/shared_temporal_ranges.md) for
the scoped comparison protocol.

Aggregate-only, one-hop queries on second-clock indexes lower `count` and
Float32/Float64 `sum`/`mean`/`min`/`max` to the same resolved aggregate IR and grouped numeric executor
used by PQL. This applies equally to feature and target aggregates. The
temporal frontend preserves its exact-time and chronological/primary-key row
selection; PQL retains its existing index-order selection. Supported groups
reuse the temporal frontend's existing projected Arrow batch without decoding
selected rows a second time. PQL projects its selected rows in bounded chunks.
Queries with group-by stages, exact integer sums, nonfinite inputs or sequence
consumers still select/materialize their general frames. After selection, their
ordinary sums/means and finite floating extrema use the same ordered accumulators
as PQL, including grouped and multi-hop inputs. Typed integer sums/extrema and
API-specific reductions retain their distinct contracts. This does not require
rewriting existing PQL traversal or eliminating frames used for window sharing.
No public JSON schema or frontend syntax changes are required.

`num_threads` uses the sampler's existing Rayon pool for temporal queries and
length queries. Requests with at least 64 anchors use at most twice the pool
size in ordered chunks; smaller requests retain the serial path. Returned anchor
order is independent of worker completion. Stage timings sum worker time while
`total` measures elapsed wall time. This remains a batch API, not a streamed
whole-task materialization interface.

### Flat token packing for RDL

`diskgraph.pack_token_stream(event_offsets, parts, max_tokens, keep_last,
event_boundary, separator_id, separator_between, bos_id, eos_id)` assembles
already encoded Arrow `int64` columns. `event_offsets` delimits each sample's
events; each `(event_ids, token_ids)` part supplies one token column or ragged
text tokens. The result is `(sample_offsets, token_ids)`, both Arrow `int64`
arrays. Each sample is kept separate, separators and optional BOS/EOS are
inserted, and truncation respects the declared token budget and event-boundary
policy. Invalid or null buffers raise `DiskgraphConfigError`.

The packing loop runs in Rust with the Python GIL released. This primitive does
not depend on the graph index or store vocabulary state: RDL obtains temporal
Arrow columns through `query_temporal`, encodes them in columns, and calls the
packer to interleave tokens into model-ready streams. Python tests cover ragged
parts, sample isolation, both truncation directions, boundaries, and malformed
buffers. The companion RDL integration compares the complete streams with its
record-based reference.

### Merging event components

`diskgraph.merge_event_streams(parts, max_events, keep_last, descending)` returns
`(sample_offsets, take_indices)` as Arrow int64 arrays. Each part is
`(sample_offsets, timestamps, ascending)`; its sorted timestamps and offsets
must be non-null. Equal times keep the supplied component order and that
component's stable row order. Global first/last capping happens before reversing
for descending output. The permutation addresses the concatenated component
buffers; no fields are re-decoded or stored in a second payload representation.

The native merge releases the GIL. The kumo.pytorch DiskGraph adapter carries
this backend into model assembly, bypassing NumPy's component sort while reusing
the same Arrow fields. Other engines retain their reference ordering path.

### RDL model-boundary decision

The RDL integration builds direct entity fields, fitted graph node features,
shared categorical/numerical/text field tokens, nested event layouts, calendar
and elapsed-time arrays, masked-value targets, and token-aware batches on top of
the typed result. Those transformations deliberately remain client-owned:

- DiskGraph resolves dense IDs, walks the index, applies per-root temporal
  selection, reduces frames, and returns Arrow values.
- RDL defines and persists vocabulary IDs, numeric boundaries, BPE state,
  layouts, masking, and the final tensor contract.

The plan is intentionally small and explicit. Relation names and destination
types are physical names returned by `get_type_mapping()`:

```python
plan = {
    "frames": [{
        "name": "orders",
        "root_type": "users",
        "path": [{
            "relation": "orders_user_id_to_users_user_id_reverse",
            "destination_type": "orders",
        }],
        "time_column": "timestamp",
        "start_seconds": -30 * 86_400,
        "stop_seconds": 0,
        "distinct": True,
        "columns": ["order_id", "amount", "channel"],
    }],
    "sequences": [{
        "name": "recent_orders",
        "frame": "orders",
        "columns": ["order_id", "amount"],
        "order": "descending",
        "limit": 64,
    }],
    "aggregates": [{
        "name": "mean_channel_spend",
        "frame": "orders",
        "groups": [{
            "keys": ["channel"],
            "values": [{
                "name": "channel_spend",
                "operation": "sum",
                "column": "amount",
            }],
        }],
        "operation": "mean",
        "column": "channel_spend",
    }],
}
result = engine.query_temporal(
    {"users": root_ids},
    {"users": cutoff_epoch_seconds},
    json.dumps(plan),
    output_format="model",
)
```

Windows are half-open relative to each aligned cutoff:
`(cutoff + start_seconds, cutoff + stop_seconds]`. Either bound may be null;
bounds require `time_column`. Selected rows are sorted by timestamp and then
primary key before a sequence optionally reverses and truncates them.
`distinct` deduplicates destination dense IDs per root.

Available reductions are `count`, `count_distinct`, `sum`, `mean`, `min`,
`max`, `std_population`, `std_sample`, `var_population`, `var_sample`,
`recency`, and `mode`. `groups` are evaluated in list order, so the output of
one grouping stage is the input to the next. Empty `count`, `count_distinct`,
and `sum` are zero; other empty reductions are null. A non-empty all-null sum
is null. Counts return int64. Sample variance/deviation requires two non-null values, and mode ties
use a stable type/value ordering.

Integer sums request `"sum_type": "int64"` or `"sum_type": "uint64"` on the
aggregate or grouped reduction. They accumulate exactly and fail if the
result exceeds that type's range. The type also determines whether an empty
sum returns integer zero. Without `sum_type`, `sum` retains its float64
accumulation and result; mean and moments continue to use float64.
Model-format integer sums retain their declared Arrow type when all results
are null.

The full row kernel still scans the reached adjacency; a sequence limit does
not stop traversal, and aggregates still consider the entire selected frame.
Neither API binary-prunes a time window within adjacency storage, applies
arbitrary row predicates, follows field-level joins, or executes across a
distributed mesh.
Those limitations are explicit so callers do not mistake this boundary for the
much broader training-table query engine.

## Running tests

Python tests:

```bash
uv pip install ".[test]"
TEST_DIR="$(pwd)/diskgraph-pybind/python/tests"
cd /tmp
pytest -v "$TEST_DIR"
```

This installs the package through the same backend used by Git URL installs, so
the standalone `ingest` binary is bundled before tests run.

Rust unit tests (`diskgraph-pybind` crate):

```bash
cargo test -p diskgraph-pybind
```

The crate keeps `extension-module` as an opt-in feature. Maturin enables it for
Python extension builds, while plain Rust tests run without it to avoid Python
C API linker issues in test binaries.

## Training Table Generation API

In addition to sampling/features, `diskgraph-pybind` exports the TT generation pipeline:

### Python Classes

| Class | Description |
|-------|-------------|
| `DiskGraphPlanCompiler` | Compiles a Kumo `ValidatedPredictiveQuery` AST into a DiskGraph execution plan (JSON). |
| `DiskGraphTTBuilder` | Low-level plan builder with methods: `temporal()`, `for_each()`, `node_prediction()`, `link_prediction()`, `aggregate()`, `column()`, `compare()`, `filter()`, `split_ratio(spec)`, `build()`. `split_ratio` takes a `SplitSpec` (or any object carrying its attributes) as a single argument. |
| `TTPlanIterator` | Streaming iterator over RecordBatches from the Rust TT gen executor. Implements `__iter__`/`__next__`. Releases GIL during `recv()`. |
| `EdgeRef` | Directed FK reference: `(src_table, src_col, dst_table, dst_col)`. |
| `RowFilter` / `StageFilter` | Filter specifications for per-row and per-stage filtering. |
| `SplitSpec` | Split configuration: ratio, kind, offsets, ranges, temporal flag. |

### Python Functions

| Function | Description |
|----------|-------------|
| `execute_tt_plan(plan_json, index_path)` | Execute a TT plan and return a `TTPlanIterator` for streaming results. |
| `execute_tt_plan_with_artifacts(plan_json, index_path, output_path, ...)` | Execute TT plan with full artifact production (parquet, splits, stats, edges, manifest). |
| `export_tt_artifacts(export_config)` | Export edge artifacts (fkey_cols, reverse edges) from a materialized TT. |
| `compute_dense_split_assignments(split_config, ...)` | Compute split assignments for a TT. |
| `ingest(config_json, output_path, ...)` | Run ingest from Python. |
| `convert_kumo_config(kumo_config, ...)` | Convert Kumo GraphConfig to DiskGraph ingest config. |
| `estimate_ingest_size(config_json)` | Estimate output size before ingest. |

### Config Converter

`DiskgraphConfigConverter` converts Kumo's `GraphConfig` (SDK-level graph definition) to DiskGraph's ingest config:

```python
from diskgraph import DiskgraphConfigConverter

converter = DiskgraphConfigConverter(kumo_graph_config, data_persist_dir, table_data_versions)
diskgraph_config = converter.convert()
```

Handles table type detection, FK resolution, timestamp format inference, num_shards estimation, and source path expansion.

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `EDGE_BATCH_SIZE_ROWS` | 65536 | Rows per edge batch sent to Python |


Explicit temporal row frames may set `cutoff_unit` to the index clock name (for
example, `"milliseconds"`). Omission retains epoch-second inputs and outputs.
Nonsecond histories retain integer ticks and report `timestamp_unit`; elapsed
features and recency remain expressed in seconds. PQL selection fragments with
row filters/limits still require the existing seconds contract.
