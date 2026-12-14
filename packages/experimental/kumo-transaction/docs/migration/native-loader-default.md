# Source-table native recipe loading

Sequence, graph and hybrid recipes default to Kumo Engine's experimental
PyTorch/DiskGraph loader, `data.loader: kumo_pytorch`. The distributed
Blueprint v1 `multi_gpu` and Blueprint v2 `scale` presets explicitly select
`data.loader: python`; native source loading does not yet support their
distributed execution or the scale preset's fine-tuning stage. The native recipe path is:

```text
source tables and explicit schema
  → source validation and DiskGraph index
  → generated or supplied AnchorTable
  → continuous native iterator with train-fitted feature encoders
  → owned, prefetched CPU tensor adapter
  → model / trainer
```

An anchor identifies a prediction sample, its root and its cutoff. Repeated
roots at different cutoffs remain different samples. Labels and their
availability clocks travel separately from input features.

The Python reference implementation is an explicit alternative:

```yaml
data:
  loader: python
```

Copy a recipe configuration, set that field, and pass the copy with
`tfm <stage> --recipe <slug> --config <path>`. There is no automatic fallback
when the native runtime or a required schema capability is unavailable.

Native history batches provide the calendar event arrays `hour`, `dow` and
`dom`. Sequence and hybrid `time_features` may select any subset of these
arrays; unsupported names are rejected during setup, before source preparation.
Custom calendar arrays require a Python tokenizer or explicit token cache that
supplies them, and remain subject to batch validation.

## Install and run

Start in the Transaction package directory:

```bash
cd packages/experimental/kumo-transaction
uv sync --frozen --extra dev --extra native
uv run --no-sync tfm smoke --recipe blueprint_v1
uv run --no-sync tfm smoke --recipe blueprint_v2
```

Graph and hybrid recipes can use the same native installation:

```bash
uv run --no-sync tfm smoke --recipe gnn_encoder
uv run --no-sync tfm smoke --recipe gnn_sequence
```

The lockfile pins matching Kumo Engine packages, including the unpublished
`kumo-pytorch` package and DiskGraph runtime, at
`05cede4decb4c08f387c8424bf30cdd4a2f94cce`, the merged integration snapshot on
Engine `main`. Native checkpoints record this source revision; use a new run
when moving from the previous pin, rather than reusing encoders from that snapshot.
Install rustup, a C/C++ compiler
and Linux build tools first. A cold native build can take tens of minutes.
Do not install the older published `kumo-engine==1.0.1` bundle over these
packages: it also owns the `diskgraph` namespace.

The standalone [worked loader example](../../examples/kumo-engine/README.md)
also accepts an existing completed index through `--index`. The canonical
recipe CLI owns temporary source indexes for its run and persists replay
anchors and fitted native encoders with its checkpoint.

## What changes

The native path indexes source rows, rather than a prepared copy of every
requested window. Built-in map-valued books receive a bounded scalar Parquet
projection. Custom adapters can supply scalar tables directly through their
`table_source` hook. Keys, relationships, clocks and feature allowlists belong
in that declaration; the recipe chooses the root, history paths and task.
See the [relational input contract](../contracts/relational-inputs.md) and
[shared recipe](../../recipes/relational_inputs/README.md).

Native encoders fit on the selected training anchors. Their fitted vocabulary,
bucket boundaries, field IDs and shared token namespace are persisted and
checked on checkpoint reuse. Native IDs need not match a Python tokenizer's
IDs. **Use a new run directory when changing loaders.** Checkpoints and
preprocessing artifacts from the former prepared-window implementation are
not interchangeable with source-native runs.

A training epoch opens a continuous native iterator, rather than reopening it
for each requested batch index. Native seed and epoch control anchor shuffling.
FutureSubgraph's distinct temporal training stages have one iterator per stage
and epoch, preserving the shared-graph requirement that one batch has a single
cutoff. The producer can adapt up to eight CPU minibatches ahead during
grouped sequence training, and one on other paths. It closes on completion,
early stopping or error, before index resources are released.

The built-in single-rank loader retrieves compatible padded histories for up
to 32 logical minibatches on the sequence training split and up to eight
elsewhere. It delivers each minibatch in its original order.
The Transaction adapter builds its event layout directly from
fitted encodings. Hybrid batches also read ahead while the adapter runs.
Graph-only, multi-rank and unsupported history layouts use ordinary
per-minibatch delivery.
The built-in single-rank DiskGraph worker default follows the CPU quota and
affinity, capped at eight threads.

The tensor adapter consumes delivered features, masks and clocks directly. It
does not look up Python events or invoke a Python tokenizer during model
batching. Native graph deliveries still pass the graph contracts, including
temporal validation, duplicate rejection, sample alignment and mutation guards.
CPU validation metadata remains separate from the tensors needed for execution. Shared native graph assembly uses the same stable tensor union as
compatibility sampling, preserving first-occurrence node/edge order and clocks.
The original disjoint graph is validated before sharing. Hop ordering uses
bounded tensor distance propagation and stable shell ordering. Scalar feature
buffers may be borrowed during assembly; masked and stacked output features
own their storage. Native buffers are never modified, and non-finite/missing
values and finite-to-float32 overflow retain their existing rules.

Undated profile attributes retain their static contract. Dated milestones are
retrieved separately at the prediction cutoff and carry their own ages. They
are independent of transaction history truncation; the native profile stream
keeps the first 64 chronological dated facts. Native flat financial inputs use
the existing fixed scalar feature definitions and native vocabulary delivery.
Their nonoverlapping pretraining groups add one fixed FK per original source
event, rather than copying events for each requested history.

## Preparation and memory tradeoffs

| Concern | Python reference path | Source-native recipe path |
|---|---|---|
| Source ingestion | Constructs an in-process event corpus | Scans and validates file-backed scalar source tables in bounded blocks |
| Feature preparation | Fits the selected Python tokenizer on training histories | Fits native feature encoders on training anchors |
| Sequence training | Prepares histories and tensors, or uses an explicitly prepared token cache | Retrieves and encodes requested source histories per native batch |
| Graph training | Canonical reference runners retain prepared sampled batch lists | Retrieves neighborhoods per batch; does not retain a split of input graphs |
| CPU/GPU overlap | Depends on the caller/cache pipeline | Bounded adapted CPU lookahead, plus native retrieval buffering |
| Repeated epochs | Can amortize eager preparation and token-cache work | Repeats retrieval and tensor adaptation; retains fitted encoders and index state |

On-demand loading bounds the **derived model-input working set** to active and
prefetched batches instead of every padded history or sampled neighborhood.
This matters when many prediction timestamps reuse overlapping source rows,
especially for deep, wide neighborhoods, and also for repeated sequence
histories. The Python graph sampler can sample one neighborhood at a time too;
it is retention by the caller that determines whether those graphs accumulate.

Both approaches pay preparation costs. Native validation, scalar projection,
key/FK normalization, train-only fitting and index construction take time and
disk space. Python histories, sampled graphs and token caches also cost time,
memory and storage to prepare. Precomputing inputs can amortize repeated work
when the materialized corpus fits the available resources.

This is not an unlimited-memory or performance guarantee. Source indexes,
anchor metadata, the model, optimizer, target vectors, and derived evaluation
arrays still consume resources. FutureSubgraph builds a separate disk-backed
cache of compact future target vectors. Optional hand-engineered reference
baselines make bounded Python history reads **after** model inference; those
reads do not feed model training or tokenization. Embedding and baseline feature
matrices remain proportional to the number of scored samples. Large individual
batches, fanout, depth or prefetch queues can still exhaust memory.

No throughput, preparation-time, memory or quality advantage is claimed merely
from selecting a native backend. Small inputs and repeated short runs can favor
the Python path because native index setup is additional work.

## Supported boundaries

All loader paths preserve explicit label windows and availability. A missing
binary label source is rejected, and non-finite per-event amounts remain
missing values. Source-native training requires a finite amount on an eligible
training event. Historical inputs and future-window targets remain separate.
Legacy timestamped-outcome probes make label-free native history requests and
join their external outcomes after embedding extraction. Their pretraining-cutoff
exclusions and separate task identities remain intact; no input-time label
availability clock is invented for a legacy outcome row.

Date-valued and timestamp-valued composite keys retain their scalar types,
including when anchors are generated or replayed. Prediction cutoffs cannot exceed
the source observation watermark. Replay files cannot replace the validated task
label join; without a declared task label table, replay label fields are ignored.
Native sequence partitions retain their view in anchor identity, allowing equal
cutoffs across distinct precomputed views while rejecting conflicts within the
same view. Partition selectors use set membership: reordering or repeating allowed
values does not create a distinct view for overlap validation. View identities
now canonicalize those selectors. Existing runs or saved anchors with unsorted
or duplicated partition selectors have a different identity; use a new managed
run directory and regenerate the fitted state and saved anchors.
Direct batch callers declare split/view mappings before iteration. Declared Arrow date clocks
mean midnight UTC and are stored as explicit UTC timestamps for the index.
The pinned native runtime requires whole-second UTC event and cutoff clocks.
A sequence path needs equivalent event and availability clocks. Fixed-FK
projections may traverse either direction through timed intermediates when every
row and link was observable by the terminal event time. Several named history
paths to one physical terminal table are combined before truncation: each
(root, terminal primary key) association appears once. This keeps both roles of
a bidirectional activity relationship, deduplicates a self-link for one root,
and retains an event for each distinct associated root. Before truncation, native
histories use the reference ordering: event time ascending, then the complete
typed event identity ascending. This includes its terminal-table identity and
nested primary-key token; punctuation and path declaration order cannot change
the retained event. Single-path histories use the same identity projection.
Terminal-only source-view filters apply to those projections; projected
intermediate/profile filters still require an explicit projected view.
Projection size follows
root/event associations, rather than prediction anchors; many-to-many ownership
can still increase its size. Separate dated profile facts retain their meanings.
Versioned ownership and late-known projections still fail with the affected path.

Graph hops follow the types reached by the preceding hop, in either FK
direction. The built-in native provider sorts timed edges by timestamp descending
and canonical primary-key identity ascending **before** applying fanout. A
source-only uint32 inverse key rank supplies DiskGraph's secondary integer sort
key; it is never a model feature. Source row order, equal daily timestamps and
loader thread count do not choose which boundary ties survive. Original event
and observation times are preserved. Whole-second timestamps are declared in
seconds after exact validation; no rank is added to a timestamp. The native sort
key uses a checked one-second origin so values do not wrap across epoch/signed
integer boundaries. This encoding supports at most `2**32` rows per input table
and a clock span of at most `2**32 - 1` seconds per timed destination. Larger
ranges fail explicitly before ingestion, rather than losing precision.

Unsupported independent availability/ranking clocks are rejected when fanout
could truncate eligible candidates. Capped uniform selection of immutable
neighbors still cannot promise canonical keys. Explicit graph lookbacks are
accepted only when source coverage proves the lower bound immaterial; otherwise
select the Python reference path. A custom provider must implement and declare
its ordering capability; unspecified index order is still refused for a capped
canonical tie.

Canonical key metadata and union history components change native input-contract
fingerprints. Start a new managed run and regenerate native fitted artifacts
when upgrading from the earlier index-order/single-path implementation or its
inner-key history ordering. Saved manifests record the history tie policy, so
checkpoint reuse rejects states without the current ordering identity. Existing
checkpoint identity checks reject incompatible artifacts before installing model
weights. No source-specific mapping or model architecture change is required.

The source-native CLI currently supports single-process training. DDP's
single-process eager behavior accepts a native stream; distributed native
padding/loss handling and FSDP streaming are not yet supported. Native packing,
KVT pretraining-window groups, spliced task generation, fine-tuning and surprise
extensions need their existing explicit Python/token-cache workflow. Unsupported
combinations are rejected. A configured token cache keeps its existing cache
builder and fitted tokenizer; it is a separate prepared-input workflow, not
source-native encoding.

Filtered native histories validate every original path before merging aliases.
An intermediate/profile filter that cannot be represented is rejected with its
path and table, regardless of alias declaration order or which task was opened
first. Supported terminal time/partition selectors apply before association
projection and encoder fitting. Each view owns its history projection; full
and filtered views cannot reuse each other's projected rows. A populated but
unreachable optional stream uses an unreachable one-hop placeholder, retaining
its feature namespace without adding events to any root's history.

## Cold-start stages and direct bindings

Graph-only stages can also bind metadata-ready timed files through
[`TableSource.graph_metadata`](../contracts/relational-inputs.md#prepared-timed-graph-tables).
The exporter supplies validated availability microseconds and inverse typed-key
rank columns, compatible scalar row identities and FKs, and equal whole-second
UTC event/availability clocks. The runner selects the graph-only plan; direct
low-level callers declare `NativeInputs(..., graph_only=True)`. The feature
Parquet is opened directly, while metadata is still scanned and validated.
The shared/disjoint, six-hop fanout-ten contract tests compare exact graph
tensors and edge order with normalization, and membership/clocks with Python.

Ordinary raw timed files without that metadata continue to normalize. Native
ingestion-time rank generation, compatible key mapping and validated metadata
sidecars remain follow-up capabilities, not benefits established by this change.
The pinned API cannot deliver raw timestamp fields as model tensors or rename
physical DiskGraph columns. Availability therefore uses a supplied int64 field;
the canonical-index wrapper binds the physical rank field directly. Sequence
and hybrid retain the separate history projection until its parity is established.
Use a new managed run when introducing supplied metadata: its declaration and
the resulting physical native schema participate in checkpoint identity.

Native source and anchor paths are literal filenames, including `[]`, `*` and
`?` in filenames or directories. API bindings escape those characters before
native path resolution; validation and fingerprints use the original paths.
The recipe checkpoint records `path_binding_policy: literal_parquet_v1`. Use a new
managed run and regenerate recipe checkpoints and their fitted artifacts created
before this policy: older metadata may describe a different file from the one
read through glob expansion. Reuse rejects those artifacts before loading weights.

Native runs write `preparation_profile.json` beside their checkpoint metadata.
It separates key/rank preparation, table/FK normalization, source verification,
history projection, native prepare/fit, known DiskGraph ingestion time and
optional future-target preparation. `first_batch` entries are milestones from
input construction through an owned, adapted CPU batch. Ingest is contained in
prepare/fit, and milestones include earlier work: do not sum all entries.
These timings do not include source-adapter work before `NativeInputs` exists.
A provider without separate ingestion timing leaves that measurement absent.

Scalar identities are serialized with Arrow where byte parity is established;
FK lookups use bounded bulk joins. Numeric SQL observations are lazy: normal
input encoders read Parquet, finite-amount eligibility can stop after a prefix,
and FutureSubgraph requests only its declared statistic fields. The existing
clock/ownership eligibility query and missing-value masks remain in force.

Raw Parquet is bound directly only when no metadata or missing-value conversion
is needed: an untimed static table with dense int64 row keys, no child-side FK
conversion, and finite-or-NULL declared numeric values. Those source files must
remain read-only for the input preparation and raw-reference lifetime. Mutation is rejected rather
than silently changing the declared source. Timed/composite/other-key tables
retain bounded normalization so canonical sampling and identity are preserved.
The pinned API's scalar relationships alone do not provide composite keys or
the canonical rank metadata required for general raw-table bypass.

Direct bindings can change the physical native contract fingerprint. Start a
new run and regenerate fitted artifacts when upgrading a previously normalized
run; existing checkpoint checks reject mismatched contracts before weights.
This integration remains experimental and makes no universal cold-start claim.

## Compare loaders for your workload

Match inputs/anchors, clock and tie rules, model, optimizer, seed, precision,
batch size, optimizer-step count and hardware. Verify sample/label alignment.
Measure source preparation/index time, input-to-first-batch time, steady training
throughput, total wall time and peak host/device memory. Account for target
construction, evaluation and artifact writes consistently. Separate fresh-index
construction from index reuse, synchronize device work at timing boundaries,
and repeat runs. Different early-stopping epoch counts are different amounts of
work.

## Provider and build follow-up

Loader configuration also accepts registered or import-path `SourceLoader`
providers. They supply a compatible Kumo PyTorch engine to the shared source
pipeline; provider provenance is bound to checkpoints. Built-in names and the
default are unchanged. See [source-loader providers](../reference/extending.md#source-loader-providers)
for an executable two-thread factory, resource ownership and capability limits.
Object-based compatibility helpers and comparison/ablation runs retain only the
two built-ins; custom source providers require canonical recipe dispatch.

The pinned DiskGraph exposes `num_threads` for native sampling. Cargo compilation
parallelism is separate: `scripts/build_kumo_loader_wheels.py` now honors
`CARGO_BUILD_JOBS`, defaulting to at most eight jobs. CPU CI explicitly requests
two build jobs for its memory budget. Isolated build tools are pinned in
`scripts/native-build-constraints.txt`; the six source/runtime pins are unchanged.
The verified wheel cache includes the build-tool constraints. CI also caches
Cargo's registry/git downloads and native targets, restoring the platform cache
across unrelated package edits. Target directories remain independently keyed
by source revision, Cargo.lock, toolchain, platform, Rust flags and constraints.
Fresh source checkout paths/mtimes prevent stale project artifacts from being
accepted after restoring different source bytes. These changes do not establish
a build-time speedup without a completed cold/warm CI measurement.

Compatibility `NativeGraphSampler` calls now gather precomputed node/edge clocks
and use stable tensor unions. They retain invalid-edge, duplicate, temporal and
mutation checks. Canonical recipe execution already uses the source-tensor
pipeline and does not call this legacy sampler.

Legacy graph evaluations retain embedding-only and combined raw-plus-embedding
probes for both supervised and historical sequence controls, with sample/label
alignment checked before scoring. Python relational downstream checkpoint reuse
uses the bundled encoder weights and validated saved provenance; the original
encoder export is needed for fresh downstream training, not subsequent reuse.

### Existing Python graph checkpoints

This integration versions loader provenance and configuration identity even when
`data.loader: python` is selected. Python graph checkpoints produced before this
change do not contain the required `input_loader` split metadata and have a
different configuration hash. They are deliberately rejected on reuse. Keep the
original code/environment to evaluate an old run, or retrain into a new run
directory. Selecting Python does not migrate an older checkpoint.

Engine encoder exports now bind a digest of installed Engine Python sources as
well as the distribution version. Old exports without that build identity must
be regenerated; a matching development version alone is insufficient.

Unlabeled history prediction batches carry both requested anchors and the source
history anchors. Constructors reject differences in cutoff or observation start
as well as sample and entity identity; custom batch builders must supply both.
