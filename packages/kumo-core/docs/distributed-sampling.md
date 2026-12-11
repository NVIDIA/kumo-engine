# Ray sampling and encoding backend

The optional `kumo-core[ray]` extra installs Ray without an exact version pin.
Native backend validation uses Ray 2.59.0; the tensor codec was also benchmarked
on Databricks' bundled Ray 2.37.0. The backend does not enforce a version string.
The launcher owns compatible Ray installations across the cluster and must call
`ray.init(...)` in each trainer process before creating or consuming sampler
actors. Core sampling never initializes, reconnects, or shuts down Ray. Preparation and
sampling share the lazy import/initialization checks in `kumo_core.ray_runtime`.
All participants need the DiskGraph-owned `SamplingPlan`, `SamplingOptions`, and `RuntimeBatch` APIs from
#454 (stacked on #449 and #445), plus the native stateless sampling operation.

Every remote actor samples and encodes a batch, returning `HeteroData` directly.
A graph-level Ray serializer replaces model-input tensors with view metadata and
packs their logical values into one NumPy byte buffer per dtype. Ray transports
those buffers out of band. The receiver copies each buffer into private,
writable CPU storage, restores the native graph, and marks it as
`_PackedHeteroData`. Local DiskGraph iteration still returns typed runtime batches
for local collation; its subprocess transport remains separate.

## Actors and encoding

`ReplicaConfig.batch_encoder` is a required serializable callable taking a
DiskGraph `RuntimeBatch` and returning CPU `HeteroData`. The actor invokes it after
sampling and returns the graph unchanged. Existing fitted Kumo mappers can be
reused through `runtime_batch_to_hetero` with `attach_pkeys=False`. The launcher
supplies the same fitted encoder to every actor at creation, rather than in each
request. Built-in text vocabularies accompany the encoder without embedding
vectors or trainer-local file dependencies. No separate encoder digest is computed.

Sampler initialization registers both the packed graph codec in
`kumo_core.diskgraph.ray_batch_serialization` and the standalone tensor codec in
`kumo_core.ray_tensor_serialization` through Ray's public `register_serializer`
API. Ray includes reconstruction callbacks, so the trainer's serializer registry
remains unchanged. All processes need the same Kumo build. Packed graph delivery
is validated with Ray 2.59; the standalone tensor codec was also benchmarked with
Databricks' bundled Ray 2.37.

Graph metadata uses Ray's bundled cloudpickle, preserving TorchFrame containers,
Arrow keys, aliases, graph cycles, and custom Python metadata. Tensors must be
detached, dense CPU tensors. Distinct source views send their logical values;
repeated references retain tensor identity. Object-store insertion, network
transfer, writable receiver ownership, pinning, and GPU transfer can copy bytes.

The launcher owns artifact distribution, file-checksum verification, consistent
local paths, and snapshot leases. `ReplicaConfig.verify()` checks snapshot/task
manifest digests and rejects a missing encoder before opening graph data. A
manifest digest alone does not verify every underlying graph file.

`start_sampling_replicas(configs, placements)` takes an explicit placement per
actor. Each serial actor reserves `num_threads` CPUs, preopens task extensions,
and caches at most `context_capacity` native iterators (16 by default). Contexts
use structural `SamplingOptions` equality with least-recently-used eviction.
Actor restart and automatic method retries are disabled.

## Requests and consumption

`batch_contract.py` defines explicit seed requests,
and `HeteroBatchPayload`, an alias for `HeteroData` (request wire version 6). DiskGraph owns sampling configuration and raw runtime
records; kumo-core defines no duplicate native batch schemas or JSON option
adapters. Manifest digests stay directly in replica/backend configuration and
are not repeated in batch requests. Local manifests are verified during initialization.
`BatchRequest.validate()` checks validity and returns `None`.

`diskgraph.seed_schedule.make_seed_schedule()` delegates to the native
`SeedSchedule.from_manifest()` factory. Rust resolves task metadata, shard ranges,
RHS domains, stage identities, and seed sidecars; local iteration shares the
weighted-sidecar and stage-identity rules. Remote training schedules never open graph adjacency/features. Omitted RNG
seeds inherit the backend engine seed; explicit `None` and zero preserve native
semantics. Sharding, epoch, shuffle, selection, and weighted scheduling stay on
the trainer and are reset in actor-side options. Options are shallow frozen:
callers must not mutate their projection/selection containers during iteration.

Create `RayBackendConfig` from the replica handles and trainer task digest, then
construct `RayRuntimeIndex(manifest_path, config)`. The configuration stores actor
handles directly; it carries no address, namespace, or manually pickled handles.
The caller must initialize Ray before transferring actor handles to another
trainer process. Starting actors, consuming batches, and stopping owned actors
fail clearly when Ray is uninitialized instead of triggering implicit startup.
`iter(options)` returns a synchronous `HeteroData` iterator and sample/bucket
count. The trainer associates each response with its pending Ray request; the
response does not echo request metadata. Ray invokes the packed graph
reconstruction callback, producing writable CPU tensor views; the trainer runs
no feature encoders. The former `iter_hetero` entry point is unnecessary because every response is encoded.

`iter_requests(options)` enumerates logical requests without issuing sampling
RPCs. The synchronous reference iterator issues one call at a time. Neither
interface supports inheriting a Ray client across processes.

## DataModule and asynchronous delivery

`DiskgraphLightningDataModule.remote_batch_encoder()` captures its fitted Python
mappers, target encoder, schema, and timestamp settings in a `RuntimeBatchEncoder`.
Use it as `ReplicaConfig.batch_encoder`. It calls the same
`runtime_batch_to_hetero` conversion as local sampling; training omits primary
keys while evaluation and prediction requests include them;
the actor performs sampling and column encoding serially in its own process.
It does not capture the DataModule, worker pools, or trainer connection.

Attach the resulting `RayBackendConfig` as the DataModule's `sampling_backend`
before constructing a training iterator, or supply it to the constructor. Engine
seed and DataModule base seed must match. Actor CPU/thread settings belong to
the backend and need not equal the trainer's local evaluation thread settings.
`num_threads=None` on the backend/request delegates thread counts to each actor;
an explicit value requires that count on every actor. Use an explicit thread
count for controlled performance comparisons. Seeded uniform neighbor sampling
seeds each node/relation independently of thread count. Negative sampling uses
its own seed; its native default is stochastic. Completion order can affect
optimizer batch order even when each requested graph is reproducible.

The SDK reads Ray's currently available CPU resources once per fit/refit, after
recovering the producer. For each non-driver live node with C whole free CPUs,
it starts C actors, each reserving one Ray CPU and using two native threads by
default. Existing reservations, including the producer's retained CPU, are
already excluded. `sampling_threads` overrides native threads per actor without
changing actor count or its one-CPU reservation. The default therefore runs
2C native sampling threads per worker. The resource snapshot can become stale if
other workloads claim CPUs before actor creation; normal Ray admission and the
startup timeout still apply. Final disposal attempts to terminate every owned
actor and confirms termination within a bounded wait. Disposal failures log warnings
without replacing a successful result or the original phase error. The serial
producer is marked for recovery if releasing its sampler state fails. Sampling
errors and required drain barriers remain strict; secondary drain errors are logged
when a phase is already failing. Cleanup does not wait for aggregate free CPUs,
which other workloads can reserve.

`DiskgraphTaskBatchIterable` is the common dataset for both paths: its iterator
returns local `RuntimeBatch` values or already encoded remote `HeteroData` values.
The shared DataModule collator encodes native batches and passes encoded graphs
through unchanged. The dataset owns its remote iterator and closes the previous
receiver before starting another epoch; no separate remote dataset wrapper is
needed.

Training, validation, test, and prediction loaders become `RemoteDataLoader` from `lightning_data`, with
`num_workers=0` regardless of the local worker setting. This thin loader uses the
same dataset/collator and delegates remote shutdown to the dataset. One receiver
thread issues requests and uses
`ray.wait(..., num_returns=1)` to receive whichever actor finishes first. The
receiver thread obtains already reconstructed `HeteroData` from Ray. The trainer
main thread receives that graph without unpacking, encoding columns, or sending
tensors through a multiprocessing queue. Ordinary
DataLoader pinning and Lightning's device transfer still run on the trainer.

`loader_kwargs.prefetch_factor` controls local and remote prefetching. For local
subprocess loading it retains PyTorch's batches-per-worker meaning. For remote
loading it is a total buffered-batch limit per loader in the trainer process,
independent of actor count; `None` resolves to two. Direct task-iterable callers
can set `sampling_prefetch_factor` with the same meaning.

The receiver reserves a buffer slot before fetching/deserializing a result and
holds it until delivery to DataLoader. It checks readiness with
`ray.wait(fetch_local=False)`, leaving completed large results on sampler nodes
until a slot is available. One outstanding sampling request per actor keeps the
pool concurrent. At the default, each loader holds at most two prefetched graphs
plus the graph being processed; multiple active loaders each have their own
limit. This caps batch count rather than bytes, and distributed object-store
storage still scales with the actor pool. Batches arrive in completion order,
so graph contents and logical seed membership match local sampling but optimizer
order can differ.

The same iterable schedule handles stage mixing, rank sharding, shuffle epochs,
grouped timestamps, epoch caps/replay, weighted sampling, and feature projections.
Each rank needs an exclusively owned actor pool. Resetting the iterator closes
and drains the preceding epoch before reusing its actors. DataModule shutdown,
teardown, and existing Lightning lifecycle callbacks also close remote loaders,
including when Lightning stops before the dataset's natural end.

Evaluation and prediction return batches in completion order, carrying their
primary keys and timestamps alongside model inputs. Auxiliary RHS loaders retain
their local ordered path, and explanation loaders remain local. Their graph
artifacts must still be available on the trainer. Remote explanation capture is
rejected explicitly. Without a remote backend, local worker settings are preserved.
The SDK's `ComputeCluster` supplies sampler ownership to fits, refits, standalone
validation/test, and prediction. Prediction publishes its own native extension
rather than reusing training rows. Cluster prediction requires one scorer process
(`num_workers=1`), using all available sampler actors with zero DataLoader
subprocesses. Spawned scorer processes cannot carry the caller-owned runtime.
See [SDK Ray setup](../../kumo-engine/README.md#prepare-artifacts-on-ray).
Cluster provisioning and Ray initialization remain caller-owned.

After the launcher places immutable artifacts and calls `ray.init(...)`, wiring is:

```python
from hashlib import sha256
from pathlib import Path

encoder = datamodule.remote_batch_encoder()
sampling_threads = 2
snapshot_digest = sha256(Path(snapshot_path).read_bytes()).hexdigest()
task_digest = sha256(Path(task_path).read_bytes()).hexdigest()
configs = [
    ReplicaConfig(
        manifest_path=task_path,
        snapshot_manifest_path=snapshot_path,
        snapshot_digest=snapshot_digest,
        task_digest=task_digest,
        engine_seed=datamodule.base_seed,
        num_threads=sampling_threads,
        batch_encoder=encoder,
    )
    for _ in placements
]
actors = start_sampling_replicas(configs, placements)
try:
    datamodule.sampling_backend = RayBackendConfig(
        replicas=actors,
        task_digest=task_digest,
        engine_seed=datamodule.base_seed,
        num_threads=sampling_threads,
    )
    trainer.fit(model, datamodule=datamodule)
finally:
    datamodule.shutdown_dataloader_workers()
    stop_sampling_replicas(actors)
```

Here `placements` selects the sampler nodes, each path identifies the matching
node-local artifact, and the same fitted encoder is passed to every replica. Launchers retain snapshot leases until loader drain and actor shutdown
succeed. Snapshot copying, artifact distribution, and Ray lifetime are separate.

## Tensor transport and ownership

The actor returns the encoder's graph unchanged. During serialization, model
input tensors are packed by dtype and replaced with buffer indices, offsets, and
shapes in the graph's cloudpickled metadata. TensorFrame and ragged features,
private original-edge fields, Arrow attributes, aliases, and graph cycles are
preserved. Distinct views become independent contiguous slices. Graphs with
opaque Python metadata use independent tensor buffers, because the model-input
traversal cannot rebind hidden aliases during pinning. This conservative path
keeps retained custom metadata from holding full packed feature buffers.

Deserialization copies each incoming NumPy buffer into writable CPU storage.
Returned tensors do not retain Ray object-store buffers, and in-place writes
cannot modify a stored object. A small retained view can retain an entire packed
CPU or GPU allocation, so the shared training/evaluation helpers selectively
copy retained targets, timestamps, and IDs that still reference packed inputs.
Independently computed outputs avoid that copy.

Pinning is enabled by default and can be disabled with `pin_memory=False`.
`RemoteDataLoader` pins each backing storage once using PyTorch's pinned caching
allocator. The datamodule then calls the packed graph's non-blocking CUDA
transfer, copying each backing buffer once and reconstructing its views on the
GPU. These transfers use the current stream; they do not implement a separate
next-batch copy stream. The initial writable CPU decode and pinned staging are
separate copies; decoding does not allocate directly in pinned memory.

Request wire version 6 still requires matching implementations on all
participants. The receiver accepts HeteroData and rejects raw runtime batches or
legacy tuple envelopes, without trainer-side feature encoding.

## Concurrency and cancellation

One trainer dispatcher exclusively owns each replica set and keeps at most one
outstanding RPC per actor. Consuming a result makes that actor available again.
Multiple independent trainers must use distinct replica sets.

Cancellation fences local submission/delivery, then cancels outstanding Ray refs.
A cancelled ref may become ready before native execution exits. `close()` waits
for serial actor drain barriers before permitting replica reuse. A drain timeout
retains ownership; retry close before replacing iterators or releasing snapshots.
Ordinary receiver-thread failures, including unexpected scheduler exceptions,
are forwarded to the consumer rather than becoming a successful short epoch.
Any drain exception retains cleanup ownership until a later close succeeds;
secondary cleanup failures do not replace the original sampling error.

Only confirmed actor death/object loss permits bounded retry of the same logical
request. There are no remote admission tokens or per-batch control RPCs.

`stop_sampling_replicas` kills only owned actors; it does not shut down the Ray
runtime. The launcher releases the snapshot lease after actor shutdown.

## Focused validation

Repository `uv sync --extra test --extra cpu` installs the locked Ray dependency.
The package CI jobs run real Ray preparation, fit/predict, core transport, and
native integration tests by default; no environment flag enables them. Ray
remains optional for application installations. With the matching native build
and CPU Torch runtime installed:

```bash
cd packages/kumo-core
PYTHONPATH=src python -m pytest -q --confcutdir=tests/distributed tests/distributed
```

From the repository root, run native actor parity:

```bash
PYTHONPATH=packages/kumo-core/src python -m pytest -q \
  packages/diskgraph/diskgraph-pybind/python/tests/test_ray_sampling_backend.py
PYTHONPATH=packages/kumo-core/src python -m pytest -q \
  packages/diskgraph/diskgraph-pybind/python/tests/test_ray_datamodule.py
```

Tests cover mandatory encoders, native seed membership before encoding, metadata
scheduling, context reuse, request tracking, feature/buffer parity, malformed
layouts, actor ownership, retry, cancellation/drain races, and real encoded Ray
delivery for shuffled, selected, and RHS samples. Async tests cover the aggregate
window, completion order, refill during model work, failure propagation, empty
epochs, cancellation, and retrying a failed drain. A native integration test
compares encoded batches and runs a two-epoch CPU Lightning fit with early limits.
Only local Ray clusters start. Artifact distribution, Rust feature encoding, and
native Rust decoding are excluded.

## Performance evidence

An earlier 16-worker Databricks Runtime 19 / bundled Ray 2.37 comparison measured
89.05 batches/s with the tensor codec and 87.04 with packed wire on the frozen
139 GB fraud graph. This measures sampling, encoding, transfer, and trainer CPU
batch receipt. It establishes comparable batch-delivery throughput; GPU transfer,
model computation, and GPU-fit speedup were not measured. Batch-delivery throughput
is the accepted performance scope; these results predate the two-thread default
and private-storage receipt. The receive-copy change has not been throughput
benchmarked.
