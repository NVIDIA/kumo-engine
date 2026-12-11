# kumo-core

`kumo-core` is the service-independent Kumo training engine. It contains the original task, sampling, model, Trainer/AutoTrainer, evaluation, explanation, artifact, and prediction implementations without REST, Temporal, StateDB, or Kubernetes runtime dependencies.

There are two supported integration levels:

- parity-preserving modules expose the existing numerical implementation for the Kumo platform and detailed runtime adapters;

- `kumo_core.training.workflow` composes validation, train-table generation, DiskGraph task materialization, default model-plan resolution, and AutoML behind one prepared-graph workflow.

Warehouse packages own only the environment boundaries before and after this workflow: resolving/staging source tables, ingesting the graph snapshot, constructing training bindings, durable storage, and registry publication.

```python
from kumo_core.model_plan import ModelPlan, OptimizationPlan, TrainingJobPlan
from kumo_core.training import CustomTrainingTable
from kumo_core.training.search import AutoMLSearchOptions
from kumo_core.training.workflow import GNNTrainingWorkflow

workflow = GNNTrainingWorkflow(
    connector=environment.connector,
    graph=resolved_graph_definition,
    bindings_factory=environment.training_bindings,
    publisher=environment.model_publisher,
    model_plan=ModelPlan(
        training_job=TrainingJobPlan(metrics=["auroc", "ap"]),
        optimization=OptimizationPlan(max_epochs=10),
    ),
    search=AutoMLSearchOptions(
        run_mode="best",
        num_trials=12,
        seed=42,
    ),
    custom_training_table=CustomTrainingTable(
        "catalog.schema.prebuilt_train_table",
        weight_column="WEIGHT",
    ),
)
result = workflow.train_gnn(query, "KUMO_GNN_CHURN")
```

`CustomTrainingTable` identifies a connector-owned table already shaped with Kumo's `ENTITY` and `TARGET` columns. The connector stages it as parquet and core builds the same DiskGraph train-table artifacts used by generated PQL tables. `AutoMLSearchOptions` controls the original AutoTrainer search; it does not introduce an adapter-specific search loop. Its `num_trials` and `seed` win over the plan's own `training_job.num_experiments` and `manual_seed`, so set the trial count in one place or the other.

The connector stages warehouse tables and prepares DiskGraph. The publisher registers the vital bundle. A remote runtime may wrap `workflow.train_gnn` so the client receives its native asynchronous job handle while the configured core call remains only `query` plus `output_model_name`.

Pass `training_table_generation_plan` separately from `model_plan` to
`GNNTrainingWorkflow`, `prepare_training_request()`, or
`TrainingWorkflowRequest.from_spec()`. The native table planner accepts
this plan directly. Omission from the workflow uses generation defaults;
nondefault settings in the historical internal
`model_plan.training_table_generation` field raise an error directing callers
to the explicit argument. For existing generated rows, pass the table's
saved effective generation settings. Resolved model-plan artifacts retain
the historical section for compatibility.

For a resumable runtime, use `prepare_training_request()`, `build_training_task_plan()`, `ingest_train_table()`, and `materialize_ingested_training_task()` as separate stages. The one-shot and staged forms call the same core functions; adapters must not implement their own task or training behavior.

Materialization accepts the selected graph in `TrainingWorkflowRequest`, a `TaskDatasetMaterializeSpec`, the generated table artifacts, and a per-call `tt_id`. To train existing rows against another graph, build the task-dataset specification with `kumo_core.pquery.build_generated_training_task_dataset()` using that graph and the table's saved generation settings and required split stages. This does not rerun training-table generation or require its original combined plan.

Use `kumo_core.types` for value types, `kumo_core.training` for workflow contracts, and `kumo_core.train` for the numerical stack. These initializers expose deliberate lazy APIs without loading PyTorch during package discovery.

`MIPSFaiss` uses PyTorch's `MIPSBruteForce` for CPU tensors on macOS, avoiding
Faiss CPU search and its OpenMP runtime conflict with PyTorch.
Brute-force search materializes the full query-by-key score matrix, so large
CPU workloads need additional memory.
Linux CPU and CUDA tensors retain their Faiss search paths.

For MPS embeddings on Apple Silicon, `MIPSFaiss` uses Faiss's Metal backend.
It requires a Metal-enabled Faiss build, provided by `faiss-cpu==1.14.3` on
macOS ARM64. Keys are copied into the Metal index once; queries pass through
CPU float32 arrays, and scores and indices return to the original MPS device.
Scores retain the input dtype, exclusions are applied on MPS, and query
gradients are computed with PyTorch. This retrieval path does not establish
support for the full training pipeline on MPS.

## Heterogeneous batch tensor storage

Worker-backed local loaders return `HeteroData` through normal PyG/PyTorch
pickling. Collation queues a worker-owned graph in a small pending-result
wrapper. Its multiprocessing reducer runs in the queue feeder, where
`coalesce_hetero_batch()` copies tensor values into one shared CPU buffer per
dtype and replaces the graph's tensor leaves with views. The worker can prepare
the next batch while the feeder packs and serializes the previous one. The main
process receives the graph directly, without a metadata schema or layout catalog.
The reducer is scoped to the pending wrapper; ordinary `HeteroData` and tensor
serialization are unchanged.

```python
from kumo_core.diskgraph.hetero_batch import coalesce_hetero_batch

data = coalesce_hetero_batch(data)
```

Buffers are allocated directly in shared memory, avoiding an initial copy of
an empty private allocation. Coalescing mutates the worker-owned graph in
place. Repeated tensor references, shared feature containers, private runtime
tensors such as `_orig_edge_index`, and Arrow metadata are preserved. Distinct
source views become independent contiguous slices. Sparse, quantized, non-CPU,
nested and gradient-requiring Torch tensors are rejected. Dictionaries, lists,
tuples and TorchFrame feature containers are traversed; other metadata retains
its native pickle behavior. The graph must stay read-only after collation
until asynchronous delivery completes. Tensor views own the backing storage,
so there is no external catalog or buffer lease.

The main process marks received batches as `_PackedHeteroData` and records
receiver-local storage identities. With `pin_memory=True`, PyTorch's
main-process pinning thread copies each backing storage once and rebinds its
views, including ragged offsets and original directional edges. This preserves
aliases without pinning each logical tensor separately. Ownership records are
refreshed after pinning. Non-blocking CUDA transfers copy each backing buffer
once and reconstruct its tensor views on the device. Transfers use the current
CUDA stream; they do not add a separate next-batch prefetch stream.

Metrics copy retained tensors only when
they still reference packed input storage. This prevents a small retained target,
timestamp or ID tensor from keeping an entire batch buffer alive. Ordinary
batches and independently computed tensors avoid this copy. Saved CPU outputs
copy GPU values directly to CPU without an intermediate GPU clone.

Training, validation, test and prediction loaders use coalescing when workers
are enabled. Zero-worker and explanation loaders retain their direct path.
Pinning is enabled by default; PyTorch disables it when no accelerator is
available. Set `pin_memory=False` to opt out. Pinned allocations use PyTorch's
caching allocator and ordinary tensor lifetimes, without manually recycled
main-process slots. Direct encoder writes into shared buffers and worker buffer
pooling are separate optimizations.

On Linux, each worker pool snapshots free `/dev/shm` at iterator startup and
assigns 90% of it across `num_workers * prefetch_factor + 2` live batches. The two
extra slots cover the batch being consumed and its replacement. Before allocating
any shared buffers, packing checks its actual logical tensor sizes, rounds each
dtype allocation to pages, and allows an extra page per buffer for allocator
metadata. It also rechecks currently free SHM. Oversized batches fail through the
normal worker-error cleanup path, with instructions to reduce batch size, worker
count or prefetch depth, or increase `/dev/shm`. Worker topology is not changed
implicitly. The 256 MiB startup worker allowance remains a coarse estimate;
it is not the packed allocation limit. These checks are not an OS reservation
against unrelated processes or callers retaining additional complete batches.

Packing failures are sent as PyTorch worker exceptions, preserving their
tracebacks and the managed loader's worker-cleanup path. This prevents a failed
packing operation in the feeder from silently dropping a queued result.

## Distributed sampling

The optional [Ray Core sampling backend](docs/distributed-sampling.md) shares
native seed schedules across explicitly placed sampler actors. Each actor samples
and encodes, then registers a graph-level Ray codec that sends one NumPy byte
buffer per tensor dtype plus native graph metadata. The receiver copies each
buffer into private, writable CPU storage and restores `_PackedHeteroData` views.
Arrow metadata, TorchFrame containers and private runtime tensor fields are
preserved. Graphs with opaque Python metadata use independent tensor buffers
to preserve hidden-alias lifetimes. Returned tensors do not retain Ray
object-store buffers.

`RemoteDataLoader` uses ordinary PyTorch pinning to copy each packed backing
buffer into cached pinned memory. The same non-blocking bulk CUDA transfer path
then reconstructs the graph's tensor views on the GPU. Ray deserialization first
creates owned CPU buffers; it does not decode directly into pinned memory.
`DiskgraphLightningDataModule` uses this in-process loader for remote training,
validation, test and prediction. Auxiliary RHS and explanation loaders retain
their local paths.

## Development and validation

The legacy in-memory feature stores and graph-store abstractions are retired.
`Trainer` construction and loading no longer accept `feature_store` or
`graph_store`; `DiskgraphNestedTrainer` initializes feature access and
`graph_schema` from the native runtime. The base `Trainer.init()` no longer
implements store-based training.

Indexed reads preserve the legacy missing-data fallbacks: an empty feature frame,
sequential placeholder primary keys, or zero timestamps. Partial responses retain
the returned rows and available feature columns. Empty node selections return
empty results without accessing the engine.

Run commands from the repository worktree after installing the normal Kumo development environment with `make install-venv`. `make test-kumo-core` runs the complete package-owned CPU suite, and `make check-kumo-core` runs Flake8's Pyflakes rules across the full package, ty across the migrated capability tree, and package metadata validation. The package remains temporarily excluded from the root YAPF/isort/full-Flake8 formatting policy pending the planned repository-wide Ruff migration.

`make test-kumo-core-consumers` exercises the focused Kumo and Kumo Studio integration surface affected by the package cutover, including training and AutoML, evaluation and explanation, worker/image entry points, and retained application consumers.

`make test-kumo-core-artifact` builds both distribution formats, installs the wheel without the source checkout on `PYTHONPATH`, and runs a small CPU train/evaluate/explain round trip against the installed artifact. It uses the worktree environment's already-resolved native dependencies while ensuring the imported `kumo_core` itself comes from the wheel.

On a CUDA-capable development machine, `make test-kumo-core-gpu` selects the retained device-parametrized package cases. The focused, non-required Kumo Core GPU workflow runs on manual dispatch and, for trusted in-repository PRs, when the existing `ml-algorithms` component label triggers a workflow event or a labeled PR is subsequently updated; bot-applied labels may require that subsequent update because `GITHUB_TOKEN` events do not launch workflows. The retired Triton workflow is not part of this package.

Kumo is not yet a uv workspace. These commands operate on `packages/kumo-core` explicitly and do not rely on workspace discovery.

## Source identities

Provider authentication uses `kumo_core.sources.principals.Principal` values.
Engine connectors normalize convenience identities such as `S3Identity` before
constructing their backends. Configuration and explicit credentials travel with
that value; ambient credentials and token-file contents are resolved on the
receiving worker. Backends authenticate from explicit principals,
not from names, IDs, or slug-only metadata.

Snowflake and BigQuery backends require a `SnowflakeConnection` or
`BigQueryConnection`, constructed by their engine connector and shared between its
backends. Direct provider callers must explicitly construct that owner from a
principal, for example `SnowflakeSourceBackend(SnowflakeConnection(principal))`.
These backends use the supplied connection owner for every operation.

Object-store connectors default to explicit ambient identities: `S3Identity()`,
`GCSIdentity()`, and `ADLSIdentity()`. Their backends require `identity=principal`,
including for ambient authentication; connector metadata does not select credentials.
For example:

```python
from kumo_core.sources.principals import Principal
from kumo_s3.backend import S3SourceBackend
from kumoapi.data_source import S3AmbientAuthentication, S3IdentityConfig

principal = Principal(
    name="source-reader",
    config=S3IdentityConfig(authentication=S3AmbientAuthentication()),
    credentials=None,
)
backend = S3SourceBackend(identity=principal)
```

ADLS ambient principals use `ADLSAmbientIdentityConfig`, which selects Azure's
runtime credential chain and derives the cloud from the storage endpoint unless
explicitly constrained. `ADLSIdentity(tenant_id=..., client_id=...)` selects a
workload identity. Hosted ADLS identity configuration requires tenant, client, and
cloud bindings; the service SDK's identity-management API is separate.

Missing principals and name/ID-only inputs are rejected before credential discovery.

Snowflake and BigQuery engine connectors each own their lazy authenticated
connections and share them between their source and sink backends. Separate
connectors never share sessions or clients, even with identical principal names.
Connection owners release resources in `__del__` as best-effort garbage-collection
cleanup. Call `connector.close()` or `connection.close()` for prompt release;
later operations reconnect. Call `close()` from a `finally` block when cleanup
must run at a known lifetime boundary. Retain the connector or owner while using
borrowed SDK clients or raw Snowpark sessions. Stage filesystems retain their
connection owner for as long as the filesystem is referenced.
Serialization retains authentication configuration and explicit credentials, but
not live connections or locks, so receiving workers open their own connections.
ADLS separately maintains its provider-owned process cache and exposes
`kumo_adls.session.close()` for cleanup.

Snowflake stage access uses the connector's sink filesystem, including snapshot
export/restore and MLOps artifacts. Shared stage-filesystem helpers implement
the file operations.
