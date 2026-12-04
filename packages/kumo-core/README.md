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

## Heterogeneous batch representation

`kumo_core.diskgraph.hetero_batch` separates graph metadata from tensor storage.
`describe_hetero_batch(data)` returns metadata and the original CPU tensors,
without copying tensor values. A remote transport can carry these separately
and rebuild containers with `restore_hetero_batch()`.

For local IPC, `pack_hetero_batch()` copies tensors directly into one flat CPU
buffer per dtype. `unpack_hetero_batch()` restores views without copying values:

```python
from kumo_core.diskgraph.hetero_batch import pack_hetero_batch, unpack_hetero_batch

packed = pack_hetero_batch(data)
restored = unpack_hetero_batch(packed)
```

An optional `allocate=requirements_to_buffers` callback receives ordered
`BufferRequirement(dtype, elements)` records and returns flat CPU tensors in
that order. It must supply writable tensors and may use shared-memory or oversized
allocations. This module
does not own a pool or release leases; the allocator's caller must prevent
storage reuse while a consumer still reads it. Default allocations are ordinary
CPU tensors. Local IPC should supply shared allocations to avoid an additional
move into shared memory.

Schema version 2 identifies logical tensors separately from physical buffer
indices and element offsets. It preserves repeated tensor references, Arrow
primary keys, global/node/edge attributes, TensorFrame targets and extra fields,
and ragged, sequence and tokenized features. Distinct tensor views sharing an
original allocation become independent contiguous slices. Sparse, quantized,
non-CPU and gradient-requiring tensors are rejected.

Metadata dictionaries and lists are snapshotted. Arrow and NumPy metadata
buffers retain their original owners and must remain read-only during delivery.
This contract is not the version-1 format from the remote-sampling prototype.
Local subprocess Diskgraph loaders enable this transport by default for training,
validation, test and prediction. Workers sample and encode first, then copy into
shared dtype buffers. The main process reconstructs `HeteroData` before model
execution. With `pin_memory=True`, PyTorch pins each dtype buffer once before
reconstruction. Zero-worker and explanation loaders keep their direct path.
Set `LoaderKwargs(packed_batch_ipc=False)` (or the same DataModule argument) to
use the original object transport. Device transfer behavior is unchanged.

Remote transport integration, buffer pooling and direct encoder writes into
destination buffers are separate changes.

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
