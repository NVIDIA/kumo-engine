<!-- This README is also the PyPI project description: keep every link absolute. -->
<p align="center">
  <img height="180" src="https://raw.githubusercontent.com/NVIDIA/kumo-engine/main/ui/src/images/kumo_logo_green.svg" alt="Kumo" />
</p>

# Kumo Engine

**Kumo Engine is an accelerator for context generation over structured data.** It stores your tables and their relationships as a graph on disk and, for each entity, samples the related records up to its prediction time. Describe what to predict in one query, and Kumo Engine uses that context to train and run predictive models directly on your relational data.

Kumo Engine is part of [NVIDIA Kumo](https://docs.nvidia.com/sdgm/about-nvidia-kumo/overview), a family of open models and accelerated libraries for predictive AI on tabular, relational, and time-series data. For an overview of its capabilities and design, see the [Kumo Engine repository](https://github.com/NVIDIA/kumo-engine).

## Installation

```bash
pip install kumo-engine
```

| Requirement | Details |
| --- | --- |
| Python | CPython 3.11 or later |
| Operating system | Linux x86-64 or ARM64 with glibc 2.34 or later, macOS 14 or later on Apple silicon, or Windows 10 / Windows Server 2016 or later on x86-64 CPU. |
| CPU | AES and SSE2 instructions on x86-64, or AES and NEON on ARM64 |
| GPU | An NVIDIA GPU for production workloads. The quickstart and other small datasets also run on a CPU or an Apple silicon GPU. The Apple silicon GPU needs macOS 15 or later. On macOS 14, pass `accelerator="cpu"` to `Trainer`, `Trainer.load` and `Trainer.load_from_connector`. |
| Storage | A local NVMe SSD for production workloads. Network-attached volumes, such as Amazon EBS, make sampling much slower. |

The base package reads and writes local CSV and Parquet files and includes
experimental snapshot-backed FM payload loading through `kumo.fm`. Optional
extras add connectors and additional features; combine them as needed, for
example `pip install "kumo-engine[snowflake,text]"`.

| Extra | Adds |
| --- | --- |
| `cpu` | CPU Faiss for recommendation retrieval on Linux ARM64 |
| `s3` | Amazon S3 |
| `gcs` | Google Cloud Storage |
| `adls` | Azure Data Lake Storage Gen2 |
| `bigquery` | BigQuery |
| `snowflake` | Snowflake, including Snowflake notebooks |
| `databricks` | Databricks, including Databricks notebooks |
| `text` | Encoding for free-text columns, such as descriptions or reviews, with GloVe 6B 50d word vectors |
| `mlflow` | MLflow run tracking and model registry |
| `sagemaker` | SageMaker managed MLflow |
| `cluster` | Ray for remote preparation, sampling, and feature encoding |
| `pytorch` | (Experimental) `kumo.pytorch`, for training your own PyTorch models on your tables |

Kumo Engine defaults to CPU for training and model loading on native Windows; use WSL2 for NVIDIA GPU workloads. On other platforms it selects an NVIDIA GPU or an Apple silicon GPU when available, and CPU otherwise. To choose the device explicitly, pass `accelerator="gpu"`, `"mps"`, or `"cpu"` to `Trainer`.

On Windows, install the [latest Microsoft Visual C++ v14 x64 Redistributable](https://aka.ms/vc14/vc_redist.x64.exe) and [enable Win32 long paths](https://docs.python.org/3.14/using/windows.html#removing-the-max-path-limitation) for paths longer than 260 characters.

Recommendation tasks use Faiss for retrieval. The base install includes GPU Faiss on Linux x86-64 and CPU Faiss on macOS and Windows. On Linux ARM64, install `pip install "kumo-engine[cpu]"` and choose `accelerator="cpu"` for CPU retrieval. For GPU Faiss on Linux ARM64, follow the [DGX Spark guide](https://github.com/NVIDIA/kumo-engine/blob/main/packages/kumo-engine/dgx-spark.md), which also covers CUDA training on ARM64.

On NVIDIA GPUs, the optional `torch-scatter` package speeds up some training workloads. Install the build for your PyTorch and CUDA versions as described in [PyG's installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

## Quickstart

This example trains a model that predicts which users will place an order in the next 30 days, using a sample dataset of users and orders that ships with the package.

```python
from kumo.engine import (Edge, FileConnector, Graph, PredictiveQuery, Table,
                         Trainer, datasets)

files = FileConnector(root_dir=datasets.shop())
users = Table.from_source_table(files["users"], primary_key="user_id")
orders = Table.from_source_table(files["orders"], primary_key="order_id",
                                 time_column="order_time")
graph = Graph(
    tables={"users": users, "orders": orders},
    edges=[Edge(src_table="orders", fkey="user_id", dst_table="users")],
)
snapshot = graph.snapshot()

pquery = PredictiveQuery(
    graph, "PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id")
trainer = Trainer(pquery.suggest_model_plan(snapshot))
training_result = trainer.fit(pquery.generate_training_table(snapshot),
                              snapshot=snapshot)

result = trainer.predict(pquery.generate_prediction_table(snapshot),
                         snapshot=snapshot, binary_classification_threshold=0.5)
print(result.frame.head())
```

When training completes, the example prints the first five predictions:

```text
   ENTITY  TARGET_PRED  False_PROB  True_PROB
0     625         True    0.118336   0.881664
1     631         True    0.110448   0.889552
2     505         True    0.172911   0.827089
3     519        False    0.939077   0.060923
4     752        False    0.939077   0.060923
```

`result.frame` has one row per user, with the predicted label `TARGET_PRED` and the class probabilities `False_PROB` and `True_PROB`. The prediction time defaults to the latest `order_time` in the snapshot, so predictions cover the 30 days after it. Exact values can differ between runs. To use your own data, point `FileConnector` at a directory of CSV or Parquet files.

`graph.snapshot()` writes the graph to a scratch directory, `~/.cache/kumo-engine` by default, which also holds training runs, model bundles, and predictions. If your home directory is on a network volume, such as an Amazon EBS boot volume, call `kumo.engine.configure(scratch_dir=...)` before snapshotting to use a directory on a local NVMe SSD instead. Each snapshot call uses the current scratch root, including calls on an existing `Graph`.

ID-only monitoring lookups and `GraphSnapshot.load_from_connector()` also use
the current scratch root. After changing roots, pass existing handles as
`snapshot=` and `training_snapshot=` to `score_drift()` to read their original
local statistics, or provide an MLOps root holding their exports. Loading an
export imports it into the current root; `graph=` compares its schema and
sources, not its destination root. Kumo manages local snapshot storage;
export locations and logical snapshot IDs remain stable.

`generate_training_table()`, `TrainingTable.from_source_table()`, and row-export
loading produce rows and split metadata. `Trainer.fit()` owns native ingestion
against the snapshot selected for that fit.

## Prepare artifacts on Ray

Install `kumo-engine[cluster,s3]` for the S3 example below (substitute your storage
provider extra as needed), and initialize a Ray cluster with a CPU-capable
node other than the driver. Configure shared artifact storage once:

```python
import kumo.engine as kumo
import ray

ray.init(address="auto")
cfg = kumo.MLOps("s3://my-bucket/kumo", on_error="raise")
kumo.configure(compute_cluster=kumo.ComputeClusterConfig(mlops=cfg))
snapshot = graph.snapshot()
table = pquery.generate_training_table(snapshot)
```

The Ray cluster must be trusted. The producer and replicas share the configured
MLOps connector and authentication. Worker handles ask the producer for a
node-local replica, then load artifacts directly from that replica.

Snapshot and row generation run on one remote producer. Snapshot files stream
to every targeted node as uploads finish. Each receiving replica downloads up to
four files concurrently, including files recovered after missed notifications.
Final validation waits for active transfers before exposing the local artifact.
Each `generate_training_table()` call generates rows anew, including concurrent
calls with the same arguments. Existing `TrainingTable` objects can be reused
across fits. Generated rows use the existing MLOps export under
`training_tables/<id>/` for driver loading and restoring fit inputs after producer
recovery, without a second row upload. They are not broadcast to sampling nodes. The driver
retains a row copy for existing validation and export APIs. The provenance sidecar
also records native preparation metadata. Restoration preserves prepared labels,
weights, timestamps, and splits without consulting a graph snapshot or rerunning
`from_source_table()`. Remote restoration requires this metadata; older exports
must be regenerated.

`Trainer.fit(table, snapshot=snapshot)` offloads native ingestion to the remote
producer, using the fit's selected snapshot and a per-fit extension identity.
The ingested extension is published under `native_training_tables/<fit-id>/`
and restored on each targeted node before sampling/task materialization proceeds.
Generation itself performs no ingestion. Without ComputeCluster, fit retains
its normal local ingestion path. Model training and tracking remain on the caller.

With ComputeCluster configured, each fit and refit starts one sampler actor per
available Ray CPU on each eligible remote node. Actors load the published native extension, bind the
task manifest to node-local paths, and sample and encode batches using that
trial's fitted feature and target encoders. The trainer receives encoded batches
as workers finish. Fit-owned sampler actors stop on success and failure; Ray
remains active.
By default, a node with C whole available Ray CPUs runs C actors with two native
threads each, for 2C native sampling threads. Each actor reserves one Ray CPU.
Available CPUs already exclude the producer's retained CPU and other reservations. Set
`ComputeClusterConfig(mlops=cfg, sampling_threads=4)` to override the native threads
per actor while retaining the same actor count. Use an explicit thread count for
controlled performance comparisons. Seeded uniform neighbor sampling does not
include thread count in its random seed. When no other remote CPU is free, the
serial preparation actor reuses its reserved CPU for sampling. Fit cleanup releases its
sampler state and retains the preparation actor for subsequent operations.
Training, validation, test, and prediction use remote sampling with zero
DataLoader subprocess workers and completion-order delivery. Evaluation and
prediction batches retain their primary keys and timestamps. Standalone evaluation
and prediction own sampler pools for their full execution; prediction publishes
its own ingested extension bound to the selected snapshot. Cluster prediction
currently requires `Trainer.predict(..., num_workers=1)`: this is one scorer
process using all sampler actors. Additional scorer subprocesses are rejected.
Auxiliary RHS loaders and explanations retain their local paths, so graph artifacts
must remain available on the driver. Without ComputeCluster, local loader worker
settings are preserved. Final actor disposal attempts every owned sampler and
waits for termination independently of other workloads' CPU reservations. Disposal
failures log warnings and leave successful results or original training errors
intact. A producer whose sampling state cannot be released is marked for replacement
before the next operation. Sampling failures and drain failures after an otherwise
successful phase still fail the operation; a drain failure during error handling
is logged without replacing the original error.

On Databricks, initialize Ray on the intended compute before calling
`kumo.configure`. Install matching `kumo-engine[cluster,databricks]` and native
builds on the driver and workers. A shared volume can hold the artifact root:
`cfg = kumo.MLOps((databricks, "/Volumes/main/kumo/artifacts"), on_error="raise")`.
After configuration, use the same snapshot, training-table, and `Trainer.fit()`
calls above. Samplers return HeteroData directly through Ray. A registered tensor
codec exposes each tensor's logical CPU bytes through NumPy, avoiding PyTorch
storage pickling and graph packing. On receipt, each tensor copies its logical
bytes into private, writable CPU storage. Retained metric targets do not pin Ray
batch buffers, and in-place writes cannot modify stored objects. Matching builds
are required across the cluster.
Built-in text vocabularies accompany fitted encoders so samplers
can tokenize without trainer-local model files or embedding vectors. Engine
negatives retain native default randomness unless an explicit negative seed is set.
CPU smoke validation at `3589706c21` passed on Databricks Runtime 17.3 LTS ML
with three `i3.xlarge` workers and one `i3.xlarge` driver, using Ray 2.60.0 and
Torch 2.7.0. It covered sampling and encoding on all three workers, both refits,
sampler cleanup, and prediction from the reloaded model. The test selected
`faiss-cpu==1.14.3` in place of the wheel's Linux GPU Faiss dependency and retained
conflicts among preinstalled image packages. Other runtime and GPU profiles
require separate validation.

Matching concurrent snapshot and fit-ingestion requests share work. Valid publications are
reused on retries. Snapshot identity includes timestamp precision and source
recording; unknown source versions select fresh snapshots. The snapshot export
format stays unchanged. Pinned snapshot handles reject replaced generations.

All workers need the same engine and native builds, access to source paths and
credential files, and a scratch directory shared by processes on each node.
Pass explicit identities to transport credentials; ambient authentication is
resolved on each worker. Trackers and registries stay outside preparation.
Use `mlops=` and `kumo.mlops` for model training as usual; cluster-routed
preparation rejects both.

After configuration, `cluster = kumo.compute_cluster()` returns the active
cluster. For subsequent Ray tasks, pass `cluster.handle` and
`snapshot.artifact_handle` or `table.artifact_handle`. Inside a task,
`runtime.load(handle)` returns the artifact on that node, including nodes
that joined after publication. Call `kumo.shutdown_compute_cluster()` to stop
owned actors and clear configuration. Ray and stored artifacts are retained.

The integration tests start a local Ray cluster with multiple logical nodes.
Ray is included in the repository test dependencies and installed by `uv sync`:

```bash
.venv/bin/python -m pytest packages/kumo-engine/test/test_compute_cluster.py -k multinode
.venv/bin/python -m pytest packages/kumo-engine/test/test_remote_sampling.py
```

## Next Steps

### Use a Coding Agent

The bundled agent skill teaches your coding agent the Kumo Engine API, so it can build, train, and run models on your data. To install it for the coding agents on your machine, run:

```bash
python -m kumo.engine.skills
```

In a Databricks notebook, call `kumo.engine.install_skills()` to install it for Genie Code. For Cortex Code in a Snowflake notebook, call `kumo.engine.install_skills("coco", scope="workspace", workspace="<workspace>")`. See [Get Started with Agents](https://docs.nvidia.com/sdgm/kumo-engine/get-started-with-kumo-engine/agents).

### Visualize Table Relationships

Before training, check your tables, keys, and relationships in an interactive notebook diagram, or export the diagram as SVG, PDF, or Markdown:

```python
graph.visualize()
_ = graph.visualize("graph.pdf", show_cols=True)
```

See [Visualize Table Relationships](https://docs.nvidia.com/sdgm/kumo-engine/user-code-guide/set-up-a-graph/graphs#visualize-table-relationships).

### Explain a Trained Model

`training_result.explanations` reads the column importance scores and other diagnostics recorded during training:

```python
explanations = training_result.explanations
if explanations.availability["gradient"].available:
    print(explanations.gradient_scores().to_pandas())
```

See the [training and batch prediction explanations guide](https://github.com/NVIDIA/kumo-engine/blob/main/packages/kumo-engine/explainability.md) for plots, column cohorts, sampled graphs, and opt-in prediction explanations.

### Train Your Own PyTorch Model (Experimental)

`kumo.pytorch` builds point-in-time-correct batches from your tables, using the same DiskGraph engine, for a PyTorch model you write yourself. Install it with `pip install "kumo-engine[pytorch]"`. Its API can change in any release without deprecation warnings. See the [kumo-pytorch README](https://github.com/NVIDIA/kumo-engine/blob/main/packages/experimental/kumo-pytorch/README.md).

### Track Mutable Tables (Temporal History)

If your tables have mutable attributes or foreign keys, pass an audit log to `graph.snapshot(history=..., history_mode="versions" | "event_table", allow_mutable_fkeys=...)` for leakage-free point-in-time sampling and training-table generation (with configurable `history_semantics` and virtual `T__versions` views). See the [Temporal History guide](https://github.com/NVIDIA/kumo-engine/blob/main/packages/kumo-engine/docs/temporal-history.md).

### Run in Production

For run tracking, model versioning, and drift monitoring with MLflow, Databricks, SageMaker, or Snowflake, see the [MLOps guide](https://github.com/NVIDIA/kumo-engine/blob/main/packages/kumo-engine/docs/mlops.md).

## Documentation

- [Kumo Engine documentation](https://docs.nvidia.com/sdgm/kumo-engine/get-started-with-kumo-engine/overview): prerequisites, setup guides, and end-to-end workflows.
- [User Code Guide](https://docs.nvidia.com/sdgm/kumo-engine/user-code-guide/set-up-a-graph/tables): connect data, define tables and graphs, train, and predict.
- [Predictive Query Examples](https://docs.nvidia.com/sdgm/kumo-engine/get-started-with-kumo-engine/workflows-and-solutions/predictive-query-examples): common prediction tasks written as predictive queries.
- [Release notes](https://docs.nvidia.com/sdgm/kumo-engine/resources/release-notes): changes, compatibility, and known issues for each release.

## Support

Report bugs and request features in [GitHub Issues](https://github.com/NVIDIA/kumo-engine/issues). To report a security vulnerability, follow [SECURITY.md](https://github.com/NVIDIA/kumo-engine/blob/main/SECURITY.md) instead of opening an issue.

## License

Kumo Engine is licensed under the [Apache License 2.0](https://github.com/NVIDIA/kumo-engine/blob/main/LICENSE). The wheel also bundles third-party components under their own licenses, listed in [THIRD-PARTY.txt](https://github.com/NVIDIA/kumo-engine/blob/main/THIRD-PARTY.txt).
