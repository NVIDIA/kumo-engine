# ComputeCluster artifact distribution

`ComputeCluster` prepares graph snapshots and training tables on Ray workers
and distributes verified local copies. Downloads overlap uploads. Durable
publication commits independently of replica readiness, and references remain
usable after a cluster closes.

Install the `ray` extra of the candidate Engine wheel. Initialize Ray yourself;
the cluster closes only its own actors. Workers need the same Engine and
DiskGraph versions, access to source connectors, a shared artifact destination,
and enough local disk for their graph and table copies.

```python
import ray
import kumo.engine as kumo
import kumo.settings as settings

ray.init(address="auto")
root = "s3://my-bucket/kumo-artifacts"
settings.configure(
    cluster_config=settings.ComputeClusterConfig(
        num_workers=2,
        worker_root="/mnt/nvme/kumo",
        resources={"local_disk": 1},
    ),
    artifact_root=root,
)
with kumo.mlops(kumo.MLOps(root)):
    snapshot = graph.snapshot()
    table = pquery.generate_training_table(snapshot)

# Release owned actors and return future snapshots to local execution.
settings.configure(cluster_config=None)
```

`configure` owns one process-wide cluster; there is no
`ComputeCluster` context manager. Scratch-only updates preserve the existing
pool. Explicit `cluster_config=None` closes it, retaining local caches and the
caller-owned Ray runtime. `kumo.engine.configure` delegates to shared settings;
`kumo.engine.init` defaults to selecting local execution.

The normal graph/query APIs always return `GraphSnapshot` and `TrainingTable`.
With a configured cluster, they prepare artifacts remotely and return handles
after selected workers become ready. Durable references stay internal; identity,
graph schema, provenance, and generation settings are available on the driver
without downloading artifact files.

```python
snapshot = graph.snapshot()                       # GraphSnapshot in either mode
query = kumo.PredictiveQuery(graph, "PREDICT users.target FOR EACH users.id")
table = query.generate_training_table(snapshot)    # TrainingTable in either mode

# export() runs where the artifact is prepared (on a worker in cluster mode).
snapshot.export(kumo.SnapshotOutputConfig(destination, "snapshots/backup"))
table.export(kumo.TrainingTableOutputConfig(destination, "training_rows"))

# Explicitly download when caller-local files or local training are needed.
local_snapshot = snapshot.materialize_local()
local_table = table.materialize_local()
```

`materialize_local()` returns the same object when it is already local. Remote
handles restore into the caller's current scratch directory through the existing
verified loaders, even after the cluster closes. Local path properties
(`index_path`, `train_table_path`, `manifest_path`, and `staging_dir`) raise a clear
error on remote handles directing the caller to `materialize_local()`. Remote
`export()` and query generation require an active cluster using the handle's
original artifact root. Export destinations must be accessible from workers.
`TrainingTable.tt_id` exposes the producer's native table ID; each restored copy
has its own native ID, while the logical `id` stays unchanged.

`kumo.get_compute_cluster()` exposes the configured pool for explicit operations
and retries. Its `replicate(handle)` method restores an artifact and its graph
dependency on every selected worker. It is safe to repeat. A failure raises
`ArtifactReplicationError` with the committed `artifact` and `failed_nodes`;
healthy copies and the pool remain usable. Reconfigure to select replacement
nodes, then replicate the same handle.

## Shared storage and MLOps

An `ArtifactStore` accepts the same `artifact_root` inputs as `MLOps` and
`ComputeCluster`: a URI/path or a `(connector, path)` pair. A stage needs its connector, for example
`ArtifactStore((snowflake_connector, "@DB.SCHEMA.STAGE/kumo"))`. A local path
must refer to a filesystem shared by every worker; ordinary machine-local
directories are suitable only for tests on one machine.

MLOps and the cluster share storage normalization and connector authentication.
Both publish snapshots through `ArtifactStore.publish_snapshot()` at the existing
`snapshots/<graph>/<version>/` path. The native exporter retains its generation
and commit-marker mechanism; there is no additional build directory or alias.
Transfers use the range-checksummed exporter and atomic native loader.

Both publish training tables through `ArtifactStore.publish_training_table()`.
Portable Parquet files, split and weight columns, provenance, and `_SUCCESS`
remain directly under `training_tables/<id>/`, so ordinary Parquet readers can
continue reading that directory. A completed export is reused by table identity.
Checksums are computed during upload; an older completed export is checksummed
once when its cluster metadata is first needed. Rows-only MLOps storage does not
implicitly upload a graph. A cluster can attach its graph dependency without
uploading the rows again.
Authentication is resolved in each worker, with identities restored when
connectors cross processes; no live filesystem client is shipped by the store.

The cluster's configured `artifact_root` is authoritative for remote operations.
Per-call `mlops=` settings and active MLOps blocks may use the same root; a
conflicting root is rejected before remote work. The same check runs when
configuring a cluster inside an existing MLOps block. Cluster preparation owns
publication, so matching MLOps settings do not trigger a second snapshot or table
upload. Worker table generation disables automatic MLOps storage before the
explicit cluster publication.
Reuse the same `artifact_root` value for both, as above, so connector/account
and path configuration agree. Creating an unused MLOps settings object does not
change the cluster's storage.

Tracking and registry options remain MLOps policy. Required cluster publication
and replication propagate failures independently of MLOps `store`/`on_error`
settings. Existing local calls retain their behavior when no cluster is selected.

## Pipelined transfer

Each selected node runs one Engine `_ArtifactWorker` actor. It contains core's
`ArtifactReceiver`, a regular Python object managing download pools and transfer
state. The actor forwards replication RPCs to this receiver; the receiver is not
a separate actor or worker process.

After each data file upload closes successfully, the producer broadcasts its
relative path, byte size, and SHA-256 to every peer. Receiver RPCs queue work in
bounded download pools and return without waiting for disk I/O. Receivers start
while subsequent snapshot or training-table files are still uploading.

Snapshot export uses the shared inventory uploader, with per-file notifications
for cluster replication and no callbacks or per-file SHA-256 hashing for ordinary MLOps.
Both paths retain the same retry, cancellation, and progress handling. Callback
failures are outside upload retries.

Snapshot files upload in parallel. Cluster table publication also uses bounded
parallel uploads, keeping at most one extra produced part beyond the upload
pool's capacity. Upload capacity follows the existing CPU/memory copy budget,
the table's part count, and a 32-worker cap. Ordinary MLOps table exports retain
their existing streaming behavior. Each receiver's download pool is capped by
its assigned Ray CPU budget and the shared 32-thread I/O limit.

After upload, durable metadata commits independently of peer readiness. The
producer then seals the complete download inventory, and receivers install the
verified prefetched files through the existing native loader. Snapshot files
move into native staging without a second bulk download or a second graph-sized
disk allocation. Native verification requires `_SUCCESS`, so it runs in a private
`.loading` directory before an atomic directory rename exposes the import. A
success marker alone is insufficient: the loader also checks file integrity and
export identity. The rename moves directory entries without copying file bytes
or rewriting embedded paths. Table parts likewise move into their local cache before native
normalization. A failed receiver can recover from the committed publication;
failed producers abort and drain uncommitted receiver work.

The store's publication and restoration methods also support low-level internal
transport. Normal SDK code uses the handles above and passes them directly to
`get_compute_cluster().replicate(handle)` when retrying placement.

## Identity, storage, and ownership

Graph references distinguish logical source identity from the native physical
build ID. Source staging resolves the data version once; unknown source
versions invalidate each new staging operation. An unknown version means the
connector cannot prove whether the source changed, rather than that its rows
cannot be read. It remains usable without cross-operation cache reuse; its fresh
identity token stays stable for the lookup and ingest of that one operation. Workers load the published
physical build, including when they already cached another build with the same
logical identity. Training-table references bind to that physical build and its
source-recording policy.

Small metadata records under `references/` describe the existing exports for
worker discovery and checksum verification. They do not redirect SDK load paths.
The snapshot's native commit marker and the table's `_SUCCESS` marker determine
which exports are complete. Replacing a snapshot at its existing path can
supersede an older physical reference; workers verify its identity and reject a
mismatched build. Worker caches distinguish full publication metadata, including
physical build identity and source-recording policy. Export ownership and
concurrent writes follow the existing MLOps exporters' rules.

One actor is placed on each eligible live node, excluding the driver's node.
Node discovery uses advertised capacities; actor admission still depends on
Ray's available resources. `cpus_per_worker` reserves that many Ray CPUs for
the actor's lifetime; omission reserves the selected node's advertised CPU
capacity. Reservations provide scheduler admission, not operating-system CPU
isolation. Sampling and remote training execution are outside this API.

Local cache installation uses verified downloads and file locks. Completed
snapshot and normalized table staging survive worker replacement. Portable
metadata stays unchanged; local paths are resolved at restoration time rather
than rewriting arbitrary JSON strings.
