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
root = settings.ArtifactRoot(location="s3://my-bucket/kumo-artifacts")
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

The normal graph/query APIs route through the singleton and return portable
`SnapshotArtifact` and `TrainingTableArtifact` references. These contain durable
identity, provenance, and generation settings without worker-local artifact
paths. Both operations wait for selected workers to become ready.

`kumo.get_compute_cluster()` exposes the configured pool for explicit operations
and retries. Its `replicate(reference)` method restores an artifact and its graph
dependency on every selected worker. It is safe to repeat. A failure raises
`ArtifactReplicationError` with the committed `artifact` and `failed_nodes`;
healthy copies and the pool remain usable. Reconfigure to select replacement
nodes, then replicate the same durable reference.

## Shared storage and MLOps

An `ArtifactStore` accepts the same destinations as `MLOps`: an `ArtifactRoot`,
a URI/path, or a `(connector, path)` pair. A stage needs its connector, for example
`ArtifactStore((snowflake_connector, "@DB.SCHEMA.STAGE/kumo"))`. A local path
must refer to a filesystem shared by every worker; ordinary machine-local
directories are suitable only for tests on one machine.

MLOps and the cluster share storage normalization and connector authentication.
Snapshots use the existing MLOps range-checksummed exporter and atomic native
loader. Training tables use its streaming portable Parquet exporter, retaining
the split and weight columns. Checksums are computed during table uploads.
Authentication is resolved in each worker, with identities restored when
connectors cross processes; no live filesystem client is shipped by the store.

The cluster's configured `artifact_root` is authoritative for remote operations.
Per-call `mlops=` arguments are rejected to keep the destination unambiguous.
An active MLOps block may use the same root; a conflicting root is rejected before remote work. The
same check runs when configuring a cluster inside an existing MLOps block.
Reuse one `ArtifactRoot` configuration for both, as above, so connector/account
and path configuration agree. Creating an unused MLOps settings object does not
change the cluster's storage.

Tracking and registry options remain MLOps policy. Required cluster publication
and replication propagate failures independently of MLOps `store`/`on_error`
settings. Existing local calls retain their behavior when no cluster is selected.

## Pipelined transfer

After each data file upload closes successfully, the producer broadcasts its
relative path, byte size, and SHA-256 to every peer. Receiver RPCs queue work in
bounded download pools and return without waiting for disk I/O. Receivers start
while subsequent snapshot or training-table files are still uploading.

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
disk allocation. Table parts likewise move into their local cache before native
normalization. A failed receiver can recover from the committed publication;
failed producers abort and drain uncommitted receiver work.

For caller-local preparation, publish directly with
`store.publish_snapshot(local_snapshot)` and
`store.publish_training_table(local_table, snapshot_reference)`, then pass the
references to `kumo.get_compute_cluster().replicate` during remote execution.
Conversely, explicitly materialize a local object with `store.restore_snapshot(reference)` or
`store.restore_training_table(reference)`. Restoration uses the caller's
configured scratch directory and the same native loading and normalization
paths as remote workers.

## Identity, storage, and ownership

Graph references distinguish logical source identity from the native physical
build ID. Source staging resolves the data version once; unknown source
versions invalidate each new staging operation. Workers load the published
physical build, including when they already cached another build with the same
logical identity. Training-table references bind to that physical build and its
source-recording policy.

Immutable graph exports live under `snapshots/builds/`; table exports live under
`training_tables/<id>/builds/`. Small atomic metadata records under `references/`
select completed publications. Concurrent table producers use distinct build
locations, so the last reference update cannot mix their files. Superseded
publications and diagnostic partial files are retained; this change introduces
no automatic eviction or durable garbage collection.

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
