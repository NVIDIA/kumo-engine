# ComputeCluster artifact distribution

`ComputeCluster` prepares graph snapshots and training tables on Ray workers
and distributes verified local copies. Publication commits to shared storage
before replication starts. References remain usable after a cluster closes.

Install the `ray` extra of the candidate Engine wheel. Initialize Ray yourself;
the cluster closes only its own actors. Workers need the same Engine and
DiskGraph versions, access to source connectors, a shared artifact destination,
and enough local disk for their graph and table copies.

```python
import ray
import kumo.engine as kumo

ray.init(address="auto")
store = kumo.ArtifactStore("s3://my-bucket/kumo-artifacts")
settings = kumo.MLOps(store)

with kumo.ComputeCluster(
    kumo.ComputeClusterConfig(
        num_workers=2,
        worker_root="/mnt/nvme/kumo",
        resources={"local_disk": 1},
    ),
    artifact_store=settings,
) as cluster:
    snapshot = cluster.snapshot(graph)
    table = cluster.generate_training_table(snapshot, query)
    replicas = cluster.replicate(table)
```

`query` is a PQL string. An optional third argument to
`generate_training_table` accepts `TrainingTableGenerationPlan`. Replicating a
table also restores its exact graph dependency. These APIs return
`SnapshotArtifact` and `TrainingTableArtifact`, not local `GraphSnapshot` or
`TrainingTable` objects. References contain durable identity, provenance, and
generation settings; they contain no worker-local artifact paths.

`replicate` returns one `ArtifactReplica` acknowledgement per selected worker.
It is safe to repeat. If a worker fails, `ArtifactReplicationError.artifact`
retains the committed publication and `failed_nodes` identifies incomplete
placements. Healthy copies and the cluster remain usable. Close and recreate
the cluster to select replacement nodes, then replicate the same reference.

## Shared storage and MLOps

An `ArtifactStore` accepts the same destinations as `MLOps`: a URI/path or a
`(connector, path)` pair. A stage needs its connector, for example
`ArtifactStore((snowflake_connector, "@DB.SCHEMA.STAGE/kumo"))`. A local path
must refer to a filesystem shared by every worker; ordinary machine-local
directories are suitable only for tests on one machine.

MLOps and the cluster share storage normalization and connector authentication.
Snapshots use the existing MLOps range-checksummed exporter and atomic native
loader. Training tables use its streaming portable Parquet exporter, retaining
the split and weight columns. Checksums are computed during table uploads.
Authentication is resolved in each worker, with identities restored when
connectors cross processes; no live filesystem client is shipped by the store.

MLOps tracking, registry integration, and `store`/`on_error` policies remain
optional MLOps behavior. Required cluster publication and replication propagate
failures independently of those policies. Existing local Engine calls and
ordinary MLOps export locations retain their behavior.

For caller-local preparation, publish directly with
`store.publish_snapshot(local_snapshot)` and
`store.publish_training_table(local_table, snapshot_reference)`, then pass the
references to `cluster.replicate`. Conversely, explicitly materialize a local
object with `store.restore_snapshot(reference)` or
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
