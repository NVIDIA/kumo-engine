# kumo-settings

Process-wide settings shared by the Kumo packages, in the standard-library-only
module `kumo.settings`.

```python
import kumo.settings

kumo.settings.configure(scratch_dir="/mnt/nvme/kumo")
kumo.settings.scratch_dir()  # PosixPath('/mnt/nvme/kumo')
```

`configure` is the only way to change a setting. The scratch directory defaults to
`~/.cache/kumo-engine`. It must be a local filesystem path; whatever writes under it creates it.

From the monorepo root, run the tests with:

    pytest packages/kumo-settings/tests -q

## Remote artifact workers

`configure(cluster_config=ComputeClusterConfig(...), artifact_root="s3://bucket/artifacts")`
creates one process-wide ComputeCluster. Initialize Ray first. Omitting
`cluster_config` preserves the pool; passing `None` closes it and returns to local
execution. Scratch-only configuration remains lightweight and imports neither
Engine nor Ray. See [artifact distribution](../kumo-engine/docs/compute-cluster.md)
for global routing, upload notifications, and shared MLOps artifact roots.
