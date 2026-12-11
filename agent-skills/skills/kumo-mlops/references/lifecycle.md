# The MLOps lifecycle

Source: shipped package (`kumo.engine._mlops`), unless a section names another module.

## Artifact root by host

`kumo.MLOps(artifact_root, ...)` takes a URI or local path, or a `(connector, path)` pair whose
path lies inside that connector's root. Use the row for the active host
(`hosts/<host>/adapter.md`):

| Host | Artifact root | Must already exist |
|---|---|---|
| Databricks Genie Code (on the cluster) | `'/Volumes/<catalog>/<schema>/<volume>/<prefix>'` | the Unity Catalog volume, which the user names |
| Databricks, from outside the workspace | `(dbx, '/Volumes/<catalog>/<schema>/<volume>/<prefix>')`, `dbx` a `kumo.DatabricksConnector` | the volume |
| Snowflake CoCo | `(sf, '@<DB>.<SCHEMA>.<STAGE>/<prefix>')`, `sf` a `kumo.SnowflakeConnector` | an internal stage created with `ENCRYPTION = (TYPE = 'SNOWFLAKE_SSE')` |
| Generic | a local or mounted path, `file://`, `s3://`, `gs://` or `abfss://` URI, or a `(connector, path)` pair | the bucket or container |

The table is for choosing a root to write to. To read back an existing root, use it as the user
gives it, on any host: a run stored under `s3://...` reloads from `s3://...`.

A stage path as a bare string (`'@DB.SCHEMA.STAGE/...'`) is refused: a stage needs its connector.
A client-side encrypted stage is refused when read (Source: shipped package
(`kumo_snowflake.stage_fs`)); ask the user for a server-side encrypted stage rather than creating
one unasked. The identity that runs the notebook needs list, read, write and delete rights under
the root. `kumo.MLOps(...)` checks them when it is created, unless `store=False`, and raises
`PermissionError` naming the root when it cannot write. On an object store or a stage it writes
and deletes a probe file; on a local or mounted path, a Unity Catalog volume path included, it only
asks the operating system whether the directory is writable, so a missing grant can still surface
later, when the first artifact is stored.

### Object-store credentials

A bare `s3://`, `gs://` or `abfss://` string builds a connector with no identity, which reaches
the bucket only through the ambient credentials of the machine that runs the notebook. When the
user names an identity, or the host has no ambient access to that bucket, pair the root with a
connector that carries it, rooted at the same URI:

```python
ROOT = 's3://<bucket>/<prefix>'                     # the root, verbatim
cfg = kumo.MLOps((kumo.S3Connector(root_dir=ROOT, identity=kumo.S3Identity(role_arn=ROLE_ARN)),
                  ROOT), store=False)               # store=False to read; omit it to write
```

The other buckets take the same pair, each connector with its own identity:

| Root | Connector | Identity |
|---|---|---|
| `s3://` | `kumo.S3Connector(root_dir=ROOT, identity=...)` | `kumo.S3Identity(role_arn=...)`, or `access_key_id=` with `secret_access_key=` |
| `gs://` | `kumo.GCSConnector(root_dir=ROOT, identity=...)` | `kumo.GCSIdentity(service_account_key=<the key JSON as a dict>)`, or `workload_service_account_email=` |
| `abfss://` | `kumo.ADLSConnector(root_dir=ROOT, identity=...)` | `kumo.ADLSIdentity(tenant_id=..., client_id=...)` |

A key kept in a secret is read where the notebook runs, as the host adapter reads secrets, and a
JSON key is parsed with `json.loads` before it is passed. Ask for the identity when the user has
not named one; never invent one.

## Fit under MLOps

`graph`, `pq` and `model_plan` are the ones confirmed at the gates; MLOps changes none of them.

The block must contain `graph.snapshot()` and `pq.generate_training_table()` as well as `fit`.
A snapshot or training table made before the block is not stored, and the model's lineage then
stops at the model. In a notebook whose workflow takes the snapshot and builds the training table
in earlier cells, those calls move into the MLOps cell; they are not repeated before it.

```python
import kumo.engine as kumo

cfg = kumo.MLOps(ARTIFACT_ROOT, on_error='raise')   # the root confirmed at the gate

with kumo.mlops(cfg):
    snapshot = graph.snapshot()
    training_table = pq.generate_training_table(snapshot)
    trainer = kumo.Trainer(model_plan)
    training_result = trainer.fit(training_table, snapshot=snapshot)

print('artifact root:', ARTIFACT_ROOT)
print('snapshot:', snapshot.id)
print('training table:', training_table.id)
print('model:', training_result.id)
```

A fit that also publishes to a registry keeps its `export_config=` exactly as
[model persistence](../../kumo-model-persistence/references/reuse.md) writes it, inside the block.

## Score under MLOps

Inside the block, `predict` also stores the prediction run. Build the population and choose the
scoring options exactly as the scoring workflow says
(`kumo-data-science/accept/batch_inference.md`); this example is binary classification.

```python
with kumo.mlops(cfg):
    snapshot = graph.snapshot()
    population = pq.generate_prediction_table(
        snapshot, prediction_time=SCORING_TIME,
        plan=trainer.training_table_generation_plan)
    prediction = trainer.predict(
        population, snapshot=snapshot,
        binary_classification_threshold=THRESHOLD,
        output_config=OUTPUT_CONFIG)        # the destination confirmed at the gate
print('prediction:', prediction.id, prediction.num_rows)
```

`output_config=` and `export_config=` still write only to their own destination. The copy under
the artifact root is in addition to it, never instead of it.

## When MLOps fails

The fit or prediction runs first; storing comes after it. With `on_error='warn'`, the default, a
storing failure is only a warning and the call returns normally, which is easy to miss in a
notebook. Generate `on_error='raise'` unless the user chose `warn`: the call finishes its work,
then raises `RuntimeError` whose cause is the MLOps failure. After a fit raises this way, the
trained model is still `trainer.result`. Do not refit to recover it; report what was not stored.
After `predict` raises this way, the predictions are already written to `output_config`; do not
score again to recover them. Report that the prediction run was not stored under the root. A
snapshot or training table that fails to store raises before the fit starts, so nothing was
trained: report it and fix the root before running the cell again.

## Scope of the block

- `with kumo.mlops(cfg):` covers calls on the current thread or asyncio task. A call outside every
  block runs without MLOps, even on a model trained inside one.
- `mlops=cfg` on a single call (`graph.snapshot`, `generate_training_table`, `fit`, `predict`)
  replaces the enclosing block for that call; an inner block replaces an outer one.
- `store=` limits what is stored: any of `'snapshot'`, `'training_table'`, `'model'`,
  `'prediction'`; `True` (the default) stores all four, `False` none. Use it only when the user
  asks to store less, and restate the kinds at the gate.

## Layout and read-back

Under the root (Source: shipped package (`kumo.engine._mlops`, `kumo.engine.trainer.trainer`)):

| Artifact | Path | Id reported as |
|---|---|---|
| Graph snapshot | `snapshots/<graph id>/<data version>/` | `snapshot.id`, `<graph id>@<data version>` |
| Training table | `training_tables/<training table id>/` | `training_table.id` |
| Model bundle | `models/<model id>/` | `training_result.id` |
| Prediction run | `predictions/<prediction id>/` | `prediction.id` |

Each reloads by the id the run reported. Take the id from the user or the earlier run's report.
Do not pick the newest by listing the root. To only read, build the config with `store=False`:
it skips the write probe, so it writes nothing under the root.

```python
cfg = kumo.MLOps(ARTIFACT_ROOT, store=False)   # the root the artifacts were stored under, verbatim
snapshot = kumo.GraphSnapshot.load_from_connector(cfg, id=SNAPSHOT_ID)
trainer = kumo.Trainer.load_from_connector(cfg, path=f'models/{MODEL_ID}')
prediction = kumo.PredictionResult.load_from_connector(cfg, path=f'predictions/{PREDICTION_ID}')
```

A stored training table reloads against its query and snapshot, so rebuild `graph` and `pq` from
the recorded definition first:

```python
training_table = kumo.TrainingTable.load_from_connector(
    cfg, path=f'training_tables/{TRAINING_TABLE_ID}', pquery=pq, snapshot=snapshot)
```

Passing it to `trainer.fit()` retrains on exactly the stored rows. That is a new fit: it needs
the user's request, like any other.

Load only artifacts from a root the user trusts. A reloaded model is a fitted `Trainer` and scores
as [model persistence](../../kumo-model-persistence/references/reuse.md) describes, including the
explicit population and snapshot `predict` needs.
