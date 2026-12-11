---
name: kumo-mlops
description: Record a Kumo fit or scoring run under kumo.MLOps, so its graph snapshot, training table, model bundle and prediction run are stored with lineage under an artifact root and can be reloaded by id in a later session. Use when the user asks to keep, record or version a run's artifacts with MLOps, or to reload a stored snapshot, training table, model or prediction run.
---

# Record a run with kumo.MLOps

`kumo.MLOps` names an **artifact root**. Inside a `with kumo.mlops(cfg):` block, the calls the user
already makes — `graph.snapshot()`, `pq.generate_training_table()`, `trainer.fit()`,
`trainer.predict()` — also store what they produce under that root, each with a
`_provenance.json` that links it to its parents: prediction run → model → training table →
snapshot → source tables. A later session reloads any of them by id. The workflow is unchanged;
MLOps is added around it.

Read [the lifecycle](references/lifecycle.md) for the artifact root on each host, the fit and score
code, the block's scope and read-back.

## This Kumo build must have it

Check before you propose it: `hasattr(kumo, 'MLOps')`, with `import kumo.engine as kumo`. When it
is `False`, this Kumo build has no MLOps. Say so, and offer what this build has: publication and
retention in [model persistence](../kumo-model-persistence/SKILL.md). Do not emulate MLOps with
hand-written manifests or copies.

## What this skill covers

| Covered | Not covered by this skill |
|---|---|
| The artifact root, `kumo.MLOps(...)`, `with kumo.mlops(cfg):`, per-call `mlops=`, `store=`, `on_error=` | Experiment tracking: `tracking=`, MLflow or Snowflake experiment runs |
| Storing snapshots, training tables, model bundles and prediction runs | `registry=` on `kumo.MLOps`, model aliases, promotion |
| Reloading each of them by id | Score drift, `evaluate`, monitors |

When the user asks for something in the right-hand column, say that this skill does not cover it
yet and offer what it does. Do not generate `tracking=` or `registry=` arguments. Publishing a
model to a registry during the fit stays in [model persistence](../kumo-model-persistence/SKILL.md)
and combines with MLOps: `export_config=` writes to the registry, MLOps stores its own copy.

## The artifact root is a write destination

Resolve it at intake like any other destination, and restate it at the gate:

```
- Artifact root: <root, verbatim> — stores <the kinds stored: snapshot, training table, model, prediction> [supplied]
```

Settle the root in your first reply, next to any preflight you start, even when the rest of
intake has to wait for that preflight: when the request names a root, record it with its kinds;
when it asks for MLOps and names none, ask for one there, in the form the host accepts. A root that
is only remembered, or only asked for later, is lost before the gate. In a chat, a request that calls the model or run
confirmed but names a root you have not restated is not confirmed: the root is a new field, so
restate it and stop, with no code in that reply. A host's own rule for single-turn job tasks
decides that case there.

Name the kinds every time you name the root, at intake and at the gate, by what the block
contains: a fit stores snapshot, training table and model; a scoring run stores snapshot and
prediction; a fit followed by scoring stores all four. Leave `store=` at its default for that; add
it only when the user asks to store less.

Never choose a root for the user; if the request names none, ask for one in the form the host
accepts (see the lifecycle's host table). Creating `kumo.MLOps(...)` with anything to store checks
that the root is writable — on an object store or stage by writing and deleting a probe file — so
it is a write: generate it only after the user confirms, never in a read-only preflight. A root
that already holds earlier runs is fine; artifacts are stored by content id and do not overwrite
one another.

## Reloading by id is a read

Loading a stored snapshot, training table, model or prediction run to look at it writes nothing,
so it has no gate. Answer it directly with the code, the way you answer an inspection request.
Build the config with `store=False`, which skips the write probe, and use the root and ids the
user gives, verbatim. An existing root is read in whatever form it was stored under: `s3://`,
`gs://`, `abfss://` or a volume path. The lifecycle's host table applies when choosing a new
root, not when reading an old one. A bucket root given as a bare string uses only the ambient
credentials of the machine that runs the code; when that is not enough, pass the root as a pair
with a connector that carries the identity (the lifecycle's *Object-store credentials*). Scoring with a reloaded model, or fitting on a reloaded
training table, is a new run and goes through the gates like any other.

## Report

At the end of the run, report each stored artifact's id and the root they sit under: snapshot
id, training table id, model id, prediction id. These ids are how a later session reloads them,
so report them verbatim. A warning or error that names MLOps means the artifact was not stored,
even when the fit or prediction itself succeeded; say which one.
