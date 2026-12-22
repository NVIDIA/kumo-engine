# Temporal History E2E: `versions` vs `event_table`

This directory contains a self-contained end-to-end verification script comparing
`history_mode="versions"` and `history_mode="event_table"` through the native
`kumo.engine` API (`Graph.snapshot`, `PredictiveQuery`, `Trainer.fit`, and
`Trainer.predict`).

## Running

From a Python environment with `diskgraph`, `kumo-api`, `kumo-pql`,
`kumo-settings`, `kumo-core`, `kumo-engine`, `pyarrow`, `pandas`, and `torch`:

```bash
python packages/diskgraph/scripts/versions_e2e/e2e_kumo_engine.py
# Or run only the two CUDA signal-learning ablations (AB1 & AB2):
python packages/diskgraph/scripts/versions_e2e/e2e_kumo_engine.py --only-ablations
# Or skip the ablations for a faster functional sweep:
python packages/diskgraph/scripts/versions_e2e/e2e_kumo_engine.py --skip-ablations
```

The script creates a temporary synthetic dataset (`groups`, `products`,
`tickets`, `orders`, and `tickets_audit`), runs both snapshot modes, verifies
every query against an independent Python ground-truth oracle, validates finite
and domain-bounded `Trainer.fit()` / `Trainer.evaluate()` metrics across every
training run, executes real PyTorch/Lightning training, batch prediction,
post-prediction evaluation (`Trainer.evaluate`), model export/reload
(`Trainer.export` / `Trainer.load` / `Trainer.load_from_connector`), snapshot
export/reload (`GraphSnapshot.export` / `GraphSnapshot.load_from_connector`),
audit-log cache invalidation, node & link prediction explainability (XAI),
`ASSUMING` filters, `ManualSplit` on mutated columns, scalar aggregations
(`AVG`/`MIN`/`MAX`/`COUNT_DISTINCT`/`FIRST`/`LAST`), and unmaterialized
`PredictiveQuery(graph, ...)` flows on both snapshots, and finishes with two
controlled 600-ticket / 16-week signal-learning ablations (**AB1** for PIT node
features and **AB2** for PIT mutable foreign keys) verifying that `baseline`
collapses near ~0.50 AUROC when `latest` is randomized while `versions` (and
`event_table`) recover ~0.94+ test AUROC.

## Mode Comparison

See the [Temporal History guide](../../../kumo-engine/docs/temporal-history.md) for full API and semantics documentation.

| Aspect | `history_mode="versions"` | `history_mode="event_table"` |
| --- | --- | --- |
| Schema | Preserves base tables unchanged; stores cell & mutable-FK history in on-disk `versions/` and `versions/_edges/` sidecars. | Moves mutated columns and mutable FKs off base table `T` into a materialized child table `T__events`. |
| Original PQL | Works unchanged with point-in-time (PIT) filtering, state carry-forward, and 1-hop mutable-FK joins. | Queries on moved columns must be rewritten against `T__events`. |
| Entity-state & FK targets | Unchanged entities carry forward their PIT value (`PREDICT tickets.priority`). | Rewrite with carry-forward `LAST(T__events.col, -INF, W, days)` (and `LAST(T__events.<fk>, -INF, W, days)` for moved FKs); `(0, W)` yields `NULL` for unchanged entities. |
| Mutable FKs (`allow_mutable_fkeys=True`) | Supports 1-hop PIT filters and entity-level reverse aggregations under explicit Semantics A / B / C. | 2-hop filters through `T__events` fail join validation; reverse aggregations over `T__events` count audit-event rows rather than entity-level A / B / C membership. |
| Change-trajectory queries | Read-only virtual `T__versions` view (`changed_at` + row columns) validated for PQL only; never added to GNN sampling. | Direct queries against physical `T__events`. |

## History Semantics (`history_semantics`)

For temporal windowed aggregations over versioned tables and mutable foreign
keys (`PredictiveQuery.generate_training_table(..., history_semantics=...)` and
`generate_prediction_table(..., history_semantics=...)`):

- **`"window_end"` (Semantics A, default):** Evaluates edge membership and
  mutated column values at the end of the target window (`tau + W`).
- **`"fact_time"` (Semantics B):** Evaluates edge membership and mutated column
  values at each child fact row's creation timestamp (`fact_ts`).
- **`"anytime_in_window"` (Semantics C):** Includes an edge if it was active at
  any point overlapping `(tau, tau + W]`, deduplicating bounced entities. Scalar
  aggregations (`SUM`, `AVG`, `MIN`, `MAX`, etc.) over mutated columns fail
  closed because a column can take multiple values inside the window; use
  `"window_end"`, `"fact_time"`, or query the virtual `T__versions` view instead.

## Virtual `T__versions` View

On snapshots built with `history_mode="versions"`, any table `T` with versioned
columns or mutable foreign keys exposes a read-only virtual child table
`T__versions` during PQL validation:

- Columns: `T`'s primary key (linked to `T.<pk>`), `changed_at` (timestamp),
  and `T`'s non-PK columns.
- Rows: One row per distinct audit-log change timestamp of `T` holding the
  post-change state at `changed_at`.
- Scope: PQL target/filter compilation only; `T` is untouched and `T__versions`
  is never materialized into the base graph or sampled by the GNN.

## Temporal Link Prediction on Versioned RHS Tables

When the right-hand-side (RHS) target table of a temporal link prediction query
has versioned columns:

- **`LinkPredOutputType.TWO_TOWER` (recommended for multi-anchor batches):**
  Samples RHS nodes through DiskGraph's `RuntimeIndex` at each seed's exact
  point-in-time anchor `tau`.
- **`ShallowRHS` / `Hybrid` (`RHSEmbeddingMode.FUSION` / `FEATURE`):** Re-anchors
  cached RHS features per training batch to the batch's `seed_time` (preventing
  future temporal leakage across training timeframes) and refreshes RHS features
  at the `VAL`, `TEST`, and `PRED` anchors. If a single training batch mixes
  multiple distinct anchor timestamps, it anchors to the batch minimum and logs
  a warning recommending `TWO_TOWER`.
