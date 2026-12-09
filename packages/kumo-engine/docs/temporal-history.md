# Temporal History (Mutable Attributes & Foreign Keys)

Tables whose rows change over time (for example, ticket `status`, `priority`, or `group_id`) cause future leakage if DiskGraph only indexes their latest state. Kumo Engine ingests an audit log alongside your base tables so both GNN sampling and training-table generation (TTGen) see exact point-in-time (PIT) state.

## Quickstart

Pass a `history` spec and choose `history_mode="versions"` (default) or `history_mode="event_table"` when creating a snapshot:

```python
history = {
    "tables": {
        "tickets": {
            "audit_log": {
                "paths": ["/data/tickets_audit.parquet"],
                "pk": "ticket_id",
                "column": "column_name",
                "old_value": "old_val",
                "new_value": "new_val",
                "changed_at": "changed_at",
            }
        }
    }
}

snapshot = graph.snapshot(
    history=history,
    history_mode="versions",      # or "event_table"
    allow_mutable_fkeys=True,     # required if any FK column changes in the audit log
)
```

A unified audit log covering multiple tables is also supported via `{"audit_log": {"paths": [...], "table": "table_name", ...}}`. By default the base tables hold the `latest` state and the audit log chains backward to reconstruct earlier versions. Primary keys, time columns, sort keys, and weights must remain immutable; mutable foreign keys are refused unless `allow_mutable_fkeys=True`.

## `versions` vs. `event_table`

| Aspect | `history_mode="versions"` (default) | `history_mode="event_table"` |
| --- | --- | --- |
| Graph schema | Unchanged. Base index holds `latest`; deltas live in `versions/` and `versions/_edges/`. | Mutated columns and mutable FKs move off `T` into a physical child table `T__events(pk, changed_at, ...)`. |
| Existing PQL | Works unchanged with PIT filtering, carry-forward state, and 1-hop mutable-FK joins. | Queries on moved columns must be rewritten against `T__events`. |
| GNN sampling | Serves exact PIT features and 1-hop active edges at `tau`. Same graph size and hop depth as base. | Features move 1 hop away (`T__events`) and mutable FKs move 2 hops away (`T -> T__events -> dst`), but the GNN can message-pass over a node's historical edit trajectory. |
| Future-window semantics | Explicit `history_semantics` (`window_end`, `fact_time`, `anytime_in_window`) for entity-level targets. | Standard event-table aggregation over `T__events` rows. |
| Change-trajectory queries | Read-only virtual `T__versions` table in PQL/TTGen only (never materialized or sampled). | Direct queries against physical `T__events`. |

**Rule of thumb:** use `versions` by default. Use `event_table` when you explicitly want the GNN to aggregate over historical edit events as neighbor nodes or want an index with no sidecars.

## Semantics in `versions` Mode

### GNN Sampling (Single Semantics: Exact PIT at `tau`)

During training and prediction, GNN neighbor sampling has only one semantics: every seed carries its anchor timestamp `tau`, and every sampled node and edge in its subgraph is read at `tau`:

- **Node features (`versions/`):** spliced to the version active at `<= tau`. Immutable columns and unmutated rows read the base RowPack directly with zero splicing.
- **Mutable FKs (`versions/_edges/`):** forward hops follow the single edge active at `tau` (`t_start <= tau < t_end`); reverse hops visit only edges live at `tau` with `created_at <= tau`.
- **Fail-closed:** non-temporal (`Uniform`) sampling or requests without `seed_timestamps` are refused on versioned node types and edge relations.

### TTGen Future Windows (`history_semantics`)

Entity `WHERE` filters and `ManualSplit` always evaluate at the single anchor instant `tau`. For future windowed target aggregations `(tau, tau + W]` over versioned tables or mutable FKs, pass `history_semantics` to `generate_training_table(...)` / `generate_prediction_table(...)`:

```python
tt = pquery.generate_training_table(snapshot, history_semantics="window_end")
```

- **`"window_end"` (Semantics A, default):** evaluate FK membership and mutated column values at `tau + W`.
- **`"fact_time"` (Semantics B):** evaluate FK membership and mutated column values at each child fact's creation timestamp (`created_at`).
- **`"anytime_in_window"` (Semantics C):** include an entity if there exists `t` in `(tau, tau + W]` where edge membership and any row filter hold simultaneously, deduplicating bounced entities. Scalar aggregations (`SUM`, `AVG`, `MIN`, `MAX`, `FIRST`, `LAST`) over mutated columns fail closed because a column can take multiple values inside the window; use `"window_end"`, `"fact_time"`, or `T__versions`.

`history_semantics` is recorded on `TrainingTable`, `Trainer`, exported model bundles (`TrainingSpec`), and `PredictionTable` so `Trainer.evaluate()` and reloaded trainers keep the exact same target definition.

### Virtual `T__versions` View

In `versions` mode, every table `T` with versioned columns or mutable FKs exposes a read-only virtual child table `T__versions` during PQL validation and TTGen:

- **Columns:** `T.<pk>` (linked to `T`), `changed_at` (timestamp), and all non-PK columns of `T`.
- **Rows:** one row per distinct audit-log change timestamp of `T` holding the post-change state at `changed_at` (no synthetic `v0` row for unchanged entities).
- **Scope:** PQL/TTGen only — never written to disk and never added to the GNN graph.

Example change-trajectory queries:

```sql
PREDICT COUNT(tickets__versions.*, 0, 7, days) FOR EACH tickets.ticket_id
PREDICT MAX(tickets__versions.score, 0, 7, days) FOR EACH tickets.ticket_id
PREDICT COUNT(tickets__versions.* WHERE tickets__versions.priority = 'P1', 0, 7, days) > 0 FOR EACH tickets.ticket_id
```

Non-temporal queries over `T__versions`, and windowed/autoregression aggregations over `T__versions` on tables with mutable FKs, fail closed.

### Temporal Link Prediction with Versioned RHS Tables

When the RHS target table of a temporal link prediction query has versioned columns:

- **`LinkPredOutputType.TWO_TOWER` (recommended):** samples RHS nodes at each seed's exact `tau`.
- **`ShallowRHS` / `Hybrid` (`RHSEmbeddingMode.FUSION` or `FEATURE`):** re-anchors cached RHS features per batch via `store.at_anchor(tau)` (and refreshes at `VAL`/`TEST`/`PRED` anchors). If a single training batch mixes multiple distinct anchors, it anchors to the batch minimum and logs a warning recommending `TWO_TOWER`.

## PQL Patterns & Limitations in `event_table` Mode

In `event_table` mode, mutated columns and moved FKs live on `T__events`, so queries referencing those columns on `T` must be rewritten against `T__events`:

- **Past-state filters:** use `LAST(..., -INF, 0)`:
  ```sql
  WHERE LAST(tickets__events.status, -INF, 0) = 'open'
  ```
- **Carry-forward entity state targets:** use `LAST(..., -INF, W, unit)` with `W > 0` so unchanged entities carry forward their latest known value instead of producing `NULL` (whereas `(0, W)` returns `NULL` for entities that did not mutate inside `(tau, tau + W]`):
  ```sql
  PREDICT LAST(tickets__events.priority, -INF, 7, days) FOR EACH tickets.ticket_id
  ```
- **Predicting a moved FK:** `LAST` and `FIRST` are supported on non-loop foreign keys (resolved as multiclass classification):
  ```sql
  PREDICT LAST(tickets__events.group_id, -INF, 7, days) FOR EACH tickets.ticket_id
  ```
- **2-hop mutable-FK filter limitation:** when `group_id` moves from `tickets` to `tickets__events`, filtering `tickets` by a column on `groups` (such as `WHERE groups.region = 'EMEA'`) becomes a 2-hop path (`tickets <- tickets__events -> groups`) and is rejected by PQL join validation. Use `versions` mode if you need 1-hop PIT mutable-FK filters.
- **Reverse mutable-FK aggregations count event rows, not entities:** `history_semantics` (A/B/C) does not apply to `event_table`. A query like `PREDICT COUNT(tickets__events.*, 0, 7, days) FOR EACH groups.group_id` counts **audit-event rows** written to `tickets__events` with that `group_id` in `(0, 7]` — including unrelated attribute edits and events from tickets that later moved away. `COUNT_DISTINCT(tickets__events.ticket_id, 0, 7, days)` deduplicates multiple events per ticket within the window, but still only reflects tickets that emitted an event in `(0, 7]`. Use `versions` mode whenever you need entity-level counts/aggregations under Semantics A, B, or C.

## Storage Overview (`versions` Sidecars)

Both sidecars are built under bounded RAM via shard-partitioned LZ4 spill (`mem_budget_mb`, default 512 MiB) and use an O(1) bitmap + rank index (`has_*.bin`, `offsets.bin`, `entries.bin`) so untouched nodes pay a single bit test:

- **`versions/` (cell-delta v2):** stores descending varint-delta ticks and per-changed-column tick bitmaps + packed RowPack cells. Historical reads splice only the changed cells onto the base rowpack in one pass.
- **`versions/_edges/` (mutable-FK intervals v1):**
  - *Forward (`src -> dst`):* per mutated `src`, sorted `(times, dsts [, sort_keys])` arrays queried by O(log m) binary search.
  - *Reverse (`dst -> src`):* per touched `dst`, a replacement list split into `open` (`t_end = +inf`) and `closed` (`t_end < +inf`, with 64-edge `(min_t_start, max_t_end)` skip-block headers), both sorted descending by `(sort_key, t_start, src_id)`. Sampling top-`k` neighbors at `tau` runs two binary searches plus a 2-way merge that skips irrelevant closed blocks 64 edges at a time.
