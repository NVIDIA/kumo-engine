# Temporal History (Mutable Attributes & Foreign Keys)

Tables whose rows are updated in place (for example, ticket `status`, `priority`, `score`, or an assignee/team foreign key `group_id`) cause future leakage if DiskGraph only indexes their latest state: a model predicting at time `tau` would see edits that happened after `tau`.

Kumo Engine ingests temporal history (audit logs, periodic table snapshots, or SCD Type 2 tables) alongside your base tables so GNN sampling, training-table generation (TTGen), evaluation, and batch prediction read point-in-time (PIT) node attributes and mutable foreign keys rather than future edits. Exact anchoring nuances for link-prediction RHS tables, `fact_time` entity-side filters, and dataset-level statistics/tokenizers are documented in the sections below.

## Quickstart

```python
from datetime import datetime
import kumo.engine as kumo

# 1. Define tables and edges as usual (base tables hold the latest state)
files = kumo.FileConnector(root_dir="/data")
groups = kumo.Table.from_source_table(files["groups.parquet"], primary_key="group_id")
tickets = kumo.Table.from_source_table(
    files["tickets.parquet"],
    primary_key="ticket_id",
    time_column="created_at",
)
graph = kumo.Graph(
    tables={"groups": groups, "tickets": tickets},
    edges=[kumo.Edge(src_table="tickets", fkey="group_id", dst_table="groups")],
)

# 2. Point snapshot() at the audit log
history = {
    "tables": {
        "tickets": {
            "audit_log": {
                "paths": ["/data/tickets_audit.parquet"],
                "key": "ticket_id",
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
    history_mode="versions",   # default ("versions" or "event_table")
    allow_mutable_fkeys=True,  # required if any FK column changes in the audit log
    max_versions_per_node=50,  # default per-node cap (int >= 1, or None to disable)
    mem_budget_mb=512,         # optional Pass 1 LZ4 spill budget in MiB (default 512)
)

# 3. Write PQL as usual, generate training/prediction tables, fit, predict, evaluate
pquery = kumo.PredictiveQuery(
    graph,
    "PREDICT COUNT(tickets.*, 0, 7, days) FOR EACH groups.group_id",
)
tt = pquery.generate_training_table(snapshot, history_semantics="window_end")
trainer = kumo.Trainer(pquery.suggest_model_plan(snapshot))
result = trainer.fit(tt, snapshot=snapshot)

pt = pquery.generate_prediction_table(
    snapshot,
    prediction_time=datetime(2025, 3, 1),
    history_semantics="window_end",
)
preds = trainer.predict(pt, snapshot=snapshot)
metrics = trainer.evaluate(preds, labels_snapshot=snapshot)
```

## Choosing `history_mode`: `versions` vs. `event_table`

| Aspect | `history_mode="versions"` (default) | `history_mode="event_table"` |
| --- | --- | --- |
| Graph schema | Unchanged. Base index holds `latest`; cell and FK history live in `versions/` and `versions/_edges/` sidecars. | Mutated columns and mutable FKs move off `T` into a materialized child table `T__events(pk, changed_at, ...)`. |
| Existing PQL | Works unchanged with PIT `WHERE` filters, carry-forward entity targets, and 1-hop mutable-FK joins. | Queries referencing moved columns must be rewritten against `T__events`. |
| GNN sampling | Serves exact PIT features and 1-hop active edges at `tau`. Same graph size and hop depth as the base graph. | Features move 1 hop away (`T__events`) and mutable FKs move 2 hops away (`T <- T__events -> dst`), but the GNN can message-pass over historical edit events. |
| Future-window semantics | Explicit `history_semantics` (`window_end`, `fact_time`, `anytime_in_window`) for entity-level targets. | Standard event-table aggregation over `T__events` rows (`history_semantics` does not apply). |
| Change-trajectory queries | Read-only virtual `T__versions` view in PQL/TTGen only (never written to disk or sampled by the GNN). | Direct queries against physical `T__events`. |
| Wheel compatibility | Writes fail-closed v2 metadata (`index_metadata.v2.json` + `required_features` stub in `index_metadata.json`). Older DiskGraph wheels fail closed at open time. | Standard index format; remains compatible with older DiskGraph wheels (same as unversioned indexes). |

**Rule of thumb:** use `history_mode="versions"` by default. Use `history_mode="event_table"` when you specifically want the GNN to aggregate over edit history as neighbor nodes or want an index without sidecars.

## History Input Contract

`graph.snapshot(..., history=...)` accepts a Python `dict` or JSON string in one of two mutually exclusive top-level shapes (unknown JSON fields are rejected):

- `"tables"`: per-table history entries where each table configures exactly one of `audit_log`, `snapshots`, or `scd2`.
- `"audit_log"`: a single unified multi-table audit log routed by `table_column`.

### 1. Per-table audit logs

```python
history = {
    "tables": {
        "tickets": {
            "audit_log": {
                "paths": ["/data/tickets_audit_0.parquet", "/data/tickets_audit_1.parquet"],
                "key": "ticket_id",        # column matching base table primary key
                "column": "column_name",   # name of the mutated column on `tickets`
                "old_value": "old_val",    # value before the change (string or NULL)
                "new_value": "new_val",    # value after the change (string or NULL)
                "changed_at": "changed_at",# timestamp column (Arrow timestamp or date)
                # Optional (for a shared multi-table file): column holding the table name
                # "table": "table_name",
                # Optional (default False): True skips rows naming tables not in `history["tables"]`
                # "ignore_unknown_tables": False,
            }
        }
    }
}
```

### 2. Unified multi-table audit log

Works in **both** `history_mode="versions"` and `history_mode="event_table"`:

```python
history = {
    "audit_log": {
        "paths": ["/data/all_audit.parquet"],
        "table_column": "table_name",    # routes each audit row to its graph table
        "key": "entity_id",
        "column": "column_name",
        "old_value": "old_val",
        "new_value": "new_val",
        "changed_at": "changed_at",
        "ignore_unknown_tables": False,  # optional (default False); True skips unknown tables
    }
}
```

### 3. Periodic table snapshots (`snapshots`)

Supply periodic point-in-time Parquet snapshots of a table with either an explicit 1:1 `times` list (one ISO-8601 timestamp per entry in `paths`) or a `snapshot_time` column inside the Parquet files (mutually exclusive):

```python
# Option A: explicit 1:1 timestamp per snapshot path
history = {
    "tables": {
        "tickets": {
            "snapshots": {
                "paths": [
                    "/data/tickets_2025_01_01.parquet",
                    "/data/tickets_2025_02_01.parquet",
                ],
                "times": ["2025-01-01T00:00:00Z", "2025-02-01T00:00:00Z"],
                # Optional: columns present in snapshots to exclude from diffing
                # "ignore_columns": ["etl_loaded_at"],
            }
        }
    }
}

# Option B: snapshot timestamp stored in a column inside the Parquet files
history = {
    "tables": {
        "tickets": {
            "snapshots": {
                "paths": ["/data/tickets_snapshots.parquet"],
                "snapshot_time": "as_of_ts",
                # "ignore_columns": ["etl_loaded_at"],
            }
        }
    }
}
```

### 4. SCD Type 2 intervals (`scd2`)

Supply Slowly Changing Dimension Type 2 Parquet files where each row carries its validity interval `[valid_from, valid_to)` (`NULL` `valid_to` represents the current open interval):

```python
history = {
    "tables": {
        "tickets": {
            "scd2": {
                "paths": ["/data/tickets_scd2.parquet"],
                "valid_from": "effective_from",
                "valid_to": "effective_to",
                # Optional: metadata columns to ignore when computing state deltas
                # "ignore_columns": ["is_current"],
            }
        }
    }
}
```

### Validation rules (fail-closed)

Ingest validates every history row before publishing the index and refuses the build with a structured summary (counts + up to 5 sample rows per violation) if any invariant fails:

- **Base state must be `latest`:** the final state for each `(table, key, column)` must equal the value currently stored in the base table (`last_value_mismatch`).
- **Continuous change chain (audit logs):** for consecutive edits on the same `(table, key, column)`, each row's `old_value` must equal the previous row's `new_value` (`old_value_mismatch`).
- **Existing rows and columns only:** history keys must exist in the base table (`new_row`) and columns must exist in its schema (`new_column`, unless listed in `ignore_columns` for `snapshots` / `scd2`). Edge/link tables, tables without a primary key, float primary keys, and duplicate primary keys cannot be versioned.
- **Unknown tables fail closed:** in shared per-table (`"table"`) or unified (`"audit_log"`) audit logs, any row referencing a table not present in the history spec fails closed (`UNKNOWN_TABLE_IN_AUDIT`) unless `"ignore_unknown_tables": True` (JSON `true`) is explicitly set.
- **Per-node version cap (`max_versions_per_node`, default `50`):** in `versions` mode, `Graph.snapshot(..., max_versions_per_node=50)`, `diskgraph.build_versions`, and `diskgraph.ingest_with_history` default to refusing any node with more than 50 distinct version ticks (`TOO_MANY_VERSIONS_PER_NODE`) to prevent hot-node linear-scan read slowdowns. Pass an explicit integer (e.g., `max_versions_per_node=500`) to raise the cap, or `max_versions_per_node=None` to disable it.
- **Immutable structural columns:** primary keys, `create_time`, `end_time`, weights, and edge sort-key columns cannot be mutated.
- **Foreign keys require opt-in:** mutating any FK column is refused unless `allow_mutable_fkeys=True`. Even with `allow_mutable_fkeys=True`, FKs whose base edge sort key uses a weight on the source table or a timestamp column other than the source table's `create_time` are refused.
- **Timestamp ordering:** every `changed_at` must be strictly after the row's `create_time` (`not_after_create_time`), and a single `(key, column)` cannot have two edits at the exact same `changed_at` (`duplicate_cell_time`).

In `event_table` mode, each row in `T` gets an initial `v0` event emitted at `create_time` (or `min(0, min_audit_ts - 1)` if `T` has no `time_column`), followed by one full-state snapshot row per distinct `changed_at`.

## Semantics in `versions` Mode

### GNN Sampling (Single Semantics: Exact PIT at `tau`)

During training and prediction, GNN neighbor sampling has one semantics: every seed carries its anchor timestamp `tau`, and every node and edge in its sampled subgraph is read at `tau`:

- **Node features (`versions/`):** spliced to the version active at `<= tau`. Immutable columns and unmutated rows read the base RowPack directly with zero splicing overhead.
- **Mutable FKs (`versions/_edges/`):** forward hops (`src -> dst`) follow the single active edge at `tau` (`t_start <= tau < t_end`); reverse hops (`dst -> src`) visit only edges live at `tau` with `created_at <= tau`.
- **Fail-closed:** non-temporal (`Uniform` and `DeterministicUniform`) sampling and unanchored feature or neighbor requests are refused on versioned node types and mutable-FK relations.
- **Statistics & tokenizers:** dataset-level numeric/time column statistics, cutoff stats, and tokenizer training read stored latest rows (categorical vocabulary counts combine latest counts plus audit changes), rather than per-anchor snapshots.

### TTGen Future Windows (`history_semantics`)

Entity `WHERE` filters and `ManualSplit` predicates always evaluate at the single anchor instant `tau`. For future windowed target aggregations `(tau, tau + W]` over versioned tables or mutable FKs, choose how mutations inside the window are resolved via `history_semantics` on `generate_training_table(...)` and `generate_prediction_table(...)`:

```python
tt = pquery.generate_training_table(snapshot, history_semantics="window_end")
pt = pquery.generate_prediction_table(snapshot, history_semantics="window_end")
```

- **`"window_end"` (Semantics A, default):** evaluate FK membership and mutated column values at `tau + W`.
- **`"fact_time"` (`HistorySemantics.FACT_TIME`, Semantics B):** evaluate FK membership, fact-table columns, and target aggregations at each child fact row's creation timestamp (`fact_time` / `created_at`). Entity-side columns referenced inside label row `WHERE` filters (for example, `orders.amount < users.score`) evaluate at the window end (`tau + W`).
- **`"anytime_in_window"` (Semantics C):** include an entity if there exists an instant `t` in `(tau, tau + W]` where edge membership and any fact-side row `WHERE` filter hold simultaneously, deduplicating entities that leave and return (entity-side columns referenced inside label row filters evaluate at `tau + W`). Scalar aggregations (`SUM`, `AVG`, `MIN`, `MAX`, `FIRST`, `LAST`) over mutated columns fail closed because a column can take multiple values within the window; use `"window_end"`, `"fact_time"`, or query `T__versions`.

#### Worked Example (A vs. B vs. C)

Anchor `tau = Day 14`, window `(Day 14, Day 21]` (`W = 7 days`). Three tickets are created inside `(Day 14, Day 21]`:

| Ticket | Created | Initial state (`created_at`) | Edits inside `(Day 14, Day 21]` | Final state (`Day 21`) |
| --- | --- | --- | --- | --- |
| `T1` | Day 15 | `group=G10`, `score=40`, `priority=P2` | Day 17: `group->G20`, `score->80`, `priority->P1` | `group=G20`, `score=80`, `priority=P1` |
| `T2` | Day 16 | `group=G10`, `score=10`, `priority=P2` | Day 18: `group->G20`; Day 19: `group->G10` | `group=G10`, `score=10`, `priority=P2` |
| `T3` | Day 15 | `group=G20`, `score=30`, `priority=P3` | *(none)* | `group=G20`, `score=30`, `priority=P3` |

Resulting target values for `G10` and `G20`:

| Query | `window_end` (A) | `fact_time` (B) | `anytime_in_window` (C) |
| --- | --- | --- | --- |
| `PREDICT COUNT(tickets.*, 0, 7, days) FOR EACH groups.group_id` | `G10=1` (`T2`), `G20=2` (`T1,T3`) | `G10=2` (`T1,T2`), `G20=1` (`T3`) | `G10=2` (`T1,T2`), `G20=3` (`T1,T2,T3`) |
| `PREDICT SUM(tickets.score, 0, 7, days) FOR EACH groups.group_id` | `G10=10`, `G20=110` (`80+30`) | `G10=50` (`40+10`), `G20=30` | Refused (fail-closed) |
| `PREDICT COUNT(tickets.* WHERE tickets.priority = 'P1', 0, 7, days) > 0 FOR EACH groups.group_id` | `G10=False`, `G20=True` | `G10=False`, `G20=False` | `G10=False` (`T1` was `P1` only after leaving `G10`), `G20=True` |

Notice how `T2` bounced `G10 -> G20 -> G10` and is counted **once** for `G10` under `anytime_in_window`, and how `T1` does **not** trigger `G10=True` on the `P1` filter under `anytime_in_window` because `group=G10` and `priority='P1'` never held at the same time.

`history_semantics` is persisted on `TrainingTable`, `Trainer`, exported model bundles (`TrainingSpec`), and `PredictionTable`, so `Trainer.evaluate()` and reloaded models keep the exact target semantics automatically.

### Virtual `T__versions` View

In `versions` mode, every table `T` that has versioned columns or mutable FKs exposes a read-only virtual child table `T__versions` during PQL validation and TTGen:

- **Schema:** `T.<pk>` (linked to `T`), `changed_at` (timestamp), and all non-PK columns of `T`.
- **Rows:** one row per distinct audit-log change timestamp of `T`, holding the post-change state at `changed_at`. No synthetic `v0` row is emitted for unchanged entities.
- **Scope:** PQL/TTGen only — never materialized on disk and never added to the GNN graph.

Example change-trajectory queries:

```sql
-- How many edits will a ticket receive in the next 7 days?
PREDICT COUNT(tickets__versions.*, 0, 7, days) FOR EACH tickets.ticket_id

-- Peak score reached by a ticket during the next 7 days
PREDICT MAX(tickets__versions.score, 0, 7, days) FOR EACH tickets.ticket_id

-- Will a ticket be escalated to P1 at any point in the next 7 days?
PREDICT COUNT(tickets__versions.* WHERE tickets__versions.priority = 'P1', 0, 7, days) > 0
FOR EACH tickets.ticket_id
```

**Guardrails (fail-closed):**
- Non-temporal queries over `T__versions` are refused (add a temporal anchor/window).
- `T__versions` is exposed only as a 1-hop child view of `T` (`FOR EACH T.<pk>`) when `T` has versioned columns or mutable FKs (and no physical table named `T__versions` already exists).

### Temporal Link Prediction with Versioned RHS Tables

When the right-hand-side (RHS) target table of a temporal link prediction query has versioned columns:

- **`LinkPredOutputType.TWO_TOWER` (recommended):** evaluates RHS features at each seed's exact point-in-time anchor `tau`.
- **`ShallowRHS` and `Hybrid` (`RHSEmbeddingMode.FUSION` or `FEATURE`):**
  - **Training:** re-anchor cached RHS features per training batch via `store.at_anchor(tau)` to the **batch minimum** anchor timestamp, preventing future leakage across mixed-timestamp batches (when a batch mixes distinct anchors, a warning is logged recommending `TWO_TOWER`).
  - **VAL / TEST evaluation:** on multi-anchor stages with versioned RHS features, both RHS features and the valid RHS candidate set are anchored at the **stage minimum** timestamp so earlier evaluation seeds never see future RHS state or candidates. Single-anchor evaluation (including `PRED`, which enforces a single prediction anchor) provides exact per-seed RHS features.

## PQL Patterns & Limitations in `event_table` Mode

In `event_table` mode, mutated columns and moved FKs live on `T__events` instead of `T`, so queries referencing those columns must target `T__events`:

- **Past-state entity filters:** use `LAST(..., -INF, 0)`:
  ```sql
  WHERE LAST(tickets__events.status, -INF, 0) = 'open'
  ```
- **Carry-forward entity state targets:** use `LAST(..., -INF, W, unit)` with `W > 0` so entities without an edit in `(tau, tau + W]` carry forward their latest known state instead of producing `NULL` (whereas `(0, W)` returns `NULL` for unchanged entities):
  ```sql
  PREDICT LAST(tickets__events.priority, -INF, 7, days) FOR EACH tickets.ticket_id
  ```
- **Predicting a moved FK:** `LAST` and `FIRST` are supported on non-loop foreign keys (resolved as multiclass classification):
  ```sql
  PREDICT LAST(tickets__events.group_id, -INF, 7, days) FOR EACH tickets.ticket_id
  ```
- **2-hop mutable-FK filter limit:** once `group_id` moves from `tickets` to `tickets__events`, filtering `tickets` by an attribute on `groups` (such as `WHERE groups.region = 'EMEA'`) becomes a 2-hop join (`tickets <- tickets__events -> groups`) and is rejected by PQL join validation. Use `versions` mode for 1-hop PIT mutable-FK filters.
- **Reverse mutable-FK aggregations count event rows, not entities:** `history_semantics` does not apply to `event_table`. A query like `PREDICT COUNT(tickets__events.*, 0, 7, days) FOR EACH groups.group_id` counts **event rows** written to `tickets__events` with that `group_id` in `(0, 7]` — including unrelated column edits and edits made before a ticket moved away. `COUNT_DISTINCT(tickets__events.ticket_id, 0, 7, days)` deduplicates multiple events per ticket in the window, but still only sees tickets that emitted an event in `(0, 7]`. Use `versions` mode for entity-level A / B / C counts and aggregations.

## Lifecycle: Caching, Compatibility, Export/Load, and Ray `ComputeCluster`

- **Automatic cache invalidation:** `graph.snapshot()` stages local history files into a private temp directory, computes streaming SHA-256 content digests of the staged files alongside the `history` spec, `history_mode`, `allow_mutable_fkeys`, and `max_versions_per_node`, and feeds the staged paths to ingest. Editing any history file (even with the same size and mtime) or toggling options automatically invalidates the local snapshot cache and rebuilds. Remote history URIs (`s3://`, `gs://`, etc.) bypass local reuse conservatively.
- **Snapshot export & load:** `snapshot.export(...)` and `GraphSnapshot.load_from_connector(...)` preserve `index_metadata.v2.json`, `versions/`, `versions/_edges/`, and (in `event_table` mode) the rewritten graph-config sidecar so reloaded snapshots keep full PIT behavior.
- **Model export & load:** `trainer.export(...)` and `Trainer.load(...)` / `Trainer.load_from_connector(...)` persist `history_semantics` in `TrainingSpec`; `loaded_trainer.history_semantics`, `loaded_trainer.predict(...)`, and `loaded_trainer.evaluate(...)` reproduce the fitted semantics without re-specifying them.
- **Ray `ComputeCluster`:** `history`, `history_mode`, `allow_mutable_fkeys`, `max_versions_per_node`, `mem_budget_mb`, and `history_semantics` are forwarded through `ComputeCluster.snapshot(...)` and `ComputeCluster.table(...)` and included in snapshot request coalescing keys.

### Wheel & Index Compatibility

- **Fail-closed v2 metadata (`history_mode="versions"`):** versioned indexes write the full dataset metadata to `index_metadata.v2.json` and replace `index_metadata.json` with a fail-closed stub listing `required_features` (`"versions/v2"`, plus `"edge_versions/v1"` when mutable FKs are present).
- **Older DiskGraph wheels fail closed:** readers on older DiskGraph wheels that lack temporal-history support fail closed at open time instead of silently returning latest values. Opening a versioned index whose `versions/` or `versions/_edges/` manifest is missing (for example, after a partial copy) also fails closed.
- **Backward compatibility for non-versioned indexes:** unversioned indexes and `history_mode="event_table"` indexes keep the standard `index_metadata.json` format and remain compatible with older DiskGraph wheels.

## Storage & Memory Overview (`versions` Sidecars)

### Build Memory (`mem_budget_mb`)

`mem_budget_mb` (default `512` MiB) is configurable on `Graph.snapshot(..., mem_budget_mb=...)`, `diskgraph.build_versions(...)`, and `diskgraph.ingest_with_history(...)`:

- **Pass 1 (audit-log scan & shard partitioning):** bounded by `mem_budget_mb` via shard-partitioned LZ4 spill to disk.
- **Pass 2 (per-shard sorting & folding):** loads active shard changes into memory (~80 B/change per active shard, with shard concurrency scaled down at tighter budgets—1 shard at `<= 256` MiB, up to 8 shards at higher budgets). Peak Pass 2 RAM therefore scales with the largest active shard(s) rather than being strictly capped at `mem_budget_mb`.

### Sidecar Layout & Read Complexity

Both sidecars are indexed with an O(1) bitmap + rank structure (`has_*.bin`, `offsets.bin`, `entries.bin`) so unmutated nodes pay a single bit test:

- **`versions/` (cell-delta v2):** stores descending varint-delta change timestamps, per-changed-column tick bitmaps, and packed RowPack cells. Historical reads decode a node's change ticks linearly and splice only the changed cells onto the base RowPack in a single pass. Because read time on a mutated node scales linearly with its change count, `max_versions_per_node=50` is enforced by default to prevent hot-node read slowdowns.
- **`versions/_edges/` (mutable-FK intervals v1):**
  - *Forward (`src -> dst`):* per mutated `src`, sorted `(times, dsts [, sort_keys])` arrays queried by O(log m) binary search.
  - *Reverse (`dst -> src`):* per touched `dst`, a replacement list split into `open` (`t_end = +inf`) and `closed` (`t_end < +inf`, with 64-edge `(min_t_start, max_t_end)` skip-block headers), both sorted descending by `(sort_key, t_start, src_id)`. Sampling top-`k` neighbors at `tau` runs two binary searches plus a 2-way merge that skips non-overlapping closed blocks 64 edges at a time.

## Common Errors & Fixes

| Error | Cause | Fix |
| --- | --- | --- |
| `refused history: ... a foreign-key change moves edges` | Audit log modifies a declared FK column while `allow_mutable_fkeys=False`. | Pass `allow_mutable_fkeys=True` to `graph.snapshot(...)`. |
| `refused history: ... an audit row names a table not in the history spec` (`UNKNOWN_TABLE_IN_AUDIT`) | A shared or unified audit log contains a table name not listed in the history spec (e.g., typo or extra table). | Fix the table name in the audit log/spec, or explicitly set `"ignore_unknown_tables": True` to skip unconfigured tables. |
| `refused history: ... a node exceeds max_versions_per_node` (`TOO_MANY_VERSIONS_PER_NODE`) | A node has more than `max_versions_per_node` (default `50`) distinct version ticks. | Pass a higher integer (e.g., `max_versions_per_node=500`) or `max_versions_per_node=None` to `Graph.snapshot(...)`, `diskgraph.build_versions(...)`, or `diskgraph.ingest_with_history(...)`. |
| `refused history: ... the last new_value differs from the stored row` | Base table does not match the final audit state (`latest`), or an audit edit is missing. | Ensure base tables are exported at the same point in time as the end of the audit log. |
| `refused history: ... an old_value differs from the value before the change` | Gap or out-of-order transition in the audit chain for a `(key, column)`. | Deduplicate/repair the audit log so consecutive edits form a continuous `old_value -> new_value` chain. |
| `refused history: ... a change at or before the row's create time` | An audit row has `changed_at <= create_time`. | Filter out initial-insert audit rows or adjust `create_time` so edits strictly follow creation. |
| `refused history: ... two changes of one cell at one changed_at` | Same `(key, column)` mutated twice at the identical timestamp. | Coalesce same-timestamp edits per `(key, column)` into a single net transition before ingest. |
| `cannot run scalar aggregation ... under history_semantics='anytime_in_window'` | Scalar aggregation (`SUM`/`AVG`/`MIN`/`MAX`/`FIRST`/`LAST`) on a mutated column under Semantics C. | Use `history_semantics="window_end"` or `"fact_time"`, or query `T__versions` (e.g., `MAX(T__versions.col, ...)`). |
| `history_mode can only be set when history is provided` / `allow_mutable_fkeys=True requires history` | Passed `history_mode="event_table"` or `allow_mutable_fkeys=True` without `history=...`. | Supply a `history` spec or omit the history-only options. |
| `This DiskGraph index contains temporal history and cannot be opened by older DiskGraph wheels...` / unsupported `required_features` | Opening a `history_mode="versions"` index on an older DiskGraph wheel, or a partial copy missing `versions/` / `versions/_edges/`. | Upgrade to a DiskGraph wheel with temporal-history support and ensure `index_metadata.v2.json` and `versions/` are copied intact. |
