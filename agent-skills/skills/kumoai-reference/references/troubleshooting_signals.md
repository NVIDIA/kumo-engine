# Troubleshooting Signals

Observable symptom → likely cause → fix. Ordered by when the agent hits them: table definition, graph construction, query validation, then job time.

This file is the signal set as previously compiled. It is **not** re-verifiable against the published Kumo documentation, which is stale for this version of the local SDK and is not a source here — do not cite it, fetch it, or reconcile against it.

> No verbatim Kumo exception text is established for this SDK. Entries below are keyed on the **observable condition**, not on a quoted message. **Do not fabricate Kumo error strings.**
> The messages quoted in §1a and the semantic-type messages quoted in §3 are the exceptions: they are the SDK's own text, read from its source.

**Who applies a fix.** A fix that changes the data — casting a column, deduplicating, flattening,
filling or filtering values, combining columns into a key, normalising key types — is the user's
to make in their source. The agent reports the symptom, its cause in the data, and that fix, and
asks; it never applies it in the generated code, and never declares a `dtype` to make a data
problem pass (router *What this skill does NOT do*). Choosing a different primary key, time column
or link, or leaving a column out, is a graph change: propose it and let the user confirm it.

---

## 0. The validation calls — run these, do not guess

These exist in the current package. **Call every one with no arguments.**

| Call | Checks |
|---|---|
| `table.infer_metadata()` | Re-resolves `dtype` / `stype` from the source |
| `graph.validate()` | Graph structure, before any snapshot. Cheap — schemas only |
| `pquery.validate()` | Query syntax and its fit against the graph |
| `pquery.get_task_type()` | The inferred task type — confirms the ML problem matches intent |

Standard order: build tables -> `graph.validate()` -> `pquery.validate()` ->
`get_task_type()` -> `graph.snapshot()` -> generate tables -> train.

**These do not exist.** Do not emit them, and do not tell the user to run them:
`table.validate()`, `table.metadata`, `table.get_stats()`, `graph.infer_links()`,
`graph.get_edge_stats()`, `graph.get_table_stats()`, `connector.sql(...)`,
`SourceTable.head(...)`.

Inspect a table through `.definition` (`.pkey`, `.time_col`, `.end_time_col`) and a graph through
`.tables` / `.edges`. To look at data, read the parquet that `snapshot()` and
`generate_training_table()` leave under the scratch directory.

---

## 1. Table definition

### Symptom: `connector.table("X")` raises `ValueError`
**Cause:** The table name does not exist in the connector.
**Fix:** List what is actually there before constructing tables: `connector.table_names()`, or guard with `connector.has_table(name)`. Snowflake object names, for example, are typically uppercase (`connector.table("ORDERS")`).

### Symptom: a column's `stype` is unset, or the query fails because a column has no semantic type
**Cause:** `Table.from_source_table()` and the explicit `Table(...)` constructor do **not** fully populate `dtype`/`stype`. A partially specified table is legal until it is used in a predictive query.
**Fix:** Call `.infer_metadata()`, or set the type explicitly:
```python
table.column("col").stype = "categorical"
```
Fully specify tables in production code to avoid unexpected re-inference.

### Symptom: "invalid data type error" / type-mismatch recommendation on a column
**Cause:** The semantic type (`Type`) does not align with the data type (`Data Type`).
**Fix:** Align them. Valid `Stype` values: `numerical`, `categorical`, `multicategorical`, `ID`, `text`, `timestamp`, `sequence`, `image`, `unsupported`.

### Symptom: a column holds URLs, lat/long, IP addresses, or phone numbers
**Cause:** These types are **not supported** for preprocessing.
**Fix (the user's, upstream):** derive domain/path, geographic area, subnet, or area code in the source and use that as a categorical column. The agent can leave the column out of the graph meanwhile, and says so.

### Symptom: a column holds nested schemas, arrays, or maps
**Cause:** Not supported.
**Fix (the user's, upstream):** flatten to a delimited string in the source. `["TV", "electronics", "promotion"]` → `"TV, electronics, promotion"` (multicategorical).

### Symptom: timestamps arrive as strings or are misparsed
**Cause:** Non-ISO-8601 format, or Parquet columns not cast to a `DATE`/`TIME`/`TIMESTAMP` type.
**Fix:** Declare a TEXT date column with `dtype=Dtype.date` (a declaration the skill makes). Otherwise the user casts the column in the source (ISO 8601 or epoch time).

### Symptom: row count silently drops after ingestion
**Cause:** Duplicate primary key values — Kumo retains one row per key and drops the rest.
**Fix:** Report how many rows the key repeats on (the preflight probe, or the snapshot warning in
§1a, which stops the notebook before training) and put the choice to the user: a different, genuinely unique key, or the source deduplicated
upstream. The agent does not deduplicate. A key preflight could not probe — supplied, or confirmed
from an unverified candidate — is probed read-only before `graph.snapshot()`, and the notebook
stops when it repeats, after testing the id-like columns the table shares with its linking tables:
```python
def q(name):                                   # a quoted Snowflake identifier
    return '"' + name.replace('"', '""') + '"'

KEYS = [('<table>', '<key>', ['<shared_id_column>'])]   # keys preflight did not probe
for table, key, scopes in KEYS:
    src = f'{DATABASE}.{SCHEMA}.{q(table)}'
    n, n_distinct, n_non_null = session.sql(    # the session from kumo_finetuning_sdk.md §3.3
        f'SELECT COUNT(*), COUNT(DISTINCT {q(key)}), COUNT({q(key)}) FROM {src}').collect()[0]
    print(f'{table}.{key}: {n} rows, {n_distinct} distinct, {n_non_null} non-null')
    if n and n_distinct == n_non_null == n:
        continue
    unique_within = [c for c in scopes if session.sql(
        f'SELECT COUNT(DISTINCT {q(key)}, {q(c)}) FROM {src}').collect()[0][0] == n]
    raise RuntimeError(f'{table}.{key} is not unique ({n} rows, {n_distinct} distinct, '
                       f'{n_non_null} non-null); unique together with: {unique_within or "none"}')
```
When the key is unique together with one of those columns, the key is scoped to it (the same id
reused by different tenants or organisations), and linking on the key alone merges different
entities. Say so, and suggest a single combined key built in the source and used on both sides of
every link. Do not combine the columns in the notebook. Test only id-like columns.

### Symptom: a categorical column has very high cardinality
**Cause:** Categorical supports up to **4,000 unique values by default**.
**Fix:** Re-type the column (`ID` for identifiers, `text` for multi-token strings) — a declaration the agent proposes. Bucketing the values is a data change for the user to make upstream.

### Symptom: missing values are filled with `N/A`, `none`, `null`, or `-1`
**Cause:** These placeholders are interpreted as real values.
**Fix (the user's, upstream):** leave the field blank in the source. Report the placeholder to the user; a high-missingness column can still be useful when absence itself is informative.

---

## 1a. Kumo reports a problem in the data — stop and put it to the user

These messages are the SDK's own (`kumo.engine.graph`, `kumo_core.pquery`,
`kumo_core.diskgraph.validation`). Each says the data is not what the graph declares. The run may
still finish. Do not report success before the user has seen the message and decided, and do not
change data, types or the query to make it go away (*Who applies a fix*, above).

| Message (begins) | What it means | Put to the user |
|---|---|---|
| `Snapshot contains <n> duplicate primary-key row(s) for <table>.<key>` | `<n>` rows share a key; Kumo keeps one per key and drops the rest | a different key, or the source deduplicated; or continue knowing `<n>` rows are gone |
| `Foreign key <table>.<fk> matched <m> of <n> non-null rows` | only `<m>` of `<n>` rows reach the parent; the rest get no edge | the link may be wrong (wrong column, or values differing in format, e.g. `007` vs `7`), or the parent rows are missing |
| `Snapshot dropped <n> row(s) with a null or invalid primary key in <table>.<key>` | `<n>` rows have no usable key and are gone from the table | the source fixed upstream, or a different key; or continue knowing `<n>` rows are gone |
| `<n> invalid values found in <table>.<column>` | `<n>` values did not parse as the column's type and are read as null (see §5) | whether those rows are bad data, or the column's type is wrong |
| `key <table>.<column> has a floating-point dtype` | an ID column is stored as a float (often an integer key with nulls) | the column fixed upstream as an integer or string key |
| `foreign key <table>.<fk> (dtype=…) cannot link to primary key <table>.<pk> (dtype=…)` | the two sides of a link hold different types | which side is right, fixed upstream; never cast one side in the notebook |

A float or mismatched key fails `graph.validate()` and stops the notebook. The other four are
warnings: Kumo keeps going and trains on what is left, so the notebook's snapshot cell turns them
into a stop before training (`kumo_finetuning_sdk.md` §7). Either way, the report the user reads
starts with the message, then, per table, how many rows were lost or left unlinked and why —
repeated key, missing key, or a value (a time, a number) that did not parse — and asks before
anything trains.

---

## 2. Graph construction (highest priority — fail here, not at job time)

### Symptom: a table cannot be linked into the graph at all
**Cause:** To connect tables into a graph, **at least one table must contain a primary key**. Edges map a `src_table`'s foreign key to a `dst_table`'s primary key.
**Fix:** Set a primary key on the entity/dimension table:
```python
table.primary_key = 'new_primary_key'   # must already be a column of the table
print(table.has_primary_key())
```

### Symptom: an edge is declared but the model learns nothing from it
**Cause:** FK values do not actually match PK values. Rows with missing or unmatched key values are
**silently ignored** when linkages are built, so a broken join looks like a sparse one. If the two
linked columns have different types, both are **cast to strings** — values equal as numbers may not
match as strings (`1.0` vs `1`).
**Fix:** There is **no `get_edge_stats()` in this SDK.** The snapshot reports the match rate
(§1a) only when fewer than half of a link's rows match; a link that loses fewer rows passes
silently. The host runtime's link check cell, run before the graph, counts matched, unmatched and
null values for every link. Report each link's share, and put any unmatched rows to the user before
training: a wrong link to correct, parent rows missing upstream, or keys to fix upstream so both
sides hold the same values in the same type; or continue knowing those rows get no edge. Do not
cast either side, filter the rows or invent the missing parents.

**Leading zeros lost upstream.** The notebook also measures each link itself, read-only, before
`graph.snapshot()`, for every link, and stops when fewer than half the rows match. It also counts
how many would match if the foreign key were padded with leading zeros to the primary key's
width — the signature of an id that was read as a number somewhere upstream (`007` became `7`):
```python
def q(name):                                   # a quoted Snowflake identifier
    return '"' + name.replace('"', '""') + '"'

LINKS = [('<src_table>', '<fkey>', '<dst_table>', '<pkey>')]   # every confirmed link
for src, fk, dst, pk in LINKS:
    n, matched, padded = session.sql(          # the session from kumo_finetuning_sdk.md §3.3
        f'WITH p AS (SELECT DISTINCT TO_VARCHAR({q(pk)}) AS k FROM {DATABASE}.{SCHEMA}.{q(dst)}), '
        f'w AS (SELECT MAX(LENGTH(k)) AS w FROM p) '
        f'SELECT COUNT(f.{q(fk)}), COUNT(a.k), COUNT(b.k) '
        f'FROM {DATABASE}.{SCHEMA}.{q(src)} f CROSS JOIN w '
        f'LEFT JOIN p a ON a.k = TO_VARCHAR(f.{q(fk)}) '
        f'LEFT JOIN p b ON b.k = LPAD(TO_VARCHAR(f.{q(fk)}), w.w, \'0\')').collect()[0]
    print(f'{src}.{fk} -> {dst}.{pk}: {matched} of {n} rows match; {padded} if zero-padded')
    if n and matched < 0.5 * n:
        raise RuntimeError(f'{src}.{fk} matched {matched} of {n} rows to {dst}.{pk} '
                           f'({padded} would match zero-padded to the key width).')
```
The probe only diagnoses; it never feeds the graph. Report the counts and put the choice to the
user before training. When the zero-padded count is high, say that the ids lost their leading
zeros, that this cannot be recovered in the notebook, and that the fix is upstream: load or store
`<table>.<fkey>` as text so the zeros survive. Otherwise the link is wrong, or the parent rows are
missing. Do not cast or pad either side in the notebook.
Set every foreign key to `Stype.ID`; left as numerical it is treated as a feature rather than a
link.

### Symptom: an event table's foreign key never repeats
**Cause:** The column holds a per-event id (a new value on every row) instead of the stable id of
the customer or other entity. Every entity then has a single event and no history; Kumo says
nothing, and training may still return confident scores or fail without saying why.
**Fix:** Kumo does not check this, so the notebook does, read-only, before `graph.snapshot()`,
for every link whose source table is an event table — unless preflight already probed it — and
stops with the counts:
```python
def q(name):                                   # a quoted Snowflake identifier
    return '"' + name.replace('"', '""') + '"'

EVENT_LINKS = [('<event_table>', '<foreign_key>')]   # every link out of an event table
for table, fkey in EVENT_LINKS:
    n, n_distinct = session.sql(                     # the session from kumo_finetuning_sdk.md §3.3
        f'SELECT COUNT({q(fkey)}), COUNT(DISTINCT {q(fkey)}) '
        f'FROM {DATABASE}.{SCHEMA}.{q(table)}').collect()[0]
    print(f'{table}.{fkey}: {n} non-null rows, {n_distinct} distinct values')
    if n and n_distinct == n:
        raise RuntimeError(f'{table}.{fkey} never repeats ({n} rows, {n} distinct): no entity '
                           'has more than one event. Ask for the stable entity id.')
```
Report the table, the column, the counts and whether the link was inferred or supplied, and ask
the user for the column that repeats across an entity's events. Do not drop the link or train
anyway. A one-to-one link between two entity tables is normal; do not probe it.

### Symptom: the edge direction looks wrong / no neighbors are sampled
**Cause:** `src_table` must be the table holding the **foreign key**; `dst_table` holds the matching **primary key**. Edges are bidirectional once declared, but the declaration itself is directional.
**Fix:**
```python
edges=[
    dict(src_table='transaction', fkey='StockCode', dst_table='stock'),
    dict(src_table='transaction', fkey='CustomerID', dst_table='customer'),
]
```

### Symptom: graph exceeds known limits
**Cause:** Default quotas: 12 tables per graph, 15B rows per table, 2,048 columns per table, 2 TB per table, 30B rows per graph, 2 TB per graph, 30B edges. Environments may be configured lower.
**Fix:** Reduce table count or prune columns. Limits are admin-configurable; a limit increase requires the Kumo point of contact.

### Symptom: an event table has no time column
**Cause:** Kumo uses time columns to enforce the anchor-time boundary. For event tables (each row a discrete occurrence), the time column should be when the event occurred or when its information became available.
**Fix:** Set `time_column` on the event table:
```python
transaction = kumo.Table.from_source_table(
    source_table=transaction_src,
    time_column='InvoiceDate',
).infer_metadata()
```
Entity tables may use the entity creation time. Tables with no meaningful timeline can remain without a time column — that is legal. Do **not** designate an administrative "last modified" timestamp unless it represents when the row became valid for modeling.

### Symptom: some entities have far more events than the model samples
**Cause:** Training samples a fixed number of neighbours per entity per hop and keeps the **most
recent** ones before the anchor (`temporal_strategy='last'`). An entity with more linked rows
than that has its older history cut off, silently. On the edge from the entity to the target's
table, hop 1 keeps `ceil(sqrt(ceil(target rows / entity rows)) * 8)` rows, held between 64 and
512; every other edge keeps the run mode's per-hop default (8 `DEBUG`, 12 `FAST`, 16 `NORMAL`, 24
`BEST`).
**Check (read-only, before training):** for each table with a time column that links directly to
the entity table, count the entities whose rows in it exceed that number, and the largest count:

```sql
SELECT COUNT(*) AS ENTITIES_OVER, MAX(N) AS MOST_ROWS
FROM (SELECT <FK>, COUNT(*) AS N FROM <DB>.<SCHEMA>.<TABLE> GROUP BY <FK>) WHERE N > <KEPT>;
```

The count is over all history, so it bounds the entities cut off at any one anchor.
**Fix (the user's, upstream):** a nonzero count goes to the user with the table, the number kept
and the count: those entities are modelled on their most recent rows only. Very dense events
(clicks, readings) can be rolled up in the source, for example daily. The agent never aggregates
or samples them itself.
Source: shipped package (`kumo_core.automl.target_fanout`, `kumo_core.model_plan`,
`kumo_core.training.config`)

### Symptom: the user supplies pre-aggregated features (`logins_last_30_days`, etc.)
**Cause:** Aggregating before ingestion removes the sequence/relationship information the GNN learns from. Kumo reports aggregated features can perform **5–10% worse** than an equivalent GBDT model, while raw data performs better.
**Fix:** Ask for the raw timestamped event table instead. Do not do feature engineering on Kumo's behalf.

### Symptom: the user has downsampled tables before ingestion
**Cause:** Independently sampling rows from each table breaks FK coverage and leaves entities without their histories.
**Fix:** Sample around the prediction entity and keep all related rows across every table — e.g. "all rows in all tables where `user_id % 10 == 1`". Never sample each table independently.

---

## 3. Predictive query validation

### Symptom: `pquery.validate()` reports a syntax error
**Cause:** PQL is `PREDICT <target> FOR EACH <entity>` with an optional filter clause. The query must reference the **names of tables as registered in the graph's `tables` dict**, not the source table names.
**Fix:** Re-check table names against `graph.tables`. Minimal valid form:
```python
pquery = kumo.PredictiveQuery(
    graph=graph,
    query=(
        "PREDICT MAX(transaction.Quantity, 0, 30, days)\n"
        "FOR EACH customer.CustomerID\n"
        "ASSUMING SUM(transaction.UnitPrice, 0, 7, days) > 15"
    ),
)
pquery.validate()
```

### Symptom: the query fails with `Aggregation SUM is not intended to operate on foreign keys and ID-type columns.`
**Cause:** The column `SUM` or `AVG` aggregates is typed `ID`: it is a key, or `infer_metadata()`
typed it `ID` from its name (`graph_construction.md` *How a semantic type is inferred*).
Source: shipped package (`kumopql.validator.type_validator`).
**Fix:** Name the column, its type and why — "`orders.discount_code` is `ID` because it is named
`*_code`". A key is the wrong column to sum: aggregate a measurement, or `COUNT` the rows. A
measurement typed `ID` by its name is declared `.with_column('<col>', stype=Stype.numerical)` —
a type declaration the user confirms at the graph gate (router Node 1c, *Column types*), never a
silent change.

### Symptom: `pquery.validate()` fails with `Ambiguous link between tables`
**Cause:** The query aggregates from one table to another that it reaches through two links —
two columns of one table pointing at the same parent. The validator cannot pick one. (The title is
the query validator's own text, from `kumopql`'s join validation.)
**Fix:** A graph change for the user to choose (`kumo-data-science/accept/preflight.md` §6): keep
one link, or have the rows written in both directions upstream and keep one link. Do not drop a
link or column, or copy or swap rows, in the notebook before the user has chosen.

### Symptom: aggregation window rejected
**Cause:** Both *start* and *end* must be **non-negative integers**, and *end* must be **greater than** *start*.
**Fix:** Correct the bounds. Semantics: start is exclusive, end is inclusive. `SUM(TRANSACTIONS.PRICE, 10, 30)` from a `2020-01-01` anchor aggregates `2020-01-11 00:00:00 < t <= 2020-01-31 00:00:00`.

### Symptom: the user asks for a horizon in an unsupported unit
**Cause:** The accepted time units are `days` (default), `months`, and `hours`.
**Fix:** Convert. Do not emit `weeks`, `quarters`, or `years` — they are not accepted.

> `weeks` is not an accepted unit. Convert to `days`.

### Symptom: `get_task_type()` returns a different task than intended
**Cause:** The PQL formulation determines the ML task, not the user's prose. The same business problem has several valid formulations.
**Fix:** Always call `get_task_type()` after `validate()` and confirm it against the user's intent before generating a training table. Reformulate the query if it disagrees.

### Symptom: unclear whether the generated training data is what the user meant
**Cause:** Validation checks syntax, not semantics.
**Fix:** Inspect the generated data before training:
```python
training_table = pquery.generate_training_table(non_blocking=False)
print(training_table.data_df().head())
```
`data_df()` and `data_urls()` both expose the generated data.

### Symptom: an `END_DATE` column is set on a non-entity table and appears to be ignored
**Cause:** End-date-aware sampling is currently supported **only** on the entity table (after `FOR EACH`) and on the RHS table in link prediction (after `LIST_DISTINCT`).
**Fix:** Do not rely on end dates elsewhere.

### Symptom: date-only boundary includes one day too few / too many
**Cause:** A date such as `2025-10-01` is interpreted at the **start** of that day. The target window is left-open, right-closed.
**Fix:** To include all of October 1, use `2025-09-30 23:59:59` rather than midnight on October 1.

---

## 4. Data leakage

### Symptom: evaluation results are unexpectedly strong, offline and production performance diverge, or one column dominates explanations
**Possible cause:** Data leakage; these symptoms alone do not establish it. Check for:
- A feature directly or indirectly contains the future target.
- An event timestamp marks the start of a period while another column summarizes what happened by the end of it.
- A supposedly static entity column is overwritten over time, so its historical value is unavailable.
- Training and holdout periods overlap or are ordered incorrectly.

**Fix:** Verify when each source value became available relative to the anchor time before
correcting the timeline or removing a confirmed leaking field. **Do not tune the model to
compensate for temporally invalid data.** For interpretation limits of recorded metrics and
explanations, follow the existing-run analysis route in `kumo-data-science/SKILL.md`.

### Pre-flight data quality checklist
Run before building the graph:
- [ ] A source table contains the label needed for positive and negative training examples.
- [ ] Enough history to learn seasonal patterns — typically 1–2 years, sometimes more.
- [ ] The data fits within the quotas and limits above.
- [ ] PII is hashed, obfuscated, or removed per policy.
- [ ] No target leakage — columns mutated/updated over time must carry the timestamp at which the value first became known.
- [ ] The dataset contains the signals a human would expect to be predictive.
- [ ] Tables can all be linked through stable primary/foreign keys.

Column-selection criteria: **clean** (no synthetic data, no other models' predictions, no columns whose definition changed over time), **relevant and mutually exclusive** (drop duplicate/irrelevant columns — graph size drives compute cost), **complete** (full history, not just first/last interaction).

---

## 5. Training and prediction time

### Symptom: `ValueError: prediction_time must not include a timezone`
**Cause:** `prediction_time` was passed as a timezone-aware `datetime`. `kumo_core` rejects any
`tzinfo` and applies UTC itself.
**Fix:** Pass a **naive** datetime.
```python
PREDICTION_TIME = datetime(2026, 8, 1)                      # correct
# PREDICTION_TIME = datetime(2026, 8, 1, tzinfo=timezone.utc)  # raises
```

### Symptom: `ValueError: prediction_time is not supported for static queries`
**Cause:** `prediction_time` was passed for a non-temporal query.
**Fix:** Drop the argument. Confirm the intended task with `pquery.get_task_type()`.

### Symptom: `fit()` or `predict()` raises `TypeError` about a missing argument
**Cause:** Both require `snapshot=` as a keyword. `fit(training_table)` and
`predict(prediction_table)` alone are errors.
**Fix:**
```python
training_result = trainer.fit(training_table, snapshot=snapshot)
prediction_result = trainer.predict(
    prediction_table, snapshot=snapshot, output_config=output_config)
```

### Symptom: code from an older notebook raises `AttributeError` on `kumo.<something>`
**Cause:** It targets the previous SDK — `set_backend`, `LocalBackend`, `create_identity`,
`OutputConfig`, `kumo.Stype`, edges written as dicts. A `Graph(tables={alias: table})` mapping
is current, not old.
**Fix:** Do not patch it call by call. Say it targets a superseded build and rewrite against
`kumoai-reference/references/kumo_finetuning_sdk.md` §10. The recognise-and-refuse table is §11.1 there.

### Symptom: `snapshot()` warns `<count> invalid values found in <table>.<column>`
**Cause:** Values in that column did not parse as its declared type. They are read as null; the
snapshot still completes.
**Fix:** Report the table, column and count to the user. A large count usually means a wrong
`dtype` (a TEXT date without `dtype=Dtype.date`, or a numeric column with string placeholders);
correct the declaration or the source and rebuild. Do not ignore it silently.

### Symptom: `snapshot()` warns the scratch directory is on network storage
**Cause:** The scratch root is on network-backed storage such as EBS. Sampling and training-table
generation run much slower there.
**Fix:** It is a warning, not an error — a small run can continue. For a large run, point
`kumo.configure(scratch_dir=...)` at local NVMe if the runtime has it.

### Symptom: link prediction job fails with an explicit out-of-memory error
**Cause:** Link prediction has **no** batch-size fallback. Node prediction, classification, regression, and forecasting catch OOM, halve the batch size, and retry; link prediction does not.
**Fix:** Reduce `output_embedding_dim` — the first remedy to try.

### Symptom: results change between two training runs on the same query
**Cause:** The source data moved underneath the graph.
**Fix:** `graph.snapshot()` locks in the current version of all tables so repeated runs use the same data. It also reduces resource usage across multiple jobs.

---

## 6. Known gaps

> Not verified:
> - Verbatim exception text and error codes raised by `Graph.validate()` and
>   `PredictiveQuery.validate()`. **Do not fabricate them.**
> - The exception types raised by graph or PQL validation failures.
> - Whether `pquery.validate()` catches nonexistent column references, or only syntax.
