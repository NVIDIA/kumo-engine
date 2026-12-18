# Supported features and limitations

kumo-pytorch is alpha software. This page says what works today and
what isn't supported yet. If your contract uses something that isn't supported,
you get an error that names the declaration involved. Most of these errors come
from `check` or `prepare`, before any data is read; the table below says when
each DiskGraph refusal happens. Errors that depend on the data, such as integer overflow, are raised
when the affected values are read. The [behavior guarantees](../conformance/README.md) state the exact rules
the DiskGraph engine is tested against, and this page says where it doesn't
meet one yet. The [API reference](api/README.md) covers each declaration.

## Status

| Area | Status |
| --- | --- |
| Declarative contract, validation, JSON, fingerprints | Implemented |
| Point-in-time selection and leakage boundaries | Implemented |
| Encodings, fitting, layouts, targets, previews | Implemented |
| Artifacts, inference mode, serving from caller-supplied rows | Implemented. Serving builds batches in Python, the same way the in-memory engine does |
| `DiskGraphEngine` over local Parquet | Graphs with node features, event sequences, aggregates, generated labels and columnar model batches; see [DiskGraph](#diskgraph) |
| `InMemoryEngine` over `InMemoryRows` | Implemented, for trying things out on tiny data |
| Streaming, prefetch, caching, remote storage | Not implemented |
| Artifact and schema migration | Not implemented: an artifact loads only in the version that wrote it |

kumo-pytorch doesn't provide the following:

- Array, list and struct columns, or parsing of multi-category values stored as
  strings.
- UUID and IP address types.
- Fitted calculations other than the encoders, and choosing or weighting which
  observations an encoder is fitted on, other than `fit_split` and `encoder_cutoff`.
- Updating a saved artifact, or reusing only part of one.
- Online serving infrastructure, such as deployment, routing and row lookup.
- Indexes spread over several machines. The rank and world-size arguments split
  anchors across processes; they don't split the index.
- Checking an index's shard count when it's reused. A DiskGraph index opened
  with a different `num_shards` from the one it was built with is reused as
  built, and graph samples with ties may then differ from those of an index
  built with the new shard count.

To reproduce an experiment, pin the package version and keep the artifact (the
contract and its fitted state) that you trained with.

## DiskGraph

DiskGraph supports direct entity fields, historical event fields, typed scalar
calculations, supported aggregates and aggregate comparisons, nested grouping,
generated scalar and row labels, and recent or uniform graph neighborhoods with node
fields. It can also build model-ready tensors directly
(`output_format="model"`).

The table below lists what it doesn't support yet. Each code starts with `DG-`
for DiskGraph. The table is generated from
`DiskGraphEngine.unsupported`, the engine's own list. Each refusal carries the
entry's code as `ValidationIssue.code`, names the declaration involved, and
suggests the next step shown here. Entries refused at `check()` are refused by
both `check` and `prepare` before any data is read; the others are refused while
`prepare` binds the data.

<!-- generated from DiskGraphEngine.unsupported by tests/limitations_reference.py -->
| Code | Refused | Refused at | Instead |
|---|---|---|---|
| `DG-SOURCE-KIND` | Tables and anchor tables must be bound to Parquet files; other sources, such as `InMemoryRows`, are refused. | `check()` | Write the rows to a local Parquet file and bind it with `Parquet(path)`. |
| `DG-REMOTE-PARQUET` | The DiskGraph engine doesn't support remote Parquet paths, such as `s3://`, yet, for tables or anchor tables. | `check()` | Copy the files to a local disk and bind the local path. |
| `DG-RELATION-KEYS` | A relation must have exactly one side that is its own table's primary key; joins of two foreign keys, and of two primary keys, are refused. | `check()` | For two foreign keys, relate each to a key table whose primary key is the shared key; for two primary keys, add a copy of the key as an ordinary column of one table and relate through that column. |
| `DG-TIMED-INTERMEDIATE` | A `Rows` path can't pass through an intermediate table that has a clock, because the cutoff can't be applied at an intermediate hop. | `check()` | Use a direct relation if it gives the same rows, or precompute the joined rows into one table before writing the Parquet files. |
| `DG-ROW-FILTER` | Row filters, in `Rows.filters` or `EntitySpec.filters`, are refused. | `check()` | Precompute the condition as a column, or write only the matching rows to their own table, before writing the Parquet files. |
| `DG-ACTIVE-INTERVAL` | Active intervals (`Rows.active`) are refused. | `check()` | Write one event row per change of state, with its time as the table clock. |
| `DG-ENTITY-VALUE-KIND` | The DiskGraph engine doesn't support entity values that look up a field through a relation path or by its own time column yet. | `check()` | Precompute the looked-up value as a column of the root table. |
| `DG-JOINED-FIELD` | Event and row-target fields must read the event row itself; a field with a relation path or its own time column is refused. | `check()` | Precompute the joined column onto the event table before writing the Parquet files. |
| `DG-DATED-ENTITY-VALUES` | The DiskGraph engine doesn't support `SampleSpec.dated_entity_values` yet. | `check()` | Declare an event input (`EventSpec`) over the same `Rows` instead. |
| `DG-CURRENT-EVENTS` | The DiskGraph engine doesn't support `SampleSpec.current_events` yet. | `check()` | Read the event through an ordinary historical event input. |
| `DG-CANDIDATE-SETS` | Candidate sets, in `SampleSpec.candidate_sets` or as candidate columns of an anchor table, are refused. | `check()` | Build the candidates' features with a second contract whose entity is the candidate table, anchored at the same times, and pair them in your own code. |
| `DG-GRAPH-CLOCK-OVERRIDE` | The DiskGraph engine doesn't support a graph traversal `time_column` other than the destination table's clock yet. | `check()` | Use the destination table's declared clock. |
| `DG-REDUCTION-OPERAND` | Reductions over decimal or bytes columns are refused; direct decimal field reads are supported. | `check()` | Cast decimals to float64 or integer units, and bytes to a string or integer key, before writing the Parquet files. |
| `DG-TOKEN-LENGTH-ALIAS` | For token budgets or length bucketing, two fields of one event component in the length input can't alias the same stored column. | `check()` | Select the column once in the length input, or batch by sample count alone. |
| `DG-INT64-CLOCK` | A column declared as a timestamp must be stored as a Parquet timestamp; an int64 column of epoch values is refused. | `prepare()` | Write the column as a Parquet timestamp in the declared unit. |
| `DG-NESTED-COLUMN` | Parquet columns of list, struct or map type are refused; every declared column must be stored as a scalar. | `prepare()` | Flatten the values into scalar columns, or into rows of their own table, before writing the Parquet files. |
| `DG-DUPLICATE-LAYER-RELATION` | A graph layer can't sample the same relation twice, including two relations that resolve to the same stored relation. | `batches()` | Sample the relation once in the layer, with the combined fanout. |
<!-- end of generated list -->

## Scope and source data

You supply the examples, split membership, prediction times, external labels
and candidate lists. kumo-pytorch selects data and builds batches; choosing
training populations, generating negatives, training models and implementing
attention and losses are up to you.

Every column has a type (`DType`). With Parquet you can leave types out and
they're read from the files; with `InMemoryRows` you must give them. Supported
scalar types are
booleans, signed/unsigned integers, float32/64, strings, bytes, date32,
whole-second UTC timestamps, and decimal128/256. Arrays and structs are not
supported scalar column declarations. Every table names its time column (its
clock) or declares `NON_TEMPORAL`.

Entity and candidate lookup require the chosen table's declared primary key.
Other tables may set `primary_key=None`; identical source rows remain separate
occurrences. Their internal IDs and equal-time order are local to the index,
so tied limits can select different rows after a rebuild or in a serving subset.
Relations join
one column on each side; composite keys and arbitrary join predicates are not
expressible. DiskGraph applies its native ingestion rules: rows it rejects,
such as rows with a NULL clock, are dropped, and building the index reports how
many were dropped. The in-memory engine keeps rows with a NULL clock, so a
uniform graph hop there can reach a row DiskGraph dropped; `perturb` can edit
such a row on the in-memory engine and in serving. The in-memory test engine
requires declared primary keys to be unique and non-NULL.

A column's type doesn't choose its encoding; you do. Values keep their declared
type: kumo-pytorch won't turn numbers into strings, parse numeric strings, or
treat booleans as integers. Decimal precision
and scale and integer ranges are checked. Raw floating values can contain NaN
or infinity; encoders that require finite observations reject them.

## Time

- Stored timestamps round toward positive infinity to their declared tick.
  Anchor (`as_of_time`) times round downward to the graph clock, including
  negative epochs. This preserves the reference engine's existing causal
  boundary; the reference engine remains seconds-only.
  Naïve datetimes mean UTC. Integer anchors are epoch seconds; integer timestamp
  field values use their declared ticks. Use typed timestamps for subsecond anchors.
- Windows use `(start, stop]`, measured in seconds from each anchor: the start
  is excluded and the stop is included.
  Historical context stops at or before zero; generated targets start at or
  after zero.
- A current event (`SampleSpec.current_events`) is the event stored at the
  anchor's own second, so its window must be exactly `(-1, 0]` with `limit=1`.
- Equal-time merged events sort by component name and primary key, or by local
  internal identity for a keyless table.
- Calendar calculations use UTC. `EventTimeDelta` is anchor minus event time,
  in its declared unit; it is not relative to the latest event.
- Graph sampling defaults to `recent` for a destination with a declared clock,
  otherwise `uniform`. Recent requires a declared clock and keeps neighbors at
  or before the original anchor at every hop. Uniform samples without
  replacement and deliberately ignores real anchor dates, including on timed
  destinations.
- `DiskGraphEngine(random_seed=0)` fixes native uniform sampling by default;
  `None` permits fresh randomness. This seed is separate from batch shuffling.
  Seeded selections repeat across epochs for the same index and plan. Index
  rebuilds, physical IDs or adjacency changes can change the selected rows.
  Native and in-memory/serving uniform draws need not choose the same rows.
- The graph `temporal` argument has been removed from `GraphSample` and
  `build.Hop`. Existing serialized graph contracts containing it must be
  recreated with the new strategy rules; it is rejected rather than ignored.
- Which of several equally timed recent graph neighbors a fanout keeps is unspecified,
  but the behavior guarantees require the choice not to depend on row order,
  how the tables are split into files, or how the index is sharded. The
  DiskGraph engine doesn't meet that yet: its choice depends on how the index
  was built, so rows dated after an example's prediction time, the row order in
  the files and the number of index shards can all change which tied neighbor
  a sample keeps. The kept neighbors are always dated at or before the
  prediction time.
- On the in-memory engine, and so also in serving, the cutoff of a `Rows` path
  applies only to the table the path ends at. If the path passes through an
  intermediate table that has a clock, rows reached through an intermediate row
  dated after the prediction time are still selected. The DiskGraph engine
  refuses such paths (`DG-TIMED-INTERMEDIATE`), so it never reads them.

## Calculations

Calculations in `SampleSpec` infer result types from their operations and
resolved operands. An optional explicit type is checked against that rule.
Constants, MapValues results, and external labels require explicit types.

| Operation | Accepted input | Result |
| --- | --- | --- |
| `count`, `count_distinct` | Selected rows; distinct uses its selected column | `int64` |
| `sum` | Numerical | Exact `int64` for signed integers, exact `uint64` for unsigned integers, `float64` for floats; exact decimal for decimals, which DiskGraph refuses |
| `mean`, `std_population`, `std_sample`, `var_population`, `var_sample` | Numerical | `float64` |
| `min`, `max` | Numerical, string, date32, timestamp | Same dtype |
| `mode` | Scalar | Same dtype |
| `recency` | Date32 or timestamp in historical context | `float64` seconds |
| `add`, `subtract`, `multiply` | Numerical operands, including mixed integer/float types | Arrow numeric promotion; optional compatible widening |
| `divide` | Numerical operands, including different numerical dtypes | `float64` |
| `log1p` | Numerical | `float64` |
| `abs` | Numerical | Same family, with explicit compatible widening |
| `sign` | Numerical | `int64`, containing -1, 0, or 1 |
| `CalendarPart` | Timestamp; date32 for date components | `int64` |
| `MapValues` | Typed scalar members | Explicit result dtype |
| `EventTimeDelta` | Event timestamp and anchor | `float64` |

Numerical excludes boolean. Arithmetic follows Arrow's promotion of operand
types; for example, int64 plus float64 produces float64. An explicit compatible
widening can increase integer width, widen float32 to float64, or increase
decimal precision. Decimal multiplication uses the combined operand scales.
Integer and decimal arithmetic checks actual result bounds. Floating-point
calculations preserve their ordinary rounding and overflow results, including
infinity; encoders may separately require finite input.

Map members are normalized to the operand dtype before checking overlap; they
must be finite and non-NULL. NULL operands remain NULL rather than selecting a
map entry or fallback.

Named calculation dependencies may appear in any declaration order, but must
exist and be acyclic. Operands must be scalar; a repeated `Field(selection="all")`
is not a calculation operand. Operand tuple order is meaningful.

### Missing and empty results

NULL inputs are ignored by reductions. An empty row set produces zero for
count, count-distinct, and sum. A nonempty row set whose summed values are all
NULL produces a missing sum. Other reductions without observations are
missing.

Population variance and standard deviation divide by `n`; sample variants
divide by `n - 1`. One observation gives population spread zero and missing
sample spread. Missing arithmetic operands remain missing. Division by zero
and `log1p(x)` for `x <= -1` produce missing values.

Mode ignores NULL. Equal-frequency values use the stable ordering
`(type name, repr(value))`; this is deterministic, not numerical tie-breaking.
Raw floating `count_distinct` and mode identify values by their IEEE bit
patterns: positive and negative zero are distinct. A `Vocabulary()` encoder, on
the other hand, treats +0 and -0 as the same category.

### Exact and floating-point sums

Integer sums accumulate exactly, including values beyond float64's exact
integer range: 2^53 plus 1 produces 9007199254740993.
Results outside the declared int64 or uint64 range fail rather than wrap.
Floating sums use float64 operands and accumulation, so two values of 1e308
produce infinity. DiskGraph refuses reductions over bytes or decimals. Raw
reads and scalar encodings of those types are separate operations.

Integer min, max, mode, count-distinct, and sum preserve exact integer values.
Mean, variance, and standard deviation explicitly return float64.

## Encodings and arrangements

| Encoding | Compatible raw dtype |
| --- | --- |
| `Raw()` | Every supported scalar dtype |
| `Vocabulary()` | Every supported scalar dtype |
| `ZScore()` | Numerical |
| `Buckets()` | Numerical |
| `Text()` | String |

`Raw()` preserves dtype. Inspectable batches can hold strings, bytes, dates,
timestamps, and decimals; model-format raw outputs require a directly supported
tensor dtype and otherwise refuse before fetching a batch. Returning a raw
date or decimal does not imply an automatic numerical interpretation.

Each field in an input has exactly one encoding, which you choose.
`UseEncoding(name=...)` shares an encoder between fields of the same type, and
inline encoders are never shared. An `IdSpace` gives several discrete encoders
one combined numbering without merging what they learned, and field-name IDs
tell the model which field a value came from. Special IDs such as padding and
masking are reserved when you declare them. [Encodings and
IDs](03-encodings-and-ids.md) explains all of these.

`Columns()` keeps each field as its own typed array. `Tokens()` needs discrete
encodings, keeps field order, and can expand a text value into several pieces.
`Composite()` gives each combination of field values one ID, and a combination
it hasn't seen gets the composite's unknown ID. Text and repeated fields can't
be part of a composite.

A `Flatten()` history concatenates events within each sample. Grouped packed
histories can have the same value buffer, but retain the event boundaries.
Padding and offsets describe storage, not model attention behavior.

Candidate inputs use columns with a padded or packed candidate layout.
Neighborhood inputs use graph output, and graph node fields support scalar
column encodings but not field-name arrays. `EventsOf` reads extra values for
the events of a grouped event input, and `OccurrencesOf` returns raw
occurrence values for a grouped entity-token input. Both line up with the rows
the input they refer to already selected, rather than selecting rows of their
own.

## Targets and exposure

External labels require an `ExternalTarget(dtype=...)` declaration. Absent
external labels remain missing. Supplied labels cannot replace generated
labels. Generated targets have explicit future windows.

Aligned event labels use the input's retained events and layout. Their source
fields must be withheld from inputs. Masking changes only its named input;
another input exposing the same qualified field produces an
`InputExposureWarning`, not automatic masking or rejection. Mask targets use
reserved replacement IDs and deterministic sample/field coordinates.

Candidate labels follow the candidate order you provide. Pair-specific
attributes and candidate generation aren't implemented. DiskGraph doesn't
support current events, dated values or candidate sets yet.

## Fitting, saved state, and batching

Encoders over computed values learn only from the selected fit anchors. Shared
input encoders collect observations from each selected input use; selecting
overlapping data in several inputs can contribute it several times. Encoders
over stored columns instead learn from each table row created at or before the
encoder cutoff, once per column. External or generated
labels do not silently enter a shared input vocabulary.

An artifact doesn't include a copy of your data. `Artifact.load` reloads an artifact written by this version; one whose
manifest records no file digests is refused. Inference mode emits no targets
and reads no target rows; serving from supplied rows uses the in-memory engine
and inspectable output.

Batching supports sample limits, actual emitted-position token limits,
length bucketing, deterministic shuffling, and rank partitioning. Token-budget
batching with `world_size > 1` is refused because ranks can otherwise emit
different numbers of steps. Short-rank repetitions are marked in
`metadata["is_padding"]`; real anchors are assigned disjointly before padding.
kumo-pytorch splits anchors across ranks; moving batches to GPUs and running
distributed training is up to your training loop.

[Provenance](05-training-batches.md#tracing-inputs-to-source-rows) covers event inputs,
the tokens built from them, and graph nodes. Entity values are described by the query that defines them, not by a list of
the rows they reduce, and dated entity values aren't covered. Node hops and
paths need `topology="sampled"`. It is refused with columnar output
and with `retrieval_group_size > 1`. Events an engine never read, such as those
past an `EventSpec` limit, aren't listed as excluded. DiskGraph applies
`max_events` while reading, so with `output_format="model"` it lists no events
dropped by that limit. Keyless row IDs differ between engines.

[What-if variants](06-inference-and-serving.md#what-if-variants-of-one-request)
(`Task.perturb`, `ServingAssembler.perturb` and their `perturb_many` forms) run
on the in-memory sample builder over each request's rows, not natively in
DiskGraph. Inspectable output rebuilds each variant in Python, at about a
millisecond or more per variant. Model output builds all variants together from
row masks; it covers events and aggregates one relation from the entity, and
event fields read through a relation only when no variant edits the tables that
relation reaches. Anything else, such as a two-hop aggregate over an edited
table, is rebuilt in Python for the variants that edit what it reads. Model
output supports entity values, events and graph neighborhoods, not targets or
dated entity values. Neither form supports candidate sets.

`Task.perturb` needs a clock on every table a relation path reaches, to find the
rows a request may read. It refuses a relation path of more than one relation,
and an edit to the request's own row that links it through a relation whose
other side isn't a primary key, since it can't find those rows by key; use
`ServingAssembler.perturb` with the rows for both. For graph neighborhoods it
reads every row each hop could reach without fanout limits once per anchor,
which for a large three-hop neighborhood takes a few hundred milliseconds. On
DiskGraph:

- Variants replay the native walk in Python. Native uniform draws depend on
  the whole index layout, so a variant whose neighborhood has a uniform hop
  with more neighbors than its fanout is refused when an edit inserts,
  deletes or relinks a graph row or changes its time. Edits to other columns
  keep sample 0's draws, as preparing the edited data again would.
- Neighbors of equal time, and all neighbors in a table without a clock, keep
  the order of the task's index. Building an index from the edited data can
  order them differently (see [Time](#time)), so keeping a neighbor whose
  equally timed neighbors include a row an edit inserted, relinked or moved in
  time is refused.
- An inserted row is placed after every stored row, as if appended to its
  Parquet file, even when it replaces a deleted row of the same key. A
  deleted keyless row keeps the other rows' IDs, where preparing the data
  without it would renumber them.
- Several samples in one batch are laid out hop by hop, then sample by sample.
- Float sums, means and deviations add rows in DiskGraph's order (by time,
  then key) as it does, so sample 0 equals `Task.batches` bit for bit.
  `ServingAssembler.perturb` adds them as the in-memory engine does, which can
  differ from DiskGraph in the last bits.

An edit that sets a relation column to a key no hop reaches brings that row
and what it reaches in only when the column refers to a primary key. Graph
times are compared in whole seconds, as the in-memory engine compares them.

[Baselines](06-inference-and-serving.md#baselines-for-explanations) are per
source column or input field. `Marginal` reads the column from the `Dataset`
(local Parquet or in-memory rows) once per `Baselines`, and finds which of its
rows the fit split reads through the population task's engine, once per
`Baselines`, with one build per training entity; draws repeat only while
those rows are unchanged. It needs a table with a primary key, read along a
relation path or as the entity table, not one reached only through a graph
neighborhood; an artifact needs a task over its training anchors to draw from.
`Marginal(within=...)` groups by a column of the same table, not of a related one. `Mask` gives an ID; it does not
edit batches, and it warns from the contract's `MaskedValuesTarget`s alone, so a
model pretrained with masking under another contract warns too. The background
stores each anchor's sample ID, entity, cutoff and split, not its targets,
metadata or candidates.

[Explanation units](06-inference-and-serving.md#explanation-units) group the rows
of one table: by a column of that table, by a UTC calendar bucket of its clock,
per row, or as a whole; a column unit clears one column. They don't group by a
column reached through a relation (a merchant's category, say) or by time
relative to the as-of time, and buckets are in UTC only. `within` nests units of
the same table only. A graph table's unit spans every row its hops could
reach without fanout limits, which for a wide multi-hop neighborhood can be
most of the table; other entities' rows of the entity table are not grouped.
Units share the limits of `perturb`, such as no candidate sets. A removed column is set to null, not to a
baseline value.

[Model adapters](06-inference-and-serving.md#calling-the-model-through-an-adapter)
(`kumo.pytorch.explain`) decode attributions on event inputs, token inputs
over events and entity values. Graph and candidate inputs aren't decoded; the
tokens of an entity token input name only their sample and entity; an event
column names its field, not its source column. Embeddings of inputs the model
reshaped first, as the reference architectures' `adapt` does, have no path, so
they can be attributed to but not decoded. A module embedded once per call
must be called as often when its embeddings are replaced. Captum and SHAP are
optional and aren't installed with kumo-pytorch; the bridges are tested against
stand-ins that follow their calling conventions. The hybrid link-prediction
readout of the kumo-core HeteroGNN isn't wrapped; `CandidateAdapter` scores the
candidates of a `CandidateSource` input instead.

[Explanation records](06-inference-and-serving.md#explanation-records) store
keys, times, labels and parameters in Parquet as tagged JSON text, so a query
on a key decodes it first. A time with nanoseconds is kept as an Arrow
`timestamp("ns", "UTC")` scalar, and one without a zone is read as UTC; a
record's `units` must be contract `Unit` declarations. `decode` turns a mix of key types into strings, and
records built from it keep those strings. An artifact holds one set of records,
which `with_explanations` replaces; its digests catch files not written
together, not a rewritten manifest. Weights are checked only when passed to
`Explanations.check`. `assemble(explain=...)` runs the explainer in the
calling thread, one request after another, and its budget counts variants
built through `ServingAssembler.perturb` and `perturb_many`, not time or model calls. Only column
scores convert to the platform's `GraphGradientScore`; there is no converter
to its per-entity `Subgraph` view, and built-in HeteroGNN explanations aren't
written to the artifact.

[Reference explainers](06-inference-and-serving.md#reference-explainers)
(`kernel_shap`, `leave_one_out`, `field_shapley`, `integrated_gradients`) take
players that share no rows; a row unit is absent when its rows are deleted, so
an older row can move into a limited input, unlike token deletion. Column units
on the entity table are decoded from integrated gradients only when the input
names their column; entity token inputs don't, so those attributions stay one
per element. `field_shapley` draws each absent column independently, not as one
background row. The deletion check puts column units at draw 0 of their
baseline and orders players without a time last in newest first; called on its
own, `deletion_check` needs the explained requests, since a record does not keep
a request's `metadata` or `split`. Sampled `kernel_shap` needs a `budget` of at
least 4 coalitions. Attention
weights are not offered as attributions.

[Permutation importance and effect curves](06-inference-and-serving.md#permutation-importance-and-effect-curves)
run one `Task.intervene` per group, seed or grid value, so their cost is that
of rebuilding the split each time; on banking (800 test anchors, DiskGraph) a
run takes about 1.9 s in view mode and 0.5 s in rewrite mode. Correlated
columns share importance unless you permute them together in `groups=`; the
default groups permute each column alone. The metric and labels are yours.
ALE needs a numeric column of the entity table, so each anchor has one value;
an `Override` moves every row of the table, so on contracts whose anchors read
other entities' rows (graph neighborhoods, relations back to the entity table)
ALE and ICE move those too. Effect curves rebuild the split once per ALE edge
and grid value, which is large for big splits.

[Faithfulness checks](06-inference-and-serving.md#checking-that-an-explanation-is-faithful)
(`explain.Faithfulness`) score one anchor per instance and have no
nearest-hop-first ordering for graph neighborhoods. Units are
`EditGroup`s, lists of edits you supply; `event_units` gives one per event
row, and `edit_groups` converts resolved explanation units (visits, days). Removing a unit means applying its
edits; insertion starts from an anchor with every unit removed. The noise
column and canaries copy whole Parquet tables into memory and onto disk, and
only one table per call. Canaries need an integer or string primary key. Retraining on the copies, and deciding how much noise
attribution or seed disagreement is acceptable, are up to you. The report is
its own table (`REPORT_SCHEMA`), not an `Explanation` record.

[Interventions over a split](06-inference-and-serving.md#interventions-over-a-split)
(`Task.intervene`) read the changed tables whole from the `Dataset`, so a task
prepared on an existing index needs `dataset=`. The default `mode="view"`
rebuilds the split in Python, like `perturb` (about 2 ms per anchor on the
banking fraud contract), and has the same limits, whole-second clocks included; it also refuses relation keys,
window time columns and keyless tables, whose row IDs differ between engines.
Each batch reads its own anchors' windows as it is yielded, ignoring their
filters and event limits, which a permuted column may change; with length
bucketing or a token budget the whole split is built before the first batch.
DiskGraph has no native column override, so `mode="rewrite"` handles those by
writing the changed tables and ingesting a fresh index, at the cost of a full
ingest per intervention. `rule="cut"` keeps donors at or before every cutoff of
the split by cutting groups at those cutoffs; when cutoffs are dense, groups
shrink and little is permuted (`record["groups"]` and `rows_changed` show it), so
use `rule="earlier"`, which draws with replacement. `Permute` refuses a dated
table that the contract reads without a time filter (a uniform graph hop, a
relation key followed through the table, a candidate's own row), since no cut
keeps its donors in the past, and `rule="earlier"` on a table read by several
clocks. An entity row dated after one of its own anchors is not permuted. A
`DropTable` clears the relation keys that reach the table rather than removing
its rows.

## Engine support

`DiskGraphEngine` builds indexes from local Parquet files or opens a completed
[snapshot](04-engines-and-data.md#open-an-existing-snapshot)
without the original sources. It builds model output column by column. It
raises an error for the joins, filters, graph strategies and sampling features
it doesn't support; see
[DiskGraph](#diskgraph). Where both engines support a contract, DiskGraph's
batches can still differ from the in-memory engine's, and so from serving's, in
a few ways: the order of graph nodes within a layer, `std`, `var` and `mean`
values within floating-point rounding, and which tied neighbor a `recent`
fanout keeps, as described under [Time](#time).
`InMemoryEngine` runs the contract in Python over `InMemoryRows`, for trying
things out on tiny data.
