# Shared relational inputs

The bounded relational adapter declaration supplies keyed tables, foreign-key
roles, explicit event and observation clocks, and feature allowlists. Composite
keys remain join metadata. This is an experimental bounded data contract. The
[worked recipe](../../recipes/relational_inputs/README.md) runs sequence, graph
and hybrid variants from the same declaration.

A task chooses a root table and named history paths. A path is an ordered list
of relationship roles; each step must connect to the preceding table. Either FK
direction is allowed. Repeated events reached through several paths appear once,
identified by terminal table and primary key. Histories sort by event time then
canonical event identity, and retain the latest configured number of events.

## Time and ownership

Every timed row has an event clock and an observation clock. Untimed rows must
be explicitly immutable. A history may include a terminal event only when the
root, every intermediate row, every traversed link and that terminal row were
observable by prediction cutoff. Recent-neighbor selection happens after these
availability checks. Observation-window bounds are inclusive.

Versioned ownership declares two half-open intervals: effective ownership
`[valid_from, valid_until)` and knowledge `[known_from, known_until)`. Open ends
are explicit; both interval starts must be datetimes. Default historical ownership is evaluated at the terminal event's
time using only relationship versions known at prediction cutoff. Explicit
`prediction_time` ownership evaluates effective intervals at prediction cutoff.
Overlapping effective and knowledge intervals for the same child and role are
ambiguous and rejected, including duplicate version facts. A fixed projection
must preserve the observation time of every row and link along its paths.
Unsupported projection rules fail with the affected path before training.

## Anchors and labels

Anchors bind sample ID, root key and input cutoff. Recipes may generate one per
visible root and configured cutoff, generate them from a label table's prediction
timestamps, or replay an explicit anchor table. Repeated roots are independent
samples. An unavailable root is an error for explicit anchors. Task replay files
supply requests, not trusted labels: targets and availability come from the
declared label table. With no label table, replay-supplied label fields are
ignored. Direct pre-labeled `NativeInputs` anchors are a separate low-level contract.

The relational recipe runner binds checkpoint identity to the complete ordered
anchor table, including prediction rows. Checkpoint reuse requires that same
table. Custom prediction anchors are supported only in a new run, which fits
again; loading trained weights against a different prediction-anchor table is
not supported by this runner. Schema, ordered feature allowlists and encoder
identity are checked independently and remain required.

Tables with `role="labels"` are excluded from input projections, including in
pretraining without a task label configuration. Task-table binary labels are
**entity-level** labels at the anchor cutoff. They
are not event fraud labels or the existing truncated-history sequence label.
Their horizon, delay, observation time and split fitting cutoff are explicit;
labels unavailable at the fitting cutoff cannot train or score a task. Label
tables never enter input graphs or histories. All feature kinds reject prohibited
label-like names before fitting any tokenizer, including aliased source columns.

Graph fanout is per frontier node and directed relationship role at each hop.
Both FK directions expand from the table types actually reached. Equal event
times break by canonical primary-key identity ascending. Shared batching requires
identical cutoffs and windows, while disjoint batching preserves independent
sample components. Hybrid views retain complete anchor identities and ordering.

Backend parity tests must compare actual node/edge identities and ordered history
identities, including six hops with fanout ten, delayed availability, ties,
multiple paths and repeated roots. Native support is not implied by the data
contract. Kumo Engine is the recipe default; Python remains explicitly selectable.
Backend capability and workload performance are separate concerns.

## Binary batch compatibility

GraphSupervisedBatch, GraphHistoryBatch and SequenceSupervisedBatch now carry
an explicit `target_level` (`sequence` by default for existing callers, or
`entity` for task-table labels). Binary models reject a mismatched level before
encoder execution. History-only projection preserves it. Existing sequence
fraud rules are unchanged. `SequencePredictionBatch` carries guarded unlabeled
history and anchors; it supports inference without manufacturing zero labels.

The graph projection currently supports fixed FKs and numeric allowlists with
finite-value masks. It rejects versioned topology and categorical/text graph
encoding explicitly; point-in-time history traversal supports versioned ownership.
The canonical native runner indexes validated source tables and streams encoded
tensors from native tasks. It does not implement the whole reference contract.
Whole-second clocks, fixed ownership and backend-expressible observation rules
are required. The built-in provider uses native timestamp/key ordering for capped ties and
unions fixed history paths by root/physical event before truncation. Independent
history availability clocks, late-known projections, versioned ownership,
unrepresentable key/clock ranges and meaningful per-hop lookbacks still fail
before training rather than changing the contract. See the
[native capability and migration guide](../migration/native-loader-default.md#supported-boundaries).
Legacy object-based candidate adapters remain available to direct callers;
they are not the source-native recipe implementation.

Structural tables reached along history paths are observation-window exempt:
they retain their original creation/availability clocks even when created before
the activity window. Terminal activity tables are windowed. GraphTable.windowed
is explicit and defaults to the legacy windowed behavior. GraphBatch records
`window_exempt_types`; it still checks every node/link against the upper cutoff.
The default empty set preserves existing lower-bound rejection. This lets an
old but observable intermediate entity connect recent activity without changing
its timestamp or declaring a timed row immutable.

Root allowlists project into the existing profile-token input, using only roots
observable at each requested cutoff. Tokenizer fitting sees training profiles
only. Non-finite numeric profile values are missing; root keys/clocks never
become attributes. Intermediate context attributes remain graph features.
Canonical identity ordering is lexicographic on the typed JSON encoding,
including composite keys; it is not numeric sorting of raw integer keys.
History selection orders by event time and the complete typed event ID
(table identity plus the nested primary-key token), then keeps the final
`max_events` entries. Native source projections preserve that ordering within
and across terminal streams, independently of path declaration order.

Declared FK columns must exist on every child row. An explicit `None` denotes
an optional link; omitting the column is a schema error. A version log replaces
the whole role and must cover every child with a non-null fixed binding.

A root/cutoff pair cannot belong to conflicting split families within one source
view, whether requests come from labels, configured cutoffs or replay. Native
precomputed partitions may share a cutoff when their declared views differ.
View identity is bound to the filtering rules; aliases of the same rules do not
bypass overlap checks. Repeated instances within one family and roots at different
cutoffs remain supported.

Native inputs bind each split's view before execution. `split_views` selects
explicit mappings; otherwise a matching view name is used, then the fit view
for fitting splits, or the full source. Batch execution must match the stored
assignment. Exported replay anchors record the view and its identity from an
owned snapshot, and checkpoints bind the mapping and rules.

Graph window exemptions apply to the root identity and strict intermediate
tables reached by history paths. A history terminal remains windowed even if
another path also traverses its table; the root identity is always exempt from
the lower bound. Timed tables not reached by any history path are windowed.
Every row and link still obeys the upper availability cutoff.

Inference exports one label position per sample ID. Unknown labels are NaN and
`<split>_labels_valid` marks which entries are known; unknown never means zero.
Managed checkpoint and encoder manifests record ordered allowlists explicitly,
so same-width feature reordering cannot silently reuse incompatible weights.

Relational recipes reject nonempty `objective.auxiliary`: these stages apply
only their declared primary/binary objectives. Sequence/hybrid decoder widths
and head counts must be positive and produce an even integral head dimension;
configuration validation rejects incompatible dimensions before data preparation.


## File-backed adapters and native encoding

`TableSource` supplies the same keyed-table, relationship, clock and allowlist
metadata over local scalar Parquet files. Register its factory with the data
adapter's `table_source` hook. Native recipe runners call that hook instead of
loading an object corpus. A missing hook is an unsupported capability, not a
reason to fall back silently.

Source keys are normalized through a disk-backed identity registry, including
composite keys. All declared rows, keys, FK bindings and clocks are validated
before native feature fitting. Labels stay outside the model input schema.
Only whole-second UTC native clocks are currently accepted. A source declaration
can describe broader rules; the backend must reject rules it cannot express.

Scalar integer, Boolean and UTF-8 identities use bounded Arrow serialization;
composite and other supported scalar identities retain their exact typed rules.
FK references are resolved in bounded joins, not individual Python lookups.
The disk-backed metadata registry still supplies history ownership/clocks and
future-target membership. Its SQLite page-cache budget is 64 MiB, independent
of source cardinality; Arrow and native allocations are separate. Numeric
observations are cached only as consumers need them: the finite-training-amount
guard checks existing coverage once and then only newly cached source-code
ranges, while FutureSubgraph completes its declared statistic fields. The same eligible
history, availability and label rules apply.

Static tables can bind their original Parquet directly when their int64 keys
already equal dense row identities, all declared numeric values are finite or
NULL, and no clock or FK conversion is needed. Other tables still need bounded
normalization, including timed tables requiring canonical secondary ranks.
The pinned native relation contract does not support composite joins or
row-aligned metadata sidecars. Native row order is never substituted for
canonical tie-breaking before fanout.

### Prepared timed graph tables

An adapter can declare existing metadata columns on timed input tables:

```python
from tfm.contracts.table_source import GraphTableMetadata, TableSource

# tables, relationships and files are the adapter's usual source declaration.
source = TableSource(
    tables=tables,
    relationships=relationships,
    files=files,
    graph_metadata={
        "transactions": GraphTableMetadata("available_us", "recent_weight"),
        "daily_balances": GraphTableMetadata("available_us", "recent_weight"),
    },
)
```

`available_us` must be a non-null int64 UTC epoch-microsecond column matching
the declared availability clock. `recent_weight` must be non-null uint32 and
equal `2**32 - 1 - rank`, where rank is the zero-based ascending order of the
complete typed primary-key tokens (`tfm.data.relational.key_token`) across the
whole original table. This is an inverse rank, not a numeric-PK sort or an
arbitrary monotone score. All supplied values are checked before ingestion.
Metadata columns cannot overlap keys, relationships or clocks, cannot be model
features, and use ordinary names outside the reserved `__tfm_` namespace.

Graph-only native recipe stages can bind such files directly when scalar
int64 PKs already equal zero-based physical row identities, FK columns refer
to those same parent identities, event and availability clocks are equal
whole-second UTC timestamps, and numeric inputs are finite or NULL. Separate
clock column names are permitted after equality is validated. Event-label
bindings, incompatible keys, dates or non-finite inputs retain normalization.
Compiled forward and reverse relationship names must be unique across the whole
plan. Name collisions, including distinct FKs across tables, cause the affected
child tables to normalize with distinct FK columns. Names are rechecked after
each fallback because parent PK names can also change. Unresolvable collisions
after normalization are rejected explicitly before ingestion.
Malformed declared metadata is rejected rather than trusted or silently ignored.

The feature Parquet stays untouched. Graph validation receives the supplied
microsecond clock; native recent selection uses the supplied inverse rank
before fanout. Neither column becomes a model feature. Low-level `NativeInputs`
callers select `graph_only=True`; that plan rejects history/hybrid requests.
Sequence and hybrid plans keep normalization and their existing ownership,
deduplication and truncation projection. This capability does not remove key,
clock or relationship validation or the disk-backed metadata registry.
For verified dense int64 row keys, inverse typed-key ranks are computed in bounded
batches without a SQLite canonical-rank sort. This preserves the integer-token
order (for example, `10` precedes `1`); other keys keep the existing sort.
Keys and validated clocks are read in one bounded scan and inserted together
into the identity registry, without a later indexed update per timed row.
The metadata pass checks supplied ranks/clocks and records direct FK links.
Verified dense int64 parents also allow nullable integer FKs to use Arrow bounds
checks during ordinary normalization, including hybrid plans. Non-dense,
composite and differently typed references retain the existing SQL mapping.
Declared feature validation remains separate,
without decoding undeclared payloads. Snapshot checks and the original feature
Parquet are preserved. SQLite still serves anchors, amount eligibility, history
projection and future targets; this does not eliminate registry construction.

Native bindings escape literal filenames, including glob characters in parent
directories, so the indexed file is the one validated and fingerprinted.
Recipe checkpoint identity records `path_binding_policy: literal_parquet_v1`;
earlier recipe checkpoints without that policy are rejected on reuse.
Directly bound source files must remain unchanged throughout preparation and raw reference reads;
changed inode/size/timestamps fail before or after native index construction.
Normalized tables and label sources retain owned copies. Task/index bindings
and checkpoint fingerprints cover the selected physical schema. Use a new
managed run and fitted artifacts when upgrading an earlier normalized schema
to a direct binding.

Native feature encoders fit selected training anchors, not all source rows
before a date. Static root attributes and separately dated profile facts have
distinct inputs. Trained weights bind source-content hashes, ordered schema,
replay anchors, native contract and fitted-encoding fingerprints. Embedded
checkpoint metadata is authoritative; sidecars cannot authorize different
weights or encodings.

Continuous native iterators own shuffling by seed and epoch. Temporal stages
keep separate iterator tails so shared graphs never combine different cutoffs.
A CPU producer adapts delivered tensors into owned batches and prefetches up to eight CPU minibatches for grouped direct sequence training
(one for other paths), closing before source/index teardown even after an error or early stop.
Model batching does not reconstruct events or tokenize Python histories.
FutureSubgraph target vectors and optional Python reference-baseline features
are separate from this historical model-input path.

Prediction batches bind the anchors used to build histories through
`history_anchors`; these must exactly match requested sample identities,
cutoffs and observation starts before sealing.
