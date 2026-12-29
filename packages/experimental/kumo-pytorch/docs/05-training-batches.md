# 5. Training batches

This page turns a contract into training batches: labels, fitting on the
training split, layouts, previews, deterministic order and rank sharding.

For training, evaluation, and benchmarks on DiskGraph, start with
[the Parquet AnchorTable example](#training-on-the-diskgraph-engine). The
in-memory example uses a small `AnchorTable` to show the same split selection.

## A contract with a label

We'll use five users and their purchases. The label, which kumo-pytorch
computes for you, is how many purchases the user makes in the 7 days after the
prediction time.

```python
import kumo.pytorch as kp

DAY = 86_400
users = [{"user_id": u, "segment": ("loyal", "casual")[u % 2]} for u in range(1, 6)]
purchases = [
    {"purchase_id": 100 * u + d, "user_id": u, "at": d * DAY + 3600, "amount": float(u + d)}
    for u in range(1, 6)
    for d in range(0, 30, u)
]
schema = kp.DataSchema(
    tables=(
        kp.TableSpec(
            name="users",
            primary_key="user_id",
            columns={"user_id": kp.DType(name="int64"), "segment": kp.DType(name="string")},
            time_column=kp.NON_TEMPORAL,
        ),
        kp.TableSpec(
            name="purchases",
            primary_key="purchase_id",
            columns={
                "purchase_id": kp.DType(name="int64"),
                "user_id": kp.DType(name="int64"),
                "at": kp.DType(name="timestamp", unit="s", timezone="UTC"),
                "amount": kp.DType(name="float64"),
            },
            time_column="at",
        ),
    ),
    relations=(
        kp.RelationSpec(
            name="user_purchases",
            left_table="users",
            left_key="user_id",
            right_table="purchases",
            right_key="user_id",
        ),
    ),
)
history = kp.Rows(path=("user_purchases",), time=kp.TimeWindow(column="at", stop=0))
next_week = kp.Rows(
    path=("user_purchases",), time=kp.TimeWindow(column="at", start=0, stop=7 * DAY)
)
sample = kp.SampleSpec(
    entity=kp.EntitySpec(table="users", entity_type="user"),
    entity_values={"segment": kp.Field(column="segment")},
    events={
        "purchases": kp.EventSpec(
            rows=history, fields={"amount": kp.Field(column="amount")}, limit=4, order="descending"
        )
    },
    targets={"next_week": kp.Aggregate(source=next_week, operation="count")},
)
dataset = kp.Dataset(
    tables={"users": kp.InMemoryRows(rows=users), "purchases": kp.InMemoryRows(rows=purchases)}
)
requests = [
    kp.SampleRequest(
        sample_id=f"user-{u}-day-{day}",
        entity_id=u,
        as_of_time=day * DAY,
        split="train" if day < 20 else "valid",
    )
    for u in range(1, 6)
    for day in (10, 15, 20)
]


def anchor_table(requests: list[kp.SampleRequest]) -> kp.AnchorTable:
    return kp.AnchorTable(
        source=kp.InMemoryRows(
            [
                {
                    "sample_id": r.sample_id,
                    "user_id": r.entity_id,
                    "as_of": r.as_of_time,
                    "split": r.split,
                }
                for r in requests
            ]
        ),
        entity_id="user_id",
        as_of_time="as_of",
        sample_id="sample_id",
        split="split",
    )


anchors = anchor_table(requests)


def contract(layout: kp.SequenceLayout) -> kp.DataLoaderSpec:
    batch = kp.BatchSpec(
        inputs={
            "user": kp.Input(
                source=kp.EntitySource(),
                representation=kp.Fields(
                    fields=(kp.Encode(field="segment", encoding=kp.Vocabulary()),)
                ),
                layout=kp.Separate(),
            ),
            "recent": kp.Input(
                source=kp.EventSource(events=("purchases",)),
                representation=kp.Fields(fields=(kp.Encode(field="amount", encoding=kp.ZScore()),)),
                layout=layout,
            ),
        },
        targets={"active": kp.LabelTarget(source="next_week", encoding=kp.Raw())},
        batching=kp.Batching(max_samples=4),
    )
    return kp.DataLoaderSpec(schema=schema, sample=sample, batch=batch)
```

Generated labels live in `SampleSpec.targets` and must look strictly forward:
a target window starts at or after zero, and its start is excluded, so an event
at the prediction time is history, never label. `BatchSpec.targets` then
selects and encodes each label; declaring a label never puts it into an input.
Labels computed elsewhere are declared as `kp.ExternalTarget(dtype=...)` and
supplied per request or per anchor-table column.

## Fit on the training split

```python
# The in-memory engine is for trying things out on tiny data; use DiskGraph for real data.
plan = kp.prepare(contract=contract(kp.Padded()), dataset=dataset, engine=kp.InMemoryEngine())
task = plan.materialize(anchors=anchors, fit_split="train")
print("train/valid anchors:", task.count(split="train"), task.count(split="valid"))
batch = next(task.batches(split="train"))
print("active:", batch.targets["active"]["values"].tolist())
print("recent amounts:", tuple(batch.inputs["recent"]["amount"]["values"].shape))
```

<!-- test: output -->
```text
train/valid anchors: 10 5
active: [7, 7, 4, 3]
recent amounts: (4, 4)
```

`fit_split="train"` fits the segment vocabulary and the amount statistics on
training anchors only; every split is then served with that same frozen state.
A plan holds engine resources, so use it as a context manager (or call
`plan.close()`); keep it open while you use its tasks.

## Layouts

The same input can be stored padded (a rectangle plus a validity mask) or
packed (one flat buffer plus offsets). The sampled events are identical:

```python
padded = task.batches(split="valid")
# The in-memory engine is for trying things out on tiny data; use DiskGraph for real data.
with kp.prepare(
    contract=contract(kp.Packed()), dataset=dataset, engine=kp.InMemoryEngine()
) as packed_plan:
    packed_task = packed_plan.materialize(anchors=anchors, fit_split="train")
    packed = next(packed_task.batches(split="valid"))
first = next(padded)
print("padded:", first.inputs["recent"]["valid"].sum(dim=1).tolist())
print("packed offsets:", packed.inputs["recent"]["offsets"].tolist())
```

<!-- test: output -->
```text
padded: [4, 4, 4, 4]
packed offsets: [0, 4, 8, 12, 16]
```

Grouped token histories use `kp.Nested(fields=..., events=...)` to choose the
field and event axes independently. Packing keeps event and sample boundaries
as offsets. If you want one flat token stream instead, use
`history=kp.Flatten(...)`.

## Preview

`preview` shows what a few anchors produce, raw and encoded, without mutating
fitted state. It is the quickest way to check a contract against your data:

```python
result = kp.preview(task, requests[:2])
print(len(result.samples), "samples;", tuple(result.batch.inputs))
```

<!-- test: output -->
```text
2 samples; ('user', 'recent')
```

## Deterministic order, epochs and ranks

`task.batches` selects the task's materialized anchors with `split` and takes
`batch_size`, `shuffle`,
`seed`, `epoch`, `rank` and `world_size`. The same arguments give the same
batches for the same engine, split selection and index, so a run can be resumed or
reproduced. Native DiskGraph ordering can differ from the in-memory engine;
selected native split stages shuffle independently and batches do not mix stages.
See [native anchor loading](04-engines-and-data.md) for that execution contract.

For multi-process training, ranks receive disjoint anchors. A short rank
repeats one of its own anchors to keep step counts equal, and marks the copy in
`metadata["is_padding"]`; exclude marked rows from losses and metrics:

```python
for rank in range(2):
    ids, padding = [], []
    for b in task.batches(split="valid", rank=rank, world_size=2, shuffle=True, seed=7, epoch=0):
        ids += b.metadata["sample_ids"]
        padding += b.metadata["is_padding"].tolist()
    print(rank, len(ids), "anchors,", sum(padding), "padding")
```

<!-- test: output -->
```text
0 3 anchors, 0 padding
1 3 anchors, 1 padding
```

`kp.Batching` also offers token budgets (`max_tokens` with `length_input`),
length bucketing and `drop_last`. Token budgets count actual emitted
positions, padding included, and are refused with `world_size > 1`, where
ranks could otherwise take different numbers of steps.

For DiskGraph AnchorTable model batches, native length planning currently
requires a history `EventSource` length input (`collection="history"`) with a
Packed, Padded or Nested layout. DiskGraph already refuses `SampleSpec.current_events`
at `check`/`prepare` with `DG-CURRENT-EVENTS`, including when current and history
components have the same name; current events cannot reach this native planner.
Other sources, including `EntitySource`, are refused explicitly; this path does
not silently switch to Python per-anchor planning. Explicit request batches
and the reference engine retain their existing planner.

Planning uses only the designated length input's merge; other event inputs
still load normally. Constant-only components have their own fixed costs,
with text constants counted once when attaching the iterator. Variable text
components must match their precomputed stored-field recipe; incompatible
recipes are refused rather than estimated from unrelated table costs.

## Inputs, targets and devices

A `Batch` keeps `inputs`, `targets` and `metadata` apart. `metadata` carries
sample and entity IDs, prediction times, splits and fingerprints. Don't put
model features in `metadata`; your model should read only `inputs`. `batch.to(device)` moves every nested tensor.
`output_format="model"` lets the DiskGraph engine build tensors directly (and
refuses raw types a tensor can't hold before fetching); the default inspectable
format keeps such values as Arrow arrays.

```python
print(sorted(first.metadata))
print(first.to("cpu").inputs["user"]["segment"]["values"].device)
```

<!-- test: output -->
```text
['artifact_fingerprint', 'as_of_time', 'contract_fingerprint', 'entity_ids', 'is_padding', 'request_metadata', 'sample_ids', 'splits']
cpu
```

## Tracing inputs to source rows

To explain a prediction, you need the source row behind each input value.
Pass `provenance=True` to `Task.batches`, `Task.request_batches` or
`ServingAssembler.assemble`. The batch then carries a
`kp.Provenance` in `metadata["provenance"]`. Inputs and targets don't change,
and nothing extra is computed when the flag is off.

`provenance.events` has one Arrow table per event input, with a row for each
event an engine read for a sample. `row` is the same index as the input's
`source_event_indices` and `owner`, and `position` is the place in the sample's
history:

```python
traced = next(task.batches(split="train", provenance=True))
events = traced.metadata["provenance"].events["recent"]
print(events.column_names)
for row in events.slice(0, 3).select(["sample", "position", "table", "key", "time"]).to_pylist():
    print(row)
```

<!-- test: output -->
```text
['sample', 'row', 'position', 'component', 'table', 'key', 'time', 'excluded']
{'sample': 0, 'position': 0, 'table': 'purchases', 'key': 106, 'time': 522000}
{'sample': 0, 'position': 1, 'table': 'purchases', 'key': 107, 'time': 608400}
{'sample': 0, 'position': 2, 'table': 'purchases', 'key': 108, 'time': 694800}
```

`key` is the primary key, in the column's declared type. `time` is the event
time. A keyless table gets the engine's row ID instead of a key; that ID is
stable for one index on one engine. An event the input read but left out, under
`max_events` or `missing="skip_event"`, has `excluded=True` and no `row`.
DiskGraph applies some limits while reading, so it can list fewer excluded
events than the in-memory engine; never treat the excluded rows as a complete
list of older history.

For a token input, `provenance.tokens[name].field_slots` has the shape of
`value_ids`. Each value indexes `fields` (and the matching `columns`, its
source column for each event declaration), is `-1` for a token that encodes
no field, or is `TokenProvenance.ALL_FIELDS` (`-2`) for a `Composite` token,
which encodes every field together. With `source_event_indices`, that names
the row and columns of every token. A token budget (`max_tokens`) can drop some tokens of an included
event; `excluded` only covers events dropped as a whole.

For a graph input, `provenance.nodes[name][table]` has a row per node, in the
order of `inputs[name]["nodes"][table]`, with its `sample` and `key`. With
`topology="sampled"` it also records how sampling reached the node: its `hop`
(`0` for the seed) and the `path` of `relation`/`direction` steps from the
seed. These are discovery hops, not shortest-path distances. The `relations`
topology keeps no discovery order, so `hop` and `path` are null there.

`provenance.values` covers entity values. Each value an entity input reads,
and each value a derived one depends on, gets a table with one row per sample.
The row describes the query that defines the value: `kind` (`field`,
`aggregate`, `compare`, `derived` or `constant`), the `table` and relation
`path` followed from the entity `key`, the `column` and `operation`, any
`filters` (including an active-interval test), whether traversal counts each
row once (`distinct`) or every visit, the `group_by` keys and, in `groups`,
each `GroupBy` with its keys and named reductions, and the absolute time
window on `window_column`, from `start` (exclusive) to `stop` (inclusive).
A window reaching past the int64 timestamp range is reported as the int64
window that selects the same rows. A `derived` value lists the values it is
computed from in `inputs`, and a `constant` carries its `value` in its
declared type.
Rows declared without a window get the table's clock up to the sample time, as
row selection does; a field with a clock reads rows up to the sample time.
For example, counting the source rows in that window that pass the filters
reproduces a `count`.

`task.source_rows(batch, sample=...)` reads back the stored rows that
provenance names for one sample, as an Arrow table per source table:

```python
rows = task.source_rows(traced, sample=0)
print(rows["purchases"].select(["purchase_id", "amount"]).to_pylist()[:2])
```

<!-- test: output -->
```text
[{'purchase_id': 106, 'amount': 7.0}, {'purchase_id': 107, 'amount': 8.0}]
```

Provenance holds source keys, so it carries the same access controls as your
source data.

## Self-supervised targets

Some targets are derived from an input rather than from future rows:

- `kp.MaskedValuesTarget(input=...)` hides selected values of one input behind
  a reserved mask ID and asks the model to recover them (masked pre-training).
- `kp.NextTokenTarget(input=...)` shifts an already-encoded flattened stream by
  one (causal pre-training).
- `kp.AlignedEventTarget(input=..., fields=...)` predicts withheld fields of the
  events an input keeps.
- `kp.MatchingGroupTarget(input=..., fields=...)` groups samples by raw values,
  for contrastive objectives.

[Model input shapes](07-model-input-shapes.md) shows each in a complete
batch, and the [fraud fine-tune example](../examples/pragma-fraud/)
trains with a masked-value target.

## Reusing fitted state

A second task can reuse fitted state instead of fitting again, for example to
score new anchors with the training vocabulary, or to fine-tune on a new label:

```python
scoring = plan.materialize(anchors=anchor_table(requests[:3]), fitted=task.fitted_state)
fine_tune = plan.materialize(anchors=anchors, fitted=task.fitted_state.inputs, fit_split="train")
print(scoring.fitted_state == task.fitted_state)
plan.close()
```

<!-- test: output -->
```text
True
```

The complete state requires the same contract; the input half,
`fitted_state.inputs`, works for any contract with the same inputs and lets its
targets fit.
[Inference and serving](06-inference-and-serving.md) saves this state with the
contract as an artifact.

## Training on the DiskGraph engine

The examples above run on the in-memory engine so they can print small results.
A real training job reads Parquet files through the DiskGraph engine, and the
contract doesn't change. Here we write the same users, purchases and anchors to
Parquet files, and fit on the training split as before. On the DiskGraph engine,
the anchors are a Parquet `AnchorTable` too.

<!-- test: diskgraph -->
```python
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

data = Path(tempfile.mkdtemp())
stamp = pa.timestamp("s", tz="UTC")
pq.write_table(pa.Table.from_pylist(users), data / "users.parquet")
pq.write_table(
    pa.Table.from_pylist(
        purchases,
        schema=pa.schema(
            [
                ("purchase_id", pa.int64()),
                ("user_id", pa.int64()),
                ("at", stamp),
                ("amount", pa.float64()),
            ]
        ),
    ),
    data / "purchases.parquet",
)
pq.write_table(
    pa.Table.from_pylist(
        [
            {
                "sample_id": a.sample_id,
                "user_id": a.entity_id,
                "as_of": datetime.fromtimestamp(a.as_of_time, UTC),
                "split": a.split,
            }
            for a in requests
        ],
        schema=pa.schema(
            [
                ("sample_id", pa.string()),
                ("user_id", pa.int64()),
                ("as_of", stamp),
                ("split", pa.string()),
            ]
        ),
    ),
    data / "anchors.parquet",
)

parquet = kp.Dataset(
    tables={
        "users": kp.Parquet(path=str(data / "users.parquet")),
        "purchases": kp.Parquet(path=str(data / "purchases.parquet")),
    }
)
anchor_table = kp.AnchorTable(
    source=kp.Parquet(path=str(data / "anchors.parquet")),
    entity_id="user_id",
    as_of_time="as_of",
    sample_id="sample_id",
    split="split",
)
import kumo.settings

kumo.settings.configure(scratch_dir=data / "scratch")
engine = kp.DiskGraphEngine()
with (
    kp.prepare(contract=contract(kp.Padded()), dataset=parquet, engine=engine) as disk_plan,
    disk_plan.materialize(anchors=anchor_table, fit_split="train") as disk_task,
):
    print("train/valid anchors:", disk_task.count(split="train"), disk_task.count(split="valid"))
    batch = next(disk_task.batches(split="train", output_format="model"))
    print("active:", batch.targets["active"]["values"].tolist())
```

<!-- test: output -->
```text
train/valid anchors: 10 5
active: [7, 7, 4, 3]
```

These are the same anchors and labels as in the first example on this page.
`output_format="model"` lets the DiskGraph engine assemble each batch's tensors
column by column, without Python records. In a multi-process job, each process passes its own `rank` and
`world_size` to `batches`, as shown in [deterministic order, epochs and
ranks](#deterministic-order-epochs-and-ranks). See [the DiskGraph
engine](04-engines-and-data.md#the-diskgraph-engine) for how the index is built
and reused.

Next: [inference and serving](06-inference-and-serving.md).

## Arrow graphs for foundation-model payloads

For consumers that build their own model representation, a materialized
DiskGraph task can expose sampled graph columns without first encoding them
into tensor/mask dictionaries:

Reuse the schema, Parquet dataset and anchor table above with a graph-only
contract. Select the training split because the anchor table contains both
training and validation rows.

<!-- test: diskgraph -->
```python
graph_contract = kp.DataLoaderSpec(
    schema=schema,
    sample=kp.SampleSpec(
        entity=kp.EntitySpec(table="users"),
        neighborhoods={
            "history": kp.NeighborhoodSpec(
                layers=(
                    kp.GraphLayer(
                        samples=(kp.GraphSample("user_purchases", 4, strategy="recent"),)
                    ),
                )
            )
        },
    ),
    batch=kp.BatchSpec(
        inputs={
            "graph": kp.Input(
                source=kp.NeighborhoodSource("history"),
                representation=kp.Graph(
                    node_fields={
                        "users": kp.Fields((kp.Encode("segment", kp.Raw()),)),
                        "purchases": kp.Fields((kp.Encode("amount", kp.Raw()),)),
                    }
                ),
                layout=None,
            )
        },
        batching=kp.Batching(max_samples=1024),
    ),
)
with (
    kp.prepare(graph_contract, parquet, engine) as graph_plan,
    graph_plan.materialize(anchors=anchor_table, fit_split="train") as graph_task,
):
    for batch in graph_task.batches(split="train", output_format="columnar"):
        graph = batch.inputs["graph"]  # kp.ColumnarGraph
        roots = graph.nodes[graph.root_type]
        root_ids = roots.ids.slice(0, batch.batch_size)
        for table_name, nodes in graph.nodes.items():
            features = nodes.features  # pyarrow.Table; NULLs stay in validity bitmaps
            example_positions = nodes.owners  # indexes into batch.metadata["sample_ids"]
        for relation_name, edges in graph.edges.items():
            selected_pairs = edges.index  # Arrow columns: source, destination
    print("training roots:", root_ids.to_pylist())
```

<!-- test: output -->
```text
training roots: [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
```

Node rows are occurrences within an example: repeated anchors and different
cutoffs do not share graph occurrences. The root table starts with one root
per batch example, in batch order. Edge endpoints index the node tables in
**declared left-to-right orientation**, including reverse traversal and
self-relations. They contain only sampled links. The same selected pair can
appear in multiple chunks. Consumers can normalize these pairs while building
their payload, or pass `deduplicate_edges=True` to `batches` for unique pairs
per relation in first-occurrence order. This opt-in step materializes edge
arrays and adds deduplication work; the default `False` retains native chunks.
Deduplication preserves separate examples, including repeated entity IDs.
Chunks do not identify traversal direction or discovery radius.

Feature columns contain exactly the requested Raw fields, in declaration order
and declared types. Primary-key identity is available separately in `ids`.
Native buffers are shared where compatible; restoring declared types may
allocate. All buffers remain valid after iteration and task closure, and
`Batch.to(...)` keeps them as CPU Arrow values.

The default relations format supports one graph-only input, explicit Raw encodings,
fixed sample counts, and selections across split stages. It refuses
request-backed tasks, non-DiskGraph engines, other sample values, targets,
entity filters, and availability checks before iteration. Shuffle, rank sharding,
padding, drop-last, and iterator resume use the native stage-local behavior below.
Existing sampling limits, including timeless destinations, still apply.

## Sampled graphs and logical relationships

`Graph(node_fields=..., topology="relations")` retains the existing output:
selected relationships in each declared relation's left-to-right orientation.
Model and inspectable output deduplicate pairs; columnar output keeps repeats
unless `deduplicate_edges=True`. Sampling direction and hop provenance are not
part of that graph.

Use `Graph(node_fields=..., topology="sampled")` for a GNN consuming sampled
message-passing topology. The current implementation supports DiskGraph
AnchorTables with fixed-size batching. Topology describes the output layout;
native iteration is the currently supported delivery path, rather than an
intrinsic requirement of sampled graphs. During native iteration, refit may
select several splits; each stage shuffles and batches
independently, without joining partial tails across splits. Drop-last applies
per stage in either topology on this native path, including dropping a whole split smaller than
one batch. Use `drop_last=False` to retain partial tails.
Ranks pad from their own selected anchors when possible; a rank owning no
anchors in any selected stage may borrow only explicitly marked padding.
Model and inspectable output validate explicit `EntitySpec.available_from`
using the same strict-before-cutoff check as the request path. Columnar output
continues to refuse availability declarations before iteration.
Each input keeps its neighborhood's native node order, directed edge
occurrences and edge order. It does not deduplicate, symmetrize, reorder by
shortest-path distance or rebuild a graph in Python. Multiple neighborhoods
share the native anchor scheduler but retain their own topology and counts.

Model/inspectable graph dictionaries retain `nodes` and `edges`. Sampled
`edges` keeps string keys: relations topology uses logical relation names,
while sampled topology uses unique native physical relation names. Sampled edge
values also expose `relation` (the declared logical name), `direction`
(`forward` or `reverse`), `source_type` and `destination_type`. Custom models
can use logical names and direction without parsing internal keys. A Kumo GNN
adapter constructs `(edge["source_type"], key, edge["destination_type"])`
per edge type, passing edge tensors through unchanged. The graph also exposes
`num_sampled_nodes` (per table, including seed count then successive hops) and
`num_sampled_edges` (using the same physical string keys, per sampling hop). These counts
refer to the returned native ordering and are lists, compatible with the
count-padding operations in Kumo's HeteroGNN. Nodes retain IDs, example ownership and
the declared field encodings. Each node occurrence belongs to one anchor;
shared global nodes are not merged across anchors. Edges are in native traversal orientation; a
consumer using PyG's incoming-message convention may transpose endpoints and
rename the corresponding reverse relation without recomputing topology.

Columnar sampled graphs expose the same counts as tuples on `ColumnarGraph`,
preserving Arrow edge buffers. `deduplicate_edges=True` is refused in sampled topology:
coalescing would invalidate its hop accounting. Requests built in Python,
length-aware graph batching and the in-memory engine do not implement this
topology; they refuse it instead of silently reconstructing it. Existing
relation graphs and saved default contracts keep their behavior and identity.
The row-based `ServingAssembler.assemble` also does not implement sampled
topology. Relations-inspectable contracts that still use Python fallback
(for example, those with targets) retain their existing batching behavior;
the stage-local scheduling guarantees above apply to native iteration.

Sampling hops are not shortest-path distances in the final relationship graph.
For example, traversing `A -> B -> C -> D -> A` discovers D on hop three.
Symmetrizing that cycle and recomputing BFS would place D one hop from A,
changing which messages a layer receives. Sampled output retains the original
discovery counts; it does not promise equivalence to that reconstructed graph.
