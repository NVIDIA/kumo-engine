# 6. Inference and serving

A model only works if the batches it scores look like the batches it was
trained on: the same vocabulary IDs, the same normalization, the same history
cut at the same point in time. If your scoring job or your online service builds
its inputs a little differently, the model still returns numbers, and they are
wrong.

This page walks one small example from training to batch scoring to online
serving, and shows how to keep the inputs identical at every step.

kumo-pytorch gives you three things for this:

- An artifact, a directory that saves the contract and the fitted processing
  state (vocabularies, normalization), so another process builds the same
  inputs. You supply the anchors and source rows, and you save model weights
  separately with `kp.save_weights`.
- An inference mode that builds the same inputs without computing labels.
- A serving assembler that tells you which rows to fetch for a request, and
  turns the rows you pass in, together with your requests, into the same
  batches. It doesn't look up any rows itself.

The model, the training loop, where you store checkpoints, fetching the rows
each online request needs from your own data store, and how you deploy the
service stay with you.

```text
TRAINING JOB                  SAVED TO DISK              BATCH SCORING JOB
fit on training data ───────► run-001/artifact/ ──┬────► load artifact + weights
train your model              run-001/model.pt    │      score many users at once
                                                  │
                                                  │      ONLINE SERVICE
                                                  └────► load artifact + weights, once
                                                         per call: YOUR lookup fetches
                                                         the rows; assemble(rows,
                                                         requests); score
```

Every code block on this page runs in order. The blocks marked "in a fresh
process" start a new Python process, as a scoring job or a service would.

## The running example

The example has two tables, `users` and their `purchases`. For each user at a
point in time, the model sees three things:

- the user's **segment** (`loyal`, `casual` or `dormant`);
- **purchases so far**: how many purchases the user has made up to that time;
- the **last 8 purchases**, each with its amount and category.

The label is **how many purchases the user makes in the next 7 days**. The
model predicts whether that count is above zero.

Each sample starts from an **anchor**: a `SampleRequest` with a sample ID, the
user's ID, and the prediction time (`as_of_time`), which this page calls the
**cutoff**. Everything the model sees is read from rows at or before the
cutoff; the label is read from rows after it.
The example trains on anchors at day 20 and scores anchors at day 34.

The training job, the scoring job and the service all import the same module.
Save it as `shop.py`: the synthetic data, the contract (a `DataLoaderSpec`, see
[Contracts](02-contracts.md)), a small PyTorch model sized from the fitted
state, and the row lookup the service uses.

<!-- test: file shop.py -->
```python
import random
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

import kumo.pytorch as kp

DAY = 86_400
TRAIN_AT, SCORE_AT = 20 * DAY, 34 * DAY
SEGMENTS = ("loyal", "casual", "dormant")
RATES = {"loyal": 0.8, "casual": 0.25, "dormant": 0.03}
CATEGORIES = ("books", "games", "music")
Tables = dict[str, list[dict[str, Any]]]


def tables() -> Tables:
    """Synthetic users whose segment sets how often they buy: the planted signal."""
    rng = random.Random(0)
    users, purchases = [], []
    for user_id in range(1, 61):
        segment = SEGMENTS[user_id % 3]
        users.append({"user_id": user_id, "segment": segment})
        for day in range(40):
            if rng.random() < RATES[segment] / 3:
                purchases.append(
                    {
                        "purchase_id": len(purchases) + 1,
                        "user_id": user_id,
                        "at": day * DAY + rng.randrange(DAY),
                        "amount": round(rng.uniform(2.0, 60.0), 2),
                        "category": rng.choice(CATEGORIES),
                    }
                )
    return {"users": users, "purchases": purchases}


def contract() -> kp.DataLoaderSpec:
    users = {"user_id": kp.DType("int64"), "segment": kp.DType("string")}
    purchases = {
        "purchase_id": kp.DType("int64"),
        "user_id": kp.DType("int64"),
        "at": kp.DType("timestamp", unit="s", timezone="UTC"),
        "amount": kp.DType("float64"),
        "category": kp.DType("string"),
    }
    schema = kp.DataSchema(
        tables=(
            kp.TableSpec("users", "user_id", users, time_column=kp.NON_TEMPORAL),
            kp.TableSpec("purchases", "purchase_id", purchases, time_column="at"),
        ),
        relations=(kp.RelationSpec("user_purchases", "users", "user_id", "purchases", "user_id"),),
    )
    history = kp.Rows(("user_purchases",), kp.TimeWindow("at", stop=0))  # up to the cutoff
    next_week = kp.Rows(("user_purchases",), kp.TimeWindow("at", start=0, stop=7 * DAY))
    sample = kp.SampleSpec(
        entity=kp.EntitySpec("users", entity_type="user"),
        entity_values={
            "segment": kp.Field(column="segment"),
            "purchases_so_far": kp.Aggregate(history, "count", dtype=kp.DType("int64")),
        },
        events={
            "purchases": kp.EventSpec(
                history,
                fields={
                    "amount": kp.Field(column="amount"),
                    "category": kp.Field(column="category"),
                },
                limit=8,
                order="descending",
            )
        },
        # Read from rows after the cutoff: computed in training, never in inference.
        targets={"purchases_next_week": kp.Aggregate(next_week, "count", dtype=kp.DType("int64"))},
    )
    batch = kp.BatchSpec(
        inputs={
            "user": kp.Input(
                kp.EntitySource(),
                kp.Fields(
                    (
                        kp.Encode("segment", kp.Vocabulary()),
                        kp.Encode("purchases_so_far", kp.ZScore()),
                    ),
                    row=kp.Columns(),
                ),
                kp.Separate(),
            ),
            "recent": kp.Input(
                kp.EventSource(("purchases",)),
                kp.Fields(
                    (kp.Encode("amount", kp.ZScore()), kp.Encode("category", kp.Vocabulary())),
                    row=kp.Columns(),
                ),
                kp.Padded(),
            ),
        },
        targets={"active": kp.LabelTarget("purchases_next_week", kp.Raw())},
        batching=kp.Batching(max_samples=16),
    )
    return kp.DataLoaderSpec(schema, sample, batch)


class ActivityModel(nn.Module):
    """A user model over the batch as the package emits it, sized from the fitted state."""

    def __init__(self, output_schema: Mapping[str, Any]) -> None:
        super().__init__()
        user = output_schema["inputs"]["user"]
        recent = output_schema["inputs"]["recent"]
        self.segment = nn.Embedding(user["segment"]["vocabulary_size"], 8)
        self.category = nn.Embedding(recent["category"]["vocabulary_size"], 8)
        self.head = nn.Sequential(nn.Linear(8 + 1 + 8 + 1, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, batch: kp.Batch) -> torch.Tensor:
        user, recent = batch.inputs["user"], batch.inputs["recent"]
        valid = recent["valid"].unsqueeze(-1).float()
        events = torch.cat(
            (
                self.category(recent["category"]["values"]),
                recent["amount"]["values"].unsqueeze(-1),
            ),
            dim=-1,
        )
        pooled = (events * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        features = torch.cat(
            (
                self.segment(user["segment"]["values"]),
                user["purchases_so_far"]["values"].unsqueeze(-1),
                pooled,
            ),
            dim=-1,
        )
        return self.head(features).squeeze(-1)


def anchors(at: int, *, split: str | None) -> list[kp.SampleRequest]:
    return [
        kp.SampleRequest(f"user-{user_id}-at-{at // DAY}", user_id, at, split=split)
        for user_id in range(1, 61)
    ]


def dataset(rows: Tables) -> kp.Dataset:
    return kp.Dataset({name: kp.InMemoryRows(values) for name, values in rows.items()})


def rows_for(user_id: int, as_of: int) -> Tables:
    """The caller's lookup of what `rows_spec` lists: the user and purchases up to `as_of`."""
    rows = tables()
    return {
        "users": [row for row in rows["users"] if row["user_id"] == user_id],
        "purchases": [
            row for row in rows["purchases"] if row["user_id"] == user_id and row["at"] <= as_of
        ],
    }
```

`user` and `recent` are the input names you will see in every batch. `active`
is the label.

## Train and save

```python
from pathlib import Path

import torch
from torch import nn

import kumo.pytorch as kp
from shop import TRAIN_AT, ActivityModel, anchors, contract, dataset, tables

workdir = Path("run-001")
torch.manual_seed(0)
training = anchors(TRAIN_AT, split="train")
# The in-memory engine is for trying things out on tiny data; use DiskGraph for real data.
with kp.prepare(contract(), dataset(tables()), kp.InMemoryEngine()) as plan:
    with plan.materialize(training, fit_split="train") as task:
        model = ActivityModel(task.output_schema)  # embedding sizes come from here
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        for epoch in range(30):
            for batch in task.request_batches(training, epoch=epoch, shuffle=True):
                labels = (batch.targets["active"]["values"] > 0).float()
                loss = nn.functional.binary_cross_entropy_with_logits(model(batch), labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        task.to_artifact().save(workdir / "artifact")
        kp.save_weights(workdir / "model.pt", model.state_dict(), task.fitted_state)
```

`fit_split="train"` tells the package which anchors it may learn from. What it
learns is the **fitted state**: everything computed from training data that
shapes the inputs. Here that is the segment and category vocabularies (which
string gets which integer ID) and the mean and scale used to normalize the
purchase count and the amount.

The **artifact** is the contract plus its fitted state and its identity, saved
together in one directory:

| File | Content |
| --- | --- |
| `contract.json` | The contract the task was materialized from. |
| `fitted-state.json` | The fitted values, readable, and where they were fitted (the `fit` record). |
| `task.json` | The task's fingerprints and output schema. |
| `manifest.json` | Summaries, fingerprints, and the SHA-256 digest of every file. |
| `background.json` | Optional: a background sample of training anchors ([Baselines](#baselines-for-explanations)). |

`task.to_artifact()` builds it in memory; `Artifact.save` writes it. The files
belong together: don't edit them, and don't mix files from different saves.

Save the weights with `save_weights`, not a bare `torch.save`. Embedding rows are
indexed by the vocabulary IDs in the fitted state: row 4 of the segment
embedding means `loyal` only under this fit. `save_weights` records which
fitted state the weights belong to, so they can't be loaded against another.

## Load in a fresh process

Load the artifact in your scoring job or service. Nothing is refitted and no
data is read: you get back exactly the preprocessing the model was trained with.

<!-- test: fresh-process -->
```python
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import torch

import kumo.pytorch as kp
from shop import SCORE_AT, ActivityModel, anchors, dataset, tables

workdir = Path("run-001")
artifact = kp.Artifact.load(workdir / "artifact")
model = ActivityModel(artifact.output_schema)
model.load_state_dict(kp.load_weights(workdir / "model.pt", artifact.fitted_state))
model.eval()
print(artifact.output_schema["inputs"]["user"]["segment"]["vocabulary_size"])
```

<!-- test: output -->
```text
5
```

What you get back:

- `artifact.contract`: the training contract. Use it for everything that
  follows.
- `artifact.fitted_state`: the fitted state, ready to pass as `fitted=`.
- `artifact.output_schema`: sizes and encodings of every output, to build the
  model with. The segment vocabulary has 5 IDs: three segments plus the IDs
  reserved for a missing and an unknown value.

`Artifact.load` refuses the directory, and names the file, when a file is
missing, was changed after it was saved or comes from a different save, or when
the files don't agree with each other:

```text
ValueError: run-001/artifact/fitted-state.json does not match the digest manifest.json records for it; the artifact's files were not written together
```

The digests catch files that were not written together or were edited
separately; they are not a signature against deliberate tampering. The full
list of checks is under [`Artifact.load`](api/artifacts-and-serving.md#artifactload).
`load_weights` likewise refuses weights saved for a different contract or a
different fitted state.

Contracts, fitted state and artifacts can be pickled, so you can pass them to
DataLoader workers or other processes, `spawn` included, instead of reloading
the artifact in each.

## Batch scoring

Score a set of anchors in one job. Prepare the artifact's contract over your
scoring data, and materialize with the artifact's fitted state and
`inference=True`:

```python
def leaves(prefix: str, value: Any) -> Iterator[tuple[str, Any]]:
    if isinstance(value, Mapping):
        for key, inner in value.items():
            yield from leaves(f"{prefix}.{key}", inner)
    else:
        yield prefix, value


predictions = {}
# The in-memory engine is for trying things out on tiny data; use DiskGraph for real data.
with kp.prepare(artifact.contract, dataset(tables()), kp.InMemoryEngine()) as plan:
    scoring = anchors(SCORE_AT, split=None)
    with plan.materialize(scoring, fitted=artifact.fitted_state, inference=True) as task:
        with torch.no_grad():
            for batch in task.request_batches(scoring):
                if not predictions:
                    for path, tensor in leaves("inputs", batch.inputs):
                        print(f"{path:<34} {tuple(tensor.shape)} {tensor.dtype}")
                    print("targets", batch.targets)
                    print("sample_ids[:3]", batch.metadata["sample_ids"][:3])
                scores = torch.sigmoid(model(batch)).tolist()
                predictions.update(zip(batch.metadata["sample_ids"], scores, strict=True))
(workdir / "predictions.json").write_text(json.dumps(predictions))
```

The first batch:

<!-- test: output -->
```text
inputs.recent.amount.values        (16, 8) torch.float32
inputs.recent.amount.valid         (16, 8) torch.bool
inputs.recent.category.values      (16, 8) torch.int64
inputs.recent.category.valid       (16, 8) torch.bool
inputs.recent.valid                (16, 8) torch.bool
inputs.user.segment.values         (16,) torch.int64
inputs.user.segment.valid          (16,) torch.bool
inputs.user.purchases_so_far.values (16,) torch.float32
inputs.user.purchases_so_far.valid (16,) torch.bool
targets {}
sample_ids[:3] ('user-1-at-34', 'user-2-at-34', 'user-3-at-34')
```

The inputs have the same names, shapes and encodings as in training. `targets`
is empty. Each row of the batch is identified by `metadata["sample_ids"]`, so
key your predictions by sample ID, as the loop does. The metadata also carries
`entity_ids`, `as_of_time`, `splits`, `is_padding` and the contract and artifact
fingerprints.

### Batch scoring on the DiskGraph engine

The example above scores on the in-memory engine to keep it small. A real
scoring job reads Parquet files through the DiskGraph engine, and its anchors
are a Parquet `AnchorTable`. The artifact, the weights and the model stay the same.
Here we write the example's tables and scoring anchors to Parquet and score
them:

<!-- test: diskgraph -->
```python
from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq

data = Path("shop-data")
data.mkdir(exist_ok=True)
rows = tables()
pq.write_table(pa.Table.from_pylist(rows["users"]), data / "users.parquet")
purchase_schema = pa.schema(
    [
        ("purchase_id", pa.int64()),
        ("user_id", pa.int64()),
        ("at", pa.timestamp("s", tz="UTC")),
        ("amount", pa.float64()),
        ("category", pa.string()),
    ]
)
purchases = pa.Table.from_pylist(rows["purchases"], schema=purchase_schema)
pq.write_table(purchases, data / "purchases.parquet")
score_time = datetime.fromtimestamp(SCORE_AT, UTC)
scoring_rows = [
    {"sample_id": a.sample_id, "user_id": a.entity_id, "as_of": score_time}
    for a in anchors(SCORE_AT, split=None)
]
pq.write_table(pa.Table.from_pylist(scoring_rows), data / "scoring-anchors.parquet")

parquet = kp.Dataset(
    {name: kp.Parquet(path=str(data / f"{name}.parquet")) for name in ("users", "purchases")}
)
scoring_table = kp.AnchorTable(
    source=kp.Parquet(path=str(data / "scoring-anchors.parquet")),
    entity_id="user_id",
    as_of_time="as_of",
    sample_id="sample_id",
)
import kumo.settings

kumo.settings.configure(scratch_dir=data / "scratch")
engine = kp.DiskGraphEngine()
disk_predictions = {}
with kp.prepare(artifact.contract, parquet, engine) as plan:
    with plan.materialize(scoring_table, fitted=artifact.fitted_state, inference=True) as task:
        with torch.no_grad():
            for batch in task.batches(output_format="model"):
                scores = torch.sigmoid(model(batch)).tolist()
                disk_predictions.update(zip(batch.metadata["sample_ids"], scores, strict=True))
print(len(disk_predictions), "anchors scored")
print(f"user-3-at-34 scores {disk_predictions['user-3-at-34']:.3f}")
```

<!-- test: output -->
```text
60 anchors scored
user-3-at-34 scores 0.647
```

The first `prepare` builds the index under the configured scratch root's
`indexes/<index_build_id>/`. Reuse the same engine for later preparations in
this process. For a scheduled scoring job, reopen a core snapshot through
`DiskGraphEngine.from_snapshot(snapshot)` and omit the Dataset from `prepare`.
This validates an existing completed base without rebuilding it or reading its
original source tables. It replaces the removed `ingest="never"` guard, which
refused a missing base. Constructing a fresh dataset engine in each scoring job
instead triggers a new ingest. See [opening an existing snapshot](04-engines-and-data.md#open-an-existing-snapshot)
for the scoring workflow that requires an existing base.

### What inference mode changes

Inference mode builds the model's inputs and nothing else. Labels are not
computed, so the rows only a label would read are never read. In the example,
the data runs to day 40. A training task anchored at day 34 would read the
purchases of the following 7 days to compute its label; the inference task
never reads them. You can score anchors whose future hasn't happened yet, and
rows dated after the cutoff can affect a graph score only through explicit
uniform sampling or DiskGraph's choice among equally recent neighbors (see [scoring
offline on the DiskGraph engine](#scoring-offline-on-the-diskgraph-engine)). Anchors need no labels;
labels an anchor table supplies are ignored.

| Target in the contract | In inference mode |
| --- | --- |
| `LabelTarget`, `StructuredTarget`, `CandidateTarget` | Not computed and not emitted. The rows they read are never read. |
| `ExternalTarget` (labels you supply) | Not emitted. |
| `MaskedValuesTarget` | Masking is off. The model sees the real values. |
| `NextTokenTarget` | Not emitted. The sequence runs to the cutoff with no final token held back, so the model predicts the token after the last one. |
| `MatchingGroupTarget`, `AlignedEventTarget` | Not emitted. Fields an aligned target hides from the inputs stay hidden. |

Every anchor is scored. The last batch can be short (the example's 60 anchors
give batches of 16, 16, 16 and 12), even if the contract trains with
`drop_last`. Pass `drop_last=True` to `task.batches` only if you really want to
skip the remainder.

Inference never fits: it requires `fitted=` and refuses `fit_split`. `fitted`
is either the complete state, for the same contract, or its input half,
`fitted_state.inputs`, for a contract with the same inputs and any targets (see
[Passing only the input half](#passing-only-the-input-half-of-the-fitted-state)).

### Scoring when the DiskGraph engine can't build the label

`prepare` checks the whole contract against the engine, labels included,
because the plan may train. A label can need more than its inputs: for example a
filter on the label rows, or a sum over a decimal column. The DiskGraph engine
refuses such a label even though inference would never compute it. To score only, say so
when you prepare:

<!-- test: diskgraph -->
```python
with kp.prepare(artifact.contract, parquet, engine, inference=True) as plan:
    with plan.materialize(scoring_table, fitted=artifact.fitted_state) as task:
        print(task.count(), "anchors to score")
```

<!-- test: output -->
```text
60 anchors to score
```

`check(..., inference=True)` and `prepare(..., inference=True)` ask the engine
only about what inference runs: the inputs. The contract must still be well
formed. The plan keeps the training contract and its fingerprints, so the
artifact's fitted state and the weights still apply. Its tasks are inference
tasks: `materialize` defaults to `inference=True` and refuses `inference=False`.
To train, prepare without it.

## Online serving

In online serving, you fetch the rows. `assemble` reads only the rows you pass
it; it doesn't query DiskGraph, a database or any other data store.

| You do | This package does |
| --- | --- |
| Fetch, look up or sample the rows your requests need, from your own data store | Tells you which rows to fetch: `server.rows_spec`, a `ServingRowsSpec` |
| Pass those rows and your requests to `server.assemble(rows, requests)` | Checks the rows and turns them, with the requests, into batches, using the artifact's fitted state |
| Keep the rows you fetch fresh and complete | Reads nothing but the rows you pass, and refits nothing |
| Run the model, route requests, cache and deploy | Nothing |

Build a `ServingAssembler` once, when the service starts. It checks the
contract and the fitted state and derives `rows_spec`; none of that depends on
rows, so none of it repeats per call. In a fresh process:

<!-- test: fresh-process -->
```python
import json
import math
from pathlib import Path

import torch

import kumo.pytorch as kp
from shop import SCORE_AT, ActivityModel, rows_for

workdir = Path("run-001")
artifact = kp.Artifact.load(workdir / "artifact")
model = ActivityModel(artifact.output_schema)
model.load_state_dict(kp.load_weights(workdir / "model.pt", artifact.fitted_state))
model.eval()

server = kp.ServingAssembler(artifact)
print(server.rows_spec)
```

`rows_spec` tells you exactly which rows to fetch for a request:

<!-- test: output -->
```text
Rows to supply per request (entity: users, keyed by request.entity_id)

users        required · 1 row per request
  match      users.user_id = request.entity_id
  columns    user_id  int64   primary key
             segment  string  read by: user.segment

purchases    required · 0..n rows per request
  match      purchases.user_id = request.entity_id   (relation user_purchases)
             purchases.at <= request.as_of_time
  history    ALL matching rows: entity_values.purchases_so_far counts the full
             history (events.purchases keeps only the newest 8, but the count
             needs every row)
  columns    purchase_id  int64              primary key
             user_id      int64              join key
             at           timestamp[s, UTC]  time column
             amount       float64            read by: recent.amount
             category     string             read by: recent.category

Not needed for serving: rows after request.as_of_time (read only by target
"active", which inference never computes)
```

Read it as a recipe: the user's row, and **all** of the user's purchases up to
the cutoff, with these columns. Write your lookup from it; `rows_for` in
`shop.py` is that lookup over Python lists. If your rows live in a database, it
is two queries:

```sql
SELECT user_id, segment FROM users WHERE user_id = :entity_id;

SELECT purchase_id, user_id, at, amount, category
FROM purchases
WHERE user_id = :entity_id AND at <= :as_of_time;   -- no LIMIT: the count needs every row
```

The same information is available as data, for serving code that drives or
checks its own lookup: `server.rows_spec.tables["purchases"]` has the join, the
time window, the row limit and each column's type and role (see
[`ServingRowsSpec`](api/artifacts-and-serving.md#servingrowsspec)).

Then pass the rows you fetched and the requests to `assemble`, and score the
batch it returns:

```python
predictions = json.loads((workdir / "predictions.json").read_text())
matches = []
for user_id in (1, 2, 3):
    request = kp.SampleRequest(f"user-{user_id}-at-34", entity_id=user_id, as_of_time=SCORE_AT)
    (batch,) = server.assemble(rows_for(user_id, SCORE_AT), [request])
    with torch.no_grad():
        score = torch.sigmoid(model(batch)).item()
    # A batch of one may differ from a batch of sixteen in the last bits.
    matches.append(math.isclose(score, predictions[request.sample_id], abs_tol=1e-6))
    print(f"{request.sample_id} scores {score:.3f}")
print("serving equals batch inference:", all(matches))
```

<!-- test: output -->
```text
user-1-at-34 scores 0.116
user-2-at-34 scores 0.112
user-3-at-34 scores 0.647
serving equals batch inference: True
```

Because the rows are what `rows_spec` lists, taken from the same data batch
scoring reads, each served batch is identical to the batch that batch scoring
on the in-memory engine builds for the same anchor, so the scores match. Keeping what your lookup
returns the same as the data you score offline, fresh and with no rows missing,
is up to you. Each table's rows can be a list of dicts or a `pyarrow.Table`.

`assemble` takes a sequence of requests, so one call can serve one request or
several. For several, put the rows of all of them in one `rows` mapping, each
row once (a repeated declared primary key is refused). Keyless tables require
no PK column and preserve separate identical rows. Their IDs are local to each
prepared dataset, so equal-time limits, uniform draws and floating reduction
rounding may differ when rows are reordered or fetched as a subset. Use a
declared PK when stable choices across preparations are required.
Each request reads only the rows
that match it, so its sample is the same as when it is assembled alone:

```python
requests = [kp.SampleRequest(f"user-{u}-at-34", u, SCORE_AT) for u in (1, 2, 3)]
rows = {"users": [], "purchases": []}
for request in requests:
    for table, found in rows_for(request.entity_id, SCORE_AT).items():
        rows[table] += found
(batch,) = server.assemble(rows, requests)
print(len(batch.metadata["sample_ids"]))
```

<!-- test: output -->
```text
3
```

All requests go into one batch unless you pass `batch_size`, or a token budget
in the contract splits them. The serving `seed` controls the in-memory sampler.
Native DiskGraph uniform sampling uses the engine sampling seed and physical
index identities, so its
selected neighbors can differ from serving even with equal seeds. Recent
sampling retains the existing offline/serving guarantees.

Served batches use the inspectable output format. If you train on
`output_format="model"` batches, your model takes them unchanged: both formats
emit the same `Batch`, with the same input keys, tensor dtypes and layout.

### When `assemble` refuses the rows

`assemble` checks the rows against the contract and names the table, row and
column it rejects:

```python
user_3 = rows_for(3, SCORE_AT)
request = kp.SampleRequest("user-3-at-34", entity_id=3, as_of_time=SCORE_AT)
misspelled = dict(user_3["purchases"][0])
misspelled["amout"] = misspelled.pop("amount")
mistakes = {
    "misspelled column": {**user_3, "purchases": [misspelled]},
    "wrong type": {**user_3, "purchases": [{**user_3["purchases"][0], "at": "yesterday"}]},
    "missing entity": {**user_3, "users": []},
    "missing table": {"users": user_3["users"]},
}
for mistake, rows in mistakes.items():
    try:
        server.assemble(rows, [request])
    except ValueError as error:
        print(f"{mistake}: {error}")
```

<!-- test: output -->
```text
misspelled column: rows['purchases'][0] has column 'amout', which table 'purchases' does not declare (did you mean 'amount'?); ServingAssembler.rows_spec lists what to supply
wrong type: rows['purchases'][0]['at']: 'yesterday' is not a valid timestamp[s, UTC] value, the column's declared type; ServingAssembler.rows_spec lists what to supply
missing entity: request 'user-3-at-34': entity_id 3 has no row in rows['users'] (user_id = 3); ServingAssembler.rows_spec lists what to supply
missing table: no rows supplied for required tables ['purchases']; pass an empty list when a request has none; ServingAssembler.rows_spec lists what to supply
```

Fix the column name or the value's type in your lookup (for
`timestamp[s, UTC]`, epoch seconds and timezone-aware `datetime` values both
work). Every request needs its entity's row: if the user doesn't exist, don't
send the request. A table the contract needs must always be present, even when
a request has no rows in it: pass an empty list.

Values are checked against the declared types the same way batch scoring checks
in-memory rows; decimals stay exact, and nothing is inferred from the supplied
rows. The complete list of checks is under
[`ServingAssembler.assemble`](api/artifacts-and-serving.md#servingassemblerassemble).

### What-if variants of one request

Explanations ask how a score changes when the data behind it changes: without
this purchase, or if this user were in another segment. `perturb` takes one
request and a list of edit sets, applies each set to that request's rows, and
rebuilds the sample from the edited rows. The purchase count, the last 8
purchases and the encoders all see the edit, so a deleted purchase lets the
ninth-newest one into the history. Sample 0 is the unedited request:

```python
user_3 = rows_for(3, SCORE_AT)
request = kp.SampleRequest("user-3-at-34", entity_id=3, as_of_time=SCORE_AT)
by_time = sorted(user_3["purchases"], key=lambda row: row["at"])
variants = [
    [kp.DeleteRows("purchases", [by_time[-1]["purchase_id"]])],
    [kp.SetCell("users", 3, "segment", "dormant")],
    [kp.ShiftTime("purchases", [by_time[0]["purchase_id"]], "60d")],
]
(batch,) = server.perturb(user_3, request, variants)
with torch.no_grad():
    scores = torch.sigmoid(model(batch)).tolist()
for variant, score in zip(batch.metadata["variants"], scores):
    print(f"variant {variant}: {score:.3f}")
for edit in batch.metadata["edits"].to_pylist():
    print(edit["variant"], edit["kind"], edit["applied"], edit["reason"])
```

<!-- test: output -->
```text
variant 0: 0.647
variant 1: 0.889
variant 2: 0.094
variant 3: 0.757
1 DeleteRows True None
2 SetCell True None
3 ShiftTime True moved after the as-of time, so dropped: 2
```

Shifting a purchase past the cutoff drops it, since the model may not see rows
after the cutoff; the `edits` table says so. An edit whose key matches no row
the request reads, or whose variant builds the same sample as sample 0, is
reported as not applied. On a task, `task.perturb(request, variants)` does the
same without `rows`: it reads the request's rows from the engine once, including
rows a window or limit leaves out, so an edit can bring them in. It also reads
the rows the edits name and the row an edited foreign key of the request's own
row points at, so `SetCell("users", 3, "account", 20)` reads account 20. A
keyless table's rows are addressed by the row ID provenance reports. Candidate
sets aren't supported yet.

Graph neighborhoods are rebuilt from each variant's rows too. Deleting a row
removes its node, its edges and any node reachable only through it, and with
recent sampling the next-newest neighbor takes the freed place, as it would if
the row had never been stored. An edit that points a relation column at
another row, or inserts a row, adds the edges its keys make. Every variant
draws uniform hops with the request's own sample ID and the call's `seed`, so
variants differ only by their edits. With `provenance=True`, each variant's
graph nodes report their table, key, hop and path as in
[Tracing inputs to source rows](05-training-batches.md#tracing-inputs-to-source-rows).
On a task, each variant is sampled the way the task's engine samples, so
sample 0 equals `task.batches` for that anchor, including with
`topology="sampled"` on DiskGraph. DiskGraph refuses the variants it can't replay
exactly; see [Fitting, saved state, and batching](limitations.md#fitting-saved-state-and-batching).

Explainers such as KernelSHAP score thousands of variants per request. Pass
`output_format="model"` for them: it builds all of a request's variants at once
from masks over its rows, with the same tensors as inspectable batches.
`perturb_many` takes several `(request, variants)` pairs in one call, and
`metadata["anchors"]` gives the pair each sample came from:

```python
user_5 = rows_for(5, SCORE_AT)
both = {name: user_3[name] + user_5[name] for name in user_3}
other = kp.SampleRequest("user-5-at-34", entity_id=5, as_of_time=SCORE_AT)
keys = [row["purchase_id"] for row in by_time]
masks = torch.rand((256, len(keys)), generator=torch.Generator().manual_seed(0)) < 0.5
coalitions = [
    [kp.DeleteRows("purchases", [key for key, kept in zip(keys, mask) if not kept])]
    if not mask.all()
    else []
    for mask in masks
]
batches = server.perturb_many(
    both, [(request, coalitions), (other, [[]])], batch_size=128, output_format="model"
)
with torch.no_grad():
    scores = torch.cat([torch.sigmoid(model(batch)) for batch in batches])
anchors_of = [anchor for batch in batches for anchor in batch.metadata["anchors"]]
print(len(scores), anchors_of.count(0), anchors_of.count(1))
```

<!-- test: output -->
```text
259 257 2
```

Both formats report edits alike. An edit to a row the sample holds but an
input's `max_events` leaves out of the batch is reported as applied, though it
doesn't change the tensors.

### Baselines for explanations

Shapley values and integrated gradients compare a prediction with one where some
inputs are "absent", and the value put in their place changes the answer. Give
each source column a baseline with `Baselines`:

| Baseline | Value | Level |
| --- | --- | --- |
| `Marginal()` | Drawn from the column's rows the training anchors read, dated at or before both the request's cutoff and the end of training | Source row, as `SetCell` |
| `Marginal(within="col")` | Same, from rows sharing the edited row's value of `col` | Source row, as `SetCell` |
| `Reference(value)` | The value you give | Source row, as `SetCell` |
| `Missing()` | `None`: the missing ID or an invalid value | Source row, as `SetCell` |
| `Mask()` | The field's mask ID, or its unknown ID | Encoded input field |

Source baselines become `SetCell` edits for `perturb`, so the purchase count, the
window and the encoders see them exactly as they would see stored data.
`task.background(size, seed=...)` draws a fixed sample of training anchors (by
default from the split the inputs were fitted on), and `with_background` stores
it in the artifact, so a later process explains against the same anchors.

`Marginal` draws come only from the split the inputs were fitted on: the rows
its anchors read, each up to its own as-of time, and none after the split's
latest as-of time, so no held-out entity's rows and nothing after training. A
task over the training anchors finds those rows once, through its engine; on a
task it is the task itself, and for an artifact you pass it as `population=`:

```python
from shop import TRAIN_AT, anchors, dataset, tables

data = dataset(tables())
with kp.prepare(artifact.contract, data, kp.InMemoryEngine(), inference=True) as plan:
    training = anchors(TRAIN_AT, split="train")
    with plan.materialize(training, fitted=artifact.fitted_state) as task:
        background = task.background(10, seed=0)
        artifact.with_background(background).save(workdir / "explained")
        explained = kp.Artifact.load(workdir / "explained")
        baselines = kp.Baselines(
            explained,
            {("users", "segment"): kp.Marginal(), ("purchases", "amount"): kp.Reference(0.0)},
            dataset=data,
            seed=0,
            background=explained.background,
            population=task,
        )
assert explained.background == background

cells = [("users", 3, "segment")] + [
    ("purchases", row["purchase_id"], "amount") for row in by_time[-2:]
]
changed = baselines.edits(request, cells)
(batch,) = server.perturb(user_3, request, [list(changed.edits)])
with torch.no_grad():
    scores = torch.sigmoid(model(batch)).tolist()
print(f"{scores[0]:.3f} -> {scores[1]:.3f}", changed.edits[0])
for row in changed.record.to_pylist():
    print(row["table"], row["column"], row["baseline"], row["value"], row["cutoff"])
```

<!-- test: output -->
```text
0.647 -> 0.093 SetCell(table='users', key=3, column='segment', value='dormant')
users segment Marginal None 1728000
purchases amount Reference 0.0 1728000
```

A `Marginal` draw depends only on the seed, the request, the cell and `draw=`
(pass `draw=1, 2, ...` for more draws to average over), so it repeats in any
process that reads the same data and training anchors. `changed.record` (or
`baselines.record()`) says which baseline each column used, with the seed, the
cutoff and the background's fingerprint; keep it with the explanation. A
`Reference` time, date, bytes or decimal value is recorded as tagged JSON.

`Mask` is keyed by input field, since no stored value encodes to a mask ID. Use
`mask_id` to put that ID in an encoded batch or embedding. A model only learns
a meaning for the mask ID when a `MaskedValuesTarget` masks that field in
training, so `Baselines` warns with `MaskBaselineWarning` otherwise:

```python
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    masked = kp.Baselines(explained, fields={("recent", "category"): kp.Mask()})
print(masked.mask_id("recent", "category"), caught[0].category.__name__)
```

<!-- test: output -->
```text
1 MaskBaselineWarning
```

The category vocabulary has no ID space with a mask role, so `Mask` falls back
to its unknown ID, 1, which this model never trained on.

### Explanation units

People act on a week of purchases or a category, not on one row. Declare such
groups as `kp.Unit`s: by a column (a basket, session or related entity such as
a merchant), by a calendar bucket of the table's clock (`"hour"`, `"day"`,
`"week"`, `"month"`, in UTC), each row, a whole table, or one column. `within`
nests one unit in another. `units` resolves them for one request: each unit
lists the keys of its rows, and how many of them reach the model or were
truncated by an input's limit. `kp.RemoveUnit` removes a unit as one edit:

```python
units = {
    "week": kp.Unit("purchases", bucket="week"),
    "category": kp.Unit("purchases", group_by="category", within="week"),
}
resolved = server.units(user_3, request, units=units)
weeks = resolved.of("week")
removals = [[kp.RemoveUnit("week", week.label)] for week in weeks]
(batch,) = server.perturb(user_3, request, removals, units=units)
with torch.no_grad():
    scores = torch.sigmoid(model(batch)).tolist()
print(f"all weeks: {scores[0]:.3f}")
for week, score in zip(weeks, scores[1:]):
    print(
        f"without {week.label:%Y-%m-%d}: {score:.3f}  "
        f"({len(week.keys)} purchases, {len(week.in_input)} in the history)"
    )
newest = [item for item in resolved.of("category") if item.path[0] == weeks[-1].label]
print("newest week:", [(item.label, len(item.keys)) for item in newest])
```

<!-- test: output -->
```text
all weeks: 0.647
without 1969-12-29: 0.757  (1 purchases, 0 in the history)
without 1970-01-12: 0.901  (3 purchases, 0 in the history)
without 1970-01-19: 0.959  (4 purchases, 4 in the history)
without 1970-01-26: 0.873  (2 purchases, 2 in the history)
without 1970-02-02: 0.928  (2 purchases, 2 in the history)
newest week: [('music', 1), ('games', 1)]
```

Weeks outside the 8-purchase history still move the score, because
`purchases_so_far` counts them. Removing a unit removes all its rows, including
those an input's limit truncated, so older rows can't slide in to replace them.
Weeks start on Monday; a category `within` a week is split at week boundaries.

Units can also be declared on the contract, as `DataLoaderSpec(units=...)`, and
are saved with it. They change no batch, so `fingerprint` leaves them out;
`units_fingerprint` identifies them, for an explanation to record. With no units
declared or given, `kp.default_units` are used: every table the sample reads,
each event row within its table, and each entity column an entity value reads.
On a task, `task.units(request)` reads the rows as `task.perturb` does.

A table a graph neighborhood reaches gets units too. Its unit holds every row
the hops could visit from the anchor with no fanout limit (recent hops up to
the as-of time), so removing it leaves nothing for a hop to refill;
`in_input` names the rows in the sampled neighborhood. A column unit on the
entity table clears the anchor's own value only, not that of other entities
the neighborhood reaches.
`RemoveUnit` works in `perturb_many` and with `output_format="model"` as any
other edit; each anchor resolves its own units.

### Calling the model through an adapter

Explainers reach a model through `kumo.pytorch.explain`, never through its
internals. `ModuleAdapter` wraps any module that reads a `Batch`: `score`
returns one row per sample and one column per output name, computed under
`torch.no_grad()`, and every method refuses a model with a module in training
mode. For gradient methods, `embed` returns the model's input embeddings: the
outputs of its `nn.Embedding` layers, read with forward hooks, and any float
inputs you name by path. `score_from_embeddings` scores the batch with them
replaced, so gradients flow to each one. The model needs no changes. `decode`
maps attributions on those inputs back to source rows through provenance:

```python
from kumo.pytorch import explain

adapter = explain.ModuleAdapter(
    model, ["active"], embeddings=["segment", "category", ("recent", "amount", "values")]
)
(traced,) = server.perturb(user_3, request, variants, provenance=True)
print([f"{score:.3f}" for score in torch.sigmoid(adapter.score(traced))[:, 0].tolist()])

embeddings = adapter.embed(traced)
inputs = {name: tensor.requires_grad_() for name, tensor in embeddings.items()}
adapter.score_from_embeddings(traced, inputs)[0, 0].backward()
saliency = {name: tensor.grad * tensor for name, tensor in inputs.items()}  # gradient x input
table = explain.decode(traced, saliency, embeddings.paths)
rows = [row for row in table.to_pylist() if row["sample"] == 0 and row["valid"]]
for row in sorted(rows, key=lambda row: -abs(row["attribution"]))[:3]:
    print(row["field"], row["table"], row["key"], f"{row['attribution']:+.3f}")
```

<!-- test: output -->
```text
['0.647', '0.889', '0.094', '0.757']
segment users 3 +4.364
category purchases 13 -0.329
category purchases 8 +0.327
```

Each row of `decode`'s table is one input element: the sample, the field, the
source table and key, and for an event its time. `DenseFunction` and
`MaskFunction` turn the adapter into the callables Captum and SHAP take;
`captum_attribute` and `shap_attribute` run them when those libraries are
installed, which kumo-pytorch doesn't do for you:

<!-- test: skip (needs Captum and SHAP, which kumo-pytorch does not install) -->
```python
gradients = explain.captum_attribute(adapter, traced, "IntegratedGradients", n_steps=64)
shapley = explain.shap_attribute(adapter, traced, sample=0, nsamples=500)
```

For the reference architectures in `kumo.pytorch.architectures`,
`explain.for_architecture(model, architecture.adapt)` builds the adapter. See
[the API reference](api/explain.md) for candidate scores and the rest.

### Explanation records

`explain.Explanation` is one result in a fixed format: the anchor, the output,
the method and its parameters, the prediction, one `Attribution` per player
(keyed by table, key, column and time, or by unit, label and the unit's source
keys), the baselines and unit definitions used, and `ModelIdentity`: the
artifact, contract and weights fingerprints and the kumo-pytorch version. The
weights fingerprint is optional, since an adapter needs only `score` and a model
served elsewhere has no `state_dict` to hash; pass the weights whenever you have
them, and a record without them fails `Explanations.check(artifact, weights)`. For
an additive method, `residual` is the prediction minus the baseline score
minus the attributions. Here are Shapley values with the weeks above as
players, computed exactly from all 32 coalitions in one `perturb` call:

```python
import itertools
import math

identity = explain.ModelIdentity.of(explained, model.state_dict())


def shapley_over_weeks(server, rows, request, budget=None):
    weeks = server.units(rows, request, units=units).of("week")
    n = len(weeks)
    coalitions = [kept for size in range(n + 1) for kept in itertools.combinations(range(n), size)]
    if budget is not None and len(coalitions) > budget:
        return None  # more players than this request's budget allows
    variants = [
        [kp.RemoveUnit("week", weeks[i].label) for i in range(n) if i not in kept]
        for kept in coalitions
    ]
    (batch,) = server.perturb(rows, request, variants, units=units)
    value = dict(zip(coalitions, adapter.score(batch)[1:, 0].tolist()))

    def shapley(i):
        return sum(
            math.factorial(len(kept))
            * math.factorial(n - len(kept) - 1)
            / math.factorial(n)
            * (value[tuple(sorted((*kept, i)))] - value[kept])
            for kept in coalitions
            if i not in kept
        )

    return explain.Explanation(
        method="shapley",
        identity=identity,
        attributions=[
            explain.Attribution.of_unit(week, shapley(i)) for i, week in enumerate(weeks)
        ],
        parameters={"coalitions": len(coalitions), "score": "logit"},
        sample_id=request.sample_id,
        entity_id=request.entity_id,
        as_of_time=request.as_of_time,
        output="active",
        prediction=value[tuple(range(n))],
        baseline_score=value[()],
        additive=True,
        units={"week": units["week"]},
    )


record = shapley_over_weeks(server, user_3, request)
print(f"logit {record.prediction:+.3f}, no weeks {record.baseline_score:+.3f}")
for week in record.attributions:
    print(f"{week.label:%Y-%m-%d} {week.value:+.3f} purchases {list(week.keys)}")
print("additive:", abs(record.residual) < 1e-6)
```

<!-- test: output -->
```text
logit +0.604, no weeks +7.129
1969-12-29 +0.933 purchases [2]
1970-01-12 -1.775 purchases [3, 4, 5]
1970-01-19 -2.274 purchases [6, 7, 8, 9]
1970-01-26 -1.391 purchases [10, 11]
1970-02-02 -2.016 purchases [12, 13]
additive: True
```

The weeks add up to the gap between the score and the score with no purchases
at all, which this model never saw in training and scores high.

`Artifact.with_explanations` stores records in the artifact: `save` writes
them to `explanations/records.parquet`, covered by the manifest's digests,
and `load` reads them back, refusing a changed file or records written for
another artifact. `explain.Explanations` also writes Parquet and JSON on its
own, and reads both back equal, keys keeping their types. A global result, such
as permutation importance, uses the same record with `scope="global"`, no
anchor, and attributions keyed by column, table or unit:

```python
explained.with_explanations([record]).save(workdir / "explained")
reloaded = kp.Artifact.load(workdir / "explained").explanations
print(reloaded[0] == record, reloaded.to_arrow().num_rows)
print(explain.Explanations.from_json(reloaded.to_json()) == reloaded)
```

<!-- test: output -->
```text
True 1
True
```

Serving returns explanations with the scores when `assemble` is given an
`explain` callable. It runs once per request, after the batch is built, and
may build at most `explain_budget` variants through `perturb`; the records go
in the batch's metadata, one per sample:

```python
(batch,) = server.assemble(user_3, [request], explain=shapley_over_weeks, explain_budget=64)
print(batch.metadata["explanations"] == [record])
```

<!-- test: output -->
```text
True
```

### Checking that an explanation is faithful

An attribution can look plausible and still be wrong about the model. The
standard check is a deletion test: remove the inputs it ranks highest, one at a
time, and watch the score. `explain.Faithfulness` runs it on source rows, not
tokens. Every point is a `perturb` variant scored through the adapter, so the
purchase count and the window are rebuilt each time. The units it removes are
`explain.EditGroup`s, a label and the edits that remove it, and are yours to
choose: `event_units` gives one per purchase in the sample, and
`edit_groups(server.units(...))` turns resolved explanation units, such as
the weeks above, into edit groups. Compare the attribution's order with plain
baselines such as newest first:

```python
units = explain.event_units(traced, "recent")
per_purchase = explain.unit_attributions(table, units)  # gradient x input, summed per row
check = explain.Faithfulness(adapter, server, request, units, rows=user_3)
orders = {
    "gradient x input": explain.by_attribution(per_purchase, units),
    "newest first": explain.newest_first(units),
    "leave-one-out": explain.by_attribution(check.single_deletions(), units),
}
for name, order in orders.items():
    curve = check.deletion(order, steps=3)
    print(f"{name:16s}", " ".join(f"{score:+.2f}" for score in curve.scores))
```

<!-- test: output -->
```text
gradient x input +0.60 +1.33 +1.73 +2.39
newest first     +0.60 +2.08 +2.56 +3.36
leave-one-out    +0.60 +1.33 +1.73 +2.39
```

Each line is the score (a logit) with 0, 1, 2 and 3 purchases deleted.
Gradient x input says the top purchases push the score up, so deleting them
should lower it. It rises instead, and leave-one-out shows every single
deletion raises it: removing a purchase also lowers the purchase count the
model reads, which gradient x input on the purchase embeddings can't see.
Newest first moves the score furthest. When an attribution's order does no
better than newest first, the honest explanation is recency. `insertion` adds units
back to an anchor without any, `deletions_to_flip` counts the deletions until
the score crosses a threshold, and `aging` moves rows back in time with
`ShiftTime`. `report` runs the deletion and insertion curves for an
attribution and the baselines (random orders with several seeds included) in
one `perturb` call, and returns an Arrow table in `explain.REPORT_SCHEMA`.
The deletion rows' `value` is the area under the curve, the mean score as
units are removed:

```python
import pyarrow.compute as pc

report = check.report("gradient_x_input", per_purchase, seeds=(0, 1), threshold=0.0)
summary = report.filter(pc.equal(report["check"], "deletion")).select(["subject", "seed", "value"])
for row in summary.to_pylist():
    print(row["subject"], row["seed"], f"{row['value']:+.3f}")
print(check.variants_built, "variants")
```

<!-- test: output -->
```text
attribution None +3.120
newest_first None +4.137
oldest_first None +3.199
random 0 +3.382
random 1 +3.214
50 variants
```

Three more checks need a model you retrain, which kumo-pytorch leaves to you:

- `add_noise_column` copies the contract and data with a random digit column
  read as one more field. Retrain on the copy; `noise_report` gives the
  digit's share of the attribution, which should be near zero. If it isn't,
  the method or the model is wrong.
- `plant_canaries` copies the data with planted episodes: a rare event,
  followed by the label, and an answer key. Retrain on the copy and check that
  the attribution ranks the planted row first for anchors that see one.
- `rank_agreement` and `seed_report` compare one method's attributions from
  models trained with different seeds: rank correlation and top-k agreement.
  A unit with a NaN or infinite attribution in either is left out, so a
  method that failed everywhere gets NaN, not perfect agreement.

```python
from shop import contract, dataset, tables

noisy, noisy_data = explain.add_noise_column(
    contract(), dataset(tables()), "purchases", workdir / "noise", inputs=["recent"]
)
print([use.field for use in noisy.batch.inputs["recent"].representation.fields])
planted, answers = explain.plant_canaries(
    contract(),
    dataset(tables()),
    "purchases",
    workdir / "canary",
    entity_column="user_id",
    trigger={"category": "gift card"},
    outcome={"amount": 120.0},
    entities=0.2,
)
print(answers.num_rows, "planted rows;", pc.sum(pc.equal(answers["role"], "trigger")), "triggers")
```

<!-- test: output -->
```text
['amount', 'category', 'noise']
58 planted rows; 30 triggers
```

`elapsed_since` and `score_by_elapsed` check timing: the mean score against the
observed label rate by time since an event, such as a planted trigger. A model
that times the event right tracks the rate as it falls.

### Reference explainers

`kumo.pytorch.explain` ships four explainers over explanation units, each
returning one `Explanation` per request. Players are unit instances: by default
every unit no other unit is `within`, so each purchase and each entity column.
An absent player has its rows deleted, or for a column unit its cells set to
their `Baselines` value. Every coalition is a `perturb_many` variant in model
format, so the purchase count and the window see each one:

| Function | Attributes | Absent player |
| --- | --- | --- |
| `kernel_shap` | Shapley values, exact for few players, else `budget` sampled coalitions | Rows deleted; columns at their baseline |
| `leave_one_out` | Score minus the score without that one player | Same |
| `field_shapley` | Shapley values of the entity's columns | Baseline, averaged over `draws` `Marginal` draws |
| `integrated_gradients` | Gradients along the path from `Mask` embeddings, summed per player | `Mask` ID in the embedding |

Here the weeks are the players again. With 5 weeks, `kernel_shap` enumerates
all 32 coalitions, so it gives the exact Shapley values computed by hand above:

```python
weekly = {"week": kp.Unit("purchases", bucket="week")}
(shap,) = explain.kernel_shap(adapter, server, request, rows=user_3, units=weekly)
for week in shap.attributions:
    print(f"{week.label:%Y-%m-%d} {week.value:+.3f}")
print("additive:", abs(shap.residual) < 1e-9, "coalitions:", shap.parameters["coalitions"])
print({order: round(area, 2) for order, area in shap.parameters["faithfulness"]["area"].items()})
(loo,) = explain.leave_one_out(adapter, server, request, rows=user_3, units=weekly)
print("leave-one-out", [round(week.value, 3) for week in loo.attributions])
```

<!-- test: output -->
```text
1969-12-29 +0.933
1970-01-12 -1.775
1970-01-19 -2.274
1970-01-26 -1.391
1970-02-02 -2.016
additive: True coalitions: 32
{'attribution': 3.65, 'newest_first': 5.87, 'random': 4.79}
leave-one-out [-0.534, -1.603, -2.536, -1.326, -1.958]
```

Every record carries a deletion check in `parameters["faithfulness"]`: the
area under the score as players are removed in the attribution's order, newest
first and in three random orders (`random` is their mean). Lower is better: an
attribution that doesn't beat newest first explains recency, not the model.
`deletion_check(adapter, source, records, requests)` adds the same check to
records from other methods; it takes the requests they explain, so it scores
them with their `metadata` and `split`.

`field_shapley` and `integrated_gradients` take the baselines of the section
above. The segment is the user's only entity column; its Shapley value compares
the score with the average over 8 segments drawn for this user:

```python
(fields,) = explain.field_shapley(adapter, server, request, baselines, rows=user_3, draws=8)
print([(field.column, round(field.value, 3)) for field in fields.attributions])
(gradients,) = explain.integrated_gradients(adapter, server, request, masked, rows=user_3)
top = sorted(gradients.attributions, key=lambda item: -abs(item.value))[:2]
print([(item.label, round(item.value, 3)) for item in top], f"residual {gradients.residual:+.3f}")
```

<!-- test: output -->
```text
[('segment', 1.638)]
[(6, 0.118), (7, 0.118)] residual -0.001
```

The players of integrated gradients are purchases here (the default units);
the attributions sum to the score at the input minus the score at the `Mask`
embeddings, up to the integration error in `residual`. Attention
weights are not offered as attributions: they say where a layer looked, not
what changed the score.

### Interventions over a split

Global questions, such as which columns the model relies on or how the score
moves with a value, change a column for every row and rebuild a whole split.
`task.intervene` does that on the source rows, so the purchase count, the last
8 purchases and the encoders see the change, as they would on a rewritten copy
of the data. `Permute` shuffles columns among rows; `Override` sets a column to
one value; `DropTable` and `DropRelation` cut rows off. Length bucketing can
order an intervened split differently from the unchanged one, so join
predictions to labels on `metadata["sample_ids"]`, not by position:

```python
import numpy as np

from kumo.pytorch.datasets import auroc
from shop import anchors, dataset, tables


def scores(batches) -> dict:
    with torch.no_grad():
        return {
            sample_id: score
            for batch in batches
            for sample_id, score in zip(
                batch.metadata["sample_ids"], torch.sigmoid(model(batch)).tolist(), strict=True
            )
        }


def auc(labels: dict, scored: dict) -> float:
    ids = sorted(labels)
    return auroc(np.array([labels[i] for i in ids]), np.array([scored[i] for i in ids]))


with kp.prepare(artifact.contract, dataset(tables()), kp.InMemoryEngine()) as plan:
    held_out = anchors(SCORE_AT, split="test")
    with plan.materialize(held_out, fitted=artifact.fitted_state) as task:
        labels = {
            sample_id: label
            for batch in task.request_batches(held_out)
            for sample_id, label in zip(
                batch.metadata["sample_ids"],
                (batch.targets["active"]["values"] > 0).tolist(),
                strict=True,
            )
        }
        base = auc(labels, scores(task.intervene([], split="test").batches()))
        for table, column in (("users", "segment"), ("purchases", "amount")):
            drops = []
            for seed in range(3):
                run = task.intervene([kp.Permute(table, (column,))], split="test", seed=seed)
                drops.append(base - auc(labels, scores(run.batches())))
            print(f"{table}.{column}: AUC drop {sum(drops) / 3:.3f}")
        for segment in ("loyal", "casual", "dormant"):
            run = task.intervene([kp.Override("users", "segment", segment)], split="test")
            mean = np.mean(list(scores(run.batches()).values()))
            print(f"everyone {segment}: mean score {mean:.3f}")
print(run.record.select(["kind", "target", "columns", "value", "rows_changed"]).to_pylist())
```

<!-- test: output -->
```text
users.segment: AUC drop 0.283
purchases.amount: AUC drop -0.020
everyone loyal: mean score 0.931
everyone casual: mean score 0.199
everyone dormant: mean score 0.065
[{'kind': 'Override', 'target': 'users', 'columns': ['segment'], 'value': '"dormant"', 'rows_changed': 60}]
```

The segment carries the planted signal; the amount carries none, so its drop is
noise across 60 anchors. A permuted
value never comes from a row dated after the cutoff of an anchor that can see
it: rows are permuted within time buckets (30 days by default) cut at every
cutoff of the split, and within the `within` columns you name. A row's date is
every clock the contract reads its table by: a window's column, a field's or
graph hop's `time_column`, or else the declared clock. `columns` moves
several columns together, and leaving it out moves every column but keys and
the clock. A permutation is seeded, and `run.permutations` names each row's
donor. The default `mode="view"` reads each chunk's rows through the task's
engine and rebuilds them, as `perturb` does; `mode="rewrite"` writes the
changed tables and prepares them on a fresh engine, which also covers graph
neighborhoods and rewiring relation keys at the cost of an ingest.

### Permutation importance and effect curves

`explain.permutation_importance` runs those permutations for you: every column
(`by=["column"]`), every table read with its columns moved together
(`"table"`) and every explanation unit (`"unit"`), each with three seeds by
default. It returns one global `Explanation` keyed by column, table or unit,
with each group's drops per seed, their mean and standard deviation, and each
run's `record` in `parameters["groups"]`. `explain.effect_curves` overrides one
column over a grid of values: a partial dependence record (`"pdp"`) with the
mean score at each value, and one `"ice"` record per anchor:

```python
def active(batch) -> torch.Tensor:
    return batch.targets["active"]["values"] > 0


with kp.prepare(artifact.contract, dataset(tables()), kp.InMemoryEngine()) as plan:
    with plan.materialize(held_out, fitted=artifact.fitted_state) as task:
        (importance,) = explain.permutation_importance(
            adapter, task, metric=auroc, labels=active, split="test", by=["column"]
        )
        curves = explain.effect_curves(adapter, task, "users", "segment", split="test")
for name, group in importance.parameters["groups"].items():
    print(f"{name}: {group['mean']:+.3f} ± {group['std']:.3f}")
pdp, *ice = curves
print([(point.label, round(point.value, 2)) for point in pdp.attributions], len(ice))
```

<!-- test: output -->
```text
column:purchases.amount: -0.020 ± 0.009
column:purchases.category: -0.043 ± 0.023
column:users.segment: +0.283 ± 0.030
[('casual', -1.55), ('dormant', -2.85), ('loyal', 5.19)] 60
```

The drops equal the loop above; the scores are the model's logits.

For a numeric column of the entity table, `effect_curves` also returns
accumulated local effects (`"ale"`): anchors are binned by their own value, and
each bin averages the score change from moving the column across the bin. On
DiskGraph, `mode="rewrite"` is usually faster for a whole split than the
default view, which rebuilds every anchor in Python.

## Pitfalls

### Fetching only the newest 8 purchases

If served scores don't match batch scores for active users and nothing raises
an error, check how you fetch history. The contract keeps the last 8
purchases, so a lookup with `LIMIT 8` looks right. But `purchases_so_far`
counts *every* purchase up to the cutoff:

```python
user_3 = rows_for(3, SCORE_AT)
newest_8 = {**user_3, "purchases": sorted(user_3["purchases"], key=lambda row: row["at"])[-8:]}
for rows in (user_3, newest_8):
    (batch,) = server.assemble(rows, [request])
    with torch.no_grad():
        print(len(rows["purchases"]), "purchases:", round(torch.sigmoid(model(batch)).item(), 3))
```

<!-- test: output -->
```text
12 purchases: 0.647
8 purchases: 0.943
```

User 3 has 12 purchases. With only the newest 8 supplied, the model sees a count
of 8 and the score moves from 0.647 to 0.943.

`assemble` can't detect this. A row you leave out looks exactly like a row that
doesn't exist, so the batch is built without it.

Fetch what `rows_spec` lists instead. Its `history` line says when a table
needs every matching row and which input needs them.

### Refitting at scoring time

If you materialize the scoring anchors without `fitted=`, scores come out
wrong, or `load_weights` refuses the task's state. Without `fitted=`,
`materialize` fits again, on the scoring anchors.
Vocabulary IDs follow how often each value occurs in the fitting data, so they
can change, and normalization statistics do. The weights were trained against
the old values. If you load the weights against `artifact.fitted_state` and then
score batches from a refitted task, nothing stops you, and the scores are
wrong.

Always pass `fitted=artifact.fitted_state` together with `inference=True`.
Inference mode never fits, so it refuses to run without fitted state:

```text
ValueError: inference never fits: pass fitted= with the training task's state, for example Artifact.load(directory).fitted_state
```

### Rebuilding the contract in code

If `materialize` refuses the fitted state with "fitted state was fitted for
different inputs", you've probably rebuilt the contract from code. A
contract's identity is a fingerprint of its content. Calling your
`contract()` function again works only while the code is unchanged. Once someone
edits it (say `limit=8` becomes `limit=16`), the fingerprint differs and the
fitted state no longer applies.

Score and serve with `artifact.contract` instead. It is the contract the
model was trained with, whatever the code says today.

### Keying predictions by position

Predictions end up attached to the wrong users if you match them by position.
Batch order follows the anchors and the batch arguments, not your lookup
table. In a multi-rank run, ranks also get the same number of anchors: a
short rank repeats one of its anchors and marks the copy in
`metadata["is_padding"]` (see [Training batches](05-training-batches.md)).

Key every prediction by `metadata["sample_ids"]` and skip rows where
`is_padding` is true:

<!-- test: skip (fragment: runs inside an inference task on one rank) -->
```python
for batch in task.batches(rank=rank, world_size=world_size):
    scores = torch.sigmoid(model(batch)).tolist()
    padding = batch.metadata["is_padding"].tolist()
    for sample_id, score, pad in zip(batch.metadata["sample_ids"], scores, padding, strict=True):
        if not pad:
            predictions[sample_id] = score
```

Don't assume every batch is full either: the last one is kept even when it is
short.

### Passing only the input half of the fitted state

`fitted_state.inputs` is the fitted state without its target half. It reuses
input vocabularies under a contract with other targets: to fine-tune on a new
label, pass it to `materialize` and let the targets fit there (see
[Training batches](05-training-batches.md)). Inference accepts it too and gives
the same inputs. For example, a pre-trained encoder's input half can embed
entities under a contract with the same inputs and no targets.

Two things differ from passing the complete state:

- the task's `fitted_state` is the input half, so `task.to_artifact()` refuses:
  an artifact holds complete state. Keep the training task's artifact;
- weights are tied to the state they were saved with, so `load_weights`
  refuses weights saved under `artifact.fitted_state` when given
  `fitted_state.inputs`. Load them with the complete state.

### Scoring offline on the DiskGraph engine

If your batch scoring runs on the DiskGraph engine, online scores for some
requests can differ slightly from the batch scores. Serving builds each batch
in Python from the rows you pass, following the in-memory engine's rules. The DiskGraph engine's batches can differ from
those in a few known ways: the order of graph nodes within a layer, `std`, `var`
and `mean` values within floating-point rounding, and which neighbor is kept
when several tie at a `recent` fanout's boundary (rows dated after the cutoff
can change which tied row such a sample keeps). Expect these small
differences when you compare online scores with the DiskGraph engine's batch
scores; [limitations](limitations.md#engine-support) lists them too.

## Next

- [Model input shapes](07-model-input-shapes.md): four published sequence-model
  batch shapes over one schema.
- [Supported features and limitations](limitations.md): what serving and
  artifacts do not do yet.
- [API reference: artifacts and serving](api/artifacts-and-serving.md).
