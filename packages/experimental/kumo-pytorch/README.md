# kumo-pytorch

kumo-pytorch is an experimental PyTorch library for building model inputs from relational tables, for both training and inference. Expect the API to change between releases, without deprecation warnings, and see [limitations](docs/limitations.md) for what isn't supported yet. Please report problems and questions as [kumo-engine issues](https://github.com/NVIDIA/kumo-engine/issues).

kumo-pytorch prepares the data for PyTorch models that learn from relational
data: the users, accounts, transactions and products tables a business keeps in
its databases. You describe what one example looks like, and kumo-pytorch does
the work between your tables and the batches your model consumes, whether it's
training, scoring a large batch offline, or answering a single request online.

That work usually takes a lot of custom code. For every example, you have to
gather the right rows from several tables as they were at the example's
prediction time, compute features from them, turn categories, numbers and text
into IDs and tensors using what was learned from the training data, and pack
histories of different lengths into batches. kumo-pytorch handles all of it from
one description, along this path:

```text
tables ─▶ index ────────▶ featurize ──────▶ fit ───────────▶ sample ─────▶ encode & pack ─▶ deliver
          your data       point-in-time     train split:     histories,    tokenize,        batches
          in DiskGraph    aggregates,       vocabularies,    graph         pad or pack      per GPU
                          derived values    buckets,         neighbors     under a          rank
                                            tokenizers                     budget
```

In a bit more detail:

- Each example only sees rows from at or before its
  prediction time, including rows it reaches through other tables, so your model
  can't learn from the future by accident. Explicit uniform graph sampling
  deliberately ignores the prediction time.
- Counts and sums over time windows, the time since a user's last
  purchase, calendar parts and similar values are declared next to the raw
  columns.
- An example can include a sequence of past events,
  such as a user's transactions, or a neighborhood of related rows sampled a
  few hops out.
- Vocabularies, numeric buckets, normalization
  and text tokenizers are fitted on the training split and saved, so evaluation
  and inference encode values the same way training did.
- Inputs come out as named tensors, padded or packed under a
  sample or token budget, in a repeatable order, and split across GPUs when you
  train on more than one.
- The same description builds batches for
  training, evaluation, batch scoring and single requests at serving time.

kumo-pytorch doesn't require a particular model. You bring the model, loss and
training loop, and it hands you the batches. The `models` and `architectures`
modules hold reference encoders that the package's own tests use; they aren't a
stable API.

Batches are built by kumo-engine's Rust-based DiskGraph engine, which indexes
data on local SSDs and retrieves time-correct neighborhoods for training and
batch prediction, without keeping the full graph index in RAM. The
[kumo-engine README](https://github.com/NVIDIA/kumo-engine#readme) has more on
how it works.

There's also a small in-memory engine that works on Python lists of rows. The
guide uses it to keep examples tiny and easy to print; it isn't meant for real
data.

## How it works

Say you want to predict whether a user will buy something next week. Each
training example is one user at one point in time. To build these examples,
kumo-pytorch needs three things from you:

- A **schema** (`DataSchema`) that describes your tables, how they connect, and
  which column holds each row's timestamp.
- A **sample spec** (`SampleSpec`) that says what an example looks at, for
  instance the user's country and their past purchases.
- A **batch spec** (`BatchSpec`) that says how those values are encoded and laid
  out as tensors for your model.

Together these make up the contract. You then pass in the examples you want,
each a user ID and a prediction time, and get back batches. The fitted encoders
are saved with the contract, so you can build the same inputs again later in
another process.

## Install

kumo-pytorch ships inside the [kumo-engine](https://pypi.org/project/kumo-engine/) package, together with the DiskGraph engine it runs on, and is imported as `kumo.pytorch`. Install it with the `pytorch` extra.

With pip, first choose a compatible PyTorch build from the
[PyTorch installation selector](https://pytorch.org/get-started/locally/),
then install the engine. For example, for CPU-only use:

```bash
pip install "torch>=2.7,<3" --index-url https://download.pytorch.org/whl/cpu
pip install "kumo-engine[pytorch]"
```

For CUDA 13.0, use the `https://download.pytorch.org/whl/cu130` index instead.
If the environment already has PyTorch 2.7 or later (Databricks Runtime ML, for example), skip the first step and keep it, along with its torchvision and torchaudio.
With uv, select the build directly:

```bash
uv pip install --torch-backend cpu "kumo-engine[pytorch]"
```

Replace `cpu` with `cu130`, or use `auto` to select according to the installed
GPU driver. Apple silicon uses PyTorch's MPS device without a separate CUDA build.

See kumo-engine's [installation requirements](https://github.com/NVIDIA/kumo-engine/tree/main/packages/kumo-engine#installation) for the supported Python versions, platforms and hardware.

## Quick start

Here are two small tables, users and purchases, saved as Parquet files. A
separate Parquet anchor file selects two users to score as of January 10. Use
this `AnchorTable` pattern for training, evaluation, offline scoring, and
loader benchmarks.

<!-- test: diskgraph -->
```python
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import kumo.pytorch as kp

# Some data: two users and their purchases, saved as Parquet files.
data = Path(tempfile.mkdtemp())
users = [{"user_id": 1, "country": "US"}, {"user_id": 2, "country": "GB"}]
purchases = [
    {"purchase_id": 101, "user_id": 1, "at": datetime(2024, 1, 2), "amount": 12.0},
    {"purchase_id": 102, "user_id": 1, "at": datetime(2024, 1, 8), "amount": 30.0},
    {"purchase_id": 103, "user_id": 1, "at": datetime(2024, 1, 12), "amount": 99.0},
    {"purchase_id": 201, "user_id": 2, "at": datetime(2024, 1, 6), "amount": 18.0},
]
pq.write_table(pa.Table.from_pylist(users), data / "users.parquet")
purchases_schema = pa.schema(
    [
        ("purchase_id", pa.int64()),
        ("user_id", pa.int64()),
        ("at", pa.timestamp("s", tz="UTC")),
        ("amount", pa.float64()),
    ]
)
pq.write_table(pa.Table.from_pylist(purchases, schema=purchases_schema), data / "purchases.parquet")

# The two tables and how they connect. Column types are read from the files.
schema = kp.DataSchema(
    tables=(
        kp.TableSpec(name="users", primary_key="user_id", time_column=kp.NON_TEMPORAL),
        kp.TableSpec(name="purchases", primary_key="purchase_id", time_column="at"),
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

# What each example looks at: the user's country and their earlier purchases.
past = kp.Rows(path=("user_purchases",), time=kp.TimeWindow(column="at", stop=0))
sample = kp.SampleSpec(
    entity=kp.EntitySpec(table="users", entity_type="user"),
    entity_values={"country": kp.Field(column="country")},
    events={"purchases": kp.EventSpec(rows=past, fields={"amount": kp.Field(column="amount")})},
)

# How the model sees it: the country as a vocabulary index, and the purchase
# amounts normalized and padded into a sequence.
batch = kp.BatchSpec(
    inputs={
        "user": kp.Input(
            source=kp.EntitySource(),
            representation=kp.Fields(
                fields=(kp.Encode(field="country", encoding=kp.Vocabulary()),)
            ),
            layout=kp.Separate(),
        ),
        "history": kp.Input(
            source=kp.EventSource(events=("purchases",)),
            representation=kp.Fields(fields=(kp.Encode(field="amount", encoding=kp.ZScore()),)),
            layout=kp.Padded(),
        ),
    },
    batching=kp.Batching(max_samples=2),
)

# Two examples to build: users 1 and 2, both as of January 10.
now = datetime(2024, 1, 10, tzinfo=timezone.utc)
pq.write_table(
    pa.Table.from_pylist(
        [
            {"sample_id": f"user-{user_id}", "user_id": user_id, "as_of": now, "split": "train"}
            for user_id in (1, 2)
        ]
    ),
    data / "anchors.parquet",
)
anchors = kp.AnchorTable(
    source=kp.Parquet(path=str(data / "anchors.parquet")),
    entity_id="user_id",
    as_of_time="as_of",
    sample_id="sample_id",
    split="split",
)

# Put it together. The DiskGraph engine indexes the files the first time, then builds the batch.
contract = kp.DataLoaderSpec(schema=schema, sample=sample, batch=batch)
dataset = kp.Dataset(
    tables={
        "users": kp.Parquet(path=str(data / "users.parquet")),
        "purchases": kp.Parquet(path=str(data / "purchases.parquet")),
    }
)
import kumo.settings

kumo.settings.configure(scratch_dir=data / "scratch")
engine = kp.DiskGraphEngine()
with (
    kp.prepare(contract=contract, dataset=dataset, engine=engine) as plan,
    plan.materialize(anchors=anchors, fit_split="train") as task,
):
    result = next(task.batches(split="train", output_format="model"))

print("inputs:", tuple(result.inputs))
print("history amount shape:", tuple(result.inputs["history"]["amount"]["values"].shape))
print("history valid rows:", result.inputs["history"]["valid"].tolist())
```

<!-- test: output -->
```text
inputs: ('user', 'history')
history amount shape: (2, 2)
history valid rows: [[True, True], [True, False]]
```
User 1 also bought something on January 12, but that's after the prediction
time, so only their two earlier purchases show up. User 2 has just one purchase,
so the second slot in their history is padding and is marked as not valid.

Use Python `SampleRequest` objects for quick checks, tests, and small sets of
requests supplied at runtime. They bypass native AnchorTable iteration even
when the engine is DiskGraph. See [choosing how to supply
anchors](docs/04-engines-and-data.md#anchor-tables).

## Learn more

- The [guide](docs/README.md) walks through the concepts, engines and data,
  training and serving, in reading order.
- The [examples](examples/README.md) are three end-to-end notebooks on generated
  data: product recommendation, fraud detection and churn prediction.
- The [API reference](docs/api/README.md) documents every public class and
  function.
- The [behavior guarantees](conformance/README.md) are the rules the DiskGraph
  engine is tested against, each backed by tested examples. Where it doesn't
  meet one yet, the [limitations](docs/limitations.md) page says so.

## Development

To work on kumo-pytorch itself, use the [NVIDIA/kumo-engine](https://github.com/NVIDIA/kumo-engine) workspace the way its CI does. You'll need [uv](https://docs.astral.sh/uv/getting-started/installation/), a Rust toolchain and C/C++ build tools; [rustup](https://rustup.rs/) picks the Rust version from `packages/diskgraph/rust-toolchain.toml`. From the root of a checkout, install the CPU build of PyTorch, then kumo-pytorch with its `dev` and `examples` extras, which builds DiskGraph from `packages/diskgraph`:

```bash
uv sync --locked --extra cpu
uv sync --locked --inexact --no-install-package torch --package kumo-pytorch --extra dev --extra examples
uv pip install jupyter
source .venv/bin/activate
cd packages/experimental/kumo-pytorch
python -m pytest -q
```

Tests that need DiskGraph skip if it can't be imported, and tests that need a GPU skip without one. Pass `--require-imports` to make a skip caused by a missing dependency fail instead. `python -m conformance --engine all` checks the [behavior guarantees](conformance/README.md) on both engines, `python -m pytest -m notebook` runs the example notebooks, and [e2e/README.md](e2e/README.md) explains the opt-in end-to-end runs.

### Grouped native sequence retrieval

`task.batches(output_format="model", retrieval_group_size=8)` can share native
history retrieval and encoding across up to eight existing logical minibatches.
Their anchor order, token budgets, shuffle, targets and optimizer-step boundaries
stay unchanged. Fixed and native length-planned sequence batches can use padded
or packed output. Large value buffers are shared by minibatch views; small offsets
and provenance arrays are rebased as needed. Retaining views also retains their
backing group, so consumers should keep their usual bounded lookahead.

Grouping is an execution option, separate from fitted artifacts. It defaults to
one and does not combine graph sampling: hybrid inputs keep a separate graph for
each logical minibatch. Rank padding, inspection, graph-only and currently
unsupported mixed-input planning cases keep their ordinary execution paths.

An experimental `model_adapter` may implement
`encode_input(name, input_spec, encode_tokens, sample_offsets)`. The zero-argument
`encode_tokens` callable reuses this task's fitted encoder and returns its flat
encoded token buffers; it does not refit or create a persistent token cache.
Return `NotImplemented` to retain the default output. Adapter-owned sequence
outputs used with grouping implement `slice_samples(start, stop)` to restore
logical minibatches. Consume those outputs with their companion model adapter.
Inputs producing masking/next-token targets retain the ordinary shared assembly.

A compatible adapter may also implement `prepare_group(batch, sizes)`. It
receives the assembled group and the original minibatch sizes in order. Return
`NotImplemented` for the ordinary path or return the input mapping consumed by
the companion adapter, with `slice_samples(start, stop)` on custom sequence
values. Preserve minibatch-local shapes and any inputs referenced by targets.

The S3 integration tests start a loopback S3-compatible endpoint. Install
`moto[server]` in the test environment and run `python -m pytest -q -k s3`
from this package directory. The tests use fixture credentials and a temporary
bucket. Run `python -m tests.e2e.s3_parquet_throughput` for paired local and
S3 timings covering index construction, reuse, anchor staging and batch iteration.

Run `python -m pytest -q tests/test_omnisage_end_to_end.py` for the combined
DiskGraph workload. Set `OMNISAGE_MODEL_FILE` to a local Pinterest
`atg-research/omnisage/model.py` to include an optimizer step for both loaders.

To compare the public loader with the specialized native DiskGraph loader, run
`python -m tests.e2e.omnisage_throughput --model-file /path/to/omnisage/model.py`.
Both consume the same index and projected feature columns. The custom loader caches
the static vectors and anchor columns in RAM and recomputes temporal samples per
batch. The command reports setup, loader-only and training timings, cache size
and per-process peak memory. Use `--storage local` for local Parquet.

For the OmniSage joint training benchmark, run
`python -m tests.e2e.omnisage_paper_throughput --storage s3 --output paper.json`.
Every optimizer update includes entity–entity, entity–feature and user–Pin losses.
The fixture supplies synthetic 1,024-dimensional visual and 128-dimensional text
vectors and keeps node degrees below the pruning threshold of 10. Both providers
receive the same sampled labels and fetch their own graphs at the same cutoffs.
A Pin appearing in both walk neighborhoods contributes once per root, with its
highest observed score. Each provider starts with identical model parameters and
independent optimizer and frequency-sketch state.

The JSON records graph gathering, forward, backward and AdamW times, individual
losses and update counts. Cold epoch time includes index construction, candidate
selection, loader staging, model initialization and warmup. Trials alternate
provider order. Defaults use the published transformer and feature-head widths,
CPU FP16 autocast and one thread. This single-device fixture uses four uniform
negatives per type, equal family weights, logit scale 10 and output width 256.
Use `--profile small --precision fp32` for a quick check or `--storage local` for
local Parquet. The training objectives and production setting are described in
[the OmniSage paper](https://arxiv.org/html/2504.17811v3).

For a real interaction log, supply an NPZ with aligned integer arrays named
`actor`, `item` and `time` (Unix seconds). From this package directory run

```bash
python -m tests.e2e.omnisage_paper_throughput --events movielens.npz \
    --dataset-id movielens --loader-only --max-events 100000 --batch-size 4 \
    --history-length 4 --random-negatives 8 --warmup-steps 2 --steps 8 \
    --repeats 4 --threads 1 --output movielens-loaders.json
```

Both loaders hydrate the same root IDs at the same times on each pass. The JSON
records per-batch counts and timings, pooled latency percentiles, graph tensor
digests for the first paired pass and median throughput across passes. The event
fixture freezes the graph before all requested history and label times, then
applies the paper's degree pruning with exponent 0.86 and degree bounds 10 and
10,000. The item visual and text vectors are synthetic. Warm gather time
measures the call that returns a fully hydrated batch. Work counts and tensor
digests are computed after that timer stops. Cold full-pass time includes
building the shared index, selecting candidates, opening the provider and
fetching warmup and measured batches. Fixture conversion has its own timer.
Omit `--loader-only` to run the joint objectives on the event-derived graph.
