# Local performance comparisons

These developer tools record comparable work and analyze paired trial timings.
They do not change training defaults. Run commands from the repository root in
the normal development environment; the training observations also require
Kumo Core, PyTorch and PyTorch Lightning.

`receipts.py` provides immutable JSON receipts, SHA-256 artifact hashes, initialized
model-state fingerprints, full-population top-K output checks, exact checkpoint
reload comparisons and macro Recall/NDCG. Prediction comparisons allow row order
to change but require identical column metadata, dtypes and values. Ranking ties
use descending score then ascending string item ID. Entities with empty truth
remain in population checks and are excluded from the metric denominator.

`observations.py` supplies a Lightning callback recording natural epoch batch
counts, optimizer steps and fused sequence encoder gradient participation.
`process_resources()` records cumulative CPU usage and Unix process resource
counters. Child counters include only reaped children. Maximum RSS is a process
high-water mark, not an interval measurement or a total across worker processes.

## Paired analysis

Create a plan before examining trial outcomes. Counterbalance execution order
between adjacent pairs, use fresh model directories and retain failed attempts.
An example plan references receipts relative to the plan file:

```json
{
  "pairs": [
    {"pair": 1, "baseline": "pair-1/baseline/results.json", "candidate": "pair-1/candidate/results.json"},
    {"pair": 2, "baseline": "pair-2/baseline/results.json", "candidate": "pair-2/candidate/results.json"}
  ]
}
```

Each successful receipt has `status: "completed"`, `full_work: true`,
`exact_checkpoint_reload: true`, positive `primary_seconds` and nonempty
`quality`, `identities`, `completed_work` and `timing_contract` fields. The last
three fields must match within each pair. Record input/architecture hashes,
initial model fingerprints and fixed configuration in `identities`; record the
intentionally varied source/native hashes and runtime policy separately. Record
source/native hashes in `identities` only when they must match, such as a runtime
policy comparison over unchanged code. `completed_work` describes
observed epoch, batch, optimizer-step and prediction counts. The workload runner
is responsible for validating these observations against the intended work.
Keep timing boundaries identical and state excluded setup work explicitly.
The supervising runner must also write `exit.json` beside each results receipt,
with `status: "completed"` and `returncode: 0` after successful process exit.
Missing, nonzero or timed-out exits exclude the pair even if a child wrote a
completed receipt before its failure.

```bash
PYTHONPATH=packages/kumo-engine/benchmark:. python \
  packages/kumo-engine/benchmark/paired.py \
  --plan /path/to/plan.json --output /path/to/new-analysis.json
```

The analyzer preserves every planned slot, receipt hash, quality observation and
missing/invalid receipt problem. It reports a geometric candidate/baseline
duration ratio with a two-sided 95% Student-t interval on paired log ratios.
At least two complete comparable pairs are needed for an interval. For more than
31 pairs it conservatively uses the 30-degree-of-freedom quantile. No outliers
are discarded. Statistics from an incomplete cohort are descriptive; failures
remain visible. Serial same-host trials may not be independent, and timing
intervals establish neither quality equivalence nor performance on other tasks.

Run the focused checks without collecting unrelated service tests:

```bash
PYTHONPATH=packages/kumo-engine/benchmark:. python -m pytest -q \
  --confcutdir=packages/kumo-engine/benchmark packages/kumo-engine/benchmark
```
