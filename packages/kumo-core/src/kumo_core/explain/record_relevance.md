# Record relevance and sign predictor

This opt-in CPU reference implementation provides physical-record relevance and a second-order sign predictor.
It does not change `Model.predict`, existing explainers, or prediction outputs.
The sign predictor is the method evaluated under the research name C3.
Standalone C3 is available without computing relevance or a separate first-order pass.
Production batch integration remains subsequent work.

## Standalone record-removal estimates

Use `sign_predictor.estimate` when the product needs removal effects rather than relevance allocations:

```python
from kumo_core.explain import sign_predictor, sign_predictor_capture

trace, original_raw = sign_predictor_capture.capture_original(
    module, cut, profile=sign_predictor_capture.GELU_PROFILE,
)
effects = sign_predictor.estimate(
    trace, owner_occurrences, protected_occurrences,
)
raw_effects = effects.scores["sign_predictor"]
estimated_removed_raw = original_raw - raw_effects
```

The returned owner order aligns with every score and diagnostic array.
Positive effects estimate that removal lowers the original raw score.
`estimate` runs the same second-order recurrence as `explain`, but omits relevance allocation and the redundant standalone C1 propagation.
It retains the first and second terms, curvature ratio and max-tie diagnostics; comparisons with a separate C1 pass are absent.
No relevance C helper is required for capture or estimation.
The prediction seed is always protected; callers must protect other fixed context and supply verified physical-record identities covering all sampled occurrences.
`complete=False` permits a subset of owners, retaining unlisted rows, but does not permit seed removal.
Ownership cannot be inferred from feature values.

To estimate a probability change, apply the model's **actual fitted output calibration** to both `original_raw` and `estimated_removed_raw`, then subtract the latter probabilities from the former.
This API returns raw-score effects only: calibration and output/class orientation belong to the caller's model integration.
A plain sigmoid is not a substitute for fitted calibration.
These are separate finite-removal approximations, not additive contributions, causal effects or feature-replacement estimates.
Both standalone and combined APIs use the same capture admission rules and supported profiles described below.
This change removes duplicated computation; it does not establish a production latency guarantee or broader model support.

## Build the reference accumulation helper

The relevance allocator uses ordered float64 multiplication and addition, with contraction and reassociation disabled.
Build its small C helper explicitly from a source checkout with a C compiler, then point the loader to that library:

```bash
cc -O2 -fPIC -shared -fno-fast-math -ffp-contract=off \
  packages/kumo-core/src/kumo_core/explain/ordered_affine.c \
  -o /tmp/kumo-relevance-ordered-affine.so
export KUMO_RELEVANCE_AFFINE_LIBRARY=/tmp/kumo-relevance-ordered-affine.so
```

Use a library built from the corresponding checkout.
No prebuilt native library or automatic compiler invocation is included.
The package includes the C source and this guide; installed-package users can compile the same source from `kumo_core/explain`.
The current reference execution policy is Linux CPU, float32 captured native values, float64 derivative arithmetic, and one Torch thread.
Synthetic controls also exercise float64 captures.

## Capture and allocation boundaries

`record_relevance_capture.py` captures explicit native operator values and record ownership; `record_relevance.py` propagates signed relevance over those captured fragments.
Ownership identifies a physical record by snapshot, table, key kind and key, and pools all its sampled occurrences.
The caller supplies verified identities and excludes the prediction seed and fixed context from removable owners.
An encoded-record boundary alone does not establish ownership through upstream multi-record feature producers.
The allocator retains bias/stabilizer accounting and reconstruction diagnostics.
The existing numerical/categorical raw-source adapters are also retained with the current relevance code; the credit/fraud sign benchmarks use prepared encoded neighborhoods and do not validate those adapters.
Do not equate its signed allocations with removal effects.

`sign_predictor_capture.capture_original` captures the original GNN and head computation from a prepared encoded neighborhood.
It admits explicit source-pinned profiles with sum/mean/max aggregation, node LayerNorm, exact GELU or ELU(alpha=1), and evaluation-mode dropout.
The provided `GELU_PROFILE` and `ELU_PROFILE` encode the two evaluated architectures; unsupported models fail admission.
It is not a general classifier API or an automatic raw-record loader.

Given a verified prepared `module`, `cut`, original relevance mapping and owner occurrence mapping:

```python
from kumo_core.explain import sign_predictor, sign_predictor_capture

trace, original_raw = sign_predictor_capture.capture_original(
    module, cut, profile=sign_predictor_capture.GELU_PROFILE,
)
estimates = sign_predictor.explain(
    trace, owner_occurrences, protected_occurrences,
    variants=("sign_predictor",),
)
signed, zero_fallbacks = sign_predictor.signed_relevance(
    original_relevance, estimates,
)
```

`owner_occurrences` maps each owner key to `(table, sampled_row_index)` pairs.
Every sampled occurrence must be accounted for under complete ownership validation.
`protected_occurrences` identifies retained seed/context rows.
The sign predictor accepts only captured values and ownership, not a scorer, labels or removed-model outputs.
`signed_relevance` returns only admitted owners, preserves each original magnitude, and retains the original sign when its estimate is exactly zero.
Its second return value counts those fallbacks.
The lower-level first-order `magnitude_preserving` helper has a distinct sign(0)=0 convention; use `signed_relevance` for the evaluated extension.

## What the sign predicts

The intervention removes all sampled occurrences of one neighboring physical record from the fixed captured neighborhood, with no resampling.
Other raw values, including precomputed query aggregates, stay fixed.
Evaluation re-encodes those remaining inputs and executes the original model.
This is not a source-database deletion that recomputes derived features, nor a field-value replacement or joint removal.

The sign predictor estimates original raw score minus removed raw score.
Positive predicts that removal lowers the score; negative predicts that it raises the score.
This is also the probability direction only when the model's actual output mapping is increasing in that score, as verified for the evaluated calibrated binary models.
Callers must verify output/class orientation and calibration; do not substitute a plain sigmoid for fitted calibration.

For each owner, exact changes of aggregates at the original hidden values supply removal shocks.
The recurrence transports first-order terms `u` and second-order terms `v` through retained memberships at original primals:

```text
u_out = J u
v_out = J v - H[u,u] / 2
estimated presence effect = u + v
```

Mean transport uses retained counts; max transport uses the one-sided removal direction, with lexicographic first/second-order tie handling.
ELU's second derivative at zero uses the appropriate one-sided branch.
The result is a finite-change approximation and depends on the stated aggregate-coordinate decomposition.
It does not guarantee a correct sign or an additive causal explanation.
The combined `explain` API also computes a separate first-order pass for comparison diagnostics.
The standalone `estimate` API omits that pass without changing the second-order recurrence.

## Evidence and limits

On 1,000 reserved synthetic credit-default predictions, original relevance agreed on 13,816/20,000 top-20 records and the sign predictor on 19,952/20,000 (99.76%).
On 100 separately selected IBM TabFormer synthetic fraud predictions, corresponding agreement was 83.84% and 99.65%, excluding one exact-zero calibrated effect.
The fraud sample contained only very low predicted risk and predominantly tiny removal effects; it does not establish performance on fraud alerts.
The calibration-period cohort was held out from weight fitting but was not an untouched final test.
These historical measurements are not CI fixtures or production throughput claims.
Relevance magnitudes and rankings were unchanged, but the sign can still be wrong, including for consequential effects.

Synthetic tests exercise exact affine removals, returning paths, duplicate ownership, max ties, nonlinear Taylor controls, ELU derivatives, unsupported inputs, and magnitude preservation.
They run without private checkpoints or data.
Future throughput work must preserve these numerical contracts and compare end-to-end capture, allocation and sign-prediction time with batched native removals.
