# Record Removal Estimator

The estimator predicts how removing one physical record changes a fixed model's output on its original sampled neighborhood.
Each requested owner is evaluated independently, removing all of its sampled occurrences and incident connections.
The focal prediction records remain protected.
This is a numerical sensitivity estimate, not a causal intervention or a guarantee of exactness.

## Captured-input interface

```python
import torch

from kumo_core.explain import removal_estimator_capture
from kumo_core.explain.record_removal_estimator import estimate

torch.set_num_threads(1)
trace, original_raw = removal_estimator_capture.capture_original(module, cut)
result = estimate(trace, owner_occurrences, protected_occurrences)
raw_without = original_raw + result.scores["raw_change"]
```

`module` supplies the native GNN, binary prediction head and entity table.
`cut` contains encoded node tensors, edge indices, and native sampling counts from the prediction.
`owner_occurrences` maps physical record identifiers to their `(table, local_row)` occurrences.
Inferred capture requires one Torch CPU thread; configure it explicitly as above.
Capturing performs a native forward and validates the architecture, tensor boundary and reconstruction.
Estimation consumes the captured computation and never calls a model or exact-removal scorer.

Effects use **WITHOUT minus ORIGINAL**.
Raw effects are logits.
For calibrated probability changes, cast both raw endpoints to the native logit dtype, apply the fitted calibrator (if present), then call `module.loss.to_probability` and subtract the positive-class probabilities.
For percentage points, multiply the probability difference by 100.
Do not apply the calibrator to a raw difference.

Diagnostics are omitted by default.
Pass `diagnostics=True` for transport and curvature diagnostics; this does not change the returned estimates.
Tie diagnostics count sampled occurrences; they do not infer distinct physical identities for unlisted records.
For a subset, provide only the selected owners with `complete=False`, retaining every occurrence of each selected owner.
The default `complete=True` checks that every unprotected occurrence has an owner.
Protection entries for tables absent from the encoded trace are ignored, allowing synthetic training-table entries from the full retained batch; the trace seed and seed prefix are always protected.
Protection rows for represented tables must have valid integer indices within the cut.
An empty subset returns empty results.

## Supported computation and failures

The implementation captures CPU native GNNs with supported learned affine projections, scalar binary heads, and sum, mean, minimum, maximum, variance or standard deviation aggregation.
Supported post blocks use no normalization, LayerNorm or evaluation BatchNorm and supported GELU, ELU, ReLU or LeakyReLU activations.
The architecture checks enforce the exact operator composition and reject unsupported settings explicitly.
This interface does not support transformer capture, joint removals, recomputing denormalized features or resampling the neighborhood.

Invalid ownership, protected records, malformed inputs, unsupported architectures and nonfinite output fail explicitly.
There is no automatic exact fallback.
The finite path retains native standard-deviation floor masks while omitting the three numerical refusal predicates for native/float64 floor disagreement, a transported floor crossing and variance cancellation.
This policy does not remove structural or finite-output validation.

## Numerical method

Finite propagation transports first- and second-order terms plus endpoint corrections over the captured graph.
Nonlinear reducer endpoints and post-layer endpoints use native-dtype arithmetic where required.
The scalar head effect uses two-node Gauss integration of its directional derivative.
Derivative arithmetic is float64 on captured native primals; this is still an approximation to a full native removal.

## Measured benchmark

A frozen anonymized customer-data research benchmark evaluated 100,000 predictions and 2,851,229 independent singleton removals with identical captured inputs for the estimator and optimized exact removal.
All estimates returned without refusals or exact fallback, including 21,198 predictions with no removable records.
These results qualify the frozen research implementation, not every supported architecture or the final packaged API.

| Mean explanation time per prediction | Time |
| --- | ---: |
| Exact removal | 140.709 ms |
| Previous estimator | 37.394 ms |
| Optimized estimator | 26.670 ms |

The optimized estimator was retimed on the original CPU host using the same inputs, 16 single-thread workers and 64-owner chunks. The exact and previous estimator times come from the archived runs. Each timing includes the original prediction and excludes sampling. Exact removal includes omission preparation and re-encoding. Estimator time includes capture and estimation. The optimized estimator was 1.40x faster than the previous estimator and 5.28x faster than exact removal on average. All calibrated removal endpoints matched the previous estimator.

Probability-error p99 was 0.000000116415322 percentage points and maximum error was 0.00424385071 percentage points.
Top-1 agreement was 99.9987% among nonempty predictions; top-5 sets differed on five predictions.
All 2,620,371 exact effects larger than 0.000001 percentage points had the correct estimated direction; 77 direction disagreements remained across all nonzero effects.
458 sampled native-removal endpoints matched optimized exact bitwise, rather than an exhaustive native-forward check of every endpoint.
The benchmark uses a reconstructed native runtime and does not establish historical production-score parity, point-in-time feature validity or causal usefulness.
