# ML development and review

Read the [architecture](../../ARCHITECTURE.md) and trace changes across service
adapters, `packages/kumo-core`, PQL, and DiskGraph.

## Review priorities

- Preserve time boundaries and prevent leakage. Check empty-input behavior
  and numerical results when changing aggregations, sampling, or training.
- Check consumers of changed output schemas, model artifacts, module exports,
  defaults, and feature flags. Consider persisted data and cached statistics.
- Reuse existing helpers and keep validation with its owning component.
- Add focused regression coverage for behavior changes; explain removed tests
  and restrictions. Keep unrelated changes separate.

Use [ML review patterns](ml-review-patterns.md) for concrete examples,
[query orchestration guidance](../../kumo/pquery/AGENTS.md) for service rules,
and [PQL instructions](../../packages/kumo-pql/AGENTS.md) for parser changes.
Follow the [DiskGraph source boundary](generated-artifacts.md#diskgraph-source)
for native-engine changes.


## Data preparation benchmark

Construct `DiskgraphNestedTrainer` with the same resolved task, encoder and model
configuration, sampler and loader settings, and DiskGraph runtime used for a
training trial. Supply the prepared task-dataset bundle directory as
`diskgraph_task_dataset_bundle_dir`. Call the benchmark before `init()` to
measure its loaders without initializing Lightning or the model:

```python
from kumo_core.train.diskgraph_nested_trainer import DiskgraphNestedTrainer

trainer = DiskgraphNestedTrainer(
    task=resolved_task, encoder=encoder, model=model, head=head,
    encoders=encoders, sampler_kwargs=sampler_kwargs, loader_kwargs=loader_kwargs,
    diskgraph_runtime=diskgraph_runtime, root_dir=run_dir,
    diskgraph_task_dataset_bundle_dir=bundle_dir,
)
results = trainer.benchmark_data(
    ["train", "val", "test"], max_batches=100
)
for stage, result in results.items():
    print(stage, result.batches, result.seconds)
```

Use a trainer configured with a prepared prediction task-dataset bundle and
`["predict"]` to benchmark prediction. The trainer needs encoders and the same
sampling and loader configuration as the workload being measured. Each stage is bounded
by `max_batches` and can yield fewer batches if exhausted or constrained by its
configured stage limit. Times include loader construction and iteration, but not data-module
initialization or worker shutdown. Pinning is disabled, batches are not transferred to a device,
and no model, optimizer, metrics, checkpoints, or predictions are produced. A
GPU is not required. Train uses the trainer's configured fit-mode stages.
