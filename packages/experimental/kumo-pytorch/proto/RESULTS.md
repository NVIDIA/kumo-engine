# Prototype results: stages 0-1 (one box)

devapp_dk: g4dn.8xlarge (32 vCPU, NVMe, T4 unused), Python 3.14, torch 2.12 (CPU), gloo. Branch proto/arch-04 at 1e5cc346 (kumo-engine main f4a29e44 merged in). Commands run from packages/experimental/kumo-pytorch with the workspace .venv.

## Stage 0: merge main
- `git merge origin/main` (131 commits; conflicts in preparation.py and task.py). Main's DiskGraphEngine has no `index=`/`ingest=` (FINDINGS F5), so the old prototype was ported to `from_snapshot` engines and the driver's scratch root.
- Existing gate `pytest tests/test_distributed_engine.py`: 34 passed. Package suite: no regressions.

## Correctness gate (plan §4.1)
`python -m pytest proto/test_gate.py -q` -> 34 passed in 6m22s.

One unchanged script (proto/gate_script.py; the runtime comes from KUMO_RUNTIME) run under Runtime.local() and under feeder runtimes, W real torchrun processes (gloo) for W > 1. Compared per rank: every tensor (dtype, shape, bytes), every metadata field, dict key order, fingerprints, fitted state. Each run: two shuffled epochs, then a mid-epoch resume of epoch 1 (state saved after 2 batches, loaded into a fresh iterator). Workloads at H&M size xs: GNN (fixed size 32) and the PRAGMA-style sequence contract with max_tokens=2048 (scheme A, chunks of 2 x 64 anchors).

| Cases | Count |
|---|---|
| both workloads x W in {1, 2, 7} x (feeders x producers) in {1x1, 2x1, 2x2} (K = 1, 2, 4), TCP | 18 |
| K = 32 (2 x 16), W = 2, both workloads | 2 |
| T1: 1 x 1, W = 1, in-process and shm, both workloads | 4 |
| T2: sequence, 2 x 4, W = 2 and 7, TCP | 2 |
| every channel under DDP (grpc, flight, shm, inprocess), sequence, 1 x 2, W = 2 | 4 |
| replicas through the artifact store (file://), sequence, 2 x 2, W = 2 | 1 |
| must fail: broken resume (sequence, GNN), K-dependent dealing (sequence) | 3 (each fails the comparison, as required) |

Also: `python -m pytest tests -q` -> 2967 passed, 3 skipped (includes tests/test_runtime.py: ambient resolution, lifecycle, refusals, killed-driver lease cleanup, store, attached endpoints; tests/test_dealing.py: dealing arithmetic, W=1 equals the native pass, every resume position).

## Throughput: T1, T2, T9
`python proto/bench.py --root ~/scratch/s1-bench --size s --runs t9,t1,t2 --batches 150`

H&M size S, epoch 0, 150 batches per rank, output_format="model", CPU only (no device staging yet). Batches/s is steady state (first batch excluded) summed over ranks. Sequence: batch_size 256 with max_tokens 2048 (~30 customers per batch), chunks of 8 x 256 anchors. GNN: batch_size 256. Decode = torch.load of the pickled Batch on the rank.

T9: sequence, 1 feeder x 8 producers, W = 1, each channel:

| channel | batches/s | first batch | bytes/batch | decode ms/batch |
|---|---|---|---|---|
| local (no feeder) | 89.0 | 0.03 s | - | - |
| inprocess | 33.0 | 7.60 s | 0 | 0 |
| shm | 280.9 | 0.69 s | 236 KB | 3.89 |
| tcp | 312.6 | 0.69 s | 236 KB | 3.98 |
| grpc | 270.4 | 0.68 s | 236 KB | 3.46 |
| flight | 276.7 | 0.69 s | 236 KB | 4.27 |

T1: 1 feeder x 1 producer, W = 1:

| workload | local | inprocess | shm (decode) |
|---|---|---|---|
| GNN | 129.1 | 128.9 | 98.5 (1.98 ms, 219 KB) |
| sequence | 90.3 | 63.7 | 56.9 (1.44 ms, 236 KB) |

T2: sequence, 2 feeders x 4 producers, TCP:

| W | local (every rank packs every chunk) | remote | decode ms/batch |
|---|---|---|---|
| 2 | 58.1 | 279.4 | 10.2 |
| 7 | 58.3 | 533.0 | 17.7 |

What the numbers say:
- 8 producers give 3.1-3.5x the native local rate at W = 1 on any network channel; channels are within ~15% of each other. The wire is not the limit; decode is (3.5-4 ms per 236 KB batch, rising to 10-18 ms per batch under W = 2-7 contention on one box).
- In-process with 8 producers is GIL-bound (33 b/s) and pays 7.6 s to open 8 tasks in the rank; with 1 producer it equals local for GNN (native path) and is ~30% below local for sequence (F18: producers build chunks through the Python path, local W = 1 uses native planning).
- Local DDP under scheme A is flat in W (~58 b/s total) because every rank packs every chunk; remote producers build each chunk once (after F12's fix) and scale with W: 279 -> 533 b/s.
- Leases: a SIGKILLed driver's feeder and producers were gone within the 3 s lease (tests/test_runtime.py::test_a_killed_driver_leaves_no_feeder_behind).
