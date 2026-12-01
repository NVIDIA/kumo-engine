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

# Stage 2: launchers

Ranks ran on devapp_dk (CPU, gloo) except in T7; feeders ran where each launcher put them, in the same VPC subnet and security group. H&M size S for throughput, size xs for the gate. Feeders read the base index from the store (seeded once from devapp_dk, as an earlier job would have published it), so local and remote runs open the same index bytes.

| Launcher | Infrastructure | Store |
|---|---|---|
| EC2 | plain instances, Ubuntu 22.04, c6id.8xlarge (32 vCPU, instance-store NVMe), tagged `kumo:job-id/slot/incarnation`, shutdown behaviour terminate; environment from user data (venv bundle) | S3 |
| Ray | `ray up` (proto/ray-cluster.yaml): m6i.xlarge head with 0 CPUs, 2 x c6i.8xlarge workers; devapp_dk joined with 0 CPUs as the driver's node; detached named actors, `max_restarts=0` | S3 |
| k8s | **kind** on devapp_dk, two workers (the dev EKS cluster `dev-compute-cluster` named for this stage no longer exists: its kubeconfig context points at a deleted endpoint and EKS lists no such cluster). Bare pods, `restartPolicy: Never`, host networking, checkout by hostPath | shared path (file://) |

## Correctness gate subset

`python proto/stage2.py gate --root ~/scratch/s2-xs --cluster <launcher>.json --name <launcher>`: proto/gate_script.py under `Runtime.local()` and under the launcher's runtime, 2 feeders x 2 producers, TCP, W = 2 (torchrun), two shuffled epochs and a mid-epoch resume, compared byte for byte (tensors, metadata, key order, fingerprints, fitted state).

| Launcher | GNN (fixed size) | sequence (max_tokens 2048, scheme A) | wall per remote run |
|---|---|---|---|
| EC2 | 78 batches identical | 60 batches identical | 43-45 s (incl. boot) |
| Ray | 78 identical | 60 identical | 24 s |
| k8s (kind) | 78 identical | 60 identical | 12 s |
| subprocess + S3 store | - | 60 identical | 12 s |

Getting there took three fixes (FINDINGS F27, F30, F35): local anchors shipped to off-host feeders, the anchors fingerprint made location-free, EC2 `alive` tolerant of describe lag, and indexes outside a feeder's own root fetched from the store. The package suite was rerun after them (below).

## Throughput: T4-T8

`python proto/stage2.py bench --root ~/scratch/s1-bench --size s --cluster <launcher>.json --runs ... --local`; T7 with `proto/k8s_ranks.py`. Batches/s is steady state (first batch excluded), summed over ranks, at most 150 batches per rank of epoch 0. Sequence: batch_size 256, max_tokens 2048, chunks of 8 x 256; GNN: batch_size 256. Local = `Runtime.local()` on devapp_dk at the same W.

| Run | Launcher | Workload, feeders x producers, W, channel | Local | Remote | Ready (setup) | Decode ms/batch |
|---|---|---|---|---|---|---|
| T4 | Ray | sequence, 4 x 8, W = 1, TCP (Ray core not built, F29) | 90.0 | 457.7 | 18.8 s | 6.3 |
| T5 | Ray | GNN, 2 x 8, W = 4, Flight | 490.5 | 490.9 | 18.9 s | 76.3 |
| T6 | k8s (kind) | sequence, 4 x 8, W = 4, Flight | 60.4 | 511.8 | 9.6 s | 7.6 |
| T6 | k8s (kind) | sequence, 4 x 8, W = 4, gRPC | 60.4 | 546.2 | 9.5 s | 16.4 |
| T7 | k8s (kind), ranks as pods on 2 nodes, rank 0 launching feeder pods from inside the cluster | GNN, 4 x 8, W = 8 (CPU ranks, 4 per node), Flight | - | 4642* | 10.4 s | 33.1 |
| T8 | EC2 | sequence, 2 x 16, W = 4, TCP | 60.4 | 1107.5 | 40.8 s | 15.1 |

\* T7's epoch has 16 batches per rank at size S, most of them already prefetched when the clock starts; the figure shows the path works, not a rate. T7 had no GPU nodes (kind on one CPU box), so its two "hosts" are two kind nodes on devapp_dk.

What the numbers say:
- **Off-box producers scale the token-capped workload, as on one box:** 4.6x local at W = 1 on Ray (32 producers on two 32-vCPU workers), 18x local at W = 4 on EC2 (local DDP under scheme A stays flat at ~60, F12/T2). T6 on kind shares devapp_dk's 32 cores between 32 producers and 4 ranks, so 512-546 is a lower bound.
- **GNN at W = 4 is rank-bound, not producer-bound:** local W = 4 already reaches 490 b/s (each rank runs the native pass on its own cores), and remote ties it with decode at 76 ms per batch across 4 contending ranks (F23).
- **Cold start is the launcher's cost:** EC2 41 s to ready (boot plus a 577 MB environment), Ray 19 s, kind 10 s (F37).

## Launchers: labels, find, events, exit frees the machine

`python proto/launcher_check.py --cluster <launcher>.json --lease 20s`: start 2 feeders, list them by job ID, go silent (stop renewing, as a dead rank 0), poll `find` and `events` until the feeders' exits free what was launched.

| Launcher | Ready | `find` while running | After the lease | Left behind |
|---|---|---|---|---|
| Ray | 12.6 s; both feeders on one node (F28) | 2 (actor names), events running | actors gone 18 s after silence; death record says "INTENDED_USER_EXIT, exit 0" | nothing |
| k8s (kind) | 4.4 s | 2 (label selector), events running | events `exited: Error exit 3` after 22 s | 2 pods listed until `stop` deleted them (F32) |
| EC2 | 34.7 s | 2 (tag filter), events running | instances `shutting-down` 32 s after silence (instance-initiated shutdown, terminate) | nothing |

`Cluster.release` stopped everything in every gate and bench run: no named actors, pods or tagged instances remained between runs.

## Package suite

After the stage-2 changes, on devapp_dk: `python -m pytest tests -q` -> 2967 passed, 3 skipped; `python -m pytest proto/test_gate.py -q` (the 34 one-box stage-1 cases, every channel) -> 34 passed.
