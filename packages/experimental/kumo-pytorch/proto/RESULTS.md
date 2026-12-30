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

# Stage 3: GPU ranks, device staging, size M

Rank host: one g5.12xlarge (4 x A10G 24 GB, 48 vCPU, Deep Learning Base OSS Nvidia Driver AMI, Ubuntu 22.04, driver 595), torch 2.12.0+cu130, `torchrun --nproc-per-node=4`, NCCL. Feeders: i4i.4xlarge (16 vCPU, instance-store NVMe), Ubuntu 22.04, the stage-2 environment bundle. All in one AZ (us-west-2c; g5.12xlarge had no capacity in any AZ for ~4 min first). Store: S3. Every instance was terminated after its run; nothing was left running.

**Size M** is the package generator's `hm(scale="m")` (already defined there, not in bench.py): 50,000 customers, 5,000 articles, 1,246,040 transactions, 700,000 anchors; index 61 MB. Size S for comparison: 2,000 customers, 50,870 transactions, 44,000 anchors, so M is 25x S in customers and 16x in anchors.

`python proto/stage3.py --root <M root> --size m --cluster <cluster>.json --runs <run> --batches 300 [--local]`. Each rank: `DeviceStaging` (pinned memory, copy on a side CUDA stream, depth 2) to GPU `LOCAL_RANK`, then two passes of 300 batches: **load** (staged batches, nothing else) and **train** (forward, backward, Adam step of the package's H&M GNN `PurchaseGNN` or PRAGMA-style `MaskedValueModel`, DDP). Batches/s is steady state summed over 4 ranks; GPU utilization is the mean of `nvidia-smi` samples every 100 ms per rank during the pass; staging wait is the step's wait for the next staged batch; feeder cores, host busy % and peak RSS are from the feeders' `usage` action at the start and end of the pass (feeder process plus producers). Local = `Runtime.local()` at the same W on the same host. Sequence: batch_size 256, max_tokens 2048, chunks of 8; GNN: batch_size 256.

## Correctness gate subset on the GPU host

`python proto/stage2.py gate --root <xs root> --cluster ec2.json --name EC2-GPU --world 4 --feeders 2 --producers 2`: ranks on the g5.12xlarge, 2 EC2 i4i.4xlarge feeders x 2 producers, TCP, W = 4, two shuffled epochs and a mid-epoch resume, compared byte for byte with `Runtime.local()` before device staging.

| Workload | Batches compared | Result | Wall (incl. feeder boot) |
|---|---|---|---|
| GNN (fixed size) | 84 | identical | 104 s |
| sequence (max_tokens 2048, scheme A) | 60 | identical | 99 s |

The one-box gate on devapp_dk after the stage-3 changes: `pytest proto/test_gate.py` 34 passed; package suite 2967 passed, 3 skipped.

## Throughput: T3, T5, T8 at size M

| Run | Setup | Local load / train b/s | Remote load / train b/s | Ready | GPU util (train) local / remote | Staging wait ms (train) local / remote | Decode ms/batch | Feeder cores (train), host busy | Feeder peak RSS | $/h |
|---|---|---|---|---|---|---|---|---|---|---|
| T3 | GNN, 1 x 16 colocated subprocess, shm, W = 4 | 420 / 214 | 227 / 158 | 27 s | 15% / 38% | 0.06 / 1.4 | 79 | 7.5 of 48 vCPU (25% host incl. ranks) | 14.4 GB | 5.67 |
| T5 | GNN, Ray, 2 x 8 on i4i, Flight, W = 4 | 420 / 214 (T3's) | 283 / 164 | 29 s (warm nodes) | 15% / 38% | 0.06 / 1.6 | 60 | 3.2 per feeder (20%) | 5.3 GB per feeder | 8.61 |
| T8 | sequence, EC2, 2 x 16 on i4i, TCP, W = 4 | 72 / 60 | 328 / 213 | 124 s (cold boot) | 34% / 48% | 43 / 25 | 25 | 10.1 per feeder (63%; 84% in load) | 11.8 GB per feeder | 8.42 |
| T6, T7 | k8s | not run (FINDINGS F45) | | | | | | | | |

$/h is on-demand us-west-2: g5.12xlarge $5.67, i4i.4xlarge $1.37, Ray head m6i.xlarge $0.19. Per 1M training batches: T3 local $7.4, T3 remote $10.0, T5 $14.6, T8 local $26.3, T8 remote $11.0. Rank-side peak RSS 2.1-2.2 GB per rank in every run.

What the numbers say:
- **Sequence (token-capped) gains on the GPU host as on CPU:** local DDP under scheme A trains at 60 b/s and is data-bound (the step waits 43 ms per batch); two remote i4i feeders give 3.6x (213 b/s) and 4.6x staged (328), at 1.5x the hourly cost, so 2.4x cheaper per batch. The step still waits 25 ms per batch, so more feeders would still help.
- **GNN (fixed size) loses with remote feeders on one GPU host:** local native loading already outruns the training step (staging wait 0.06 ms); remote feeders cut the training rate 23-26% because each rank decodes 8-16 streams under the GIL (F39). Staged load rate: local 420, Ray 283, colocated 227.
- **GPU utilization stays at 15-48%** for both models whatever the loading; the small models are launch-bound, so utilization does not show whether the data path keeps up (F41).
- **Feeder cost follows the workload:** sequence producers keep 16-vCPU feeders 63-84% busy; GNN producers use 3-6 cores per feeder. Memory is ~0.7-0.9 GB per producer (F46).
- **Cold start:** EC2 at M took 124 s to ready (boot, 2.6 GB environment, index fetch); Ray on warm nodes 29 s; the colocated subprocess feeder 27 s (16 producers starting on the rank host).

## Infrastructure and credentials

- Rank 0 ran under a dedicated instance profile (`arch04-proto-launcher`: EC2 run/terminate/tag on `purpose=arch04-proto` resources, `Describe*`, `iam:PassRole` on the feeder and its own role, S3 on the bucket, SSM); feeders and Ray workers under `arch04-proto-node` (S3 on the bucket, SSM). No user credentials or SSH keys were copied to any host; access was over SSM. `ray up` ran from the GPU host with a throwaway key pair, head m6i.xlarge plus two i4i.4xlarge workers advertising `feeder_host: 1`; the GPU host joined with 0 CPUs (proto/ray-cluster.yaml documents both).
- The sequence model's calendar constant was CPU-only (`e2e/flows/hm_pragma.py`); fixed to follow the batch's device.

# Stage 4: notebook sessions (NB-a, NB-b)

One notebook, proto/notebooks/pragma_lifecycle.ipynb, run headless with papermill; only the parameters differ. Executed copies: [NB-a](notebooks/pragma_lifecycle.ipynb), [NB-b](notebooks/pragma_lifecycle_nb_b.ipynb).

    papermill pragma_lifecycle.ipynb out.ipynb -p CLUSTER '{"kind": "subprocess"}' -p FEEDERS 1 -p PRODUCERS 16 -p CHANNEL shm -p PRETRAIN_STEPS 800 -p FINETUNE_STEPS 400 -p VAL_STEPS 150
    papermill pragma_lifecycle.ipynb out.ipynb -p CLUSTER ec2.json -p FEEDERS 2 -p PRODUCERS 16 -p CHANNEL tcp ...

The kernel starts the runtime once, then prepares and materializes every plan on the owner feeder. Each training cell spawns 4 rank processes (`spawn_ranks`, one per GPU, NCCL, DDP); they attach to the kernel's feeders and adopt its task, and stage batches on their GPU (`DeviceStaging`). The cells:

1. start the runtime;
2. the PRAGMA-style contract: H&M size M, token-capped batches (up to 256 customers, `max_tokens=2048` history tokens, scheme A, chunks of 8), targets masked values (price, channel), next article (a causal branch over the last 48 articles) and a customer segment (contrastive);
3. the byte-identical check (below);
4. pretraining: masked value + next token + 0.1 x contrastive, the package's objectives (global means under DDP), 800 steps per rank;
5. fine-tuning on a new plan over the same index: the pretrained bound contract with "buys next week" as the label; encoder frozen, LoRA rank 8 and a two-class head; 400 steps per rank, then val AUROC over 150 batches per rank; the same with a randomly initialized encoder as the no-pretraining baseline;
6. batch inference over all 200,000 test anchors in inference mode, one Parquet per rank;
7. shutdown.

Hosts: rank host **g4dn.12xlarge** (4 x T4 16 GB, 48 vCPU, $3.91/h; g5.12xlarge had no capacity, FINDINGS F55), Deep Learning Base OSS Nvidia Driver AMI (Ubuntu 22.04), torch 2.12.0+cu130. NB-b feeders: 2 x i4i.4xlarge ($1.37/h each), Ubuntu 22.04, the stage-2 environment, index from the S3 store. One AZ (us-west-2c).

## Per cell

Batches/s is steady state summed over 4 ranks; rank wait is the step's wait for the next staged batch (F41), averaged over ranks; GPU utilization is `nvidia-smi` every 100 ms per GPU during the pass; rank startup is kernel spawn to tasks adopted in the slowest rank, included in the cell's wall time.

| Cell | NB-a wall | NB-a b/s | NB-a wait ms | NB-a GPU % | NB-b wall | NB-b b/s | NB-b wait ms | NB-b GPU % | Feeders |
|---|---|---|---|---|---|---|---|---|---|
| start runtime | 3.5 s | | | | 111.7 s (EC2 boot) | | | | launched (once) |
| prepare + materialize pretraining plan | 48.9 s | | | | 53.7 s | | | | reused |
| byte-identical check (3 batches x 4 ranks) | 63.7 s | | | | 65.3 s | | | | reused |
| pretrain, 800 steps/rank | 41.7 s | 125.4 | 0.07 | 52.2 | 41.3 s | 129.5 | 0.37 | 53.5 | reused |
| prepare + materialize fine-tune plan | 23.1 s | | | | 30.9 s | | | | reused |
| fine-tune (pretrained), 400 steps/rank | 34.8 s | 174.1 | 12.82 | 45.8 | 34.3 s | 186.0 | 13.98 | 48.5 | reused |
| fine-tune (no pretraining), 400 steps/rank | 26.7 s | 185.7 | 0.33 | 49.1 | 27.4 s | 176.8 | 0.85 | 48.0 | reused |
| inference, 1,035 batches/rank | 50.9 s | 393.4 | 3.51 | 17.1 | 56.3 s | 471.4 | 3.14 | 20.3 | reused |
| shutdown | 0.1 s | | | | 0.5 s; instances gone from `find` 2.7 s later | | | | released |

Rank startup was 13.7-13.8 s in every training cell of both runs (F48). The first pass over the fine-tune task waited 12.8-14.0 ms per batch with a 5.7-6.1 s first batch; the second pass over the same task 0.3-0.9 ms and 0.7-0.9 s (F52).

**Feeders reused:** the feeder table after every cell shows the same feeder pids and session from start to shutdown in both runs; `open_plan` was called once per plan (2), `materialize` once per task (3: pretraining, fine-tuning, inference), nothing was launched after the first cell. In NB-b the index was published by the owner and fetched by the replica once per plan (F51).

## Byte-identical check

The spawned ranks saved their first 3 batches of epoch 0 as delivered (before device staging); the kernel built the same rank's batches under a nested `Runtime.local()` from a local plan over the same index and compared them with `proto.gate.assert_identical` (every tensor's dtype, shape and bytes, every metadata field, key order) plus task fingerprints: **12 batches over 4 ranks identical** in NB-a and in NB-b. Beyond that, NB-a and NB-b produced identical loss curves and metrics to 4 decimals (F53).

## Losses and metrics

| | NB-a | NB-b |
|---|---|---|
| pretraining, first to last 25-step window: masked value / next article / contrastive | 12.557 -> 0.795 / 25.406 -> 8.094 / 4.700 -> 3.304 | identical |
| fine-tune loss, pretrained / baseline | 0.392 -> 0.289 / 0.347 -> 0.288 | identical |
| val AUROC, pretrained / no pretraining | 0.8354 / 0.8359 | identical |
| test AUROC (200,000 anchors, generator's labels) | 0.8348 | identical |

Pretraining losses fall in every objective. Pretraining did not help the downstream task at this budget (800 pretraining steps, 400 fine-tuning steps, a 64-wide encoder): the frozen random encoder with LoRA and a head matches it, so the label is learnable from shallow features; the lifecycle, not the model, is the point here.

## What the numbers say

- **F4 is resolved by building it:** the kernel leads and ranks follow with a handle; one feeder set, one index and the kernel's plans serve every cell (F47).
- **Both runs are GPU-bound on T4:** rank wait under 0.4 ms per batch while training, so colocated and remote feeders train at the same rate; NB-b adds 112 s of cold start and $2.74/h (F56). On this host the notebook's own costs dominate: rank spawn 14 s per cell (F48), plan materialize 23-54 s, first-pass warm-up (F52).
- **Cost:** GPU host up 32 min for setup and four runs (a first NB-a/NB-b pair, superseded by a rerun with the final code), ~$2.10; two feeders for ~8 min per NB-b run.

## Infrastructure and credentials

- The GPU host ran under `arch04-proto-nb-launcher` (EC2 run/terminate/tag on `purpose=arch04-proto`, `Describe*`, `iam:PassRole` on the feeder role, S3 on the bucket's `nb/` prefix and read on `bundle/`, SSM); feeders under `arch04-proto-nb-node` (S3 as above, SSM). Feeders fetched the environment with their instance profile (awscli in the bootstrap), not presigned URLs (F42). Access was SSM only; no user credentials or keys were copied to a host. All instances, both roles and profiles, and the `nb/` prefix were deleted afterwards.
- After the stage-4 changes, on devapp_dk: `python -m pytest tests -q` -> 2968 passed, 3 skipped (adds `test_spawned_ranks_adopt_the_leaders_task`); `python -m pytest proto/test_gate.py -q` -> 34 passed.
