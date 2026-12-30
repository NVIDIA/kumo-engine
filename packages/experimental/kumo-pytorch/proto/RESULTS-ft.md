# Prototype results: stage 5, fault drills

devapp_dk (g4dn.8xlarge, 32 vCPU, CPU only), Python 3.14, torch 2.12 (CPU), gloo. Branch proto/arch-04-ft (from proto/arch-04 at fde6c682). Commands from packages/experimental/kumo-pytorch with a separate workspace .venv (`~/scratch/ke-arch04-ft`). Findings: FINDINGS-ft.md.

## Setup

`python -m pytest proto/test_drills.py -q` (18 drills with the notebook ones, about 11 minutes; `KUMO_DRILL_REPORT=<file>` writes one JSON row per drill).

- **Job:** `proto/drill_script.py` under `torchrun` (c10d rendezvous, `--rdzv-id` = the job id), W = 2. Two shuffled epochs, a simulated 0.2 s training step, a checkpoint (epoch, batches taken, the iterator's `state_dict`) after every batch; a restarted rank resumes from it.
- **Feeders:** subprocess launcher, 2 feeders x 2 producers (K = 4), TCP, roster in a `file://` artifact store, `prefetch="1"` (about two batches in flight per stream, so a strike lands mid-pass).
- **Workloads:** H&M size xs, batch size 8 (100 batches per rank over the two epochs): GNN (fixed size, striped) and the PRAGMA-style sequence contract with `max_tokens=2048` under scheme A (dealt chunks of 2 x 8 anchors).
- **Policy:** `FaultPolicy(lease_grace="20s", suspect_window="10s", strikes=3, heartbeat="0.5s", rpc_timeout="1s", hedge_after="2s")`.
- **Strike:** once rank 0 has taken 10 batches of epoch 0.
- **Check:** every rank's 100 batches compared byte for byte (tensor dtype, shape and bytes, metadata, key order, fingerprints, fitted state) with the same script under `Runtime.local()`, uninterrupted, as the gate does.
- **Times** are on one clock (events from the leader, the ranks and the harness in one log), from the strike. "Extra wait" is the longest a rank waited for a batch after the strike, beyond its usual step.

## Drills (tiers 0 and 1)

| Drill | Workload | What happened | Recovery | Identical |
|---|---|---|---|---|
| Close one stream's socket on each rank | GNN | each rank reconnected to the same producer and re-asked from its position | extra wait 0.02 s | 200/200 batches |
| | sequence | same | 0.04 s | 200/200 |
| SIGKILL one producer (slot 1, its feeder alive) | GNN | both ranks rerouted that stream to slot 0; the leader saw 1 of 2 producers alive, struck 3 times, drained, fenced and replaced slot 1 (incarnation 2) | reroute 2.0 s, replaced 5.9 s, extra wait 0.03 s | 200/200 |
| | sequence | same | reroute 1.4 s, replaced 4.5 s, 0.04 s | 200/200 |
| SIGKILL one feeder process | GNN | the leader saw the exit and replaced slot 1 at once; ranks rerouted its two streams; from epoch 1 every rank streamed from the replacement | reroute 2.2 s, replaced 3.5 s, 0.03 s | 200/200 |
| | sequence | same | reroute 1.4 s, replaced 4.0 s, 0.04 s | 200/200 |
| SIGSTOP a feeder and its producers; SIGCONT after its replacement (stop "lost", as for a partitioned host) | GNN | suspect on the first missed heartbeat, replaced after 3; ranks hedged after `hedge_after` and excluded the paused feeder; the resumed zombie refused a stream at the current generation (`FencedError`), and the reconcile loop stopped it | suspect 1.5 s, hedged 3.8 s, replaced 7.9 s, zombie gone 0.1 s after SIGCONT; extra wait 2.0 s | 200/200 |
| | sequence | same | suspect 1.5 s, hedged 3.0 s, replaced 8.0 s, zombie gone 2.5 s; 2.0 s | 200/200 |
| Rank 1 can't reach slot 1 (its connections dropped and refused); rank 0 can | GNN | rank 1 alone rerouted and reported; the leader, still reaching slot 1, ruled a path fault and replaced nothing; rank 0 kept using slot 1 | leader verdict 0.5 s, extra wait 0.03 s | 200/200 |
| | sequence | same | 0.5 s, 0.03 s | 200/200 |
| SIGKILL rank 0 mid-epoch; torchrun (`--max-restarts=1`) restarts both ranks | GNN | the new rank 0 read the roster, found both feeders by `job_id` within their lease, wrote generation g + 1, reset their sessions and adopted both (nothing launched); ranks resumed from their checkpoints | leader back 3.1-3.3 s, extra wait 3.6-3.7 s (3 runs) | 200/200, 3 runs |
| | sequence | same | 3.2-3.4 s, 3.6-3.8 s (4 runs) | 200/200, 4 runs |
| SIGKILL torchrun and both ranks; run the job again | GNN | as above, from a fresh torchrun | leader back 4.2-4.5 s, extra wait 4.7-4.8 s (4 runs) | 200/200, 4 runs |
| | sequence | same | 4.3-4.5 s, 4.8-4.9 s (4 runs) | 200/200, 4 runs |

- **Every drill's batches were byte-identical** to the uninterrupted local run on both ranks, including the restarts (checkpointed batches plus the resumed rest).
- **Reroutes cost almost no training time** when a feeder or producer dies: the failed stream is noticed when the rank next needs it, and its batches come from another producer from the exact position while the other streams' prefetched batches cover the gap.
- **A paused feeder costs `hedge_after`** (2 s here) once per rank: nothing errors, so only the stall timer notices.
- **Replacement takes 3.5-8 s** on one box: detection (immediate for an exit, 3 heartbeats for a strike), then feeder start (about 3 s) and rejoining the open plan and task. Ranks don't wait for it.
- **Restarts:** re-adoption avoided a relaunch every time (6/6 rank-0 kills, 8/8 job kills across the runs). The first rank-0 GNN run, before the drill script prefixed its process group's store by restart attempt, hung in gloo setup after the restart (F-FT11); the static-rendezvous variant failed the same way before that.

## Under a notebook kernel (after merging with stage 4)

The same script with `KUMO_DRILL_NOTEBOOK=2`: one process is the kernel and leader (starts the runtime, prepares, materializes, reconciles), and `spawn_ranks` runs W = 2 ranks that `attach` and `adopt` its task. Same feeders, policy, strike and check (F-FT15).

| Drill | Workload | What happened | Recovery | Identical |
|---|---|---|---|---|
| SIGKILL one feeder process | GNN | the kernel replaced slot 1 (incarnation 2); both spawned ranks read the new generation from the kernel's follower store and streamed from the replacement in epoch 1 | replaced 4.6 s, extra wait 0.03 s | 200/200 |
| | sequence | same | replaced 4.8 s, 0.04 s | 200/200 |
| Spawned rank 1 can't reach slot 1 | GNN | rank 1 rerouted and reported (as rank 2); the kernel ruled a path fault and replaced nothing | leader verdict 0.9 s, extra wait 0.04 s | 200/200 |
| | sequence | same | 0.4 s, 0.03 s | 200/200 |

## The feeder-kill drill through the Ray launcher

`python proto/ray_drill.py --root <xs workload> --out <dir> --store s3://<bucket>/ft/store`, once, sequence workload, same job, policy and strike as above.

- **Cluster:** a Ray 2.60.1 head on devapp_dk with 0 CPUs (the ranks' node), and 2 x c6i.2xlarge workers (8 CPUs each) started by hand with `ray start` from user data, tagged `purpose=arch04-proto`, with a role scoped to the store's prefix. Not `ray up`: devapp_dk's role can't pass an instance role (F36), so the workers were launched from a workstation and fetched the environment from devapp_dk over the VPC. Feeders are detached named actors (RayLauncher, unchanged).
- **Strike:** a Ray task pinned to slot 1's node SIGKILLed the feeder process; its actor's `run` returned and the actor exited.

| What happened | Recovery | Identical |
|---|---|---|
| `alive` (the actor's finished `run`) reported the exit; the leader fenced slot 1 (roster generation 3 in S3, conditional create) and launched actor `...1.2`, which fetched the index from the store, rejoined the open plan and task and served; ranks rerouted both of slot 1's streams to slot 0; `release` stopped every actor (none left by name) | reroute 2.2 s, replaced 7.1 s, extra wait 0.03 s | 200/200 batches |

The replacement landed on the same node as the dead feeder: `Resources` has no anti-affinity (F28's placement field), so "avoid the failed node" (Sketch §2.4) isn't available through this launcher yet.

Everything launched for this drill was removed afterwards: both workers terminated (and the four from two earlier attempts whose bootstrap failed), the instance profile and role `arch04-proto-ft` deleted, the store and bundle prefix deleted, the Ray head stopped.

## Gate and package suite

After the stage-5 changes: `python -m pytest proto/test_gate.py -q` -> 34 passed in 6m04s; `python -m pytest tests -q` -> 2967 passed, 3 skipped. The first gate run failed the three in-process cases: producers hosted in the rank have no lease, so they refused the rank's generation; in-process streams now carry none.

After merging with stage 4 (proto/arch-04, workspace `~/scratch/ke-arch04`): `python -m pytest tests -q` -> 2968 passed, 3 skipped; `python -m pytest proto/test_gate.py -q` -> 34 passed; `python -m pytest proto/test_drills.py -q` -> 18 passed.
