# MNMG on k8s: N = 4 feeder pods → W = 8 ranks on 2 GPU nodes

This demo shows feasibility, correctness and scale-out. It does not measure performance.

[train.py](train.py) is PRAGMA-style sequence pretraining: masked values, next article and contrastive segments. Batches hold up to 256 customers and up to 2048 history tokens, and are dealt globally under scheme A. The script is the same under every runtime. Only `--runtime-config` differs ([runtime.yaml](runtime.yaml), with the pod template [feeder-pod.yaml](feeder-pod.yaml)). The evidence lines come from [demo_checks.py](demo_checks.py).

## Setup

| What | Value |
|---|---|
| Cluster | A shared EKS dev cluster (k8s 1.33, IPv6 pod network). Namespace `arch04-proto`. Managed node groups tainted and labelled for the demo. |
| Trainers | 2 × **g4dn.12xlarge** (4 × T4 each). There was no **g5.12xlarge (A10G) capacity in us-west-2**: the node group failed with `InsufficientInstanceCapacity` in us-west-2a, 2b and 2c for about 27 minutes. |
| Trainer pods | One Indexed Job ([k8s/trainers.yaml](k8s/trainers.yaml)) with 2 pods, one per node. Each pod runs `torchrun --nnodes=2 --nproc-per-node=4` with NCCL. Global rank 0 leads the runtime and launches the feeders. |
| Feeders | 4 bare pods on 4 × i4i.4xlarge, 8 build workers each, Flight. Created by rank 0 through `Cluster.k8s`, in-cluster, with the trainer service account, which may only create and delete pods in the namespace ([k8s/setup.yaml](k8s/setup.yaml)). |
| Store | S3 bucket, reached through IRSA with access to that bucket only. The base index was committed by [k8s/seed.yaml](k8s/seed.yaml), as the ingest job would have done. Feeders fetch it by build ID. |
| Data | H&M, size S: 32,000 train anchors. Ingested once; data and index are baked into the image. |
| Image | ubuntu:22.04 plus a uv venv (torch 2.12.0+cu126), the package code and kubectl, pushed to a temporary ECR repo. |

```
torchrun --nnodes=2 --nproc-per-node=4 --node-rank=$JOB_COMPLETION_INDEX \
  --master-addr=arch04-train-0.arch04-train --master-port=29500 --rdzv-id=<run id> \
  proto/demos/mnmg_k8s/train.py --runtime-config /etc/kumo/runtime.yaml --data /opt/kumo-demo/hm --epochs 2
```

## Results (run `mnmg-bb6a85`)

### 1. Feeders launched by k8s

`kubectl get pods -o wide -L kumo.ai/job-id,kumo.ai/slot,kumo.ai/incarnation` from outside, during training:

```
arch04-train-0-fhqnx         1/1  Running  ip-10-0-18-226  (g4dn.12xlarge)
arch04-train-1-hplch         1/1  Running  ip-10-0-41-56   (g4dn.12xlarge)
kumo-feeder-mnmg-bb6a85-0-1  1/1  Running  ip-10-0-17-197  job-id mnmg-bb6a85  slot 0  incarnation 1
kumo-feeder-mnmg-bb6a85-1-1  1/1  Running  ip-10-0-42-41   job-id mnmg-bb6a85  slot 1  incarnation 1
kumo-feeder-mnmg-bb6a85-2-1  1/1  Running  ip-10-0-3-17    job-id mnmg-bb6a85  slot 2  incarnation 1
kumo-feeder-mnmg-bb6a85-3-1  1/1  Running  ip-10-0-12-103  job-id mnmg-bb6a85  slot 3  incarnation 1
```

Rank 0's view:

```
[demo] 1. feeder pods for job mnmg-bb6a85, launched by rank 0 through the k8s launcher:
[demo]    kumo-feeder-mnmg-bb6a85-0-1   ip-10-0-17-197...  Running  mnmg-bb6a85  0  1
[demo]    kumo-feeder-mnmg-bb6a85-1-1   ip-10-0-42-41...   Running  mnmg-bb6a85  1  1
[demo]    kumo-feeder-mnmg-bb6a85-2-1   ip-10-0-3-17...    Running  mnmg-bb6a85  2  1
[demo]    kumo-feeder-mnmg-bb6a85-3-1   ip-10-0-12-103...  Running  mnmg-bb6a85  3  1
[demo]    roster generation 2: slot 0 incarnation 1 at grpc+tcp://[2600:...:aac8::4]:44873, slot 1 incarnation 1 at
          grpc+tcp://[2600:...:756c::4]:42879, slot 2 incarnation 1 at grpc+tcp://[2600:...:dc47::4]:35717, slot 3 ...
```

### 2. Every rank took the same number of steps (W = 8)

```
[demo] 2. steps per rank (W = 8); padding batches in brackets:
[demo]    rank 0: epoch 0 65 [0], epoch 1 65 [0]
[demo]    rank 1: epoch 0 65 [0], epoch 1 65 [1]
[demo]    rank 2: epoch 0 65 [1], epoch 1 65 [1]
  ...     ranks 3-7: epoch 0 65 [1], epoch 1 65 [1]
[demo]    every rank took the same number of steps: yes
```

Each rank had at most one padding batch per epoch, as global dealing guarantees.

### 3. Byte-identical to `Runtime.local()`

Each rank rebuilt its own first 3 batches of epoch 0 in-process, with no feeders. The comparison covers every tensor's dtype, shape and bytes, metadata, key order and the task fingerprints.

```
[demo]    rank 0: 3 batches ✓ identical
[demo]    rank 1: 3 batches ✓ identical
  ...
[demo]    rank 7: 3 batches ✓ identical
```

### 4. Loss goes down

```
[demo] 4. training loss, mean per 10 steps (masked value + next article + 0.1 x contrastive):
[demo]    epoch 0: 51.660 24.663 19.321 16.446 14.556 12.963 12.174
[demo]    epoch 1: 11.403 10.718 10.062 9.591 9.189 8.891 8.832
[demo]    first window 51.660 -> last window 8.832: down
```

### 5. Clean shutdown

```
[demo] 5. after shutdown: 0 feeder pods labelled kumo.ai/job-id=mnmg-bb6a85
```

Watched from outside, every feeder pod went Running → Terminating → gone when the `with runtime:` block exited. Afterwards, `kubectl get pods -l app.kubernetes.io/name=kumo-feeder` returned `No resources found`.

## What it took

- **IPv6 pod networks.** The cluster gives pods IPv6 addresses only. A feeder now brackets an IPv6 address from `KUMO_ADVERTISE` and listens on `[::]`. The Flight and gRPC channels handle this; the `tcp` channel is still IPv4-only.
- **`RuntimeConfig` and `Cluster.k8s(pod_template=...)`**, as in the design.
  - `RuntimeConfig.load` reads YAML or JSON and rejects unknown settings.
  - Platform detail lives in the pod template: image, node selector, tolerations, anti-affinity and service account.
  - With no `context`, the launcher uses the pod's own service account (in-cluster).
- **Padding batch with no history.** In epoch 1, one rank's padding batch was a single customer with no purchases yet. `PretrainModel`'s causal branch failed on that length-0 sequence under `Runtime.local()` as well. The model now uses one empty slot instead.
- **Device plugin.** The cluster's existing NVIDIA device plugin served the GPU nodes, which carry the `nvidia.com/gpu.present` label and a toleration it accepts. Nothing was installed.

Before the GPU run, the same image and configuration also ran on CPU, with W = 2 in one pod on a feeder node and 4 feeders over IPv6. All five checks passed there too.

`pytest proto/test_gate.py`: 34 passed. `pytest proto/test_drills.py`: 18 passed.

Everything created for the run was deleted afterwards: node groups, namespace, ECR repo, S3 bucket and IAM role.
