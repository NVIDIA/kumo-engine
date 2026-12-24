# `marketplace_omnisage` — OmniSage Mode B + Roofline SoL + Standalone Query Tower + `cuVS` ANN Benchmark Suite

Designed to drop directly into `packages/experimental/kumo-pytorch/benchmarks/marketplace_omnisage/` as PR 5 on `kumo-engine`, targeting the deterministic sharded `marketplace` dataset (`/mnt/localssd/marketplace-gen/data/{smoke,dev}` up to `10tb` on S3).

---

## Module Layout

| File | Responsibility |
|---|---|
| `roofline.py` | Hardware presets (`A10G`, `L40S`, `g7e` RTX PRO 6000 BW `467.8 TFLOPS / 1.597 TB/s`, `H100`, `i7ie.48xlarge` `200 Gbps / 5.2M HW / 3.5M pread / 1.35M mmap`), analytical Mode B FLOPs/HBM/GPU SoL/Dataloader SoL calculator, and non-blocking 5-timer `RooflineProfiler` (2-step deferred `torch.cuda.Event` ring buffer + JSONL). |
| `contract.py` | Exact `kumo.pytorch.api` (`99317d8a5` + `proto/arch-04`) `DataSchema`, `NeighborhoodSpec` (`WalkSample` on `copurchase` + point-in-time degree `node_values`), 3 Mode B `DataLoaderSpec` contracts, temporal anchor builders, and a cleanly separated `ParquetModeBSanityLoader` for standalone local validation. |
| `model.py` | `MarketplaceOmniSage` (`f_prod` 1-layer SDPA Transformer `d=768, 12h, FFN=3072 -> D=256` with zero-argsort `rank` scatter, unique-node neighbor projection, `--cls-only` fast toggle, and `torch.compile` support; `g_img`/`g_txt` 4-layer 1024-d MLPs; `T` 4-layer causal SDPA User Transformer `d=512, 4h, FFN=2048`; DDP-synchronized `CountMinSketch`; fused FP32 direct + chunked softmax; DDP `all_gather` negatives with local grad; `is_padding` filter; empty future-batch NaN guard; `--mode A` history-no-grad toggle) + zero-Kumo `export_serving_artifacts()`. |
| `batch_infer.py` | Offline daily batch inference (`f_prod` over DiskGraph `v5` `inference=True`, local or disaggregated SSD-less feeders) streaming L2-normalized `(N, 256) fp16` product embeddings directly to flat `mmap` (`products_emb.fp16` + `prod_ids.npy` + `market_masks.npy`), logging throughput and 750M-SKU `g7e` extrapolations, with clean zero-Kumo subprocess handoff to `ann_serve.py`. |
| `ann_serve.py` | Standalone decoupled serving benchmark (zero Kumo/DiskGraph imports) consuming `batch_infer.py`'s `products_emb.fp16` + exported `UserQueryTower` (`T`) & `ContentQueryTower` (`g`); NVIDIA `cuVS` (`ivf_pq` / `cagra` + GPU bitset pre-filter), `faiss` (`IVF-PQ` / `FlatIP`), pure-PyTorch GPU `TorchIVFIndex`, and exact PyTorch GPU cosine oracle; `mmap` flat `(N, 256) fp16` store (`512 B/SKU`) for `<1 ms` history gather + Stage-2 top-1,000 rerank + mid-day cold-start `g(content)` upserts + 64-bit market bitmask filtering + live English CLIP search queries. |
| `train.py` | Unified single-GPU (A10G) and `torchrun` DDP (`g7e`) training & Roofline diagnostic CLI. |

---

## Quickstart Commands

### 1. Local A10G `dev` Runs (Mode B vs. Mode A & `--cls-only`)

```bash
PYTHONPATH=/mnt/localssd/omni-stack/pr5-staging \
/mnt/localssd/fm-cdc-venv/bin/python -m marketplace_omnisage.train \
  --rung dev \
  --dataset-dir /mnt/localssd/marketplace-gen/data/dev \
  --mode B \
  --b-pair 256 --b-feat 256 --b-seq 64 --seq-len 64 --top-k 50 \
  --dtype bf16 --hardware a10g --feeder-preset local_nvme \
  --steps 20 --warmup-steps 3 \
  --output-dir /tmp/omnisage_dev_modeB \
  --eval-ann

# Fast --cls-only Mode B ablation
PYTHONPATH=/mnt/localssd/omni-stack/pr5-staging \
/mnt/localssd/fm-cdc-venv/bin/python -m marketplace_omnisage.train \
  --rung dev --mode B --cls-only --dtype bf16 \
  --steps 20 --warmup-steps 3 --output-dir /tmp/omnisage_dev_modeB_cls

# Mode A (--history-no-grad) ablation
PYTHONPATH=/mnt/localssd/omni-stack/pr5-staging \
/mnt/localssd/fm-cdc-venv/bin/python -m marketplace_omnisage.train \
  --rung dev --mode A --dtype bf16 \
  --steps 20 --warmup-steps 3 --output-dir /tmp/omnisage_dev_modeA
```

### 2. Disaggregated `i7ie.48xlarge` Feeder Sweep (`1 -> 2 -> 4` Feeders on AWS `g7e` DDP)

Create a `proto/arch-04` runtime config JSON (`feeder_sweep_N.json`), e.g.:
```json
{
  "cluster": {
    "kind": "endpoints",
    "replicas": 2,
    "urls": ["flight://i7ie-feeder-0:50051", "flight://i7ie-feeder-1:50051"]
  },
  "producers_per_feeder": 8,
  "prefetch": "8Gi",
  "channels": ["flight", "tcp"]
}
```

Launch multi-GPU `torchrun` DDP across `1 -> 2 -> 4` feeders:
```bash
for N_FEEDERS in 1 2 4; do
  torchrun --nproc_per_node=8 -m marketplace_omnisage.train \
    --rung 10tb \
    --dataset-dir s3://kumo-omnisage/marketplace-10tb \
    --loader kumo \
    --runtime-config configs/feeder_sweep_${N_FEEDERS}.json \
    --hardware g7e --feeder-preset i7ie.48xlarge --n-feeders ${N_FEEDERS} \
    --storage-mode v5_split_pread \
    --mode B --cls-only --compile --dtype bf16 \
    --b-pair 1024 --b-feat 512 --b-seq 256 --seq-len 64 --top-k 50 \
    --steps 200 --warmup-steps 20 \
    --output-dir runs/g7e_8gpu_${N_FEEDERS}feeders
done
```

### 3. Separate-Instance `cuVS` / FAISS ANN Serving Benchmark

```bash
# On a cuVS-enabled GPU serving host (auto-selects cuvs_ivf_pq -> faiss -> torch_ivf):
PYTHONPATH=/mnt/localssd/omni-stack/pr5-staging \
/mnt/localssd/fm-cdc-venv/bin/python -m marketplace_omnisage.ann_serve \
  --dataset-dir /mnt/localssd/marketplace-gen/data/dev \
  --artifact-dir /tmp/omnisage_dev_modeB/serving_artifacts \
  --backend auto \
  --max-products 100000 \
  --num-queries 256 \
  --rerank-k 1000 \
  --output-json /tmp/omnisage_dev_modeB/ann_eval.json

# Explicitly benchmark cuVS CAGRA or FAISS IVF-PQ:
python -m marketplace_omnisage.ann_serve --backend cuvs_cagra --dataset-dir /mnt/localssd/marketplace-gen/data/dev
python -m marketplace_omnisage.ann_serve --backend faiss_ivf_pq --dataset-dir /mnt/localssd/marketplace-gen/data/dev
```
