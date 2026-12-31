# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Marketplace OmniSage Mode B + Analytical Roofline SoL + Standalone Query Tower + cuVS ANN Suite."""

from .ann_serve import (
    MMapFP16VectorStore,
    create_ann_backend,
    detect_available_backends,
    format_ann_report,
    run_ann_serving_benchmark,
)
from .contract import (
    ModeBBatch,
    ParquetModeBSanityLoader,
    build_mode_b_anchors,
    copurchase_neighborhood_spec,
    create_runtime_context,
    feature_dataloader_spec,
    kumo_omnisage_api_available,
    make_synthetic_mode_b_batch,
    marketplace_dataset,
    marketplace_schema,
    pair_dataloader_spec,
    sequence_dataloader_spec,
    unpack_kumo_graph,
)
from .batch_infer import (
    format_batch_infer_report,
    run_offline_batch_inference,
    run_zero_kumo_ann_handoff,
)
from .model import (
    ContentQueryTower,
    CountMinSketch,
    MarketplaceOmniSage,
    MarketplaceOmniSageConfig,
    ProductEntityEmbedder,
    UserQueryTower,
    build_optimizer,
    load_content_query_tower,
    load_omnisage_checkpoint,
    load_user_query_tower,
    sampled_softmax,
    save_omnisage_checkpoint,
)
from .roofline import (
    FEEDER_PRESETS,
    GPU_PRESETS,
    FeederHardwarePreset,
    GPUHardwarePreset,
    ModeBWorkloadConfig,
    RooflineProfiler,
    RooflineReport,
    compute_mode_b_roofline,
    get_feeder_preset,
    get_gpu_preset,
)

__all__ = [
    # Roofline & Profiler
    "GPU_PRESETS",
    "FEEDER_PRESETS",
    "GPUHardwarePreset",
    "FeederHardwarePreset",
    "ModeBWorkloadConfig",
    "RooflineReport",
    "RooflineProfiler",
    "compute_mode_b_roofline",
    "get_gpu_preset",
    "get_feeder_preset",
    # Contract & Data
    "ModeBBatch",
    "ParquetModeBSanityLoader",
    "kumo_omnisage_api_available",
    "marketplace_schema",
    "marketplace_dataset",
    "copurchase_neighborhood_spec",
    "pair_dataloader_spec",
    "feature_dataloader_spec",
    "sequence_dataloader_spec",
    "unpack_kumo_graph",
    "build_mode_b_anchors",
    "create_runtime_context",
    "make_synthetic_mode_b_batch",
    # Model & Serving Breakout
    "MarketplaceOmniSageConfig",
    "MarketplaceOmniSage",
    "ProductEntityEmbedder",
    "ContentQueryTower",
    "UserQueryTower",
    "CountMinSketch",
    "sampled_softmax",
    "build_optimizer",
    "save_omnisage_checkpoint",
    "load_omnisage_checkpoint",
    "load_user_query_tower",
    "load_content_query_tower",
    # Offline Daily Batch Inference
    "run_offline_batch_inference",
    "format_batch_infer_report",
    "run_zero_kumo_ann_handoff",
    # ANN Serving Benchmark
    "MMapFP16VectorStore",
    "detect_available_backends",
    "create_ann_backend",
    "run_ann_serving_benchmark",
    "format_ann_report",
]
