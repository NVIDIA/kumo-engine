# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolate a deliberately invalid COO batch from the parent CUDA test context."""

import sys

import torch
from kumo_core.modeling.gnn.hetero import ForeignKeyToPrimaryKeyConv

if __name__ == "__main__":
    sources, source, target = map(int, sys.argv[1:])
    features = torch.ones((sources, 7), device="cuda")
    edges = torch.tensor([[source], [target]], device="cuda")
    layer = ForeignKeyToPrimaryKeyConv(7, 3, ["sum", "mean", "max"]).cuda()
    layer(features, torch.empty((2, 0), device="cuda"), edges)
    torch.cuda.synchronize()
