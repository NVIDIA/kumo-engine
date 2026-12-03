# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact batch previews for the retail walkthrough."""


def second_batch(batches):
    """Select the demo's second group of four anchors, which contains customer 5."""
    next(batches)
    return next(batches)


def show_gnn_batch_summary(batch):
    """Print the graph size and purchase labels in anchor order."""
    nodes = batch.inputs["graph"]["nodes"]
    node_counts = ", ".join(
        f"{len(nodes[name]['ids'])} {name}" for name in ("customers", "transactions", "articles")
    )
    purchased = batch.targets["purchased"]
    values = [
        value if valid else None
        for value, valid in zip(
            purchased["values"].tolist(), purchased["valid"].tolist(), strict=True,
        )
    ]
    print(f"Batch · {batch.batch_size} anchors")
    print(f"  Customers  {batch.metadata['entity_ids'].tolist()}")
    print(f"  Inputs     graph ({node_counts})")
    print(f"  Targets    purchased {values}")
