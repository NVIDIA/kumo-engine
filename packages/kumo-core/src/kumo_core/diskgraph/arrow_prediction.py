# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build Arrow prediction columns for binary classification."""

import pyarrow as pa
import torch

from kumo_core.diskgraph.arrow_keys import KeyArray


def seed_keys(values: KeyArray, count: int) -> KeyArray:
    """Select seed keys without retaining an oversized sampled-node buffer.

    Args:
        values: All sampled-node keys, in seed-first order.
        count: Number of seed keys required by output.

    Returns:
        Seed keys; Arrow slices with oversized backing buffers are compacted.
        Legacy NumPy keys retain their existing slicing behavior.

    Raises:
        ValueError: If count is negative or exceeds the available keys.
    """
    if not 0 <= count <= len(values):
        raise ValueError("Seed key count must be within the sampled-node key count")
    selected = values[:count]
    if isinstance(selected, (pa.Array, pa.ChunkedArray)) and (
        selected.get_total_buffer_size() > max(1, selected.nbytes * 2)
    ):
        chunks = (
            selected.chunks if isinstance(selected, pa.ChunkedArray) else [selected]
        )
        return pa.concat_arrays(chunks) if chunks else pa.array([], type=selected.type)
    return selected


def binary_prediction_table(
    base: pa.Table,
    predictions: torch.Tensor,
    probabilities: torch.Tensor,
    *,
    binary_labels: bool = True,
) -> pa.Table:
    """Append decoded binary predictions and scores without a DataFrame.

    Args:
        base: Arrow seed keys and output metadata, one row per prediction.
        predictions: Decoded Boolean tensor of shape ``(rows,)``.
        probabilities: Scores of shape ``(rows, 2)``, ordered false then true.
        binary_labels: Whether to emit labels rather than nullable placeholders.

    Returns:
        Table sharing base buffers, with TARGET_PRED, False_PROB, and True_PROB.

    Raises:
        ValueError: If tensor shapes do not match the base row count.
        TypeError: If predictions are not Boolean or scores are not floating point.
    """
    if predictions.shape != (base.num_rows,) or probabilities.shape != (
        base.num_rows,
        2,
    ):
        raise ValueError("Binary predictions and scores must match the seed row count")
    if predictions.dtype != torch.bool or not probabilities.is_floating_point():
        raise TypeError("Binary predictions must be Boolean and scores floating point")
    labels = predictions.detach().cpu().numpy()
    scores = probabilities.detach().cpu().numpy()
    return (
        base.append_column(
            "TARGET_PRED",
            pa.array(labels, type=pa.bool_())
            if binary_labels
            else pa.nulls(base.num_rows, type=pa.bool_()),
        )
        .append_column("False_PROB", pa.array(scores[:, 0]))
        .append_column("True_PROB", pa.array(scores[:, 1]))
    )
