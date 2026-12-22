# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two observation points on the same materialized, single-rank graph replay."""

import pyarrow as pa


def backend_batches(task, backend, batch_size, seed, target_table):
    """Yield real root count and target-node owners; root occurrences are included."""
    empty = pa.array([], type=pa.uint32())
    if backend == "loader":
        for batch in task.batches(
            batch_size=batch_size, seed=seed, drop_last=False, output_format="columnar"
        ):
            nodes = batch.inputs["graph"].nodes.get(target_table)
            yield batch.batch_size, nodes.owners if nodes is not None else empty
        return
    if backend != "native":
        raise ValueError(f"unknown replay backend {backend!r}")

    # NativeAnchors.batches uses this same plan and includes public identity
    # columns even for node types without requested features. Measuring _iter
    # stops before the loader adapts the native records into ColumnarGraph.
    anchors = task._anchors
    source = anchors._source
    graph = task.contract.batch.inputs["graph"]
    neighborhood = task.contract.sample.neighborhoods[graph.source.name]
    plan, _ = source._sampling_plan(neighborhood)
    projections = {}
    for table in task.contract.schema.tables:
        names = [table.primary_key] if table.primary_key is not None else []
        fields = graph.representation.node_fields.get(table.name)
        if fields is not None:
            names.extend(use.field for use in fields.fields)
        projections[table.name] = list(dict.fromkeys(names))

    for stage in anchors._stages:
        for runtime in anchors._iter(
            stage, plan=plan, projections=projections, batch_size=batch_size, seed=seed
        ):
            owners = runtime.graphs["main"].batch_dict
            yield len(runtime.task.seed_node_ids), owners.get(target_table, empty)
