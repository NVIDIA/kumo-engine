# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay one typed root trace through native DiskGraph and the Kumo columnar loader."""

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import kumo.settings
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from kumo.pytorch import api
from tests.e2e.atg_backends import backend_batches


def _stage_trace(trace, directory, sampler, entity, dtype, timed):
    """Resolve misses in chunks before binding the native AnchorTable (known keys only)."""
    file = pq.ParquetFile(trace)
    columns = ["entity_id"] + (["cutoff"] if timed else [])
    has_oracle = "expected_neighbors" in file.schema_arrow.names
    read_columns = columns + (["expected_neighbors"] if has_oracle else [])
    schema = pa.schema([file.schema_arrow.field(name) for name in columns])
    path = directory / "anchors.parquet"
    oracle = directory / "expected.i64"
    missing = 0
    with pq.ParquetWriter(path, schema) as writer, oracle.open("wb") as counts:
        for batch in file.iter_batches(columns=read_columns, batch_size=32768):
            keys = batch["entity_id"]
            if keys.null_count or (timed and batch["cutoff"].null_count):
                raise ValueError("trace contains a null root or cutoff")
            resolved = sampler.lookup_node_ids(entity, pc.cast(keys, dtype, safe=True))
            known = pc.is_valid(pa.array(resolved, type=pa.uint64()))
            missing += batch.num_rows - pc.sum(known).as_py()
            if has_oracle:
                expected = batch["expected_neighbors"]
                if not pa.types.is_integer(expected.type) or expected.null_count:
                    raise ValueError("expected_neighbors must contain non-null integer counts")
                expected = pc.cast(expected, pa.int64())
                if pc.any(pc.less(expected, 0)).as_py():
                    raise ValueError("negative expected_neighbors")
                if pc.any(pc.not_equal(pc.filter(expected, pc.invert(known)), 0)).as_py():
                    raise ValueError("missing roots must have zero expected_neighbors")
                pc.filter(expected, known).to_numpy().tofile(counts)
            writer.write_batch(batch.select(columns).filter(known))
    total = file.metadata.num_rows
    expected = (
        np.memmap(oracle, dtype=np.int64, mode="r") if has_oracle and total > missing else None
    )
    return path, total, missing, expected


def _measure(task, backend, batch_size, target, seed, roots, expected, same_type):
    latencies = []
    digest = hashlib.sha256()
    offset = neighbors = empty = 0
    start = perf_counter()
    batches = iter(backend_batches(task, backend, batch_size, seed, target))
    for size, owners in batches:
        latencies.append(perf_counter() - start)
        counts = np.bincount(np.asarray(owners, dtype=np.intp), minlength=size)
        if len(counts) != size:
            raise ValueError("target node owner outside replay batch")
        if same_type:
            counts -= 1  # One root occurrence per owner is included in the native node buffer.
            if np.any(counts < 0):
                raise ValueError("missing seed occurrence in sampled graph")
        if expected is not None and not np.array_equal(counts, expected[offset : offset + size]):
            raise ValueError(
                f"{backend} neighbor counts disagree with oracle at batch offset {offset}"
            )
        digest.update(counts.astype("<i8", copy=False))
        empty += int(np.count_nonzero(counts == 0))
        neighbors += int(counts.sum())
        offset += size
        start = perf_counter()
    if offset != roots:
        raise ValueError(f"{backend} replayed {offset} of {roots} in-graph roots")
    seconds = sum(latencies)
    return dict(
        backend=backend,
        batches=len(latencies),
        roots=roots,
        empty_roots=empty,
        neighbors=neighbors,
        seconds=seconds,
        roots_per_second=roots / seconds,
        neighbors_per_second=neighbors / seconds,
        batch_p50_ms=float(np.percentile(latencies, 50) * 1000),
        batch_p99_ms=float(np.percentile(latencies, 99) * 1000),
        count_sha256=digest.hexdigest(),
    )


def replay(root, scratch, *, target_table, batch_size=64, threads=1, repeats=3, warmups=1, seed=0):
    if min(batch_size, threads, repeats) < 1 or warmups < 0:
        raise ValueError("batch_size, threads and repeats must be positive; warmups must be >= 0")
    root, scratch = Path(root), Path(scratch)
    contract = api.DataLoaderSpec.from_json((root / "contract.json").read_text())
    dataset = api.Dataset(
        {t.name: api.Parquet(str(root / f"{t.name}.parquet")) for t in contract.schema.tables}
    )
    entity = contract.sample.entity.table
    graph = contract.batch.inputs.get("graph")
    if (
        set(contract.batch.inputs) != {"graph"}
        or not isinstance(graph.representation, api.Graph)
        or graph.representation.topology != "sampled"
    ):
        raise ValueError("replay requires one sampled graph input named 'graph'")
    tables = {t.name: t for t in contract.schema.tables}
    if target_table not in tables:
        raise ValueError(f"unknown target table {target_table!r}")
    previous = kumo.settings.scratch_dir()
    kumo.settings.configure(scratch_dir=scratch)
    try:
        engine = api.DiskGraphEngine(num_threads=threads, random_seed=seed)
    finally:
        kumo.settings.configure(scratch_dir=previous)
    trace = root / "trace.parquet"
    with trace.open("rb") as source:
        trace_sha = hashlib.file_digest(source, "sha256").hexdigest()
    with api.prepare(contract, dataset, engine) as plan, TemporaryDirectory(dir=scratch) as tmp:
        timed = contract.requires_anchor_time
        anchors, total, missing, expected = _stage_trace(
            trace,
            Path(tmp),
            plan._source._sampler,
            entity,
            tables[entity].columns[tables[entity].primary_key].to_arrow(),
            timed,
        )
        report = dict(
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
            ).strip(),
            platform=platform.platform(),
            contract=contract.fingerprint,
            trace_sha256=trace_sha,
            index_build_id=engine.index_build_id,
            root_table=entity,
            target_table=target_table,
            batch_size=batch_size,
            threads=threads,
            seed=seed,
            warmups=warmups,
            repeats=repeats,
            trace_roots=total,
            missing_roots=missing,
            runs=[],
        )
        if total == missing:
            return report
        table = api.AnchorTable(api.Parquet(str(anchors)), "entity_id", "cutoff" if timed else None)
        with plan.materialize(table) as task:
            baseline = None
            for iteration in range(warmups + repeats):
                order = ("native", "loader") if iteration % 2 == 0 else ("loader", "native")
                for backend in order:
                    run = _measure(
                        task,
                        backend,
                        batch_size,
                        target_table,
                        seed,
                        total - missing,
                        expected,
                        entity == target_table,
                    )
                    if baseline is None:
                        baseline = run["count_sha256"]
                    if run["count_sha256"] != baseline:
                        raise ValueError("per-root neighbor counts differ across replays")
                    if iteration >= warmups:
                        report["runs"].append(run)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="contract.json, trace.parquet and graph Parquet files"
    )
    parser.add_argument("--target-table", required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    output.write_text(json.dumps(replay(**args), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
