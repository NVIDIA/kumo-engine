#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic shared-parent label benchmark; no model training or real data."""

import argparse
import json
import statistics
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tfm.contracts.graph import utc_us
from tfm.contracts.relational import RelationalForeignKey, RelationalTable
from tfm.contracts.table_source import TableSource
from tfm.data.loaders import SourceLoader, register_loader, resolve_loader
from tfm.data.native_inputs import NativeInputs
from tfm.data.native_target_rows import DiskGraphFutureTargets
from tfm.data.native_targets import NativeFutureTargets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owners", type=int, default=256)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--events-per-group", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.owners, args.groups, args.events_per_group, args.repeats) < 1:
        parser.error("Sizes and repeats must be positive")
    at = datetime(2024, 1, 3, tzinfo=UTC)
    with tempfile.TemporaryDirectory(prefix="future-target-benchmark-") as temporary:
        root = Path(temporary)
        count = args.groups * args.events_per_group
        i = np.arange(count)
        tables = {
            "owners": pa.table(
                {"id": np.arange(args.owners), "group": np.arange(args.owners) % args.groups}
            ),
            "groups": pa.table({"id": np.arange(args.groups)}),
            "events": pa.table(
                {
                    "id": i,
                    "group": i % args.groups,
                    "at": pa.array(
                        [
                            at + timedelta(seconds=-1 if j < args.groups else int(j % 100) + 1)
                            for j in i
                        ]
                    ),
                    "amount": (i % 31 - 15).astype(float),
                    "offset": 1e16 + 2 * (i % 4),
                    "nullable": pa.array(
                        [None if j % 3 else float(j % 17) for j in i], type=pa.float64()
                    ),
                }
            ),
        }
        files = {}
        for name, table in tables.items():
            files[name] = root / f"{name}.parquet"
            pq.write_table(table, files[name])
        source = TableSource(
            (
                RelationalTable("owners", ("id",), immutable=True),
                RelationalTable("groups", ("id",), immutable=True),
                RelationalTable(
                    "events",
                    ("id",),
                    numeric={n: n for n in ("amount", "offset", "nullable")},
                    event_time="at",
                    available_at="at",
                ),
            ),
            (
                RelationalForeignKey("owner_group", "groups", "owners", ("group",)),
                RelationalForeignKey("events", "groups", "events", ("group",)),
            ),
            files,
            observed_through=at + timedelta(seconds=120),
        )
        anchor_path = root / "anchors.parquet"
        pq.write_table(
            pa.table(
                {
                    "id": np.arange(args.owners),
                    "sample_id": [str(j) for j in range(args.owners)],
                    "cutoff": [at] * args.owners,
                    "split": ["train"] * args.owners,
                }
            ),
            anchor_path,
        )
        engines = []
        loader = resolve_loader("kumo_pytorch")

        def factory(resources, *, work_dir, num_threads):
            engine = loader.engine_factory(resources, work_dir=work_dir, num_threads=num_threads)
            engines.append(engine)
            return engine

        register_loader("future_benchmark", SourceLoader(factory, dict(loader.provenance)))
        begin = time.perf_counter()
        with NativeInputs(
            source,
            root="owners",
            loader="future_benchmark",
            history_paths={},
            graph_only=True,
            anchors=anchor_path,
            work_dir=root / "native",
            max_events=16,
            batch_size=32,
            depth=6,
            fanout=10,
        ) as inputs:
            inputs.task("graph")
            index_seconds = time.perf_counter() - begin
            kwargs = dict(
                root="owners",
                depth=6,
                fanout=10,
                horizon_us=120_000_000,
                observed_through_us=utc_us(at) + 120_000_000,
                partition_end_us=utc_us(at) + 120_000_000,
            )
            normalized = inputs.normalized
            begin = time.perf_counter()
            reference = NativeFutureTargets(normalized, bulk=False, **kwargs)
            reference._prepare_reference_numbers()
            reference_setup = time.perf_counter() - begin
            reference_times, expected = [], []
            for repeat in range(args.repeats):
                begin = time.perf_counter()
                values = [reference._raw(j, utc_us(at)) for j in range(args.owners)]
                reference_times.append(time.perf_counter() - begin)
                if not repeat:
                    expected = values
            reference.close()
            normalized.connection.execute("DROP TABLE future_cache")
            normalized.connection.execute("DROP TABLE future_terminal")
            begin = time.perf_counter()
            with DiskGraphFutureTargets(
                normalized, index_path=Path(engines[-1].index), cutoffs=(utc_us(at),), **kwargs
            ) as native:
                native_setup = time.perf_counter() - begin
                begin = time.perf_counter()
                actual = [native._raw(j, utc_us(at)) for j in range(args.owners)]
                cold_seconds = time.perf_counter() - begin
                if actual != expected:
                    raise AssertionError("Native labels differ from reference")
                native_times = []
                for _ in range(args.repeats):
                    begin = time.perf_counter()
                    for j in range(args.owners):
                        native._raw(j, utc_us(at))
                    native_times.append(time.perf_counter() - begin)
                result = dict(
                    owners=args.owners,
                    groups=args.groups,
                    events=count,
                    depth=6,
                    fanout=10,
                    repeats=args.repeats,
                    reference_equal=True,
                    index_seconds=index_seconds,
                    reference_setup_seconds=reference_setup,
                    native_setup_seconds=native_setup,
                    native_cold_seconds=cold_seconds,
                    reference_seconds=reference_times,
                    native_warm_seconds=native_times,
                    warm_speedup=statistics.median(reference_times)
                    / statistics.median(native_times),
                    native_calls=native.native_calls,
                    cache_hits=native.cache_hits,
                )
                print(json.dumps(result, indent=2))
                if args.output:
                    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
