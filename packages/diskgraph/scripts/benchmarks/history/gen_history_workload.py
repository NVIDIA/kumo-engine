#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vectorized audit-log & synthetic dataset generator for DiskGraph history benchmarks.

Supports two input modes:
  1. Existing DiskGraph dataset directory (`--dataset-dir <dir>` or `--config <path>`):
     reads `base_config.json` (or `config.json`), discovers mutable scalar columns on
     `--table`, and streams vectorized audit mutations in bounded-memory chunks.
  2. Standalone self-contained mode (`--synthetic-rows <N>`):
     generates a wide 20-mutable-column entity table + temporal fact table (`events`)
     plus the corresponding audit log with zero external dataset dependencies.

Mutation counts per entity follow a Negative Binomial (r=2) distribution calibrated to
exact population mean `--avg-mutations` (realistic right-skewed counts with unmutated
nodes and heavy-tail hot entities, never constant).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

AUDIT_ONLY_CATEGORIES = ("suspended", "restricted")

BASE_EPOCH_S = 1_704_067_200  # 2024-01-01T00:00:00Z
CREATE_SPAN_S = 180 * 86_400  # 6 months of entity creation timestamps
HORIZON_SPAN_S = 365 * 86_400  # 1 year mutation / fact-event horizon

UNIT_TO_SCALE = {
    "s": 1,
    "sec": 1,
    "second": 1,
    "seconds": 1,
    "ms": 10**3,
    "millisecond": 10**3,
    "milliseconds": 10**3,
    "us": 10**6,
    "microsecond": 10**6,
    "microseconds": 10**6,
    "ns": 10**9,
    "nanosecond": 10**9,
    "nanoseconds": 10**9,
}

ARROW_TS_SCALE = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}

ELIGIBLE_INGESTED_DTYPES = {
    "string",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float32",
    "float64",
    "bool",
}

# 20 realistic mutable columns for --synthetic-rows mode.
SYNTHETIC_MUTABLE_SPECS: list[dict[str, Any]] = [
    # 6 categorical string columns (status carries audit-only categories)
    {
        "name": "status",
        "ingested_dtype": "string",
        "semantic_type": "categorical",
        "v0_vocab": ["active", "trial", "vip", "pending"],
        "audit_vocab": ["active", "trial", "vip", "pending", "suspended", "restricted"],
        "audit_only": True,
    },
    {
        "name": "tier",
        "ingested_dtype": "string",
        "semantic_type": "categorical",
        "v0_vocab": ["bronze", "silver", "gold", "platinum"],
        "audit_vocab": ["bronze", "silver", "gold", "platinum", "diamond"],
    },
    {
        "name": "risk_band",
        "ingested_dtype": "string",
        "semantic_type": "categorical",
        "v0_vocab": ["low", "medium", "high", "elevated"],
        "audit_vocab": ["low", "medium", "high", "elevated", "critical"],
    },
    {
        "name": "kyc_state",
        "ingested_dtype": "string",
        "semantic_type": "categorical",
        "v0_vocab": ["verified", "basic", "enhanced", "pending_review"],
        "audit_vocab": ["verified", "basic", "enhanced", "pending_review", "recheck"],
    },
    {
        "name": "segment",
        "ingested_dtype": "string",
        "semantic_type": "categorical",
        "v0_vocab": ["consumer", "smb", "midmarket", "enterprise"],
        "audit_vocab": ["consumer", "smb", "midmarket", "enterprise", "strategic"],
    },
    {
        "name": "plan_code",
        "ingested_dtype": "string",
        "semantic_type": "categorical",
        "v0_vocab": ["free", "starter", "growth", "scale"],
        "audit_vocab": ["free", "starter", "growth", "scale", "custom"],
    },
    # 8 float64 numerical columns
    {"name": "balance", "ingested_dtype": "float64", "semantic_type": "numerical", "lo": 0.0, "hi": 50_000.0},
    {"name": "credit_limit", "ingested_dtype": "float64", "semantic_type": "numerical", "lo": 500.0, "hi": 100_000.0},
    {"name": "risk_score", "ingested_dtype": "float64", "semantic_type": "numerical", "lo": 0.0, "hi": 1.0},
    {"name": "utilization_ratio", "ingested_dtype": "float64", "semantic_type": "numerical", "lo": 0.0, "hi": 1.0},
    {"name": "monthly_spend", "ingested_dtype": "float64", "semantic_type": "numerical", "lo": 0.0, "hi": 25_000.0},
    {"name": "avg_ticket", "ingested_dtype": "float64", "semantic_type": "numerical", "lo": 5.0, "hi": 2_500.0},
    {"name": "tenure_score", "ingested_dtype": "float64", "semantic_type": "numerical", "lo": 0.0, "hi": 100.0},
    {"name": "engagement_score", "ingested_dtype": "float64", "semantic_type": "numerical", "lo": 0.0, "hi": 100.0},
    # 4 int64 numerical columns
    {"name": "tx_count_30d", "ingested_dtype": "int64", "semantic_type": "numerical", "lo": 0, "hi": 500},
    {"name": "failed_logins", "ingested_dtype": "int64", "semantic_type": "numerical", "lo": 0, "hi": 25},
    {"name": "open_tickets", "ingested_dtype": "int64", "semantic_type": "numerical", "lo": 0, "hi": 15},
    {"name": "reward_points", "ingested_dtype": "int64", "semantic_type": "numerical", "lo": 0, "hi": 100_000},
    # 2 boolean columns
    {"name": "is_verified", "ingested_dtype": "bool", "semantic_type": "categorical"},
    {"name": "auto_renew", "ingested_dtype": "bool", "semantic_type": "categorical"},
]


def _arrow_to_ceil_seconds(arr: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """Convert a create_time Arrow array to int64 ceiling seconds."""
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    dtype = arr.type
    if pa.types.is_timestamp(dtype):
        scale = ARROW_TS_SCALE[dtype.unit]
        raw = arr.cast(pa.int64()).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if scale == 1:
            return raw
        # Ceiling division so any sub-second create_time rounds up cleanly
        return -((-raw) // scale)
    if pa.types.is_date32(dtype):
        days = arr.cast(pa.int64()).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        return days * 86_400
    if pa.types.is_date64(dtype):
        ms = arr.cast(pa.int64()).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        return -((-ms) // 1000)
    if pa.types.is_integer(dtype):
        return arr.cast(pa.int64()).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    raise ValueError(f"Unsupported create_time type: {dtype}")


def _arrow_col_to_str(col: pa.Array | pa.ChunkedArray) -> pa.Array:
    """Convert an Arrow scalar array to Utf8 matching DiskGraph RowPack string parsing."""
    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks()
    dtype = col.type
    if pa.types.is_string(dtype):
        return col
    if pa.types.is_large_string(dtype) or pa.types.is_string_view(dtype):
        return col.cast(pa.string())
    if pa.types.is_boolean(dtype):
        return col.cast(pa.string())
    if pa.types.is_integer(dtype) or pa.types.is_floating(dtype):
        return col.cast(pa.string())
    return col.cast(pa.string())


def _draw_nb_counts(
    rng: np.random.Generator,
    n_entities: int,
    avg_mutations: float,
    r: int = 2,
) -> np.ndarray:
    """Draw Negative Binomial (r=2) mutation counts calibrated to exact mean `avg_mutations`."""
    if n_entities == 0 or avg_mutations <= 0.0:
        return np.zeros(n_entities, dtype=np.int64)
    p = float(r) / (float(r) + float(avg_mutations))
    counts = rng.negative_binomial(r, p, size=n_entities).astype(np.int64)

    # Exact population mean calibration via minimal +/-1 perturbations while keeping NB shape.
    target_total = int(round(n_entities * avg_mutations))
    delta = target_total - int(counts.sum())
    if delta > 0:
        idx = rng.integers(0, n_entities, size=delta)
        np.add.at(counts, idx, 1)
    elif delta < 0:
        rem = -delta
        while rem > 0:
            pos = np.flatnonzero(counts > 0)
            if len(pos) == 0:
                break
            take = min(rem, len(pos))
            chosen = rng.choice(pos, size=take, replace=False)
            counts[chosen] -= 1
            rem -= take
    return counts


def _generate_synthetic_base_tables(
    out_dir: Path,
    table_name: str,
    n_entities: int,
    fact_mult: int,
    chunk_entities: int,
    seed: int,
) -> tuple[dict[str, Any], Path, Path]:
    """Stream-generate a wide 20-mutable-column entity table and an events fact table."""
    rng = np.random.default_rng(seed)
    ent_path = out_dir / f"{table_name}.parquet"
    fact_path = out_dir / "events.parquet"

    regions = np.array(["na_east", "na_west", "eu_central", "eu_west", "ap_south", "ap_east"])
    event_types = np.array(["purchase", "transfer", "refund", "login", "support_msg", "alert"])
    channels = np.array(["web", "ios", "android", "api", "partner"])

    ent_fields = [
        pa.field("entity_id", pa.int64()),
        pa.field("created_at", pa.timestamp("s")),
        pa.field("region", pa.string()),
        pa.field("cohort_id", pa.int64()),
    ]
    for spec in SYNTHETIC_MUTABLE_SPECS:
        dt = spec["ingested_dtype"]
        if dt == "string":
            ent_fields.append(pa.field(spec["name"], pa.string()))
        elif dt == "float64":
            ent_fields.append(pa.field(spec["name"], pa.float64()))
        elif dt == "int64":
            ent_fields.append(pa.field(spec["name"], pa.int64()))
        elif dt == "bool":
            ent_fields.append(pa.field(spec["name"], pa.bool_()))
    ent_schema = pa.schema(ent_fields)

    fact_schema = pa.schema([
        pa.field("event_id", pa.int64()),
        pa.field("entity_id", pa.int64()),
        pa.field("event_ts", pa.timestamp("s")),
        pa.field("amount", pa.float64()),
        pa.field("event_type", pa.string()),
        pa.field("channel", pa.string()),
    ])

    ent_writer = pq.ParquetWriter(ent_path, ent_schema, compression="snappy")
    fact_writer = pq.ParquetWriter(fact_path, fact_schema, compression="snappy")

    next_event_id = 1
    try:
        for start in range(0, n_entities, chunk_entities):
            b = min(chunk_entities, n_entities - start)
            eids = np.arange(start + 1, start + b + 1, dtype=np.int64)
            created_s = BASE_EPOCH_S + rng.integers(0, CREATE_SPAN_S, size=b, dtype=np.int64)
            reg_arr = pa.array(regions[rng.integers(0, len(regions), size=b)], type=pa.string())
            cohort_arr = pa.array(rng.integers(1, 51, size=b, dtype=np.int64), type=pa.int64())

            cols: dict[str, pa.Array] = {
                "entity_id": pa.array(eids, type=pa.int64()),
                "created_at": pa.array(created_s, type=pa.timestamp("s")),
                "region": reg_arr,
                "cohort_id": cohort_arr,
            }
            for spec in SYNTHETIC_MUTABLE_SPECS:
                dt = spec["ingested_dtype"]
                if dt == "string":
                    vocab = np.array(spec["v0_vocab"])
                    vals = vocab[rng.integers(0, len(vocab), size=b)]
                    cols[spec["name"]] = pa.array(vals, type=pa.string())
                elif dt == "float64":
                    vals = np.round(rng.uniform(spec["lo"], spec["hi"], size=b), 2)
                    cols[spec["name"]] = pa.array(vals, type=pa.float64())
                elif dt == "int64":
                    vals = rng.integers(spec["lo"], spec["hi"] + 1, size=b, dtype=np.int64)
                    cols[spec["name"]] = pa.array(vals, type=pa.int64())
                elif dt == "bool":
                    vals = rng.integers(0, 2, size=b, dtype=np.int8).astype(bool)
                    cols[spec["name"]] = pa.array(vals, type=pa.bool_())

            ent_writer.write_batch(pa.RecordBatch.from_pydict(cols, schema=ent_schema))

            # Generate fact rows referencing this chunk's entities
            n_facts = b * fact_mult
            if n_facts > 0:
                local_e = rng.integers(0, b, size=n_facts, dtype=np.int64)
                f_eids = eids[local_e]
                f_ts = created_s[local_e] + rng.integers(60, HORIZON_SPAN_S, size=n_facts, dtype=np.int64)
                f_ids = np.arange(next_event_id, next_event_id + n_facts, dtype=np.int64)
                next_event_id += n_facts
                f_amt = np.round(rng.lognormal(mean=3.5, sigma=1.1, size=n_facts), 2)
                f_et = event_types[rng.integers(0, len(event_types), size=n_facts)]
                f_ch = channels[rng.integers(0, len(channels), size=n_facts)]
                fact_writer.write_batch(
                    pa.RecordBatch.from_pydict(
                        {
                            "event_id": pa.array(f_ids, type=pa.int64()),
                            "entity_id": pa.array(f_eids, type=pa.int64()),
                            "event_ts": pa.array(f_ts, type=pa.timestamp("s")),
                            "amount": pa.array(f_amt, type=pa.float64()),
                            "event_type": pa.array(f_et, type=pa.string()),
                            "channel": pa.array(f_ch, type=pa.string()),
                        },
                        schema=fact_schema,
                    )
                )
    finally:
        ent_writer.close()
        fact_writer.close()

    ent_col_specs = [
        {"name": "entity_id", "ingested_dtype": "int64"},
        {"name": "created_at", "ingested_dtype": "timestamp", "semantic_type": "timestamp"},
        {"name": "region", "ingested_dtype": "string", "semantic_type": "categorical"},
        {"name": "cohort_id", "ingested_dtype": "int64", "semantic_type": "numerical"},
    ] + [
        {
            "name": s["name"],
            "ingested_dtype": s["ingested_dtype"],
            "semantic_type": s["semantic_type"],
        }
        for s in SYNTHETIC_MUTABLE_SPECS
    ]

    num_shards = max(1, min(16, int(math.ceil(n_entities / 100_000))))
    config = {
        "dataset_name": f"synthetic_history_{n_entities}",
        "num_shards": num_shards,
        "timestamp_unit": "seconds",
        "tables": [
            {
                "name": table_name,
                "primary_key": "entity_id",
                "create_time": "created_at",
                "columns": ent_col_specs,
                "source": {"type": "parquet", "paths": [str(ent_path.resolve())]},
            },
            {
                "name": "events",
                "primary_key": "event_id",
                "create_time": "event_ts",
                "columns": [
                    {"name": "event_id", "ingested_dtype": "int64"},
                    {"name": "entity_id", "ingested_dtype": "int64"},
                    {"name": "event_ts", "ingested_dtype": "timestamp", "semantic_type": "timestamp"},
                    {"name": "amount", "ingested_dtype": "float64", "semantic_type": "numerical"},
                    {"name": "event_type", "ingested_dtype": "string", "semantic_type": "categorical"},
                    {"name": "channel", "ingested_dtype": "string", "semantic_type": "categorical"},
                ],
                "fkeys": [
                    {
                        "src_column": "entity_id",
                        "dst_table": table_name,
                        "reverse": {
                            "time": {
                                "table": "events",
                                "column": "event_ts",
                                "unit": "s",
                            }
                        },
                    },
                ],
                "source": {"type": "parquet", "paths": [str(fact_path.resolve())]},
            },
        ],
    }
    return config, ent_path, fact_path


def _discover_mutable_columns(
    table_spec: dict[str, Any],
    extra_immutable: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Return eligible scalar mutable columns with status first, then round-robin across types."""
    pk = table_spec.get("primary_key")
    ct = table_spec.get("create_time")
    fk_cols = {fk.get("src_column") for fk in (table_spec.get("fkeys") or [])}
    excluded = {pk, ct, *fk_cols, *(extra_immutable or set())}

    eligible: list[dict[str, Any]] = []
    for col in table_spec.get("columns", []):
        name = col["name"]
        dtype = str(col.get("ingested_dtype", "")).lower()
        if name in excluded or dtype not in ELIGIBLE_INGESTED_DTYPES:
            continue
        eligible.append(col)

    if not eligible:
        return []

    # Pick one primary string/status column first so audit-only categories are always exercised.
    first_col: dict[str, Any] | None = None
    for c in eligible:
        if str(c.get("ingested_dtype", "")).lower() == "string" and (
            "status" in c["name"].lower() or "state" in c["name"].lower()
        ):
            first_col = c
            break
    if first_col is None:
        for c in eligible:
            if str(c.get("ingested_dtype", "")).lower() == "string":
                first_col = c
                break

    rem = [c for c in eligible if c is not first_col]

    # Round-robin across scalar type families (float, int, bool, string) so even small
    # --mut-col-frac values exercise mixed numerical, boolean, and categorical mutations.
    buckets: dict[str, list[dict[str, Any]]] = {"float": [], "int": [], "bool": [], "string": []}
    for c in rem:
        dt = str(c.get("ingested_dtype", "")).lower()
        if dt.startswith("float"):
            buckets["float"].append(c)
        elif dt.startswith(("int", "uint")):
            buckets["int"].append(c)
        elif dt == "bool":
            buckets["bool"].append(c)
        else:
            buckets["string"].append(c)

    ordered: list[dict[str, Any]] = [first_col] if first_col is not None else []
    bucket_order = ("float", "int", "bool", "string")
    while any(buckets[b] for b in bucket_order):
        for b in bucket_order:
            if buckets[b]:
                ordered.append(buckets[b].pop(0))
    return ordered


def _generate_after_values_for_col(
    rng: np.random.Generator,
    col_name: str,
    dtype_str: str,
    v0_col: pa.Array,
    ent_idx_c: np.ndarray,
    is_audit_only_col: bool,
    synthetic_lookup: dict[str, dict[str, Any]],
) -> pa.Array:
    """Vectorized generation of `after` string values for one column's mutations."""
    mc = len(ent_idx_c)
    if mc == 0:
        return pa.array([], type=pa.string())

    spec = synthetic_lookup.get(col_name)

    if dtype_str == "string":
        if spec is not None and "audit_vocab" in spec:
            vocab = np.array(spec["audit_vocab"], dtype=object)
            if is_audit_only_col:
                # Ensure audit-only categories ("suspended", "restricted") appear frequently
                probs = np.full(len(vocab), 1.0 / len(vocab), dtype=np.float64)
                for i, tok in enumerate(vocab):
                    if tok in AUDIT_ONLY_CATEGORIES:
                        probs[i] = 0.22
                rem_mask = np.array([tok not in AUDIT_ONLY_CATEGORIES for tok in vocab])
                if rem_mask.any():
                    probs[rem_mask] = (1.0 - probs[~rem_mask].sum()) / rem_mask.sum()
                picks = rng.choice(len(vocab), size=mc, p=probs)
            else:
                picks = rng.integers(0, len(vocab), size=mc)
            return pa.array(vocab[picks].tolist(), type=pa.string())

        # Generic dataset string column: harvest sample vocabulary from v0 chunk
        uniq = pc.unique(v0_col).drop_null().to_pylist()
        base_pool = [str(x) for x in uniq[:12] if str(x) not in AUDIT_ONLY_CATEGORIES]
        if not base_pool:
            base_pool = ["state_a", "state_b", "state_c", "state_d"]
        if is_audit_only_col:
            vocab_list = base_pool[:4] + list(AUDIT_ONLY_CATEGORIES)
            probs = np.full(len(vocab_list), 0.14, dtype=np.float64)
            probs[-2:] = 0.22
            probs /= probs.sum()
            picks = rng.choice(len(vocab_list), size=mc, p=probs)
            return pa.array([vocab_list[i] for i in picks], type=pa.string())
        vocab_arr = np.array(base_pool, dtype=object)
        picks = rng.integers(0, len(vocab_arr), size=mc)
        return pa.array(vocab_arr[picks].tolist(), type=pa.string())

    if dtype_str == "bool":
        v0_np = v0_col.fill_null(False).to_numpy(zero_copy_only=False).astype(bool, copy=False)
        # Flip deterministically by occurrence parity so every bool mutation actually toggles!
        is_first = np.empty(mc, dtype=bool)
        is_first[0] = True
        is_first[1:] = ent_idx_c[1:] != ent_idx_c[:-1]
        starts = np.flatnonzero(is_first)
        run_lens = np.diff(np.append(starts, mc))
        local_occ = np.arange(mc, dtype=np.int64) - np.repeat(starts, run_lens)
        after_bool = v0_np[ent_idx_c] ^ ((local_occ % 2) == 0)
        return pa.array(after_bool, type=pa.bool_()).cast(pa.string())

    if dtype_str in ("float32", "float64"):
        if spec is not None and "lo" in spec and "hi" in spec:
            lo, hi = float(spec["lo"]), float(spec["hi"])
        else:
            valid = v0_col.drop_null()
            if len(valid) > 0:
                mn = float(pc.min(valid).as_py())
                mx = float(pc.max(valid).as_py())
                if not math.isfinite(mn) or not math.isfinite(mx) or mx <= mn:
                    lo, hi = 0.0, 1000.0
                else:
                    lo, hi = mn, mx
            else:
                lo, hi = 0.0, 1000.0
        vals = np.round(rng.uniform(lo, hi, size=mc), 2)
        if dtype_str == "float32":
            return pa.array(vals.astype(np.float32), type=pa.float32()).cast(pa.string())
        return pa.array(vals.astype(np.float64), type=pa.float64()).cast(pa.string())

    # Integer types (int8..int64, uint8..uint64)
    bounds_map = {
        "int8": (-120, 120),
        "int16": (-30_000, 30_000),
        "int32": (0, 1_000_000),
        "int64": (0, 1_000_000),
        "uint8": (0, 250),
        "uint16": (0, 60_000),
        "uint32": (0, 1_000_000),
        "uint64": (0, 1_000_000),
    }
    dlo, dhi = bounds_map.get(dtype_str, (0, 10_000))
    if spec is not None and "lo" in spec and "hi" in spec:
        lo_i, hi_i = int(spec["lo"]), int(spec["hi"])
    else:
        valid = v0_col.drop_null()
        if len(valid) > 0:
            mn_i = int(pc.min(valid).as_py())
            mx_i = int(pc.max(valid).as_py())
            lo_i = max(dlo, min(mn_i, mx_i))
            hi_i = min(dhi, max(mn_i + 10, mx_i))
            if hi_i <= lo_i:
                lo_i, hi_i = dlo, max(dlo + 10, dhi)
        else:
            lo_i, hi_i = dlo, dhi
    vals_i = rng.integers(lo_i, hi_i + 1, size=mc, dtype=np.int64)
    return pa.array(vals_i, type=pa.int64()).cast(pa.string())


def _generate_chunk_audit_batch(
    rng: np.random.Generator,
    chunk_tbl: pa.Table,
    pk_col: str,
    create_time_col: str | None,
    selected_cols: list[dict[str, Any]],
    audit_only_col: str | None,
    avg_mutations: float,
    coedit_prob: float,
    synthetic_lookup: dict[str, dict[str, Any]],
) -> tuple[pa.Table | None, np.ndarray, int]:
    """Generate vectorized audit rows for one entity chunk.

    Returns (audit_table_or_None, per_entity_counts, n_distinct_ticks).
    """
    b = chunk_tbl.num_rows
    if b == 0:
        return None, np.zeros(0, dtype=np.int64), 0

    counts = _draw_nb_counts(rng, b, avg_mutations, r=2)
    m = int(counts.sum())
    if m == 0:
        return None, counts, 0

    k = len(selected_cols)
    ent_idx = np.repeat(np.arange(b, dtype=np.int64), counts)

    # Local ordinal (0..counts[e]-1) for every change without Python loops
    offsets = np.cumsum(counts) - counts
    local_ord = np.arange(m, dtype=np.int64) - np.repeat(offsets, counts)

    # Co-edit pairs (2 columns at identical timestamp) when k >= 2
    if k >= 2 and coedit_prob > 0.0:
        is_coedit = (local_ord > 0) & (rng.random(m) < coedit_prob)
        # Keep co-edits as clean pairs so consecutive col collision fixup is exact
        is_coedit[1:] &= ~is_coedit[:-1]
    else:
        is_coedit = np.zeros(m, dtype=bool)

    # Strictly increasing per-entity relative timestamps (dt >= 1 except dt == 0 on co-edits)
    max_step = max(60, int(HORIZON_SPAN_S / max(avg_mutations, 1.0)))
    dt = rng.integers(1, max_step + 1, size=m, dtype=np.int64)
    dt[is_coedit] = 0

    cs = np.empty(m + 1, dtype=np.int64)
    cs[0] = 0
    np.cumsum(dt, out=cs[1:])
    rel_ts = cs[1:] - np.repeat(cs[offsets], counts)

    if create_time_col and create_time_col in chunk_tbl.column_names:
        ct_ceil_s = _arrow_to_ceil_seconds(chunk_tbl.column(create_time_col))
    else:
        ct_ceil_s = np.full(b, BASE_EPOCH_S, dtype=np.int64)

    # Strict invariant: at_s > ct_ceil_s for every row (since rel_ts >= 1 always)
    at_s = ct_ceil_s[ent_idx] + rel_ts
    n_distinct_ticks = int(m - int(is_coedit.sum()))

    # Column selection with guaranteed zero duplicate (entity, col, at)
    col_idx = rng.integers(0, k, size=m, dtype=np.int32)
    if k >= 2:
        co_pos = np.flatnonzero(is_coedit)
        if len(co_pos) > 0:
            same = col_idx[co_pos] == col_idx[co_pos - 1]
            if np.any(same):
                fix = co_pos[same]
                col_idx[fix] = (col_idx[fix] + 1) % k

    pk_arr = chunk_tbl.column(pk_col).combine_chunks()

    # Build per-column Arrow arrays with 100% vectorized before/after chain consistency
    parts_pk: list[pa.Array] = []
    parts_field: list[pa.Array] = []
    parts_before: list[pa.Array] = []
    parts_after: list[pa.Array] = []
    parts_at: list[pa.Array] = []
    parts_pos: list[np.ndarray] = []

    for c_i, col_spec in enumerate(selected_cols):
        pos = np.flatnonzero(col_idx == c_i)
        mc = len(pos)
        if mc == 0:
            continue
        col_name = col_spec["name"]
        dtype_str = str(col_spec.get("ingested_dtype", "string")).lower()
        ent_c = ent_idx[pos]

        v0_raw = chunk_tbl.column(col_name).combine_chunks()
        v0_str = _arrow_col_to_str(v0_raw)
        v0_taken = pc.take(v0_str, pa.array(ent_c, type=pa.int64()))

        after_arr = _generate_after_values_for_col(
            rng=rng,
            col_name=col_name,
            dtype_str=dtype_str,
            v0_col=v0_raw,
            ent_idx_c=ent_c,
            is_audit_only_col=(col_name == audit_only_col),
            synthetic_lookup=synthetic_lookup,
        )

        # Chain consistency:
        #   first mutation of (entity, col) -> before == v0
        #   subsequent mutation j           -> before == after[j - 1]
        is_first = np.empty(mc, dtype=bool)
        is_first[0] = True
        is_first[1:] = ent_c[1:] != ent_c[:-1]

        prev_after = pa.concat_arrays([
            pa.array([None], type=pa.string()),
            after_arr.slice(0, mc - 1),
        ])
        before_arr = pc.if_else(pa.array(is_first, type=pa.bool_()), v0_taken, prev_after)

        parts_pk.append(pc.take(pk_arr, pa.array(ent_c, type=pa.int64())))
        parts_field.append(pa.array([col_name], type=pa.string()).take(np.zeros(mc, dtype=np.int32)))
        parts_before.append(before_arr)
        parts_after.append(after_arr)
        parts_at.append(pa.array(at_s[pos], type=pa.timestamp("s")))
        parts_pos.append(pos)

    # Restore exact chronological order per entity in C++ Arrow via inverse permutation
    concat_pos = np.concatenate(parts_pos)
    inv_perm = np.empty(m, dtype=np.int32)
    inv_perm[concat_pos] = np.arange(m, dtype=np.int32)
    perm_arr = pa.array(inv_perm, type=pa.int32())

    tbl = pa.table({
        "row_key": pc.take(pa.concat_arrays(parts_pk), perm_arr),
        "field": pc.take(pa.concat_arrays(parts_field), perm_arr),
        "before": pc.take(pa.concat_arrays(parts_before), perm_arr),
        "after": pc.take(pa.concat_arrays(parts_after), perm_arr),
        "at": pc.take(pa.concat_arrays(parts_at), perm_arr),
    })
    return tbl, counts, n_distinct_ticks


def verify_workload(
    config: dict[str, Any],
    table_name: str,
    audit_path: Path,
    audit_only_col: str | None,
    mutated_cols: list[str],
    avg_mutations_target: float,
) -> dict[str, Any]:
    """Fast vectorized invariant checker for the generated audit log."""
    t0 = time.perf_counter()
    table_spec = next(t for t in config["tables"] if t["name"] == table_name)
    pk_col = table_spec["primary_key"]
    ct_col = table_spec.get("create_time")
    base_paths = table_spec["source"]["paths"]

    # Read base table projected to (pk, [create_time], mutated_cols)
    proj_cols = [pk_col] + ([ct_col] if ct_col else []) + list(mutated_cols)
    base_tables = [pq.read_table(p, columns=proj_cols) for p in base_paths]
    base_tbl = pa.concat_tables(base_tables) if len(base_tables) > 1 else base_tables[0]
    n_entities = base_tbl.num_rows

    audit_tbl = pq.read_table(audit_path)
    n_audit = audit_tbl.num_rows

    # 1) Audit-only categories absent from v0 and present in audit `after`
    v0_audit_only_hits = 0
    audit_after_hits = 0
    if audit_only_col and audit_only_col in base_tbl.column_names:
        v0_str = _arrow_col_to_str(base_tbl.column(audit_only_col))
        v0_mask = pc.is_in(v0_str, value_set=pa.array(list(AUDIT_ONLY_CATEGORIES), type=pa.string()))
        v0_audit_only_hits = int(pc.sum(v0_mask.cast(pa.int64())).as_py() or 0)

        col_mask = pc.equal(audit_tbl.column("field"), audit_only_col)
        after_sub = pc.filter(audit_tbl.column("after"), col_mask)
        after_mask = pc.is_in(after_sub, value_set=pa.array(list(AUDIT_ONLY_CATEGORIES), type=pa.string()))
        audit_after_hits = int(pc.sum(after_mask.cast(pa.int64())).as_py() or 0)

    if n_audit == 0:
        return {
            "passed": True,
            "n_entities": n_entities,
            "n_audit_changes": 0,
            "v0_audit_only_hits": v0_audit_only_hits,
            "audit_after_hits": audit_after_hits,
            "verify_s": round(time.perf_counter() - t0, 3),
        }

    # Build pk -> base row index mapping via vectorized join / searchsorted
    base_pks = base_tbl.column(pk_col).combine_chunks()
    audit_pks = audit_tbl.column("row_key").combine_chunks()

    if pa.types.is_integer(base_pks.type):
        bp_np = base_pks.to_numpy(zero_copy_only=False)
        order = np.argsort(bp_np)
        bp_sorted = bp_np[order]
        ap_np = audit_pks.to_numpy(zero_copy_only=False)
        idx_s = np.searchsorted(bp_sorted, ap_np)
        valid_match = (idx_s < len(bp_sorted)) & (bp_sorted[np.minimum(idx_s, len(bp_sorted) - 1)] == ap_np)
        missing_pks = int(np.sum(~valid_match))
        base_row_idx = order[np.minimum(idx_s, len(bp_sorted) - 1)]
    else:
        pk_to_row = {v: i for i, v in enumerate(base_pks.to_pylist())}
        mapped = [pk_to_row.get(v, -1) for v in audit_pks.to_pylist()]
        base_row_idx = np.asarray(mapped, dtype=np.int64)
        missing_pks = int(np.sum(base_row_idx < 0))

    # 2) Strict invariant: at > ceil(create_time)
    create_time_violations = 0
    at_s = audit_tbl.column("at").combine_chunks().cast(pa.timestamp("s")).cast(pa.int64()).to_numpy(zero_copy_only=False)
    if ct_col and ct_col in base_tbl.column_names:
        ct_ceil_s = _arrow_to_ceil_seconds(base_tbl.column(ct_col))
        create_time_violations = int(np.sum(at_s <= ct_ceil_s[np.maximum(base_row_idx, 0)]))

    # 3) Zero duplicate (row_key, field, at) & 4) 100% before-chain consistency from v0 forward
    # Encode field names as integer codes for fast vectorized sorting.
    field_col = audit_tbl.column("field").combine_chunks()
    field_dict = pc.dictionary_encode(field_col)
    field_codes = field_dict.indices.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    field_vocab = field_dict.dictionary.to_pylist()

    # Lexicographic sort by (base_row_idx, field_code, at_s)
    sort_order = np.lexsort((at_s, field_codes, base_row_idx))
    s_row = base_row_idx[sort_order]
    s_fld = field_codes[sort_order]
    s_at = at_s[sort_order]

    same_cell = np.zeros(n_audit, dtype=bool)
    same_cell[1:] = (s_row[1:] == s_row[:-1]) & (s_fld[1:] == s_fld[:-1])
    dup_cell_time = int(np.sum(same_cell & np.concatenate(([False], s_at[1:] == s_at[:-1]))))

    ord_pa = pa.array(sort_order, type=pa.int64())
    s_before = pc.take(audit_tbl.column("before").combine_chunks(), ord_pa)
    s_after = pc.take(audit_tbl.column("after").combine_chunks(), ord_pa)

    # Check chain links (where same_cell[i] is True: s_before[i] == s_after[i - 1])
    prev_after = pa.concat_arrays([pa.array([None], type=pa.string()), s_after.slice(0, n_audit - 1)])
    both_null = pc.and_(pc.is_null(s_before), pc.is_null(prev_after))
    eq_val = pc.fill_null(pc.equal(s_before, prev_after), False)
    chain_ok = pc.or_(both_null, eq_val).to_numpy(zero_copy_only=False)
    chain_mismatches = int(np.sum(same_cell & (~chain_ok)))

    # Check v0 links (where ~same_cell[i]: s_before[i] == v0[base_row_idx, field])
    v0_mismatches = 0
    first_mask = ~same_cell
    for f_code, fname in enumerate(field_vocab):
        m_f = first_mask & (s_fld == f_code)
        pos_f = np.flatnonzero(m_f)
        if len(pos_f) == 0:
            continue
        v0_str = _arrow_col_to_str(base_tbl.column(fname))
        expected = pc.take(v0_str, pa.array(s_row[pos_f], type=pa.int64()))
        actual = pc.take(s_before, pa.array(pos_f, type=pa.int64()))
        b_null = pc.and_(pc.is_null(expected), pc.is_null(actual))
        b_eq = pc.fill_null(pc.equal(expected, actual), False)
        ok = pc.or_(b_null, b_eq).to_numpy(zero_copy_only=False)
        v0_mismatches += int(np.sum(~ok))

    # 5) Realized mutation count distribution across ALL entities
    per_ent_counts = np.bincount(np.maximum(base_row_idx, 0), minlength=n_entities)
    realized_mean = float(per_ent_counts.mean())
    realized_p50 = float(np.percentile(per_ent_counts, 50))
    realized_p95 = float(np.percentile(per_ent_counts, 95))
    realized_max = int(per_ent_counts.max())
    unmutated_frac = float(np.mean(per_ent_counts == 0))

    passed = (
        missing_pks == 0
        and create_time_violations == 0
        and dup_cell_time == 0
        and chain_mismatches == 0
        and v0_mismatches == 0
        and v0_audit_only_hits == 0
        and (audit_only_col is None or audit_after_hits > 0)
    )

    return {
        "passed": passed,
        "n_entities": n_entities,
        "n_audit_changes": n_audit,
        "missing_pks": missing_pks,
        "create_time_violations": create_time_violations,
        "duplicate_cell_time": dup_cell_time,
        "chain_mismatches": chain_mismatches,
        "v0_mismatches": v0_mismatches,
        "v0_audit_only_hits": v0_audit_only_hits,
        "audit_after_hits": audit_after_hits,
        "avg_mutations_target": avg_mutations_target,
        "avg_mutations_realized": round(realized_mean, 4),
        "mut_per_node_p50": realized_p50,
        "mut_per_node_p95": realized_p95,
        "mut_per_node_max": realized_max,
        "unmutated_frac": round(unmutated_frac, 4),
        "verify_s": round(time.perf_counter() - t0, 3),
    }


def _resolve_config_paths(config: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Resolve relative Parquet paths in a config against `base_dir`."""
    resolved = json.loads(json.dumps(config))
    for tbl in resolved.get("tables", []):
        src = tbl.get("source") or {}
        paths = src.get("paths") or []
        abs_paths = []
        for p in paths:
            pp = Path(p)
            if not pp.is_absolute():
                pp = (base_dir / pp).resolve()
            abs_paths.append(str(pp))
        src["paths"] = abs_paths
    return resolved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a vectorized, realistic DiskGraph history audit-log workload "
            "from either an existing DiskGraph dataset directory or standalone synthetic data."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--dataset-dir",
        help="Path to an existing DiskGraph dataset directory containing base_config.json (or config.json).",
    )
    src.add_argument(
        "--config",
        help="Path to an existing DiskGraph config JSON.",
    )
    src.add_argument(
        "--synthetic-rows",
        type=int,
        help="Standalone mode: generate N synthetic entities (20 mutable cols) + events fact table.",
    )
    parser.add_argument(
        "--synthetic-fact-mult",
        type=int,
        default=5,
        help="Fact rows per entity in --synthetic-rows mode.",
    )
    parser.add_argument(
        "--table",
        default=None,
        help="Entity table to audit (default: 'entities' in synthetic mode, else 'accounts' or auto-detected).",
    )
    parser.add_argument(
        "--avg-mutations",
        type=float,
        default=10.0,
        help="Target population mean mutations per entity (Negative Binomial r=2 distribution).",
    )
    parser.add_argument(
        "--mut-col-frac",
        type=float,
        default=0.25,
        help="Fraction of mutable columns to mutate (e.g. 0.10, 0.25, 0.50, 0.75).",
    )
    parser.add_argument(
        "--coedit-prob",
        type=float,
        default=0.15,
        help="Probability that a mutation co-edits a second column at the same timestamp.",
    )
    parser.add_argument(
        "--chunk-entities",
        type=int,
        default=250_000,
        help="Entity chunk size for streaming generation (bounds peak RAM at 40M+ audit rows).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--out-dir", required=True, help="Output directory for audit Parquet, history.json, config.json.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run fast vectorized invariant checker on the generated workload.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    synthetic_lookup: dict[str, dict[str, Any]] = {}
    is_synthetic = args.synthetic_rows is not None

    if is_synthetic:
        if args.synthetic_rows <= 0:
            raise SystemExit("error: --synthetic-rows must be > 0")
        table_name = args.table or "entities"
        synthetic_lookup = {s["name"]: s for s in SYNTHETIC_MUTABLE_SPECS}
        print(
            f"[gen] Generating synthetic base tables ({args.synthetic_rows:,} {table_name} + "
            f"{args.synthetic_rows * args.synthetic_fact_mult:,} events)...",
            flush=True,
        )
        config, _ent_path, _fact_path = _generate_synthetic_base_tables(
            out_dir=out_dir,
            table_name=table_name,
            n_entities=args.synthetic_rows,
            fact_mult=args.synthetic_fact_mult,
            chunk_entities=args.chunk_entities,
            seed=args.seed,
        )
    else:
        if args.dataset_dir:
            ds_dir = Path(args.dataset_dir).resolve()
            cfg_path = ds_dir / "base_config.json"
            if not cfg_path.exists():
                cfg_path = ds_dir / "config.json"
            if not cfg_path.exists():
                raise SystemExit(f"error: neither base_config.json nor config.json found in {ds_dir}")
        else:
            cfg_path = Path(args.config).resolve()
            ds_dir = cfg_path.parent
        raw_config = json.loads(cfg_path.read_text(encoding="utf-8"))
        config = _resolve_config_paths(raw_config, ds_dir)

        table_names = [t["name"] for t in config.get("tables", [])]
        if args.table:
            table_name = args.table
        elif "accounts" in table_names:
            table_name = "accounts"
        elif "entities" in table_names:
            table_name = "entities"
        else:
            table_name = next((t["name"] for t in config.get("tables", []) if t.get("primary_key")), table_names[0])

    table_spec = next((t for t in config.get("tables", []) if t["name"] == table_name), None)
    if table_spec is None:
        raise SystemExit(
            f"error: table {table_name!r} not found in config (available: {[t['name'] for t in config.get('tables', [])]})"
        )

    pk_col = table_spec.get("primary_key")
    if not pk_col:
        raise SystemExit(f"error: table {table_name!r} has no primary_key")
    ct_col = table_spec.get("create_time")

    extra_immutable = {"region", "cohort_id"} if is_synthetic else None
    all_mutable = _discover_mutable_columns(table_spec, extra_immutable=extra_immutable)
    if not all_mutable:
        raise SystemExit(f"error: table {table_name!r} has no eligible scalar mutable columns")

    frac = max(0.0, min(1.0, float(args.mut_col_frac)))
    k_cols = max(1, min(len(all_mutable), int(round(frac * len(all_mutable)))))
    selected_cols = all_mutable[:k_cols]
    selected_names = [c["name"] for c in selected_cols]

    # Pick audit-only category column (first string column in selected_cols, if any)
    audit_only_col = next(
        (c["name"] for c in selected_cols if str(c.get("ingested_dtype", "")).lower() == "string"),
        None,
    )

    audit_path = out_dir / f"{table_name}_audit.parquet"
    read_cols = [pk_col] + ([ct_col] if ct_col else []) + selected_names
    source_paths = table_spec["source"]["paths"]

    rng = np.random.default_rng(args.seed + 10_007)
    writer: pq.ParquetWriter | None = None
    total_entities = 0
    total_changes = 0
    total_distinct_ticks = 0
    all_counts_parts: list[np.ndarray] = []

    print(
        f"[gen] Streaming audit log for table={table_name!r}: "
        f"selected {k_cols}/{len(all_mutable)} mutable cols ({selected_names}), "
        f"avg_mutations={args.avg_mutations}, coedit_prob={args.coedit_prob}...",
        flush=True,
    )

    try:
        for src_p in source_paths:
            pf = pq.ParquetFile(src_p)
            for rb in pf.iter_batches(batch_size=args.chunk_entities, columns=read_cols):
                chunk_tbl = pa.Table.from_batches([rb])
                audit_chunk, counts, n_ticks = _generate_chunk_audit_batch(
                    rng=rng,
                    chunk_tbl=chunk_tbl,
                    pk_col=pk_col,
                    create_time_col=ct_col,
                    selected_cols=selected_cols,
                    audit_only_col=audit_only_col,
                    avg_mutations=args.avg_mutations,
                    coedit_prob=args.coedit_prob,
                    synthetic_lookup=synthetic_lookup,
                )
                total_entities += chunk_tbl.num_rows
                all_counts_parts.append(counts)
                total_distinct_ticks += n_ticks
                if audit_chunk is not None and audit_chunk.num_rows > 0:
                    if writer is None:
                        writer = pq.ParquetWriter(audit_path, audit_chunk.schema, compression="snappy")
                    writer.write_table(audit_chunk)
                    total_changes += audit_chunk.num_rows
    finally:
        if writer is not None:
            writer.close()

    # If 0 audit changes were produced, still write an empty typed Parquet file.
    if writer is None:
        pk_field = pq.ParquetFile(source_paths[0]).schema_arrow.field(pk_col)
        empty_schema = pa.schema([
            pa.field("row_key", pk_field.type),
            pa.field("field", pa.string()),
            pa.field("before", pa.string()),
            pa.field("after", pa.string()),
            pa.field("at", pa.timestamp("s")),
        ])
        pq.write_table(pa.Table.from_pydict({f.name: [] for f in empty_schema}, schema=empty_schema), audit_path)

    all_counts = np.concatenate(all_counts_parts) if all_counts_parts else np.zeros(0, dtype=np.int64)
    realized_mean = float(all_counts.mean()) if len(all_counts) > 0 else 0.0
    p50 = float(np.percentile(all_counts, 50)) if len(all_counts) > 0 else 0.0
    p95 = float(np.percentile(all_counts, 95)) if len(all_counts) > 0 else 0.0
    mx = int(all_counts.max()) if len(all_counts) > 0 else 0
    unmut_frac = float(np.mean(all_counts == 0)) if len(all_counts) > 0 else 1.0
    distinct_ticks_mean = (total_distinct_ticks / total_entities) if total_entities > 0 else 0.0

    # Write history.json and config.json
    history = {
        "tables": {
            table_name: {
                "audit_log": {
                    "paths": [str(audit_path.resolve())],
                    "key": "row_key",
                    "column": "field",
                    "old_value": "before",
                    "new_value": "after",
                    "changed_at": "at",
                }
            }
        }
    }
    history_path = out_dir / "history.json"
    config_out_path = out_dir / "config.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    config_out_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Compute Parquet sizes and total rows across all tables in config
    base_parquet_bytes = 0
    total_rows_all_tables = 0
    for tbl in config.get("tables", []):
        for p in (tbl.get("source") or {}).get("paths") or []:
            pp = Path(p)
            if pp.exists():
                base_parquet_bytes += pp.stat().st_size
                total_rows_all_tables += pq.ParquetFile(pp).metadata.num_rows
    audit_parquet_bytes = audit_path.stat().st_size if audit_path.exists() else 0

    gen_s = time.perf_counter() - t_start
    meta: dict[str, Any] = {
        "table": table_name,
        "primary_key": pk_col,
        "create_time": ct_col,
        "is_synthetic": is_synthetic,
        "seed": args.seed,
        "n_entities": total_entities,
        "total_rows": total_rows_all_tables,
        "n_audit_changes": total_changes,
        "n_distinct_ticks": total_distinct_ticks,
        "avg_mutations_target": args.avg_mutations,
        "avg_mutations_realized": round(realized_mean, 4),
        "distinct_ticks_per_entity": round(distinct_ticks_mean, 4),
        "mut_per_node_p50": p50,
        "mut_per_node_p95": p95,
        "mut_per_node_max": mx,
        "unmutated_frac": round(unmut_frac, 4),
        "n_mutable_cols": len(all_mutable),
        "n_mutated_cols": k_cols,
        "col_frac": round(k_cols / len(all_mutable), 4),
        "mutated_cols": selected_names,
        "coedit_prob": args.coedit_prob,
        "audit_only_col": audit_only_col,
        "audit_only_categories": list(AUDIT_ONLY_CATEGORIES) if audit_only_col else [],
        "base_parquet_bytes": base_parquet_bytes,
        "audit_parquet_bytes": audit_parquet_bytes,
        "generation_s": round(gen_s, 3),
        "paths": {
            "config": str(config_out_path),
            "history": str(history_path),
            "audit_parquet": str(audit_path),
        },
    }

    if args.verify:
        print("[gen] Verifying workload invariants...", flush=True)
        ver = verify_workload(
            config=config,
            table_name=table_name,
            audit_path=audit_path,
            audit_only_col=audit_only_col,
            mutated_cols=selected_names,
            avg_mutations_target=args.avg_mutations,
        )
        meta["verification"] = ver
        print(
            f"[gen] Verification {'PASSED' if ver['passed'] else 'FAILED'} in {ver['verify_s']}s: "
            f"mean={ver['avg_mutations_realized']}, p50={ver['mut_per_node_p50']}, "
            f"p95={ver['mut_per_node_p95']}, max={ver['mut_per_node_max']}, "
            f"unmutated={ver['unmutated_frac'] * 100:.1f}%, "
            f"audit_only_v0={ver['v0_audit_only_hits']}, audit_only_after={ver['audit_after_hits']}",
            flush=True,
        )
        if not ver["passed"]:
            (out_dir / "workload_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(json.dumps(ver, indent=2), flush=True)
            return 1

    meta_path = out_dir / "workload_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[gen] Done in {gen_s:.2f}s: {total_entities:,} entities, {total_changes:,} audit changes "
        f"(mean={realized_mean:.2f}, p50={p50:.0f}, p95={p95:.0f}, max={mx}, "
        f"unmutated={unmut_frac * 100:.1f}%), audit={audit_parquet_bytes / (1024**2):.2f} MiB -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
