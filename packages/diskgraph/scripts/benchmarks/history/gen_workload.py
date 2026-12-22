#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Streaming vectorized Negative-Binomial (r=2) audit workload generator for DiskGraph history."""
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

AUDIT_ONLY_CATS = ("suspended", "restricted")
BASE_EPOCH_S, CREATE_SPAN_S, HORIZON_SPAN_S = 1_704_067_200, 180 * 86_400, 365 * 86_400
ARROW_TS_SCALE = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}
ELIGIBLE_DTYPES = {"string", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float32", "float64", "bool"}
PA_DT = {"string": pa.string(), "float64": pa.float64(), "int64": pa.int64(), "bool": pa.bool_()}

SYNTH_SPECS: list[tuple[str, str, str, Any, Any]] = [
    ("status", "string", "categorical", ["active", "trial", "vip", "pending"], ["active", "trial", "vip", "pending", *AUDIT_ONLY_CATS]),
    ("tier", "string", "categorical", ["bronze", "silver", "gold", "platinum"], ["bronze", "silver", "gold", "platinum", "diamond"]),
    ("risk_band", "string", "categorical", ["low", "medium", "high", "elevated"], ["low", "medium", "high", "elevated", "critical"]),
    ("kyc_state", "string", "categorical", ["verified", "basic", "enhanced", "pending_review"], ["verified", "basic", "enhanced", "pending_review", "recheck"]),
    ("segment", "string", "categorical", ["consumer", "smb", "midmarket", "enterprise"], ["consumer", "smb", "midmarket", "enterprise", "strategic"]),
    ("plan_code", "string", "categorical", ["free", "starter", "growth", "scale"], ["free", "starter", "growth", "scale", "custom"]),
    *[(n, "float64", "numerical", lo, hi) for n, lo, hi in (
        ("balance", 0.0, 50_000.0), ("credit_limit", 500.0, 100_000.0), ("risk_score", 0.0, 1.0), ("utilization_ratio", 0.0, 1.0),
        ("monthly_spend", 0.0, 25_000.0), ("avg_ticket", 5.0, 2_500.0), ("tenure_score", 0.0, 100.0), ("engagement_score", 0.0, 100.0))],
    *[(n, "int64", "numerical", lo, hi) for n, lo, hi in (("tx_count_30d", 0, 500), ("failed_logins", 0, 25), ("open_tickets", 0, 15), ("reward_points", 0, 100_000))],
    ("is_verified", "bool", "categorical", None, None), ("auto_renew", "bool", "categorical", None, None),
]


def _arrow_to_ceil_s(arr: pa.Array | pa.ChunkedArray) -> np.ndarray:
    arr = arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr
    dt, raw = arr.type, arr.cast(pa.int64()).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    if pa.types.is_timestamp(dt):
        s = ARROW_TS_SCALE[dt.unit]
        return raw if s == 1 else -((-raw) // s)
    return raw * 86_400 if pa.types.is_date32(dt) else (-((-raw) // 1000) if pa.types.is_date64(dt) else raw)


def _col_to_str(col: pa.Array | pa.ChunkedArray) -> pa.Array:
    col = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    return col if pa.types.is_string(col.type) else col.cast(pa.string())


def _draw_nb_counts(rng: np.random.Generator, n: int, avg: float, r: int = 2) -> np.ndarray:
    if n == 0 or avg <= 0.0:
        return np.zeros(n, dtype=np.int64)
    c = rng.negative_binomial(r, float(r) / (float(r) + float(avg)), size=n).astype(np.int64)
    delta = int(round(n * avg)) - int(c.sum())
    if delta > 0:
        np.add.at(c, rng.integers(0, n, size=delta), 1)
    elif delta < 0:
        rem = -delta
        while rem > 0 and len(pos := np.flatnonzero(c > 0)):
            take = min(rem, len(pos))
            c[rng.choice(pos, size=take, replace=False)] -= 1
            rem -= take
    return c


def _gen_synthetic_base(out_dir: Path, table_name: str, n_ent: int, fact_mult: int, chunk: int, seed: int) -> dict[str, Any]:
    rng, ent_p, fact_p = np.random.default_rng(seed), out_dir / f"{table_name}.parquet", out_dir / "events.parquet"
    regions = np.array(["na_east", "na_west", "eu_central", "eu_west", "ap_south", "ap_east"])
    ev_types = np.array(["purchase", "transfer", "refund", "login", "support_msg", "alert"])
    channels = np.array(["web", "ios", "android", "api", "partner"])
    ent_sch = pa.schema([pa.field("entity_id", pa.int64()), pa.field("created_at", pa.timestamp("s")), pa.field("region", pa.string()), pa.field("cohort_id", pa.int64()), *(pa.field(n, PA_DT[dt]) for n, dt, *_ in SYNTH_SPECS)])
    fact_sch = pa.schema([pa.field("event_id", pa.int64()), pa.field("entity_id", pa.int64()), pa.field("event_ts", pa.timestamp("s")), pa.field("amount", pa.float64()), pa.field("event_type", pa.string()), pa.field("channel", pa.string())])
    ew, fw, next_eid = pq.ParquetWriter(ent_p, ent_sch, compression="snappy"), pq.ParquetWriter(fact_p, fact_sch, compression="snappy"), 1
    try:
        for start in range(0, n_ent, chunk):
            b = min(chunk, n_ent - start)
            eids, cts = np.arange(start + 1, start + b + 1, dtype=np.int64), BASE_EPOCH_S + rng.integers(0, CREATE_SPAN_S, size=b, dtype=np.int64)
            cols: dict[str, pa.Array] = {
                "entity_id": pa.array(eids, pa.int64()), "created_at": pa.array(cts, pa.timestamp("s")),
                "region": pa.array(regions[rng.integers(0, len(regions), size=b)], pa.string()), "cohort_id": pa.array(rng.integers(1, 51, size=b, dtype=np.int64), pa.int64()),
                **{name: (pa.array(np.array(a)[rng.integers(0, len(a), size=b)], pa.string()) if dt == "string" else
                          pa.array(np.round(rng.uniform(a, z, size=b), 2), pa.float64()) if dt == "float64" else
                          pa.array(rng.integers(a, z + 1, size=b, dtype=np.int64), pa.int64()) if dt == "int64" else
                          pa.array(rng.integers(0, 2, size=b, dtype=np.int8).astype(bool), pa.bool_())) for name, dt, _, a, z in SYNTH_SPECS},
            }
            ew.write_batch(pa.RecordBatch.from_pydict(cols, schema=ent_sch))
            if (nf := b * fact_mult) > 0:
                le = rng.integers(0, b, size=nf, dtype=np.int64)
                fw.write_batch(pa.RecordBatch.from_pydict({
                    "event_id": pa.array(np.arange(next_eid, next_eid + nf, dtype=np.int64), pa.int64()), "entity_id": pa.array(eids[le], pa.int64()),
                    "event_ts": pa.array(cts[le] + rng.integers(60, HORIZON_SPAN_S, size=nf, dtype=np.int64), pa.timestamp("s")),
                    "amount": pa.array(np.round(rng.lognormal(3.5, 1.1, size=nf), 2), pa.float64()),
                    "event_type": pa.array(ev_types[rng.integers(0, len(ev_types), size=nf)], pa.string()), "channel": pa.array(channels[rng.integers(0, len(channels), size=nf)], pa.string()),
                }, schema=fact_sch))
                next_eid += nf
    finally:
        ew.close(); fw.close()
    ent_cols = [{"name": "entity_id", "ingested_dtype": "int64"}, {"name": "created_at", "ingested_dtype": "timestamp", "semantic_type": "timestamp"},
                {"name": "region", "ingested_dtype": "string", "semantic_type": "categorical"}, {"name": "cohort_id", "ingested_dtype": "int64", "semantic_type": "numerical"},
                *({"name": n, "ingested_dtype": dt, "semantic_type": st} for n, dt, st, *_ in SYNTH_SPECS)]
    fact_cols = [{"name": "event_id", "ingested_dtype": "int64"}, {"name": "entity_id", "ingested_dtype": "int64"}, {"name": "event_ts", "ingested_dtype": "timestamp", "semantic_type": "timestamp"},
                 {"name": "amount", "ingested_dtype": "float64", "semantic_type": "numerical"}, {"name": "event_type", "ingested_dtype": "string", "semantic_type": "categorical"}, {"name": "channel", "ingested_dtype": "string", "semantic_type": "categorical"}]
    return {"dataset_name": f"synthetic_history_{n_ent}", "num_shards": max(1, min(16, math.ceil(n_ent / 100_000))), "timestamp_unit": "seconds", "tables": [
        {"name": table_name, "primary_key": "entity_id", "create_time": "created_at", "columns": ent_cols, "source": {"type": "parquet", "paths": [str(ent_p.resolve())]}},
        {"name": "events", "primary_key": "event_id", "create_time": "event_ts", "columns": fact_cols,
         "fkeys": [{"src_column": "entity_id", "dst_table": table_name, "reverse": {"time": {"table": "events", "column": "event_ts", "unit": "s"}}}],
         "source": {"type": "parquet", "paths": [str(fact_p.resolve())]}}]}


def _discover_mutable_cols(tspec: dict[str, Any], extra_immut: set[str] | None = None) -> list[dict[str, Any]]:
    excl = {tspec.get("primary_key"), tspec.get("create_time"), *(fk.get("src_column") for fk in (tspec.get("fkeys") or [])), *(extra_immut or set())}
    elig = [c for c in tspec.get("columns", []) if c["name"] not in excl and str(c.get("ingested_dtype", "")).lower() in ELIGIBLE_DTYPES]
    first = next((c for c in elig if str(c.get("ingested_dtype", "")).lower() == "string" and any(k in c["name"].lower() for k in ("status", "state"))), None) or next((c for c in elig if str(c.get("ingested_dtype", "")).lower() == "string"), None)
    bk: dict[str, list[dict[str, Any]]] = {"float": [], "int": [], "bool": [], "string": []}
    for c in elig:
        if c is not first:
            dt = str(c.get("ingested_dtype", "")).lower()
            bk["float" if dt.startswith("float") else ("int" if dt.startswith(("int", "uint")) else ("bool" if dt == "bool" else "string"))].append(c)
    out = [first] if first else []
    while any(bk.values()):
        for k in ("float", "int", "bool", "string"):
            if bk[k]: out.append(bk[k].pop(0))
    return out

def _gen_after_typed(rng: np.random.Generator, cname: str, dt: str, v0: pa.Array, ent_c: np.ndarray, is_ao: bool, smap: dict[str, tuple[Any, Any]]) -> pa.Array:
    mc, spec = len(ent_c), smap.get(cname)
    if dt == "string":
        vocab = list(spec[1]) if spec else (([str(x) for x in pc.unique(v0).drop_null().to_pylist()[:12] if str(x) not in AUDIT_ONLY_CATS] or ["state_a", "state_b", "state_c", "state_d"])[:4] + (list(AUDIT_ONLY_CATS) if is_ao else []))
        if is_ao:
            p = np.array([0.22 if t in AUDIT_ONLY_CATS else 1.0 for t in vocab], dtype=np.float64)
            rem = np.array([t not in AUDIT_ONLY_CATS for t in vocab])
            if rem.any(): p[rem] = (1.0 - p[~rem].sum()) / rem.sum()
            picks = rng.choice(len(vocab), size=mc, p=p / p.sum())
        else:
            picks = rng.integers(0, len(vocab), size=mc)
        return pa.array([vocab[i] for i in picks], type=pa.string())
    if dt == "bool":
        v0_np = v0.fill_null(False).to_numpy(zero_copy_only=False).astype(bool, copy=False)
        st = np.flatnonzero(np.r_[True, ent_c[1:] != ent_c[:-1]])
        return pa.array(v0_np[ent_c] ^ (((np.arange(mc, dtype=np.int64) - np.repeat(st, np.diff(np.append(st, mc)))) % 2) == 0), type=pa.bool_())
    if dt in ("float32", "float64"):
        v = v0.drop_null()
        lo, hi = (float(spec[0]), float(spec[1])) if spec else ((float(pc.min(v).as_py()), float(pc.max(v).as_py())) if len(v) else (0.0, 1000.0))
        lo, hi = (lo, hi) if (math.isfinite(lo) and math.isfinite(hi) and hi > lo) else (0.0, 1000.0)
        return pa.array(np.round(rng.uniform(lo, hi, size=mc), 2).astype(np.float32 if dt == "float32" else np.float64))
    dlo, dhi = {"int8": (-120, 120), "int16": (-30_000, 30_000), "uint8": (0, 250), "uint16": (0, 60_000)}.get(dt, (0, 1_000_000))
    v = v0.drop_null()
    lo_i, hi_i = (int(spec[0]), int(spec[1])) if spec else ((max(dlo, int(pc.min(v).as_py())), min(dhi, max(int(pc.min(v).as_py()) + 10, int(pc.max(v).as_py())))) if len(v) else (dlo, dhi))
    lo_i, hi_i = (lo_i, hi_i) if hi_i > lo_i else (dlo, max(dlo + 10, dhi))
    return pa.array(rng.integers(lo_i, hi_i + 1, size=mc, dtype=np.int64), type=pa.int64()).cast(v0.type, safe=False)


def _gen_chunk(rng: np.random.Generator, chunk_tbl: pa.Table, pk_col: str, ct_col: str | None, sel_cols: list[dict[str, Any]],
               ao_col: str | None, avg_mut: float, coedit_p: float, smap: dict[str, tuple[Any, Any]], want_latest: bool, unified_tbl: str | None
) -> tuple[pa.Table | None, np.ndarray, int, pa.Table | None]:
    b = chunk_tbl.num_rows
    counts = _draw_nb_counts(rng, b, avg_mut, r=2)
    m = int(counts.sum())
    if m == 0:
        return None, counts, 0, chunk_tbl if want_latest else None
    k, ent_idx = len(sel_cols), np.repeat(np.arange(b, dtype=np.int64), counts)
    offs = np.cumsum(counts) - counts
    l_ord = np.arange(m, dtype=np.int64) - np.repeat(offs, counts)
    is_co = ((l_ord > 0) & (rng.random(m) < coedit_p)) if (k >= 2 and coedit_p > 0.0) else np.zeros(m, dtype=bool)
    is_co[1:] &= ~is_co[:-1]
    dt = rng.integers(1, max(60, int(HORIZON_SPAN_S / max(avg_mut, 1.0))) + 1, size=m, dtype=np.int64)
    dt[is_co] = 0
    cs = np.concatenate(([0], np.cumsum(dt)))
    ct_s = _arrow_to_ceil_s(chunk_tbl.column(ct_col)) if (ct_col and ct_col in chunk_tbl.column_names) else np.full(b, BASE_EPOCH_S, dtype=np.int64)
    at_s = ct_s[ent_idx] + (cs[1:] - np.repeat(cs[offs], counts))
    col_idx = rng.integers(0, k, size=m, dtype=np.int32)
    if k >= 2:
        co = np.flatnonzero(is_co)
        fix = co[col_idx[co] == col_idx[co - 1]]
        col_idx[fix] = (col_idx[fix] + 1) % k

    pk_arr, parts, latest_upd = chunk_tbl.column(pk_col).combine_chunks(), {k_: [] for k_ in ("pk", "field", "before", "after", "at", "pos")}, {}
    for ci, cspec in enumerate(sel_cols):
        pos = np.flatnonzero(col_idx == ci)
        if not len(pos):
            continue
        cname, dt_s, ent_c = cspec["name"], str(cspec.get("ingested_dtype", "string")).lower(), ent_idx[pos]
        v0_raw = chunk_tbl.column(cname).combine_chunks()
        after_t = _gen_after_typed(rng, cname, dt_s, v0_raw, ent_c, cname == ao_col, smap)
        after_s = _col_to_str(after_t)
        prev_a = pa.concat_arrays([pa.array([None], pa.string()), after_s.slice(0, len(pos) - 1)])
        parts["before"].append(pc.if_else(pa.array(np.r_[True, ent_c[1:] != ent_c[:-1]], pa.bool_()), pc.take(_col_to_str(v0_raw), pa.array(ent_c, pa.int64())), prev_a))
        parts["after"].append(after_s); parts["pk"].append(pc.take(pk_arr, pa.array(ent_c, pa.int64())))
        parts["field"].append(pa.array([cname], pa.string()).take(np.zeros(len(pos), dtype=np.int32)))
        parts["at"].append(pa.array(at_s[pos], pa.timestamp("s"))); parts["pos"].append(pos)
        if want_latest:
            lp = np.flatnonzero(np.r_[ent_c[:-1] != ent_c[1:], True])
            lvals = pc.take(after_t, pa.array(lp, pa.int64())).cast(v0_raw.type, safe=False)
            g = np.arange(b, dtype=np.int64); g[ent_c[lp]] = b + np.arange(len(lp), dtype=np.int64)
            latest_upd[cname] = pc.take(pa.concat_arrays([v0_raw, lvals]), pa.array(g, pa.int64()))

    inv = np.empty(m, dtype=np.int32); inv[np.concatenate(parts["pos"])] = np.arange(m, dtype=np.int32)
    perm = pa.array(inv, pa.int32())
    ad = ({"table_name": pa.array([unified_tbl], pa.string()).take(np.zeros(m, dtype=np.int32))} if unified_tbl else {}) | {
        "row_key": pc.take(pa.concat_arrays(parts["pk"]), perm), "field": pc.take(pa.concat_arrays(parts["field"]), perm),
        "before": pc.take(pa.concat_arrays(parts["before"]), perm), "after": pc.take(pa.concat_arrays(parts["after"]), perm), "at": pc.take(pa.concat_arrays(parts["at"]), perm),
    }
    ltbl = pa.table({n: latest_upd.get(n, chunk_tbl.column(n).combine_chunks()) for n in chunk_tbl.column_names}, schema=chunk_tbl.schema) if want_latest else None
    return pa.table(ad), counts, int(m - int(is_co.sum())), ltbl


def verify_workload(cfg: dict[str, Any], table: str, aud_p: Path, ao_col: str | None, mut_cols: list[str], avg_tgt: float, base_state: str, unified: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    tspec = next(t for t in cfg["tables"] if t["name"] == table)
    pk, ct = tspec["primary_key"], tspec.get("create_time")
    base = pa.concat_tables([pq.read_table(p, columns=[pk] + ([ct] if ct else []) + list(mut_cols)) for p in tspec["source"]["paths"]])
    aud = pq.read_table(aud_p)
    if unified:
        aud = aud.filter(pc.equal(aud.column("table_name"), table))
    n_ent, n_aud = base.num_rows, aud.num_rows
    v0_ao = aud_ao = 0
    if ao_col and ao_col in base.column_names:
        ao = pa.array(list(AUDIT_ONLY_CATS), pa.string())
        v0_ao = int(pc.sum(pc.is_in(_col_to_str(base.column(ao_col)), value_set=ao).cast(pa.int64())).as_py() or 0)
        aud_ao = int(pc.sum(pc.is_in(pc.filter(aud.column("after"), pc.equal(aud.column("field"), ao_col)), value_set=ao).cast(pa.int64())).as_py() or 0)
    if n_aud == 0:
        return {
            "passed": base_state == "latest" or v0_ao == 0,
            "base_state": base_state,
            "n_entities": n_ent,
            "n_audit_changes": 0,
            "missing_pks": 0,
            "create_time_violations": 0,
            "duplicate_cell_time": 0,
            "chain_mismatches": 0,
            "base_mismatches": 0,
            "v0_audit_only_hits": v0_ao,
            "audit_after_hits": aud_ao,
            "avg_mutations_target": avg_tgt,
            "avg_mutations_realized": 0.0,
            "mut_per_node_p50": 0.0,
            "mut_per_node_p95": 0.0,
            "mut_per_node_max": 0,
            "unmutated_frac": 1.0 if n_ent > 0 else 0.0,
            "verify_s": round(time.perf_counter() - t0, 3),
        }
    bpks, apks = base.column(pk).combine_chunks(), aud.column("row_key").combine_chunks()
    if pa.types.is_integer(bpks.type):
        bp, ap = bpks.to_numpy(zero_copy_only=False), apks.to_numpy(zero_copy_only=False)
        order = np.argsort(bp); bps = bp[order]; idx = np.searchsorted(bps, ap); cl = np.minimum(idx, len(bps) - 1)
        miss, ridx = int(np.sum(~((idx < len(bps)) & (bps[cl] == ap)))), order[cl]
    else:
        mp = {v: i for i, v in enumerate(bpks.to_pylist())}
        ridx = np.asarray([mp.get(v, -1) for v in apks.to_pylist()], dtype=np.int64); miss = int(np.sum(ridx < 0))
    at_s = aud.column("at").combine_chunks().cast(pa.timestamp("s")).cast(pa.int64()).to_numpy(zero_copy_only=False)
    ct_v = int(np.sum(at_s <= _arrow_to_ceil_s(base.column(ct))[np.maximum(ridx, 0)])) if (ct and ct in base.column_names) else 0
    fd = pc.dictionary_encode(aud.column("field").combine_chunks())
    fc, fv = fd.indices.to_numpy(zero_copy_only=False).astype(np.int64, copy=False), fd.dictionary.to_pylist()
    so = np.lexsort((at_s, fc, ridx))
    sr, sf, sa = ridx[so], fc[so], at_s[so]
    same = np.r_[False, (sr[1:] == sr[:-1]) & (sf[1:] == sf[:-1])]
    dup = int(np.sum(same & np.r_[False, sa[1:] == sa[:-1]]))
    so_pa = pa.array(so, pa.int64())
    sb, sav = pc.take(aud.column("before").combine_chunks(), so_pa), pc.take(aud.column("after").combine_chunks(), so_pa)
    pa_prev = pa.concat_arrays([pa.array([None], pa.string()), sav.slice(0, n_aud - 1)])
    ch_mm = int(np.sum(same & (~pc.or_(pc.and_(pc.is_null(sb), pc.is_null(pa_prev)), pc.fill_null(pc.equal(sb, pa_prev), False)).to_numpy(zero_copy_only=False))))
    bmask, bcol = ((~same), sb) if base_state == "initial" else (np.r_[~same[1:], True], sav)
    b_mm = 0
    for code, fname in enumerate(fv):
        if len(pf := np.flatnonzero(bmask & (sf == code))):
            exp, act = pc.take(_col_to_str(base.column(fname)), pa.array(sr[pf], pa.int64())), pc.take(bcol, pa.array(pf, pa.int64()))
            b_mm += int(np.sum(~pc.or_(pc.and_(pc.is_null(exp), pc.is_null(act)), pc.fill_null(pc.equal(exp, act), False)).to_numpy(zero_copy_only=False)))
    pe = np.bincount(np.maximum(ridx, 0), minlength=n_ent)
    ok = miss == 0 and ct_v == 0 and dup == 0 and ch_mm == 0 and b_mm == 0 and (base_state == "latest" or v0_ao == 0) and (ao_col is None or aud_ao > 0)
    return {"passed": ok, "base_state": base_state, "n_entities": n_ent, "n_audit_changes": n_aud, "missing_pks": miss, "create_time_violations": ct_v,
            "duplicate_cell_time": dup, "chain_mismatches": ch_mm, "base_mismatches": b_mm, "v0_audit_only_hits": v0_ao, "audit_after_hits": aud_ao,
            "avg_mutations_target": avg_tgt, "avg_mutations_realized": round(float(pe.mean()), 4), "mut_per_node_p50": float(np.percentile(pe, 50)),
            "mut_per_node_p95": float(np.percentile(pe, 95)), "mut_per_node_max": int(pe.max()), "unmutated_frac": round(float(np.mean(pe == 0)), 4), "verify_s": round(time.perf_counter() - t0, 3)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Vectorized DiskGraph history audit workload generator.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset-dir"); src.add_argument("--config"); src.add_argument("--synthetic-rows", type=int)
    p.add_argument("--synthetic-fact-mult", type=int, default=5); p.add_argument("--table", default=None)
    p.add_argument("--avg-mutations", type=float, default=10.0); p.add_argument("--mut-col-frac", type=float, default=0.25)
    p.add_argument("--coedit-prob", type=float, default=0.15); p.add_argument("--base-state", choices=("latest", "initial"), default="latest")
    p.add_argument("--unified-audit", action="store_true"); p.add_argument("--chunk-entities", type=int, default=250_000)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--out-dir", required=True); p.add_argument("--verify", action="store_true")
    args = p.parse_args(argv)
    t0, out_dir, is_synth = time.perf_counter(), Path(args.out_dir).resolve(), args.synthetic_rows is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    smap = {n: (a, z) for n, _, _, a, z in SYNTH_SPECS} if is_synth else {}
    if is_synth:
        table_name = args.table or "entities"
        config = _gen_synthetic_base(out_dir, table_name, args.synthetic_rows, args.synthetic_fact_mult, args.chunk_entities, args.seed)
    else:
        ds = Path(args.dataset_dir).resolve() if args.dataset_dir else Path(args.config).resolve().parent
        if args.dataset_dir and out_dir == ds:
            raise SystemExit(f"--out-dir ({out_dir}) must differ from --dataset-dir ({ds})")
        cfg_p = Path(args.config).resolve() if args.config else (ds / "base_config.json" if (ds / "base_config.json").exists() else ds / "config.json")
        config = json.loads(cfg_p.read_text(encoding="utf-8"))
        for t in config.get("tables", []):
            t["source"]["paths"] = [str(Path(x) if Path(x).is_absolute() else (ds / x).resolve()) for x in t["source"]["paths"]]
        tn = [t["name"] for t in config["tables"]]
        table_name = args.table or ("accounts" if "accounts" in tn else ("entities" if "entities" in tn else next((t["name"] for t in config["tables"] if t.get("primary_key")), tn[0])))

    tspec = next(t for t in config["tables"] if t["name"] == table_name)
    pk_col, ct_col = tspec["primary_key"], tspec.get("create_time")
    all_mut = _discover_mutable_cols(tspec, {"region", "cohort_id"} if is_synth else None)
    if not all_mut:
        raise SystemExit(f"No mutable non-key columns found on table '{table_name}'")
    k_cols = max(1, min(len(all_mut), int(round(max(0.0, min(1.0, args.mut_col_frac)) * len(all_mut)))))
    sel_cols = all_mut[:k_cols]; sel_names = [c["name"] for c in sel_cols]
    ao_col = next((c["name"] for c in sel_cols if str(c.get("ingested_dtype", "")).lower() == "string"), None)

    want_latest = args.base_state == "latest"
    aud_p = out_dir / ("unified_audit.parquet" if args.unified_audit else f"{table_name}_audit.parquet")
    lat_p = out_dir / "base_latest" / f"{table_name}.parquet"
    if want_latest:
        lat_p.parent.mkdir(parents=True, exist_ok=True)
    rcols = None if want_latest else ([pk_col] + ([ct_col] if ct_col else []) + sel_names)
    rng, aw, lw, tot_e, tot_c, tot_t, cparts = np.random.default_rng(args.seed + 10_007), None, None, 0, 0, 0, []
    try:
        for sp in tspec["source"]["paths"]:
            for rb in pq.ParquetFile(sp).iter_batches(batch_size=args.chunk_entities, columns=rcols):
                ctbl = pa.Table.from_batches([rb])
                aud, cnts, nt, ltbl = _gen_chunk(rng, ctbl, pk_col, ct_col, sel_cols, ao_col, args.avg_mutations, args.coedit_prob, smap, want_latest, table_name if args.unified_audit else None)
                tot_e += ctbl.num_rows; cparts.append(cnts); tot_t += nt
                if aud is not None and aud.num_rows:
                    aw = aw or pq.ParquetWriter(aud_p, aud.schema, compression="snappy")
                    aw.write_table(aud); tot_c += aud.num_rows
                if want_latest and ltbl is not None:
                    lw = lw or pq.ParquetWriter(lat_p, ltbl.schema, compression="snappy")
                    lw.write_table(ltbl)
    finally:
        if aw: aw.close()
        if lw: lw.close()
    if aw is None:
        pk_t = pq.ParquetFile(tspec["source"]["paths"][0]).schema_arrow.field(pk_col).type
        flds = ([pa.field("table_name", pa.string())] if args.unified_audit else []) + [pa.field("row_key", pk_t), pa.field("field", pa.string()), pa.field("before", pa.string()), pa.field("after", pa.string()), pa.field("at", pa.timestamp("s"))]
        pq.write_table(pa.Table.from_pydict({f.name: [] for f in flds}, schema=pa.schema(flds)), aud_p)
    if want_latest:
        tspec["source"]["paths"] = [str(lat_p.resolve())]

    aud_cfg = {"paths": [str(aud_p.resolve())], "key": "row_key", "column": "field", "old_value": "before", "new_value": "after", "changed_at": "at"}
    history = {"audit_log": {**aud_cfg, "table_column": "table_name"}} if args.unified_audit else {"tables": {table_name: {"audit_log": aud_cfg}}}
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    ac = np.concatenate(cparts) if cparts else np.zeros(0, dtype=np.int64)
    meta = {
        "table": table_name, "primary_key": pk_col, "create_time": ct_col, "base_state": args.base_state, "unified_audit": args.unified_audit,
        "n_entities": tot_e, "total_rows": sum(pq.ParquetFile(x).metadata.num_rows for t in config["tables"] for x in t["source"]["paths"] if Path(x).exists()),
        "n_audit_changes": tot_c, "n_distinct_ticks": tot_t, "avg_mutations_target": args.avg_mutations,
        "avg_mutations_realized": round(float(ac.mean()) if len(ac) else 0.0, 4), "distinct_ticks_per_entity": round(tot_t / tot_e if tot_e else 0.0, 4),
        "mut_per_node_p50": float(np.percentile(ac, 50)) if len(ac) else 0.0, "mut_per_node_p95": float(np.percentile(ac, 95)) if len(ac) else 0.0,
        "mut_per_node_max": int(ac.max()) if len(ac) else 0, "unmutated_frac": round(float(np.mean(ac == 0)) if len(ac) else 1.0, 4),
        "n_mutable_cols": len(all_mut), "n_mutated_cols": k_cols, "col_frac": round(k_cols / len(all_mut), 4), "mutated_cols": sel_names,
        "base_parquet_bytes": sum(Path(x).stat().st_size for t in config["tables"] for x in t["source"]["paths"] if Path(x).exists()),
        "audit_parquet_bytes": aud_p.stat().st_size if aud_p.exists() else 0, "generation_s": round(time.perf_counter() - t0, 3),
    }
    if args.verify:
        ver = verify_workload(config, table_name, aud_p, ao_col, sel_names, args.avg_mutations, args.base_state, args.unified_audit)
        meta["verification"] = ver
        print(f"[gen] Verify {'PASSED' if ver['passed'] else 'FAILED'} ({ver['verify_s']}s): mean={ver['avg_mutations_realized']}, p50={ver['mut_per_node_p50']}, p95={ver['mut_per_node_p95']}, max={ver['mut_per_node_max']}", flush=True)
        if not ver["passed"]:
            (out_dir / "workload_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(json.dumps(ver, indent=2), flush=True)
            return 1
    (out_dir / "workload_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[gen] Done in {meta['generation_s']:.2f}s: {tot_e:,} entities, {tot_c:,} changes (base={args.base_state}, unified={args.unified_audit}, mean={meta['avg_mutations_realized']:.2f}) -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
