#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E2E verification of history_mode='versions' vs 'event_table' on kumo.engine."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Type

import diskgraph
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

import kumo.engine as ke
from kumo_core.pquery import PredictiveQueryPlanError
from kumo_core.training.export import read_spec, stage_parts
from kumoapi.model_plan import (
    LinkPredOutputType,
    ModelPlan,
    RHSEmbeddingMode,
    RunMode,
    TrainingTableGenerationPlan,
)

EPOCH = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
_UNIT_METRIC_TOKENS = (
    "auroc", "roc_auc", "auprc", "pr_auc", "map@", "mrr", "ndcg", "acc", "f1",
    "precision", "recall", "hit@",
)
_NONNEG_METRIC_TOKENS = ("mae", "rmse", "mse", "smape", "mape", "loss", "huber")


def day_ts(day: int, hours: int = 0) -> int:
    return int((EPOCH + timedelta(days=day, hours=hours)).timestamp())


def day_dt(day: int, hours: int = 0) -> datetime:
    return (EPOCH + timedelta(days=day, hours=hours)).replace(tzinfo=None)


@dataclass(frozen=True)
class AuditChange:
    ticket_id: int
    column: str
    old_value: Optional[str]
    new_value: Optional[str]
    changed_at: int


@dataclass(frozen=True)
class SyntheticFixture:
    data_dir: Path
    history: Dict[str, Any]
    groups: Dict[int, Dict[str, Any]]
    products: Dict[int, Dict[str, Any]]
    initial_tickets: Dict[int, Dict[str, Any]]
    latest_tickets: Dict[int, Dict[str, Any]]
    changes: List[AuditChange]
    orders: List[Dict[str, Any]]

    def state_at(self, ticket_id: int, t_sec: int) -> Dict[str, Any]:
        state = dict(self.initial_tickets[ticket_id])
        for ch in self.changes:
            if ch.ticket_id != ticket_id or ch.changed_at > t_sec:
                continue
            if ch.column == "score":
                state["score"] = None if ch.new_value is None else float(ch.new_value)
            elif ch.column == "group_id":
                state["group_id"] = None if ch.new_value is None else int(ch.new_value)
            else:
                state[ch.column] = ch.new_value
        return state

    def group_intervals(self, ticket_id: int) -> List[Tuple[Optional[int], int, Optional[int]]]:
        cur_group = self.initial_tickets[ticket_id]["group_id"]
        cur_start = self.initial_tickets[ticket_id]["created_at"]
        intervals: List[Tuple[Optional[int], int, Optional[int]]] = []
        for ch in self.changes:
            if ch.ticket_id != ticket_id or ch.column != "group_id":
                continue
            intervals.append((cur_group, cur_start, ch.changed_at))
            cur_group = None if ch.new_value is None else int(ch.new_value)
            cur_start = ch.changed_at
        intervals.append((cur_group, cur_start, None))
        return intervals

    def version_ticks(self, ticket_id: int, lo_sec: int, hi_sec: int) -> List[int]:
        return sorted({
            ch.changed_at for ch in self.changes
            if ch.ticket_id == ticket_id and lo_sec < ch.changed_at <= hi_sec
        })

    def event_rows_in_window(self, lo_sec: int, hi_sec: int) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for tid, init in sorted(self.initial_tickets.items()):
            v0_ts = init["created_at"]
            if lo_sec < v0_ts <= hi_sec:
                rows.append({"ticket_id": tid, "changed_at": v0_ts, **self.state_at(tid, v0_ts)})
            for ts in self.version_ticks(tid, lo_sec, hi_sec):
                rows.append({"ticket_id": tid, "changed_at": ts, **self.state_at(tid, ts)})
        return rows


def write_parquet(
    path: Path, rows: Sequence[Mapping[str, Any]], schema: Mapping[str, pa.DataType]
) -> None:
    pq.write_table(
        pa.table({col: pa.array([r[col] for r in rows], dt) for col, dt in schema.items()}),
        path,
    )


def write_audit_parquet(path: Path, changes: Sequence[AuditChange]) -> None:
    pq.write_table(
        pa.table({
            "row_key": pa.array([c.ticket_id for c in changes], pa.int64()),
            "field": pa.array([c.column for c in changes], pa.string()),
            "before": pa.array([c.old_value for c in changes], pa.string()),
            "after": pa.array([c.new_value for c in changes], pa.string()),
            "at": pa.array([c.changed_at for c in changes], pa.timestamp("s")),
        }),
        path,
    )


def make_history(audit_path: Path) -> Dict[str, Any]:
    return {
        "tables": {
            "tickets": {
                "audit_log": {
                    "paths": [str(audit_path)],
                    "key": "row_key",
                    "column": "field",
                    "old_value": "before",
                    "new_value": "after",
                    "changed_at": "at",
                }
            }
        }
    }


def make_graph(
    data_dir: Path, *, with_products: bool = True, timed: bool = True
) -> ke.Graph:
    conn = ke.FileConnector(root_dir=str(data_dir))
    tcol = "created_at" if timed else None
    spec: List[Tuple[str, str]] = [
        ("groups", "group_id"),
        ("tickets", "ticket_id"),
        ("orders", "order_id"),
    ]
    edges = [
        ke.Edge(src_table="tickets", fkey="group_id", dst_table="groups"),
        ke.Edge(src_table="orders", fkey="ticket_id", dst_table="tickets"),
    ]
    if with_products:
        spec.insert(1, ("products", "product_id"))
        edges.append(ke.Edge(src_table="orders", fkey="product_id", dst_table="products"))
    tables = {
        name: ke.Table.from_source_table(
            conn[f"{name}.parquet"], primary_key=pk, time_column=tcol
        )
        for name, pk in spec
    }
    return ke.Graph(tables=tables, edges=edges)


def time_range_plan(step_days: int, *bounds: int) -> TrainingTableGenerationPlan:
    ranges = ", ".join(
        f"('{day_dt(a).isoformat()}', '{day_dt(b).isoformat()}')"
        for a, b in zip(bounds, bounds[1:])
    )
    return TrainingTableGenerationPlan(
        timeframe_step=step_days, split=f"TimeRangeSplit(ranges=[{ranges}])"
    )


def expect_error(
    fn: Callable[[], Any], exc_type: Type[BaseException], *tokens: str
) -> str:
    try:
        fn()
    except exc_type as err:
        if isinstance(err, AssertionError) and exc_type is not AssertionError:
            raise
        msg = str(err)
        if tokens:
            low = msg.lower()
            assert any(t in low for t in tokens), f"Unexpected error: {msg}"
        return msg.splitlines()[0]
    raise AssertionError(f"Expected {exc_type.__name__} matching {tokens}")


def read_tt_df(tt_path: Path) -> pd.DataFrame:
    df = ds.dataset(str(tt_path), format="parquet").to_table().to_pandas()
    if "TIMESTAMP" in df.columns:
        df["TIMESTAMP_SEC"] = pd.to_datetime(df["TIMESTAMP"], utc=True).dt.as_unit("ns").astype("int64") // 10**9
    return df


def slice_anchor(df: pd.DataFrame, anchor_sec: int) -> Dict[Any, Any]:
    sub = df[df["TIMESTAMP_SEC"] == anchor_sec]
    assert not sub.empty, (
        f"No rows for anchor {anchor_sec}; available={sorted(df['TIMESTAMP_SEC'].unique())}"
    )
    assert sub["ENTITY1"].is_unique, f"Duplicate ENTITY1 rows at anchor {anchor_sec}"
    return dict(zip(sub["ENTITY1"].tolist(), sub["TARGET1"].tolist()))


def tt_anchor_map(
    snap: ke.GraphSnapshot,
    query: str,
    anchor_sec: int,
    *,
    plan: TrainingTableGenerationPlan,
    history_semantics: str = "window_end",
    pq_graph: Optional[ke.Graph | ke.GraphSnapshot] = None,
    cast: Optional[Callable[[Any], Any]] = None,
    drop_na: bool = False,
) -> Dict[Any, Any]:
    pq_obj = ke.PredictiveQuery(pq_graph if pq_graph is not None else snap, query)
    tt = pq_obj.generate_training_table(snap, plan=plan, history_semantics=history_semantics)
    raw = slice_anchor(read_tt_df(tt.train_table_path), anchor_sec)
    out: Dict[Any, Any] = {}
    for k, v in raw.items():
        if drop_na and pd.isna(v):
            continue
        out[int(k)] = cast(v) if cast is not None else v
    return out


def build_fixture(root: Path) -> SyntheticFixture:
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    region_cycle = ["EMEA", "AMER", "APAC", "EMEA"]
    groups_list = [
        {"group_id": gid, "region": reg, "created_at": day_ts(0)}
        for gid, reg in ((10, "EMEA"), (20, "AMER"), (30, "APAC"), (40, "EMEA"))
    ] + [
        {"group_id": gid, "region": region_cycle[i % 4], "created_at": day_ts(0)}
        for i, gid in enumerate(range(50, 130, 10))
    ]
    groups = {g["group_id"]: g for g in groups_list}

    categories = ["cat_a", "cat_b", "cat_c"]
    products_list = [
        {
            "product_id": pid,
            "category": categories[pid % 3],
            "price": float(10 + pid * 5),
            "created_at": day_ts(0),
        }
        for pid in range(1, 9)
    ]
    products = {p["product_id"]: p for p in products_list}

    def _make_ticket(tid: int, created_at: int, status: str, priority: Optional[str], score: float, group_id: int) -> Dict[str, Any]:
        return {"ticket_id": tid, "created_at": created_at, "status": status, "priority": priority, "score": score, "group_id": group_id}

    # T1..T7 encode PIT, carry-forward, mutable-FK, bounce, and trajectory cases around day(14)..day(21).
    priorities = ["P1", "P2", "P3"]
    base_group_cycle = [10, 20, 30, 40]
    all_group_ids = [g["group_id"] for g in groups_list]
    initial_tickets_list: List[Dict[str, Any]] = [
        _make_ticket(*row)
        for row in (
            (1, day_ts(1), "open", "P2", 10.0, 10),
            (2, day_ts(2), "open", "P2", 20.0, 10),
            (3, day_ts(3), "open", "P1", 30.0, 10),
            (4, day_ts(15, 12), "open", "P2", 40.0, 10),
            (5, day_ts(16, 12), "open", "P3", 15.0, 10),
            (6, day_ts(4), "open", "P3", 12.0, 20),
            (7, day_ts(5), "open", "P1", 25.0, 30),
        )
    ] + [
        _make_ticket(
            tid, day_ts(1 + ((tid - 8) * 2) % 45, 6), "open" if tid % 4 != 0 else "closed",
            priorities[tid % 3], float(10 + (tid * 7) % 50), base_group_cycle[tid % 4],
        )
        for tid in range(8, 32)
    ] + [
        _make_ticket(
            tid, day_ts(22 + ((tid - 32) * 3) % 94, 6), "open" if tid % 4 != 0 else "closed",
            priorities[tid % 3], float(12 + (tid * 11) % 60), all_group_ids[tid % len(all_group_ids)],
        )
        for tid in range(32, 96)
    ] + [
        _make_ticket(
            tid, day_ts(50 + idx * 5, 6), "open", None, float(20 + idx * 5),
            all_group_ids[tid % len(all_group_ids)],
        )
        for idx, tid in enumerate(range(96, 101))
    ]
    initial_tickets = {t["ticket_id"]: dict(t) for t in initial_tickets_list}

    changes: List[AuditChange] = [
        AuditChange(tid, col, old, new, day_ts(d, 12))
        for tid, col, old, new, d in (
            (8, "score", "16.0", "18.0", 5),
            (1, "status", "open", "closed", 10), (1, "status", "closed", "open", 16),
            (1, "priority", "P2", "P1", 16), (1, "score", "10.0", "50.0", 16),
            (2, "status", "open", "closed", 25), (2, "priority", "P2", "P3", 25),
            (2, "score", "20.0", "5.0", 25),
            (3, "group_id", "10", "20", 10), (3, "group_id", "20", "10", 25),
            (4, "group_id", "10", "20", 17), (4, "score", "40.0", "80.0", 17),
            (4, "priority", "P2", "P1", 17),
            (5, "group_id", "10", "20", 18), (5, "group_id", "20", "10", 19),
            (6, "score", "12.0", "35.0", 15), (6, "priority", "P3", "P2", 15),
            (6, "score", "35.0", "95.0", 18), (6, "priority", "P2", "P1", 18),
            (6, "score", "95.0", "60.0", 20), (6, "priority", "P1", "P2", 20),
            (7, "group_id", "30", "10", 12),
        )
    ]

    cur_state = {tid: dict(init) for tid, init in initial_tickets.items()}
    for ch in changes:
        if ch.column == "score":
            cur_state[ch.ticket_id]["score"] = float(ch.new_value)  # type: ignore[arg-type]
        elif ch.column == "group_id":
            cur_state[ch.ticket_id]["group_id"] = int(ch.new_value)  # type: ignore[arg-type]
        else:
            cur_state[ch.ticket_id][ch.column] = ch.new_value

    # Post-day(21) mutations on T9..T78 (leaving T81..T95 unchanged for carry-forward).
    for step_idx, ch_day in enumerate(range(23, 115, 2)):
        for offset in range(3):
            tid = 9 + ((step_idx * 3 + offset) % 70)
            if day_ts(ch_day, 12) <= initial_tickets[tid]["created_at"]:
                continue
            st = cur_state[tid]
            old_prio = st["priority"]
            new_prio = priorities[(priorities.index(old_prio) + 1 + (step_idx % 2)) % 3]
            changes.append(AuditChange(tid, "priority", old_prio, new_prio, day_ts(ch_day, 12)))
            st["priority"] = new_prio

            old_score = float(st["score"])
            new_score = float(15 + ((tid * 13 + ch_day * 7) % 85))
            if new_score == old_score:
                new_score += 5.0
            changes.append(
                AuditChange(tid, "score", f"{old_score:.1f}", f"{new_score:.1f}", day_ts(ch_day, 12))
            )
            st["score"] = new_score

            if (step_idx + offset) % 2 == 0:
                old_gid = int(st["group_id"])
                new_gid = all_group_ids[
                    (all_group_ids.index(old_gid) + 1 + (offset % 3)) % len(all_group_ids)
                ]
                changes.append(
                    AuditChange(tid, "group_id", str(old_gid), str(new_gid), day_ts(ch_day, 12))
                )
                st["group_id"] = new_gid

    changes.sort(key=lambda c: (c.changed_at, c.ticket_id, c.column))
    max_t = max(c.changed_at for c in changes) + 1
    stub = SyntheticFixture(data_dir, {}, groups, products, initial_tickets, {}, changes, [])
    latest_tickets = {tid: stub.state_at(tid, max_t) for tid in sorted(initial_tickets)}

    orders: List[Dict[str, Any]] = []
    oid = 1000
    for tid, d_list in ((1, [15, 18]), (2, [15, 17, 19]), (3, [16]), (6, [17, 20]), (7, [15, 19])):
        for d in d_list:
            oid += 1
            orders.append({
                "order_id": oid,
                "ticket_id": tid,
                "product_id": 1 + ((tid + d) % len(products_list)),
                "amount": float(10 + (oid % 5) * 15),
                "created_at": day_ts(d, 12),
            })
    for week_day in range(2, 119, 3):
        o_ts = day_ts(week_day, 12)
        for tid in sorted(initial_tickets):
            if o_ts <= initial_tickets[tid]["created_at"]:
                continue
            if tid <= 7 and day_ts(14) < o_ts <= day_ts(21):
                continue
            if (tid + week_day) % 3 == 0:
                oid += 1
                orders.append({
                    "order_id": oid,
                    "ticket_id": tid,
                    "product_id": 1 + ((tid * 3 + week_day) % len(products_list)),
                    "amount": float(5 + ((tid * 13 + week_day) % 40)),
                    "created_at": o_ts,
                })

    write_parquet(data_dir / "groups.parquet", groups_list, {
        "group_id": pa.int64(), "region": pa.string(), "created_at": pa.timestamp("s"),
    })
    write_parquet(data_dir / "products.parquet", products_list, {
        "product_id": pa.int64(), "category": pa.string(), "price": pa.float64(),
        "created_at": pa.timestamp("s"),
    })
    write_parquet(
        data_dir / "tickets.parquet",
        [latest_tickets[tid] for tid in sorted(latest_tickets)],
        {
            "ticket_id": pa.int64(), "created_at": pa.timestamp("s"), "status": pa.string(),
            "priority": pa.string(), "score": pa.float64(), "group_id": pa.int64(),
        },
    )
    write_parquet(data_dir / "orders.parquet", orders, {
        "order_id": pa.int64(), "ticket_id": pa.int64(), "product_id": pa.int64(),
        "amount": pa.float64(), "created_at": pa.timestamp("s"),
    })
    audit_path = data_dir / "tickets_audit.parquet"
    write_audit_parquet(audit_path, changes)

    return SyntheticFixture(
        data_dir=data_dir,
        history=make_history(audit_path),
        groups=groups,
        products=products,
        initial_tickets=initial_tickets,
        latest_tickets=latest_tickets,
        changes=changes,
        orders=orders,
    )


def fast_model_plan(
    pq_obj: ke.PredictiveQuery,
    snapshot: ke.GraphSnapshot,
    *,
    disable_explain: bool = True,
    max_epochs: int = 1,
    mutator: Optional[Callable[[ModelPlan], None]] = None,
) -> ModelPlan:
    plan = pq_obj.suggest_model_plan(snapshot, run_mode=RunMode.FAST)
    plan.training_job.num_experiments = 1
    plan.training_job.disable_explain = disable_explain
    plan.optimization.max_epochs = max_epochs
    plan.optimization.max_steps_per_epoch = 15
    if mutator is not None:
        mutator(plan)
    return plan


def validate_metrics(
    metrics: Mapping[str, float], context: str, *, max_display: int = 3
) -> str:
    assert metrics, f"Expected non-empty metrics for {context}"
    for key, raw_val in metrics.items():
        val = float(raw_val)
        assert math.isfinite(val), f"Non-finite metric {key}={raw_val!r} for {context}"
        lk = key.lower()
        if lk.endswith("_ap") or lk == "ap" or (
            "loss" not in lk and any(tok in lk for tok in _UNIT_METRIC_TOKENS)
        ):
            assert -1e-6 <= val <= 1.0 + 1e-6, f"Out-of-range metric {key}={val} for {context}"
        elif any(tok in lk for tok in _NONNEG_METRIC_TOKENS):
            assert val >= -1e-6, f"Negative metric {key}={val} for {context}"

    def _priority(k: str) -> Tuple[int, int, str]:
        lk = k.lower()
        split_rank = 0 if lk.startswith("test_") else (1 if lk.startswith("val_") else 2)
        if any(t in lk for t in ("auroc", "mae", "map@", "acc")):
            metric_rank = 0
        elif any(t in lk for t in ("auprc", "rmse", "mrr", "f1")):
            metric_rank = 1
        elif "loss" in lk:
            metric_rank = 3
        else:
            metric_rank = 2
        return (split_rank, metric_rank, lk)

    ordered = sorted(metrics.items(), key=lambda kv: _priority(kv[0]))
    return ", ".join(f"{k}={float(v):.4f}" for k, v in ordered[:max_display])


def fit_predict_detailed(
    snapshot: ke.GraphSnapshot,
    query: str,
    *,
    pq_graph: Optional[ke.Graph | ke.GraphSnapshot] = None,
    tt_plan: Optional[TrainingTableGenerationPlan] = None,
    history_semantics: str = "window_end",
    pred_time: Optional[datetime] = None,
    disable_explain: bool = True,
    max_epochs: int = 1,
    mutator: Optional[Callable[[ModelPlan], None]] = None,
    predict_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, ke.Trainer, ke.PredictionResult, ke.TrainingResult]:
    pq_obj = ke.PredictiveQuery(pq_graph if pq_graph is not None else snapshot, query)
    tt_kwargs: Dict[str, Any] = {"history_semantics": history_semantics}
    if tt_plan is not None:
        tt_kwargs["plan"] = tt_plan
    tt = pq_obj.generate_training_table(snapshot, **tt_kwargs)
    plan = fast_model_plan(
        pq_obj, snapshot, disable_explain=disable_explain, max_epochs=max_epochs, mutator=mutator
    )
    trainer = ke.Trainer(plan)
    fit_res = trainer.fit(tt, snapshot=snapshot)
    validate_metrics(fit_res.metrics, f"fit({query})")
    if not disable_explain:
        assert fit_res.explanations._failure is None, fit_res.explanations._failure
        avail = fit_res.explanations.availability
        assert avail["samples"].available and avail["gradient"].available, avail

    pt_kwargs: Dict[str, Any] = {"history_semantics": history_semantics}
    if pred_time is not None:
        pt_kwargs["prediction_time"] = pred_time
    if trainer.training_table_generation_plan is not None:
        pt_kwargs["plan"] = trainer.training_table_generation_plan
    pred_tbl = pq_obj.generate_prediction_table(snapshot, **pt_kwargs)
    pred_res = trainer.predict(pred_tbl, snapshot=snapshot, **(predict_kwargs or {}))
    if (predict_kwargs or {}).get("explanations"):
        exp_res = pred_res.explanations._result
        assert exp_res is not None and exp_res.failure is None, exp_res
        assert exp_res.samples.status == "complete" and pred_res.explanations.samples()

    pred_df = pred_res.frame
    assert len(pred_df) > 0, f"Empty prediction frame for {query}"
    unthresholded_bin = (
        {"True_PROB", "False_PROB"} <= set(pred_df.columns)
        and (predict_kwargs or {}).get("binary_classification_threshold") is None
    )
    if {"True_PROB", "False_PROB"} <= set(pred_df.columns):
        for pcol in ("True_PROB", "False_PROB"):
            assert pred_df[pcol].notna().all() and pred_df[pcol].between(0.0, 1.0).all()
    for col in ("TARGET_PRED", "SCORE", "CLASS", "PREDICTED"):
        if col == "TARGET_PRED" and unthresholded_bin:
            continue
        if col in pred_df.columns:
            assert pred_df[col].notna().all(), f"NaN in {col} for {query}"
    return pred_df, trainer, pred_res, fit_res


def assert_predictions_close(df_a: pd.DataFrame, df_b: pd.DataFrame, label: str) -> None:
    assert list(df_a.columns) == list(df_b.columns) and len(df_a) == len(df_b), label
    sort_cols = [
        c for c in ("ENTITY", "ANCHOR_TIMESTAMP", "TIMESTAMP", "created_at", "CLASS")
        if c in df_a.columns
    ]
    a = df_a.sort_values(sort_cols).reset_index(drop=True) if sort_cols else df_a.reset_index(drop=True)
    b = df_b.sort_values(sort_cols).reset_index(drop=True) if sort_cols else df_b.reset_index(drop=True)
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and not pd.api.types.is_bool_dtype(a[col]):
            va = a[col].to_numpy(dtype=float, na_value=np.nan)
            vb = b[col].to_numpy(dtype=float, na_value=np.nan)
            assert np.allclose(va, vb, rtol=1e-4, atol=1e-4, equal_nan=True), (
                f"{label}:{col}: {va[:5]} vs {vb[:5]}"
            )
        else:
            sa = a[col].where(a[col].notna(), None).tolist()
            sb = b[col].where(b[col].notna(), None).tolist()
            assert sa == sb, f"{label}:{col}"


def assert_forecast_horizons(df: pd.DataFrame, expected_steps: int) -> None:
    assert {"ENTITY", "TARGET_PRED"} <= set(df.columns), list(df.columns)
    hcol = (
        "TIMESTAMP" if "TIMESTAMP" in df.columns
        else next(c for c in df.columns if c not in ("ENTITY", "TARGET_PRED", "ANCHOR_TIMESTAMP"))
    )
    assert (df.groupby("ENTITY")[hcol].nunique() == expected_steps).all()


def run_signal_ablations(
    root: Path, record: Callable[[str, str, str, str], None]
) -> None:
    def _run_one(case_id: str, title: str, *, is_mutfk: bool, seed: int) -> None:
        rng = np.random.default_rng(seed)
        abl_root = root / case_id
        data_dir = abl_root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        ke.configure(scratch_dir=str(abl_root / "scratch"))

        n_groups = 24 if is_mutfk else 10
        groups_rows = [
            {
                "group_id": g,
                "region": ("HIGH" if g <= 12 else "LOW") if is_mutfk else f"R{g % 3}",
                "risk_score": (90.0 if g <= 12 else 10.0) if is_mutfk else 50.0,
                "created_at": day_ts(0),
            }
            for g in range(1, n_groups + 1)
        ]
        write_parquet(data_dir / "groups.parquet", groups_rows, {
            "group_id": pa.int64(), "region": pa.string(), "risk_score": pa.float64(),
            "created_at": pa.timestamp("s"),
        })

        changes: List[AuditChange] = []
        orders: List[Dict[str, Any]] = []
        latest_tickets: List[Dict[str, Any]] = []
        oid = 0
        def _apply_step(
            tid: int, ts: int, y: Optional[int], cur_score: float, cur_prio: str, cur_gid: int
        ) -> Tuple[float, str, int]:
            if not is_mutfk:
                assert y is not None
                new_score = round(float(rng.normal(85.0 if y == 1 else 15.0, 5.0)), 2)
                new_prio = "P1" if y == 1 else "P3"
                changes.append(AuditChange(tid, "score", f"{cur_score:.2f}", f"{new_score:.2f}", ts))
                if new_prio != cur_prio:
                    changes.append(AuditChange(tid, "priority", cur_prio, new_prio, ts))
                return new_score, new_prio, cur_gid
            new_gid = int(
                rng.integers(1, 25) if y is None else (rng.integers(1, 13) if y == 1 else rng.integers(13, 25))
            )
            if new_gid != cur_gid:
                changes.append(AuditChange(tid, "group_id", str(cur_gid), str(new_gid), ts))
            return cur_score, cur_prio, new_gid

        for tid in range(1, 601):
            cur_score, cur_prio = 50.0, "P2"
            cur_gid = int(rng.integers(1, n_groups + 1))
            noise = round(float(rng.normal(0.0, 1.0)), 2)
            for w in range(1, 17):
                y = int(rng.random() < 0.5)
                cur_score, cur_prio, cur_gid = _apply_step(tid, day_ts(7 * w - 1), y, cur_score, cur_prio, cur_gid)
                if rng.random() < (0.95 if y == 1 else 0.05):
                    oid += 1
                    orders.append({
                        "order_id": oid,
                        "ticket_id": tid,
                        "amount": round(float(rng.uniform(10.0, 50.0)), 2),
                        "created_at": day_ts(7 * w + 3),
                    })
            # Overwrite after final test window so latest-only baseline collapses to ~0.50.
            end_y = int(rng.random() < 0.5) if not is_mutfk else None
            cur_score, cur_prio, cur_gid = _apply_step(tid, day_ts(125), end_y, cur_score, cur_prio, cur_gid)
            latest_tickets.append({
                "ticket_id": tid,
                "created_at": day_ts(0),
                "score": cur_score if not is_mutfk else noise,
                "priority": cur_prio if not is_mutfk else "P2",
                "group_id": cur_gid,
            })

        write_parquet(data_dir / "tickets.parquet", latest_tickets, {
            "ticket_id": pa.int64(), "created_at": pa.timestamp("s"), "score": pa.float64(),
            "priority": pa.string(), "group_id": pa.int64(),
        })
        write_parquet(data_dir / "orders.parquet", orders, {
            "order_id": pa.int64(), "ticket_id": pa.int64(), "amount": pa.float64(),
            "created_at": pa.timestamp("s"),
        })
        audit_path = data_dir / "tickets_audit.parquet"
        write_audit_parquet(audit_path, changes)

        graph = make_graph(data_dir, with_products=False)
        history = make_history(audit_path)
        tt_plan = time_range_plan(7, 7, 77, 98, 119)
        query = "PREDICT COUNT(orders.*, 0, 7, days) > 0 FOR EACH tickets.ticket_id"

        scores: Dict[str, Tuple[float, float, float]] = {}
        for tag, snap_kwargs in (
            ("baseline", {}),
            ("versions", {"history": history, "history_mode": "versions", "allow_mutable_fkeys": is_mutfk}),
            ("event_table", {"history": history, "history_mode": "event_table", "allow_mutable_fkeys": is_mutfk}),
        ):
            t_run = time.monotonic()
            snap = graph.snapshot(**snap_kwargs)
            pq_obj = ke.PredictiveQuery(snap, query)
            tt = pq_obj.generate_training_table(snap, plan=tt_plan)
            plan = pq_obj.suggest_model_plan(snap, run_mode=RunMode.FAST)
            plan.training_job.num_experiments = 1
            plan.training_job.disable_explain = True
            plan.training_job.manual_seed = 42
            plan.optimization.max_epochs = 8
            plan.optimization.max_steps_per_epoch = 100
            plan.optimization.base_lr = [0.001]
            plan.optimization.weight_decay = [1e-6]
            plan.optimization.batch_size = [256]
            plan.optimization.lr_scheduler = [{
                "name": "cosine_with_warmup",
                "interval": "step",
                "kwargs": {"warmup_ratio_or_steps": 0.1},
            }]
            plan.model_architecture.activation = ["relu"]
            plan.model_architecture.num_pre_message_passing_layers = [1]
            plan.model_architecture.num_post_message_passing_layers = [1]
            plan.model_architecture.model = [{
                "name": "GNN",
                "channels": [128],
                "aggregation": [["sum", "mean", "max"]],
                "dropout": [0.0],
            }]
            fit_res = ke.Trainer(plan).fit(tt, snapshot=snap)
            validate_metrics(fit_res.metrics, f"{case_id}({tag})")
            scores[tag] = (
                float(fit_res.metrics["val_auroc"]),
                float(fit_res.metrics["test_auroc"]),
                time.monotonic() - t_run,
            )

        base_val, base_test, base_s = scores["baseline"]
        ver_val, ver_test, ver_s = scores["versions"]
        ev_val, ev_test, ev_s = scores["event_table"]
        assert base_test < 0.65, f"{case_id}: baseline test_auroc={base_test:.4f}"
        assert ver_test >= 0.85 and (ver_test - base_test) >= 0.25, (
            f"{case_id}: versions={ver_test:.4f} vs baseline={base_test:.4f}"
        )
        assert ev_test >= 0.85, f"{case_id}: event_table={ev_test:.4f}"
        record(
            "ablation",
            title,
            "PASS",
            f"test_auroc: baseline={base_test:.4f} ({base_s:.1f}s) | "
            f"versions={ver_test:.4f} ({ver_s:.1f}s) | "
            f"event_table={ev_test:.4f} ({ev_s:.1f}s) "
            f"[val: {base_val:.3f}/{ver_val:.3f}/{ev_val:.3f}]",
        )

    _run_one("ab1_node_feat", "AB1. Signal ablation: PIT node features (score/prio)", is_mutfk=False, seed=12345)
    _run_one("ab2_mut_fk", "AB2. Signal ablation: PIT mutable FK (tickets->groups)", is_mutfk=True, seed=54321)


def print_summary(results: List[Tuple[str, str, str, str]], elapsed: float) -> int:
    print("\n" + "=" * 124)
    print(f"{'MODE':<13} | {'CASE':<54} | {'STATUS':<6} | DETAIL")
    print("-" * 124)
    for mode, case, status, detail in results:
        print(f"{mode:<13} | {case:<54} | {status:<6} | {detail}")
    print("=" * 124)
    failed = [r for r in results if r[2] != "PASS"]
    print(f"Summary: {len(results) - len(failed)}/{len(results)} checks passed in {elapsed:.1f}s.")
    return 0 if not failed else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="E2E verification of history_mode='versions' vs 'event_table'."
    )
    parser.add_argument("--only-ablations", action="store_true")
    parser.add_argument("--skip-ablations", action="store_true")
    args = parser.parse_args(argv)
    if args.only_ablations and args.skip_ablations:
        parser.error("--only-ablations and --skip-ablations are mutually exclusive")

    t0 = time.monotonic()
    results: List[Tuple[str, str, str, str]] = []

    def record(mode: str, case: str, status: str, detail: str) -> None:
        results.append((mode, case, status, detail))
        print(f"[{status:4s}] ({mode:11s}) {case}: {detail}", flush=True)

    if args.only_ablations:
        with tempfile.TemporaryDirectory(prefix="kumo_versions_abl_") as tmp_str:
            run_signal_ablations(Path(tmp_str), record)
        return print_summary(results, time.monotonic() - t0)

    with tempfile.TemporaryDirectory(prefix="kumo_versions_e2e_") as tmp_str:
        tmp = Path(tmp_str)
        scratch_dir = tmp / "scratch"
        ke.configure(scratch_dir=str(scratch_dir))

        fixture = build_fixture(tmp)
        graph = make_graph(fixture.data_dir)
        graph.validate()

        # --- Part 1: Oracle & refusal checks ---
        msg_v0 = expect_error(
            lambda: graph.snapshot(history=fixture.history, history_mode="versions"),
            ValueError, "foreign", "fkey",
        )
        record("versions", "0. refuse mutable FK by default", "PASS", msg_v0[:90])

        ver_snap = graph.snapshot(
            history=fixture.history, history_mode="versions", allow_mutable_fkeys=True
        )
        ev_snap = graph.snapshot(
            history=fixture.history, history_mode="event_table", allow_mutable_fkeys=True
        )
        assert ver_snap.id != ev_snap.id
        assert "tickets" in ver_snap.versioned_tables()
        assert ev_snap.versioned_tables() == {}
        assert any(t["table_name"] == "tickets__events" for t in ev_snap.graph_config["tables"])

        tau_day = 14
        tau_sec, win_hi_sec = day_ts(tau_day), day_ts(tau_day + 7)
        t_plan = time_range_plan(7, tau_day, tau_day + 7, tau_day + 14, tau_day + 21)

        def ticket_orders(tid: int) -> List[float]:
            return [
                float(o["amount"]) for o in fixture.orders
                if o["ticket_id"] == tid and tau_sec < o["created_at"] <= win_hi_sec
            ]

        # V1: PIT entity filter + child agg + unmaterialized PQ(graph)
        q_v1 = "PREDICT COUNT(orders.*, 0, 7, days) FOR EACH tickets.ticket_id WHERE tickets.status = 'open'"
        q_v6b = "PREDICT MAX(tickets__versions.score, 0, 7, days) FOR EACH tickets.ticket_id"
        got_v1 = tt_anchor_map(ver_snap, q_v1, tau_sec, plan=t_plan, cast=int)
        expected_v1 = {
            tid: len(ticket_orders(tid))
            for tid, init in fixture.initial_tickets.items()
            if init["created_at"] <= tau_sec and fixture.state_at(tid, tau_sec)["status"] == "open"
        }
        assert got_v1 == expected_v1 and 1 not in got_v1 and got_v1[2] == 3
        assert tt_anchor_map(ver_snap, q_v1, tau_sec, plan=t_plan, pq_graph=graph, cast=int) == expected_v1
        assert ke.PredictiveQuery(graph, q_v6b).suggest_model_plan(ver_snap) is not None
        record(
            "versions", "1. PIT entity filter + child agg", "PASS",
            f"exact oracle match ({len(got_v1)} open tickets at tau; T1 excluded, T2=3)",
        )

        # V2: Entity state target (carry-forward)
        q_v2 = "PREDICT tickets.priority FOR EACH tickets.ticket_id WHERE tickets.status = 'open'"
        df_v2 = read_tt_df(ke.PredictiveQuery(ver_snap, q_v2).generate_training_table(ver_snap).train_table_path)
        assert df_v2["ENTITY1"].is_unique, "Duplicate ENTITY1 rows in V2 training table"
        got_v2 = dict(zip(df_v2["ENTITY1"].tolist(), df_v2["TARGET1"].tolist()))
        expected_v2 = {
            tid: fixture.state_at(tid, init["created_at"])["priority"]
            for tid, init in fixture.initial_tickets.items()
            if fixture.state_at(tid, init["created_at"])["status"] == "open"
            and fixture.state_at(tid, init["created_at"])["priority"] is not None
        }
        unchanged_tids = [
            tid for tid in expected_v2 if not any(ch.ticket_id == tid for ch in fixture.changes)
        ]
        assert got_v2 == expected_v2 and got_v2[2] == "P2" and unchanged_tids
        assert all(got_v2[tid] == fixture.initial_tickets[tid]["priority"] for tid in unchanged_tids)
        assert all(pd.notna(v) for v in got_v2.values())
        record(
            "versions", "2. Entity state target (carry-forward)", "PASS",
            f"exact oracle match ({len(got_v2)} rows; T2='P2' carried forward, zero NULLs)",
        )

        # V3: 1-hop mutable-FK filter
        q_v3 = "PREDICT COUNT(orders.*, 0, 7, days) FOR EACH tickets.ticket_id WHERE groups.region = 'EMEA'"
        got_v3 = tt_anchor_map(ver_snap, q_v3, tau_sec, plan=t_plan, cast=int)
        expected_v3 = {
            tid: len(ticket_orders(tid))
            for tid, init in fixture.initial_tickets.items()
            if init["created_at"] <= tau_sec
            and (gid := fixture.state_at(tid, tau_sec)["group_id"]) is not None
            and fixture.groups[gid]["region"] == "EMEA"
        }
        assert got_v3 == expected_v3 and 3 not in got_v3 and got_v3[7] == 2
        record(
            "versions", "3. 1-hop mutable-FK filter", "PASS",
            f"exact oracle match ({len(got_v3)} EMEA tickets; T3 excluded, T7=2)",
        )

        def oracle_group_rows(semantics: str) -> Dict[int, List[Tuple[int, float, str]]]:
            per_group: Dict[int, List[Tuple[int, float, str]]] = {gid: [] for gid in fixture.groups}
            for tid, init in fixture.initial_tickets.items():
                fact_ts = init["created_at"]
                if not (tau_sec < fact_ts <= win_hi_sec):
                    continue
                st = fixture.state_at(tid, win_hi_sec if semantics == "window_end" else fact_ts)
                if st["group_id"] is not None:
                    per_group[st["group_id"]].append((fact_ts, float(st["score"]), str(st["priority"])))
            for rows in per_group.values():
                rows.sort(key=lambda item: item[0])
            return per_group

        def oracle_reverse_tickets(semantics: str) -> Tuple[Dict[int, int], Dict[int, float]]:
            if semantics == "anytime_in_window":
                counts = {gid: 0 for gid in fixture.groups}
                for tid, init in fixture.initial_tickets.items():
                    if tau_sec < init["created_at"] <= win_hi_sec:
                        for gid in {
                            g for g, ts0, ts1 in fixture.group_intervals(tid)
                            if g is not None and ts0 <= win_hi_sec and (ts1 is None or ts1 > tau_sec)
                        }:
                            counts[gid] += 1
                return counts, {gid: 0.0 for gid in fixture.groups}
            grouped = oracle_group_rows(semantics)
            return (
                {g: len(rows) for g, rows in grouped.items()},
                {g: sum(s for _, s, _ in rows) for g, rows in grouped.items()},
            )

        # V4: Reverse mutable-FK COUNT under A/B/C
        q_v4 = "PREDICT COUNT(tickets.*, 0, 7, days) FOR EACH groups.group_id"
        got_v4_by_sem: Dict[str, Dict[int, int]] = {}
        for sem in ("window_end", "fact_time", "anytime_in_window"):
            got_sem = tt_anchor_map(ver_snap, q_v4, tau_sec, plan=t_plan, history_semantics=sem, cast=int)
            assert got_sem == oracle_reverse_tickets(sem)[0], f"V4 ({sem})"
            got_v4_by_sem[sem] = got_sem
        a_res, b_res, c_res = (
            {g: got_v4_by_sem[s][g] for g in (10, 20, 30, 40)}
            for s in ("window_end", "fact_time", "anytime_in_window")
        )
        assert a_res != b_res and b_res != c_res and a_res != c_res
        record("versions", "4. Reverse mutable-FK COUNT (A/B/C)", "PASS", f"A={a_res} != B={b_res} != C={c_res}")

        # V5: Scalar SUM(score) under A/B + C fail-closed
        q_v5 = "PREDICT SUM(tickets.score, 0, 7, days) FOR EACH groups.group_id"
        v5_got: Dict[str, Dict[int, float]] = {}
        for sem in ("window_end", "fact_time"):
            got_s = tt_anchor_map(ver_snap, q_v5, tau_sec, plan=t_plan, history_semantics=sem, cast=float)
            assert got_s == oracle_reverse_tickets(sem)[1], f"V5 ({sem})"
            v5_got[sem] = {g: got_s[g] for g in (10, 20, 30, 40)}
        assert v5_got["window_end"] != v5_got["fact_time"]
        expect_error(
            lambda: ke.PredictiveQuery(ver_snap, q_v5).generate_training_table(
                ver_snap, plan=t_plan, history_semantics="anytime_in_window"
            ),
            Exception, "anytime_in_window", "changed column",
        )
        record(
            "versions", "5. Scalar SUM(score) (A/B + C fail-closed)", "PASS",
            f"A={v5_got['window_end']}, B={v5_got['fact_time']}; C refused cleanly",
        )

        # V6: Virtual tickets__versions (COUNT / MAX / P1)
        q_v6a = "PREDICT COUNT(tickets__versions.*, 0, 7, days) FOR EACH tickets.ticket_id"
        q_v6c = (
            "PREDICT COUNT(tickets__versions.* WHERE tickets__versions.priority = 'P1', 0, 7, days) > 0 "
            "FOR EACH tickets.ticket_id"
        )
        active_tids = [tid for tid, init in fixture.initial_tickets.items() if init["created_at"] <= tau_sec]
        got_v6a = tt_anchor_map(ver_snap, q_v6a, tau_sec, plan=t_plan, cast=int)
        exp_v6a = {tid: len(fixture.version_ticks(tid, tau_sec, win_hi_sec)) for tid in active_tids}
        assert got_v6a == exp_v6a and got_v6a[6] == 3 and got_v6a[2] == 0 and got_v6a[1] == 1

        got_v6b = tt_anchor_map(ver_snap, q_v6b, tau_sec, plan=t_plan, cast=float, drop_na=True)
        exp_v6b = {
            tid: max(float(fixture.state_at(tid, ts)["score"]) for ts in ticks)
            for tid in active_tids
            if (ticks := fixture.version_ticks(tid, tau_sec, win_hi_sec))
        }
        assert got_v6b == exp_v6b and got_v6b[6] == 95.0

        got_v6c = tt_anchor_map(ver_snap, q_v6c, tau_sec, plan=t_plan, cast=bool)
        exp_v6c = {
            tid: any(fixture.state_at(tid, ts)["priority"] == "P1" for ts in fixture.version_ticks(tid, tau_sec, win_hi_sec))
            for tid in active_tids
        }
        assert got_v6c == exp_v6c and got_v6c[6] and not got_v6c[2] and got_v6c[1]
        record(
            "versions", "6. Virtual tickets__versions (COUNT/MAX/P1)", "PASS",
            "bit-exact oracle match (T6: cnt=3, max_score=95.0, hit_P1=True; T2: cnt=0)",
        )

        # E1..E6: event_table oracle & limitation checks
        msg_e1 = expect_error(
            lambda: ke.PredictiveQuery(ev_snap, q_v1).validate(),
            PredictiveQueryPlanError, "status",
        )
        record("event_table", "1. Original PQL rejected (moved cols)", "PASS", msg_e1[:90])

        q_e2 = (
            "PREDICT COUNT(orders.*, 0, 7, days) FOR EACH tickets.ticket_id "
            "WHERE LAST(tickets__events.status, -INF, 0) = 'open'"
        )
        got_e2 = tt_anchor_map(ev_snap, q_e2, tau_sec, plan=t_plan, cast=int)
        assert got_e2 == expected_v1
        record("event_table", "2. Rewritten LAST(status, -INF, 0) filter", "PASS", f"matches PIT oracle ({len(got_e2)} open tickets at tau)")

        q_e3a = (
            "PREDICT LAST(tickets__events.priority, 0, 7, days) FOR EACH tickets.ticket_id "
            "WHERE LAST(tickets__events.status, -INF, 0) = 'open'"
        )
        got_e3a = tt_anchor_map(ev_snap, q_e3a, tau_sec, plan=t_plan)
        t2_val = got_e3a.get(2)
        assert (t2_val is None or pd.isna(t2_val)) and got_e3a.get(6) == "P2"
        q_e3b = (
            "PREDICT LAST(tickets__events.priority, -INF, 7, days) FOR EACH tickets.ticket_id "
            "WHERE LAST(tickets__events.status, -INF, 0) = 'open'"
        )
        got_e3b = tt_anchor_map(ev_snap, q_e3b, tau_sec, plan=t_plan)
        exp_e3b = {
            tid: fixture.state_at(tid, win_hi_sec)["priority"]
            for tid, init in fixture.initial_tickets.items()
            if init["created_at"] <= tau_sec
            and fixture.state_at(tid, tau_sec)["status"] == "open"
            and fixture.state_at(tid, win_hi_sec)["priority"] is not None
        }
        assert got_e3b == exp_e3b and got_e3b[2] == "P2" and all(pd.notna(v) for v in got_e3b.values())
        record(
            "event_table", "3. LAST(priority, -INF, 7) carry-forward", "PASS",
            f"(0, 7) T2 -> {t2_val!r}; (-INF, 7) matches PIT oracle ({len(got_e3b)} tickets, T2={got_e3b[2]!r})",
        )

        join_msg = expect_error(
            lambda: ke.PredictiveQuery(ev_snap, q_v3).validate(),
            PredictiveQueryPlanError, "join", "path", "groups", "connect", "reach",
        )[:60]
        q_e4_fk = "PREDICT LAST(tickets__events.group_id, -INF, 7, days) FOR EACH tickets.ticket_id"
        got_e4_fk = tt_anchor_map(ev_snap, q_e4_fk, tau_sec, plan=t_plan, cast=int)
        exp_e4_fk = {
            tid: int(fixture.state_at(tid, win_hi_sec)["group_id"])
            for tid, t in fixture.initial_tickets.items()
            if t["created_at"] <= tau_sec and fixture.state_at(tid, win_hi_sec)["group_id"] is not None
        }
        assert got_e4_fk == exp_e4_fk
        record(
            "event_table", "4. LAST(group_id) FK target works; 2-hop filter rejected", "PASS",
            f"LAST(group_id) matched {len(got_e4_fk)} tickets | 2-hop join: {join_msg!r}",
        )

        q_e5 = "PREDICT COUNT(tickets__events.*, 0, 7, days) FOR EACH groups.group_id"
        got_e5_all = tt_anchor_map(ev_snap, q_e5, tau_sec, plan=t_plan, cast=int)
        exp_event_counts = {gid: 0 for gid in fixture.groups}
        for row in fixture.event_rows_in_window(tau_sec, win_hi_sec):
            if row["group_id"] is not None:
                exp_event_counts[row["group_id"]] += 1
        assert got_e5_all == exp_event_counts
        got_e5 = {g: got_e5_all[g] for g in (10, 20, 30, 40)}
        assert got_e5 not in (a_res, b_res, c_res)
        record(
            "event_table", "5. Reverse FK ghost/event overcounting", "PASS",
            f"event_table={got_e5} diverges from ground truth A={a_res}, B={b_res}, C={c_res}",
        )

        q_e6 = "PREDICT COUNT(tickets__events.*, 0, 7, days) FOR EACH tickets.ticket_id"
        got_e6 = tt_anchor_map(ev_snap, q_e6, tau_sec, plan=t_plan, cast=int)
        assert got_e6 == exp_v6a
        record("event_table", "6. Change-count trajectory", "PASS", f"exact match ({len(got_e6)} tickets; T6=3, T2=0, T1=1)")

        # --- Part 2: End-to-end Trainer.fit() + Trainer.predict() across all ML task kinds ---
        fit_plan = time_range_plan(7, 21, 63, 84, 105)
        lp_fit_plan = time_range_plan(7, 21, 84, 91, 98)
        pred_anchor = day_dt(112)

        q_bin_v = "PREDICT COUNT(orders.*, 0, 7, days) > 0 FOR EACH tickets.ticket_id WHERE tickets.status = 'open'"
        q_bin_e = (
            "PREDICT COUNT(orders.*, 0, 7, days) > 0 FOR EACH tickets.ticket_id "
            "WHERE LAST(tickets__events.status, -INF, 0) = 'open'"
        )
        q_mc_e = "PREDICT LAST(tickets__events.priority, -INF, 7, days) FOR EACH tickets.ticket_id"
        q_mc_e_fk = "PREDICT LAST(tickets__events.group_id, -INF, 7, days) FOR EACH tickets.ticket_id"
        q_reg_e = (
            "PREDICT SUM(orders.amount, 0, 7, days) FOR EACH tickets.ticket_id "
            "WHERE LAST(tickets__events.status, -INF, 0) = 'open'"
        )
        q_lp_unver_rank = "PREDICT LIST_DISTINCT(orders.product_id, 0, 7, days) RANK TOP 3 FOR EACH tickets.ticket_id"
        q_lp_unver_cls = "PREDICT LIST_DISTINCT(orders.product_id, 0, 7, days) CLASSIFY FOR EACH tickets.ticket_id"
        q_lp_ver_rhs = "PREDICT LIST_DISTINCT(orders.ticket_id, 0, 7, days) RANK TOP 3 FOR EACH products.product_id"
        q_lp_ev_moved = "PREDICT LIST_DISTINCT(tickets__events.ticket_id, 0, 7, days) RANK TOP 3 FOR EACH groups.group_id"
        q_fc_orders = "PREDICT SUM(orders.amount, 0, 7, days) FORECAST 3 TIMEFRAMES FOR EACH tickets.ticket_id"
        q_fc_score = "PREDICT SUM(tickets.score, 0, 7, days) FORECAST 3 TIMEFRAMES FOR EACH groups.group_id"
        q_vv_bin = "PREDICT COUNT(tickets__versions.*, 0, 7, days) > 0 FOR EACH tickets.ticket_id"
        q_ev_bin = "PREDICT COUNT(tickets__events.*, 0, 7, days) > 0 FOR EACH tickets.ticket_id"

        q_lp_pk = "PREDICT LIST_DISTINCT(tickets.ticket_id, 0, 7, days) RANK TOP 3 FOR EACH groups.group_id"
        for snap_obj, token in ((ver_snap, "primary key"), (ev_snap, "missing foreign key")):
            expect_error(lambda s=snap_obj: ke.PredictiveQuery(s, q_lp_pk).validate(), PredictiveQueryPlanError, token)

        ml_tasks: List[Tuple[str, str, str, ke.GraphSnapshot, str, Dict[str, Any], Optional[int]]] = [
            ("bin_v", "versions", "T1. Binary classification fit+predict", ver_snap, q_bin_v, {"tt_plan": fit_plan, "pred_time": pred_anchor}, None),
            ("bin_e", "event_table", "T1. Binary classification fit+predict", ev_snap, q_bin_e, {"tt_plan": fit_plan, "pred_time": pred_anchor}, None),
            ("mc_v", "versions", "T2. Multiclass (entity carry-forward) fit+predict", ver_snap, q_v2, {}, None),
            ("mc_e", "event_table", "T2a. Multiclass LAST(priority, -INF, 7) fit+predict", ev_snap, q_mc_e, {"tt_plan": fit_plan, "pred_time": pred_anchor}, None),
            ("mc_e_fk", "event_table", "T2b. Multiclass LAST(group_id, -INF, 7) FK fit+predict", ev_snap, q_mc_e_fk, {"tt_plan": fit_plan, "pred_time": pred_anchor}, None),
            ("reg_va", "versions", "T3a. Regression SUM(score) Sem-A fit+predict", ver_snap, q_v5, {"tt_plan": fit_plan, "history_semantics": "window_end", "pred_time": pred_anchor}, None),
            ("reg_vb", "versions", "T3b. Regression SUM(score) Sem-B fit+predict", ver_snap, q_v5, {"tt_plan": fit_plan, "history_semantics": "fact_time", "pred_time": pred_anchor}, None),
            ("reg_e", "event_table", "T3. Regression SUM(amount) fit+predict", ev_snap, q_reg_e, {"tt_plan": fit_plan, "pred_time": pred_anchor}, None),
            ("lp_uv_r", "versions", "T4a. Temporal LP RANK (unversioned RHS)", ver_snap, q_lp_unver_rank, {"tt_plan": lp_fit_plan, "pred_time": pred_anchor, "predict_kwargs": {"num_classes_to_return": 3}}, None),
            ("lp_uv_c", "versions", "T4b. Temporal LIST_DISTINCT CLASSIFY", ver_snap, q_lp_unver_cls, {"tt_plan": fit_plan, "pred_time": pred_anchor}, None),
            ("lp_vr_f", "versions", "T4c. Temporal LP versioned RHS (FUSION+XAI)", ver_snap, q_lp_ver_rhs, {
                "tt_plan": lp_fit_plan, "pred_time": pred_anchor, "disable_explain": False,
                "mutator": lambda mp: setattr(mp.model_architecture, "target_embedding_mode", [RHSEmbeddingMode.FUSION]),
                "predict_kwargs": {"num_classes_to_return": 3, "explanations": True},
            }, None),
            ("lp_vr_t", "versions", "T4d. Temporal LP versioned RHS (TWO_TOWER)", ver_snap, q_lp_ver_rhs, {
                "tt_plan": lp_fit_plan, "pred_time": pred_anchor,
                "mutator": lambda mp: setattr(mp.model_architecture, "module", LinkPredOutputType.TWO_TOWER),
                "predict_kwargs": {"num_classes_to_return": 3},
            }, None),
            ("lp_ev_r", "event_table", "T4a. Temporal LP RANK (unversioned RHS)", ev_snap, q_lp_unver_rank, {"tt_plan": lp_fit_plan, "pred_time": pred_anchor, "predict_kwargs": {"num_classes_to_return": 3}}, None),
            ("lp_ev_t", "event_table", "T4b. Temporal LP RANK (tickets RHS, immutable)", ev_snap, q_lp_ver_rhs, {"tt_plan": lp_fit_plan, "pred_time": pred_anchor, "predict_kwargs": {"num_classes_to_return": 3}}, None),
            ("lp_ev_m", "event_table", "T4c. Temporal LP over moved FK (tickets__events)", ev_snap, q_lp_ev_moved, {"tt_plan": lp_fit_plan, "pred_time": pred_anchor, "predict_kwargs": {"num_classes_to_return": 3}}, None),
            ("fc_vo", "versions", "T5a. Forecasting orders (3 timeframes)", ver_snap, q_fc_orders, {}, 3),
            ("fc_vs", "versions", "T5b. Forecasting changed col + mutable FK", ver_snap, q_fc_score, {}, 3),
            ("fc_eo", "event_table", "T5. Forecasting orders (3 timeframes)", ev_snap, q_fc_orders, {}, 3),
            ("vv_reg", "versions", "T6a. Virtual tickets__versions Regression MAX", ver_snap, q_v6b, {"tt_plan": fit_plan, "pred_time": pred_anchor}, None),
            ("vv_bin", "versions", "T6b. Virtual tickets__versions Binary COUNT>0", ver_snap, q_vv_bin, {"tt_plan": fit_plan, "pred_time": pred_anchor}, None),
            ("ev_bin", "event_table", "T6. Event table tickets__events Binary COUNT>0", ev_snap, q_ev_bin, {"tt_plan": fit_plan, "pred_time": pred_anchor}, None),
        ]
        runs: Dict[str, Tuple[pd.DataFrame, ke.Trainer, ke.PredictionResult, ke.TrainingResult]] = {}
        for key, mode, title, snap_obj, query, kw, fc_steps in ml_tasks:
            res = fit_predict_detailed(snap_obj, query, **kw)
            df, _, _, fit_res = res
            if fc_steps is not None:
                assert_forecast_horizons(df, fc_steps)
            runs[key] = res
            record(
                mode, title, "PASS",
                f"scored {len(df)} rows ({validate_metrics(fit_res.metrics, key, max_display=2)})",
            )

        # --- Refusal checks (R1 & R2) ---
        q_static_lp = "PREDICT LIST_DISTINCT(orders.product_id) RANK TOP 3 FOR EACH tickets.ticket_id"
        ts_msg = expect_error(
            lambda: ke.PredictiveQuery(ver_snap, q_static_lp).validate(),
            PredictiveQueryPlanError, "time",
        )[:55]
        untimed_snap = make_graph(fixture.data_dir, timed=False).snapshot(
            history=fixture.history, history_mode="versions", allow_mutable_fkeys=True
        )
        ke.PredictiveQuery(untimed_snap, q_static_lp).validate()
        ke.PredictiveQuery(untimed_snap, q_v6a).validate()
        pq_untimed = ke.PredictiveQuery(
            untimed_snap,
            "PREDICT tickets.priority FOR EACH tickets.ticket_id WHERE groups.region = 'EMEA'",
        )
        pq_untimed.validate()
        expect_error(
            lambda: pq_untimed.generate_training_table(untimed_snap),
            Exception, "non-temporal", "mutable foreign-key",
        )
        record(
            "versions", "R1. Static/unanchored refusal & clean errors", "PASS",
            f"timed static LP: {ts_msg!r} | untimed mutable-FK filter refused cleanly",
        )

        engine = diskgraph.SamplerEngine(str(ver_snap.index_path))

        def _fetch_tickets(nids: List[int], cols: List[str], anchor: Optional[int] = None) -> List[pa.RecordBatch]:
            req: Dict[str, Any] = {"node_type": "tickets", "node_ids": nids, "feature_names": cols}
            if anchor is not None:
                req["anchor_time"] = anchor
            return [ev["batch"] for ev in engine.fetch_features([req]) if ev["type"] == "feature"]

        expect_error(
            lambda: _fetch_tickets([0], ["status", "score"]),
            Exception, "changes over time", "anchor",
        )
        nid_to_tid = {
            idx: int(val)
            for idx, val in enumerate(
                v for b in _fetch_tickets(list(range(len(fixture.initial_tickets))), ["ticket_id"])
                for v in b.column("ticket_id").to_pylist()
            )
        }
        latest_ts = day_ts(365)
        mutated_nid = next(
            nid for nid, tid in nid_to_tid.items()
            if (s0 := fixture.state_at(tid, tau_sec))["status"] != (s1 := fixture.state_at(tid, latest_ts))["status"]
            or float(s0["score"]) != float(s1["score"])
        )
        anch_batches = _fetch_tickets([mutated_nid], ["ticket_id", "status", "score"], anchor=tau_sec)
        assert len(anch_batches) == 1 and anch_batches[0].num_rows == 1
        row_tid = int(anch_batches[0].column("ticket_id")[0].as_py())
        row_status = anch_batches[0].column("status")[0].as_py()
        row_score = float(anch_batches[0].column("score")[0].as_py())
        exp_st, lat_st = fixture.state_at(row_tid, tau_sec), fixture.state_at(row_tid, latest_ts)
        assert (row_status, row_score) == (exp_st["status"], float(exp_st["score"]))
        assert (row_status, row_score) != (lat_st["status"], float(lat_st["score"]))
        record(
            "versions", "R2. Unanchored fetch_features refused; PIT ok", "PASS",
            f"unanchored refused; ticket {row_tid} PIT=({row_status},{row_score}) != latest=({lat_st['status']},{lat_st['score']})",
        )

        # --- Part 3: ASSUMING, evaluate, export/load, cache invalidation, XAI, SemC, AGG, MS1, UG1 ---
        q_as_v1 = (
            "PREDICT SUM(orders.amount, 0, 7, days) FOR EACH tickets.ticket_id "
            "WHERE tickets.status = 'open' ASSUMING COUNT(orders.*, 0, 7, days) > 0"
        )
        exp_as_v1 = {tid: sum(amts) for tid in expected_v1 if (amts := ticket_orders(tid))}
        got_as_v1 = tt_anchor_map(ver_snap, q_as_v1, tau_sec, plan=t_plan, cast=float)
        assert got_as_v1 == exp_as_v1 and len(got_as_v1) < len(expected_v1)
        df_as_v1 = fit_predict_detailed(ver_snap, q_as_v1, tt_plan=fit_plan, pred_time=pred_anchor)[0]
        record("versions", "A1. ASSUMING filter oracle + fit+predict", "PASS", f"oracle matched ({len(got_as_v1)}/{len(expected_v1)} kept); scored {len(df_as_v1)}")

        q_as_v2 = "PREDICT SUM(tickets.score, 0, 7, days) FOR EACH groups.group_id ASSUMING COUNT(tickets.*, 0, 7, days) > 0"
        for sem in ("window_end", "fact_time"):
            got_as_s = tt_anchor_map(ver_snap, q_as_v2, tau_sec, plan=t_plan, history_semantics=sem, cast=float)
            exp_cnts, exp_sums = oracle_reverse_tickets(sem)
            assert got_as_s == {g: exp_sums[g] for g in fixture.groups if exp_cnts[g] > 0} and 30 not in got_as_s
        df_as_v2 = fit_predict_detailed(ver_snap, q_as_v2, tt_plan=fit_plan, pred_time=pred_anchor)[0]
        record("versions", "A2. ASSUMING mutable-FK oracle + fit+predict", "PASS", f"A & B matched (G30 excluded); scored {len(df_as_v2)}")

        q_as_e = (
            "PREDICT SUM(orders.amount, 0, 7, days) FOR EACH tickets.ticket_id "
            "WHERE LAST(tickets__events.status, -INF, 0) = 'open' ASSUMING COUNT(orders.*, 0, 7, days) > 0"
        )
        got_as_e = tt_anchor_map(ev_snap, q_as_e, tau_sec, plan=t_plan, cast=float)
        assert got_as_e == exp_as_v1
        df_as_e = fit_predict_detailed(ev_snap, q_as_e, tt_plan=fit_plan, pred_time=pred_anchor)[0]
        record("event_table", "A3. ASSUMING filter oracle + fit+predict", "PASS", f"oracle matched ({len(got_as_e)} kept); scored {len(df_as_e)}")

        # M1..M3: Trainer.evaluate()
        eval_anchor = day_dt(tau_day)

        def _read_actuals(actuals_dir: Optional[str]) -> Dict[int, float]:
            assert actuals_dir is not None
            adf = ds.dataset(actuals_dir, format="parquet").to_table().to_pandas()
            return {int(k): float(v) for k, v in zip(adf["ENTITY"].tolist(), adf["TARGET"].tolist())}

        def _verify_eval(
            trainer: ke.Trainer, snap: ke.GraphSnapshot, exp_actuals: Dict[int, float], label: str
        ) -> Tuple[str, Dict[int, float], int]:
            ev_res = trainer.evaluate(trainer.predict(snap, prediction_time=eval_anchor), labels_snapshot=snap)
            assert ev_res.matured is True and ev_res.reasons == {} and ev_res.labelled == len(exp_actuals), ev_res
            m_str = validate_metrics({k: v for k, v in (ev_res.metrics or {}).items() if v is not None}, label)
            got = _read_actuals(ev_res.actuals)
            assert got == exp_actuals, f"{label}: {got} != {exp_actuals}"
            return m_str, got, ev_res.labelled

        df_bin_v, trainer_bin_v, _, fit_res_bin_v = runs["bin_v"]
        _, trainer_reg_va, _, _ = runs["reg_va"]
        df_reg_vb, trainer_reg_vb, _, _ = runs["reg_vb"]
        _, trainer_reg_e, _, _ = runs["reg_e"]
        df_vv_reg, trainer_vv_reg, _, fit_res_vv_reg = runs["vv_reg"]
        df_ev_bin, trainer_ev_bin, _, fit_res_ev_bin = runs["ev_bin"]

        assert trainer_reg_va.history_semantics == "window_end"
        m1_str, got_va, lab_va = _verify_eval(trainer_reg_va, ver_snap, oracle_reverse_tickets("window_end")[1], "M1")
        record("versions", "M1. Trainer.evaluate() (window_end)", "PASS", f"matured=True, labelled={lab_va}, {m1_str}")

        assert trainer_reg_vb.history_semantics == "fact_time"
        exp_eval_vb = oracle_reverse_tickets("fact_time")[1]
        m2_str, got_vb, _ = _verify_eval(trainer_reg_vb, ver_snap, exp_eval_vb, "M2")
        assert got_vb != got_va
        record("versions", "M2. Trainer.evaluate() (fact_time)", "PASS", f"matured=True, fact_time != window_end, {m2_str}")

        exp_eval_e = {tid: sum(ticket_orders(tid)) for tid in expected_v1}
        m3_str, _, lab_e = _verify_eval(trainer_reg_e, ev_snap, exp_eval_e, "M3")
        record("event_table", "M3. Trainer.evaluate() (event_table)", "PASS", f"matured=True, labelled={lab_e}, {m3_str}")

        # S1..S3: Trainer.export() + load() + load_from_connector()
        exports_dir = tmp / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        exports_conn = ke.FileConnector(root_dir=str(exports_dir))

        def _roundtrip_trainer(
            trainer: ke.Trainer, bundle_dir: Path, path: str, snap: ke.GraphSnapshot, ref_df: pd.DataFrame, label: str
        ) -> ke.Trainer:
            trainer.export(ke.ModelOutputConfig(exports_conn, path=path))
            local_tr = ke.Trainer.load(bundle_dir)
            conn_tr = ke.Trainer.load_from_connector(exports_conn, path=path)
            for tag, tr in (("load", local_tr), ("connector", conn_tr)):
                assert_predictions_close(ref_df, tr.predict(snap, prediction_time=pred_anchor).frame, f"{label}:{tag}")
            return conn_tr

        loaded_bin_v_conn = _roundtrip_trainer(trainer_bin_v, fit_res_bin_v.bundle_dir, "models/ver_bin", ver_snap, df_bin_v, "S1-base")
        trainer_reg_vb.export(ke.ModelOutputConfig(exports_conn, path="models/ver_fact_time"))
        loaded_vb = ke.Trainer.load_from_connector(exports_conn, path="models/ver_fact_time")
        assert loaded_vb.history_semantics == "fact_time"
        assert_predictions_close(df_reg_vb, loaded_vb.predict(ver_snap, prediction_time=pred_anchor).frame, "S1-fact_time")
        ev_rt_vb = loaded_vb.evaluate(loaded_vb.predict(ver_snap, prediction_time=eval_anchor), labels_snapshot=ver_snap)
        assert _read_actuals(ev_rt_vb.actuals) == exp_eval_vb
        record("versions", "S1. Trainer export/load round-trip (base+fact_time)", "PASS", "matched predictions & preserved history_semantics='fact_time'")

        _roundtrip_trainer(trainer_vv_reg, fit_res_vv_reg.bundle_dir, "models/ver_virtual", ver_snap, df_vv_reg, "S2")
        record("versions", "S2. Trainer export/load round-trip (tickets__versions)", "PASS", f"matched {len(df_vv_reg)} predictions")

        loaded_ev_conn = _roundtrip_trainer(trainer_ev_bin, fit_res_ev_bin.bundle_dir, "models/ev_bin", ev_snap, df_ev_bin, "S3")
        record("event_table", "S3. Trainer export/load round-trip (tickets__events)", "PASS", f"matched {len(df_ev_bin)} rows")

        # X1..X2: GraphSnapshot export/load into fresh scratch
        ver_export_loc = ver_snap.export(ke.SnapshotOutputConfig(exports_conn, "snaps/ver"))
        ev_export_loc = ev_snap.export(ke.SnapshotOutputConfig(exports_conn, "snaps/ev"))
        fresh_scratch = tmp / "fresh_scratch"
        ke.configure(scratch_dir=str(fresh_scratch))
        try:
            loaded_ver = ke.GraphSnapshot.load_from_connector(exports_conn, path=ver_export_loc, graph=graph)
            assert loaded_ver.id == ver_snap.id and loaded_ver.index_path.is_relative_to(fresh_scratch)
            assert loaded_ver.versioned_tables() == ver_snap.versioned_tables()
            assert (loaded_ver.index_path / "versions" / "_edges").is_dir()
            assert tt_anchor_map(loaded_ver, q_v1, tau_sec, plan=t_plan, cast=int) == expected_v1
            for sem in ("window_end", "fact_time", "anytime_in_window"):
                assert tt_anchor_map(loaded_ver, q_v4, tau_sec, plan=t_plan, history_semantics=sem, cast=int) == got_v4_by_sem[sem]
            assert_predictions_close(df_bin_v, loaded_bin_v_conn.predict(loaded_ver, prediction_time=pred_anchor).frame, "X1")
            record("versions", "X1. GraphSnapshot export/load into fresh scratch", "PASS", "versions/_edges, PIT+A/B/C oracles & predict matched")

            loaded_ev = ke.GraphSnapshot.load_from_connector(exports_conn, path=ev_export_loc, graph=graph)
            assert loaded_ev.id == ev_snap.id and loaded_ev.index_path.is_relative_to(fresh_scratch)
            assert loaded_ev.graph_config == ev_snap.graph_config
            assert (loaded_ev.index_path / "_event_table_graph_config.json").is_file()
            reused_ev = graph.snapshot(history=fixture.history, history_mode="event_table", allow_mutable_fkeys=True)
            assert reused_ev.id == loaded_ev.id and reused_ev.index_path == loaded_ev.index_path
            assert tt_anchor_map(loaded_ev, q_e2, tau_sec, plan=t_plan, cast=int) == expected_v1
            assert_predictions_close(df_ev_bin, loaded_ev_conn.predict(loaded_ev, prediction_time=pred_anchor).frame, "X2")
            record("event_table", "X2. GraphSnapshot export/load into fresh scratch", "PASS", "sidecar, cache reuse & predict matched")
        finally:
            ke.configure(scratch_dir=str(scratch_dir))

        # C1: Audit-log file mutation cache invalidation
        mut_dir = tmp / "mut_data"
        shutil.copytree(fixture.data_dir, mut_dir)
        mut_audit = mut_dir / "tickets_audit.parquet"
        mut_graph, mut_history = make_graph(mut_dir), make_history(mut_audit)
        snap1 = mut_graph.snapshot(history=mut_history, history_mode="versions", allow_mutable_fkeys=True)
        assert tt_anchor_map(snap1, q_v6b, tau_sec, plan=t_plan, cast=float, drop_na=True)[6] == 95.0

        mut_changes = [
            AuditChange(
                c.ticket_id, c.column,
                "125.0" if (c.ticket_id == 6 and c.column == "score" and c.old_value == "95.0") else c.old_value,
                "125.0" if (c.ticket_id == 6 and c.column == "score" and c.new_value == "95.0") else c.new_value,
                c.changed_at,
            )
            for c in fixture.changes
        ]
        old_stat = mut_audit.stat()
        write_audit_parquet(mut_audit, mut_changes)
        new_mtime = max(time.time(), old_stat.st_mtime + 2.0)
        os.utime(mut_audit, (new_mtime, new_mtime))

        snap2 = mut_graph.snapshot(history=mut_history, history_mode="versions", allow_mutable_fkeys=True)
        assert snap2.id != snap1.id
        assert tt_anchor_map(snap2, q_v6b, tau_sec, plan=t_plan, cast=float, drop_na=True)[6] == 125.0
        record(
            "versions", "C1. Audit-log file mutation cache invalidation", "PASS",
            f"{snap1.id.split('@')[1]} -> {snap2.id.split('@')[1]}; T6 peak 95.0 -> 125.0",
        )

        # XAI1 & XAI2: Node-pred XAI
        for mode, title, snap_obj, query in (
            ("versions", "XAI1. Node-pred XAI on versioned tickets", ver_snap, q_bin_v),
            ("event_table", "XAI2. Node-pred XAI on event_table tickets", ev_snap, q_bin_e),
        ):
            df_xai = fit_predict_detailed(
                snap_obj, query, tt_plan=fit_plan, pred_time=pred_anchor,
                disable_explain=False, predict_kwargs={"explanations": True},
            )[0]
            record(mode, title, "PASS", f"train+pred explanations ok ({len(df_xai)} tickets)")

        # SemC: Simultaneous anytime_in_window oracle + fit+predict
        q_semc = "PREDICT COUNT(tickets.* WHERE tickets.priority = 'P1', 0, 7, days) > 0 FOR EACH groups.group_id"
        got_semc = tt_anchor_map(ver_snap, q_semc, tau_sec, plan=t_plan, history_semantics="anytime_in_window", cast=bool)
        exp_semc = {gid: False for gid in fixture.groups}
        for tid, init in fixture.initial_tickets.items():
            fact_ts = init["created_at"]
            if not (tau_sec < fact_ts <= win_hi_sec):
                continue
            for t in [fact_ts] + fixture.version_ticks(tid, fact_ts, win_hi_sec):
                st = fixture.state_at(tid, t)
                if st["priority"] == "P1" and st["group_id"] is not None:
                    exp_semc[st["group_id"]] = True
        assert got_semc == exp_semc and not got_semc[10] and got_semc[20] and not got_semc[30]
        df_semc = fit_predict_detailed(
            ver_snap, q_semc, tt_plan=fit_plan, history_semantics="anytime_in_window", pred_time=pred_anchor
        )[0]
        record("versions", "SemC. anytime_in_window oracle + fit+predict", "PASS", f"G10=False, G20=True, G30=False; scored {len(df_semc)}")

        # AGG: AVG/MIN/MAX/COUNT_DISTINCT/FIRST/LAST over changed cols + mutable FKs
        agg_specs: List[Tuple[str, str, Callable[[List[Tuple[int, float, str]]], Any]]] = [
            ("AVG", "score", lambda items: sum(s for _, s, _ in items) / len(items)),
            ("MIN", "score", lambda items: min(s for _, s, _ in items)),
            ("MAX", "score", lambda items: max(s for _, s, _ in items)),
            ("COUNT_DISTINCT", "priority", lambda items: len({p for _, _, p in items})),
            ("FIRST", "score", lambda items: items[0][1]),
            ("LAST", "score", lambda items: items[-1][1]),
        ]
        for sem in ("window_end", "fact_time"):
            grouped = oracle_group_rows(sem)
            for agg_name, col, reducer in agg_specs:
                q_agg = f"PREDICT {agg_name}(tickets.{col}, 0, 7, days) FOR EACH groups.group_id"
                is_cd = agg_name == "COUNT_DISTINCT"
                got_agg = tt_anchor_map(
                    ver_snap, q_agg, tau_sec, plan=t_plan, history_semantics=sem,
                    cast=int if is_cd else float, drop_na=True,
                )
                exp_agg = {g: reducer(items) for g, items in grouped.items() if is_cd or items}
                assert set(got_agg) == set(exp_agg)
                for g, exp_v in exp_agg.items():
                    assert (got_agg[g] == exp_v) if is_cd else np.isclose(got_agg[g], exp_v, rtol=1e-6, atol=1e-6)
        record("versions", "AGG. AVG/MIN/MAX/COUNT_DISTINCT/FIRST/LAST oracles", "PASS", "all 6 aggs matched A & B oracles")

        # MS1: ManualSplit on changed column (tickets.priority)
        q_ms = "PREDICT COUNT(orders.*, 0, 7, days) > 0 FOR EACH tickets.ticket_id"
        ms_plan = TrainingTableGenerationPlan(
            timeframe_step=7,
            split="ManualSplit(col='priority', train_value='P1', val_value='P2', test_value='P3')",
        )
        tt_ms = ke.PredictiveQuery(ver_snap, q_ms).generate_training_table(ver_snap, plan=ms_plan)
        ms_parts = stage_parts(read_spec(str(tt_ms.staging_dir)))
        stage_counts: Dict[str, int] = {}
        t2_stages: set[str] = set()
        for stage_id, (stg, exp_prio) in ((0, ("train", "P1")), (1, ("val", "P2")), (2, ("test", "P3"))):
            sdf = ds.dataset([str(tt_ms.staging_dir / rel) for rel in ms_parts[stage_id]], format="parquet").to_table().to_pandas()
            assert len(sdf) > 0
            ts_secs = pd.to_datetime(sdf["TIMESTAMP"], utc=True).astype("int64") // 10**9
            stage_counts[stg] = len(sdf)
            for tid_val, ts_val in zip(sdf["ENTITY1"].tolist(), ts_secs.tolist()):
                assert fixture.state_at(int(tid_val), int(ts_val))["priority"] == exp_prio
                if int(tid_val) == 2:
                    t2_stages.add(stg)
        assert {"val", "test"} <= t2_stages
        df_ms = fit_predict_detailed(ver_snap, q_ms, tt_plan=ms_plan, pred_time=pred_anchor)[0]
        record("versions", "MS1. ManualSplit on changed col (tickets.priority)", "PASS", f"PIT split {stage_counts} (T2 spans val->test); scored {len(df_ms)}")

        # UG1: Unmaterialized PredictiveQuery(graph) fit+predict
        df_ug_base = fit_predict_detailed(ver_snap, q_bin_v, pq_graph=graph, tt_plan=fit_plan, pred_time=pred_anchor)[0]
        df_ug_virt = fit_predict_detailed(ver_snap, q_vv_bin, pq_graph=graph, tt_plan=fit_plan, pred_time=pred_anchor)[0]
        record("versions", "UG1. Unmaterialized PredictiveQuery(graph) fit+predict", "PASS", f"base ({len(df_ug_base)}) & virtual ({len(df_ug_virt)}) ok")

        if not args.skip_ablations:
            run_signal_ablations(tmp / "ablations", record)

    return print_summary(results, time.monotonic() - t0)


if __name__ == "__main__":
    sys.exit(main())
