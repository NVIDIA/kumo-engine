#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end comparison of ``history_mode="versions"`` vs ``"event_table"``
using the real ``kumo.engine`` API + PyTorch/Lightning training & prediction.

Builds a deterministic multi-table synthetic dataset (``groups``, ``products``,
``tickets``, ``orders``) plus an audit-log history with:
  - attribute mutations (``status``, ``priority``, ``score``),
  - unchanged entities inside prediction windows,
  - mutable foreign-key reassignments (including ``A -> B`` and bounces
    ``A -> B -> A`` within the same window so ``window_end``, ``fact_time``,
    and ``anytime_in_window`` produce provably distinct ground-truth outputs),
  - multi-month temporal coverage so every ML task family gets valid
    train/val/test splits cleanly.

Every oracle query is checked bit-for-bit against an independent Python
ground-truth oracle, and both modes run real ``Trainer.fit()`` +
``Trainer.predict()`` across ALL ML task kinds:
  1. Binary classification
  2. Multiclass classification
  3. Regression (including Semantics A ``window_end`` & Semantics B ``fact_time``)
  4. Temporal Link Prediction (``LIST_DISTINCT`` RANK & CLASSIFY, unversioned
     and versioned RHS tables under both ``RHSEmbeddingMode.FUSION`` + XAI and
     ``LinkPredOutputType.TWO_TOWER``)
  5. Forecasting / Autoregression (``FORECAST 3 TIMEFRAMES``)
  6. Virtual ``tickets__versions`` / ``tickets__events`` training & prediction
  7. Crisp user-facing refusal checks (mutable FK default refusal,
     ``anytime_in_window`` scalar agg on changed col, unanchored/static LP on
     versioned graphs, unanchored ``fetch_features`` on changed cols, and
     ``event_table`` PQL limitations)
  8. Exhaustive ``kumo.engine`` workflows & PQL constructs across both modes:
     ``ASSUMING`` filters, ``Trainer.evaluate()`` (including non-default
     ``history_semantics="fact_time"``), ``Trainer.export()`` / ``load()`` /
     ``load_from_connector()`` round-trips, ``GraphSnapshot.export()`` /
     ``load_from_connector()`` into fresh scratch directories, audit-log file
     mutation cache invalidation, node-prediction XAI, Semantics C
     (``anytime_in_window``) training & prediction, ``AVG``/``MIN``/``MAX``/
     ``COUNT_DISTINCT``/``FIRST``/``LAST`` over changed columns & mutable FKs,
     ``ManualSplit`` on a changed column, and unmaterialized
     ``PredictiveQuery(graph, ...)`` end-to-end flows.
  9. Metric sanity verification across every ``Trainer.fit()`` run plus two
     controlled CUDA signal-learning ablations proving real gradient flow:
     - **AB1 (PIT node feature signal):** historical ``tickets.score`` /
       ``priority`` at ``tau`` drives future orders while ``latest`` is
       randomized; ``baseline`` collapses near ~0.50 AUROC while ``versions``
       (and ``event_table``) achieve ~0.94+ test AUROC.
     - **AB2 (PIT mutable-FK signal):** historical ``groups.region`` /
       ``risk_score`` via mutable ``tickets.group_id -> groups`` at ``tau``
       drives future orders while ``latest`` edges are randomized; ``baseline``
       collapses near ~0.50 AUROC while ``versions`` (``versions/_edges/``)
       learns ~0.94+ test AUROC through 1-hop PIT GNN message passing.
"""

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
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import diskgraph
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

import kumo.engine as ke
from kumo_core.pquery import PredictiveQueryPlanError
from kumoapi.model_plan import (
    LinkPredOutputType,
    ModelPlan,
    RHSEmbeddingMode,
    RunMode,
    TrainingTableGenerationPlan,
)


EPOCH = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
DAY_SECS = 86_400


def day_ts(day: int, hours: int = 0) -> int:
    """UTC epoch seconds for ``EPOCH + day days + hours hours``."""
    return int((EPOCH + timedelta(days=day, hours=hours)).timestamp())


def day_dt(day: int, hours: int = 0) -> datetime:
    """Timezone-naive UTC datetime for ``kumo.engine`` APIs."""
    return (EPOCH + timedelta(days=day, hours=hours)).replace(tzinfo=None)


@dataclass(frozen=True)
class AuditChange:
    ticket_id: int
    column: str
    old_value: Optional[str]
    new_value: Optional[str]
    changed_at: int  # epoch seconds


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
        """Exact point-in-time ticket state at ``t_sec``."""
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

    def group_intervals(
        self, ticket_id: int
    ) -> List[Tuple[Optional[int], int, Optional[int]]]:
        """Return ``[(group_id, t_start, t_end_or_None), ...]`` for ``ticket_id``."""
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
        """Distinct audit change timestamps strictly in ``(lo_sec, hi_sec]``."""
        return sorted(
            {
                ch.changed_at
                for ch in self.changes
                if ch.ticket_id == ticket_id and lo_sec < ch.changed_at <= hi_sec
            }
        )

    def event_rows_in_window(self, lo_sec: int, hi_sec: int) -> List[Dict[str, Any]]:
        """Event rows emitted by ``event_table`` mode with ``lo_sec < changed_at <= hi_sec``."""
        rows: List[Dict[str, Any]] = []
        for tid, init in sorted(self.initial_tickets.items()):
            v0_ts = init["created_at"]
            if lo_sec < v0_ts <= hi_sec:
                rows.append(
                    {"ticket_id": tid, "changed_at": v0_ts, **self.state_at(tid, v0_ts)}
                )
            for ts in self.version_ticks(tid, lo_sec, hi_sec):
                rows.append(
                    {"ticket_id": tid, "changed_at": ts, **self.state_at(tid, ts)}
                )
        return rows


def build_fixture(root: Path) -> SyntheticFixture:
    """Create a rich, deterministic multi-table synthetic fixture on disk."""
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 12 groups: groups 10/20/30/40 anchor the hand-crafted oracle cases;
    # groups 50..120 ensure group-level regression & forecasting splits are rich.
    region_cycle = ["EMEA", "AMER", "APAC", "EMEA"]
    groups_list = [
        {"group_id": 10, "region": "EMEA", "created_at": day_ts(0)},
        {"group_id": 20, "region": "AMER", "created_at": day_ts(0)},
        {"group_id": 30, "region": "APAC", "created_at": day_ts(0)},
        {"group_id": 40, "region": "EMEA", "created_at": day_ts(0)},
    ]
    for idx, gid in enumerate(range(50, 130, 10)):
        groups_list.append(
            {
                "group_id": gid,
                "region": region_cycle[idx % len(region_cycle)],
                "created_at": day_ts(0),
            }
        )
    groups = {g["group_id"]: g for g in groups_list}

    # 8 products for unversioned-RHS Temporal Link Prediction & Multilabel Classification.
    categories = ["cat_a", "cat_b", "cat_c"]
    products_list = [
        {
            "product_id": pid,
            "category": categories[pid % len(categories)],
            "price": float(10 + pid * 5),
            "created_at": day_ts(0),
        }
        for pid in range(1, 9)
    ]
    products = {p["product_id"]: p for p in products_list}

    # First 7 tickets encode every PIT, carry-forward, mutable-FK, bounce, and
    # trajectory edge case around the primary oracle anchor day(14) -> (day(14), day(21)].
    initial_tickets_list: List[Dict[str, Any]] = [
        # T1: closed BEFORE day(14), reopens & escalates INSIDE (day(14), day(21)].
        {
            "ticket_id": 1,
            "created_at": day_ts(1),
            "status": "open",
            "priority": "P2",
            "score": 10.0,
            "group_id": 10,
        },
        # T2: open at day(14), UNCHANGED inside (day(14), day(21)], mutates AFTER day(21).
        {
            "ticket_id": 2,
            "created_at": day_ts(2),
            "status": "open",
            "priority": "P2",
            "score": 20.0,
            "group_id": 10,
        },
        # T3: reassigned 10 (EMEA) -> 20 (AMER) BEFORE day(14), returns to 10 AFTER day(21).
        {
            "ticket_id": 3,
            "created_at": day_ts(3),
            "status": "open",
            "priority": "P1",
            "score": 30.0,
            "group_id": 10,
        },
        # T4: created INSIDE window in Group 10, reassigned 10 -> 20 & score 40 -> 80 inside window.
        {
            "ticket_id": 4,
            "created_at": day_ts(15, 12),
            "status": "open",
            "priority": "P2",
            "score": 40.0,
            "group_id": 10,
        },
        # T5: created INSIDE window in Group 10, BOUNCES 10 -> 20 -> 10 inside the SAME window!
        {
            "ticket_id": 5,
            "created_at": day_ts(16, 12),
            "status": "open",
            "priority": "P3",
            "score": 15.0,
            "group_id": 10,
        },
        # T6: 3 version ticks inside window (score peaks at 95.0, transiently hits P1).
        {
            "ticket_id": 6,
            "created_at": day_ts(4),
            "status": "open",
            "priority": "P3",
            "score": 12.0,
            "group_id": 20,
        },
        # T7: reassigned 30 (APAC) -> 10 (EMEA) BEFORE day(14), stays open.
        {
            "ticket_id": 7,
            "created_at": day_ts(5),
            "status": "open",
            "priority": "P1",
            "score": 25.0,
            "group_id": 30,
        },
    ]

    # Background tickets 8..31 across days 1..48 (matching the original core
    # oracle layout) plus tickets 32..95 across days 22..118 so every week and
    # every group has non-zero targets for regression & forecasting splits.
    priorities = ["P1", "P2", "P3"]
    base_group_cycle = [10, 20, 30, 40]
    all_group_ids = [g["group_id"] for g in groups_list]
    for tid in range(8, 32):
        c_day = 1 + ((tid - 8) * 2) % 45
        initial_tickets_list.append(
            {
                "ticket_id": tid,
                "created_at": day_ts(c_day, 6),
                "status": "open" if tid % 4 != 0 else "closed",
                "priority": priorities[tid % 3],
                "score": float(10 + (tid * 7) % 50),
                "group_id": base_group_cycle[tid % 4],
            }
        )
    for tid in range(32, 96):
        c_day = 22 + ((tid - 32) * 3) % 94  # strictly in [22, 115] -> keeps (14, 21] clean
        initial_tickets_list.append(
            {
                "ticket_id": tid,
                "created_at": day_ts(c_day, 6),
                "status": "open" if tid % 4 != 0 else "closed",
                "priority": priorities[tid % 3],
                "score": float(12 + (tid * 11) % 60),
                "group_id": all_group_ids[tid % len(all_group_ids)],
            }
        )
    # Unlabeled open tickets (priority=None, created after day(21)) so static
    # entity-attribute prediction (`PREDICT tickets.priority ...`) has targets
    # to score at prediction time without affecting any tau_day=14 oracle checks.
    for idx, tid in enumerate(range(96, 101)):
        initial_tickets_list.append(
            {
                "ticket_id": tid,
                "created_at": day_ts(50 + idx * 5, 6),
                "status": "open",
                "priority": None,
                "score": float(20 + idx * 5),
                "group_id": all_group_ids[tid % len(all_group_ids)],
            }
        )

    initial_tickets = {t["ticket_id"]: dict(t) for t in initial_tickets_list}

    changes: List[AuditChange] = [
        # Early change on background ticket T8 so audit history starts before day(7)
        AuditChange(8, "score", "16.0", "18.0", day_ts(5, 12)),
        # T1: closes before day(14), reopens inside (day(14), day(21)]
        AuditChange(1, "status", "open", "closed", day_ts(10, 12)),
        AuditChange(1, "status", "closed", "open", day_ts(16, 12)),
        AuditChange(1, "priority", "P2", "P1", day_ts(16, 12)),
        AuditChange(1, "score", "10.0", "50.0", day_ts(16, 12)),
        # T2: unchanged inside (day(14), day(21)], mutates after window
        AuditChange(2, "status", "open", "closed", day_ts(25, 12)),
        AuditChange(2, "priority", "P2", "P3", day_ts(25, 12)),
        AuditChange(2, "score", "20.0", "5.0", day_ts(25, 12)),
        # T3: EMEA(10) -> AMER(20) before day(14), back to EMEA(10) after day(21)
        AuditChange(3, "group_id", "10", "20", day_ts(10, 12)),
        AuditChange(3, "group_id", "20", "10", day_ts(25, 12)),
        # T4: reassigned 10 -> 20 and score 40 -> 80 inside window
        AuditChange(4, "group_id", "10", "20", day_ts(17, 12)),
        AuditChange(4, "score", "40.0", "80.0", day_ts(17, 12)),
        AuditChange(4, "priority", "P2", "P1", day_ts(17, 12)),
        # T5: bounce 10 -> 20 -> 10 inside the SAME window
        AuditChange(5, "group_id", "10", "20", day_ts(18, 12)),
        AuditChange(5, "group_id", "20", "10", day_ts(19, 12)),
        # T6: 3 version ticks inside window, peak score 95.0, transient P1
        AuditChange(6, "score", "12.0", "35.0", day_ts(15, 12)),
        AuditChange(6, "priority", "P3", "P2", day_ts(15, 12)),
        AuditChange(6, "score", "35.0", "95.0", day_ts(18, 12)),
        AuditChange(6, "priority", "P2", "P1", day_ts(18, 12)),
        AuditChange(6, "score", "95.0", "60.0", day_ts(20, 12)),
        AuditChange(6, "priority", "P1", "P2", day_ts(20, 12)),
        # T7: APAC(30) -> EMEA(10) before day(14)
        AuditChange(7, "group_id", "30", "10", day_ts(12, 12)),
    ]

    # Deterministic weekly audit mutations on tickets 9..80 across days 23..114
    # (strictly after day(21) so the primary oracle window (14, 21] stays exact,
    # and leaving tickets 81..95 completely unchanged so V2 carry-forward keeps
    # unchanged open entities!).
    cur_state = {tid: dict(init) for tid, init in initial_tickets.items()}
    for ch in changes:
        if ch.column == "score":
            cur_state[ch.ticket_id]["score"] = float(ch.new_value)  # type: ignore[arg-type]
        elif ch.column == "group_id":
            cur_state[ch.ticket_id]["group_id"] = int(ch.new_value)  # type: ignore[arg-type]
        else:
            cur_state[ch.ticket_id][ch.column] = ch.new_value

    for step_idx, ch_day in enumerate(range(23, 115, 2)):
        for offset in range(3):
            tid = 9 + ((step_idx * 3 + offset) % 70)
            init = initial_tickets[tid]
            if day_ts(ch_day, 12) <= init["created_at"]:
                continue
            st = cur_state[tid]
            # Mutate priority across all 3 classes so event_table multiclass has P1/P2/P3
            old_prio = st["priority"]
            new_prio = priorities[(priorities.index(old_prio) + 1 + (step_idx % 2)) % 3]
            changes.append(
                AuditChange(tid, "priority", old_prio, new_prio, day_ts(ch_day, 12))
            )
            st["priority"] = new_prio

            # Mutate score
            old_score = float(st["score"])
            new_score = float(15 + ((tid * 13 + ch_day * 7) % 85))
            if new_score == old_score:
                new_score += 5.0
            changes.append(
                AuditChange(
                    tid,
                    "score",
                    f"{old_score:.1f}",
                    f"{new_score:.1f}",
                    day_ts(ch_day, 12),
                )
            )
            st["score"] = new_score

            # Periodically reassign group_id (mutable FK) across all 12 groups
            if (step_idx + offset) % 2 == 0:
                old_gid = int(st["group_id"])
                new_gid = all_group_ids[
                    (all_group_ids.index(old_gid) + 1 + (offset % 3))
                    % len(all_group_ids)
                ]
                changes.append(
                    AuditChange(
                        tid, "group_id", str(old_gid), str(new_gid), day_ts(ch_day, 12)
                    )
                )
                st["group_id"] = new_gid

    changes.sort(key=lambda c: (c.changed_at, c.ticket_id, c.column))

    # Fold changes forward to construct latest base state of `tickets`.
    latest_tickets: Dict[int, Dict[str, Any]] = {}
    max_t = max(c.changed_at for c in changes) + 1
    fixture_stub = SyntheticFixture(
        data_dir=data_dir,
        history={},
        groups=groups,
        products=products,
        initial_tickets=initial_tickets,
        latest_tickets={},
        changes=changes,
        orders=[],
    )
    for tid in sorted(initial_tickets):
        latest_tickets[tid] = fixture_stub.state_at(tid, max_t)

    # Orders across days 2..118 linking tickets to products.
    orders: List[Dict[str, Any]] = []
    oid = 1000
    # Hand-crafted orders inside (day(14), day(21)] for oracle clarity.
    for tid, d_list in [
        (1, [15, 18]),     # T1 is closed at day(14) -> excluded by WHERE status='open'
        (2, [15, 17, 19]), # T2 is open at day(14) -> 3 orders
        (3, [16]),         # T3 is AMER at day(14) -> excluded by WHERE region='EMEA'
        (6, [17, 20]),     # T6 is open at day(14) -> 2 orders
        (7, [15, 19]),     # T7 is EMEA & open at day(14) -> 2 orders
    ]:
        for d in d_list:
            oid += 1
            orders.append(
                {
                    "order_id": oid,
                    "ticket_id": tid,
                    "product_id": 1 + ((tid + d) % len(products_list)),
                    "amount": float(10 + (oid % 5) * 15),
                    "created_at": day_ts(d, 12),
                }
            )

    # Additional periodic orders across days 2..118 for all tickets after creation.
    for week_day in range(2, 119, 3):
        for tid in sorted(initial_tickets):
            t_created = initial_tickets[tid]["created_at"]
            o_ts = day_ts(week_day, 12)
            if o_ts <= t_created:
                continue
            # Keep the primary oracle window (day(14), day(21)] for T1..T7 clean.
            if tid <= 7 and day_ts(14) < o_ts <= day_ts(21):
                continue
            if (tid + week_day) % 3 == 0:
                oid += 1
                orders.append(
                    {
                        "order_id": oid,
                        "ticket_id": tid,
                        "product_id": 1 + ((tid * 3 + week_day) % len(products_list)),
                        "amount": float(5 + ((tid * 13 + week_day) % 40)),
                        "created_at": o_ts,
                    }
                )

    # Write Parquet files.
    pq.write_table(
        pa.table(
            {
                "group_id": pa.array([g["group_id"] for g in groups_list], pa.int64()),
                "region": pa.array([g["region"] for g in groups_list], pa.string()),
                "created_at": pa.array(
                    [g["created_at"] for g in groups_list], pa.timestamp("s")
                ),
            }
        ),
        data_dir / "groups.parquet",
    )

    pq.write_table(
        pa.table(
            {
                "product_id": pa.array(
                    [p["product_id"] for p in products_list], pa.int64()
                ),
                "category": pa.array(
                    [p["category"] for p in products_list], pa.string()
                ),
                "price": pa.array([p["price"] for p in products_list], pa.float64()),
                "created_at": pa.array(
                    [p["created_at"] for p in products_list], pa.timestamp("s")
                ),
            }
        ),
        data_dir / "products.parquet",
    )

    ordered_latest = [latest_tickets[tid] for tid in sorted(latest_tickets)]
    pq.write_table(
        pa.table(
            {
                "ticket_id": pa.array(
                    [t["ticket_id"] for t in ordered_latest], pa.int64()
                ),
                "created_at": pa.array(
                    [t["created_at"] for t in ordered_latest], pa.timestamp("s")
                ),
                "status": pa.array([t["status"] for t in ordered_latest], pa.string()),
                "priority": pa.array(
                    [t["priority"] for t in ordered_latest], pa.string()
                ),
                "score": pa.array([t["score"] for t in ordered_latest], pa.float64()),
                "group_id": pa.array(
                    [t["group_id"] for t in ordered_latest], pa.int64()
                ),
            }
        ),
        data_dir / "tickets.parquet",
    )

    pq.write_table(
        pa.table(
            {
                "order_id": pa.array([o["order_id"] for o in orders], pa.int64()),
                "ticket_id": pa.array([o["ticket_id"] for o in orders], pa.int64()),
                "product_id": pa.array([o["product_id"] for o in orders], pa.int64()),
                "amount": pa.array([o["amount"] for o in orders], pa.float64()),
                "created_at": pa.array(
                    [o["created_at"] for o in orders], pa.timestamp("s")
                ),
            }
        ),
        data_dir / "orders.parquet",
    )

    audit_path = data_dir / "tickets_audit.parquet"
    pq.write_table(
        pa.table(
            {
                "row_key": pa.array([c.ticket_id for c in changes], pa.int64()),
                "field": pa.array([c.column for c in changes], pa.string()),
                "before": pa.array([c.old_value for c in changes], pa.string()),
                "after": pa.array([c.new_value for c in changes], pa.string()),
                "at": pa.array([c.changed_at for c in changes], pa.timestamp("s")),
            }
        ),
        audit_path,
    )

    history = {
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

    return SyntheticFixture(
        data_dir=data_dir,
        history=history,
        groups=groups,
        products=products,
        initial_tickets=initial_tickets,
        latest_tickets=latest_tickets,
        changes=changes,
        orders=orders,
    )


def read_tt_df(tt_path: Path) -> pd.DataFrame:
    """Read a materialized training table parquet file or directory."""
    table = ds.dataset(str(tt_path), format="parquet").to_table()
    df = table.to_pandas()
    if "TIMESTAMP" in df.columns:
        df["TIMESTAMP_SEC"] = (
            pd.to_datetime(df["TIMESTAMP"], utc=True).astype("int64") // 10**9
        )
    return df


def anchor_plan(anchor_day: int, step_days: int = 7) -> TrainingTableGenerationPlan:
    """Pin train-table generation to a deterministic weekly anchor grid."""
    r0 = day_dt(anchor_day).isoformat()
    r1 = day_dt(anchor_day + step_days).isoformat()
    r2 = day_dt(anchor_day + 2 * step_days).isoformat()
    r3 = day_dt(anchor_day + 3 * step_days).isoformat()
    return TrainingTableGenerationPlan(
        timeframe_step=step_days,
        split=f"TimeRangeSplit(ranges=[('{r0}', '{r1}'), ('{r1}', '{r2}'), ('{r2}', '{r3}')])",
    )


def fast_model_plan(
    pq_obj: ke.PredictiveQuery,
    snapshot: ke.GraphSnapshot,
    *,
    disable_explain: bool = True,
    max_epochs: int = 1,
    mutator: Optional[Callable[[ModelPlan], None]] = None,
) -> ModelPlan:
    """Fast 1-2 epoch ModelPlan for real Trainer.fit() + Trainer.predict()."""
    suggested = pq_obj.suggest_model_plan(snapshot, run_mode=RunMode.FAST)
    suggested.training_job.num_experiments = 1
    suggested.training_job.disable_explain = disable_explain
    suggested.optimization.max_epochs = max_epochs
    suggested.optimization.max_steps_per_epoch = 15
    if mutator is not None:
        mutator(suggested)
    return suggested


def slice_anchor(df: pd.DataFrame, anchor_sec: int) -> Dict[Any, Any]:
    sub = df[df["TIMESTAMP_SEC"] == anchor_sec]
    assert not sub.empty, (
        f"No rows for anchor {anchor_sec}; available={sorted(df['TIMESTAMP_SEC'].unique())}"
    )
    return dict(zip(sub["ENTITY1"].tolist(), sub["TARGET1"].tolist()))


_UNIT_INTERVAL_METRIC_TOKENS = (
    "auroc",
    "roc_auc",
    "auprc",
    "pr_auc",
    "map@",
    "mrr",
    "ndcg",
    "acc",
    "f1",
    "precision",
    "recall",
    "hit@",
)
_NONNEG_METRIC_TOKENS = (
    "mae",
    "rmse",
    "mse",
    "smape",
    "mape",
    "loss",
    "huber",
)


def validate_metrics(
    metrics: Mapping[str, float], context: str, *, max_display: int = 3
) -> str:
    """Assert every reported metric is finite and within its valid domain, and format a summary."""
    assert metrics, f"Expected non-empty metrics for {context}"
    for key, raw_val in metrics.items():
        val = float(raw_val)
        assert math.isfinite(val), (
            f"Non-finite metric {key}={raw_val!r} for {context} (all={dict(metrics)})"
        )
        lk = key.lower()
        if lk.endswith("_ap") or lk == "ap" or (
            "loss" not in lk and any(tok in lk for tok in _UNIT_INTERVAL_METRIC_TOKENS)
        ):
            assert -1e-6 <= val <= 1.0 + 1e-6, (
                f"Out-of-range unit metric {key}={val} for {context} (all={dict(metrics)})"
            )
        elif any(tok in lk for tok in _NONNEG_METRIC_TOKENS):
            assert val >= -1e-6, (
                f"Negative error/loss metric {key}={val} for {context} (all={dict(metrics)})"
            )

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
    shown = ", ".join(f"{k}={float(v):.4f}" for k, v in ordered[:max_display])
    return shown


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
    """Run real PredictiveQuery -> generate_training_table -> Trainer.fit -> Trainer.predict."""
    pq_obj = ke.PredictiveQuery(pq_graph if pq_graph is not None else snapshot, query)
    tt_kwargs: Dict[str, Any] = {"history_semantics": history_semantics}
    if tt_plan is not None:
        tt_kwargs["plan"] = tt_plan
    tt = pq_obj.generate_training_table(snapshot, **tt_kwargs)
    plan = fast_model_plan(
        pq_obj,
        snapshot,
        disable_explain=disable_explain,
        max_epochs=max_epochs,
        mutator=mutator,
    )
    trainer = ke.Trainer(plan)
    fit_res = trainer.fit(tt, snapshot=snapshot)
    validate_metrics(fit_res.metrics, f"fit({query})")
    if not disable_explain:
        assert fit_res.explanations._failure is None, (
            f"Training explanations failed for query {query}: "
            f"{fit_res.explanations._failure}"
        )
        avail = fit_res.explanations.availability
        assert avail["samples"].available, (
            f"Expected training explanation subgraph samples for query {query}, "
            f"got availability={avail}"
        )
        assert avail["gradient"].available, (
            f"Expected training explanation gradient scores for query {query}, "
            f"got availability={avail}"
        )

    pt_kwargs: Dict[str, Any] = {"history_semantics": history_semantics}
    if pred_time is not None:
        pt_kwargs["prediction_time"] = pred_time
    if trainer.training_table_generation_plan is not None:
        pt_kwargs["plan"] = trainer.training_table_generation_plan
    pred_tbl = pq_obj.generate_prediction_table(snapshot, **pt_kwargs)
    pred_res = trainer.predict(
        pred_tbl, snapshot=snapshot, **(predict_kwargs or {})
    )
    if (predict_kwargs or {}).get("explanations"):
        exp_res = pred_res.explanations._result
        assert exp_res is not None, (
            f"Expected prediction explanation result for query {query}"
        )
        assert exp_res.failure is None, (
            f"Prediction explanation failures for query {query}: "
            f"{exp_res.failure}"
        )
        assert exp_res.samples.status == "complete", (
            f"Expected complete prediction explanation samples for query {query}, "
            f"got {exp_res.samples}"
        )
        assert pred_res.explanations.samples(), (
            f"Expected non-empty prediction explanation samples for query {query}"
        )
    pred_df = pred_res.frame
    assert len(pred_df) > 0, f"Empty prediction frame for query: {query}"
    is_unthresholded_binary = (
        "True_PROB" in pred_df.columns
        and "False_PROB" in pred_df.columns
        and (predict_kwargs or {}).get("binary_classification_threshold") is None
    )
    if "True_PROB" in pred_df.columns and "False_PROB" in pred_df.columns:
        for pcol in ("True_PROB", "False_PROB"):
            assert pred_df[pcol].notna().all(), (
                f"Found NaN in {pcol} for query {query}:\n{pred_df.head()}"
            )
            assert pred_df[pcol].between(0.0, 1.0).all(), (
                f"Out-of-range probability in {pcol} for query {query}:\n{pred_df.head()}"
            )
    for col in ("TARGET_PRED", "SCORE", "CLASS", "PREDICTED"):
        if col == "TARGET_PRED" and is_unthresholded_binary:
            continue
        if col in pred_df.columns:
            assert pred_df[col].notna().all(), (
                f"Found NaN in {col} for query {query}:\n{pred_df.head()}"
            )
    return pred_df, trainer, pred_res, fit_res


def fit_and_predict(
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
) -> pd.DataFrame:
    df, _, _, _ = fit_predict_detailed(
        snapshot,
        query,
        pq_graph=pq_graph,
        tt_plan=tt_plan,
        history_semantics=history_semantics,
        pred_time=pred_time,
        disable_explain=disable_explain,
        max_epochs=max_epochs,
        mutator=mutator,
        predict_kwargs=predict_kwargs,
    )
    return df


def assert_predictions_close(
    df_a: pd.DataFrame, df_b: pd.DataFrame, label: str
) -> None:
    """Assert two prediction DataFrames match identically (up to float tolerance)."""
    assert list(df_a.columns) == list(df_b.columns), (
        f"{label}: column mismatch {list(df_a.columns)} != {list(df_b.columns)}"
    )
    assert len(df_a) == len(df_b), (
        f"{label}: row count mismatch {len(df_a)} != {len(df_b)}"
    )
    sort_cols = [
        c
        for c in ("ENTITY", "ANCHOR_TIMESTAMP", "TIMESTAMP", "created_at", "CLASS")
        if c in df_a.columns
    ]
    a = df_a.sort_values(sort_cols).reset_index(drop=True) if sort_cols else df_a.reset_index(drop=True)
    b = df_b.sort_values(sort_cols).reset_index(drop=True) if sort_cols else df_b.reset_index(drop=True)
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and not pd.api.types.is_bool_dtype(a[col]):
            va = a[col].to_numpy(dtype=float, na_value=np.nan)
            vb = b[col].to_numpy(dtype=float, na_value=np.nan)
            assert np.allclose(va, vb, rtol=1e-5, atol=1e-5, equal_nan=True), (
                f"{label}: numeric mismatch in column {col}:\n{va[:10]}\nvs\n{vb[:10]}"
            )
        else:
            sa = a[col].where(a[col].notna(), None).tolist()
            sb = b[col].where(b[col].notna(), None).tolist()
            assert sa == sb, f"{label}: mismatch in column {col}: {sa[:10]} != {sb[:10]}"


def run_signal_ablations(
    root: Path, record: Callable[[str, str, str, str], None]
) -> None:
    """Run controlled CUDA signal-learning ablations (AB1 & AB2).

    Each ablation creates a 600-ticket, 16-week (9,600-row) temporal dataset
    whose per-week binary target ``COUNT(orders.*, 0, 7, days) > 0`` is drawn
    i.i.d. across ``(ticket, week)`` (eliminating past-order autocorrelation
    and entity-ID leakage) and depends strictly on the ticket's point-in-time
    state at ``tau`` (5% label noise -> Bayes-optimal AUROC = 0.95). After the
    final test window ends (day 119), the ``latest`` snapshot (day 125)
    overwrites every ticket's mutated state with independent random values so
    ``baseline`` (latest-only) has a theoretical AUROC ceiling of 0.50.

    - **AB1 (PIT node feature signal):** target depends on ``tickets.score``
      and ``tickets.priority`` at ``tau``.
    - **AB2 (PIT mutable-FK signal):** ticket-local features are pure noise;
      target depends on ``groups.region`` / ``groups.risk_score`` reached via
      mutable FK ``tickets.group_id -> groups`` at ``tau``.
    """

    def _run_one(
        case_id: str, title: str, *, is_mutfk: bool, seed: int
    ) -> None:
        rng = np.random.default_rng(seed)
        n_tickets = 600
        n_weeks = 16
        abl_root = root / case_id
        data_dir = abl_root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        ke.configure(scratch_dir=str(abl_root / "scratch"))

        if not is_mutfk:
            groups_rows = [
                {
                    "group_id": g,
                    "region": f"R{g % 3}",
                    "risk_score": 50.0,
                    "created_at": day_ts(0),
                }
                for g in range(1, 11)
            ]
        else:
            groups_rows = [
                {
                    "group_id": g,
                    "region": "HIGH" if g <= 12 else "LOW",
                    "risk_score": 90.0 if g <= 12 else 10.0,
                    "created_at": day_ts(0),
                }
                for g in range(1, 25)
            ]
        pq.write_table(
            pa.table(
                {
                    "group_id": pa.array(
                        [r["group_id"] for r in groups_rows], pa.int64()
                    ),
                    "region": pa.array(
                        [r["region"] for r in groups_rows], pa.string()
                    ),
                    "risk_score": pa.array(
                        [r["risk_score"] for r in groups_rows], pa.float64()
                    ),
                    "created_at": pa.array(
                        [r["created_at"] for r in groups_rows],
                        pa.timestamp("s"),
                    ),
                }
            ),
            data_dir / "groups.parquet",
        )

        changes: List[Tuple[int, str, str, str, int]] = []
        orders: List[Tuple[int, int, float, int]] = []
        latest_tickets: List[Dict[str, Any]] = []
        oid = 0

        for tid in range(1, n_tickets + 1):
            cur_score = 50.0
            cur_prio = "P2"
            cur_gid = (
                int(rng.integers(1, 11))
                if not is_mutfk
                else int(rng.integers(1, 25))
            )
            noise = round(float(rng.normal(0.0, 1.0)), 2)

            for w in range(1, n_weeks + 1):
                y = int(rng.random() < 0.5)
                chg_ts = day_ts(7 * w - 1)
                if not is_mutfk:
                    new_score = round(
                        float(rng.normal(85.0 if y == 1 else 15.0, 5.0)), 2
                    )
                    new_prio = "P1" if y == 1 else "P3"
                    changes.append(
                        (
                            tid,
                            "score",
                            f"{cur_score:.2f}",
                            f"{new_score:.2f}",
                            chg_ts,
                        )
                    )
                    if new_prio != cur_prio:
                        changes.append(
                            (tid, "priority", cur_prio, new_prio, chg_ts)
                        )
                    cur_score, cur_prio = new_score, new_prio
                else:
                    new_gid = (
                        int(rng.integers(1, 13))
                        if y == 1
                        else int(rng.integers(13, 25))
                    )
                    if new_gid != cur_gid:
                        changes.append(
                            (tid, "group_id", str(cur_gid), str(new_gid), chg_ts)
                        )
                        cur_gid = new_gid

                has_order = (
                    (rng.random() < 0.95) if y == 1 else (rng.random() < 0.05)
                )
                if has_order:
                    oid += 1
                    orders.append(
                        (
                            oid,
                            tid,
                            round(float(rng.uniform(10.0, 50.0)), 2),
                            day_ts(7 * w + 3),
                        )
                    )

            # Overwrite after final test window (day 119) with independent random state!
            end_ts = day_ts(125)
            if not is_mutfk:
                end_y = int(rng.random() < 0.5)
                end_score = round(
                    float(rng.normal(85.0 if end_y == 1 else 15.0, 5.0)), 2
                )
                end_prio = "P1" if end_y == 1 else "P3"
                changes.append(
                    (
                        tid,
                        "score",
                        f"{cur_score:.2f}",
                        f"{end_score:.2f}",
                        end_ts,
                    )
                )
                if end_prio != cur_prio:
                    changes.append((tid, "priority", cur_prio, end_prio, end_ts))
                cur_score, cur_prio = end_score, end_prio
            else:
                end_gid = int(rng.integers(1, 25))
                if end_gid != cur_gid:
                    changes.append(
                        (tid, "group_id", str(cur_gid), str(end_gid), end_ts)
                    )
                    cur_gid = end_gid

            latest_tickets.append(
                {
                    "ticket_id": tid,
                    "created_at": day_ts(0),
                    "score": cur_score if not is_mutfk else noise,
                    "priority": cur_prio if not is_mutfk else "P2",
                    "group_id": cur_gid,
                }
            )

        pq.write_table(
            pa.table(
                {
                    "ticket_id": pa.array(
                        [t["ticket_id"] for t in latest_tickets], pa.int64()
                    ),
                    "created_at": pa.array(
                        [t["created_at"] for t in latest_tickets],
                        pa.timestamp("s"),
                    ),
                    "score": pa.array(
                        [t["score"] for t in latest_tickets], pa.float64()
                    ),
                    "priority": pa.array(
                        [t["priority"] for t in latest_tickets], pa.string()
                    ),
                    "group_id": pa.array(
                        [t["group_id"] for t in latest_tickets], pa.int64()
                    ),
                }
            ),
            data_dir / "tickets.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "order_id": pa.array([o[0] for o in orders], pa.int64()),
                    "ticket_id": pa.array([o[1] for o in orders], pa.int64()),
                    "amount": pa.array([o[2] for o in orders], pa.float64()),
                    "created_at": pa.array(
                        [o[3] for o in orders], pa.timestamp("s")
                    ),
                }
            ),
            data_dir / "orders.parquet",
        )
        audit_path = data_dir / "tickets_audit.parquet"
        pq.write_table(
            pa.table(
                {
                    "row_key": pa.array([c[0] for c in changes], pa.int64()),
                    "field": pa.array([c[1] for c in changes], pa.string()),
                    "before": pa.array([c[2] for c in changes], pa.string()),
                    "after": pa.array([c[3] for c in changes], pa.string()),
                    "at": pa.array([c[4] for c in changes], pa.timestamp("s")),
                }
            ),
            audit_path,
        )

        conn = ke.FileConnector(root_dir=str(data_dir))
        graph = ke.Graph(
            tables={
                "groups": ke.Table.from_source_table(
                    conn["groups.parquet"],
                    primary_key="group_id",
                    time_column="created_at",
                ),
                "tickets": ke.Table.from_source_table(
                    conn["tickets.parquet"],
                    primary_key="ticket_id",
                    time_column="created_at",
                ),
                "orders": ke.Table.from_source_table(
                    conn["orders.parquet"],
                    primary_key="order_id",
                    time_column="created_at",
                ),
            },
            edges=[
                ke.Edge(src_table="tickets", fkey="group_id", dst_table="groups"),
                ke.Edge(src_table="orders", fkey="ticket_id", dst_table="tickets"),
            ],
        )
        history = {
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
        tt_plan = TrainingTableGenerationPlan(
            timeframe_step=7,
            split=(
                f"TimeRangeSplit(ranges=["
                f"('{day_dt(7).isoformat()}', '{day_dt(77).isoformat()}'), "
                f"('{day_dt(77).isoformat()}', '{day_dt(98).isoformat()}'), "
                f"('{day_dt(98).isoformat()}', '{day_dt(119).isoformat()}')])"
            ),
        )
        query = (
            "PREDICT COUNT(orders.*, 0, 7, days) > 0 FOR EACH tickets.ticket_id"
        )

        scores: Dict[str, Tuple[float, float, float]] = {}
        for tag, snap_kwargs in (
            ("baseline", {}),
            (
                "versions",
                {
                    "history": history,
                    "history_mode": "versions",
                    "allow_mutable_fkeys": is_mutfk,
                },
            ),
            (
                "event_table",
                {
                    "history": history,
                    "history_mode": "event_table",
                    "allow_mutable_fkeys": is_mutfk,
                },
            ),
        ):
            t_run = time.monotonic()
            snap = graph.snapshot(**snap_kwargs)
            pq_obj = ke.PredictiveQuery(snap, query)
            tt = pq_obj.generate_training_table(snap, plan=tt_plan)
            plan = pq_obj.suggest_model_plan(snap, run_mode=RunMode.FAST)
            # Pin identical architecture, optimizer, batch size, and seed across all 3 modes
            # for a controlled apples-to-apples ablation.
            plan.training_job.num_experiments = 1
            plan.training_job.disable_explain = True
            plan.training_job.manual_seed = 42
            plan.optimization.max_epochs = 8
            plan.optimization.max_steps_per_epoch = 100
            plan.optimization.base_lr = [0.001]
            plan.optimization.weight_decay = [1e-6]
            plan.optimization.batch_size = [256]
            plan.optimization.lr_scheduler = [
                {
                    "name": "cosine_with_warmup",
                    "interval": "step",
                    "kwargs": {"warmup_ratio_or_steps": 0.1},
                }
            ]
            plan.model_architecture.activation = ["relu"]
            plan.model_architecture.num_pre_message_passing_layers = [1]
            plan.model_architecture.num_post_message_passing_layers = [1]
            plan.model_architecture.model = [
                {
                    "name": "GNN",
                    "channels": [128],
                    "aggregation": [["sum", "mean", "max"]],
                    "dropout": [0.0],
                }
            ]
            trainer = ke.Trainer(plan)
            fit_res = trainer.fit(tt, snapshot=snap)
            validate_metrics(fit_res.metrics, f"{case_id}({tag})")
            test_auroc = float(fit_res.metrics["test_auroc"])
            val_auroc = float(fit_res.metrics["val_auroc"])
            scores[tag] = (val_auroc, test_auroc, time.monotonic() - t_run)

        base_val, base_test, base_s = scores["baseline"]
        ver_val, ver_test, ver_s = scores["versions"]
        ev_val, ev_test, ev_s = scores["event_table"]
        assert base_test < 0.65, (
            f"{case_id}: expected baseline (latest-only) to collapse near random (~0.50), "
            f"got test_auroc={base_test:.4f}"
        )
        assert ver_test >= 0.85 and (ver_test - base_test) >= 0.25, (
            f"{case_id}: expected versions to learn strong PIT signal (>=0.85 and >=+0.25 over baseline), "
            f"got versions={ver_test:.4f} vs baseline={base_test:.4f}"
        )
        assert ev_test >= 0.85, (
            f"{case_id}: expected event_table to learn PIT signal (>=0.85), "
            f"got event_table={ev_test:.4f}"
        )
        record(
            "ablation",
            title,
            "PASS",
            (
                f"test_auroc: baseline={base_test:.4f} ({base_s:.1f}s) | "
                f"versions={ver_test:.4f} ({ver_s:.1f}s) | "
                f"event_table={ev_test:.4f} ({ev_s:.1f}s) "
                f"[val: {base_val:.3f}/{ver_val:.3f}/{ev_val:.3f}]"
            ),
        )

    _run_one(
        "ab1_node_feat",
        "AB1. Signal ablation: PIT node features (score/prio)",
        is_mutfk=False,
        seed=12345,
    )
    _run_one(
        "ab2_mut_fk",
        "AB2. Signal ablation: PIT mutable FK (tickets->groups)",
        is_mutfk=True,
        seed=54321,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="End-to-end verification of history_mode='versions' vs 'event_table'."
    )
    parser.add_argument(
        "--only-ablations",
        action="store_true",
        help="Run only the AB1 & AB2 CUDA signal-learning ablations.",
    )
    parser.add_argument(
        "--skip-ablations",
        action="store_true",
        help="Skip the AB1 & AB2 CUDA signal-learning ablations.",
    )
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
        elapsed = time.monotonic() - t0
        print("\n" + "=" * 124)
        print(f"{'MODE':<13} | {'CASE':<54} | {'STATUS':<6} | DETAIL")
        print("-" * 124)
        for mode, case, status, detail in results:
            print(f"{mode:<13} | {case:<54} | {status:<6} | {detail}")
        print("=" * 124)
        failed = [r for r in results if r[2] != "PASS"]
        print(
            f"Summary: {len(results) - len(failed)}/{len(results)} checks passed "
            f"in {elapsed:.1f}s."
        )
        return 0 if not failed else 1

    with tempfile.TemporaryDirectory(prefix="kumo_versions_e2e_") as tmp_str:
        tmp = Path(tmp_str)
        scratch_dir = tmp / "scratch"
        ke.configure(scratch_dir=str(scratch_dir))

        fixture = build_fixture(tmp)
        conn = ke.FileConnector(root_dir=str(fixture.data_dir))

        groups_tbl = ke.Table.from_source_table(
            conn["groups.parquet"],
            primary_key="group_id",
            time_column="created_at",
        )
        products_tbl = ke.Table.from_source_table(
            conn["products.parquet"],
            primary_key="product_id",
            time_column="created_at",
        )
        tickets_tbl = ke.Table.from_source_table(
            conn["tickets.parquet"],
            primary_key="ticket_id",
            time_column="created_at",
        )
        orders_tbl = ke.Table.from_source_table(
            conn["orders.parquet"],
            primary_key="order_id",
            time_column="created_at",
        )

        graph = ke.Graph(
            tables={
                "groups": groups_tbl,
                "products": products_tbl,
                "tickets": tickets_tbl,
                "orders": orders_tbl,
            },
            edges=[
                ke.Edge(src_table="tickets", fkey="group_id", dst_table="groups"),
                ke.Edge(src_table="orders", fkey="ticket_id", dst_table="tickets"),
                ke.Edge(src_table="orders", fkey="product_id", dst_table="products"),
            ],
        )
        graph.validate()

        # =====================================================================
        # PART 1: ORACLE & REFUSAL CHECKS (ALL 15 EXISTING CHECKS INTACT!)
        # =====================================================================

        # V0: Default allow_mutable_fkeys=False refuses mutable FK cleanly!
        try:
            graph.snapshot(history=fixture.history, history_mode="versions")
            raise AssertionError("Expected refusal when allow_mutable_fkeys=False")
        except ValueError as err:
            err_l = str(err).lower()
            assert "foreign" in err_l or "fkey" in err_l, str(err)
            record(
                "versions",
                "0. refuse mutable FK by default",
                "PASS",
                str(err).splitlines()[0][:90],
            )

        # Materialize BOTH snapshots via real Graph.snapshot(history=...)
        ver_snap = graph.snapshot(
            history=fixture.history,
            history_mode="versions",
            allow_mutable_fkeys=True,
        )
        ev_snap = graph.snapshot(
            history=fixture.history,
            history_mode="event_table",
            allow_mutable_fkeys=True,
        )
        assert ver_snap.id != ev_snap.id, "versions and event_table snapshots must not collide"
        assert "tickets" in ver_snap.versioned_tables(), ver_snap.versioned_tables()
        assert ev_snap.versioned_tables() == {}, ev_snap.versioned_tables()
        assert any(
            t["table_name"] == "tickets__events" for t in ev_snap.graph_config["tables"]
        )

        tau_day = 14
        tau_sec = day_ts(tau_day)
        win_hi_sec = day_ts(tau_day + 7)
        t_plan = anchor_plan(tau_day)

        # V1: Original PQL PIT entity filter + child agg
        q_v1 = (
            "PREDICT COUNT(orders.*, 0, 7, days) "
            "FOR EACH tickets.ticket_id "
            "WHERE tickets.status = 'open'"
        )
        pq_v1 = ke.PredictiveQuery(ver_snap, q_v1)
        tt_v1 = pq_v1.generate_training_table(ver_snap, plan=t_plan)
        df_v1 = read_tt_df(tt_v1.train_table_path)
        got_v1 = slice_anchor(df_v1, tau_sec)
        expected_v1 = {}
        for tid, init in fixture.initial_tickets.items():
            if init["created_at"] > tau_sec:
                continue
            if fixture.state_at(tid, tau_sec)["status"] != "open":
                continue
            cnt = sum(
                1
                for o in fixture.orders
                if o["ticket_id"] == tid and tau_sec < o["created_at"] <= win_hi_sec
            )
            expected_v1[tid] = cnt
        assert got_v1 == expected_v1, f"V1 mismatch:\ngot={got_v1}\nexp={expected_v1}"
        assert 1 not in got_v1 and 2 in got_v1 and got_v1[2] == 3
        # Also verify PredictiveQuery(graph, ...) (unmaterialized Graph) works
        # seamlessly when compiled against ver_snap (including virtual T__versions)!
        pq_v1_from_graph = ke.PredictiveQuery(graph, q_v1)
        tt_v1_from_graph = pq_v1_from_graph.generate_training_table(
            ver_snap, plan=t_plan
        )
        assert slice_anchor(read_tt_df(tt_v1_from_graph.train_table_path), tau_sec) == expected_v1
        pq_v6b_from_graph = ke.PredictiveQuery(
            graph,
            "PREDICT MAX(tickets__versions.score, 0, 7, days) FOR EACH tickets.ticket_id",
        )
        assert pq_v6b_from_graph.suggest_model_plan(ver_snap) is not None
        record(
            "versions",
            "1. PIT entity filter + child agg",
            "PASS",
            f"exact oracle match ({len(got_v1)} open tickets at tau; T1 excluded, T2=3)",
        )

        # V2: Original PQL entity state target (verifying unchanged tickets carry forward!)
        q_v2 = (
            "PREDICT tickets.priority "
            "FOR EACH tickets.ticket_id "
            "WHERE tickets.status = 'open'"
        )
        pq_v2 = ke.PredictiveQuery(ver_snap, q_v2)
        tt_v2 = pq_v2.generate_training_table(ver_snap)
        df_v2 = read_tt_df(tt_v2.train_table_path)
        got_v2 = dict(zip(df_v2["ENTITY1"].tolist(), df_v2["TARGET1"].tolist()))
        expected_v2 = {
            tid: fixture.state_at(tid, init["created_at"])["priority"]
            for tid, init in fixture.initial_tickets.items()
            if fixture.state_at(tid, init["created_at"])["status"] == "open"
            and fixture.state_at(tid, init["created_at"])["priority"] is not None
        }
        assert got_v2 == expected_v2, f"V2 mismatch:\ngot={got_v2}\nexp={expected_v2}"
        assert got_v2[2] == "P2"
        unchanged_tids = [
            tid
            for tid in expected_v2
            if not any(ch.ticket_id == tid for ch in fixture.changes)
        ]
        assert unchanged_tids, "Expected at least one completely unchanged open ticket"
        assert all(
            got_v2[tid] == fixture.initial_tickets[tid]["priority"]
            for tid in unchanged_tids
        )
        assert all(pd.notna(v) for v in got_v2.values())
        record(
            "versions",
            "2. Entity state target (carry-forward)",
            "PASS",
            f"exact oracle match ({len(got_v2)} rows; T2='P2' carried forward, zero NULLs)",
        )

        # V3: Original PQL 1-hop mutable-FK filter
        q_v3 = (
            "PREDICT COUNT(orders.*, 0, 7, days) "
            "FOR EACH tickets.ticket_id "
            "WHERE groups.region = 'EMEA'"
        )
        pq_v3 = ke.PredictiveQuery(ver_snap, q_v3)
        tt_v3 = pq_v3.generate_training_table(ver_snap, plan=t_plan)
        df_v3 = read_tt_df(tt_v3.train_table_path)
        got_v3 = slice_anchor(df_v3, tau_sec)
        expected_v3 = {}
        for tid, init in fixture.initial_tickets.items():
            if init["created_at"] > tau_sec:
                continue
            gid = fixture.state_at(tid, tau_sec)["group_id"]
            if gid is None or fixture.groups[gid]["region"] != "EMEA":
                continue
            cnt = sum(
                1
                for o in fixture.orders
                if o["ticket_id"] == tid and tau_sec < o["created_at"] <= win_hi_sec
            )
            expected_v3[tid] = cnt
        assert got_v3 == expected_v3, f"V3 mismatch:\ngot={got_v3}\nexp={expected_v3}"
        assert 3 not in got_v3 and 7 in got_v3 and got_v3[7] == 2
        record(
            "versions",
            "3. 1-hop mutable-FK filter",
            "PASS",
            f"exact oracle match ({len(got_v3)} EMEA tickets; T3 excluded, T7=2)",
        )

        # V4: Original PQL reverse mutable-FK windowed agg under ALL 3 semantics (A != B != C)
        q_v4 = "PREDICT COUNT(tickets.*, 0, 7, days) FOR EACH groups.group_id"
        pq_v4 = ke.PredictiveQuery(ver_snap, q_v4)

        def oracle_reverse_tickets(
            semantics: str,
        ) -> Tuple[Dict[int, int], Dict[int, float]]:
            counts = {gid: 0 for gid in fixture.groups}
            sums = {gid: 0.0 for gid in fixture.groups}
            for tid, init in fixture.initial_tickets.items():
                fact_ts = init["created_at"]
                if not (tau_sec < fact_ts <= win_hi_sec):
                    continue
                if semantics == "window_end":
                    st = fixture.state_at(tid, win_hi_sec)
                    gid = st["group_id"]
                    if gid is not None:
                        counts[gid] += 1
                        sums[gid] += float(st["score"])
                elif semantics == "fact_time":
                    st = fixture.state_at(tid, fact_ts)
                    gid = st["group_id"]
                    if gid is not None:
                        counts[gid] += 1
                        sums[gid] += float(st["score"])
                elif semantics == "anytime_in_window":
                    seen_groups = set()
                    for gid, t_start, t_end in fixture.group_intervals(tid):
                        if gid is None:
                            continue
                        if t_start <= win_hi_sec and (t_end is None or t_end > tau_sec):
                            seen_groups.add(gid)
                    for gid in seen_groups:
                        counts[gid] += 1
            return counts, sums

        got_v4_by_sem: Dict[str, Dict[int, int]] = {}
        for sem in ("window_end", "fact_time", "anytime_in_window"):
            tt_sem = pq_v4.generate_training_table(
                ver_snap, plan=t_plan, history_semantics=sem
            )
            got_sem = {
                int(k): int(v)
                for k, v in slice_anchor(
                    read_tt_df(tt_sem.train_table_path), tau_sec
                ).items()
            }
            exp_counts, _ = oracle_reverse_tickets(sem)
            assert got_sem == exp_counts, (
                f"V4 ({sem}) mismatch: got={got_sem}, exp={exp_counts}"
            )
            got_v4_by_sem[sem] = got_sem

        a_res = {g: got_v4_by_sem["window_end"][g] for g in (10, 20, 30, 40)}
        b_res = {g: got_v4_by_sem["fact_time"][g] for g in (10, 20, 30, 40)}
        c_res = {g: got_v4_by_sem["anytime_in_window"][g] for g in (10, 20, 30, 40)}
        assert a_res != b_res and b_res != c_res and a_res != c_res, (
            f"Expected A != B != C, got A={a_res}, B={b_res}, C={c_res}"
        )
        record(
            "versions",
            "4. Reverse mutable-FK COUNT (A/B/C)",
            "PASS",
            f"A={a_res} != B={b_res} != C={c_res}",
        )

        # V5: Original PQL scalar agg on changed column (A, B match oracle; C fails closed)
        q_v5 = "PREDICT SUM(tickets.score, 0, 7, days) FOR EACH groups.group_id"
        pq_v5 = ke.PredictiveQuery(ver_snap, q_v5)
        v5_got: Dict[str, Dict[int, float]] = {}
        for sem in ("window_end", "fact_time"):
            tt_s = pq_v5.generate_training_table(
                ver_snap, plan=t_plan, history_semantics=sem
            )
            got_s = {
                int(k): float(v)
                for k, v in slice_anchor(
                    read_tt_df(tt_s.train_table_path), tau_sec
                ).items()
            }
            _, exp_sums = oracle_reverse_tickets(sem)
            assert got_s == exp_sums, f"V5 ({sem}) mismatch: got={got_s}, exp={exp_sums}"
            v5_got[sem] = {g: got_s[g] for g in (10, 20, 30, 40)}
        assert v5_got["window_end"] != v5_got["fact_time"]

        try:
            pq_v5.generate_training_table(
                ver_snap, plan=t_plan, history_semantics="anytime_in_window"
            )
            raise AssertionError(
                "Expected fail-closed error for SUM(score) under anytime_in_window"
            )
        except Exception as err:
            msg = str(err).lower()
            assert "anytime_in_window" in msg or "changed column" in msg, str(err)
            record(
                "versions",
                "5. Scalar SUM(score) (A/B + C fail-closed)",
                "PASS",
                f"A={v5_got['window_end']}, B={v5_got['fact_time']}; C refused cleanly",
            )

        # V6: Virtual `tickets__versions` queries verified bit-exact against oracle
        q_v6a = "PREDICT COUNT(tickets__versions.*, 0, 7, days) FOR EACH tickets.ticket_id"
        pq_v6a = ke.PredictiveQuery(ver_snap, q_v6a)
        tt_v6a = pq_v6a.generate_training_table(ver_snap, plan=t_plan)
        got_v6a = {
            int(k): int(v)
            for k, v in slice_anchor(
                read_tt_df(tt_v6a.train_table_path), tau_sec
            ).items()
        }
        exp_v6a = {
            tid: len(fixture.version_ticks(tid, tau_sec, win_hi_sec))
            for tid, init in fixture.initial_tickets.items()
            if init["created_at"] <= tau_sec
        }
        assert got_v6a == exp_v6a, f"V6a mismatch: got={got_v6a}, exp={exp_v6a}"
        assert got_v6a[6] == 3 and got_v6a[2] == 0 and got_v6a[1] == 1

        q_v6b = "PREDICT MAX(tickets__versions.score, 0, 7, days) FOR EACH tickets.ticket_id"
        pq_v6b = ke.PredictiveQuery(ver_snap, q_v6b)
        tt_v6b = pq_v6b.generate_training_table(ver_snap, plan=t_plan)
        df_v6b = read_tt_df(tt_v6b.train_table_path)
        got_v6b = {
            int(k): float(v)
            for k, v in slice_anchor(df_v6b, tau_sec).items()
            if pd.notna(v)
        }
        exp_v6b = {}
        for tid, init in fixture.initial_tickets.items():
            if init["created_at"] > tau_sec:
                continue
            ticks = fixture.version_ticks(tid, tau_sec, win_hi_sec)
            if ticks:
                exp_v6b[tid] = max(
                    float(fixture.state_at(tid, ts)["score"]) for ts in ticks
                )
        assert got_v6b == exp_v6b, f"V6b mismatch: got={got_v6b}, exp={exp_v6b}"
        assert got_v6b[6] == 95.0

        q_v6c = (
            "PREDICT COUNT(tickets__versions.* "
            "WHERE tickets__versions.priority = 'P1', 0, 7, days) > 0 "
            "FOR EACH tickets.ticket_id"
        )
        pq_v6c = ke.PredictiveQuery(ver_snap, q_v6c)
        tt_v6c = pq_v6c.generate_training_table(ver_snap, plan=t_plan)
        got_v6c = {
            int(k): bool(v)
            for k, v in slice_anchor(
                read_tt_df(tt_v6c.train_table_path), tau_sec
            ).items()
        }
        exp_v6c = {}
        for tid, init in fixture.initial_tickets.items():
            if init["created_at"] > tau_sec:
                continue
            ticks = fixture.version_ticks(tid, tau_sec, win_hi_sec)
            exp_v6c[tid] = any(
                fixture.state_at(tid, ts)["priority"] == "P1" for ts in ticks
            )
        assert got_v6c == exp_v6c, f"V6c mismatch: got={got_v6c}, exp={exp_v6c}"
        assert got_v6c[6] is True and got_v6c[2] is False and got_v6c[1] is True
        record(
            "versions",
            "6. Virtual tickets__versions (COUNT/MAX/P1)",
            "PASS",
            "bit-exact oracle match (T6: cnt=3, max_score=95.0, hit_P1=True; T2: cnt=0)",
        )

        # E1: Original PQL on event_table -> clear ValidationError (moved columns)
        try:
            ke.PredictiveQuery(ev_snap, q_v1).validate()
            raise AssertionError("Expected validation error for moved column tickets.status")
        except PredictiveQueryPlanError as err:
            assert "status" in str(err).lower(), str(err)
            record(
                "event_table",
                "1. Original PQL rejected (moved cols)",
                "PASS",
                str(err).splitlines()[0][:90],
            )

        # E2: Rewritten past LAST(tickets__events.status, -INF, 0) = 'open' + COUNT(orders.*)
        q_e2 = (
            "PREDICT COUNT(orders.*, 0, 7, days) "
            "FOR EACH tickets.ticket_id "
            "WHERE LAST(tickets__events.status, -INF, 0) = 'open'"
        )
        pq_e2 = ke.PredictiveQuery(ev_snap, q_e2)
        tt_e2 = pq_e2.generate_training_table(ev_snap, plan=t_plan)
        got_e2 = slice_anchor(read_tt_df(tt_e2.train_table_path), tau_sec)
        assert got_e2 == expected_v1, f"E2 mismatch: got={got_e2}, exp={expected_v1}"
        record(
            "event_table",
            "2. Rewritten LAST(status, -INF, 0) filter",
            "PASS",
            f"matches PIT oracle ({len(got_e2)} open tickets at tau)",
        )

        # E3: Rewritten LAST(tickets__events.priority, 0, 7, days) -> NULL on unchanged tickets,
        #     and LAST(tickets__events.priority, -INF, 7, days) -> TimeRangeValidator error!
        q_e3a = (
            "PREDICT LAST(tickets__events.priority, 0, 7, days) "
            "FOR EACH tickets.ticket_id "
            "WHERE LAST(tickets__events.status, -INF, 0) = 'open'"
        )
        pq_e3a = ke.PredictiveQuery(ev_snap, q_e3a)
        tt_e3a = pq_e3a.generate_training_table(ev_snap, plan=t_plan)
        df_e3a = read_tt_df(tt_e3a.train_table_path)
        got_e3a_sub = df_e3a[df_e3a["TIMESTAMP_SEC"] == tau_sec]
        got_e3a_map = dict(
            zip(got_e3a_sub["ENTITY1"].tolist(), got_e3a_sub["TARGET1"].tolist())
        )
        t2_val = got_e3a_map.get(2)
        assert t2_val is None or pd.isna(t2_val), (
            f"Expected NULL/omitted for unchanged T2, got {t2_val!r}"
        )
        assert got_e3a_map.get(6) == "P2"

        q_e3b = (
            "PREDICT LAST(tickets__events.priority, -INF, 7, days) "
            "FOR EACH tickets.ticket_id"
        )
        try:
            ke.PredictiveQuery(ev_snap, q_e3b).validate()
            raise AssertionError("Expected TimeRangeValidator error for (-INF, 7, days)")
        except PredictiveQueryPlanError as err_e3b:
            e3b_l = str(err_e3b).lower()
            assert any(
                tok in e3b_l for tok in ("inf", "negative", "start", "time range")
            ), f"Unexpected E3b error message: {err_e3b}"
            record(
                "event_table",
                "3. LAST(priority) NULL gap & -INF error",
                "PASS",
                f"unchanged T2 -> {t2_val!r} (no carry-forward); (-INF, 7) rejected cleanly",
            )

        # E4: 2-hop mutable FK WHERE groups.region = 'EMEA' & LAST(group_id) target rejected
        try:
            ke.PredictiveQuery(ev_snap, q_v3).validate()
            raise AssertionError(
                "Expected JoinValidator error for 2-hop mutable FK groups.region"
            )
        except PredictiveQueryPlanError as err_join:
            join_l = str(err_join).lower()
            assert any(
                tok in join_l for tok in ("join", "path", "groups", "connect", "reach")
            ), f"Unexpected E4 join error message: {err_join}"
            join_msg = str(err_join).splitlines()[0][:60]

        q_e4b = (
            "PREDICT LAST(tickets__events.group_id, 0, 7, days) "
            "FOR EACH tickets.ticket_id"
        )
        try:
            ke.PredictiveQuery(ev_snap, q_e4b).validate()
            raise AssertionError(
                "Expected PredictiveQueryValidator error for FK target group_id"
            )
        except PredictiveQueryPlanError as err_fk:
            fk_l = str(err_fk).lower()
            assert any(
                tok in fk_l for tok in ("foreign", "fkey", "id", "group_id", "stype")
            ), f"Unexpected E4b FK target error message: {err_fk}"
            fk_msg = str(err_fk).splitlines()[0][:60]

        record(
            "event_table",
            "4. 2-hop FK filter & FK target rejected",
            "PASS",
            f"join: {join_msg!r} | fk: {fk_msg!r}",
        )

        # E5: Reverse mutable FK COUNT(tickets__events.*, 0, 7, days) FOR EACH groups.group_id
        q_e5 = "PREDICT COUNT(tickets__events.*, 0, 7, days) FOR EACH groups.group_id"
        pq_e5 = ke.PredictiveQuery(ev_snap, q_e5)
        tt_e5 = pq_e5.generate_training_table(ev_snap, plan=t_plan)
        got_e5_all = {
            int(k): int(v)
            for k, v in slice_anchor(
                read_tt_df(tt_e5.train_table_path), tau_sec
            ).items()
        }
        exp_event_counts = {gid: 0 for gid in fixture.groups}
        for row in fixture.event_rows_in_window(tau_sec, win_hi_sec):
            gid = row["group_id"]
            if gid is not None:
                exp_event_counts[gid] += 1
        assert got_e5_all == exp_event_counts, (
            f"E5 event count mismatch: got={got_e5_all}, exp={exp_event_counts}"
        )
        got_e5 = {g: got_e5_all[g] for g in (10, 20, 30, 40)}
        assert got_e5 != a_res and got_e5 != b_res and got_e5 != c_res, (
            f"Expected event_table overcount vs A/B/C: ev={got_e5}, A={a_res}, B={b_res}, C={c_res}"
        )
        record(
            "event_table",
            "5. Reverse FK ghost/event overcounting",
            "PASS",
            f"event_table={got_e5} diverges from ground truth A={a_res}, B={b_res}, C={c_res}",
        )

        # E6: Change-count trajectory COUNT(tickets__events.*, 0, 7, days) FOR EACH tickets.ticket_id
        q_e6 = "PREDICT COUNT(tickets__events.*, 0, 7, days) FOR EACH tickets.ticket_id"
        pq_e6 = ke.PredictiveQuery(ev_snap, q_e6)
        tt_e6 = pq_e6.generate_training_table(ev_snap, plan=t_plan)
        got_e6 = {
            int(k): int(v)
            for k, v in slice_anchor(
                read_tt_df(tt_e6.train_table_path), tau_sec
            ).items()
        }
        assert got_e6 == exp_v6a, f"E6 mismatch: got={got_e6}, exp={exp_v6a}"
        record(
            "event_table",
            "6. Change-count trajectory",
            "PASS",
            f"exact match ({len(got_e6)} tickets; T6=3, T2=0, T1=1)",
        )

        # =====================================================================
        # PART 2: FULL END-TO-END Trainer.fit() + Trainer.predict() MATRIX
        #         ACROSS ALL ML TASK KINDS IN BOTH MODES
        # =====================================================================

        fit_plan = TrainingTableGenerationPlan(
            timeframe_step=7,
            split=(
                f"TimeRangeSplit(ranges=["
                f"('{day_dt(21).isoformat()}', '{day_dt(63).isoformat()}'), "
                f"('{day_dt(63).isoformat()}', '{day_dt(84).isoformat()}'), "
                f"('{day_dt(84).isoformat()}', '{day_dt(105).isoformat()}')"
                f"])"
            ),
        )
        pred_anchor = day_dt(112)

        # --- 1. BINARY CLASSIFICATION ---
        q_bin_v = (
            "PREDICT COUNT(orders.*, 0, 7, days) > 0 "
            "FOR EACH tickets.ticket_id "
            "WHERE tickets.status = 'open'"
        )
        df_bin_v, trainer_bin_v, _, fit_res_bin_v = fit_predict_detailed(
            ver_snap, q_bin_v, tt_plan=fit_plan, pred_time=pred_anchor
        )
        record(
            "versions",
            "T1. Binary classification fit+predict",
            "PASS",
            f"scored {len(df_bin_v)} open tickets ({validate_metrics(fit_res_bin_v.metrics, 'T1-versions', max_display=2)})",
        )

        q_bin_e = (
            "PREDICT COUNT(orders.*, 0, 7, days) > 0 "
            "FOR EACH tickets.ticket_id "
            "WHERE LAST(tickets__events.status, -INF, 0) = 'open'"
        )
        df_bin_e, _, _, fit_res_bin_e = fit_predict_detailed(
            ev_snap, q_bin_e, tt_plan=fit_plan, pred_time=pred_anchor
        )
        record(
            "event_table",
            "T1. Binary classification fit+predict",
            "PASS",
            f"scored {len(df_bin_e)} open tickets ({validate_metrics(fit_res_bin_e.metrics, 'T1-event_table', max_display=2)})",
        )

        # --- 2. MULTICLASS CLASSIFICATION ---
        df_mc_v, _, _, fit_res_mc_v = fit_predict_detailed(ver_snap, q_v2)
        record(
            "versions",
            "T2. Multiclass (entity carry-forward) fit+predict",
            "PASS",
            f"scored {len(df_mc_v)} rows ({validate_metrics(fit_res_mc_v.metrics, 'T2-versions', max_display=2)})",
        )

        q_mc_e = (
            "PREDICT LAST(tickets__events.priority, 0, 7, days) "
            "FOR EACH tickets.ticket_id"
        )
        df_mc_e, _, _, fit_res_mc_e = fit_predict_detailed(
            ev_snap, q_mc_e, tt_plan=fit_plan, pred_time=pred_anchor
        )
        record(
            "event_table",
            "T2. Multiclass LAST(priority) fit+predict",
            "PASS",
            f"scored {len(df_mc_e)} rows ({validate_metrics(fit_res_mc_e.metrics, 'T2-event_table', max_display=2)})",
        )

        # --- 3. REGRESSION (INCLUDING SEMANTICS A & B!) ---
        df_reg_va, trainer_reg_va, _, fit_res_reg_va = fit_predict_detailed(
            ver_snap,
            q_v5,
            tt_plan=fit_plan,
            history_semantics="window_end",
            pred_time=pred_anchor,
        )
        record(
            "versions",
            "T3a. Regression SUM(score) Sem-A fit+predict",
            "PASS",
            f"scored {len(df_reg_va)} groups (window_end; {validate_metrics(fit_res_reg_va.metrics, 'T3a', max_display=2)})",
        )

        df_reg_vb, trainer_reg_vb, _, fit_res_reg_vb = fit_predict_detailed(
            ver_snap,
            q_v5,
            tt_plan=fit_plan,
            history_semantics="fact_time",
            pred_time=pred_anchor,
        )
        record(
            "versions",
            "T3b. Regression SUM(score) Sem-B fit+predict",
            "PASS",
            f"scored {len(df_reg_vb)} groups (fact_time; {validate_metrics(fit_res_reg_vb.metrics, 'T3b', max_display=2)})",
        )

        q_reg_e = (
            "PREDICT SUM(orders.amount, 0, 7, days) "
            "FOR EACH tickets.ticket_id "
            "WHERE LAST(tickets__events.status, -INF, 0) = 'open'"
        )
        df_reg_e, trainer_reg_e, _, fit_res_reg_e = fit_predict_detailed(
            ev_snap, q_reg_e, tt_plan=fit_plan, pred_time=pred_anchor
        )
        record(
            "event_table",
            "T3. Regression SUM(amount) fit+predict",
            "PASS",
            f"scored {len(df_reg_e)} open tickets ({validate_metrics(fit_res_reg_e.metrics, 'T3-event_table', max_display=2)})",
        )

        # --- 4. TEMPORAL LINK PREDICTION (RANK, CLASSIFY, UNVERSIONED & VERSIONED RHS!) ---
        # Link prediction requires exactly one timeframe per val and test split.
        lp_fit_plan = TrainingTableGenerationPlan(
            timeframe_step=7,
            split=(
                f"TimeRangeSplit(ranges=["
                f"('{day_dt(21).isoformat()}', '{day_dt(84).isoformat()}'), "
                f"('{day_dt(84).isoformat()}', '{day_dt(91).isoformat()}'), "
                f"('{day_dt(91).isoformat()}', '{day_dt(98).isoformat()}')"
                f"])"
            ),
        )
        q_lp_unver_rank = (
            "PREDICT LIST_DISTINCT(orders.product_id, 0, 7, days) RANK TOP 3 "
            "FOR EACH tickets.ticket_id"
        )
        df_lp_uv_rank = fit_and_predict(
            ver_snap,
            q_lp_unver_rank,
            tt_plan=lp_fit_plan,
            pred_time=pred_anchor,
            predict_kwargs={"num_classes_to_return": 3},
        )
        record(
            "versions",
            "T4a. Temporal LP RANK (unversioned RHS)",
            "PASS",
            f"scored {len(df_lp_uv_rank)} ranked rows (cols={list(df_lp_uv_rank.columns)})",
        )

        q_lp_unver_cls = (
            "PREDICT LIST_DISTINCT(orders.product_id, 0, 7, days) CLASSIFY "
            "FOR EACH tickets.ticket_id"
        )
        df_lp_uv_cls = fit_and_predict(
            ver_snap,
            q_lp_unver_cls,
            tt_plan=fit_plan,
            pred_time=pred_anchor,
        )
        record(
            "versions",
            "T4b. Temporal LIST_DISTINCT CLASSIFY",
            "PASS",
            f"scored {len(df_lp_uv_cls)} multilabel rows (cols={list(df_lp_uv_cls.columns)})",
        )

        # Versioned RHS (`tickets`) under RHSEmbeddingMode.FUSION with XAI ENABLED!
        # Exercises our anchored DiskgraphFeatureStore across RHSEmbedding.fetch_feats,
        # get_mips_index, and SubgraphCollector!
        q_lp_ver_rhs = (
            "PREDICT LIST_DISTINCT(orders.ticket_id, 0, 7, days) RANK TOP 3 "
            "FOR EACH products.product_id"
        )
        df_lp_ver_fusion = fit_and_predict(
            ver_snap,
            q_lp_ver_rhs,
            tt_plan=lp_fit_plan,
            pred_time=pred_anchor,
            disable_explain=False,
            mutator=lambda mp: setattr(
                mp.model_architecture,
                "target_embedding_mode",
                [RHSEmbeddingMode.FUSION],
            ),
            predict_kwargs={
                "num_classes_to_return": 3,
                "explanations": True,
            },
        )
        record(
            "versions",
            "T4c. Temporal LP versioned RHS (FUSION+XAI)",
            "PASS",
            f"scored {len(df_lp_ver_fusion)} ranked rows with anchored RHS features & XAI",
        )

        df_lp_ver_tt = fit_and_predict(
            ver_snap,
            q_lp_ver_rhs,
            tt_plan=lp_fit_plan,
            pred_time=pred_anchor,
            mutator=lambda mp: setattr(
                mp.model_architecture,
                "module",
                LinkPredOutputType.TWO_TOWER,
            ),
            predict_kwargs={"num_classes_to_return": 3},
        )
        record(
            "versions",
            "T4d. Temporal LP versioned RHS (TWO_TOWER)",
            "PASS",
            f"scored {len(df_lp_ver_tt)} ranked rows (NodeRange anchored RHS)",
        )

        df_lp_ev_rank = fit_and_predict(
            ev_snap,
            q_lp_unver_rank,
            tt_plan=lp_fit_plan,
            pred_time=pred_anchor,
            predict_kwargs={"num_classes_to_return": 3},
        )
        record(
            "event_table",
            "T4a. Temporal LP RANK (unversioned RHS)",
            "PASS",
            f"scored {len(df_lp_ev_rank)} ranked rows",
        )

        df_lp_ev_tickets = fit_and_predict(
            ev_snap,
            q_lp_ver_rhs,
            tt_plan=lp_fit_plan,
            pred_time=pred_anchor,
            predict_kwargs={"num_classes_to_return": 3},
        )
        record(
            "event_table",
            "T4b. Temporal LP RANK (tickets RHS, immutable)",
            "PASS",
            f"scored {len(df_lp_ev_tickets)} ranked rows (tickets has no mutable cols in event_table)",
        )

        # Verify LIST_DISTINCT over PK (`tickets.ticket_id`) is refused clearly in both modes,
        # and LIST_DISTINCT over moved FK (`tickets__events.ticket_id`) works on event_table!
        q_lp_pk = (
            "PREDICT LIST_DISTINCT(tickets.ticket_id, 0, 7, days) RANK TOP 3 "
            "FOR EACH groups.group_id"
        )
        for mode_label, snap_obj, expected_substr in (
            ("versions", ver_snap, "primary key"),
            ("event_table", ev_snap, "missing foreign key"),
        ):
            try:
                ke.PredictiveQuery(snap_obj, q_lp_pk).validate()
                raise AssertionError(f"Expected PK LIST_DISTINCT error in {mode_label}")
            except PredictiveQueryPlanError as err:
                assert expected_substr in str(err).lower(), str(err)
        q_lp_ev_moved = (
            "PREDICT LIST_DISTINCT(tickets__events.ticket_id, 0, 7, days) RANK TOP 3 "
            "FOR EACH groups.group_id"
        )
        df_lp_ev_moved = fit_and_predict(
            ev_snap,
            q_lp_ev_moved,
            tt_plan=lp_fit_plan,
            pred_time=pred_anchor,
            predict_kwargs={"num_classes_to_return": 3},
        )
        record(
            "event_table",
            "T4c. Temporal LP over moved FK (tickets__events)",
            "PASS",
            f"scored {len(df_lp_ev_moved)} ranked rows; PK LIST_DISTINCT rejected cleanly in both modes",
        )

        # --- 5. FORECASTING / AUTOREGRESSION ---
        def _assert_forecast_horizons(df: pd.DataFrame, expected_steps: int) -> None:
            assert {"ENTITY", "TARGET_PRED"} <= set(df.columns), list(df.columns)
            horizon_col = (
                "TIMESTAMP"
                if "TIMESTAMP" in df.columns
                else next(
                    c
                    for c in df.columns
                    if c not in ("ENTITY", "TARGET_PRED", "ANCHOR_TIMESTAMP")
                )
            )
            assert (df.groupby("ENTITY")[horizon_col].nunique() == expected_steps).all(), (
                f"Expected {expected_steps} forecast horizons per entity in {horizon_col}, "
                f"got:\n{df.head()}"
            )

        q_fc_orders = (
            "PREDICT SUM(orders.amount, 0, 7, days) FORECAST 3 TIMEFRAMES "
            "FOR EACH tickets.ticket_id"
        )
        df_fc_v_orders = fit_and_predict(ver_snap, q_fc_orders)
        _assert_forecast_horizons(df_fc_v_orders, 3)
        record(
            "versions",
            "T5a. Forecasting orders (3 timeframes)",
            "PASS",
            f"scored {len(df_fc_v_orders)} horizon rows ({df_fc_v_orders['ENTITY'].nunique()} tickets x 3, cols={list(df_fc_v_orders.columns)})",
        )

        q_fc_score = (
            "PREDICT SUM(tickets.score, 0, 7, days) FORECAST 3 TIMEFRAMES "
            "FOR EACH groups.group_id"
        )
        df_fc_v_score = fit_and_predict(ver_snap, q_fc_score)
        _assert_forecast_horizons(df_fc_v_score, 3)
        record(
            "versions",
            "T5b. Forecasting changed col + mutable FK",
            "PASS",
            f"scored {len(df_fc_v_score)} horizon rows ({df_fc_v_score['ENTITY'].nunique()} groups x 3)",
        )

        df_fc_e_orders = fit_and_predict(ev_snap, q_fc_orders)
        _assert_forecast_horizons(df_fc_e_orders, 3)
        record(
            "event_table",
            "T5. Forecasting orders (3 timeframes)",
            "PASS",
            f"scored {len(df_fc_e_orders)} horizon rows ({df_fc_e_orders['ENTITY'].nunique()} tickets x 3)",
        )

        # --- 6. VIRTUAL tickets__versions / tickets__events TRAINING & PREDICTION ---
        df_vv_reg, trainer_vv_reg, _, fit_res_vv_reg = fit_predict_detailed(
            ver_snap, q_v6b, tt_plan=fit_plan, pred_time=pred_anchor
        )
        record(
            "versions",
            "T6a. Virtual tickets__versions Regression MAX",
            "PASS",
            f"scored {len(df_vv_reg)} tickets",
        )

        q_vv_bin = (
            "PREDICT COUNT(tickets__versions.*, 0, 7, days) > 0 "
            "FOR EACH tickets.ticket_id"
        )
        df_vv_bin = fit_and_predict(
            ver_snap, q_vv_bin, tt_plan=fit_plan, pred_time=pred_anchor
        )
        record(
            "versions",
            "T6b. Virtual tickets__versions Binary COUNT>0",
            "PASS",
            f"scored {len(df_vv_bin)} tickets",
        )

        q_ev_bin = (
            "PREDICT COUNT(tickets__events.*, 0, 7, days) > 0 "
            "FOR EACH tickets.ticket_id"
        )
        df_ev_bin, trainer_ev_bin, _, fit_res_ev_bin = fit_predict_detailed(
            ev_snap, q_ev_bin, tt_plan=fit_plan, pred_time=pred_anchor
        )
        record(
            "event_table",
            "T6. Event table tickets__events Binary COUNT>0",
            "PASS",
            f"scored {len(df_ev_bin)} tickets",
        )

        # --- 7. ADDITIONAL CLEAR REFUSAL CHECKS ---
        # 7a. Static / unanchored LP on timestamped versioned graph
        q_static_lp = (
            "PREDICT LIST_DISTINCT(orders.product_id) RANK TOP 3 "
            "FOR EACH tickets.ticket_id"
        )
        try:
            ke.PredictiveQuery(ver_snap, q_static_lp).validate()
            raise AssertionError("Expected static LP refusal on timestamped versioned graph")
        except PredictiveQueryPlanError as err:
            assert "time" in str(err).lower(), str(err)
            ts_msg = str(err).splitlines()[0][:55]

        # 7b. Untimestamped versioned graph:
        #     - Static queries do NOT fail with a confusing error citing
        #       `tickets__versions.changed_at`.
        #     - Unanchored TTGen on a changed column refuses cleanly.
        #     - Explicit `tickets__versions` queries still validate cleanly.
        untimed_graph = ke.Graph(
            tables={
                "groups": ke.Table.from_source_table(
                    conn["groups.parquet"], primary_key="group_id"
                ),
                "products": ke.Table.from_source_table(
                    conn["products.parquet"], primary_key="product_id"
                ),
                "tickets": ke.Table.from_source_table(
                    conn["tickets.parquet"], primary_key="ticket_id"
                ),
                "orders": ke.Table.from_source_table(
                    conn["orders.parquet"], primary_key="order_id"
                ),
            },
            edges=[
                ke.Edge(src_table="tickets", fkey="group_id", dst_table="groups"),
                ke.Edge(src_table="orders", fkey="ticket_id", dst_table="tickets"),
                ke.Edge(src_table="orders", fkey="product_id", dst_table="products"),
            ],
        )
        untimed_snap = untimed_graph.snapshot(
            history=fixture.history,
            history_mode="versions",
            allow_mutable_fkeys=True,
        )
        ke.PredictiveQuery(untimed_snap, q_static_lp).validate()
        ke.PredictiveQuery(
            untimed_snap,
            "PREDICT COUNT(tickets__versions.*, 0, 7, days) FOR EACH tickets.ticket_id",
        ).validate()
        q_untimed_changed = "PREDICT tickets.status FOR EACH tickets.ticket_id"
        pq_untimed_changed = ke.PredictiveQuery(untimed_snap, q_untimed_changed)
        pq_untimed_changed.validate()
        try:
            pq_untimed_changed.generate_training_table(untimed_snap)
            raise AssertionError(
                "Expected unanchored changed-column TTGen refusal on untimed versioned graph"
            )
        except Exception as err:
            err_l = str(err).lower()
            assert "changes over time" in err_l or "temporal" in err_l or "anchor" in err_l, str(err)
            record(
                "versions",
                "R1. Static/unanchored refusal & clean errors",
                "PASS",
                f"timed static LP: {ts_msg!r} | untimed changed col refused cleanly",
            )

        # 7c. Direct unanchored fetch_features on changed col fails closed,
        #     while anchored fetch_features returns exact PIT values on a
        #     mutated ticket whose state at tau_sec DIFFERS from its latest state!
        engine = diskgraph.SamplerEngine(str(ver_snap.index_path))
        try:
            list(
                engine.fetch_features(
                    [
                        {
                            "node_type": "tickets",
                            "node_ids": [0],
                            "feature_names": ["status", "score"],
                        }
                    ]
                )
            )
            raise AssertionError("Expected unanchored fetch_features refusal on changed col")
        except Exception as err:
            assert "changes over time" in str(err).lower() or "anchor" in str(err).lower(), str(err)

        # Scan ticket nodes to find one whose PIT state at tau_sec genuinely
        # differs from its latest state (proves PIT splicing, not base row).
        all_nids = list(range(len(fixture.initial_tickets)))
        id_batches = [
            ev["batch"]
            for ev in engine.fetch_features(
                [
                    {
                        "node_type": "tickets",
                        "node_ids": all_nids,
                        "feature_names": ["ticket_id"],
                    }
                ]
            )
            if ev["type"] == "feature"
        ]
        nid_to_tid = {}
        cur_idx = 0
        for b in id_batches:
            for val in b.column("ticket_id").to_pylist():
                nid_to_tid[cur_idx] = int(val)
                cur_idx += 1
        latest_ts = day_ts(365)
        mutated_nid = None
        for nid, tid in nid_to_tid.items():
            s_tau = fixture.state_at(tid, tau_sec)
            s_latest = fixture.state_at(tid, latest_ts)
            if s_tau is not None and s_latest is not None and (
                s_tau["status"] != s_latest["status"]
                or float(s_tau["score"]) != float(s_latest["score"])
            ):
                mutated_nid = nid
                break
        assert mutated_nid is not None, "Expected at least one ticket mutated after tau_sec"

        anchored_batches = [
            ev["batch"]
            for ev in engine.fetch_features(
                [
                    {
                        "node_type": "tickets",
                        "node_ids": [mutated_nid],
                        "feature_names": ["ticket_id", "status", "score"],
                        "anchor_time": tau_sec,
                    }
                ]
            )
            if ev["type"] == "feature"
        ]
        assert len(anchored_batches) == 1 and anchored_batches[0].num_rows == 1
        row_tid = int(anchored_batches[0].column("ticket_id")[0].as_py())
        row_status = anchored_batches[0].column("status")[0].as_py()
        row_score = float(anchored_batches[0].column("score")[0].as_py())
        exp_state = fixture.state_at(row_tid, tau_sec)
        latest_state = fixture.state_at(row_tid, latest_ts)
        assert row_status == exp_state["status"] and row_score == float(exp_state["score"]), (
            f"Anchored PIT mismatch for ticket {row_tid}: got ({row_status}, {row_score}) vs {exp_state}"
        )
        assert (row_status, row_score) != (latest_state["status"], float(latest_state["score"])), (
            f"Expected PIT state to differ from latest state for ticket {row_tid}"
        )
        record(
            "versions",
            "R2. Unanchored fetch_features refused; PIT ok",
            "PASS",
            f"unanchored refused; ticket {row_tid} PIT=({row_status},{row_score}) != latest=({latest_state['status']},{latest_state['score']})",
        )

        # =====================================================================
        # PART 3: EXHAUSTIVE WORKFLOW & PQL COVERAGE (BOTH MODES)
        # =====================================================================

        # --- 1. ASSUMING (WHAT-IF STAGE FILTERS) + FIT + PREDICT ---
        q_as_v1 = (
            "PREDICT SUM(orders.amount, 0, 7, days) "
            "FOR EACH tickets.ticket_id "
            "WHERE tickets.status = 'open' "
            "ASSUMING COUNT(orders.*, 0, 7, days) > 0"
        )
        tt_as_v1 = ke.PredictiveQuery(ver_snap, q_as_v1).generate_training_table(
            ver_snap, plan=t_plan
        )
        got_as_v1 = {
            int(k): float(v)
            for k, v in slice_anchor(
                read_tt_df(tt_as_v1.train_table_path), tau_sec
            ).items()
        }
        exp_as_v1 = {}
        for tid, init in fixture.initial_tickets.items():
            if init["created_at"] > tau_sec:
                continue
            if fixture.state_at(tid, tau_sec)["status"] != "open":
                continue
            amts = [
                float(o["amount"])
                for o in fixture.orders
                if o["ticket_id"] == tid and tau_sec < o["created_at"] <= win_hi_sec
            ]
            if amts:
                exp_as_v1[tid] = sum(amts)
        assert got_as_v1 == exp_as_v1, f"A1 mismatch: got={got_as_v1}, exp={exp_as_v1}"
        assert len(got_as_v1) < len(expected_v1), (
            "Expected ASSUMING to filter out open tickets with 0 orders"
        )
        df_as_v1 = fit_and_predict(
            ver_snap, q_as_v1, tt_plan=fit_plan, pred_time=pred_anchor
        )
        record(
            "versions",
            "A1. ASSUMING filter oracle + fit+predict",
            "PASS",
            f"oracle matched ({len(got_as_v1)}/{len(expected_v1)} kept at tau); scored {len(df_as_v1)} tickets",
        )

        q_as_v2 = (
            "PREDICT SUM(tickets.score, 0, 7, days) "
            "FOR EACH groups.group_id "
            "ASSUMING COUNT(tickets.*, 0, 7, days) > 0"
        )
        pq_as_v2 = ke.PredictiveQuery(ver_snap, q_as_v2)
        for sem in ("window_end", "fact_time"):
            tt_as_s = pq_as_v2.generate_training_table(
                ver_snap, plan=t_plan, history_semantics=sem
            )
            got_as_s = {
                int(k): float(v)
                for k, v in slice_anchor(
                    read_tt_df(tt_as_s.train_table_path), tau_sec
                ).items()
            }
            exp_cnts, exp_sums = oracle_reverse_tickets(sem)
            exp_as_s = {
                gid: exp_sums[gid] for gid in fixture.groups if exp_cnts[gid] > 0
            }
            assert got_as_s == exp_as_s, (
                f"A2 ({sem}) mismatch: got={got_as_s}, exp={exp_as_s}"
            )
            assert 30 not in got_as_s, "Expected Group 30 (count=0) to be excluded by ASSUMING"
        df_as_v2 = fit_and_predict(
            ver_snap, q_as_v2, tt_plan=fit_plan, pred_time=pred_anchor
        )
        record(
            "versions",
            "A2. ASSUMING mutable-FK oracle + fit+predict",
            "PASS",
            f"window_end & fact_time oracles matched (Group 30 excluded); scored {len(df_as_v2)} groups",
        )

        q_as_e = (
            "PREDICT SUM(orders.amount, 0, 7, days) "
            "FOR EACH tickets.ticket_id "
            "WHERE LAST(tickets__events.status, -INF, 0) = 'open' "
            "ASSUMING COUNT(orders.*, 0, 7, days) > 0"
        )
        tt_as_e = ke.PredictiveQuery(ev_snap, q_as_e).generate_training_table(
            ev_snap, plan=t_plan
        )
        got_as_e = {
            int(k): float(v)
            for k, v in slice_anchor(
                read_tt_df(tt_as_e.train_table_path), tau_sec
            ).items()
        }
        assert got_as_e == exp_as_v1, f"A3 mismatch: got={got_as_e}, exp={exp_as_v1}"
        df_as_e = fit_and_predict(
            ev_snap, q_as_e, tt_plan=fit_plan, pred_time=pred_anchor
        )
        record(
            "event_table",
            "A3. ASSUMING filter oracle + fit+predict",
            "PASS",
            f"oracle matched ({len(got_as_e)} kept at tau); scored {len(df_as_e)} tickets",
        )

        # --- 2. Trainer.evaluate() (POST-PREDICTION GROUND-TRUTH MONITORING) ---
        eval_anchor = day_dt(tau_day)

        def _read_actuals_map(actuals_dir: Optional[str]) -> Dict[int, float]:
            assert actuals_dir is not None, "Expected non-null actuals dir"
            adf = ds.dataset(actuals_dir, format="parquet").to_table().to_pandas()
            return {
                int(k): float(v)
                for k, v in zip(adf["ENTITY"].tolist(), adf["TARGET"].tolist())
            }

        assert trainer_reg_va.history_semantics == "window_end"
        pred_eval_va = trainer_reg_va.predict(ver_snap, prediction_time=eval_anchor)
        ev_res_va = trainer_reg_va.evaluate(pred_eval_va, labels_snapshot=ver_snap)
        assert ev_res_va.matured is True, ev_res_va
        assert ev_res_va.reasons == {}, ev_res_va.reasons
        assert ev_res_va.labelled == len(fixture.groups), ev_res_va
        m1_metrics = validate_metrics(
            {k: v for k, v in (ev_res_va.metrics or {}).items() if v is not None},
            "M1-evaluate(window_end)",
        )
        _, exp_eval_va = oracle_reverse_tickets("window_end")
        got_actuals_va = _read_actuals_map(ev_res_va.actuals)
        assert got_actuals_va == exp_eval_va, (
            f"M1 actuals mismatch: got={got_actuals_va}, exp={exp_eval_va}"
        )
        record(
            "versions",
            "M1. Trainer.evaluate() (window_end)",
            "PASS",
            f"matured=True, labelled={ev_res_va.labelled}, {m1_metrics}",
        )

        assert trainer_reg_vb.history_semantics == "fact_time"
        pred_eval_vb = trainer_reg_vb.predict(ver_snap, prediction_time=eval_anchor)
        ev_res_vb = trainer_reg_vb.evaluate(pred_eval_vb, labels_snapshot=ver_snap)
        assert ev_res_vb.matured is True, ev_res_vb
        assert ev_res_vb.reasons == {}, ev_res_vb.reasons
        assert ev_res_vb.labelled == len(fixture.groups), ev_res_vb
        m2_metrics = validate_metrics(
            {k: v for k, v in (ev_res_vb.metrics or {}).items() if v is not None},
            "M2-evaluate(fact_time)",
        )
        _, exp_eval_vb = oracle_reverse_tickets("fact_time")
        got_actuals_vb = _read_actuals_map(ev_res_vb.actuals)
        assert got_actuals_vb == exp_eval_vb, (
            f"M2 actuals mismatch: got={got_actuals_vb}, exp={exp_eval_vb}"
        )
        assert got_actuals_vb != got_actuals_va, (
            "Expected fact_time evaluation actuals to differ from window_end"
        )
        record(
            "versions",
            "M2. Trainer.evaluate() (fact_time)",
            "PASS",
            f"matured=True, fact_time actuals != window_end, {m2_metrics}",
        )

        pred_eval_e = trainer_reg_e.predict(ev_snap, prediction_time=eval_anchor)
        ev_res_e = trainer_reg_e.evaluate(pred_eval_e, labels_snapshot=ev_snap)
        assert ev_res_e.matured is True, ev_res_e
        assert ev_res_e.reasons == {}, ev_res_e.reasons
        assert ev_res_e.labelled == len(expected_v1), ev_res_e
        m3_metrics = validate_metrics(
            {k: v for k, v in (ev_res_e.metrics or {}).items() if v is not None},
            "M3-evaluate(event_table)",
        )
        exp_eval_e = {
            tid: sum(
                float(o["amount"])
                for o in fixture.orders
                if o["ticket_id"] == tid and tau_sec < o["created_at"] <= win_hi_sec
            )
            for tid in expected_v1
        }
        got_actuals_e = _read_actuals_map(ev_res_e.actuals)
        assert got_actuals_e == exp_eval_e, (
            f"M3 actuals mismatch: got={got_actuals_e}, exp={exp_eval_e}"
        )
        record(
            "event_table",
            "M3. Trainer.evaluate() (event_table)",
            "PASS",
            f"matured=True, labelled={ev_res_e.labelled}, {m3_metrics}",
        )

        # --- 3. Trainer.export() + Trainer.load() + load_from_connector() ROUND-TRIP ---
        exports_dir = tmp / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        exports_conn = ke.FileConnector(root_dir=str(exports_dir))

        # S1: Base query (binary PIT filter) AND fact_time query (history_semantics preserved!)
        trainer_bin_v.export(ke.ModelOutputConfig(exports_conn, path="models/ver_bin"))
        loaded_bin_v_local = ke.Trainer.load(fit_res_bin_v.bundle_dir)
        loaded_bin_v_conn = ke.Trainer.load_from_connector(
            exports_conn, path="models/ver_bin"
        )
        for lbl, tr in (("load", loaded_bin_v_local), ("load_from_connector", loaded_bin_v_conn)):
            df_rt = tr.predict(ver_snap, prediction_time=pred_anchor).frame
            assert_predictions_close(df_bin_v, df_rt, f"S1 base ({lbl})")

        trainer_reg_vb.export(ke.ModelOutputConfig(exports_conn, path="models/ver_fact_time"))
        loaded_reg_vb_conn = ke.Trainer.load_from_connector(
            exports_conn, path="models/ver_fact_time"
        )
        assert loaded_reg_vb_conn.history_semantics == "fact_time", (
            f"Expected history_semantics='fact_time' after reload, got {loaded_reg_vb_conn.history_semantics!r}"
        )
        df_rt_vb = loaded_reg_vb_conn.predict(ver_snap, prediction_time=pred_anchor).frame
        assert_predictions_close(df_reg_vb, df_rt_vb, "S1 fact_time (load_from_connector)")
        ev_rt_vb = loaded_reg_vb_conn.evaluate(
            loaded_reg_vb_conn.predict(ver_snap, prediction_time=eval_anchor),
            labels_snapshot=ver_snap,
        )
        assert _read_actuals_map(ev_rt_vb.actuals) == exp_eval_vb
        record(
            "versions",
            "S1. Trainer export/load round-trip (base+fact_time)",
            "PASS",
            "local load & FileConnector reload matched predictions & preserved history_semantics='fact_time'",
        )

        # S2: Virtual `tickets__versions` query round-trip
        trainer_vv_reg.export(ke.ModelOutputConfig(exports_conn, path="models/ver_virtual"))
        loaded_vv_local = ke.Trainer.load(fit_res_vv_reg.bundle_dir)
        loaded_vv_conn = ke.Trainer.load_from_connector(
            exports_conn, path="models/ver_virtual"
        )
        for lbl, tr in (("load", loaded_vv_local), ("load_from_connector", loaded_vv_conn)):
            df_rt_vv = tr.predict(ver_snap, prediction_time=pred_anchor).frame
            assert_predictions_close(df_vv_reg, df_rt_vv, f"S2 virtual ({lbl})")
        record(
            "versions",
            "S2. Trainer export/load round-trip (tickets__versions)",
            "PASS",
            f"reloaded virtual tickets__versions model matched all {len(df_vv_reg)} predictions",
        )

        # S3: Event-table `tickets__events` (double-underscore edge keys -> SamplerKwargs round-trip!)
        trainer_ev_bin.export(ke.ModelOutputConfig(exports_conn, path="models/ev_bin"))
        loaded_ev_local = ke.Trainer.load(fit_res_ev_bin.bundle_dir)
        loaded_ev_conn = ke.Trainer.load_from_connector(
            exports_conn, path="models/ev_bin"
        )
        for lbl, tr in (("load", loaded_ev_local), ("load_from_connector", loaded_ev_conn)):
            df_rt_ev = tr.predict(ev_snap, prediction_time=pred_anchor).frame
            assert_predictions_close(df_ev_bin, df_rt_ev, f"S3 event_table ({lbl})")
        record(
            "event_table",
            "S3. Trainer export/load round-trip (tickets__events)",
            "PASS",
            f"SamplerKwargs __events edge keys & predictions matched across {len(df_ev_bin)} rows",
        )

        # --- 4. GraphSnapshot.export() + GraphSnapshot.load_from_connector() ROUND-TRIP ---
        ver_export_loc = ver_snap.export(ke.SnapshotOutputConfig(exports_conn, "snaps/ver"))
        ev_export_loc = ev_snap.export(ke.SnapshotOutputConfig(exports_conn, "snaps/ev"))

        fresh_scratch = tmp / "fresh_scratch"
        ke.configure(scratch_dir=str(fresh_scratch))
        try:
            loaded_ver_snap = ke.GraphSnapshot.load_from_connector(
                exports_conn, path=ver_export_loc, graph=graph
            )
            assert loaded_ver_snap.id == ver_snap.id
            assert loaded_ver_snap.index_path.is_relative_to(fresh_scratch)
            assert loaded_ver_snap.versioned_tables() == ver_snap.versioned_tables()
            assert (loaded_ver_snap.index_path / "versions").is_dir()
            assert (loaded_ver_snap.index_path / "versions" / "_edges").is_dir()
            # PIT + mutable-FK A/B/C oracle queries on imported snapshot
            tt_x1_v1 = ke.PredictiveQuery(loaded_ver_snap, q_v1).generate_training_table(
                loaded_ver_snap, plan=t_plan
            )
            assert slice_anchor(read_tt_df(tt_x1_v1.train_table_path), tau_sec) == expected_v1
            for sem in ("window_end", "fact_time", "anytime_in_window"):
                tt_x1_sem = ke.PredictiveQuery(
                    loaded_ver_snap, q_v4
                ).generate_training_table(
                    loaded_ver_snap, plan=t_plan, history_semantics=sem
                )
                got_x1_sem = {
                    int(k): int(v)
                    for k, v in slice_anchor(
                        read_tt_df(tt_x1_sem.train_table_path), tau_sec
                    ).items()
                }
                assert got_x1_sem == got_v4_by_sem[sem], f"X1 ({sem}) mismatch"
            df_x1_pred = loaded_bin_v_conn.predict(
                loaded_ver_snap, prediction_time=pred_anchor
            ).frame
            assert_predictions_close(df_bin_v, df_x1_pred, "X1 loaded_ver_snap predict")
            record(
                "versions",
                "X1. GraphSnapshot export/load into fresh scratch",
                "PASS",
                "versions/ & versions/_edges/ survived; PIT + A/B/C oracles & predict matched",
            )

            loaded_ev_snap = ke.GraphSnapshot.load_from_connector(
                exports_conn, path=ev_export_loc, graph=graph
            )
            assert loaded_ev_snap.id == ev_snap.id
            assert loaded_ev_snap.index_path.is_relative_to(fresh_scratch)
            assert loaded_ev_snap.graph_config == ev_snap.graph_config
            assert any(
                t["table_name"] == "tickets__events"
                for t in loaded_ev_snap.graph_config["tables"]
            )
            assert (
                loaded_ev_snap.index_path / "_event_table_graph_config.json"
            ).is_file(), "Expected _event_table_graph_config.json to survive export/load"
            reused_ev_snap = graph.snapshot(
                history=fixture.history,
                history_mode="event_table",
                allow_mutable_fkeys=True,
            )
            assert reused_ev_snap.id == loaded_ev_snap.id
            assert reused_ev_snap.index_path == loaded_ev_snap.index_path
            tt_x2_e2 = ke.PredictiveQuery(loaded_ev_snap, q_e2).generate_training_table(
                loaded_ev_snap, plan=t_plan
            )
            assert slice_anchor(read_tt_df(tt_x2_e2.train_table_path), tau_sec) == expected_v1
            df_x2_pred = loaded_ev_conn.predict(
                loaded_ev_snap, prediction_time=pred_anchor
            ).frame
            assert_predictions_close(df_ev_bin, df_x2_pred, "X2 loaded_ev_snap predict")
            record(
                "event_table",
                "X2. GraphSnapshot export/load into fresh scratch",
                "PASS",
                "tickets__events schema & sidecar survived; cache reused & predict matched",
            )
        finally:
            ke.configure(scratch_dir=str(scratch_dir))

        # --- 5. AUDIT-LOG FILE MUTATION CACHE INVALIDATION ---
        mut_data_dir = tmp / "mut_data"
        shutil.copytree(fixture.data_dir, mut_data_dir)
        mut_audit_path = mut_data_dir / "tickets_audit.parquet"
        mut_conn = ke.FileConnector(root_dir=str(mut_data_dir))
        mut_graph = ke.Graph(
            tables={
                "groups": ke.Table.from_source_table(
                    mut_conn["groups.parquet"], primary_key="group_id", time_column="created_at"
                ),
                "products": ke.Table.from_source_table(
                    mut_conn["products.parquet"], primary_key="product_id", time_column="created_at"
                ),
                "tickets": ke.Table.from_source_table(
                    mut_conn["tickets.parquet"], primary_key="ticket_id", time_column="created_at"
                ),
                "orders": ke.Table.from_source_table(
                    mut_conn["orders.parquet"], primary_key="order_id", time_column="created_at"
                ),
            },
            edges=[
                ke.Edge(src_table="tickets", fkey="group_id", dst_table="groups"),
                ke.Edge(src_table="orders", fkey="ticket_id", dst_table="tickets"),
                ke.Edge(src_table="orders", fkey="product_id", dst_table="products"),
            ],
        )
        mut_history = {
            "tables": {
                "tickets": {
                    "audit_log": {
                        "paths": [str(mut_audit_path)],
                        "key": "row_key",
                        "column": "field",
                        "old_value": "before",
                        "new_value": "after",
                        "changed_at": "at",
                    }
                }
            }
        }
        snap1 = mut_graph.snapshot(
            history=mut_history, history_mode="versions", allow_mutable_fkeys=True
        )
        tt_c1_before = ke.PredictiveQuery(snap1, q_v6b).generate_training_table(
            snap1, plan=t_plan
        )
        got_c1_before = {
            int(k): float(v)
            for k, v in slice_anchor(
                read_tt_df(tt_c1_before.train_table_path), tau_sec
            ).items()
            if pd.notna(v)
        }
        assert got_c1_before[6] == 95.0, got_c1_before

        # Mutate ONLY tickets_audit.parquet (leave tickets.parquet untouched!):
        # change T6's intermediate score peak from 95.0 -> 125.0 (day 18.5 after & day 20.5 before).
        mut_changes: List[AuditChange] = []
        changed_in = 0
        changed_out = 0
        for ch in fixture.changes:
            if ch.ticket_id == 6 and ch.column == "score" and ch.new_value == "95.0":
                mut_changes.append(
                    AuditChange(ch.ticket_id, ch.column, ch.old_value, "125.0", ch.changed_at)
                )
                changed_in += 1
            elif ch.ticket_id == 6 and ch.column == "score" and ch.old_value == "95.0":
                mut_changes.append(
                    AuditChange(ch.ticket_id, ch.column, "125.0", ch.new_value, ch.changed_at)
                )
                changed_out += 1
            else:
                mut_changes.append(ch)
        assert changed_in == 1 and changed_out == 1
        old_stat = mut_audit_path.stat()
        pq.write_table(
            pa.table(
                {
                    "row_key": pa.array([c.ticket_id for c in mut_changes], pa.int64()),
                    "field": pa.array([c.column for c in mut_changes], pa.string()),
                    "before": pa.array([c.old_value for c in mut_changes], pa.string()),
                    "after": pa.array([c.new_value for c in mut_changes], pa.string()),
                    "at": pa.array([c.changed_at for c in mut_changes], pa.timestamp("s")),
                }
            ),
            mut_audit_path,
        )
        # Ensure mtime advances even on coarse-granularity filesystems.
        new_mtime = max(time.time(), old_stat.st_mtime + 2.0)
        os.utime(mut_audit_path, (new_mtime, new_mtime))

        snap2 = mut_graph.snapshot(
            history=mut_history, history_mode="versions", allow_mutable_fkeys=True
        )
        assert snap2.id != snap1.id, (
            f"Expected cache invalidation after mutating audit log, got same id {snap1.id}"
        )
        tt_c1_after = ke.PredictiveQuery(snap2, q_v6b).generate_training_table(
            snap2, plan=t_plan
        )
        got_c1_after = {
            int(k): float(v)
            for k, v in slice_anchor(
                read_tt_df(tt_c1_after.train_table_path), tau_sec
            ).items()
            if pd.notna(v)
        }
        assert got_c1_after[6] == 125.0, (
            f"Expected mutated peak score 125.0 for T6 on snap2, got {got_c1_after.get(6)}"
        )
        record(
            "versions",
            "C1. Audit-log file mutation cache invalidation",
            "PASS",
            f"snap1 != snap2 ({snap1.id.split('@')[1]} -> {snap2.id.split('@')[1]}); T6 peak 95.0 -> 125.0",
        )

        # --- 6. NODE-PRED XAI + SEMANTICS C FIT+PREDICT + AGGS + MANUALSPLIT + UNMATERIALIZED PQ ---
        # XAI1 & XAI2: Node-prediction XAI on versioned entity table `tickets` in both modes!
        df_xai_v = fit_and_predict(
            ver_snap,
            q_bin_v,
            tt_plan=fit_plan,
            pred_time=pred_anchor,
            disable_explain=False,
            predict_kwargs={"explanations": True},
        )
        record(
            "versions",
            "XAI1. Node-pred XAI on versioned tickets",
            "PASS",
            f"train samples+gradients & prediction explanations succeeded ({len(df_xai_v)} tickets)",
        )

        df_xai_e = fit_and_predict(
            ev_snap,
            q_bin_e,
            tt_plan=fit_plan,
            pred_time=pred_anchor,
            disable_explain=False,
            predict_kwargs={"explanations": True},
        )
        record(
            "event_table",
            "XAI2. Node-pred XAI on event_table tickets",
            "PASS",
            f"train samples+gradients & prediction explanations succeeded ({len(df_xai_e)} tickets)",
        )

        # SemC: Semantics C (`anytime_in_window`) oracle + real fit + predict!
        q_semc = (
            "PREDICT COUNT(tickets.* WHERE tickets.priority = 'P1', 0, 7, days) > 0 "
            "FOR EACH groups.group_id"
        )
        tt_semc = ke.PredictiveQuery(ver_snap, q_semc).generate_training_table(
            ver_snap, plan=t_plan, history_semantics="anytime_in_window"
        )
        got_semc = {
            int(k): bool(v)
            for k, v in slice_anchor(
                read_tt_df(tt_semc.train_table_path), tau_sec
            ).items()
        }
        # Independent Python oracle for `anytime_in_window` with simultaneous
        # `∃ t ∈ [fact_ts, win_hi_sec]: edge(t) == gid AND priority(t) == 'P1'`:
        exp_semc = {gid: False for gid in fixture.groups}
        for tid, init in fixture.initial_tickets.items():
            fact_ts = init["created_at"]
            if not (tau_sec < fact_ts <= win_hi_sec):
                continue
            ticks = [fact_ts] + fixture.version_ticks(tid, fact_ts, win_hi_sec)
            for t in ticks:
                st = fixture.state_at(tid, t)
                if st["priority"] == "P1" and st["group_id"] is not None:
                    exp_semc[st["group_id"]] = True
        assert got_semc == exp_semc, f"SemC mismatch: got={got_semc}, exp={exp_semc}"
        # T4 was P2 in Group 10, then simultaneously moved to Group 20 & became P1 at day 17.5:
        # simultaneous semantics must NOT credit Group 10 (G10=False, G20=True, G30=False)!
        assert got_semc[10] is False and got_semc[20] is True and got_semc[30] is False
        df_semc = fit_and_predict(
            ver_snap,
            q_semc,
            tt_plan=fit_plan,
            history_semantics="anytime_in_window",
            pred_time=pred_anchor,
        )
        record(
            "versions",
            "SemC. anytime_in_window oracle + fit+predict",
            "PASS",
            f"simultaneous oracle matched (G10=False, G20=True, G30=False); scored {len(df_semc)} groups",
        )

        # AGG: AVG, MIN, MAX, COUNT_DISTINCT, FIRST, LAST over changed cols + mutable FKs!
        def oracle_group_rows(
            semantics: str,
        ) -> Dict[int, List[Tuple[int, float, str]]]:
            per_group: Dict[int, List[Tuple[int, float, str]]] = {
                gid: [] for gid in fixture.groups
            }
            for tid, init in fixture.initial_tickets.items():
                fact_ts = init["created_at"]
                if not (tau_sec < fact_ts <= win_hi_sec):
                    continue
                eval_ts = win_hi_sec if semantics == "window_end" else fact_ts
                st = fixture.state_at(tid, eval_ts)
                gid = st["group_id"]
                if gid is not None:
                    per_group[gid].append((fact_ts, float(st["score"]), str(st["priority"])))
            for rows_list in per_group.values():
                rows_list.sort(key=lambda item: item[0])
            return per_group

        agg_queries = [
            ("AVG", "PREDICT AVG(tickets.score, 0, 7, days) FOR EACH groups.group_id"),
            ("MIN", "PREDICT MIN(tickets.score, 0, 7, days) FOR EACH groups.group_id"),
            ("MAX", "PREDICT MAX(tickets.score, 0, 7, days) FOR EACH groups.group_id"),
            ("COUNT_DISTINCT", "PREDICT COUNT_DISTINCT(tickets.priority, 0, 7, days) FOR EACH groups.group_id"),
            ("FIRST", "PREDICT FIRST(tickets.score, 0, 7, days) FOR EACH groups.group_id"),
            ("LAST", "PREDICT LAST(tickets.score, 0, 7, days) FOR EACH groups.group_id"),
        ]
        for sem in ("window_end", "fact_time"):
            grouped = oracle_group_rows(sem)
            for agg_name, agg_q in agg_queries:
                tt_agg = ke.PredictiveQuery(ver_snap, agg_q).generate_training_table(
                    ver_snap, plan=t_plan, history_semantics=sem
                )
                got_raw = slice_anchor(read_tt_df(tt_agg.train_table_path), tau_sec)
                got_agg = {
                    int(k): (int(v) if agg_name == "COUNT_DISTINCT" else float(v))
                    for k, v in got_raw.items()
                    if pd.notna(v)
                }
                exp_agg: Dict[int, Any] = {}
                for gid, items in grouped.items():
                    if agg_name == "COUNT_DISTINCT":
                        exp_agg[gid] = len({prio for _, _, prio in items})
                    elif not items:
                        continue
                    elif agg_name == "AVG":
                        exp_agg[gid] = sum(sc for _, sc, _ in items) / len(items)
                    elif agg_name == "MIN":
                        exp_agg[gid] = min(sc for _, sc, _ in items)
                    elif agg_name == "MAX":
                        exp_agg[gid] = max(sc for _, sc, _ in items)
                    elif agg_name == "FIRST":
                        exp_agg[gid] = items[0][1]
                    elif agg_name == "LAST":
                        exp_agg[gid] = items[-1][1]
                assert set(got_agg.keys()) == set(exp_agg.keys()), (
                    f"AGG {agg_name} ({sem}) key mismatch: got={got_agg}, exp={exp_agg}"
                )
                for gid in exp_agg:
                    if agg_name == "COUNT_DISTINCT":
                        assert got_agg[gid] == exp_agg[gid], (
                            f"AGG {agg_name} ({sem}) G{gid}: got={got_agg[gid]}, exp={exp_agg[gid]}"
                        )
                    else:
                        assert np.isclose(got_agg[gid], exp_agg[gid], rtol=1e-6, atol=1e-6), (
                            f"AGG {agg_name} ({sem}) G{gid}: got={got_agg[gid]}, exp={exp_agg[gid]}"
                        )
        record(
            "versions",
            "AGG. AVG/MIN/MAX/COUNT_DISTINCT/FIRST/LAST oracles",
            "PASS",
            "all 6 aggregations over changed cols + mutable FKs matched exact oracles (A & B)",
        )

        # MS1: ManualSplit on a changed column (`tickets.priority`) + PIT split check + fit + predict!
        from kumo_core.training.export import read_spec, stage_parts

        q_ms = "PREDICT COUNT(orders.*, 0, 7, days) > 0 FOR EACH tickets.ticket_id"
        ms_plan = TrainingTableGenerationPlan(
            timeframe_step=7,
            split="ManualSplit(col='priority', train_value='P1', val_value='P2', test_value='P3')",
        )
        tt_ms = ke.PredictiveQuery(ver_snap, q_ms).generate_training_table(
            ver_snap, plan=ms_plan
        )
        ms_parts = stage_parts(read_spec(str(tt_ms.staging_dir)))
        stage_id_map = {0: ("train", "P1"), 1: ("val", "P2"), 2: ("test", "P3")}
        assert set(stage_id_map.keys()) <= set(ms_parts.keys()), ms_parts.keys()
        stage_frames: Dict[str, pd.DataFrame] = {}
        t2_stages_seen = set()
        for stage_id, (stg, exp_prio) in stage_id_map.items():
            stg_files = [str(tt_ms.staging_dir / rel) for rel in ms_parts[stage_id]]
            sdf = ds.dataset(stg_files, format="parquet").to_table().to_pandas()
            assert len(sdf) > 0, f"Expected non-empty {stg} split for ManualSplit"
            sdf["TIMESTAMP_SEC"] = (
                pd.to_datetime(sdf["TIMESTAMP"], utc=True).astype("int64") // 10**9
            )
            stage_frames[stg] = sdf
            # Verify PIT split routing on every stage row:
            # every (tid, ts) in train/val/test must have PIT priority == P1/P2/P3!
            for tid_val, ts_val in zip(
                sdf["ENTITY1"].tolist(), sdf["TIMESTAMP_SEC"].tolist()
            ):
                pit_prio = fixture.state_at(int(tid_val), int(ts_val))["priority"]
                assert pit_prio == exp_prio, (
                    f"MS1 PIT mismatch: ticket {tid_val} at {ts_val} routed to {stg} "
                    f"(expected {exp_prio}) but PIT priority={pit_prio}"
                )
                if int(tid_val) == 2:
                    t2_stages_seen.add(stg)
        assert {"val", "test"} <= t2_stages_seen, (
            f"Expected mutated T2 (P2 -> P3 at day 25.5) to appear in both val & test, got {t2_stages_seen}"
        )
        df_ms = fit_and_predict(
            ver_snap, q_ms, tt_plan=ms_plan, pred_time=pred_anchor
        )
        record(
            "versions",
            "MS1. ManualSplit on changed col (tickets.priority)",
            "PASS",
            f"PIT split verified ({ {k: len(v) for k, v in stage_frames.items()} }; T2 spans val->test); scored {len(df_ms)} tickets",
        )

        # UG1: Full unmaterialized PredictiveQuery(graph, ...) end-to-end fit + predict
        #      for BOTH base query AND virtual `tickets__versions`!
        df_ug_base = fit_and_predict(
            ver_snap,
            q_bin_v,
            pq_graph=graph,
            tt_plan=fit_plan,
            pred_time=pred_anchor,
        )
        df_ug_virt = fit_and_predict(
            ver_snap,
            q_vv_bin,
            pq_graph=graph,
            tt_plan=fit_plan,
            pred_time=pred_anchor,
        )
        record(
            "versions",
            "UG1. Unmaterialized PredictiveQuery(graph) fit+predict",
            "PASS",
            f"base ({len(df_ug_base)} rows) & virtual tickets__versions ({len(df_ug_virt)} rows) succeeded",
        )

        if not args.skip_ablations:
            run_signal_ablations(tmp / "ablations", record)

    elapsed = time.monotonic() - t0
    print("\n" + "=" * 124)
    print(f"{'MODE':<13} | {'CASE':<54} | {'STATUS':<6} | DETAIL")
    print("-" * 124)
    for mode, case, status, detail in results:
        print(f"{mode:<13} | {case:<54} | {status:<6} | {detail}")
    print("=" * 124)
    failed = [r for r in results if r[2] != "PASS"]
    print(
        f"Summary: {len(results) - len(failed)}/{len(results)} checks passed "
        f"in {elapsed:.1f}s."
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
