# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TIERS = ["bronze", "silver", "gold", "platinum"]
STATUSES = ["active", "restricted", "suspended"]
DAY = 86_400
START = 1_735_689_600


class Oracle:
    def __init__(self, base, changes):
        self.base = base
        self.changes = changes

    def state_at(self, user_id, tau):
        state = dict(self.base[user_id])
        for tick, _raw, _order, column, new in self.changes.get(user_id, []):
            if tick > tau:
                break
            state[column] = new
        return state


def _parse(column, text):
    return float(text) if column == "score" else text


def make_dataset(out_dir, n_users=20_000, n_orders=180_000, changed_share=0.4, seed=7, num_shards=4):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    user_ids = np.arange(n_users, dtype=np.int64)
    signup = START + rng.integers(0, 180 * DAY, n_users)
    tiers = rng.choice(TIERS, n_users)
    scores = np.round(rng.uniform(0, 100, n_users), 2)
    statuses = np.array(["active"] * n_users)
    pq.write_table(pa.table({
        "user_id": pa.array(user_ids),
        "signup_ts": pa.array(signup * 1_000_000, type=pa.timestamp("us")),
        "tier": pa.array(tiers),
        "score": pa.array(scores),
        "status": pa.array(statuses),
    }), out / "users.parquet")

    order_users = rng.integers(0, n_users, n_orders)
    order_time = signup[order_users] + rng.integers(DAY, 300 * DAY, n_orders)
    pq.write_table(pa.table({
        "order_id": pa.array(np.arange(n_orders, dtype=np.int64)),
        "user_id": pa.array(order_users.astype(np.int64)),
        "order_time": pa.array(order_time * 1_000_000, type=pa.timestamp("us")),
        "amount": pa.array(np.round(rng.uniform(1, 500, n_orders), 2)),
    }), out / "orders.parquet")

    base = {
        int(u): {"tier": str(tiers[u]), "score": float(scores[u]), "status": "active"}
        for u in range(n_users)
    }
    rows = {"user_id": [], "column_name": [], "old_value": [], "new_value": [], "changed_at": []}
    changes = {}
    order = 0
    for u in rng.choice(n_users, int(n_users * changed_share), replace=False):
        u = int(u)
        current = dict(base[u])
        offsets = np.sort(rng.choice(np.arange(DAY, 400 * DAY, 3_600), rng.integers(1, 6), replace=False))
        for offset in offsets:
            raw_us = (int(signup[u]) + int(offset)) * 1_000_000 + int(rng.choice([0, 0, 0, 250_000, 999_999]))
            columns = list(rng.choice(["tier", "score", "status"], rng.integers(1, 3), replace=False))
            edits = [(column, raw_us) for column in columns]
            if raw_us % 1_000_000 == 250_000:
                edits.append((columns[0], raw_us + 749_999))
            for column, changed_at in edits:
                if column == "tier":
                    new = str(rng.choice([t for t in TIERS if t != current["tier"]]))
                elif column == "score":
                    new = f"{round(float(rng.uniform(0, 100)), 2)}"
                else:
                    new = str(rng.choice([s for s in STATUSES if s != current["status"]]))
                old = f"{current[column]}" if column != "score" else repr(current[column])
                rows["user_id"].append(u)
                rows["column_name"].append(column)
                rows["old_value"].append(old)
                rows["new_value"].append(new)
                rows["changed_at"].append(changed_at)
                tick = math.ceil(changed_at / 1_000_000)
                changes.setdefault(u, []).append((tick, changed_at, order, column, _parse(column, new)))
                current[column] = _parse(column, new)
                order += 1
    perm = rng.permutation(len(rows["user_id"]))
    table = pa.table({
        "user_id": pa.array(np.array(rows["user_id"], dtype=np.int64)[perm]),
        "column_name": pa.array(np.array(rows["column_name"])[perm]),
        "old_value": pa.array(np.array(rows["old_value"])[perm]),
        "new_value": pa.array(np.array(rows["new_value"])[perm]),
        "changed_at": pa.array(np.array(rows["changed_at"], dtype=np.int64)[perm], type=pa.timestamp("us")),
    })
    pq.write_table(table, out / "users_audit.parquet")
    for u in changes:
        changes[u].sort(key=lambda c: (c[0], c[1], c[2]))

    config = {
        "dataset_name": "versioned_e2e",
        "timestamp_unit": "seconds",
        "num_shards": num_shards,
        "tables": [
            {
                "name": "users",
                "columns": [
                    {"name": "user_id", "ingested_dtype": "int64"},
                    {"name": "signup_ts", "ingested_dtype": "timestamp"},
                    {"name": "tier", "ingested_dtype": "string"},
                    {"name": "score", "ingested_dtype": "float64"},
                    {"name": "status", "ingested_dtype": "string"},
                ],
                "primary_key": "user_id",
                "create_time": "signup_ts",
                "source": {"type": "parquet", "paths": [str(out / "users.parquet")]},
            },
            {
                "name": "orders",
                "columns": [
                    {"name": "order_id", "ingested_dtype": "int64"},
                    {"name": "user_id", "ingested_dtype": "int64"},
                    {"name": "order_time", "ingested_dtype": "timestamp"},
                    {"name": "amount", "ingested_dtype": "float64"},
                ],
                "primary_key": "order_id",
                "create_time": "order_time",
                "fkeys": [{
                    "src_column": "user_id",
                    "dst_table": "users",
                    "forward": {"time": {"table": "users", "column": "signup_ts", "unit": "s"}},
                    "reverse": {"time": {"table": "orders", "column": "order_time", "unit": "s"}},
                }],
                "source": {"type": "parquet", "paths": [str(out / "orders.parquet")]},
            },
        ],
    }
    history = {"tables": {"users": {"audit_log": {
        "paths": [str(out / "users_audit.parquet")],
        "key": "user_id",
        "column": "column_name",
        "old_value": "old_value",
        "new_value": "new_value",
        "changed_at": "changed_at",
    }}}}
    (out / "config.json").write_text(json.dumps(config))
    (out / "history.json").write_text(json.dumps(history))
    return config, history, Oracle(base, changes), signup, order_users, order_time


if __name__ == "__main__":
    import sys
    cfg, hist, oracle, *_ = make_dataset(sys.argv[1])
    n_changes = sum(len(v) for v in oracle.changes.values())
    print(json.dumps({"users": len(oracle.base), "changed_users": len(oracle.changes), "changes": n_changes}))
