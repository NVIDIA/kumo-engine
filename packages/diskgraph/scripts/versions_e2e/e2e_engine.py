# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import bisect
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.append(str(Path(__file__).resolve().parent))

import diskgraph
import gen_data

DAY = gen_data.DAY
UNIT_FACTOR = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}
CHUNK = 50_000
RUNTIME_BATCH = 4096
FAR_TAUS = (0, 2**62)
LATE_OFFSET = 500 * DAY
RANDOM_TAUS_PER_USER = 2
GRID_STEP = 30 * DAY
WINDOW_DAYS = 30
WINDOW = WINDOW_DAYS * DAY
LONG_LABEL_DAYS = 60
NON_LABEL_DAYS = 90
NEAR_LABEL_END = (0, WINDOW - 1, WINDOW + 1)
SEED_DECOYS = (-1, 1)
USER_COLUMNS = ("user_id", "signup_ts", "tier", "score", "status")
SPLIT = {"train": gen_data.TIERS[:2], "val": gen_data.TIERS[2:3], "test": gen_data.TIERS[3:]}
REFUSALS = (diskgraph.DiskgraphConfigError, diskgraph.DiskgraphDataError)
WHOLE_SECOND_FLIP = "status flip, whole-second changed_at"
SUB_SECOND_FLIP = "status flip, sub-second changed_at"
ACTIVE_TIER_CHANGE = "tier change, user stays active"
SCORE_UP_AT_LABEL_END = "score rise, label_end on the tick and one tick before"
SCORE_DOWN_AT_LABEL_END = "score fall, label_end on the tick and one tick before"
STATUS_FLIP_AT_LABEL_END = "status flip, label_end on the tick and one tick before"
HAS_EDGES_AT_LABEL_END = "score change that flips has_edges, label_end on the tick and one tick before"
LABEL_END_CASES = (SCORE_UP_AT_LABEL_END, SCORE_DOWN_AT_LABEL_END, STATUS_FLIP_AT_LABEL_END,
                   HAS_EDGES_AT_LABEL_END)


class Check:
    def __init__(self, name):
        self.name = name
        self.checked = 0
        self.mismatches = 0
        self.samples = []
        self.notes = []
        self.error = None

    def expect(self, got, want, **where):
        self.checked += 1
        if got == want:
            return True
        self.mismatches += 1
        if len(self.samples) < 10:
            self.samples.append({**where, "got": got, "want": want})
        return False

    def failed(self):
        return self.mismatches > 0 or self.error is not None

    def result(self):
        out = {"checked": self.checked, "mismatches": self.mismatches}
        if self.samples:
            out["samples"] = self.samples
        if self.notes:
            out["notes"] = self.notes
        if self.error is not None:
            out["error"] = self.error
        return out


class Run:
    def __init__(self, path, ctx, index_dir):
        self.path = path
        self.ctx = ctx
        self.index_dir = index_dir
        self.checks = []
        self.finished = False

    def summary(self, running=None):
        return {
            "ok": self.finished and running is None and not any(check.failed() for check in self.checks),
            "running": running,
            "fixture": self.ctx.fixture,
            "versions_report": self.ctx.report,
            "index_dir": str(self.index_dir),
            "checks": {check.name: check.result() for check in self.checks},
        }

    def save(self, running=None):
        partial = self.path.with_name(self.path.name + ".partial")
        partial.write_text(json.dumps(self.summary(running), default=str))
        os.replace(partial, self.path)

    def check(self, name, fn, *args):
        self.save(name)
        check = Check(name)
        self.checks.append(check)
        try:
            fn(check, *args)
        except KeyboardInterrupt:
            raise
        except BaseException as exc:
            check.error = f"{type(exc).__name__}: {exc}"
        self.save()
        return check


def fanout(mode, count):
    return {"fanout": count, "mode": mode, "absent_key_policy": "reject_plan"}


def plan_json(layers):
    return json.dumps({"layers": layers})


def lookup(engine, table, count):
    node_ids = engine.lookup_node_ids(table, pa.array(list(range(count)), type=pa.int64()))
    missing = [key for key, node in enumerate(node_ids) if node is None]
    if missing:
        raise RuntimeError(f"{len(missing)} {table} keys are not in the index, first {missing[:5]}")
    return node_ids


def setup(check, ctx, data_dir, index_dir):
    config, history, oracle, signup, order_users, order_time = gen_data.make_dataset(data_dir)
    ctx.config, ctx.history, ctx.oracle = config, history, oracle
    ctx.signup = [int(s) for s in signup]
    ctx.order_users = [int(u) for u in order_users]
    ctx.order_time = [int(t) for t in order_time]
    ctx.order_amount = pq.read_table(data_dir / "orders.parquet", columns=["amount"]).column(
        "amount").to_pylist()
    orders = defaultdict(list)
    for user, time, amount in sorted(zip(ctx.order_users, ctx.order_time, ctx.order_amount)):
        orders[user].append((time, amount))
    ctx.user_orders = {user: ([time for time, _ in rows], [amount for _, amount in rows])
                       for user, rows in orders.items()}
    ctx.last = max([change[0] for changes in oracle.changes.values() for change in changes]
                   + ctx.order_time)
    ctx.fixture = {
        "users": len(oracle.base),
        "changed_users": len(oracle.changes),
        "changes": sum(len(changes) for changes in oracle.changes.values()),
        "orders": len(ctx.order_users),
    }
    ctx.anchors, ctx.picks = ttgen_anchors(ctx)
    if index_dir.exists():
        shutil.rmtree(index_dir)
    diskgraph.ingest(config_json=json.dumps(config), output_dir=str(index_dir))
    ctx.engine = diskgraph.SamplerEngine(str(index_dir), random_seed=0)
    mapping = json.loads(ctx.engine.get_type_mapping())
    ctx.users_type = mapping["node_types"].index("users")
    ctx.orders_type = mapping["node_types"].index("orders")
    relations = {(r["src_type"], r["dst_type"]): r["name"] for r in mapping["edge_relations"]}
    ctx.fwd = relations[("orders", "users")]
    ctx.rev = relations[("users", "orders")]
    ctx.user_node = lookup(ctx.engine, "users", ctx.fixture["users"])
    ctx.order_node = lookup(ctx.engine, "orders", ctx.fixture["orders"])


def build_versions(check, ctx, index_dir):
    ctx.report = json.loads(diskgraph.build_versions(str(index_dir), json.dumps(ctx.history)))
    users = ctx.report.get("tables", {}).get("users", {})
    check.expect(ctx.report.get("status"), "ok", field="status")
    check.expect(users.get("nodes"), ctx.fixture["changed_users"], field="tables.users.nodes")
    check.expect(users.get("changes"), ctx.fixture["changes"], field="tables.users.changes")
    ctx.engine = diskgraph.SamplerEngine(str(index_dir), random_seed=0)


def user_pairs(ctx):
    rng = random.Random(11)
    low, high = gen_data.START - GRID_STEP, ctx.last + GRID_STEP
    pairs = []
    for user in sorted(ctx.oracle.base):
        signup = ctx.signup[user]
        taus = {signup - 1, signup, signup + 1, signup + LATE_OFFSET}
        for tick in {change[0] for change in ctx.oracle.changes.get(user, [])}:
            taus |= {tick - 1, tick, tick + 1}
        taus |= {rng.randint(low, high) for _ in range(RANDOM_TAUS_PER_USER)}
        pairs += [(user, tau) for tau in sorted(taus)]
    return pairs


def order_seeds(ctx):
    rng = random.Random(13)
    seeds = []
    for order, node in enumerate(ctx.order_node):
        user, time = ctx.order_users[order], ctx.order_time[order]
        signup = ctx.signup[user]
        taus = {signup - 1, signup, time - 1, time, rng.randint(time + 1, ctx.last + GRID_STEP)}
        for tick in {change[0] for change in ctx.oracle.changes.get(user, [])}:
            if tick > time:
                taus |= {tick - 1, tick}
        seeds += [(node, tau, user, tau >= signup) for tau in sorted(taus)]
    return seeds


def sample(engine, seed_type, node_ids, taus, plan, fused):
    options = {}
    if taus is not None:
        options = {
            "seed_timestamps": {seed_type: taus},
            "seed_timestamp_unit": diskgraph.TimeUnit.Seconds,
        }
    features, nodes = defaultdict(list), defaultdict(list)
    for event in engine.sample({seed_type: node_ids}, plan, fused=fused, **options):
        if event["type"] == "feature":
            features[event["type_id"]].append(event["batch"])
        elif event["type"] == "node":
            nodes[event["type_id"]].append(event["batch"])
    return (
        {type_id: pa.Table.from_batches(batches) for type_id, batches in features.items()},
        {type_id: pa.Table.from_batches(batches) for type_id, batches in nodes.items()},
    )


def compare_rows(check, ctx, table, seed_index, chunk, start):
    rows = 0 if table is None else table.num_rows
    check.expect(rows, len(seed_index), what="users feature rows", chunk_start=start)
    if table is None:
        return
    values = {name: table.column(name).to_pylist() for name in USER_COLUMNS if name != "signup_ts"}
    signup = table.column("signup_ts")
    factor = UNIT_FACTOR[signup.type.unit]
    values["signup_ts"] = signup.cast(pa.int64()).to_pylist()
    for row, index in enumerate(seed_index[:rows]):
        if index >= len(chunk):
            continue
        _, tau, user, _ = chunk[index]
        want = ctx.oracle.state_at(user, tau)
        want.update(user_id=user, signup_ts=ctx.signup[user] * factor)
        for name, got in values.items():
            check.expect(got[row], want[name], column=name, seed=start + index, user_id=user, tau=tau)


def compare_instances(check, ctx, chunk, seed_index, node_ids, start):
    want = Counter((index, ctx.user_node[s[2]]) for index, s in enumerate(chunk) if s[3])
    got = Counter(zip(seed_index, node_ids))
    for key in sorted(want.keys() | got.keys()):
        index, node = key
        user, tau = (chunk[index][2], chunk[index][1]) if index < len(chunk) else (None, None)
        check.expect(got[key], want[key], what="users instances", seed=start + index,
                     node_id=node, user_id=user, tau=tau)


def check_instances(check, ctx, seed_type, seeds, plan, fused):
    for start in range(0, len(seeds), CHUNK):
        chunk = seeds[start:start + CHUNK]
        features, nodes = sample(
            ctx.engine, seed_type, [s[0] for s in chunk], [s[1] for s in chunk], plan, fused)
        table = nodes.get(ctx.users_type)
        seed_index = [] if table is None else table.column("id_a").to_pylist()
        node_ids = [] if table is None else table.column("id_b").to_pylist()
        compare_instances(check, ctx, chunk, seed_index, node_ids, start)
        if fused:
            compare_rows(check, ctx, features.get(ctx.users_type), seed_index, chunk, start)


def expect_refusal(check, case, run, refusals=REFUSALS, message=None):
    try:
        run()
    except refusals as exc:
        check.notes.append(f"{case}: {type(exc).__name__}: {exc}")
        got = "refused" if message is None or message in str(exc) else f"refused without '{message}'"
        return check.expect(got, "refused", case=case)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        return check.expect(f"{type(exc).__name__}: {exc}", "refused", case=case)
    return check.expect("no error", "refused", case=case)


def expect_accepted(check, case, run):
    try:
        run()
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        return check.expect(f"{type(exc).__name__}: {exc}", "no error", case=case)
    return check.expect("no error", "no error", case=case)


def refusal_cases(ctx, plans):
    users = [ctx.user_node[user] for user in range(8)]
    taus = [ctx.signup[user] + LATE_OFFSET for user in range(8)]
    orders = ctx.order_node[:8]
    cases = {
        f"users seeds, {label}, fused, no seed_timestamps":
            lambda engine, plan=plans[label]: sample(engine, "users", users, None, plan, True)
        for label in ("0hop", "rev_hop")
    }
    cases["orders seeds, fwd_hop, fused, no seed_timestamps"] = (
        lambda engine: sample(engine, "orders", orders, None, plans["fwd_hop"], True))
    uniform = {
        "uniform fanout": {"fanouts": {ctx.fwd: fanout("uniform", 3)}, "default_fanout": None},
        "deterministic_uniform fanout":
            {"fanouts": {ctx.fwd: fanout("deterministic_uniform", 3)}, "default_fanout": None},
        "uniform default_fanout": {"fanouts": {}, "default_fanout": fanout("uniform", 3)},
    }
    for label, layer in uniform.items():
        for fused in (True, False):
            cases[f"orders seeds, {label}, fused={fused}"] = (
                lambda engine, plan=plan_json([layer]), fused=fused:
                    sample(engine, "orders", orders, taus, plan, fused))
    cases["users fetch_features"] = lambda engine: list(engine.fetch_features(
        [{"node_type": "users", "node_ids": users[:4], "feature_names": ["tier"]}]))
    return cases


def check_cases(check, ctx, cases, refused):
    expect = expect_refusal if refused else expect_accepted
    for case, run in cases.items():
        expect(check, case, lambda: run(ctx.engine))


def check_reads_without_anchor(check, ctx, plan):
    orders = ctx.order_node[:4]
    features, _ = sample(ctx.engine, "orders", orders, None, plan, True)
    table = features.get(ctx.orders_type)
    got = [] if table is None else table.column("order_id").to_pylist()
    check.expect(got, [0, 1, 2, 3], case="orders seeds, 0hop, fused, no seed_timestamps")
    events = ctx.engine.fetch_features(
        [{"node_type": "orders", "node_ids": orders, "feature_names": ["order_id"]}])
    got = [value for event in events if event["type"] == "feature"
           for value in event["batch"].column("order_id").to_pylist()]
    check.expect(got, [0, 1, 2, 3], case="orders fetch_features")
    events = ctx.engine.fetch_features([{"node_type": "users", "node_ids": ctx.user_node[:4],
                                         "feature_names": ["user_id", "signup_ts"]}])
    batches = [event["batch"] for event in events if event["type"] == "feature"]
    table = pa.Table.from_batches(batches)
    signup = table.column("signup_ts")
    got = (table.column("user_id").to_pylist(), signup.cast(pa.int64()).to_pylist())
    want = ([0, 1, 2, 3], [ctx.signup[user] * UNIT_FACTOR[signup.type.unit] for user in range(4)])
    check.expect(got, want, case="users fetch_features, key and create time")


def window_amounts(ctx, user, tau):
    times, amounts = ctx.user_orders.get(user, ([], []))
    return amounts[bisect.bisect_right(times, tau):bisect.bisect_right(times, tau + WINDOW)]


def label_target(label, amounts, state):
    if label == "score":
        return sum(1 for amount in amounts if amount < state["score"])
    if label == "has_edges":
        return any(amount < state["score"] for amount in amounts)
    if label == "status":
        return bool(amounts) and state["status"] == "active"
    return len(amounts)


def seed_value(state):
    return state["tier"] if state["status"] == "active" else None


def label_end_moves(ctx, label, user, tick, before, after):
    for tau in (tick - 1 - WINDOW, tick - WINDOW):
        amounts = window_amounts(ctx, user, tau)
        if (tau < ctx.signup[user] or ctx.oracle.state_at(user, tau)["status"] != "active"
                or label_target(label, amounts, before) == label_target(label, amounts, after)):
            return False
    return True


def ttgen_anchors(ctx):
    picks = dict.fromkeys((WHOLE_SECOND_FLIP, SUB_SECOND_FLIP, ACTIVE_TIER_CHANGE) + LABEL_END_CASES)
    for user in sorted(ctx.oracle.changes):
        for tick, raw, column, _ in ctx.oracle.changes[user]:
            before, after = ctx.oracle.state_at(user, tick - 1), ctx.oracle.state_at(user, tick)
            cases = []
            if column == "status" and (before["status"] == "active") != (after["status"] == "active"):
                cases.append(WHOLE_SECOND_FLIP if raw % 1_000_000 == 0 else SUB_SECOND_FLIP)
                if label_end_moves(ctx, "status", user, tick, before, after):
                    cases.append(STATUS_FLIP_AT_LABEL_END)
            elif (column == "tier" and before["tier"] != after["tier"]
                  and before["status"] == after["status"] == "active"):
                cases.append(ACTIVE_TIER_CHANGE)
            elif column == "score":
                if label_end_moves(ctx, "score", user, tick, before, after):
                    cases.append(SCORE_UP_AT_LABEL_END if after["score"] > before["score"]
                                 else SCORE_DOWN_AT_LABEL_END)
                if label_end_moves(ctx, "has_edges", user, tick, before, after):
                    cases.append(HAS_EDGES_AT_LABEL_END)
            for case in cases:
                if picks[case] is None or (tick, user) < picks[case]:
                    picks[case] = (tick, user)
    anchors = set(range(gen_data.START + GRID_STEP, ctx.last + GRID_STEP, GRID_STEP))
    for case, pick in picks.items():
        if pick is not None:
            anchor = pick[0] - (WINDOW if case in LABEL_END_CASES else 0)
            anchors |= {anchor - 1, anchor}
    return sorted(anchors), picks


def check_boundary_anchors(check, ctx):
    check.notes.append(f"{len(ctx.anchors)} anchors from {ctx.anchors[0]} to {ctx.anchors[-1]}")
    for case, pick in ctx.picks.items():
        check.notes.append(f"{case}: (tick, user_id) {pick}")
        check.expect(pick is not None, True, what="boundary anchor pick", case=case)


def orders_edge():
    return diskgraph.EdgeRef("users", "user_id", "orders", "user_id")


def below(column):
    return None if column is None else diskgraph.RowFilter.compare_to_entity("amount", "<", column)


def active_users():
    return diskgraph.RowFilter.compare("status", "==", "active")


def count_orders(builder, alias, row_filter=None, days=WINDOW_DAYS):
    builder.aggregate(alias, orders_edge(), "count", window=(0, days), window_unit="days",
                      row_filter=row_filter)


def any_orders(builder, alias, row_filter=None):
    builder.has_edges(alias, orders_edge(), window=(0, WINDOW_DAYS), window_unit="days",
                      row_filter=row_filter)


def tt_plan(anchors, entity_filter=None, row_filter=None, extend=None):
    builder = diskgraph.DiskGraphTTBuilder("seconds")
    builder.temporal(anchors, forecast_length=1, unit="seconds")
    builder.node_prediction()
    builder.for_each("users", "user_id")
    if entity_filter is not None:
        builder.entity_filter(entity_filter)
    builder.set_target_stype("numerical")
    count_orders(builder, "orders_in_window", row_filter)
    if extend is not None:
        extend(builder)
    builder.split_ratio(diskgraph.SplitSpec(
        kind="ManualSplit", split_column="tier", manual_train_values=SPLIT["train"],
        manual_val_values=SPLIT["val"], manual_test_values=SPLIT["test"]))
    return builder.build()


def status_label(builder):
    builder.set_target_stype("categorical")
    builder.compare("has_orders", "orders_in_window", ">", 0)
    builder.column("status_at_label_end", "users", "status")
    builder.compare("active_at_label_end", "status_at_label_end", "==", "active")
    builder.logical_op("active_buyer", "and", ["has_orders", "active_at_label_end"])


def has_edges_label(builder):
    builder.set_target_stype("categorical")
    any_orders(builder, "has_cheap_order", below("score"))


def latest_window_label(builder):
    count_orders(builder, "non_label_orders", days=NON_LABEL_DAYS)
    builder.filter(diskgraph.StageFilter.compare("non_label_orders", ">=", 0))
    count_orders(builder, "long_label_orders", days=LONG_LABEL_DAYS)
    status_label(builder)
    builder.compare("any_long_label_orders", "long_label_orders", ">=", 0)
    builder.logical_op("active_long_buyer", "and", ["active_buyer", "any_long_label_orders"])


TTGEN_LABELS = (
    ("count", None, None, None, WINDOW, ()),
    ("entity_columns", "score", "score", None, WINDOW, NEAR_LABEL_END),
    ("entity_column_label", "status", None, status_label, WINDOW, NEAR_LABEL_END),
    ("has_edges_label", "has_edges", None, has_edges_label, WINDOW, NEAR_LABEL_END),
    ("latest_label_window", "status", None, latest_window_label, LONG_LABEL_DAYS * DAY,
     (0, WINDOW, NON_LABEL_DAYS * DAY)),
)


def non_label_count(builder, column):
    count_orders(builder, "filtered_orders", below(column))
    builder.filter(diskgraph.StageFilter.compare("filtered_orders", ">", 0))
    count_orders(builder, "label_orders")


def entity_stage_filter(builder, column):
    builder.filter(diskgraph.StageFilter.compare_to_entity("orders_in_window", "<", column))


def non_label_column(builder, column):
    builder.column("entity_value", "users", column)
    count_orders(builder, "label_orders")


def non_label_has_edges(builder, column):
    any_orders(builder, "filtered_orders", below(column))
    count_orders(builder, "label_orders")


def lagged_count(builder, column):
    count_orders(builder, "lagged_orders", below(column))
    builder.autoregression("lagged_counts", builder.pop_last_op_json(), [-WINDOW_DAYS], "days")
    count_orders(builder, "label_orders", below("score"))


def future_count(builder, column):
    count_orders(builder, "future_orders", below(column))
    builder.future_labels("future_counts", builder.pop_last_op_json(), [WINDOW_DAYS], "days")
    count_orders(builder, "label_orders", below("score"))


TTGEN_CASES = (
    ("non-label row filter", non_label_count, "user_id"),
    ("stage filter", entity_stage_filter, "user_id"),
    ("entity column op outside the label", non_label_column, "user_id"),
    ("non-label has_edges row filter", non_label_has_edges, "user_id"),
    ("autoregression target op", lagged_count, None),
    ("future_labels target op", future_count, None),
)


def _read_tt_rows(check, table, **where):
    factor = UNIT_FACTOR[table.schema.field("TIMESTAMP").type.unit]
    got = {}
    for user, stamp, target, tier in zip(table.column("ENTITY1").to_pylist(),
                                         table.column("TIMESTAMP").cast(pa.int64()).to_pylist(),
                                         table.column("TARGET1").to_pylist(),
                                         table.column("tier").to_pylist()):
        key = (user, stamp // factor)
        check.expect(key in got, False, column="duplicate row", user_id=user, tau=key[1], **where)
        got[key] = (tier, target)
    return got


def ttgen_case_want(ctx, case):
    want = {}
    for user in sorted(ctx.oracle.base):
        for tau in ctx.anchors:
            if tau < ctx.signup[user]:
                continue
            state = ctx.oracle.state_at(user, tau)
            tier = seed_value(state)
            if tier is None:
                continue
            amounts = window_amounts(ctx, user, tau)
            if case == "non-label row filter":
                if not any(amount < state["score"] for amount in amounts):
                    continue
                target = len(amounts)
            elif case == "stage filter":
                if not (len(amounts) < state["score"]):
                    continue
                target = len(amounts)
            elif case in ("autoregression target op", "future_labels target op"):
                target = label_target("score", amounts, ctx.oracle.state_at(user, tau + WINDOW))
            else:
                target = len(amounts)
            want[(user, tau)] = (tier, target)
    return want


def check_ttgen_cases(check, ctx, index_dir, mode):
    for case, extend, twin in TTGEN_CASES:
        column = twin if mode == "twin" else "score"
        reads = f"users.{column}" if column else "no entity column"
        run = lambda: diskgraph.execute_tt_gen(
            tt_plan(ctx.anchors, active_users(), extend=lambda builder: extend(builder, column)),
            str(index_dir), "versions_e2e_cases")
        if mode == "accepted":
            try:
                result = run()
            except KeyboardInterrupt:
                raise
            except BaseException as exc:
                check.expect(f"{type(exc).__name__}: {exc}", "no error",
                             case=f"ttgen, {case} reads {reads}")
                continue
            check.expect("no error", "no error", case=f"ttgen, {case} reads {reads}")
            table = pq.read_table(result["tt_parquet_path"])
            got = _read_tt_rows(check, table, case=case)
            want = ttgen_case_want(ctx, case)
            for key in sorted(want.keys() | got.keys()):
                user, tau = key
                if check.expect(key in got, key in want, case=case, column="row",
                                user_id=user, tau=tau):
                    check.expect(got[key][0], want[key][0], case=case, column="tier",
                                 user_id=user, tau=tau)
                    check.expect(got[key][1], want[key][1], case=case, column="TARGET1",
                                 user_id=user, tau=tau)
        else:
            expect_accepted(check, f"ttgen, {case} reads {reads}", run)


def check_ttgen(check, ctx, index_dir, name, label, column, extend, end, decoys):
    plan = tt_plan(ctx.anchors, active_users(), below(column), extend)
    result = diskgraph.execute_tt_gen(plan, str(index_dir), f"versions_e2e_{name}")
    table = pq.read_table(result["tt_parquet_path"])

    want = {}
    seed_reads = SEED_DECOYS + (end,)
    differ = {"seed": Counter(), "label": Counter()}
    for user in sorted(ctx.oracle.base):
        for tau in ctx.anchors:
            if tau < ctx.signup[user]:
                continue
            tier = seed_value(ctx.oracle.state_at(user, tau))
            for offset in seed_reads:
                differ["seed"][offset] += tier != seed_value(ctx.oracle.state_at(user, tau + offset))
            if tier is None:
                continue
            amounts = window_amounts(ctx, user, tau)
            target = label_target(label, amounts, ctx.oracle.state_at(user, tau + end))
            for offset in decoys:
                differ["label"][offset] += target != label_target(
                    label, amounts, ctx.oracle.state_at(user, tau + offset))
            want[(user, tau)] = (tier, target)
    for what, offsets in (("seed", seed_reads), ("label", decoys)):
        for offset in offsets:
            rows = differ[what][offset]
            check.notes.append(f"{what} values that change when read at tau{offset:+d}: {rows}")
            check.expect(rows > 0, True, what=f"{what} rows that tell tau{offset:+d} from the right read")

    factor = UNIT_FACTOR[table.schema.field("TIMESTAMP").type.unit]
    got = {}
    for user, stamp, target, tier in zip(table.column("ENTITY1").to_pylist(),
                                         table.column("TIMESTAMP").cast(pa.int64()).to_pylist(),
                                         table.column("TARGET1").to_pylist(),
                                         table.column("tier").to_pylist()):
        key = (user, stamp // factor)
        check.expect(key in got, False, column="duplicate row", user_id=user, tau=key[1])
        got[key] = (tier, target)
    for key in sorted(want.keys() | got.keys()):
        user, tau = key
        if check.expect(key in got, key in want, column="row", user_id=user, tau=tau):
            check.expect(got[key][0], want[key][0], column="tier", user_id=user, tau=tau)
            check.expect(got[key][1], want[key][1], column="TARGET1", user_id=user, tau=tau)


def build_runtime_task(check, ctx, index_dir):
    task = diskgraph.execute_tt_plan(tt_plan(ctx.anchors), str(index_dir), "versions_runtime")[
        "task_dataset"]
    manifest = index_dir.parent / "runtime_manifest.json"
    manifest.write_text(json.dumps({
        "kind": "diskgraph_task_dataset",
        "graph": {"index_path": task["graph_index_path"]},
        "stages": task["stages"],
    }))
    ctx.runtime_stages = {stage: ref["row_count"] for stage, ref in task["stages"].items()}
    ctx.runtime_index = diskgraph.RuntimeIndex(str(manifest))
    check.notes.append(f"stage rows: {ctx.runtime_stages}")


def check_runtime_rows(check, ctx, fused):
    stage_of = {tier: stage for stage, tiers in SPLIT.items() for tier in tiers}
    want = Counter((user, tau, stage_of[ctx.oracle.state_at(user, tau)["tier"]])
                   for user in sorted(ctx.oracle.base) for tau in ctx.anchors
                   if tau >= ctx.signup[user])
    node_user = {node: user for user, node in enumerate(ctx.user_node)}
    got = Counter()
    start = 0
    mixed = 0
    for stage, rows in sorted(ctx.runtime_stages.items()):
        if rows == 0:
            continue
        iterator, _ = ctx.runtime_index.iter(diskgraph.SamplingOptions(
            stage=stage, batch_size=RUNTIME_BATCH, entity_node_type="users", fused=fused))
        for batch in iterator:
            chunk = [(node, tau, node_user[node], True) for node, tau in zip(
                batch.task.seed_node_ids.to_pylist(), batch.task.seed_timestamps.to_pylist())]
            got.update((user, tau, stage) for _, tau, user, _ in chunk)
            versions = defaultdict(set)
            for _, tau, user, _ in chunk:
                versions[user].add(tuple(ctx.oracle.state_at(user, tau).values()))
            mixed += sum(1 for states in versions.values() if len(states) > 1)
            graph = batch.graphs["main"]
            seed_index = graph.batch_dict["users"].to_pylist()
            compare_instances(check, ctx, chunk, seed_index, graph.node_ids["users"].to_pylist(), start)
            block = batch.raw_features.get("users")
            table = None if block is None else pa.Table.from_batches(block.record_batches)
            compare_rows(check, ctx, table, seed_index, chunk, start)
            start += len(chunk)
    check.notes.append(f"users seen at two or more versions in one batch: {mixed}")
    check.expect(mixed > 0, True, what="one batch holds a user at two versions")
    for key in sorted(want.keys() | got.keys()):
        user, tau, stage = key
        check.expect(got[key], want[key], what="task rows", user_id=user, tau=tau, stage=stage)


def check_ingest_with_history(check, ctx, index_dir):
    if index_dir.exists():
        shutil.rmtree(index_dir)
    report = json.loads(diskgraph.ingest_with_history(
        json.dumps(ctx.config), json.dumps(ctx.history), str(index_dir)))["versions"]
    check.expect({key: value for key, value in report.items() if key != "base_index_build_id"},
                 {key: value for key, value in ctx.report.items() if key != "base_index_build_id"},
                 case="report, without base_index_build_id")
    other = SimpleNamespace(**vars(ctx))
    other.engine = diskgraph.SamplerEngine(str(index_dir), random_seed=0)
    other.users_type = json.loads(other.engine.get_type_mapping())["node_types"].index("users")
    other.user_node = lookup(other.engine, "users", ctx.fixture["users"])
    seeds = [(other.user_node[user], tau, user, True) for user, tau in user_pairs(ctx)]
    check_instances(check, other, "users", seeds, plan_json([]), True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--skip-ttgen", action="store_true")
    args = parser.parse_args()
    data_dir = Path(args.data).resolve()
    work_dir = Path(args.work).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    index_dir = work_dir / "engine_index"
    ctx = SimpleNamespace(fixture=None, report=None)
    run = Run(work_dir / "e2e_result.json", ctx, index_dir)
    if run.check("setup", setup, ctx, data_dir, index_dir).error is None:
        plans = {
            "0hop": plan_json([]),
            "rev_hop": plan_json(
                [{"fanouts": {ctx.rev: fanout("temporal_most_recent", 3)}, "default_fanout": None}]),
            "fwd_hop": plan_json(
                [{"fanouts": {ctx.fwd: fanout("temporal_most_recent", 1)}, "default_fanout": None}]),
            "uniform_rev_hop": plan_json(
                [{"fanouts": {ctx.rev: fanout("uniform", 3)}, "default_fanout": None}]),
        }
        cases = refusal_cases(ctx, plans)
        run.check("base_index.cases_accepted", check_cases, ctx, cases, False)
        if not args.skip_ttgen:
            run.check("base_index.ttgen_cases_accepted", check_ttgen_cases, ctx, index_dir, "base")
        if run.check("build_versions", build_versions, ctx, index_dir).error is None:
            run.check("sampler.cases_refused", check_cases, ctx, cases, True)
            run.check("sampler.reads_without_anchor_served", check_reads_without_anchor, ctx,
                      plans["0hop"])
            users = [(ctx.user_node[user], tau, user, True) for user, tau in user_pairs(ctx)]
            runs = [
                ("users_boundaries.0hop", "users", users, plans["0hop"]),
                ("users_boundaries.rev_hop", "users", users, plans["rev_hop"]),
                ("users_boundaries.uniform_rev_hop", "users", users, plans["uniform_rev_hop"]),
                ("orders_seeds.fwd_hop", "orders", order_seeds(ctx), plans["fwd_hop"]),
            ]
            for label, seed_type, seeds, plan in runs:
                for fused in (True, False):
                    run.check(f"sampler.{label}.{'fused' if fused else 'nonfused'}",
                              check_instances, ctx, seed_type, seeds, plan, fused)
            if not args.skip_ttgen:
                run.check("ttgen.boundary_anchors", check_boundary_anchors, ctx)
                for name, *spec in TTGEN_LABELS:
                    run.check(f"ttgen.{name}", check_ttgen, ctx, index_dir, name, *spec)
                run.check("ttgen.cases_accepted", check_ttgen_cases, ctx, index_dir, "accepted")
                run.check("ttgen.twins_accepted", check_ttgen_cases, ctx, index_dir, "twin")
                if run.check("runtime_index.task_dataset", build_runtime_task, ctx,
                             index_dir).error is None:
                    for fused in (False, True):
                        run.check(f"runtime_index.{'fused' if fused else 'nonfused'}",
                                  check_runtime_rows, ctx, fused)
            run.check("ingest_with_history", check_ingest_with_history, ctx,
                      work_dir / "history_index")
            far = [(ctx.user_node[user], tau, user, True)
                   for user in sorted(ctx.oracle.base) for tau in FAR_TAUS]
            for fused in (True, False):
                run.check(f"sampler.users_far_taus.0hop.{'fused' if fused else 'nonfused'}",
                          check_instances, ctx, "users", far, plans["0hop"], fused)
    run.finished = True
    run.save()
    summary = run.summary()
    print(json.dumps(summary, default=str))
    sys.exit(0 if summary["ok"] else 1)


if __name__ == "__main__":
    main()
