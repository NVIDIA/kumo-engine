#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast, vectorized synthetic ITSM Change-Failure-Prediction (CFP) dataset generator.

Synthesizes 21 enterprise ITSM relational tables + unified `sys_audit`
(`--base-state latest|initial`), plus `config.json` and three `history_*.json` specs:
  1. `history_unified_full.json`     -> full `sys_audit.parquet` (includes mutable FKs)
  2. `history_unified_non_fk.json`   -> `sys_audit_non_fk.parquet` (FK mutations filtered out)
  3. `history_per_table_non_fk.json` -> `audit_per_table/<table>.parquet` (per-table split)
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Constants & Vocabularies
# ---------------------------------------------------------------------------
HEX_LUT = np.frombuffer(b"0123456789abcdef", dtype=np.uint8)
RG_ROWS = 262_144

# Epoch bounds (UTC seconds)
CI_INSTALL_LO = 1_577_836_800   # 2020-01-01
CI_INSTALL_HI = 1_685_577_600   # 2023-06-01
CHG_CREATE_LO = 1_688_169_600   # 2023-07-01
CHG_CREATE_HI = 1_759_276_800   # 2025-10-01
INC_CREATE_HI = 1_761_955_200   # 2025-11-01
AUDIT_HORIZON = 1_767_225_600   # 2026-01-01

AUDIT_SCHEMA = pa.schema([
    pa.field("sys_id", pa.string(), nullable=False),
    pa.field("tablename", pa.string(), nullable=False),
    pa.field("documentid", pa.string(), nullable=False),
    pa.field("fieldname", pa.string(), nullable=False),
    pa.field("oldvalue", pa.string(), nullable=True),
    pa.field("newvalue", pa.string(), nullable=True),
    pa.field("sys_created_on", pa.timestamp("s"), nullable=False),
])

REGIONS = ["AMER", "EMEA", "APAC", "LATAM"]
COUNTRIES = ["US", "GB", "DE", "JP", "IN", "SG", "CA", "AU", "FR", "BR", "NL", "IE"]
DEPARTMENTS = [
    "Infrastructure", "Cloud Engineering", "Database Ops", "Network Security",
    "Engineering", "Operations", "Enterprise Systems", "Identity & Access",
    "Workplace IT", "Site Reliability", "Data Platform", "Support",
]
CI_CLASSES = [
    "cmdb_ci_linux_server", "cmdb_ci_win_server", "cmdb_ci_db_instance",
    "cmdb_ci_netgear", "cmdb_ci_app_server", "cmdb_ci_vm_instance",
    "cmdb_ci_storage_device", "cmdb_ci_lb_service", "cmdb_ci_cluster",
]
INSTALL_STATUSES = ["Installed", "In Maintenance", "Pending Install", "Retired", "Absent"]
OP_STATUSES = ["Operational", "Non-Operational", "Repair in Progress", "DR Standby", "Degraded"]
ENVIRONMENTS = ["Production", "Staging", "QA", "Development", "DR"]
CRIT_LEVELS = ["1 - most critical", "2 - somewhat critical", "3 - less critical", "4 - not critical"]
TIERS = ["Tier 0", "Tier 1", "Tier 2", "Tier 3"]
USED_FOR = ["Production", "Pre-Production", "Disaster Recovery", "Development", "Test"]
REL_TYPES = [
    "Depends on::Used by", "Runs on::Runs", "Hosted on::Hosts", "Connects to::Connected by",
    "Contains::Contained by", "Uses::Used by", "Members::Member of", "Virtualizes::Virtualized by",
    "Provides::Provided by", "Sends data to::Receives data from", "Backed up by::Backs up",
    "Load balances::Load balanced by",
]
CHG_MODELS = [
    ("Normal", "Standard multi-stage CAB-reviewed change"),
    ("Standard", "Pre-approved low-risk repeatable change"),
    ("Emergency", "Urgent break-fix or P1 mitigation change"),
    ("Expedited", "Accelerated CAB review for time-sensitive change"),
    ("Latent", "Retrospective documentation of unlogged change"),
    ("Pre-Approved DB Patch", "Automated minor database engine patching"),
    ("Network Firewall Rule", "Validated firewall ACL update"),
    ("OS Security Patch", "Monthly CVE OS security rollout"),
    ("App Release", "CI/CD canary application deployment"),
    ("Hardware Replacement", "Datacenter host or blade replacement"),
]
SCHEDULES = [
    ("Global Maintenance Window", "Weekend Sat 02:00-06:00 UTC maintenance"),
    ("AMER Patch Window", "Sunday 04:00-08:00 UTC AMER patching"),
    ("EMEA Patch Window", "Sunday 00:00-04:00 UTC EMEA patching"),
    ("APAC Patch Window", "Saturday 16:00-20:00 UTC APAC patching"),
    ("Quarter-End Freeze", "Production change freeze last 2 weeks of quarter"),
    ("Year-End Blackout", "Holiday peak revenue freeze window"),
    ("CAB Review Window", "Weekly Tuesday/Thursday CAB approval"),
    ("DB Maintenance Window", "Bi-weekly database failover & maintenance"),
    ("Network Core Window", "Monthly backbone router upgrade window"),
    ("Batch Freeze", "Month-end batch processing blackout"),
    ("DR Drill Window", "Quarterly disaster recovery failover test"),
    ("Emergency Override", "24x7 emergency P1 approval schedule"),
]

CHG_TYPES = ["Normal", "Standard", "Emergency"]
CHG_CATS = ["Software", "Hardware", "Network", "Database", "Cloud", "Security", "Middleware"]
CHG_SUBCATS = ["Patch", "Upgrade", "Configuration", "Deployment", "Failover", "Certificate", "Capacity"]
LEVELS_3 = ["1 - High", "2 - Medium", "3 - Low"]
PRIORITIES = ["1 - Critical", "2 - High", "3 - Moderate", "4 - Low"]
RISKS = ["High", "Moderate", "Low", "Very High"]
REASONS = ["Fix", "Upgrade", "Capacity", "Security", "Compliance", "Enhancement", "Decommission"]
SCOPES = ["Single CI", "Cluster", "Service", "Datacenter", "Global"]
CLOSE_CODES = ["Successful", "Successful with issues", "Unsuccessful"]
CONFLICT_STATUSES = ["No Conflict", "Conflict", "Not Run"]
CONFLICT_TYPES = [
    "Already Scheduled", "Blackout", "Not in Maintenance Window",
    "Child CI Conflict", "Parent CI Conflict", "Affected Service Conflict",
]
TASK_TYPES = ["Planning", "Implementation", "Testing", "Review", "Post Implementation"]
INC_CATS = ["Software", "Hardware", "Network", "Database", "Inquiry / Help", "Security"]

CHG_STATES = ["New", "Assess", "Authorize", "Scheduled", "Implement", "Review", "Closed", "Canceled"]
# Transition templates (indices into CHG_STATES) — adjacent elements strictly differ!
CHG_CLOSED_PATHS = np.array([
    [0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6],  # 6 transitions (canonical)
    [0, 1, 2, 3, 4, 5, 7, 7, 7, 7, 7],  # 6 transitions (canceled at review)
    [0, 1, 0, 1, 2, 3, 4, 5, 6, 6, 6],  # 8 transitions (bounce Assess->New)
    [0, 1, 2, 1, 2, 3, 4, 5, 6, 6, 6],  # 8 transitions (bounce Authorize->Assess)
    [0, 1, 2, 3, 4, 5, 4, 5, 6, 6, 6],  # 8 transitions (re-implement)
    [0, 1, 2, 3, 2, 3, 4, 5, 6, 6, 6],  # 8 transitions (reschedule)
    [0, 1, 2, 3, 4, 3, 4, 5, 6, 6, 6],  # 8 transitions (defer implement)
    [0, 1, 0, 1, 2, 1, 2, 3, 4, 5, 6],  # 10 transitions (double bounce)
    [0, 1, 2, 3, 4, 5, 4, 5, 4, 5, 6],  # 10 transitions (repeated validation)
    [0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6],  # 6 transitions
], dtype=np.int32)
CHG_CLOSED_STEPS = np.array([6, 6, 8, 8, 8, 8, 8, 10, 10, 6], dtype=np.int32)
CHG_CLOSED_P = np.array([0.60, 0.04, 0.07, 0.07, 0.06, 0.05, 0.04, 0.02, 0.02, 0.03])
CHG_OPEN_PATH = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)

INC_STATES = ["New", "In Progress", "On Hold", "Resolved", "Closed", "Canceled"]
INC_CLOSED_PATHS = np.array([
    [0, 1, 3, 4, 4, 4, 4, 4, 4],  # 3 transitions
    [0, 3, 4, 4, 4, 4, 4, 4, 4],  # 2 transitions (fast resolve)
    [0, 1, 2, 1, 3, 4, 4, 4, 4],  # 5 transitions (on-hold cycle)
    [0, 1, 2, 1, 3, 1, 3, 4, 4],  # 7 transitions (reopen)
    [0, 1, 2, 1, 2, 1, 3, 4, 4],  # 7 transitions (double hold)
    [0, 1, 2, 1, 2, 1, 3, 1, 4],  # 8 transitions (complex)
    [0, 1, 3, 1, 3, 4, 4, 4, 4],  # 5 transitions (reopen)
    [0, 1, 2, 3, 4, 4, 4, 4, 4],  # 4 transitions
], dtype=np.int32)
INC_CLOSED_STEPS = np.array([3, 2, 5, 7, 7, 8, 5, 4], dtype=np.int32)
INC_CLOSED_P = np.array([0.32, 0.50, 0.06, 0.02, 0.01, 0.01, 0.02, 0.06])

TASK_STATES = ["Pending", "Open", "Work in progress", "Closed Complete", "Closed Incomplete"]
TASK_PATHS = np.array([
    [1, 2, 3, 3],  # 2 transitions: Open -> Work in progress -> Closed Complete
    [0, 1, 2, 3],  # 3 transitions: Pending -> Open -> Work in progress -> Closed Complete
    [1, 2, 4, 4],  # 2 transitions: Open -> Work in progress -> Closed Incomplete
    [1, 3, 3, 3],  # 1 transition:  Open -> Closed Complete (automated)
], dtype=np.int32)
TASK_STEPS = np.array([2, 3, 2, 1], dtype=np.int32)
TASK_P = np.array([0.50, 0.14, 0.04, 0.32])

SHORT_DESCS = [
    "Apply quarterly OS security patch bundle", "Upgrade database engine to minor patch release",
    "Deploy microservice API v2.4 to production cluster", "Update load balancer TLS 1.3 cipher suite",
    "Expand storage volume capacity on primary SAN", "Modify firewall egress rule for partner API",
    "Rotate service account Kerberos and X.509 certificates", "Migrate queue broker nodes to new AZ",
    "Tune JVM heap and GC settings on API gateway", "Replace degraded network interface card",
]
DESCRIPTIONS = [
    "Planned maintenance to maintain compliance and remediate critical CVEs across cluster hosts.",
    "Rolling zero-downtime upgrade validated in staging with automated canary rollback triggers.",
    "Configuration update requested by platform reliability team to address latency tail spikes.",
    "Scheduled infrastructure refresh executed within approved regional maintenance window.",
]
JUSTIFICATIONS = [
    "Required by quarterly security audit and vendor end-of-support policy.",
    "Mitigates recurring memory exhaustion alerts observed over the past 14 days.",
    "Enables new customer-facing API feature scheduled for current release train.",
    "Prevents imminent certificate expiration affecting production authentication.",
]
CHANGE_PLANS = [
    "1. Verify backups 2. Drain node traffic 3. Apply change 4. Run smoke checks 5. Restore traffic.",
    "Execute Ansible playbook in 25% canary waves with 10-minute health-check soak between waves.",
    "Apply Terraform state update after peer review; validate metrics dashboard after each step.",
    "Switch active/passive pair to secondary, patch primary, fail back after replication catch-up.",
]
IMPL_PLANS = [
    "Run automated pipeline job deploy-prod-v2; monitor error budget < 0.1% for 30 minutes.",
    "Snapshot VM disks, install RPM updates, reboot sequentially, verify systemd services healthy.",
    "Push signed config artifact via GitOps controller; confirm checksum match on all replicas.",
    "Apply schema migration online using gh-ost with throttle thresholds enabled.",
]
TEST_PLANS = [
    "Execute synthetic transaction suite and verify P99 latency < 150ms and 0% 5xx responses.",
    "Run automated integration tests in staging plus post-deploy production health endpoints.",
    "Verify failover connectivity, TLS handshake, and replication lag < 1s across all regions.",
    "Confirm business owner sign-off on primary application and reporting workflows.",
]
RISK_ANALYSES = [
    "Low blast radius due to active-active redundancy; automated rollback completes within 5 min.",
    "Moderate risk during brief connection pool reset; mitigated via off-peak window execution.",
    "High visibility core service; dedicated on-call SRE and DBA standing by during window.",
    "Tested identically in staging mirror with zero regressions detected across load tests.",
]


# ---------------------------------------------------------------------------
# Fast Vectorized Primitives
# ---------------------------------------------------------------------------
def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = (x + np.uint64(0x9E3779B97F4A7C15))
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


class SysIdGenerator:
    """Bijective vectorized 32-char lowercase hex `sys_id` generator (zero collisions)."""

    def __init__(self, seed: int) -> None:
        self._seed_hi = np.uint64((seed * 0x517CC1B727220A95 + 0x123456789ABCDEF) & 0xFFFFFFFFFFFFFFFF)
        self._seed_lo = np.uint64((seed * 0x94D049BB133111EB + 0xFEDCBA987654321) & 0xFFFFFFFFFFFFFFFF)
        self._counter = 1

    def next_ids(self, n: int) -> pa.Array:
        if n == 0:
            return pa.array([], type=pa.string())
        idx = np.arange(self._counter, self._counter + n, dtype=np.uint64)
        self._counter += n
        hi64 = _splitmix64(idx ^ self._seed_hi)
        lo64 = _splitmix64((idx * np.uint64(0x9E3779B97F4A7C15)) ^ self._seed_lo)
        raw = np.empty((n, 2), dtype=np.uint64)
        raw[:, 0] = hi64
        raw[:, 1] = lo64
        b = raw.view(np.uint8)
        hex_u8 = np.empty((n, 32), dtype=np.uint8)
        hex_u8[:, 0::2] = HEX_LUT[b >> 4]
        hex_u8[:, 1::2] = HEX_LUT[b & 0x0F]
        offsets = np.arange(0, (n + 1) * 32, 32, dtype=np.int32)
        return pa.Array.from_buffers(
            pa.string(), n, [None, pa.py_buffer(offsets), pa.py_buffer(hex_u8.reshape(-1))]
        )


def make_numbers(prefix: bytes, start: int, n: int) -> pa.Array:
    nums = np.arange(start, start + n, dtype=np.int64)
    p = len(prefix)
    w = p + 7
    buf = np.empty((n, w), dtype=np.uint8)
    buf[:, :p] = np.frombuffer(prefix, dtype=np.uint8)
    rem = nums
    for d in range(w - 1, p - 1, -1):
        buf[:, d] = 48 + (rem % 10)
        rem = rem // 10
    offsets = np.arange(0, (n + 1) * w, w, dtype=np.int32)
    return pa.Array.from_buffers(pa.string(), n, [None, pa.py_buffer(offsets), pa.py_buffer(buf.reshape(-1))])


def make_indexed_names(prefix: str, n: int) -> pa.Array:
    return pa.array([f"{prefix}-{i:06d}" for i in range(1, n + 1)], type=pa.string())


def take_vocab(vocab: list[str], idx: np.ndarray) -> pa.Array:
    return pc.take(pa.array(vocab, type=pa.string()), pa.array(idx, type=pa.int32()))


def gen_increasing_ts(
    rng: np.random.Generator, row_idx: np.ndarray, counts: np.ndarray,
    t_lo: np.ndarray, t_hi: np.ndarray,
) -> np.ndarray:
    """Strictly increasing timestamps in [t_lo[r], max(t_hi[r], t_lo[r]+c+1)) per row."""
    m = len(row_idx)
    if m == 0:
        return np.empty(0, dtype=np.int64)
    offs = np.cumsum(counts, dtype=np.int64) - counts
    local_j = np.arange(m, dtype=np.int64) - np.repeat(offs, counts)
    c_rep = counts[row_idx].astype(np.int64)
    lo_r = t_lo[row_idx]
    span = np.maximum(t_hi[row_idx] - lo_r, c_rep + 1)
    slot_lo = lo_r + (local_j * span) // c_rep
    slot_hi = lo_r + ((local_j + 1) * span) // c_rep
    return rng.integers(slot_lo, np.maximum(slot_hi, slot_lo + 1), dtype=np.int64)


def mask_nullable(arr: pa.Array, keep_mask: np.ndarray) -> pa.Array:
    null_arr = pa.nulls(len(arr), type=arr.type)
    return pc.if_else(pa.array(keep_mask, type=pa.bool_()), arr, null_arr)


# ---------------------------------------------------------------------------
# Streaming Audit Writer & Per-Chunk Chain Builder
# ---------------------------------------------------------------------------
class AuditSink:
    """Streams chunks to `sys_audit.parquet`, `sys_audit_non_fk.parquet`, and per-table parquets."""

    def __init__(self, out_dir: Path, id_gen: SysIdGenerator) -> None:
        self.out_dir = out_dir
        self.id_gen = id_gen
        self.per_table_dir = out_dir / "audit_per_table"
        self.per_table_dir.mkdir(parents=True, exist_ok=True)
        self.full_path = out_dir / "sys_audit.parquet"
        self.non_fk_path = out_dir / "sys_audit_non_fk.parquet"
        self._full_w = pq.ParquetWriter(self.full_path, AUDIT_SCHEMA, compression="snappy")
        self._non_fk_w = pq.ParquetWriter(self.non_fk_path, AUDIT_SCHEMA, compression="snappy")
        self._per_tbl_w: dict[str, pq.ParquetWriter] = {}
        self.per_tbl_paths: dict[str, Path] = {}
        self.full_counts: dict[str, int] = {}
        self.non_fk_counts: dict[str, int] = {}

    def write_chunk(self, table_name: str, batch: pa.Table, fk_cols: set[str]) -> None:
        m = batch.num_rows
        if m == 0:
            return
        # Sort chunk chronologically by sys_created_on for realistic audit ordering
        order = np.argsort(batch["sys_created_on"].cast(pa.int64()).to_numpy(zero_copy_only=False), kind="mergesort")
        batch = batch.take(pa.array(order, type=pa.int32()))
        # Attach unique 32-hex sys_id column
        full_tbl = pa.table({
            "sys_id": self.id_gen.next_ids(m),
            "tablename": batch["tablename"],
            "documentid": batch["documentid"],
            "fieldname": batch["fieldname"],
            "oldvalue": batch["oldvalue"],
            "newvalue": batch["newvalue"],
            "sys_created_on": batch["sys_created_on"],
        }, schema=AUDIT_SCHEMA)
        self._full_w.write_table(full_tbl, row_group_size=RG_ROWS)
        self.full_counts[table_name] = self.full_counts.get(table_name, 0) + m

        if fk_cols:
            is_fk = pc.is_in(full_tbl["fieldname"], value_set=pa.array(sorted(fk_cols), type=pa.string()))
            non_fk_tbl = full_tbl.filter(pc.invert(is_fk))
        else:
            non_fk_tbl = full_tbl
        mn = non_fk_tbl.num_rows
        if mn > 0:
            self._non_fk_w.write_table(non_fk_tbl, row_group_size=RG_ROWS)
            self.non_fk_counts[table_name] = self.non_fk_counts.get(table_name, 0) + mn
            if table_name not in self._per_tbl_w:
                p = self.per_table_dir / f"{table_name}.parquet"
                self.per_tbl_paths[table_name] = p
                self._per_tbl_w[table_name] = pq.ParquetWriter(p, AUDIT_SCHEMA, compression="snappy")
            self._per_tbl_w[table_name].write_table(non_fk_tbl, row_group_size=RG_ROWS)

    def close(self) -> None:
        self._full_w.close()
        self._non_fk_w.close()
        for w in self._per_tbl_w.values():
            w.close()


class ChunkAuditBuilder:
    """Vectorized mutation chain builder (`latest` or `initial` base state) for one table chunk."""

    def __init__(self, table_name: str, pks: pa.Array, rng: np.random.Generator, base_state: str = "latest") -> None:
        self.table_name = table_name
        self.pks = pks
        self.n = len(pks)
        self.rng = rng
        self.base_state = base_state
        self._doc: list[pa.Array] = []
        self._fld: list[pa.Array] = []
        self._old: list[pa.Array] = []
        self._new: list[pa.Array] = []
        self._ts: list[pa.Array] = []

    def _append(self, col: str, row_idx: np.ndarray, old_s: pa.Array, new_s: pa.Array, ts_s: np.ndarray) -> None:
        m = len(row_idx)
        if m == 0:
            return
        self._doc.append(pc.take(self.pks, pa.array(row_idx, type=pa.int32())))
        self._fld.append(pc.take(pa.array([col], type=pa.string()), pa.array(np.zeros(m, dtype=np.int8))))
        self._old.append(old_s)
        self._new.append(new_s)
        self._ts.append(pa.array(ts_s, type=pa.timestamp("s")))

    def mutate_pool(
        self, col: str, v0_idx: np.ndarray, pool_pa: pa.Array, counts: np.ndarray,
        t_lo: np.ndarray, t_hi: np.ndarray,
    ) -> tuple[pa.Array, np.ndarray, np.ndarray]:
        """Mutate index into `pool_pa` with guaranteed `old != new`; returns (base_pa, row_idx, ts_s)."""
        pool_n = len(pool_pa)
        m = int(counts.sum())
        if m == 0 or pool_n < 2:
            return pc.take(pool_pa, pa.array(v0_idx, type=pa.int32())), np.empty(0, np.int32), np.empty(0, np.int64)
        row_idx = np.repeat(np.arange(self.n, dtype=np.int32), counts)
        steps = self.rng.integers(1, pool_n, size=m, dtype=np.int64)
        offs = np.cumsum(counts, dtype=np.int64) - counts
        cs = np.concatenate(([0], np.cumsum(steps, dtype=np.int64)))
        cum_in_row = cs[1:] - np.repeat(cs[offs], counts)
        new_idx = ((v0_idx[row_idx].astype(np.int64) + cum_in_row) % pool_n).astype(np.int32)
        is_first = np.r_[True, row_idx[1:] != row_idx[:-1]]
        prev_new = np.r_[0, new_idx[:-1]]
        old_idx = np.where(is_first, v0_idx[row_idx], prev_new).astype(np.int32)
        ts_s = gen_increasing_ts(self.rng, row_idx, counts, t_lo, t_hi)
        self._append(
            col, row_idx,
            pc.take(pool_pa, pa.array(old_idx, type=pa.int32())),
            pc.take(pool_pa, pa.array(new_idx, type=pa.int32())),
            ts_s,
        )
        if self.base_state == "initial":
            return pc.take(pool_pa, pa.array(v0_idx, type=pa.int32())), row_idx, ts_s
        latest_idx = v0_idx.copy()
        last_pos = np.flatnonzero(np.r_[row_idx[:-1] != row_idx[1:], True])
        latest_idx[row_idx[last_pos]] = new_idx[last_pos]
        return pc.take(pool_pa, pa.array(latest_idx, type=pa.int32())), row_idx, ts_s

    def mutate_pool_with_derived_bool(
        self,
        col: str,
        derived_col: str,
        v0_idx: np.ndarray,
        pool_pa: pa.Array,
        target_idx: int,
        counts: np.ndarray,
        t_lo: np.ndarray,
        t_hi: np.ndarray,
    ) -> tuple[pa.Array, pa.Array]:
        """Mutate `col` over `pool_pa` and emit synchronized audit events for `derived_col = (col == pool_pa[target_idx])`."""
        pool_n = len(pool_pa)
        m = int(counts.sum())
        if m == 0 or pool_n < 2:
            return (
                pc.take(pool_pa, pa.array(v0_idx, type=pa.int32())),
                pa.array(v0_idx == target_idx, type=pa.bool_()),
            )
        row_idx = np.repeat(np.arange(self.n, dtype=np.int32), counts)
        steps = self.rng.integers(1, pool_n, size=m, dtype=np.int64)
        offs = np.cumsum(counts, dtype=np.int64) - counts
        cs = np.concatenate(([0], np.cumsum(steps, dtype=np.int64)))
        cum_in_row = cs[1:] - np.repeat(cs[offs], counts)
        new_idx = ((v0_idx[row_idx].astype(np.int64) + cum_in_row) % pool_n).astype(np.int32)
        is_first = np.r_[True, row_idx[1:] != row_idx[:-1]]
        prev_new = np.r_[0, new_idx[:-1]]
        old_idx = np.where(is_first, v0_idx[row_idx], prev_new).astype(np.int32)
        ts_s = gen_increasing_ts(self.rng, row_idx, counts, t_lo, t_hi)
        self._append(
            col, row_idx,
            pc.take(pool_pa, pa.array(old_idx, type=pa.int32())),
            pc.take(pool_pa, pa.array(new_idx, type=pa.int32())),
            ts_s,
        )
        old_bool = old_idx == target_idx
        new_bool = new_idx == target_idx
        changed = old_bool != new_bool
        if np.any(changed):
            bool_str = pa.array(["false", "true"], type=pa.string())
            self._append(
                derived_col,
                row_idx[changed],
                pc.take(bool_str, pa.array(old_bool[changed].astype(np.int8))),
                pc.take(bool_str, pa.array(new_bool[changed].astype(np.int8))),
                ts_s[changed],
            )
        if self.base_state == "initial":
            return (
                pc.take(pool_pa, pa.array(v0_idx, type=pa.int32())),
                pa.array(v0_idx == target_idx, type=pa.bool_()),
            )
        latest_idx = v0_idx.copy()
        last_pos = np.flatnonzero(np.r_[row_idx[:-1] != row_idx[1:], True])
        latest_idx[row_idx[last_pos]] = new_idx[last_pos]
        return (
            pc.take(pool_pa, pa.array(latest_idx, type=pa.int32())),
            pa.array(latest_idx == target_idx, type=pa.bool_()),
        )

    def mutate_paths(
        self, col: str, vocab: list[str], paths: np.ndarray, path_ids: np.ndarray,
        counts: np.ndarray, t_lo: np.ndarray, t_hi: np.ndarray,
    ) -> pa.Array:
        """Mutate along structured state-machine paths; returns base_pa."""
        vocab_pa = pa.array(vocab, type=pa.string())
        m = int(counts.sum())
        if m == 0:
            return pc.take(vocab_pa, pa.array(paths[path_ids, 0], type=pa.int32()))
        row_idx = np.repeat(np.arange(self.n, dtype=np.int32), counts)
        offs = np.cumsum(counts, dtype=np.int64) - counts
        step_j = np.arange(m, dtype=np.int64) - np.repeat(offs, counts)
        pid_rep = path_ids[row_idx]
        old_idx = paths[pid_rep, step_j]
        new_idx = paths[pid_rep, step_j + 1]
        ts_s = gen_increasing_ts(self.rng, row_idx, counts, t_lo, t_hi)
        self._append(
            col, row_idx,
            pc.take(vocab_pa, pa.array(old_idx, type=pa.int32())),
            pc.take(vocab_pa, pa.array(new_idx, type=pa.int32())),
            ts_s,
        )
        if self.base_state == "initial":
            return pc.take(vocab_pa, pa.array(paths[path_ids, 0], type=pa.int32()))
        latest_idx = paths[path_ids, counts]
        return pc.take(vocab_pa, pa.array(latest_idx, type=pa.int32()))

    def mutate_counter_at(self, col: str, row_idx: np.ndarray, counts: np.ndarray, ts_s: np.ndarray) -> pa.Array:
        """Emit 0->1->...->k counter transitions at exact timestamps `ts_s`; returns base int32 pa.Array."""
        m = len(row_idx)
        if m > 0:
            offs = np.cumsum(counts, dtype=np.int64) - counts
            old_v = (np.arange(m, dtype=np.int64) - np.repeat(offs, counts)).astype(np.int32)
            new_v = old_v + 1
            self._append(
                col, row_idx,
                pa.array(old_v, type=pa.int32()).cast(pa.string()),
                pa.array(new_v, type=pa.int32()).cast(pa.string()),
                ts_s,
            )
        if self.base_state == "initial":
            return pa.array(np.zeros(self.n, dtype=np.int32), type=pa.int32())
        return pa.array(counts.astype(np.int32), type=pa.int32())

    def mutate_bool(
        self, col: str, v0: np.ndarray, counts: np.ndarray, t_lo: np.ndarray, t_hi: np.ndarray,
    ) -> pa.Array:
        m = int(counts.sum())
        if m == 0:
            return pa.array(v0, type=pa.bool_())
        row_idx = np.repeat(np.arange(self.n, dtype=np.int32), counts)
        offs = np.cumsum(counts, dtype=np.int64) - counts
        step_j = np.arange(m, dtype=np.int64) - np.repeat(offs, counts)
        old_b = v0[row_idx] ^ ((step_j & 1) == 1)
        new_b = ~old_b
        ts_s = gen_increasing_ts(self.rng, row_idx, counts, t_lo, t_hi)
        self._append(
            col, row_idx,
            pa.array(old_b, type=pa.bool_()).cast(pa.string()),
            pa.array(new_b, type=pa.bool_()).cast(pa.string()),
            ts_s,
        )
        if self.base_state == "initial":
            return pa.array(v0, type=pa.bool_())
        return pa.array(v0 ^ ((counts & 1) == 1), type=pa.bool_())

    def mutate_bool_once_at(self, col: str, v0: np.ndarray, mask: np.ndarray, ts_at: np.ndarray) -> pa.Array:
        row_idx = np.flatnonzero(mask).astype(np.int32)
        if len(row_idx) > 0:
            old_b = v0[row_idx]
            new_b = ~old_b
            self._append(
                col, row_idx,
                pa.array(old_b, type=pa.bool_()).cast(pa.string()),
                pa.array(new_b, type=pa.bool_()).cast(pa.string()),
                ts_at[row_idx],
            )
        if self.base_state == "initial":
            return pa.array(v0, type=pa.bool_())
        return pa.array(v0 ^ mask, type=pa.bool_())

    def mutate_null_to_val_once(
        self, col: str, mask: np.ndarray, vals_pa: pa.Array, ts_at: np.ndarray,
    ) -> pa.Array:
        """Rows with `mask=True` transition null -> vals_pa[r] at `ts_at[r]`; others stay null."""
        row_idx = np.flatnonzero(mask).astype(np.int32)
        if len(row_idx) > 0:
            new_typed = pc.take(vals_pa, pa.array(row_idx, type=pa.int32()))
            new_s = new_typed if pa.types.is_string(new_typed.type) else new_typed.cast(pa.string())
            self._append(col, row_idx, pa.nulls(len(row_idx), type=pa.string()), new_s, ts_at[row_idx])
        if self.base_state == "initial":
            return pa.nulls(self.n, type=vals_pa.type)
        return mask_nullable(vals_pa, mask)

    def mutate_ts_to_audit_time(
        self, col: str, v0_ts: np.ndarray, counts: np.ndarray, t_lo: np.ndarray, t_hi: np.ndarray,
    ) -> pa.Array:
        """Each update sets column to the audit timestamp itself (e.g., `conflict_last_run`)."""
        m = int(counts.sum())
        if m == 0:
            return pa.array(v0_ts, type=pa.timestamp("s"))
        row_idx = np.repeat(np.arange(self.n, dtype=np.int32), counts)
        ts_s = gen_increasing_ts(self.rng, row_idx, counts, np.maximum(t_lo, v0_ts + 60), t_hi)
        is_first = np.r_[True, row_idx[1:] != row_idx[:-1]]
        old_ts = np.where(is_first, v0_ts[row_idx], np.r_[0, ts_s[:-1]])
        self._append(
            col, row_idx,
            pa.array(old_ts, type=pa.timestamp("s")).cast(pa.string()),
            pa.array(ts_s, type=pa.timestamp("s")).cast(pa.string()),
            ts_s,
        )
        if self.base_state == "initial":
            return pa.array(v0_ts, type=pa.timestamp("s"))
        latest = v0_ts.copy()
        last_pos = np.flatnonzero(np.r_[row_idx[:-1] != row_idx[1:], True])
        latest[row_idx[last_pos]] = ts_s[last_pos]
        return pa.array(latest, type=pa.timestamp("s"))

    def mutate_ts_shift(
        self, col: str, v0_ts: np.ndarray, counts: np.ndarray, t_lo: np.ndarray, t_hi: np.ndarray,
    ) -> pa.Array:
        """Mutate planned schedule timestamp (start_date/end_date) by +1..5 days per revision."""
        m = int(counts.sum())
        if m == 0:
            return pa.array(v0_ts, type=pa.timestamp("s"))
        row_idx = np.repeat(np.arange(self.n, dtype=np.int32), counts)
        deltas = self.rng.integers(1, 6, size=m, dtype=np.int64) * 86_400
        offs = np.cumsum(counts, dtype=np.int64) - counts
        cs = np.concatenate(([0], np.cumsum(deltas, dtype=np.int64)))
        cum_d = cs[1:] - np.repeat(cs[offs], counts)
        new_ts = v0_ts[row_idx] + cum_d
        is_first = np.r_[True, row_idx[1:] != row_idx[:-1]]
        old_ts = np.where(is_first, v0_ts[row_idx], np.r_[0, new_ts[:-1]])
        ts_s = gen_increasing_ts(self.rng, row_idx, counts, t_lo, t_hi)
        self._append(
            col, row_idx,
            pa.array(old_ts, type=pa.timestamp("s")).cast(pa.string()),
            pa.array(new_ts, type=pa.timestamp("s")).cast(pa.string()),
            ts_s,
        )
        if self.base_state == "initial":
            return pa.array(v0_ts, type=pa.timestamp("s"))
        latest = v0_ts.copy()
        last_pos = np.flatnonzero(np.r_[row_idx[:-1] != row_idx[1:], True])
        latest[row_idx[last_pos]] = new_ts[last_pos]
        return pa.array(latest, type=pa.timestamp("s"))

    def mutate_ts_pair_shift(
        self,
        col_a: str,
        col_b: str,
        v0_a: np.ndarray,
        v0_b: np.ndarray,
        counts: np.ndarray,
        t_lo: np.ndarray,
        t_hi: np.ndarray,
    ) -> tuple[pa.Array, pa.Array]:
        """Mutate paired schedule timestamps together so `col_b >= col_a` at every revision."""
        m = int(counts.sum())
        if m == 0:
            return pa.array(v0_a, type=pa.timestamp("s")), pa.array(v0_b, type=pa.timestamp("s"))
        row_idx = np.repeat(np.arange(self.n, dtype=np.int32), counts)
        deltas = self.rng.integers(1, 6, size=m, dtype=np.int64) * 86_400
        offs = np.cumsum(counts, dtype=np.int64) - counts
        cs = np.concatenate(([0], np.cumsum(deltas, dtype=np.int64)))
        cum_d = cs[1:] - np.repeat(cs[offs], counts)
        new_a = v0_a[row_idx] + cum_d
        new_b = v0_b[row_idx] + cum_d
        is_first = np.r_[True, row_idx[1:] != row_idx[:-1]]
        old_a = np.where(is_first, v0_a[row_idx], np.r_[0, new_a[:-1]])
        old_b = np.where(is_first, v0_b[row_idx], np.r_[0, new_b[:-1]])
        ts_s = gen_increasing_ts(self.rng, row_idx, counts, t_lo, t_hi)
        self._append(
            col_a, row_idx,
            pa.array(old_a, type=pa.timestamp("s")).cast(pa.string()),
            pa.array(new_a, type=pa.timestamp("s")).cast(pa.string()),
            ts_s,
        )
        self._append(
            col_b, row_idx,
            pa.array(old_b, type=pa.timestamp("s")).cast(pa.string()),
            pa.array(new_b, type=pa.timestamp("s")).cast(pa.string()),
            ts_s,
        )
        if self.base_state == "initial":
            return pa.array(v0_a, type=pa.timestamp("s")), pa.array(v0_b, type=pa.timestamp("s"))
        latest_a = v0_a.copy()
        latest_b = v0_b.copy()
        last_pos = np.flatnonzero(np.r_[row_idx[:-1] != row_idx[1:], True])
        latest_a[row_idx[last_pos]] = new_a[last_pos]
        latest_b[row_idx[last_pos]] = new_b[last_pos]
        return pa.array(latest_a, type=pa.timestamp("s")), pa.array(latest_b, type=pa.timestamp("s"))

    def to_table(self) -> pa.Table:
        if not self._doc:
            return pa.table({
                "tablename": pa.array([], pa.string()), "documentid": pa.array([], pa.string()),
                "fieldname": pa.array([], pa.string()), "oldvalue": pa.array([], pa.string()),
                "newvalue": pa.array([], pa.string()), "sys_created_on": pa.array([], pa.timestamp("s")),
            })
        doc = pa.concat_arrays(self._doc)
        m = len(doc)
        return pa.table({
            "tablename": pc.take(pa.array([self.table_name], pa.string()), pa.array(np.zeros(m, dtype=np.int8))),
            "documentid": doc,
            "fieldname": pa.concat_arrays(self._fld),
            "oldvalue": pa.concat_arrays(self._old),
            "newvalue": pa.concat_arrays(self._new),
            "sys_created_on": pa.concat_arrays(self._ts),
        })


# ---------------------------------------------------------------------------
# DiskGraph Config & History Spec Builders
# ---------------------------------------------------------------------------
def _col(name: str, dtype: str, stype: str) -> dict[str, str]:
    return {"name": name, "ingested_dtype": dtype, "semantic_type": stype}


def _fk(
    src_table: str, src_col: str, dst_table: str,
    table_ct: dict[str, str | None],
) -> dict[str, Any]:
    spec: dict[str, Any] = {"src_column": src_col, "dst_table": dst_table}
    if table_ct.get(dst_table):
        spec["forward"] = {"time": {"table": dst_table, "column": table_ct[dst_table], "unit": "s"}}
    if table_ct.get(src_table):
        spec["reverse"] = {"time": {"table": src_table, "column": table_ct[src_table], "unit": "s"}}
    return spec


def build_config_json(
    out_dir: Path, scale: int, table_paths: dict[str, Path],
) -> tuple[dict[str, Any], dict[str, set[str]]]:
    table_ct: dict[str, str | None] = {
        "cmdb_ci": "install_date",
        "change_request": "sys_created_on",
        "change_task": "sys_created_on",
        "conflict": "sys_created_on",
        "incident": "sys_created_on",
    }
    schema_defs: list[tuple[str, list[dict[str, str]], list[tuple[str, str]]]] = [
        ("cmn_location", [
            _col("sys_id", "string", "id"), _col("name", "string", "categorical"),
            _col("country", "string", "categorical"), _col("region", "string", "categorical"),
        ], []),
        ("core_company", [
            _col("sys_id", "string", "id"), _col("name", "string", "categorical"),
            _col("manufacturer", "bool", "categorical"), _col("vendor", "bool", "categorical"),
        ], []),
        ("sys_user_group", [
            _col("sys_id", "string", "id"), _col("name", "string", "categorical"),
            _col("department", "string", "categorical"), _col("active", "bool", "categorical"),
        ], []),
        ("sys_user", [
            _col("sys_id", "string", "id"), _col("user_name", "string", "text"),
            _col("name", "string", "text"), _col("department", "string", "categorical"),
            _col("location", "string", "id"), _col("active", "bool", "categorical"),
        ], [("location", "cmn_location")]),
        ("sys_user_grmember", [
            _col("sys_id", "string", "id"), _col("user_sys_id", "string", "id"),
            _col("group_sys_id", "string", "id"),
        ], [("user_sys_id", "sys_user"), ("group_sys_id", "sys_user_group")]),
        ("cmdb_model", [
            _col("sys_id", "string", "id"), _col("name", "string", "categorical"),
            _col("manufacturer", "string", "id"), _col("sys_class_name", "string", "categorical"),
        ], [("manufacturer", "core_company")]),
        ("cmdb_ci", [
            _col("sys_id", "string", "id"), _col("name", "string", "text"),
            _col("sys_class_name", "string", "categorical"), _col("model_id", "string", "id"),
            _col("manufacturer", "string", "id"), _col("install_status", "string", "categorical"),
            _col("operational_status", "string", "categorical"), _col("environment", "string", "categorical"),
            _col("production_system", "bool", "categorical"), _col("location", "string", "id"),
            _col("install_date", "timestamp", "timestamp"), _col("active", "bool", "categorical"),
        ], [("model_id", "cmdb_model"), ("manufacturer", "core_company"), ("location", "cmn_location")]),
        ("cmdb_ci_appl", [
            _col("sys_id", "string", "id"), _col("name", "string", "text"),
            _col("owned_by", "string", "id"), _col("active", "bool", "categorical"),
        ], [("owned_by", "sys_user")]),
        ("cmdb_ci_service_business", [
            _col("sys_id", "string", "id"), _col("name", "string", "text"),
            _col("business_criticality", "string", "categorical"), _col("tier", "string", "categorical"),
            _col("used_for", "string", "categorical"), _col("location", "string", "id"),
            _col("vendor", "string", "id"), _col("owned_by", "string", "id"),
            _col("active", "bool", "categorical"),
        ], [("location", "cmn_location"), ("vendor", "core_company"), ("owned_by", "sys_user")]),
        ("cmdb_rel_type", [
            _col("sys_id", "string", "id"), _col("name", "string", "categorical"),
        ], []),
        ("cmdb_rel_ci", [
            _col("sys_id", "string", "id"), _col("parent", "string", "id"),
            _col("child", "string", "id"), _col("type", "string", "id"),
        ], [("parent", "cmdb_ci"), ("child", "cmdb_ci"), ("type", "cmdb_rel_type")]),
        ("chg_model", [
            _col("sys_id", "string", "id"), _col("name", "string", "categorical"),
            _col("description", "string", "text"),
        ], []),
        ("cmn_schedule", [
            _col("sys_id", "string", "id"), _col("name", "string", "categorical"),
            _col("description", "string", "text"),
        ], []),
        ("cmn_schedule_span", [
            _col("sys_id", "string", "id"), _col("schedule", "string", "id"),
            _col("start_date", "date", "timestamp"), _col("end_date", "date", "timestamp"),
            _col("type", "string", "categorical"), _col("name", "string", "categorical"),
        ], [("schedule", "cmn_schedule")]),
        ("fiscal_calendar", [
            _col("sys_id", "string", "id"), _col("fiscal_year", "int32", "numerical"),
            _col("fiscal_quarter", "string", "categorical"), _col("quarter_start", "date", "timestamp"),
            _col("quarter_end", "date", "timestamp"), _col("last_2_weeks_start", "date", "timestamp"),
        ], []),
        ("change_request", [
            _col("sys_id", "string", "id"), _col("number", "string", "text"),
            _col("sys_created_on", "timestamp", "timestamp"), _col("type", "string", "categorical"),
            _col("chg_model", "string", "id"), _col("category", "string", "categorical"),
            _col("subcategory", "string", "categorical"), _col("impact", "string", "categorical"),
            _col("urgency", "string", "categorical"), _col("priority", "string", "categorical"),
            _col("risk", "string", "categorical"), _col("reason", "string", "categorical"),
            _col("scope", "string", "categorical"), _col("state", "string", "categorical"),
            _col("close_code", "string", "categorical"), _col("short_description", "string", "text"),
            _col("description", "string", "text"), _col("justification", "string", "text"),
            _col("change_plan", "string", "text"), _col("implementation_plan", "string", "text"),
            _col("test_plan", "string", "text"), _col("risk_impact_analysis", "string", "text"),
            _col("cmdb_ci", "string", "id"), _col("business_service", "string", "id"),
            _col("assignment_group", "string", "id"), _col("assigned_to", "string", "id"),
            _col("requested_by", "string", "id"), _col("opened_by", "string", "id"),
            _col("start_date", "timestamp", "timestamp"), _col("end_date", "timestamp", "timestamp"),
            _col("work_start", "timestamp", "timestamp"), _col("work_end", "timestamp", "timestamp"),
            _col("reassignment_count", "int32", "numerical"), _col("conflict_status", "string", "categorical"),
            _col("conflict_last_run", "timestamp", "timestamp"),
            _col("production_system", "bool", "categorical"),
            _col("outside_maintenance_schedule", "bool", "categorical"),
            _col("active", "bool", "categorical"),
        ], [
            ("chg_model", "chg_model"), ("cmdb_ci", "cmdb_ci"),
            ("business_service", "cmdb_ci_service_business"), ("assignment_group", "sys_user_group"),
            ("assigned_to", "sys_user"), ("requested_by", "sys_user"), ("opened_by", "sys_user"),
        ]),
        ("change_task", [
            _col("sys_id", "string", "id"), _col("number", "string", "text"),
            _col("change_request", "string", "id"), _col("task_type", "string", "categorical"),
            _col("state", "string", "categorical"), _col("assignment_group", "string", "id"),
            _col("assigned_to", "string", "id"), _col("sys_created_on", "timestamp", "timestamp"),
        ], [("change_request", "change_request"), ("assignment_group", "sys_user_group"), ("assigned_to", "sys_user")]),
        ("task_ci", [
            _col("sys_id", "string", "id"), _col("task", "string", "id"), _col("ci_item", "string", "id"),
        ], [("task", "change_request"), ("ci_item", "cmdb_ci")]),
        ("task_cmdb_ci_service", [
            _col("sys_id", "string", "id"), _col("task", "string", "id"), _col("cmdb_ci_service", "string", "id"),
        ], [("task", "change_request"), ("cmdb_ci_service", "cmdb_ci_service_business")]),
        ("conflict", [
            _col("sys_id", "string", "id"), _col("change_request", "string", "id"),
            _col("conflicting_change", "string", "id"), _col("conflict_type", "string", "categorical"),
            _col("sys_created_on", "timestamp", "timestamp"),
        ], [("change_request", "change_request"), ("conflicting_change", "change_request")]),
        ("incident", [
            _col("sys_id", "string", "id"), _col("number", "string", "text"),
            _col("sys_created_on", "timestamp", "timestamp"), _col("opened_at", "timestamp", "timestamp"),
            _col("resolved_at", "timestamp", "timestamp"), _col("closed_at", "timestamp", "timestamp"),
            _col("state", "string", "categorical"), _col("priority", "string", "categorical"),
            _col("impact", "string", "categorical"), _col("urgency", "string", "categorical"),
            _col("category", "string", "categorical"), _col("cmdb_ci", "string", "id"),
            _col("business_service", "string", "id"), _col("assignment_group", "string", "id"),
            _col("assigned_to", "string", "id"), _col("caller_id", "string", "id"),
            _col("major_incident", "bool", "categorical"), _col("caused_by_change", "string", "id"),
            _col("reassignment_count", "int32", "numerical"), _col("reopen_count", "bool", "categorical"),
        ], [
            ("cmdb_ci", "cmdb_ci"), ("business_service", "cmdb_ci_service_business"),
            ("assignment_group", "sys_user_group"), ("assigned_to", "sys_user"),
            ("caller_id", "sys_user"), ("caused_by_change", "change_request"),
        ]),
    ]
    tables_cfg = []
    fk_map: dict[str, set[str]] = {}
    for name, cols, fks in schema_defs:
        fk_map[name] = {c for c, _ in fks}
        entry: dict[str, Any] = {
            "name": name,
            "primary_key": "sys_id",
            "columns": cols,
            "source": {"type": "parquet", "paths": [str(table_paths[name].resolve())]},
        }
        if table_ct.get(name):
            entry["create_time"] = table_ct[name]
        if fks:
            entry["fkeys"] = [_fk(name, sc, dt, table_ct) for sc, dt in fks]
        tables_cfg.append(entry)
    cfg = {
        "dataset_name": f"itsm_cfp_scale{scale}",
        "timestamp_unit": "seconds",
        "num_shards": 4 if scale <= 1 else 8,
        "tables": tables_cfg,
    }
    return cfg, fk_map


# ---------------------------------------------------------------------------
# Dataset Generator
# ---------------------------------------------------------------------------
def _rare_counts(rng: np.random.Generator, n: int, frac: float, hi: int = 3) -> np.ndarray:
    c = np.zeros(n, dtype=np.int32)
    m = rng.random(n) < frac
    c[m] = rng.integers(1, hi + 1, size=int(m.sum()), dtype=np.int32)
    return c


def generate_dataset(out_dir: Path, scale: int, seed: int, base_state: str = "latest") -> dict[str, Any]:
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    id_gen = SysIdGenerator(seed)
    tbl_dir = out_dir / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    table_paths: dict[str, Path] = {}
    row_counts: dict[str, int] = {}

    def save_tbl(name: str, tbl: pa.Table) -> Path:
        p = tbl_dir / f"{name}.parquet"
        pq.write_table(tbl, p, compression="snappy", row_group_size=RG_ROWS)
        table_paths[name] = p
        row_counts[name] = tbl.num_rows
        return p

    # Pre-register paths to get exact FK map for AuditSink
    all_names = [
        "cmn_location", "core_company", "sys_user_group", "sys_user", "sys_user_grmember",
        "cmdb_model", "cmdb_ci", "cmdb_ci_appl", "cmdb_ci_service_business", "cmdb_rel_type",
        "cmdb_rel_ci", "chg_model", "cmn_schedule", "cmn_schedule_span", "fiscal_calendar",
        "change_request", "change_task", "task_ci", "task_cmdb_ci_service", "conflict", "incident",
    ]
    for nm in all_names:
        table_paths[nm] = tbl_dir / f"{nm}.parquet"
    cfg, fk_map = build_config_json(out_dir, scale, table_paths)
    sink = AuditSink(out_dir, id_gen)

    # ---- 1. cmn_location ----
    n_loc = 120 * max(1, min(scale, 5))
    loc_ids = id_gen.next_ids(n_loc)
    save_tbl("cmn_location", pa.table({
        "sys_id": loc_ids,
        "name": make_indexed_names("DC-LOC", n_loc),
        "country": take_vocab(COUNTRIES, rng.integers(0, len(COUNTRIES), n_loc, dtype=np.int32)),
        "region": take_vocab(REGIONS, rng.integers(0, len(REGIONS), n_loc, dtype=np.int32)),
    }))

    # ---- 2. core_company (rare audit) ----
    n_comp = 300 * scale
    comp_ids = id_gen.next_ids(n_comp)
    ab = ChunkAuditBuilder("core_company", comp_ids, rng, base_state)
    t_lo = np.full(n_comp, CHG_CREATE_LO, np.int64)
    t_hi = np.full(n_comp, AUDIT_HORIZON, np.int64)
    comp_mfr = ab.mutate_bool("manufacturer", rng.random(n_comp) < 0.45, _rare_counts(rng, n_comp, 0.06, 2), t_lo, t_hi)
    comp_vnd = ab.mutate_bool("vendor", rng.random(n_comp) < 0.70, _rare_counts(rng, n_comp, 0.06, 2), t_lo, t_hi)
    sink.write_chunk("core_company", ab.to_table(), fk_map["core_company"])
    save_tbl("core_company", pa.table({
        "sys_id": comp_ids, "name": make_indexed_names("Company", n_comp),
        "manufacturer": comp_mfr, "vendor": comp_vnd,
    }))

    # ---- 3. sys_user_group (rare audit) ----
    n_grp = 250 * scale
    grp_ids = id_gen.next_ids(n_grp)
    ab = ChunkAuditBuilder("sys_user_group", grp_ids, rng, base_state)
    t_lo, t_hi = np.full(n_grp, CHG_CREATE_LO, np.int64), np.full(n_grp, AUDIT_HORIZON, np.int64)
    dept_pa = pa.array(DEPARTMENTS, pa.string())
    grp_dept, _, _ = ab.mutate_pool("department", rng.integers(0, len(DEPARTMENTS), n_grp, np.int32), dept_pa, _rare_counts(rng, n_grp, 0.08, 2), t_lo, t_hi)
    grp_act = ab.mutate_bool("active", rng.random(n_grp) < 0.94, _rare_counts(rng, n_grp, 0.06, 2), t_lo, t_hi)
    sink.write_chunk("sys_user_group", ab.to_table(), fk_map["sys_user_group"])
    save_tbl("sys_user_group", pa.table({
        "sys_id": grp_ids, "name": make_indexed_names("ITSM-GRP", n_grp),
        "department": grp_dept, "active": grp_act,
    }))

    # ---- 4. sys_user (rare audit) ----
    n_usr = 3_000 * scale
    usr_ids = id_gen.next_ids(n_usr)
    ab = ChunkAuditBuilder("sys_user", usr_ids, rng, base_state)
    t_lo, t_hi = np.full(n_usr, CHG_CREATE_LO, np.int64), np.full(n_usr, AUDIT_HORIZON, np.int64)
    usr_dept, _, _ = ab.mutate_pool("department", rng.integers(0, len(DEPARTMENTS), n_usr, np.int32), dept_pa, _rare_counts(rng, n_usr, 0.06, 2), t_lo, t_hi)
    usr_loc, _, _ = ab.mutate_pool("location", rng.integers(0, n_loc, n_usr, np.int32), loc_ids, _rare_counts(rng, n_usr, 0.05, 2), t_lo, t_hi)
    usr_act = ab.mutate_bool("active", rng.random(n_usr) < 0.92, _rare_counts(rng, n_usr, 0.05, 2), t_lo, t_hi)
    sink.write_chunk("sys_user", ab.to_table(), fk_map["sys_user"])
    save_tbl("sys_user", pa.table({
        "sys_id": usr_ids,
        "user_name": make_indexed_names("user", n_usr),
        "name": make_indexed_names("Engineer", n_usr),
        "department": usr_dept, "location": usr_loc, "active": usr_act,
    }))

    # ---- 5. sys_user_grmember ----
    n_gm = 6_000 * scale
    save_tbl("sys_user_grmember", pa.table({
        "sys_id": id_gen.next_ids(n_gm),
        "user_sys_id": pc.take(usr_ids, pa.array(rng.integers(0, n_usr, n_gm, np.int32))),
        "group_sys_id": pc.take(grp_ids, pa.array(rng.integers(0, n_grp, n_gm, np.int32))),
    }))

    # ---- 6. cmdb_model (rare audit) ----
    n_mod = 500 * scale
    mod_ids = id_gen.next_ids(n_mod)
    ci_cls_pa = pa.array(CI_CLASSES, pa.string())
    ab = ChunkAuditBuilder("cmdb_model", mod_ids, rng, base_state)
    t_lo, t_hi = np.full(n_mod, CHG_CREATE_LO, np.int64), np.full(n_mod, AUDIT_HORIZON, np.int64)
    mod_mfr, _, _ = ab.mutate_pool("manufacturer", rng.integers(0, n_comp, n_mod, np.int32), comp_ids, _rare_counts(rng, n_mod, 0.05, 2), t_lo, t_hi)
    mod_cls, _, _ = ab.mutate_pool("sys_class_name", rng.integers(0, len(CI_CLASSES), n_mod, np.int32), ci_cls_pa, _rare_counts(rng, n_mod, 0.06, 2), t_lo, t_hi)
    sink.write_chunk("cmdb_model", ab.to_table(), fk_map["cmdb_model"])
    save_tbl("cmdb_model", pa.table({
        "sys_id": mod_ids, "name": make_indexed_names("HW-Model", n_mod),
        "manufacturer": mod_mfr, "sys_class_name": mod_cls,
    }))

    # ---- 7. cmdb_ci (create_time = install_date; heavy operational_status flips!) ----
    n_ci = 10_000 * scale
    ci_ids = id_gen.next_ids(n_ci)
    ci_inst_s = rng.integers(CI_INSTALL_LO, CI_INSTALL_HI, n_ci, dtype=np.int64)
    ab = ChunkAuditBuilder("cmdb_ci", ci_ids, rng, base_state)
    t_lo = np.maximum(ci_inst_s + 86_400, CHG_CREATE_LO)
    t_hi = np.full(n_ci, AUDIT_HORIZON, np.int64)
    op_counts = rng.integers(8, 21, n_ci, dtype=np.int32)
    ci_op, _, _ = ab.mutate_pool("operational_status", rng.integers(0, len(OP_STATUSES), n_ci, np.int32), pa.array(OP_STATUSES, pa.string()), op_counts, t_lo, t_hi)
    ci_is, _, _ = ab.mutate_pool("install_status", rng.integers(0, len(INSTALL_STATUSES), n_ci, np.int32), pa.array(INSTALL_STATUSES, pa.string()), _rare_counts(rng, n_ci, 0.07, 2), t_lo, t_hi)
    ci_env, ci_prod = ab.mutate_pool_with_derived_bool(
        "environment",
        "production_system",
        rng.integers(0, len(ENVIRONMENTS), n_ci, np.int32),
        pa.array(ENVIRONMENTS, pa.string()),
        ENVIRONMENTS.index("Production"),
        _rare_counts(rng, n_ci, 0.06, 2),
        t_lo,
        t_hi,
    )
    ci_act = ab.mutate_bool("active", rng.random(n_ci) < 0.93, _rare_counts(rng, n_ci, 0.07, 2), t_lo, t_hi)
    ci_loc, _, _ = ab.mutate_pool("location", rng.integers(0, n_loc, n_ci, np.int32), loc_ids, _rare_counts(rng, n_ci, 0.06, 2), t_lo, t_hi)
    sink.write_chunk("cmdb_ci", ab.to_table(), fk_map["cmdb_ci"])
    save_tbl("cmdb_ci", pa.table({
        "sys_id": ci_ids, "name": make_indexed_names("ci-host", n_ci),
        "sys_class_name": pc.take(ci_cls_pa, pa.array(rng.integers(0, len(CI_CLASSES), n_ci, np.int32))),
        "model_id": pc.take(mod_ids, pa.array(rng.integers(0, n_mod, n_ci, np.int32))),
        "manufacturer": pc.take(comp_ids, pa.array(rng.integers(0, n_comp, n_ci, np.int32))),
        "install_status": ci_is, "operational_status": ci_op, "environment": ci_env,
        "production_system": ci_prod, "location": ci_loc,
        "install_date": pa.array(ci_inst_s, type=pa.timestamp("s")), "active": ci_act,
    }))

    # ---- 8. cmdb_ci_appl (rare audit) ----
    n_app = 1_500 * scale
    app_ids = id_gen.next_ids(n_app)
    ab = ChunkAuditBuilder("cmdb_ci_appl", app_ids, rng, base_state)
    t_lo, t_hi = np.full(n_app, CHG_CREATE_LO, np.int64), np.full(n_app, AUDIT_HORIZON, np.int64)
    app_own, _, _ = ab.mutate_pool("owned_by", rng.integers(0, n_usr, n_app, np.int32), usr_ids, _rare_counts(rng, n_app, 0.08, 2), t_lo, t_hi)
    app_act = ab.mutate_bool("active", rng.random(n_app) < 0.94, _rare_counts(rng, n_app, 0.06, 2), t_lo, t_hi)
    sink.write_chunk("cmdb_ci_appl", ab.to_table(), fk_map["cmdb_ci_appl"])
    save_tbl("cmdb_ci_appl", pa.table({
        "sys_id": app_ids, "name": make_indexed_names("App", n_app),
        "owned_by": app_own, "active": app_act,
    }))

    # ---- 9. cmdb_ci_service_business (vendor ~60% null + rare audit) ----
    n_svc = 800 * scale
    svc_ids = id_gen.next_ids(n_svc)
    ab = ChunkAuditBuilder("cmdb_ci_service_business", svc_ids, rng, base_state)
    t_lo, t_hi = np.full(n_svc, CHG_CREATE_LO, np.int64), np.full(n_svc, AUDIT_HORIZON, np.int64)
    svc_crit, _, _ = ab.mutate_pool("business_criticality", rng.integers(0, len(CRIT_LEVELS), n_svc, np.int32), pa.array(CRIT_LEVELS, pa.string()), _rare_counts(rng, n_svc, 0.07, 2), t_lo, t_hi)
    svc_tier, _, _ = ab.mutate_pool("tier", rng.integers(0, len(TIERS), n_svc, np.int32), pa.array(TIERS, pa.string()), _rare_counts(rng, n_svc, 0.06, 2), t_lo, t_hi)
    svc_uf, _, _ = ab.mutate_pool("used_for", rng.integers(0, len(USED_FOR), n_svc, np.int32), pa.array(USED_FOR, pa.string()), _rare_counts(rng, n_svc, 0.05, 2), t_lo, t_hi)
    svc_loc, _, _ = ab.mutate_pool("location", rng.integers(0, n_loc, n_svc, np.int32), loc_ids, _rare_counts(rng, n_svc, 0.05, 2), t_lo, t_hi)
    svc_own, _, _ = ab.mutate_pool("owned_by", rng.integers(0, n_usr, n_svc, np.int32), usr_ids, _rare_counts(rng, n_svc, 0.08, 2), t_lo, t_hi)
    svc_act = ab.mutate_bool("active", rng.random(n_svc) < 0.95, _rare_counts(rng, n_svc, 0.05, 2), t_lo, t_hi)
    sink.write_chunk("cmdb_ci_service_business", ab.to_table(), fk_map["cmdb_ci_service_business"])
    has_vendor = rng.random(n_svc) >= 0.60  # ~60% null
    svc_vnd = mask_nullable(pc.take(comp_ids, pa.array(rng.integers(0, n_comp, n_svc, np.int32))), has_vendor)
    save_tbl("cmdb_ci_service_business", pa.table({
        "sys_id": svc_ids, "name": make_indexed_names("BizService", n_svc),
        "business_criticality": svc_crit, "tier": svc_tier, "used_for": svc_uf,
        "location": svc_loc, "vendor": svc_vnd, "owned_by": svc_own, "active": svc_act,
    }))

    # ---- 10-15. Static Reference Tables ----
    rel_type_ids = id_gen.next_ids(len(REL_TYPES))
    save_tbl("cmdb_rel_type", pa.table({"sys_id": rel_type_ids, "name": pa.array(REL_TYPES, pa.string())}))

    n_rel = 25_000 * scale
    par_i = rng.integers(0, n_ci, n_rel, np.int32)
    chd_i = (par_i + rng.integers(1, n_ci, n_rel, np.int32)) % n_ci
    save_tbl("cmdb_rel_ci", pa.table({
        "sys_id": id_gen.next_ids(n_rel),
        "parent": pc.take(ci_ids, pa.array(par_i)),
        "child": pc.take(ci_ids, pa.array(chd_i)),
        "type": pc.take(rel_type_ids, pa.array(rng.integers(0, len(REL_TYPES), n_rel, np.int32))),
    }))

    chg_mod_ids = id_gen.next_ids(len(CHG_MODELS))
    save_tbl("chg_model", pa.table({
        "sys_id": chg_mod_ids,
        "name": pa.array([m[0] for m in CHG_MODELS], pa.string()),
        "description": pa.array([m[1] for m in CHG_MODELS], pa.string()),
    }))

    sched_ids = id_gen.next_ids(len(SCHEDULES))
    save_tbl("cmn_schedule", pa.table({
        "sys_id": sched_ids,
        "name": pa.array([s[0] for s in SCHEDULES], pa.string()),
        "description": pa.array([s[1] for s in SCHEDULES], pa.string()),
    }))

    n_spans = len(SCHEDULES) * 20
    s_base = date(2023, 1, 1)
    sp_start = [s_base + timedelta(days=int(d)) for d in rng.integers(0, 1000, n_spans)]
    sp_end = [d + timedelta(days=int(w)) for d, w in zip(sp_start, rng.integers(1, 15, n_spans))]
    save_tbl("cmn_schedule_span", pa.table({
        "sys_id": id_gen.next_ids(n_spans),
        "schedule": pc.take(sched_ids, pa.array(np.repeat(np.arange(len(SCHEDULES), dtype=np.int32), 20))),
        "start_date": pa.array(sp_start, pa.date32()),
        "end_date": pa.array(sp_end, pa.date32()),
        "type": take_vocab(["maintenance", "blackout", "freeze", "cab"], rng.integers(0, 4, n_spans, np.int32)),
        "name": make_indexed_names("Span", n_spans),
    }))

    fy_years, fy_q, q_s, q_e, l2w = [], [], [], [], []
    for y in range(2022, 2027):
        for q, (sm, em, ed) in enumerate([(1, 3, 31), (4, 6, 30), (7, 9, 30), (10, 12, 31)], 1):
            qs, qe = date(y, sm, 1), date(y, em, ed)
            fy_years.append(y); fy_q.append(f"FY{y}-Q{q}")
            q_s.append(qs); q_e.append(qe); l2w.append(qe - timedelta(days=14))
    save_tbl("fiscal_calendar", pa.table({
        "sys_id": id_gen.next_ids(len(fy_years)),
        "fiscal_year": pa.array(fy_years, pa.int32()),
        "fiscal_quarter": pa.array(fy_q, pa.string()),
        "quarter_start": pa.array(q_s, pa.date32()),
        "quarter_end": pa.array(q_e, pa.date32()),
        "last_2_weeks_start": pa.array(l2w, pa.date32()),
    }))

    # ---- 16. change_request (50K * scale, streamed in 100K chunks) ----
    n_chg = 50_000 * scale
    chg_pks_chunks: list[pa.Array] = []
    chg_ct_chunks: list[np.ndarray] = []
    chg_path = tbl_dir / "change_request.parquet"
    chg_w: pq.ParquetWriter | None = None
    lvl_pa = pa.array(LEVELS_3, pa.string())
    pri_pa = pa.array(PRIORITIES, pa.string())
    rsk_pa = pa.array(RISKS, pa.string())
    cp_pa = pa.array(CHANGE_PLANS, pa.string())
    ip_pa = pa.array(IMPL_PLANS, pa.string())
    tp_pa = pa.array(TEST_PLANS, pa.string())
    cc_pa = pa.array(CLOSE_CODES, pa.string())

    chunk_sz = 100_000
    for start in range(0, n_chg, chunk_sz):
        b = min(chunk_sz, n_chg - start)
        pks = id_gen.next_ids(b)
        ct_s = rng.integers(CHG_CREATE_LO, CHG_CREATE_HI, b, dtype=np.int64)
        chg_pks_chunks.append(pks)
        chg_ct_chunks.append(ct_s)

        is_closed = rng.random(b) >= 0.10  # ~10% open -> null close_code/work_start/work_end
        dur_s = rng.integers(4 * 3600, 14 * 86_400, b, dtype=np.int64)
        t_close = np.minimum(ct_s + dur_s, AUDIT_HORIZON - 60)
        t_lo = ct_s + 60
        t_mid_hi = np.maximum(t_lo + 120, t_close - 60)

        ab = ChunkAuditBuilder("change_request", pks, rng, base_state)

        # state: 6-10 transitions for closed, 1-5 for open
        c_pid = rng.choice(len(CHG_CLOSED_PATHS), size=b, p=CHG_CLOSED_P).astype(np.int32)
        paths_buf = np.empty((len(CHG_CLOSED_PATHS) + 1, CHG_CLOSED_PATHS.shape[1]), dtype=np.int32)
        paths_buf[:-1] = CHG_CLOSED_PATHS
        paths_buf[-1, :len(CHG_OPEN_PATH)] = CHG_OPEN_PATH
        paths_buf[-1, len(CHG_OPEN_PATH):] = CHG_OPEN_PATH[-1]
        pid = np.where(is_closed, c_pid, len(CHG_CLOSED_PATHS)).astype(np.int32)
        st_cnt = np.where(is_closed, CHG_CLOSED_STEPS[c_pid], rng.integers(1, 6, b, np.int32)).astype(np.int32)
        st_col = ab.mutate_paths("state", CHG_STATES, paths_buf, pid, st_cnt, t_lo, t_close)

        # conflict_last_run: 3-10 updates on 20% of rows
        clr_v0 = ct_s + rng.integers(300, 3600, b, dtype=np.int64)
        clr_cnt = np.where(rng.random(b) < 0.20, rng.integers(3, 11, b, np.int32), 0).astype(np.int32)
        clr_col = ab.mutate_ts_to_audit_time("conflict_last_run", clr_v0, clr_cnt, t_lo, t_mid_hi)

        # assigned_to (1-5 reassignments on 45%, FK) + synchronized reassignment_count
        asg_cnt = np.where(rng.random(b) < 0.45, rng.choice([1, 2, 3, 4, 5], b, p=[0.55, 0.25, 0.10, 0.06, 0.04]), 0).astype(np.int32)
        asg_col, asg_ridx, asg_ts = ab.mutate_pool("assigned_to", rng.integers(0, n_usr, b, np.int32), usr_ids, asg_cnt, t_lo, t_mid_hi)
        reass_col = ab.mutate_counter_at("reassignment_count", asg_ridx, asg_cnt, asg_ts)

        # assignment_group (1-3 routings on 35%, FK)
        grp_cnt = np.where(rng.random(b) < 0.35, rng.choice([1, 2, 3], b, p=[0.70, 0.22, 0.08]), 0).astype(np.int32)
        grp_col, _, _ = ab.mutate_pool("assignment_group", rng.integers(0, n_grp, b, np.int32), grp_ids, grp_cnt, t_lo, t_mid_hi)

        # risk / impact / urgency / priority (0-2)
        rsk_col, _, _ = ab.mutate_pool("risk", rng.integers(0, len(RISKS), b, np.int32), rsk_pa, _rare_counts(rng, b, 0.08, 2), t_lo, t_mid_hi)
        imp_col, _, _ = ab.mutate_pool("impact", rng.integers(0, len(LEVELS_3), b, np.int32), lvl_pa, _rare_counts(rng, b, 0.08, 2), t_lo, t_mid_hi)
        urg_col, _, _ = ab.mutate_pool("urgency", rng.integers(0, len(LEVELS_3), b, np.int32), lvl_pa, _rare_counts(rng, b, 0.08, 2), t_lo, t_mid_hi)
        pri_col, _, _ = ab.mutate_pool("priority", rng.integers(0, len(PRIORITIES), b, np.int32), pri_pa, _rare_counts(rng, b, 0.08, 2), t_lo, t_mid_hi)

        # change_plan / implementation_plan / test_plan (0-2; test_plan ~10% null)
        cp_col, _, _ = ab.mutate_pool("change_plan", rng.integers(0, len(CHANGE_PLANS), b, np.int32), cp_pa, _rare_counts(rng, b, 0.06, 2), t_lo, t_mid_hi)
        ip_col, _, _ = ab.mutate_pool("implementation_plan", rng.integers(0, len(IMPL_PLANS), b, np.int32), ip_pa, _rare_counts(rng, b, 0.06, 2), t_lo, t_mid_hi)
        has_tp = rng.random(b) >= 0.10
        tp_cnt = np.where(has_tp, _rare_counts(rng, b, 0.06, 2), 0).astype(np.int32)
        tp_mut, _, _ = ab.mutate_pool("test_plan", rng.integers(0, len(TEST_PLANS), b, np.int32), tp_pa, tp_cnt, t_lo, t_mid_hi)
        tp_col = mask_nullable(tp_mut, has_tp)

        # start_date / end_date (0-2), shifted together so end_date >= start_date
        sd_v0 = ct_s + rng.integers(86_400, 10 * 86_400, b, dtype=np.int64)
        ed_v0 = sd_v0 + rng.integers(3600, 12 * 3600, b, dtype=np.int64)
        sd_col, ed_col = ab.mutate_ts_pair_shift(
            "start_date", "end_date", sd_v0, ed_v0, _rare_counts(rng, b, 0.08, 2), t_lo, t_mid_hi,
        )

        # close_code / work_start / work_end / active (1x at close for ~90% closed)
        cc_vals = pc.take(cc_pa, pa.array(rng.choice(len(CLOSE_CODES), b, p=[0.85, 0.05, 0.10]).astype(np.int32)))
        ws_vals = pa.array(np.maximum(t_lo, t_close - rng.integers(1800, 6 * 3600, b, dtype=np.int64)), pa.timestamp("s"))
        we_vals = pa.array(t_close, pa.timestamp("s"))
        cc_col = ab.mutate_null_to_val_once("close_code", is_closed, cc_vals, t_close)
        ws_col = ab.mutate_null_to_val_once("work_start", is_closed, ws_vals, np.maximum(t_lo, t_close - 60))
        we_col = ab.mutate_null_to_val_once("work_end", is_closed, we_vals, t_close)
        act_col = ab.mutate_bool_once_at("active", np.ones(b, dtype=bool), is_closed, t_close)

        # cmdb_ci / business_service (rare 5%, FK)
        ci_col, _, _ = ab.mutate_pool("cmdb_ci", rng.integers(0, n_ci, b, np.int32), ci_ids, (rng.random(b) < 0.05).astype(np.int32), t_lo, t_mid_hi)
        svc_col, _, _ = ab.mutate_pool("business_service", rng.integers(0, n_svc, b, np.int32), svc_ids, (rng.random(b) < 0.05).astype(np.int32), t_lo, t_mid_hi)

        sink.write_chunk("change_request", ab.to_table(), fk_map["change_request"])

        has_ria = rng.random(b) >= 0.05  # ~5% null
        ria_col = mask_nullable(take_vocab(RISK_ANALYSES, rng.integers(0, len(RISK_ANALYSES), b, np.int32)), has_ria)
        chg_chunk = pa.table({
            "sys_id": pks, "number": make_numbers(b"CHG", start + 1, b),
            "sys_created_on": pa.array(ct_s, pa.timestamp("s")),
            "type": take_vocab(CHG_TYPES, rng.choice(3, b, p=[0.70, 0.20, 0.10]).astype(np.int32)),
            "chg_model": pc.take(chg_mod_ids, pa.array(rng.integers(0, len(CHG_MODELS), b, np.int32))),
            "category": take_vocab(CHG_CATS, rng.integers(0, len(CHG_CATS), b, np.int32)),
            "subcategory": take_vocab(CHG_SUBCATS, rng.integers(0, len(CHG_SUBCATS), b, np.int32)),
            "impact": imp_col, "urgency": urg_col, "priority": pri_col, "risk": rsk_col,
            "reason": take_vocab(REASONS, rng.integers(0, len(REASONS), b, np.int32)),
            "scope": take_vocab(SCOPES, rng.integers(0, len(SCOPES), b, np.int32)),
            "state": st_col, "close_code": cc_col,
            "short_description": take_vocab(SHORT_DESCS, rng.integers(0, len(SHORT_DESCS), b, np.int32)),
            "description": take_vocab(DESCRIPTIONS, rng.integers(0, len(DESCRIPTIONS), b, np.int32)),
            "justification": take_vocab(JUSTIFICATIONS, rng.integers(0, len(JUSTIFICATIONS), b, np.int32)),
            "change_plan": cp_col, "implementation_plan": ip_col, "test_plan": tp_col,
            "risk_impact_analysis": ria_col,
            "cmdb_ci": ci_col, "business_service": svc_col,
            "assignment_group": grp_col, "assigned_to": asg_col,
            "requested_by": pc.take(usr_ids, pa.array(rng.integers(0, n_usr, b, np.int32))),
            "opened_by": pc.take(usr_ids, pa.array(rng.integers(0, n_usr, b, np.int32))),
            "start_date": sd_col, "end_date": ed_col, "work_start": ws_col, "work_end": we_col,
            "reassignment_count": reass_col,
            "conflict_status": take_vocab(CONFLICT_STATUSES, rng.choice(3, b, p=[0.65, 0.25, 0.10]).astype(np.int32)),
            "conflict_last_run": clr_col,
            "production_system": pa.array(rng.random(b) < 0.70, pa.bool_()),
            "outside_maintenance_schedule": pa.array(rng.random(b) < 0.20, pa.bool_()),
            "active": act_col,
        })
        if chg_w is None:
            chg_w = pq.ParquetWriter(chg_path, chg_chunk.schema, compression="snappy")
        chg_w.write_table(chg_chunk, row_group_size=RG_ROWS)
    assert chg_w is not None
    chg_w.close()
    row_counts["change_request"] = n_chg
    chg_ids = pa.concat_arrays(chg_pks_chunks)
    chg_ct_all = np.concatenate(chg_ct_chunks)

    # ---- 17. change_task (150K * scale, streamed in 250K chunks) ----
    n_task = 150_000 * scale
    task_path = tbl_dir / "change_task.parquet"
    task_w: pq.ParquetWriter | None = None
    for start in range(0, n_task, 250_000):
        b = min(250_000, n_task - start)
        pks = id_gen.next_ids(b)
        par_i = rng.integers(0, n_chg, b, dtype=np.int32)
        ct_s = np.minimum(chg_ct_all[par_i] + rng.integers(60, 86_400, b, dtype=np.int64), AUDIT_HORIZON - 3600)
        t_lo = ct_s + 60
        t_hi = np.minimum(ct_s + rng.integers(3600, 7 * 86_400, b, dtype=np.int64), AUDIT_HORIZON - 60)
        ab = ChunkAuditBuilder("change_task", pks, rng, base_state)
        tpid = rng.choice(len(TASK_PATHS), b, p=TASK_P).astype(np.int32)
        t_st = ab.mutate_paths("state", TASK_STATES, TASK_PATHS, tpid, TASK_STEPS[tpid], t_lo, t_hi)
        t_grp, _, _ = ab.mutate_pool("assignment_group", rng.integers(0, n_grp, b, np.int32), grp_ids, _rare_counts(rng, b, 0.08, 2), t_lo, t_hi)
        t_asg, _, _ = ab.mutate_pool("assigned_to", rng.integers(0, n_usr, b, np.int32), usr_ids, _rare_counts(rng, b, 0.10, 2), t_lo, t_hi)
        sink.write_chunk("change_task", ab.to_table(), fk_map["change_task"])
        chunk = pa.table({
            "sys_id": pks, "number": make_numbers(b"CTASK", start + 1, b),
            "change_request": pc.take(chg_ids, pa.array(par_i)),
            "task_type": take_vocab(TASK_TYPES, rng.integers(0, len(TASK_TYPES), b, np.int32)),
            "state": t_st, "assignment_group": t_grp, "assigned_to": t_asg,
            "sys_created_on": pa.array(ct_s, pa.timestamp("s")),
        })
        if task_w is None:
            task_w = pq.ParquetWriter(task_path, chunk.schema, compression="snappy")
        task_w.write_table(chunk, row_group_size=RG_ROWS)
    assert task_w is not None
    task_w.close()
    row_counts["change_task"] = n_task

    # ---- 18-20. task_ci, task_cmdb_ci_service, conflict ----
    n_tci = 75_000 * scale
    save_tbl("task_ci", pa.table({
        "sys_id": id_gen.next_ids(n_tci),
        "task": pc.take(chg_ids, pa.array(rng.integers(0, n_chg, n_tci, np.int32))),
        "ci_item": pc.take(ci_ids, pa.array(rng.integers(0, n_ci, n_tci, np.int32))),
    }))

    n_tsvc = 60_000 * scale
    save_tbl("task_cmdb_ci_service", pa.table({
        "sys_id": id_gen.next_ids(n_tsvc),
        "task": pc.take(chg_ids, pa.array(rng.integers(0, n_chg, n_tsvc, np.int32))),
        "cmdb_ci_service": pc.take(svc_ids, pa.array(rng.integers(0, n_svc, n_tsvc, np.int32))),
    }))

    n_conf = 20_000 * scale
    c1 = rng.integers(0, n_chg, n_conf, np.int32)
    c2 = (c1 + rng.integers(1, n_chg, n_conf, np.int32)) % n_chg
    conf_ts = np.minimum(np.maximum(chg_ct_all[c1], chg_ct_all[c2]) + rng.integers(60, 86_400, n_conf, np.int64), AUDIT_HORIZON - 60)
    save_tbl("conflict", pa.table({
        "sys_id": id_gen.next_ids(n_conf),
        "change_request": pc.take(chg_ids, pa.array(c1)),
        "conflicting_change": pc.take(chg_ids, pa.array(c2)),
        "conflict_type": take_vocab(CONFLICT_TYPES, rng.integers(0, len(CONFLICT_TYPES), n_conf, np.int32)),
        "sys_created_on": pa.array(conf_ts, pa.timestamp("s")),
    }))

    # ---- 21. incident (150K * scale, streamed in 250K chunks) ----
    n_inc = 150_000 * scale
    inc_path = tbl_dir / "incident.parquet"
    inc_w: pq.ParquetWriter | None = None
    inc_paths_buf = np.vstack([INC_CLOSED_PATHS, [0, 1, 2, 1, 3, 3, 3, 3, 3]])
    for start in range(0, n_inc, 250_000):
        b = min(250_000, n_inc - start)
        pks = id_gen.next_ids(b)
        is_caused = rng.random(b) < 0.01  # ~99% null
        cause_idx = rng.integers(0, n_chg, b, dtype=np.int32)
        ct_s = rng.integers(CHG_CREATE_LO, INC_CREATE_HI, b, dtype=np.int64)
        # Ensure caused-by-change incidents occur strictly AFTER their causing change
        ct_s = np.where(is_caused, np.minimum(chg_ct_all[cause_idx] + rng.integers(1800, 14 * 86_400, b, np.int64), INC_CREATE_HI), ct_s)
        opened_s = ct_s - rng.integers(0, 300, b, dtype=np.int64)

        u_life = rng.random(b)
        is_resolved = u_life >= 0.01  # ~1% null resolved_at
        is_closed = u_life >= 0.02    # ~2% null closed_at (subset of resolved)
        t_res = np.minimum(ct_s + rng.integers(1800, 7 * 86_400, b, dtype=np.int64), AUDIT_HORIZON - 3600)
        t_cls = np.minimum(t_res + rng.integers(3600, 5 * 86_400, b, dtype=np.int64), AUDIT_HORIZON - 60)
        t_lo = ct_s + 60
        t_mid = np.maximum(t_lo + 120, t_res - 60)

        ab = ChunkAuditBuilder("incident", pks, rng, base_state)

        # state
        ic_pid = rng.choice(len(INC_CLOSED_PATHS), b, p=INC_CLOSED_P).astype(np.int32)
        open_idx = len(INC_CLOSED_PATHS)
        pid = np.where(is_closed, ic_pid, open_idx).astype(np.int32)
        st_cnt = np.where(is_closed, INC_CLOSED_STEPS[ic_pid], np.where(is_resolved, 4, rng.integers(1, 3, b, np.int32))).astype(np.int32)
        st_end = np.where(is_closed, t_cls, t_res)
        inc_st = ab.mutate_paths("state", INC_STATES, inc_paths_buf, pid, st_cnt, t_lo, st_end)

        # assigned_to (1-4 on 12%, FK) + reassignment_count
        asg_cnt = np.where(rng.random(b) < 0.12, rng.choice([1, 2, 3, 4], b, p=[0.60, 0.24, 0.11, 0.05]), 0).astype(np.int32)
        inc_asg, asg_ridx, asg_ts = ab.mutate_pool("assigned_to", rng.integers(0, n_usr, b, np.int32), usr_ids, asg_cnt, t_lo, t_mid)
        inc_reass = ab.mutate_counter_at("reassignment_count", asg_ridx, asg_cnt, asg_ts)

        # assignment_group (1-3 on 10%, FK)
        grp_cnt = np.where(rng.random(b) < 0.10, rng.choice([1, 2, 3], b, p=[0.72, 0.20, 0.08]), 0).astype(np.int32)
        inc_grp, _, _ = ab.mutate_pool("assignment_group", rng.integers(0, n_grp, b, np.int32), grp_ids, grp_cnt, t_lo, t_mid)

        # priority / impact / urgency (0-2)
        inc_pri, _, _ = ab.mutate_pool("priority", rng.integers(0, len(PRIORITIES), b, np.int32), pri_pa, _rare_counts(rng, b, 0.03, 2), t_lo, t_mid)
        inc_imp, _, _ = ab.mutate_pool("impact", rng.integers(0, len(LEVELS_3), b, np.int32), lvl_pa, _rare_counts(rng, b, 0.03, 2), t_lo, t_mid)
        inc_urg, _, _ = ab.mutate_pool("urgency", rng.integers(0, len(LEVELS_3), b, np.int32), lvl_pa, _rare_counts(rng, b, 0.03, 2), t_lo, t_mid)

        # resolved_at / closed_at (1x null -> ts)
        inc_res = ab.mutate_null_to_val_once("resolved_at", is_resolved, pa.array(t_res, pa.timestamp("s")), t_res)
        inc_cls = ab.mutate_null_to_val_once("closed_at", is_closed, pa.array(t_cls, pa.timestamp("s")), t_cls)

        # caused_by_change (1% null -> change_sys_id, FK)
        cause_ts = np.minimum(t_lo + rng.integers(60, 86_400, b, dtype=np.int64), t_res)
        inc_cbc = ab.mutate_null_to_val_once("caused_by_change", is_caused, pc.take(chg_ids, pa.array(cause_idx)), cause_ts)

        sink.write_chunk("incident", ab.to_table(), fk_map["incident"])

        reopened = (is_closed & np.isin(ic_pid, [3, 5, 6]))
        chunk = pa.table({
            "sys_id": pks, "number": make_numbers(b"INC", start + 1, b),
            "sys_created_on": pa.array(ct_s, pa.timestamp("s")),
            "opened_at": pa.array(opened_s, pa.timestamp("s")),
            "resolved_at": inc_res, "closed_at": inc_cls,
            "state": inc_st, "priority": inc_pri, "impact": inc_imp, "urgency": inc_urg,
            "category": take_vocab(INC_CATS, rng.integers(0, len(INC_CATS), b, np.int32)),
            "cmdb_ci": pc.take(ci_ids, pa.array(rng.integers(0, n_ci, b, np.int32))),
            "business_service": pc.take(svc_ids, pa.array(rng.integers(0, n_svc, b, np.int32))),
            "assignment_group": inc_grp, "assigned_to": inc_asg,
            "caller_id": pc.take(usr_ids, pa.array(rng.integers(0, n_usr, b, np.int32))),
            "major_incident": pa.array(rng.random(b) < 0.02, pa.bool_()),
            "caused_by_change": inc_cbc,
            "reassignment_count": inc_reass,
            "reopen_count": pa.array(reopened, pa.bool_()),
        })
        if inc_w is None:
            inc_w = pq.ParquetWriter(inc_path, chunk.schema, compression="snappy")
        inc_w.write_table(chunk, row_group_size=RG_ROWS)
    assert inc_w is not None
    inc_w.close()
    row_counts["incident"] = n_inc

    sink.close()

    # ---- Emit config.json and 3 history_*.json specs ----
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    unified_roles = {
        "table_column": "tablename", "key": "documentid", "column": "fieldname",
        "old_value": "oldvalue", "new_value": "newvalue", "changed_at": "sys_created_on",
    }
    (out_dir / "history_unified_full.json").write_text(json.dumps({
        "audit_log": {"paths": [str(sink.full_path.resolve())], **unified_roles},
    }, indent=2) + "\n", encoding="utf-8")

    (out_dir / "history_unified_non_fk.json").write_text(json.dumps({
        "audit_log": {"paths": [str(sink.non_fk_path.resolve())], **unified_roles},
    }, indent=2) + "\n", encoding="utf-8")

    per_tbl_roles = {k: v for k, v in unified_roles.items() if k != "table_column"}
    (out_dir / "history_per_table_non_fk.json").write_text(json.dumps({
        "tables": {
            tname: {"audit_log": {"paths": [str(p.resolve())], **per_tbl_roles}}
            for tname, p in sorted(sink.per_tbl_paths.items())
        },
    }, indent=2) + "\n", encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "scale": scale, "seed": seed, "base_state": base_state, "elapsed_s": elapsed,
        "num_relational_tables": len(row_counts),
        "table_row_counts": row_counts,
        "total_base_rows": sum(row_counts.values()),
        "sys_audit_full_rows": sum(sink.full_counts.values()),
        "sys_audit_non_fk_rows": sum(sink.non_fk_counts.values()),
        "sys_audit_full_by_table": sink.full_counts,
        "sys_audit_non_fk_by_table": sink.non_fk_counts,
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Verification Suite
# ---------------------------------------------------------------------------
def verify_dataset(out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    hist_full = json.loads((out_dir / "history_unified_full.json").read_text(encoding="utf-8"))
    hist_nfk = json.loads((out_dir / "history_unified_non_fk.json").read_text(encoding="utf-8"))
    hist_pt = json.loads((out_dir / "history_per_table_non_fk.json").read_text(encoding="utf-8"))

    meta_bs = json.loads((out_dir / "dataset_meta.json").read_text(encoding="utf-8")).get("base_state", "latest")
    # 1. Check blank/null shares on key columns (synthetic targets apply to latest base state)
    null_targets = {
        ("cmdb_ci_service_business", "vendor"): 0.60,
        ("change_request", "close_code"): 0.10,
        ("change_request", "test_plan"): 0.10,
        ("change_request", "risk_impact_analysis"): 0.05,
        ("change_request", "work_start"): 0.10,
        ("change_request", "work_end"): 0.10,
        ("incident", "resolved_at"): 0.01,
        ("incident", "closed_at"): 0.02,
        ("incident", "caused_by_change"): 0.99,
    }
    null_report: dict[str, float] = {}
    tmap = {t["name"]: t for t in cfg["tables"]}
    if meta_bs == "latest":
        for (tname, cname), target in null_targets.items():
            col = pq.read_table(tmap[tname]["source"]["paths"][0], columns=[cname])[cname]
            frac = col.null_count / len(col)
            null_report[f"{tname}.{cname}"] = round(frac, 4)
            tol = 0.05 if len(col) < 2000 else 0.01
            assert abs(frac - target) <= tol, f"null share {tname}.{cname}={frac:.4f} vs target {target}"

    # 1b. Verify 100% FK referential integrity across all tables
    pk_sets = {
        t["name"]: set(pq.read_table(t["source"]["paths"][0], columns=["sys_id"])["sys_id"].to_pylist())
        for t in cfg["tables"]
    }
    fk_checked = 0
    for t in cfg["tables"]:
        fks = t.get("fkeys", [])
        if not fks:
            continue
        fk_tbl = pq.read_table(t["source"]["paths"][0], columns=[fk["src_column"] for fk in fks])
        for fk in fks:
            dst_pks = pk_sets[fk["dst_table"]]
            vals = fk_tbl[fk["src_column"]].drop_null().to_pylist()
            bad_fk = sum(1 for v in vals if v not in dst_pks)
            assert bad_fk == 0, f"FK violation on {t['name']}.{fk['src_column']} -> {fk['dst_table']}: {bad_fk}"
            fk_checked += 1

    # 2. Verify full sys_audit chain continuity, latest base match, ct bound, no dupes, unique sys_id
    aud = pq.read_table(hist_full["audit_log"]["paths"][0])
    assert pc.count_distinct(aud["sys_id"]).as_py() == aud.num_rows, "duplicate sys_audit.sys_id"
    # Verify non-fk has zero FK columns and matches sum of per-table parquets
    aud_nfk = pq.read_table(hist_nfk["audit_log"]["paths"][0])
    pt_total = sum(pq.read_metadata(v["audit_log"]["paths"][0]).num_rows for v in hist_pt["tables"].values())
    assert aud_nfk.num_rows == pt_total, f"non_fk rows {aud_nfk.num_rows} != per_table sum {pt_total}"

    table_checks: dict[str, dict[str, int]] = {}
    aud_tables = pc.unique(aud["tablename"]).to_pylist()
    for tname in sorted(aud_tables):
        tspec = tmap[tname]
        ct_col = tspec.get("create_time")
        fk_cols = {fk["src_column"] for fk in tspec.get("fkeys", [])}
        sub = aud.filter(pc.equal(aud["tablename"], tname))
        sub_nfk = aud_nfk.filter(pc.equal(aud_nfk["tablename"], tname))
        nfk_fields = set(pc.unique(sub_nfk["fieldname"]).to_pylist())
        assert not (nfk_fields & fk_cols), f"FK column leaked into non_fk for {tname}: {nfk_fields & fk_cols}"

        mut_cols = sorted(set(pc.unique(sub["fieldname"]).to_pylist()))
        base = pq.read_table(tspec["source"]["paths"][0], columns=["sys_id"] + ([ct_col] if ct_col else []) + mut_cols)
        bpks = base["sys_id"].combine_chunks().to_pylist()
        assert len(bpks) == len(set(bpks)), f"duplicate PK in {tname}"
        pk_to_row = {k: i for i, k in enumerate(bpks)}
        ridx = np.fromiter((pk_to_row.get(k, -1) for k in sub["documentid"].combine_chunks().to_pylist()), dtype=np.int64, count=sub.num_rows)
        miss = int(np.sum(ridx < 0))
        at_s = sub["sys_created_on"].combine_chunks().cast(pa.timestamp("s")).cast(pa.int64()).to_numpy(zero_copy_only=False)
        ct_viol = 0
        if ct_col:
            ct_arr = base[ct_col].combine_chunks().cast(pa.timestamp("s")).cast(pa.int64()).to_numpy(zero_copy_only=False)
            ct_viol = int(np.sum(at_s <= ct_arr[np.maximum(ridx, 0)]))
        fd = pc.dictionary_encode(sub["fieldname"].combine_chunks())
        fc = fd.indices.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        fv = fd.dictionary.to_pylist()
        so = np.lexsort((at_s, fc, ridx))
        sr, sf, sa = ridx[so], fc[so], at_s[so]
        same = np.r_[False, (sr[1:] == sr[:-1]) & (sf[1:] == sf[:-1])]
        dups = int(np.sum(same & np.r_[False, sa[1:] == sa[:-1]]))

        so_pa = pa.array(so, pa.int64())
        sb = pc.take(sub["oldvalue"].combine_chunks(), so_pa)
        sn = pc.take(sub["newvalue"].combine_chunks(), so_pa)
        prev_n = pa.concat_arrays([pa.array([None], pa.string()), sn.slice(0, sub.num_rows - 1)])
        eq_prev = pc.or_(pc.and_(pc.is_null(sb), pc.is_null(prev_n)), pc.fill_null(pc.equal(sb, prev_n), False)).to_numpy(zero_copy_only=False)
        chain_mm = int(np.sum(same & (~eq_prev)))
        self_eq = int(np.sum(pc.or_(pc.and_(pc.is_null(sb), pc.is_null(sn)), pc.fill_null(pc.equal(sb, sn), False)).to_numpy(zero_copy_only=False)))

        # Verify endpoint matches base table (last newvalue for latest, first oldvalue for initial).
        if meta_bs == "initial":
            is_end = ~same
            cmp_vals = sb
        else:
            is_end = np.r_[~same[1:], True]
            cmp_vals = sn
        base_mm = 0
        for code, fname in enumerate(fv):
            m_pos = np.flatnonzero(is_end & (sf == code))
            if not len(m_pos):
                continue
            bcol = base[fname].combine_chunks()
            if pa.types.is_timestamp(bcol.type):
                bcol = bcol.cast(pa.timestamp("s"))
            bstr = bcol if pa.types.is_string(bcol.type) else bcol.cast(pa.string())
            exp = pc.take(bstr, pa.array(sr[m_pos], pa.int64()))
            got = pc.take(cmp_vals, pa.array(m_pos, pa.int64()))
            eq = pc.or_(pc.and_(pc.is_null(exp), pc.is_null(got)), pc.fill_null(pc.equal(exp, got), False))
            base_mm += int(np.sum(~eq.to_numpy(zero_copy_only=False)))

        table_checks[tname] = {
            "audit_rows": sub.num_rows, "missing_pk": miss, "ct_violations": ct_viol,
            "dup_ts": dups, "chain_mismatches": chain_mm, "base_latest_mismatches": base_mm, "noop_self_eq": self_eq,
        }
        assert miss == ct_viol == dups == chain_mm == base_mm == self_eq == 0, f"verification failed for {tname}: {table_checks[tname]}"

    return {
        "passed": True, "verify_s": round(time.perf_counter() - t0, 2),
        "null_shares": null_report, "fk_relations_verified": fk_checked,
        "audited_tables": len(table_checks), "table_checks": table_checks,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic ITSM CFP dataset for DiskGraph history benchmarks.")
    ap.add_argument("--scale", type=int, default=1, help="Scale multiplier (1 = ~50K CRs / ~2M audit; 10 = ~500K CRs / ~20M audit)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--base-state", choices=["latest", "initial"], default="latest", help="Base table state: latest (default; compatible with versions and event_table) or initial (event_table only)")
    ap.add_argument("--verify", action="store_true", help="Run full verification suite after generation")
    args = ap.parse_args()
    if args.scale <= 0:
        ap.error(f"--scale must be > 0, got {args.scale}")

    meta = generate_dataset(args.out_dir, args.scale, args.seed, base_state=args.base_state)
    print(json.dumps(meta, indent=2))
    if args.verify:
        v = verify_dataset(args.out_dir)
        print("VERIFICATION:", json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
