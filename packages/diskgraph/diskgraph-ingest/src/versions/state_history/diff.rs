// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timeline invariant validation and typed cell diffing shared by both
//! `history_mode="versions"` and `history_mode="event_table"`.

use std::collections::BTreeMap;

use diskgraph_core::time::TimeUnit;

use super::super::audit::ceil_ticks;
use super::super::event_table::{make_sample, record_refusal};
use super::super::event_types::{cell_values_equal_at_clock, CellValue};
use super::super::roles::ColumnRoles;
use super::super::{changed_at_text, reasons, RefusalGroup};
use super::{EntityVersion, TimelineKind};
use crate::graph_config::TableSpec;

pub(super) struct EntityTimelineResult {
    /// Clean, chronologically ordered versions (`len >= 1`).
    pub(super) versions: Vec<EntityVersion>,
    /// Indices into `versions` (`1..versions.len()`) where at least one column changed,
    /// along with `(tick, changed_m_positions)`.
    pub(super) transitions: Vec<(usize, i64, Vec<usize>)>,
    pub(super) cell_changes: u64,
    pub(super) dup_starts: u64,
    pub(super) overlaps: u64,
}

fn validate_timeline_kind(
    kind: TimelineKind,
    table_name: &str,
    key_display: &dyn Fn() -> Option<String>,
    raw_versions: Vec<EntityVersion>,
    refusals: &mut BTreeMap<String, RefusalGroup>,
) -> (Vec<EntityVersion>, bool, u64, u64) {
    let mut dup_starts = 0u64;
    let mut overlaps = 0u64;
    let mut versions: Vec<EntityVersion> = Vec::with_capacity(raw_versions.len());
    let mut ok = true;
    let mut refuse = |reason: &str, ts_ns: i128, detail: &str| {
        record_refusal(
            refusals,
            reason,
            make_sample(
                table_name,
                None,
                key_display(),
                Some(changed_at_text(ts_ns)),
                detail.into(),
            ),
        );
        ok = false;
    };

    match kind {
        TimelineKind::DatedSnapshots { num_snaps } => {
            for v in raw_versions {
                if let Some(prev) = versions.last() {
                    if prev.snap_idx == v.snap_idx {
                        refuse(
                            reasons::DUPLICATE_CELL_TIME,
                            v.ts_ns,
                            "duplicate primary key within a single snapshot",
                        );
                        continue;
                    }
                    if prev.snap_idx + 1 != v.snap_idx {
                        refuse(
                            reasons::END_TIME,
                            v.ts_ns,
                            "key is missing from an intermediate snapshot and comes back in a newer snapshot; key deletes and inserts are not supported",
                        );
                    }
                }
                versions.push(v);
            }
            if let Some(last) = versions.last() {
                if last.snap_idx + 1 != num_snaps {
                    refuse(
                        reasons::END_TIME,
                        last.ts_ns,
                        "key is missing from the latest snapshot; key deletes are not supported",
                    );
                }
            }
        }
        TimelineKind::TimestampedSnapshots => {
            for v in raw_versions {
                if versions.last().is_some_and(|prev| prev.ts_ns == v.ts_ns) {
                    refuse(
                        reasons::DUPLICATE_CELL_TIME,
                        v.ts_ns,
                        "duplicate primary key at the same snapshot_time",
                    );
                    continue;
                }
                versions.push(v);
            }
        }
        TimelineKind::Scd2 => {
            // Deduplicate identical (pk, valid_from), keeping the later row by row_order.
            for v in raw_versions {
                if let Some(prev) = versions.last_mut() {
                    if prev.ts_ns == v.ts_ns {
                        dup_starts += 1;
                        *prev = v;
                        continue;
                    }
                }
                versions.push(v);
            }
            for pair in versions.windows(2) {
                let (prev, cur) = (&pair[0], &pair[1]);
                match prev.end_ts_ns {
                    Some(end) if end < cur.ts_ns => refuse(
                        reasons::END_TIME,
                        cur.ts_ns,
                        "gap between two SCD type 2 versions; key deletes and inserts are not supported",
                    ),
                    Some(end) if end > cur.ts_ns => overlaps += 1,
                    None => overlaps += 1,
                    Some(_) => {}
                }
            }
        }
    }

    (versions, ok, dup_starts, overlaps)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_and_diff_entity(
    kind: TimelineKind,
    table_name: &str,
    cand_col_indices: &[usize],
    table: &TableSpec,
    roles: &ColumnRoles,
    clock: TimeUnit,
    create_tick: Option<i64>,
    create_time_ns: Option<i128>,
    key_display: &dyn Fn() -> Option<String>,
    base_values: &[CellValue],
    raw_versions: Vec<EntityVersion>,
    refusals: &mut BTreeMap<String, RefusalGroup>,
) -> Option<EntityTimelineResult> {
    if raw_versions.is_empty() {
        return None;
    }

    let (versions, mut ok, dup_starts, overlaps) =
        validate_timeline_kind(kind, table_name, key_display, raw_versions, refusals);
    if !ok || versions.is_empty() {
        return None;
    }

    let mut refuse_col = |reason: &str, col: &str, ts_ns: i128, detail: String| {
        record_refusal(
            refusals,
            reason,
            make_sample(
                table_name,
                Some(col),
                key_display(),
                Some(changed_at_text(ts_ns)),
                detail,
            ),
        );
        ok = false;
    };

    // Verify newest version matches base row on every candidate column.
    let newest = versions.last().expect("non-empty versions");
    for (m, &col_idx) in cand_col_indices.iter().enumerate() {
        if !cell_values_equal_at_clock(&newest.values[m], &base_values[m], clock) {
            refuse_col(
                reasons::LAST_VALUE_MISMATCH,
                &table.columns[col_idx].name,
                newest.ts_ns,
                format!(
                    "latest history value ({}) differs from the stored base row ({})",
                    newest.values[m].display_short(),
                    base_values[m].display_short(),
                ),
            );
        }
    }

    let mut transitions = Vec::new();
    let mut cell_changes = 0u64;

    for v_idx in 1..versions.len() {
        let (prev, cur) = (&versions[v_idx - 1], &versions[v_idx]);
        let mut changed_m = Vec::new();
        for (m, &col_idx) in cand_col_indices.iter().enumerate() {
            if !cell_values_equal_at_clock(&prev.values[m], &cur.values[m], clock) {
                let col_name = &table.columns[col_idx].name;
                if let Some(&(reason, role)) = roles.get(col_name.as_str()) {
                    refuse_col(
                        reason,
                        col_name,
                        cur.ts_ns,
                        format!("{col_name} is {role} of table {table_name}"),
                    );
                    continue;
                }
                changed_m.push(m);
            }
        }
        if changed_m.is_empty() {
            continue;
        }
        let first_col = &table.columns[cand_col_indices[changed_m[0]]].name;
        let Some(tick) = ceil_ticks(cur.ts_ns, clock) else {
            refuse_col(
                reasons::UNPARSABLE,
                first_col,
                cur.ts_ns,
                "change timestamp is outside the index clock".into(),
            );
            continue;
        };
        let tick_bad = create_tick.is_some_and(|ct| tick <= ct);
        let ns_bad = create_time_ns.is_some_and(|cns| cur.ts_ns <= cns);
        if tick_bad || ns_bad {
            let detail = if tick_bad {
                format!(
                    "change tick {tick} is not after create_time tick {}",
                    create_tick.expect("tick_bad implies create_tick")
                )
            } else {
                "change timestamp is not after create_time".into()
            };
            refuse_col(reasons::NOT_AFTER_CREATE_TIME, first_col, cur.ts_ns, detail);
            continue;
        }
        cell_changes += changed_m.len() as u64;
        transitions.push((v_idx, tick, changed_m));
    }

    ok.then_some(EntityTimelineResult {
        versions,
        transitions,
        cell_changes,
        dup_starts,
        overlaps,
    })
}
