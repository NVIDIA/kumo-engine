// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Edge traversal primitives for TT-gen.
//!
//! `iter_edge` reads edges from a relation segment.
//! `traverse_and_accumulate` recursively walks multi-hop paths.

use diskgraph_core::time::{convert_trunc, TimeUnit};
use diskgraph_core::tt_builder::Value;
use diskgraph_index::edge_versions::{EdgeVersionDirection, ShardEdgeVersions};
use diskgraph_index::graph::TableReader;
use diskgraph_index::layout::RelationLayout;
use diskgraph_index::versions::ShardVersions;
use diskgraph_rowpack::{IngestedType, RowPackDecodeScratch, RowPackDecoder, ValueRef};
use std::sync::Arc;

use crate::errors::{TTGenError, TTGenResult};
use crate::ttgen_resolve::ResolvedEdge;

/// Encoded temporal bounds: an optional exclusive lower bound and an inclusive
/// upper bound. `None` on the lower endpoint represents all prior history.
pub type SortKeyWindow = (Option<u64>, u64);

// ─── Edge iteration ──────────────────────────────────────────────────────────

/// A decoded edge entry: destination node ID and sort key.
#[derive(Debug, Clone, Copy)]
pub struct EdgeEntry {
    pub dst_node: u64,
    pub sort_key: u64,
}

/// Iterate edges from `src_node` in a given relation, optionally restricted
/// to a sort key range (for time window binary search).
///
/// Returns a Vec of (dst_node, sort_key) pairs. A bounded range uses `(lo, hi]`
/// semantics; a missing lower endpoint includes every edge through `hi`.
#[inline]
pub fn iter_edge(
    src_table: &Arc<TableReader>,
    relation_idx: usize,
    layout: &RelationLayout,
    src_node: u64,
    sort_key_range: Option<SortKeyWindow>,
) -> Vec<EdgeEntry> {
    iter_edge_at_checked(src_table, relation_idx, layout, src_node, sort_key_range, None)
        .unwrap_or_default()
}

/// If `src_node` has an override in the edge-versions sidecar for `relation_idx`,
/// returns `Ok(Some((shard, local_id, tau)))`, failing closed if `tau` is missing.
pub(crate) fn edge_version_override(
    src_table: &TableReader,
    relation_idx: usize,
    src_node: u64,
    tau: Option<i64>,
) -> TTGenResult<Option<(&ShardEdgeVersions, u64, i64)>> {
    let Some(rel_ev) = src_table.edge_versions_for_relation(relation_idx) else {
        return Ok(None);
    };
    let tau = tau.ok_or_else(|| {
        TTGenError::InvalidPlan(format!(
            "mutable foreign-key relation on table '{}' requires an anchor timestamp",
            src_table.node_type()
        ))
    })?;
    let (shard_idx, local) = src_table.shard_for_node(src_node).ok_or_else(|| {
        TTGenError::SystemError(format!("node id {src_node} not in shard ranges"))
    })?;
    let Some(shard_ev) = rel_ev.shard(shard_idx) else {
        return Ok(None);
    };
    if !shard_ev.contains(local).map_err(sidecar_error)? {
        return Ok(None);
    }
    Ok(Some((shard_ev.as_ref(), local, tau)))
}

/// Point-in-time fallible edge iteration consulting the edge-versions sidecar
/// when present and `src_node` is overridden.
pub(crate) fn iter_edge_at_checked(
    src_table: &Arc<TableReader>,
    relation_idx: usize,
    layout: &RelationLayout,
    src_node: u64,
    sort_key_range: Option<SortKeyWindow>,
    tau: Option<i64>,
) -> TTGenResult<Vec<EdgeEntry>> {
    if let Some((shard_ev, local, tau)) =
        edge_version_override(src_table, relation_idx, src_node, tau)?
    {
        let in_range = |sk: u64| match sort_key_range {
            Some((lo, hi)) => sk <= hi && lo.is_none_or(|lo| sk > lo),
            None => true,
        };
        return match shard_ev.direction() {
            EdgeVersionDirection::Forward => {
                match shard_ev
                    .forward_override_at(local, tau)
                    .map_err(sidecar_error)?
                {
                    Some(Some((dst_node, sort_key))) if in_range(sort_key) => {
                        Ok(vec![EdgeEntry { dst_node, sort_key }])
                    }
                    _ => Ok(Vec::new()),
                }
            }
            EdgeVersionDirection::Reverse => {
                let mut entries = Vec::new();
                let max_sk = sort_key_range.map(|(_, hi)| hi);
                let lo_sk = sort_key_range.and_then(|(lo, _)| lo);
                let has_sk = shard_ev.has_sort_key();
                shard_ev
                    .reverse_visit_at_with_max_sk(
                        local,
                        tau,
                        None,
                        max_sk,
                        Some(1),
                        |dst_node, sort_key| {
                            if has_sk && lo_sk.is_some_and(|l| sort_key <= l) {
                                return Ok(true);
                            }
                            if in_range(sort_key) {
                                entries.push(EdgeEntry { dst_node, sort_key });
                            }
                            Ok(false)
                        },
                    )
                    .map_err(sidecar_error)?;
                Ok(entries)
            }
        };
    }

    let view = src_table.edges_for_node(src_node)
        .map_err(|e| TTGenError::SystemError(e.to_string()))?;
    let segments = view.relation_segments()
        .map_err(|e| TTGenError::SystemError(e.to_string()))?;
    let Some(segment) = segments.get(relation_idx) else { return Ok(Vec::new()); };
    if segment.count == 0 { return Ok(Vec::new()); }

    let entry_bytes = layout.entry_bytes;
    let dst_mask = layout.dst_mask;
    let dst_bits = layout.dst_bits;
    let sk_mask = layout.dest_sort_key_mask.unwrap_or(0);

    let num_entries = segment.count as usize;

    // Decode all edges
    let decode_entry = |idx: usize| -> EdgeEntry {
        let offset = idx * entry_bytes;
        let chunk = &segment.data[offset..offset + entry_bytes];
        let mut buf = [0u8; 16];
        buf[..entry_bytes].copy_from_slice(chunk);
        let val = u128::from_le_bytes(buf);
        let dst_node = (val & dst_mask as u128) as u64;
        let sort_key = if sk_mask > 0 {
            ((val >> dst_bits) & sk_mask as u128) as u64
        } else {
            0
        };
        EdgeEntry { dst_node, sort_key }
    };

    Ok(match sort_key_range {
        Some((lo, hi)) => {
            // Binary search for the range (lo, hi] within sorted edges.
            // Matches Kumo's temporal join: start < edge_ts AND end >= edge_ts.
            // Edges are sorted by sort key DESCENDING (newest first).
            // For descending data, `sk > X` is monotonic [true..., false...],
            // so partition_point gives the first index where sk <= X.
            let start = partition_point_by(num_entries, |i| {
                decode_entry(i).sort_key > hi
            });
            let end = lo
                .map(|lo| {
                    partition_point_by(num_entries, |i| decode_entry(i).sort_key > lo)
                })
                .unwrap_or(num_entries);
            (start..end).map(decode_entry).collect()
        }
        None => {
            // Return all edges
            (0..num_entries).map(decode_entry).collect()
        }
    })
}

/// Binary search helper: find the first index where predicate is false.
fn partition_point_by(len: usize, mut pred: impl FnMut(usize) -> bool) -> usize {
    let mut lo = 0;
    let mut hi = len;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if pred(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

// ─── Multi-hop recursive traversal ──────────────────────────────────────────

/// Walk a multi-hop path from `start_node`, calling `callback` at each final
/// destination. Time window is applied on the FIRST hop only (matching Kumo's
/// temporal join semantics — the first hop is the reverse FK with time-sorted
/// edges). Subsequent hops iterate ALL edges (no window, no filter).
///
/// The callback returns `bool`: true = continue, false = early exit
/// (for First, ListDistinct with limit).
///
/// Zero heap allocation for intermediates — uses O(path_depth) stack frames
/// via recursion. Path depth is typically 1-2, max ~3 in practice.
#[inline]
pub fn traverse_and_accumulate<F: FnMut(u64, u64) -> bool>(
    start: u64,
    path: &[ResolvedEdge],
    window: Option<SortKeyWindow>,
    is_first_hop: bool,
    callback: &mut F,
) -> bool {
    traverse_and_accumulate_at_checked(
        start,
        path,
        window,
        is_first_hop,
        None,
        &mut |dst, sk| Ok(callback(dst, sk)),
    )
    .unwrap_or(true)
}

/// Fallible point-in-time traversal that threads `tau` through every hop and
/// propagates edge-reader, sidecar, and callback failures instead of dropping edges.
#[inline]
pub(crate) fn traverse_and_accumulate_at_checked<F: FnMut(u64, u64) -> TTGenResult<bool>>(
    start: u64,
    path: &[ResolvedEdge],
    window: Option<SortKeyWindow>,
    is_first_hop: bool,
    tau: Option<i64>,
    callback: &mut F,
) -> TTGenResult<bool> {
    if path.is_empty() {
        return Ok(true);
    }

    let edge = &path[0];
    // Apply window only on the first hop (reverse FK with sort keys).
    let hop_window = if is_first_hop { window } else { None };

    let entries = iter_edge_at_checked(
        &edge.src_table,
        edge.relation_idx,
        &edge.layout,
        start,
        hop_window,
        tau,
    )?;

    if path.len() == 1 {
        // Last hop — deliver results to callback
        for entry in entries {
            if !callback(entry.dst_node, entry.sort_key)? {
                return Ok(false); // early exit propagates up
            }
        }
        Ok(true)
    } else {
        // Not last hop — recurse into remaining hops
        for entry in entries {
            if !traverse_and_accumulate_at_checked(
                entry.dst_node,
                &path[1..],
                window,
                false,
                tau,
                callback,
            )? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Traversal for `HistorySemantics::FactTime`:
/// - First hop: if reverse mutable FK in sidecar, scans intervals overlapping `(win_lo, win_hi]`,
///   checks `sort_key_window`, decodes `fact_ts` from `edge.sort_key_decoder` (falling back to
///   `win_hi`), and accepts iff `t_start <= fact_ts && fact_ts < t_end`. Otherwise traverses at
///   `Some(win_hi)` and decodes `fact_ts`.
/// - Subsequent hops: traversed at `Some(fact_ts)`.
/// - Passes `(final_dst, final_sort_key, fact_ts)` to `callback`.
pub(crate) fn traverse_fact_time_checked<F: FnMut(u64, u64, i64) -> TTGenResult<bool>>(
    start: u64,
    path: &[ResolvedEdge],
    sort_key_window: Option<SortKeyWindow>,
    win_lo: Option<i64>,
    win_hi: i64,
    callback: &mut F,
) -> TTGenResult<bool> {
    if path.is_empty() {
        return Ok(true);
    }
    let edge = &path[0];
    let candidate_sk_window = match sort_key_window {
        Some((Some(lo), hi)) if edge.exact_fact_time_col_idx.is_some() => {
            let widened_lo = edge
                .encoder
                .as_ref()
                .and_then(|enc| enc.widen_lower_by_one_bucket(lo));
            Some((widened_lo, hi))
        }
        other => other,
    };
    let in_sk_window = |sk: u64| match candidate_sk_window {
        Some((lo, hi)) => sk <= hi && lo.is_none_or(|l| sk > l),
        None => true,
    };
    let is_forward_mutable_fk = edge
        .src_table
        .edge_versions_for_relation(edge.relation_idx)
        .is_some_and(|ev| ev.direction() == EdgeVersionDirection::Forward);
    let decode_fact_ts = |dst_node: u64, sk: u64| {
        if is_forward_mutable_fk {
            return win_hi;
        }
        if let Some(col_idx) = edge.exact_fact_time_col_idx {
            if let Some(ts) = read_column_i64(&edge.dst_table, dst_node, col_idx) {
                return ts;
            }
        }
        edge.sort_key_decoder
            .as_ref()
            .and_then(|dec| dec.decode(sk).0)
            .unwrap_or(win_hi)
    };

    if let Some((shard_ev, local, _)) =
        edge_version_override(&edge.src_table, edge.relation_idx, start, Some(win_hi))?
    {
        if shard_ev.direction() == EdgeVersionDirection::Reverse {
            let mut stopped = false;
            let mut cb_err: Option<TTGenError> = None;
            let has_sk = shard_ev.has_sort_key();
            let max_sk = candidate_sk_window.map(|(_, hi)| hi);
            // Pass limit = Some(1) and return Ok(true) ONLY to stop early (early-exit or error).
            shard_ev
                .reverse_visit_overlapping_with_max_sk(
                    local,
                    win_lo,
                    win_hi,
                    None,
                    max_sk,
                    Some(1),
                    |dst_node, sk, t_start, t_end| {
                        if has_sk
                            && candidate_sk_window
                                .is_some_and(|(lo, _)| lo.is_some_and(|l| sk <= l))
                        {
                            return Ok(true);
                        }
                        if !in_sk_window(sk) {
                            return Ok(false);
                        }
                        let fact_ts = decode_fact_ts(dst_node, sk);
                        if !(win_lo.is_none_or(|l| fact_ts > l) && fact_ts <= win_hi) {
                            return Ok(false);
                        }
                        if !(t_start <= fact_ts && (t_end == i64::MAX || fact_ts < t_end)) {
                            return Ok(false);
                        }
                        let res = if path.len() == 1 {
                            callback(dst_node, sk, fact_ts)
                        } else {
                            traverse_and_accumulate_at_checked(
                                dst_node,
                                &path[1..],
                                None,
                                false,
                                Some(fact_ts),
                                &mut |final_dst, final_sk| callback(final_dst, final_sk, fact_ts),
                            )
                        };
                        match res {
                            Ok(true) => Ok(false),
                            Ok(false) => {
                                stopped = true;
                                Ok(true)
                            }
                            Err(err) => {
                                cb_err = Some(err);
                                Ok(true)
                            }
                        }
                    },
                )
                .map_err(sidecar_error)?;
            if let Some(err) = cb_err {
                return Err(err);
            }
            return Ok(!stopped);
        }
    }

    let entries = iter_edge_at_checked(
        &edge.src_table,
        edge.relation_idx,
        &edge.layout,
        start,
        candidate_sk_window,
        Some(win_hi),
    )?;
    for entry in entries {
        let fact_ts = decode_fact_ts(entry.dst_node, entry.sort_key);
        if !(win_lo.is_none_or(|l| fact_ts > l) && fact_ts <= win_hi) {
            continue;
        }
        let keep_going = if path.len() == 1 {
            callback(entry.dst_node, entry.sort_key, fact_ts)?
        } else {
            traverse_and_accumulate_at_checked(
                entry.dst_node,
                &path[1..],
                None,
                false,
                Some(fact_ts),
                &mut |final_dst, final_sk| callback(final_dst, final_sk, fact_ts),
            )?
        };
        if !keep_going {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Intersect `(win_lo, win_hi]` with the edge's active interval `[t_start, t_end_opt)`.
/// Returns `None` if the discrete intersection is empty.
#[inline]
fn intersect_window_with_interval(
    win_lo: Option<i64>,
    win_hi: i64,
    t_start: i64,
    t_end_opt: Option<i64>,
) -> Option<(Option<i64>, i64)> {
    let edge_lo = (t_start > i64::MIN).then(|| t_start - 1);
    let sub_lo = match (win_lo, edge_lo) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let sub_hi = match t_end_opt {
        Some(e) if e > i64::MIN => win_hi.min(e - 1),
        Some(_) => return None,
        None => win_hi,
    };
    if sub_lo.is_some_and(|l| l >= sub_hi) {
        return None;
    }
    Some((sub_lo, sub_hi))
}

/// Traversal for `HistorySemantics::AnytimeInWindow`:
/// visits every edge overlapping `(win_lo, win_hi]` (filtered by `sort_key_window` on the first
/// hop) and propagates the exact intersected active sub-window `(sub_lo, sub_hi]` down the path
/// so multi-hop edges and destination row filters are evaluated simultaneously (`∃ t: edge(t) ∧ filter(t)`).
///
/// Deduplication of bounced destination nodes (`A -> B -> A`) is intentionally performed by the
/// caller *after* evaluating the destination filter, so an earlier non-matching bounce does not
/// mask a later matching bounce.
pub(crate) fn traverse_anytime_in_window_checked<
    F: FnMut(u64, u64, Option<i64>, i64) -> TTGenResult<bool>,
>(
    start: u64,
    path: &[ResolvedEdge],
    sort_key_window: Option<SortKeyWindow>,
    is_first_hop: bool,
    win_lo: Option<i64>,
    win_hi: i64,
    callback: &mut F,
) -> TTGenResult<bool> {
    if path.is_empty() || win_lo.is_some_and(|l| l >= win_hi) {
        return Ok(true);
    }
    let edge = &path[0];
    let hop_window = if is_first_hop {
        match sort_key_window {
            Some((Some(lo), hi)) if edge.exact_fact_time_col_idx.is_some() => {
                let widened_lo = edge
                    .encoder
                    .as_ref()
                    .and_then(|enc| enc.widen_lower_by_one_bucket(lo));
                Some((widened_lo, hi))
            }
            other => other,
        }
    } else {
        None
    };
    let in_sk_window = |sk: u64| match hop_window {
        Some((lo, hi)) => sk <= hi && lo.is_none_or(|l| sk > l),
        None => true,
    };
    let fact_start_ts = |dst_node: u64, sk: u64| -> Option<i64> {
        if !is_first_hop || sort_key_window.is_none() {
            return None;
        }
        if let Some(col_idx) = edge.exact_fact_time_col_idx {
            if let Some(ts) = read_column_i64(&edge.dst_table, dst_node, col_idx) {
                return Some(ts);
            }
        }
        edge.sort_key_decoder.as_ref().and_then(|dec| dec.decode(sk).0)
    };

    if let Some((shard_ev, local, _)) =
        edge_version_override(&edge.src_table, edge.relation_idx, start, Some(win_hi))?
    {
        let mut stopped = false;
        let mut cb_err: Option<TTGenError> = None;
        match shard_ev.direction() {
            EdgeVersionDirection::Reverse => {
                let has_sk = shard_ev.has_sort_key();
                let max_sk = hop_window.map(|(_, hi)| hi);
                shard_ev
                    .reverse_visit_overlapping_with_max_sk(
                        local,
                        win_lo,
                        win_hi,
                        None,
                        max_sk,
                        Some(1),
                        |dst_node, sk, t_start, t_end| {
                            if has_sk
                                && hop_window.is_some_and(|(lo, _)| lo.is_some_and(|l| sk <= l))
                            {
                                return Ok(true);
                            }
                            if !in_sk_window(sk) {
                                return Ok(false);
                            }
                            let eff_start = match fact_start_ts(dst_node, sk) {
                                Some(fts) => {
                                    if edge.exact_fact_time_col_idx.is_some()
                                        && !(win_lo.is_none_or(|l| fts > l) && fts <= win_hi)
                                    {
                                        return Ok(false);
                                    }
                                    t_start.max(fts)
                                }
                                None => t_start,
                            };
                            let t_end_opt = (t_end != i64::MAX).then_some(t_end);
                            let Some((sub_lo, sub_hi)) =
                                intersect_window_with_interval(win_lo, win_hi, eff_start, t_end_opt)
                            else {
                                return Ok(false);
                            };
                            let res = if path.len() == 1 {
                                callback(dst_node, sk, sub_lo, sub_hi)
                            } else {
                                traverse_anytime_in_window_checked(
                                    dst_node,
                                    &path[1..],
                                    sort_key_window,
                                    false,
                                    sub_lo,
                                    sub_hi,
                                    callback,
                                )
                            };
                            match res {
                                Ok(true) => Ok(false),
                                Ok(false) => {
                                    stopped = true;
                                    Ok(true)
                                }
                                Err(err) => {
                                    cb_err = Some(err);
                                    Ok(true)
                                }
                            }
                        },
                    )
                    .map_err(sidecar_error)?;
            }
            EdgeVersionDirection::Forward => {
                shard_ev
                    .forward_visit_in_range(local, win_lo, win_hi, |t_start, t_end, dst_node, sk| {
                        if !in_sk_window(sk) {
                            return Ok(true);
                        }
                        let Some((sub_lo, sub_hi)) =
                            intersect_window_with_interval(win_lo, win_hi, t_start, t_end)
                        else {
                            return Ok(true);
                        };
                        let res = if path.len() == 1 {
                            callback(dst_node, sk, sub_lo, sub_hi)
                        } else {
                            traverse_anytime_in_window_checked(
                                dst_node,
                                &path[1..],
                                sort_key_window,
                                false,
                                sub_lo,
                                sub_hi,
                                callback,
                            )
                        };
                        match res {
                            Ok(true) => Ok(true),
                            Ok(false) => {
                                stopped = true;
                                Ok(false)
                            }
                            Err(err) => {
                                cb_err = Some(err);
                                Ok(false)
                            }
                        }
                    })
                    .map_err(sidecar_error)?;
            }
        }
        if let Some(err) = cb_err {
            return Err(err);
        }
        return Ok(!stopped);
    }

    let entries = iter_edge_at_checked(
        &edge.src_table,
        edge.relation_idx,
        &edge.layout,
        start,
        hop_window,
        Some(win_hi),
    )?;
    for entry in entries {
        let (sub_lo, sub_hi) = match fact_start_ts(entry.dst_node, entry.sort_key) {
            Some(fts) => {
                if edge.exact_fact_time_col_idx.is_some()
                    && !(win_lo.is_none_or(|l| fts > l) && fts <= win_hi)
                {
                    continue;
                }
                let Some(iv) = intersect_window_with_interval(win_lo, win_hi, fts, None) else {
                    continue;
                };
                iv
            }
            None => (win_lo, win_hi),
        };
        let keep_going = if path.len() == 1 {
            callback(entry.dst_node, entry.sort_key, sub_lo, sub_hi)?
        } else {
            traverse_anytime_in_window_checked(
                entry.dst_node,
                &path[1..],
                sort_key_window,
                false,
                sub_lo,
                sub_hi,
                callback,
            )?
        };
        if !keep_going {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Collect the deduplicated descending union of node-version change ticks and
/// forward mutable-FK transition ticks for `(table, node_id)` in `(win_lo, win_hi]`.
pub(crate) fn collect_virtual_version_ticks(
    table: &TableReader,
    node_id: u64,
    win_lo: Option<i64>,
    win_hi: i64,
    out: &mut Vec<i64>,
) -> TTGenResult<()> {
    out.clear();
    let Some((shard_idx, local)) = table.shard_for_node(node_id) else {
        return Ok(());
    };
    if let Some(sv) = table.shard_versions_ref(shard_idx) {
        sv.change_ticks_in_range(local, win_lo, win_hi, out)
            .map_err(sidecar_error)?;
    }
    for rel_idx in 0..table.relations().len() {
        if let Some(rel_ev) = table.edge_versions_for_relation(rel_idx) {
            if rel_ev.direction() == EdgeVersionDirection::Forward {
                if let Some(shard_ev) = rel_ev.shard(shard_idx) {
                    shard_ev
                        .forward_change_ticks_in_range(local, win_lo, win_hi, out)
                        .map_err(sidecar_error)?;
                }
            }
        }
    }
    out.sort_unstable_by(|a, b| b.cmp(a));
    out.dedup();
    Ok(())
}

/// Read a node's rowpack bytes at cutoff `tau`, splicing from `ShardVersions`
/// into `scratch` when `table.has_versions()` and an older version applies.
pub(crate) fn read_versioned_row_at<'a>(
    table: &'a TableReader,
    node_id: u64,
    tau: Option<i64>,
    scratch: &'a mut Vec<u8>,
) -> TTGenResult<Option<&'a [u8]>> {
    let base = node_row_checked(table, node_id)?;
    if !table.has_versions() {
        return Ok(base);
    }
    let Some(tau) = tau else {
        return Ok(base);
    };
    let Some((shard_idx, local)) = table.shard_for_node(node_id) else {
        return Ok(base);
    };
    let Some(shard_versions) = table.shard_versions_ref(shard_idx) else {
        return Ok(base);
    };
    if !shard_versions.has_version(local).map_err(sidecar_error)? {
        return Ok(base);
    }
    let (Some(base_bytes), Some(decoder)) = (base, table.node_data_decoder()) else {
        return Err(sidecar_error(format!(
            "node {node_id} has versions but no feature data"
        )));
    };
    scratch.clear();
    match shard_versions
        .row_at(local, tau, base_bytes, decoder, scratch)
        .map_err(sidecar_error)?
    {
        None | Some(0) => Ok(Some(base_bytes)),
        Some(_) => Ok(Some(scratch.as_slice())),
    }
}

// ─── Column value reading ────────────────────────────────────────────────────

/// Read a single column value from a node's rowpack data.
///
/// Returns None if the node has no data or the column is null.
///
/// Note: we use `view.node_data()` to get raw rowpack bytes directly,
/// NOT `table.decode_node_data()` which converts rowpack→msgpack (for Arrow export).
/// `decode_column_value` expects raw rowpack input.
pub fn read_column_value(
    table: &Arc<TableReader>,
    node_id: u64,
    col_idx: usize,
) -> Option<Value> {
    row_column_value(table, node_row(table, node_id), col_idx)
}

/// A node's raw rowpack bytes, or `None` if it has none or cannot be read.
pub fn node_row(table: &TableReader, node_id: u64) -> Option<&[u8]> {
    table.edges_for_node(node_id).ok()?.node_data().ok()?
}

/// Fallible counterpart to [`node_row`] that propagates index/reader errors
/// instead of turning failed reads into `Ok(None)`.
pub fn node_row_checked(table: &TableReader, node_id: u64) -> TTGenResult<Option<&[u8]>> {
    let view = table
        .edges_for_node(node_id)
        .map_err(|e| TTGenError::SystemError(e.to_string()))?;
    view.node_data()
        .map_err(|e| TTGenError::SystemError(e.to_string()))
}

pub(crate) struct VersionedRow<'a> {
    base: &'a [u8],
    decoder: &'a RowPackDecoder,
    shard: &'a ShardVersions,
    local: u64,
    spliced: Vec<u8>,
    spliced_version: u32,
}

impl<'a> VersionedRow<'a> {
    pub fn new(
        table: &'a TableReader,
        node_id: u64,
        base: Option<&'a [u8]>,
    ) -> TTGenResult<Option<Self>> {
        let versions = table
            .shard_for_node(node_id)
            .and_then(|(shard, local)| Some((table.shard_versions_ref(shard)?, local)));
        let Some((shard, local)) = versions else {
            return Ok(None);
        };
        if !shard.has_version(local).map_err(sidecar_error)? {
            return Ok(None);
        }
        let (Some(base), Some(decoder)) = (base, table.node_data_decoder()) else {
            return Err(sidecar_error(format!(
                "node {node_id} has versions but no feature data"
            )));
        };
        Ok(Some(Self {
            base,
            decoder,
            shard,
            local,
            spliced: Vec::new(),
            spliced_version: 0,
        }))
    }

    pub fn version(&self, tau: i64) -> TTGenResult<u32> {
        self.shard
            .version_at(self.local, tau)
            .map_err(sidecar_error)
    }

    pub fn row(&mut self, version: u32) -> TTGenResult<Option<&[u8]>> {
        if version == 0 {
            return Ok(Some(self.base));
        }
        if version != self.spliced_version {
            let spliced = &mut self.spliced;
            spliced.clear();
            self.shard
                .row(self.decoder, self.local, version, self.base, spliced)
                .map_err(sidecar_error)?;
            self.spliced_version = version;
        }
        Ok(Some(&self.spliced))
    }
}

pub(crate) fn sidecar_error(error: impl std::fmt::Display) -> TTGenError {
    TTGenError::SystemError(format!("versions sidecar: {error:#}"))
}

/// [`read_column_value`] on a row already fetched with [`node_row`].
pub fn row_column_value(table: &TableReader, row: Option<&[u8]>, col_idx: usize) -> Option<Value> {
    let decoder = table.node_data_decoder()?;
    let raw_data = decoder.row_or_null(row?);

    let mut scratch = RowPackDecodeScratch::default();
    let value_ref = decoder
        .decode_column_value(raw_data, col_idx, &mut scratch)
        .ok()?;

    match value_ref {
        ValueRef::Null => None,
        _ => Some(value_ref_to_value(&value_ref, decoder.clock())),
    }
}

/// [`read_column_value`] for computing with and comparing values: a decimal
/// reads as its number instead of its text. Keys keep [`read_column_value`].
pub fn read_column_number(table: &TableReader, node_id: u64, col_idx: usize) -> Option<Value> {
    row_column_number(table, node_row(table, node_id), col_idx)
}

/// [`read_column_number`] on a row already fetched with [`node_row`].
pub fn row_column_number(table: &TableReader, row: Option<&[u8]>, col_idx: usize) -> Option<Value> {
    let value = row_column_value(table, row, col_idx)?;
    let kind = table.node_data_decoder()?.context().columns[col_idx].logical_type;
    Some(match (kind, value) {
        (IngestedType::Decimal128 | IngestedType::Decimal256, Value::Str(text)) => {
            Value::Float(text.parse().ok()?)
        }
        (_, value) => value,
    })
}

/// Read a column value, distinguishing explicit NULL from missing data.
///
/// Returns:
/// - `Some(Some(value))` — column has a non-null value
/// - `Some(None)` — column is explicitly NULL in rowpack
/// - `None` — node data is missing or undecodable
pub fn read_column_value_nullable(
    table: &Arc<TableReader>,
    node_id: u64,
    col_idx: usize,
) -> Option<Option<Value>> {
    let view = table.edges_for_node(node_id).ok()?;
    let decoder = table.node_data_decoder()?;
    let raw_data = decoder.row_or_null(view.node_data().ok()??);

    let mut scratch = RowPackDecodeScratch::default();
    let value_ref = decoder
        .decode_column_value(raw_data, col_idx, &mut scratch)
        .ok()?;

    match value_ref {
        ValueRef::Null => Some(None),
        _ => Some(Some(value_ref_to_value(&value_ref, decoder.clock()))),
    }
}

/// Read a column as f64 from a row already fetched with [`node_row`] / [`read_versioned_row_at`].
pub fn row_column_f64(
    table: &TableReader,
    row: Option<&[u8]>,
    col_idx: usize,
) -> Option<f64> {
    row_column_number(table, row, col_idx).and_then(|v| match v {
        Value::Int(i) => Some(i as f64),
        Value::Float(f) => Some(f),
        _ => None,
    })
}

/// Read a column as f64 from a node's rowpack data.
/// Returns `None` if the column is NULL or if the node data is missing,
/// matching SQL/Spark NULL-skip semantics for aggregations.
pub fn read_column_f64(
    table: &Arc<TableReader>,
    node_id: u64,
    col_idx: usize,
) -> Option<f64> {
    row_column_f64(table, node_row(table, node_id), col_idx)
}

/// Read a column as i64 from a node's rowpack data.
/// Returns None if the column is NULL or if the node data is missing.
pub fn read_column_i64(
    table: &Arc<TableReader>,
    node_id: u64,
    col_idx: usize,
) -> Option<i64> {
    read_column_value_nullable(table, node_id, col_idx)?.and_then(|v| match v {
        Value::Int(i) => Some(i),
        Value::Float(f) => Some(f as i64),
        _ => None,
    })
}

// ─── Multicat dispatch (kumo#28400) ─────────────────────────────────────────
//
// For source columns declared `stype=multicategorical`, every TT-gen read site
// must observe per-token (not per-row-value). Post-#28478 + post-validator
// (graph_config::validate) the executor sees only two multicat-relevant
// shapes; the legacy delimited-string shape is flipped to `StringArray` at
// ingest, and the no-delim scalar shape is rejected at config validation as
// degenerate (use `stype=categorical` for single-token-per-row columns):
//   `IngestedType::StringArray`  → list-aware decode, iterate `&[&str]`.
//   `IngestedType::Int64Array`   → list-aware decode, iterate `&[i64]`.
//   `IngestedType::Float*Array`  → not supported as multicat (precision drift,
//                                   NaN/inf semantics); the resolver rejects
//                                   these plans before reaching here.
//
// For non-multicat sources, the legacy whole-cell `read_column_value` path is
// preserved verbatim. Each closure returns `bool` ("keep going"); the helper
// stops dispatch on the first `false` to support per-site early-exit (e.g.
// `LIST_DISTINCT` limit).

/// One observation passed to the per-row closure by [`dispatch_multicat_source`].
pub enum MulticatToken<'a> {
    /// Per-token observation for a multicat source: borrowed string slice.
    Str(&'a str),
    /// Per-token observation for a multicat source: integer element.
    Int(i64),
    /// Whole-cell legacy observation (non-multicat source, or multicat
    /// declared on a scalar non-string column where per-token semantics
    /// don't apply).
    Legacy(Value),
}

/// Outcome of [`dispatch_multicat_source`]. Distinguishes "source NULL"
/// (caller should treat as no value observed) from "source present, observe
/// invoked some number of times (possibly zero)" (caller may emit a result,
/// even an empty list, depending on its semantics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MulticatDispatchOutcome {
    /// Source row was NULL or had no node data; closure was not invoked.
    /// Direct-column callers (Route A) treat this as "skip this row" rather
    /// than emitting an empty target list. Aggregate callers ignore the
    /// distinction (NULL row contributes nothing, traversal continues).
    SourceNull,
    /// Source row was present and the closure was invoked zero or more
    /// times. The outer traversal should continue (no early-exit signaled).
    Continue,
    /// Source row was present and the closure returned `false` to signal
    /// early-exit (e.g., LIST_DISTINCT limit reached). The outer traversal
    /// should stop.
    Stop,
}

impl MulticatDispatchOutcome {
    /// Returns true when the closure was passed a present source — i.e.,
    /// observation was attempted (even if the list contained zero tokens).
    /// Equivalent to `!matches!(self, SourceNull)`.
    pub fn observed(self) -> bool {
        !matches!(self, MulticatDispatchOutcome::SourceNull)
    }

    /// Returns true when the outer traversal should keep going. Both
    /// `Continue` and `SourceNull` signal "no early-exit"; only `Stop`
    /// signals "break".
    pub fn keep_going(self) -> bool {
        !matches!(self, MulticatDispatchOutcome::Stop)
    }
}

/// Read a source column for one row, dispatching on
/// `(target_semantic_type, IngestedType)`. Calls `observe` once per token
/// (multicat native-list sources) or once per row (legacy / non-multicat
/// sources). Multicat sources are guaranteed to be native-list shaped on
/// disk: ingest's `normalize_multicat_pseudo_list` flips delimited scalars
/// to `StringArray` and `GraphConfig::validate` rejects no-delim scalar
/// multicat as a misdeclaration. The closure returns `false` to signal
/// early-exit (limit reached); the caller receives that as `Stop` and can
/// stop the outer traversal.
///
/// Post-#28478: ingest's `GraphConfig::normalize_multicat_pseudo_list` flips
/// `(stype=Multicategorical, dtype=String, delim=Some)` columns to
/// `IngestedType::StringArray` at convert time. The executor never sees a
/// multicat-with-delimiter scalar source. The `(Multicategorical, String)`
/// arm here covers only the no-delim single-token-per-row case (one cell =
/// one token). No `delim` parameter — ingest consumed it.
///
/// Float-list multicat sources are rejected at resolve time; if the helper
/// ever sees one, it falls through silently rather than emitting wrong data.
pub fn dispatch_multicat_source<F>(
    table: &Arc<TableReader>,
    node_id: u64,
    col_idx: usize,
    is_multicat: bool,
    observe: F,
) -> MulticatDispatchOutcome
where
    F: FnMut(MulticatToken<'_>) -> bool,
{
    dispatch_multicat_row(
        table,
        node_row(table, node_id),
        col_idx,
        is_multicat,
        observe,
    )
}

/// [`dispatch_multicat_source`] on a row already fetched with [`node_row`].
pub fn dispatch_multicat_row<F>(
    table: &TableReader,
    row: Option<&[u8]>,
    col_idx: usize,
    is_multicat: bool,
    mut observe: F,
) -> MulticatDispatchOutcome
where
    F: FnMut(MulticatToken<'_>) -> bool,
{
    use MulticatDispatchOutcome::*;
    let Some(decoder) = table.node_data_decoder() else {
        return SourceNull;
    };
    let Some(raw) = row else {
        return SourceNull;
    };
    let raw = decoder.row_or_null(raw);

    let logical_type = decoder.context().columns[col_idx].logical_type;

    if !is_multicat {
        // Legacy path — whole-cell observe.
        let mut scratch = RowPackDecodeScratch::default();
        let Ok(value_ref) = decoder.decode_column_value(raw, col_idx, &mut scratch) else {
            return SourceNull;
        };
        if matches!(value_ref, ValueRef::Null) {
            return SourceNull;
        }
        let value = value_ref_to_value(&value_ref, decoder.clock());
        return if observe(MulticatToken::Legacy(value)) {
            Continue
        } else {
            Stop
        };
    }

    match logical_type {
        IngestedType::StringArray => {
            let mut scratch = RowPackDecodeScratch::default();
            // `decode_column_value` errors out for StringArray (cannot return
            // borrowed `&[&str]` safely from a function returning a value);
            // use the closure-form decoder to keep the borrows scoped.
            let result = decoder.with_string_array_column(raw, col_idx, &mut scratch, |toks| {
                let mut keep = true;
                for &tok in toks {
                    if !observe(MulticatToken::Str(tok)) {
                        keep = false;
                        break;
                    }
                }
                keep
            });
            match result {
                Ok(Some(keep)) => if keep { Continue } else { Stop },
                Ok(None) => SourceNull,
                Err(_) => SourceNull,
            }
        }
        IngestedType::Int8Array
        | IngestedType::Int16Array
        | IngestedType::Int32Array
        | IngestedType::Int64Array => {
            let mut scratch = RowPackDecodeScratch::default();
            let Ok(value_ref) = decoder.decode_column_value(raw, col_idx, &mut scratch) else {
                return SourceNull;
            };
            // Each int-array width decodes to its own ValueRef variant; widen
            // to i64 for the shared multicat-token consumer.
            let mut emit = |ints: &[i64]| -> Result<bool, ()> {
                for &n in ints {
                    if !observe(MulticatToken::Int(n)) {
                        return Ok(false);
                    }
                }
                Ok(true)
            };
            let result = match value_ref {
                ValueRef::Int64Array(ints) => emit(ints),
                ValueRef::Int32Array(ints) => {
                    let widened: Vec<i64> = ints.iter().map(|&v| v as i64).collect();
                    emit(&widened)
                }
                ValueRef::Int16Array(ints) => {
                    let widened: Vec<i64> = ints.iter().map(|&v| v as i64).collect();
                    emit(&widened)
                }
                ValueRef::Int8Array(ints) => {
                    let widened: Vec<i64> = ints.iter().map(|&v| v as i64).collect();
                    emit(&widened)
                }
                ValueRef::Null => return SourceNull,
                _ => {
                    // Type mismatch on a multicat-declared column — defensive
                    // fallback. The resolver gate should have rejected this.
                    return SourceNull;
                }
            };
            match result {
                Ok(true) => Continue,
                Ok(false) => Stop,
                Err(_) => SourceNull,
            }
        }
        IngestedType::Float32Array
        | IngestedType::Float64Array
        | IngestedType::Float16Array => {
            // Resolve-time gate should have rejected this; defensive fallback.
            SourceNull
        }
        _ => {
            // Unreachable in practice: graph_config::validate rejects any
            // non-list ingested_dtype paired with stype=multicategorical, so
            // this branch can only fire if a malformed plan + legacy index
            // slip past. Treat as NULL so the caller skips the row instead
            // of falling back to legacy whole-cell observe (which produced
            // the silent zero-token bug pre-PR230).
            SourceNull
        }
    }
}

/// Convert a rowpack ValueRef to our Value type; dates become ticks of `clock`.
fn value_ref_to_value(vr: &ValueRef, clock: TimeUnit) -> Value {
    match vr {
        ValueRef::Null => Value::Int(0),
        ValueRef::Int64(v) => Value::Int(*v),
        ValueRef::Int32(v) => Value::Int(*v as i64),
        ValueRef::UInt64(v) => Value::Int(*v as i64),
        ValueRef::UInt32(v) => Value::Int(*v as i64),
        ValueRef::Float64(v) => Value::Float(*v),
        ValueRef::Float32(v) => Value::Float(*v as f64),
        ValueRef::Bool(b) => Value::Bool(*b),
        ValueRef::String(s) => Value::Str(s.to_string()),
        ValueRef::Bytes(b) => Value::Str(String::from_utf8_lossy(b).to_string()),
        ValueRef::Date(d) => Value::Int(convert_trunc(i64::from(*d), TimeUnit::Days, clock)),
        ValueRef::Timestamp(ticks) => Value::Int(*ticks),
        ValueRef::Decimal128(v) => Value::Float(*v as f64),
        _ => Value::Int(0), // Uuid, Ip, arrays, etc. → default
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_partition_point_ascending() {
        let data = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let idx = partition_point_by(data.len(), |i| data[i] < 5);
        assert_eq!(idx, 5);
    }

    #[test]
    fn test_partition_point_all_true() {
        let data = [0, 1, 2, 3, 4];
        let idx = partition_point_by(data.len(), |i| data[i] < 100);
        assert_eq!(idx, 5);
    }

    #[test]
    fn test_partition_point_all_false() {
        let idx = partition_point_by(5, |_| false);
        assert_eq!(idx, 0);
    }

    #[test]
    fn test_partition_point_empty() {
        let idx = partition_point_by(0, |_| true);
        assert_eq!(idx, 0);
    }

    #[test]
    fn test_partition_point_single_true() {
        let idx = partition_point_by(1, |_| true);
        assert_eq!(idx, 1);
    }

    #[test]
    fn test_partition_point_single_false() {
        let idx = partition_point_by(1, |_| false);
        assert_eq!(idx, 0);
    }

    // ─── Descending binary search correctness proofs ─────────────────────
    //
    // These tests prove that our binary search predicates correctly find
    // edges in (lo, hi] when edges are sorted DESCENDING by sort key.
    // This matches Kumo's temporal join: start < edge_ts AND end >= edge_ts.

    #[test]
    fn test_descending_search_all_inside() {
        // Edges (descending): [300, 200, 100], window (50, 400]
        // All inside → start=0, end=3
        let keys = [300u64, 200, 100];
        let lo = 50u64;
        let hi = 400u64;
        let start = partition_point_by(keys.len(), |i| keys[i] > hi);
        let end = partition_point_by(keys.len(), |i| keys[i] > lo);
        assert_eq!(start, 0);
        assert_eq!(end, 3);
        assert_eq!(end - start, 3);
    }

    #[test]
    fn test_descending_search_all_outside_above() {
        // Edges: [300, 200, 100], window (0, 50] → all above 50
        let keys = [300u64, 200, 100];
        let start = partition_point_by(keys.len(), |i| keys[i] > 50);
        let end = partition_point_by(keys.len(), |i| keys[i] > 0);
        assert_eq!(start, 3);
        assert_eq!(end, 3);
        assert_eq!(end - start, 0);
    }

    #[test]
    fn test_descending_search_all_outside_below() {
        // Edges: [300, 200, 100], window (400, 500] → all below 400
        let keys = [300u64, 200, 100];
        let start = partition_point_by(keys.len(), |i| keys[i] > 500);
        let end = partition_point_by(keys.len(), |i| keys[i] > 400);
        assert_eq!(start, 0);
        assert_eq!(end, 0);
        assert_eq!(end - start, 0);
    }

    #[test]
    fn test_descending_search_partial_window() {
        // Edges: [3000, 2000, 1000], window (1500, 2500]
        // Only 2000 is in range
        let keys = [3000u64, 2000, 1000];
        let start = partition_point_by(keys.len(), |i| keys[i] > 2500);
        let end = partition_point_by(keys.len(), |i| keys[i] > 1500);
        assert_eq!(start, 1); // first index where sk <= 2500
        assert_eq!(end, 2);   // first index where sk <= 1500
        let in_range: Vec<u64> = (start..end).map(|i| keys[i]).collect();
        assert_eq!(in_range, vec![2000]);
    }

    #[test]
    fn test_descending_search_boundary_exclusive_lo() {
        // Edges: [300, 200, 100], window (100, 250]
        // lo=100 is exclusive → edge 100 excluded
        let keys = [300u64, 200, 100];
        let start = partition_point_by(keys.len(), |i| keys[i] > 250);
        let end = partition_point_by(keys.len(), |i| keys[i] > 100);
        let in_range: Vec<u64> = (start..end).map(|i| keys[i]).collect();
        assert_eq!(in_range, vec![200]);
    }

    #[test]
    fn test_descending_search_boundary_inclusive_hi() {
        // Edges: [300, 200, 100], window (100, 300]
        // hi=300 is inclusive → edge 300 included
        let keys = [300u64, 200, 100];
        let start = partition_point_by(keys.len(), |i| keys[i] > 300);
        let end = partition_point_by(keys.len(), |i| keys[i] > 100);
        // sk > 300 → [false, false, false] → partition_point = 0
        // sk > 100 → [true, true, false] → partition_point = 2
        let in_range: Vec<u64> = (start..end).map(|i| keys[i]).collect();
        assert_eq!(in_range, vec![300, 200]);
    }

    #[test]
    fn test_descending_search_exact_match_single() {
        // Edges: [300, 200, 100], window (199, 200] → only 200
        let keys = [300u64, 200, 100];
        let start = partition_point_by(keys.len(), |i| keys[i] > 200);
        let end = partition_point_by(keys.len(), |i| keys[i] > 199);
        let in_range: Vec<u64> = (start..end).map(|i| keys[i]).collect();
        assert_eq!(in_range, vec![200]);
    }

    #[test]
    fn test_descending_search_empty_window() {
        // Edges: [300, 200, 100], window (150, 150] → empty (lo == hi)
        let keys = [300u64, 200, 100];
        let start = partition_point_by(keys.len(), |i| keys[i] > 150);
        let end = partition_point_by(keys.len(), |i| keys[i] > 150);
        assert_eq!(start, end);
    }

    #[test]
    fn test_descending_search_gap_window() {
        // Edges: [300, 100], window (150, 250] → no edges in gap
        let keys = [300u64, 100];
        let start = partition_point_by(keys.len(), |i| keys[i] > 250);
        let end = partition_point_by(keys.len(), |i| keys[i] > 150);
        assert_eq!(end - start, 0);
    }

    #[test]
    fn test_descending_search_duplicates() {
        // Edges: [300, 200, 200, 200, 100], window (150, 250]
        // All three 200s should be included
        let keys = [300u64, 200, 200, 200, 100];
        let start = partition_point_by(keys.len(), |i| keys[i] > 250);
        let end = partition_point_by(keys.len(), |i| keys[i] > 150);
        assert_eq!(end - start, 3);
    }

    #[test]
    fn test_descending_search_many_edges() {
        // 10 edges descending: 900, 800, ..., 0
        let keys: Vec<u64> = (0..10).rev().map(|i| i * 100).collect();
        // window (250, 750]
        let start = partition_point_by(keys.len(), |i| keys[i] > 750);
        let end = partition_point_by(keys.len(), |i| keys[i] > 250);
        let in_range: Vec<u64> = (start..end).map(|i| keys[i]).collect();
        assert_eq!(in_range, vec![700, 600, 500, 400, 300]);
    }
}
