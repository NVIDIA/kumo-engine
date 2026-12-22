// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Filter evaluation for row-level and stage-level filters.

use diskgraph_core::tt_builder::{CompareOp, Value};
use std::sync::Arc;

use diskgraph_index::edge_versions::EdgeVersionDirection;
use diskgraph_index::graph::TableReader;

use crate::errors::{TTGenError, TTGenResult};
use crate::ttgen_resolve::{
    row_filter_uses_versioned_data, ResolvedEdge, ResolvedRowFilter, ResolvedRowFilterLhs,
    ResolvedRowFilterRhs, ResolvedStageFilter, ResolvedStageFilterRhs,
};
use crate::ttgen_traversal::{
    dispatch_multicat_row, edge_version_override, node_row_checked, read_versioned_row_at,
    row_column_number, row_column_value, sidecar_error, MulticatDispatchOutcome, MulticatToken,
};

pub(crate) fn is_nullish_filter_value(value: &Option<Value>) -> bool {
    match value {
        None => true,
        Some(Value::Float(v)) => v.is_nan(),
        Some(_) => false,
    }
}

// ─── Row filter evaluation (per-destination, during traversal) ───────────────

/// Evaluate a row filter on a destination node during traversal.
///
/// `entity_cols` are pre-resolved entity column values (indexed by position
/// in the entity_col_indices array).
pub fn eval_row_filter(
    filter: &ResolvedRowFilter,
    current_node: u64,
    current_table: &Arc<TableReader>,
    entity_cols: &[Option<Value>],
) -> bool {
    eval_row_filter_at_checked(filter, current_node, current_table, entity_cols, None)
        .unwrap_or(false)
}

/// Fallible point-in-time counterpart to [`eval_row_filter`] that splices
/// `current_table` at `tau` when versioned and propagates sidecar/reader errors.
pub(crate) fn eval_row_filter_at_checked(
    filter: &ResolvedRowFilter,
    current_node: u64,
    current_table: &Arc<TableReader>,
    entity_cols: &[Option<Value>],
    tau: Option<i64>,
) -> TTGenResult<bool> {
    let mut scratch = Vec::new();
    let row = read_versioned_row_at(current_table, current_node, tau, &mut scratch)?;
    eval_row_filter_on_row_at_checked(filter, current_node, current_table, row, entity_cols, tau)
}

/// Evaluate `filter` on a single version subinterval `[valid_from, valid_to)` clipped to
/// `[lo_in, win_hi]`, checking all remote transition ticks when `has_remote_versions` is true.
#[allow(clippy::too_many_arguments)]
fn eval_row_filter_on_subinterval(
    filter: &ResolvedRowFilter,
    current_node: u64,
    current_table: &TableReader,
    row: Option<&[u8]>,
    entity_cols: &[Option<Value>],
    has_remote_versions: bool,
    lo_in: i64,
    win_hi: i64,
    valid_from: Option<i64>,
    valid_to: Option<i64>,
) -> TTGenResult<bool> {
    let sub_lo_in = valid_from.map_or(lo_in, |vf| vf.max(lo_in));
    let sub_hi = valid_to.map_or(win_hi, |vt| vt.saturating_sub(1).min(win_hi));
    if sub_lo_in > sub_hi {
        return Ok(false);
    }
    let v_tau = valid_from.unwrap_or(win_hi).clamp(sub_lo_in, sub_hi);
    if eval_row_filter_on_row_at_checked(
        filter,
        current_node,
        current_table,
        row,
        entity_cols,
        Some(v_tau),
    )? {
        return Ok(true);
    }
    if !has_remote_versions {
        return Ok(false);
    }
    let sub_lo = (sub_lo_in > i64::MIN).then(|| sub_lo_in - 1);
    let mut sample_ticks = Vec::new();
    sample_ticks.push(sub_hi);
    sample_ticks.push(sub_lo_in);
    collect_remote_filter_sample_ticks(
        filter,
        current_node,
        sub_lo,
        sub_lo_in,
        sub_hi,
        &mut sample_ticks,
    )?;
    sample_ticks.sort_unstable();
    sample_ticks.dedup();
    for t in sample_ticks {
        if t == v_tau {
            continue;
        }
        if eval_row_filter_on_row_at_checked(
            filter,
            current_node,
            current_table,
            row,
            entity_cols,
            Some(t),
        )? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Unified `AnytimeInWindow` version visitor for a single destination node.
///
/// - When `scan_all_versions` is `true` (e.g., `COUNT_DISTINCT` / `LIST_DISTINCT` over a changed
///   column), invokes `on_match(row_bytes)` for EVERY overlapping version of `current_node` whose
///   subinterval satisfies `filter` (including remote edge/node transitions via
///   `collect_remote_filter_sample_ticks`).
/// - When `scan_all_versions` is `false`, invokes `on_match(row_bytes)` at most once (on the
///   first matching version).
/// - Returns `Ok(false)` iff `on_match` requested an outer early exit; `Ok(true)` otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn visit_matching_versions_anytime_in_window<F>(
    filter: Option<&ResolvedRowFilter>,
    current_node: u64,
    current_table: &TableReader,
    entity_cols: &[Option<Value>],
    win_lo: Option<i64>,
    win_hi: i64,
    scan_all_versions: bool,
    scratch: &mut Vec<u8>,
    mut on_match: F,
) -> TTGenResult<bool>
where
    F: FnMut(Option<&[u8]>) -> TTGenResult<bool>,
{
    if win_lo.is_some_and(|l| l >= win_hi) {
        return Ok(true);
    }
    let has_remote_versions = filter.is_some_and(row_filter_uses_versioned_data);
    if !scan_all_versions && !current_table.has_versions() && !has_remote_versions {
        let base = node_row_checked(current_table, current_node)?;
        if let Some(f) = filter {
            if !eval_row_filter_on_row_at_checked(
                f,
                current_node,
                current_table,
                base,
                entity_cols,
                Some(win_hi),
            )? {
                return Ok(true);
            }
        }
        return on_match(base);
    }

    let lo_in = win_lo.map_or(i64::MIN, |l| l + 1);

    let matches_subinterval = |row: Option<&[u8]>,
                               valid_from: Option<i64>,
                               valid_to: Option<i64>|
     -> TTGenResult<bool> {
        match filter {
            Some(f) => eval_row_filter_on_subinterval(
                f,
                current_node,
                current_table,
                row,
                entity_cols,
                has_remote_versions,
                lo_in,
                win_hi,
                valid_from,
                valid_to,
            ),
            None => {
                let sub_lo_in = valid_from.map_or(lo_in, |vf| vf.max(lo_in));
                let sub_hi = valid_to.map_or(win_hi, |vt| vt.saturating_sub(1).min(win_hi));
                Ok(sub_lo_in <= sub_hi)
            }
        }
    };

    if current_table.has_versions() {
        if let Some((shard_idx, local)) = current_table.shard_for_node(current_node) {
            if let Some(sv) = current_table.shard_versions_ref(shard_idx) {
                if sv.has_version(local).map_err(sidecar_error)? {
                    let (Some(base), Some(decoder)) = (
                        node_row_checked(current_table, current_node)?,
                        current_table.node_data_decoder(),
                    ) else {
                        return Err(sidecar_error(format!(
                            "node {current_node} has versions but no feature data"
                        )));
                    };
                    let mut outer_stopped = false;
                    let mut cb_err: Option<TTGenError> = None;
                    sv.visit_versions_in_range(
                        local,
                        win_lo,
                        win_hi,
                        base,
                        decoder,
                        scratch,
                        |_, valid_from, valid_to, row_bytes| {
                            match matches_subinterval(Some(row_bytes), valid_from, valid_to) {
                                Ok(false) => Ok(true),
                                Ok(true) => match on_match(Some(row_bytes)) {
                                    Ok(keep_going) => {
                                        if !keep_going {
                                            outer_stopped = true;
                                            Ok(false)
                                        } else {
                                            Ok(scan_all_versions)
                                        }
                                    }
                                    Err(err) => {
                                        cb_err = Some(err);
                                        Ok(false)
                                    }
                                },
                                Err(err) => {
                                    cb_err = Some(err);
                                    Ok(false)
                                }
                            }
                        },
                    )
                    .map_err(sidecar_error)?;
                    if let Some(err) = cb_err {
                        return Err(err);
                    }
                    return Ok(!outer_stopped);
                }
            }
        }
    }

    let base = node_row_checked(current_table, current_node)?;
    if matches_subinterval(base, None, None)? {
        return on_match(base);
    }
    Ok(true)
}

fn collect_remote_filter_sample_ticks(
    filter: &ResolvedRowFilter,
    current_node: u64,
    sub_lo: Option<i64>,
    sub_lo_in: i64,
    sub_hi: i64,
    out: &mut Vec<i64>,
) -> TTGenResult<()> {
    let mut collect_path = |path: &[ResolvedEdge]| -> TTGenResult<()> {
        if path.is_empty() {
            return Ok(());
        }
        let mut current_nodes = vec![current_node];
        let mut next_nodes = Vec::new();
        let mut fticks = Vec::new();

        for edge in path {
            next_nodes.clear();
            for &node in &current_nodes {
                if let Some((shard_ev, local, _)) =
                    edge_version_override(&edge.src_table, edge.relation_idx, node, Some(sub_hi))?
                {
                    match shard_ev.direction() {
                        EdgeVersionDirection::Forward => {
                            // Include NULL_DST transition ticks as well as non-null transitions
                            // so `WHERE item.col IS NULL` / `NOT (...)` catches `A -> NULL -> B` gaps.
                            fticks.clear();
                            shard_ev
                                .forward_change_ticks_in_range(local, sub_lo, sub_hi, &mut fticks)
                                .map_err(sidecar_error)?;
                            for &t in &fticks {
                                out.push(t.clamp(sub_lo_in, sub_hi));
                                out.push(t.saturating_sub(1).clamp(sub_lo_in, sub_hi));
                            }
                            shard_ev
                                .forward_visit_in_range(local, sub_lo, sub_hi, |t_start, t_end, dst, _| {
                                    if t_start != i64::MIN {
                                        out.push(t_start.clamp(sub_lo_in, sub_hi));
                                        out.push(t_start.saturating_sub(1).clamp(sub_lo_in, sub_hi));
                                    }
                                    if let Some(te) = t_end {
                                        if te != i64::MAX {
                                            out.push(te.clamp(sub_lo_in, sub_hi));
                                            out.push(te.saturating_sub(1).clamp(sub_lo_in, sub_hi));
                                        }
                                    }
                                    next_nodes.push(dst);
                                    Ok(true)
                                })
                                .map_err(sidecar_error)?;
                        }
                        EdgeVersionDirection::Reverse => {
                            shard_ev
                                .reverse_visit_overlapping(
                                    local,
                                    sub_lo,
                                    sub_hi,
                                    None,
                                    None,
                                    |dst, _, t_start, t_end| {
                                        if t_start != i64::MIN {
                                            out.push(t_start.clamp(sub_lo_in, sub_hi));
                                            out.push(
                                                t_start.saturating_sub(1).clamp(sub_lo_in, sub_hi),
                                            );
                                        }
                                        if t_end != i64::MAX {
                                            out.push(t_end.clamp(sub_lo_in, sub_hi));
                                            out.push(
                                                t_end.saturating_sub(1).clamp(sub_lo_in, sub_hi),
                                            );
                                        }
                                        next_nodes.push(dst);
                                        Ok(true)
                                    },
                                )
                                .map_err(sidecar_error)?;
                        }
                    }
                } else {
                    let view = edge
                        .src_table
                        .edges_for_node(node)
                        .map_err(|e| TTGenError::SystemError(e.to_string()))?;
                    let segments = view
                        .relation_segments()
                        .map_err(|e| TTGenError::SystemError(e.to_string()))?;
                    if let Some(segment) = segments.get(edge.relation_idx) {
                        if segment.count == 1 {
                            let entry_bytes = segment.layout.entry_bytes;
                            let mut buf = [0u8; 16];
                            buf[..entry_bytes].copy_from_slice(&segment.data[..entry_bytes]);
                            let val = u128::from_le_bytes(buf);
                            let dst = (val & segment.layout.dst_mask as u128) as u64;
                            next_nodes.push(dst);
                        }
                    }
                }
            }
            next_nodes.sort_unstable();
            next_nodes.dedup();
            std::mem::swap(&mut current_nodes, &mut next_nodes);
            if current_nodes.is_empty() {
                break;
            }
        }

        if let Some(last) = path.last() {
            if last.dst_table.has_versions() {
                let mut rticks = Vec::new();
                for dst in current_nodes {
                    if let Some((sidx, rlocal)) = last.dst_table.shard_for_node(dst) {
                        if let Some(sv) = last.dst_table.shard_versions_ref(sidx) {
                            rticks.clear();
                            sv.change_ticks_in_range(rlocal, sub_lo, sub_hi, &mut rticks)
                                .map_err(sidecar_error)?;
                            for &t in &rticks {
                                out.push(t.clamp(sub_lo_in, sub_hi));
                                out.push(t.saturating_sub(1).clamp(sub_lo_in, sub_hi));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    };
    match filter {
        ResolvedRowFilter::Compare { lhs, rhs, .. } => {
            if let ResolvedRowFilterLhs::Remote { path, .. } = lhs {
                collect_path(path)?;
            }
            if let ResolvedRowFilterRhs::Remote { path, .. } = rhs {
                collect_path(path)?;
            }
            Ok(())
        }
        ResolvedRowFilter::And(fs) | ResolvedRowFilter::Or(fs) => {
            for f in fs {
                collect_remote_filter_sample_ticks(f, current_node, sub_lo, sub_lo_in, sub_hi, out)?;
            }
            Ok(())
        }
        ResolvedRowFilter::Not(f) => {
            collect_remote_filter_sample_ticks(f, current_node, sub_lo, sub_lo_in, sub_hi, out)
        }
    }
}

/// [`eval_row_filter`] on the node's row already fetched with [`node_row`],
/// so a filter over several columns reads the node once.
pub fn eval_row_filter_on_row(
    filter: &ResolvedRowFilter,
    current_node: u64,
    current_table: &TableReader,
    row: Option<&[u8]>,
    entity_cols: &[Option<Value>],
) -> bool {
    eval_row_filter_on_row_at_checked(filter, current_node, current_table, row, entity_cols, None)
        .unwrap_or(false)
}

/// Fallible point-in-time counterpart to [`eval_row_filter_on_row`] that
/// propagates edge-version sidecar and reader failures.
pub(crate) fn eval_row_filter_on_row_at_checked(
    filter: &ResolvedRowFilter,
    current_node: u64,
    current_table: &TableReader,
    row: Option<&[u8]>,
    entity_cols: &[Option<Value>],
    tau: Option<i64>,
) -> TTGenResult<bool> {
    Ok(eval_row_filter_sql(filter, current_node, current_table, row, entity_cols, tau)? == Some(true))
}

/// SQL three-valued logic: `None` is unknown, from a comparison with NULL.
/// A row passes only when the filter is true, so `NOT` keeps unknown rows out.
fn eval_row_filter_sql(
    filter: &ResolvedRowFilter,
    current_node: u64,
    current_table: &TableReader,
    row: Option<&[u8]>,
    entity_cols: &[Option<Value>],
    tau: Option<i64>,
) -> TTGenResult<Option<bool>> {
    let eval = |f| eval_row_filter_sql(f, current_node, current_table, row, entity_cols, tau);
    match filter {
        ResolvedRowFilter::Compare { lhs, op, rhs } => {
            // Membership (CONTAINS / NOT CONTAINS) is element-wise over a
            // multicategorical (native-list) column. It cannot go through the
            // scalar LHS read (`value_ref_to_value` collapses arrays to Int(0))
            // nor scalar `compare_values`; route it to per-token decode.
            if matches!(op, CompareOp::Contains | CompareOp::NotContains) {
                let Some(r) = resolve_row_rhs(rhs, current_node, current_table, entity_cols, tau)? else {
                    return Ok(None);
                };
                return eval_row_membership(lhs, op, &r, current_node, current_table, row, tau);
            }

            let l_opt = resolve_row_lhs(lhs, current_node, current_table, row, tau)?;

            match op {
                CompareOp::IsNull => return Ok(Some(is_nullish_filter_value(&l_opt))),
                CompareOp::IsNotNull => return Ok(Some(!is_nullish_filter_value(&l_opt))),
                _ => {}
            }

            let Some(l) = l_opt else {
                return Ok(None);
            };
            let Some(r) = resolve_row_rhs(rhs, current_node, current_table, entity_cols, tau)? else {
                return Ok(None);
            };
            Ok(Some(compare_values(&l, op, &r)))
        }
        ResolvedRowFilter::And(filters) => sql_fold(filters.iter().map(eval), false),
        ResolvedRowFilter::Or(filters) => sql_fold(filters.iter().map(eval), true),
        ResolvedRowFilter::Not(f) => Ok(eval(f)?.map(|b| !b)),
    }
}

/// SQL `AND` (`decisive` false) or `OR` (`decisive` true): `decisive` if any
/// operand is, else unknown if any operand is unknown.
fn sql_fold(
    operands: impl Iterator<Item = TTGenResult<Option<bool>>>,
    decisive: bool,
) -> TTGenResult<Option<bool>> {
    let mut unknown = false;
    for operand in operands {
        match operand? {
            Some(b) if b == decisive => return Ok(Some(decisive)),
            None => unknown = true,
            Some(_) => {}
        }
    }
    Ok((!unknown).then_some(!decisive))
}

fn resolve_row_lhs(
    lhs: &ResolvedRowFilterLhs,
    current_node: u64,
    current_table: &TableReader,
    row: Option<&[u8]>,
    tau: Option<i64>,
) -> TTGenResult<Option<Value>> {
    match lhs {
        ResolvedRowFilterLhs::Column { col_idx, .. } => {
            Ok(row_column_number(current_table, row, *col_idx))
        }
        ResolvedRowFilterLhs::VirtualChangedAt => Ok(tau.map(Value::Int)),
        ResolvedRowFilterLhs::Remote { path, col_idx } => {
            resolve_remote_value_at(path, current_node, *col_idx, tau)
        }
    }
}

/// Evaluate `CONTAINS` / `NOT CONTAINS` on the current row's LHS column.
///
/// `Contains`  → true iff the source column has a token equal to `rhs`.
/// `NotContains` → true iff the source has *no* matching token.
/// A NULL source is unknown for both.
///
/// Only a multicategorical (native-list) LHS column reaches the per-token
/// path. A scalar (non-multicat) LHS with a membership op degrades to a single
/// whole-cell equality test, so `genres = 'Comedy'` written as a CONTAINS still
/// behaves sanely rather than silently matching nothing.
fn eval_row_membership(
    lhs: &ResolvedRowFilterLhs,
    op: &CompareOp,
    rhs: &Value,
    current_node: u64,
    current_table: &TableReader,
    row: Option<&[u8]>,
    tau: Option<i64>,
) -> TTGenResult<Option<bool>> {
    let (col_idx, is_multicat) = match lhs {
        ResolvedRowFilterLhs::Column {
            col_idx,
            semantic_type,
        } => (
            *col_idx,
            semantic_type.as_deref() == Some("multicategorical"),
        ),
        ResolvedRowFilterLhs::VirtualChangedAt => {
            let Some(t) = tau else {
                return Ok(None);
            };
            return Ok(Some(compare_values(&Value::Int(t), op, rhs)));
        }
        // Remote (sub-traversal) membership is not produced by the compiler.
        // A scalar `Contains`/`NotContains` here is a `LIKE '%x%'` substring
        // test, so route the whole-cell value through `compare_values` (which
        // does `a.contains(b)` for strings) rather than equality.
        ResolvedRowFilterLhs::Remote { path, col_idx } => {
            let Some(value) = resolve_remote_value_at(path, current_node, *col_idx, tau)? else {
                return Ok(None);
            };
            return Ok(Some(compare_values(&value, op, rhs)));
        }
    };

    // Scalar (non-multicat) LHS: `Contains`/`NotContains` is a `LIKE '%x%'`
    // substring test on a string column, not per-token membership. Read the
    // whole cell and delegate to `compare_values` (`compare_str` does the
    // substring match), matching the behavior of every other scalar op.
    if !is_multicat {
        let Some(value) = row_column_value(current_table, row, col_idx) else {
            return Ok(None);
        };
        return Ok(Some(compare_values(&value, op, rhs)));
    }

    let mut any_match = false;
    let outcome = dispatch_multicat_row(current_table, row, col_idx, is_multicat, |tok| {
        if token_matches(&tok, rhs) {
            any_match = true;
            false // early-exit: one match settles Contains
        } else {
            true
        }
    });

    if outcome == MulticatDispatchOutcome::SourceNull {
        return Ok(None);
    }
    Ok(match op {
        CompareOp::Contains => Some(any_match),
        CompareOp::NotContains => Some(!any_match),
        _ => unreachable!("eval_row_membership only handles Contains/NotContains"),
    })
}

/// One decoded multicat token equals the RHS constant.
fn token_matches(tok: &MulticatToken<'_>, rhs: &Value) -> bool {
    match (tok, rhs) {
        (MulticatToken::Str(s), Value::Str(r)) => *s == r.as_str(),
        (MulticatToken::Int(n), Value::Int(r)) => n == r,
        (MulticatToken::Int(n), Value::Float(r)) => (*n as f64) == *r,
        // Legacy whole-cell (non-multicat source decoded as one value).
        (MulticatToken::Legacy(v), _) => values_equal(v, rhs),
        _ => false,
    }
}

/// Scalar equality used by the membership fallback paths.
fn values_equal(lhs: &Value, rhs: &Value) -> bool {
    compare_values(lhs, &CompareOp::Eq, rhs)
}

fn resolve_row_rhs(
    rhs: &ResolvedRowFilterRhs,
    current_node: u64,
    _current_table: &TableReader,
    entity_cols: &[Option<Value>],
    tau: Option<i64>,
) -> TTGenResult<Option<Value>> {
    match rhs {
        ResolvedRowFilterRhs::Constant(v) => Ok(Some(v.clone())),
        ResolvedRowFilterRhs::EntityColumn(idx) => {
            Ok(entity_cols.get(*idx).and_then(|v| v.clone()))
        }
        ResolvedRowFilterRhs::Remote { path, col_idx } => {
            resolve_remote_value_at(path, current_node, *col_idx, tau)
        }
    }
}

/// Follow a sub-traversal path from a node, taking the unique destination at
/// each hop (FK direction = many-to-one). When a hop has an edge-versions
/// sidecar and `current` is present in it, resolves the destination at `tau`.
pub(crate) fn resolve_remote_node_at(
    path: &[ResolvedEdge],
    start_node: u64,
    tau: Option<i64>,
) -> TTGenResult<Option<u64>> {
    let mut current = start_node;
    for edge in path {
        if let Some((shard_ev, local, tau)) =
            edge_version_override(&edge.src_table, edge.relation_idx, current, tau)?
        {
            match shard_ev.direction() {
                EdgeVersionDirection::Forward => {
                    match shard_ev
                        .forward_override_at(local, tau)
                        .map_err(sidecar_error)?
                    {
                        Some(Some((dst, _))) => {
                            current = dst;
                            continue;
                        }
                        _ => return Ok(None),
                    }
                }
                EdgeVersionDirection::Reverse => {
                    let mut found: Option<u64> = None;
                    let mut count = 0usize;
                    shard_ev
                        .reverse_visit_at(local, tau, None, Some(2), |dst, _| {
                            count += 1;
                            if count == 1 {
                                found = Some(dst);
                            }
                            Ok(true)
                        })
                        .map_err(sidecar_error)?;
                    if count != 1 {
                        if count > 1 {
                            tracing::error!(
                                count,
                                source_node = current,
                                relation_idx = edge.relation_idx,
                                "scalar relationship path has multiple destinations; treating value as null"
                            );
                        }
                        return Ok(None);
                    }
                    let Some(dst) = found else {
                        return Ok(None);
                    };
                    current = dst;
                    continue;
                }
            }
        }

        // Iterate edges and take first destination (FK = 1:1)
        let view = edge
            .src_table
            .edges_for_node(current)
            .map_err(|e| TTGenError::SystemError(e.to_string()))?;
        let segments = view
            .relation_segments()
            .map_err(|e| TTGenError::SystemError(e.to_string()))?;
        let Some(segment) = segments.get(edge.relation_idx) else {
            return Ok(None);
        };

        if segment.count == 0 {
            return Ok(None);
        }
        if segment.count > 1 {
            tracing::error!(
                count = segment.count,
                source_node = current,
                relation_idx = edge.relation_idx,
                "scalar relationship path has multiple destinations; treating value as null"
            );
            return Ok(None);
        }

        // Decode first edge entry
        let entry_bytes = segment.layout.entry_bytes;
        let chunk = &segment.data[..entry_bytes];
        let mut buf = [0u8; 16];
        buf[..entry_bytes].copy_from_slice(chunk);
        let val = u128::from_le_bytes(buf);
        current = (val & segment.layout.dst_mask as u128) as u64;
    }
    Ok(Some(current))
}

fn resolve_remote_value_at(
    path: &[ResolvedEdge],
    start_node: u64,
    col_idx: usize,
    tau: Option<i64>,
) -> TTGenResult<Option<Value>> {
    let Some(current) = resolve_remote_node_at(path, start_node, tau)? else {
        return Ok(None);
    };
    // Read column from final destination (splicing at `tau` if versioned), preserving NULL as None.
    let Some(last) = path.last() else {
        return Ok(None);
    };
    let mut scratch = Vec::new();
    let row = read_versioned_row_at(&last.dst_table, current, tau, &mut scratch)?;
    Ok(row_column_number(&last.dst_table, row, col_idx))
}

// ─── Stage filter evaluation (per entity-timestamp, between stages) ──────────

/// Evaluate a stage filter using computed aliases.
pub fn eval_stage_filter(
    filter: &ResolvedStageFilter,
    aliases: &[Option<Value>],
    entity_cols: &[Option<Value>],
    entity_table: &Arc<TableReader>,
    entity_node: u64,
) -> bool {
    eval_stage_filter_at_checked(filter, aliases, entity_cols, entity_table, entity_node, None)
        .unwrap_or(false)
}

/// Fallible point-in-time counterpart to [`eval_stage_filter`] that propagates
/// edge-version sidecar and reader failures.
pub(crate) fn eval_stage_filter_at_checked(
    filter: &ResolvedStageFilter,
    aliases: &[Option<Value>],
    entity_cols: &[Option<Value>],
    entity_table: &Arc<TableReader>,
    entity_node: u64,
    tau: Option<i64>,
) -> TTGenResult<bool> {
    match filter {
        ResolvedStageFilter::Compare { alias_idx, op, rhs } => {
            let l_opt = &aliases[*alias_idx];

            match op {
                CompareOp::IsNull => return Ok(is_nullish_filter_value(l_opt)),
                CompareOp::IsNotNull => return Ok(!is_nullish_filter_value(l_opt)),
                _ => {}
            }

            let l = match l_opt {
                Some(v) => v,
                None => return Ok(false), // alias not computed = filter fails (unless IsNull)
            };
            let r = match resolve_stage_rhs(rhs, aliases, entity_cols, entity_table, entity_node, tau)? {
                Some(v) => v,
                None => return Ok(false), // SQL tri-state: op with NULL evaluates to NULL (fails filter)
            };
            Ok(compare_values(l, op, &r))
        }
        ResolvedStageFilter::NonEmptyList { alias_idx } => {
            Ok(matches!(&aliases[*alias_idx], Some(Value::List(values)) if !values.is_empty()))
        }
        ResolvedStageFilter::And(filters) => {
            for f in filters {
                if !eval_stage_filter_at_checked(
                    f,
                    aliases,
                    entity_cols,
                    entity_table,
                    entity_node,
                    tau,
                )? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        ResolvedStageFilter::Or(filters) => {
            for f in filters {
                if eval_stage_filter_at_checked(
                    f,
                    aliases,
                    entity_cols,
                    entity_table,
                    entity_node,
                    tau,
                )? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        ResolvedStageFilter::Not(f) => Ok(!eval_stage_filter_at_checked(
            f,
            aliases,
            entity_cols,
            entity_table,
            entity_node,
            tau,
        )?),
    }
}

fn resolve_stage_rhs(
    rhs: &ResolvedStageFilterRhs,
    aliases: &[Option<Value>],
    entity_cols: &[Option<Value>],
    _entity_table: &Arc<TableReader>,
    entity_node: u64,
    tau: Option<i64>,
) -> TTGenResult<Option<Value>> {
    match rhs {
        ResolvedStageFilterRhs::Constant(v) => Ok(Some(v.clone())),
        ResolvedStageFilterRhs::EntityColumn(idx) => {
            Ok(entity_cols.get(*idx).and_then(|v| v.clone()))
        }
        ResolvedStageFilterRhs::Remote { path, col_idx } => {
            resolve_remote_value_at(path, entity_node, *col_idx, tau)
        }
        ResolvedStageFilterRhs::Alias(idx) => {
            Ok(aliases.get(*idx).and_then(|v| v.clone()))
        }
    }
}

// ─── Value comparison ────────────────────────────────────────────────────────

/// Compare two values with a comparison operator.
pub fn compare_values(lhs: &Value, op: &CompareOp, rhs: &Value) -> bool {
    if let CompareOp::In = op {
        return match (lhs, rhs) {
            (Value::List(_), _) => false,
            // Match scalar equality semantics, including Int/Float coercion.
            // Multicategorical left-hand sides use the separate CONTAINS op.
            (_, Value::List(values)) => values.iter().any(|value| values_equal(lhs, value)),
            _ => false,
        };
    }

    match (lhs, rhs) {
        (Value::Int(a), Value::Int(b)) => compare_ord(a, b, op),
        (Value::Float(a), Value::Float(b)) => compare_f64(*a, *b, op),
        (Value::Int(a), Value::Float(b)) => compare_f64(*a as f64, *b, op),
        (Value::Float(a), Value::Int(b)) => compare_f64(*a, *b as f64, op),
        (Value::Str(a), Value::Str(b)) => compare_str(a, b, op),
        (Value::Bool(a), Value::Bool(b)) => compare_ord(a, b, op),
        (Value::List(v), b) => compare_list(v, b, op),
        (Value::Int(a), Value::List(v)) => compare_ord(a, &(v.len() as i64), op),
        (Value::Float(a), Value::List(v)) => compare_f64(*a, v.len() as f64, op),
        // Type mismatch — always false
        _ => false,
    }
}

fn compare_list(values: &[Value], rhs: &Value, op: &CompareOp) -> bool {
    match op {
        CompareOp::Contains => values.iter().any(|value| value == rhs),
        CompareOp::NotContains => values.iter().all(|value| value != rhs),
        _ => match rhs {
            Value::Int(b) => compare_ord(&(values.len() as i64), b, op),
            Value::Float(b) => compare_f64(values.len() as f64, *b, op),
            Value::List(b) => compare_ord(&values.len(), &b.len(), op),
            _ => false,
        },
    }
}

fn compare_str(a: &str, b: &str, op: &CompareOp) -> bool {
    match op {
        CompareOp::Eq => a == b,
        CompareOp::Neq => a != b,
        CompareOp::Gt => a > b,
        CompareOp::Gte => a >= b,
        CompareOp::Lt => a < b,
        CompareOp::Lte => a <= b,
        CompareOp::StartsWith => a.starts_with(b),
        CompareOp::EndsWith => a.ends_with(b),
        CompareOp::Contains => a.contains(b),
        CompareOp::NotContains => !a.contains(b),
        CompareOp::In => false,
        CompareOp::IsNull | CompareOp::IsNotNull => unreachable!("null checks handled in eval_filter"),
    }
}

fn compare_ord<T: Ord>(a: &T, b: &T, op: &CompareOp) -> bool {
    match op {
        CompareOp::Eq => a == b,
        CompareOp::Neq => a != b,
        CompareOp::Gt => a > b,
        CompareOp::Gte => a >= b,
        CompareOp::Lt => a < b,
        CompareOp::Lte => a <= b,
        CompareOp::StartsWith
        | CompareOp::EndsWith
        | CompareOp::Contains
        | CompareOp::NotContains
        | CompareOp::In => false,
        CompareOp::IsNull | CompareOp::IsNotNull => unreachable!("null checks handled in eval_filter"),
    }
}

fn compare_f64(a: f64, b: f64, op: &CompareOp) -> bool {
    match op {
        CompareOp::Eq => a == b,
        CompareOp::Neq => a != b,
        CompareOp::Gt => a > b,
        CompareOp::Gte => a >= b,
        CompareOp::Lt => a < b,
        CompareOp::Lte => a <= b,
        CompareOp::StartsWith
        | CompareOp::EndsWith
        | CompareOp::Contains
        | CompareOp::NotContains
        | CompareOp::In => false,
        CompareOp::IsNull | CompareOp::IsNotNull => unreachable!("null checks handled in eval_filter"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compare_int() {
        assert!(compare_values(&Value::Int(5), &CompareOp::Gt, &Value::Int(3)));
        assert!(compare_values(&Value::Int(3), &CompareOp::Lt, &Value::Int(5)));
        assert!(compare_values(&Value::Int(5), &CompareOp::Eq, &Value::Int(5)));
        assert!(compare_values(&Value::Int(5), &CompareOp::Neq, &Value::Int(3)));
        assert!(compare_values(&Value::Int(5), &CompareOp::Gte, &Value::Int(5)));
        assert!(compare_values(&Value::Int(5), &CompareOp::Lte, &Value::Int(5)));
    }

    #[test]
    fn test_compare_float() {
        assert!(compare_values(
            &Value::Float(std::f64::consts::PI),
            &CompareOp::Gt,
            &Value::Float(std::f64::consts::E)
        ));
        assert!(compare_values(
            &Value::Float(std::f64::consts::E),
            &CompareOp::Lt,
            &Value::Float(std::f64::consts::PI)
        ));
    }

    #[test]
    fn test_compare_mixed_numeric() {
        assert!(compare_values(&Value::Int(5), &CompareOp::Eq, &Value::Float(5.0)));
        assert!(compare_values(&Value::Float(5.0), &CompareOp::Eq, &Value::Int(5)));
        assert!(compare_values(&Value::Int(5), &CompareOp::Lt, &Value::Float(5.5)));
    }

    #[test]
    fn test_compare_string() {
        assert!(compare_values(
            &Value::Str("apple".into()),
            &CompareOp::Lt,
            &Value::Str("banana".into())
        ));
    }

    #[test]
    fn test_compare_type_mismatch() {
        // Type mismatch returns false
        assert!(!compare_values(&Value::Int(5), &CompareOp::Eq, &Value::Str("5".into())));
    }

    // ─── Bool comparisons ────────────────────────────────────────────────

    #[test]
    fn test_compare_bool_eq() {
        assert!(compare_values(&Value::Bool(true), &CompareOp::Eq, &Value::Bool(true)));
        assert!(compare_values(&Value::Bool(false), &CompareOp::Eq, &Value::Bool(false)));
        assert!(!compare_values(&Value::Bool(true), &CompareOp::Eq, &Value::Bool(false)));
    }

    #[test]
    fn test_compare_bool_neq() {
        assert!(compare_values(&Value::Bool(true), &CompareOp::Neq, &Value::Bool(false)));
        assert!(!compare_values(&Value::Bool(true), &CompareOp::Neq, &Value::Bool(true)));
    }

    #[test]
    fn test_compare_bool_ordering() {
        // false < true in Rust's Ord
        assert!(compare_values(&Value::Bool(false), &CompareOp::Lt, &Value::Bool(true)));
        assert!(compare_values(&Value::Bool(true), &CompareOp::Gt, &Value::Bool(false)));
        assert!(compare_values(&Value::Bool(true), &CompareOp::Gte, &Value::Bool(true)));
        assert!(compare_values(&Value::Bool(false), &CompareOp::Lte, &Value::Bool(false)));
    }

    #[test]
    fn test_compare_bool_int_mismatch() {
        // Bool vs Int is type mismatch → false
        assert!(!compare_values(&Value::Bool(true), &CompareOp::Eq, &Value::Int(1)));
        assert!(!compare_values(&Value::Bool(false), &CompareOp::Eq, &Value::Int(0)));
    }

    // ─── String ordering ─────────────────────────────────────────────────

    #[test]
    fn test_compare_string_ordering() {
        assert!(compare_values(&Value::Str("a".into()), &CompareOp::Lt, &Value::Str("b".into())));
        assert!(compare_values(&Value::Str("z".into()), &CompareOp::Gt, &Value::Str("a".into())));
        assert!(compare_values(&Value::Str("abc".into()), &CompareOp::Lt, &Value::Str("abd".into())));
    }

    #[test]
    fn test_compare_string_eq() {
        assert!(compare_values(&Value::Str("hello".into()), &CompareOp::Eq, &Value::Str("hello".into())));
        assert!(!compare_values(&Value::Str("hello".into()), &CompareOp::Eq, &Value::Str("world".into())));
    }

    #[test]
    fn test_compare_string_empty() {
        assert!(compare_values(&Value::Str("".into()), &CompareOp::Lt, &Value::Str("a".into())));
        assert!(compare_values(&Value::Str("".into()), &CompareOp::Eq, &Value::Str("".into())));
    }

    // ─── Float edge cases ────────────────────────────────────────────────

    #[test]
    fn test_compare_float_nan() {
        // NaN comparisons: NaN != NaN, NaN is not >/</>=/<= anything
        let nan = Value::Float(f64::NAN);
        let five = Value::Float(5.0);
        assert!(!compare_values(&nan, &CompareOp::Eq, &nan));
        assert!(compare_values(&nan, &CompareOp::Neq, &nan)); // NaN != NaN is true in IEEE754
        assert!(!compare_values(&nan, &CompareOp::Gt, &five));
        assert!(!compare_values(&nan, &CompareOp::Lt, &five));
        assert!(!compare_values(&five, &CompareOp::Gt, &nan));
    }

    #[test]
    fn test_nan_is_nullish_for_null_predicates() {
        assert!(is_nullish_filter_value(&None));
        assert!(is_nullish_filter_value(&Some(Value::Float(f64::NAN))));
        assert!(!is_nullish_filter_value(&Some(Value::Float(f64::INFINITY))));
        assert!(!is_nullish_filter_value(&Some(Value::Float(0.0))));
    }

    #[test]
    fn test_compare_float_infinity() {
        let inf = Value::Float(f64::INFINITY);
        let neg_inf = Value::Float(f64::NEG_INFINITY);
        let zero = Value::Float(0.0);
        assert!(compare_values(&inf, &CompareOp::Gt, &zero));
        assert!(compare_values(&neg_inf, &CompareOp::Lt, &zero));
        assert!(compare_values(&inf, &CompareOp::Gt, &neg_inf));
    }

    #[test]
    fn test_compare_float_negative_zero() {
        // -0.0 == 0.0 in IEEE754
        assert!(compare_values(&Value::Float(-0.0), &CompareOp::Eq, &Value::Float(0.0)));
    }

    // ─── List comparisons ────────────────────────────────────────────────

    #[test]
    fn test_compare_list_vs_int() {
        // List vs Int compares list length
        let list = Value::List(vec![Value::Int(1), Value::Int(2), Value::Int(3)]);
        assert!(compare_values(&list, &CompareOp::Eq, &Value::Int(3)));
        assert!(compare_values(&list, &CompareOp::Gt, &Value::Int(2)));
        assert!(compare_values(&list, &CompareOp::Lt, &Value::Int(4)));
    }

    #[test]
    fn test_compare_list_vs_float() {
        let list = Value::List(vec![Value::Int(1), Value::Int(2)]);
        assert!(compare_values(&list, &CompareOp::Eq, &Value::Float(2.0)));
        assert!(compare_values(&list, &CompareOp::Lt, &Value::Float(2.5)));
    }

    #[test]
    fn test_compare_list_vs_list() {
        let l1 = Value::List(vec![Value::Int(1), Value::Int(2)]);
        let l2 = Value::List(vec![Value::Int(1), Value::Int(2), Value::Int(3)]);
        assert!(compare_values(&l1, &CompareOp::Lt, &l2)); // 2 < 3
    }

    #[test]
    fn test_compare_list_contains_membership() {
        let list = Value::List(vec![
            Value::Int(1),
            Value::Str("open".into()),
            Value::Bool(true),
        ]);
        assert!(compare_values(
            &list,
            &CompareOp::Contains,
            &Value::Str("open".into())
        ));
        assert!(compare_values(&list, &CompareOp::Contains, &Value::Int(1)));
        assert!(compare_values(
            &list,
            &CompareOp::NotContains,
            &Value::Str("closed".into())
        ));
        assert!(!compare_values(
            &list,
            &CompareOp::NotContains,
            &Value::Bool(true)
        ));
    }

    #[test]
    fn test_compare_scalar_in_list() {
        let ints = Value::List(vec![Value::Int(1), Value::Int(2)]);
        assert!(compare_values(&Value::Int(2), &CompareOp::In, &ints));
        assert!(compare_values(&Value::Float(2.0), &CompareOp::In, &ints));
        assert!(!compare_values(&Value::Int(3), &CompareOp::In, &ints));

        let strings = Value::List(vec![Value::Str("open".into()), Value::Str("closed".into())]);
        assert!(compare_values(
            &Value::Str("open".into()),
            &CompareOp::In,
            &strings
        ));
        assert!(!compare_values(
            &Value::Str("pending".into()),
            &CompareOp::In,
            &strings
        ));

        assert!(!compare_values(
            &Value::Int(1),
            &CompareOp::In,
            &Value::List(vec![])
        ));
        assert!(!compare_values(&ints, &CompareOp::In, &ints));
        assert!(!compare_values(
            &Value::Int(1),
            &CompareOp::In,
            &Value::Int(1)
        ));
    }

    #[test]
    fn test_compare_empty_list() {
        let empty = Value::List(vec![]);
        assert!(compare_values(&empty, &CompareOp::Eq, &Value::Int(0)));
        assert!(compare_values(&empty, &CompareOp::Lt, &Value::Int(1)));
    }

    // ─── Cross-type mismatches ───────────────────────────────────────────

    #[test]
    fn test_compare_int_vs_str_mismatch() {
        assert!(!compare_values(&Value::Int(5), &CompareOp::Eq, &Value::Str("5".into())));
        assert!(!compare_values(&Value::Int(5), &CompareOp::Gt, &Value::Str("3".into())));
    }

    #[test]
    fn test_compare_bool_vs_str_mismatch() {
        assert!(!compare_values(&Value::Bool(true), &CompareOp::Eq, &Value::Str("true".into())));
    }

    #[test]
    fn test_compare_str_vs_float_mismatch() {
        assert!(!compare_values(&Value::Str("5.0".into()), &CompareOp::Eq, &Value::Float(5.0)));
    }

    #[test]
    fn test_compare_string_predicates() {
        let value = Value::Str("investment_account".into());
        assert!(compare_values(
            &value,
            &CompareOp::StartsWith,
            &Value::Str("investment".into())
        ));
        assert!(!compare_values(
            &value,
            &CompareOp::StartsWith,
            &Value::Str("checking".into())
        ));
        assert!(compare_values(
            &value,
            &CompareOp::EndsWith,
            &Value::Str("account".into())
        ));
        assert!(compare_values(
            &value,
            &CompareOp::Contains,
            &Value::Str("ment_acc".into())
        ));
        assert!(compare_values(
            &value,
            &CompareOp::NotContains,
            &Value::Str("credit".into())
        ));
        assert!(!compare_values(
            &value,
            &CompareOp::NotContains,
            &Value::Str("account".into())
        ));
    }

    #[test]
    fn test_string_predicates_require_strings() {
        assert!(!compare_values(
            &Value::Int(5),
            &CompareOp::StartsWith,
            &Value::Str("5".into())
        ));
        assert!(!compare_values(
            &Value::Str("5".into()),
            &CompareOp::Contains,
            &Value::Int(5)
        ));
    }

    // ─── All CompareOp variants ──────────────────────────────────────────

    #[test]
    fn test_all_ops_int() {
        let a = Value::Int(5);
        let b = Value::Int(10);
        assert!(!compare_values(&a, &CompareOp::Eq, &b));
        assert!(compare_values(&a, &CompareOp::Neq, &b));
        assert!(compare_values(&a, &CompareOp::Lt, &b));
        assert!(compare_values(&a, &CompareOp::Lte, &b));
        assert!(!compare_values(&a, &CompareOp::Gt, &b));
        assert!(!compare_values(&a, &CompareOp::Gte, &b));
    }

    #[test]
    fn test_gte_lte_boundary() {
        let five = Value::Int(5);
        assert!(compare_values(&five, &CompareOp::Gte, &Value::Int(5)));
        assert!(compare_values(&five, &CompareOp::Lte, &Value::Int(5)));
        assert!(compare_values(&five, &CompareOp::Gte, &Value::Int(4)));
        assert!(compare_values(&five, &CompareOp::Lte, &Value::Int(6)));
    }
}
