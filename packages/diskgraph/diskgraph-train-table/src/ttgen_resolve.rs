// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Plan preprocessing: resolve string references to index handles and indices.
//!
//! Runs once on the main thread before the parallel entity loop.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use crate::errors::{TTGenError, TTGenResult};
use crate::ttgen_output::PRIMARY_TARGET_COL;
use crate::ttgen_traversal::SortKeyWindow;
use arrow_schema::{DataType, Field};
use diskgraph_core::metadata::EdgeSortKeyTimestampKind;
use diskgraph_core::sortkey::{SortKeyDecoder, SortKeyEncoder};
use diskgraph_core::time::{add_calendar_months, Abs, Dur, UnitSystem};
use diskgraph_core::tt_builder::*;
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_index::layout::RelationLayout;
use diskgraph_rowpack::{IngestedType, RowPackContext};

// Canonical output aliases for the forecasting autoregression ops. These must
// match the Python-side constants in
// ``diskgraph-pybind/python/diskgraph/compiler.py`` (AUTOREGRESSION_OUTPUT_ALIAS
// / YOY_OUTPUT_ALIAS) and the kumo-side canonical names in
// ``kumo/utils/autoregression.py``. The Python compiler sets the alias in the
// op JSON; the resolver here looks the alias up to identify the autoregression
// output columns. Renaming requires updating all three places together.
pub const AUTOREGRESSION_OUTPUT_ALIAS: &str = "autoregression_labels";
pub const FUTURE_LABELS_OUTPUT_ALIAS: &str = "future_labels";
pub const YOY_OUTPUT_ALIAS: &str = "year_over_year_labels";
// Must match the training-only anchor emitted by the Python compiler.
const FORECASTING_TARGET_ANCHOR_ALIAS: &str = "entity_id_target";

// Wire-compatible representation emitted by the Python compiler for a PQL
// `-inf` lower window bound. Resolve it as a semantic unbounded endpoint before
// applying unit conversion; treating it as an ordinary offset can overflow.
pub const UNBOUNDED_LOWER_OFFSET: i64 = -(1_i64 << 60);

// ─── Resolved plan types ─────────────────────────────────────────────────────

/// A fully resolved plan ready for parallel execution.
pub struct ResolvedPlan<U: UnitSystem> {
    // Entity
    pub entity_table_spec: EntitySpec<U>,
    pub entity_table: Arc<TableReader>,
    pub entity_time_col_idx: Option<usize>,
    pub entity_valid_to_col_idx: Option<usize>,
    pub entity_filter: Option<ResolvedRowFilter>,
    /// Column indices into entity rowpack for columns referenced as EntityColumn
    /// in any filter RHS. Maps column name → rowpack column index.
    pub entity_col_indices: Vec<(String, usize)>,

    // Temporal
    pub timestamps: Vec<Abs<U>>,
    pub has_temporal: bool,
    pub lag_timesteps: i64,

    // Stages
    pub stages: Vec<ResolvedStage<U>>,

    // Aliases
    pub num_aliases: usize,
    pub alias_to_idx: HashMap<String, usize>,
    /// One alias index per TARGETk slot (TARGET1, TARGET2, ...).
    /// Today's PQ path always emits a single TARGET (Vec length 1); the
    /// custom-TT path may carry multiple TARGETs sourced from the customer
    /// parquet.
    pub target_alias_indices: Vec<usize>,
    pub autoregression_alias_idx: Option<usize>,
    pub future_labels_alias_idx: Option<usize>,
    pub future_label_offsets: Option<Vec<Dur<U>>>,
    pub yoy_alias_idx: Option<usize>,

    // Entity PK
    /// One rowpack column index per ENTITYk slot (ENTITY1, ENTITY2, ...).
    /// Today's PQ path always emits a single ENTITY (Vec length 1); the
    /// custom-TT path may carry multiple ENTITYs.
    pub entity_pk_col_indices: Vec<usize>,
    /// Per-slot ENTITY dtype (parallel to `entity_pk_col_indices`).
    pub entity_dtypes: Vec<DataType>,
    /// Which TARGETk slot the split decider keys off (default 0).
    pub split_target_index: Option<usize>,
    /// Which ENTITYk slot the split decider keys off (default 0).
    pub split_entity_index: Option<usize>,

    // Prediction type
    pub prediction_type: PredictionType,
    pub is_prediction: bool,

    // Target dtype: Bool for Compare, else inferred from ingested column type.
    /// Per-slot TARGET dtype (parallel to `target_alias_indices`).
    pub target_dtypes: Vec<DataType>,
    pub autoregression_dtype: Option<DataType>,
    pub future_labels_dtype: Option<DataType>,
    pub yoy_dtype: Option<DataType>,

    /// Semantic type of the target column ("numerical", "categorical", etc.).
    pub target_stype: String,
    pub split_projection: Option<ResolvedSplitProjection>,
    /// Optional source column name for per-row weight collection
    /// (custom-TT path only). When `Some(col_name)`, the chunk processor
    /// reads this column from the customer parquet and the executor emits
    /// `weight.bin` next to `tt.parquet`. When `None`, no per-row weight
    /// collection happens and no `weight.bin` is emitted.
    ///
    /// Today only the chunk processor consumes this field; the PQ path
    /// has no source column and always passes `None`.
    pub weight_col: Option<String>,
    /// Custom-TT only: the strings a manual split column may carry -- the
    /// union of the plan's `manual_{train,val,test}_values` -- when the plan
    /// routes by a split column. A value outside it puts its row in no split.
    /// `None` when the split is not a manual column split.
    pub manual_split_keys: Option<Arc<std::collections::HashSet<String>>>,

    /// Custom-TT LP path only: the RHS target entity table whose PK map
    /// must be consulted to drop orphan TARGET1 values read straight from
    /// the customer parquet. Resolved from the plan's `fkey_mapping`
    /// `TARGET1 → dst_table` entry. `None` disables the filter (PQ path,
    /// or custom plans with no RHS target). Mirrors the PQL ListDistinct
    /// `ResolvedAggregate::target_pk_table` orphan filter.
    pub custom_target_pk_table: Option<Arc<TableReader>>,
    /// Pre-resolved rowpack column indices for the custom target table's
    /// `(create_time_col, end_time_col)` — used for temporal validity
    /// filtering of custom-TT LP targets. Both `None` when the target has
    /// no temporal columns or no `custom_target_pk_table`.
    pub custom_target_temporal_create_col_idx: Option<usize>,
    pub custom_target_temporal_end_col_idx: Option<usize>,
    pub label_aliases: Vec<usize>,
    pub history_semantics: HistorySemantics,
}

#[derive(Clone)]
pub(crate) struct SplitProjectionRequest {
    kind: SplitProjectionKind,
    source_table: String,
    source_column: String,
    output_name: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitProjectionKind {
    ScalarEntity,
    LinkArray,
}

pub struct ResolvedStage<U: UnitSystem> {
    pub ops: Vec<ResolvedOp<U>>,
    pub filter: Option<ResolvedStageFilter>,
}

pub enum ResolvedOp<U: UnitSystem> {
    Aggregate(ResolvedAggregate<U>),
    Column(ResolvedColumn),
    Compare(ResolvedCompare),
    LogicalOp(ResolvedLogicalOp),
    Autoregression(ResolvedAutoregression<U>),
    FutureLabels(ResolvedFutureLabels<U>),
    HasEdges(ResolvedHasEdges<U>),
}

pub struct ResolvedHasEdges<U: UnitSystem> {
    pub alias_idx: usize,
    pub path: Vec<ResolvedEdge>,
    pub dst_table: Arc<TableReader>,
    pub virtual_versions: bool,
    pub window: Option<ResolvedWindow<U>>,
    pub row_filter: Option<ResolvedRowFilter>,
}

pub struct ResolvedAutoregression<U: UnitSystem> {
    pub alias_idx: usize,
    pub target_op: Box<ResolvedOp<U>>,
    pub lag_offsets: Vec<Dur<U>>,
}

pub struct ResolvedFutureLabels<U: UnitSystem> {
    pub alias_idx: usize,
    pub target_op: Box<ResolvedOp<U>>,
    pub future_offsets: Vec<Dur<U>>,
}

impl<U: UnitSystem> ResolvedOp<U> {
    pub fn alias_idx(&self) -> usize {
        match self {
            ResolvedOp::Aggregate(a) => a.alias_idx,
            ResolvedOp::HasEdges(a) => a.alias_idx,
            ResolvedOp::Column(c) => c.alias_idx,
            ResolvedOp::Compare(c) => c.alias_idx,
            ResolvedOp::LogicalOp(l) => l.alias_idx,
            ResolvedOp::Autoregression(a) => a.alias_idx,
            ResolvedOp::FutureLabels(a) => a.alias_idx,
        }
    }

    /// Whether every window and offset this op evaluates at `obs` stays inside the clock.
    pub fn fits_clock(&self, obs: Abs<U>) -> bool {
        let shifted_fit = |target: &ResolvedOp<U>, offsets: &[Dur<U>]| {
            offsets.iter().all(|&offset| match obs.checked_add(offset) {
                Some(ts) => target.fits_clock(ts),
                None => false,
            })
        };
        match self {
            ResolvedOp::Aggregate(a) => window_fits(&a.window, obs),
            ResolvedOp::HasEdges(h) => window_fits(&h.window, obs),
            ResolvedOp::Autoregression(a) => {
                a.target_op.fits_clock(obs) && shifted_fit(&a.target_op, &a.lag_offsets)
            }
            ResolvedOp::FutureLabels(f) => shifted_fit(&f.target_op, &f.future_offsets),
            ResolvedOp::Column(_) | ResolvedOp::Compare(_) | ResolvedOp::LogicalOp(_) => true,
        }
    }
}

fn window_fits<U: UnitSystem>(window: &Option<ResolvedWindow<U>>, obs: Abs<U>) -> bool {
    window.as_ref().is_none_or(|w| w.bounds(obs).is_some())
}

pub struct ResolvedAggregate<U: UnitSystem> {
    pub alias_idx: usize,
    pub path: Vec<ResolvedEdge>,
    pub dst_table: Arc<TableReader>,
    pub virtual_versions: bool,
    pub virtual_target_is_changed_at: bool,
    pub func: AggFunc,
    pub target_col_idx: Option<usize>,
    pub window: Option<ResolvedWindow<U>>,
    pub row_filter: Option<ResolvedRowFilter>,
    pub limit: Option<u32>,
    /// For LP ListDistinct: the table whose PK the target column references.
    /// Used to filter out orphaned FK values that don't exist in the
    /// destination table (e.g., article_ids in transactions that have no
    /// matching row in the articles table).
    pub target_pk_table: Option<Arc<TableReader>>,
    /// Pre-resolved rowpack column indices for the target entity table's
    /// `create_time_col` and `end_time_col`. Used for temporal validity
    /// filtering of LP targets (e.g., exclude a FIDO whose ADDED_DATE is
    /// after the anchor timestamp).
    pub target_temporal_create_col_idx: Option<usize>,
    pub target_temporal_end_col_idx: Option<usize>,
    pub link_split_col_idx: Option<usize>,
    /// Source-column semantic_type resolved from the persisted graph config
    /// (`{index_root}/diskgraph_config.json`). `Some("multicategorical")`
    /// drives per-token dispatch through `dispatch_multicat_source` at the
    /// LIST_DISTINCT / LAST / FIRST / COUNT_DISTINCT executor read sites.
    pub target_semantic_type: Option<String>,
}

pub struct ResolvedColumn {
    pub alias_idx: usize,
    pub table: Arc<TableReader>,
    pub col_idx: usize,
    pub path: Vec<ResolvedEdge>,
    /// See `ResolvedAggregate::target_semantic_type`. Drives dispatch at the
    /// `ResolvedOp::Column` direct-target read site (Route A).
    pub target_semantic_type: Option<String>,
}

pub struct ResolvedSplitProjection {
    pub output_name: String,
    pub entity_col_idx: Option<usize>,
    pub dtype: DataType,
}

pub struct ResolvedCompare {
    pub alias_idx: usize,
    pub lhs_alias_idx: usize,
    pub op: CompareOp,
    pub rhs: Value,
}

pub struct ResolvedLogicalOp {
    pub alias_idx: usize,
    pub op: LogicalOpKind,
    pub operand_indices: Vec<usize>,
}

/// A resolved edge hop: relation index + sort key encoder/decoder + destination table.
#[derive(Clone)]
pub struct ResolvedEdge {
    pub src_table: Arc<TableReader>,
    pub relation_idx: usize,
    pub layout: RelationLayout,
    pub encoder: Option<SortKeyEncoder>,
    pub sort_key_decoder: Option<SortKeyDecoder>,
    /// When `dest_sort_key` uses a quantized/clamped timestamp encoding (`step != 1` or
    /// narrow bits `< 64`) and the destination table stores that immutable timestamp column,
    /// holds its rowpack column index so `FactTime` can read the exact timestamp.
    pub exact_fact_time_col_idx: Option<usize>,
    pub dst_table: Arc<TableReader>,
}

/// Window bounds for temporal aggregation.
///
/// `Fixed` is used for units with a constant duration (seconds through weeks).
/// `Calendar` is used for months/years which require calendar-aware arithmetic
/// to match Kumo's `pd.DateOffset` behavior (e.g., 3 months from Jul 1 = Oct 1,
/// not Sep 29).
pub enum ResolvedWindow<U: UnitSystem> {
    Fixed {
        offset_lo: Option<Dur<U>>,
        offset_hi: Dur<U>,
        encoder: Option<SortKeyEncoder>,
    },
    Calendar {
        lo_months: Option<i32>,
        hi_months: i32,
        encoder: Option<SortKeyEncoder>,
    },
}

impl<U: UnitSystem> ResolvedWindow<U> {
    /// The window's exclusive start and inclusive end around `obs`, or `None`
    /// when either falls outside the clock.
    pub fn bounds(&self, obs: Abs<U>) -> Option<(Option<Abs<U>>, Abs<U>)> {
        match self {
            ResolvedWindow::Fixed {
                offset_lo,
                offset_hi,
                ..
            } => {
                let lo = match offset_lo {
                    Some(offset) => Some(obs.checked_add(*offset)?),
                    None => None,
                };
                Some((lo, obs.checked_add(*offset_hi)?))
            }
            ResolvedWindow::Calendar {
                lo_months,
                hi_months,
                ..
            } => {
                let lo = match lo_months {
                    Some(months) => Some(add_calendar_months(obs, *months)?),
                    None => None,
                };
                Some((lo, add_calendar_months(obs, *hi_months)?))
            }
        }
    }

    pub fn sort_keys(&self, obs: Abs<U>) -> Option<SortKeyWindow> {
        let (ResolvedWindow::Fixed { encoder, .. } | ResolvedWindow::Calendar { encoder, .. }) =
            self;
        let encoder = encoder.as_ref()?;
        let (lo, hi) = self.bounds(obs)?;
        Some((
            lo.map(|lo| encoder.encode_upper(lo.raw())),
            encoder.encode_upper(hi.raw()),
        ))
    }
}

// ─── Resolved filter types ───────────────────────────────────────────────────

pub enum ResolvedRowFilter {
    Compare {
        lhs: ResolvedRowFilterLhs,
        op: CompareOp,
        rhs: ResolvedRowFilterRhs,
    },
    And(Vec<ResolvedRowFilter>),
    Or(Vec<ResolvedRowFilter>),
    Not(Box<ResolvedRowFilter>),
}

pub enum ResolvedRowFilterLhs {
    /// Column index on the current destination rowpack.
    Column {
        col_idx: usize,
        /// Source-column semantic type from the persisted graph config. Set to
        /// `Some("multicategorical")` for native-list columns so the filter
        /// eval can dispatch `Contains`/`NotContains` per-token instead of
        /// collapsing the array to a scalar. `None` for scalar columns / when
        /// the index has no `diskgraph_config.json`.
        semantic_type: Option<String>,
    },
    /// Virtual `changed_at` timestamp column on a `T__versions` virtual table.
    VirtualChangedAt,
    /// Sub-traversal path + column index on final destination.
    Remote {
        path: Vec<ResolvedEdge>,
        col_idx: usize,
    },
}

pub enum ResolvedRowFilterRhs {
    Constant(Value),
    /// Index into the pre-resolved entity columns array.
    EntityColumn(usize),
    Remote {
        path: Vec<ResolvedEdge>,
        col_idx: usize,
    },
}

pub enum ResolvedStageFilter {
    Compare {
        alias_idx: usize,
        op: CompareOp,
        rhs: ResolvedStageFilterRhs,
    },
    NonEmptyList { alias_idx: usize,
    },
    And(Vec<ResolvedStageFilter>),
    Or(Vec<ResolvedStageFilter>),
    Not(Box<ResolvedStageFilter>),
}

pub enum ResolvedStageFilterRhs {
    Constant(Value),
    EntityColumn(usize),
    Remote {
        path: Vec<ResolvedEdge>,
        col_idx: usize,
    },
    Alias(usize),
}

// ─── Resolution logic ────────────────────────────────────────────────────────

/// Preprocess a plan: resolve all string references to index handles.
pub fn resolve_plan<U: UnitSystem>(
    plan: &DiskGraphTTPlan<U>,
    reader: &GraphIndexReader,
) -> TTGenResult<ResolvedPlan<U>> {
    // Preserve the serialized compiler contract; normalize shared scalar ops at
    // the execution boundary, before resolving either frontend's plan.
    let mut normalized = plan.clone();
    normalized
        .normalize_scalar_ops()
        .map_err(TTGenError::InvalidPlan)?;
    let plan = &normalized;
    // 1. Resolve entity table
    let entity_table = reader
        .table(&plan.entity.table)
        .ok_or_else(|| {
        TTGenError::SchemaError(format!("entity table '{}' not found in index", plan.entity.table))
    })?;

    let entity_ctx = entity_table
        .node_data_decoder()
        .map(|d| d.context().clone());

    // 2. Resolve entity column indices
    // Fall back to index metadata create_time_col when the plan doesn't specify
    // a time_col. This ensures temporal queries filter out (entity, timestamp)
    // pairs where timestamp < entity.create_time even when the compiler omits it.
    let effective_time_col: Option<&str> = plan
        .entity
        .time_col
        .as_deref()
        .or_else(|| entity_table.create_time_col());

    let entity_time_col_idx = effective_time_col
        .map(|col| find_col_idx_in_context(&entity_ctx, col))
        .transpose().map_err(|e| TTGenError::SchemaError(format!("resolving entity time_col: {}", e)))?;

    // Same fallback for valid_to_col: use index metadata end_time_col.
    let effective_valid_to_col: Option<&str> = plan
        .entity
        .valid_to_col
        .as_deref()
        .or_else(|| entity_table.end_time_col());

    let entity_valid_to_col_idx = effective_valid_to_col
        .map(|col| find_col_idx_in_context(&entity_ctx, col))
        .transpose().map_err(|e| TTGenError::SchemaError(format!("resolving entity valid_to_col: {}", e)))?;

    // 3. Resolve entity PK column index and Arrow type
    let entity_pk_col_idx = find_col_idx_in_context(&entity_ctx, &plan.entity.column).map_err(|e| TTGenError::SchemaError(format!("resolving entity PK column: {}", e)))?;
    let entity_dtype = {
        let ctx = entity_ctx
            .as_ref()
            .expect("entity_ctx must be Some if find_col_idx_in_context succeeded");
        ingested_type_to_arrow(&ctx.columns[entity_pk_col_idx].logical_type)
    };

    // 4. Assign alias indices
    let mut alias_names = Vec::new();
    for stage in &plan.stages {
        for op in &stage.ops {
            match op {
                Op::RowAggregate { reduction, .. } => alias_names.push(reduction.name.clone()),
                Op::Aggregate { alias, .. } |
                Op::HasEdges { alias, .. } |
                Op::Column { alias, .. } |
                Op::Compare { alias, .. } |
                Op::LogicalOp { alias, .. } => {
                    alias_names.push(alias.clone());
                }
                Op::Autoregression { alias, target_op, .. } |
                Op::FutureLabels { alias, target_op, .. } => {
                    // Extract the inner op's alias first so it gets a valid index
                    let inner_alias = match &**target_op {
                        Op::Aggregate { alias: inner, .. } => inner,
                        _ => panic!("forecasting sequence target must be an Aggregate"),
                    };
                    alias_names.push(inner_alias.clone());
                    alias_names.push(alias.clone());
                }
            };
        }
    }
    let alias_to_idx: HashMap<String, usize> = alias_names
        .iter()
        .enumerate()
        .map(|(i, name)| (name.clone(), i))
        .collect();
    let num_aliases = alias_names.len();

    // 5. Collect all entity column references for pre-resolution
    let entity_col_indices = collect_entity_col_refs(plan, &entity_ctx)?;
    let split_request = split_projection_request(plan)?;

    // 6. Resolve stages
    let mut resolved_stages = Vec::new();
    for stage in &plan.stages {
        let resolved = resolve_stage(
            stage,
            reader,
            &entity_table,
            &entity_ctx,
            &alias_to_idx,
            &entity_col_indices,
            split_request.as_ref(),
        )?;
        resolved_stages.push(resolved);
    }
    if !plan.stages.is_empty() {
        validate_link_split_projection_attached(split_request.as_ref(), &resolved_stages)?;
    }

    // 7. Determine target alias and dtype
    //
    // Empty stages list is permitted for:
    // - `PassThrough` (today's case)
    // - Custom-TT-complete: Forecasting/Node/Link plans where the
    //   customer-supplied parquet provides every output column, so the
    //   executor has no ops to compute. The target alias index is set to
    //   0 as a safely-ignored dummy in those flows (the custom-TT path
    //   reads the target value directly from the parquet via
    //   `populate_aliases_from_record`, not from `aliases`).
    // Forecasting training plans keep the scalar target aggregate inside the
    // canonical autoregression op and append an entity-id Column as a compiler
    // anchor. The inner aggregate, not that trailing Column, owns TARGET1.
    let has_compiler_forecasting_anchor = matches!(
        plan.stages
            .iter()
            .rev()
            .flat_map(|stage| stage.ops.iter().rev())
            .next(),
        Some(Op::Column { alias, .. }) if alias == FORECASTING_TARGET_ANCHOR_ALIAS
    );
    let forecasting_target_op = if matches!(plan.prediction_type, PredictionType::Forecasting)
        && has_compiler_forecasting_anchor
    {
        plan.stages
            .iter()
            .flat_map(|stage| &stage.ops)
            .find_map(|op| match op {
                Op::Autoregression {
                    alias, target_op, ..
                } if alias == AUTOREGRESSION_OUTPUT_ALIAS => Some(target_op.as_ref()),
                _ => None,
            })
    } else {
        None
    };

    let target_alias_idx = if let Some(Op::Aggregate { alias, .. }) = forecasting_target_op {
        *alias_to_idx.get(alias).ok_or_else(|| {
            TTGenError::SchemaError(format!("forecasting target alias '{}' not found", alias))
        })?
    } else if num_aliases > 0 {
        // All other plan shapes conventionally keep the target as the last op.
        num_aliases - 1
    } else {
        match plan.prediction_type {
            PredictionType::PassThrough
            | PredictionType::Forecasting
            | PredictionType::Node
            | PredictionType::Link { .. } => 0,
        }
    };

    // Infer the forecasting target from its selected inner aggregate. Other
    // plan shapes infer it from the last op:
    // - Compare → Boolean
    // - LP aggregate (ListDistinct) → dtype of the target column (FK column type)
    // - Other aggregates → Float64
    let target_dtype = forecasting_target_op
        .map(|op| infer_op_dtype(op, &resolved_stages))
        .unwrap_or_else(|| infer_target_dtype(plan, &resolved_stages));

    // 7.5 Resolve forecasting-specific aliases
    let mut autoregression_alias_idx = None;
    let mut autoregression_dtype = None;
    let mut future_labels_alias_idx = None;
    let mut future_labels_dtype = None;
    let mut future_label_offsets = None;
    let mut yoy_alias_idx = None;
    let mut yoy_dtype = None;

    if matches!(plan.prediction_type, PredictionType::Forecasting) {
        if let Some(idx) = alias_to_idx.get(AUTOREGRESSION_OUTPUT_ALIAS) {
            autoregression_alias_idx = Some(*idx);
            autoregression_dtype = Some(infer_op_dtype(plan.stages.iter().flat_map(|s| &s.ops).find(|op| match op {
                Op::Autoregression { alias, .. } => alias == AUTOREGRESSION_OUTPUT_ALIAS,
                _ => false,
            }).unwrap(), &resolved_stages,
            ));
        }
        if let Some(idx) = alias_to_idx.get(FUTURE_LABELS_OUTPUT_ALIAS) {
            future_labels_alias_idx = Some(*idx);
            let future_op = plan.stages.iter().flat_map(|s| &s.ops).find(|op| match op {
                Op::FutureLabels { alias, .. } => alias == FUTURE_LABELS_OUTPUT_ALIAS,
                _ => false,
            }).unwrap();
            future_labels_dtype = Some(infer_op_dtype(future_op, &resolved_stages));
            if let Op::FutureLabels { future_offsets, .. } = future_op {
                future_label_offsets = Some(future_offsets.clone());
            }
        }
        if let Some(idx) = alias_to_idx.get(YOY_OUTPUT_ALIAS) {
            yoy_alias_idx = Some(*idx);
            yoy_dtype = Some(infer_op_dtype(plan.stages.iter().flat_map(|s| &s.ops).find(|op| match op {
                Op::Autoregression { alias, .. } => alias == YOY_OUTPUT_ALIAS,
                _ => false,
            }).unwrap(), &resolved_stages,
            ));
        }
    }

    // 8. Timestamps – the executor uses partition_point (binary search)
    //    which requires ascending order. Sort defensively since callers
    //    may pass timestamps in arbitrary order.
    let mut timestamps = plan
        .temporal
        .as_ref()
        .map(|t| t.timestamps.clone())
        .unwrap_or_default();
    timestamps.sort_unstable_by_key(|t| t.raw());

    // 9. Entity filter
    let entity_filter = plan
        .entity
        .filter
        .as_ref()
        .map(|f| resolve_row_filter(f, reader, &entity_table, &entity_ctx, &entity_col_indices))
        .transpose()
        .map_err(|e| e.with_context("resolving entity filter"))?;

    let lag_timesteps = plan
        .temporal
        .as_ref()
        .and_then(|t| t.lag_timesteps)
        .unwrap_or(0);
    let split_projection = resolve_split_projection(plan, &entity_ctx, split_request.as_ref())?;
    let manual_split_keys = manual_split_keys(plan, split_projection.is_some());

    // Custom-TT LP RHS-target orphan filter: resolve the target entity table
    // from the plan's `fkey_mapping` `TARGET1 → dst_table` entry. Mirrors the
    // PQL ListDistinct orphan filter (`resolve_op`): require the table to
    // exist and carry a PK map, then pre-resolve its temporal column indices.
    // `None` (no fkey_mapping, or no TARGET1 entry) disables the filter.
    let custom_target_pk_table: Option<Arc<TableReader>> = plan
        .fkey_mapping
        .as_ref()
        .and_then(|m| m.iter().find(|f| f.src_col == PRIMARY_TARGET_COL))
        .map(|f| {
            let table = reader.table(&f.dst_table).ok_or_else(|| {
                TTGenError::SchemaError(format!(
                    "target_entity_table '{}' not found in index",
                    f.dst_table
                ))
            })?;
            if table.pk_map().is_none() {
                return Err(TTGenError::SchemaError(format!(
                    "target_entity_table '{}' has no primary key map",
                    f.dst_table
                )));
            }
            Ok(table)
        })
        .transpose()?;
    let (custom_target_temporal_create_col_idx, custom_target_temporal_end_col_idx) =
        custom_target_pk_table
            .as_ref()
            .map(|t| t.temporal_col_indices())
            .unwrap_or((None, None));

    let mut resolved = ResolvedPlan {
        entity_table_spec: plan.entity.clone(),
        entity_table,
        entity_time_col_idx,
        entity_valid_to_col_idx,
        entity_filter,
        entity_col_indices,
        timestamps,
        has_temporal: plan.temporal.is_some(),
        lag_timesteps,
        stages: resolved_stages,
        num_aliases,
        alias_to_idx,
        // Today every PQ-built plan has exactly one TARGET. The
        // multi-target case is reachable only through `with_target_alias_indices`
        // (custom-TT plan compiler emission, future).
        target_alias_indices: vec![target_alias_idx],
        autoregression_alias_idx,
        future_labels_alias_idx,
        future_label_offsets,
        yoy_alias_idx,
        // Same single-entity default for PQ; multi-entity is populated
        // by callers that build the resolved plan directly.
        entity_pk_col_indices: vec![entity_pk_col_idx],
        entity_dtypes: vec![entity_dtype],
        split_target_index: None,
        split_entity_index: None,
        prediction_type: plan.prediction_type.clone(),
        is_prediction: plan.is_prediction,
        target_dtypes: vec![target_dtype],
        autoregression_dtype,
        future_labels_dtype,
        yoy_dtype,
        target_stype: plan.target_stype.clone().ok_or_else(|| TTGenError::InvalidPlan("target_stype is required".to_string()))?,
        split_projection,
        weight_col: plan.weight_col.clone(),
        manual_split_keys,
        custom_target_pk_table,
        custom_target_temporal_create_col_idx,
        custom_target_temporal_end_col_idx,
        label_aliases: Vec::new(),
        history_semantics: plan.history_semantics,
    };
    resolved.timestamps = resolved
        .timestamps
        .iter()
        .copied()
        .filter(|&ts| resolved.fits_clock(ts))
        .collect();
    resolved.label_aliases = label_aliases(&resolved.stages, &resolved.target_alias_indices);
    refuse_versioned_reads(&resolved)?;
    Ok(resolved)
}

fn label_aliases<U: UnitSystem>(stages: &[ResolvedStage<U>], targets: &[usize]) -> Vec<usize> {
    let mut labels = targets.to_vec();
    let mut next = 0;
    while let Some(&alias) = labels.get(next) {
        next += 1;
        for op in stages.iter().flat_map(|stage| &stage.ops) {
            let inputs = match op {
                ResolvedOp::Compare(compare) if compare.alias_idx == alias => {
                    std::slice::from_ref(&compare.lhs_alias_idx)
                }
                ResolvedOp::LogicalOp(logical) if logical.alias_idx == alias => {
                    logical.operand_indices.as_slice()
                }
                _ => &[],
            };
            for input in inputs {
                if !labels.contains(input) {
                    labels.push(*input);
                }
            }
        }
    }
    labels
}

type EntityColumns<'a> = Option<(&'a TableReader, &'a [(String, usize)])>;

pub(crate) fn refuse_changed_columns(
    table: &TableReader,
    columns: &[usize],
    site: &str,
) -> TTGenResult<()> {
    let changed = table.changed_columns();
    let Some(decoder) = table.node_data_decoder().filter(|_| !changed.is_empty()) else {
        return Ok(());
    };
    match columns
        .iter()
        .filter_map(|&index| decoder.context().columns.get(index))
        .find(|column| changed.contains(&column.name))
    {
        Some(column) => Err(TTGenError::InvalidPlan(format!(
            "cannot read column '{}' of table '{}' in {site}: the column changes over time in the versions sidecar, and only entity seed checks and entity column labels read it at an anchor time",
            column.name,
            table.node_type()
        ))),
        None => Ok(()),
    }
}

fn refuse_changed_remote(path: &[ResolvedEdge], col_idx: usize, site: &str) -> TTGenResult<()> {
    path.last().map_or(Ok(()), |edge| {
        refuse_changed_columns(&edge.dst_table, &[col_idx], site)
    })
}

fn refuse_changed_entity_column(
    entity: EntityColumns,
    index: usize,
    site: &str,
) -> TTGenResult<()> {
    match entity.and_then(|(table, columns)| Some((table, columns.get(index)?.1))) {
        Some((table, col_idx)) => refuse_changed_columns(table, &[col_idx], site),
        None => Ok(()),
    }
}

pub(crate) fn refuse_changed_filter(
    filter: &ResolvedRowFilter,
    row_table: Option<&TableReader>,
    entity: EntityColumns,
    site: &str,
) -> TTGenResult<()> {
    match filter {
        ResolvedRowFilter::Compare { lhs, rhs, .. } => {
            match (lhs, row_table) {
                (ResolvedRowFilterLhs::Column { col_idx, .. }, Some(table)) => {
                    refuse_changed_columns(table, &[*col_idx], site)?
                }
                (ResolvedRowFilterLhs::Remote { path, col_idx }, _) => {
                    refuse_changed_remote(path, *col_idx, site)?
                }
                _ => {}
            }
            match rhs {
                ResolvedRowFilterRhs::Constant(_) => Ok(()),
                ResolvedRowFilterRhs::EntityColumn(index) => {
                    refuse_changed_entity_column(entity, *index, site)
                }
                ResolvedRowFilterRhs::Remote { path, col_idx } => {
                    refuse_changed_remote(path, *col_idx, site)
                }
            }
        }
        ResolvedRowFilter::And(filters) | ResolvedRowFilter::Or(filters) => filters
            .iter()
            .try_for_each(|filter| refuse_changed_filter(filter, row_table, entity, site)),
        ResolvedRowFilter::Not(filter) => refuse_changed_filter(filter, row_table, entity, site),
    }
}

fn refuse_changed_stage_filter(
    filter: &ResolvedStageFilter,
    entity: EntityColumns,
) -> TTGenResult<()> {
    let site = "a stage filter";
    match filter {
        ResolvedStageFilter::Compare {
            rhs: ResolvedStageFilterRhs::EntityColumn(index),
            ..
        } => refuse_changed_entity_column(entity, *index, site),
        ResolvedStageFilter::Compare {
            rhs: ResolvedStageFilterRhs::Remote { path, col_idx },
            ..
        } => refuse_changed_remote(path, *col_idx, site),
        ResolvedStageFilter::Compare { .. } | ResolvedStageFilter::NonEmptyList { .. } => Ok(()),
        ResolvedStageFilter::And(filters) | ResolvedStageFilter::Or(filters) => filters
            .iter()
            .try_for_each(|filter| refuse_changed_stage_filter(filter, entity)),
        ResolvedStageFilter::Not(filter) => refuse_changed_stage_filter(filter, entity),
    }
}

pub(crate) fn refuse_changed_op<U: UnitSystem>(
    op: &ResolvedOp<U>,
    entity: EntityColumns,
    labels: &[usize],
) -> TTGenResult<()> {
    let (dst_table, filter) = match op {
        ResolvedOp::Aggregate(aggregate) => {
            let target = aggregate
                .target_col_idx
                .filter(|_| aggregate.func != AggFunc::Count);
            let columns: Vec<usize> = target
                .into_iter()
                .chain(aggregate.link_split_col_idx)
                .collect();
            refuse_changed_columns(&aggregate.dst_table, &columns, "an aggregate")?;
            (&aggregate.dst_table, &aggregate.row_filter)
        }
        ResolvedOp::HasEdges(has_edges) => (&has_edges.dst_table, &has_edges.row_filter),
        ResolvedOp::Column(column) => {
            let site = match (column.path.is_empty(), labels.contains(&column.alias_idx)) {
                (true, true) => return Ok(()),
                (true, false) => "an entity column op outside the label",
                (false, _) => "a column op on a related table",
            };
            return refuse_changed_columns(&column.table, &[column.col_idx], site);
        }
        ResolvedOp::Autoregression(ResolvedAutoregression { target_op, .. })
        | ResolvedOp::FutureLabels(ResolvedFutureLabels { target_op, .. }) => {
            return refuse_changed_op(target_op, entity, &[])
        }
        ResolvedOp::Compare(_) | ResolvedOp::LogicalOp(_) => return Ok(()),
    };
    let entity = entity.filter(|_| !labels.contains(&op.alias_idx()));
    match filter {
        Some(filter) => refuse_changed_filter(filter, Some(dst_table), entity, "a row filter"),
        None => Ok(()),
    }
}

pub(crate) fn refuse_versioned_edges(path: &[ResolvedEdge], site: &str) -> TTGenResult<()> {
    for edge in path {
        if edge
            .src_table
            .edge_versions_for_relation(edge.relation_idx)
            .is_some()
        {
            let rel_name = edge
                .src_table
                .relations()
                .get(edge.relation_idx)
                .map(|rel| rel.name.as_str())
                .unwrap_or("<unknown>");
            return Err(TTGenError::InvalidPlan(format!(
                "cannot run {site} over mutable foreign-key relation '{rel_name}'"
            )));
        }
    }
    Ok(())
}

pub(crate) fn refuse_versioned_filter_edges(
    filter: &ResolvedRowFilter,
    site: &str,
) -> TTGenResult<()> {
    match filter {
        ResolvedRowFilter::Compare { lhs, rhs, .. } => {
            if let ResolvedRowFilterLhs::Remote { path, .. } = lhs {
                refuse_versioned_edges(path, site)?;
            }
            if let ResolvedRowFilterRhs::Remote { path, .. } = rhs {
                refuse_versioned_edges(path, site)?;
            }
            Ok(())
        }
        ResolvedRowFilter::And(filters) | ResolvedRowFilter::Or(filters) => filters
            .iter()
            .try_for_each(|filter| refuse_versioned_filter_edges(filter, site)),
        ResolvedRowFilter::Not(filter) => refuse_versioned_filter_edges(filter, site),
    }
}

fn path_uses_versioned_edges(path: &[ResolvedEdge]) -> bool {
    path.iter()
        .any(|edge| edge.src_table.edge_versions_for_relation(edge.relation_idx).is_some())
}

fn path_uses_versioned_data(path: &[ResolvedEdge]) -> bool {
    path_uses_versioned_edges(path)
        || path.last().is_some_and(|edge| edge.dst_table.has_versions())
}

pub(crate) fn row_filter_uses_versioned_data(filter: &ResolvedRowFilter) -> bool {
    match filter {
        ResolvedRowFilter::Compare { lhs, rhs, .. } => {
            let lhs_v = matches!(lhs, ResolvedRowFilterLhs::Remote { path, .. } if path_uses_versioned_data(path));
            let rhs_v = matches!(rhs, ResolvedRowFilterRhs::Remote { path, .. } if path_uses_versioned_data(path));
            lhs_v || rhs_v
        }
        ResolvedRowFilter::And(filters) | ResolvedRowFilter::Or(filters) => {
            filters.iter().any(row_filter_uses_versioned_data)
        }
        ResolvedRowFilter::Not(filter) => row_filter_uses_versioned_data(filter),
    }
}

pub(crate) fn row_filter_uses_entity_column(filter: &ResolvedRowFilter) -> bool {
    match filter {
        ResolvedRowFilter::Compare { rhs, .. } => {
            matches!(rhs, ResolvedRowFilterRhs::EntityColumn(_))
        }
        ResolvedRowFilter::And(filters) | ResolvedRowFilter::Or(filters) => {
            filters.iter().any(row_filter_uses_entity_column)
        }
        ResolvedRowFilter::Not(filter) => row_filter_uses_entity_column(filter),
    }
}

fn refuse_versioned_stage_filter_edges(
    filter: &ResolvedStageFilter,
    site: &str,
) -> TTGenResult<()> {
    match filter {
        ResolvedStageFilter::Compare {
            rhs: ResolvedStageFilterRhs::Remote { path, .. },
            ..
        } => refuse_versioned_edges(path, site),
        ResolvedStageFilter::Compare { .. } | ResolvedStageFilter::NonEmptyList { .. } => Ok(()),
        ResolvedStageFilter::And(filters) | ResolvedStageFilter::Or(filters) => filters
            .iter()
            .try_for_each(|filter| refuse_versioned_stage_filter_edges(filter, site)),
        ResolvedStageFilter::Not(filter) => refuse_versioned_stage_filter_edges(filter, site),
    }
}

fn refuse_versioned_op_edges<U: UnitSystem>(
    op: &ResolvedOp<U>,
    has_temporal: bool,
    forced_site: Option<&str>,
) -> TTGenResult<()> {
    match op {
        ResolvedOp::Aggregate(ResolvedAggregate {
            path,
            dst_table,
            virtual_versions,
            window,
            row_filter,
            ..
        })
        | ResolvedOp::HasEdges(ResolvedHasEdges {
            path,
            dst_table,
            virtual_versions,
            window,
            row_filter,
            ..
        }) => {
            if *virtual_versions && !has_temporal {
                return Err(TTGenError::InvalidPlan(format!(
                    "cannot run a non-temporal query over virtual '{}__versions'; add a temporal anchor",
                    dst_table.node_type()
                )));
            }
            let site = forced_site.or(if window.is_some() {
                Some("a windowed aggregation")
            } else if !has_temporal {
                Some("a non-temporal aggregation")
            } else {
                None
            });
            if let Some(site) = site {
                if *virtual_versions && dst_table.has_forward_edge_versions() {
                    return Err(TTGenError::InvalidPlan(format!(
                        "cannot run {site} over virtual '{}__versions' with mutable foreign keys",
                        dst_table.node_type()
                    )));
                }
                refuse_versioned_edges(path, site)?;
                if let Some(filter) = row_filter {
                    refuse_versioned_filter_edges(filter, site)?;
                }
            }
            Ok(())
        }
        ResolvedOp::Autoregression(ResolvedAutoregression { target_op, .. }) => {
            refuse_versioned_op_edges(
                target_op,
                has_temporal,
                Some(forced_site.unwrap_or("an autoregression target")),
            )
        }
        ResolvedOp::FutureLabels(ResolvedFutureLabels { target_op, .. }) => {
            refuse_versioned_op_edges(
                target_op,
                has_temporal,
                Some(forced_site.unwrap_or("a future-labels target")),
            )
        }
        ResolvedOp::Column(col) => {
            let site = forced_site.or((!has_temporal).then_some("a non-temporal column op"));
            if let Some(site) = site {
                refuse_versioned_edges(&col.path, site)?;
            }
            Ok(())
        }
        ResolvedOp::Compare(_) | ResolvedOp::LogicalOp(_) => Ok(()),
    }
}

fn refuse_anytime_changed_scalar_agg<U: UnitSystem>(op: &ResolvedOp<U>) -> TTGenResult<()> {
    match op {
        ResolvedOp::Aggregate(agg)
            if !agg.virtual_versions
                && matches!(
                    agg.func,
                    AggFunc::Sum
                        | AggFunc::Avg
                        | AggFunc::Min
                        | AggFunc::Max
                        | AggFunc::First
                        | AggFunc::Last
                ) =>
        {
            let Some(col_idx) = agg.target_col_idx else {
                return Ok(());
            };
            let changed = agg.dst_table.changed_columns();
            if changed.is_empty() {
                return Ok(());
            }
            let Some(decoder) = agg.dst_table.node_data_decoder() else {
                return Ok(());
            };
            let Some(col) = decoder.context().columns.get(col_idx) else {
                return Ok(());
            };
            if changed.iter().any(|c| c == &col.name) {
                let tbl = agg.dst_table.node_type();
                return Err(TTGenError::InvalidPlan(format!(
                    "cannot run scalar aggregation {:?} over changed column '{}' of table '{}' under history_semantics='anytime_in_window' because the column value can vary within the window; use history_semantics='window_end' or 'fact_time', or query the virtual '{}__versions' table",
                    agg.func, col.name, tbl, tbl
                )));
            }
            Ok(())
        }
        ResolvedOp::Autoregression(ResolvedAutoregression { target_op, .. })
        | ResolvedOp::FutureLabels(ResolvedFutureLabels { target_op, .. }) => {
            refuse_anytime_changed_scalar_agg(target_op)
        }
        _ => Ok(()),
    }
}

fn refuse_versioned_reads<U: UnitSystem>(plan: &ResolvedPlan<U>) -> TTGenResult<()> {
    let entity = plan.entity_table.as_ref();
    let times: Vec<usize> = plan
        .entity_time_col_idx
        .into_iter()
        .chain(plan.entity_valid_to_col_idx)
        .collect();
    refuse_changed_columns(entity, &times, "the entity time columns")?;

    if !plan.has_temporal {
        if let Some(filter) = &plan.entity_filter {
            refuse_changed_filter(filter, None, None, "the entity filter")?;
            refuse_versioned_filter_edges(filter, "a non-temporal entity filter")?;
        }
        let columns = Some((entity, plan.entity_col_indices.as_slice()));
        for stage in &plan.stages {
            for op in &stage.ops {
                refuse_changed_op(op, columns, &plan.label_aliases)?;
                refuse_versioned_op_edges(op, false, None)?;
            }
            if let Some(filter) = &stage.filter {
                refuse_changed_stage_filter(filter, columns)?;
                refuse_versioned_stage_filter_edges(filter, "a non-temporal stage filter")?;
            }
        }
        return Ok(());
    }

    if plan.history_semantics == HistorySemantics::AnytimeInWindow {
        for stage in &plan.stages {
            for op in &stage.ops {
                refuse_anytime_changed_scalar_agg(op)?;
            }
        }
    }
    Ok(())
}

impl<U: UnitSystem> ResolvedPlan<U> {
    /// Whether the row anchored at `obs` can be evaluated without leaving the clock.
    pub fn fits_clock(&self, obs: Abs<U>) -> bool {
        self.stages
            .iter()
            .all(|stage| stage.ops.iter().all(|op| op.fits_clock(obs)))
    }

    pub fn label_end(&self, tau: Abs<U>) -> Abs<U> {
        self.stages
            .iter()
            .flat_map(|stage| &stage.ops)
            .filter(|op| self.label_aliases.contains(&op.alias_idx()))
            .filter_map(|op| match op {
                ResolvedOp::Aggregate(aggregate) => aggregate.window.as_ref()?.bounds(tau),
                ResolvedOp::HasEdges(has_edges) => has_edges.window.as_ref()?.bounds(tau),
                _ => None,
            })
            .map(|(_, end)| end)
            .max()
            .unwrap_or(tau)
    }

    /// Resolve the window end for a single windowed label op at observation time `tau`.
    /// Falls back to `tau` when the op has no window or its window is out of clock range.
    pub fn op_window_end(&self, window: Option<&ResolvedWindow<U>>, tau: Abs<U>) -> Abs<U> {
        window
            .and_then(|w| w.bounds(tau))
            .map_or(tau, |(_, end)| end)
    }

    /// Convenience accessor: the primary (slot 0) ENTITY rowpack column index.
    /// Used by all single-entity call sites (PQ path, custom-TT lookup).
    #[inline]
    pub fn primary_entity_pk_col_idx(&self) -> usize {
        self.entity_pk_col_indices[0]
    }

    /// Convenience accessor: the primary (slot 0) ENTITY Arrow dtype.
    #[inline]
    pub fn primary_entity_dtype(&self) -> &DataType {
        &self.entity_dtypes[0]
    }

    /// Convenience accessor: the primary (slot 0) TARGET alias index.
    /// Used by the PQ executor's per-row write_target.
    #[inline]
    pub fn primary_target_alias_idx(&self) -> usize {
        self.target_alias_indices[0]
    }

    /// Convenience accessor: the primary (slot 0) TARGET Arrow dtype.
    #[inline]
    pub fn primary_target_dtype(&self) -> &DataType {
        &self.target_dtypes[0]
    }
}

// ─── Helpers ────────────────────────────────────────────────────────────────

fn manual_split_keys<U: UnitSystem>(
    plan: &DiskGraphTTPlan<U>,
    has_split_column: bool,
) -> Option<Arc<std::collections::HashSet<String>>> {
    let split = plan.split.as_ref()?;
    if !has_split_column
        || !matches!(
            split.kind.as_deref(),
            Some("ManualSplit") | Some("CustomSplit") | Some("CustomLinkSplit")
        )
    {
        return None;
    }
    let keys: std::collections::HashSet<String> = [
        &split.manual_train_values,
        &split.manual_val_values,
        &split.manual_test_values,
    ]
    .into_iter()
    .flatten()
    .flatten()
    .cloned()
    .collect();
    (!keys.is_empty()).then(|| Arc::new(keys))
}

fn split_projection_request<U: UnitSystem>(
    plan: &DiskGraphTTPlan<U>,
) -> TTGenResult<Option<SplitProjectionRequest>> {
    let Some(split) = &plan.split else {
        return Ok(None);
    };
    let (kind, split_kind) = match split.kind.as_deref() {
        Some("ManualSplit") => (SplitProjectionKind::ScalarEntity, "ManualSplit"),
        Some("CustomSplit") => (SplitProjectionKind::ScalarEntity, "CustomSplit"),
        Some("CustomLinkSplit") => (SplitProjectionKind::LinkArray, "CustomLinkSplit"),
        // ColumnSplit needs the entity-column projection so the
        // executor can populate `TTRowRef::split_column_value` per row.
        Some("ColumnSplit") => (SplitProjectionKind::ScalarEntity, "ColumnSplit"),
        _ => return Ok(None),
    };
    let split_column = split
        .split_column
        .as_deref()
        .ok_or_else(|| TTGenError::InvalidPlan(format!("{split_kind} requires split_column")))?;
    // ManualSplit on TIMESTAMP / PSEUDO_TIMESTAMP is a pseudo-column: the
    // executor handles it internally via `ManualDecider` against the
    // resolved per-row Abs<U> timestamp, so there is no real entity-table
    // column to project. Skipping the projection here matches the
    // executor's `SplitMode::Compute` handling in `determine_split_mode`.
    if matches!(kind, SplitProjectionKind::ScalarEntity)
        && matches!(split_column, "TIMESTAMP" | "PSEUDO_TIMESTAMP")
    {
        return Ok(None);
    }
    let (table_name, column_name) = split_column_table_and_column(split_column, &plan.entity.table);
    Ok(Some(SplitProjectionRequest {
        kind,
        source_table: table_name,
        source_column: column_name,
        output_name: split
            .split_output_column
            .clone()
            .unwrap_or_else(|| split_column.to_string()),
    }))
}

fn resolve_split_projection<U: UnitSystem>(
    plan: &DiskGraphTTPlan<U>,
    entity_ctx: &Option<RowPackContext>,
    request: Option<&SplitProjectionRequest>,
) -> TTGenResult<Option<ResolvedSplitProjection>> {
    let Some(request) = request else {
        return Ok(None);
    };
    if request.kind == SplitProjectionKind::LinkArray {
        return Ok(Some(ResolvedSplitProjection {
            output_name: request.output_name.clone(),
            entity_col_idx: None,
            dtype: DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
        }));
    }

    let split_kind = plan
        .split
        .as_ref()
        .and_then(|s| s.kind.as_deref())
        .unwrap_or("ManualSplit");
    let split_column = plan
        .split
        .as_ref()
        .and_then(|s| s.split_column.as_deref())
        .unwrap_or(&request.source_column);

    // Custom-TT (empty stages): the split column lives in the customer-supplied
    // parquet, NOT the entity table. The chunk processor reads it by NAME and
    // emits it as the projection column (later dropped by pass B), so there is
    // no entity-table column index to resolve. Produce a name-only projection.
    if plan.stages.is_empty() {
        return Ok(Some(ResolvedSplitProjection {
            output_name: request.output_name.clone(),
            entity_col_idx: None,
            dtype: DataType::Utf8,
        }));
    }

    if request.source_table != plan.entity.table {
        return Err(TTGenError::InvalidPlan(format!(
            "{split_kind} split_column must reference entity table '{}' for scalar tt-gen projection, got '{}'",
            plan.entity.table, split_column
        )));
    }

    let col_idx = find_col_idx_in_context(entity_ctx, &request.source_column)
        .map_err(|e| {
        TTGenError::SchemaError(format!("resolving {split_kind} split_column: {}", e))
    })?;
    Ok(Some(ResolvedSplitProjection {
        output_name: request.output_name.clone(),
        entity_col_idx: Some(col_idx),
        dtype: DataType::Utf8,
    }))
}

fn validate_link_split_projection_attached<U: UnitSystem>(
    request: Option<&SplitProjectionRequest>,
    stages: &[ResolvedStage<U>],
) -> TTGenResult<()> {
    let Some(request) = request else {
        return Ok(());
    };
    if request.kind != SplitProjectionKind::LinkArray {
        return Ok(());
    }

    let mut has_attached_projection = false;
    let mut traversed_tables = BTreeSet::new();
    for stage in stages {
        for op in &stage.ops {
            collect_list_distinct_split_projection_state(
                op,
                &mut has_attached_projection,
                &mut traversed_tables,
            );
        }
    }
    if has_attached_projection {
        return Ok(());
    }

    let traversed = if traversed_tables.is_empty() {
        "none".to_string()
    } else {
        traversed_tables.into_iter().collect::<Vec<_>>().join(", ")
    };
    Err(TTGenError::InvalidPlan(format!(
        "CustomLinkSplit split_column '{}.{}' references table '{}', but no ListDistinct aggregate in the plan traverses that table; ListDistinct traversed table(s): {}",
        request.source_table, request.source_column, request.source_table, traversed
    )))
}

fn collect_list_distinct_split_projection_state<U: UnitSystem>(
    op: &ResolvedOp<U>,
    has_attached_projection: &mut bool,
    traversed_tables: &mut BTreeSet<String>,
) {
    match op {
        ResolvedOp::Aggregate(agg) if agg.func == AggFunc::ListDistinct => {
            traversed_tables.insert(agg.dst_table.node_type().to_string());
            if agg.link_split_col_idx.is_some() {
                *has_attached_projection = true;
            }
        }
        ResolvedOp::Autoregression(agg) => collect_list_distinct_split_projection_state(
            &agg.target_op,
            has_attached_projection,
            traversed_tables,
        ),
        ResolvedOp::FutureLabels(seq) => collect_list_distinct_split_projection_state(
            &seq.target_op,
            has_attached_projection,
            traversed_tables,
        ),
        _ => {}
    }
}

fn split_column_table_and_column<'a>(
    split_column: &'a str,
    default_table: &'a str,
) -> (String, String) {
    match split_column.rsplit_once('.') {
        Some((table, column)) if !table.is_empty() && !column.is_empty() => {
            (table.to_string(), column.to_string())
        }
        _ => (default_table.to_string(), split_column.to_string()),
    }
}

fn find_col_idx_in_context(
    ctx: &Option<RowPackContext>,
    col_name: &str) -> TTGenResult<usize> {
    let ctx = ctx
        .as_ref()
        .ok_or_else(|| TTGenError::SystemError("no rowpack context available".to_string()))?;
    ctx.columns
        .iter()
        .position(|c| c.name == col_name)
        .ok_or_else(|| {
            TTGenError::SchemaError(format!("column '{}' not found in rowpack context", col_name))
        })
}

pub(crate) fn collect_entity_col_refs<U: UnitSystem>(
    plan: &DiskGraphTTPlan<U>,
    entity_ctx: &Option<RowPackContext>,
) -> TTGenResult<Vec<(String, usize)>> {
    let mut refs = Vec::new();
    let mut seen = std::collections::HashSet::new();

    // Helper closure to collect EntityColumn refs from filters
    fn collect_from_row_filter(f: &RowFilter, seen: &mut std::collections::HashSet<String>) {
        match f {
            RowFilter::Compare { rhs, .. } => {
                if let RowFilterRhs::EntityColumn(col) = rhs {
                    seen.insert(col.clone());
                }
            }
            RowFilter::And(filters) | RowFilter::Or(filters) => {
                for f in filters {
                    collect_from_row_filter(f, seen);
                }
            }
            RowFilter::Not(f) => collect_from_row_filter(f, seen),
        }
    }

    fn collect_from_stage_filter(f: &StageFilter, seen: &mut std::collections::HashSet<String>) {
        match f {
            StageFilter::Compare { rhs, .. } => {
                if let StageFilterRhs::EntityColumn(col) = rhs {
                    seen.insert(col.clone());
                }
            }
            StageFilter::NonEmptyList { .. } => {}
            StageFilter::And(filters) | StageFilter::Or(filters) => {
                for f in filters {
                    collect_from_stage_filter(f, seen);
                }
            }
            StageFilter::Not(f) => collect_from_stage_filter(f, seen),
        }
    }

    // Entity filter
    if let Some(f) = &plan.entity.filter {
        collect_from_row_filter(f, &mut seen);
    }

    // Stage filters and row filters
    for stage in &plan.stages {
        for op in &stage.ops {
            if let Op::Aggregate { row_filter: Some(f), .. } = op {
                collect_from_row_filter(f, &mut seen);
            }
            if let Op::RowAggregate { reduction, .. } = op {
                if let Some(f) = &reduction.row_filter {
                    collect_from_row_filter(f, &mut seen);
                }
            }
            if let Op::HasEdges { row_filter: Some(f), .. } = op {
                collect_from_row_filter(f, &mut seen);
            }
        }
        if let Some(f) = &stage.filter {
            collect_from_stage_filter(f, &mut seen);
        }
    }

    let mut names: Vec<_> = seen.into_iter().collect();
    names.sort();
    for col_name in names {
        let idx = find_col_idx_in_context(entity_ctx, &col_name)?;
        refs.push((col_name, idx));
    }

    Ok(refs)
}

fn resolve_stage<U: UnitSystem>(
    stage: &Stage<U>,
    reader: &GraphIndexReader,
    entity_table: &Arc<TableReader>,
    entity_ctx: &Option<RowPackContext>,
    alias_to_idx: &HashMap<String, usize>,
    entity_col_indices: &[(String, usize)],
    split_request: Option<&SplitProjectionRequest>,
) -> TTGenResult<ResolvedStage<U>> {
    let mut ops = Vec::new();
    for op in &stage.ops {
        let resolved = resolve_op(
            op,
            reader,
            entity_table,
            entity_ctx,
            alias_to_idx,
            entity_col_indices,
            split_request,
        )?;
        ops.push(resolved);
    }

    let filter = stage
        .filter
        .as_ref()
        .map(|f| {
            resolve_stage_filter(f, reader, entity_table, entity_ctx, alias_to_idx, entity_col_indices,
            )
        })
        .transpose().map_err(|e| TTGenError::SchemaError(format!("resolving stage filter: {}", e)))?;

    Ok(ResolvedStage { ops, filter })
}

fn detect_virtual_versions(
    path: &[EdgeRef],
    reader: &GraphIndexReader,
    entity_table: &Arc<TableReader>,
) -> Option<Arc<TableReader>> {
    if path.len() != 1 {
        return None;
    }
    let edge = &path[0];
    if reader.table(&edge.dst_table).is_some() {
        return None;
    }
    if edge.dst_table.strip_suffix("__versions") != Some(edge.src_table.as_str()) {
        return None;
    }
    let src_table = reader.table(&edge.src_table)?;
    if !Arc::ptr_eq(&src_table, entity_table) {
        return None;
    }
    if src_table.has_versions() || src_table.has_forward_edge_versions() {
        Some(src_table)
    } else {
        None
    }
}

fn rewrite_virtual_edge_path(path: &[EdgeRef], src_table: &str) -> Vec<EdgeRef> {
    let virtual_name = format!("{src_table}__versions");
    path.iter()
        .enumerate()
        .map(|(i, e)| {
            if i == 0 && e.src_table == virtual_name {
                EdgeRef {
                    src_table: src_table.to_string(),
                    src_col: e.src_col.clone(),
                    dst_table: e.dst_table.clone(),
                    dst_col: e.dst_col.clone(),
                }
            } else {
                e.clone()
            }
        })
        .collect()
}

fn rewrite_virtual_versions_filter(filter: &RowFilter, src_table: &str) -> RowFilter {
    match filter {
        RowFilter::Compare { lhs, op, rhs } => RowFilter::Compare {
            lhs: match lhs {
                RowFilterLhs::Column(c) => RowFilterLhs::Column(c.clone()),
                RowFilterLhs::Remote { path, column } => RowFilterLhs::Remote {
                    path: rewrite_virtual_edge_path(path, src_table),
                    column: column.clone(),
                },
            },
            op: *op,
            rhs: match rhs {
                RowFilterRhs::Constant(v) => RowFilterRhs::Constant(v.clone()),
                RowFilterRhs::EntityColumn(c) => RowFilterRhs::EntityColumn(c.clone()),
                RowFilterRhs::Remote { path, column } => RowFilterRhs::Remote {
                    path: rewrite_virtual_edge_path(path, src_table),
                    column: column.clone(),
                },
            },
        },
        RowFilter::And(fs) => RowFilter::And(
            fs.iter()
                .map(|f| rewrite_virtual_versions_filter(f, src_table))
                .collect(),
        ),
        RowFilter::Or(fs) => RowFilter::Or(
            fs.iter()
                .map(|f| rewrite_virtual_versions_filter(f, src_table))
                .collect(),
        ),
        RowFilter::Not(f) => RowFilter::Not(Box::new(rewrite_virtual_versions_filter(f, src_table))),
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_scalar_aggregate<U: UnitSystem>(
    reader: &GraphIndexReader,
    entity_table: &Arc<TableReader>,
    alias_to_idx: &HashMap<String, usize>,
    entity_col_indices: &[(String, usize)],
    split_request: Option<&SplitProjectionRequest>,
    alias: &str,
    path: &[EdgeRef],
    func: &AggFunc,
    target_col: &Option<String>,
    window: &Option<(i64, i64)>,
    window_unit: &Option<TimeUnit>,
    row_filter: &Option<RowFilter>,
    limit: &Option<u32>,
    target_entity_table: &Option<String>,
) -> TTGenResult<ResolvedOp<U>> {
    let alias_idx = alias_to_idx[alias];
    let (mut aggregate, effective_filter) =
        if let Some(src_table) = detect_virtual_versions(path, reader, entity_table) {
            let src_ctx = src_table.node_data_decoder().map(|d| d.context().clone());
            let (target_col_idx, virtual_target_is_changed_at) = match target_col.as_deref() {
                None => (None, false),
                Some("changed_at") => match find_col_idx_in_context(&src_ctx, "changed_at") {
                    Ok(idx) => (Some(idx), false),
                    Err(_) => (None, true),
                },
                Some(col) => (
                    Some(find_col_idx_in_context(&src_ctx, col).map_err(|e| {
                        TTGenError::SchemaError(format!(
                            "resolving virtual versions aggregate target column: {e}"
                        ))
                    })?),
                    false,
                ),
            };
            let resolved_window = resolve_temporal_window_with_encoder::<U>(
                window.as_ref(),
                window_unit.as_ref(),
                None,
                false,
            )?;
            let rewritten_filter = row_filter
                .as_ref()
                .map(|f| rewrite_virtual_versions_filter(f, src_table.node_type()));
            (
                ResolvedAggregate {
                    alias_idx,
                    path: Vec::new(),
                    dst_table: src_table,
                    virtual_versions: true,
                    virtual_target_is_changed_at,
                    func: *func,
                    target_col_idx,
                    window: resolved_window,
                    row_filter: None,
                    limit: None,
                    target_pk_table: None,
                    target_temporal_create_col_idx: None,
                    target_temporal_end_col_idx: None,
                    link_split_col_idx: None,
                    target_semantic_type: None,
                },
                rewritten_filter,
            )
        } else {
            let resolved_path = resolve_path(path, reader)?;
            let agg = resolve_aggregate_input(
                alias_idx,
                resolved_path,
                *func,
                target_col.as_deref(),
                window.as_ref(),
                window_unit.as_ref(),
            )?;
            (agg, row_filter.clone())
        };
    let dst_table = &aggregate.dst_table;
    let dst_ctx = dst_table.node_data_decoder().map(|d| d.context().clone());
    let target_col_idx = aggregate.target_col_idx;

    // Use plan-level entity_col_indices so positions match the pre-resolved
    // entity_cols array built in execute_entity.
    let resolved_filter = effective_filter
        .as_ref()
        .map(|f| {
            resolve_row_filter_with_virtual(
                f,
                reader,
                dst_table,
                &dst_ctx,
                entity_col_indices,
                aggregate.virtual_versions,
            )
        })
        .transpose()
        .map_err(|e| e.with_context("resolving aggregate row filter"))?;

            // For LP `ListDistinct`: look up the target entity table whose PK
            // map should be consulted for orphan filtering. The plan's
            // `target_entity_table` is authoritative — the caller (kumo)
            // resolved it from the graph schema. `None` means no filter.
            let target_pk_table = match (func, target_entity_table.as_deref()) {
                (AggFunc::ListDistinct, Some(name)) => {
                    let table = reader.table(name).ok_or_else(|| {
                        TTGenError::SchemaError(format!(
                            "target_entity_table '{name}' not found in index"
                        ))
                    })?;
                    if table.pk_map().is_none() {
                        return Err(TTGenError::SchemaError(format!(
                            "target_entity_table '{name}' has no primary key map"
                        )));
                    }
                    tracing::info!(
                        target_entity_table = name,
                        pk_map_shards = table.pk_map().map(|m| m.shard_count()).unwrap_or(0),
                        create_time_col = ?table.create_time_col(),
                        end_time_col = ?table.end_time_col(),
                        alias = %alias,
                        "[orphan-filter] ACTIVATED for ListDistinct"
                    );
                    Some(table)
                }
                _ => None,
            };

            // Pre-resolve temporal column indices for the target entity table.
            let (target_temporal_create_col_idx, target_temporal_end_col_idx) =
                target_pk_table
                    .as_ref()
                    .map(|t| t.temporal_col_indices())
                    .unwrap_or((None, None));

            if target_temporal_create_col_idx.is_some() || target_temporal_end_col_idx.is_some() {
                tracing::info!(
                    create_col_idx = ?target_temporal_create_col_idx,
                    end_col_idx = ?target_temporal_end_col_idx,
                    alias = %alias,
                    "[orphan-filter] temporal validity check enabled"
                );
            }

            let link_split_col_idx = match (func, split_request) {
                (AggFunc::ListDistinct, Some(req))
                    if req.kind == SplitProjectionKind::LinkArray
                        && req.source_table == dst_table.node_type() =>
                {
                    Some(find_col_idx_in_context(&dst_ctx, &req.source_column).map_err(|e| {
                        TTGenError::SchemaError(format!(
                            "resolving CustomLinkSplit split_column: {}",
                            e
                        ))
                    })?,
            )
                }
                _ => None,
            };

            // Resolve the source-column stype from the persisted graph config
            // (`{index_root}/diskgraph_config.json`, populated at ingest time).
            // `Some("multicategorical")` drives per-token dispatch at the
            // executor read sites (kumo#28400).
            let resolved_stype = target_col_idx.and_then(|col_idx| {
                let col_name = &dst_table
                    .node_data_decoder()?
                    .context()
                    .columns[col_idx]
                    .name
                    .clone();
                reader
                    .column_semantic_type(dst_table.node_type(), col_name)
                    .map(String::from)
            });

            // Reject (Multicategorical, Float*Array) and the inverse
            // (native-list source without multicat declaration) at plan
            // resolution. Mirrors main's gate from #230.
            if let Some(col_idx) = target_col_idx {
                let dst_col = &dst_table
                    .node_data_decoder()
                    .ok_or_else(|| {
                TTGenError::SchemaError(
                        "destination table missing node-data decoder".to_string()
                    )
            })?
                    .context()
                    .columns[col_idx];
                let is_multicat = resolved_stype.as_deref()
                    == Some("multicategorical");
                match dst_col.logical_type {
                    IngestedType::Float16Array
                    | IngestedType::Float32Array
                    | IngestedType::Float64Array
                        if is_multicat =>
                    {
                        return Err(TTGenError::InvalidPlan(format!(
                    "multicategorical source column '{}' has unsupported \
                     float-list ingested type {:?}; use intlist or stringlist",
                            dst_col.name, dst_col.logical_type
                        )));
                    }
                    IngestedType::StringArray
                    | IngestedType::Int8Array
                    | IngestedType::Int16Array
                    | IngestedType::Int32Array
                    | IngestedType::Int64Array
                        if !is_multicat =>
                    {
                        return Err(TTGenError::InvalidPlan(format!(
                    "native-list source column '{}.{}' (ingested type {:?}) \
                     has no multicategorical semantic_type in the \
                     persisted diskgraph_config.json; got {:?}. \
                     Re-ingest with stype=multicategorical declared on \
                     the column, or change the column declaration.",
                            dst_table.node_type(),
                            dst_col.name,
                            dst_col.logical_type,
                            resolved_stype
                        )));
                    }
                    // List-shape WITH multicat declaration: the supported path.
                    // Falls through to the OK case below; listed explicitly so
                    // the scalar-multicat catch-all does not swallow it.
                    IngestedType::StringArray
                    | IngestedType::Int8Array
                    | IngestedType::Int16Array
                    | IngestedType::Int32Array
                    | IngestedType::Int64Array => {}
                    _ if is_multicat => {
                        return Err(TTGenError::InvalidPlan(format!(
                    "multicategorical source column '{}.{}' has scalar \
                     ingested type {:?}; multicategorical requires a \
                     native list shape (string_array / int64_array). \
                     Re-ingest with stype=categorical for single-value \
                     columns, or with a list-typed source dtype.",
                            dst_table.node_type(),
                            dst_col.name,
                            dst_col.logical_type,
                        )));
                    }
                    _ => {}
                }
            }

    aggregate.row_filter = resolved_filter;
    aggregate.limit = *limit;
    aggregate.target_pk_table = target_pk_table;
    aggregate.target_temporal_create_col_idx = target_temporal_create_col_idx;
    aggregate.target_temporal_end_col_idx = target_temporal_end_col_idx;
    aggregate.link_split_col_idx = link_split_col_idx;
    aggregate.target_semantic_type = resolved_stype;
    Ok(ResolvedOp::Aggregate(aggregate))
}

pub(crate) fn resolve_op<U: UnitSystem>(
    op: &Op<U>,
    reader: &GraphIndexReader,
    entity_table: &Arc<TableReader>,
    _entity_ctx: &Option<RowPackContext>,
    alias_to_idx: &HashMap<String, usize>,
    entity_col_indices: &[(String, usize)],
    split_request: Option<&SplitProjectionRequest>,
) -> TTGenResult<ResolvedOp<U>> {
    match op {
        Op::RowAggregate { rows, reduction } => {
            if !reduction.groups.is_empty()
                || reduction.sum_type.is_some()
                || !reduction.semantics.all_null_sum_is_zero
                || reduction.semantics.keep_first_equal
            {
                return Err(TTGenError::InvalidPlan(
                    "typed/grouped row operations use the scalar batch sink".into(),
                ));
            }
            let func = match reduction.operation.as_str() {
                "count" => AggFunc::Count,
                "sum" => AggFunc::Sum,
                "mean" => AggFunc::Avg,
                "min" => AggFunc::Min,
                "max" => AggFunc::Max,
                other => {
                    return Err(TTGenError::InvalidPlan(format!(
                        "unsupported TT output reducer {other}"
                    )))
                }
            };
            let window = rows
                .stop_seconds
                .map(|hi| (rows.start_seconds.unwrap_or(UNBOUNDED_LOWER_OFFSET), hi));
            resolve_scalar_aggregate(
                reader,
                entity_table,
                alias_to_idx,
                entity_col_indices,
                split_request,
                &reduction.name,
                &rows.column_path,
                &func,
                &reduction.column,
                &window,
                &rows.window_unit,
                &reduction.row_filter,
                &reduction.limit,
                &reduction.target_entity_table,
            )
        }
        Op::Aggregate {
            alias,
            path,
            func,
            target_col,
            time_col: _,
            window,
            window_unit,
            row_filter,
            limit,
            target_entity_table,
        } => resolve_scalar_aggregate(
            reader,
            entity_table,
            alias_to_idx,
            entity_col_indices,
            split_request,
            alias,
            path,
            func,
            target_col,
            window,
            window_unit,
            row_filter,
            limit,
            target_entity_table,
        ),
        Op::HasEdges {
            alias,
            path,
            time_col: _,
            window,
            window_unit,
            row_filter,
        } => {
            let alias_idx = alias_to_idx[alias];
            let (resolved_path, dst_table, virtual_versions, resolved_window, effective_filter) =
                if let Some(src_table) = detect_virtual_versions(path, reader, entity_table) {
                    let resolved_window = resolve_temporal_window_with_encoder::<U>(
                        window.as_ref(),
                        window_unit.as_ref(),
                        None,
                        false,
                    )?;
                    let rewritten_filter = row_filter
                        .as_ref()
                        .map(|f| rewrite_virtual_versions_filter(f, src_table.node_type()));
                    (Vec::new(), src_table, true, resolved_window, rewritten_filter)
                } else {
                    let resolved_path = resolve_path(path, reader)?;
                    let dst_table = Arc::clone(&resolved_path.last().unwrap().dst_table);
                    let resolved_window = resolve_temporal_window::<U>(
                        window.as_ref(),
                        window_unit.as_ref(),
                        &resolved_path,
                    )?;
                    (resolved_path, dst_table, false, resolved_window, row_filter.clone())
                };
            let dst_ctx = dst_table.node_data_decoder().map(|d| d.context().clone());
            let resolved_filter = effective_filter
                .as_ref()
                .map(|f| {
                    resolve_row_filter_with_virtual(
                        f,
                        reader,
                        &dst_table,
                        &dst_ctx,
                        entity_col_indices,
                        virtual_versions,
                    )
                })
                .transpose()
                .map_err(|e| e.with_context("resolving has_edges row filter"))?;

            Ok(ResolvedOp::HasEdges(ResolvedHasEdges {
                alias_idx,
                path: resolved_path,
                dst_table,
                virtual_versions,
                window: resolved_window,
                row_filter: resolved_filter,
            }))
        }
        Op::Column { alias, table, column, path,
        } => {
            let alias_idx = alias_to_idx[alias];
            let table_reader = reader
                .table(table)
                .ok_or_else(|| TTGenError::SchemaError(format!("table '{}' not found", table)))?;
            let resolved_path = resolve_path(path, reader)?;
            for (edge_ref, edge) in path.iter().zip(&resolved_path) {
                let dst_primary_key = edge.dst_table.primary_key_map().ok_or_else(|| {
                    TTGenError::InvalidPlan(format!(
                        "direct column path destination table '{}' has no primary key",
                        edge_ref.dst_table
                    ))
                })?;
                if edge_ref.dst_col != dst_primary_key.column {
                    return Err(TTGenError::InvalidPlan(format!(
                        "direct column path hop '{}.{}' to '{}.{}' is not many-to-one",
                        edge_ref.src_table,
                        edge_ref.src_col,
                        edge_ref.dst_table,
                        edge_ref.dst_col
                    )));
                }
            }
            if let Some(first) = resolved_path.first() {
                if !Arc::ptr_eq(&first.src_table, entity_table) {
                    return Err(TTGenError::InvalidPlan(format!(
                        "direct column path for '{}.{}' does not start at the entity table",
                        table, column
                    )));
                }
                if resolved_path
                    .windows(2)
                    .any(|pair| !Arc::ptr_eq(&pair[0].dst_table, &pair[1].src_table))
                {
                    return Err(TTGenError::InvalidPlan(format!(
                        "direct column path for '{}.{}' is not contiguous",
                        table, column
                    )));
                }
            }
            match resolved_path.last() {
                Some(last) if !Arc::ptr_eq(&last.dst_table, &table_reader) => {
                    return Err(TTGenError::InvalidPlan(format!(
                        "direct column path terminates at a different table than '{}.{}'",
                        table, column
                    )));
                }
                None if !Arc::ptr_eq(entity_table, &table_reader) => {
                    return Err(TTGenError::InvalidPlan(format!(
                        "direct column '{}.{}' is outside the entity table but has no path",
                        table, column
                    )));
                }
                _ => {}
            }
            let ctx = table_reader.node_data_decoder().map(|d| d.context().clone());
            let col_idx = find_col_idx_in_context(&ctx, column)?;

            // Resolve stype from the persisted graph config. Same source as
            // the Aggregate arm — see comment there for rationale.
            let resolved_stype = reader
                .column_semantic_type(table, column)
                .map(String::from);

            // Mirror of the Aggregate-arm reject gates: Route A direct-target
            // reads share the same Float*Array reject and the inverse
            // native-list-without-multicat reject (kumo#28400 §4.2).
            {
                let col_meta = &table_reader
                    .node_data_decoder()
                    .ok_or_else(|| {
                        TTGenError::SchemaError(
                        "table missing node-data decoder".to_string()
                    )
                    })?
                    .context()
                    .columns[col_idx];
                let is_multicat = resolved_stype.as_deref()
                    == Some("multicategorical");
                match col_meta.logical_type {
                    IngestedType::Float16Array
                    | IngestedType::Float32Array
                    | IngestedType::Float64Array
                        if is_multicat =>
                    {
                        return Err(TTGenError::InvalidPlan(format!(
                            "multicategorical source column '{}' has unsupported \
                             float-list ingested type {:?}; use intlist or stringlist",
                            col_meta.name, col_meta.logical_type
                        )));
                    }
                    IngestedType::StringArray
                    | IngestedType::Int8Array
                    | IngestedType::Int16Array
                    | IngestedType::Int32Array
                    | IngestedType::Int64Array
                        if !is_multicat =>
                    {
                        return Err(TTGenError::InvalidPlan(format!(
                            "native-list source column '{}.{}' (ingested type {:?}) \
                             has no multicategorical semantic_type in the \
                             persisted diskgraph_config.json; got {:?}. \
                             Re-ingest with stype=multicategorical declared on \
                             the column, or change the column declaration.",
                            table, col_meta.name, col_meta.logical_type, resolved_stype
                        )));
                    }
                    // List-shape WITH multicat declaration: the supported path.
                    // Falls through to the OK case below; listed explicitly so
                    // the scalar-multicat catch-all does not swallow it.
                    IngestedType::StringArray
                    | IngestedType::Int8Array
                    | IngestedType::Int16Array
                    | IngestedType::Int32Array
                    | IngestedType::Int64Array => {}
                    _ if is_multicat => {
                        return Err(TTGenError::InvalidPlan(format!(
                            "multicategorical source column '{}.{}' has scalar \
                             ingested type {:?}; multicategorical requires a \
                             native list shape (string_array / int64_array). \
                             Re-ingest with stype=categorical for single-value \
                             columns, or with a list-typed source dtype.",
                            table, col_meta.name, col_meta.logical_type,
                        )));
                    }
                    _ => {}
                }
            }

            Ok(ResolvedOp::Column(ResolvedColumn {
                alias_idx,
                table: table_reader,
                col_idx,
                path: resolved_path,
                target_semantic_type: resolved_stype,
            }))
        }
        Op::Compare { alias, lhs, op, rhs,
        } => {
            let alias_idx = alias_to_idx[alias];
            let lhs_alias_idx = alias_to_idx
                .get(lhs)
                .copied()
                .ok_or_else(|| TTGenError::SchemaError(format!("alias '{}' not found", lhs)))?;
            Ok(ResolvedOp::Compare(ResolvedCompare {
                alias_idx,
                lhs_alias_idx,
                op: *op,
                rhs: rhs.clone(),
            }))
        }
        Op::LogicalOp { alias, op, operands,
        } => {
            let alias_idx = alias_to_idx[alias];
            let operand_indices = operands
                .iter()
                .map(|name| {
                    alias_to_idx
                        .get(name)
                        .copied()
                        .ok_or_else(|| {
                        TTGenError::SchemaError(format!("alias '{}' not found", name))
                    })
                })
                .collect::<TTGenResult<Vec<_>>>()?;
            Ok(ResolvedOp::LogicalOp(ResolvedLogicalOp {
                alias_idx,
                op: *op,
                operand_indices,
            }))
        }
        Op::Autoregression { alias, target_op, lag_offsets,
        } => {
            let alias_idx = alias_to_idx[alias];
            let resolved_target = resolve_op(
                target_op,
                reader,
                entity_table,
                _entity_ctx,
                alias_to_idx,
                entity_col_indices,
                split_request,
            )?;
            Ok(ResolvedOp::Autoregression(ResolvedAutoregression {
                alias_idx,
                target_op: Box::new(resolved_target),
                lag_offsets: lag_offsets.clone(),
            }))
        }
        Op::FutureLabels { alias, target_op, future_offsets,
        } => {
            let alias_idx = alias_to_idx[alias];
            let resolved_target = resolve_op(
                target_op,
                reader,
                entity_table,
                _entity_ctx,
                alias_to_idx,
                entity_col_indices,
                split_request,
            )?;
            Ok(ResolvedOp::FutureLabels(ResolvedFutureLabels {
                alias_idx,
                target_op: Box::new(resolved_target),
                future_offsets: future_offsets.clone(),
            }))
        }
    }
}

/// Resolve an aggregate's shared semantic IR independently of frontend syntax.
/// PQL supplies column-based paths; storage adapters may supply exact names.
pub fn resolve_aggregate_input<U: UnitSystem>(
    alias_idx: usize,
    path: Vec<ResolvedEdge>,
    func: AggFunc,
    target_col: Option<&str>,
    window: Option<&(i64, i64)>,
    window_unit: Option<&TimeUnit>,
) -> TTGenResult<ResolvedAggregate<U>> {
    let table = &path
        .last()
        .ok_or_else(|| TTGenError::InvalidPlan("aggregate path is empty".into()))?
        .dst_table;
    let context = table
        .node_data_decoder()
        .map(|decoder| decoder.context().clone());
    let target_col_idx = target_col
        .map(|column| find_col_idx_in_context(&context, column))
        .transpose()
        .map_err(|error| {
            TTGenError::SchemaError(format!("resolving aggregate target column: {error}"))
        })?;
    let window = resolve_temporal_window(window, window_unit, &path)?;
    let dst_table = Arc::clone(table);
    Ok(ResolvedAggregate {
        alias_idx,
        path,
        dst_table,
        virtual_versions: false,
        virtual_target_is_changed_at: false,
        func,
        target_col_idx,
        window,
        row_filter: None,
        limit: None,
        target_pk_table: None,
        target_temporal_create_col_idx: None,
        target_temporal_end_col_idx: None,
        link_split_col_idx: None,
        target_semantic_type: None,
    })
}

fn resolved_edge(
    source: Arc<TableReader>,
    destination: Arc<TableReader>,
    relation_idx: usize,
) -> TTGenResult<ResolvedEdge> {
    let layout = source.layouts().get(relation_idx).cloned().ok_or_else(|| {
        TTGenError::SystemError(format!(
            "layout not found for relation index {relation_idx}"
        ))
    })?;
    let dest_sort_key = source.relations()[relation_idx].dest_sort_key.as_ref();
    let encoder = dest_sort_key.map(SortKeyEncoder::new);
    let sort_key_decoder = dest_sort_key.map(SortKeyDecoder::new);
    let exact_fact_time_col_idx = dest_sort_key
        .and_then(|sk| sk.timestamp.as_ref())
        .and_then(|ts_meta| {
            let is_lossy = ts_meta.encoding.step != 1
                || ts_meta.encoding.kind != EdgeSortKeyTimestampKind::Int64;
            if !is_lossy || ts_meta.table != destination.node_type() {
                return None;
            }
            if destination
                .changed_columns()
                .iter()
                .any(|c| c == &ts_meta.column)
            {
                return None;
            }
            destination.node_data_decoder().and_then(|dec| {
                dec.context()
                    .columns
                    .iter()
                    .position(|c| c.name == ts_meta.column)
            })
        });
    Ok(ResolvedEdge {
        src_table: source,
        dst_table: destination,
        relation_idx,
        layout,
        encoder,
        sort_key_decoder,
        exact_fact_time_col_idx,
    })
}

/// Resolve storage-native relation names to the same handles used by PQL.
pub fn resolve_named_path(
    reader: &GraphIndexReader,
    root: &str,
    path: &[(&str, &str)],
) -> TTGenResult<Vec<ResolvedEdge>> {
    let mut source_name = root;
    let mut result = Vec::with_capacity(path.len());
    for &(name, destination_name) in path {
        let source = reader.table(source_name).ok_or_else(|| {
            TTGenError::SchemaError(format!("unknown source table {source_name:?}"))
        })?;
        let destination = reader.table(destination_name).ok_or_else(|| {
            TTGenError::SchemaError(format!("unknown destination table {destination_name:?}"))
        })?;
        let index = source
            .relations()
            .iter()
            .position(|relation| {
                relation.name == name
                    && relation.src_type == source_name
                    && relation.dst_type == destination_name
            })
            .ok_or_else(|| {
                TTGenError::InvalidPlan(format!(
                    "relation {name:?} does not connect {source_name:?} to {destination_name:?}"
                ))
            })?;
        result.push(resolved_edge(source, destination, index)?);
        source_name = destination_name;
    }
    Ok(result)
}

pub(crate) fn resolve_path(
    path: &[EdgeRef],
    reader: &GraphIndexReader,
) -> TTGenResult<Vec<ResolvedEdge>> {
    let mut resolved = Vec::with_capacity(path.len());
    for edge_ref in path {
        let src_table = reader
            .table(&edge_ref.src_table)
            .ok_or_else(|| {
            TTGenError::SchemaError(format!("src table '{}' not found", edge_ref.src_table))
        })?;
        let dst_table = reader
            .table(&edge_ref.dst_table)
            .ok_or_else(|| {
            TTGenError::SchemaError(format!("dst table '{}' not found", edge_ref.dst_table))
        })?;

        // Find the relation in src_table's relations.
        // Multiple relations can share the same (src_type, dst_type) — e.g.,
        // orders.buyer_id→users and orders.seller_id→users. We disambiguate by
        // matching the relation name against the EdgeRef column names.
        let relations = src_table.relations();
        let (relation_idx, _) = find_relation(relations, edge_ref)?;
        resolved.push(resolved_edge(src_table, dst_table, relation_idx)?);
    }
    Ok(resolved)
}

/// Resolve a row filter over `table`'s own columns, outside any plan.
pub fn resolve_table_row_filter(
    filter: &RowFilter,
    reader: &GraphIndexReader,
    table: &Arc<TableReader>,
) -> TTGenResult<ResolvedRowFilter> {
    let ctx = table.node_data_decoder().map(|d| d.context().clone());
    resolve_row_filter(filter, reader, table, &ctx, &[])
}

fn resolve_row_filter(
    filter: &RowFilter,
    reader: &GraphIndexReader,
    current_table: &Arc<TableReader>,
    current_ctx: &Option<RowPackContext>,
    entity_col_indices: &[(String, usize)],
) -> TTGenResult<ResolvedRowFilter> {
    resolve_row_filter_with_virtual(
        filter,
        reader,
        current_table,
        current_ctx,
        entity_col_indices,
        false,
    )
}

#[allow(clippy::only_used_in_recursion)]
fn resolve_row_filter_with_virtual(
    filter: &RowFilter,
    reader: &GraphIndexReader,
    current_table: &Arc<TableReader>,
    current_ctx: &Option<RowPackContext>,
    entity_col_indices: &[(String, usize)],
    virtual_versions: bool,
) -> TTGenResult<ResolvedRowFilter> {
    match filter {
        RowFilter::Compare { lhs, op, rhs } => {
            let resolved_lhs = match lhs {
                RowFilterLhs::Column(col) => {
                    if virtual_versions && col == "changed_at" {
                        match find_col_idx_in_context(current_ctx, col) {
                            Ok(idx) => {
                                let semantic_type = reader
                                    .column_semantic_type(current_table.node_type(), col)
                                    .map(String::from);
                                if matches!(op, CompareOp::In)
                                    && semantic_type.as_deref() == Some("multicategorical")
                                {
                                    return Err(TTGenError::InvalidPlan(
                                        "IN requires a scalar left-hand side; use CONTAINS for multicategorical columns"
                                            .to_string(),
                                    ));
                                }
                                ResolvedRowFilterLhs::Column {
                                    col_idx: idx,
                                    semantic_type,
                                }
                            }
                            Err(_) => ResolvedRowFilterLhs::VirtualChangedAt,
                        }
                    } else {
                        let idx = find_col_idx_in_context(current_ctx, col)?;
                        // Carry the column's semantic type so the filter eval can
                        // dispatch Contains/NotContains per-token for
                        // multicategorical (native-list) columns. Mirrors how
                        // ResolvedColumn.target_semantic_type is sourced from the
                        // persisted diskgraph_config.json.
                        let semantic_type = reader
                            .column_semantic_type(current_table.node_type(), col)
                            .map(String::from);
                        if matches!(op, CompareOp::In)
                            && semantic_type.as_deref() == Some("multicategorical")
                        {
                            return Err(TTGenError::InvalidPlan(
                                "IN requires a scalar left-hand side; use CONTAINS for multicategorical columns"
                                    .to_string(),
                            ));
                        }
                        ResolvedRowFilterLhs::Column {
                            col_idx: idx,
                            semantic_type,
                        }
                    }
                }
                RowFilterLhs::Remote { path, column } => {
                    let resolved_path = resolve_path(path, reader)?;
                    let dst_table = &resolved_path.last().unwrap().dst_table;
                    let dst_ctx = dst_table.node_data_decoder().map(|d| d.context().clone());
                    let col_idx = find_col_idx_in_context(&dst_ctx, column)?;
                    let semantic_type = reader
                        .column_semantic_type(dst_table.node_type(), column)
                        .map(String::from);
                    if matches!(op, CompareOp::In)
                        && semantic_type.as_deref() == Some("multicategorical")
                    {
                        return Err(TTGenError::InvalidPlan(
                            "IN requires a scalar left-hand side; use CONTAINS for multicategorical columns"
                                .to_string(),
                        ));
                    }
                    ResolvedRowFilterLhs::Remote {
                        path: resolved_path,
                        col_idx,
                    }
                }
            };

            let resolved_rhs = match rhs {
                RowFilterRhs::Constant(v) => ResolvedRowFilterRhs::Constant(v.clone()),
                RowFilterRhs::EntityColumn(col) => {
                    let idx = entity_col_indices
                        .iter()
                        .position(|(name, _)| name == col)
                        .ok_or_else(|| {
                            TTGenError::SchemaError(format!("entity column '{}' not found in refs", col))
                        })?;
                    ResolvedRowFilterRhs::EntityColumn(idx)
                }
                RowFilterRhs::Remote { path, column } => {
                    let resolved_path = resolve_path(path, reader)?;
                    let dst_table = &resolved_path.last().unwrap().dst_table;
                    let dst_ctx = dst_table.node_data_decoder().map(|d| d.context().clone());
                    let col_idx = find_col_idx_in_context(&dst_ctx, column)?;
                    ResolvedRowFilterRhs::Remote {
                        path: resolved_path,
                        col_idx,
                    }
                }
            };

            Ok(ResolvedRowFilter::Compare {
                lhs: resolved_lhs,
                op: *op,
                rhs: resolved_rhs,
            })
        }
        RowFilter::And(filters) => {
            let resolved = filters
                .iter()
                .map(|f| {
                    resolve_row_filter_with_virtual(
                        f,
                        reader,
                        current_table,
                        current_ctx,
                        entity_col_indices,
                        virtual_versions,
                    )
                })
                .collect::<TTGenResult<Vec<_>>>()?;
            Ok(ResolvedRowFilter::And(resolved))
        }
        RowFilter::Or(filters) => {
            let resolved = filters
                .iter()
                .map(|f| {
                    resolve_row_filter_with_virtual(
                        f,
                        reader,
                        current_table,
                        current_ctx,
                        entity_col_indices,
                        virtual_versions,
                    )
                })
                .collect::<TTGenResult<Vec<_>>>()?;
            Ok(ResolvedRowFilter::Or(resolved))
        }
        RowFilter::Not(f) => {
            let resolved = resolve_row_filter_with_virtual(
                f,
                reader,
                current_table,
                current_ctx,
                entity_col_indices,
                virtual_versions,
            )?;
            Ok(ResolvedRowFilter::Not(Box::new(resolved)))
        }
    }
}

#[allow(clippy::only_used_in_recursion)]
fn resolve_stage_filter(
    filter: &StageFilter,
    reader: &GraphIndexReader,
    entity_table: &Arc<TableReader>,
    entity_ctx: &Option<RowPackContext>,
    alias_to_idx: &HashMap<String, usize>,
    entity_col_indices: &[(String, usize)],
) -> TTGenResult<ResolvedStageFilter> {
    match filter {
        StageFilter::Compare { alias, op, rhs } => {
            let alias_idx = alias_to_idx
                .get(alias)
                .copied()
                .ok_or_else(|| TTGenError::SchemaError(format!("alias '{}' not found", alias)))?;

            let resolved_rhs = match rhs {
                StageFilterRhs::Constant(v) => ResolvedStageFilterRhs::Constant(v.clone()),
                StageFilterRhs::EntityColumn(col) => {
                    // Use position in entity_col_indices (not rowpack column index!)
                    // so it matches the pre-resolved entity_cols array.
                    let idx = entity_col_indices
                        .iter()
                        .position(|(name, _)| name == col)
                        .ok_or_else(|| {
                            TTGenError::SchemaError(format!("entity column '{}' not found in refs", col))
                        })?;
                    ResolvedStageFilterRhs::EntityColumn(idx)
                }
                StageFilterRhs::Remote { path, column } => {
                    let resolved_path = resolve_path(path, reader)?;
                    let dst_table = &resolved_path.last().unwrap().dst_table;
                    let dst_ctx = dst_table.node_data_decoder().map(|d| d.context().clone());
                    let col_idx = find_col_idx_in_context(&dst_ctx, column)?;
                    ResolvedStageFilterRhs::Remote {
                        path: resolved_path,
                        col_idx,
                    }
                }
                StageFilterRhs::Alias(a) => {
                    let idx = alias_to_idx
                        .get(a)
                        .copied()
                        .ok_or_else(|| {
                        TTGenError::SchemaError(format!("alias '{}' not found", a))
                    })?;
                    ResolvedStageFilterRhs::Alias(idx)
                }
            };

            Ok(ResolvedStageFilter::Compare {
                alias_idx,
                op: *op,
                rhs: resolved_rhs,
            })
        }
        StageFilter::NonEmptyList { alias } => {
            let alias_idx = alias_to_idx
                .get(alias)
                .copied()
                .ok_or_else(|| TTGenError::SchemaError(format!("alias '{}' not found", alias)))?;
            Ok(ResolvedStageFilter::NonEmptyList { alias_idx })
        }
        StageFilter::And(filters) => {
            let resolved = filters
                .iter()
                .map(|f| {
                    resolve_stage_filter(f, reader, entity_table, entity_ctx, alias_to_idx, entity_col_indices,
                    )
                })
                .collect::<TTGenResult<Vec<_>>>()?;
            Ok(ResolvedStageFilter::And(resolved))
        }
        StageFilter::Or(filters) => {
            let resolved = filters
                .iter()
                .map(|f| {
                    resolve_stage_filter(f, reader, entity_table, entity_ctx, alias_to_idx, entity_col_indices,
                    )
                })
                .collect::<TTGenResult<Vec<_>>>()?;
            Ok(ResolvedStageFilter::Or(resolved))
        }
        StageFilter::Not(f) => {
            let resolved = resolve_stage_filter(f, reader, entity_table, entity_ctx, alias_to_idx, entity_col_indices,
            )?;
            Ok(ResolvedStageFilter::Not(Box::new(resolved)))
        }
    }
}

/// Find the correct relation for an EdgeRef, disambiguating when multiple
/// relations share the same dst_type.
///
/// Matching strategy:
/// 1. Construct the expected relation name from EdgeRef columns
///    (FK forward: `{src}_{src_col}_to_{dst}_{dst_col}`,
///    FK reverse: `...._reverse`,
///    edge table: `edge_{table}_src_to_dst` / `edge_{table}_dst_to_src`).
/// 2. Try exact name match.
/// 3. Fall back to matching on dst_type alone (requires exactly one match).
fn find_relation<'a>(
    relations: &'a [diskgraph_core::metadata::EdgeRelationMetadata],
    edge_ref: &EdgeRef,
) -> TTGenResult<(usize, &'a diskgraph_core::metadata::EdgeRelationMetadata)> {
    // Candidates matching dst_type
    let candidates: Vec<(usize, &diskgraph_core::metadata::EdgeRelationMetadata)> = relations
        .iter()
        .enumerate()
        .filter(|(_, r)| r.dst_type == edge_ref.dst_table)
        .collect();

    if candidates.is_empty() {
        return Err(TTGenError::InvalidPlan(format!(
            "edge relation from '{}' to '{}' not found",
            edge_ref.src_table, edge_ref.dst_table,
        )));
    }

    // If only one candidate, no ambiguity
    if candidates.len() == 1 {
        return Ok(candidates[0]);
    }

    // Multiple candidates — disambiguate by relation name.
    // Try: {src}_{src_col}_to_{dst}_{dst_col} (FK forward)
    let expected_fwd = format!(
        "{}_{}_to_{}_{}",
        edge_ref.src_table, edge_ref.src_col, edge_ref.dst_table, edge_ref.dst_col,
    );
    // Try: ...._reverse (FK reverse has this suffix)
    let expected_rev = format!("{}_reverse", expected_fwd);

    for &(idx, rel) in &candidates {
        if rel.name == expected_fwd || rel.name == expected_rev {
            return Ok((idx, rel));
        }
    }

    // Try: relation name contains both src_col and dst_col
    for &(idx, rel) in &candidates {
        if rel.name.contains(&edge_ref.src_col) && rel.name.contains(&edge_ref.dst_col) {
            return Ok((idx, rel));
        }
    }

    // Last resort: relation name contains src_col
    for &(idx, rel) in &candidates {
        if rel.name.contains(&edge_ref.src_col) {
            return Ok((idx, rel));
        }
    }

    Err(TTGenError::InvalidPlan(format!(
        "ambiguous: {} relations from '{}' to '{}', none match columns '{}.{}'. \
         Relation names: [{}]",
        candidates.len(),
        edge_ref.src_table,
        edge_ref.dst_table,
        edge_ref.src_col,
        edge_ref.dst_col,
        candidates.iter().map(|(_, r)| r.name.as_str()).collect::<Vec<_>>().join(", "),
    )))
}

/// Infer the Arrow DataType for the TARGET column.
fn infer_target_dtype<U: UnitSystem>(plan: &DiskGraphTTPlan<U>, stages: &[ResolvedStage<U>],
) -> DataType {
    let last_plan_op = plan.stages.iter().rev()
        .flat_map(|s| s.ops.iter().rev())
        .next();
    match last_plan_op {
        // ListDistinct + Link prediction: source column dtype (array rows).
        Some(Op::Aggregate { func: AggFunc::ListDistinct, .. })
            if matches!(plan.prediction_type, PredictionType::Link { .. }) =>
        {
            lookup_last_agg_col_dtype(stages, ingested_type_to_arrow).unwrap_or(DataType::Float64)
        }
        // ListDistinct + Node prediction (CLASSIFY): pipe-separated string.
        Some(Op::Aggregate { func: AggFunc::ListDistinct, .. }) => DataType::Utf8,
        Some(op) => infer_op_dtype(op, stages),
        None => {
            // No ops (e.g. LP with implicit ListDistinct): look up ingested type.
            lookup_last_agg_col_dtype(stages, ingested_type_to_arrow).unwrap_or(DataType::Float64)
        }
    }
}

/// Infer Arrow DataType for a specific Op.
fn infer_op_dtype<U: UnitSystem>(op: &Op<U>, stages: &[ResolvedStage<U>]) -> DataType {
    match op {
        Op::RowAggregate { reduction, .. } => {
            if reduction.operation == "count" {
                DataType::Int64
            } else {
                DataType::Float64
            }
        }
        Op::Compare { .. } | Op::LogicalOp { .. } => DataType::Boolean,
        // COUNT/COUNT_DISTINCT always produce integer counts.
        Op::Aggregate {
            func: AggFunc::Count | AggFunc::CountDistinct,
            ..
        } => DataType::Int64,
        Op::HasEdges { .. } => DataType::Boolean,
        Op::Autoregression { target_op, .. } | Op::FutureLabels { target_op, .. } => {
            // Forecasting sequences yield a List of the inner target dtype.
            let inner_dtype = infer_op_dtype(target_op, stages);
            DataType::List(Arc::new(Field::new("item", inner_dtype, true)))
        }

        // FIRST/LAST preserve the source column's dtype (e.g. FIRST of string → Utf8).
        Op::Aggregate {
            func: AggFunc::First | AggFunc::Last,
            ..
        } => lookup_last_agg_col_dtype(stages, target_type_to_arrow).unwrap_or(DataType::Float64),
        // Direct column prediction: look up the column's ingested type.
        Op::Column { .. } => {
            let last_col = stages.iter().rev()
                .flat_map(|s| s.ops.iter().rev())
                .find_map(|op| {
                    if let ResolvedOp::Column(c) = op { Some(c) } else { None }
                });
            if let Some(col) = last_col {
                if let Some(decoder) = col.table.node_data_decoder() {
                    let c = &decoder.context().columns[col.col_idx];
                    return target_type_to_arrow(&c.logical_type);
                }
            }
            DataType::Float64
        }
        _ => DataType::Float64,
    }
}

/// Look up the ingested column type from the last resolved aggregate.
fn lookup_last_agg_col_dtype<U: UnitSystem>(
    stages: &[ResolvedStage<U>],
    to_arrow: fn(&IngestedType) -> DataType,
) -> Option<DataType> {
    let last_agg = stages.iter().rev()
        .flat_map(|s| s.ops.iter().rev())
        .find_map(|op| {
            if let ResolvedOp::Aggregate(a) = op { Some(a) } else { None }
        })?;
    if last_agg.virtual_target_is_changed_at {
        return Some(DataType::Int64);
    }
    let col_idx = last_agg.target_col_idx?;
    let decoder = last_agg.dst_table.node_data_decoder()?;
    let col = &decoder.context().columns[col_idx];
    Some(to_arrow(&col.logical_type))
}

/// A decimal target is its number, as `read_column_number` reads it.
fn target_type_to_arrow(it: &IngestedType) -> DataType {
    match it {
        IngestedType::Decimal128 | IngestedType::Decimal256 => DataType::Float64,
        _ => ingested_type_to_arrow(it),
    }
}

/// Map an ingested column type to the Arrow DataType used for the ENTITY column.
/// All integer types widen to Int64 (matching our Value::Int(i64) representation).
fn ingested_type_to_arrow(it: &IngestedType) -> DataType {
    match it {
        IngestedType::Int8
        | IngestedType::Int16
        | IngestedType::Int32
        | IngestedType::Int64
        | IngestedType::UInt8
        | IngestedType::UInt16
        | IngestedType::UInt32
        | IngestedType::UInt64 => DataType::Int64,
        IngestedType::Float32 | IngestedType::Float64 => DataType::Float64,
        IngestedType::Bool => DataType::Boolean,
        // String, Bytes, Uuid, Ip, Date, Timestamp, Decimal, arrays → Utf8
        _ => DataType::Utf8,
    }
}

fn resolve_temporal_window<U: UnitSystem>(
    window: Option<&(i64, i64)>,
    window_unit: Option<&TimeUnit>,
    resolved_path: &[ResolvedEdge],
) -> TTGenResult<Option<ResolvedWindow<U>>> {
    let encoder = resolved_path.first().and_then(|edge| edge.encoder.clone());
    resolve_temporal_window_with_encoder(window, window_unit, encoder, true)
}

fn resolve_temporal_window_with_encoder<U: UnitSystem>(
    window: Option<&(i64, i64)>,
    window_unit: Option<&TimeUnit>,
    encoder: Option<SortKeyEncoder>,
    require_encoder: bool,
) -> TTGenResult<Option<ResolvedWindow<U>>> {
    let Some((lo, hi)) = window else {
        return Ok(None);
    };
    if require_encoder && encoder.is_none() {
        return Err(TTGenError::InvalidPlan(
            "cannot apply time window on edge relation without sort key timestamp".to_string(),
        ));
    }
    let unit = window_unit.unwrap_or(&TimeUnit::Seconds);
    let unbounded_lo = *lo == UNBOUNDED_LOWER_OFFSET;

    let resolved = match unit {
        TimeUnit::Months => ResolvedWindow::Calendar {
            lo_months: (!unbounded_lo).then_some(*lo as i32),
            hi_months: *hi as i32,
            encoder,
        },
        TimeUnit::Years => ResolvedWindow::Calendar {
            lo_months: (!unbounded_lo).then_some((*lo as i32) * 12),
            hi_months: (*hi as i32) * 12,
            encoder,
        },
        _ => {
            let unit_secs = time_unit_to_secs(unit);
            ResolvedWindow::Fixed {
                offset_lo: (!unbounded_lo)
                    .then(|| Dur::<U>::from_secs(lo * unit_secs)),
                offset_hi: Dur::<U>::from_secs(hi * unit_secs),
                encoder,
            }
        }
    };
    Ok(Some(resolved))
}

fn time_unit_to_secs(unit: &TimeUnit) -> i64 {
    match unit {
        TimeUnit::Seconds => 1,
        TimeUnit::Minutes => 60,
        TimeUnit::Hours => 3600,
        TimeUnit::Days => 86400,
        TimeUnit::Weeks => 604800,
        TimeUnit::Milliseconds | TimeUnit::Microseconds | TimeUnit::Nanoseconds => {
            unreachable!("Sub-second units are not supported for PQL window aggregation")
        }
        // Months and Years are handled as Calendar windows, not fixed seconds.
        TimeUnit::Months | TimeUnit::Years => {
            unreachable!("Months/Years should use ResolvedWindow::Calendar")
        }
    }
}
