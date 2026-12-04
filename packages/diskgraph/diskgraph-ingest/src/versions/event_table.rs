// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Materialize audit-log history into native DiskGraph event tables.
//!
//! For each audited base table `T`, this module:
//! 1. Validates the audit log and base table schema (fail-closed, reusing the
//!    same refusal vocabulary as the `versions` sidecar path).
//! 2. Hash-partitions the audit log and the projected `(pk, [create_time], C_mut)`
//!    columns of `T` into `P` temporary spill partitions on disk so peak memory
//!    stays bounded (`O(total_bytes / P)`).
//! 3. Processes partitions in parallel (`rayon`), seeding `v0` for every row of
//!    `T` (at `create_time` for temporal tables, or at `0` = `1970-01-01` for
//!    timeless tables, guarded against pre-1970 audit events) and emitting
//!    coalesced `forward_filled` or `sparse` event rows to typed Parquet shards.
//! 4. Returns an updated `GraphConfig` that drops `C_mut` from `T.columns`
//!    (zero base Parquet rewrite) and registers `T<suffix>` with a reverse
//!    time-sorted FK edge `T<suffix>.<pk> -> T.<pk>`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::net::{IpAddr, Ipv6Addr};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Context, Result};
use arrow_array::builder::{
    BinaryBuilder, BooleanBuilder, Date32Builder, Decimal128Builder, Decimal256Builder,
    Float32Builder, Float64Builder, Int16Builder, Int32Builder, Int64Builder, Int8Builder,
    ListBuilder, StringBuilder, TimestampMicrosecondBuilder, TimestampMillisecondBuilder,
    TimestampNanosecondBuilder, TimestampSecondBuilder, UInt16Builder, UInt32Builder,
    UInt64Builder, UInt8Builder,
};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Date64Type, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType,
};
use arrow_array::{Array, ArrayRef, RecordBatch, StringArray};
use arrow_buffer::i256;
use arrow_schema::{DataType, Field, Schema, TimeUnit as ArrowTimeUnit};
use chrono::{DateTime, SecondsFormat};
use diskgraph_core::time::{Nanoseconds, TimeUnit};
use diskgraph_rowpack::{RowAccess, RowAccessHints, RowAccessStats};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::arrow_writer::ArrowWriter;
use parquet::arrow::ProjectionMask;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tempfile::TempDir;

use super::audit::{ceil_ticks, cell_text, changed_at_nanos, is_null, text_at};
use super::gate::{check_config, table_sample};
use super::roles::config_column_roles;
use super::spec::{AuditLogSpec, HistorySpec};
use super::{reasons, RefusalGroup, RefusalSample, TableCounts, VersionsReport, VersionsStatus};
use crate::errors::VersionsGateError;
use crate::graph_config::{
    ColumnSpec, DataSource, DirectionSpec, FKeySpec, GraphConfig, IngestedType, SemanticType,
    TableSpec, TimeSpec, TimestampUnit,
};

const WRITE_BATCH_ROWS: usize = 65_536;
const SPILL_BUF_BYTES: usize = 256 * 1024;
const DEFAULT_TABLE_SUFFIX: &str = "__events";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventTableLayout {
    #[default]
    ForwardFilled,
    Sparse,
}

impl EventTableLayout {
    pub fn from_str_name(value: &str) -> Result<Self> {
        match value {
            "forward_filled" => Ok(Self::ForwardFilled),
            "sparse" => Ok(Self::Sparse),
            other => bail!(
                "unknown event table layout '{other}' (expected 'forward_filled' or 'sparse')"
            ),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EventTableOptions {
    pub layout: EventTableLayout,
    pub table_suffix: String,
    pub partitions: Option<usize>,
}

impl Default for EventTableOptions {
    fn default() -> Self {
        Self {
            layout: EventTableLayout::ForwardFilled,
            table_suffix: DEFAULT_TABLE_SUFFIX.to_string(),
            partitions: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventTableSummary {
    pub event_table: String,
    pub layout: EventTableLayout,
    pub paths: Vec<String>,
    pub mutated_columns: Vec<String>,
    pub base_rows: u64,
    pub changes: u64,
    pub event_rows: u64,
    pub versioned_nodes: u64,
    pub v0_timestamp: Option<i64>,
    pub timestamp_unit: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventTableReport {
    pub status: VersionsStatus,
    pub tables: BTreeMap<String, EventTableSummary>,
    pub refusals: BTreeMap<String, RefusalGroup>,
}

#[derive(Debug, Clone)]
pub struct MaterializedEventTables {
    pub config: GraphConfig,
    pub report: EventTableReport,
}

pub struct TempEventTables {
    pub materialized: MaterializedEventTables,
    _temp_dir: TempDir,
}

/// Like [`materialize_event_tables`], but writes materialized Parquet shards
/// into a temporary directory under `parent_dir` that is cleaned up when the
/// returned handle is dropped.
pub fn materialize_event_tables_in_temp(
    config: &GraphConfig,
    spec: &HistorySpec,
    parent_dir: &Path,
    options: &EventTableOptions,
) -> Result<TempEventTables> {
    fs::create_dir_all(parent_dir)
        .with_context(|| format!("create parent directory {}", parent_dir.display()))?;
    let temp_dir = TempDir::new_in(parent_dir).context("create temporary event_tables dir")?;
    let materialized = materialize_event_tables(config, spec, temp_dir.path(), options)?;
    Ok(TempEventTables {
        materialized,
        _temp_dir: temp_dir,
    })
}

/// Materialize audit-log histories into native event-table Parquet shards and
/// return the rewritten `GraphConfig` (with mutable columns projected out of
/// each base table and `<table_name><suffix>` registered with a reverse
/// time-sorted FK edge).
pub fn materialize_event_tables(
    config: &GraphConfig,
    spec: &HistorySpec,
    output_dir: &Path,
    options: &EventTableOptions,
) -> Result<MaterializedEventTables> {
    ensure!(
        !options.table_suffix.trim().is_empty(),
        "event table suffix cannot be empty"
    );
    ensure!(
        config.timestamp_unit.is_index_clock(),
        "{:?} is not an index clock",
        config.timestamp_unit
    );

    let mut gate_report = VersionsReport::new(String::new());
    let mut audited: Vec<(&str, &TableSpec, usize, &AuditLogSpec)> = Vec::new();
    let existing_ci: HashSet<String> = config
        .tables
        .iter()
        .map(|t| t.name.to_lowercase())
        .collect();

    for (name, history) in &spec.tables {
        match check_config(name, history, config) {
            Ok((table, pk_idx, audit)) => {
                let event_name = format!("{name}{}", options.table_suffix);
                if existing_ci.contains(&event_name.to_lowercase()) {
                    bail!(
                        "generated event table name '{event_name}' collides with an existing table in config"
                    );
                }
                if !matches!(table.source, DataSource::Parquet { .. }) {
                    bail!(
                        "event_table mode currently requires a local Parquet source for table '{name}'"
                    );
                }
                audited.push((name.as_str(), table, pk_idx, audit));
            }
            Err((reason, detail)) => gate_report.refuse(reason, table_sample(name, detail)),
        }
    }

    if gate_report.status == VersionsStatus::Refused {
        return Err(VersionsGateError(gate_report).into());
    }

    let pass3_workers = crate::effective_parallelism().clamp(2, 16);
    let num_partitions = options
        .partitions
        .unwrap_or_else(|| (pass3_workers * 4).clamp(8, 64))
        .max(1);

    // Stage spill files and output Parquet shards next to `output_dir` so
    // spill stays on the same filesystem (e.g. NVMe) and a refusal never
    // leaves a partial `output_dir`.
    let stage_parent = output_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(stage_parent)
        .with_context(|| format!("create parent directory {}", stage_parent.display()))?;
    let spill_dir = TempDir::new_in(stage_parent).context("create event-table spill dir")?;
    let out_stage = TempDir::new_in(stage_parent).context("create event-table output stage dir")?;

    let mut updated_config = config.clone();
    let mut summaries: BTreeMap<String, EventTableSummary> = BTreeMap::new();
    let mut staged_tables: Vec<(String, PathBuf, PathBuf)> = Vec::new();

    for (name, table, pk_idx, audit) in audited {
        let event_table_name = format!("{name}{}", options.table_suffix);
        let table_spill = spill_dir.path().join(name);
        let table_stage_out = out_stage.path().join(&event_table_name);
        let table_final_out = output_dir.join(&event_table_name);
        fs::create_dir_all(&table_spill)?;
        fs::create_dir_all(&table_stage_out)?;

        let outcome = materialize_one_table(
            config,
            table,
            pk_idx,
            audit,
            &event_table_name,
            &table_spill,
            &table_stage_out,
            &table_final_out,
            num_partitions,
            options.layout,
            &mut gate_report,
        )?;

        if let Some(outcome) = outcome {
            gate_report.tables.insert(
                name.to_string(),
                TableCounts {
                    changes: outcome.summary.changes,
                    nodes: outcome.summary.versioned_nodes,
                },
            );
            // Update GraphConfig: drop mutated columns from base table, add event table.
            if let Some(base_mut) = updated_config.tables.iter_mut().find(|t| t.name == name) {
                let mut_set: HashSet<&str> = outcome
                    .summary
                    .mutated_columns
                    .iter()
                    .map(String::as_str)
                    .collect();
                base_mut
                    .columns
                    .retain(|col| !mut_set.contains(col.name.as_str()));
            }
            updated_config.tables.push(outcome.event_table_spec);
            summaries.insert(name.to_string(), outcome.summary);
            staged_tables.push((event_table_name, table_stage_out, table_final_out));
        }
    }

    if gate_report.status == VersionsStatus::Refused {
        return Err(VersionsGateError(gate_report).into());
    }

    // Commit staged Parquet directories into `output_dir`.
    fs::create_dir_all(output_dir)
        .with_context(|| format!("create event tables output dir {}", output_dir.display()))?;
    for (_event_name, staged, final_dir) in staged_tables {
        if final_dir.exists() {
            fs::remove_dir_all(&final_dir)
                .with_context(|| format!("replace existing {}", final_dir.display()))?;
        }
        fs::rename(&staged, &final_dir).with_context(|| {
            format!(
                "commit event table {} -> {}",
                staged.display(),
                final_dir.display()
            )
        })?;
    }

    updated_config
        .validate()
        .context("validate rewritten GraphConfig for event_table mode")?;

    Ok(MaterializedEventTables {
        config: updated_config,
        report: EventTableReport {
            status: VersionsStatus::Ok,
            tables: summaries,
            refusals: BTreeMap::new(),
        },
    })
}

struct TableMaterialization {
    summary: EventTableSummary,
    event_table_spec: TableSpec,
}

#[allow(clippy::too_many_arguments)]
fn materialize_one_table(
    config: &GraphConfig,
    table: &TableSpec,
    pk_idx: usize,
    audit: &AuditLogSpec,
    event_table_name: &str,
    spill_dir: &Path,
    stage_out_dir: &Path,
    final_out_dir: &Path,
    num_partitions: usize,
    layout: EventTableLayout,
    report: &mut VersionsReport,
) -> Result<Option<TableMaterialization>> {
    let roles = config_column_roles(config, table)?;
    let clock = config.timestamp_unit;
    let pk_spec = &table.columns[pk_idx];
    let table_hints = crate::build_row_access_hints(table);

    // -----------------------------------------------------------------------
    // Pass 1: Scan audit log, discover mutated columns & timestamp unit,
    // validate column roles/keys/timestamps, and hash-partition to disk.
    // -----------------------------------------------------------------------
    let audit_spill_paths: Vec<PathBuf> = (0..num_partitions)
        .map(|p| spill_dir.join(format!("audit-{p:05}.bin")))
        .collect();
    let mut audit_writers: Vec<BufWriter<File>> = audit_spill_paths
        .iter()
        .map(|p| Ok(BufWriter::with_capacity(SPILL_BUF_BYTES, File::create(p)?)))
        .collect::<Result<_>>()?;

    let mut mutated_col_indices: BTreeSet<usize> = BTreeSet::new();
    let mut detected_time_unit: Option<TimestampUnit> = None;
    let mut min_audit_ts_ns: Option<i128> = None;
    let mut total_audit_changes: u64 = 0;
    let mut row_order: u64 = 0;

    let mut audit_hints = vec![RowAccessHints::default(); 5];
    audit_hints[0] = table_hints[pk_idx].clone();
    let mut audit_access =
        RowAccess::new(audit_hints, RowAccessStats::new(None)).with_clock(TimeUnit::Nanoseconds);
    let mut key_buf = Vec::new();

    let role_names = [
        audit.key.as_str(),
        audit.changed_at.as_str(),
        audit.column.as_str(),
        audit.old_value.as_str(),
        audit.new_value.as_str(),
    ];

    for path in &audit.paths {
        let file = File::open(path).with_context(|| format!("open audit log {path}"))?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .with_context(|| format!("read audit log {path}"))?;
        let arrow_schema = builder.schema().clone();
        let parquet_schema = builder.parquet_schema();

        let mut root_indices: Vec<usize> = Vec::with_capacity(role_names.len());
        for name in role_names {
            let field_idx = arrow_schema
                .index_of(name)
                .map_err(|_| anyhow!("audit log {path} has no column {name}"))?;
            root_indices.push(field_idx);
        }
        if let Some(u) = detect_timestamp_unit(arrow_schema.field(root_indices[1]).data_type()) {
            detected_time_unit = Some(match detected_time_unit {
                None => u,
                Some(prev) => finer_timestamp_unit(prev, u),
            });
        }
        root_indices.sort_unstable();
        root_indices.dedup();
        let mask = ProjectionMask::roots(parquet_schema, root_indices);
        let batches = builder.with_projection(mask).build()?;

        for batch in batches {
            let batch = batch.with_context(|| format!("read audit log {path}"))?;
            let arrays: Vec<ArrayRef> = role_names
                .iter()
                .map(|name| {
                    batch
                        .column_by_name(name)
                        .cloned()
                        .ok_or_else(|| anyhow!("audit log {path} has no column {name}"))
                })
                .collect::<Result<_>>()?;

            audit_access.set_cols(&arrays);
            for row in 0..batch.num_rows() {
                audit_access.set_row(row);
                let column = text_at(audit_access.array(2)?, row)
                    .with_context(|| format!("audit log {path} column {}", audit.column))?;
                let old_value = text_at(audit_access.array(3)?, row)
                    .with_context(|| format!("audit log {path} column {}", audit.old_value))?;
                let new_value = text_at(audit_access.array(4)?, row)
                    .with_context(|| format!("audit log {path} column {}", audit.new_value))?;

                let key_text = cell_text(audit_access.array(0)?, row);
                let changed_at_text = || cell_text(&arrays[1], row);

                // Validate PK
                if is_null(audit_access.array(0)?, row) {
                    report.refuse(
                        reasons::NEW_ROW,
                        RefusalSample {
                            table: table.name.clone(),
                            column,
                            key: key_text,
                            changed_at: changed_at_text(),
                            detail: "the key is null".into(),
                        },
                    );
                    row_order += 1;
                    continue;
                }
                let parsed_key = crate::key_from_access_into_buf(
                    &mut audit_access,
                    0,
                    pk_spec,
                    &pk_spec.ingested_dtype,
                    &mut key_buf,
                )
                .ok()
                .and_then(|()| {
                    crate::read_key_from_buf_for_type(
                        &mut key_buf.as_slice(),
                        &pk_spec.ingested_dtype,
                    )
                    .ok()
                });
                if parsed_key.is_none() {
                    report.refuse(
                        reasons::UNPARSABLE,
                        RefusalSample {
                            table: table.name.clone(),
                            column,
                            key: key_text,
                            changed_at: changed_at_text(),
                            detail: format!(
                                "the key does not parse as {:?}",
                                pk_spec.ingested_dtype
                            ),
                        },
                    );
                    row_order += 1;
                    continue;
                }

                // Validate column
                let Some(col_name) = column.as_deref() else {
                    report.refuse(
                        reasons::NEW_COLUMN,
                        RefusalSample {
                            table: table.name.clone(),
                            column,
                            key: key_text,
                            changed_at: changed_at_text(),
                            detail: "the column name is null".into(),
                        },
                    );
                    row_order += 1;
                    continue;
                };
                if let Some(&(reason, role)) = roles.get(col_name) {
                    let detail = format!("{col_name} is {role} of table {}", table.name);
                    report.refuse(
                        reason,
                        RefusalSample {
                            table: table.name.clone(),
                            column,
                            key: key_text,
                            changed_at: changed_at_text(),
                            detail,
                        },
                    );
                    row_order += 1;
                    continue;
                }
                let Some(col_idx) = table.columns.iter().position(|c| c.name == col_name) else {
                    let detail = format!("{} has no column {col_name}", table.name);
                    report.refuse(
                        reasons::NEW_COLUMN,
                        RefusalSample {
                            table: table.name.clone(),
                            column,
                            key: key_text,
                            changed_at: changed_at_text(),
                            detail,
                        },
                    );
                    row_order += 1;
                    continue;
                };

                // Validate changed_at
                let Some(raw_ns) = changed_at_nanos(&audit_access, row) else {
                    report.refuse(
                        reasons::UNPARSABLE,
                        RefusalSample {
                            table: table.name.clone(),
                            column,
                            key: key_text,
                            changed_at: changed_at_text(),
                            detail: "changed_at is null or does not parse as a time".into(),
                        },
                    );
                    row_order += 1;
                    continue;
                };
                let Some(tick) = ceil_ticks(raw_ns, clock) else {
                    report.refuse(
                        reasons::UNPARSABLE,
                        RefusalSample {
                            table: table.name.clone(),
                            column,
                            key: key_text,
                            changed_at: changed_at_text(),
                            detail: "changed_at is outside the index clock".into(),
                        },
                    );
                    row_order += 1;
                    continue;
                };

                mutated_col_indices.insert(col_idx);
                min_audit_ts_ns = Some(match min_audit_ts_ns {
                    None => raw_ns,
                    Some(prev) => prev.min(raw_ns),
                });

                let part = (gxhash::gxhash64(&key_buf, 0) as usize) % num_partitions;
                write_audit_record_fields(
                    &mut audit_writers[part],
                    &key_buf,
                    key_text.as_deref(),
                    col_idx as u32,
                    raw_ns,
                    tick,
                    row_order,
                    old_value.as_deref(),
                    new_value.as_deref(),
                )?;
                total_audit_changes += 1;
                row_order += 1;
            }
        }
    }

    for w in &mut audit_writers {
        w.flush()?;
    }
    drop(audit_writers);

    if report.status == VersionsStatus::Refused {
        return Ok(None);
    }

    let event_time_unit = detected_time_unit.unwrap_or_else(|| clock_to_timestamp_unit(clock));
    let mut_col_indices: Vec<usize> = mutated_col_indices.into_iter().collect();
    if mut_col_indices.is_empty() {
        // Empty audit log: no columns mutated, nothing to move.
        return Ok(None);
    }

    // Choose event_time column name without colliding with PK or mutated columns.
    let event_time_col = choose_event_time_column(table, pk_idx, &mut_col_indices, &audit.changed_at)?;

    // Compute timeless v0 timestamp in `event_time_unit`:
    // Default to 0 (1970-01-01T00:00:00Z). Only if audit data contains pre-1970
    // timestamps (<= 0), step back to `min_audit_ts - 1` clamped above NaT floor.
    let timeless_v0_ts = compute_timeless_v0_timestamp(event_time_unit, min_audit_ts_ns)?;

    // -----------------------------------------------------------------------
    // Pass 2: Stream ONLY projected (pk, [create_time], mut_cols...) from
    // base table Parquet files and hash-partition to disk.
    // -----------------------------------------------------------------------
    let create_idx = table
        .create_time
        .as_ref()
        .and_then(|time| table.columns.iter().position(|c| &c.name == time));

    let base_spill_paths: Vec<PathBuf> = (0..num_partitions)
        .map(|p| spill_dir.join(format!("base-{p:05}.bin")))
        .collect();
    let mut base_writers: Vec<BufWriter<File>> = base_spill_paths
        .iter()
        .map(|p| Ok(BufWriter::with_capacity(SPILL_BUF_BYTES, File::create(p)?)))
        .collect::<Result<_>>()?;

    // Projection order: [0] = pk, [1..1+M] = mut_cols, [optional last] = create_time
    let mut proj_table_indices: Vec<usize> = Vec::with_capacity(1 + mut_col_indices.len() + 1);
    proj_table_indices.push(pk_idx);
    proj_table_indices.extend_from_slice(&mut_col_indices);
    let create_proj_pos = create_idx.map(|ci| {
        let pos = proj_table_indices.len();
        proj_table_indices.push(ci);
        pos
    });

    let proj_specs: Vec<&ColumnSpec> = proj_table_indices
        .iter()
        .map(|&idx| &table.columns[idx])
        .collect();
    let proj_hints: Vec<RowAccessHints> = proj_table_indices
        .iter()
        .map(|&idx| table_hints[idx].clone())
        .collect();
    let mut base_access =
        RowAccess::new(proj_hints, RowAccessStats::new(None)).with_clock(TimeUnit::Nanoseconds);

    let mut decimal_meta: Vec<Option<(u8, i8)>> = vec![None; mut_col_indices.len()];
    let mut base_rows_total: u64 = 0;
    let mut values: Vec<CellValue> = Vec::with_capacity(mut_col_indices.len());

    let base_paths = table.get_paths();
    for path in base_paths {
        let file = File::open(path)
            .with_context(|| format!("open base table {} parquet {path}", table.name))?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .with_context(|| format!("read base table {} parquet {path}", table.name))?;
        let arrow_schema = builder.schema().clone();
        let parquet_schema = builder.parquet_schema();

        let mut root_indices: Vec<usize> = Vec::with_capacity(proj_specs.len());
        let mut proj_source_names: Vec<&str> = Vec::with_capacity(proj_specs.len());
        for col in &proj_specs {
            let src_name = col.source_name.as_deref().unwrap_or(&col.name);
            let field_idx = arrow_schema.index_of(src_name).with_context(|| {
                format!(
                    "base table {} parquet {path} missing column '{src_name}'",
                    table.name
                )
            })?;
            root_indices.push(field_idx);
            proj_source_names.push(src_name);
        }

        // Capture decimal precision/scale from base Arrow schema if not explicit in ColumnSpec.
        for (m_pos, &col_idx) in mut_col_indices.iter().enumerate() {
            if decimal_meta[m_pos].is_none() {
                let col_spec = &table.columns[col_idx];
                let field = arrow_schema.field(root_indices[1 + m_pos]);
                decimal_meta[m_pos] = match field.data_type() {
                    DataType::Decimal128(p, s) | DataType::Decimal256(p, s) => Some((*p, *s)),
                    _ => col_spec
                        .precision
                        .map(|p| (p as u8, col_spec.scale.unwrap_or(0) as i8)),
                };
            }
        }

        let mask = ProjectionMask::roots(parquet_schema, root_indices);
        let reader = builder.with_projection(mask).build()?;

        for batch in reader {
            let batch = batch.with_context(|| format!("read batch from {path}"))?;
            let arrays: Vec<ArrayRef> = proj_source_names
                .iter()
                .map(|src_name| {
                    batch
                        .column_by_name(src_name)
                        .cloned()
                        .ok_or_else(|| anyhow!("projected column '{src_name}' missing in {path}"))
                })
                .collect::<Result<_>>()?;
            base_access.set_cols(&arrays);

            for row in 0..batch.num_rows() {
                base_access.set_row(row);
                if is_null(base_access.array(0)?, row) {
                    report.refuse(
                        reasons::UNPARSABLE,
                        RefusalSample {
                            table: table.name.clone(),
                            column: Some(pk_spec.name.clone()),
                            key: None,
                            changed_at: None,
                            detail: "base row has null primary key".into(),
                        },
                    );
                    continue;
                }
                crate::key_from_access_into_buf(
                    &mut base_access,
                    0,
                    pk_spec,
                    &pk_spec.ingested_dtype,
                    &mut key_buf,
                )
                .with_context(|| {
                    format!(
                        "extract primary key '{}' from base table {}",
                        pk_spec.name, table.name
                    )
                })?;

                let pk_val = read_cell_value(&mut base_access, 0, pk_spec, None)?;
                values.clear();
                for (m_pos, &col_idx) in mut_col_indices.iter().enumerate() {
                    let col_spec = &table.columns[col_idx];
                    let val = read_cell_value(
                        &mut base_access,
                        1 + m_pos,
                        col_spec,
                        decimal_meta[m_pos],
                    )?;
                    values.push(val);
                }

                let create_time_ns = if let Some(c_pos) = create_proj_pos {
                    read_timestamp_ns(&base_access, c_pos, row)
                } else {
                    None
                };

                let part = (gxhash::gxhash64(&key_buf, 0) as usize) % num_partitions;
                write_base_row_fields(
                    &mut base_writers[part],
                    &key_buf,
                    &pk_val,
                    create_time_ns,
                    &values,
                )?;
                base_rows_total += 1;
            }
        }
    }

    for w in &mut base_writers {
        w.flush()?;
    }
    drop(base_writers);

    if report.status == VersionsStatus::Refused {
        return Ok(None);
    }

    // Build output Arrow schema for `<table>__events`.
    let output_schema = Arc::new(build_event_schema(
        pk_spec,
        &event_time_col,
        event_time_unit,
        table,
        &mut_col_indices,
        &decimal_meta,
    )?);

    // Map base `col_idx` -> position in `mut_col_indices`.
    let mut col_idx_to_mut_pos: HashMap<usize, usize> = HashMap::new();
    for (pos, &col_idx) in mut_col_indices.iter().enumerate() {
        col_idx_to_mut_pos.insert(col_idx, pos);
    }
    let mut_specs: Vec<ColumnSpec> = mut_col_indices
        .iter()
        .map(|&idx| table.columns[idx].clone())
        .collect();
    let mut mut_hints: Vec<RowAccessHints> = mut_col_indices
        .iter()
        .map(|&idx| table_hints[idx].clone())
        .collect();
    // Propagate Arrow-inferred decimal scale so audit string parsing matches native Parquet decimals
    // even when `ColumnSpec.scale` was omitted in `GraphConfig`.
    for (m_pos, hint) in mut_hints.iter_mut().enumerate() {
        if hint.decimal_scale.is_none() {
            if let Some((_, scale)) = decimal_meta[m_pos] {
                hint.decimal_scale = Some(i32::from(scale));
            }
        }
    }

    // -----------------------------------------------------------------------
    // Pass 3: Bounded-concurrency parallel per-partition fold + Parquet write.
    // Running in waves of `pass3_workers` caps resident memory to
    // `pass3_workers / num_partitions` of the table while keeping cores busy.
    // -----------------------------------------------------------------------
    let pass3_workers = crate::effective_parallelism().clamp(2, 16);
    let mut part_results: Vec<Result<PartitionResult>> = Vec::with_capacity(num_partitions);
    for wave_start in (0..num_partitions).step_by(pass3_workers) {
        let wave_end = (wave_start + pass3_workers).min(num_partitions);
        let wave: Vec<Result<PartitionResult>> = (wave_start..wave_end)
            .into_par_iter()
            .map(|p| {
                let res = process_partition(
                    p,
                    &table.name,
                    &base_spill_paths[p],
                    &audit_spill_paths[p],
                    stage_out_dir,
                    final_out_dir,
                    &output_schema,
                    pk_spec,
                    &mut_specs,
                    &mut_hints,
                    &decimal_meta,
                    &col_idx_to_mut_pos,
                    clock,
                    event_time_unit,
                    timeless_v0_ts,
                    layout,
                );
                let _ = fs::remove_file(&base_spill_paths[p]);
                let _ = fs::remove_file(&audit_spill_paths[p]);
                res
            })
            .collect();
        part_results.extend(wave);
    }

    let mut indexed_paths: Vec<(usize, String)> = Vec::new();
    let mut total_event_rows: u64 = 0;
    let mut total_versioned_nodes: u64 = 0;

    for res in part_results {
        let part = res?;
        merge_refusals(report, part.refusals);
        if let Some(path) = part.final_path {
            indexed_paths.push((part.part_idx, path));
        }
        total_event_rows += part.event_rows;
        total_versioned_nodes += part.versioned_nodes;
    }

    if report.status == VersionsStatus::Refused {
        return Ok(None);
    }

    indexed_paths.sort_unstable_by_key(|(idx, _)| *idx);
    let mut final_paths: Vec<String> = indexed_paths.into_iter().map(|(_, p)| p).collect();

    // If base table had 0 rows (all partitions empty), still emit one valid
    // empty schema-bearing Parquet shard so DiskGraph ingest can read schema.
    if final_paths.is_empty() {
        let part_name = "part-00000.parquet";
        let stage_path = stage_out_dir.join(part_name);
        let final_path = final_out_dir.join(part_name);
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        let writer = ArrowWriter::try_new(
            File::create(&stage_path)?,
            output_schema.clone(),
            Some(props),
        )?;
        writer.close()?;
        final_paths.push(final_path.to_string_lossy().into_owned());
    }

    // Build `TableSpec` for `<table>__events`.
    let mut event_columns: Vec<ColumnSpec> = Vec::with_capacity(2 + mut_specs.len());
    let mut fk_col = pk_spec.clone();
    fk_col.source_name = None;
    fk_col.source_dtype = None;
    if matches!(fk_col.ingested_dtype, IngestedType::Timestamp) {
        fk_col.timestamp_format = None;
        fk_col.timestamp_unit = Some(TimestampUnit::Nanos);
    } else if matches!(fk_col.ingested_dtype, IngestedType::Date) {
        fk_col.timestamp_format = None;
        fk_col.timestamp_unit = None;
    }
    fk_col.semantic_type = Some(SemanticType::Id);
    event_columns.push(fk_col);

    event_columns.push(ColumnSpec {
        source_name: None,
        name: event_time_col.clone(),
        source_dtype: None,
        ingested_dtype: IngestedType::Timestamp,
        fixed_len: None,
        timestamp_format: None,
        timestamp_unit: Some(event_time_unit),
        precision: None,
        scale: None,
        semantic_type: Some(SemanticType::Timestamp),
        multicategorical_delimiter: None,
    });

    for (m_pos, mut col) in mut_specs.into_iter().enumerate() {
        col.source_name = None;
        col.source_dtype = None;
        if matches!(col.ingested_dtype, IngestedType::Timestamp) {
            col.timestamp_format = None;
            col.timestamp_unit = Some(TimestampUnit::Nanos);
        } else if matches!(col.ingested_dtype, IngestedType::Date) {
            col.timestamp_format = None;
            col.timestamp_unit = None;
        }
        if let Some((p, s)) = decimal_meta[m_pos] {
            if col.precision.is_none() {
                col.precision = Some(u32::from(p));
            }
            if col.scale.is_none() {
                col.scale = Some(i32::from(s));
            }
        }
        event_columns.push(col);
    }

    let forward_spec = table.create_time.as_ref().map(|base_time| {
        let base_unit = table
            .columns
            .iter()
            .find(|c| &c.name == base_time)
            .and_then(|c| c.timestamp_unit)
            .unwrap_or_else(|| clock_to_timestamp_unit(clock));
        DirectionSpec {
            time: Some(TimeSpec {
                table: table.name.clone(),
                column: base_time.clone(),
                bitwidth: None,
                anchor_time: None,
                unit: base_unit.token().to_string(),
            }),
            weight: None,
        }
    });

    let reverse_spec = Some(DirectionSpec {
        time: Some(TimeSpec {
            table: event_table_name.to_string(),
            column: event_time_col.clone(),
            bitwidth: None,
            anchor_time: None,
            unit: event_time_unit.token().to_string(),
        }),
        weight: None,
    });

    let event_table_spec = TableSpec {
        name: event_table_name.to_string(),
        columns: event_columns,
        primary_key: None,
        create_time: Some(event_time_col),
        end_time: None,
        weight: None,
        edge_table: None,
        rowpack: None,
        source: DataSource::Parquet {
            paths: final_paths.clone(),
        },
        source_size: None,
        fkeys: vec![FKeySpec {
            src_column: pk_spec.name.clone(),
            dst_table: table.name.clone(),
            forward: forward_spec,
            reverse: reverse_spec,
            bidirectional: true,
        }],
        data_version: table.data_version.clone(),
        kumo_connector_id: None,
        kumo_source_table_name: None,
        group_by_timestamp: false,
    };

    let mutated_columns = mut_col_indices
        .iter()
        .map(|&idx| table.columns[idx].name.clone())
        .collect();

    Ok(Some(TableMaterialization {
        summary: EventTableSummary {
            event_table: event_table_name.to_string(),
            layout,
            paths: final_paths,
            mutated_columns,
            base_rows: base_rows_total,
            changes: total_audit_changes,
            event_rows: total_event_rows,
            versioned_nodes: total_versioned_nodes,
            v0_timestamp: if create_idx.is_none() {
                Some(timeless_v0_ts)
            } else {
                None
            },
            timestamp_unit: event_time_unit.token().to_string(),
        },
        event_table_spec,
    }))
}

fn merge_refusals(report: &mut VersionsReport, part_refusals: BTreeMap<String, RefusalGroup>) {
    for (reason, group) in part_refusals {
        report.status = VersionsStatus::Refused;
        let entry = report.refusals.entry(reason).or_default();
        entry.count += group.count;
        for sample in group.samples {
            if entry.samples.len() < 5 {
                entry.samples.push(sample);
            }
        }
    }
}

struct PartitionResult {
    part_idx: usize,
    final_path: Option<String>,
    event_rows: u64,
    versioned_nodes: u64,
    refusals: BTreeMap<String, RefusalGroup>,
}

fn record_refusal(
    refusals: &mut BTreeMap<String, RefusalGroup>,
    reason: &str,
    sample: RefusalSample,
) {
    let group = refusals.entry(reason.to_string()).or_default();
    group.count += 1;
    if group.samples.len() < 5 {
        group.samples.push(sample);
    }
}

#[allow(clippy::too_many_arguments)]
fn process_partition(
    part_idx: usize,
    table_name: &str,
    base_spill_path: &Path,
    audit_spill_path: &Path,
    stage_out_dir: &Path,
    final_out_dir: &Path,
    output_schema: &Arc<Schema>,
    pk_spec: &ColumnSpec,
    mut_specs: &[ColumnSpec],
    mut_hints: &[RowAccessHints],
    decimal_meta: &[Option<(u8, i8)>],
    col_idx_to_mut_pos: &HashMap<usize, usize>,
    clock: TimeUnit,
    event_time_unit: TimestampUnit,
    timeless_v0_ts: i64,
    layout: EventTableLayout,
) -> Result<PartitionResult> {
    let mut refusals: BTreeMap<String, RefusalGroup> = BTreeMap::new();

    // 1. Load partition's base rows into a flat Vec + PK lookup map (single pk_bytes copy).
    let mut base_rows: Vec<BaseRowData> = Vec::new();
    let mut pk_to_base: HashMap<Vec<u8>, usize> = HashMap::new();
    {
        let mut reader = BufReader::with_capacity(SPILL_BUF_BYTES, File::open(base_spill_path)?);
        while let Some((pk_bytes, row)) = read_base_row(&mut reader)? {
            if pk_to_base.contains_key(&pk_bytes) {
                record_refusal(
                    &mut refusals,
                    reasons::DUPLICATE_PKS,
                    RefusalSample {
                        table: table_name.to_string(),
                        column: Some(pk_spec.name.clone()),
                        key: Some(row.pk_val.display_short()),
                        changed_at: None,
                        detail: "duplicate primary key in base table".into(),
                    },
                );
                continue;
            }
            let base_idx = base_rows.len();
            pk_to_base.insert(pk_bytes, base_idx);
            base_rows.push(row);
        }
    }

    // 2. Load and sort partition's audit events by (pk_bytes, tick, raw_ns, row_order).
    let mut audit_records: Vec<AuditRecord> = Vec::new();
    {
        let mut reader = BufReader::with_capacity(SPILL_BUF_BYTES, File::open(audit_spill_path)?);
        while let Some(rec) = read_audit_record(&mut reader)? {
            audit_records.push(rec);
        }
    }
    audit_records.sort_unstable_by(|a, b| {
        (&a.pk_bytes, a.tick, a.raw_changed_at_ns, a.row_order).cmp(&(
            &b.pk_bytes,
            b.tick,
            b.raw_changed_at_ns,
            b.row_order,
        ))
    });

    // 3. Map contiguous sorted PK runs onto base rows and validate gate invariants
    //    (NEW_ROW, NOT_AFTER_CREATE_TIME, DUPLICATE_CELL_TIME) before folding.
    let mut change_ranges: Vec<Range<usize>> = vec![0..0; base_rows.len()];
    let mut seen_cell_time: HashSet<(u32, i128)> = HashSet::new();
    let mut run_start = 0usize;
    while run_start < audit_records.len() {
        let pk_slice = audit_records[run_start].pk_bytes.as_slice();
        let mut run_end = run_start + 1;
        while run_end < audit_records.len()
            && audit_records[run_end].pk_bytes.as_slice() == pk_slice
        {
            run_end += 1;
        }

        let Some(&base_idx) = pk_to_base.get(pk_slice) else {
            for rec in &audit_records[run_start..run_end] {
                let col_name = col_idx_to_mut_pos
                    .get(&(rec.col_idx as usize))
                    .map(|&pos| mut_specs[pos].name.clone());
                record_refusal(
                    &mut refusals,
                    reasons::NEW_ROW,
                    RefusalSample {
                        table: table_name.to_string(),
                        column: col_name,
                        key: rec.key_text.clone(),
                        changed_at: Some(format_ns(rec.raw_changed_at_ns)),
                        detail: "no base row has this key".into(),
                    },
                );
            }
            run_start = run_end;
            continue;
        };

        change_ranges[base_idx] = run_start..run_end;
        let base = &base_rows[base_idx];
        let create_tick = base
            .create_time_ns
            .and_then(|ns| floor_ticks(ns, clock));
        seen_cell_time.clear();
        for rec in &audit_records[run_start..run_end] {
            let mut_pos = col_idx_to_mut_pos[&(rec.col_idx as usize)];
            let col_spec = &mut_specs[mut_pos];

            if let Some(create_ns) = base.create_time_ns {
                let tick_bad = create_tick.is_some_and(|ct| rec.tick <= ct);
                if tick_bad || rec.raw_changed_at_ns <= create_ns {
                    let detail = if tick_bad {
                        format!(
                            "change tick {} is not after create tick {}",
                            rec.tick,
                            create_tick.unwrap()
                        )
                    } else {
                        "change timestamp is not after create_time".into()
                    };
                    record_refusal(
                        &mut refusals,
                        reasons::NOT_AFTER_CREATE_TIME,
                        RefusalSample {
                            table: table_name.to_string(),
                            column: Some(col_spec.name.clone()),
                            key: rec.key_text.clone(),
                            changed_at: Some(format_ns(rec.raw_changed_at_ns)),
                            detail,
                        },
                    );
                    continue;
                }
            }

            if !seen_cell_time.insert((rec.col_idx, rec.raw_changed_at_ns)) {
                record_refusal(
                    &mut refusals,
                    reasons::DUPLICATE_CELL_TIME,
                    RefusalSample {
                        table: table_name.to_string(),
                        column: Some(col_spec.name.clone()),
                        key: rec.key_text.clone(),
                        changed_at: Some(format_ns(rec.raw_changed_at_ns)),
                        detail: "another change of this cell has the same changed_at".into(),
                    },
                );
            }
        }
        run_start = run_end;
    }

    drop(pk_to_base);
    drop(seen_cell_time);

    if !refusals.is_empty() || base_rows.is_empty() {
        return Ok(PartitionResult {
            part_idx,
            final_path: None,
            event_rows: 0,
            versioned_nodes: 0,
            refusals,
        });
    }

    // 4. Fold per entity and stream batches to this partition's Parquet shard.
    let part_name = format!("part-{part_idx:05}.parquet");
    let stage_path = stage_out_dir.join(&part_name);
    let final_path = final_out_dir.join(&part_name);
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(&stage_path)?,
        output_schema.clone(),
        Some(props),
    )?;

    let mut batch_builder = EventBatchBuilder::new(
        pk_spec,
        event_time_unit,
        mut_specs,
        decimal_meta,
        output_schema.clone(),
    )?;
    let mut parse_accesses: Vec<RowAccess<'static>> = mut_hints
        .iter()
        .map(|hint| {
            RowAccess::new(vec![hint.clone()], RowAccessStats::new(None))
                .with_clock(TimeUnit::Nanoseconds)
        })
        .collect();

    let unit_nanos = timestamp_unit_nanos(event_time_unit);
    let mut event_rows: u64 = 0;
    let mut versioned_nodes: u64 = 0;
    let mut changed_in_tick: Vec<bool> = vec![false; mut_specs.len()];
    let mut sparse_row: Vec<CellValue> = vec![CellValue::Null; mut_specs.len()];

    for (base_idx, base) in base_rows.iter().enumerate() {
        let v0_ts = match base.create_time_ns {
            Some(ns) => i64::try_from(ns.div_euclid(unit_nanos))
                .context("base row create_time overflows event timestamp unit")?,
            None => timeless_v0_ts,
        };

        // Always emit v0 row (all mutable columns populated).
        if refusals.is_empty() {
            batch_builder.push_row(&base.pk_val, v0_ts, &base.values)?;
            event_rows += 1;
            if batch_builder.len() >= WRITE_BATCH_ROWS {
                let batch = batch_builder.finish_batch()?;
                writer.write(&batch)?;
            }
        }

        let range = change_ranges[base_idx].clone();
        if range.is_empty() {
            continue;
        }
        versioned_nodes += 1;

        let changes = &audit_records[range];
        let mut current = base.values.clone();
        changed_in_tick.fill(false);

        for (pos, rec) in changes.iter().enumerate() {
            let mut_pos = col_idx_to_mut_pos[&(rec.col_idx as usize)];
            let col_spec = &mut_specs[mut_pos];

            // Verify `old_value` matches `current[mut_pos]`.
            match parse_audit_string(
                rec.old_value.as_deref(),
                col_spec,
                decimal_meta[mut_pos],
                &mut parse_accesses[mut_pos],
            ) {
                Err(detail) => {
                    record_refusal(
                        &mut refusals,
                        reasons::UNPARSABLE,
                        RefusalSample {
                            table: table_name.to_string(),
                            column: Some(col_spec.name.clone()),
                            key: rec.key_text.clone(),
                            changed_at: Some(format_ns(rec.raw_changed_at_ns)),
                            detail: format!("old_value: {detail}"),
                        },
                    );
                }
                Ok(parsed_old) => {
                    if !cell_values_equal(&parsed_old, &current[mut_pos]) {
                        let expected = crate::truncate_sample(&current[mut_pos].display_short());
                        record_refusal(
                            &mut refusals,
                            reasons::OLD_VALUE_MISMATCH,
                            RefusalSample {
                                table: table_name.to_string(),
                                column: Some(col_spec.name.clone()),
                                key: rec.key_text.clone(),
                                changed_at: Some(format_ns(rec.raw_changed_at_ns)),
                                detail: format!(
                                    "old_value differs from the value before the change, {expected}"
                                ),
                            },
                        );
                    }
                }
            }

            // Parse `new_value` and advance state.
            match parse_audit_string(
                rec.new_value.as_deref(),
                col_spec,
                decimal_meta[mut_pos],
                &mut parse_accesses[mut_pos],
            ) {
                Err(detail) => {
                    record_refusal(
                        &mut refusals,
                        reasons::UNPARSABLE,
                        RefusalSample {
                            table: table_name.to_string(),
                            column: Some(col_spec.name.clone()),
                            key: rec.key_text.clone(),
                            changed_at: Some(format_ns(rec.raw_changed_at_ns)),
                            detail: format!("new_value: {detail}"),
                        },
                    );
                    break;
                }
                Ok(parsed_new) => {
                    current[mut_pos] = parsed_new;
                    changed_in_tick[mut_pos] = true;
                }
            }

            // Coalesce edits sharing the same index clock tick into one event row.
            let next_same_tick = changes
                .get(pos + 1)
                .is_some_and(|next| next.tick == rec.tick);
            if !next_same_tick {
                if refusals.is_empty() {
                    let event_ts = i64::try_from(rec.raw_changed_at_ns.div_euclid(unit_nanos))
                        .context("audit changed_at overflows event timestamp unit")?;
                    match layout {
                        EventTableLayout::ForwardFilled => {
                            batch_builder.push_row(&base.pk_val, event_ts, &current)?;
                        }
                        EventTableLayout::Sparse => {
                            for i in 0..mut_specs.len() {
                                sparse_row[i] = if changed_in_tick[i] {
                                    current[i].clone()
                                } else {
                                    CellValue::Null
                                };
                            }
                            batch_builder.push_row(&base.pk_val, event_ts, &sparse_row)?;
                        }
                    }
                    event_rows += 1;
                    if batch_builder.len() >= WRITE_BATCH_ROWS {
                        let batch = batch_builder.finish_batch()?;
                        writer.write(&batch)?;
                    }
                }
                changed_in_tick.fill(false);
            }
        }
    }

    if !refusals.is_empty() {
        drop(writer);
        let _ = fs::remove_file(&stage_path);
        return Ok(PartitionResult {
            part_idx,
            final_path: None,
            event_rows: 0,
            versioned_nodes: 0,
            refusals,
        });
    }

    if batch_builder.len() > 0 {
        let batch = batch_builder.finish_batch()?;
        writer.write(&batch)?;
    }
    writer.close()?;

    Ok(PartitionResult {
        part_idx,
        final_path: Some(final_path.to_string_lossy().into_owned()),
        event_rows,
        versioned_nodes,
        refusals,
    })
}

// ---------------------------------------------------------------------------
// Timestamp & Schema helpers
// ---------------------------------------------------------------------------

fn detect_timestamp_unit(dt: &DataType) -> Option<TimestampUnit> {
    match dt {
        DataType::Timestamp(ArrowTimeUnit::Second, _) | DataType::Date32 => {
            Some(TimestampUnit::Seconds)
        }
        DataType::Timestamp(ArrowTimeUnit::Millisecond, _) | DataType::Date64 => {
            Some(TimestampUnit::Millis)
        }
        DataType::Timestamp(ArrowTimeUnit::Microsecond, _) => Some(TimestampUnit::Micros),
        DataType::Timestamp(ArrowTimeUnit::Nanosecond, _)
        | DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View => Some(TimestampUnit::Nanos),
        _ => None,
    }
}

fn finer_timestamp_unit(a: TimestampUnit, b: TimestampUnit) -> TimestampUnit {
    if timestamp_unit_nanos(a) <= timestamp_unit_nanos(b) {
        a
    } else {
        b
    }
}

fn timestamp_unit_nanos(unit: TimestampUnit) -> i128 {
    match unit {
        TimestampUnit::Seconds => 1_000_000_000,
        TimestampUnit::Millis => 1_000_000,
        TimestampUnit::Micros => 1_000,
        TimestampUnit::Nanos => 1,
    }
}

fn clock_to_timestamp_unit(clock: TimeUnit) -> TimestampUnit {
    match clock {
        TimeUnit::Nanoseconds => TimestampUnit::Nanos,
        TimeUnit::Microseconds => TimestampUnit::Micros,
        TimeUnit::Milliseconds => TimestampUnit::Millis,
        _ => TimestampUnit::Seconds,
    }
}

/// Choose `v0` timestamp for timeless base tables in `event_time_unit`:
/// - Default to `0` (`1970-01-01T00:00:00Z`), which is cleanly valid in every
///   DiskGraph clock (`Int32` for seconds, `Int64` for sub-second) and Arrow unit.
/// - If any audit event has `ts <= 0`, step back to `min_audit_ts - 1`, staying
///   strictly above the DiskGraph `NaT` floor (`i32::MIN + 1` for seconds,
///   `i64::MIN + 1` for sub-second units).
fn compute_timeless_v0_timestamp(
    unit: TimestampUnit,
    min_audit_ts_ns: Option<i128>,
) -> Result<i64> {
    let Some(min_ns) = min_audit_ts_ns else {
        return Ok(0);
    };
    let unit_nanos = timestamp_unit_nanos(unit);
    let min_in_unit = i64::try_from(min_ns.div_euclid(unit_nanos))
        .context("minimum audit timestamp overflows i64 in event time unit")?;
    if min_in_unit > 0 {
        return Ok(0);
    }
    let floor = match unit {
        // DiskGraph defaults to Int32 sort keys for Seconds with i32::MIN as NaT.
        TimestampUnit::Seconds => i64::from(i32::MIN) + 1,
        TimestampUnit::Millis | TimestampUnit::Micros | TimestampUnit::Nanos => i64::MIN + 1,
    };
    ensure!(
        min_in_unit > floor,
        "audit timestamp {min_in_unit} ({}) leaves no representable earlier v0 timestamp above DiskGraph NaT floor {floor}",
        unit.token()
    );
    Ok(min_in_unit - 1)
}

fn floor_ticks(nanos: i128, clock: TimeUnit) -> Option<i64> {
    let tick = i128::from(clock.tick_nanos());
    i64::try_from(nanos.div_euclid(tick)).ok()
}

fn choose_event_time_column(
    table: &TableSpec,
    pk_idx: usize,
    mut_col_indices: &[usize],
    preferred: &str,
) -> Result<String> {
    let mut used: HashSet<&str> = HashSet::new();
    used.insert(table.columns[pk_idx].name.as_str());
    for &idx in mut_col_indices {
        used.insert(table.columns[idx].name.as_str());
    }
    if !used.contains(preferred) {
        return Ok(preferred.to_string());
    }
    for candidate in ["__changed_at", "__event_time", "__kumo_event_time"] {
        if !used.contains(candidate) {
            return Ok(candidate.to_string());
        }
    }
    for idx in 0usize.. {
        let candidate = format!("__event_time_{idx}");
        if !used.contains(candidate.as_str()) {
            return Ok(candidate);
        }
    }
    unreachable!()
}

fn read_timestamp_ns(access: &RowAccess<'_>, col: usize, row: usize) -> Option<i128> {
    let arr = access.array(col).ok()?;
    if is_null(arr, row) {
        return None;
    }
    // Read native Arrow temporal types directly into i128 to avoid i64 nanosecond overflow.
    match arr.data_type() {
        DataType::Timestamp(ArrowTimeUnit::Second, _) => {
            return Some(
                i128::from(arr.as_primitive_opt::<TimestampSecondType>()?.value(row))
                    * 1_000_000_000,
            );
        }
        DataType::Timestamp(ArrowTimeUnit::Millisecond, _) => {
            return Some(
                i128::from(
                    arr.as_primitive_opt::<TimestampMillisecondType>()?
                        .value(row),
                ) * 1_000_000,
            );
        }
        DataType::Timestamp(ArrowTimeUnit::Microsecond, _) => {
            return Some(
                i128::from(
                    arr.as_primitive_opt::<TimestampMicrosecondType>()?
                        .value(row),
                ) * 1_000,
            );
        }
        DataType::Timestamp(ArrowTimeUnit::Nanosecond, _) => {
            return Some(i128::from(
                arr.as_primitive_opt::<TimestampNanosecondType>()?
                    .value(row),
            ));
        }
        DataType::Date32 => {
            return Some(
                i128::from(arr.as_primitive_opt::<Date32Type>()?.value(row)) * 86_400_000_000_000,
            );
        }
        DataType::Date64 => {
            return Some(i128::from(arr.as_primitive_opt::<Date64Type>()?.value(row)) * 1_000_000);
        }
        _ => {}
    }
    // Fallback for string/numeric timestamps/dates via RowAccess hints.
    if let Ok(Some(ns)) = access.timestamp_in::<Nanoseconds>(col) {
        return Some(i128::from(ns));
    }
    if let Ok(Some(days)) = access.get_date(col) {
        return Some(i128::from(days) * 86_400_000_000_000);
    }
    None
}

fn format_ns(nanos: i128) -> String {
    let secs = i64::try_from(nanos.div_euclid(1_000_000_000)).ok();
    let time = secs
        .and_then(|s| DateTime::from_timestamp(s, nanos.rem_euclid(1_000_000_000) as u32));
    time.map_or_else(
        || format!("{nanos} ns"),
        |t| t.to_rfc3339_opts(SecondsFormat::AutoSi, true),
    )
}

fn arrow_data_type_for_column(
    col: &ColumnSpec,
    decimal_meta: Option<(u8, i8)>,
) -> Result<DataType> {
    Ok(match col.ingested_dtype {
        IngestedType::Int8 => DataType::Int8,
        IngestedType::Int16 => DataType::Int16,
        IngestedType::Int32 => DataType::Int32,
        IngestedType::Int64 => DataType::Int64,
        IngestedType::UInt8 => DataType::UInt8,
        IngestedType::UInt16 => DataType::UInt16,
        IngestedType::UInt32 => DataType::UInt32,
        IngestedType::UInt64 => DataType::UInt64,
        IngestedType::Float32 => DataType::Float32,
        IngestedType::Float64 => DataType::Float64,
        IngestedType::Bool => DataType::Boolean,
        IngestedType::String | IngestedType::Uuid | IngestedType::Uuid256 | IngestedType::Ip => {
            DataType::Utf8
        }
        IngestedType::Bytes => DataType::Binary,
        IngestedType::Date => DataType::Date32,
        IngestedType::Timestamp => DataType::Timestamp(ArrowTimeUnit::Nanosecond, None),
        IngestedType::Decimal128 => {
            let (p, s) = decimal_meta.unwrap_or((
                col.precision.unwrap_or(38) as u8,
                col.scale.unwrap_or(0) as i8,
            ));
            DataType::Decimal128(p, s)
        }
        IngestedType::Decimal256 => {
            let (p, s) = decimal_meta.unwrap_or((
                col.precision.unwrap_or(76) as u8,
                col.scale.unwrap_or(0) as i8,
            ));
            DataType::Decimal256(p, s)
        }
        IngestedType::Float16Array | IngestedType::Float32Array => {
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true)))
        }
        IngestedType::Float64Array => {
            DataType::List(Arc::new(Field::new("item", DataType::Float64, true)))
        }
        IngestedType::Int8Array
        | IngestedType::Int16Array
        | IngestedType::Int32Array
        | IngestedType::Int64Array => {
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true)))
        }
        IngestedType::StringArray => {
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)))
        }
    })
}

fn build_event_schema(
    pk_spec: &ColumnSpec,
    event_time_col: &str,
    event_time_unit: TimestampUnit,
    table: &TableSpec,
    mut_col_indices: &[usize],
    decimal_meta: &[Option<(u8, i8)>],
) -> Result<Schema> {
    let mut fields = Vec::with_capacity(2 + mut_col_indices.len());
    fields.push(Field::new(
        &pk_spec.name,
        arrow_data_type_for_column(pk_spec, None)?,
        false,
    ));
    fields.push(Field::new(
        event_time_col,
        DataType::Timestamp(event_time_unit.to_arrow(), None),
        false,
    ));
    for (m_pos, &col_idx) in mut_col_indices.iter().enumerate() {
        let col = &table.columns[col_idx];
        fields.push(Field::new(
            &col.name,
            arrow_data_type_for_column(col, decimal_meta[m_pos])?,
            true,
        ));
    }
    Ok(Schema::new(fields))
}

// ---------------------------------------------------------------------------
// Typed CellValue representation + parsing + equality
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum CellValue {
    Null,
    Int64(i64),
    UInt64(u64),
    Float32(f32),
    Float64(f64),
    Bool(bool),
    Utf8(String),
    Binary(Vec<u8>),
    Date32(i32),
    TimestampNs(i64),
    Decimal128(i128),
    Decimal256([u8; 32]),
    Float32List(Vec<f32>),
    Float64List(Vec<f64>),
    Int64List(Vec<i64>),
    Utf8List(Vec<String>),
}

impl CellValue {
    fn display_short(&self) -> String {
        match self {
            Self::Null => "null".into(),
            Self::Int64(v) => v.to_string(),
            Self::UInt64(v) => v.to_string(),
            Self::Float32(v) => v.to_string(),
            Self::Float64(v) => v.to_string(),
            Self::Bool(v) => v.to_string(),
            Self::Utf8(v) => v.clone(),
            Self::Binary(v) => format!("bytes({})", v.len()),
            Self::Date32(v) => format!("date({v})"),
            Self::TimestampNs(v) => format_ns(i128::from(*v)),
            Self::Decimal128(v) => v.to_string(),
            Self::Decimal256(v) => i256::from_le_bytes(*v).to_string(),
            Self::Float32List(v) => format!("{v:?}"),
            Self::Float64List(v) => format!("{v:?}"),
            Self::Int64List(v) => format!("{v:?}"),
            Self::Utf8List(v) => format!("{v:?}"),
        }
    }
}

fn cell_values_equal(a: &CellValue, b: &CellValue) -> bool {
    match (a, b) {
        (CellValue::Null, CellValue::Null) => true,
        (CellValue::Int64(x), CellValue::Int64(y)) => x == y,
        (CellValue::UInt64(x), CellValue::UInt64(y)) => x == y,
        (CellValue::Float32(x), CellValue::Float32(y)) => x == y || (x.is_nan() && y.is_nan()),
        (CellValue::Float64(x), CellValue::Float64(y)) => x == y || (x.is_nan() && y.is_nan()),
        (CellValue::Bool(x), CellValue::Bool(y)) => x == y,
        (CellValue::Utf8(x), CellValue::Utf8(y)) => x == y,
        (CellValue::Binary(x), CellValue::Binary(y)) => x == y,
        (CellValue::Date32(x), CellValue::Date32(y)) => x == y,
        (CellValue::TimestampNs(x), CellValue::TimestampNs(y)) => x == y,
        (CellValue::Decimal128(x), CellValue::Decimal128(y)) => x == y,
        (CellValue::Decimal256(x), CellValue::Decimal256(y)) => x == y,
        (CellValue::Float32List(x), CellValue::Float32List(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y.iter())
                    .all(|(a, b)| a == b || (a.is_nan() && b.is_nan()))
        }
        (CellValue::Float64List(x), CellValue::Float64List(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y.iter())
                    .all(|(a, b)| a == b || (a.is_nan() && b.is_nan()))
        }
        (CellValue::Int64List(x), CellValue::Int64List(y)) => x == y,
        (CellValue::Utf8List(x), CellValue::Utf8List(y)) => x == y,
        _ => false,
    }
}

fn read_cell_value(
    access: &mut RowAccess<'_>,
    idx: usize,
    col: &ColumnSpec,
    _decimal_meta: Option<(u8, i8)>,
) -> Result<CellValue> {
    if access.array(idx)?.is_null(access.row()) {
        return Ok(CellValue::Null);
    }
    Ok(match col.ingested_dtype {
        IngestedType::Int8 => match access.get_int32(idx)? {
            Some(v) => CellValue::Int64(i64::from(i8::try_from(v)?)),
            None => CellValue::Null,
        },
        IngestedType::Int16 => match access.get_int32(idx)? {
            Some(v) => CellValue::Int64(i64::from(i16::try_from(v)?)),
            None => CellValue::Null,
        },
        IngestedType::Int32 => match access.get_int32(idx)? {
            Some(v) => CellValue::Int64(i64::from(v)),
            None => CellValue::Null,
        },
        IngestedType::Int64 => match access.get_int64(idx)? {
            Some(v) => CellValue::Int64(v),
            None => CellValue::Null,
        },
        IngestedType::UInt8 => match access.get_uint32(idx)? {
            Some(v) => CellValue::UInt64(u64::from(u8::try_from(v)?)),
            None => CellValue::Null,
        },
        IngestedType::UInt16 => match access.get_uint32(idx)? {
            Some(v) => CellValue::UInt64(u64::from(u16::try_from(v)?)),
            None => CellValue::Null,
        },
        IngestedType::UInt32 => match access.get_uint32(idx)? {
            Some(v) => CellValue::UInt64(u64::from(v)),
            None => CellValue::Null,
        },
        IngestedType::UInt64 => match access.get_uint64(idx)? {
            Some(v) => CellValue::UInt64(v),
            None => CellValue::Null,
        },
        IngestedType::Float32 => match access.get_float32(idx)? {
            Some(v) => CellValue::Float32(v),
            None => CellValue::Null,
        },
        IngestedType::Float64 => match access.get_float64(idx)? {
            Some(v) => CellValue::Float64(v),
            None => CellValue::Null,
        },
        IngestedType::Bool => match access.get_bool(idx)? {
            Some(v) => CellValue::Bool(v),
            None => CellValue::Null,
        },
        IngestedType::String => match access.with_string(idx, |s| Ok(s.to_string()))? {
            Some(v) => CellValue::Utf8(v),
            None => CellValue::Null,
        },
        IngestedType::Uuid => match access.get_uuid(idx)? {
            Some(bytes) => CellValue::Utf8(format_uuid(&bytes)),
            None => CellValue::Null,
        },
        IngestedType::Uuid256 => match access.get_uuid256(idx)? {
            Some(bytes) => CellValue::Utf8(format_uuid256(&bytes)),
            None => CellValue::Null,
        },
        IngestedType::Ip => match access.get_ip(idx)? {
            Some(bytes) => CellValue::Utf8(format_ip(&bytes)),
            None => CellValue::Null,
        },
        IngestedType::Bytes => match access.with_bytes(idx, |b| Ok(b.to_vec()))? {
            Some(v) => CellValue::Binary(v),
            None => CellValue::Null,
        },
        IngestedType::Date => match access.get_date(idx)? {
            Some(v) => CellValue::Date32(v),
            None => CellValue::Null,
        },
        IngestedType::Timestamp => match access.timestamp_in::<Nanoseconds>(idx)? {
            Some(v) => CellValue::TimestampNs(v),
            None => CellValue::Null,
        },
        IngestedType::Decimal128 => match access.get_decimal128(idx)? {
            Some(v) => CellValue::Decimal128(v),
            None => CellValue::Null,
        },
        IngestedType::Decimal256 => match access.get_decimal256(idx)? {
            Some(v) => CellValue::Decimal256(v),
            None => CellValue::Null,
        },
        IngestedType::Float16Array | IngestedType::Float32Array => {
            match access.with_float32_array(idx, |vals| Ok(vals.to_vec()))? {
                Some(v) => CellValue::Float32List(v),
                None => CellValue::Null,
            }
        }
        IngestedType::Float64Array => {
            match access.with_float64_array(idx, |vals| Ok(vals.to_vec()))? {
                Some(v) => CellValue::Float64List(v),
                None => CellValue::Null,
            }
        }
        IngestedType::Int8Array
        | IngestedType::Int16Array
        | IngestedType::Int32Array
        | IngestedType::Int64Array => {
            match access.with_int64_array(idx, |vals| Ok(vals.to_vec()))? {
                Some(v) => CellValue::Int64List(v),
                None => CellValue::Null,
            }
        }
        IngestedType::StringArray => {
            match access.with_string_array(idx, |vals| {
                Ok(vals.iter().map(|s| (*s).to_string()).collect::<Vec<_>>())
            })? {
                Some(v) => CellValue::Utf8List(v),
                None => CellValue::Null,
            }
        }
    })
}

fn format_uuid(bytes: &[u8; 16]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0], bytes[1], bytes[2], bytes[3],
        bytes[4], bytes[5],
        bytes[6], bytes[7],
        bytes[8], bytes[9],
        bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]
    )
}

fn format_uuid256(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn format_ip(bytes: &[u8; 16]) -> String {
    let v6 = Ipv6Addr::from(*bytes);
    match v6.to_ipv4_mapped() {
        Some(v4) => IpAddr::V4(v4).to_string(),
        None => IpAddr::V6(v6).to_string(),
    }
}

fn parse_audit_string(
    raw: Option<&str>,
    col: &ColumnSpec,
    decimal_meta: Option<(u8, i8)>,
    access: &mut RowAccess<'_>,
) -> std::result::Result<CellValue, String> {
    let Some(s) = raw else {
        return Ok(CellValue::Null);
    };
    let bad = || format!("{} does not parse as {:?}", col.name, col.ingested_dtype);

    match col.ingested_dtype {
        IngestedType::String => Ok(CellValue::Utf8(s.to_string())),
        IngestedType::Int8 => s
            .trim()
            .parse::<i8>()
            .map(|v| CellValue::Int64(i64::from(v)))
            .map_err(|_| bad()),
        IngestedType::Int16 => s
            .trim()
            .parse::<i16>()
            .map(|v| CellValue::Int64(i64::from(v)))
            .map_err(|_| bad()),
        IngestedType::Int32 => s
            .trim()
            .parse::<i32>()
            .map(|v| CellValue::Int64(i64::from(v)))
            .map_err(|_| bad()),
        IngestedType::Int64 => s
            .trim()
            .parse::<i64>()
            .map(CellValue::Int64)
            .map_err(|_| bad()),
        IngestedType::UInt8 => s
            .trim()
            .parse::<u8>()
            .map(|v| CellValue::UInt64(u64::from(v)))
            .map_err(|_| bad()),
        IngestedType::UInt16 => s
            .trim()
            .parse::<u16>()
            .map(|v| CellValue::UInt64(u64::from(v)))
            .map_err(|_| bad()),
        IngestedType::UInt32 => s
            .trim()
            .parse::<u32>()
            .map(|v| CellValue::UInt64(u64::from(v)))
            .map_err(|_| bad()),
        IngestedType::UInt64 => s
            .trim()
            .parse::<u64>()
            .map(CellValue::UInt64)
            .map_err(|_| bad()),
        IngestedType::Float32 => s
            .trim()
            .parse::<f32>()
            .map(CellValue::Float32)
            .map_err(|_| bad()),
        IngestedType::Float64 => s
            .trim()
            .parse::<f64>()
            .map(CellValue::Float64)
            .map_err(|_| bad()),
        IngestedType::Bool => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "t" | "1" | "yes" | "y" => Ok(CellValue::Bool(true)),
            "false" | "f" | "0" | "no" | "n" => Ok(CellValue::Bool(false)),
            _ => Err(bad()),
        },
        IngestedType::Float64Array => parse_f64_list(s)
            .map(CellValue::Float64List)
            .ok_or_else(bad),
        IngestedType::Float16Array | IngestedType::Float32Array => parse_f32_list(s)
            .map(CellValue::Float32List)
            .ok_or_else(bad),
        IngestedType::Int8Array
        | IngestedType::Int16Array
        | IngestedType::Int32Array
        | IngestedType::Int64Array => parse_i64_list(s, &col.ingested_dtype)
            .map(CellValue::Int64List)
            .ok_or_else(bad),
        IngestedType::StringArray => parse_string_list(s)
            .map(CellValue::Utf8List)
            .ok_or_else(bad),
        IngestedType::Bytes => Ok(CellValue::Binary(s.as_bytes().to_vec())),
        // Delegate Date, Timestamp, Decimal128/256, Uuid, Uuid256, Ip to a reusable
        // single-column DiskGraph RowAccess so string format handling matches ingest 100%.
        IngestedType::Date
        | IngestedType::Timestamp
        | IngestedType::Decimal128
        | IngestedType::Decimal256
        | IngestedType::Uuid
        | IngestedType::Uuid256
        | IngestedType::Ip => {
            let col_arr: [ArrayRef; 1] = [Arc::new(StringArray::from_iter_values([s]))];
            access.set_cols(&col_arr);
            access.set_row(0);
            match col.ingested_dtype {
                IngestedType::Date => access
                    .get_date(0)
                    .ok()
                    .flatten()
                    .or_else(|| {
                        access
                            .timestamp_in::<Nanoseconds>(0)
                            .ok()
                            .flatten()
                            .and_then(|ns| {
                                i32::try_from(i128::from(ns).div_euclid(86_400_000_000_000)).ok()
                            })
                    })
                    .map(CellValue::Date32)
                    .ok_or_else(bad),
                IngestedType::Timestamp => access
                    .timestamp_in::<Nanoseconds>(0)
                    .ok()
                    .flatten()
                    .map(CellValue::TimestampNs)
                    .ok_or_else(bad),
                IngestedType::Decimal128 => {
                    let v = access.get_decimal128(0).ok().flatten().ok_or_else(bad)?;
                    if let Some((precision, _)) = decimal_meta {
                        if !decimal_fits_precision(i256::from_i128(v), precision) {
                            return Err(bad());
                        }
                    }
                    Ok(CellValue::Decimal128(v))
                }
                IngestedType::Decimal256 => {
                    let v = access.get_decimal256(0).ok().flatten().ok_or_else(bad)?;
                    if let Some((precision, _)) = decimal_meta {
                        if !decimal_fits_precision(i256::from_le_bytes(v), precision) {
                            return Err(bad());
                        }
                    }
                    Ok(CellValue::Decimal256(v))
                }
                IngestedType::Uuid => {
                    let bytes = access.get_uuid(0).ok().flatten().ok_or_else(bad)?;
                    Ok(CellValue::Utf8(format_uuid(&bytes)))
                }
                IngestedType::Uuid256 => {
                    let bytes = access.get_uuid256(0).ok().flatten().ok_or_else(bad)?;
                    Ok(CellValue::Utf8(format_uuid256(&bytes)))
                }
                IngestedType::Ip => {
                    let bytes = access.get_ip(0).ok().flatten().ok_or_else(bad)?;
                    Ok(CellValue::Utf8(format_ip(&bytes)))
                }
                _ => unreachable!(),
            }
        }
    }
}

fn decimal_fits_precision(value: i256, precision: u8) -> bool {
    value
        .checked_abs()
        .map(|v| v.checked_ilog10().map_or(0, |log| log + 1))
        .is_some_and(|digits| digits <= u32::from(precision))
}

fn strip_brackets(s: &str) -> &str {
    let trimmed = s.trim();
    trimmed
        .strip_prefix('[')
        .and_then(|v| v.strip_suffix(']'))
        .unwrap_or(trimmed)
        .trim()
}

fn parse_f64_list(s: &str) -> Option<Vec<f64>> {
    let inner = strip_brackets(s);
    if inner.is_empty() {
        return Some(Vec::new());
    }
    inner
        .split(',')
        .map(|v| v.trim().parse::<f64>().ok())
        .collect()
}

fn parse_f32_list(s: &str) -> Option<Vec<f32>> {
    let inner = strip_brackets(s);
    if inner.is_empty() {
        return Some(Vec::new());
    }
    inner
        .split(',')
        .map(|v| v.trim().parse::<f32>().ok())
        .collect()
}

fn parse_i64_list(s: &str, dtype: &IngestedType) -> Option<Vec<i64>> {
    let inner = strip_brackets(s);
    if inner.is_empty() {
        return Some(Vec::new());
    }
    inner
        .split(',')
        .map(|v| {
            let n = v.trim().parse::<i64>().ok()?;
            match dtype {
                IngestedType::Int8Array => i8::try_from(n).ok().map(i64::from),
                IngestedType::Int16Array => i16::try_from(n).ok().map(i64::from),
                IngestedType::Int32Array => i32::try_from(n).ok().map(i64::from),
                _ => Some(n),
            }
        })
        .collect()
}

fn parse_string_list(s: &str) -> Option<Vec<String>> {
    let trimmed = s.trim();
    if trimmed.starts_with('[') && trimmed.ends_with(']') {
        if let Ok(parsed) = serde_json::from_str::<Vec<String>>(trimmed) {
            return Some(parsed);
        }
    }
    let inner = strip_brackets(trimmed);
    if inner.is_empty() {
        return Some(Vec::new());
    }
    Some(
        inner
            .split(',')
            .map(|item| {
                let t = item.trim();
                t.strip_prefix('"')
                    .and_then(|v| v.strip_suffix('"'))
                    .or_else(|| t.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')))
                    .unwrap_or(t)
                    .to_string()
            })
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// Arrow RecordBatch builder for event rows
// ---------------------------------------------------------------------------

enum ColumnBuilder {
    Int8(Int8Builder),
    Int16(Int16Builder),
    Int32(Int32Builder),
    Int64(Int64Builder),
    UInt8(UInt8Builder),
    UInt16(UInt16Builder),
    UInt32(UInt32Builder),
    UInt64(UInt64Builder),
    Float32(Float32Builder),
    Float64(Float64Builder),
    Bool(BooleanBuilder),
    Utf8(StringBuilder),
    Binary(BinaryBuilder),
    Date32(Date32Builder),
    TimestampNs(TimestampNanosecondBuilder),
    Decimal128(Decimal128Builder),
    Decimal256(Decimal256Builder),
    Float32List(ListBuilder<Float32Builder>),
    Float64List(ListBuilder<Float64Builder>),
    Int64List(ListBuilder<Int64Builder>),
    Utf8List(ListBuilder<StringBuilder>),
}

impl ColumnBuilder {
    fn new(col: &ColumnSpec, decimal_meta: Option<(u8, i8)>) -> Result<Self> {
        Ok(match col.ingested_dtype {
            IngestedType::Int8 => Self::Int8(Int8Builder::new()),
            IngestedType::Int16 => Self::Int16(Int16Builder::new()),
            IngestedType::Int32 => Self::Int32(Int32Builder::new()),
            IngestedType::Int64 => Self::Int64(Int64Builder::new()),
            IngestedType::UInt8 => Self::UInt8(UInt8Builder::new()),
            IngestedType::UInt16 => Self::UInt16(UInt16Builder::new()),
            IngestedType::UInt32 => Self::UInt32(UInt32Builder::new()),
            IngestedType::UInt64 => Self::UInt64(UInt64Builder::new()),
            IngestedType::Float32 => Self::Float32(Float32Builder::new()),
            IngestedType::Float64 => Self::Float64(Float64Builder::new()),
            IngestedType::Bool => Self::Bool(BooleanBuilder::new()),
            IngestedType::String
            | IngestedType::Uuid
            | IngestedType::Uuid256
            | IngestedType::Ip => Self::Utf8(StringBuilder::new()),
            IngestedType::Bytes => Self::Binary(BinaryBuilder::new()),
            IngestedType::Date => Self::Date32(Date32Builder::new()),
            IngestedType::Timestamp => Self::TimestampNs(TimestampNanosecondBuilder::new()),
            IngestedType::Decimal128 => {
                let (p, s) = decimal_meta.unwrap_or((
                    col.precision.unwrap_or(38) as u8,
                    col.scale.unwrap_or(0) as i8,
                ));
                Self::Decimal128(Decimal128Builder::new().with_precision_and_scale(p, s)?)
            }
            IngestedType::Decimal256 => {
                let (p, s) = decimal_meta.unwrap_or((
                    col.precision.unwrap_or(76) as u8,
                    col.scale.unwrap_or(0) as i8,
                ));
                Self::Decimal256(Decimal256Builder::new().with_precision_and_scale(p, s)?)
            }
            IngestedType::Float16Array | IngestedType::Float32Array => {
                Self::Float32List(ListBuilder::new(Float32Builder::new()))
            }
            IngestedType::Float64Array => {
                Self::Float64List(ListBuilder::new(Float64Builder::new()))
            }
            IngestedType::Int8Array
            | IngestedType::Int16Array
            | IngestedType::Int32Array
            | IngestedType::Int64Array => Self::Int64List(ListBuilder::new(Int64Builder::new())),
            IngestedType::StringArray => Self::Utf8List(ListBuilder::new(StringBuilder::new())),
        })
    }

    fn append(&mut self, value: &CellValue) -> Result<()> {
        match (self, value) {
            (Self::Int8(b), CellValue::Null) => b.append_null(),
            (Self::Int8(b), CellValue::Int64(v)) => b.append_value(i8::try_from(*v)?),
            (Self::Int16(b), CellValue::Null) => b.append_null(),
            (Self::Int16(b), CellValue::Int64(v)) => b.append_value(i16::try_from(*v)?),
            (Self::Int32(b), CellValue::Null) => b.append_null(),
            (Self::Int32(b), CellValue::Int64(v)) => b.append_value(i32::try_from(*v)?),
            (Self::Int64(b), CellValue::Null) => b.append_null(),
            (Self::Int64(b), CellValue::Int64(v)) => b.append_value(*v),
            (Self::UInt8(b), CellValue::Null) => b.append_null(),
            (Self::UInt8(b), CellValue::UInt64(v)) => b.append_value(u8::try_from(*v)?),
            (Self::UInt16(b), CellValue::Null) => b.append_null(),
            (Self::UInt16(b), CellValue::UInt64(v)) => b.append_value(u16::try_from(*v)?),
            (Self::UInt32(b), CellValue::Null) => b.append_null(),
            (Self::UInt32(b), CellValue::UInt64(v)) => b.append_value(u32::try_from(*v)?),
            (Self::UInt64(b), CellValue::Null) => b.append_null(),
            (Self::UInt64(b), CellValue::UInt64(v)) => b.append_value(*v),
            (Self::Float32(b), CellValue::Null) => b.append_null(),
            (Self::Float32(b), CellValue::Float32(v)) => b.append_value(*v),
            (Self::Float64(b), CellValue::Null) => b.append_null(),
            (Self::Float64(b), CellValue::Float64(v)) => b.append_value(*v),
            (Self::Bool(b), CellValue::Null) => b.append_null(),
            (Self::Bool(b), CellValue::Bool(v)) => b.append_value(*v),
            (Self::Utf8(b), CellValue::Null) => b.append_null(),
            (Self::Utf8(b), CellValue::Utf8(v)) => b.append_value(v),
            (Self::Binary(b), CellValue::Null) => b.append_null(),
            (Self::Binary(b), CellValue::Binary(v)) => b.append_value(v),
            (Self::Date32(b), CellValue::Null) => b.append_null(),
            (Self::Date32(b), CellValue::Date32(v)) => b.append_value(*v),
            (Self::TimestampNs(b), CellValue::Null) => b.append_null(),
            (Self::TimestampNs(b), CellValue::TimestampNs(v)) => b.append_value(*v),
            (Self::Decimal128(b), CellValue::Null) => b.append_null(),
            (Self::Decimal128(b), CellValue::Decimal128(v)) => b.append_value(*v),
            (Self::Decimal256(b), CellValue::Null) => b.append_null(),
            (Self::Decimal256(b), CellValue::Decimal256(v)) => {
                b.append_value(i256::from_le_bytes(*v))
            }
            (Self::Float32List(b), CellValue::Null) => b.append_null(),
            (Self::Float32List(b), CellValue::Float32List(vals)) => {
                for &v in vals {
                    b.values().append_value(v);
                }
                b.append(true);
            }
            (Self::Float64List(b), CellValue::Null) => b.append_null(),
            (Self::Float64List(b), CellValue::Float64List(vals)) => {
                for &v in vals {
                    b.values().append_value(v);
                }
                b.append(true);
            }
            (Self::Int64List(b), CellValue::Null) => b.append_null(),
            (Self::Int64List(b), CellValue::Int64List(vals)) => {
                for &v in vals {
                    b.values().append_value(v);
                }
                b.append(true);
            }
            (Self::Utf8List(b), CellValue::Null) => b.append_null(),
            (Self::Utf8List(b), CellValue::Utf8List(vals)) => {
                for v in vals {
                    b.values().append_value(v);
                }
                b.append(true);
            }
            (_, other) => bail!("type mismatch appending {other:?} to event column builder"),
        }
        Ok(())
    }

    fn finish(&mut self) -> ArrayRef {
        match self {
            Self::Int8(b) => Arc::new(b.finish()),
            Self::Int16(b) => Arc::new(b.finish()),
            Self::Int32(b) => Arc::new(b.finish()),
            Self::Int64(b) => Arc::new(b.finish()),
            Self::UInt8(b) => Arc::new(b.finish()),
            Self::UInt16(b) => Arc::new(b.finish()),
            Self::UInt32(b) => Arc::new(b.finish()),
            Self::UInt64(b) => Arc::new(b.finish()),
            Self::Float32(b) => Arc::new(b.finish()),
            Self::Float64(b) => Arc::new(b.finish()),
            Self::Bool(b) => Arc::new(b.finish()),
            Self::Utf8(b) => Arc::new(b.finish()),
            Self::Binary(b) => Arc::new(b.finish()),
            Self::Date32(b) => Arc::new(b.finish()),
            Self::TimestampNs(b) => Arc::new(b.finish()),
            Self::Decimal128(b) => Arc::new(b.finish()),
            Self::Decimal256(b) => Arc::new(b.finish()),
            Self::Float32List(b) => Arc::new(b.finish()),
            Self::Float64List(b) => Arc::new(b.finish()),
            Self::Int64List(b) => Arc::new(b.finish()),
            Self::Utf8List(b) => Arc::new(b.finish()),
        }
    }
}

enum EventTimeBuilder {
    Second(TimestampSecondBuilder),
    Millisecond(TimestampMillisecondBuilder),
    Microsecond(TimestampMicrosecondBuilder),
    Nanosecond(TimestampNanosecondBuilder),
}

impl EventTimeBuilder {
    fn new(unit: TimestampUnit) -> Self {
        match unit {
            TimestampUnit::Seconds => Self::Second(TimestampSecondBuilder::new()),
            TimestampUnit::Millis => Self::Millisecond(TimestampMillisecondBuilder::new()),
            TimestampUnit::Micros => Self::Microsecond(TimestampMicrosecondBuilder::new()),
            TimestampUnit::Nanos => Self::Nanosecond(TimestampNanosecondBuilder::new()),
        }
    }

    fn append_value(&mut self, ts: i64) {
        match self {
            Self::Second(b) => b.append_value(ts),
            Self::Millisecond(b) => b.append_value(ts),
            Self::Microsecond(b) => b.append_value(ts),
            Self::Nanosecond(b) => b.append_value(ts),
        }
    }

    fn finish(&mut self) -> ArrayRef {
        match self {
            Self::Second(b) => Arc::new(b.finish()),
            Self::Millisecond(b) => Arc::new(b.finish()),
            Self::Microsecond(b) => Arc::new(b.finish()),
            Self::Nanosecond(b) => Arc::new(b.finish()),
        }
    }
}

struct EventBatchBuilder {
    schema: Arc<Schema>,
    pk: ColumnBuilder,
    time: EventTimeBuilder,
    mut_cols: Vec<ColumnBuilder>,
    rows: usize,
}

impl EventBatchBuilder {
    fn new(
        pk_spec: &ColumnSpec,
        event_time_unit: TimestampUnit,
        mut_specs: &[ColumnSpec],
        decimal_meta: &[Option<(u8, i8)>],
        schema: Arc<Schema>,
    ) -> Result<Self> {
        let pk = ColumnBuilder::new(pk_spec, None)?;
        let time = EventTimeBuilder::new(event_time_unit);
        let mut_cols = mut_specs
            .iter()
            .enumerate()
            .map(|(i, spec)| ColumnBuilder::new(spec, decimal_meta[i]))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            schema,
            pk,
            time,
            mut_cols,
            rows: 0,
        })
    }

    fn len(&self) -> usize {
        self.rows
    }

    fn push_row(&mut self, pk_val: &CellValue, ts: i64, values: &[CellValue]) -> Result<()> {
        self.pk.append(pk_val)?;
        self.time.append_value(ts);
        for (builder, val) in self.mut_cols.iter_mut().zip(values.iter()) {
            builder.append(val)?;
        }
        self.rows += 1;
        Ok(())
    }

    fn finish_batch(&mut self) -> Result<RecordBatch> {
        let mut arrays = Vec::with_capacity(2 + self.mut_cols.len());
        arrays.push(self.pk.finish());
        arrays.push(self.time.finish());
        for col in &mut self.mut_cols {
            arrays.push(col.finish());
        }
        self.rows = 0;
        Ok(RecordBatch::try_new(self.schema.clone(), arrays)?)
    }
}

// ---------------------------------------------------------------------------
// Compact binary spill codec for BaseRow and AuditRecord
// ---------------------------------------------------------------------------

struct BaseRowData {
    pk_val: CellValue,
    create_time_ns: Option<i128>,
    values: Vec<CellValue>,
}

struct AuditRecord {
    pk_bytes: Vec<u8>,
    key_text: Option<String>,
    col_idx: u32,
    raw_changed_at_ns: i128,
    tick: i64,
    row_order: u64,
    old_value: Option<String>,
    new_value: Option<String>,
}

fn write_bytes<W: Write>(w: &mut W, bytes: &[u8]) -> io::Result<()> {
    w.write_all(&(bytes.len() as u32).to_le_bytes())?;
    w.write_all(bytes)
}

fn read_bytes<R: Read>(r: &mut R) -> io::Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn write_opt_str<W: Write>(w: &mut W, s: Option<&str>) -> io::Result<()> {
    match s {
        None => w.write_all(&[0u8]),
        Some(v) => {
            w.write_all(&[1u8])?;
            write_bytes(w, v.as_bytes())
        }
    }
}

fn read_opt_str<R: Read>(r: &mut R) -> io::Result<Option<String>> {
    let mut tag = [0u8; 1];
    r.read_exact(&mut tag)?;
    if tag[0] == 0 {
        return Ok(None);
    }
    let bytes = read_bytes(r)?;
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn write_cell_value<W: Write>(w: &mut W, val: &CellValue) -> io::Result<()> {
    match val {
        CellValue::Null => w.write_all(&[0u8]),
        CellValue::Int64(v) => {
            w.write_all(&[1u8])?;
            w.write_all(&v.to_le_bytes())
        }
        CellValue::UInt64(v) => {
            w.write_all(&[2u8])?;
            w.write_all(&v.to_le_bytes())
        }
        CellValue::Float32(v) => {
            w.write_all(&[3u8])?;
            w.write_all(&v.to_le_bytes())
        }
        CellValue::Float64(v) => {
            w.write_all(&[4u8])?;
            w.write_all(&v.to_le_bytes())
        }
        CellValue::Bool(v) => w.write_all(&[5u8, u8::from(*v)]),
        CellValue::Utf8(v) => {
            w.write_all(&[6u8])?;
            write_bytes(w, v.as_bytes())
        }
        CellValue::Binary(v) => {
            w.write_all(&[7u8])?;
            write_bytes(w, v)
        }
        CellValue::Date32(v) => {
            w.write_all(&[8u8])?;
            w.write_all(&v.to_le_bytes())
        }
        CellValue::TimestampNs(v) => {
            w.write_all(&[9u8])?;
            w.write_all(&v.to_le_bytes())
        }
        CellValue::Decimal128(v) => {
            w.write_all(&[10u8])?;
            w.write_all(&v.to_le_bytes())
        }
        CellValue::Decimal256(v) => {
            w.write_all(&[11u8])?;
            w.write_all(v)
        }
        CellValue::Float32List(vals) => {
            w.write_all(&[12u8])?;
            w.write_all(&(vals.len() as u32).to_le_bytes())?;
            for v in vals {
                w.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        }
        CellValue::Float64List(vals) => {
            w.write_all(&[13u8])?;
            w.write_all(&(vals.len() as u32).to_le_bytes())?;
            for v in vals {
                w.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        }
        CellValue::Int64List(vals) => {
            w.write_all(&[14u8])?;
            w.write_all(&(vals.len() as u32).to_le_bytes())?;
            for v in vals {
                w.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        }
        CellValue::Utf8List(vals) => {
            w.write_all(&[15u8])?;
            w.write_all(&(vals.len() as u32).to_le_bytes())?;
            for v in vals {
                write_bytes(w, v.as_bytes())?;
            }
            Ok(())
        }
    }
}

fn read_cell_value_bin<R: Read>(r: &mut R) -> io::Result<CellValue> {
    let mut tag = [0u8; 1];
    r.read_exact(&mut tag)?;
    match tag[0] {
        0 => Ok(CellValue::Null),
        1 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(CellValue::Int64(i64::from_le_bytes(b)))
        }
        2 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(CellValue::UInt64(u64::from_le_bytes(b)))
        }
        3 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(CellValue::Float32(f32::from_le_bytes(b)))
        }
        4 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(CellValue::Float64(f64::from_le_bytes(b)))
        }
        5 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(CellValue::Bool(b[0] != 0))
        }
        6 => {
            let bytes = read_bytes(r)?;
            String::from_utf8(bytes)
                .map(CellValue::Utf8)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
        }
        7 => Ok(CellValue::Binary(read_bytes(r)?)),
        8 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(CellValue::Date32(i32::from_le_bytes(b)))
        }
        9 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(CellValue::TimestampNs(i64::from_le_bytes(b)))
        }
        10 => {
            let mut b = [0u8; 16];
            r.read_exact(&mut b)?;
            Ok(CellValue::Decimal128(i128::from_le_bytes(b)))
        }
        11 => {
            let mut b = [0u8; 32];
            r.read_exact(&mut b)?;
            Ok(CellValue::Decimal256(b))
        }
        12 => {
            let mut len_b = [0u8; 4];
            r.read_exact(&mut len_b)?;
            let len = u32::from_le_bytes(len_b) as usize;
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let mut b = [0u8; 4];
                r.read_exact(&mut b)?;
                out.push(f32::from_le_bytes(b));
            }
            Ok(CellValue::Float32List(out))
        }
        13 => {
            let mut len_b = [0u8; 4];
            r.read_exact(&mut len_b)?;
            let len = u32::from_le_bytes(len_b) as usize;
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let mut b = [0u8; 8];
                r.read_exact(&mut b)?;
                out.push(f64::from_le_bytes(b));
            }
            Ok(CellValue::Float64List(out))
        }
        14 => {
            let mut len_b = [0u8; 4];
            r.read_exact(&mut len_b)?;
            let len = u32::from_le_bytes(len_b) as usize;
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let mut b = [0u8; 8];
                r.read_exact(&mut b)?;
                out.push(i64::from_le_bytes(b));
            }
            Ok(CellValue::Int64List(out))
        }
        15 => {
            let mut len_b = [0u8; 4];
            r.read_exact(&mut len_b)?;
            let len = u32::from_le_bytes(len_b) as usize;
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let bytes = read_bytes(r)?;
                let s = String::from_utf8(bytes)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                out.push(s);
            }
            Ok(CellValue::Utf8List(out))
        }
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid cell value tag {other}"),
        )),
    }
}

fn write_base_row_fields<W: Write>(
    w: &mut W,
    pk_bytes: &[u8],
    pk_val: &CellValue,
    create_time_ns: Option<i128>,
    values: &[CellValue],
) -> io::Result<()> {
    w.write_all(&[1u8])?; // record marker
    write_bytes(w, pk_bytes)?;
    write_cell_value(w, pk_val)?;
    match create_time_ns {
        None => w.write_all(&[0u8])?,
        Some(ns) => {
            w.write_all(&[1u8])?;
            w.write_all(&ns.to_le_bytes())?;
        }
    }
    w.write_all(&(values.len() as u32).to_le_bytes())?;
    for v in values {
        write_cell_value(w, v)?;
    }
    Ok(())
}

fn read_base_row<R: Read>(r: &mut R) -> io::Result<Option<(Vec<u8>, BaseRowData)>> {
    let mut marker = [0u8; 1];
    match r.read_exact(&mut marker) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let pk_bytes = read_bytes(r)?;
    let pk_val = read_cell_value_bin(r)?;
    let mut has_time = [0u8; 1];
    r.read_exact(&mut has_time)?;
    let create_time_ns = if has_time[0] == 0 {
        None
    } else {
        let mut b = [0u8; 16];
        r.read_exact(&mut b)?;
        Some(i128::from_le_bytes(b))
    };
    let mut len_b = [0u8; 4];
    r.read_exact(&mut len_b)?;
    let len = u32::from_le_bytes(len_b) as usize;
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        values.push(read_cell_value_bin(r)?);
    }
    Ok(Some((
        pk_bytes,
        BaseRowData {
            pk_val,
            create_time_ns,
            values,
        },
    )))
}

#[allow(clippy::too_many_arguments)]
fn write_audit_record_fields<W: Write>(
    w: &mut W,
    pk_bytes: &[u8],
    key_text: Option<&str>,
    col_idx: u32,
    raw_changed_at_ns: i128,
    tick: i64,
    row_order: u64,
    old_value: Option<&str>,
    new_value: Option<&str>,
) -> io::Result<()> {
    w.write_all(&[1u8])?;
    write_bytes(w, pk_bytes)?;
    write_opt_str(w, key_text)?;
    w.write_all(&col_idx.to_le_bytes())?;
    w.write_all(&raw_changed_at_ns.to_le_bytes())?;
    w.write_all(&tick.to_le_bytes())?;
    w.write_all(&row_order.to_le_bytes())?;
    write_opt_str(w, old_value)?;
    write_opt_str(w, new_value)
}

fn read_audit_record<R: Read>(r: &mut R) -> io::Result<Option<AuditRecord>> {
    let mut marker = [0u8; 1];
    match r.read_exact(&mut marker) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let pk_bytes = read_bytes(r)?;
    let key_text = read_opt_str(r)?;
    let mut b4 = [0u8; 4];
    r.read_exact(&mut b4)?;
    let col_idx = u32::from_le_bytes(b4);
    let mut b16 = [0u8; 16];
    r.read_exact(&mut b16)?;
    let raw_changed_at_ns = i128::from_le_bytes(b16);
    let mut b8 = [0u8; 8];
    r.read_exact(&mut b8)?;
    let tick = i64::from_le_bytes(b8);
    r.read_exact(&mut b8)?;
    let row_order = u64::from_le_bytes(b8);
    let old_value = read_opt_str(r)?;
    let new_value = read_opt_str(r)?;
    Ok(Some(AuditRecord {
        pk_bytes,
        key_text,
        col_idx,
        raw_changed_at_ns,
        tick,
        row_order,
        old_value,
        new_value,
    }))
}

