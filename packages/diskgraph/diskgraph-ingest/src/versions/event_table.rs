// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Context, Result};
use arrow_array::ArrayRef;
use arrow_schema::{DataType, Schema};
use diskgraph_core::time::TimeUnit;
use diskgraph_rowpack::{RowAccess, RowAccessHints, RowAccessStats};
use lz4_flex::frame::{FrameDecoder, FrameEncoder};
use parking_lot::Mutex;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use parquet::arrow::arrow_writer::ArrowWriter;
use parquet::arrow::ProjectionMask;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tempfile::TempDir;

use super::audit::{ceil_ticks, cell_text, changed_at_nanos, is_null, str_at, timestamp_ns_at};
use super::event_types::*;
use super::gate::{check_config, table_sample};
use super::roles::{config_column_roles, config_column_roles_with_fkeys};
use super::spec::{AuditLogSpec, HistorySpec, UnifiedAuditLogSpec};
use super::{reasons, RefusalGroup, RefusalSample, TableCounts, VersionsReport, VersionsStatus};
use crate::errors::VersionsGateError;
use crate::graph_config::{
    ColumnSpec, DataSource, DirectionSpec, FKeySpec, GraphConfig, IngestedType, SemanticType,
    TableSpec, TimeSpec, TimestampUnit,
};

const WRITE_BATCH_ROWS: usize = 65_536;
const MERGE_BUF_BYTES: usize = 256 * 1024;
const SPILL_READ_RAW_BUF_BYTES: usize = 128 * 1024;
const SPILL_WRITE_BUF_BYTES: usize = 256 * 1024;
const BUCKET_WRITE_BUF_BYTES: usize = 32 * 1024;
const MAX_MERGE_FANIN: usize = 256;
const MAX_AUTO_BUCKETS: usize = 512;
const TARGET_BUCKET_RAM_BYTES: u64 = 16 * 1024 * 1024;
const DEFAULT_TABLE_SUFFIX: &str = "__events";

type SpillWriter = FrameEncoder<BufWriter<File>>;
type SpillReader = BufReader<FrameDecoder<BufReader<File>>>;
type BucketStreams = (Option<PathBuf>, Option<PathBuf>);

fn open_spill_writer(path: &Path, buf_bytes: usize) -> io::Result<SpillWriter> {
    Ok(FrameEncoder::new(BufWriter::with_capacity(
        buf_bytes,
        File::create(path)?,
    )))
}

fn finish_spill_writer(w: SpillWriter) -> Result<()> {
    let mut inner = w.finish().context("finish LZ4 spill frame")?;
    inner.flush()?;
    Ok(())
}

fn open_spill_reader(path: &Path) -> io::Result<SpillReader> {
    Ok(BufReader::with_capacity(
        MERGE_BUF_BYTES,
        FrameDecoder::new(BufReader::with_capacity(
            SPILL_READ_RAW_BUF_BYTES,
            File::open(path)?,
        )),
    ))
}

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
            other => bail!("unknown event table layout '{other}' (expected 'forward_filled' or 'sparse')"),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventTableBaseState {
    #[default]
    Latest,
    Initial,
}

impl EventTableBaseState {
    pub fn from_str_name(value: &str) -> Result<Self> {
        match value {
            "latest" => Ok(Self::Latest),
            "initial" => Ok(Self::Initial),
            other => bail!("unknown event table base_state '{other}' (expected 'latest' or 'initial')"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EventTableOptions {
    pub layout: EventTableLayout,
    pub base_state: EventTableBaseState,
    pub table_suffix: String,
    pub partitions: Option<usize>,
    pub mem_budget_mb: Option<usize>,
    pub allow_mutable_fkeys: bool,
}

impl Default for EventTableOptions {
    fn default() -> Self {
        Self {
            layout: EventTableLayout::ForwardFilled,
            base_state: EventTableBaseState::Latest,
            table_suffix: DEFAULT_TABLE_SUFFIX.to_string(),
            partitions: None,
            mem_budget_mb: None,
            allow_mutable_fkeys: false,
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
    Ok(TempEventTables { materialized, _temp_dir: temp_dir })
}

pub fn materialize_event_tables(
    config: &GraphConfig,
    spec: &HistorySpec,
    output_dir: &Path,
    options: &EventTableOptions,
) -> Result<MaterializedEventTables> {
    ensure!(!options.table_suffix.trim().is_empty(), "event table suffix cannot be empty");
    ensure!(
        !(options.allow_mutable_fkeys && options.layout == EventTableLayout::Sparse),
        "allow_mutable_fkeys requires layout='forward_filled' (sparse ticks leave unedited FK columns null)"
    );
    ensure!(config.timestamp_unit.is_index_clock(), "{:?} is not an index clock", config.timestamp_unit);

    let mut gate_report = VersionsReport::new(String::new());
    let (plans, audit_tasks) = prescan(config, spec, options, &mut gate_report)?;
    if gate_report.status == VersionsStatus::Refused {
        return Err(VersionsGateError(gate_report).into());
    }
    if plans.is_empty() {
        return Ok(MaterializedEventTables {
            config: config.clone(),
            report: EventTableReport { status: VersionsStatus::Ok, tables: BTreeMap::new(), refusals: BTreeMap::new() },
        });
    }

    let workers = crate::effective_parallelism().clamp(2, 64);
    let num_buckets = choose_num_buckets(options, &plans, &audit_tasks, workers);
    let mem_budget_bytes = options.mem_budget_mb.unwrap_or(512).max(1) * 1024 * 1024;
    let base_buf_cap =
        (mem_budget_bytes / (2 * workers * num_buckets).max(1)).clamp(4 * 1024, 64 * 1024);
    let audit_buf_cap = (mem_budget_bytes / (2 * workers * num_buckets * plans.len().max(1)).max(1))
        .clamp(4 * 1024, 64 * 1024);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .context("build event-table rayon thread pool")?;

    let stage_parent = output_dir.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(stage_parent)
        .with_context(|| format!("create parent directory {}", stage_parent.display()))?;
    let spill_dir = TempDir::new_in(stage_parent).context("create event-table spill dir")?;
    let out_stage = TempDir::new_in(stage_parent).context("create event-table output stage dir")?;
    for (t_idx, plan) in plans.iter().enumerate() {
        fs::create_dir_all(spill_dir.path().join(format!("t{t_idx}")))?;
        fs::create_dir_all(out_stage.path().join(&plan.event_table_name))?;
    }

    let mut audit_pass = pool.install(|| {
        run_audit_pass(
            config.timestamp_unit, &plans, &audit_tasks, spill_dir.path(), num_buckets, audit_buf_cap,
        )
    })?;
    merge_refusals(&mut gate_report, audit_pass.refusals);

    let mut base_streams_per_table = Vec::with_capacity(plans.len());
    let mut base_row_counts = Vec::with_capacity(plans.len());
    for (t_idx, plan) in plans.iter().enumerate() {
        let bp = pool.install(|| {
            run_base_pass(t_idx, plan, spill_dir.path(), num_buckets, base_buf_cap)
        })?;
        merge_refusals(&mut gate_report, bp.refusals);
        base_streams_per_table.push(bp.streams);
        base_row_counts.push(bp.base_rows);
    }
    if gate_report.status == VersionsStatus::Refused {
        return Err(VersionsGateError(gate_report).into());
    }

    let max_p2 = workers.min(num_buckets).max(1);
    let (pass2_workers, per_worker_budget) = if mem_budget_bytes < 16 * 1024 * 1024 {
        let pw = (mem_budget_bytes / (4 * 1024 * 1024)).clamp(1, max_p2);
        let budget = (mem_budget_bytes / pw).max(256 * 1024);
        (pw, budget)
    } else {
        let pw = (mem_budget_bytes / (16 * 1024 * 1024)).clamp(1, max_p2);
        let budget = (mem_budget_bytes / pw).max(16 * 1024 * 1024);
        (pw, budget)
    };
    let explicit_partitions = options.partitions.is_some();
    let run_seq = AtomicU64::new(0);

    let mut updated_config = config.clone();
    let mut summaries = BTreeMap::new();
    let mut staged_tables = Vec::new();

    for (t_idx, plan) in plans.iter().enumerate() {
        let timeless_v0_ts = compute_timeless_v0_timestamp(plan.event_time_unit, audit_pass.min_tick[t_idx])?;
        let table_spill = spill_dir.path().join(format!("t{t_idx}"));
        let stage_out = out_stage.path().join(&plan.event_table_name);
        let final_out = output_dir.join(&plan.event_table_name);
        let ctx = MergeCtx {
            plan,
            spill_dir: &table_spill,
            run_seq: &run_seq,
            stage_out: &stage_out,
            final_out: &final_out,
            clock: config.timestamp_unit,
            timeless_v0_ts,
            layout: options.layout,
            base_state: options.base_state,
            per_worker_budget,
            explicit_partitions,
        };
        let bucket_inputs: Vec<Mutex<Option<BucketStreams>>> =
            base_streams_per_table[t_idx]
                .iter_mut()
                .zip(audit_pass.streams[t_idx].iter_mut())
                .map(|(bs, as_)| Mutex::new(Some((bs.take(), as_.take()))))
                .collect();
        let next_bucket = AtomicUsize::new(0);
        let worker_results: Vec<Result<WorkerResult>> = pool.install(|| {
            (0..pass2_workers)
                .into_par_iter()
                .map(|w| run_pass2_worker(w, &ctx, &bucket_inputs, &next_bucket))
                .collect()
        });

        let (mut indexed_paths, mut total_event_rows, mut total_versioned_nodes) = (Vec::new(), 0u64, 0u64);
        for res in worker_results {
            let wr = res?;
            merge_refusals(&mut gate_report, wr.refusals);
            indexed_paths.extend(wr.paths);
            total_event_rows += wr.event_rows;
            total_versioned_nodes += wr.versioned_nodes;
        }
        if gate_report.status == VersionsStatus::Refused { continue; }

        indexed_paths.sort_unstable_by_key(|(b, _)| *b);
        let mut final_paths: Vec<String> = indexed_paths.into_iter().map(|(_, p)| p).collect();
        if final_paths.is_empty() {
            let props = WriterProperties::builder().set_compression(Compression::SNAPPY).build();
            ArrowWriter::try_new(File::create(stage_out.join("part-00000.parquet"))?, plan.output_schema.clone(), Some(props))?
                .close()?;
            final_paths.push(final_out.join("part-00000.parquet").to_string_lossy().into_owned());
        }

        let mutated_columns: Vec<String> = plan.mut_col_indices.iter().map(|&i| plan.table.columns[i].name.clone()).collect();
        let mut moved_fkeys = Vec::new();
        if let Some(base_mut) = updated_config.tables.iter_mut().find(|t| t.name == plan.table.name) {
            let mut_set: HashSet<&str> = mutated_columns.iter().map(String::as_str).collect();
            base_mut.columns.retain(|c| !mut_set.contains(c.name.as_str()));
            let (moved, kept): (Vec<FKeySpec>, Vec<FKeySpec>) = base_mut
                .fkeys
                .drain(..)
                .partition(|fk| mut_set.contains(fk.src_column.as_str()));
            base_mut.fkeys = kept;
            moved_fkeys = moved;
        }
        updated_config.tables.push(build_event_table_spec(
            plan,
            config.timestamp_unit,
            final_paths.clone(),
            moved_fkeys,
        ));
        gate_report.tables.insert(
            plan.table.name.clone(),
            TableCounts { changes: audit_pass.changes[t_idx], nodes: total_versioned_nodes },
        );
        summaries.insert(
            plan.table.name.clone(),
            EventTableSummary {
                event_table: plan.event_table_name.clone(),
                layout: options.layout,
                paths: final_paths,
                mutated_columns,
                base_rows: base_row_counts[t_idx],
                changes: audit_pass.changes[t_idx],
                event_rows: total_event_rows,
                versioned_nodes: total_versioned_nodes,
                v0_timestamp: plan.create_idx.is_none().then_some(timeless_v0_ts),
                timestamp_unit: plan.event_time_unit.token().to_string(),
            },
        );
        staged_tables.push((stage_out, final_out));
    }

    if gate_report.status == VersionsStatus::Refused {
        return Err(VersionsGateError(gate_report).into());
    }

    fs::create_dir_all(output_dir)
        .with_context(|| format!("create event tables output dir {}", output_dir.display()))?;
    for (staged, final_dir) in staged_tables {
        if final_dir.exists() {
            fs::remove_dir_all(&final_dir).with_context(|| format!("replace existing {}", final_dir.display()))?;
        }
        fs::rename(&staged, &final_dir)
            .with_context(|| format!("commit event table {} -> {}", staged.display(), final_dir.display()))?;
    }
    updated_config.validate().context("validate rewritten GraphConfig for event_table mode")?;

    Ok(MaterializedEventTables {
        config: updated_config,
        report: EventTableReport { status: VersionsStatus::Ok, tables: summaries, refusals: BTreeMap::new() },
    })
}

#[derive(Clone)]
struct AuditCols {
    table_col: Option<String>,
    key: String,
    column: String,
    old_value: String,
    new_value: String,
    changed_at: String,
}

impl AuditCols {
    fn from_per_table(a: &AuditLogSpec) -> Self {
        Self {
            table_col: a.table.clone(), key: a.key.clone(), column: a.column.clone(),
            old_value: a.old_value.clone(), new_value: a.new_value.clone(), changed_at: a.changed_at.clone(),
        }
    }
    fn from_unified(a: &UnifiedAuditLogSpec) -> Self {
        Self {
            table_col: Some(a.table_column.clone()), key: a.key.clone(), column: a.column.clone(),
            old_value: a.old_value.clone(), new_value: a.new_value.clone(), changed_at: a.changed_at.clone(),
        }
    }
    fn required_names(&self) -> Vec<&str> {
        let mut names = vec![&*self.key, &*self.changed_at, &*self.column, &*self.old_value, &*self.new_value];
        if let Some(tc) = &self.table_col { names.push(tc); }
        names
    }
}

struct AuditRgTask {
    path: String,
    rg_idx: usize,
    base_row_order: u64,
    fixed_table_idx: Option<usize>,
    cols: AuditCols,
}

struct BaseRgTask { path: String, rg_idx: usize }

struct TablePlan<'a> {
    table: &'a TableSpec,
    pk_idx: usize,
    create_idx: Option<usize>,
    event_table_name: String,
    event_time_col: String,
    event_time_unit: TimestampUnit,
    mut_col_indices: Vec<usize>,
    col_idx_to_mut_pos: HashMap<usize, usize>,
    col_name_to_idx: HashMap<String, usize>,
    mut_specs: Vec<ColumnSpec>,
    pk_hint: RowAccessHints,
    proj_table_indices: Vec<usize>,
    proj_hints: Vec<RowAccessHints>,
    create_proj_pos: Option<usize>,
    mut_hints: Vec<RowAccessHints>,
    decimal_meta: Vec<Option<(u8, i8)>>,
    output_schema: Arc<Schema>,
    base_tasks: Vec<BaseRgTask>,
}

fn check_table_eligible<'a>(
    name: &str,
    config: &'a GraphConfig,
) -> std::result::Result<(&'a TableSpec, usize), (&'static str, String)> {
    let Some(table) = config.tables.iter().find(|t| t.name == name) else {
        return Err((reasons::UNKNOWN_TABLE, format!("the config has no table {name}")));
    };
    if table.edge_table.is_some() {
        return Err((reasons::EDGE_TABLE, format!("{name} is an edge table")));
    }
    let pk_idx = table.primary_key.as_ref()
        .and_then(|pk| table.columns.iter().position(|c| &c.name == pk))
        .ok_or_else(|| (reasons::NO_PK_MAP, format!("{name} has no primary key")))?;
    let pk = &table.columns[pk_idx];
    if matches!(pk.ingested_dtype, IngestedType::Float32 | IngestedType::Float64) {
        return Err((reasons::FLOAT_PK, format!("primary key {} is {:?}", pk.name, pk.ingested_dtype)));
    }
    Ok((table, pk_idx))
}

fn open_rg_reader(path: &str, col_names: &[&str], rg_idx: usize) -> Result<ParquetRecordBatchReader> {
    let file = File::open(path).with_context(|| format!("open parquet {path}"))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).with_context(|| format!("read parquet {path}"))?;
    let schema = builder.schema();
    let mut roots: Vec<usize> = col_names
        .iter()
        .map(|n| schema.index_of(n).map_err(|_| anyhow!("parquet {path} has no column {n}")))
        .collect::<Result<_>>()?;
    roots.sort_unstable();
    roots.dedup();
    let mask = ProjectionMask::roots(builder.parquet_schema(), roots);
    Ok(builder.with_projection(mask).with_row_groups(vec![rg_idx]).build()?)
}

fn inspect_audit_files(paths: &[String], cols: &AuditCols) -> Result<Vec<AuditRgTask>> {
    let (mut tasks, mut base_row_order) = (Vec::new(), 0u64);
    let required = cols.required_names();
    for path in paths {
        let builder = ParquetRecordBatchReaderBuilder::try_new(
            File::open(path).with_context(|| format!("open audit log {path}"))?,
        )
        .with_context(|| format!("read audit log {path}"))?;
        let schema = builder.schema();
        for name in &required {
            schema.index_of(name).map_err(|_| anyhow!("audit log {path} has no column {name}"))?;
        }
        for (rg_idx, rg) in builder.metadata().row_groups().iter().enumerate() {
            let rows = rg.num_rows() as u64;
            if rows > 0 {
                tasks.push(AuditRgTask { path: path.clone(), rg_idx, base_row_order, fixed_table_idx: None, cols: cols.clone() });
                base_row_order += rows;
            }
        }
    }
    Ok(tasks)
}

type TableColCounts = BTreeMap<Option<String>, HashMap<Option<String>, u64>>;

fn prescan_rg_columns(task: &AuditRgTask) -> Result<TableColCounts> {
    let mut proj = vec![task.cols.column.as_str()];
    if let Some(tc) = &task.cols.table_col { proj.push(tc.as_str()); }
    let reader = open_rg_reader(&task.path, &proj, task.rg_idx)?;
    let mut by_table: HashMap<String, (u64, HashMap<String, u64>)> = HashMap::new();
    let mut null_table: (u64, HashMap<String, u64>) = (0, HashMap::new());
    for batch in reader {
        let batch = batch.with_context(|| format!("read audit log {}", task.path))?;
        let col_arr = batch.column_by_name(&task.cols.column).ok_or_else(|| anyhow!("missing {}", task.cols.column))?;
        let tbl_arr = task.cols.table_col.as_ref().map(|tc| batch.column_by_name(tc).ok_or_else(|| anyhow!("missing {tc}"))).transpose()?;
        for row in 0..batch.num_rows() {
            let t_key = tbl_arr.map(|a| str_at(a, row)).transpose()?.flatten();
            let c_key = str_at(col_arr, row).with_context(|| format!("audit log {} column {}", task.path, task.cols.column))?;
            let (null_col_cnt, cmap) = match t_key {
                None => &mut null_table,
                Some(t) => {
                    if !by_table.contains_key(t) {
                        by_table.insert(t.to_string(), (0, HashMap::new()));
                    }
                    by_table.get_mut(t).unwrap()
                }
            };
            match c_key {
                None => *null_col_cnt += 1,
                Some(c) => {
                    if let Some(cnt) = cmap.get_mut(c) {
                        *cnt += 1;
                    } else {
                        cmap.insert(c.to_string(), 1);
                    }
                }
            }
        }
    }
    let into_opt_map = |(null_cnt, cmap): (u64, HashMap<String, u64>)| {
        let mut m: HashMap<Option<String>, u64> = HashMap::with_capacity(cmap.len() + usize::from(null_cnt > 0));
        if null_cnt > 0 { m.insert(None, null_cnt); }
        for (c, cnt) in cmap { m.insert(Some(c), cnt); }
        m
    };
    let mut out: TableColCounts = BTreeMap::new();
    if null_table.0 > 0 || !null_table.1.is_empty() {
        out.insert(None, into_opt_map(null_table));
    }
    for (t, entry) in by_table {
        out.insert(Some(t), into_opt_map(entry));
    }
    Ok(out)
}

fn prescan<'a>(
    config: &'a GraphConfig,
    spec: &'a HistorySpec,
    options: &EventTableOptions,
    report: &mut VersionsReport,
) -> Result<(Vec<TablePlan<'a>>, Vec<AuditRgTask>)> {
    let mut existing_ci: HashSet<String> = config.tables.iter().map(|t| t.name.to_lowercase()).collect();
    struct Discovered<'a> {
        table: &'a TableSpec,
        pk_idx: usize,
        col_counts: HashMap<Option<String>, u64>,
        changed_at_col: String,
        raw_tasks: Vec<AuditRgTask>,
    }

    let mut discovered: Vec<Discovered<'a>> = Vec::new();
    let mut shared_tasks: Vec<AuditRgTask> = Vec::new();

    if let Some(unified) = &spec.audit_log {
        let cols = AuditCols::from_unified(unified);
        let tasks = inspect_audit_files(&unified.paths, &cols)?;
        let per_rg: Vec<_> = tasks.par_iter().map(prescan_rg_columns).collect();
        let mut by_table: TableColCounts = BTreeMap::new();
        for res in per_rg {
            for (t, cmap) in res? {
                let entry = by_table.entry(t).or_default();
                for (c, cnt) in cmap { *entry.entry(c).or_default() += cnt; }
            }
        }
        for (opt_name, col_counts) in by_table {
            let row_count: u64 = col_counts.values().sum();
            let Some(name) = opt_name else {
                if !unified.ignore_unknown_tables {
                    refuse_n(report, reasons::UNKNOWN_TABLE, row_count, || {
                        table_sample("<null>", "table_column is null".into())
                    });
                }
                continue;
            };
            match check_table_eligible(&name, config) {
                Ok((table, pk_idx)) => discovered.push(Discovered {
                    table, pk_idx, col_counts, changed_at_col: unified.changed_at.clone(), raw_tasks: Vec::new(),
                }),
                Err((reasons::UNKNOWN_TABLE, _)) if unified.ignore_unknown_tables => {}
                Err((reason, detail)) => {
                    refuse_n(report, reason, row_count, || table_sample(&name, detail.clone()));
                }
            }
        }
        shared_tasks = tasks;
    } else {
        let mut checked = Vec::new();
        for (name, history) in &spec.tables {
            match check_config(name, history, config) {
                Ok(ok) => checked.push(ok),
                Err((reason, detail)) => report.refuse(reason, table_sample(name, detail)),
            }
        }
        if report.status == VersionsStatus::Refused {
            return Ok((Vec::new(), Vec::new()));
        }
        // Group entries sharing an identical AuditLogSpec with `table: Some(...)` so the shared
        // file is scanned once (matching #594's gate.rs behavior).
        let mut grouped: Vec<(&AuditLogSpec, Vec<(&TableSpec, usize)>)> = Vec::new();
        for (table, pk_idx, audit) in checked {
            if audit.table.is_some() {
                if let Some((_, members)) = grouped.iter_mut().find(|(a, _)| *a == audit) {
                    members.push((table, pk_idx));
                    continue;
                }
            }
            grouped.push((audit, vec![(table, pk_idx)]));
        }
        for (audit, members) in grouped {
            let cols = AuditCols::from_per_table(audit);
            let tasks = inspect_audit_files(&audit.paths, &cols)?;
            let per_rg: Vec<_> = tasks.par_iter().map(prescan_rg_columns).collect();
            let mut by_table: TableColCounts = BTreeMap::new();
            for res in per_rg {
                for (t, cmap) in res? {
                    let entry = by_table.entry(t).or_default();
                    for (c, cnt) in cmap { *entry.entry(c).or_default() += cnt; }
                }
            }
            if audit.table.is_some() {
                for (table, pk_idx) in members {
                    let col_counts = by_table.remove(&Some(table.name.clone())).unwrap_or_default();
                    discovered.push(Discovered {
                        table, pk_idx, col_counts, changed_at_col: audit.changed_at.clone(), raw_tasks: Vec::new(),
                    });
                }
                shared_tasks.extend(tasks);
            } else {
                let (table, pk_idx) = members[0];
                let mut col_counts: HashMap<Option<String>, u64> = HashMap::new();
                for (_, cmap) in by_table {
                    for (c, cnt) in cmap { *col_counts.entry(c).or_default() += cnt; }
                }
                discovered.push(Discovered {
                    table, pk_idx, col_counts, changed_at_col: audit.changed_at.clone(), raw_tasks: tasks,
                });
            }
        }
    }

    let event_time_unit = clock_to_timestamp_unit(config.timestamp_unit);
    let (mut plans, mut all_audit_tasks) = (Vec::new(), Vec::new());
    for d in discovered {
        let event_table_name = format!("{}{}", d.table.name, options.table_suffix);
        ensure!(existing_ci.insert(event_table_name.to_lowercase()), "generated event table name '{event_table_name}' collides with an existing table in config");
        ensure!(matches!(d.table.source, DataSource::Parquet { .. }), "event_table mode currently requires a local Parquet source for table '{}'", d.table.name);

        let roles = if options.allow_mutable_fkeys {
            config_column_roles_with_fkeys(config, d.table, true)?
        } else {
            config_column_roles(config, d.table)?
        };
        let mut mut_set = BTreeSet::new();
        for (opt_col, &cnt) in &d.col_counts {
            let Some(col_name) = opt_col.as_deref() else {
                refuse_n(report, reasons::NEW_COLUMN, cnt, || make_sample(&d.table.name, None, None, None, "the column name is null".into()));
                continue;
            };
            if let Some(&(reason, role)) = roles.get(col_name) {
                let detail = format!("{col_name} is {role} of table {}", d.table.name);
                refuse_n(report, reason, cnt, || make_sample(&d.table.name, Some(col_name), None, None, detail.clone()));
                continue;
            }
            let Some(col_idx) = d.table.columns.iter().position(|c| c.name == col_name) else {
                let detail = format!("{} has no column {col_name}", d.table.name);
                refuse_n(report, reasons::NEW_COLUMN, cnt, || make_sample(&d.table.name, Some(col_name), None, None, detail.clone()));
                continue;
            };
            mut_set.insert(col_idx);
        }
        if mut_set.is_empty() || report.status == VersionsStatus::Refused { continue; }

        let mut_col_indices: Vec<usize> = mut_set.into_iter().collect();
        let event_time_col = choose_event_time_column(d.table, d.pk_idx, &mut_col_indices, &d.changed_at_col);
        let t_idx = plans.len();
        plans.push(build_table_plan(d.table, d.pk_idx, event_table_name, event_time_col, event_time_unit, mut_col_indices)?);
        for mut task in d.raw_tasks {
            task.fixed_table_idx = Some(t_idx);
            all_audit_tasks.push(task);
        }
    }
    if !plans.is_empty() {
        all_audit_tasks.extend(shared_tasks);
    }
    Ok((plans, all_audit_tasks))
}

fn build_table_plan<'a>(
    table: &'a TableSpec,
    pk_idx: usize,
    event_table_name: String,
    event_time_col: String,
    event_time_unit: TimestampUnit,
    mut_col_indices: Vec<usize>,
) -> Result<TablePlan<'a>> {
    let create_idx = table.create_time.as_ref().and_then(|t| table.columns.iter().position(|c| &c.name == t));
    let table_hints = crate::build_row_access_hints(table);
    let mut proj_table_indices = Vec::with_capacity(2 + mut_col_indices.len());
    proj_table_indices.push(pk_idx);
    proj_table_indices.extend_from_slice(&mut_col_indices);
    let create_proj_pos = create_idx.map(|ci| { proj_table_indices.push(ci); proj_table_indices.len() - 1 });

    let mut decimal_meta = vec![None; mut_col_indices.len()];
    let mut base_tasks = Vec::new();
    for path in table.get_paths() {
        let builder = ParquetRecordBatchReaderBuilder::try_new(
            File::open(path).with_context(|| format!("open base table {} parquet {path}", table.name))?,
        ).with_context(|| format!("read base table {} parquet {path}", table.name))?;
        let schema = builder.schema();
        let root_indices: Vec<usize> = proj_table_indices.iter().map(|&idx| {
            let col = &table.columns[idx];
            let src = col.source_name.as_deref().unwrap_or(&col.name);
            schema.index_of(src).with_context(|| format!("base table {} parquet {path} missing column '{src}'", table.name))
        }).collect::<Result<_>>()?;
        for (m_pos, &col_idx) in mut_col_indices.iter().enumerate() {
            if decimal_meta[m_pos].is_none() {
                let col_spec = &table.columns[col_idx];
                decimal_meta[m_pos] = match schema.field(root_indices[1 + m_pos]).data_type() {
                    DataType::Decimal128(p, s) | DataType::Decimal256(p, s) => Some((*p, *s)),
                    _ => col_spec.precision.map(|p| (p as u8, col_spec.scale.unwrap_or(0) as i8)),
                };
            }
        }
        for (rg_idx, rg) in builder.metadata().row_groups().iter().enumerate() {
            if rg.num_rows() > 0 { base_tasks.push(BaseRgTask { path: path.clone(), rg_idx }); }
        }
    }

    let output_schema = Arc::new(build_event_schema(
        &table.columns[pk_idx], &event_time_col, event_time_unit, table, &mut_col_indices, &decimal_meta,
    ));
    let col_idx_to_mut_pos = mut_col_indices.iter().enumerate().map(|(pos, &idx)| (idx, pos)).collect();
    let col_name_to_idx = mut_col_indices.iter().map(|&idx| (table.columns[idx].name.clone(), idx)).collect();
    let mut_specs = mut_col_indices.iter().map(|&idx| table.columns[idx].clone()).collect();
    let mut mut_hints: Vec<RowAccessHints> = mut_col_indices.iter().map(|&idx| table_hints[idx].clone()).collect();
    for (m_pos, hint) in mut_hints.iter_mut().enumerate() {
        if hint.decimal_scale.is_none() {
            if let Some((_, scale)) = decimal_meta[m_pos] { hint.decimal_scale = Some(i32::from(scale)); }
        }
    }
    let proj_hints = proj_table_indices.iter().map(|&idx| table_hints[idx].clone()).collect();

    Ok(TablePlan {
        table, pk_idx, create_idx, event_table_name, event_time_col, event_time_unit,
        mut_col_indices, col_idx_to_mut_pos, col_name_to_idx, mut_specs,
        pk_hint: table_hints[pk_idx].clone(), proj_table_indices, proj_hints, create_proj_pos,
        mut_hints, decimal_meta, output_schema, base_tasks,
    })
}

fn choose_event_time_column(table: &TableSpec, pk_idx: usize, mut_col_indices: &[usize], preferred: &str) -> String {
    let mut used: HashSet<&str> = mut_col_indices.iter().map(|&i| table.columns[i].name.as_str()).collect();
    used.insert(table.columns[pk_idx].name.as_str());
    for cand in [preferred, "__changed_at", "__event_time", "__kumo_event_time"] {
        if !used.contains(cand) { return cand.to_string(); }
    }
    (0usize..).map(|i| format!("__event_time_{i}")).find(|c| !used.contains(c.as_str())).unwrap()
}

fn choose_num_buckets(
    options: &EventTableOptions,
    plans: &[TablePlan<'_>],
    audit_tasks: &[AuditRgTask],
    workers: usize,
) -> usize {
    if let Some(p) = options.partitions {
        return p.max(1);
    }
    let mut seen_paths: HashSet<&str> = HashSet::new();
    let mut total_bytes: u64 = 0;
    for task in audit_tasks {
        if seen_paths.insert(task.path.as_str()) {
            total_bytes = total_bytes.saturating_add(fs::metadata(&task.path).map_or(0, |m| m.len()));
        }
    }
    for plan in plans {
        for path in plan.table.get_paths() {
            if seen_paths.insert(path.as_str()) {
                total_bytes = total_bytes.saturating_add(fs::metadata(path).map_or(0, |m| m.len()));
            }
        }
    }
    let total_rgs = audit_tasks.len() + plans.iter().map(|p| p.base_tasks.len()).sum::<usize>();
    let max_buckets = (MAX_AUTO_BUCKETS / plans.len().max(1)).clamp(16, MAX_AUTO_BUCKETS);
    let min_buckets = workers.min(total_rgs.max(1)).clamp(1, max_buckets);
    let est_buckets = (total_bytes.saturating_mul(4) / TARGET_BUCKET_RAM_BYTES) as usize;
    est_buckets.clamp(min_buckets, max_buckets)
}

// ---------------------------------------------------------------------------
// Pass 1: Hash-Partitioned Streaming LZ4 Buckets (ZERO Pass-1 Sorting)
// ---------------------------------------------------------------------------

struct SharedBucketStreams {
    dir: PathBuf,
    prefix: &'static str,
    writers: Vec<Mutex<Option<SpillWriter>>>,
}

impl SharedBucketStreams {
    fn new(dir: PathBuf, prefix: &'static str, num_buckets: usize) -> Self {
        Self {
            dir,
            prefix,
            writers: (0..num_buckets).map(|_| Mutex::new(None)).collect(),
        }
    }

    fn bucket_path(&self, bucket: usize) -> PathBuf {
        self.dir.join(format!("{}-b{bucket:05}.bin", self.prefix))
    }

    fn write_chunk(&self, bucket: usize, chunk: &[u8]) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        let mut guard = self.writers[bucket].lock();
        let writer = match guard.as_mut() {
            Some(w) => w,
            None => {
                let path = self.bucket_path(bucket);
                guard.insert(open_spill_writer(&path, BUCKET_WRITE_BUF_BYTES)?)
            }
        };
        writer.write_all(chunk)?;
        Ok(())
    }

    fn finish(self) -> Result<Vec<Option<PathBuf>>> {
        let Self { dir, prefix, writers } = self;
        let mut paths = Vec::with_capacity(writers.len());
        for (b, mutex) in writers.into_iter().enumerate() {
            if let Some(writer) = mutex.into_inner() {
                finish_spill_writer(writer)?;
                paths.push(Some(dir.join(format!("{prefix}-b{b:05}.bin"))));
            } else {
                paths.push(None);
            }
        }
        Ok(paths)
    }
}

struct AuditPassOut {
    streams: Vec<Vec<Option<PathBuf>>>,
    min_tick: Vec<Option<i64>>,
    changes: Vec<u64>,
    refusals: BTreeMap<String, RefusalGroup>,
}

struct AuditWorker {
    accesses: Vec<RowAccess<'static>>,
    staging: Vec<Vec<Vec<u8>>>,
    min_tick: Vec<Option<i64>>,
    changes: Vec<u64>,
    refusals: BTreeMap<String, RefusalGroup>,
    key_buf: Vec<u8>,
}

fn run_audit_pass(
    clock: TimeUnit,
    plans: &[TablePlan<'_>],
    tasks: &[AuditRgTask],
    spill_dir: &Path,
    num_buckets: usize,
    buf_cap: usize,
) -> Result<AuditPassOut> {
    let table_name_to_idx: HashMap<&str, usize> = plans.iter().enumerate().map(|(i, p)| (p.table.name.as_str(), i)).collect();
    let num_tables = plans.len();
    let streams: Vec<SharedBucketStreams> = (0..num_tables)
        .map(|t| SharedBucketStreams::new(spill_dir.join(format!("t{t}")), "audit", num_buckets))
        .collect();
    let shared = Mutex::new((
        vec![None; num_tables],
        vec![0u64; num_tables],
        BTreeMap::<String, RefusalGroup>::new(),
    ));

    tasks.par_iter().try_fold(
        || AuditWorker {
            accesses: plans.iter().map(|p| {
                let mut hints = vec![RowAccessHints::default(); 5];
                hints[0] = p.pk_hint.clone();
                RowAccess::new(hints, RowAccessStats::new(None)).with_clock(TimeUnit::Nanoseconds)
            }).collect(),
            staging: (0..num_tables)
                .map(|_| (0..num_buckets).map(|_| Vec::new()).collect())
                .collect(),
            min_tick: vec![None; num_tables],
            changes: vec![0; num_tables],
            refusals: BTreeMap::new(),
            key_buf: Vec::new(),
        },
        |mut st, task| -> Result<AuditWorker> {
            let req = task.cols.required_names();
            let reader = open_rg_reader(&task.path, &req, task.rg_idx)?;
            let mut row_order = task.base_row_order;
            for batch in reader {
                let batch = batch.with_context(|| format!("read audit log {}", task.path))?;
                let arrays: Vec<ArrayRef> = [&task.cols.key, &task.cols.changed_at, &task.cols.column, &task.cols.old_value, &task.cols.new_value]
                    .iter()
                    .map(|n| batch.column_by_name(n).cloned().ok_or_else(|| anyhow!("missing column {n}")))
                    .collect::<Result<_>>()?;
                let tbl_arr = task.cols.table_col.as_ref()
                    .map(|n| batch.column_by_name(n).cloned().ok_or_else(|| anyhow!("missing column {n}")))
                    .transpose()?;
                if let Some(t_idx) = task.fixed_table_idx {
                    st.accesses[t_idx].set_cols(&arrays);
                } else {
                    for acc in &mut st.accesses { acc.set_cols(&arrays); }
                }

                for row in 0..batch.num_rows() {
                    let cur_order = row_order;
                    row_order += 1;
                    let t_idx = match task.fixed_table_idx {
                        Some(idx) => idx,
                        None => {
                            let Some(tname) = tbl_arr.as_ref().and_then(|a| str_at(a, row).ok().flatten()) else { continue };
                            let Some(&idx) = table_name_to_idx.get(tname) else { continue };
                            idx
                        }
                    };

                    let plan = &plans[t_idx];
                    let pk_spec = &plan.table.columns[plan.pk_idx];
                    let acc = &mut st.accesses[t_idx];
                    acc.set_row(row);

                    let column = str_at(&arrays[2], row)?;
                    let old_value = str_at(&arrays[3], row)?;
                    let new_value = str_at(&arrays[4], row)?;
                    let key_text = || cell_text(&arrays[0], row);
                    let ts_text = || cell_text(&arrays[1], row);

                    if is_null(&arrays[0], row) {
                        record_refusal(&mut st.refusals, reasons::NEW_ROW, make_sample(&plan.table.name, column, key_text(), ts_text(), "the key is null".into()));
                        continue;
                    }
                    let key_ok = crate::key_from_access_into_buf(acc, 0, pk_spec, &pk_spec.ingested_dtype, &mut st.key_buf).is_ok();
                    if !key_ok {
                        record_refusal(&mut st.refusals, reasons::UNPARSABLE, make_sample(&plan.table.name, column, key_text(), ts_text(), format!("the key does not parse as {:?}", pk_spec.ingested_dtype)));
                        continue;
                    }
                    let Some(col_idx) = column.and_then(|c| plan.col_name_to_idx.get(c).copied()) else { continue };
                    let Some(raw_ts_ns) = changed_at_nanos(acc, row) else {
                        record_refusal(&mut st.refusals, reasons::UNPARSABLE, make_sample(&plan.table.name, column, key_text(), ts_text(), "changed_at is null or does not parse as a time".into()));
                        continue;
                    };
                    let Some(tick) = ceil_ticks(raw_ts_ns, clock) else {
                        record_refusal(&mut st.refusals, reasons::UNPARSABLE, make_sample(&plan.table.name, column, key_text(), ts_text(), "changed_at is outside the index clock".into()));
                        continue;
                    };

                    st.min_tick[t_idx] = Some(st.min_tick[t_idx].map_or(tick, |p| p.min(tick)));
                    st.changes[t_idx] += 1;
                    let bucket = (gxhash::gxhash64(&st.key_buf, 0) as usize) % num_buckets;
                    let buf = &mut st.staging[t_idx][bucket];
                    AuditRec::write_parts_bin(
                        buf,
                        &st.key_buf,
                        col_idx as u32,
                        raw_ts_ns,
                        cur_order,
                        old_value,
                        new_value,
                    )?;
                    if buf.len() >= buf_cap {
                        streams[t_idx].write_chunk(bucket, buf)?;
                        buf.clear();
                    }
                }
            }
            Ok(st)
        },
    )
    .try_for_each(|res| -> Result<()> {
        let mut st = res?;
        for (t, buckets) in st.staging.iter_mut().enumerate() {
            for (b, buf) in buckets.iter_mut().enumerate() {
                if !buf.is_empty() {
                    streams[t].write_chunk(b, buf)?;
                    buf.clear();
                }
            }
        }
        let mut out = shared.lock();
        for t in 0..num_tables {
            if let Some(tk) = st.min_tick[t] {
                out.0[t] = Some(out.0[t].map_or(tk, |p: i64| p.min(tk)));
            }
            out.1[t] += st.changes[t];
        }
        merge_refusal_maps(&mut out.2, st.refusals);
        Ok(())
    })?;

    let stream_paths = streams
        .into_iter()
        .map(SharedBucketStreams::finish)
        .collect::<Result<Vec<_>>>()?;
    let (min_tick, changes, refusals) = shared.into_inner();
    Ok(AuditPassOut { streams: stream_paths, min_tick, changes, refusals })
}

struct BasePassOut {
    streams: Vec<Option<PathBuf>>,
    base_rows: u64,
    refusals: BTreeMap<String, RefusalGroup>,
}

struct BaseWorker {
    access: RowAccess<'static>,
    staging: Vec<Vec<u8>>,
    base_rows: u64,
    refusals: BTreeMap<String, RefusalGroup>,
    key_buf: Vec<u8>,
    values: Vec<CellValue>,
}

fn run_base_pass(
    t_idx: usize,
    plan: &TablePlan<'_>,
    spill_dir: &Path,
    num_buckets: usize,
    buf_cap: usize,
) -> Result<BasePassOut> {
    let pk_spec = &plan.table.columns[plan.pk_idx];
    let src_names: Vec<&str> = plan.proj_table_indices.iter()
        .map(|&idx| plan.table.columns[idx].source_name.as_deref().unwrap_or(&plan.table.columns[idx].name))
        .collect();
    let streams = SharedBucketStreams::new(spill_dir.join(format!("t{t_idx}")), "base", num_buckets);
    let shared = Mutex::new((0u64, BTreeMap::<String, RefusalGroup>::new()));

    plan.base_tasks.par_iter().try_fold(
        || BaseWorker {
            access: RowAccess::new(plan.proj_hints.clone(), RowAccessStats::new(None)).with_clock(TimeUnit::Nanoseconds),
            staging: (0..num_buckets).map(|_| Vec::new()).collect(),
            base_rows: 0,
            refusals: BTreeMap::new(),
            key_buf: Vec::new(),
            values: Vec::with_capacity(plan.mut_col_indices.len()),
        },
        |mut st, task| -> Result<BaseWorker> {
            let reader = open_rg_reader(&task.path, &src_names, task.rg_idx)?;
            for batch in reader {
                let batch = batch.with_context(|| format!("read batch from {}", task.path))?;
                let arrays: Vec<ArrayRef> = src_names.iter()
                    .map(|n| batch.column_by_name(n).cloned().ok_or_else(|| anyhow!("projected column '{n}' missing")))
                    .collect::<Result<_>>()?;
                st.access.set_cols(&arrays);
                for row in 0..batch.num_rows() {
                    st.access.set_row(row);
                    if is_null(st.access.array(0)?, row) {
                        record_refusal(&mut st.refusals, reasons::UNPARSABLE, make_sample(&plan.table.name, Some(&pk_spec.name), None, None, "base row has null primary key".into()));
                        continue;
                    }
                    let key_ok = crate::key_from_access_into_buf(&mut st.access, 0, pk_spec, &pk_spec.ingested_dtype, &mut st.key_buf)
                        .ok()
                        .and_then(|()| crate::read_key_from_buf_for_type(&mut st.key_buf.as_slice(), &pk_spec.ingested_dtype).ok())
                        .is_some();
                    let pk_val = if key_ok {
                        read_cell_value(&mut st.access, 0, pk_spec).ok().filter(|v| !matches!(v, CellValue::Null))
                    } else {
                        None
                    };
                    let Some(pk_val) = pk_val else {
                        let key_text = cell_text(st.access.array(0)?, row);
                        record_refusal(
                            &mut st.refusals,
                            reasons::UNPARSABLE,
                            make_sample(&plan.table.name, Some(&pk_spec.name), key_text, None, format!("base primary key does not parse as {:?}", pk_spec.ingested_dtype)),
                        );
                        continue;
                    };
                    st.values.clear();
                    for (m_pos, &col_idx) in plan.mut_col_indices.iter().enumerate() {
                        st.values.push(read_cell_value(&mut st.access, 1 + m_pos, &plan.table.columns[col_idx])?);
                    }
                    let create_time_ns = plan.create_proj_pos.and_then(|c| {
                        timestamp_ns_at(&st.access, c, row)
                            .or_else(|| st.access.get_timestamp(c).ok().flatten().map(i128::from))
                            .or_else(|| st.access.get_date(c).ok().flatten().map(|d| i128::from(d) * 86_400_000_000_000))
                    });
                    let bucket = (gxhash::gxhash64(&st.key_buf, 0) as usize) % num_buckets;
                    st.base_rows += 1;
                    let buf = &mut st.staging[bucket];
                    BaseRec::write_parts_bin(buf, &st.key_buf, &pk_val, create_time_ns, &st.values)?;
                    if buf.len() >= buf_cap {
                        streams.write_chunk(bucket, buf)?;
                        buf.clear();
                    }
                }
            }
            Ok(st)
        },
    )
    .try_for_each(|res| -> Result<()> {
        let mut st = res?;
        for (b, buf) in st.staging.iter_mut().enumerate() {
            if !buf.is_empty() {
                streams.write_chunk(b, buf)?;
                buf.clear();
            }
        }
        let mut out = shared.lock();
        out.0 += st.base_rows;
        merge_refusal_maps(&mut out.1, st.refusals);
        Ok(())
    })?;

    let stream_paths = streams.finish()?;
    let (base_rows, refusals) = shared.into_inner();
    Ok(BasePassOut { streams: stream_paths, base_rows, refusals })
}

// ---------------------------------------------------------------------------
// Pass 2: In-Memory Bucket Sort + External-Sort Fallback -> Event Shards
// ---------------------------------------------------------------------------

trait SpillRecord: Sized {
    fn cmp_key(&self, other: &Self) -> Ordering;
    fn approx_bytes(&self) -> usize;
    fn write_bin<W: Write>(&self, w: &mut W) -> io::Result<()>;
    fn read_bin<R: Read>(r: &mut R, clock: TimeUnit) -> io::Result<Option<Self>>;
}

impl SpillRecord for BaseRec {
    fn cmp_key(&self, other: &Self) -> Ordering { BaseRec::cmp_key(self, other) }
    fn approx_bytes(&self) -> usize { BaseRec::approx_bytes(self) }
    fn write_bin<W: Write>(&self, w: &mut W) -> io::Result<()> { BaseRec::write_bin(self, w) }
    fn read_bin<R: Read>(r: &mut R, _clock: TimeUnit) -> io::Result<Option<Self>> { BaseRec::read_bin(r) }
}

impl SpillRecord for AuditRec {
    fn cmp_key(&self, other: &Self) -> Ordering { AuditRec::cmp_key(self, other) }
    fn approx_bytes(&self) -> usize { AuditRec::approx_bytes(self) }
    fn write_bin<W: Write>(&self, w: &mut W) -> io::Result<()> { AuditRec::write_bin(self, w) }
    fn read_bin<R: Read>(r: &mut R, clock: TimeUnit) -> io::Result<Option<Self>> { AuditRec::read_bin(r, clock) }
}

struct HeapEntry<T> { item: T, run_idx: usize }
impl<T: SpillRecord> PartialEq for HeapEntry<T> {
    fn eq(&self, o: &Self) -> bool { self.item.cmp_key(&o.item) == Ordering::Equal && self.run_idx == o.run_idx }
}
impl<T: SpillRecord> Eq for HeapEntry<T> {}
impl<T: SpillRecord> PartialOrd for HeapEntry<T> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) }
}
impl<T: SpillRecord> Ord for HeapEntry<T> {
    fn cmp(&self, o: &Self) -> Ordering {
        o.item.cmp_key(&self.item).then_with(|| o.run_idx.cmp(&self.run_idx)) // min-heap
    }
}

struct KWayMerge<T: SpillRecord> {
    readers: Vec<SpillReader>,
    run_paths: Vec<PathBuf>,
    delete_on_drop: bool,
    clock: TimeUnit,
    heap: BinaryHeap<HeapEntry<T>>,
    peeked: Option<T>,
}

impl<T: SpillRecord> KWayMerge<T> {
    fn open(paths: &[PathBuf], clock: TimeUnit, delete_on_drop: bool) -> Result<Self> {
        let (mut readers, mut heap) = (Vec::with_capacity(paths.len()), BinaryHeap::with_capacity(paths.len()));
        for (run_idx, p) in paths.iter().enumerate() {
            let mut r = open_spill_reader(p)?;
            if let Some(item) = T::read_bin(&mut r, clock)? { heap.push(HeapEntry { item, run_idx }); }
            readers.push(r);
        }
        Ok(Self {
            readers,
            run_paths: if delete_on_drop { paths.to_vec() } else { Vec::new() },
            delete_on_drop,
            clock,
            heap,
            peeked: None,
        })
    }
    fn pop_raw(&mut self) -> Result<Option<T>> {
        let Some(top) = self.heap.pop() else { return Ok(None); };
        if let Some(next) = T::read_bin(&mut self.readers[top.run_idx], self.clock)? {
            self.heap.push(HeapEntry { item: next, run_idx: top.run_idx });
        }
        Ok(Some(top.item))
    }
    fn peek(&mut self) -> Result<Option<&T>> {
        if self.peeked.is_none() { self.peeked = self.pop_raw()?; }
        Ok(self.peeked.as_ref())
    }
    fn next(&mut self) -> Result<Option<T>> {
        if let Some(v) = self.peeked.take() { return Ok(Some(v)); }
        self.pop_raw()
    }
}

impl<T: SpillRecord> Drop for KWayMerge<T> {
    fn drop(&mut self) {
        if self.delete_on_drop {
            self.readers.clear();
            for p in &self.run_paths {
                let _ = fs::remove_file(p);
            }
        }
    }
}

enum SortedStream<T: SpillRecord> {
    InMem(std::iter::Peekable<std::vec::IntoIter<T>>),
    External(KWayMerge<T>),
}

impl<T: SpillRecord> SortedStream<T> {
    fn empty() -> Self {
        Self::InMem(Vec::new().into_iter().peekable())
    }
    fn peek(&mut self) -> Result<Option<&T>> {
        match self {
            Self::InMem(iter) => Ok(iter.peek()),
            Self::External(merge) => merge.peek(),
        }
    }
    fn next(&mut self) -> Result<Option<T>> {
        match self {
            Self::InMem(iter) => Ok(iter.next()),
            Self::External(merge) => merge.next(),
        }
    }
}

fn compact_runs<T: SpillRecord>(
    mut runs: Vec<PathBuf>,
    spill_dir: &Path,
    tag: &str,
    bucket: usize,
    run_seq: &AtomicU64,
    clock: TimeUnit,
) -> Result<Vec<PathBuf>> {
    while runs.len() > MAX_MERGE_FANIN {
        let mut next_round = Vec::with_capacity(runs.len().div_ceil(MAX_MERGE_FANIN));
        for chunk in runs.chunks(MAX_MERGE_FANIN) {
            if chunk.len() == 1 {
                next_round.push(chunk[0].clone());
                continue;
            }
            let seq = run_seq.fetch_add(1, AtomicOrdering::Relaxed);
            let out_path = spill_dir.join(format!("{tag}-merge-b{bucket:05}-r{seq:08}.bin"));
            {
                let mut stream = KWayMerge::<T>::open(chunk, clock, false)?;
                let mut w = open_spill_writer(&out_path, SPILL_WRITE_BUF_BYTES)?;
                while let Some(rec) = stream.next()? {
                    rec.write_bin(&mut w)?;
                }
                finish_spill_writer(w)?;
            }
            for consumed in chunk {
                let _ = fs::remove_file(consumed);
            }
            next_round.push(out_path);
        }
        runs = next_round;
    }
    Ok(runs)
}

fn flush_sorted_run<T: SpillRecord>(
    buf: &mut Vec<T>,
    spill_dir: &Path,
    tag: &str,
    bucket: usize,
    run_seq: &AtomicU64,
) -> Result<PathBuf> {
    buf.sort_unstable_by(T::cmp_key);
    let seq = run_seq.fetch_add(1, AtomicOrdering::Relaxed);
    let path = spill_dir.join(format!("{tag}-sort-b{bucket:05}-r{seq:08}.bin"));
    let mut w = open_spill_writer(&path, SPILL_WRITE_BUF_BYTES)?;
    for rec in buf.iter() {
        rec.write_bin(&mut w)?;
    }
    finish_spill_writer(w)?;
    buf.clear();
    Ok(path)
}

fn load_or_external_sort<T: SpillRecord>(
    stream_path: Option<PathBuf>,
    budget_bytes: usize,
    spill_dir: &Path,
    tag: &str,
    bucket: usize,
    run_seq: &AtomicU64,
    clock: TimeUnit,
) -> Result<(SortedStream<T>, usize)> {
    let Some(path) = stream_path else {
        return Ok((SortedStream::empty(), 0));
    };

    let mut reader = open_spill_reader(&path)?;
    let mut buf: Vec<T> = Vec::new();
    let mut buf_bytes = 0usize;
    let mut runs: Vec<PathBuf> = Vec::new();

    while let Some(rec) = T::read_bin(&mut reader, clock)? {
        let rec_bytes = rec.approx_bytes();
        if !buf.is_empty() && buf_bytes + rec_bytes > budget_bytes {
            let run_path = flush_sorted_run(&mut buf, spill_dir, tag, bucket, run_seq)?;
            runs.push(run_path);
            buf_bytes = 0;
        }
        buf_bytes += rec_bytes;
        buf.push(rec);
    }
    drop(reader);
    let _ = fs::remove_file(&path);

    if runs.is_empty() {
        buf.sort_unstable_by(T::cmp_key);
        return Ok((SortedStream::InMem(buf.into_iter().peekable()), buf_bytes));
    }

    if !buf.is_empty() {
        let run_path = flush_sorted_run(&mut buf, spill_dir, tag, bucket, run_seq)?;
        runs.push(run_path);
    }
    drop(buf);

    let runs = compact_runs::<T>(runs, spill_dir, tag, bucket, run_seq, clock)?;
    Ok((SortedStream::External(KWayMerge::open(&runs, clock, true)?), 0))
}

struct MergeCtx<'a> {
    plan: &'a TablePlan<'a>,
    spill_dir: &'a Path,
    run_seq: &'a AtomicU64,
    stage_out: &'a Path,
    final_out: &'a Path,
    clock: TimeUnit,
    timeless_v0_ts: i64,
    layout: EventTableLayout,
    base_state: EventTableBaseState,
    per_worker_budget: usize,
    explicit_partitions: bool,
}

struct ShardWriter {
    stage_path: PathBuf,
    schema: Arc<Schema>,
    writer: Option<ArrowWriter<File>>,
    builder: EventBatchBuilder,
    sparse_row: Vec<CellValue>,
    event_rows: u64,
}

impl ShardWriter {
    fn new(stage_path: PathBuf, plan: &TablePlan<'_>) -> Result<Self> {
        let pk_spec = &plan.table.columns[plan.pk_idx];
        Ok(Self {
            stage_path,
            schema: plan.output_schema.clone(),
            writer: None,
            builder: EventBatchBuilder::new(pk_spec, plan.event_time_unit, &plan.mut_specs, &plan.decimal_meta, plan.output_schema.clone())?,
            sparse_row: vec![CellValue::Null; plan.mut_specs.len()],
            event_rows: 0,
        })
    }

    fn emit(&mut self, pk_val: &CellValue, ts: i64, values: &[CellValue]) -> Result<()> {
        if self.writer.is_none() {
            let props = WriterProperties::builder().set_compression(Compression::SNAPPY).build();
            self.writer = Some(ArrowWriter::try_new(File::create(&self.stage_path)?, self.schema.clone(), Some(props))?);
        }
        self.builder.push_row(pk_val, ts, values)?;
        self.event_rows += 1;
        if self.builder.len() >= WRITE_BATCH_ROWS {
            self.writer.as_mut().unwrap().write(&self.builder.finish_batch()?)?;
        }
        Ok(())
    }

    fn emit_layout(&mut self, layout: EventTableLayout, pk_val: &CellValue, ts: i64, current: &[CellValue], changed: &[bool]) -> Result<()> {
        match layout {
            EventTableLayout::ForwardFilled => self.emit(pk_val, ts, current),
            EventTableLayout::Sparse => {
                for i in 0..current.len() {
                    self.sparse_row[i] = if changed[i] { current[i].clone() } else { CellValue::Null };
                }
                let row = std::mem::take(&mut self.sparse_row);
                let res = self.emit(pk_val, ts, &row);
                self.sparse_row = row;
                res
            }
        }
    }

    fn close(mut self) -> Result<()> {
        if let Some(mut w) = self.writer {
            if self.builder.len() > 0 { w.write(&self.builder.finish_batch()?)?; }
            w.close()?;
        }
        Ok(())
    }

    fn abort(self) {
        drop(self.writer);
        let _ = fs::remove_file(&self.stage_path);
    }
}

struct WorkerResult {
    paths: Vec<(usize, String)>,
    event_rows: u64,
    versioned_nodes: u64,
    refusals: BTreeMap<String, RefusalGroup>,
}

struct Pass2Scratch {
    parse_accesses: Vec<RowAccess<'static>>,
    entity_audits: Vec<AuditRec>,
    parsed_news: Vec<CellValue>,
    seen_cell_time: HashSet<(u32, i128)>,
    changed_in_tick: Vec<bool>,
    refusals: BTreeMap<String, RefusalGroup>,
    versioned_nodes: u64,
}

impl Pass2Scratch {
    fn new(plan: &TablePlan<'_>) -> Self {
        Self {
            parse_accesses: plan.mut_hints.iter()
                .map(|h| RowAccess::new(vec![h.clone()], RowAccessStats::new(None)).with_clock(TimeUnit::Nanoseconds))
                .collect(),
            entity_audits: Vec::new(),
            parsed_news: Vec::new(),
            seen_cell_time: HashSet::new(),
            changed_in_tick: vec![false; plan.mut_specs.len()],
            refusals: BTreeMap::new(),
            versioned_nodes: 0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_cell(
    raw: Option<&str>,
    field_label: &str,
    rec: &AuditRec,
    table_name: &str,
    pk_spec: &ColumnSpec,
    col_spec: &ColumnSpec,
    dec_meta: Option<(u8, i8)>,
    access: &mut RowAccess<'_>,
    refusals: &mut BTreeMap<String, RefusalGroup>,
) -> Option<CellValue> {
    match parse_audit_string(raw, col_spec, dec_meta, access) {
        Ok(v) => Some(v),
        Err(detail) => {
            record_refusal(
                refusals,
                reasons::UNPARSABLE,
                make_sample(
                    table_name,
                    Some(&col_spec.name),
                    format_pk_bytes(&rec.pk_bytes, pk_spec),
                    Some(format_ns(rec.raw_ts_ns)),
                    format!("{field_label}: {detail}"),
                ),
            );
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_chain_val(
    parsed: &CellValue,
    expected: &CellValue,
    label: &str,
    rec: &AuditRec,
    table_name: &str,
    pk_spec: &ColumnSpec,
    col_name: &str,
    refusals: &mut BTreeMap<String, RefusalGroup>,
) -> bool {
    if cell_values_equal(parsed, expected) {
        return true;
    }
    let exp = crate::truncate_sample(&expected.display_short());
    record_refusal(
        refusals,
        reasons::OLD_VALUE_MISMATCH,
        make_sample(
            table_name,
            Some(col_name),
            format_pk_bytes(&rec.pk_bytes, pk_spec),
            Some(format_ns(rec.raw_ts_ns)),
            format!("{label}, {exp}"),
        ),
    );
    false
}

fn run_pass2_worker(
    worker_id: usize,
    ctx: &MergeCtx<'_>,
    bucket_inputs: &[Mutex<Option<BucketStreams>>],
    next_bucket: &AtomicUsize,
) -> Result<WorkerResult> {
    let mut scratch = Pass2Scratch::new(ctx.plan);
    let mut paths = Vec::new();
    let mut event_rows = 0u64;

    if ctx.explicit_partitions {
        loop {
            let b = next_bucket.fetch_add(1, AtomicOrdering::Relaxed);
            if b >= bucket_inputs.len() { break; }
            let (base_path, audit_path) = bucket_inputs[b].lock().take().unwrap();
            if base_path.is_none() && audit_path.is_none() { continue; }
            let part_name = format!("part-{b:05}.parquet");
            let mut shard = ShardWriter::new(ctx.stage_out.join(&part_name), ctx.plan)?;
            merge_join_bucket_into_shard(b, base_path, audit_path, ctx, &mut shard, &mut scratch)?;
            if !scratch.refusals.is_empty() || shard.event_rows == 0 {
                shard.abort();
            } else {
                event_rows += shard.event_rows;
                shard.close()?;
                paths.push((b, ctx.final_out.join(&part_name).to_string_lossy().into_owned()));
            }
        }
    } else {
        let part_name = format!("part-{worker_id:05}.parquet");
        let mut shard = ShardWriter::new(ctx.stage_out.join(&part_name), ctx.plan)?;
        loop {
            let b = next_bucket.fetch_add(1, AtomicOrdering::Relaxed);
            if b >= bucket_inputs.len() { break; }
            let (base_path, audit_path) = bucket_inputs[b].lock().take().unwrap();
            if base_path.is_none() && audit_path.is_none() { continue; }
            merge_join_bucket_into_shard(b, base_path, audit_path, ctx, &mut shard, &mut scratch)?;
        }
        if !scratch.refusals.is_empty() || shard.event_rows == 0 {
            shard.abort();
        } else {
            event_rows = shard.event_rows;
            shard.close()?;
            paths.push((worker_id, ctx.final_out.join(&part_name).to_string_lossy().into_owned()));
        }
    }

    if !scratch.refusals.is_empty() {
        return Ok(WorkerResult { paths: Vec::new(), event_rows: 0, versioned_nodes: 0, refusals: scratch.refusals });
    }
    Ok(WorkerResult { paths, event_rows, versioned_nodes: scratch.versioned_nodes, refusals: scratch.refusals })
}

fn merge_join_bucket_into_shard(
    bucket: usize,
    base_path: Option<PathBuf>,
    audit_path: Option<PathBuf>,
    ctx: &MergeCtx<'_>,
    shard: &mut ShardWriter,
    scratch: &mut Pass2Scratch,
) -> Result<()> {
    let plan = ctx.plan;
    let pk_spec = &plan.table.columns[plan.pk_idx];
    let base_budget = (ctx.per_worker_budget / 2).max(128 * 1024);
    let (mut base_stream, base_ram) = load_or_external_sort::<BaseRec>(
        base_path, base_budget, ctx.spill_dir, "base", bucket, ctx.run_seq, ctx.clock,
    )?;
    let audit_budget = ctx
        .per_worker_budget
        .saturating_sub(base_ram)
        .max(ctx.per_worker_budget / 2)
        .max(128 * 1024);
    let (mut audit_stream, _) = load_or_external_sort::<AuditRec>(
        audit_path, audit_budget, ctx.spill_dir, "audit", bucket, ctx.run_seq, ctx.clock,
    )?;

    while let Some(base) = base_stream.next()? {
        while let Some(a) = audit_stream.peek()? {
            if &*a.pk_bytes >= base.pk_bytes.as_slice() { break; }
            record_new_row(&mut scratch.refusals, plan, &audit_stream.next()?.unwrap());
        }

        let mut is_dup = false;
        while let Some(nb) = base_stream.peek()? {
            if nb.pk_bytes.as_slice() != base.pk_bytes.as_slice() { break; }
            let dup = base_stream.next()?.unwrap();
            is_dup = true;
            record_refusal(&mut scratch.refusals, reasons::DUPLICATE_PKS, make_sample(&plan.table.name, Some(&pk_spec.name), Some(dup.pk_val.display_short()), None, "duplicate primary key in base table".into()));
        }

        scratch.entity_audits.clear();
        while let Some(a) = audit_stream.peek()? {
            if &*a.pk_bytes != base.pk_bytes.as_slice() { break; }
            scratch.entity_audits.push(audit_stream.next()?.unwrap());
        }
        if is_dup { continue; }

        let create_tick = base
            .create_time_ns
            .map(|ns| floor_ticks(ns, ctx.clock).context("base row create_time overflows index clock"))
            .transpose()?;
        scratch.seen_cell_time.clear();
        let mut entity_ok = true;
        for rec in &scratch.entity_audits {
            let col_name = &plan.mut_specs[plan.col_idx_to_mut_pos[&(rec.col_idx as usize)]].name;
            if let Some(create_ns) = base.create_time_ns {
                let tick_bad = create_tick.is_some_and(|ct| rec.tick <= ct);
                if tick_bad || rec.raw_ts_ns <= create_ns {
                    let detail = if tick_bad {
                        format!("change tick {} is not after create tick {}", rec.tick, create_tick.unwrap())
                    } else {
                        "change timestamp is not after create_time".into()
                    };
                    record_refusal(&mut scratch.refusals, reasons::NOT_AFTER_CREATE_TIME, make_sample(&plan.table.name, Some(col_name), format_pk_bytes(&rec.pk_bytes, pk_spec), Some(format_ns(rec.raw_ts_ns)), detail));
                    entity_ok = false;
                    continue;
                }
            }
            if !scratch.seen_cell_time.insert((rec.col_idx, rec.raw_ts_ns)) {
                record_refusal(&mut scratch.refusals, reasons::DUPLICATE_CELL_TIME, make_sample(&plan.table.name, Some(col_name), format_pk_bytes(&rec.pk_bytes, pk_spec), Some(format_ns(rec.raw_ts_ns)), "another change of this cell has the same changed_at".into()));
                entity_ok = false;
            }
        }
        if !entity_ok { continue; }

        let v0_ts = create_tick.unwrap_or(ctx.timeless_v0_ts);
        if scratch.entity_audits.is_empty() {
            if scratch.refusals.is_empty() { shard.emit(&base.pk_val, v0_ts, &base.values)?; }
            continue;
        }

        scratch.versioned_nodes += 1;
        scratch.parsed_news.clear();
        scratch.parsed_news.resize(scratch.entity_audits.len(), CellValue::Null);
        let mut fold_ok = true;

        // Verify chain & resolve v0 + parsed_news, then replay forward into ShardWriter.
        let mut current = match ctx.base_state {
            EventTableBaseState::Latest => {
                let mut cur = base.values.clone();
                for (idx, rec) in scratch.entity_audits.iter().enumerate().rev() {
                    let m = plan.col_idx_to_mut_pos[&(rec.col_idx as usize)];
                    let spec = &plan.mut_specs[m];
                    let Some(p_new) = parse_cell(rec.new_value.as_deref(), "new_value", rec, &plan.table.name, pk_spec, spec, plan.decimal_meta[m], &mut scratch.parse_accesses[m], &mut scratch.refusals) else {
                        fold_ok = false; break;
                    };
                    if !verify_chain_val(&p_new, &cur[m], "new_value differs from the value after the change", rec, &plan.table.name, pk_spec, &spec.name, &mut scratch.refusals) {
                        fold_ok = false;
                    }
                    scratch.parsed_news[idx] = p_new;
                    let Some(p_old) = parse_cell(rec.old_value.as_deref(), "old_value", rec, &plan.table.name, pk_spec, spec, plan.decimal_meta[m], &mut scratch.parse_accesses[m], &mut scratch.refusals) else {
                        fold_ok = false; break;
                    };
                    cur[m] = p_old;
                }
                cur
            }
            EventTableBaseState::Initial => {
                let mut cur = base.values.clone();
                for (idx, rec) in scratch.entity_audits.iter().enumerate() {
                    let m = plan.col_idx_to_mut_pos[&(rec.col_idx as usize)];
                    let spec = &plan.mut_specs[m];
                    match parse_cell(rec.old_value.as_deref(), "old_value", rec, &plan.table.name, pk_spec, spec, plan.decimal_meta[m], &mut scratch.parse_accesses[m], &mut scratch.refusals) {
                        Some(p_old) if !verify_chain_val(&p_old, &cur[m], "old_value differs from the value before the change", rec, &plan.table.name, pk_spec, &spec.name, &mut scratch.refusals) => fold_ok = false,
                        None => fold_ok = false,
                        Some(_) => {}
                    }
                    let Some(p_new) = parse_cell(rec.new_value.as_deref(), "new_value", rec, &plan.table.name, pk_spec, spec, plan.decimal_meta[m], &mut scratch.parse_accesses[m], &mut scratch.refusals) else {
                        fold_ok = false; break;
                    };
                    cur[m] = p_new.clone();
                    scratch.parsed_news[idx] = p_new;
                }
                base.values
            }
        };

        if !fold_ok || !scratch.refusals.is_empty() { continue; }

        shard.emit(&base.pk_val, v0_ts, &current)?;
        scratch.changed_in_tick.fill(false);
        for (pos, rec) in scratch.entity_audits.iter().enumerate() {
            let m = plan.col_idx_to_mut_pos[&(rec.col_idx as usize)];
            current[m] = std::mem::replace(&mut scratch.parsed_news[pos], CellValue::Null);
            scratch.changed_in_tick[m] = true;
            if scratch.entity_audits.get(pos + 1).is_none_or(|n| n.tick != rec.tick) {
                shard.emit_layout(ctx.layout, &base.pk_val, rec.tick, &current, &scratch.changed_in_tick)?;
                scratch.changed_in_tick.fill(false);
            }
        }
    }

    while let Some(rec) = audit_stream.next()? {
        record_new_row(&mut scratch.refusals, plan, &rec);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Config Rewriting & Refusal Helpers
// ---------------------------------------------------------------------------

fn build_event_table_spec(
    plan: &TablePlan<'_>,
    clock: TimeUnit,
    final_paths: Vec<String>,
    mut moved_fkeys: Vec<FKeySpec>,
) -> TableSpec {
    let pk_spec = &plan.table.columns[plan.pk_idx];
    let mut event_columns = Vec::with_capacity(2 + plan.mut_specs.len());
    let mut fk_col = pk_spec.clone();
    normalize_event_col(&mut fk_col);
    fk_col.semantic_type = Some(SemanticType::Id);
    event_columns.push(fk_col);
    event_columns.push(ColumnSpec {
        source_name: None, name: plan.event_time_col.clone(), source_dtype: None,
        ingested_dtype: IngestedType::Timestamp, fixed_len: None, timestamp_format: None,
        timestamp_unit: Some(plan.event_time_unit), precision: None, scale: None,
        semantic_type: Some(SemanticType::Timestamp), multicategorical_delimiter: None,
    });
    for (m_pos, spec) in plan.mut_specs.iter().enumerate() {
        let mut col = spec.clone();
        normalize_event_col(&mut col);
        if let Some((p, s)) = plan.decimal_meta[m_pos] {
            col.precision.get_or_insert(u32::from(p));
            col.scale.get_or_insert(i32::from(s));
        }
        event_columns.push(col);
    }

    let forward = plan.table.create_time.as_ref().map(|base_time| {
        let base_unit = plan.table.columns.iter().find(|c| &c.name == base_time)
            .and_then(|c| c.timestamp_unit).unwrap_or_else(|| clock_to_timestamp_unit(clock));
        DirectionSpec {
            time: Some(TimeSpec { table: plan.table.name.clone(), column: base_time.clone(), bitwidth: None, anchor_time: None, unit: base_unit.token().to_string() }),
            weight: None,
        }
    });
    let reverse = Some(DirectionSpec {
        time: Some(TimeSpec { table: plan.event_table_name.clone(), column: plan.event_time_col.clone(), bitwidth: None, anchor_time: None, unit: plan.event_time_unit.token().to_string() }),
        weight: None,
    });

    for fk in &mut moved_fkeys {
        for dir in [&mut fk.forward, &mut fk.reverse].into_iter().flatten() {
            if let Some(ts) = &mut dir.time {
                if ts.table == plan.table.name {
                    ts.table = plan.event_table_name.clone();
                    if plan.table.create_time.as_deref() == Some(ts.column.as_str()) {
                        ts.column = plan.event_time_col.clone();
                        ts.unit = plan.event_time_unit.token().to_string();
                    }
                }
            }
        }
    }

    let mut fkeys = Vec::with_capacity(1 + moved_fkeys.len());
    fkeys.push(FKeySpec {
        src_column: pk_spec.name.clone(),
        dst_table: plan.table.name.clone(),
        forward,
        reverse,
        bidirectional: true,
    });
    fkeys.extend(moved_fkeys);

    TableSpec {
        name: plan.event_table_name.clone(), columns: event_columns, primary_key: None,
        create_time: Some(plan.event_time_col.clone()), end_time: None, weight: None,
        edge_table: None, rowpack: None, source: DataSource::Parquet { paths: final_paths },
        source_size: None,
        fkeys,
        data_version: plan.table.data_version.clone(), kumo_connector_id: None,
        kumo_source_table_name: None, group_by_timestamp: false,
    }
}

fn normalize_event_col(col: &mut ColumnSpec) {
    col.source_name = None;
    col.source_dtype = None;
    match col.ingested_dtype {
        IngestedType::Timestamp => { col.timestamp_format = None; col.timestamp_unit = Some(TimestampUnit::Nanos); }
        IngestedType::Date => { col.timestamp_format = None; col.timestamp_unit = None; }
        _ => {}
    }
}

fn make_sample(table: &str, column: Option<&str>, key: Option<String>, changed_at: Option<String>, detail: String) -> RefusalSample {
    RefusalSample { table: table.to_string(), column: column.map(str::to_string), key, changed_at, detail }
}

fn record_refusal(refusals: &mut BTreeMap<String, RefusalGroup>, reason: &str, sample: RefusalSample) {
    let group = refusals.entry(reason.to_string()).or_default();
    group.count += 1;
    if group.samples.len() < 5 { group.samples.push(sample); }
}

fn record_new_row(refusals: &mut BTreeMap<String, RefusalGroup>, plan: &TablePlan<'_>, rec: &AuditRec) {
    let col = plan.col_idx_to_mut_pos.get(&(rec.col_idx as usize)).map(|&pos| plan.mut_specs[pos].name.as_str());
    let pk_spec = &plan.table.columns[plan.pk_idx];
    record_refusal(refusals, reasons::NEW_ROW, make_sample(&plan.table.name, col, format_pk_bytes(&rec.pk_bytes, pk_spec), Some(format_ns(rec.raw_ts_ns)), "no base row has this key".into()));
}

fn refuse_n(report: &mut VersionsReport, reason: &str, count: u64, make: impl Fn() -> RefusalSample) {
    if count == 0 { return; }
    report.status = VersionsStatus::Refused;
    let group = report.refusals.entry(reason.to_string()).or_default();
    group.count += count;
    for _ in 0..5usize.saturating_sub(group.samples.len()).min(count as usize) { group.samples.push(make()); }
}

fn merge_refusal_maps(dst: &mut BTreeMap<String, RefusalGroup>, src: BTreeMap<String, RefusalGroup>) {
    for (reason, group) in src {
        let entry = dst.entry(reason).or_default();
        entry.count += group.count;
        for sample in group.samples {
            if entry.samples.len() < 5 { entry.samples.push(sample); }
        }
    }
}

fn merge_refusals(report: &mut VersionsReport, part_refusals: BTreeMap<String, RefusalGroup>) {
    if !part_refusals.is_empty() {
        report.status = VersionsStatus::Refused;
        merge_refusal_maps(&mut report.refusals, part_refusals);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_runs_bounds_fanin_and_deletes_consumed_runs() -> Result<()> {
        let dir = TempDir::new()?;
        let seq = AtomicU64::new(0);
        let total_runs = MAX_MERGE_FANIN * 2 + 5;
        let mut initial_runs = Vec::with_capacity(total_runs);
        for r in 0..total_runs {
            let p = dir.path().join(format!("in-{r:04}.bin"));
            let mut w = open_spill_writer(&p, SPILL_WRITE_BUF_BYTES)?;
            let k = (total_runs - 1 - r) as u32;
            let rec = BaseRec {
                pk_bytes: k.to_be_bytes().to_vec(),
                pk_val: CellValue::Int64(i64::from(k)),
                create_time_ns: None,
                values: vec![CellValue::Int64(i64::from(k * 10))],
            };
            rec.write_bin(&mut w)?;
            finish_spill_writer(w)?;
            initial_runs.push(p);
        }
        let compacted = compact_runs::<BaseRec>(
            initial_runs.clone(),
            dir.path(),
            "base",
            0,
            &seq,
            TimeUnit::Seconds,
        )?;
        assert!(compacted.len() <= MAX_MERGE_FANIN);
        assert!(initial_runs[..MAX_MERGE_FANIN * 2].iter().all(|p| !p.exists()));

        let mut stream = KWayMerge::<BaseRec>::open(&compacted, TimeUnit::Seconds, true)?;
        let mut got = Vec::new();
        while let Some(rec) = stream.next()? {
            let CellValue::Int64(k) = rec.pk_val else { panic!() };
            got.push(k);
        }
        drop(stream);
        assert!(compacted.iter().all(|p| !p.exists()));
        assert_eq!(got, (0..total_runs as i64).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn compact_audit_and_base_bin_roundtrip() -> Result<()> {
        let mut buf = Vec::new();
        let wide_ts: i128 = i128::from(i64::MAX) + 123_456_789_000;
        let cases = [
            (vec![1u8; 8], 0u32, 500_800_000_000i128, 0u64, None, Some("")),
            (vec![2u8; 130], 128u32, -1_500_000_000i128, 16_384u64, Some("before"), Some("after")),
            (vec![3u8; 16], 16_385u32, wide_ts, u64::MAX, Some("wide"), None),
        ];
        for (pk, col_idx, raw_ts_ns, row_order, old_v, new_v) in &cases {
            AuditRec::write_parts_bin(&mut buf, pk, *col_idx, *raw_ts_ns, *row_order, *old_v, *new_v)?;
        }
        let mut cur = io::Cursor::new(&buf);
        for (pk, col_idx, raw_ts_ns, row_order, old_v, new_v) in &cases {
            let rec = AuditRec::read_bin(&mut cur, TimeUnit::Seconds)?.expect("record");
            assert_eq!(&*rec.pk_bytes, pk.as_slice());
            assert_eq!(rec.col_idx, *col_idx);
            assert_eq!(rec.raw_ts_ns, *raw_ts_ns);
            assert_eq!(rec.tick, ceil_ticks(*raw_ts_ns, TimeUnit::Seconds).unwrap());
            assert_eq!(rec.row_order, *row_order);
            assert_eq!(rec.old_value.as_deref(), *old_v);
            assert_eq!(rec.new_value.as_deref(), *new_v);
        }
        assert!(AuditRec::read_bin(&mut cur, TimeUnit::Seconds)?.is_none());

        let mut base_buf = Vec::new();
        let base_cases = [
            (vec![0u8; 4], CellValue::Int64(1), None, vec![CellValue::Utf8("a".into())]),
            (vec![9u8; 16], CellValue::Utf8("k".into()), Some(1_000_000_000i128), vec![CellValue::Null, CellValue::Int64List(vec![1, 2, 3])]),
            (vec![7u8; 8], CellValue::Int64(3), Some(wide_ts), vec![]),
        ];
        for (pk, pv, ct, vals) in &base_cases {
            BaseRec::write_parts_bin(&mut base_buf, pk, pv, *ct, vals)?;
        }
        let mut bcur = io::Cursor::new(&base_buf);
        for (pk, _, ct, vals) in &base_cases {
            let rec = BaseRec::read_bin(&mut bcur)?.expect("base record");
            assert_eq!(&rec.pk_bytes, pk);
            assert_eq!(rec.create_time_ns, *ct);
            assert_eq!(rec.values.len(), vals.len());
        }
        assert!(BaseRec::read_bin(&mut bcur)?.is_none());
        Ok(())
    }

    #[test]
    fn load_or_external_sort_inmem_and_external_fallback() -> Result<()> {
        let dir = TempDir::new()?;
        let seq = AtomicU64::new(0);
        let write_stream = |name: &str, count: u32| -> Result<PathBuf> {
            let path = dir.path().join(name);
            let mut w = open_spill_writer(&path, BUCKET_WRITE_BUF_BYTES)?;
            for i in (0..count).rev() {
                AuditRec::write_parts_bin(
                    &mut w,
                    &i.to_be_bytes(),
                    0,
                    i128::from(i + 1) * 1_000_000_000,
                    u64::from(i),
                    Some("old_value_payload"),
                    Some("new_value_payload"),
                )?;
            }
            finish_spill_writer(w)?;
            Ok(path)
        };

        // Under budget -> InMem sorted stream, input stream deleted immediately.
        let p_inmem = write_stream("audit-inmem.bin", 64)?;
        let (mut s_inmem, used) = load_or_external_sort::<AuditRec>(
            Some(p_inmem.clone()), 1024 * 1024, dir.path(), "audit", 0, &seq, TimeUnit::Seconds,
        )?;
        assert!(matches!(s_inmem, SortedStream::InMem(_)));
        assert!(used > 0);
        assert!(!p_inmem.exists());
        let mut got_inmem = Vec::new();
        while let Some(r) = s_inmem.next()? { got_inmem.push(r.row_order); }
        assert_eq!(got_inmem, (0..64u64).collect::<Vec<_>>());

        // Over budget -> External KWayMerge stream, input deleted immediately, runs deleted on drop.
        let p_ext = write_stream("audit-ext.bin", 200)?;
        let (mut s_ext, used_ext) = load_or_external_sort::<AuditRec>(
            Some(p_ext.clone()), 4 * 1024, dir.path(), "audit", 1, &seq, TimeUnit::Seconds,
        )?;
        assert!(matches!(s_ext, SortedStream::External(_)));
        assert_eq!(used_ext, 0);
        assert!(!p_ext.exists());
        let mut got_ext = Vec::new();
        while let Some(r) = s_ext.next()? { got_ext.push(r.row_order); }
        drop(s_ext);
        assert_eq!(got_ext, (0..200u64).collect::<Vec<_>>());
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
        Ok(())
    }

    #[test]
    fn timeless_nat_floor_guards_subsecond_units() -> Result<()> {
        for unit in [TimestampUnit::Millis, TimestampUnit::Micros, TimestampUnit::Nanos] {
            let floor = i64::MIN / 2 + 1;
            assert!(compute_timeless_v0_timestamp(unit, Some(floor)).is_err());
            assert_eq!(compute_timeless_v0_timestamp(unit, Some(floor + 1))?, floor);
            assert_eq!(compute_timeless_v0_timestamp(unit, Some(10))?, 0);
        }
        Ok(())
    }
}
