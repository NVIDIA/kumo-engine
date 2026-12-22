// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mode B (`history_mode = "event_table"`): partitions state-history and base rows
//! into hash-aligned LZ4 spill buckets, merge-joins per bucket with external sorting,
//! prunes unmutated columns + patches timeless `v0` timestamps in a streaming Pass 3,
//! and updates `GraphConfig` with the generated `<T>__events` table.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Arc;

use anyhow::{anyhow, ensure, Context, Result};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType,
};
use arrow_array::{
    ArrayRef, RecordBatch, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray,
};
use arrow_schema::Schema;
use diskgraph_core::time::TimeUnit;
use parking_lot::Mutex;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
};
use parquet::arrow::arrow_writer::ArrowWriter;
use parquet::arrow::ProjectionMask;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;

use super::super::event_table::{
    build_event_table_spec, build_table_plan, choose_event_time_column, load_or_external_sort,
    make_sample, merge_refusals, pass1_workers_and_buf_cap, record_refusal, run_base_pass,
    validate_event_table_name, EventTableBaseState, EventTableOptions, EventTableSummary,
    Pass2IoBudget, TablePlan, MAX_AUTO_BUCKETS, PASS2_MAX_TOTAL_FDS, TARGET_BUCKET_RAM_BYTES,
    WRITE_BATCH_ROWS,
};
use super::super::event_types::{
    build_event_schema, clock_to_timestamp_unit, compute_timeless_v0_timestamp, floor_ticks,
    format_pk_bytes, BaseRec, CellValue, EventBatchBuilder,
};
use super::super::gate::StateHistorySpec;
use super::super::roles::{config_column_roles, ColumnRoles};
use super::super::{
    changed_at_text, reasons, RefusalGroup, TableCounts, VersionsReport, VersionsStatus,
};
use super::diff::validate_and_diff_entity;
use super::prepare::{prepare_state_input, spill_state_row_groups};
use super::{
    log_scd2_warnings, StateKeyRec, TimelineKind, STATE_SHARD_BUF_CAP_MAX, STATE_SHARD_BUF_CAP_MIN,
};
use crate::graph_config::{FKeySpec, GraphConfig, TableSpec, TimestampUnit};

struct BucketInputPair {
    base_path: Option<PathBuf>,
    state_path: Option<PathBuf>,
}

struct OpenEventWriter {
    path: PathBuf,
    writer: ArrowWriter<File>,
    builder: EventBatchBuilder,
}

struct LazyEventWriter<'a> {
    inner: Option<OpenEventWriter>,
    table: &'a TableSpec,
    pk_idx: usize,
    plan: &'a TablePlan<'a>,
    props: &'a WriterProperties,
}

impl<'a> LazyEventWriter<'a> {
    fn new(
        table: &'a TableSpec,
        pk_idx: usize,
        plan: &'a TablePlan<'a>,
        props: &'a WriterProperties,
    ) -> Self {
        Self {
            inner: None,
            table,
            pk_idx,
            plan,
            props,
        }
    }

    fn emit_row(
        &mut self,
        file_path: &Path,
        pk_val: &CellValue,
        ts: i64,
        vals: &[CellValue],
    ) -> Result<()> {
        let open = match self.inner.as_mut() {
            Some(open) => open,
            None => {
                let writer = ArrowWriter::try_new(
                    File::create(file_path)?,
                    self.plan.output_schema.clone(),
                    Some(self.props.clone()),
                )?;
                let builder = EventBatchBuilder::new(
                    &self.table.columns[self.pk_idx],
                    self.plan.event_time_unit,
                    &self.plan.mut_specs,
                    &self.plan.decimal_meta,
                    self.plan.output_schema.clone(),
                )?;
                self.inner.insert(OpenEventWriter {
                    path: file_path.to_path_buf(),
                    writer,
                    builder,
                })
            }
        };
        open.builder.push_row(pk_val, ts, vals)?;
        if open.builder.len() >= WRITE_BATCH_ROWS {
            let batch = open.builder.finish_batch()?;
            open.writer.write(&batch)?;
        }
        Ok(())
    }

    fn finish(mut self, commit: bool) -> Result<Option<PathBuf>> {
        let Some(mut open) = self.inner.take() else {
            return Ok(None);
        };
        if !commit {
            return Ok(None);
        }
        if open.builder.len() > 0 {
            open.writer.write(&open.builder.finish_batch()?)?;
        }
        open.writer.close()?;
        Ok(Some(open.path))
    }
}

struct StateP2Outcome {
    paths: Vec<(usize, PathBuf)>,
    event_rows: u64,
    versioned_nodes: u64,
    changes: u64,
    mutated_mask: Vec<bool>,
    min_transition_tick: Option<i64>,
    refusals: BTreeMap<String, RefusalGroup>,
    dup_starts: u64,
    overlaps: u64,
}

fn choose_state_buckets(
    options: &EventTableOptions,
    base_bytes: u64,
    state_bytes: u64,
    workers: usize,
) -> usize {
    if let Some(p) = options.partitions {
        return p.max(1);
    }
    let total = base_bytes.saturating_add(state_bytes).saturating_mul(2);
    ((total / TARGET_BUCKET_RAM_BYTES) as usize).clamp(workers.max(2), MAX_AUTO_BUCKETS)
}

struct BucketMergeContext<'a> {
    table: &'a TableSpec,
    pk_idx: usize,
    kind: TimelineKind,
    cand_col_indices: &'a [usize],
    roles: &'a ColumnRoles,
    clock: TimeUnit,
    pass2_v0_fallback: Option<i64>,
    table_spill: &'a Path,
    per_worker_budget: usize,
    io_budget: Pass2IoBudget,
    run_seq: &'a AtomicU64,
}

fn merge_state_bucket(
    ctx: &BucketMergeContext<'_>,
    bucket: usize,
    input: BucketInputPair,
    target_path: &Path,
    writer: &mut LazyEventWriter<'_>,
    outcome: &mut StateP2Outcome,
) -> Result<()> {
    if input.base_path.is_none() && input.state_path.is_none() {
        return Ok(());
    }
    let pk_spec = &ctx.table.columns[ctx.pk_idx];

    let (mut base_stream, base_used) = load_or_external_sort::<BaseRec>(
        input.base_path,
        ctx.per_worker_budget / 2,
        ctx.table_spill,
        "base",
        bucket,
        ctx.run_seq,
        ctx.clock,
        ctx.io_budget,
    )?;
    let state_budget = ctx
        .per_worker_budget
        .saturating_sub(base_used)
        .max(256 * 1024);
    let (mut state_stream, _) = load_or_external_sort::<StateKeyRec>(
        input.state_path,
        state_budget,
        ctx.table_spill,
        "state",
        bucket,
        ctx.run_seq,
        ctx.clock,
        ctx.io_budget,
    )?;

    let refuse_orphan_state = |rec: &StateKeyRec, refusals: &mut BTreeMap<String, RefusalGroup>| {
        record_refusal(
            refusals,
            reasons::NEW_ROW,
            make_sample(
                &ctx.table.name,
                None,
                format_pk_bytes(&rec.pk_bytes, pk_spec),
                Some(changed_at_text(rec.ts_ns)),
                "no base row has this key".into(),
            ),
        );
    };

    while let Some(base) = base_stream.next()? {
        // Drain any state keys strictly smaller than `base.pk_bytes` -> NEW_ROW.
        while state_stream
            .peek()?
            .is_some_and(|p| p.pk_bytes.as_slice() < base.pk_bytes.as_slice())
        {
            let rec = state_stream.next()?.expect("peeked state");
            refuse_orphan_state(&rec, &mut outcome.refusals);
        }

        // Detect duplicate base PKs.
        let mut dup_base = false;
        while base_stream
            .peek()?
            .is_some_and(|p| p.pk_bytes == base.pk_bytes)
        {
            let dup = base_stream.next()?.expect("dup base");
            record_refusal(
                &mut outcome.refusals,
                reasons::DUPLICATE_PKS,
                make_sample(
                    &ctx.table.name,
                    Some(&pk_spec.name),
                    Some(dup.pk_val.display_short()),
                    None,
                    "duplicate primary key in base table".into(),
                ),
            );
            dup_base = true;
        }

        // Collect all state versions matching `base.pk_bytes`.
        let mut raw_versions = Vec::new();
        while state_stream
            .peek()?
            .is_some_and(|p| p.pk_bytes == base.pk_bytes)
        {
            raw_versions.push(state_stream.next()?.expect("matching state").into_version());
        }
        if dup_base {
            continue;
        }

        let create_tick = base
            .create_time_ns
            .map(|ns| {
                floor_ticks(ns, ctx.clock).context("base row create_time overflows index clock")
            })
            .transpose()?;
        let v0_ts = match (create_tick, ctx.pass2_v0_fallback) {
            (Some(ct), _) => ct,
            (None, Some(v0)) => v0,
            (None, None) => {
                record_refusal(
                    &mut outcome.refusals,
                    reasons::UNPARSABLE,
                    make_sample(
                        &ctx.table.name,
                        ctx.table.create_time.as_deref(),
                        Some(base.pk_val.display_short()),
                        None,
                        "base row is missing create_time on a table declaring create_time".into(),
                    ),
                );
                continue;
            }
        };

        if raw_versions.is_empty() {
            if outcome.refusals.is_empty() && !ctx.cand_col_indices.is_empty() {
                writer.emit_row(target_path, &base.pk_val, v0_ts, &base.values)?;
                outcome.event_rows += 1;
            }
            continue;
        }

        let key_display = || Some(base.pk_val.display_short());
        let Some(res) = validate_and_diff_entity(
            ctx.kind,
            &ctx.table.name,
            ctx.cand_col_indices,
            ctx.table,
            ctx.roles,
            ctx.clock,
            create_tick,
            base.create_time_ns,
            &key_display,
            &base.values,
            raw_versions,
            &mut outcome.refusals,
        ) else {
            continue;
        };
        outcome.dup_starts += res.dup_starts;
        outcome.overlaps += res.overlaps;

        if res.transitions.is_empty() {
            if outcome.refusals.is_empty() && !ctx.cand_col_indices.is_empty() {
                writer.emit_row(target_path, &base.pk_val, v0_ts, &base.values)?;
                outcome.event_rows += 1;
            }
            continue;
        }

        outcome.versioned_nodes += 1;
        outcome.changes += res.cell_changes;
        for &(_, tick, ref changed_m) in &res.transitions {
            outcome.min_transition_tick = Some(
                outcome
                    .min_transition_tick
                    .map_or(tick, |cur| cur.min(tick)),
            );
            for &m in changed_m {
                outcome.mutated_mask[m] = true;
            }
        }

        if outcome.refusals.is_empty() {
            writer.emit_row(target_path, &base.pk_val, v0_ts, &res.versions[0].values)?;
            outcome.event_rows += 1;

            // Collapse multiple transitions that ceil_ticks onto the same tick,
            // emitting the state after the last transition at each distinct tick.
            let mut t_cur = 0usize;
            while t_cur < res.transitions.len() {
                let tick = res.transitions[t_cur].1;
                let mut t_end = t_cur + 1;
                while t_end < res.transitions.len() && res.transitions[t_end].1 == tick {
                    t_end += 1;
                }
                let final_v_idx = res.transitions[t_end - 1].0;
                writer.emit_row(
                    target_path,
                    &base.pk_val,
                    tick,
                    &res.versions[final_v_idx].values,
                )?;
                outcome.event_rows += 1;
                t_cur = t_end;
            }
        }
    }

    // Drain trailing state keys with no base row -> NEW_ROW.
    while let Some(rec) = state_stream.next()? {
        refuse_orphan_state(&rec, &mut outcome.refusals);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finalize_event_parquet_files(
    mut raw_paths: Vec<(usize, PathBuf)>,
    cand_col_count: usize,
    final_mut_positions: &[usize],
    needs_v0_patch: bool,
    event_time_unit: TimestampUnit,
    timeless_v0_ts: i64,
    final_schema: &Arc<Schema>,
    final_stage_out: &Path,
    final_out: &Path,
) -> Result<Vec<String>> {
    raw_paths.sort_unstable_by_key(|(b, _)| *b);
    let all_mutated = final_mut_positions.len() == cand_col_count;
    let mut final_paths = Vec::with_capacity(raw_paths.len().max(1));
    let snappy_props = || {
        WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build()
    };

    if raw_paths.is_empty() {
        ArrowWriter::try_new(
            File::create(final_stage_out.join("part-00000.parquet"))?,
            final_schema.clone(),
            Some(snappy_props()),
        )?
        .close()?;
        final_paths.push(
            final_out
                .join("part-00000.parquet")
                .to_string_lossy()
                .into_owned(),
        );
    } else if all_mutated && !needs_v0_patch {
        for (idx, (_, src)) in raw_paths.into_iter().enumerate() {
            let fname = format!("part-{idx:05}.parquet");
            fs::rename(&src, final_stage_out.join(&fname))?;
            final_paths.push(final_out.join(&fname).to_string_lossy().into_owned());
        }
    } else {
        let mut keep_roots = Vec::with_capacity(2 + final_mut_positions.len());
        keep_roots.extend([0usize, 1usize]);
        keep_roots.extend(final_mut_positions.iter().map(|&m| 2 + m));
        let patch_v0 = needs_v0_patch.then_some((event_time_unit, timeless_v0_ts));
        let props = snappy_props();
        for (idx, (_, src)) in raw_paths.into_iter().enumerate() {
            let fname = format!("part-{idx:05}.parquet");
            let dst = final_stage_out.join(&fname);
            project_parquet_columns(&src, &dst, &keep_roots, final_schema, &props, patch_v0)?;
            let _ = fs::remove_file(&src);
            final_paths.push(final_out.join(&fname).to_string_lossy().into_owned());
        }
    }
    Ok(final_paths)
}

fn patch_event_time_column(col: &ArrayRef, unit: TimestampUnit, v0_ts: i64) -> Result<ArrayRef> {
    macro_rules! patch_ts {
        ($prim:ty, $arr:ty, $label:literal) => {{
            let arr = col
                .as_primitive_opt::<$prim>()
                .ok_or_else(|| anyhow!(concat!("expected ", $label, " event time column")))?;
            Arc::new(<$arr>::from_iter_values(arr.values().iter().map(|&v| {
                if v == i64::MIN {
                    v0_ts
                } else {
                    v
                }
            })))
        }};
    }
    let patched: ArrayRef = match unit {
        TimestampUnit::Seconds => patch_ts!(
            TimestampSecondType,
            TimestampSecondArray,
            "Timestamp(Second)"
        ),
        TimestampUnit::Millis => patch_ts!(
            TimestampMillisecondType,
            TimestampMillisecondArray,
            "Timestamp(Millisecond)"
        ),
        TimestampUnit::Micros => patch_ts!(
            TimestampMicrosecondType,
            TimestampMicrosecondArray,
            "Timestamp(Microsecond)"
        ),
        TimestampUnit::Nanos => patch_ts!(
            TimestampNanosecondType,
            TimestampNanosecondArray,
            "Timestamp(Nanosecond)"
        ),
    };
    Ok(patched)
}

fn project_parquet_columns(
    src: &Path,
    dst: &Path,
    keep_roots: &[usize],
    schema: &Arc<Schema>,
    props: &WriterProperties,
    patch_v0_ts: Option<(TimestampUnit, i64)>,
) -> Result<()> {
    let file = File::open(src)?;
    let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default())?;
    let mask = ProjectionMask::roots(metadata.parquet_schema(), keep_roots.iter().copied());
    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata)
        .with_projection(mask)
        .build()?;
    let mut writer = ArrowWriter::try_new(File::create(dst)?, schema.clone(), Some(props.clone()))?;
    for batch in reader {
        let batch = batch?;
        if let Some((unit, v0_ts)) = patch_v0_ts {
            let mut cols: Vec<ArrayRef> = batch.columns().to_vec();
            cols[1] = patch_event_time_column(&cols[1], unit, v0_ts)?;
            writer.write(&RecordBatch::try_new(schema.clone(), cols)?)?;
        } else {
            writer.write(&batch)?;
        }
    }
    writer.close()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn commit_event_table_config(
    config: &GraphConfig,
    table: &TableSpec,
    pk_idx: usize,
    event_table_name: String,
    event_time_col: String,
    event_time_unit: TimestampUnit,
    final_mut_col_indices: Vec<usize>,
    final_paths: Vec<String>,
    base_rows: u64,
    total_changes: u64,
    total_event_rows: u64,
    total_versioned_nodes: u64,
    v0_timestamp: Option<i64>,
    final_stage_out: PathBuf,
    final_out: PathBuf,
    updated_config: &mut GraphConfig,
    summaries: &mut BTreeMap<String, EventTableSummary>,
    staged_tables: &mut Vec<(PathBuf, PathBuf)>,
    gate_report: &mut VersionsReport,
) -> Result<()> {
    let final_plan = build_table_plan(
        table,
        pk_idx,
        event_table_name.clone(),
        event_time_col,
        event_time_unit,
        final_mut_col_indices.clone(),
    )?;
    let mutated_columns: Vec<String> = final_mut_col_indices
        .iter()
        .map(|&i| table.columns[i].name.clone())
        .collect();
    let mut moved_fkeys = Vec::new();
    if let Some(base_mut) = updated_config
        .tables
        .iter_mut()
        .find(|t| t.name == table.name)
    {
        let mut_set: HashSet<&str> = mutated_columns.iter().map(String::as_str).collect();
        base_mut
            .columns
            .retain(|c| !mut_set.contains(c.name.as_str()));
        let (moved, kept): (Vec<FKeySpec>, Vec<FKeySpec>) = base_mut
            .fkeys
            .drain(..)
            .partition(|fk| mut_set.contains(fk.src_column.as_str()));
        base_mut.fkeys = kept;
        moved_fkeys = moved;
    }
    updated_config.tables.push(build_event_table_spec(
        &final_plan,
        config.timestamp_unit,
        final_paths.clone(),
        moved_fkeys,
    ));
    gate_report.tables.insert(
        table.name.clone(),
        TableCounts {
            changes: total_changes,
            nodes: total_versioned_nodes,
        },
    );
    summaries.insert(
        table.name.clone(),
        EventTableSummary {
            event_table: event_table_name,
            paths: final_paths,
            mutated_columns,
            base_rows,
            changes: total_changes,
            event_rows: total_event_rows,
            versioned_nodes: total_versioned_nodes,
            v0_timestamp,
            timestamp_unit: event_time_unit.token().to_string(),
        },
    );
    staged_tables.push((final_stage_out, final_out));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::versions) fn materialize_state_table_events(
    pool: &rayon::ThreadPool,
    workers: usize,
    t_idx: usize,
    config: &GraphConfig,
    table: &TableSpec,
    pk_idx: usize,
    history: &StateHistorySpec,
    options: &EventTableOptions,
    mem_budget_bytes: usize,
    spill_dir: &Path,
    out_stage: &Path,
    output_dir: &Path,
    run_seq: &AtomicU64,
    updated_config: &mut GraphConfig,
    summaries: &mut BTreeMap<String, EventTableSummary>,
    staged_tables: &mut Vec<(PathBuf, PathBuf)>,
    gate_report: &mut VersionsReport,
) -> Result<()> {
    ensure!(
        options.base_state == EventTableBaseState::Latest,
        "event_table mode with snapshots/scd2 requires base_state='latest'"
    );

    let Some(prepared) = prepare_state_input(table, pk_idx, history, gate_report)? else {
        return Ok(());
    };
    if prepared.tasks.is_empty() {
        return Ok(());
    }

    let event_table_name = format!("{}{}", table.name, options.table_suffix);
    validate_event_table_name(&event_table_name)?;
    let preferred_time = match history {
        StateHistorySpec::Snapshots(s) => s.snapshot_time.as_deref().unwrap_or("changed_at"),
        StateHistorySpec::Scd2(s) => s.valid_from.as_str(),
    };
    let event_time_col =
        choose_event_time_column(table, pk_idx, &prepared.cand_col_indices, preferred_time);
    let event_time_unit = clock_to_timestamp_unit(config.timestamp_unit);
    let plan = build_table_plan(
        table,
        pk_idx,
        event_table_name.clone(),
        event_time_col.clone(),
        event_time_unit,
        prepared.cand_col_indices.clone(),
    )?;

    let base_bytes: u64 = table
        .get_paths()
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .sum();
    let num_buckets = choose_state_buckets(options, base_bytes, prepared.total_file_bytes, workers);

    let table_spill = spill_dir.join(format!("t{t_idx}"));
    let raw_stage_out = spill_dir.join(format!("raw_out_{t_idx}"));
    let final_stage_out = out_stage.join(&event_table_name);
    let final_out = output_dir.join(&event_table_name);
    fs::create_dir_all(&table_spill)?;
    fs::create_dir_all(&raw_stage_out)?;
    fs::create_dir_all(&final_stage_out)?;

    let (pass1_workers, buf_cap) =
        pass1_workers_and_buf_cap(mem_budget_bytes, workers, 1, num_buckets);
    let buf_cap = buf_cap.clamp(STATE_SHARD_BUF_CAP_MIN.min(buf_cap), STATE_SHARD_BUF_CAP_MAX);

    // Pass 1A: Stream state rows into hash-partitioned LZ4 spill buckets.
    let mut state_stream_paths = pool.install(|| {
        spill_state_row_groups(
            table,
            pk_idx,
            &plan.pk_hint,
            &plan.mut_hints,
            &prepared,
            &table_spill,
            "state",
            num_buckets,
            buf_cap,
            gate_report,
            |ext, _, _, staging, _| {
                let bucket = (gxhash::gxhash64(ext.key_bytes, 0) as usize) % num_buckets;
                StateKeyRec::write_parts_bin(
                    &mut staging[bucket],
                    ext.key_bytes,
                    ext.ts_ns,
                    ext.end_ts_ns,
                    ext.snap_idx,
                    ext.row_order,
                    ext.values,
                )?;
                Ok(Some(bucket))
            },
        )
    })?;

    // Pass 1B: Partition base table rows with the exact same hash function.
    let mut base_pass = pool.install(|| {
        run_base_pass(t_idx, &plan, spill_dir, num_buckets, pass1_workers, buf_cap)
    })?;
    merge_refusals(gate_report, base_pass.refusals);

    if gate_report.status == VersionsStatus::Refused {
        let _ = fs::remove_dir_all(&raw_stage_out);
        let _ = fs::remove_dir_all(&final_stage_out);
        return Ok(());
    }

    // For timeless tables (`plan.create_idx.is_none()`), stage v0 rows with sentinel
    // `i64::MIN` during Pass 2 and patch them in Pass 3 once the minimum actual
    // transition tick across all entities is known (`ceil_ticks` never returns `i64::MIN`).
    let needs_v0_patch = plan.create_idx.is_none();
    let pass2_v0_fallback = needs_v0_patch.then_some(i64::MIN);

    let roles = config_column_roles(config, table, options.allow_mutable_fkeys)?;
    let max_p2 = workers.min(num_buckets).clamp(1, PASS2_MAX_TOTAL_FDS / 5);
    let (pass2_workers, per_worker_budget) = if mem_budget_bytes < 16 * 1024 * 1024 {
        let pw = (mem_budget_bytes / (4 * 1024 * 1024)).clamp(1, max_p2);
        (pw, (mem_budget_bytes / pw).max(256 * 1024))
    } else {
        let pw = (mem_budget_bytes / (16 * 1024 * 1024)).clamp(1, max_p2);
        (pw, (mem_budget_bytes / pw).max(16 * 1024 * 1024))
    };
    let io_budget = Pass2IoBudget::from_budget(per_worker_budget, pass2_workers);
    let explicit_partitions = options.partitions.is_some();

    let bucket_inputs: Vec<Mutex<Option<BucketInputPair>>> = base_pass
        .streams
        .iter_mut()
        .zip(state_stream_paths.iter_mut())
        .map(|(bs, ss)| {
            Mutex::new(Some(BucketInputPair {
                base_path: bs.take(),
                state_path: ss.take(),
            }))
        })
        .collect();
    let next_bucket = AtomicUsize::new(0);
    let cand_col_indices = &prepared.cand_col_indices;

    let merge_ctx = BucketMergeContext {
        table,
        pk_idx,
        kind: prepared.kind,
        cand_col_indices,
        roles: &roles,
        clock: config.timestamp_unit,
        pass2_v0_fallback,
        table_spill: &table_spill,
        per_worker_budget,
        io_budget,
        run_seq,
    };

    let worker_results: Vec<Result<StateP2Outcome>> = pool.install(|| {
        (0..pass2_workers)
            .into_par_iter()
            .map(|worker_id| -> Result<StateP2Outcome> {
                let mut outcome = StateP2Outcome {
                    paths: Vec::new(),
                    event_rows: 0,
                    versioned_nodes: 0,
                    changes: 0,
                    mutated_mask: vec![false; cand_col_indices.len()],
                    min_transition_tick: None,
                    refusals: BTreeMap::new(),
                    dup_starts: 0,
                    overlaps: 0,
                };
                let props = WriterProperties::builder()
                    .set_compression(Compression::SNAPPY)
                    .build();
                let mut shared_writer = LazyEventWriter::new(table, pk_idx, &plan, &props);

                loop {
                    let bucket = next_bucket.fetch_add(1, AtomicOrdering::Relaxed);
                    if bucket >= bucket_inputs.len() {
                        break;
                    }
                    let Some(input) = bucket_inputs[bucket].lock().take() else {
                        continue;
                    };
                    if explicit_partitions {
                        let target_path = raw_stage_out.join(format!("part-{bucket:05}.parquet"));
                        let mut bucket_writer = LazyEventWriter::new(table, pk_idx, &plan, &props);
                        merge_state_bucket(
                            &merge_ctx,
                            bucket,
                            input,
                            &target_path,
                            &mut bucket_writer,
                            &mut outcome,
                        )?;
                        if let Some(path) = bucket_writer.finish(outcome.refusals.is_empty())? {
                            outcome.paths.push((bucket, path));
                        }
                    } else {
                        let target_path =
                            raw_stage_out.join(format!("part-{worker_id:05}.parquet"));
                        merge_state_bucket(
                            &merge_ctx,
                            bucket,
                            input,
                            &target_path,
                            &mut shared_writer,
                            &mut outcome,
                        )?;
                    }
                }

                if let Some(path) = shared_writer.finish(outcome.refusals.is_empty())? {
                    outcome.paths.push((worker_id, path));
                }
                Ok(outcome)
            })
            .collect()
    });

    let mut raw_paths = Vec::new();
    let mut total_event_rows = 0u64;
    let mut total_versioned_nodes = 0u64;
    let mut total_changes = 0u64;
    let mut global_mutated_mask = vec![false; cand_col_indices.len()];
    let mut global_min_transition_tick: Option<i64> = None;
    let mut total_dup_starts = 0u64;
    let mut total_overlaps = 0u64;

    for res in worker_results {
        let wr = res?;
        merge_refusals(gate_report, wr.refusals);
        raw_paths.extend(wr.paths);
        total_event_rows += wr.event_rows;
        total_versioned_nodes += wr.versioned_nodes;
        total_changes += wr.changes;
        total_dup_starts += wr.dup_starts;
        total_overlaps += wr.overlaps;
        if let Some(t) = wr.min_transition_tick {
            global_min_transition_tick =
                Some(global_min_transition_tick.map_or(t, |cur| cur.min(t)));
        }
        for (a, b) in global_mutated_mask.iter_mut().zip(wr.mutated_mask) {
            *a |= b;
        }
    }

    log_scd2_warnings(&table.name, total_dup_starts, total_overlaps);

    let final_mut_positions: Vec<usize> = global_mutated_mask
        .iter()
        .enumerate()
        .filter_map(|(m, &changed)| changed.then_some(m))
        .collect();
    if gate_report.status == VersionsStatus::Refused || final_mut_positions.is_empty() {
        let _ = fs::remove_dir_all(&raw_stage_out);
        let _ = fs::remove_dir_all(&final_stage_out);
        return Ok(());
    }

    let timeless_v0_ts = if needs_v0_patch {
        compute_timeless_v0_timestamp(plan.event_time_unit, global_min_transition_tick)?
    } else {
        0
    };
    let final_mut_col_indices: Vec<usize> = final_mut_positions
        .iter()
        .map(|&m| cand_col_indices[m])
        .collect();
    let final_decimal_meta: Vec<Option<(u8, i8)>> = final_mut_positions
        .iter()
        .map(|&m| plan.decimal_meta[m])
        .collect();
    let final_schema = Arc::new(build_event_schema(
        &table.columns[pk_idx],
        &event_time_col,
        event_time_unit,
        table,
        &final_mut_col_indices,
        &final_decimal_meta,
    ));

    let final_paths = finalize_event_parquet_files(
        raw_paths,
        cand_col_indices.len(),
        &final_mut_positions,
        needs_v0_patch,
        event_time_unit,
        timeless_v0_ts,
        &final_schema,
        &final_stage_out,
        &final_out,
    )?;
    let _ = fs::remove_dir_all(&raw_stage_out);

    commit_event_table_config(
        config,
        table,
        pk_idx,
        event_table_name,
        event_time_col,
        event_time_unit,
        final_mut_col_indices,
        final_paths,
        base_pass.base_rows,
        total_changes,
        total_event_rows,
        total_versioned_nodes,
        needs_v0_patch.then_some(timeless_v0_ts),
        final_stage_out,
        final_out,
        updated_config,
        summaries,
        staged_tables,
        gate_report,
    )
}
