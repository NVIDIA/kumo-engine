// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, ensure, Context, Result};
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_core::time::TimeUnit;
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use rayon::prelude::*;

use super::audit::{
    ceil_ticks, cell_text, read_log, scan_ineligible_or_unknown_tables_only, AuditTable,
};
use super::spec::{AuditLogSpec, HistorySpec, Scd2Spec, SnapshotSpec, TableHistory};
use super::{reasons, sample, RefusalSample, TableCounts, VersionsOptions, VersionsReport};
use crate::errors::VersionsGateError;
use crate::graph_config::{read_persisted_config, GraphConfig, IngestedType, TableSpec};
use crate::index_metadata::{read_index_metadata, INDEX_METADATA_FILENAME};
use crate::stats::{IngestReport, IngestStats};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellChange {
    pub node_id: u64,
    pub raw_changed_at: i128,
    pub row_order: u64,
    pub old_value: u32,
    pub new_value: u32,
    pub column_index: u32,
}

const _: () = assert!(size_of::<CellChange>() == 48);

pub(super) const NULL_VALUE: u32 = u32::MAX;

impl CellChange {
    pub fn tick(&self, clock: TimeUnit) -> i64 {
        ceil_ticks(self.raw_changed_at, clock)
            .expect("the gate keeps only times on the index clock")
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GatedTable {
    pub changes: Vec<CellChange>,
    pub values: Vec<Vec<Box<str>>>,
}

impl GatedTable {
    pub fn text(&self, column: u32, id: u32) -> Option<&str> {
        (id != NULL_VALUE).then(|| &*self.values[column as usize][id as usize])
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GatedHistory {
    pub report: VersionsReport,
    pub tables: BTreeMap<String, GatedTable>,
}

pub(super) type Refusal = (&'static str, String);

#[derive(Debug, Clone)]
pub(super) enum StateHistorySpec {
    Snapshots(SnapshotSpec),
    Scd2(Scd2Spec),
}

impl StateHistorySpec {
    pub(super) fn ignore_columns(&self) -> &[String] {
        match self {
            Self::Snapshots(s) => &s.ignore_columns,
            Self::Scd2(s) => &s.ignore_columns,
        }
    }

    pub(super) fn validate(&self, table: &str) -> Result<()> {
        match self {
            Self::Snapshots(s) => s.validate(table),
            Self::Scd2(s) => s.validate(table),
        }
    }
}

pub(super) struct PreparedTarget {
    pub name: String,
    pub table_idx: usize,
    pub pk_idx: usize,
    pub audit: AuditLogSpec,
    pub reader: Arc<TableReader>,
}

pub(super) struct PreparedStateTarget {
    pub name: String,
    pub table_idx: usize,
    pub pk_idx: usize,
    pub history: StateHistorySpec,
    pub reader: Arc<TableReader>,
}

pub(super) struct PreparedGate {
    pub config: GraphConfig,
    pub metadata: DatasetMetadata,
    pub index: GraphIndexReader,
    pub report: VersionsReport,
    pub targets: Vec<PreparedTarget>,
    pub state_targets: Vec<PreparedStateTarget>,
    pub logs: Vec<Vec<usize>>,
    pub ineligible_tables: HashMap<String, Refusal>,
    pub empty_unified_audit: Option<AuditLogSpec>,
}

pub fn read_and_gate(index_dir: &Path, spec: &HistorySpec) -> Result<GatedHistory> {
    read_and_gate_with_options(index_dir, spec, &VersionsOptions::default())
}

pub fn read_and_gate_with_options(
    index_dir: &Path,
    spec: &HistorySpec,
    options: &VersionsOptions,
) -> Result<GatedHistory> {
    spec.validate()?;
    let PreparedGate {
        config,
        metadata,
        index: _index,
        mut report,
        targets,
        state_targets,
        logs,
        ineligible_tables,
        empty_unified_audit,
    } = prepare_gate(index_dir, spec, options)?;
    ensure!(
        state_targets.is_empty(),
        "read_and_gate only inspects audit_log histories; use build_versions for snapshots/scd2"
    );
    let mut gated = BTreeMap::new();
    let allow_mutable_fkeys = options.allow_mutable_fkeys;
    if let Some(audit) = &empty_unified_audit {
        scan_ineligible_or_unknown_tables_only(audit, &ineligible_tables, &mut report)?;
    }
    for members in logs {
        let audit = &targets[members[0]].audit;
        let tables = || {
            let table = |&i: &usize| {
                let target = &targets[i];
                let table = &config.tables[target.table_idx];
                AuditTable::new(
                    table,
                    target.pk_idx,
                    &target.reader,
                    &config,
                    &metadata,
                    allow_mutable_fkeys,
                )
            };
            members.iter().map(table).collect::<Result<Vec<_>>>()
        };
        let mut logged = vec![GatedTable::default(); members.len()];
        read_log(audit, &ineligible_tables, tables, &mut logged, &mut report)?;
        for (&i, mut table) in members.iter().zip(logged) {
            let target = &targets[i];
            let spec = &config.tables[target.table_idx];
            let cells = &mut table.changes;
            cells.par_sort_unstable_by_key(|c| (c.node_id, c.raw_changed_at, c.row_order));
            refuse_duplicate_cells(spec, target.pk_idx, &target.reader, cells, &mut report)?;
            let nodes = cells.chunk_by(|a, b| a.node_id == b.node_id).count();
            let counts = TableCounts {
                changes: cells.len() as u64,
                nodes: nodes as u64,
            };
            report.tables.insert(target.name.clone(), counts);
            gated.insert(target.name.clone(), table);
        }
    }
    ensure!(report.refusals.is_empty(), VersionsGateError(report));
    Ok(GatedHistory {
        report,
        tables: gated,
    })
}

pub(super) fn prepare_gate(
    index_dir: &Path,
    spec: &HistorySpec,
    options: &VersionsOptions,
) -> Result<PreparedGate> {
    spec.validate()?;
    ensure!(
        options.mem_budget_mb != Some(0),
        "mem_budget_mb must be >= 1"
    );
    ensure!(
        options.max_versions_per_node != Some(0),
        "max_versions_per_node must be >= 1 or None"
    );
    let config = read_persisted_config(index_dir)?;
    let metadata: DatasetMetadata = serde_json::from_str(&read_index_metadata(index_dir)?)?;
    let clock = metadata.timestamp_unit;
    ensure!(clock.is_index_clock(), "{clock:?} is not an index clock");
    let build_id = metadata
        .index_build_id
        .clone()
        .ok_or_else(|| anyhow!("index {} has no index_build_id", index_dir.display()))?;
    let stats_path = index_dir.join("ingest_stats.json");
    let stats = fs::read(&stats_path).with_context(|| format!("read {}", stats_path.display()))?;
    let ingest: IngestReport = serde_json::from_slice(&stats)
        .with_context(|| format!("parse {}", stats_path.display()))?;

    let mut report = VersionsReport::new(build_id);
    let mut audits: Vec<(String, usize, usize, AuditLogSpec)> = Vec::new();
    let mut states: Vec<(String, usize, usize, StateHistorySpec)> = Vec::new();
    let mut ineligible_tables: HashMap<String, Refusal> = HashMap::new();
    let unified_audit = spec.audit_log.as_ref().map(|unified| AuditLogSpec {
        paths: unified.paths.clone(),
        table: Some(unified.table_column.clone()),
        key: unified.key.clone(),
        column: unified.column.clone(),
        old_value: unified.old_value.clone(),
        new_value: unified.new_value.clone(),
        changed_at: unified.changed_at.clone(),
        ignore_unknown_tables: unified.ignore_unknown_tables,
    });
    if let Some(audit) = &unified_audit {
        for (table_idx, table) in config.tables.iter().enumerate() {
            match check_table_eligibility(&table.name, &config, &ingest.stats) {
                Ok((_, pk_idx)) => {
                    audits.push((table.name.clone(), table_idx, pk_idx, audit.clone()));
                }
                Err(refusal) => {
                    ineligible_tables.insert(table.name.clone(), refusal);
                }
            }
        }
    } else {
        for (name, history) in &spec.tables {
            history.validate(name)?;
            match check_table(name, history, &config, &ingest.stats) {
                Ok((table, pk_idx)) => {
                    let table_idx = config
                        .tables
                        .iter()
                        .position(|t| std::ptr::eq(t, table))
                        .expect("checked table is in config.tables");
                    match history {
                        TableHistory::AuditLog(audit) => {
                            audits.push((name.clone(), table_idx, pk_idx, audit.clone()));
                        }
                        TableHistory::Snapshots(snap) => {
                            states.push((
                                name.clone(),
                                table_idx,
                                pk_idx,
                                StateHistorySpec::Snapshots(snap.clone()),
                            ));
                        }
                        TableHistory::Scd2(scd2) => {
                            states.push((
                                name.clone(),
                                table_idx,
                                pk_idx,
                                StateHistorySpec::Scd2(scd2.clone()),
                            ));
                        }
                    }
                }
                Err((reason, detail)) => report.refuse(reason, table_sample(name, detail)),
            }
        }
    }
    let mut names: HashSet<String> = audits
        .iter()
        .map(|(name, _, _, _)| name.clone())
        .chain(states.iter().map(|(name, _, _, _)| name.clone()))
        .collect();
    if options.allow_mutable_fkeys {
        for table_idx in audits
            .iter()
            .map(|&(_, idx, _, _)| idx)
            .chain(states.iter().map(|&(_, idx, _, _)| idx))
        {
            for fk in &config.tables[table_idx].fkeys {
                names.insert(fk.dst_table.clone());
            }
        }
    }
    let metadata_path = index_dir.join(INDEX_METADATA_FILENAME);
    let index = GraphIndexReader::open_subset_without_versions(&metadata_path, index_dir, &names)?;
    let mut targets = Vec::new();
    for (name, table_idx, pk_idx, audit) in audits {
        match stored_table(&index, &name, &config.tables[table_idx]) {
            Ok(reader) => targets.push(PreparedTarget {
                name,
                table_idx,
                pk_idx,
                audit,
                reader,
            }),
            Err(refusal) if unified_audit.is_some() => {
                ineligible_tables.insert(name, refusal);
            }
            Err((reason, detail)) => report.refuse(reason, table_sample(&name, detail)),
        }
    }
    let mut state_targets = Vec::new();
    for (name, table_idx, pk_idx, history) in states {
        match stored_table(&index, &name, &config.tables[table_idx]) {
            Ok(reader) => state_targets.push(PreparedStateTarget {
                name,
                table_idx,
                pk_idx,
                history,
                reader,
            }),
            Err((reason, detail)) => report.refuse(reason, table_sample(&name, detail)),
        }
    }
    let mut logs: Vec<Vec<usize>> = Vec::new();
    for (i, target) in targets.iter().enumerate() {
        let shared = logs
            .iter_mut()
            .find(|members| targets[members[0]].audit == target.audit);
        match shared.filter(|_| target.audit.table.is_some()) {
            Some(members) => members.push(i),
            None => logs.push(vec![i]),
        }
    }
    let empty_unified_audit = if logs.is_empty() {
        unified_audit
    } else {
        None
    };
    Ok(PreparedGate {
        config,
        metadata,
        index,
        report,
        targets,
        state_targets,
        logs,
        ineligible_tables,
        empty_unified_audit,
    })
}

pub fn precheck_history(config: &GraphConfig, spec: &HistorySpec) -> Result<()> {
    spec.validate()?;
    if spec.audit_log.is_some() {
        let has_eligible = config
            .tables
            .iter()
            .any(|t| check_table_spec(&t.name, config).is_ok());
        ensure!(
            has_eligible,
            "unified top-level audit_log requires at least one node table with a non-float primary key"
        );
        return Ok(());
    }
    let mut report = VersionsReport::new(String::new());
    for (name, history) in &spec.tables {
        history.validate(name)?;
        if let Err((reason, detail)) = check_config(name, history, config) {
            report.refuse(reason, table_sample(name, detail));
        }
    }
    ensure!(report.refusals.is_empty(), VersionsGateError(report));
    Ok(())
}

pub(super) fn check_history_columns(
    table: &TableSpec,
    pk_idx: usize,
    history: &TableHistory,
) -> std::result::Result<(), Refusal> {
    let pk = &table.columns[pk_idx];
    let pk_name = &pk.name;
    let is_pk = |col: &str| {
        col == pk_name.as_str() || pk.source_name.as_deref() == Some(col)
    };
    match history {
        TableHistory::AuditLog(_) => Ok(()),
        TableHistory::Snapshots(snap) => {
            if let Some(col) = &snap.snapshot_time {
                if is_pk(col) {
                    return Err((
                        reasons::PRIMARY_KEY,
                        format!("snapshot_time column {col:?} cannot be the primary key"),
                    ));
                }
            }
            if snap.ignore_columns.iter().any(|c| is_pk(c)) {
                return Err((
                    reasons::PRIMARY_KEY,
                    format!("ignore_columns cannot exclude primary key {pk_name:?}"),
                ));
            }
            Ok(())
        }
        TableHistory::Scd2(scd2) => {
            if is_pk(&scd2.valid_from) || is_pk(&scd2.valid_to) {
                return Err((
                    reasons::PRIMARY_KEY,
                    format!("valid_from/valid_to cannot be the primary key {pk_name:?}"),
                ));
            }
            if scd2.ignore_columns.iter().any(|c| is_pk(c)) {
                return Err((
                    reasons::PRIMARY_KEY,
                    format!("ignore_columns cannot exclude primary key {pk_name:?}"),
                ));
            }
            Ok(())
        }
    }
}

pub(super) fn check_config<'a>(
    name: &str,
    history: &'a TableHistory,
    config: &'a GraphConfig,
) -> std::result::Result<(&'a TableSpec, usize), Refusal> {
    let (table, pk_idx) = check_table_spec(name, config)?;
    check_history_columns(table, pk_idx, history)?;
    Ok((table, pk_idx))
}

pub(super) fn check_table_spec<'a>(
    name: &str,
    config: &'a GraphConfig,
) -> std::result::Result<(&'a TableSpec, usize), Refusal> {
    let Some(table) = config.tables.iter().find(|table| table.name == name) else {
        let detail = format!("the config has no table {name}");
        return Err((reasons::UNKNOWN_TABLE, detail));
    };
    if table.edge_table.is_some() {
        return Err((reasons::EDGE_TABLE, format!("{name} is an edge table")));
    }
    let pk_idx = table
        .primary_key
        .as_ref()
        .and_then(|pk| table.columns.iter().position(|c| &c.name == pk))
        .ok_or_else(|| (reasons::NO_PK_MAP, format!("{name} has no primary key")))?;
    let pk = &table.columns[pk_idx];
    let dtype = &pk.ingested_dtype;
    if matches!(dtype, IngestedType::Float32 | IngestedType::Float64) {
        let detail = format!("primary key {} is {dtype:?}", pk.name);
        return Err((reasons::FLOAT_PK, detail));
    }
    Ok((table, pk_idx))
}

fn duplicate_pk_count(stats: &IngestStats, name: &str) -> u64 {
    stats
        .pk_duplicate_counts
        .iter()
        .filter(|(shard, _)| shard.rsplit_once(":shard-").is_some_and(|(t, _)| t == name))
        .map(|(_, count)| count)
        .sum()
}

fn check_table_eligibility<'a>(
    name: &str,
    config: &'a GraphConfig,
    stats: &IngestStats,
) -> std::result::Result<(&'a TableSpec, usize), Refusal> {
    let checked = check_table_spec(name, config)?;
    let oversized = stats.oversized_rows_counts.get(name).copied().unwrap_or(0);
    if oversized > 0 {
        let detail = format!("ingest_stats.json counts {oversized} oversized rows");
        return Err((reasons::OVERSIZED_ROWS, detail));
    }
    let duplicates = duplicate_pk_count(stats, name);
    if duplicates > 0 {
        let detail = format!("ingest_stats.json counts {duplicates} duplicate primary keys");
        return Err((reasons::DUPLICATE_PKS, detail));
    }
    Ok(checked)
}

fn check_table<'a>(
    name: &str,
    history: &'a TableHistory,
    config: &'a GraphConfig,
    stats: &IngestStats,
) -> std::result::Result<(&'a TableSpec, usize), Refusal> {
    let (table, pk_idx) = check_table_eligibility(name, config, stats)?;
    check_history_columns(table, pk_idx, history)?;
    Ok((table, pk_idx))
}

fn stored_table(
    index: &GraphIndexReader,
    name: &str,
    table: &TableSpec,
) -> std::result::Result<Arc<TableReader>, Refusal> {
    let Some(reader) = index.table(name) else {
        let detail = format!("the index has no node table {name}");
        return Err((reasons::UNKNOWN_TABLE, detail));
    };
    if reader.pk_map().is_none() {
        return Err((reasons::NO_PK_MAP, format!("{name} has no primary-key map")));
    }
    let stored: Vec<&str> = reader
        .node_data_decoder()
        .into_iter()
        .flat_map(|decoder| &decoder.context().columns)
        .map(|c| c.name.as_str())
        .collect();
    let configured: Vec<&str> = table.columns.iter().map(|c| c.name.as_str()).collect();
    if stored != configured {
        let detail = format!("stored {stored:?}, config {configured:?}");
        return Err((reasons::COLUMN_MISMATCH, detail));
    }
    Ok(reader)
}

pub(super) fn refuse_duplicate_cells(
    table: &TableSpec,
    pk_idx: usize,
    reader: &TableReader,
    cells: &[CellChange],
    report: &mut VersionsReport,
) -> Result<()> {
    let same_time = |a: &CellChange, b: &CellChange| {
        (a.node_id, a.raw_changed_at) == (b.node_id, b.raw_changed_at)
    };
    for run in cells.chunk_by(same_time) {
        for (i, cell) in run.iter().enumerate() {
            if run[..i].iter().any(|c| c.column_index == cell.column_index) {
                let key = stored_key(reader, pk_idx, cell.node_id)?;
                let detail = "another change of this cell has the same changed_at".into();
                let refusal = sample(table, cell, key, detail);
                report.refuse(reasons::DUPLICATE_CELL_TIME, refusal);
            }
        }
    }
    Ok(())
}

pub(super) fn stored_key(
    reader: &TableReader,
    pk_idx: usize,
    node_id: u64,
) -> Result<Option<String>> {
    let decoder = reader.node_data_decoder();
    let decoder = decoder.ok_or_else(|| anyhow!("node {node_id} has no row decoder"))?;
    let row = reader.edges_for_node(node_id)?.node_data()?;
    let row = row.ok_or_else(|| anyhow!("node {node_id} stores no row"))?;
    let batch = decoder.decode_batch_to_arrow(&[row], &[pk_idx])?;
    Ok(cell_text(batch.column(0), 0))
}

pub(super) fn table_sample(table: &str, detail: String) -> RefusalSample {
    RefusalSample {
        table: table.to_string(),
        column: None,
        key: None,
        changed_at: None,
        detail,
    }
}
