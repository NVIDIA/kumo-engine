// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, ensure, Context, Result};
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_index::graph::{GraphIndexReader, TableReader};

use super::audit::AuditTable;
use super::spec::{AuditLogSpec, HistorySpec, TableHistory};
use super::{reasons, RefusalSample, TableCounts, VersionsReport, VersionsStatus};
use crate::errors::VersionsGateError;
use crate::graph_config::{read_persisted_config, GraphConfig, IngestedType, TableSpec};
use crate::index_metadata::{read_index_metadata, INDEX_METADATA_FILENAME};
use crate::stats::IngestReport;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellChange {
    pub table: String,
    pub node_id: u64,
    pub shard: usize,
    pub local: u64,
    pub column: String,
    pub column_index: usize,
    pub tick: i64,
    pub raw_changed_at: i128,
    pub row_order: u64,
    pub old_value: Option<String>,
    pub new_value: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GatedHistory {
    pub report: VersionsReport,
    pub changes: Vec<CellChange>,
}

pub(super) type Refusal = (&'static str, String);

pub fn read_and_gate(index_dir: &Path, spec: &HistorySpec) -> Result<GatedHistory> {
    ensure!(
        spec.audit_log.is_none(),
        "unified top-level audit_log is currently supported only in event_table mode"
    );
    let config = read_persisted_config(index_dir)?;
    let metadata: DatasetMetadata = serde_json::from_str(&read_index_metadata(index_dir)?)?;
    ensure!(
        metadata.timestamp_unit.is_index_clock(),
        "{:?} is not an index clock",
        metadata.timestamp_unit
    );
    let build_id = metadata
        .index_build_id
        .clone()
        .ok_or_else(|| anyhow!("index {} has no index_build_id", index_dir.display()))?;
    let stats_path = index_dir.join("ingest_stats.json");
    let stats = fs::read(&stats_path).with_context(|| format!("read {}", stats_path.display()))?;
    let ingest: IngestReport = serde_json::from_slice(&stats)
        .with_context(|| format!("parse {}", stats_path.display()))?;

    let mut report = VersionsReport::new(build_id);
    let mut audits = Vec::new();
    for (name, history) in &spec.tables {
        match check_table(name, history, &config, &ingest) {
            Ok(audit) => audits.push((name, audit)),
            Err((reason, detail)) => report.refuse(reason, table_sample(name, detail)),
        }
    }
    let mut changes = Vec::new();
    if !audits.is_empty() {
        let names: HashSet<String> = audits.iter().map(|(name, _)| (*name).clone()).collect();
        let index = GraphIndexReader::open_subset_without_versions(
            &index_dir.join(INDEX_METADATA_FILENAME),
            index_dir,
            &names,
        )?;
        for (name, (table, pk_idx, audit)) in audits {
            let reader = match stored_table(&index, name, table) {
                Ok(reader) => reader,
                Err((reason, detail)) => {
                    report.refuse(reason, table_sample(name, detail));
                    continue;
                }
            };
            let start = changes.len();
            AuditTable::new(name, table, pk_idx, &reader, &config, &metadata)?.gate(
                audit,
                &mut report,
                &mut changes,
            )?;
            let nodes: HashSet<u64> = changes[start..].iter().map(|c| c.node_id).collect();
            let counts = TableCounts {
                changes: (changes.len() - start) as u64,
                nodes: nodes.len() as u64,
            };
            report.tables.insert(name.clone(), counts);
        }
    }
    if report.status == VersionsStatus::Refused {
        return Err(VersionsGateError(report).into());
    }
    changes.sort_unstable_by(|a, b| {
        (&a.table, a.node_id, a.tick, a.raw_changed_at, a.row_order).cmp(&(
            &b.table,
            b.node_id,
            b.tick,
            b.raw_changed_at,
            b.row_order,
        ))
    });
    Ok(GatedHistory { report, changes })
}

pub(super) fn check_config<'a>(
    name: &str,
    history: &'a TableHistory,
    config: &'a GraphConfig,
) -> std::result::Result<(&'a TableSpec, usize, &'a AuditLogSpec), Refusal> {
    let TableHistory::AuditLog(audit) = history else {
        return Err((reasons::SNAPSHOT_SPEC, "the spec gives snapshots".into()));
    };
    let Some(table) = config.tables.iter().find(|table| table.name == name) else {
        return Err((
            reasons::UNKNOWN_TABLE,
            format!("the config has no table {name}"),
        ));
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
    if matches!(
        pk.ingested_dtype,
        IngestedType::Float32 | IngestedType::Float64
    ) {
        let detail = format!("primary key {} is {:?}", pk.name, pk.ingested_dtype);
        return Err((reasons::FLOAT_PK, detail));
    }
    Ok((table, pk_idx, audit))
}

fn check_table<'a>(
    name: &str,
    history: &'a TableHistory,
    config: &'a GraphConfig,
    ingest: &IngestReport,
) -> std::result::Result<(&'a TableSpec, usize, &'a AuditLogSpec), Refusal> {
    let checked = check_config(name, history, config)?;
    let stats = &ingest.stats;
    if let Some(rows) = stats
        .oversized_rows_counts
        .get(name)
        .filter(|&&rows| rows > 0)
    {
        let detail = format!("ingest_stats.json counts {rows} oversized rows");
        return Err((reasons::OVERSIZED_ROWS, detail));
    }
    let duplicates: u64 = stats
        .pk_duplicate_counts
        .iter()
        .filter(|(shard, _)| shard.rsplit_once(":shard-").is_some_and(|(t, _)| t == name))
        .map(|(_, count)| count)
        .sum();
    if duplicates > 0 {
        let detail = format!("ingest_stats.json counts {duplicates} duplicate primary keys");
        return Err((reasons::DUPLICATE_PKS, detail));
    }
    Ok(checked)
}

fn stored_table(
    index: &GraphIndexReader,
    name: &str,
    table: &TableSpec,
) -> std::result::Result<Arc<TableReader>, Refusal> {
    let Some(reader) = index.table(name) else {
        return Err((
            reasons::UNKNOWN_TABLE,
            format!("the index has no node table {name}"),
        ));
    };
    if reader.pk_map().is_none() {
        return Err((reasons::NO_PK_MAP, format!("{name} has no primary-key map")));
    }
    let stored: Vec<&str> = reader
        .node_data_decoder()
        .map(|decoder| {
            decoder
                .context()
                .columns
                .iter()
                .map(|c| c.name.as_str())
                .collect()
        })
        .unwrap_or_default();
    let configured: Vec<&str> = table.columns.iter().map(|c| c.name.as_str()).collect();
    if stored != configured {
        let detail = format!("stored {stored:?}, config {configured:?}");
        return Err((reasons::COLUMN_MISMATCH, detail));
    }
    Ok(reader)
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
