// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HistorySpec {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tables: BTreeMap<String, TableHistory>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit_log: Option<UnifiedAuditLogSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", try_from = "TableHistoryJson")]
pub enum TableHistory {
    AuditLog(AuditLogSpec),
    Snapshots(SnapshotSpec),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuditLogSpec {
    pub paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table: Option<String>,
    pub key: String,
    pub column: String,
    pub old_value: String,
    pub new_value: String,
    pub changed_at: String,
    #[serde(default)]
    pub ignore_unknown_tables: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnifiedAuditLogSpec {
    pub paths: Vec<String>,
    pub table_column: String,
    pub key: String,
    pub column: String,
    pub old_value: String,
    pub new_value: String,
    pub changed_at: String,
    #[serde(default)]
    pub ignore_unknown_tables: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotSpec {
    pub paths: Vec<String>,
    pub snapshot_time: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TableHistoryJson {
    audit_log: Option<AuditLogSpec>,
    snapshots: Option<SnapshotSpec>,
}

impl TryFrom<TableHistoryJson> for TableHistory {
    type Error = &'static str;

    fn try_from(json: TableHistoryJson) -> std::result::Result<Self, Self::Error> {
        match (json.audit_log, json.snapshots) {
            (Some(audit_log), None) => Ok(Self::AuditLog(audit_log)),
            (None, Some(snapshots)) => Ok(Self::Snapshots(snapshots)),
            _ => Err("a table history needs exactly one of audit_log or snapshots"),
        }
    }
}

impl HistorySpec {
    pub fn from_json(json: &str) -> Result<Self> {
        let spec: Self = serde_json::from_str(json).context("parse the history spec")?;
        ensure!(
            !spec.tables.is_empty() || spec.audit_log.is_some(),
            "a history spec needs either top-level audit_log or non-empty tables"
        );
        ensure!(
            !(spec.audit_log.is_some() && !spec.tables.is_empty()),
            "a history spec uses either top-level audit_log or per-table tables, not both"
        );
        let audit_logs = spec
            .tables
            .values()
            .filter(|history| matches!(history, TableHistory::AuditLog(_)))
            .count();
        ensure!(
            audit_logs == 0 || audit_logs == spec.tables.len(),
            "a history spec reads one kind of history: audit_log or snapshots, not both"
        );
        Ok(spec)
    }
}
