// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashSet};

use anyhow::{bail, ensure, Context, Result};
use chrono::{DateTime, NaiveDate, NaiveDateTime};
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
    Scd2(Scd2Spec),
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_time: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub times: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ignore_columns: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scd2Spec {
    pub paths: Vec<String>,
    pub valid_from: String,
    pub valid_to: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ignore_columns: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TableHistoryJson {
    audit_log: Option<AuditLogSpec>,
    snapshots: Option<SnapshotSpec>,
    scd2: Option<Scd2Spec>,
}

impl TryFrom<TableHistoryJson> for TableHistory {
    type Error = &'static str;

    fn try_from(json: TableHistoryJson) -> std::result::Result<Self, Self::Error> {
        match (json.audit_log, json.snapshots, json.scd2) {
            (Some(audit_log), None, None) => Ok(Self::AuditLog(audit_log)),
            (None, Some(snapshots), None) => Ok(Self::Snapshots(snapshots)),
            (None, None, Some(scd2)) => Ok(Self::Scd2(scd2)),
            _ => Err("a table history needs exactly one of audit_log, snapshots, or scd2"),
        }
    }
}

/// Parse an ISO-8601 / RFC-3339 timestamp string into UTC nanoseconds since the Unix epoch.
/// Accepts tz-aware strings (`Z`, `+HH:MM`, `-HH:MM`), naive date-times (interpreted as UTC),
/// and `YYYY-MM-DD` dates (midnight UTC).
pub(super) fn parse_iso_timestamp_nanos(raw: &str) -> Result<i128> {
    let s = raw.trim();
    ensure!(!s.is_empty(), "snapshot timestamp cannot be empty");
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        let secs = i128::from(dt.timestamp());
        let nanos = i128::from(dt.timestamp_subsec_nanos());
        return Ok(secs * 1_000_000_000 + nanos);
    }
    let normalized = if s.contains(' ') && !s.contains('T') {
        s.replacen(' ', "T", 1)
    } else {
        s.to_string()
    };
    if let Ok(dt) = DateTime::parse_from_rfc3339(&normalized) {
        let secs = i128::from(dt.timestamp());
        let nanos = i128::from(dt.timestamp_subsec_nanos());
        return Ok(secs * 1_000_000_000 + nanos);
    }
    for fmt in [
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
    ] {
        if let Ok(ndt) = NaiveDateTime::parse_from_str(&normalized, fmt) {
            let dt = ndt.and_utc();
            let secs = i128::from(dt.timestamp());
            let nanos = i128::from(dt.timestamp_subsec_nanos());
            return Ok(secs * 1_000_000_000 + nanos);
        }
    }
    if let Ok(date) = NaiveDate::parse_from_str(&normalized, "%Y-%m-%d") {
        let dt = date
            .and_hms_opt(0, 0, 0)
            .expect("midnight is valid")
            .and_utc();
        return Ok(i128::from(dt.timestamp()) * 1_000_000_000);
    }
    bail!("cannot parse ISO-8601 timestamp {raw:?}")
}

impl SnapshotSpec {
    pub(super) fn validate(&self, table: &str) -> Result<()> {
        ensure!(
            !self.paths.is_empty(),
            "history snapshots for '{table}' need at least one path"
        );
        match (&self.snapshot_time, &self.times) {
            (Some(col), None) => {
                ensure!(
                    !col.trim().is_empty(),
                    "history snapshots for '{table}' need a non-empty snapshot_time column name"
                );
            }
            (None, Some(times)) => {
                ensure!(
                    self.paths.len() == times.len(),
                    "history snapshots for '{table}' need one time per path (got {} paths and {} times)",
                    self.paths.len(),
                    times.len()
                );
                let mut seen = HashSet::with_capacity(times.len());
                for t in times {
                    let ns = parse_iso_timestamp_nanos(t).with_context(|| {
                        format!("invalid snapshot time {t:?} for table '{table}'")
                    })?;
                    ensure!(
                        seen.insert(ns),
                        "history snapshots for '{table}' contain duplicate timestamp {t:?}"
                    );
                }
            }
            (Some(_), Some(_)) => {
                bail!(
                    "history snapshots for '{table}' must specify either 'snapshot_time' or 'times', not both"
                );
            }
            (None, None) => {
                bail!(
                    "history snapshots for '{table}' need either 'snapshot_time' or 'times'"
                );
            }
        }
        Ok(())
    }
}

impl Scd2Spec {
    pub(super) fn validate(&self, table: &str) -> Result<()> {
        ensure!(
            !self.paths.is_empty(),
            "history scd2 for '{table}' needs at least one path"
        );
        ensure!(
            !self.valid_from.trim().is_empty(),
            "history scd2 for '{table}' needs a non-empty valid_from column name"
        );
        ensure!(
            !self.valid_to.trim().is_empty(),
            "history scd2 for '{table}' needs a non-empty valid_to column name"
        );
        ensure!(
            self.valid_from != self.valid_to,
            "history scd2 for '{table}' must use distinct valid_from and valid_to columns"
        );
        Ok(())
    }
}

impl TableHistory {
    pub(super) fn validate(&self, table: &str) -> Result<()> {
        match self {
            TableHistory::AuditLog(_) => Ok(()),
            TableHistory::Snapshots(snap) => snap.validate(table),
            TableHistory::Scd2(scd2) => scd2.validate(table),
        }
    }
}

impl HistorySpec {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.tables.is_empty() || self.audit_log.is_some(),
            "a history spec needs either top-level audit_log or non-empty tables"
        );
        ensure!(
            !(self.audit_log.is_some() && !self.tables.is_empty()),
            "a history spec uses either top-level audit_log or per-table tables, not both"
        );
        for (name, history) in &self.tables {
            history.validate(name)?;
        }
        Ok(())
    }

    pub fn from_json(json: &str) -> Result<Self> {
        let spec: Self = serde_json::from_str(json).context("parse the history spec")?;
        spec.validate()?;
        Ok(spec)
    }
}
