// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod audit;
mod edge_fold;
mod event_table;
mod event_types;
mod fold;
mod gate;
mod roles;
mod spec;

use std::collections::BTreeMap;

use chrono::{DateTime, SecondsFormat};
use serde::{Deserialize, Serialize};

use crate::graph_config::TableSpec;

pub use crate::errors::VersionsGateError;
pub use event_table::{
    materialize_event_tables, materialize_event_tables_in_temp, EventTableBaseState,
    EventTableOptions, EventTableReport, EventTableSummary, MaterializedEventTables,
    TempEventTables,
};
pub use fold::{build_versions, build_versions_with_options};
pub use gate::{
    precheck_history, read_and_gate, read_and_gate_with_options, CellChange, GatedHistory,
    GatedTable,
};
pub use spec::{AuditLogSpec, HistorySpec, SnapshotSpec, TableHistory, UnifiedAuditLogSpec};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VersionsOptions {
    pub allow_mutable_fkeys: bool,
    pub mem_budget_mb: Option<usize>,
}

pub mod reasons {
    pub const SNAPSHOT_SPEC: &str = "a snapshot history: build_versions reads only audit logs";
    pub const UNKNOWN_TABLE: &str = "the index has no node table with this name";
    pub const EDGE_TABLE: &str = "an edge (link) table has no rows to version";
    pub const NO_PK_MAP: &str = "the table has no primary-key map";
    pub const FLOAT_PK: &str = "a Float32 or Float64 primary key cannot be verified";
    pub const OVERSIZED_ROWS: &str = "the table has rows over the node-data limit";
    pub const DUPLICATE_PKS: &str = "the table has duplicate primary keys";
    pub const COLUMN_MISMATCH: &str = "the stored row columns differ from the config columns";
    pub const NEW_ROW: &str = "a key with no base row: versions only change existing rows";
    pub const NEW_COLUMN: &str = "a column not in the table: versions only change its columns";
    pub const PRIMARY_KEY: &str = "a primary-key change makes a new row, which versions never add";
    pub const FOREIGN_KEY: &str = "a foreign-key change moves edges, which versions never rewrite";
    pub const CREATE_TIME: &str = "a create-time change moves the row's start and its edge order";
    pub const END_TIME: &str =
        "an end-time change deletes or restores the row, which versions never do";
    pub const EDGE_SORT_KEY: &str = "this column orders edges.bin, which versions never rewrite";
    pub const UNPARSABLE: &str = "a changed_at, key or value does not parse";
    pub const NOT_AFTER_CREATE_TIME: &str = "a change at or before the row's create time";
    pub const DUPLICATE_CELL_TIME: &str = "two changes of one cell at one changed_at";
    pub const EMPTY_BASE_ROW: &str = "the base row is empty";
    pub const OLD_VALUE_MISMATCH: &str = "an old_value differs from the value before the change";
    pub const LAST_VALUE_MISMATCH: &str = "the last new_value differs from the stored row";
    pub const ROW_TOO_LONG: &str = "a version row is over the node-data limit";
}

const SAMPLES: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VersionsStatus {
    Ok,
    Refused,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VersionsReport {
    pub status: VersionsStatus,
    pub base_index_build_id: String,
    pub tables: BTreeMap<String, TableCounts>,
    pub skipped_rows: u64,
    pub refusals: BTreeMap<String, RefusalGroup>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableCounts {
    pub changes: u64,
    pub nodes: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RefusalGroup {
    pub count: u64,
    pub samples: Vec<RefusalSample>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefusalSample {
    pub table: String,
    pub column: Option<String>,
    pub key: Option<String>,
    pub changed_at: Option<String>,
    pub detail: String,
}

impl VersionsReport {
    pub fn new(base_index_build_id: String) -> Self {
        Self {
            status: VersionsStatus::Ok,
            base_index_build_id,
            tables: BTreeMap::new(),
            skipped_rows: 0,
            refusals: BTreeMap::new(),
        }
    }

    pub fn refuse(&mut self, reason: &str, sample: RefusalSample) {
        self.status = VersionsStatus::Refused;
        let group = self.refusals.entry(reason.to_string()).or_default();
        group.count += 1;
        if group.samples.len() < SAMPLES {
            group.samples.push(sample);
        }
    }

    fn merge(&mut self, other: VersionsReport) {
        self.skipped_rows += other.skipped_rows;
        for (reason, other) in other.refusals {
            self.status = VersionsStatus::Refused;
            let group = self.refusals.entry(reason).or_default();
            group.count += other.count;
            let room = SAMPLES - group.samples.len();
            group.samples.extend(other.samples.into_iter().take(room));
        }
    }
}

fn sample(
    spec: &TableSpec,
    change: &CellChange,
    key: Option<String>,
    detail: String,
) -> RefusalSample {
    RefusalSample {
        table: spec.name.clone(),
        column: Some(spec.columns[change.column_index as usize].name.clone()),
        key,
        changed_at: Some(changed_at_text(change.raw_changed_at)),
        detail,
    }
}

fn changed_at_text(nanos: i128) -> String {
    let secs = i64::try_from(nanos.div_euclid(1_000_000_000)).ok();
    let time = secs
        .and_then(|secs| DateTime::from_timestamp(secs, nanos.rem_euclid(1_000_000_000) as u32));
    time.map_or_else(
        || format!("{nanos} ns"),
        |time| time.to_rfc3339_opts(SecondsFormat::AutoSi, true),
    )
}
