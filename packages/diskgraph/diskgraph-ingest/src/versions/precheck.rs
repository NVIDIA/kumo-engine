// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::{ensure, Result};

use super::gate::{check_config, table_sample};
use super::spec::HistorySpec;
use super::{VersionsReport, VersionsStatus};
use crate::errors::VersionsGateError;
use crate::graph_config::GraphConfig;

pub fn precheck_history(config: &GraphConfig, spec: &HistorySpec) -> Result<()> {
    ensure!(
        spec.audit_log.is_none(),
        "unified top-level audit_log is currently supported only in event_table mode"
    );
    let mut report = VersionsReport::new(String::new());
    for (name, history) in &spec.tables {
        if let Err((reason, detail)) = check_config(name, history, config) {
            report.refuse(reason, table_sample(name, detail));
        }
    }
    if report.status == VersionsStatus::Refused {
        return Err(VersionsGateError(report).into());
    }
    Ok(())
}
