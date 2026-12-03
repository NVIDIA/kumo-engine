// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;

use super::gate::{check_config, table_sample};
use super::spec::HistorySpec;
use super::{VersionsReport, VersionsStatus};
use crate::errors::VersionsGateError;
use crate::graph_config::GraphConfig;

pub fn precheck_history(config: &GraphConfig, spec: &HistorySpec) -> Result<()> {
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
