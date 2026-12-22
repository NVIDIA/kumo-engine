// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use anyhow::{Context, Result};
use diskgraph_core::metadata::DatasetMetadata;

use super::reasons;
use crate::graph_config::{FKeySpec, GraphConfig, TableSpec};

pub(super) type ColumnRoles = HashMap<String, (&'static str, &'static str)>;

pub(super) fn column_roles_with_fkeys(
    config: &GraphConfig,
    metadata: &DatasetMetadata,
    table: &TableSpec,
    allow_mutable_fkeys: bool,
) -> Result<ColumnRoles> {
    let sort_keys = sort_key_columns(config, Some(metadata), table)?;
    build_column_roles(table, &sort_keys, allow_mutable_fkeys)
}

pub(super) fn config_column_roles(
    config: &GraphConfig,
    table: &TableSpec,
    allow_mutable_fkeys: bool,
) -> Result<ColumnRoles> {
    let sort_keys = sort_key_columns(config, None, table)?;
    build_column_roles(table, &sort_keys, allow_mutable_fkeys)
}

fn build_column_roles(
    table: &TableSpec,
    sort_keys: &[String],
    allow_mutable_fkeys: bool,
) -> Result<ColumnRoles> {
    let mut roles = HashMap::new();
    let mut add = |columns: Vec<&String>, role: (&'static str, &'static str)| {
        for column in columns {
            roles.entry(column.clone()).or_insert(role);
        }
    };
    add(
        table.primary_key.iter().collect(),
        (reasons::PRIMARY_KEY, "the primary key"),
    );
    if !allow_mutable_fkeys {
        let fkeys = table.fkeys.iter().map(|f| &f.src_column);
        add(fkeys.collect(), (reasons::FOREIGN_KEY, "a foreign key"));
    } else {
        let non_migratable = table
            .fkeys
            .iter()
            .filter(|fk| fk_has_non_migratable_sort_key(table, fk))
            .map(|fk| &fk.src_column);
        add(
            non_migratable.collect(),
            (
                reasons::FOREIGN_KEY,
                "a foreign key with a non-migratable base sort key",
            ),
        );
    }
    add(
        table.create_time.iter().collect(),
        (reasons::CREATE_TIME, "the create time"),
    );
    add(
        table.end_time.iter().collect(),
        (reasons::END_TIME, "the end time"),
    );
    add(
        table.weight.iter().collect(),
        (reasons::EDGE_SORT_KEY, "the weight column"),
    );
    add(
        sort_keys.iter().collect(),
        (reasons::EDGE_SORT_KEY, "an edge sort key"),
    );
    Ok(roles)
}

fn fk_has_non_migratable_sort_key(table: &TableSpec, fk: &FKeySpec) -> bool {
    [&fk.forward, &fk.reverse].into_iter().flatten().any(|dir| {
        let bad_time = dir.time.as_ref().is_some_and(|ts| {
            ts.table == table.name && table.create_time.as_deref() != Some(ts.column.as_str())
        });
        let bad_weight = dir.weight.as_ref().is_some_and(|w| w.table == table.name);
        bad_time || bad_weight
    })
}

fn sort_key_columns(
    config: &GraphConfig,
    metadata: Option<&DatasetMetadata>,
    table: &TableSpec,
) -> Result<Vec<String>> {
    let mut columns = Vec::new();
    let mut exprs = Vec::new();
    for spec in &config.tables {
        let fkey_directions = spec.fkeys.iter().flat_map(|f| [&f.forward, &f.reverse]);
        let edge_directions = spec
            .edge_table
            .iter()
            .flat_map(|e| [&e.forward, &e.reverse]);
        for direction in fkey_directions.chain(edge_directions).flatten() {
            let times = direction.time.iter().filter(|t| t.table == table.name);
            columns.extend(times.map(|t| t.column.clone()));
            let weights = direction.weight.iter().filter(|w| w.table == table.name);
            exprs.extend(weights.map(|w| w.expr.clone()));
        }
    }
    if let Some(metadata) = metadata {
        for sort_key in metadata
            .edge_relations
            .iter()
            .filter_map(|r| r.dest_sort_key.as_ref())
        {
            let times = sort_key.timestamp.iter().filter(|t| t.table == table.name);
            columns.extend(times.map(|t| t.column.clone()));
            let weights = sort_key.weight.iter().filter(|w| w.table == table.name);
            exprs.extend(weights.map(|w| w.expr.clone()));
        }
    }
    for expr in exprs {
        let runtime = crate::compile_weight_expr(&expr, table)
            .with_context(|| format!("weight expression {expr:?} of table {}", table.name))?;
        columns.extend(
            runtime
                .vars
                .iter()
                .map(|var| table.columns[var.idx].name.clone()),
        );
    }
    Ok(columns)
}
