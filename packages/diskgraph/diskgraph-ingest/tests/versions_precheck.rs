// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use diskgraph_ingest::graph_config::GraphConfig;
use diskgraph_ingest::versions::{
    precheck_history, reasons, HistorySpec, VersionsGateError, VersionsStatus,
};
use serde_json::{json, Map, Value};

fn config() -> Result<GraphConfig> {
    let column = |name: &str, dtype: &str| json!({"name": name, "dtype": dtype});
    let source = |name: &str| json!({"type": "parquet", "paths": [format!("{name}.parquet")]});
    let fk = |column: &str| json!({"edge_column": column, "ref_table": "users"});
    Ok(serde_json::from_value(json!({
        "dataset_name": "versions_precheck",
        "tables": [
            {
                "name": "users",
                "primary_key": "id",
                "columns": [column("id", "int64"), column("name", "string")],
                "source": source("users"),
            },
            {
                "name": "prices",
                "primary_key": "price",
                "columns": [column("price", "float64"), column("label", "string")],
                "source": source("prices"),
            },
            {
                "name": "events",
                "columns": [column("user_id", "int64"), column("kind", "string")],
                "source": source("events"),
                "fkeys": [{"src_column": "user_id", "dst_table": "users"}],
            },
            {
                "name": "follows",
                "columns": [column("src", "int64"), column("dst", "int64")],
                "source": source("follows"),
                "edge_table": {"src_fk": fk("src"), "dst_fk": fk("dst")},
            },
        ],
    }))?)
}

fn history(tables: &[&str], kind: &str) -> Result<HistorySpec> {
    let history = match kind {
        "audit_log" => json!({
            "paths": ["audit.parquet"],
            "key": "row_key",
            "column": "field",
            "old_value": "before",
            "new_value": "after",
            "changed_at": "at",
        }),
        _ => json!({"paths": ["snapshots.parquet"], "snapshot_time": "snapshot_ts"}),
    };
    let tables: Map<String, Value> = tables
        .iter()
        .map(|&table| (table.to_string(), json!({kind: history})))
        .collect();
    HistorySpec::from_json(&json!({ "tables": tables }).to_string())
}

fn refusals(spec: &HistorySpec) -> Result<Vec<(String, u64, Vec<String>)>> {
    let error = precheck_history(&config()?, spec).expect_err("the pre-check accepted the spec");
    let report = error.downcast::<VersionsGateError>()?.0;
    assert_eq!(report.status, VersionsStatus::Refused);
    assert_eq!(report.base_index_build_id, "");
    assert!(report.tables.is_empty());
    Ok(report
        .refusals
        .into_iter()
        .map(|(reason, group)| {
            let tables = group.samples.into_iter().map(|s| s.table).collect();
            (reason, group.count, tables)
        })
        .collect())
}

#[test]
fn precheck_refuses_each_config_reason() -> Result<()> {
    let cases = [
        ("users", "snapshots", reasons::SNAPSHOT_SPEC),
        ("accounts", "audit_log", reasons::UNKNOWN_TABLE),
        ("follows", "audit_log", reasons::EDGE_TABLE),
        ("events", "audit_log", reasons::NO_PK_MAP),
        ("prices", "audit_log", reasons::FLOAT_PK),
    ];
    for (table, kind, reason) in cases {
        let expected = vec![(reason.to_string(), 1, vec![table.to_string()])];
        assert_eq!(refusals(&history(&[table], kind)?)?, expected, "{reason}");
    }
    Ok(())
}

#[test]
fn precheck_collects_the_refusals_of_all_tables() -> Result<()> {
    let spec = history(&["accounts", "events", "users"], "audit_log")?;
    let refused = |reason: &str, table: &str| (reason.to_string(), 1, vec![table.to_string()]);
    let expected = vec![
        refused(reasons::UNKNOWN_TABLE, "accounts"),
        refused(reasons::NO_PK_MAP, "events"),
    ];
    assert_eq!(refusals(&spec)?, expected);
    Ok(())
}

#[test]
fn precheck_accepts_an_audit_log_of_a_node_table() -> Result<()> {
    precheck_history(&config()?, &history(&["users"], "audit_log")?)
}
