// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use diskgraph_ingest::versions::{
    reasons, HistorySpec, RefusalSample, VersionsGateError, VersionsReport,
};
use serde_json::json;

#[test]
fn spec_validates_history_kinds_and_allows_per_table_mixing() {
    let audit_log = json!({"audit_log": {
        "paths": ["users_audit.parquet"],
        "key": "id",
        "column": "column_name",
        "old_value": "old_value",
        "new_value": "new_value",
        "changed_at": "changed_at",
    }});
    let snapshots = json!({"snapshots": {
        "paths": ["orders_snapshots.parquet"],
        "snapshot_time": "snapshot_ts",
    }});
    let scd2 = json!({"scd2": {
        "paths": ["items_scd2.parquet"],
        "valid_from": "valid_from",
        "valid_to": "valid_to",
    }});

    // Mixing audit_log + snapshots + scd2 across different tables is supported.
    let mixed = json!({"tables": {"users": audit_log, "orders": snapshots, "items": scd2}});
    let parsed_mixed = HistorySpec::from_json(&mixed.to_string()).expect("mixed per-table kinds parse");
    assert_eq!(parsed_mixed.tables.len(), 3);

    // Top-level audit_log and per-table tables cannot be combined.
    let top_and_tables = json!({
        "audit_log": {
            "paths": ["all.parquet"],
            "table_column": "tbl",
            "key": "id",
            "column": "col",
            "old_value": "old",
            "new_value": "new",
            "changed_at": "at",
        },
        "tables": {"orders": snapshots},
    });
    let err = HistorySpec::from_json(&top_and_tables.to_string())
        .expect_err("top-level audit_log + tables parsed");
    assert!(format!("{err:#}").contains("not both"), "{err:#}");

    // A single table still accepts exactly one history kind.
    let mut both = audit_log.clone();
    both["snapshots"] = snapshots["snapshots"].clone();
    let err = HistorySpec::from_json(&json!({"tables": {"users": both}}).to_string())
        .expect_err("a table with both kinds parsed");
    assert!(format!("{err:#}").contains("exactly one"), "{err:#}");

    // SnapshotSpec requires exactly one of snapshot_time or times, matching lengths, and unique ISO timestamps.
    for bad in [
        json!({"tables": {"u": {"snapshots": {"paths": ["a.parquet"]}}}}),
        json!({"tables": {"u": {"snapshots": {"paths": ["a.parquet"], "snapshot_time": "ts", "times": ["2024-01-01"]}}}}),
        json!({"tables": {"u": {"snapshots": {"paths": ["a.parquet", "b.parquet"], "times": ["2024-01-01"]}}}}),
        json!({"tables": {"u": {"snapshots": {"paths": ["a.parquet", "b.parquet"], "times": ["2024-01-01T00:00:00Z", "2024-01-01T00:00:00+00:00"]}}}}),
        json!({"tables": {"u": {"scd2": {"paths": ["a.parquet"], "valid_from": "vf", "valid_to": "vf"}}}}),
    ] {
        HistorySpec::from_json(&bad.to_string()).expect_err("invalid spec parsed");
    }

    for history in [audit_log, snapshots, scd2] {
        let one_kind = json!({"tables": {"users": history}});
        let spec = HistorySpec::from_json(&one_kind.to_string()).expect("one kind parses");
        let mut expected = one_kind;
        if let Some(audit) = expected["tables"]["users"].get_mut("audit_log") {
            audit["ignore_unknown_tables"] = json!(false);
        }
        assert_eq!(
            serde_json::to_value(&spec).expect("spec serializes"),
            expected
        );
        assert_eq!(HistorySpec::from_json(&expected.to_string()).unwrap(), spec);
    }
}

#[test]
fn report_counts_refusals_and_keeps_five_samples() {
    let mut report = VersionsReport::new("build-1".to_string());
    for key in 0..7 {
        let sample = RefusalSample {
            table: "users".to_string(),
            column: Some("name".to_string()),
            key: Some(key.to_string()),
            changed_at: None,
            detail: "no base row has this key".to_string(),
        };
        report.refuse(reasons::NEW_ROW, sample);
    }
    let json = serde_json::to_value(&report).expect("report serializes");
    assert_eq!(json["status"], "refused");
    assert_eq!(json["base_index_build_id"], "build-1");
    assert_eq!(json["tables"], json!({}));
    let group = &json["refusals"][reasons::NEW_ROW];
    assert_eq!(group["count"], 7);
    assert_eq!(group["samples"].as_array().map(Vec::len), Some(5));
    assert_eq!(group["samples"][4]["key"], "4");
    let err = VersionsGateError(report);
    assert!(err.to_string().contains("(7)"), "{err}");
}

#[test]
fn history_spec_validate_enforced_at_all_entry_points() {
    use std::collections::BTreeMap;
    use diskgraph_ingest::graph_config::GraphConfig;
    use diskgraph_ingest::versions::{
        build_versions_with_options, materialize_event_tables, precheck_history,
        read_and_gate_with_options, AuditLogSpec, EventTableOptions, TableHistory,
        UnifiedAuditLogSpec, VersionsOptions,
    };

    let empty = HistorySpec {
        tables: BTreeMap::new(),
        audit_log: None,
    };
    assert!(empty.validate().is_err());

    let audit = AuditLogSpec {
        paths: vec!["a.parquet".to_string()],
        table: Some("tbl".to_string()),
        key: "id".to_string(),
        column: "col".to_string(),
        old_value: "old".to_string(),
        new_value: "new".to_string(),
        changed_at: "at".to_string(),
        ignore_unknown_tables: false,
    };
    let unified = UnifiedAuditLogSpec {
        paths: vec!["a.parquet".to_string()],
        table_column: "tbl".to_string(),
        key: "id".to_string(),
        column: "col".to_string(),
        old_value: "old".to_string(),
        new_value: "new".to_string(),
        changed_at: "at".to_string(),
        ignore_unknown_tables: false,
    };
    let both = HistorySpec {
        tables: BTreeMap::from([("users".to_string(), TableHistory::AuditLog(audit))]),
        audit_log: Some(unified),
    };
    assert!(both.validate().is_err());

    let cfg: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "d",
        "timestamp_unit": "seconds",
        "num_shards": 1,
        "tables": [{
            "name": "users",
            "primary_key": "id",
            "columns": [{"name": "id", "ingested_dtype": "int64"}],
            "source": {"type": "parquet", "paths": ["u.parquet"]}
        }]
    }))
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    for bad in [&empty, &both] {
        assert!(precheck_history(&cfg, bad).is_err());
        assert!(read_and_gate_with_options(dir.path(), bad, &VersionsOptions::default()).is_err());
        assert!(build_versions_with_options(dir.path(), bad, &VersionsOptions::default()).is_err());
        assert!(materialize_event_tables(&cfg, bad, &dir.path().join("ev"), &EventTableOptions::default()).is_err());
    }
}
