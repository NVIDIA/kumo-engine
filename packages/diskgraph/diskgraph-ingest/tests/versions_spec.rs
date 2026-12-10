// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use diskgraph_ingest::versions::{
    reasons, HistorySpec, RefusalSample, VersionsGateError, VersionsReport,
};
use serde_json::json;

#[test]
fn spec_takes_one_kind_of_history() {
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
    let mixed = json!({"tables": {"users": audit_log, "orders": snapshots}});
    let err = HistorySpec::from_json(&mixed.to_string()).expect_err("mixed kinds parsed");
    assert!(format!("{err:#}").contains("not both"), "{err:#}");

    let mut both = audit_log.clone();
    both["snapshots"] = snapshots["snapshots"].clone();
    let err = HistorySpec::from_json(&json!({"tables": {"users": both}}).to_string())
        .expect_err("a table with both kinds parsed");
    assert!(format!("{err:#}").contains("exactly one"), "{err:#}");

    for history in [audit_log, snapshots] {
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
